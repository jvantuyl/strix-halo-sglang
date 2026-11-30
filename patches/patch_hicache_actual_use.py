#!/usr/bin/env python3
"""Patch 72: report actual HiCache use per logical request (trial profile only).

The HiCache trial already exports physical movement (backups, load-backs,
staged windows) and admission-time token expectations.  None of those say
whether a request *actually consumed* adopted cache state: a lookup, a staged
fetch, an acknowledgment or a transferred page can exist without ever reaching
a target prompt forward, and a request can credit the same block on every
later chunk.  This patch adds one narrow accounting seam:

* At the final admitted splice (``_account_prefill_cache_admission``) build a
  provisional attribution from the same tier split the existing prefill
  metrics use: FULL tokens by source, the request's real Mamba checkpoint
  source, and the QSA sidecar pages that share the FULL anchor pages.
* Commit it once, in the scheduler's ``run_batch`` after the first target
  prompt forward is successfully submitted (the extend/mixed/split path, not
  draft or target-verify rows).  Lookup, staging, transfer and ACK paths never
  call the commit hook, so they cannot move the request-outcome counters.
* Export logical units separately from physical telemetry:
  ``sglang:hicache_request_outcome_total`` (one of disk/host/gpu/miss per
  request), ``sglang:hicache_used_full_tokens_total`` (tokens),
  ``sglang:hicache_used_mamba_checkpoints_total`` (checkpoints) and
  ``sglang:hicache_used_qsa_pages_total`` (pages, with an explicit
  ``co_restore`` label).  Existing ``load_back_*``/``hicache_backup_*``
  counters stay the physical byte/transfer series.

The production profile changes nothing; it asserts the pin's scheduler, cache
and collector are untouched so a mis-gated build fails instead of shipping the
trial accounting.  Trial-only, like patches 66 and 67.

Usage: python3 patch_hicache_actual_use.py [sglang-root]
"""

from __future__ import annotations

import sys
from pathlib import Path


def patch_file(path: Path, *replacements: tuple[str, str]) -> None:
    text = path.read_text()
    for old, new in replacements:
        if old not in text:
            raise SystemExit(f"anchor not found in {path}:\n{old[:500]}")
        if text.count(old) != 1:
            raise SystemExit(f"anchor is not unique in {path}:\n{old[:500]}")
        text = text.replace(old, new, 1)
    path.write_text(text)


def patch_production(root: Path) -> None:
    """The production profile keeps the pin's scheduler and cache untouched."""
    src = root / "python/sglang/srt"
    module = src / "mem_cache/hicache_actual_use.py"
    if module.exists():
        raise SystemExit(f"trial use module leaked into production: {module}")
    for path in (
        src / "managers/scheduler.py",
        src / "managers/schedule_policy.py",
        src / "managers/schedule_batch.py",
        src / "observability/metrics_collector.py",
    ):
        text = path.read_text()
        for leaked in (
            "hicache_actual_use",
            "cache_use_pending",
            "cache_use_committed",
            "_commit_hicache_use",
            "sglang:hicache_used_full_tokens_total",
            "sglang:hicache_request_outcome_total",
        ):
            if leaked in text:
                raise SystemExit(f"trial HiCache use accounting leaked into {path}")
    print(
        "hicache-actual-use: production profile guards intact; no trial changes applied"
    )


ACTUAL_USE_MODULE = '''"""Actual HiCache consumption accounting (patch 72, trial profile only).

A request credits one cache-use outcome -- disk, then host, then GPU, else
miss -- and its component units only after its first target prompt forward is
successfully submitted.  Everything before that point is provisional: a
lookup, a staged fetch, an acknowledgment or a completed physical transfer
moves no request-outcome or component counter.  Chunked continuations, draft
or target-verify rows, deferred admissions, retractions and later re-admits do
not credit the same logical request again.

Units are logical and stay separate from physical telemetry:

* FULL tokens are prompt KV tokens the first forward actually consumes;
* a Mamba checkpoint is one request-level recurrent state, not one per layer
  or one per H2D copy;
* a QSA page is one compressed-indexer page-row tied to one FULL anchor page.
  ``co_restore`` marks pages restored together with a host/disk FULL anchor;
  device-resident pages are not restores.

Physical bytes, file transfers, load-backs and staging windows remain in the
existing ``load_back_*`` / ``hicache_backup_*`` series and are never derived
from these logical counters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:  # the accounting must stay importable without SGLang runtime
    from sglang.srt.managers.schedule_batch import Req

SOURCE_ORDER = ("disk", "host", "gpu")
OUTCOMES = ("disk", "host", "gpu", "miss")


@dataclass(frozen=True)
class CacheUseAttribution:
    """Provisional, then committed, logical use of adopted cache state."""

    full_disk: int = 0
    full_host: int = 0
    full_gpu: int = 0
    mamba_disk: int = 0
    mamba_host: int = 0
    mamba_gpu: int = 0
    qsa_disk_pages: int = 0
    qsa_host_pages: int = 0
    qsa_gpu_pages: int = 0

    def full_by_source(self) -> Tuple[Tuple[str, int], ...]:
        return (
            ("disk", self.full_disk),
            ("host", self.full_host),
            ("gpu", self.full_gpu),
        )

    def mamba_by_source(self) -> Tuple[Tuple[str, int], ...]:
        return (
            ("disk", self.mamba_disk),
            ("host", self.mamba_host),
            ("gpu", self.mamba_gpu),
        )

    def qsa_by_source(self) -> Tuple[Tuple[str, int, bool], ...]:
        return (
            ("disk", self.qsa_disk_pages, True),
            ("host", self.qsa_host_pages, True),
            ("gpu", self.qsa_gpu_pages, False),
        )

    @property
    def outcome(self) -> str:
        """Deepest source any consumed component came from, else miss.

        Components are ranked independently: a request with GPU FULL pages
        and a disk-restored Mamba checkpoint is a disk request, and its FULL
        tokens are still credited to GPU.
        """
        for source in SOURCE_ORDER:
            if (
                getattr(self, f"full_{source}")
                or getattr(self, f"mamba_{source}")
                or getattr(self, f"qsa_{source}_pages")
            ):
                return source
        return "miss"


def build_attribution(
    *,
    device_full_tokens: int,
    host_full_tokens: int,
    storage_full_tokens: int,
    mamba_source: Optional[str],
    page_size: int,
    qsa_present: bool,
) -> CacheUseAttribution:
    """Build one request's provisional attribution from the admitted splice."""
    mamba = {"disk": 0, "host": 0, "gpu": 0}
    if mamba_source in mamba:
        mamba[mamba_source] = 1

    qsa = {"disk": 0, "host": 0, "gpu": 0}
    if qsa_present and page_size > 1:
        # QSA compressed pages share their FULL anchor page's ownership and
        # source; the logical unit is a page, not a token or a transfer.
        qsa["disk"] = max(0, storage_full_tokens) // page_size
        qsa["host"] = max(0, host_full_tokens) // page_size
        qsa["gpu"] = max(0, device_full_tokens) // page_size

    return CacheUseAttribution(
        full_disk=max(0, storage_full_tokens),
        full_host=max(0, host_full_tokens),
        full_gpu=max(0, device_full_tokens),
        mamba_disk=mamba["disk"],
        mamba_host=mamba["host"],
        mamba_gpu=mamba["gpu"],
        qsa_disk_pages=qsa["disk"],
        qsa_host_pages=qsa["host"],
        qsa_gpu_pages=qsa["gpu"],
    )


def note_admission(
    req: "Req",
    *,
    device_full_tokens: int,
    host_full_tokens: int,
    storage_full_tokens: int,
    mamba_source: Optional[str],
    page_size: int,
    qsa_present: bool,
) -> Optional[CacheUseAttribution]:
    """Record the provisional attribution after a successful admission.

    A committed request is never re-attributed: a retraction/replay or a later
    chunk must not reclassify the logical request.
    """
    if getattr(req, "cache_use_committed", False):
        return None
    attribution = build_attribution(
        device_full_tokens=device_full_tokens,
        host_full_tokens=host_full_tokens,
        storage_full_tokens=storage_full_tokens,
        mamba_source=mamba_source,
        page_size=page_size,
        qsa_present=qsa_present,
    )
    req.cache_use_pending = attribution
    return attribution


def commit_admitted_use(req: "Req", collector) -> Optional[CacheUseAttribution]:
    """Credit one request's actual use after its first target prompt forward."""
    if getattr(req, "cache_use_committed", False):
        return None
    attribution = getattr(req, "cache_use_pending", None)
    if attribution is None:
        return None
    # Mark first: a re-entrant report must not credit the request twice.
    req.cache_use_committed = True
    req.cache_use_pending = None
    if collector is not None:
        collector.increment_hicache_request_outcome(attribution.outcome)
        for source, tokens in attribution.full_by_source():
            if tokens:
                collector.increment_hicache_used_full_tokens(
                    num_tokens=tokens, source=source
                )
        for source, checkpoints in attribution.mamba_by_source():
            if checkpoints:
                collector.increment_hicache_used_mamba_checkpoints(
                    num_checkpoints=checkpoints, source=source
                )
        for source, pages, co_restore in attribution.qsa_by_source():
            if pages:
                collector.increment_hicache_used_qsa_pages(
                    num_pages=pages, source=source, co_restore=co_restore
                )
    return attribution


def discard_admission(req: "Req") -> None:
    """Drop an uncommitted attribution (cancellation/pre-forward abort)."""
    if not getattr(req, "cache_use_committed", False):
        req.cache_use_pending = None
'''


def patch_trial(root: Path) -> None:
    src = root / "python/sglang/srt"

    module = src / "mem_cache/hicache_actual_use.py"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text(ACTUAL_USE_MODULE)

    # ---- Req carries the provisional attribution and its once flag ----
    schedule_batch = src / "managers/schedule_batch.py"
    patch_file(
        schedule_batch,
        (
            "        # Detailed breakdown of cached tokens by source (for HiCache)\n"
            "        self.cached_tokens_device = 0  # Tokens from device cache (GPU)\n"
            "        self.cached_tokens_host = 0  # Tokens from host cache (CPU memory)\n"
            "        self.cached_tokens_storage = 0  # Tokens from L3 storage backend\n"
            "        self._cache_breakdown_computed = (\n"
            "            False  # Track if breakdown was already computed\n"
            "        )\n",
            "        # Detailed breakdown of cached tokens by source (for HiCache)\n"
            "        self.cached_tokens_device = 0  # Tokens from device cache (GPU)\n"
            "        self.cached_tokens_host = 0  # Tokens from host cache (CPU memory)\n"
            "        self.cached_tokens_storage = 0  # Tokens from L3 storage backend\n"
            "        self._cache_breakdown_computed = (\n"
            "            False  # Track if breakdown was already computed\n"
            "        )\n"
            "        # Actual HiCache use (patch 72): provisional at the final\n"
            "        # admitted splice, committed once after the first target\n"
            "        # prompt forward. Committed stays True across retraction.\n"
            "        self.cache_use_pending = None\n"
            "        self.cache_use_committed = False\n",
        ),
        (
            "        self.retracted_stain = True\n"
            "        self.input_token_logprobs = None\n",
            "        self.retracted_stain = True\n"
            "        # An uncommitted provisional attribution dies with the\n"
            "        # pre-retraction admission; a committed one is final.\n"
            "        if not self.cache_use_committed:\n"
            "            self.cache_use_pending = None\n"
            "        self.input_token_logprobs = None\n",
        ),
    )

    # ---- Admission: build the provisional attribution from the splice ----
    schedule_policy = src / "managers/schedule_policy.py"
    patch_file(
        schedule_policy,
        (
            "from sglang.srt.mem_cache.base_prefix_cache import (\n"
            "    BasePrefixCache,\n"
            "    InitLoadBackParams,\n"
            "    InsertParams,\n"
            "    MatchPrefixParams,\n"
            "    zero_match_result,\n"
            ")\n",
            "from sglang.srt.mem_cache.base_prefix_cache import (\n"
            "    BasePrefixCache,\n"
            "    InitLoadBackParams,\n"
            "    InsertParams,\n"
            "    MatchPrefixParams,\n"
            "    zero_match_result,\n"
            ")\n"
            "from sglang.srt.mem_cache.hicache_actual_use import (\n"
            "    note_admission as note_hicache_use_admission,\n"
            ")\n",
        ),
        (
            "        if prefix_len > 0:\n"
            "            device_hit, host_hit, storage_hit = split_cached_prefix_by_tier(\n"
            "                prefix_len=prefix_len,\n"
            "                host_hit_len=req.materialized_host_hit_len(),\n"
            "                storage_hit_len=req.storage_hit_length,\n"
            "                storage_hit_start=req.storage_hit_start,\n"
            "                host_hit_is_storage=req.host_hit_is_storage,\n"
            "            )\n"
            "            self.log_device_hit_tokens += device_hit\n"
            "            self.log_host_hit_tokens += host_hit\n"
            "            self.log_storage_hit_tokens += storage_hit\n",
            "        device_hit = host_hit = storage_hit = 0\n"
            "        if prefix_len > 0:\n"
            "            device_hit, host_hit, storage_hit = split_cached_prefix_by_tier(\n"
            "                prefix_len=prefix_len,\n"
            "                host_hit_len=req.materialized_host_hit_len(),\n"
            "                storage_hit_len=req.storage_hit_length,\n"
            "                storage_hit_start=req.storage_hit_start,\n"
            "                host_hit_is_storage=req.host_hit_is_storage,\n"
            "            )\n"
            "            self.log_device_hit_tokens += device_hit\n"
            "            self.log_host_hit_tokens += host_hit\n"
            "            self.log_storage_hit_tokens += storage_hit\n"
            "        # Actual-use attribution (patch 72): only a committed admission\n"
            "        # reaches here, after load-back and the final splice. The\n"
            "        # request's real Mamba choice is the loaded host/storage\n"
            "        # checkpoint or an already-held device state; a promised hit\n"
            "        # that never bound a slot is not credited. QSA pages share\n"
            "        # their FULL anchor pages' source.\n"
            "        tree_cache = self.tree_cache\n"
            "        if getattr(tree_cache, \"cache_controller\", None) is not None:\n"
            "            if req.mamba_host_hit_length > 0 and req.kv.holds_mamba:\n"
            "                mamba_source = \"disk\" if req.host_hit_is_storage else \"host\"\n"
            "            elif req.kv.holds_mamba:\n"
            "                mamba_source = \"gpu\"\n"
            "            else:\n"
            "                mamba_source = None\n"
            "            note_hicache_use_admission(\n"
            "                req,\n"
            "                device_full_tokens=device_hit,\n"
            "                host_full_tokens=host_hit,\n"
            "                storage_full_tokens=storage_hit,\n"
            "                mamba_source=mamba_source,\n"
            "                page_size=int(getattr(tree_cache, \"page_size\", 1) or 1),\n"
            "                qsa_present=any(\n"
            "                    str(getattr(spec, \"pool_name\", \"\")) == \"indexer\"\n"
            "                    for spec in getattr(tree_cache, \"sidecar_pool_specs\", ())\n"
            "                ),\n"
            "            )\n",
        ),
    )

    # ---- Scheduler: commit once after the first target prompt forward ----
    scheduler = src / "managers/scheduler.py"
    patch_file(
        scheduler,
        (
            "from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome\n",
            "from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome\n"
            "from sglang.srt.mem_cache.hicache_actual_use import commit_admitted_use\n",
        ),
        (
            "    def run_batch(\n"
            "        self,\n"
            "        batch: ScheduleBatch,\n"
            "        pp_proxy_tensors: Optional[PPProxyTensors] = None,\n"
            "    ) -> Union[GenerationBatchResult, EmbeddingBatchResult]:\n",
            "    def _commit_hicache_use(self, batch: ScheduleBatch) -> None:\n"
            "        \"\"\"Credit actual cache use once for this batch's prompt rows.\n"
            "\n"
            "        Called after the target forward returns; draft, target-verify\n"
            "        and decode-only rows never reach a provisional attribution.\n"
            "        Mixed batches skip their decoding tails.\n"
            "        \"\"\"\n"
            "        forward_mode = batch.forward_mode\n"
            "        if forward_mode is None or not forward_mode.is_extend_without_speculative():\n"
            "            return\n"
            "        collector = getattr(self.tree_cache, \"metrics_collector\", None)\n"
            "        decoding_ids = {id(req) for req in (batch.decoding_reqs or ())}\n"
            "        for req in batch.reqs:\n"
            "            if id(req) in decoding_ids:\n"
            "                continue\n"
            "            commit_admitted_use(req, collector)\n"
            "\n"
            "    def run_batch(\n"
            "        self,\n"
            "        batch: ScheduleBatch,\n"
            "        pp_proxy_tensors: Optional[PPProxyTensors] = None,\n"
            "    ) -> Union[GenerationBatchResult, EmbeddingBatchResult]:\n",
        ),
        (
            "            ret = batch_result\n"
            "        else:  # embedding or reward model\n",
            "            self._commit_hicache_use(batch)\n"
            "            ret = batch_result\n"
            "        else:  # embedding or reward model\n",
        ),
    )

    # ---- Collector: logical use counters, separate from physical series ----
    metrics = src / "observability/metrics_collector.py"
    patch_file(
        metrics,
        (
            "        self.hicache_dropped_tokens = Counter(\n"
            "            name=\"sglang:hicache_dropped_tokens_total\",\n"
            "            documentation=\"The number of logical device KV tokens destroyed \"\n"
            "            \"without a host backup. The pool label is always kv; reason is \"\n"
            "            \"host_pressure for write-back failure, or \"\n"
            "            \"write_through_unbacked_eviction when \"\n"
            "            \"eager write-through did not complete before eviction.\",\n"
            "            labelnames=list(labels.keys()) + [\"reason\", \"pool\"],\n"
            "        )\n"
            "\n"
            "    def increment_eviction_num_tokens(self, num_tokens: int) -> None:\n",
            "        self.hicache_dropped_tokens = Counter(\n"
            "            name=\"sglang:hicache_dropped_tokens_total\",\n"
            "            documentation=\"The number of logical device KV tokens destroyed \"\n"
            "            \"without a host backup. The pool label is always kv; reason is \"\n"
            "            \"host_pressure for write-back failure, or \"\n"
            "            \"write_through_unbacked_eviction when \"\n"
            "            \"eager write-through did not complete before eviction.\",\n"
            "            labelnames=list(labels.keys()) + [\"reason\", \"pool\"],\n"
            "        )\n"
            "\n"
            "        # Actual HiCache use (patch 72): logical units credited once per\n"
            "        # request after its first target prompt forward. These never\n"
            "        # replace or derive from the physical byte/transfer series above.\n"
            "        self.hicache_request_outcome = Counter(\n"
            "            name=\"sglang:hicache_request_outcome_total\",\n"
            "            documentation=\"Requests that reached their first target \"\n"
            "            \"prompt forward, by the deepest source of the adopted cache \"\n"
            "            \"state they actually consumed: disk, then host, then gpu, \"\n"
            "            \"else miss. Lookup, staging, acknowledgment and physical \"\n"
            "            \"transfer alone never credit. Summed over outcome this is \"\n"
            "            \"the logical requests that reached first prefill.\",\n"
            "            labelnames=list(labels.keys()) + [\"outcome\"],\n"
            "        )\n"
            "        self.hicache_used_full_tokens = Counter(\n"
            "            name=\"sglang:hicache_used_full_tokens_total\",\n"
            "            documentation=\"Logical FULL KV prompt tokens adopted from \"\n"
            "            \"cache and consumed by a request's first target prompt \"\n"
            "            \"forward, by source. Not bytes, files, transfers or staging \"\n"
            "            \"slots; physical movement is in load_back_*/hicache_backup_*.\",\n"
            "            labelnames=list(labels.keys()) + [\"source\"],\n"
            "        )\n"
            "        self.hicache_used_mamba_checkpoints = Counter(\n"
            "            name=\"sglang:hicache_used_mamba_checkpoints_total\",\n"
            "            documentation=\"Logical Mamba recurrent checkpoints adopted \"\n"
            "            \"from cache and consumed by a request's first target prompt \"\n"
            "            \"forward, by source. One checkpoint is one request-level \"\n"
            "            \"recurrent state, not one layer copy or one transfer.\",\n"
            "            labelnames=list(labels.keys()) + [\"source\"],\n"
            "        )\n"
            "        self.hicache_used_qsa_pages = Counter(\n"
            "            name=\"sglang:hicache_used_qsa_pages_total\",\n"
            "            documentation=\"Logical QSA indexer sidecar pages consumed by \"\n"
            "            \"a request's first target prompt forward, by source and \"\n"
            "            \"co_restore. co_restore=true means the page was restored \"\n"
            "            \"with its FULL anchor from host or disk; false means the \"\n"
            "            \"anchor page was already device-resident. Not a transfer \"\n"
            "            \"count or a byte total.\",\n"
            "            labelnames=list(labels.keys()) + [\"source\", \"co_restore\"],\n"
            "        )\n"
            "\n"
            "    def increment_eviction_num_tokens(self, num_tokens: int) -> None:\n",
        ),
        (
            "    def increment_dropped_tokens(self, num_tokens: int, reason: str, pool: str) -> None:\n"
            "        self.hicache_dropped_tokens.labels(**self.labels, reason=reason, pool=pool).inc(\n"
            "            num_tokens\n"
            "        )\n"
            "\n"
            "\n"
            "class EncoderMetricsCollector(_StatLoggerDIMixin):\n",
            "    def increment_dropped_tokens(self, num_tokens: int, reason: str, pool: str) -> None:\n"
            "        self.hicache_dropped_tokens.labels(**self.labels, reason=reason, pool=pool).inc(\n"
            "            num_tokens\n"
            "        )\n"
            "\n"
            "    def increment_hicache_request_outcome(self, outcome: str) -> None:\n"
            "        self.hicache_request_outcome.labels(**self.labels, outcome=outcome).inc(1)\n"
            "\n"
            "    def increment_hicache_used_full_tokens(\n"
            "        self, num_tokens: int, source: str\n"
            "    ) -> None:\n"
            "        if num_tokens > 0:\n"
            "            self.hicache_used_full_tokens.labels(\n"
            "                **self.labels, source=source\n"
            "            ).inc(num_tokens)\n"
            "\n"
            "    def increment_hicache_used_mamba_checkpoints(\n"
            "        self, num_checkpoints: int, source: str\n"
            "    ) -> None:\n"
            "        if num_checkpoints > 0:\n"
            "            self.hicache_used_mamba_checkpoints.labels(\n"
            "                **self.labels, source=source\n"
            "            ).inc(num_checkpoints)\n"
            "\n"
            "    def increment_hicache_used_qsa_pages(\n"
            "        self, num_pages: int, source: str, co_restore: bool\n"
            "    ) -> None:\n"
            "        if num_pages > 0:\n"
            "            self.hicache_used_qsa_pages.labels(\n"
            "                **self.labels,\n"
            "                source=source,\n"
            "                co_restore=\"true\" if co_restore else \"false\",\n"
            "            ).inc(num_pages)\n"
            "\n"
            "\n"
            "class EncoderMetricsCollector(_StatLoggerDIMixin):\n",
        ),
    )


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
    import os

    profile = os.environ.get("SGLANG_BACKPORT_PROFILE", "production")
    if profile == "hicache-trial":
        patch_trial(root)
        print("hicache-actual-use: trial accounting applied")
    else:
        patch_production(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
