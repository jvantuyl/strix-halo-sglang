#!/usr/bin/env python3
"""Buffer-only file HiCache: budgeted page-aligned windows both directions.

Trial-only (``SGLANG_BACKPORT_PROFILE=hicache-trial``).  Production images
keep the pin's single-span staging; this script asserts that when the profile
is production, so a mis-gated Dockerfile step fails the build instead of
silently changing serving.

At the pin the buffer-mode pipeline stages a whole write intent or a whole
storage hit in one host span, so any span larger than the transient arena is
permanently dropped (backup) or can never stage (restore).  This patch:

* adds one aggregate staging budget over every unique host backing the
  buffer-mode stack owns (idle pools, KV staging, SWA/recurrent/sidecar
  auxiliary staging), planned and reserved from the rounded capacity before
  the first host pool pins memory, with refusal of an over-budget
  configuration before any pin and separate actual-pinned (allocated,
  current, peak) and bounded pageable-scratch readback;
* reads and writes file pages through the pool's contiguous page segments
  (or one bounded pageable scratch page for layouts without them), so the
  file backend no longer allocates unaccounted pinned dummy KV, indexer or
  recurrent pages outside that ledger; a segmented write retries a short
  positive count with the unwritten tail, and zero progress, an invalid
  count or an I/O error fails the page before its rename and commit;
* streams a write intent larger than the write window through page-aligned
  batches: one D2H launch, one storage write and one staging free per batch,
  the source pinned for the whole chain, each batch's beliefs published only
  at its own storage ack, auxiliary state written with the final batch and
  the final batch's KV belief withheld when that write is incomplete;
* streams a restore larger than the read window through page-aligned windows
  driven by the existing prefetch and load ack machinery: fetch window,
  H2D the window, free its staging at the fill ack, repeat, then publish with
  one insert and credit only at the final copy ack;
* frees every window, lease and request slot on a missing component, partial
  I/O or cancellation, publishing and crediting nothing; an abort while a
  window's H2D is still in flight settles request admission but retains the
  copy-owned host source, device destination/sidecars and lease until the
  late fill ack drains them exactly once (cleanup only: it never launches,
  stages, publishes or credits the aborted restore);
* exposes the budget through the trial scheduler stats/Prometheus gauges.

Usage: python3 patch_hicache_stream.py [sglang-root]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def patch_file(path: Path, *replacements: tuple[str, str]) -> None:
    text = path.read_text()
    for old, new in replacements:
        if old not in text:
            raise SystemExit(f"anchor not found in {path}:\n{old[:400]}")
        if text.count(old) != 1:
            raise SystemExit(f"anchor is not unique in {path}:\n{old[:400]}")
        text = text.replace(old, new, 1)
    path.write_text(text)


def insert_before(path: Path, anchor: str, body: str) -> None:
    text = path.read_text()
    if anchor not in text:
        raise SystemExit(f"insert anchor not found in {path}:\n{anchor[:400]}")
    if text.count(anchor) != 1:
        raise SystemExit(f"anchor is not unique in {path}:\n{anchor[:400]}")
    path.write_text(text.replace(anchor, body + anchor, 1))


def patch_production(root: Path) -> None:
    """Assert the production guards are intact; change nothing."""
    src = root / "python/sglang/srt"
    pipeline = src / "mem_cache/buffer_mode/pipeline.py"
    cache = src / "mem_cache/unified_radix_cache.py"
    metrics = src / "observability/metrics_collector.py"
    text = pipeline.read_text()
    for marker in (
        "BufferStagingBudget",
        "streamed_backups",
        "streamed_restores",
        "HICACHE_STAGING_BUDGET_ENV",
    ):
        if marker in text:
            raise SystemExit(f"trial streaming helper leaked into production: {pipeline}")
    cache_text = cache.read_text()
    for marker in ("start_streamed_restore", "has_streamed_restore", "_streamed"):
        if marker in cache_text:
            raise SystemExit(f"trial streaming hook leaked into production: {cache}")
    if "hicache_staging" in metrics.read_text():
        raise SystemExit(f"trial staging gauges leaked into production: {metrics}")
    expected = "            supported = {ComponentType.FULL, ComponentType.SWA}"
    if expected not in cache_text:
        raise SystemExit(
            "production buffer-only fence changed unexpectedly in " f"{cache}"
        )
    if "ComponentType.MAMBA}" in cache_text:
        raise SystemExit(f"production tree unexpectedly admits Mamba: {cache}")
    scheduler = src / "managers/scheduler.py"
    sched = scheduler.read_text()
    if "and not self.enable_hierarchical_cache and not self.enable_hisparse" not in sched:
        raise SystemExit(f"production fsched guard changed unexpectedly: {scheduler}")
    if "_fsched_staged_eligible" in sched or "_fsched_hicache_trial_allowed" in sched:
        raise SystemExit(f"trial fsched hook leaked into production: {scheduler}")
    # Trial-only pre-pin plan and page-segment I/O must not reach production.
    for path, marker in (
        (src / "mem_cache/pool_host/base.py", "BufferBackingPlan"),
        (src / "mem_cache/pool_host/base.py", "page_contiguous_segments"),
        (src / "mem_cache/pool_host/mha.py", "page_contiguous_segments"),
        (src / "mem_cache/pool_host/mamba.py", "page_contiguous_segments"),
        (src / "mem_cache/pool_host/qsa.py", "plan_host_backing"),
        (src / "mem_cache/hicache_storage.py", "batch_get_segments"),
        (src / "managers/cache_controller.py", "batch_get_segments"),
        (
            src / "mem_cache/hybrid_cache/hybrid_pool_assembler.py",
            "plan_buffer_backing",
        ),
    ):
        if not path.is_file():
            # qsa.py is trial-only in this image; production never writes it.
            continue
        if marker in path.read_text():
            raise SystemExit(f"trial staging helper leaked into production: {path}")
    # Trial-only file-eviction telemetry (patch 67) must not reach production.
    for path, marker in (
        (src / "mem_cache/storage/file/lru_file_evictor.py", "FileEvictionSnapshot"),
        (src / "mem_cache/storage/file/lru_file_evictor.py", "eviction_snapshot"),
        (src / "mem_cache/hicache_storage.py", "eviction_snapshot"),
        (src / "observability/metrics_collector.py", "hicache_file_evicted"),
    ):
        if marker in path.read_text():
            raise SystemExit(f"trial eviction telemetry leaked into production: {path}")
    print("hicache-stream: production profile guards intact; no windowing applied")


# ---------------------------------------------------------------------------
# pipeline.py
# ---------------------------------------------------------------------------
PIPELINE_IMPORTS_OLD = """import logging
from array import array
from collections import deque
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HICACHE_WRITE_STAGING_POOL_FRACTION
"""

PIPELINE_IMPORTS_NEW = """import logging
import os
from array import array
from collections import deque
from typing import TYPE_CHECKING, NamedTuple, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import (
    HICACHE_WRITE_STAGING_POOL_FRACTION,
    PrefetchOperation,
)
"""

BUDGET_BODY = '''logger = logging.getLogger(__name__)

# ---- aggregate buffer-mode staging budget (trial patch 67) ----
#
# One byte budget over every unique host backing the buffer-mode stack owns:
# idle pools, per-window KV staging and auxiliary (SWA/recurrent/sidecar)
# staging, including the recurrent state.  ``limit_bytes == 0`` keeps the
# pin's behavior (no cap) but the high-water readback stays available.
HICACHE_STAGING_BUDGET_ENV = "SGLANG_HICACHE_STAGING_BUDGET_BYTES"

# Synthetic ack ids live far below every node / operation id so a windowed
# transfer can never collide with a real ack in the same tables.
STREAM_WRITE_ACK_BASE = -(1 << 48)
STREAM_LOAD_ACK_BASE = -(1 << 40)


def _staging_budget_limit_bytes() -> int:
    raw = os.environ.get(HICACHE_STAGING_BUDGET_ENV, "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Ignoring %s=%r: expected an integer byte limit",
            HICACHE_STAGING_BUDGET_ENV,
            raw,
        )
        return 0


class BufferStagingBudgetExceeded(RuntimeError):
    """The configured aggregate staging backing exceeds its budget."""


def _pinned_backing_bytes(host_pool) -> int:
    """Pinned bytes one host pool really allocates, idle slots included.

    ``pinned_backing_bytes`` is exact where the rounded token capacity does
    not describe the allocation (page-pool layouts); the default formula is
    the same one every ``HostKVCache`` sizes itself with.
    """
    exact = getattr(host_pool, "pinned_backing_bytes", None)
    if exact is not None:
        return max(0, int(exact() if callable(exact) else exact))
    size = int(getattr(host_pool, "size", 0) or 0)
    per_token = int(getattr(host_pool, "size_per_token", 0) or 0)
    return max(0, size * per_token)


class BufferBackingPlan(NamedTuple):
    """Pre-pin backing plan for the buffer-mode stack.

    ``pools`` are ``(pool name, rounded pinned bytes)`` in registration
    order; ``kv_page_bytes`` is the KV page size the lease arithmetic uses.
    """

    pools: list
    kv_page_bytes: int


class BufferStagingBudget:
    """Aggregate pinned backing cap plus lease/scratch readback.

    The pinned figure is the *actual unique backing* every registered pool
    allocates, idle or active.  ``from_plan`` reserves the rounded plan
    before the first pool pins memory, so an over-budget configuration is
    refused without allocating anything; ``register`` then verifies each
    real pool against its reservation.  Staging leases track use of that
    same backing and are reported separately from the pinned bytes, and
    bounded pageable I/O scratch is counted apart from both.
    """

    def __init__(self, limit_bytes: int, kv_page_bytes: int):
        self.limit_bytes = max(0, int(limit_bytes))
        self.kv_page_bytes = max(1, int(kv_page_bytes))
        self._planned: dict[str, int] = {}
        self._backing: dict[str, int] = {}
        self._backing_objects: dict[int, str] = {}
        self._scratch: dict[str, int] = {}
        self.reserved_bytes = 0
        self.backing_bytes = 0
        self.pinned_allocated_bytes = 0
        self.pinned_current_bytes = 0
        self.pinned_peak_bytes = 0
        self.scratch_reserved_bytes = 0
        self.scratch_live_bytes = 0
        self.scratch_peak_bytes = 0
        self.leased_bytes = 0
        self.peak_leased_bytes = 0
        self.windows_write = 0
        self.windows_read = 0
        self.refusals = 0

    @classmethod
    def from_plan(
        cls, plan: BufferBackingPlan, limit_bytes: int
    ) -> "BufferStagingBudget":
        """Reserve the rounded backing, then refuse over-budget configs.

        Runs before the first host pool pins memory: no pool exists yet, so
        raising here cannot have allocated any HiCache backing.
        """
        budget = cls(limit_bytes=limit_bytes, kv_page_bytes=plan.kv_page_bytes)
        for name, nbytes in plan.pools:
            budget.reserve(name, nbytes)
        budget.enforce()
        return budget

    def reserve(self, name, nbytes: int) -> None:
        """Book the rounded bytes one planned pool is about to pin."""
        name = str(name)
        nbytes = max(0, int(nbytes))
        if name in self._planned or name in self._backing:
            return
        self._planned[name] = nbytes
        self.reserved_bytes += nbytes
        self._add_pinned(nbytes)

    def register(self, name, host_pool) -> None:
        """Verify a reserved pool's real backing (or count it post-pin)."""
        key = id(host_pool)
        name = str(name)
        if key in self._backing_objects or name in self._backing:
            return
        nbytes = _pinned_backing_bytes(host_pool)
        planned = self._planned.get(name)
        if planned is not None and planned != nbytes:
            raise BufferStagingBudgetExceeded(
                f"HiCache staging plan for pool {name} reserved {planned} "
                f"bytes but the pool pinned {nbytes}"
            )
        if self.limit_bytes:
            # Either the plan is replaced by its verified size or a pool that
            # was never planned is counted here; refuse before mutating.
            total = (
                self.backing_bytes
                + self.reserved_bytes
                - (planned or 0)
                + nbytes
            )
            if total > self.limit_bytes:
                raise BufferStagingBudgetExceeded(
                    f"HiCache buffer-mode host backing {total} bytes exceeds "
                    f"{HICACHE_STAGING_BUDGET_ENV}={self.limit_bytes} "
                    f"({self.describe()})"
                )
        self._backing_objects[key] = name
        if planned is not None:
            self._planned.pop(name)
            self.reserved_bytes -= planned
            self.pinned_allocated_bytes -= planned
            self.pinned_current_bytes -= planned
        self._backing[name] = nbytes
        self.backing_bytes += nbytes
        self._add_pinned(nbytes)

    def _add_pinned(self, nbytes: int) -> None:
        nbytes = max(0, int(nbytes))
        self.pinned_allocated_bytes += nbytes
        self.pinned_current_bytes += nbytes
        self.pinned_peak_bytes = max(
            self.pinned_peak_bytes, self.pinned_current_bytes
        )

    def register_scratch(self, name, nbytes: int) -> None:
        """Book the bounded pageable scratch page a pool may need."""
        name = str(name)
        nbytes = max(0, int(nbytes))
        if name in self._scratch or nbytes <= 0:
            return
        self._scratch[name] = nbytes
        self.scratch_reserved_bytes += nbytes

    def note_scratch_live(self, delta: int) -> None:
        self.scratch_live_bytes = max(0, self.scratch_live_bytes + int(delta))
        self.scratch_peak_bytes = max(self.scratch_peak_bytes, self.scratch_live_bytes)

    def can_lease(self, nbytes: int) -> bool:
        if nbytes <= 0:
            return True
        if not self.limit_bytes:
            return True
        return self.leased_bytes + int(nbytes) <= self.limit_bytes

    def lease(self, nbytes: int, direction: str) -> bool:
        if not self.can_lease(nbytes):
            self.refusals += 1
            logger.warning(
                "HiCache staging budget refused a %s lease: leased=%d "
                "want=%d limit=%d backing=%d",
                direction,
                self.leased_bytes,
                nbytes,
                self.limit_bytes,
                self.backing_bytes,
            )
            return False
        self.leased_bytes += max(0, int(nbytes))
        self.peak_leased_bytes = max(self.peak_leased_bytes, self.leased_bytes)
        return True

    def release(self, nbytes: int) -> None:
        self.leased_bytes = max(0, self.leased_bytes - max(0, int(nbytes)))

    def enforce(self) -> None:
        """Refuse when the pinned backing (reserved or real) exceeds the cap."""
        if not self.limit_bytes:
            return
        total = self.backing_bytes + self.reserved_bytes
        if total > self.limit_bytes:
            raise BufferStagingBudgetExceeded(
                "HiCache buffer-mode host backing "
                f"{total} bytes exceeds "
                f"{HICACHE_STAGING_BUDGET_ENV}={self.limit_bytes} "
                f"({self.describe()})"
            )

    def snapshot(self) -> dict:
        return {
            "limit_bytes": self.limit_bytes,
            "backing_bytes": self.backing_bytes,
            "reserved_bytes": self.reserved_bytes,
            "pinned_allocated_bytes": self.pinned_allocated_bytes,
            "pinned_current_bytes": self.pinned_current_bytes,
            "pinned_peak_bytes": self.pinned_peak_bytes,
            "scratch_reserved_bytes": self.scratch_reserved_bytes,
            "scratch_live_bytes": self.scratch_live_bytes,
            "scratch_peak_bytes": self.scratch_peak_bytes,
            # Lease peak, not pinned bytes: a lease reuses registered backing.
            "high_water_bytes": self.peak_leased_bytes,
            "leased_bytes": self.leased_bytes,
            "windows_write": self.windows_write,
            "windows_read": self.windows_read,
            "refusals": self.refusals,
            "pools": {**self._planned, **self._backing},
        }

    def describe(self) -> str:
        parts = [f"{name}={nbytes}" for name, nbytes in sorted(self._backing.items())]
        parts.extend(
            f"planned:{name}={nbytes}" for name, nbytes in sorted(self._planned.items())
        )
        return ", ".join(parts)
'''

INTENT_OLD = """    snapshot: BufferBackupSnapshot


class _UnifiedBufferBackupEntry(msgspec.Struct):"""

INTENT_NEW = """    snapshot: BufferBackupSnapshot
    # >0: this intent streams through page-aligned batches of this many KV
    # pages (0 = one launch, the pin's path).
    stream_pages: int = 0


class _UnifiedBufferBackupEntry(msgspec.Struct):"""

ENTRY_OLD = """    intent: _UnifiedBackupIntent
    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    lock_params: DecLockRefParams
    keys_by_pool: Optional[dict[str, list[str]]] = None
    storage_xfers: Optional[list[PoolTransfer]] = None
"""

ENTRY_NEW = """    intent: _UnifiedBackupIntent
    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    lock_params: Optional[DecLockRefParams]
    keys_by_pool: Optional[dict[str, list[str]]] = None
    storage_xfers: Optional[list[PoolTransfer]] = None
    # Set only on a window of a streamed backup: (first page, page count),
    # the window's budget lease and its synthetic ack id.  The source pin is
    # held once by the stream group, not per window.
    stream_batch: Optional[tuple[int, int]] = None
    stream_lease: int = 0
    stream_ack: Optional[int] = None
"""

STAGED_OLD = """    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    hash_values: list[str]
    operation_id: int


class _OngoingBufferLoadBack(msgspec.Struct):"""

STAGED_NEW = """    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    hash_values: list[str]
    operation_id: int
    # Set only for a streamed restore: the device KV windows already copied
    # from storage (one per window, freed on drop/abort), the derived sidecar
    # device slices copied with them, and the auxiliary staging lease that
    # lives until the final admission copy ack.
    device_indices: Optional[torch.Tensor] = None
    device_aux: Optional[list[tuple[PoolName, torch.Tensor]]] = None
    stream_lease: int = 0


class _OngoingBufferLoadBack(msgspec.Struct):"""

ONGOING_OLD = """    hash_values: list[str]
    aux_device_releases: list[tuple[PoolName, torch.Tensor]]


class _AnchorLock(msgspec.Struct):"""

ONGOING_NEW = """    hash_values: list[str]
    aux_device_releases: list[tuple[PoolName, torch.Tensor]]
    lease_bytes: int = 0


class _AnchorLock(msgspec.Struct):"""

STREAM_STRUCTS = '''class _StreamedBackupBatch(msgspec.Struct):
    """One launched window of a streamed backup."""

    first_page: int
    pages: int
    ack_id: int
    lease: int


class _StreamedBackup(msgspec.Struct):
    """A write intent larger than the write window, split into batches.

    ``device_value`` snapshots the node's device rows at launch and the
    source pin (``lock_params``) keeps them alive for the whole chain.  At
    most one batch is in flight, so the arena holds one window.
    """

    snapshot: BufferBackupSnapshot
    device_value: torch.Tensor
    comp_xfers: dict[ComponentType, list[PoolTransfer]]
    ranges: list[tuple[int, int]]
    next_range: int
    lock_params: DecLockRefParams
    batch: Optional[_StreamedBackupBatch]
    charge_intent: object


class _StreamedRestore(msgspec.Struct):
    """A storage hit larger than the read window, restored window by window.

    Phases: ``fetch`` (one prefetch op in flight for the current window),
    ``consume`` (fetched, waiting for device slots), ``load`` (window H2D
    queued, waiting for its fill ack), ``ready`` (all windows device-resident
    and parked as a staged prefetch), ``failed``.
    """

    request: CacheRequestHandle
    operation: object
    key_tokens: array
    extra_key: Optional[str]
    cache_salt: Optional[str]
    is_bigram: bool
    matched_len: int
    num_tokens: int
    hash_values: list[str]
    prefix_keys: Optional[list[str]]
    last_hash: Optional[str]
    all_hash_values: Optional[list[str]]
    storage_start: int
    ranges: list[tuple[int, int]]
    sidecar_kv: list[tuple[PoolName, PoolHitPolicy]]
    sidecar_other: list[PoolTransfer]
    next_range: int
    phase: str
    inflight: bool
    host_indices: Optional[torch.Tensor]
    fetch_hashes: list[str]
    fetch_aux: list[PoolTransfer]
    window_tokens: int
    prefetch_tokens: int
    lease_bytes: int
    aux_staging: list[PoolTransfer]
    aux_lease: int
    windows: list[torch.Tensor]
    aux_device: list[tuple[PoolName, torch.Tensor]]
    load_ack: int
    # The previous window's H2D completed but the next window's staging did
    # not fit yet; the next progress tick retries it instead of settling.
    deferred: bool = False
    # Consecutive deferred progress ticks (throttles the retry diagnostic).
    deferred_ticks: int = 0
    # Progress ticks seen by this state (throttles the stall diagnostic).
    ticks: int = 0


class _AnchorLock(msgspec.Struct):'''

INIT_OLD = """        self.reset()

    # Arbitrary: a deferral means the admission budget and the allocator disagree"""

INIT_NEW = """        self.staging_budget = self._build_staging_budget()
        self.reset()

    def _build_staging_budget(self) -> BufferStagingBudget:
        \"\"\"Adopt the pre-pin plan, verify it and count pageable scratch.

        The pool assembler reserves the rounded backing from its plan before
        the first host pool pins memory; here each real pool is verified
        against its reservation, any pool outside the plan is counted, and
        the bounded pageable I/O scratch a fallback layout needs is booked.
        Idle pools, the recurrent slot and auxiliary staging all count.
        \"\"\"
        host = self._cache.cache_controller.mem_pool_host
        kv_entry = host.entry_map[PoolName.KV]
        budget = getattr(self._cache, "_trial_staging_budget", None)
        if budget is None:
            budget = BufferStagingBudget(
                limit_bytes=_staging_budget_limit_bytes(),
                kv_page_bytes=max(
                    1,
                    int(kv_entry.host_pool.page_size)
                    * int(kv_entry.host_pool.size_per_token),
                ),
            )
        for name, entry in host.entry_map.items():
            budget.register(name, entry.host_pool)
            segments_of = getattr(
                entry.host_pool, "page_contiguous_segments", None
            )
            if segments_of is None or segments_of(0) is None:
                budget.register_scratch(
                    name,
                    max(
                        1,
                        int(entry.host_pool.page_size)
                        * int(entry.host_pool.size_per_token),
                    ),
                )
        budget.enforce()
        cc = self._cache.cache_controller
        cc.staging_budget = budget
        backend = getattr(cc, "storage_backend", None)
        if backend is not None:
            backend.staging_budget = budget
        logger.info(
            "HiCache staging budget: limit=%d pinned=%d (peak %d) scratch=%d (%s)",
            budget.limit_bytes,
            budget.pinned_current_bytes,
            budget.pinned_peak_bytes,
            budget.scratch_reserved_bytes,
            budget.describe(),
        )
        return budget

    # Arbitrary: a deferral means the admission budget and the allocator disagree"""

RESET_OLD = """        self.anchor_locks: dict[CacheRequestHandle, _AnchorLock] = {}
        self.anchor_locked_tokens_ = 0
        self._anchor_lock_cap_skips = 0
"""

RESET_NEW = """        self.anchor_locks: dict[CacheRequestHandle, _AnchorLock] = {}
        self.anchor_locked_tokens_ = 0
        self._anchor_lock_cap_skips = 0
        # Streamed (windowed) transfers, trial patch 67.  A write intent /
        # storage hit larger than its window lives here across acks; the
        # per-window entries above still own each batch's staging.
        self.streamed_backups: dict[NodeId, _StreamedBackup] = {}
        self.streamed_restores: dict[CacheRequestHandle, _StreamedRestore] = {}
        self._stream_load_acks: dict[int, _StreamedRestore] = {}
        self._stream_ack_counter = 0
        self._stream_load_counter = 0
"""

IDLE_OLD = """            or self.ongoing_write_through
            or self.ongoing_backup
        )
"""

IDLE_NEW = """            or self.ongoing_write_through
            or self.ongoing_backup
            or self.streamed_backups
            or self.streamed_restores
            or self._stream_load_acks
        )
"""

ENQUEUE_OLD = """        if not self._backup_parent_covered(state) or self._backup_oversize(
            snapshot.node_id, snapshot.hash_values, intent_tokens
        ):
            self._log_backup_dropped(intent_tokens)
            return

        intent = _UnifiedBackupIntent(snapshot=snapshot)
        self.pending_write_queue.append(intent)"""

ENQUEUE_NEW = """        stream_pages = self._backup_stream_pages(snapshot, intent_tokens)
        if not self._backup_parent_covered(state) or stream_pages is None:
            self._log_backup_dropped(intent_tokens)
            return

        intent = _UnifiedBackupIntent(snapshot=snapshot, stream_pages=stream_pages)
        self.pending_write_queue.append(intent)"""

STREAM_DUP_OLD = '''            state = states[snapshot.node_id]
            intent_tokens = len(snapshot.hash_values) * self._cache.page_size
            if not self._backup_parent_covered(state):
'''

STREAM_DUP_NEW = '''            state = states[snapshot.node_id]
            intent_tokens = len(snapshot.hash_values) * self._cache.page_size
            if snapshot.node_id in self.streamed_backups:
                # The running chain already owns this node's span: its
                # windows launch from their acks and the gate resumes a
                # stalled one, so a second intent for the same node is
                # already satisfied. Dropping it here also keeps the head
                # from waiting out the whole chain (its staging holds the
                # gate above the live cap) and then writing the span again.
                group = self.streamed_backups[snapshot.node_id]
                self.pending_write_queue.popleft()
                if group.charge_intent is not intent:
                    # The group charged its own intent's backlog at launch;
                    # a second intent's share is still counted.
                    self.write_backlog_tokens_ -= intent_tokens
                continue
            if not self._backup_parent_covered(state):
'''

FLUSH_OLD = """            device_value, comp_xfers = self._cache.tree_core.build_backup_spec(
                snapshot.node_id
            )
            sizing_xfers = self._build_aux_staging_transfers(
                snapshot.node_id, snapshot.hash_values, comp_xfers
            )
            if self._backup_oversize(
                snapshot.node_id,
                snapshot.hash_values,
                intent_tokens,
                sizing_xfers,
            ):
                # A permanently unstageable head must not block the queue.
                self.pending_write_queue.popleft()
                self.inflight_backup_node_ids.discard(snapshot.node_id)
                self.write_backlog_tokens_ -= intent_tokens
                self._log_backup_dropped(intent_tokens)
                continue
            if self._aux_budget_blocked(intent, sizing_xfers):
                # An aux pool lacks staging headroom: yield at the gate
                # instead of failing the alloc inside cc.write; acks free
                # aux staging, retry next round.
                break
            if not self._launch_backup_intent(intent, device_value, comp_xfers):
                # Pool full of in-flight staging and nothing reclaimable
                # (the tree never holds host values in buffer mode):
                # defer, head-of-line; pending acks will free slots.
                break
            self.pending_write_queue.popleft()"""

FLUSH_NEW = """            device_value, comp_xfers = self._cache.tree_core.build_backup_spec(
                snapshot.node_id
            )
            sizing_xfers = self._build_aux_staging_transfers(
                snapshot.node_id, snapshot.hash_values, comp_xfers
            )
            if intent.stream_pages:
                # A streamed intent was sized (window + aux tail) at
                # admission; its later windows launch from their acks.
                if not self._launch_streamed_backup(intent, device_value, comp_xfers):
                    if snapshot.node_id not in self.streamed_backups:
                        # The group finished unsuccessfully (an unstageable
                        # window, not temporary contention): drop this head
                        # instead of retrying an intent that can never stage.
                        self.pending_write_queue.popleft()
                        continue
                    break
                self.pending_write_queue.popleft()
                continue
            if self._backup_oversize(
                snapshot.node_id,
                snapshot.hash_values,
                intent_tokens,
                sizing_xfers,
            ):
                # A permanently unstageable head must not block the queue.
                self.pending_write_queue.popleft()
                self.inflight_backup_node_ids.discard(snapshot.node_id)
                self.write_backlog_tokens_ -= intent_tokens
                self._log_backup_dropped(intent_tokens)
                continue
            if self._aux_budget_blocked(intent, sizing_xfers):
                # An aux pool lacks staging headroom: yield at the gate
                # instead of failing the alloc inside cc.write; acks free
                # aux staging, retry next round.
                break
            if not self._launch_backup_intent(intent, device_value, comp_xfers):
                # Pool full of in-flight staging and nothing reclaimable
                # (the tree never holds host values in buffer mode):
                # defer, head-of-line; pending acks will free slots.
                break
            self.pending_write_queue.popleft()"""

FINISH_ACK_OLD = """        entry = self.ongoing_write_through.pop(ack_id)
        intent = entry.intent
        snapshot = intent.snapshot
        self._cache.dec_lock_ref(snapshot.node_id, entry.lock_params)
"""

FINISH_ACK_NEW = """        entry = self.ongoing_write_through.pop(ack_id)
        intent = entry.intent
        snapshot = intent.snapshot
        if entry.lock_params is not None:
            # A streamed batch rides the group's single source pin: the device
            # rows must stay alive until the last batch's D2H completes.
            self._cache.dec_lock_ref(snapshot.node_id, entry.lock_params)
"""

FLUSH_RESUME_OLD = '''    def flush_pending_writes(self) -> None:
        """Launch D2H transfers for admitted intents, head-of-line: device
        locks and staging slots are taken only here, when capacity allows."""
        if not self.pending_write_queue:
            return
'''

FLUSH_RESUME_NEW = '''    def _resume_stalled_streamed_backups(self) -> None:
        """Launch the next window of a streamed group that lost its retry.

        Each window launches from its predecessor's storage ack. If the host
        pools were busy at that moment, the ack leaves the group with no
        batch, no lease and no queue head, so nothing would ever launch its
        remaining windows: the tail of that node's span stays out of the
        store and `is_idle` (which waits on the group's source pin) never
        clears. The flush gate is the retry point.
        """
        for group in list(self.streamed_backups.values()):
            if group.batch is not None:
                continue
            if not self._launch_stream_batch(group):
                break

    def flush_pending_writes(self) -> None:
        """Launch D2H transfers for admitted intents, head-of-line: device
        locks and staging slots are taken only here, when capacity allows."""
        if self.streamed_backups:
            self._resume_stalled_streamed_backups()
        if not self.pending_write_queue:
            return
'''

STORAGE_ACK_OLD = """    def finish_storage_write_ack(self, operation_id: int) -> None:
        \"\"\"Storage write acked (rank-synced drain): free the entry's staging
        outright. Existence entries are added unconditionally
        (completed_tokens can diverge across ranks under backend failure) to
        keep admission decisions TP-deterministic. No-op for operations this
        pipeline does not own (e.g. acks for already-reset state).\"\"\"
        entry = self.ongoing_backup.pop(operation_id, None)
        if entry is None:
            return
"""

STORAGE_ACK_NEW = """    def finish_storage_write_ack(
        self, operation_id: int, completed_tokens: Optional[int] = None
    ) -> None:
        \"\"\"Storage write acked (rank-synced drain): free the entry's staging
        outright. Existence entries are added unconditionally
        (completed_tokens can diverge across ranks under backend failure) to
        keep admission decisions TP-deterministic. A streamed batch instead
        publishes only its own complete window and aborts the chain on a
        short write. No-op for operations this pipeline does not own (e.g.
        acks for already-reset state).\"\"\"
        entry = self.ongoing_backup.pop(operation_id, None)
        if entry is None:
            return
        if entry.stream_batch is not None:
            self._complete_stream_batch(entry, completed_tokens)
            return
"""

WRITE_METHODS = '''    # ---- streamed backup (intent larger than the write window) ----

    def _next_stream_ack(self) -> int:
        self._stream_ack_counter += 1
        return STREAM_WRITE_ACK_BASE - self._stream_ack_counter

    def _next_stream_load_ack(self) -> int:
        self._stream_load_counter += 1
        return STREAM_LOAD_ACK_BASE - self._stream_load_counter

    def _budget_window_pages(self) -> int:
        budget = self.staging_budget
        if not budget.limit_bytes:
            return 1 << 30
        free = max(0, budget.limit_bytes - budget.leased_bytes)
        return free // budget.kv_page_bytes

    def _write_window_pages(self) -> int:
        cc = self._cache.cache_controller
        page = self._cache.page_size
        pool_tokens = cc.mem_pool_host.size
        live_cap = max(
            int(HICACHE_WRITE_STAGING_POOL_FRACTION * pool_tokens),
            pool_tokens - cc.prefetch_tokens_occupied - pool_tokens // 10,
        )
        return min(max(0, live_cap // page), self._budget_window_pages())

    def _read_window_pages(self) -> int:
        cc = self._cache.cache_controller
        page = self._cache.page_size
        pool_pages = max(1, cc.mem_pool_host.size // page)
        # Keep one page of slack for the final window's auxiliary staging
        # headroom and any other in-flight fetch.
        return min(max(1, pool_pages - 1), self._budget_window_pages())

    @staticmethod
    def _plan_ranges(pages: int, window: int, aux_pages: int) -> Optional[list]:
        """Page-aligned windows; the last one carries the auxiliary tail.

        Every window is at most ``window`` pages and the final window is at
        least ``aux_pages`` so the trailing-state keys line up with it.
        """
        if window <= 0 or pages <= 0:
            return None
        if aux_pages > window:
            return None
        ranges = [(i, min(i + window, pages)) for i in range(0, pages, window)]
        if len(ranges) > 1 and ranges[-1][1] - ranges[-1][0] < aux_pages:
            last_start = ranges[-1][1] - aux_pages
            if last_start <= ranges[-2][0]:
                return None
            ranges[-2] = (ranges[-2][0], last_start)
            ranges[-1] = (last_start, ranges[-1][1])
        return ranges

    def _backup_stream_pages(
        self, snapshot: BufferBackupSnapshot, intent_tokens: int
    ) -> Optional[int]:
        """0 = one launch, >0 = stream in windows, None = drop as oversize."""
        page = self._cache.page_size
        pages = len(snapshot.hash_values)
        aux = self._build_aux_staging_transfers(snapshot.node_id, snapshot.hash_values)
        # A pool that cannot hold its trailing window can never stage this
        # node, streamed or not: keep the pin's drop.
        if self._backup_oversize(snapshot.node_id, snapshot.hash_values, 0, aux):
            return None
        window = self._write_window_pages()
        if pages <= window:
            if intent_tokens > self._cache.cache_controller.mem_pool_host.size:
                return None
            return 0
        if window <= 0:
            return None
        cc = self._cache.cache_controller
        aux_pages = 0
        for t in aux:
            entry = cc.mem_pool_host.entry_map.get(t.name)
            if entry is None:
                continue
            aux_pages = max(
                aux_pages,
                (len(t.keys) * entry.host_pool.page_size) // page,
            )
        if self._plan_ranges(pages, window, aux_pages) is None:
            return None
        return window

    def _launch_streamed_backup(
        self,
        intent: _UnifiedBackupIntent,
        device_value: torch.Tensor,
        comp_xfers: dict[ComponentType, list[PoolTransfer]],
    ) -> bool:
        """Start (or resume) the batch chain for an admitted oversize intent."""
        cache = self._cache
        snapshot = intent.snapshot
        page = cache.page_size
        pages = len(snapshot.hash_values)
        cc = cache.cache_controller
        # A window that could not take staging keeps its group and its source
        # pin; the flush gate retries the same head next tick. Never build a
        # second group for one node (that would leak the first lock ref).
        existing = self.streamed_backups.get(snapshot.node_id)
        if existing is not None:
            return self._launch_stream_batch(existing)
        aux_pages = 0
        for xfers in comp_xfers.values():
            for t in xfers:
                entry = cc.mem_pool_host.entry_map.get(t.name)
                if entry is None:
                    continue
                aux_pages = max(
                    aux_pages,
                    (len(t.device_indices) // entry.host_pool.page_size)
                    * entry.host_pool.page_size
                    // page,
                )
        ranges = self._plan_ranges(pages, intent.stream_pages, aux_pages)
        if ranges is None:
            self._log_backup_dropped(pages * page)
            return False
        group = _StreamedBackup(
            snapshot=snapshot,
            device_value=device_value,
            comp_xfers=comp_xfers,
            ranges=ranges,
            next_range=0,
            lock_params=cache.inc_lock_ref(snapshot.node_id).to_dec_params(),
            batch=None,
            charge_intent=intent,
        )
        self.streamed_backups[snapshot.node_id] = group
        self.write_backlog_tokens_ -= pages * page
        return self._launch_stream_batch(group)

    def _launch_stream_batch(self, group: _StreamedBackup) -> bool:
        """Launch the next page-aligned batch: lease, D2H, storage at ack."""
        cache = self._cache
        cc = cache.cache_controller
        snapshot = group.snapshot
        page = cache.page_size
        node_id = snapshot.node_id
        if group.batch is not None:
            # One window per group in flight: its storage ack (or the flush
            # gate) launches the next. A second intent queued for the same
            # node must not stage a window beside the in-flight one.
            return True
        if group.next_range >= len(group.ranges):
            return self._finish_stream_group(group, True)
        first, end = group.ranges[group.next_range]
        pages = end - first
        lease = pages * self.staging_budget.kv_page_bytes
        if not self.staging_budget.lease(lease, "write"):
            return self._finish_stream_group(group, False, "budget")
        device_slice = group.device_value[first * page : end * page]
        final = end == len(snapshot.hash_values)
        comps = group.comp_xfers if final else {}
        aux = [x for xfers in comps.values() for x in xfers]
        # Sidecars ride every batch (their pages are KV-derived); component
        # state (recurrent/SWA) attaches to the batch holding the tail.
        aux.extend(cache._build_backup_sidecar(device_slice, comps))
        ack_id = self._next_stream_ack()
        host_indices = cc.write(
            device_slice,
            node_id=ack_id,
            extra_pools=aux or None,
        )
        if host_indices is None:
            # Another write's staging is still in flight (or a parked
            # prefetch holds the pool): yield head-of-line and retry from the
            # next flush gate. Aborting here would drop a stageable span.
            self.staging_budget.release(lease)
            availability = {}
            for pool_name, entry in cc.mem_pool_host.entry_map.items():
                try:
                    availability[str(pool_name)] = int(
                        entry.host_pool.available_size()
                    )
                except Exception:
                    continue
            logger.debug(
                "HiCache streamed batch staging deferred node=%s window=%d/%d "
                "pages=%d final=%s aux=%s available=%s",
                node_id,
                group.next_range,
                len(group.ranges),
                pages,
                final,
                [str(t.name) for t in aux],
                availability,
            )
            return False
        window_hashes = list(snapshot.hash_values[first:end])
        prefix_keys = snapshot.prefix_keys
        if prefix_keys is not None:
            prefix_keys = list(prefix_keys) + list(snapshot.hash_values[:first])
        window_key = RadixKey(
            array("q", list(snapshot.key.token_ids[first * page : end * page])),
            extra_key=snapshot.key.extra_key,
            is_bigram=snapshot.key.is_bigram,
            cache_salt=snapshot.key.cache_salt,
        )
        batch_snapshot = BufferBackupSnapshot(
            node_id=node_id,
            parent_node_id=snapshot.parent_node_id,
            parent_is_root=snapshot.parent_is_root,
            parent_last_hash=snapshot.parent_last_hash,
            hash_values=window_hashes,
            key=window_key,
            prefix_keys=prefix_keys,
        )
        group.batch = _StreamedBackupBatch(
            first_page=first, pages=pages, ack_id=ack_id, lease=lease
        )
        group.next_range += 1
        _track_content_refs(self.inflight_backup_hashes, window_hashes)
        self.ongoing_write_through[ack_id] = _UnifiedBufferBackupEntry(
            intent=_UnifiedBackupIntent(snapshot=batch_snapshot),
            host_indices=host_indices,
            aux_xfers=aux,
            lock_params=None,
            stream_batch=(first, pages),
            stream_lease=lease,
            stream_ack=ack_id,
        )
        self.write_staged_tokens_ += len(host_indices)
        return True

    def _complete_stream_batch(
        self, entry: _UnifiedBufferBackupEntry, completed_tokens: Optional[int]
    ) -> None:
        cache = self._cache
        snapshot = entry.intent.snapshot
        node_id = snapshot.node_id
        pages = entry.stream_batch[1]
        ok = completed_tokens is None or completed_tokens >= pages * cache.page_size
        if ok and entry.keys_by_pool:
            beliefs = cache.storage_existence_cache
            for pool, keys in entry.keys_by_pool.items():
                beliefs.add(pool, keys)
        self._free_staging_now(entry.host_indices, entry.aux_xfers)
        self.write_staged_tokens_ -= len(entry.host_indices)
        self.staging_budget.release(entry.stream_lease)
        if ok:
            self.staging_budget.windows_write += 1
        _untrack_content_refs(self.inflight_backup_hashes, snapshot.hash_values)
        group = self.streamed_backups.get(node_id)
        if group is None:
            return
        group.batch = None
        if not ok:
            self._finish_stream_group(group, False, "storage_transfer")
            return
        if group.next_range < len(group.ranges):
            self._launch_stream_batch(group)
        else:
            self._finish_stream_group(group, True)

    def _finish_stream_group(
        self, group: _StreamedBackup, ok: bool, reason: Optional[str] = None
    ) -> bool:
        cache = self._cache
        node_id = group.snapshot.node_id
        if group.lock_params is not None:
            cache.dec_lock_ref(node_id, group.lock_params)
            group.lock_params = None
        self.inflight_backup_node_ids.discard(node_id)
        self.streamed_backups.pop(node_id, None)
        if not ok:
            # Count the windows that will never be written, not zero: the
            # dropped-token metric is how a real run notices a short store.
            page = cache.page_size
            dropped = sum(end - first for first, end in group.ranges[group.next_range:])
            self._log_backup_dropped(dropped * page)
            logger.warning(
                "HiCache streamed backup aborted node=%s reason=%s pages=%d "
                "windows=%d",
                node_id,
                reason,
                len(group.snapshot.hash_values),
                len(group.ranges),
            )
        return ok

'''

RELEASE_HOLD_OLD = """        self._cache._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
        self._free_staging_now(staged.host_indices, staged.aux_xfers)
        self._cache.cache_controller.prefetch_tokens_occupied -= staged.occupied_tokens
        return True"""

RELEASE_HOLD_NEW = """        self._cache._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
        self._free_staging_now(staged.host_indices, staged.aux_xfers)
        if staged.device_indices is not None:
            self._release_streamed_device(staged)
        self._cache.cache_controller.prefetch_tokens_occupied -= staged.occupied_tokens
        return True

    def _release_streamed_device(self, staged: _StagedPrefetch) -> None:
        \"\"\"Free a streamed restore's pre-loaded device windows and lease.\"\"\"
        cache = self._cache
        cc = cache.cache_controller
        device = staged.device_indices
        if device is not None and device.numel() > 0:
            cache.token_to_kv_pool_allocator.free(device)
        for name, indices in staged.device_aux or ():
            entry = cc.mem_pool_host.entry_map.get(name)
            if entry is None or indices is None or indices.numel() == 0:
                continue
            # KV-derived sidecars share the KV slots freed above and are never
            # recorded here; a pool without a free hook (a derived QSA view)
            # cannot own independent slots, so never call an absent method.
            free_fn = entry.device_free_fn or getattr(entry.device_pool, "free", None)
            if free_fn is None:
                logger.warning(
                    "HiCache streamed restore cannot release %s slots (%d): "
                    "%s has no free hook",
                    name,
                    int(indices.numel()),
                    type(entry.device_pool).__name__,
                )
                continue
            free_fn(indices)
        if staged.stream_lease:
            self.staging_budget.release(staged.stream_lease)
            staged.stream_lease = 0
        staged.device_indices = None
        staged.device_aux = None"""

LOAD_BACK_OLD = """        # Evict-before-alloc (mirrors _load_back_transfers): the budget gate
        # counts evictable pages, but cc.load draws from free slots only.
        if cache.supports_swa():
            avail = cache.token_to_kv_pool_allocator.full_available_size()
        else:
            avail = cache.token_to_kv_pool_allocator.available_size()
        if avail < load_tokens:
            needed = load_tokens - avail
            cache.evict_for_alloc(EvictParams(num_tokens=needed))
            if cache.supports_swa():
                avail = cache.token_to_kv_pool_allocator.full_available_size()
            else:
                avail = cache.token_to_kv_pool_allocator.available_size()
            if avail < load_tokens:
                return self.defer_staged_admission(req, "full")

        load_back_id = -(f.operation_id) - 1
"""

LOAD_BACK_NEW = """        # A streamed restore already owns its device KV windows: they left
        # the free list at each window's fill, so the admission gate must not
        # count them again (and evicting for them would over-free).
        streamed_device = f.device_indices
        if streamed_device is not None:
            assert len(streamed_device) == load_tokens, (
                f"streamed span changed req={req.rid}: "
                f"staged={len(streamed_device)} plan={load_tokens}"
            )
        else:
            # Evict-before-alloc (mirrors _load_back_transfers): the budget
            # gate counts evictable pages, but cc.load draws from free slots
            # only.
            if cache.supports_swa():
                avail = cache.token_to_kv_pool_allocator.full_available_size()
            else:
                avail = cache.token_to_kv_pool_allocator.available_size()
            if avail < load_tokens:
                needed = load_tokens - avail
                cache.evict_for_alloc(EvictParams(num_tokens=needed))
                if cache.supports_swa():
                    avail = cache.token_to_kv_pool_allocator.full_available_size()
                else:
                    avail = cache.token_to_kv_pool_allocator.available_size()
                if avail < load_tokens:
                    return self.defer_staged_admission(req, "full")

        load_back_id = -(f.operation_id) - 1
"""

CC_LOAD_OLD = """        device_indices = cc.load(
            host_indices=f.host_indices[trim_tokens:],
            node_id=load_back_id,
            extra_pools=load_xfers or None,
        )
        for load_context in component_load_contexts:
            load_context.finalize_allocation(success=device_indices is not None)
        if device_indices is None:
            # load() allocates all pools atomically before queueing H2D, so the
            # staged host buffers remain reusable after either pool is short.
            return self.defer_staged_admission(req, "full_or_aux")
"""

CC_LOAD_NEW = """        if streamed_device is not None:
            # KV is already device-resident: this op only copies the final
            # auxiliary state (recurrent node copy + request slot, SWA window)
            # from its staged host slots.  The trim head is ours alone.
            if trim_tokens:
                self._release_streamed_trim(f, trim_tokens)
            kv_host = torch.empty(0, dtype=torch.int64)
        else:
            kv_host = f.host_indices[trim_tokens:]
        loaded_kv = cc.load(
            host_indices=kv_host,
            node_id=load_back_id,
            extra_pools=load_xfers or None,
        )
        for load_context in component_load_contexts:
            load_context.finalize_allocation(success=loaded_kv is not None)
        if loaded_kv is None:
            # load() allocates all pools atomically before queueing H2D, so the
            # staged host buffers remain reusable after either pool is short.
            return self.defer_staged_admission(req, "full_or_aux")
        device_indices = streamed_device if streamed_device is not None else loaded_kv
"""

ONGOING_REG_OLD = """        self.ongoing_buffer_load_back[load_back_id] = _OngoingBufferLoadBack(
            request=f.request,
            num_tokens=load_tokens,
            occupied_tokens=f.occupied_tokens,
            aux_xfers=f.aux_xfers,
            # The full staged bounce (not the trimmed H2D source): the ack
            # frees it whole, trimmed head included.
            host_indices=f.host_indices,
            hash_values=f.hash_values,
            aux_device_releases=aux_device_releases,
        )
"""

ONGOING_REG_NEW = """        stream_lease = f.stream_lease
        f.stream_lease = 0
        self.ongoing_buffer_load_back[load_back_id] = _OngoingBufferLoadBack(
            request=f.request,
            num_tokens=load_tokens,
            occupied_tokens=f.occupied_tokens,
            aux_xfers=f.aux_xfers,
            # The full staged bounce (not the trimmed H2D source): the ack
            # frees it whole, trimmed head included.  A streamed restore has
            # no KV bounce left; its auxiliary staging lives until this ack.
            host_indices=f.host_indices if streamed_device is None else kv_host,
            hash_values=f.hash_values,
            aux_device_releases=aux_device_releases,
            lease_bytes=stream_lease,
        )
"""

TRY_FINISH_OLD = """        f = self.ongoing_buffer_load_back.pop(ack_id, None)
        if f is None:
            return False
        cache = self._cache
        cc = cache.cache_controller

        # The H2D consumed the bounce buffers; free them outright.
        self._free_staging_now(f.host_indices, f.aux_xfers)
"""

TRY_FINISH_NEW = """        streamed = self._try_finish_stream_load(ack_id)
        if streamed is not None:
            return streamed
        f = self.ongoing_buffer_load_back.pop(ack_id, None)
        if f is None:
            return False
        cache = self._cache
        cc = cache.cache_controller

        # The H2D consumed the bounce buffers; free them outright.
        self._free_staging_now(f.host_indices, f.aux_xfers)
        if f.lease_bytes:
            self.staging_budget.release(f.lease_bytes)
"""

READ_METHODS = '''    # ---- streamed restore (storage hit larger than the read window) ----

    def has_streamed_restore(self, request: CacheRequestHandle) -> bool:
        return request in self.streamed_restores

    def active_streamed_restore(self, request: CacheRequestHandle):
        return self.streamed_restores.get(request)

    def is_streamed_restore_operation(self, operation) -> bool:
        # Marker on the op itself: a window's ACK can arrive after the state
        # was parked or aborted, and it must never reach the generic
        # single-span handler.
        return bool(getattr(operation, "streamed_window", False))

    def _stream_load_inflight(self, state: _StreamedRestore) -> bool:
        """True while this window's H2D still owns its buffers.

        ``load_ack`` is registered before the asynchronous copy and cleared
        when its fill ack pops the state, so an abort during ``phase="load"``
        must keep the host source, device destination/sidecars and staging
        leases until that ack fires.
        """
        return (
            state.load_ack != 0
            and self._stream_load_acks.get(state.load_ack) is state
        )

    def release_stream_window_prefix(self, operation) -> None:
        """Free an aborted window's fetched prefix; the ACK owns the tail."""
        if getattr(operation, "stream_host_prefix_released", False):
            return
        operation.stream_host_prefix_released = True
        host_indices = operation.host_indices
        if host_indices is None or host_indices.numel() == 0:
            return
        completed = min(
            int(getattr(operation, "completed_tokens", 0) or 0), len(host_indices)
        )
        if completed > 0:
            self._free_staging_now(host_indices[:completed], [])

    def stream_restore_window_pages(self, hit_tokens: int) -> int:
        """Windows per hit: 0 when the hit fits one transfer unchanged."""
        page = self._cache.page_size
        window = self._read_window_pages()
        if window <= 0:
            return 0
        return window if hit_tokens // page > window else 0

    def start_streamed_restore(
        self,
        request: CacheRequestHandle,
        info,
        operation,
        hit_tokens: int,
    ) -> Optional[bool]:
        """Route an oversize hit through windows.

        Returns None when the hit fits the pin's single-span path, True when a
        window fetch was submitted, False when the window must be parked and
        retried (the caller releases the anchor and parks the hit).
        """
        state = self.streamed_restores.get(request)
        if state is not None:
            if self._submit_stream_window(state):
                return True
            self.release_anchor_lock(request)
            return False
        page = self._cache.page_size
        window = self.stream_restore_window_pages(hit_tokens)
        if window == 0:
            return None
        pages = hit_tokens // page
        cc = self._cache.cache_controller
        prefix_tokens, extra_key, cache_salt = self._prefetch_prefix_ctx[request]
        prefetch_key = info.prefetch_key
        aux_pages = 0
        for xfers in info.comp_xfers.values():
            for t in xfers:
                aux_pages = max(aux_pages, len(t.keys or ()))
        ranges = self._plan_ranges(pages, window, aux_pages)
        if ranges is None:
            self._cache._log_storage_prefetch_deferred(hit_tokens, "window_aux")
            self.release_anchor_lock(request)
            return False
        logger.info(
            "HiCache streamed restore planned req=%s tokens=%d pages=%d "
            "window=%d ranges=%d aux_pages=%d matched=%d query_hit=%d",
            request.rid,
            hit_tokens,
            pages,
            window,
            len(ranges),
            aux_pages,
            len(prefix_tokens),
            int(getattr(operation, "storage_hit_count", 0) or 0),
        )
        sidecar_kv = []
        sidecar_other = []
        for transfer in operation.pool_transfers or ():
            if transfer.indices_from_pool == PoolName.KV:
                sidecar_kv.append((transfer.name, transfer.hit_policy))
            elif transfer.indices_from_pool is not None:
                sidecar_other.append(transfer)
        key_tokens = array(
            "q",
            list(prefix_tokens)
            + list(
                prefetch_key.token_ids[
                    : hit_tokens + int(prefetch_key.is_bigram)
                ]
            ),
        )
        state = _StreamedRestore(
            request=request,
            operation=operation,
            key_tokens=key_tokens,
            extra_key=prefetch_key.extra_key,
            cache_salt=prefetch_key.cache_salt,
            is_bigram=prefetch_key.is_bigram,
            matched_len=len(prefix_tokens),
            num_tokens=hit_tokens,
            hash_values=list(operation.hash_value[:pages]),
            prefix_keys=(
                list(operation.prefix_keys) if operation.prefix_keys else None
            ),
            last_hash=operation.last_hash,
            all_hash_values=(
                list(operation.all_hash_values)
                if operation.all_hash_values is not None
                else None
            ),
            storage_start=operation.storage_start,
            ranges=ranges,
            sidecar_kv=sidecar_kv,
            sidecar_other=sidecar_other,
            next_range=0,
            phase="fetch",
            inflight=False,
            host_indices=None,
            fetch_hashes=[],
            fetch_aux=[],
            window_tokens=0,
            prefetch_tokens=0,
            lease_bytes=0,
            aux_staging=[],
            aux_lease=0,
            windows=[],
            aux_device=[],
            load_ack=0,
        )
        self.streamed_restores[request] = state
        if not self._submit_stream_window(state):
            self.streamed_restores.pop(request, None)
            self.release_anchor_lock(request)
            self._cache._log_storage_prefetch_deferred(hit_tokens, "window_capacity")
            return False
        return True

    def _submit_stream_window(self, state: _StreamedRestore) -> bool:
        """Fetch the next window into the arena (one window in flight)."""
        cache = self._cache
        cc = cache.cache_controller
        page = cache.page_size
        request = state.request
        first, end = state.ranges[state.next_range]
        pages = end - first
        final = end == len(state.hash_values)
        tokens = pages * page
        lease = pages * self.staging_budget.kv_page_bytes
        if not self.staging_budget.lease(lease, "read"):
            self._fail_streamed_restore(state, "budget")
            return False
        host_indices = cc.mem_pool_host.alloc(tokens)
        if host_indices is None:
            cache.evict_host(tokens)
            host_indices = cc.mem_pool_host.alloc(tokens)
        if host_indices is None:
            self.staging_budget.release(lease)
            state.phase = "fetch"
            state.inflight = False
            state.deferred = True
            self._log_stream_window_deferred(state, "host_capacity")
            return False
        hashes = list(state.hash_values[first:end])
        sidecars = [
            PoolTransfer(
                name=name,
                keys=list(hashes),
                hit_policy=policy,
                indices_from_pool=PoolName.KV,
            )
            for name, policy in state.sidecar_kv
        ]
        info = cache.ongoing_prefetch.get(request)
        aux = []
        if final:
            if not cache._alloc_prefetch_aux_staging(info, state.num_tokens):
                cc.mem_pool_host.free(host_indices)
                self.staging_budget.release(lease)
                state.phase = "fetch"
                state.inflight = False
                state.deferred = True
                self._log_stream_window_deferred(state, "aux_capacity")
                return False
            aux = [x for xfers in info.comp_xfers.values() for x in xfers]
            aux.extend(state.sidecar_other)
            aux_lease = 0
            for transfer in aux:
                if transfer.host_indices is None or transfer.indices_from_pool:
                    continue
                entry = cc.mem_pool_host.entry_map.get(transfer.name)
                if entry is None:
                    continue
                aux_lease += int(transfer.host_indices.numel()) * int(
                    entry.host_pool.size_per_token
                )
            if aux_lease and not self.staging_budget.lease(aux_lease, "read"):
                cc.mem_pool_host.free(host_indices)
                self.staging_budget.release(lease)
                cc.append_host_mem_release(
                    extra_pools=[
                        t
                        for t in aux
                        if t.host_indices is not None
                        and t.indices_from_pool is None
                    ]
                )
                state.phase = "fetch"
                state.inflight = False
                self._fail_streamed_restore(state, "aux_budget")
                return False
            state.aux_staging = list(aux)
            state.aux_lease = aux_lease
        transfers = sidecars + aux
        window_key = RadixKey(
            array("q", list(state.key_tokens[first * page : end * page])),
            extra_key=state.extra_key,
            is_bigram=state.is_bigram,
            cache_salt=state.cache_salt,
        )
        prev_hash = (
            state.hash_values[first - 1]
            if first > 0
            else state.last_hash
        )
        # The hybrid controller uses its own PrefetchOperation (pool transfers,
        # assume-stored, sidecar fields); the base manager class does not take
        # these arguments. Take the class from the live query operation so a
        # window is the same operation type the controller queued.
        operation_cls = (
            type(info.operation)
            if info is not None and info.operation is not None
            else PrefetchOperation
        )
        window_op = operation_cls(
            request,
            window_key,
            prev_hash,
            prefix_keys=state.prefix_keys,
            pool_transfers=transfers or None,
            assume_stored=True,
        )
        window_op.streamed_window = True
        window_op.hash_value = list(hashes)
        window_op.all_hash_values = (
            list(state.all_hash_values)
            if state.all_hash_values is not None
            else list(state.hash_values)
        )
        window_op.storage_hit_count = tokens
        window_op.stats_requested_tokens = tokens
        window_op.storage_start = state.storage_start + first * page
        window_op.host_indices = host_indices
        cache.ongoing_prefetch[request] = info._replace(
            operation=window_op, host_indices=host_indices
        )
        cc.prefetch_tokens_occupied += tokens
        state.operation = window_op
        state.host_indices = host_indices
        state.fetch_hashes = hashes
        state.fetch_aux = list(aux)
        state.window_tokens = tokens
        state.prefetch_tokens = tokens
        state.lease_bytes = lease
        state.inflight = True
        state.phase = "fetch"
        state.deferred_ticks = 0
        logger.info(
            "HiCache streamed restore window submitted req=%s window=%d/%d "
            "tokens=%d final=%s aux=%d staging=%d occupied=%d",
            request.rid,
            state.next_range + 1,
            len(state.ranges),
            tokens,
            final,
            len(aux),
            int(cc.mem_pool_host.available_size()),
            int(cc.prefetch_tokens_occupied),
        )
        cc.prefetch_buffer.put(window_op)
        return True

    def note_stream_window_ack(self, request: CacheRequestHandle) -> None:
        """The ACK drain completed the current window's storage read."""
        state = self.streamed_restores.get(request)
        if state is None or not state.inflight:
            return
        state.phase = "consume"
        state.inflight = False
        logger.debug(
            "HiCache streamed restore window acked req=%s window=%d/%d",
            request.rid,
            state.next_range + 1,
            len(state.ranges),
        )

    def check_streamed_restore(self, request: CacheRequestHandle) -> bool:
        """Drive one streamed restore tick; True once it is settled."""
        state = self.streamed_restores.get(request)
        if state is None:
            return True
        if state.phase in ("ready", "failed"):
            return True
        state.ticks += 1
        if state.ticks % 400 == 1:
            cc = self._cache.cache_controller
            ack_queue = getattr(cc, "ack_prefetch_queue", None)
            logger.info(
                "HiCache streamed restore state req=%s ticks=%d phase=%s "
                "inflight=%s window=%d/%d completed=%d staging=%d occupied=%d "
                "prefetch_acks=%d",
                request.rid,
                state.ticks,
                state.phase,
                state.inflight,
                state.next_range + 1,
                len(state.ranges),
                int(getattr(state.operation, "completed_tokens", 0) or 0),
                int(cc.mem_pool_host.available_size()),
                int(cc.prefetch_tokens_occupied),
                ack_queue.qsize() if ack_queue is not None else -1,
            )
        if state.phase == "fetch":
            if state.deferred:
                # The previous window completed its H2D but the next one could
                # not take staging yet: retry here, never settle the request.
                state.deferred = False
                self._submit_stream_window(state)
                return state.phase in ("ready", "failed")
            # One window read is in flight; the ACK drain flips it to
            # ``consume`` (a terminated read is settled here).
            if state.operation.is_terminated():
                self._fail_streamed_restore(state, "terminated")
                return True
            return False
        if state.phase == "load":
            return False
        # ``consume``: the window read acked; validate it before the H2D.
        operation = state.operation
        if operation.is_terminated():
            self._fail_streamed_restore(state, "terminated")
            return True
        if operation.completed_tokens < state.window_tokens:
            self._fail_streamed_restore(state, "partial_io")
            return True
        if not self._window_aux_complete(state, operation):
            self._fail_streamed_restore(state, "aux_missing")
            return True
        self._load_streamed_window(state)
        return False

    def _window_aux_complete(self, state: _StreamedRestore, operation) -> bool:
        if not state.fetch_aux:
            return True
        if not getattr(operation, "pool_transfers_done", False):
            return False
        hits = operation.pool_storage_result.extra_pool_hit_pages
        for transfer in state.fetch_aux:
            if transfer.indices_from_pool is not None:
                continue
            if hits.get(transfer.name, 0) < len(transfer.keys or ()):
                return False
        return True

    def _load_streamed_window(self, state: _StreamedRestore) -> bool:
        """Queue this window's H2D; the fill ack frees its staging."""
        cache = self._cache
        cc = cache.cache_controller
        transfers = [
            PoolTransfer(
                name=name,
                keys=list(state.fetch_hashes),
                hit_policy=policy,
                indices_from_pool=PoolName.KV,
            )
            for name, policy in state.sidecar_kv
        ]
        ack_id = self._next_stream_load_ack()
        device = cc.load(
            host_indices=state.host_indices,
            node_id=ack_id,
            extra_pools=transfers or None,
        )
        if device is None:
            state.phase = "consume"
            if state.ticks % 400 == 0:
                logger.info(
                    "HiCache streamed restore window retry req=%s window=%d/%d: "
                    "device slots unavailable",
                    state.request.rid,
                    state.next_range + 1,
                    len(state.ranges),
                )
            return False
        state.windows.append(device)
        for transfer in transfers:
            # KV-derived sidecar slots are the KV slots freed with
            # ``device``; only independently allocated pools own theirs.
            if (
                transfer.indices_from_pool is None
                and transfer.device_indices is not None
            ):
                state.aux_device.append((transfer.name, transfer.device_indices))
        state.load_ack = ack_id
        state.phase = "load"
        self._stream_load_acks[ack_id] = state
        # No batch is formed while this request is still queued on its own
        # prefetch, so the scheduler's batch-time kick never reaches this H2D:
        # submit it here or the fill ack never arrives and the request waits
        # forever in ``load``.
        kick = getattr(cache, "ready_to_load_host_cache", None)
        if kick is not None:
            kick()
        else:
            start = getattr(cc, "start_loading", None)
            if start is not None:
                start()
        return True

    def _try_finish_stream_load(self, ack_id: int) -> Optional[bool]:
        state = self._stream_load_acks.pop(ack_id, None)
        if state is None:
            return None
        state.load_ack = 0
        if state.phase == "failed":
            # Cleanup-only late ACK.  The abort already settled request
            # admission and deliberately retained the copy-owned host source,
            # device destination/sidecars and staging leases until this fill
            # ack fired.  Drain them exactly once here; never launch another
            # window, stage, publish or credit the aborted restore.
            restored_windows = len(state.windows)
            self._free_stream_state(state)
            logger.info(
                "HiCache streamed restore late fill ack drained req=%s "
                "window=%d/%d restored_windows=%d",
                state.request.rid,
                state.next_range + 1,
                len(state.ranges),
                restored_windows,
            )
            return True
        cache = self._cache
        cc = cache.cache_controller
        if state.host_indices is not None:
            completed = min(
                int(getattr(state.operation, "completed_tokens", 0) or 0),
                len(state.host_indices),
            )
            # Only the fetched prefix is ours; the ACK drain released the tail.
            self._free_staging_now(state.host_indices[:completed], [])
            state.host_indices = None
        self.staging_budget.release(state.lease_bytes)
        state.lease_bytes = 0
        self.staging_budget.windows_read += 1
        cc.prefetch_tokens_occupied = max(
            0, cc.prefetch_tokens_occupied - state.prefetch_tokens
        )
        state.prefetch_tokens = 0
        state.next_range += 1
        logger.info(
            "HiCache streamed restore window copied req=%s window=%d/%d",
            state.request.rid,
            state.next_range,
            len(state.ranges),
        )
        if state.next_range >= len(state.ranges):
            self._park_streamed_restore(state)
            return True
        if not self._submit_stream_window(state):
            # Deferred (staging short): keep the request waiting; the next
            # progress tick retries.  A terminal failure settles with zero.
            return state.phase in ("ready", "failed")
        return True

    def _park_streamed_restore(self, state: _StreamedRestore) -> None:
        cache = self._cache
        request = state.request
        device = (
            torch.cat(state.windows)
            if state.windows
            else torch.empty(0, dtype=torch.int64)
        )
        staged = _StagedPrefetch(
            request=request,
            key_tokens=array("q", list(state.key_tokens)),
            extra_key=state.extra_key,
            cache_salt=state.cache_salt,
            matched_len=state.matched_len,
            num_tokens=state.num_tokens,
            occupied_tokens=0,
            host_indices=torch.empty(0, dtype=torch.int64),
            aux_xfers=list(state.aux_staging),
            hash_values=list(state.hash_values),
            operation_id=getattr(state.operation, "id", 0),
            device_indices=device,
            device_aux=list(state.aux_device),
            stream_lease=state.aux_lease,
        )
        state.aux_lease = 0
        state.aux_staging = []
        state.aux_device = []
        state.windows = []
        self.streamed_restores.pop(request, None)
        self.staged_prefetches[request] = staged
        cache.ongoing_prefetch.pop(request, None)
        self.pop_prefix_ctx(request)
        cache.prefetch_loaded_tokens_by_reqid[request] = state.num_tokens
        cache.prefetch_loaded_storage_start_by_reqid[request] = state.storage_start
        state.phase = "ready"
        state.inflight = False
        logger.info(
            "HiCache streamed restore staged req=%s tokens=%d windows=%d",
            request.rid,
            state.num_tokens,
            len(state.ranges),
        )

    def _fail_streamed_restore(self, state: _StreamedRestore, reason: str) -> None:
        if state.phase == "failed":
            return
        cache = self._cache
        request = state.request
        # A window H2D that is still outstanding owns its host source, device
        # destination/sidecars and staging lease; a late fill ack drains them
        # (cleanup only, never progress).  Without a copy, release now.
        fill_inflight = self._stream_load_inflight(state)
        restored_windows = len(state.windows)
        self.streamed_restores.pop(request, None)
        if not fill_inflight:
            self._free_stream_state(state)
        self.pending_hit_allocs = deque(
            op for op in self.pending_hit_allocs if op.handle != request
        )
        cache._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
        cache.cache_controller.terminate_prefetch(state.operation)
        self.pop_prefix_ctx(request)
        self.release_anchor_lock(request)
        cache.ongoing_prefetch.pop(request, None)
        cache.prefetch_loaded_tokens_by_reqid[request] = 0
        cache.prefetch_loaded_storage_start_by_reqid.pop(request, None)
        state.phase = "failed"
        state.inflight = False
        logger.warning(
            "HiCache streamed restore failed req=%s reason=%s window=%d/%d "
            "restored_windows=%d fill_inflight=%s",
            request.rid,
            reason,
            state.next_range,
            len(state.ranges),
            restored_windows,
            fill_inflight,
        )

    def _free_stream_state(self, state: _StreamedRestore) -> None:
        cache = self._cache
        cc = cache.cache_controller
        if state.host_indices is not None:
            completed = min(
                int(getattr(state.operation, "completed_tokens", 0) or 0),
                len(state.host_indices),
            )
            if state.phase != "fetch" or completed:
                self._free_staging_now(state.host_indices[:completed], [])
                # A window ACK still in flight must not free this prefix a
                # second time; the ACK drain releases only the unused tail.
                if state.operation is not None:
                    state.operation.stream_host_prefix_released = True
            state.host_indices = None
        if state.lease_bytes:
            self.staging_budget.release(state.lease_bytes)
            state.lease_bytes = 0
        if state.aux_lease:
            self.staging_budget.release(state.aux_lease)
            state.aux_lease = 0
        if state.prefetch_tokens:
            cc.prefetch_tokens_occupied = max(
                0, cc.prefetch_tokens_occupied - state.prefetch_tokens
            )
            state.prefetch_tokens = 0
        if state.aux_staging:
            cc.append_host_mem_release(
                extra_pools=[
                    t
                    for t in state.aux_staging
                    if t.host_indices is not None
                    and t.indices_from_pool is None
                ]
            )
            state.aux_staging = []
        staged = _StagedPrefetch(
            request=state.request,
            key_tokens=state.key_tokens,
            extra_key=state.extra_key,
            cache_salt=state.cache_salt,
            matched_len=state.matched_len,
            num_tokens=state.num_tokens,
            occupied_tokens=0,
            host_indices=torch.empty(0, dtype=torch.int64),
            aux_xfers=[],
            hash_values=state.hash_values,
            operation_id=0,
            device_indices=(
                torch.cat(state.windows)
                if state.windows
                else torch.empty(0, dtype=torch.int64)
            ),
            device_aux=list(state.aux_device),
        )
        state.windows = []
        state.aux_device = []
        self._release_streamed_device(staged)

    def _release_streamed_trim(self, staged: _StagedPrefetch, trim_tokens: int) -> None:
        """Free the leading device pages a later match covered on device."""
        cache = self._cache
        cc = cache.cache_controller
        page = cache.page_size
        device = staged.device_indices
        if device is not None and trim_tokens > 0:
            cache.token_to_kv_pool_allocator.free(device[:trim_tokens])
            staged.device_indices = device[trim_tokens:]
        for name, indices in staged.device_aux or ():
            if indices is None or indices.numel() < trim_tokens:
                continue
            entry = cc.mem_pool_host.entry_map.get(name)
            if entry is None:
                continue
            free_fn = entry.device_free_fn or getattr(entry.device_pool, "free", None)
            if free_fn is None:
                continue
            free_fn(indices[:trim_tokens])
        if staged.device_aux:
            staged.device_aux = [
                (name, indices[trim_tokens:]) for name, indices in staged.device_aux
            ]

    def _log_stream_window_deferred(self, state: _StreamedRestore, reason: str) -> None:
        state.deferred_ticks += 1
        if state.deferred_ticks in (1, 10, 100) or state.deferred_ticks % 1000 == 0:
            cc = self._cache.cache_controller
            logger.info(
                "HiCache streamed restore window deferred req=%s reason=%s "
                "window=%d/%d ticks=%d available=%d occupied=%d",
                state.request.rid,
                reason,
                state.next_range + 1,
                len(state.ranges),
                state.deferred_ticks,
                int(cc.mem_pool_host.available_size()),
                int(cc.prefetch_tokens_occupied),
            )
        self._cache._log_storage_prefetch_deferred(
            state.window_tokens or self._cache.page_size, reason
        )

    def abort_streamed_restore(self, request: CacheRequestHandle) -> bool:
        """Abort a streamed restore; publishes and credits nothing.

        Request admission settles here.  If a window's H2D is still in flight
        the copy-owned buffers and lease are retained until its fill ack
        drains them (cleanup only); the storage-fetch-in-flight path keeps its
        own ack/tail split.
        """
        state = self.streamed_restores.get(request)
        if state is None:
            return False
        self._fail_streamed_restore(state, "aborted")
        return True

'''

TRIAL_PIPELINE_EDITS = [
    (PIPELINE_IMPORTS_OLD, PIPELINE_IMPORTS_NEW),
    ("logger = logging.getLogger(__name__)\n", BUDGET_BODY),
    (INTENT_OLD, INTENT_NEW),
    (ENTRY_OLD, ENTRY_NEW),
    (STAGED_OLD, STAGED_NEW),
    (ONGOING_OLD, ONGOING_NEW),
    ("class _AnchorLock(msgspec.Struct):", STREAM_STRUCTS),
    (INIT_OLD, INIT_NEW),
    (RESET_OLD, RESET_NEW),
    (IDLE_OLD, IDLE_NEW),
    (ENQUEUE_OLD, ENQUEUE_NEW),
    (FLUSH_OLD, FLUSH_NEW),
    (STREAM_DUP_OLD, STREAM_DUP_NEW),
    (FLUSH_RESUME_OLD, FLUSH_RESUME_NEW),
    # write-stream methods go in front of the aux window keys helper
    (
        "    def _aux_window_keys(",
        WRITE_METHODS + "    def _aux_window_keys(",
    ),
    (FINISH_ACK_OLD, FINISH_ACK_NEW),
    (STORAGE_ACK_OLD, STORAGE_ACK_NEW),
    (LOAD_BACK_OLD, LOAD_BACK_NEW),
    (CC_LOAD_OLD, CC_LOAD_NEW),
    (ONGOING_REG_OLD, ONGOING_REG_NEW),
    # read-stream methods go in front of release_staged_hold
    (
        "    def release_staged_hold(",
        READ_METHODS + "    def release_staged_hold(",
    ),
    (TRY_FINISH_OLD, TRY_FINISH_NEW),
    (RELEASE_HOLD_OLD, RELEASE_HOLD_NEW),
]


# ---------------------------------------------------------------------------
# unified_radix_cache.py
# ---------------------------------------------------------------------------
CACHE_HIT_ALLOC_OLD = """            else:
                aux_hit_tokens = hit_tokens
            alloc_len = hit_tokens
"""

CACHE_HIT_ALLOC_NEW = """            else:
                aux_hit_tokens = hit_tokens
            if buffer_mode:
                streamed = self.buffer_pipeline.start_streamed_restore(
                    request, info, operation, hit_tokens
                )
                if streamed is not None:
                    return streamed
            alloc_len = hit_tokens
"""

CACHE_PROGRESS_OLD = """        if request not in self.ongoing_prefetch:
            return True

        operation = self.ongoing_prefetch[request].operation
"""

CACHE_PROGRESS_NEW = """        if (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.has_streamed_restore(request)
        ):
            return self.buffer_pipeline.check_streamed_restore(request)

        if request not in self.ongoing_prefetch:
            return True

        operation = self.ongoing_prefetch[request].operation
"""

CACHE_ACK_OLD = """                if ack.completed_req:
                    if is_current:
                        # check_prefetch_progress() is not called for this rid yet.
                        # Let us insert the prefetch result into the radix tree.
                        self._handle_prefetch_result(operation)
                    if operation.ack_releases_incomplete_host_indices:
                        cc.append_host_mem_release(
"""

CACHE_ACK_NEW = """                if ack.completed_req:
                    streamed = (
                        self.buffer_pipeline is not None
                        and self.buffer_pipeline.is_streamed_restore_operation(
                            operation
                        )
                    )
                    if is_current and not streamed:
                        # check_prefetch_progress() is not called for this rid yet.
                        # Let us insert the prefetch result into the radix tree.
                        self._handle_prefetch_result(operation)
                    if streamed:
                        if (
                            self.buffer_pipeline.active_streamed_restore(
                                operation.handle
                            )
                            is not None
                        ):
                            # The window read finished; the state machine
                            # validates it on the next progress tick.
                            self.buffer_pipeline.note_stream_window_ack(
                                operation.handle
                            )
                        else:
                            # Parked or aborted while this window was in
                            # flight: release its fetched prefix now; the
                            # guard below releases the untransferred tail.
                            self.buffer_pipeline.release_stream_window_prefix(
                                operation
                            )
                    if operation.ack_releases_incomplete_host_indices:
                        # Frees this op's untransferred tail (empty for a
                        # fully fetched streamed window).
                        cc.append_host_mem_release(
"""


CACHE_BACKUP_OLD = """                if buffer_mode:
                    # Storage write acked: free the staging.
                    self.buffer_pipeline.finish_storage_write_ack(operation.id)
"""

CACHE_BACKUP_NEW = """                if buffer_mode:
                    # Storage write acked: free the staging.  A streamed batch
                    # also needs the backend's completed-token count to decide
                    # whether its window may be published.
                    self.buffer_pipeline.finish_storage_write_ack(
                        operation.id, operation.completed_tokens
                    )
"""

CACHE_REVOKE_OLD = """    def revoke_pending_prefetch(self, request: CacheRequestHandle) -> None:
        info = self.ongoing_prefetch.pop(request, None)
"""

CACHE_REVOKE_NEW = """    def revoke_pending_prefetch(self, request: CacheRequestHandle) -> None:
        if (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.abort_streamed_restore(request)
        ):
            # The streamed restore frees its windows, leases and slots and
            # credits nothing; the generic bounce path below owns no state
            # for it.
            return
        info = self.ongoing_prefetch.pop(request, None)
"""

CACHE_ABORT_OLD = """    def release_aborted_request(self, request: CacheRequestHandle) -> None:
        rid = request.rid
        if self.linker is not None:
"""

CACHE_ABORT_NEW = """    def release_aborted_request(self, request: CacheRequestHandle) -> None:
        rid = request.rid
        if (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.abort_streamed_restore(request)
        ):
            # In-flight streamed windows are drained by the abort path; nothing
            # host- or device-side survives for the generic cleanup below.
            self.prefetch_loaded_tokens_by_reqid.pop(request, None)
            self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
            self.storage_prefetch_retries.cancel(rid)
            return
        if self.linker is not None:
"""


def patch_cache(root: Path) -> None:
    cache = root / "python/sglang/srt/mem_cache/unified_radix_cache.py"
    patch_file(
        cache,
        (CACHE_HIT_ALLOC_OLD, CACHE_HIT_ALLOC_NEW),
        (CACHE_PROGRESS_OLD, CACHE_PROGRESS_NEW),
        (CACHE_ACK_OLD, CACHE_ACK_NEW),
        (CACHE_BACKUP_OLD, CACHE_BACKUP_NEW),
        (CACHE_REVOKE_OLD, CACHE_REVOKE_NEW),
        (CACHE_ABORT_OLD, CACHE_ABORT_NEW),
    )


# ---------------------------------------------------------------------------
# trial staging-budget readback (scheduler stats + Prometheus gauges)
# ---------------------------------------------------------------------------
STATS_OLD = """    # HiCache metrics
    hicache_host_used_tokens: int = 0
    hicache_host_total_tokens: int = 0
"""

STATS_NEW = """    # HiCache metrics
    hicache_host_used_tokens: int = 0
    hicache_host_total_tokens: int = 0
    # Buffer-mode staging budget (trial): actual unique pinned backing
    # (allocated/current/peak), bounded pageable I/O scratch, and the
    # separate staging-lease high-water plus window counts.
    hicache_staging_limit_bytes: int = 0
    hicache_staging_backing_bytes: int = 0
    hicache_staging_pinned_allocated_bytes: int = 0
    hicache_staging_pinned_current_bytes: int = 0
    hicache_staging_pinned_peak_bytes: int = 0
    hicache_staging_scratch_reserved_bytes: int = 0
    hicache_staging_scratch_peak_bytes: int = 0
    hicache_staging_high_water_bytes: int = 0
    hicache_staging_leased_bytes: int = 0
    hicache_staging_windows_write: int = 0
    hicache_staging_windows_read: int = 0
    hicache_staging_refusals: int = 0
"""

GAUGES_OLD = """            self.hicache_host_total_tokens = Gauge(
                name="sglang:hicache_host_total_tokens",
                documentation="Total capacity of the host KV cache in tokens.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
"""

GAUGES_NEW = GAUGES_OLD + """            self.hicache_staging_limit_bytes = Gauge(
                name="sglang:hicache_staging_limit_bytes",
                documentation="Aggregate bytes allowed for buffer-mode staging.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_backing_bytes = Gauge(
                name="sglang:hicache_staging_backing_bytes",
                documentation="Unique host backing bytes owned by buffer-mode staging.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_pinned_allocated_bytes = Gauge(
                name="sglang:hicache_staging_pinned_allocated_bytes",
                documentation="Actual unique pinned HiCache backing allocated.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_pinned_current_bytes = Gauge(
                name="sglang:hicache_staging_pinned_current_bytes",
                documentation="Actual pinned HiCache bytes live right now.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_pinned_peak_bytes = Gauge(
                name="sglang:hicache_staging_pinned_peak_bytes",
                documentation="High-water actual pinned HiCache bytes.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_scratch_reserved_bytes = Gauge(
                name="sglang:hicache_staging_scratch_reserved_bytes",
                documentation="Bounded pageable I/O scratch reserved for staging.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_scratch_peak_bytes = Gauge(
                name="sglang:hicache_staging_scratch_peak_bytes",
                documentation="High-water pageable I/O scratch use.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_high_water_bytes = Gauge(
                name="sglang:hicache_staging_high_water_bytes",
                documentation="High-water leased buffer-mode staging bytes.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_leased_bytes = Gauge(
                name="sglang:hicache_staging_leased_bytes",
                documentation="Currently leased buffer-mode staging bytes.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_windows_write = Gauge(
                name="sglang:hicache_staging_windows_write",
                documentation="Completed streamed write windows.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_windows_read = Gauge(
                name="sglang:hicache_staging_windows_read",
                documentation="Completed streamed read windows.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_refusals = Gauge(
                name="sglang:hicache_staging_refusals",
                documentation="Staging leases refused by the byte budget.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
"""

LOG_STATS_OLD = """            self._log_gauge(
                self.hicache_host_total_tokens, stats.hicache_host_total_tokens
            )
"""

LOG_STATS_NEW = LOG_STATS_OLD + """            self._log_gauge(
                self.hicache_staging_limit_bytes, stats.hicache_staging_limit_bytes
            )
            self._log_gauge(
                self.hicache_staging_backing_bytes,
                stats.hicache_staging_backing_bytes,
            )
            self._log_gauge(
                self.hicache_staging_pinned_allocated_bytes,
                stats.hicache_staging_pinned_allocated_bytes,
            )
            self._log_gauge(
                self.hicache_staging_pinned_current_bytes,
                stats.hicache_staging_pinned_current_bytes,
            )
            self._log_gauge(
                self.hicache_staging_pinned_peak_bytes,
                stats.hicache_staging_pinned_peak_bytes,
            )
            self._log_gauge(
                self.hicache_staging_scratch_reserved_bytes,
                stats.hicache_staging_scratch_reserved_bytes,
            )
            self._log_gauge(
                self.hicache_staging_scratch_peak_bytes,
                stats.hicache_staging_scratch_peak_bytes,
            )
            self._log_gauge(
                self.hicache_staging_high_water_bytes,
                stats.hicache_staging_high_water_bytes,
            )
            self._log_gauge(
                self.hicache_staging_leased_bytes, stats.hicache_staging_leased_bytes
            )
            self._log_gauge(
                self.hicache_staging_windows_write, stats.hicache_staging_windows_write
            )
            self._log_gauge(
                self.hicache_staging_windows_read, stats.hicache_staging_windows_read
            )
            self._log_gauge(
                self.hicache_staging_refusals, stats.hicache_staging_refusals
            )
"""

REPORTER_OLD = """        host_total = host_pool.logical_size
        self.stats.hicache_host_used_tokens = host_total - host_pool.available_size()
        self.stats.hicache_host_total_tokens = host_total
"""

REPORTER_NEW = """        host_total = host_pool.logical_size
        self.stats.hicache_host_used_tokens = host_total - host_pool.available_size()
        self.stats.hicache_host_total_tokens = host_total
        # Trial buffer-mode staging readback: absent outside buffer_only, and
        # a budget-disabled pipeline still reports its backing/high-water.
        pipeline = getattr(self.scheduler.tree_cache, "buffer_pipeline", None)
        budget = getattr(pipeline, "staging_budget", None) if pipeline else None
        if budget is not None:
            snap = budget.snapshot()
            self.stats.hicache_staging_limit_bytes = snap["limit_bytes"]
            self.stats.hicache_staging_backing_bytes = snap["backing_bytes"]
            self.stats.hicache_staging_pinned_allocated_bytes = snap[
                "pinned_allocated_bytes"
            ]
            self.stats.hicache_staging_pinned_current_bytes = snap[
                "pinned_current_bytes"
            ]
            self.stats.hicache_staging_pinned_peak_bytes = snap["pinned_peak_bytes"]
            self.stats.hicache_staging_scratch_reserved_bytes = snap[
                "scratch_reserved_bytes"
            ]
            self.stats.hicache_staging_scratch_peak_bytes = snap["scratch_peak_bytes"]
            self.stats.hicache_staging_high_water_bytes = snap["high_water_bytes"]
            self.stats.hicache_staging_leased_bytes = snap["leased_bytes"]
            self.stats.hicache_staging_windows_write = snap["windows_write"]
            self.stats.hicache_staging_windows_read = snap["windows_read"]
            self.stats.hicache_staging_refusals = snap["refusals"]
"""


# ---------------------------------------------------------------------------
# file-backend LRU eviction telemetry: cumulative, per-source, paired
# ---------------------------------------------------------------------------
METRICS_IMPORTS_OLD = """import dataclasses
import logging
import os
import time
"""

METRICS_IMPORTS_NEW = """import dataclasses
import logging
import os
import threading
import time
"""

STORAGE_METRICS_OLD = """@dataclass
class StorageMetrics:
    prefetch_pgs: List[int] = field(default_factory=list)
    backup_pgs: List[int] = field(default_factory=list)
    prefetch_bandwidth: List[float] = field(default_factory=list)
    backup_bandwidth: List[float] = field(default_factory=list)
"""

STORAGE_METRICS_NEW = """@dataclass
class StorageMetrics:
    prefetch_pgs: List[int] = field(default_factory=list)
    backup_pgs: List[int] = field(default_factory=list)
    prefetch_bandwidth: List[float] = field(default_factory=list)
    backup_bandwidth: List[float] = field(default_factory=list)
    # Paired cumulative file-eviction totals from a backend that reclaims
    # managed files (HiCacheFile), including any startup trim. This is the
    # backend's whole process-lifetime snapshot, not a per-poll delta.
    file_evictions: Optional[Any] = None
"""

COLLECTOR_INIT_OLD = """        self.labels = labels

        self.prefetched_tokens_total = Counter(
"""

COLLECTOR_INIT_NEW = '''        self.labels = labels

        # HiCache file backend: cumulative managed-file reclamation. Only a
        # successful LRU unlink of a committed file advances these (the
        # startup trim included); explicit clears, failed unlinks, victims
        # already missing and temporary/pending cleanup never count. Logical
        # payload bytes, not disk blocks, I/O bytes or GPU KV evictions.
        self.hicache_file_evicted_files_total = Counter(
            name="sglang:hicache_file_evicted_files_total",
            documentation="Managed HiCache file-backend files successfully "
            "unlinked by the LRU, including the startup trim.",
            labelnames=labels.keys(),
        )
        self.hicache_file_evicted_bytes_total = Counter(
            name="sglang:hicache_file_evicted_bytes_total",
            documentation="Logical payload bytes of managed HiCache "
            "file-backend files successfully unlinked by the LRU, including "
            "the startup trim. Not disk blocks, I/O bytes or GPU KV.",
            labelnames=labels.keys(),
        )
        # Bind the labeled series at zero so a clean store's first scrape is
        # (0, 0) rather than an absent series.
        self.hicache_file_evicted_files_total.labels(**self.labels)
        self.hicache_file_evicted_bytes_total.labels(**self.labels)
        # Last cumulative (files, bytes) seen per backend source id. The
        # collector adds only increments: a replacement backend is a new
        # source, so its totals add onto the existing series instead of
        # resetting or replaying them.
        self._file_eviction_lock = threading.Lock()
        self._file_eviction_seen: Dict[Any, tuple] = {}

        self.prefetched_tokens_total = Counter(
'''

LOG_STORAGE_METRICS_OLD = """    def log_storage_metrics(self, storage_metrics: Optional[StorageMetrics] = None):
        if storage_metrics is None:
            return

        assert isinstance(storage_metrics, StorageMetrics)

        for v in storage_metrics.prefetch_pgs:
"""

LOG_STORAGE_METRICS_NEW = '''    def log_file_evictions(self, snapshot: Any) -> None:
        """Accumulate one backend's cumulative file-eviction snapshot.

        The first poll of a source contributes its whole total, so a store
        trimmed at startup reports that trim on the first scrape. Later polls
        contribute only the increment, so repeated polls and scrapes without
        new evictions add nothing. A replaced backend has a new source id; its
        own totals add onto the existing series without resetting it.
        """
        if snapshot is None:
            return
        source = snapshot.source
        files = int(snapshot.files)
        logical_bytes = int(snapshot.logical_bytes)
        with self._file_eviction_lock:
            prev_files, prev_bytes = self._file_eviction_seen.get(source, (0, 0))
            self._file_eviction_seen[source] = (files, logical_bytes)
        files_delta = files - prev_files
        bytes_delta = logical_bytes - prev_bytes
        if files_delta > 0:
            self.hicache_file_evicted_files_total.labels(**self.labels).inc(
                files_delta
            )
        if bytes_delta > 0:
            self.hicache_file_evicted_bytes_total.labels(**self.labels).inc(
                bytes_delta
            )

    def log_storage_metrics(self, storage_metrics: Optional[StorageMetrics] = None):
        if storage_metrics is None:
            return

        assert isinstance(storage_metrics, StorageMetrics)

        snapshot = getattr(storage_metrics, "file_evictions", None)
        if snapshot is not None:
            self.log_file_evictions(snapshot)

        for v in storage_metrics.prefetch_pgs:
'''


def patch_metrics(root: Path) -> None:
    src = root / "python/sglang/srt"
    patch_file(
        src / "observability/metrics_collector.py",
        (METRICS_IMPORTS_OLD, METRICS_IMPORTS_NEW),
        (STORAGE_METRICS_OLD, STORAGE_METRICS_NEW),
        (COLLECTOR_INIT_OLD, COLLECTOR_INIT_NEW),
        (LOG_STORAGE_METRICS_OLD, LOG_STORAGE_METRICS_NEW),
        (STATS_OLD, STATS_NEW),
        (GAUGES_OLD, GAUGES_NEW),
        (LOG_STATS_OLD, LOG_STATS_NEW),
    )
    patch_file(
        src / "managers/scheduler_components/metrics_reporter.py",
        (REPORTER_OLD, REPORTER_NEW),
    )


# ---------------------------------------------------------------------------
# pool_host/base.py: shared rounded sizing, pinned bytes, page segments
# ---------------------------------------------------------------------------
BASE_IMPORT_OLD = """from functools import wraps
from typing import Optional
"""

BASE_IMPORT_NEW = """from functools import wraps
from typing import NamedTuple, Optional
"""

BASE_HELPER_OLD = """_host_memory_budget: ContextVar[Optional[int]] = ContextVar(
    "hicache_host_memory_budget", default=None
)


@contextmanager
"""

BASE_HELPER_NEW = '''_host_memory_budget: ContextVar[Optional[int]] = ContextVar(
    "hicache_host_memory_budget", default=None
)


class HostBacking(NamedTuple):
    """Rounded host capacity a pool with this configuration pins."""

    size: int
    page_num: int
    size_per_token: int
    nbytes: int


def resolve_host_capacity(
    size_per_token: int,
    host_to_device_ratio: float,
    host_size: int,
    device_size: int,
    page_size: int,
) -> tuple[int, int]:
    """Rounded ``(size, page_num)`` a host pool with this capacity allocates.

    Shared by ``HostKVCache.__init__`` and the trial pre-pin backing plan so
    the budget reserves exactly the bytes the pool will pin, including the
    extra page upstream rounding always adds.
    """
    if host_size > 0:
        size = sync_fixed_hicache_size(
            int(host_size * 1e9 // size_per_token), host_size
        )
    else:
        size = int(device_size * host_to_device_ratio)
    page_num = size // page_size + 1
    return page_num * page_size, page_num


@contextmanager
'''

BASE_INIT_OLD = """        self.dtype = device_pool.store_dtype
        self.size_per_token = self.get_size_per_token()
        if host_size > 0:
            self.size = sync_fixed_hicache_size(
                int(host_size * 1e9 // self.size_per_token), host_size
            )
        else:
            self.size = int(device_pool.size * host_to_device_ratio)
        # Align up the host memory pool size to the page size
        self.page_num = self.size // self.page_size + 1
        self.size = self.page_num * self.page_size
"""

BASE_INIT_NEW = """        self.dtype = device_pool.store_dtype
        self.size_per_token = self.get_size_per_token()
        # Trial patch 67: one sizing helper shared with the pre-pin backing
        # plan, so the budget reserves the exact rounded allocation.
        self.size, self.page_num = resolve_host_capacity(
            self.size_per_token,
            host_to_device_ratio,
            host_size,
            device_pool.size,
            self.page_size,
        )
"""

BASE_METHODS_OLD = """    @abc.abstractmethod
    def get_dummy_flat_data_page(self) -> torch.Tensor:
"""

BASE_METHODS_NEW = '''    def pinned_backing_bytes(self) -> int:
        """Bytes this pool's pinned host buffers really allocate."""
        return max(0, int(self.size) * int(self.size_per_token))

    def page_contiguous_segments(
        self, index
    ) -> Optional[list[torch.Tensor]]:
        """Flat contiguous views of one stored page, in file byte order.

        The file backend reads and writes a page through these runs instead
        of allocating a pinned dummy page per I/O. ``None`` means the page
        is not a set of contiguous runs in the pool's layout (or an override
        does not describe it), so the caller uses one bounded pageable
        scratch page for that I/O.
        """
        return None

    def get_pageable_scratch_page(self) -> torch.Tensor:
        """One pageable page-sized buffer for a fallback file read/write."""
        return torch.empty(
            self.page_size * self.size_per_token, dtype=torch.uint8
        )

    @abc.abstractmethod
    def get_dummy_flat_data_page(self) -> torch.Tensor:
'''

BASE_EDITS = [
    (BASE_IMPORT_OLD, BASE_IMPORT_NEW),
    (BASE_HELPER_OLD, BASE_HELPER_NEW),
    (BASE_INIT_OLD, BASE_INIT_NEW),
    (BASE_METHODS_OLD, BASE_METHODS_NEW),
]


# ---------------------------------------------------------------------------
# pool_host/mha.py: exact per-(k/v, layer) page runs and the plan size
# ---------------------------------------------------------------------------
MHA_IMPORT_OLD = """from sglang.srt.mem_cache.pool_host.base import (
    _WRITE_BACK_STAGING_PAGE_CHUNK,
    HostKVCache,
    host_memory_budget_bytes,
)
"""

MHA_IMPORT_NEW = """from sglang.srt.mem_cache.pool_host.base import (
    _WRITE_BACK_STAGING_PAGE_CHUNK,
    HostBacking,
    HostKVCache,
    host_memory_budget_bytes,
    resolve_host_capacity,
)
"""

MHA_SIZE_OLD = """    def get_size_per_token(self):
        # One allocator token may hold multiple attention rows.
        self.head_num = self.device_pool.row_dim // self.device_pool.head_dim
        self.head_dim = self.device_pool.head_dim
        self.layer_num = self.target_layer_num + len(self.mtp_draft_device_pools)
        return self.head_dim * self.head_num * self.layer_num * self.dtype.itemsize * 2
"""

MHA_SIZE_NEW = '''    def get_size_per_token(self):
        # One allocator token may hold multiple attention rows.
        self.head_num = self.device_pool.row_dim // self.device_pool.head_dim
        self.head_dim = self.device_pool.head_dim
        self.layer_num = self.target_layer_num + len(self.mtp_draft_device_pools)
        return self.plan_size_per_token(
            self.device_pool, self.mtp_draft_device_pools
        )

    @classmethod
    def plan_size_per_token(cls, device_pool, mtp_draft_device_pools=()):
        head_num = device_pool.row_dim // device_pool.head_dim
        head_dim = device_pool.head_dim
        layer_num = device_pool.layer_num + len(mtp_draft_device_pools)
        return (
            head_dim
            * head_num
            * layer_num
            * device_pool.store_dtype.itemsize
            * 2
        )

    @classmethod
    def plan_host_backing(
        cls,
        *,
        device_pool,
        host_to_device_ratio,
        host_size,
        page_size,
        mtp_draft_device_pools=(),
    ) -> HostBacking:
        size_per_token = cls.plan_size_per_token(
            device_pool, mtp_draft_device_pools
        )
        size, page_num = resolve_host_capacity(
            size_per_token,
            host_to_device_ratio,
            host_size,
            device_pool.size,
            page_size,
        )
        return HostBacking(
            size=size,
            page_num=page_num,
            size_per_token=size_per_token,
            nbytes=size * size_per_token,
        )
'''

MHA_SEGMENTS_OLD = """    def get_split_heads_page_buffer_meta(
        self, indices: torch.Tensor, split_factor: int
    ):
        \"\"\"
        get meta data for zero copy of heterogeneous ranks' KVCache
        \"\"\"
"""

MHA_SEGMENTS_NEW = '''    def page_contiguous_segments(
        self, index
    ) -> Optional[list[torch.Tensor]]:
        """Per-(k/v, layer) runs in the stored page's byte order.

        The pooled buffer keeps K and V in separate halves and a page may be
        a strided slice, so one page is not a single run; the file format is
        the flatten of ``(2, layer_num, page_size, head_num, head_dim)``,
        i.e. k layer 0..N then v layer 0..N. Reading those runs in place
        avoids the pinned dummy page the file backend used to allocate.
        """
        page = self.page_size
        index = int(index)
        if index < 0 or index % page:
            return None
        real = index // page
        sides = (self.k_buffer, self.v_buffer)
        segments = []
        for side in sides:
            if self.layout == "layer_first":
                # Stored order: (2, layer, page, head, dim).
                for layer in range(self.layer_num):
                    segment = side[layer, index : index + page]
                    if not segment.is_contiguous():
                        return None
                    segments.append(segment.flatten())
            elif self.layout == "page_first":
                # Stored order: (2, page, layer, head, dim): the token slice
                # is already the whole contiguous page.
                segment = side[index : index + page]
                if not segment.is_contiguous():
                    return None
                segments.append(segment.flatten())
            elif self.layout == "page_first_direct":
                # Stored order: (2, page_num, layer, page, head, dim).
                for layer in range(self.layer_num):
                    segment = side[real, layer]
                    if not segment.is_contiguous():
                        return None
                    segments.append(segment.flatten())
            else:
                return None
        expected = page * self.size_per_token
        if sum(s.numel() * s.element_size() for s in segments) != expected:
            # Subclasses with extra per-page payload (e.g. MXFP8 scales) keep
            # the bounded pageable scratch path.
            return None
        return segments

    def get_split_heads_page_buffer_meta(
        self, indices: torch.Tensor, split_factor: int
    ):
        \"\"\"
        get meta data for zero copy of heterogeneous ranks' KVCache
        \"\"\"
'''

MHA_ASYMMETRIC_OLD = '''    K/V direct transfers must be dispatched separately because the direct
    kernels derive copy sizes from each call's first tensor.
    """

    def _init_write_back_staging_buffers(self):
'''

MHA_ASYMMETRIC_NEW = '''    K/V direct transfers must be dispatched separately because the direct
    kernels derive copy sizes from each call's first tensor.
    """

    @classmethod
    def plan_size_per_token(cls, device_pool, mtp_draft_device_pools=()):
        head_num = device_pool.head_num
        layer_num = device_pool.layer_num + len(mtp_draft_device_pools)
        return (
            (device_pool.head_dim + device_pool.v_head_dim)
            * head_num
            * layer_num
            * device_pool.store_dtype.itemsize
        )

    def page_contiguous_segments(self, index):
        # K and V have different strides and the flat page helper is not
        # defined for this split layout: keep the pageable scratch fallback.
        return None

    def _init_write_back_staging_buffers(self):
'''

MHA_EDITS = [
    (MHA_IMPORT_OLD, MHA_IMPORT_NEW),
    (MHA_SIZE_OLD, MHA_SIZE_NEW),
    (MHA_SEGMENTS_OLD, MHA_SEGMENTS_NEW),
    (MHA_ASYMMETRIC_OLD, MHA_ASYMMETRIC_NEW),
]


# ---------------------------------------------------------------------------
# pool_host/mha_mxfp8.py: plan size including the interleaved scale payload
# ---------------------------------------------------------------------------
MXFP8_PLAN_OLD = """    def get_size_per_token(self):
        payload = super().get_size_per_token()
        scales = (self.k_sf_page_bytes + self.v_sf_page_bytes) // self.page_size
        return payload + scales * self.layer_num
"""

MXFP8_PLAN_NEW = '''    def get_size_per_token(self):
        payload = super().get_size_per_token()
        scales = (self.k_sf_page_bytes + self.v_sf_page_bytes) // self.page_size
        return payload + scales * self.layer_num

    @classmethod
    def plan_size_per_token(cls, device_pool, mtp_draft_device_pools=()):
        payload = super().plan_size_per_token(
            device_pool, mtp_draft_device_pools
        )
        scales = (
            device_pool.k_scale_buffer[0][0].numel()
            + device_pool.v_scale_buffer[0][0].numel()
        ) // device_pool.page_size
        layer_num = device_pool.layer_num + len(mtp_draft_device_pools)
        return payload + scales * layer_num
'''


# ---------------------------------------------------------------------------
# pool_host/mamba.py: plan size, rounded capacity and page runs
# ---------------------------------------------------------------------------
MAMBA_IMPORT_OLD = """from sglang.srt.mem_cache.pool_host.base import (
    HostKVCache,
    host_memory_budget_bytes,
    sync_fixed_hicache_size,
    synchronized,
)
"""

MAMBA_IMPORT_NEW = """from sglang.srt.mem_cache.pool_host.base import (
    HostBacking,
    HostKVCache,
    host_memory_budget_bytes,
    resolve_host_capacity,
    sync_fixed_hicache_size,
    synchronized,
)
"""

MAMBA_INIT_OLD = """        self.size_per_token = self.get_size_per_token()

        if host_size > 0:
            self.size = sync_fixed_hicache_size(
                int(host_size * 1e9 // self.size_per_token), host_size
            )
        else:
            self.size = int(device_pool.size * host_to_device_ratio)

        self.page_num = self.size // self.page_size + 1
        self.size = self.page_num * self.page_size
"""

MAMBA_INIT_NEW = """        self.size_per_token = self.get_size_per_token()
        self.size, self.page_num = resolve_host_capacity(
            self.size_per_token,
            host_to_device_ratio,
            host_size,
            device_pool.size,
            self.page_size,
        )
"""

MAMBA_SIZE_OLD = """    def get_size_per_token(self):
        conv_total_size = sum(
            conv_elem_size * self.conv_dtype.itemsize
            for conv_elem_size in self.conv_state_elem_sizes
        )
        temporal_size = self.temporal_state_elem_size * self.temporal_dtype.itemsize
        # Side-state rows are per-slot, not per-layer: each entry is already a
        # single layer's view, so its own row size is added once.
        side_size = sum(
            state[0].numel() * state.element_size()
            for state in self.slot_state_device_tensors
        )
        return (conv_total_size + temporal_size) * self.num_mamba_layers + side_size

    def get_ksize_per_token(self):
        return self.get_size_per_token()
"""

MAMBA_SIZE_NEW = '''    def get_size_per_token(self):
        return self.plan_size_per_token(
            self.device_pool, self.slot_state_device_tensors
        )

    @classmethod
    def plan_size_per_token(cls, device_pool, slot_state_device_tensors=None):
        conv_state_elem_sizes = [
            int(np.prod(conv_state.shape[2:]))
            for conv_state in device_pool.mamba_cache.conv
        ]
        temporal_state_elem_size = int(
            np.prod(device_pool.mamba_cache.temporal.shape[2:])
        )
        conv_dtype = device_pool.mamba_cache.conv[0].dtype
        temporal_dtype = device_pool.mamba_cache.temporal.dtype
        if slot_state_device_tensors is None:
            slot_state_device_tensors = [
                state
                for sibling in device_pool._slot_siblings
                for _, state, _, _ in sibling.iter_transfer_state_entries()
            ]
        conv_total_size = sum(
            conv_elem_size * conv_dtype.itemsize
            for conv_elem_size in conv_state_elem_sizes
        )
        temporal_size = temporal_state_elem_size * temporal_dtype.itemsize
        side_size = sum(
            state[0].numel() * state.element_size()
            for state in slot_state_device_tensors
        )
        return (
            (conv_total_size + temporal_size) * device_pool.num_mamba_layers
            + side_size
        )

    @classmethod
    def plan_host_backing(
        cls, *, device_pool, host_to_device_ratio, host_size
    ) -> HostBacking:
        size_per_token = cls.plan_size_per_token(device_pool)
        size, page_num = resolve_host_capacity(
            size_per_token, host_to_device_ratio, host_size, device_pool.size, 1
        )
        return HostBacking(
            size=size,
            page_num=page_num,
            size_per_token=size_per_token,
            nbytes=size * size_per_token,
        )

    def get_ksize_per_token(self):
        return self.get_size_per_token()

    def page_contiguous_segments(
        self, index
    ) -> Optional[list[torch.Tensor]]:
        """Per-buffer runs of one Mamba state page, in stored byte order."""
        index = int(index)
        page = self.page_size
        segments = []
        if self.layout in ("page_first", "page_first_direct"):
            for segment in self._iter_page_tensors(index):
                if not segment.is_contiguous():
                    return None
                segments.append(segment.flatten())
        elif self.layout == "layer_first":
            # get_data_page concatenates (layer, page) runs per buffer, then
            # the per-slot side-state rows.
            for buffer in (self.temporal_buffer, *self.conv_buffer):
                for layer in range(self.num_mamba_layers):
                    segment = buffer[layer, index : index + page]
                    if not segment.is_contiguous():
                        return None
                    segments.append(segment.flatten())
            for state_buf in self.slot_state_buffers:
                segment = state_buf[index : index + page]
                if not segment.is_contiguous():
                    return None
                segments.append(segment.flatten())
        else:
            return None
        expected = page * self.size_per_token
        if sum(s.numel() * s.element_size() for s in segments) != expected:
            return None
        return segments
'''

MAMBA_EDITS = [
    (MAMBA_IMPORT_OLD, MAMBA_IMPORT_NEW),
    (MAMBA_INIT_OLD, MAMBA_INIT_NEW),
    (MAMBA_SIZE_OLD, MAMBA_SIZE_NEW),
]


# ---------------------------------------------------------------------------
# memory_pool_host.py: page-pool runs and exact pinned bytes
# ---------------------------------------------------------------------------
PAGED_POOL_OLD = """    def get_data_page(self, index, flat=True):
        index = int(index) // self.slot_page_size
        if self.layout == "layer_first":
            data_page = torch.stack(
                [self.kv_buffer[i][index] for i in range(self.layer_num)]
            )
"""


PAGED_POOL_NEW = '''    def pinned_backing_bytes(self) -> int:
        """Pinned bytes of the page rows this pool really allocates."""
        return max(
            0,
            int(self.layer_num)
            * int(self.num_host_pages)
            * int(self.item_bytes),
        )

    def page_contiguous_segments(
        self, index
    ) -> Optional[list[torch.Tensor]]:
        """Per-layer page rows in stored byte order, or None."""
        page = int(index) // self.slot_page_size
        if self.layout == "layer_first":
            rows = [self.kv_buffer[layer][page] for layer in range(self.layer_num)]
        elif self.layout in ("page_first", "page_first_direct"):
            rows = [self.kv_buffer[page]]
        else:
            return None
        segments = []
        for row in rows:
            if not row.is_contiguous():
                return None
            segments.append(row.flatten())
        if (
            sum(s.numel() * s.element_size() for s in segments)
            != self.layer_num * self.item_bytes
        ):
            return None
        return segments

    def get_data_page(self, index, flat=True):
        index = int(index) // self.slot_page_size
        if self.layout == "layer_first":
            data_page = torch.stack(
                [self.kv_buffer[i][index] for i in range(self.layer_num)]
            )
'''


# ---------------------------------------------------------------------------
# pool_host/qsa.py: plan the indexer backing from the anchor page count
# ---------------------------------------------------------------------------
QSA_IMPORT_OLD = """from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
"""

QSA_IMPORT_NEW = """from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.srt.mem_cache.pool_host.base import HostBacking
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
"""

QSA_INIT_OLD = """        page_size = anchor_host.page_size
        ratio = device_pool.qsa_compress_ratio
        if page_size % ratio:
            raise ValueError(
                "QSA HiCache pages must be divisible by the compress ratio"
            )
        self.device_pool = device_pool
        pools = (device_pool, *mtp_draft_device_pools)
        buffers = [b for pool in pools for b in pool.qsa_compressed_k_buffer_pool]
        if not buffers:
            raise ValueError("QSA HiCache requires at least one local indexer layer")
        item_bytes = buffers[0][0].nbytes * (page_size // ratio)
        if any(
            pool.qsa_compress_ratio != ratio
            or any(
                b[0].nbytes * (page_size // ratio) != item_bytes
                for b in pool.qsa_compressed_k_buffer_pool
            )
            for pool in pools
        ):
            raise ValueError("Packed QSA indexer pools must share the same page shape")
"""

QSA_INIT_NEW = """        page_size = anchor_host.page_size
        self.device_pool = device_pool
        buffers, item_bytes = self._page_shape(
            device_pool, page_size, mtp_draft_device_pools
        )
"""

QSA_METHODS_OLD = """    def get_size_per_token(self):
        return self.layer_num * self.item_bytes // self.slot_page_size
"""

QSA_METHODS_NEW = '''    @staticmethod
    def _page_shape(device_pool, page_size, mtp_draft_device_pools=()):
        ratio = device_pool.qsa_compress_ratio
        if page_size % ratio:
            raise ValueError(
                "QSA HiCache pages must be divisible by the compress ratio"
            )
        pools = (device_pool, *mtp_draft_device_pools)
        buffers = [b for pool in pools for b in pool.qsa_compressed_k_buffer_pool]
        if not buffers:
            raise ValueError("QSA HiCache requires at least one local indexer layer")
        item_bytes = buffers[0][0].nbytes * (page_size // ratio)
        if any(
            pool.qsa_compress_ratio != ratio
            or any(
                b[0].nbytes * (page_size // ratio) != item_bytes
                for b in pool.qsa_compressed_k_buffer_pool
            )
            for pool in pools
        ):
            raise ValueError("Packed QSA indexer pools must share the same page shape")
        return buffers, item_bytes

    @classmethod
    def plan_host_backing(
        cls,
        *,
        device_pool,
        anchor_page_num,
        page_size,
        mtp_draft_device_pools=(),
    ) -> HostBacking:
        buffers, item_bytes = cls._page_shape(
            device_pool, page_size, mtp_draft_device_pools
        )
        size = int(anchor_page_num) * int(page_size)
        nbytes = len(buffers) * int(anchor_page_num) * int(item_bytes)
        return HostBacking(
            size=size,
            page_num=int(anchor_page_num),
            size_per_token=nbytes // max(1, size),
            nbytes=nbytes,
        )

    def get_size_per_token(self):
        return self.layer_num * self.item_bytes // self.slot_page_size
'''


def patch_host_pools(root: Path) -> None:
    src = root / "python/sglang/srt/mem_cache"
    patch_file(src / "pool_host/base.py", *BASE_EDITS)
    patch_file(src / "pool_host/mha.py", *MHA_EDITS)
    patch_file(src / "pool_host/mha_mxfp8.py", (MXFP8_PLAN_OLD, MXFP8_PLAN_NEW))
    patch_file(src / "pool_host/mamba.py", *MAMBA_EDITS)
    patch_file(src / "memory_pool_host.py", (PAGED_POOL_OLD, PAGED_POOL_NEW))
    patch_file(
        src / "pool_host/qsa.py",
        (QSA_IMPORT_OLD, QSA_IMPORT_NEW),
        (QSA_INIT_OLD, QSA_INIT_NEW),
        (QSA_METHODS_OLD, QSA_METHODS_NEW),
    )


# ---------------------------------------------------------------------------
# hicache_storage.py: direct segment I/O, no pinned dummy pages
# ---------------------------------------------------------------------------
READ_PAGE_OLD = '''    def _read_page(self, pool_name: str, key: str, host_pool, page_offset: int) -> bool:
        """Read one page from storage into host_pool at page_offset."""
        storage_key = self._log_key(pool_name, key)
        data_page = self.get(storage_key, host_pool.get_dummy_flat_data_page())
        if data_page is None:
            return False
        host_pool.set_from_flat_data_page(page_offset, data_page)
        return True

    def _write_page(
        self, pool_name: str, key: str, host_pool, page_offset: int
    ) -> bool:
        """Write one page from host_pool at page_offset to storage as raw bytes."""
        storage_key = self._log_key(pool_name, key)
        data_page = host_pool.get_data_page(page_offset, flat=True)
        return self.set(storage_key, data_page)
'''

READ_PAGE_NEW = '''    def _note_scratch(self, delta: int) -> None:
        budget = getattr(self, "staging_budget", None)
        if budget is not None:
            budget.note_scratch_live(delta)

    def _read_into_segments(self, storage_key: str, segments) -> bool:
        """Read the stored page bytes straight into the pool's page runs."""
        suffixed = self._get_suffixed_key(storage_key)
        tensor_path = os.path.join(self.file_path, f"{suffixed}.bin")
        total = sum(int(segment.numel() * segment.element_size()) for segment in segments)
        try:
            with open(tensor_path, "rb", buffering=0) as f:
                if os.fstat(f.fileno()).st_size != total:
                    # Check the whole page before touching the pool: a torn
                    # file must not leave a half-written staging page behind.
                    raise IOError(f"Size mismatch for {suffixed}")
                for segment in segments:
                    buf = memoryview(
                        segment.view(torch.uint8).contiguous().numpy()
                    )
                    if f.readinto(buf) != buf.nbytes:
                        raise IOError(f"Short read for {suffixed}")
            self._evictor.touch(suffixed, tensor_path)
            if self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            return True
        except FileNotFoundError:
            if self.metadata_cache is not None:
                self.metadata_cache.remove(suffixed)
            logger.warning(f"Failed to fetch {storage_key} from HiCacheFile storage.")
            return False
        except OSError as exc:
            logger.warning(
                f"Failed to fetch {storage_key} from HiCacheFile storage: {exc}"
            )
            return False

    @staticmethod
    def _write_all_bytes(f, view, label: str) -> None:
        """Write every byte of ``view``; a short positive count continues.

        ``FileIO.write`` may return a short positive count, so a page writer
        must retry with the bytes not yet written instead of dropping the
        remainder.  Zero progress, an invalid count or an I/O error raises:
        the caller removes only its temp file and releases its reservation
        before any rename or storage commit.
        """
        total = view.nbytes
        written = 0
        while written < total:
            count = f.write(view[written:])
            if not isinstance(count, int) or isinstance(count, bool):
                raise IOError(f"Invalid write count for {label}: {count!r}")
            if count <= 0 or count > total - written:
                raise IOError(
                    f"Short write for {label}: {count} of {total - written}"
                )
            written += count

    def _write_segments(self, storage_key: str, segments) -> bool:
        """Write the stored page bytes from the pool's page runs."""
        suffixed = self._get_suffixed_key(storage_key)
        tensor_path = os.path.join(self.file_path, f"{suffixed}.bin")
        if self.exists(storage_key):
            self._evictor.touch(suffixed, tensor_path)
            return True
        total = sum(int(s.numel() * s.element_size()) for s in segments)
        tmp_path = None
        reserved = False
        try:
            if not self._evictor.reserve(suffixed, total, key=storage_key):
                return False
            reserved = True
            tmp_path = os.path.join(self.file_path, f".{uuid.uuid4().hex}.tmp")
            with open(tmp_path, "wb", buffering=0) as f:
                for segment in segments:
                    self._write_all_bytes(
                        f,
                        memoryview(
                            segment.view(torch.uint8).contiguous().numpy()
                        ),
                        suffixed,
                    )
                if os.fstat(f.fileno()).st_size != total:
                    # A rename publishes a complete page only.
                    raise IOError(f"Short file for {suffixed}")
            os.replace(tmp_path, tensor_path)
            self._evictor.commit(suffixed)
            if self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            return True
        except Exception as e:
            logger.error(f"Failed to save tensor {storage_key}: {e}")
            if reserved:
                self._evictor.abort(suffixed)
            if tmp_path is not None:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if self.metadata_cache is not None:
                self.metadata_cache.remove(suffixed)
            return False

    def _read_page(self, pool_name: str, key: str, host_pool, page_offset: int) -> bool:
        """Read one page from storage into host_pool at page_offset."""
        storage_key = self._log_key(pool_name, key)
        segments_of = getattr(host_pool, "page_contiguous_segments", None)
        segments = segments_of(page_offset) if segments_of is not None else None
        if segments is not None:
            return self._read_into_segments(storage_key, segments)
        scratch_of = getattr(host_pool, "get_pageable_scratch_page", None)
        target = (
            scratch_of()
            if scratch_of is not None
            else host_pool.get_dummy_flat_data_page()
        )
        page_bytes = int(target.numel() * target.element_size())
        self._note_scratch(page_bytes)
        try:
            data_page = self.get(storage_key, target)
        except OSError as exc:
            logger.warning(
                f"Failed to fetch {storage_key} from HiCacheFile storage: {exc}"
            )
            return False
        finally:
            self._note_scratch(-page_bytes)
        if data_page is None:
            return False
        host_pool.set_from_flat_data_page(page_offset, data_page)
        return True

    def _write_page(
        self, pool_name: str, key: str, host_pool, page_offset: int
    ) -> bool:
        """Write one page from host_pool at page_offset to storage as raw bytes."""
        storage_key = self._log_key(pool_name, key)
        segments_of = getattr(host_pool, "page_contiguous_segments", None)
        segments = segments_of(page_offset) if segments_of is not None else None
        if segments is not None:
            return self._write_segments(storage_key, segments)
        data_page = host_pool.get_data_page(page_offset, flat=True)
        return self.set(storage_key, data_page)

    def batch_get_segments(
        self,
        keys: List[str],
        segments_per_key: List[Any],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        """Read KV pages straight into caller-provided page runs."""
        results: List[bool] = []
        for key, segments in zip(keys, segments_per_key or [None] * len(keys)):
            if segments is None:
                results.append(False)
                continue
            results.append(self._read_into_segments(key, segments))
        return results
'''


# ---------------------------------------------------------------------------
# storage/file/lru_file_evictor.py: exact successful-unlink eviction totals
# ---------------------------------------------------------------------------
EVICTOR_IMPORTS_OLD = """import argparse
import logging
import os
import threading
from collections import OrderedDict
from typing import Any, Callable, Optional, Set, Tuple
"""

EVICTOR_IMPORTS_NEW = """import argparse
import itertools
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional, Set, Tuple
"""

EVICTOR_SNAPSHOT_TYPE = '''# One process-wide source id per evictor: a collector can tell a replacement
# backend from the one already counted, so its totals add to the exported
# series instead of resetting or replaying them.
_EVICTION_SOURCE_IDS = itertools.count(1)


@dataclass(frozen=True)
class FileEvictionSnapshot:
    """Paired cumulative eviction totals for one HiCacheFile backend.

    ``files`` and ``logical_bytes`` advance together, once per managed
    committed file the LRU successfully unlinked (startup trim included).
    ``source`` identifies the backend instance that produced them, so the
    storage collector can accumulate increments across replacement.
    """

    source: int
    files: int
    logical_bytes: int


'''

EVICTOR_INIT_OLD = """        self._lru: OrderedDict[str, int] = OrderedDict()
        self._pending_writes: Set[str] = set()
        self._total_bytes: int = 0
        self._lock = threading.Lock()
"""

EVICTOR_INIT_NEW = """        self._lru: OrderedDict[str, int] = OrderedDict()
        self._pending_writes: Set[str] = set()
        self._total_bytes: int = 0
        self._lock = threading.Lock()
        # Cumulative eviction telemetry: exactly the committed files this
        # evictor successfully unlinked and their tracked logical bytes. The
        # short telemetry lock is separate from the eviction I/O lock so a
        # metrics poll never waits behind a long eviction pass.
        self._eviction_source = next(_EVICTION_SOURCE_IDS)
        self._eviction_lock = threading.Lock()
        self._evicted_files = 0
        self._evicted_bytes = 0
"""

EVICTOR_METHODS = '''    def eviction_snapshot(self) -> FileEvictionSnapshot:
        """Paired cumulative ``(source, files, logical bytes)`` for the collector.

        Takes only the small telemetry lock: the eviction/filesystem lock and
        any file I/O are untouched, so a periodic metrics poll cannot stall
        behind a long eviction pass.
        """
        with self._eviction_lock:
            return FileEvictionSnapshot(
                self._eviction_source, self._evicted_files, self._evicted_bytes
            )

    def _record_eviction(self, logical_bytes: int) -> None:
        """Count one successfully unlinked committed victim. Caller holds _lock."""
        with self._eviction_lock:
            self._evicted_files += 1
            self._evicted_bytes += logical_bytes

'''

EVICTOR_VICTIM_OLD = """        tensor_path = os.path.join(self.file_path, f"{evict_stem}.bin")
        try:
            os.remove(tensor_path)
            freed = evict_size
"""

EVICTOR_VICTIM_NEW = """        tensor_path = os.path.join(self.file_path, f"{evict_stem}.bin")
        removed = False
        try:
            os.remove(tensor_path)
            removed = True
            freed = evict_size
"""

EVICTOR_VICTIM_TAIL_OLD = """        self._total_bytes -= evict_size
        return "evicted", freed
"""

EVICTOR_VICTIM_TAIL_NEW = """        self._total_bytes -= evict_size
        if removed:
            # Only a real successful unlink of a tracked committed file is an
            # eviction; a missing victim or a failed unlink is not.
            self._record_eviction(evict_size)
        return "evicted", freed
"""

STORAGE_GET_STATS_OLD = '''            logger.error(f"Failed to clear HiCacheFile storage: {e}")
            return False
'''

STORAGE_GET_STATS_NEW = STORAGE_GET_STATS_OLD + '''
    def get_stats(self):
        """Paired cumulative file-eviction totals for the storage collector.

        ``HiCacheFile`` is the backend that reclaims managed files, so it
        publishes its evictor's cumulative snapshot here. Reading it takes
        only the evictor's small telemetry lock; the eviction I/O lock is
        never held across a metrics poll. A backend replaced in the same
        process gets a new source id, which the collector accumulates onto
        the existing series instead of resetting it.
        """
        from sglang.srt.observability.metrics_collector import StorageMetrics

        return StorageMetrics(file_evictions=self._evictor.eviction_snapshot())
'''


def patch_evictor(root: Path) -> None:
    path = root / "python/sglang/srt/mem_cache/storage/file/lru_file_evictor.py"
    patch_file(
        path,
        (EVICTOR_IMPORTS_OLD, EVICTOR_IMPORTS_NEW),
        (EVICTOR_INIT_OLD, EVICTOR_INIT_NEW),
        (EVICTOR_VICTIM_OLD, EVICTOR_VICTIM_NEW),
        (EVICTOR_VICTIM_TAIL_OLD, EVICTOR_VICTIM_TAIL_NEW),
    )
    insert_before(path, "class LRUFileEvictor:", EVICTOR_SNAPSHOT_TYPE)
    insert_before(path, "    def _fs_stats(self) -> Optional[tuple]:", EVICTOR_METHODS)


def patch_storage(root: Path) -> None:
    patch_file(
        root / "python/sglang/srt/mem_cache/hicache_storage.py",
        (READ_PAGE_OLD, READ_PAGE_NEW),
        (STORAGE_GET_STATS_OLD, STORAGE_GET_STATS_NEW),
    )


# ---------------------------------------------------------------------------
# managers/cache_controller.py: generic page get without pinned dummies
# ---------------------------------------------------------------------------
GENERIC_GET_OLD = '''    # todo: deprecate
    def _generic_page_get(
        self, operation, hash_values, host_indices, extra_info=None
    ) -> int:
        dummy_page_dst = [
            self.storage_host_pool.get_dummy_flat_data_page() for _ in hash_values
        ]
        page_data = self.storage_backend.batch_get(hash_values, dummy_page_dst)
        if page_data is None:
            return 0
        count = 0
        for i in range(len(hash_values)):
            if page_data[i] is None:
                logger.warning(
                    f"Prefetch operation {operation.request_id} failed to retrieve page {hash_values[i]}."
                )
                break
            if operation.is_terminated():
                break
            self.storage_host_pool.set_from_flat_data_page(
                host_indices[i * self.page_size],
                page_data[i],
            )
            count += 1
        return count
'''

GENERIC_GET_NEW = '''    # todo: deprecate
    def _generic_page_get(
        self, operation, hash_values, host_indices, extra_info=None
    ) -> int:
        segments_of = getattr(
            self.storage_host_pool, "page_contiguous_segments", None
        )
        if segments_of is None:
            return self._generic_page_get_dummy(
                operation, hash_values, host_indices
            )
        read_segments = getattr(self.storage_backend, "batch_get_segments", None)
        count = 0
        for i in range(len(hash_values)):
            if operation.is_terminated():
                break
            index = int(host_indices[i * self.page_size].item())
            segments = segments_of(index)
            if read_segments is not None and segments is not None:
                # File backend: bytes go straight into the staging page.
                ok = bool(
                    read_segments([hash_values[i]], [segments], extra_info)[0]
                )
            else:
                # One bounded pageable scratch page, never a pinned dummy.
                scratch = self.storage_host_pool.get_pageable_scratch_page()
                page_bytes = int(scratch.numel() * scratch.element_size())
                budget = getattr(self, "staging_budget", None)
                if budget is not None:
                    budget.note_scratch_live(page_bytes)
                try:
                    page_data = self.storage_backend.batch_get(
                        [hash_values[i]], [scratch]
                    )
                finally:
                    if budget is not None:
                        budget.note_scratch_live(-page_bytes)
                page = page_data[0] if page_data else None
                if page is not None:
                    self.storage_host_pool.set_from_flat_data_page(index, page)
                ok = page is not None
            if not ok:
                logger.warning(
                    f"Prefetch operation {operation.request_id} failed to retrieve page {hash_values[i]}."
                )
                break
            count += 1
        return count

    def _generic_page_get_dummy(
        self, operation, hash_values, host_indices, extra_info=None
    ) -> int:
        dummy_page_dst = [
            self.storage_host_pool.get_dummy_flat_data_page() for _ in hash_values
        ]
        page_data = self.storage_backend.batch_get(hash_values, dummy_page_dst)
        if page_data is None:
            return 0
        count = 0
        for i in range(len(hash_values)):
            if page_data[i] is None:
                logger.warning(
                    f"Prefetch operation {operation.request_id} failed to retrieve page {hash_values[i]}."
                )
                break
            if operation.is_terminated():
                break
            self.storage_host_pool.set_from_flat_data_page(
                host_indices[i * self.page_size],
                page_data[i],
            )
            count += 1
        return count
'''


def patch_cache_controller(root: Path) -> None:
    patch_file(
        root / "python/sglang/srt/managers/cache_controller.py",
        (GENERIC_GET_OLD, GENERIC_GET_NEW),
    )


# ---------------------------------------------------------------------------
# hybrid_pool_assembler.py: pre-pin backing plan for the audited stack
# ---------------------------------------------------------------------------
STRATEGY_OLD = """class StackStrategy:
    def matches(self, kvcache: Any, components: set[ComponentType]) -> bool:
        raise NotImplementedError
"""

STRATEGY_NEW = '''class StackStrategy:
    def matches(self, kvcache: Any, components: set[ComponentType]) -> bool:
        raise NotImplementedError

    def plan_buffer_backing(self, *, kvcache: Any, params: Any):
        """Rounded pinned backing for a buffer-only stack, before any pin.

        Return a ``BufferBackingPlan`` when this strategy can resolve its
        host pools from the device pools and memory configuration alone;
        ``None`` keeps the post-pin registration only.
        """
        return None
'''

MAMBA_PLAN_OLD = """class _MambaStrategy(StackStrategy):
    def matches(self, kvcache, components):
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        return isinstance(kvcache, HybridLinearKVPool) and components == {
            ComponentType.FULL,
            ComponentType.MAMBA,
        }
"""

MAMBA_PLAN_NEW = '''class _MambaStrategy(StackStrategy):
    def matches(self, kvcache, components):
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        return isinstance(kvcache, HybridLinearKVPool) and components == {
            ComponentType.FULL,
            ComponentType.MAMBA,
        }

    def plan_buffer_backing(self, *, kvcache, params):
        """Mirror build_hybrid_mamba_stack's host sizing without allocating."""
        from sglang.srt.mem_cache.buffer_mode.pipeline import BufferBackingPlan
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
        from sglang.srt.mem_cache.pool_host.qsa import QSAIndexerPoolHost
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

        qsa_pool = kvcache if isinstance(kvcache, QSATokenToKVPool) else None
        if getattr(kvcache, "use_mla", False):
            # The MLA host pool has its own override-dim/DCP sizing; leave it
            # to the post-pin registration (and its cap check).
            return None
        kv_pool = kvcache.full_kv_pool
        mamba_pool = params.req_to_token_pool.mamba_pool
        qsa_draft_pools = params.mtp_draft_device_pools if qsa_pool is not None else ()
        mtp_draft_device_pools = tuple(
            pool.full_kv_pool if isinstance(pool, HybridLinearKVPool) else pool
            for pool in params.mtp_draft_device_pools
        )
        kv_host_size, mamba_host_size = None, 0
        if get_memory().hicache_size > 0:
            kv_host_size, mamba_host_size = _split_hicache_size(
                get_memory().hicache_size, (kv_pool, mamba_pool)
            )
        if qsa_pool is not None and kv_host_size is not None:
            kv_bytes = sum(kv_pool.get_kv_size_bytes())
            index_bytes = sum(
                b.nbytes
                for pool in (qsa_pool, *qsa_draft_pools)
                for b in pool.qsa_compressed_k_buffer_pool
            )
            kv_host_size *= kv_bytes / (kv_bytes + index_bytes)
        kv_host_cls = get_mha_host_pool_cls(kv_pool)
        kv_backing = kv_host_cls.plan_host_backing(
            device_pool=kv_pool,
            host_to_device_ratio=get_memory().hicache_ratio,
            host_size=0 if kv_host_size is None else kv_host_size,
            page_size=params.page_size,
            mtp_draft_device_pools=mtp_draft_device_pools,
        )
        mamba_backing = MambaPoolHost.plan_host_backing(
            device_pool=mamba_pool,
            host_to_device_ratio=get_memory().hicache_ratio,
            host_size=mamba_host_size,
        )
        pools = [
            (PoolName.KV, kv_backing.nbytes),
            (PoolName.MAMBA, mamba_backing.nbytes),
        ]
        if qsa_pool is not None:
            indexer_backing = QSAIndexerPoolHost.plan_host_backing(
                device_pool=qsa_pool,
                anchor_page_num=kv_backing.page_num,
                page_size=params.page_size,
                mtp_draft_device_pools=qsa_draft_pools,
            )
            pools.append((PoolName.INDEXER, indexer_backing.nbytes))
        return BufferBackingPlan(
            pools=pools,
            kv_page_bytes=int(params.page_size) * kv_backing.size_per_token,
        )
'''

ATTACH_OLD = """    try:
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        components = set(cache.components.keys())
        strategy = _select_strategy(kvcache, components)
        result = strategy.build(
"""

ATTACH_NEW = """    try:
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        components = set(cache.components.keys())
        strategy = _select_strategy(kvcache, components)
        if get_memory().hicache_host_memory_mode == "buffer_only":
            from sglang.srt.mem_cache.buffer_mode.pipeline import (
                BufferStagingBudget,
                _staging_budget_limit_bytes,
            )

            plan = strategy.plan_buffer_backing(kvcache=kvcache, params=params)
            if plan is not None:
                # Reserve the rounded backing before the first host pool pins
                # memory: an over-budget configuration raises here, not after
                # several pools are already pinned.
                cache._trial_staging_budget = BufferStagingBudget.from_plan(
                    plan, _staging_budget_limit_bytes()
                )
        result = strategy.build(
"""


def patch_assembler(root: Path) -> None:
    patch_file(
        root / "python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py",
        (STRATEGY_OLD, STRATEGY_NEW),
        (MAMBA_PLAN_OLD, MAMBA_PLAN_NEW),
        (ATTACH_OLD, ATTACH_NEW),
    )


def patch_trial(root: Path) -> None:
    patch_file(
        root / "python/sglang/srt/mem_cache/buffer_mode/pipeline.py",
        *TRIAL_PIPELINE_EDITS,
    )
    patch_cache(root)
    patch_metrics(root)
    patch_host_pools(root)
    patch_evictor(root)
    patch_storage(root)
    patch_cache_controller(root)
    patch_assembler(root)


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
    if not (root / "python/sglang/srt/mem_cache/buffer_mode/pipeline.py").is_file():
        raise SystemExit(f"not an SGLang tree: {root}")
    profile = os.environ.get("SGLANG_BACKPORT_PROFILE", "production")
    if profile == "production":
        patch_production(root)
        return 0
    if profile != "hicache-trial":
        raise SystemExit(f"unknown SGLANG_BACKPORT_PROFILE: {profile!r}")
    patch_trial(root)
    print("hicache-stream: trial budgeted write/restore windows applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
