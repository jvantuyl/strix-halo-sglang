#!/usr/bin/env python3
"""Live short-prefix parity probe for the opt-in HiCache trial.

This is the real-mode entry point for the M1 fixture. It talks to a running
private trial server (no host port publishing) and checks that the unified
cache's cold and GPU-resident paths reproduce the verified native reference
exactly, before any disk qualification.

Launch the private trial first (see "HiCache trial: short parity" in
docs/RUNNING_QWEN38.md). The server must run the `hicache-trial` image with
`--enable-hierarchical-cache --hicache-host-memory-mode buffer_only
--hicache-storage-backend file --schedule-policy fsched` and real NEXTN
3/1/4, at context 262,144 and the full 524,288-token device KV pool.

    # inside the private trial container, or with a host-reachable URL
    HICACHE_TRIAL_CONTAINER=hicache-m1-pjg0jO \\
        python3 tests/live_hicache_short_parity.py --out parity.json

    # host-reachable alternative
    SGLANG_URL=http://127.0.0.1:18038 python3 tests/live_hicache_short_parity.py

The fixture is fixed: 1,985 IDs from
`random.Random(1771).choices(range(256, 12000), k=1985)`, greedy with
sampling seed 1234, ignore_eos, 24 new tokens. Arms are fresh salt A, fresh
salt B, then A again with the device cache resident. All three must return
the same 24 IDs whose compact JSON SHA-256 is
`d278073d061aee2c8b340da75d11962b12f1894b436c04ee1bf6bd74aab0cdde`,
cold arms report zero cached tokens, and the third reports
`device: 1984, host: 0, storage: 0` with real draft verification. Any
mismatch is printed with the raw IDs and the first differing index; this
script never retries until it passes.

`--disk` runs the disk-only arm instead: one cold request, wait until every
staging lease is drained and the compound file record is written and
acknowledged, `/flush_cache` (private GPU eviction that must leave the files
alone), then the same request again. It must report
`storage: 1984, host: 0, device: 0` with the same 24 IDs and real NEXTN
verification. The server needs `--enable-metrics` and a fresh file store;
`HICACHE_STORAGE_DIR` (host-reachable) or `HICACHE_TRIAL_CONTAINER` names the
store to count.

Each request also samples the actual-use counters before and after its
`/generate`, so the outcome and component units belong to that logical
request and not to a background batch. A cold arm must add exactly one
`miss`; the disk restore exactly one `disk` outcome with
`cached_tokens_details.storage` FULL tokens, one disk Mamba checkpoint and
`span / page_size` disk QSA pages labelled `co_restore="true"`; the
device-resident arm exactly one `gpu` outcome with GPU FULL tokens, one GPU
Mamba checkpoint and GPU QSA pages labelled `co_restore="false"`. A missing
actual-use series is a failure (the server predates the accounting patch),
and no arm may add a second outcome for the same request.

`--fixture 96k --disk` is the streamed M2 case: 96,000 IDs from
`random.Random(96000).choices(range(256, 12000), k=96000)`. The cold arm is
the fresh reference (its 24 IDs are captured in the same profile); the
restored arm must report the storage tier only (`host: 0, device: 0`),
match the cold IDs exactly and verify drafts. The same store sizes and the
`sglang:hicache_staging_*` gauges are recorded for M3 sizing; the pinned
high-water must stay at or below the 512 MiB budget
(`SGLANG_HICACHE_STAGING_BUDGET_BYTES=536870912`) and the post-drain lease
and host-prefix counters must be zero.

`--fixture 8k` is the bounded first check for the terminal split: 8,192 IDs
(an exact page multiple) run cold, cold under a second salt, then the first
salt again with the device cache resident, which must report
`device: 8128, host: 0, storage: 0`. `--fixture 8k --disk` runs it against a
fresh file store instead (cold, drain, private eviction, storage-only
`storage: 8128`). The cold arm's 24 IDs are the oracle; there is no stored
reference for this fixture.

`--fixture full --disk` is the M3 full-context case: 262,081 IDs from
`random.Random(262081).choices(range(256, 12000), k=262081)` against the full
262,144-token context and the effective 524,288-token device KV pool. The
page-aligned span is `page_align(262,081 - 1) = 262,080` (4,095 pages). The
prompt ends one token past that page floor, so the trial terminal split caps
the final chunk at 262,080 and runs the last token as its own suffix; the
recurrent checkpoint is captured at that aligned last position and the cold
producer's final prefill (one token) has the same shape the restore processes.
Without the split the chunk ends at 262,081, which is not the depth its
page-aligned insert key names. The cold arm is the ID oracle and both arms
must fit prompt + 24 outputs inside 262,144. One full-size store is about
7-12 GB, so this arm checks the private store filesystem's free space before
writing and bounds the finished record by a 16 GiB envelope; it never deletes
anything. The same 512 MiB staging cap applies, with both directions required
to use more than one window.

The restored token count is not arbitrary: a restore can only land on a
*recurrent* checkpoint, and the pipeline donates those at prefill extend
ends. With `fsched` (which pins `chunked_prefill_size=2048`) and NEXTN
reserving one 64-token page, extends would end on multiples of 1,984 tokens
(31-page boundaries), leaving a 96,000-ID prompt's page-aligned span
`page_align(96,000 - 1) = 95,936` without a checkpoint. The trial's terminal
split therefore caps an already-chunked prompt at `page_align(len - 1)`, so
the final 64 tokens of the 96,000 fixture (or the final token of the
262,081 fixture, whose page floor is 262,080) run as their own suffix and
the extend ends exactly on the span a restore can ask for. The cold arm
writes all KV page records (the pages it computed) and a checkpoint at every
extend end; the restored arm must report the same span. A checkpoint
captured at a deeper extend end is never published at a shallower insertion
key (that would key a state one page ahead of its depth), so an unreachable
endpoint shows up as a shorter restore rather than wrong IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import urllib.request

URL = os.environ.get("SGLANG_URL", "http://127.0.0.1:18038")
CONTAINER = os.environ.get("HICACHE_TRIAL_CONTAINER", "")
STORAGE_DIR = os.environ.get("HICACHE_STORAGE_DIR", "")
REFERENCE = "d278073d061aee2c8b340da75d11962b12f1894b436c04ee1bf6bd74aab0cdde"
STAGING_BUDGET_BYTES = 536870912
KV_PAGE_BYTES = 851968
FIXTURES = {
    "short": {
        "seed": 1771,
        "length": 1985,
        "span_end": 1984,
        "chunk_grid": 1984,
        "endpoint_page": 64,
        "expected_cached": 1984,
        "kv_pages": 31,
        "reference": REFERENCE,
    },
    # Bounded M2 first check: 8,192 IDs (an exact page multiple). The
    # terminal split puts the last 64 tokens in their own suffix, so the
    # checkpoint exists at the page-aligned span 8,128 and both the device
    # and disk arms must hit exactly there; a cold run of the same fixture is
    # the ID oracle (no stored reference). The cold prefill computes all 128
    # KV pages.
    "8k": {
        "seed": 8192,
        "length": 8192,
        "span_end": 8128,
        "chunk_grid": 1984,
        "endpoint_page": 64,
        "expected_cached": 8128,
        "kv_pages": 128,
        "reference": None,
    },
    # M2: 96,000 IDs. The page-aligned prefetch span is
    # page_align(96,000 - 1) = 95,936 tokens. The trial's terminal split caps
    # an already-chunked, page-aligned prompt at the last strictly interior
    # page boundary, so the last 64 tokens run as their own suffix and the
    # extend ends at 95,936, which is both the span and a donate point. The
    # cold run writes all 1,500 KV page records (1,500 * 851,968 B) plus one
    # checkpoint per extend end.
    "96k": {
        "seed": 96000,
        "length": 96000,
        "span_end": 95936,
        "chunk_grid": 1984,
        "endpoint_page": 64,
        "expected_cached": 95936,
        "kv_pages": 1500,
        "reference": None,
    },
    # M3: 262,081 IDs at the full 262,144-token context. The prompt is one
    # token past its 4,095-page span, so the terminal split caps the final
    # chunk at the page floor 262,080 (the deepest key a restore can ask for)
    # and runs the last token as a one-token suffix. Capturing at 262,081 and
    # keying the insert at 262,080 would publish a state from the wrong depth.
    # The cold arm writes all 4,095 KV page records plus one recurrent
    # checkpoint per extend end. One namespace is about 7-12 GB, inside the
    # 16 GiB planning envelope; the free-space check runs before the first
    # request and the envelope is checked on the finished record.
    "full": {
        "seed": 262081,
        "length": 262081,
        "span_end": 262080,
        "chunk_grid": 1984,
        "endpoint_page": 64,
        "expected_cached": 262080,
        "kv_pages": 4095,
        "reference": None,
        "context_fits": 262081 + 24,
        "store_envelope_bytes": 16 * 1024**3,
        # Measured 96k store is 4.3 GB; the full-size envelope plus the
        # existing 10 GiB host reserve and staging arena need real headroom.
        "min_free_bytes": 18 * 1024**3,
    },
}
POOLS = ("kv", "mamba", "indexer")
USE_SOURCES = ("disk", "host", "gpu")
USE_OUTCOMES = ("disk", "host", "gpu", "miss")
USE_OUTCOME_METRIC = "sglang:hicache_request_outcome_total"
USE_FULL_METRIC = "sglang:hicache_used_full_tokens_total"
USE_MAMBA_METRIC = "sglang:hicache_used_mamba_checkpoints_total"
USE_QSA_METRIC = "sglang:hicache_used_qsa_pages_total"
USE_METRIC_KEYS = (
    USE_OUTCOME_METRIC,
    USE_FULL_METRIC,
    USE_MAMBA_METRIC,
    USE_QSA_METRIC,
)
METRIC_KEYS = (
    "sglang:backuped_tokens_total",
    "sglang:hicache_backup_dropped_tokens_total",
    "sglang:hicache_host_used_tokens",
    "sglang:hicache_host_total_tokens",
    "sglang:prefetched_tokens_total",
    "sglang:storage_prefetch_hit_tokens_total",
    "sglang:storage_prefetch_unfulfilled_tokens_total",
    "sglang:storage_prefetch_deferred_tokens_total",
    "sglang:hicache_staging_limit_bytes",
    "sglang:hicache_staging_backing_bytes",
    "sglang:hicache_staging_reserved_bytes",
    "sglang:hicache_staging_pinned_allocated_bytes",
    "sglang:hicache_staging_pinned_current_bytes",
    "sglang:hicache_staging_pinned_peak_bytes",
    "sglang:hicache_staging_scratch_reserved_bytes",
    "sglang:hicache_staging_scratch_peak_bytes",
    "sglang:hicache_staging_high_water_bytes",
    "sglang:hicache_staging_leased_bytes",
    "sglang:hicache_staging_windows_write",
    "sglang:hicache_staging_windows_read",
    "sglang:hicache_staging_refusals",
)


def fixture_ids(name: str) -> list[int]:
    spec = FIXTURES[name]
    return random.Random(spec["seed"]).choices(range(256, 12000), k=spec["length"])


PROMPT_IDS = fixture_ids("short")


def post(path: str, payload: dict, timeout: int = 120) -> dict:
    body = json.dumps(payload).encode()
    if CONTAINER:
        args = [
            "docker", "exec", "-i", CONTAINER,
            "curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout),
            "-H", "Content-Type: application/json", "--data-binary", "@-",
            URL + path,
        ]
        out = subprocess.check_output(args, input=body, timeout=timeout + 15)
    else:
        request = urllib.request.Request(
            URL + path, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            out = response.read()
    return json.loads(out)


def get(path: str, timeout: int = 15):
    if CONTAINER:
        args = [
            "docker", "exec", CONTAINER,
            "curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout),
            URL + path,
        ]
        return json.loads(subprocess.check_output(args, timeout=timeout + 5))
    with urllib.request.urlopen(URL + path, timeout=timeout) as response:
        return json.loads(response.read())


def get_text(path: str, timeout: int = 15) -> str:
    if CONTAINER:
        args = [
            "docker", "exec", CONTAINER,
            "curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout),
            URL + path,
        ]
        return subprocess.check_output(args, timeout=timeout + 5).decode()
    with urllib.request.urlopen(URL + path, timeout=timeout) as response:
        return response.read().decode()


def post_raw(path: str, timeout: int = 120) -> str:
    if CONTAINER:
        args = [
            "docker", "exec", CONTAINER,
            "curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout),
            "-X", "POST", URL + path,
        ]
        return subprocess.check_output(args, timeout=timeout + 15).decode()
    request = urllib.request.Request(URL + path, data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode()


def metrics() -> dict:
    values: dict[str, float] = {}
    for line in get_text("/metrics").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in METRIC_KEYS:
            try:
                values[name] = values.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                continue
    return values


def use_metrics() -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """Raw actual-use series, keyed by metric name and its exact labels."""
    values: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for line in get_text("/metrics").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, brace, rest = line.partition("{")
        if name not in USE_METRIC_KEYS:
            continue
        label_text, sep, value = rest.rpartition("} ")
        if not brace or not sep:
            continue
        labels = []
        for part in label_text.split(","):
            key, _, raw = part.partition("=")
            labels.append((key.strip(), raw.strip().strip('"')))
        try:
            values[(name, tuple(labels))] = float(value)
        except ValueError:
            continue
    return values


def use_delta(before: dict, after: dict) -> dict:
    keys = set(before) | set(after)
    return {
        key: round(after.get(key, 0.0) - before.get(key, 0.0), 6)
        for key in keys
        if abs(after.get(key, 0.0) - before.get(key, 0.0)) > 1e-9
    }


def _use_total(delta: dict, name: str, **want: str) -> float:
    total = 0.0
    for (series, labels), value in delta.items():
        if series != name:
            continue
        label_map = dict(labels)
        if all(label_map.get(key) == value_ for key, value_ in want.items()):
            total += value
    return total


def use_row(delta: dict) -> dict:
    return {
        "outcomes": {
            outcome: _use_total(delta, USE_OUTCOME_METRIC, outcome=outcome)
            for outcome in USE_OUTCOMES
        },
        "full_tokens": {
            source: _use_total(delta, USE_FULL_METRIC, source=source)
            for source in USE_SOURCES
        },
        "mamba_checkpoints": {
            source: _use_total(delta, USE_MAMBA_METRIC, source=source)
            for source in USE_SOURCES
        },
        "qsa_pages": {
            f"{source}:{co_restore}": _use_total(
                delta, USE_QSA_METRIC, source=source, co_restore=co_restore
            )
            for source in USE_SOURCES
            for co_restore in ("true", "false")
        },
    }


def check_use(
    row: dict,
    label: str,
    problems: list[str],
    *,
    outcome: str,
    full: dict[str, int] | None = None,
    mamba: dict[str, int] | None = None,
    qsa: dict[tuple[str, str], int] | None = None,
) -> None:
    """Require exactly one logical outcome and the expected component units."""
    full = full or {}
    mamba = mamba or {}
    qsa = qsa or {}
    want_outcomes = {name: (1 if name == outcome else 0) for name in USE_OUTCOMES}
    want_full = {source: full.get(source, 0) for source in USE_SOURCES}
    want_mamba = {source: mamba.get(source, 0) for source in USE_SOURCES}
    want_qsa = {
        f"{source}:{co_restore}": qsa.get((source, co_restore), 0)
        for source in USE_SOURCES
        for co_restore in ("true", "false")
    }
    observed = {
        "outcomes": row["outcomes"],
        "full_tokens": row["full_tokens"],
        "mamba_checkpoints": row["mamba_checkpoints"],
        "qsa_pages": row["qsa_pages"],
    }
    expected = {
        "outcomes": want_outcomes,
        "full_tokens": want_full,
        "mamba_checkpoints": want_mamba,
        "qsa_pages": want_qsa,
    }
    if observed != expected:
        problems.append(f"{label}: actual-use delta {observed} != {expected}")


def storage_files() -> list[str]:
    if CONTAINER:
        out = subprocess.check_output(
            ["docker", "exec", CONTAINER, "ls", "-1", STORAGE_DIR or "/storage"],
            timeout=30,
        ).decode()
        names = out.split()
    else:
        names = os.listdir(STORAGE_DIR)
    return sorted(
        name for name in names if name.endswith(".bin") and not name.startswith(".")
    )


def classify(names: list[str]) -> dict[str, int]:
    counts = {pool: 0 for pool in POOLS}
    for name in names:
        stem = name[: -len(".bin")]
        for pool in POOLS[1:]:
            if f".{pool}" in stem:
                counts[pool] += 1
                break
        else:
            counts["kv"] += 1
    counts["total"] = len(names)
    return counts


def _classify_name(name: str) -> str:
    stem = name[: -len(".bin")]
    for pool in POOLS[1:]:
        if f".{pool}" in stem:
            return pool
    return "kv"


def storage_sizes() -> dict[str, int]:
    """Apparent bytes of the file record, per pool and total."""
    if CONTAINER:
        out = subprocess.check_output(
            [
                "docker", "exec", CONTAINER, "sh", "-c",
                f"find {STORAGE_DIR or '/storage'} -maxdepth 1 -name '*.bin' "
                "-printf '%s %f\\n'",
            ],
            timeout=60,
        ).decode()
        rows = [line.split(" ", 1) for line in out.splitlines() if line.strip()]
    else:
        rows = [
            (str(entry.stat().st_size), entry.name)
            for entry in os.scandir(STORAGE_DIR)
            if entry.is_file() and entry.name.endswith(".bin")
        ]
    sizes = {pool: 0 for pool in POOLS}
    sizes["total"] = 0
    for nbytes, name in rows:
        pool = _classify_name(name)
        sizes[pool] += int(nbytes)
        sizes["total"] += int(nbytes)
    return sizes


def free_bytes(path: str) -> int:
    """Free bytes on the filesystem that holds the private file store."""
    if CONTAINER:
        out = subprocess.check_output(
            [
                "docker", "exec", CONTAINER, "python3", "-c",
                "import os,sys; s=os.statvfs(sys.argv[1]); "
                "print(s.f_bavail * s.f_frsize)",
                path,
            ],
            timeout=30,
        ).decode().strip()
        return int(out)
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


def wait_drain(
    label: str, timeout: float, require_files: bool = True, expect_kv: int = 0
) -> dict:
    """Wait until the file record is stable and every staging lease is freed."""
    deadline = time.monotonic() + timeout
    samples: list[dict] = []
    stable = 0
    last = None
    while time.monotonic() < deadline:
        counts = classify(storage_files())
        sample = {"at": round(time.monotonic(), 2), "counts": counts, "metrics": metrics()}
        samples.append(sample)
        key = (counts["kv"], counts["mamba"], counts["indexer"])
        stable = stable + 1 if key == last and key[0] > 0 else 0
        last = key
        drained = (
            sample["metrics"].get("sglang:hicache_host_used_tokens", 0) == 0
            and sample["metrics"].get("sglang:hicache_staging_leased_bytes", 0) == 0
            and stable >= 2
            and (counts["total"] > 0 or not require_files)
            and counts["kv"] >= expect_kv
        )
        print(json.dumps({"drain": label, **sample, "stable": stable}), flush=True)
        if drained:
            return {"drained": True, "counts": counts, "metrics": sample["metrics"], "samples": samples[-4:]}
        time.sleep(1.0)
    return {
        "drained": False,
        "counts": classify(storage_files()),
        "metrics": metrics(),
        "samples": samples[-6:],
    }


def request(
    salt: str,
    expected_cached: int,
    label: str,
    prefix: str,
    prompt_ids: list[int] | None = None,
    reference: str | None = REFERENCE,
    expected_completion: int = 24,
):
    prompt_ids = PROMPT_IDS if prompt_ids is None else prompt_ids
    payload = {
        "input_ids": prompt_ids,
        "cache_salt": prefix + salt,
        "stream": False,
        "sampling_params": {
            "temperature": 0,
            "sampling_seed": 1234,
            "ignore_eos": True,
            "max_new_tokens": expected_completion,
        },
    }
    started = time.monotonic()
    response = post("/generate", payload, timeout=900)
    meta = response["meta_info"]
    ids = response["output_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    details = meta.get("cached_tokens_details") or {}
    row = {
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "cached_tokens": meta.get("cached_tokens"),
        "cached_tokens_details": details,
        "spec_verify_ct": meta.get("spec_verify_ct"),
        "spec_num_correct_drafts": meta.get("spec_num_correct_drafts"),
        "spec_num_proposed_drafts": meta.get("spec_num_proposed_drafts"),
        "finish_reason": meta.get("finish_reason"),
        "output_ids": ids,
        "output_sha256": digest,
        "label": label,
        "cache_salt": payload["cache_salt"],
        "seconds": round(time.monotonic() - started, 3),
    }
    print(json.dumps(row), flush=True)

    problems = []
    if row["prompt_tokens"] != len(prompt_ids):
        problems.append(f"prompt_tokens={row['prompt_tokens']}")
    if row["completion_tokens"] != len(ids) or len(ids) != expected_completion:
        problems.append(f"completion_tokens={row['completion_tokens']}")
    if row["cached_tokens"] != expected_cached:
        problems.append(f"cached_tokens={row['cached_tokens']} != {expected_cached}")
    if not row["spec_verify_ct"]:
        problems.append("no draft verification")
    if row["finish_reason"] != {"type": "length", "length": expected_completion}:
        problems.append(f"finish_reason={row['finish_reason']}")
    if reference is not None and digest != reference:
        problems.append(f"output_sha256={digest} != reference")
    return row, problems


def disk_arm(args, fixture: str) -> tuple[dict, list[str]]:
    """Cold write-through, drain, private GPU eviction, disk-only restore."""
    if not CONTAINER and not STORAGE_DIR:
        return {}, [
            "--disk needs HICACHE_TRIAL_CONTAINER or HICACHE_STORAGE_DIR "
            "to count the file store"
        ]
    spec = FIXTURES[fixture]
    prompt_ids = fixture_ids(fixture)
    expected_cached = spec["expected_cached"]
    kv_pages = spec["kv_pages"]
    problems: list[str] = []
    result: dict = {
        "fixture": fixture,
        "prompt_sha256": hashlib.sha256(
            json.dumps(prompt_ids, separators=(",", ":")).encode()
        ).hexdigest(),
        # The restore endpoint is a recurrent checkpoint, not just the
        # page-aligned span: it must be a page multiple at or below the span
        # whose capture depth is that same key. The trial terminal split caps
        # the final extend at page_align(len - 1), so a page-multiple prompt
        # leaves its last page as a suffix and an unaligned prompt leaves the
        # tokens past its page floor (262,081 -> 262,080), like the 1,985-ID
        # fixture. Either way the checkpoint is captured at the insertion key.
        "endpoint": {
            "span_end": spec["span_end"],
            "chunk_grid": spec["chunk_grid"],
            "endpoint_page": spec["endpoint_page"],
            "restorable": expected_cached,
            "reachable": expected_cached
            == ((spec["length"] - 1) // spec["endpoint_page"])
            * spec["endpoint_page"],
            "capture": "terminal_split",
            "suffix_tokens": spec["length"] - expected_cached,
        },
    }
    if not result["endpoint"]["reachable"]:
        problems.append(
            f"fixture endpoint {expected_cached} is not the page-aligned "
            f"({spec['endpoint_page']}) span below the {spec['span_end']}-token "
            "prompt"
        )

    # The budget must be resolved before the first request: its limit is read
    # from the pinned backing the pools allocated at startup, not chosen later.
    # Prometheus gauges are only published with the first batch's stats, so a
    # zero here means "no batch yet", not "no budget"; HICACHE_SERVER_LOG (the
    # private trial's log) is the direct pre-allocation readback.
    startup = metrics()
    result["startup_metrics"] = startup
    startup_limit = startup.get("sglang:hicache_staging_limit_bytes")
    if startup_limit not in (0, None, STAGING_BUDGET_BYTES):
        problems.append(
            "startup staging limit="
            f"{startup_limit} != {STAGING_BUDGET_BYTES} "
            "(SGLANG_HICACHE_STAGING_BUDGET_BYTES)"
        )
    server_log = os.environ.get("HICACHE_SERVER_LOG", "")
    if server_log:
        with open(server_log, errors="replace") as handle:
            text = handle.read()
        budget_lines = [
            line for line in text.splitlines() if "HiCache staging budget:" in line
        ]
        result["server_log_budget"] = budget_lines
        if not any(
            f"limit={STAGING_BUDGET_BYTES}" in line for line in budget_lines
        ):
            problems.append(
                f"{server_log} has no startup line with "
                f"limit={STAGING_BUDGET_BYTES}"
            )
        if budget_lines and not any("pinned=" in line for line in budget_lines):
            problems.append(f"{server_log} startup line has no pinned readback")
    print(
        json.dumps(
            {
                "startup_staging": {
                    key: startup.get(f"sglang:hicache_staging_{key}")
                    for key in (
                        "limit_bytes",
                        "backing_bytes",
                        "pinned_allocated_bytes",
                        "pinned_peak_bytes",
                        "scratch_reserved_bytes",
                    )
                },
                "server_log": server_log or None,
            }
        ),
        flush=True,
    )

    initial = classify(storage_files())
    result["initial_counts"] = initial
    if initial["total"]:
        return result, [f"file store is not empty at start: {initial}"]

    # Full-size namespaces are about 11.6 GB. Check the private store's
    # filesystem before the first write, and bound the finished record by the
    # same planning envelope, so a run cannot quietly overrun scratch.
    store_path = (STORAGE_DIR or "/storage") if CONTAINER else STORAGE_DIR
    envelope = spec.get("store_envelope_bytes")
    min_free = spec.get("min_free_bytes")
    if min_free:
        free = free_bytes(store_path)
        result["scratch"] = {
            "store": store_path,
            "free_bytes_before": free,
            "min_free_bytes": min_free,
            "envelope_bytes": envelope,
        }
        print(json.dumps({"scratch": result["scratch"]}), flush=True)
        if free < min_free:
            return result, [
                f"private store {store_path} has {free} B free < "
                f"{min_free} B required for fixture {fixture}"
            ]

    use_before = use_metrics()
    cold, cold_problems = request(
        "disk-a", 0, "disk_cold_a", args.salt_prefix, prompt_ids, spec["reference"]
    )
    cold_use = use_row(use_delta(use_before, use_metrics()))
    result["cold"] = cold
    result["cold_use"] = cold_use
    check_use(cold_use, "disk cold", problems, outcome="miss")
    cold_ids = cold["output_ids"]
    problems.extend(f"cold: {p}" for p in cold_problems)

    backup = wait_drain("backup", args.drain_timeout, expect_kv=kv_pages)
    result["backup"] = backup
    counts = backup["counts"]
    if not backup["drained"]:
        problems.append(f"backup never drained (files={counts})")
    if counts["kv"] != kv_pages:
        problems.append(f"kv files={counts['kv']} != {kv_pages}")
    if counts["mamba"] < 1 or counts["indexer"] < kv_pages:
        problems.append(f"compound record incomplete: {counts}")
    sizes = storage_sizes()
    result["store_bytes"] = sizes
    result["checkpoints"] = counts["mamba"]
    print(json.dumps({"store_bytes": sizes, "counts": counts}), flush=True)
    if sizes["kv"] != kv_pages * KV_PAGE_BYTES:
        problems.append(
            f"kv bytes={sizes['kv']} != {kv_pages} * {KV_PAGE_BYTES}"
        )
    if sizes["mamba"] <= 0 or sizes["indexer"] <= 0:
        problems.append(f"compound record has no bytes: {sizes}")
    if envelope and sizes["total"] > envelope:
        problems.append(
            f"store record {sizes['total']} B exceeds the "
            f"{envelope} B full-size envelope"
        )
    if result.get("scratch"):
        result["scratch"]["store_bytes"] = sizes["total"]
        result["scratch"]["envelope_respected"] = (
            envelope is None or sizes["total"] <= envelope
        )
    met = backup["metrics"]
    if met.get("sglang:hicache_staging_limit_bytes") != STAGING_BUDGET_BYTES:
        problems.append(
            "staging limit after the first batch="
            f"{met.get('sglang:hicache_staging_limit_bytes')} != "
            f"{STAGING_BUDGET_BYTES}"
        )
    backing = met.get("sglang:hicache_staging_backing_bytes", 0)
    allocated = met.get("sglang:hicache_staging_pinned_allocated_bytes", 0)
    if backing <= 0:
        problems.append("no HiCache staging backing registered after the first batch")
    if allocated != backing:
        problems.append(f"idle pinned_allocated={allocated} != backing={backing}")
    if met.get("sglang:hicache_backup_dropped_tokens_total", 0) != 0:
        problems.append(
            "backup dropped tokens="
            f"{met.get('sglang:hicache_backup_dropped_tokens_total')}"
        )
    if met.get("sglang:backuped_tokens_total", 0) < expected_cached:
        problems.append(
            "acknowledged backuped_tokens="
            f"{met.get('sglang:backuped_tokens_total')} < {expected_cached}"
        )
    if met.get("sglang:hicache_host_used_tokens") != 0:
        problems.append("host staging still allocated after the write drain")
    if met.get("sglang:hicache_staging_leased_bytes") != 0:
        problems.append("staging lease live after the write drain")
    if met.get("sglang:hicache_staging_pinned_peak_bytes", 0) > STAGING_BUDGET_BYTES:
        problems.append(
            "pinned high-water after backup="
            f"{met.get('sglang:hicache_staging_pinned_peak_bytes')} "
            f"> {STAGING_BUDGET_BYTES}"
        )
    windows_write = int(met.get("sglang:hicache_staging_windows_write", 0))
    # Prometheus gauges/counters are published with batch stats, so the write
    # window count is still 0 in the drain snapshot that races the final
    # batches; it is read again from the post-restore drain below.
    result["windows_write_at_backup"] = windows_write

    files_before = storage_files()
    started = time.monotonic()
    flush = post_raw("/flush_cache?timeout=60")
    files_after = storage_files()
    eviction = {
        "seconds": round(time.monotonic() - started, 2),
        "response": flush.strip(),
        "files_before": len(files_before),
        "files_after": len(files_after),
        "storage_intact": files_before == files_after,
    }
    result["eviction"] = eviction
    print(json.dumps({"eviction": eviction}), flush=True)
    if "Cache flushed" not in flush:
        problems.append(f"/flush_cache did not report success: {flush!r}")
    if not eviction["storage_intact"]:
        problems.append("private GPU eviction changed the file record")

    use_before = use_metrics()
    restore, restore_problems = request(
        "disk-a",
        expected_cached,
        "disk_a",
        args.salt_prefix,
        prompt_ids,
        reference=None,
    )
    restore_use = use_row(use_delta(use_before, use_metrics()))
    result["restore"] = restore
    result["restore_use"] = restore_use
    check_use(
        restore_use,
        "disk restore",
        problems,
        outcome="disk",
        full={"disk": expected_cached},
        mamba={"disk": 1},
        qsa={
            ("disk", "true"): expected_cached // spec["endpoint_page"],
        },
    )
    problems.extend(f"disk: {p}" for p in restore_problems)
    details = restore["cached_tokens_details"]
    if details.get("storage") != expected_cached:
        problems.append(
            "disk: cached_tokens_details.storage="
            f"{details.get('storage')} != {expected_cached}"
        )
    for tier in ("host", "device"):
        if int(details.get(tier, 0)):
            problems.append(
                f"disk: cached_tokens_details.{tier}={details.get(tier)} != 0"
            )
    first_difference = next(
        (
            index
            for index, (a, b) in enumerate(zip(cold_ids, restore["output_ids"]))
            if a != b
        ),
        None,
    )
    result["first_difference"] = first_difference
    if first_difference is not None:
        print(
            f"cold/disk diverge at index={first_difference} "
            f"cold={cold_ids[first_difference]} "
            f"disk={restore['output_ids'][first_difference]}",
            flush=True,
        )
        print(f"cold raw={cold_ids}", flush=True)
        print(f"disk raw={restore['output_ids']}", flush=True)
        problems.append(f"cold/disk diverge at index {first_difference}")

    after = wait_drain(
        "restore", min(args.drain_timeout, 180.0), expect_kv=kv_pages
    )
    result["restore_drain"] = after
    if not after["drained"]:
        problems.append("restore never drained")
    met = after["metrics"]
    if met.get("sglang:hicache_host_used_tokens") != 0:
        problems.append("host staging still allocated after the restore drain")
    if met.get("sglang:hicache_staging_leased_bytes") != 0:
        problems.append("staging lease live after the restore drain")
    if met.get("sglang:hicache_staging_pinned_peak_bytes", 0) > STAGING_BUDGET_BYTES:
        problems.append(
            "pinned high-water after restore="
            f"{met.get('sglang:hicache_staging_pinned_peak_bytes')} "
            f"> {STAGING_BUDGET_BYTES}"
        )
    if met.get("sglang:storage_prefetch_unfulfilled_tokens_total", 0) > 0:
        problems.append("unfulfilled storage prefetch tokens > 0")
    if met.get("sglang:storage_prefetch_hit_tokens_total", 0) < expected_cached:
        problems.append(
            "storage prefetch hit tokens="
            f"{met.get('sglang:storage_prefetch_hit_tokens_total')} < "
            f"{expected_cached}"
        )
    windows_write = int(met.get("sglang:hicache_staging_windows_write", 0))
    windows_read = int(met.get("sglang:hicache_staging_windows_read", 0))
    result["windows_write"] = windows_write
    result["windows_read"] = windows_read
    # The 96k and full write intents and restored spans must not fit one
    # arena-sized transfer: both directions have to stream through windows.
    if fixture in ("96k", "full") and windows_write < 2:
        problems.append(
            f"{fixture} backup used {windows_write} write windows; expected >1"
        )
    if fixture in ("96k", "full") and windows_read < 2:
        problems.append(
            f"{fixture} restore used {windows_read} read windows; expected >1"
        )
    final = classify(storage_files())
    if final["total"] != counts["total"]:
        problems.append(f"restore changed the file record: {counts} -> {final}")
    final_sizes = storage_sizes()
    if final_sizes != sizes:
        problems.append(f"restore changed the store bytes: {sizes} -> {final_sizes}")
    result["final_counts"] = final
    result["final_store_bytes"] = final_sizes
    result["staging"] = {
        key: met.get(f"sglang:hicache_staging_{key}")
        for key in (
            "limit_bytes",
            "backing_bytes",
            "pinned_allocated_bytes",
            "pinned_current_bytes",
            "pinned_peak_bytes",
            "scratch_reserved_bytes",
            "scratch_peak_bytes",
            "high_water_bytes",
            "leased_bytes",
            "windows_write",
            "windows_read",
            "refusals",
        )
    }
    print(json.dumps({"final_staging": result["staging"]}), flush=True)
    return result, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salt-prefix", default="")
    parser.add_argument("--out", default="")
    parser.add_argument(
        "--fixture",
        choices=sorted(FIXTURES),
        default="short",
        help=(
            "fixed prompt: the 1,985-ID M1 fixture, the 96,000-ID M2 fixture, "
            "the 8,192-ID split check, or the 262,081-ID full-context case"
        ),
    )
    parser.add_argument(
        "--disk",
        action="store_true",
        help="run the disk-only arm (cold, drain, eviction, storage hit)",
    )
    parser.add_argument(
        "--drain-timeout",
        type=float,
        default=180.0,
        help="seconds to wait for each staging drain",
    )
    args = parser.parse_args()
    prompt_ids = fixture_ids(args.fixture)
    prompt_sha256 = hashlib.sha256(
        json.dumps(prompt_ids, separators=(",", ":")).encode()
    ).hexdigest()

    config = get("/server_info")
    keys = (
        "schedule_policy",
        "speculative_algorithm",
        "speculative_num_steps",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
        "max_total_tokens",
        "context_length",
        "max_running_requests",
        "page_size",
        "enable_hierarchical_cache",
        "hicache_host_memory_mode",
        "hicache_storage_backend",
        "disable_radix_cache",
        "disable_overlap_schedule",
        "kv_cache_dtype",
    )
    server = {key: config.get(key) for key in keys}
    print(json.dumps({"server_info": server}), flush=True)

    problems = []
    expected = {
        "schedule_policy": "fsched",
        "max_total_tokens": 524288,
        "context_length": 262144,
        "max_running_requests": 12,
        "page_size": 64,
        "enable_hierarchical_cache": True,
        "hicache_host_memory_mode": "buffer_only",
        "hicache_storage_backend": "file",
        "disable_radix_cache": False,
        "disable_overlap_schedule": False,
    }
    for key, value in expected.items():
        if server.get(key) != value:
            problems.append(f"server_info {key}={server.get(key)!r} != {value!r}")
    if server.get("speculative_algorithm") not in ("EAGLE", "NEXTN"):
        problems.append(
            f"speculative_algorithm={server.get('speculative_algorithm')!r}"
        )
    if [
        server.get("speculative_num_steps"),
        server.get("speculative_eagle_topk"),
        server.get("speculative_num_draft_tokens"),
    ] != [3, 1, 4]:
        problems.append("NEXTN 3/1/4 not resolved")
    if len(prompt_ids) + 24 > (server.get("context_length") or 0):
        problems.append(
            f"prompt {len(prompt_ids)} + 24 outputs exceeds context "
            f"{server.get('context_length')}"
        )

    if args.disk:
        if config.get("enable_metrics") is not True:
            problems.append(
                "server_info enable_metrics is not true; the disk drain needs /metrics"
            )
        if config.get("hicache_write_policy") != "write_through":
            problems.append(
                "server_info hicache_write_policy="
                f"{config.get('hicache_write_policy')!r} != 'write_through'"
            )
        disk_result, disk_problems = disk_arm(args, args.fixture)
        problems.extend(disk_problems)
        expected_cached = FIXTURES[args.fixture]["expected_cached"]
        result = {
            "fixture": {
                "name": args.fixture,
                "input_ids": (
                    f"random.Random({FIXTURES[args.fixture]['seed']})"
                    f".choices(range(256, 12000), k={len(prompt_ids)})"
                ),
                "prompt_sha256": prompt_sha256,
                "sampling_seed": 1234,
                "temperature": 0,
                "max_new_tokens": 24,
            },
            "reference_sha256": FIXTURES[args.fixture]["reference"],
            "server_info": server,
            "mode": "disk",
            "disk": disk_result,
        }
        result["problems"] = problems
        if args.out:
            with open(args.out, "x") as handle:
                json.dump(result, handle, indent=1)
            print(f"RESULT {args.out}", flush=True)
        if problems:
            print("DISK FAIL: " + "; ".join(problems), flush=True)
            return 1
        print(
            "DISK OK: cold write-through drained to a compound record; "
            f"private eviction kept it; storage-only {expected_cached} "
            "with identical 24 IDs",
            flush=True,
        )
        return 0

    if args.fixture not in ("short", "8k"):
        print(
            f"--fixture {args.fixture} has no device-hit parity arm; use --disk",
            flush=True,
        )
        return 2

    spec = FIXTURES[args.fixture]
    parity_page = server.get("page_size") or 64
    arms = {}
    for salt, label, cached in (
        ("parity-a", "cold_a", 0),
        ("parity-b", "cold_b", 0),
        ("parity-a", "device_a", spec["expected_cached"]),
    ):
        use_before = use_metrics()
        row, arm_problems = request(
            salt, cached, label, args.salt_prefix, prompt_ids, spec["reference"]
        )
        use = use_row(use_delta(use_before, use_metrics()))
        row["use"] = use
        arms[label] = row
        problems.extend(f"{label}: {p}" for p in arm_problems)
        if label == "device_a":
            check_use(
                use,
                label,
                problems,
                outcome="gpu",
                full={"gpu": spec["expected_cached"]},
                mamba={"gpu": 1},
                qsa={("gpu", "false"): spec["expected_cached"] // parity_page},
            )
        else:
            check_use(use, label, problems, outcome="miss")

    device_cached = spec["expected_cached"]
    if arms["device_a"]["cached_tokens_details"].get("device") != device_cached:
        problems.append(
            f"device_a: cached_tokens_details.device != {device_cached}"
        )
    for label in ("cold_a", "cold_b"):
        details = arms[label]["cached_tokens_details"]
        if any(int(details.get(tier, 0)) for tier in ("device", "host", "storage")):
            problems.append(f"{label}: unexpected cache attribution {details}")

    comparisons = {}
    for left, right in (("cold_a", "cold_b"), ("cold_a", "device_a")):
        comparisons[f"{left}/{right}"] = next(
            (
                index
                for index, (a, b) in enumerate(
                    zip(arms[left]["output_ids"], arms[right]["output_ids"])
                )
                if a != b
            ),
            None,
        )
    print("FIRST DIVERGENCE (zero based, None = identical):", flush=True)
    print(json.dumps(comparisons), flush=True)
    for pair, index in comparisons.items():
        if index is not None:
            left, right = pair.split("/")
            print(
                f"{pair}: index={index} {left}={arms[left]['output_ids'][index]} "
                f"{right}={arms[right]['output_ids'][index]}",
                flush=True,
            )
            print(f"{pair} raw {left}={arms[left]['output_ids']}", flush=True)
            print(f"{pair} raw {right}={arms[right]['output_ids']}", flush=True)
            problems.append(f"{pair} diverges at index {index}")

    result = {
        "fixture": {
            "name": args.fixture,
            "input_ids": (
                f"random.Random({spec['seed']}).choices(range(256, 12000), "
                f"k={spec['length']})"
            ),
            "prompt_sha256": prompt_sha256,
            "sampling_seed": 1234,
            "temperature": 0,
            "max_new_tokens": 24,
        },
        "reference_sha256": spec["reference"],
        "server_info": server,
        "arms": arms,
        "first_differences": comparisons,
        "problems": problems,
    }
    if args.out:
        with open(args.out, "x") as handle:
            json.dump(result, handle, indent=1)
        print(f"RESULT {args.out}", flush=True)
    if problems:
        print("PARITY FAIL: " + "; ".join(problems), flush=True)
        return 1
    print(
        "PARITY OK: cold/cold/device IDs match"
        + (" the native reference" if spec["reference"] else " each other")
        + f"; cached 0/0/{device_cached}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
