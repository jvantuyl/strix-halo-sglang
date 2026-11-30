#!/usr/bin/env python3
"""Live width-12 Mamba slot-pressure replay for a private trial server.

This is the real-mode entry point for VAL-MAMBA-102. It talks to a running
private trial server (no host port publishing) and replays the retry-8
untraced width shape in the same order: width 4, width 1, then width 12.
Each width first runs the 31,937-token seed (`exact(32000)[:31937]`, one
completion token), then that width's concurrent requests: 32,000 input IDs
(seed prefix + `exact(32000 - 31937, 430 + i)` tails), 128 greedy completion
IDs each. The seed salt includes the width, mirroring the retained run.

The server must be the `hicache-trial` image with the audited settings:
`fsched`, chunk 2048, mixed chunks, interval 0, real NEXTN 3/1/4, context
262,144, the 524,288-token device pool, `max_running_requests=12`, 60 BF16
Mamba slots and the buffer-only file HiCache. The harness reads
`/server_info` and fails unless those effective values match.

    # inside the private trial container (or with a reachable URL)
    python3 tests/live_mamba_slot_pressure.py --out width12.jsonl

    # a different cache-salt key changes which prefix each width warms
    python3 tests/live_mamba_slot_pressure.py --salt-key my-run --out w12.jsonl

Every row carries the observed cache tier count, completion count, prompt and
output hashes and the actual draft verify/correct/proposed totals. A width
whose seed is not cold, whose requests do not report 31,936 cached tokens,
whose completion is not 128 or whose verifies are not positive fails the run.
After each width the harness waits until no request is running or queued, no
staging scratch is reserved and neither the gauges nor the file store are
still moving; the host prefix cache and the pinned staging pages legitimately
stay populated at idle, so they only have to stop changing. It then calls
`/flush_cache`, requires the scheduler to stay idle with no scratch
reservation, the store to stop changing and every leased byte to be accounted
for by the host tokens that stay resident (at this pin the flush empties the
radix tree but leaves the host tier populated: 13,312 leased bytes per resident
token), and replays the same twelve-request shape once more from the emptied
device pools with a fresh salt (its seed is cold again), which a leaked Mamba
slot would break. The retained width-12 crash (`AssertionError: Can not
alloc mamba cache` after the seed) surfaces here as a failed request or a
dead scheduler; it is reported, not retried.

The retained replay used salt key `201c7e6c31be3253`; with it the seed prompt
SHA-256 is `71b8bfab038710d5285f540958cbd667a6622818f2da35ea4fa6cf0dc80751da`
and the width-1/12 request-0 prompt SHA-256 is
`c443e40707228dcf8a2fb7af896fdd3252f1ec8dbcfd1e330d830b0b4ca385bd`.
The harness asserts both when that key is used.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from bench_qwen38 import Server  # noqa: E402
from mtp_profile import exact, ids_body, measure, seed_length  # noqa: E402

FIXTURE = "native-prefix-v2"
PROMPT_LEN = 32000
SEED_LEN = seed_length(PROMPT_LEN)  # 31,937: one past an interior checkpoint
COMPLETION = 128
RETAINED_KEY = "201c7e6c31be3253"
RETAINED_SEED_SHA = "71b8bfab038710d5285f540958cbd667a6622818f2da35ea4fa6cf0dc80751da"
RETAINED_FIRST_SHA = "c443e40707228dcf8a2fb7af896fdd3252f1ec8dbcfd1e330d830b0b4ca385bd"

EXPECTED = {
    "schedule_policy": "fsched",
    "context_length": 262144,
    "max_total_tokens": 524288,
    "max_running_requests": 12,
    "chunked_prefill_size": 2048,
    "prefill_decode_interval": 0,
    "enable_mixed_chunk": True,
    "page_size": 64,
    "tp_size": 1,
    "dp_size": 1,
    "pp_size": 1,
    "kv_cache_dtype": "fp8_e4m3",
    "attention_backend": "triton",
    "max_mamba_cache_size": 60,
    "mamba_ssm_dtype": "bfloat16",
    "speculative_num_steps": 3,
    "speculative_eagle_topk": 1,
    "speculative_num_draft_tokens": 4,
    "enable_hierarchical_cache": True,
    "hicache_host_memory_mode": "buffer_only",
    "hicache_storage_backend": "file",
}

RUNNING = "sglang:num_running_reqs"
QUEUE = "sglang:num_queue_reqs"
HOST_TOKENS = "sglang:hicache_host_used_tokens"
LEASED = "sglang:hicache_staging_leased_bytes"
SCRATCH = "sglang:hicache_staging_scratch_reserved_bytes"
STAGING_PINNED = (
    "sglang:hicache_staging_pinned_current_bytes",
    "sglang:hicache_staging_pinned_allocated_bytes",
)
GAUGES = (RUNNING, QUEUE, HOST_TOKENS, LEASED, SCRATCH, *STAGING_PINNED)
# Only requests in flight, the transient scratch reservation and (for the
# final flush) host occupancy must return to zero.  Pinned staging pages and
# the host prefix cache legitimately stay populated at idle, so the drain
# requires those to stop changing instead of reaching zero.
ZERO = (RUNNING, QUEUE, SCRATCH)
REUSE = (
    "sglang:backuped_tokens_total",
    "sglang:prefetched_tokens_total",
    "sglang:storage_prefetch_hit_tokens_total",
    "sglang:hicache_backup_dropped_tokens_total",
)
STORE = Path(os.environ.get("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR", "/storage"))
# Measured on the audited pool: a host-cached token leases 13,312 bytes.
# A lease that does not divide into host residency is unaccounted state.
HOST_TOKEN_BYTES = 13312

URL = os.environ.get("SGLANG_URL", "http://127.0.0.1:18038")
_FAILURES: list[str] = []


def check(label: str, ok: bool, detail: object = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f" ({detail})" if detail and not ok else ""))
    if not ok:
        _FAILURES.append(label)


def get(path: str, timeout: float = 20):
    with urllib.request.urlopen(URL + path, timeout=timeout) as response:
        return json.loads(response.read())


def get_text(path: str, timeout: float = 20) -> str:
    with urllib.request.urlopen(URL + path, timeout=timeout) as response:
        return response.read().decode()


def metrics(keys=GAUGES + REUSE) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in get_text("/metrics").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in keys:
            try:
                values[name] = values.get(name, 0) + int(float(line.rsplit(" ", 1)[1]))
            except ValueError:
                continue
    return values


def store_snapshot() -> dict:
    """File-backed store contents, so a drain also proves no write is in flight."""
    if not STORE.is_dir():
        return {"files": -1, "bytes": -1, "mamba": -1}
    files = size = mamba = 0
    for entry in os.scandir(STORE):
        if not entry.name.endswith(".bin"):
            continue
        files += 1
        size += entry.stat().st_size
        if ".mamba" in entry.name:
            mamba += 1
    return {"files": files, "bytes": size, "mamba": mamba}


def wait_drain(label: str, timeout: float, after_flush: bool = False) -> dict:
    """Wait until requests, scratch reservations and store writes have settled.

    Two consecutive identical samples are required.  The drain requires zero
    running/queue requests and no scratch reservation while the store and
    every gauge stop moving.  The host prefix cache and the pinned staging
    pages legitimately stay populated at idle, so they only have to stop
    changing; `after_flush` additionally requires every leased byte to be
    accounted for by the tokens that stay resident in the host cache (this
    pin's `/flush_cache` empties the radix tree but leaves the host tier
    populated, measured at 13,312 leased bytes per host token).
    """
    deadline = time.monotonic() + timeout
    samples = []
    previous = None
    m: dict[str, int] = {}
    settled = 0
    while time.monotonic() < deadline:
        sample = {"at": round(time.monotonic(), 3), "metrics": metrics(), "store": store_snapshot()}
        samples.append(sample)
        m = sample["metrics"]
        idle = all(m.get(name, 0) == 0 for name in ZERO)
        accounted = not after_flush or m.get(LEASED, 0) == m.get(HOST_TOKENS, 0) * HOST_TOKEN_BYTES
        stable = previous is not None and previous["metrics"] == sample["metrics"] and previous["store"] == sample["store"]
        settled = settled + 1 if idle and accounted and stable else 0
        if settled >= 1:
            return {"label": label, "drained": True, "after_flush": after_flush, "lease_accounted": accounted,
                    "host_tokens": m.get(HOST_TOKENS, 0), "leased_bytes": m.get(LEASED, 0),
                    "samples": samples[-3:]}
        previous = sample
        time.sleep(1)
    return {"label": label, "drained": False, "after_flush": after_flush, "lease_accounted": accounted,
            "host_tokens": m.get(HOST_TOKENS, 0), "leased_bytes": m.get(LEASED, 0), "samples": samples[-3:]}


def flush_cache() -> dict:
    request = urllib.request.Request(URL + "/flush_cache", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=120) as response:
        return {"status": response.status, "body": response.read().decode().strip()}


def stamp() -> dict:
    return {
        "monotonic_ns": time.monotonic_ns(),
        "realtime_ns": time.time_ns(),
        "boottime_ns": time.clock_gettime_ns(time.CLOCK_BOOTTIME),
    }


def valid(row: dict) -> bool:
    verify = row.get("verify")
    correct = row.get("correct")
    proposed = row.get("proposed_runtime")
    return (
        isinstance(verify, int)
        and verify > 0
        and isinstance(correct, int)
        and isinstance(proposed, int)
        and 0 <= correct <= proposed
    )


def run_width(srv: Server, width: int, key: str, epoch: float, out, phase: str = "replay",
              retained_fixture: bool = True) -> dict:
    ids = exact(PROMPT_LEN)
    salt = f"{key}-generation-{PROMPT_LEN}x{width}"
    clock = stamp()
    seed = measure(srv, ids_body(ids[:SEED_LEN], 1, salt), epoch)
    check(f"{phase} width {width}: seed is cold", seed["cached"] == 0, seed["cached"])
    check(
        f"{phase} width {width}: seed prompt matches the retained fixture",
        seed["prompt_sha"] == RETAINED_SEED_SHA or not retained_fixture,
        seed["prompt_sha"],
    )
    out.write(
        json.dumps(
            dict(
                role="seed",
                phase=phase,
                fixture=FIXTURE,
                width=width,
                start_clock=clock,
                end_clock=stamp(),
                seed=seed,
            ),
            allow_nan=False,
        )
        + "\n"
    )
    out.flush()

    jobs = [
        ids_body(ids[:SEED_LEN] + exact(PROMPT_LEN - SEED_LEN, 430 + i), COMPLETION, salt)
        for i in range(width)
    ]
    barrier = threading.Barrier(width)

    def one(body):
        barrier.wait(timeout=10)
        return measure(srv, body, epoch)

    started = time.monotonic()
    with cf.ThreadPoolExecutor(width) as pool:
        rows = list(pool.map(one, jobs))
    wall = time.monotonic() - started

    for i, row in enumerate(rows):
        check(
            f"{phase} width {width}: request {i} reports exactly {PROMPT_LEN} prompt tokens",
            row["prompt"] == PROMPT_LEN,
            row["prompt"],
        )
        check(
            f"{phase} width {width}: request {i} reuses the seed prefix",
            row["cached"] == SEED_LEN - 1,
            row["cached"],
        )
        check(
            f"{phase} width {width}: request {i} completed {COMPLETION} IDs",
            row["completion"] == COMPLETION,
            row["completion"],
        )
        check(f"{phase} width {width}: request {i} has real draft verifies", valid(row), (
            row.get("verify"),
            row.get("correct"),
            row.get("proposed_runtime"),
        ))
    check(
        f"{phase} width {width}: request-0 prompt matches the retained fixture",
        rows[0]["prompt_sha"] == RETAINED_FIRST_SHA or not retained_fixture,
        rows[0]["prompt_sha"],
    )
    out.write(
        json.dumps(
            dict(
                role="measure",
                phase=phase,
                fixture=FIXTURE,
                width=width,
                start_clock=clock,
                end_clock=stamp(),
                requests=rows,
                completion_total=width * COMPLETION,
                wall=wall,
                aggregate_tps=width * COMPLETION / wall,
                offered_width=width,
                actual_decode_width="unconfirmed",
            ),
            allow_nan=False,
        )
        + "\n"
    )
    out.flush()
    return {
        "width": width,
        "phase": phase,
        "cached": [row["cached"] for row in rows],
        "completion": [row["completion"] for row in rows],
        "verify": [row["verify"] for row in rows],
        "wall_s": round(wall, 3),
        "prompt_shas": [row["prompt_sha"] for row in rows],
    }


def main() -> int:
    global URL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--model", default="qwen38-flash-next")
    parser.add_argument("--salt-key", default=RETAINED_KEY)
    parser.add_argument("--widths", default="4,1,12")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=None)
    parser.add_argument("--drain-timeout", type=float, default=300)
    args = parser.parse_args()

    URL = args.url.rstrip("/")
    widths = [int(w) for w in args.widths.split(",") if w.strip()]
    if widths[-1] != 12:
        print("the replay must finish with width 12", file=sys.stderr)
        return 2

    info = get("/server_info")
    mismatch = {
        key: (expected, info.get(key))
        for key, expected in EXPECTED.items()
        if info.get(key) != expected
    }
    check("effective /server_info settings match the audited configuration", not mismatch, mismatch)
    selected = {key: info.get(key) for key in (*EXPECTED, "speculative_algorithm")}
    print("effective settings:", json.dumps(selected, sort_keys=True))

    srv = Server(URL, args.model)
    epoch = time.monotonic()
    evidence = {"fixture": FIXTURE, "seed_length": SEED_LEN, "completion": COMPLETION,
                "salt_key": args.salt_key, "settings": selected, "widths": [], "drains": []}
    base = metrics()
    evidence["metrics_before"] = base

    with args.out.open("w") as out:
        for width in widths:
            print(f"width {width}: seed + measure", flush=True)
            try:
                result = run_width(srv, width, args.salt_key, epoch, out)
            except Exception as exc:  # request failure or dead scheduler
                evidence["widths"].append({"width": width, "error": f"{type(exc).__name__}: {exc}"})
                check(f"width {width}: workload completed", False, type(exc).__name__)
                print(f"width {width} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                break
            result["metrics_after"] = metrics()
            result["drain"] = wait_drain(f"width-{width}", args.drain_timeout)
            evidence["widths"].append(result)
            evidence["drains"].append(result["drain"])
            check(
                f"width {width}: scheduler idle, no scratch reservation and no store writes",
                result["drain"]["drained"],
                result["drain"]["samples"][-1] if result["drain"]["samples"] else None,
            )
            if _FAILURES:
                break

        # Ownership: flushing the radix cache must release every request-owned
        # host entry and lease (a leaked Mamba slot or lease would keep one
        # non-zero and fail here), then the same 12-way shape must run again
        # from the emptied pools with the audited width and slot count.
        if not _FAILURES:
            print("flush: releasing the radix cache", flush=True)
            flushed = flush_cache()
            evidence["flush_response"] = flushed
            check("post-flush: /flush_cache accepted", flushed["status"] == 200, flushed)
            flush = wait_drain("post-flush", args.drain_timeout, after_flush=True)
            evidence["flush"] = flush
            check("post-flush: idle, host residency stable and every lease accounted for",
                  flush["drained"], flush["samples"][-1] if flush["samples"] else None)
            if not _FAILURES:
                repeat_key = f"{args.salt_key}-repeat"
                print("width 12: post-flush repeat", flush=True)
                try:
                    repeated = run_width(srv, 12, repeat_key, epoch, out, phase="repeat",
                                         retained_fixture=False)
                except Exception as exc:  # request failure or dead scheduler
                    evidence["repeat"] = {"error": f"{type(exc).__name__}: {exc}"}
                    check("repeat width 12: workload completed", False, type(exc).__name__)
                    print(f"repeat failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                else:
                    repeated["metrics_after"] = metrics()
                    repeated["drain"] = wait_drain("post-repeat", args.drain_timeout)
                    evidence["repeat"] = repeated
                    evidence["drains"].append(repeated["drain"])
                    check("repeat width 12: scheduler idle after the repeated shape",
                          repeated["drain"]["drained"],
                          repeated["drain"]["samples"][-1] if repeated["drain"]["samples"] else None)

    evidence["metrics_after"] = metrics()
    evidence["failures"] = list(_FAILURES)
    if args.evidence:
        args.evidence.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(f"\n{len(_FAILURES)} failure(s); evidence written to {args.evidence or 'stdout only'}")
    if _FAILURES:
        print("FAILED:\n  - " + "\n  - ".join(_FAILURES))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
