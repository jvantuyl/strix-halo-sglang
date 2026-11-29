# Exact short parity on the unified HiCache path (M1)

**Outcome:** the trial image returns the verified native short output on the
unified path. Cold A, cold B and the 1,984-token device hit all produced the
same 24 greedy IDs, compact-JSON SHA-256
`d278073d061aee2c8b340da75d11962b12f1894b436c04ee1bf6bd74aab0cdde`. The
cold arms reported zero cached tokens; the device arm reported
`device:1984, host:0, storage:0`, with 10 NEXTN verifies and 13 accepted of 30
proposed drafts per arm. No model or attention numerical change was needed.
The only correction was in `fsched` scheduling: a request whose storage probe
was still in flight was filtered out of the auction, the probe was never
polled, and the planner was called with an empty queue.

## Pre-fix observation

First private boot of the clean `hicache-trial` image, production-sized pool
and context, `fsched`, NEXTN 3/1/4, `buffer_only` + file backend. The first
1,985-token request that reached the scheduler failed before prefill:

```text
Experimental shortest-prefill-first: queue=1 shortest_uncached=1985
Scheduler hit an exception:
  File ".../managers/scheduler.py", line 4007, in _get_new_batch_prefill_raw
    name, candidate_queue, fsched_chunk_limit = self.fsched.plan(...)
  File ".../managers/fsched.py", line 274, in plan
    self.name, queue, limit = self.round.choose(self.debt)
  File ".../managers/fsched.py", line 239, in choose
    name = min(plans, key=lambda k: (abs(plans[k][1]), k != "mixed"))
ValueError: min() iterable argument is empty
```

The storage probe is issued during `calc_priority` and recorded in the cache's
`ongoing_prefetch`. The trial eligibility filter then removed the only
waiting request because that probe was in flight, and `Round` was built from
an empty list. `check_prefetch_progress` is only called for auction winners,
so the probe could never retire: this was a deadlock, not a transient miss.
Evidence is under `~/scratch/hicache-m1.pjg0jO/run1.log`,
`server-run1.log` and the manual request that reproduced it.

This is not the historical `rollout61` cold/device ID mismatch. The clean
trial build was never able to run its cold arm before the scheduling fix. No
numerical patch from that investigation, or any other, was imported.

The historical mismatch was reproduced separately, in the archived rollout61
image's own diagnostic configuration (retained cache, `shortest-prefill-first`,
4,096 context and an 8,192-token device pool): cold A/B started `248046`, the
1,984-token device hit started `220`, first difference index 0, tier
`device:1984, host:0, storage:0`. That observation belongs to the archived
configuration, not this path, and is recorded with its raw IDs and honest
cold-tail divergence in
[the historical divergence note](2026-11-29-hicache-historical-divergence.md).

## Correction

Patch 66's fsched path now builds its candidate view with
`_fsched_candidate_waiting()`: it polls `check_prefetch_progress` for every
waiting request before the eligibility filter, then returns the eligible FIFO.
Polling finalizes I/O only; it takes no runnable slot and does not advance a
prefix estimate. If no candidate is eligible and there is no chunked request,
the scheduler returns no prefill for that tick instead of calling the planner
with an empty auction. The worker CPU gate covers probe polling, a probe that
finishes during the poll rejoining the same auction, the all-deferred path,
and the existing slot-pressure cases:

```sh
TMPDIR=/var/tmp python3 tests/check_patches.py --test-hicache-disk
# production 136/136; hicache-trial 137/137, focused 94/94
```

## Paired result

Same private trial container, fresh empty L3 directory, one process at a
time. Fixture: 1,985 IDs from
`random.Random(1771).choices(range(256, 12000), k=1985)`, greedy,
`sampling_seed=1234`, `ignore_eos`, `max_new_tokens=24`. Input IDs SHA-256
`0408cbc256dba870bc295d523d2eaadf9dd457b35c0fe85ffa0a8675f434bb4c`.

| Arm | Cache salt | Cached | Tier details | Verify | Accepted/proposed | IDs SHA-256 |
|---|---|---|---:|---|---:|---:|---|
| cold A | `parity-a` | 0 | none | 10 | 13/30 | `d278073d…cdde` |
| cold B | `parity-b` | 0 | none | 10 | 13/30 | `d278073d…cdde` |
| device A | `parity-a` | 1,984 | device 1984, host 0, storage 0 | 10 | 13/30 | `d278073d…cdde` |

IDs (all three arms):

```text
[220, 248068, 271, 248069, 271, 1206, 4884, 279, 1510, 3776, 1401, 25,
 359, 3928, 900, 6, 1576, 682, 874, 6816, 359, 447, 6, 7561]
```

Server log confirms the attribution: the cold prefills processed 1,984 + 1
new tokens with `#cached-token: 0`, and the repeat processed
`#new-token: 1, #cached-token: 1984`. Elapsed times were 4.0-7.2 s cold and
1.64-1.65 s on the device hit, consistent with a real reuse rather than a
recomputation. This was repeated on a second boot through the repository
entry point with the same IDs, counts and hash.

## Runtime settings and memory

`/server_info` on the trial: context 262,144, effective KV 524,288, page 64,
`fsched`, NEXTN 3/1/4, cap 12, chunk 2048, FP8 KV, HiCache `buffer_only` with
file storage, no radix-cache disable and no overlap disable. The trial
`--hicache-size 3` produced host staging of 103,936 KV tokens (1.38 GB),
26 Mamba slots (1.53 GB) and 0.09 GB for the QSA indexer, i.e. about 3.0 GB
total. It does not reduce the device pool.

`MemAvailable` was 15.36 GB before the requests and 14.62 GB after the device
hit (the 10 GiB host reserve leaves 3.87 GB). VRAM was 96.6 GB after load and
98.2 GB during the requests on a 96 GiB carve reporting 103.08 GB total.
There was no host-tier retention in the device arm and no claim here about
the eventual pinned staging bound, which belongs to the disk milestones.

## Reproduce

The repository entry point and its documented setup are in
[docs/RUNNING_QWEN38.md](../docs/RUNNING_QWEN38.md#hicache-trial-short-parity-entry-point-m1):

```sh
docker build --build-arg SGLANG_BACKPORT_PROFILE=hicache-trial \
    -t strix-halo-sglang:hicache-mission .

# private container on 127.0.0.1:18038, no host port, assets read-only
HICACHE_TRIAL_CONTAINER=<trial-container> \
    python3 tests/live_hicache_short_parity.py --out parity.json
```

The trial script prints both raw ID lists and the first differing index when
an arm fails. Raw server/client logs, the arm JSON and memory samples are in
`~/scratch/hicache-m1.pjg0jO/` (`server-run3.log`, `run3.log`,
`parity-run3.json`, `parity-repo-repo1.json`).

## Scope

This qualifies cold/cold/device parity only. The L3 directory was still empty
when the server was torn down, so it says nothing about backup completion,
disk restore, eviction or pinned staging. Disk-only `storage:1984` is the next
milestone.
