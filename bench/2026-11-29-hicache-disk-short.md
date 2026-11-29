# Disk-only short hit after real write-through (M1)

**Outcome:** the private trial now writes the 1,984-token short prefix through
to the L3 file store and serves it back from disk alone. After a cold request
and a drained backup, the store held 31 KV pages plus one Mamba checkpoint and
31 indexer pages (`sglang:backuped_tokens_total` 1,984, dropped 0, host staging
back to 0). `/flush_cache` evicted the tree in 0.9 s without touching the
files, and the repeated request returned the same 24 greedy IDs (compact-JSON
SHA-256 `d278073d061aee2c8b340da75d11962b12f1894b436c04ee1bf6bd74aab0cdde`)
with `storage:1984, host:0, device:0`, 10 NEXTN verifies and 13 accepted of 30
proposed drafts, in 1.6 s instead of 4.2 s cold. No numerical patch and no
reduction of the device pool: the trial still reported context 262,144 and
524,288 effective KV tokens.

## The observation

The cold/device qualification from
[2026-11-28](2026-11-28-hicache-m1-parity.md) left the L3 directory empty even
though the trial ran `--hicache-write-policy write_through`. Re-running the
cold arm in a private container repeated it exactly: 24 reference IDs,
`cached_tokens: 0`, 10 verifies, and then zero files for 60 s, no
`sglang:backuped_tokens_total` sample, and
`sglang:hicache_host_used_tokens: 0` throughout. `/flush_cache` succeeded and
the follow-up request recomputed (`cached_tokens: 0`).

## Root cause (scheduler-process trace)

The scheduler runs in a spawned child, so the trace had to be installed from
`sitecustomize.py` (`HICACHE_TRACE=1`, qualification-only, nothing shipped).
The causal lines:

```text
cache-unfinished chunked=True
insert key=1984 prev_prefix=0 chunked=True
hitcheck-before node=18 chunked=True backuped=False hit=0 thr=1
hitcheck-return node=18 -> False
backup-after-insert new_leaf=True -> False
cache-finished owned=2008 enable_storage=True
insert key=0 prev_prefix=1984 chunked=False
insert-return prefix=0 declined=False last_node=9
```

Chunked prefill inserts the span and records it as
`req.kv.cache_protected_len` (1,984), but that insert is deliberately excluded
from hit counting and backups. The completion-time insert is what should
re-walk the node and emit `BackupKV`; instead its key length was **zero**:
`MambaComponent.prepare_for_caching_req(is_finished=True)` returns
`req.kv.mamba_last_track_seqlen`, which is `None` for a request that decoded
without crossing a tracked checkpoint boundary (track interval 256), and the
component floor then shortened the finished insert to 0. With a zero-length
key there is no matching node, so `_inc_hit_count_and_check` never ran for the
node the tree already owned: no `BackupKV` action, no intent, no D2H, no
storage write, no file. The same truncation also moved the tail free below
rows the tree owned.

## Correction

Patch 66 item 5 clamps the finished insert to the adopted prefix
(`_protect_finished_cache_len`: floor at `req.kv.cache_protected_len`, bounded
by the owned span). The finished insert then walks the cached prefix again and
the write-through backup fires. The fix is anchored in
`patches/patch_hicache_disk.py`, applies only to the `hicache-trial` profile,
and is covered by the focused CPU gate (101 checks):

```sh
TMPDIR=/var/tmp python3 tests/check_patches.py --test-hicache-disk
# production 136/136; hicache-trial 137/137, focused 101/101
```

## Traced run after the fix

Private container (`--network none`, loopback `127.0.0.1:18038`, read-only
assets, fresh store), `HICACHE_TRACE=1`:

```text
insert key=1984 prev_prefix=1984 chunked=False
hitcheck-before node=18 evicted=False chunked=False backuped=False hit=0 thr=1
hitcheck-return node=18 -> True
action BackupKV nodes=[18]
enqueue node=18
gate-pool-covered pool=kv keys=31 -> False
gate-pool-covered pool=mamba keys=1 -> False
gate-pool-covered pool=indexer keys=31 -> False
enqueue-return node=18 accepted=True
state ... staged=0 backlog=1984 host_used=1984 host_total=103936
launch node=18 launched=True staged=1984
d2h-ack node=18
storage-write-enqueued node=18 storage_ops=1
storage-ack op=1 remaining=0 staged=0
DRAINED pending=0 inflight_nodes=0 d2h=0 storage=0 staged=0 loadback=0 host_used=0 idle=True
```

So the staging high-water was one 1,984-token lease against a 103,936-token
host pool (26 Mamba slots, `--hicache-size 3`), released at the storage ack:
no finite pinned allocation escaped the host reserve, and after the drain there
is no live lease and no host-owned prefix. The restore arm's finished insert
requested another backup of the recomputed node and the per-pool gate refused
it (`enqueue-return node=28 accepted=False`), so the store was not rewritten;
`sglang:storage_prefetch_hit_tokens_total` was 1,984 and
`sglang:storage_prefetch_unfulfilled_tokens_total` stayed 0.

## Reproduce

```sh
docker build --build-arg SGLANG_BACKPORT_PROFILE=hicache-trial \
    -t strix-halo-sglang:hicache-trial .
# private container as in docs/RUNNING_QWEN38.md, plus --enable-metrics
HICACHE_TRIAL_CONTAINER=<trial-container> HICACHE_STORAGE_DIR=/storage \
    python3 tests/live_hicache_short_parity.py --disk --out disk.json
```

The script refuses a non-empty store, waits for the drain, checks the compound
record and metrics, posts `/flush_cache`, and requires the second arm to report
`storage:1984, host:0, device:0` with the reference IDs and a clean second
drain. Evidence for the traced run (server log, client log, JSON result, file
store) is under `~/scratch/hicache-disk.F7skHA/` (`run4.out`, `server.log`,
`runtime/results/diskqual.json`, `storage-run4/`).
