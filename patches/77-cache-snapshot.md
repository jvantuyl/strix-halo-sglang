# Patch 77: periodic cache-state snapshot event on the event stream

**Files:** `python/sglang/srt/observability/event_stream.py`,
`python/sglang/srt/managers/scheduler_components/metrics_reporter.py`,
`python/sglang/srt/managers/scheduler.py`
**Script:** [`patch_cache_snapshot.py`](patch_cache_snapshot.py)
**Switch:** `SGLANG_SNAPSHOT_INTERVAL` (seconds, default `5`; `<= 0`
disables). Requires patch 35's `SGLANG_EVENT_STREAM_PORT` — without a bound
publisher the hook is one attribute check per scheduler iteration.

## Why

The event stream (patch 35) is request-driven: with an idle or lightly-loaded
server nothing is published, so a consumer watching the cache (the token pool
filling up, the PLE table going cold after a restart, a HiCache tier filling
or thrashing, fsched debt accumulating) sees only transitions between request
bursts. The scheduler already computes or holds every number the status line
prints; this patch serializes them onto the same PUB socket every N seconds.

## Event

`cache_snapshot` on the scheduler socket (`tcp://127.0.0.1:<port>`), one JSON
object per interval:

| section | fields |
|---|---|
| `pools` | `used`, `max`, `evictable`, `usage` for the full token pool (max reconstructed as used+available+evictable, which equals the observer's capacity), plus `mamba` (used/max/evictable/usage) when the pool reports a Mamba overlay |
| `hicache` | only when hierarchical cache is enabled: `host` (used/max logical tokens), `staging` (the patch-67 budget `snapshot()` verbatim: limit/backing/pinned/scratch/high-water/leased bytes, windows, refusals), `file` (on-disk occupancy `files`/`bytes`/`max_bytes` read under the evictor's lock, plus the cumulative `evicted_files`/`evicted_bytes` from `eviction_snapshot()`) |
| `ple` | `gather` = PLE_HIT_STATS cumulative counters (unique rows, resident pages, errors) and `hotset` = the hot-set stats the status line prints (hits/misses/fills/evictions/skipped/rehashes/size/mlocked/errors) — both drained with `cumulative=True`, so the **status line's interval drains are untouched** |
| `fsched` | only when `--schedule-policy fsched` is active: `debt`, current `plan` name, validated `cap`, and the running cohort (≤ 16 rows: rid, weight, lag, skips) |
| `interval` | the active interval |

## Cost and safety

The only new work is one `time.perf_counter` comparison per scheduler
iteration (`ingest_requests` is the top of every event loop, normal, overlap
and the disagg variants). When the interval is due, the gathering is
read-only serialization of counters that already exist — `get_pool_stats()`
(runs on every status line anyway), the host pool's `available_size()`, the
staging budget's `snapshot()` (takes only its small lock), the evictor's
telemetry lock, cumulative PLE drains, and the fsched account objects on the
running batch (≤ cap 12 requests). The whole body is wrapped so any surprise
logs at DEBUG and skips the event; a disabled publisher, a non-logging rank
or `SGLANG_SNAPSHOT_INTERVAL<=0` never reaches the body. No new collection
loop, thread or lock is created.

## Validation

`tests/check_cache_snapshot.py` (CPU-only, runs in both profile replays): the
real `_maybe_emit_cache_snapshot` is AST-extracted from the patched
`metrics_reporter.py` and executed against a fake scheduler/publisher harness
with faked PLE modules (`sys.modules` injection, so the cumulative-drain
contract is asserted on the fakes' own interval windows — a snapshot must not
reset what the status line will drain next). Asserts: one event per interval
(no emit inside the window, emit after the clock passes it, `<= 0` disables),
exact pool/mamba reconstruction, host/staging/file tier values (occupancy
under the evictor lock, cumulative evictions), cumulative PLE gather + hotset
numbers with interval windows untouched, fsched debt/plan/cap/cohort
(present when active, absent when not, as is the hicache section), resilience
(raising stats source → no propagate and no partial event; disabled publisher
and non-logging rank skip quietly), the interval knob's default/override/junk
parsing in `event_stream.py`, and the scheduler's single per-iteration hook.

Applies to both profiles. On the production profile (hierarchical cache off)
the event simply carries `pools`, `ple` and, under fsched, the fsched section.
