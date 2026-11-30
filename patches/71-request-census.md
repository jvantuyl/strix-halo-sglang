# Patch 71: one scheduler-owned request census

## What the pin does

The pin reports `num_running_reqs` as `len(running_batch.reqs)`
(`load_inquirer.get_loads`, `report_prefill_stats`, `report_decode_stats`,
`_maybe_log_idle_metrics`). That is a *forward-row* count:

* a request in a chunked prefill is held in `chunked_req` and the prefill
  batch, not `running_batch`, so a lone long prefill reports `0` running;
* a grammar-compilation wait is neither running nor in `waiting_queue`, and a
  HiCache/storage prefetch wait is not counted anywhere;
* a mixed batch reports the same total whether its rows are prefill or
  decode, and no phase split is exported;
* a request with `to_finish`/`finished_reason` set is still counted as
  running until the batch is filtered;
* `/v1/loads` (`LoadSnapshot.num_running_reqs`), the Prometheus gauge and the
  scheduler log line can disagree because each is derived from a different
  live structure at a different time.

There is no way to reconcile "running + queued + blocked + finishing" with
the live request set, and nothing separates a scheduler request from a
response whose scheduler work is done but whose HTTP write is not.

## Change

`managers/scheduler_components/request_census.py` builds one snapshot of
unique scheduler request IDs:

* **running** split into **prefill** and **generation**. Forward batches
  (`running_batch`, `last_batch`, pipeline micro-batches) and the retained
  `chunked_req` are enumerated; a mixed batch is split by its committed
  `decoding_reqs`, so `running == prefill + generation`.
* **queued**: `waiting_queue`, the grammar queue, HiCache `ongoing_prefetch`
  request IDs, dLLM staging and (when applicable) PD bootstrap/prealloc/
  transfer/retracted queues.
* **blocked**: an abort received for a request the scheduler still owns
  (`to_finish` or `finished_reason` is `FINISH_ABORT`), including the deferred
  chunked-abort marker. It stays blocked through the pin's final forward and
  leaves only when the ordinary cleanup removes it.
* **finishing**: a non-abort terminal result is recorded but the request is
  still in a scheduler structure (the overlap scheduler retains finished rows
  until the next filter).

A request ID seen in several structures (running and last batch, chunked
request and its batch, waiting and prefetch) is assigned once, in the
precedence blocked → finishing → generation → prefill → queued. The buckets
therefore partition every live scheduler RID; `total` is the sum.

The coincidence of the values with the identity is the invariant the tests
check: every RID appears in exactly one bucket and `running + queued +
blocked + finishing == total`.

### Surfaces

* `LoadSnapshot` gains `num_prefill_reqs`, `num_generation_reqs`,
  `num_queued_reqs`, `num_blocked_reqs`, `num_finishing_reqs` and
  `num_live_reqs`; `num_running_reqs` now *is* the census running count.
  `/v1/loads` returns them directly under each DP rank. There is no legacy
  field re-interpreted by an adapter.
* `SchedulerStats` carries the same fields and `SchedulerMetricsCollector`
  exports `sglang:num_{prefill,generation,queued,blocked,finishing,live}_reqs`.
  `sglang:num_running_reqs` is the direct running count. Forward-row and token
  measures (`step_time_dict`, mixed prefill/decode row and position fields,
  `num_queue_reqs`, `num_grammar_queue_reqs`, token gauges) are unchanged.
* The prefill/mixed and decode status lines keep `#running-req:` as the direct
  running count and append
  `#prefill-req/#generation-req/#queued-req/#blocked-req/#finishing-req`.
  The structured event fields gain the same names. The fully-idle metrics
  path also republishes from the census, so drained counters reach zero.

### Transport-only states (tokenizer)

Patch 69's `OutwardStream` now distinguishes the two states the scheduler
does not own:

* **transport blocked**: dispatched children whose exact abort was sent and
  whose tokenizer state has not yet been removed by the scheduler's
  cleanup/ack. This is `blocked_rids()`, unchanged.
* **HTTP-only drain**: children whose terminal frame has started being
  written and whose write has not completed. The response generator marks
  the child when it yields its terminal `data`/abort frame; the outer
  `BoundedStreamingResponse` clears it once, in its `finally`, after the
  adapter's finish-reason, usage and `[DONE]` sends complete (or when the
  response is torn down). A non-streaming result has no bounded wrapper, so
  its generator clears its own entry in `finally`. A retired request with
  only this work left appears here and nowhere in scheduler occupancy.

`TokenizerManager.outward_request_counts()` sums these over live outward
responses (a weak set, so a finished response leaves nothing behind) and
publishes `sglang:num_transport_blocked_reqs` and
`sglang:num_http_drain_reqs`. `/v1/loads` adds a top-level `outward` object
with both counts, plus matching Prometheus lines in `format=prometheus`.
Blocked children leave the blocked count at the same `_drop_req_state`
removal that retires them; HTTP drain is never added to `num_live_reqs`.

## Repair: cache-handle identity in `ongoing_prefetch` (2026-11-30)

Real file HiCache under concurrent requests exposed a mixed-key failure.
`mem_cache/buffer_mode/pipeline.py` keys `tree_cache.ongoing_prefetch` by
`CacheRequestHandle` (a dataclass with `rid` and `attempt_id`) while the
hiradix cache and the waiting queue use the request-ID string. The census
consumed the raw keys, so a bucket could hold both a handle and a string and
`rids.sort()` raised `TypeError: '<' not supported between instances of
'CacheRequestHandle' and 'str'`.

The census resolves the logical RID at ingestion:
`add_rid(getattr(key, "rid", key), QUEUED)`. Deduplication, precedence and
sorting now see one string identity; a handle whose RID is also in the
waiting queue is counted once, a handle-only RID appears once, and
string-only behavior is unchanged. `ongoing_prefetch` is only read: cache
ownership, its handle-key mapping and the file namespace are untouched.

The pre-fix failure is preserved in
`handoffs/2026-11-30T18-44-16-907Z__qwen-opt-in-on-image-profiler__3c1a5588-2b02-4372-a018-19d83af4f00a.json`
(one of two four-request concurrent 8k bursts) and in
`/home/llm/scratch/profopt-20261130/control/server.log`: six
`load snapshot publish failed: '<' not supported between instances of
'CacheRequestHandle' and 'str'` warnings while the concurrent 8k client
stopped at 44 of 128 tokens. The stats-reporting call sites in
`metrics_reporter.py` call the same unguarded `snapshot()`, so a stats report
landing in the mixed-key window can terminate the scheduler; the load
snapshot publisher catches the error and warns instead.

Replayed on the repaired candidate image under a private `--network none`
container with the fixed model and the production flag set plus the file
HiCache backend: four distinct 8,192-token prefixes were written cold, the
device cache was flushed, and the same four were started together.
`/v1/loads` queued peaked at 4; all four returned `cached_tokens=8128` with
`cached_tokens_details.storage=8128` and the same output IDs as their serial
runs, `sglang:storage_prefetch_hit_tokens_total` increased by 32,512 and
`hicache_staging_leased_bytes` reached 18,743,296 B during the overlap. The
server log had no `load snapshot publish failed`, `Scheduler hit an
exception`, traceback or cache-handle TypeError; the batch lines carried
`#queued-req: 3/2/1/0` with `#running-req: 1`, and the final census and
`outward` counts were zero. Raw logs, client JSON, resource samples and the
preserved pre-fix failure are under
`/home/llm/scratch/census-prefetch-rid/` and in
`library/request-census.md`.

## Boundaries

Selection, capacity, cache, scheduler flags, model and serving settings are
unchanged. `num_running_reqs` changes meaning from forward rows to unique
requests for every consumer of that field (Prometheus, `/v1/loads`, the
deprecated `/get_load` projection, KV-event `request_active_slots`); that is
the requested direct count, not a compatibility shim. The PD branches keep
working because the census enumerates the disagg queues rather than relying
on `running_batch`.

## Tests

* `tests/check_request_census.py` (host Python, both profiles): held
  `1/1/0` prefill-only and `5/1/4` mixed states, duplicate appearances,
  grammar/cache waits, abort-blocked through cleanup, finishing retention,
  the partition identity, the log suffix, the tokenizer
  blocked → retired → HTTP-drain transition including a healthy peer, and the
  outer response's once-only drain release. The cache-handle case mixes
  string and `CacheRequestHandle` keys with an overlapping waiting-queue RID
  and a handle-only RID, and asserts the exact sorted RID list, unique queued
  and total counts and a string-only bucket; the pinned source's
  `CacheRequestHandle(rid, attempt_id)` shape is checked too.
* `tests/check_request_census_export.py` (in image, CPU, no GPU): drives the
  real `SchedulerMetricsCollector`/`/metrics` route with the held states,
  writes and reads a real `LoadSnapshot` through the SHM writer and queries
  the real `/v1/loads` route, and checks the tokenizer gauges.
* `tests/check_mixed_batch_logging.py` (in image, CPU, no GPU): the mixed and
  prefill log lines report `#running-req:` from the census with the five new
  fields, while the forward-row/position and token fields are unchanged.

## Live evidence (fixed Qwen candidate, private loopback container)

Audited production flags (fsched, mixed chunk, interval 0, NEXTN 3/1/4,
FP8 KV, 524,288 tokens, cap 12, 60 BF16 Mamba slots, HiCache off). Only two
observability settings differ from production: the load snapshot publishes
every iteration (production default: every 15 decode iterations) and the
outward write deadline is 20 s so a reset stream ends.

* prefill-only hold: `/v1/loads` and `/metrics` both reported running 1,
  prefill 1, generation 0, live 1; the log line was
  `Prefill batch ... #running-req: 1, #prefill-req: 1, #generation-req: 0`.
* mixed hold: both surfaces reported running 5, prefill 1, generation 4,
  live 5; the log line was `Mixed batch, prefill rows/positions: 1/1856,
  decode rows/positions: 4/4 ... #running-req: 5, #prefill-req: 1,
  #generation-req: 4`.
* transport abort: `sglang:num_transport_blocked_reqs` reached 1 and returned
  to 0, the scheduler census reported the RID as blocked (1) while it still
  owned it, and a healthy peer streamed 60 KB to a normal terminal frame.
* drained zero: every census field and gauge returned to 0, and both
  `outward` counts were 0.
* fixed model: an ordinary nonstreaming answer returned text and
  `completion_tokens=29` (`reasoning_tokens=26`); decode lines still report
  token counts, throughput and acceptance.
* `tests/check_prefill_heartbeat.py`: the patch-69/70 cases continue to run;
  the census does not change their framing. The patch-71 cases hold the chat
  adapter's usage chunk and its final `[DONE]` send unfinished and observe
  `http_drain=1` through both, then one zero update after completion, and one
  zero update when a response is torn down mid-send.

## Round-2 repair: drain ownership

Round-1 scrutiny confirmed that the streaming generator cleared its drain
entry in `finally`, i.e. when the adapter asked for the next item, before the
adapter's finish-reason, usage and `[DONE]` writes completed. The entry now
follows the outer response: `note_http_drain_started` is unchanged, the
tokenizer generator clears only non-streaming results, and
`BoundedStreamingResponse.__call__` calls the stream's idempotent
`finish_http_drain()` in `finally`. The host census case checks the once-only
release; the in-image case holds the real usage and `[DONE]` sends.
