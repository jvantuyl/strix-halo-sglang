# Patch 74: prefill-allocation backpressure instead of a scheduler crash

Profile-independent (both `production` and `hicache-trial`).

## What the pin does

`alloc_paged_token_slots_extend` (`mem_cache/allocation.py`) computes an
over-estimated token need (one extra page per request per class), evicts,
and calls `allocator.alloc_extend`. When the full (paged KV) token pool is
saturated the allocator returns `None` and the wrapper logs, pretty-prints
the radix tree and unconditionally raises

```
RuntimeError("Prefill out of memory. Try to lower your batch size.")
```

which kills the scheduler process; the unit auto-restarts and every
in-flight request is lost. Production hit this on 2026-12-02 08:12:56 and
2026-12-04 13:25:43 PST, both times with full-token usage at 1.00 under
several long-context generations plus a deep ~40k prompt queue, and
eviction freeing 0 because 349 radix nodes were full_lock-pinned (HiCache
streamed-restore pins from patch 67 plus running prefixes). The pin's own
mitigation — `retract_decode` when `check_decode_mem` fails — covers only
the decode path, not this admission-time allocation.

## Change

### `mem_cache/allocation.py`

* New `PrefillAllocExhaustedError(RuntimeError)`. The paged extend failure
  raises it with byte-identical diagnostics; the log line and
  `pretty_print()` stay.
* Nothing else softens: request-slot exhaustion
  (`alloc_req_slots`), the non-paged `alloc_token_slots` raise (which
  `alloc_for_decode` and the dLLM KV-reuse path also use) and every other
  failure in the module remain anonymous hard `RuntimeError`s.

### `managers/scheduler.py`

`get_new_batch_prefill` wraps its `new_batch.prepare_for_extend()` call;
on `PrefillAllocExhaustedError` the new
`Scheduler._defer_prefill_alloc_exhausted` backs out the
admitted-but-unlaunched batch. The batch was never dispatched and holds no
KV, so:

* **New requests** go back to the waiting queue through
  `_add_request_to_queue` (one-tick deferral). The pin's not-added
  cleanup is mirrored per request: staged Mamba COW/clear metadata is
  reset and a freshly allocated Mamba slot is freed. Like a retracted
  request, a deferred request keeps its radix lock until it settles.
  `running_batch.batch_is_full` is set exactly like the pin's
  `AddReqResult.NO_TOKEN` handling (under HiCache/unified linking:
  only when something remains servable), which throttles re-admission.
* **A chunked-prefill continuation in the failed batch** is aborted: its
  partial KV cannot simply be re-queued. The abort goes through
  `abort_request` with patch 69's exact-RID contract
  (`exact_rids=[rid]`) and an explicit 503 "Prefill out of memory …
  Please retry." finished_reason, so only that one request dies.
  `abort_request` only records the deferred teardown marker
  (`_pending_chunked_abort_req`); mid-iteration teardown is unsafe, and
  `process_pending_chunked_abort` performs the release on the next tick.
  This tick's `inflight_middle_chunks` increment is undone, because no
  forward launched and no result processor will consume it.
* **A chunk split created by this very tick** (`adder.new_chunked_req`) is
  undone instead: `chunked_req` is cleared and the request is re-queued
  whole.
* **A continuation that was not part of the failed batch** (it was not
  admitted this tick) stays in place and retries on a later tick.
* **Decode rows are protected structurally**: the mixed-chunk decode rows
  are merged (`mix_with_running`) only *after* a successful
  `prepare_for_extend`, so the failure path never sees them — the running
  batch is returned untouched and keeps decoding, which is exactly what
  drains the pool under saturation.

Every other caller of `prepare_for_extend` (split prefill, the dLLM
scheduler mixin, the dynamic chunk sizer) still sees the hard error.

### Known cosmetic effects

* `_notify_prefill_admitted` already ran, so a request with a prefill
  heartbeat may have sent its "left the queue" comment before being
  re-queued one tick later. The heartbeat flag is re-set on requeue; no
  progress is misreported (no forward ran).
* Under the HiCache trial, `_account_prefill_cache_admission`'s
  admission-time expected-hit accounting is charged again on the retry
  tick. Patch 72's actual-use attribution only commits at `run_batch`,
  which this path never reaches.

## Tests

`tests/check_prefill_alloc_backpressure.py` (host Python, replayed tree,
no GPU) drives the real patched code extracted with `ast`:

* the real `alloc_paged_token_slots_extend` with a failing allocator
  raises `PrefillAllocExhaustedError` (a `RuntimeError`) carrying the
  wanted-token diagnostics, and the non-paged `alloc_token_slots` keeps
  its anonymous hard raise;
* the real `_defer_prefill_alloc_exhausted` + the real `abort_request`:
  new requests are requeued with their Mamba state cleaned up and
  admission is throttled (`batch_is_full`), the running decode batch is
  returned untouched;
* a continuation in the failed batch is aborted through the deferred
  chunked-abort seam (exact-RID spec, 503 reason, this tick's inflight
  increment undone) and is *not* requeued, while its batch peers are;
* a chunk split created by the same tick is undone (`chunked_req`
  cleared, request requeued whole, no abort);
* a continuation outside the failed batch is left in place to retry;
* hard-error preservation: the admission site catches only
  `PrefillAllocExhaustedError` (no broad `except RuntimeError`), and the
  anonymous raises survive in the source.

No selection, capacity accounting, cache or serving setting changes.
