# Patch 73: stream-ack consumption guard for the buffer-mode load path

Trial profile only (`SGLANG_BACKPORT_PROFILE=hicache-trial`). Production
images assert this patch's markers are absent and change nothing.

## The incident

The production server crashed three times on 2026-12-04 (17:09:57,
17:14:37, 17:18:08 UTC) with the same scheduler exception, each followed by
the SIGQUIT teardown hitting `AssertionError: Double-free detected` in
`pool_host/base.py` `free()` via `storage_attachment.py` `detach`:

```
unified_radix_cache.py, loading_check:
    node, lock_params, host_lock_params = self.ongoing_load_back.pop(ack_id)
KeyError: -1099511627819   # -(2**40 + 43)
KeyError: -1099511627800   # -(2**40 + 24)
KeyError: -1099511627792   # -(2**40 + 16)
```

## Root cause

The failing values are not error codes. They are **legitimate synthetic
stream-load ack ids**: patch 67 issues each streamed-restore window's H2D
under `STREAM_LOAD_ACK_BASE - counter` (`-(1 << 40) - n`), passed as
`node_id` to `cc.load` and registered in `_stream_load_acks`. The journal
shows a streamed restore progressing window by window in every crash, and
the `KeyError` id is always the ack of the most recently copied window.

The bug is a wrong return value, not a lost entry:

1. `loading_check` gives each finished ack id to
   `buffer_pipeline.try_finish_load_back` first and pops `ongoing_load_back`
   only when that returns `False`.
2. `try_finish_load_back` → `_try_finish_stream_load` pops the state (the
   fill ack is consumed, "window copied" is logged) and then tries to submit
   the next window.
3. When that submission **defers** — every crash is immediately preceded by
   `HiCache streamed restore window deferred ... reason=aux_capacity`, the
   final aux-bearing window that cannot take staging — the function
   returned `state.phase in ("ready", "failed")`, i.e. **False**.
4. `loading_check` therefore treated the already-consumed ack as unhandled
   and popped `ongoing_load_back[synthetic_id]` — a KeyError by
   construction, since synthetic ids live far below every real node id.

The teardown double-free is a downstream casualty: the exception aborts
`loading_check` mid-ack (remaining node ids unprocessed, staging frees half
applied), and the detach drain then releases already-released slots.

## The fix

1. **`_try_finish_stream_load` returns `True` whenever it popped a state.**
   Whether the *next* window deferred or failed is progress-tick business,
   not an ack verdict. This alone removes the KeyError.
2. **`try_finish_load_back` never falls through to `ongoing_load_back` for
   a synthetic id** (`ack_id <= STREAM_LOAD_ACK_BASE`, which also covers
   the write base at `-(1 << 48)`): an unknown synthetic id is a duplicate,
   raced or reset-orphaned delivery; it is consumed with an error log
   carrying the live stream-ack keys and the ongoing buffer count, so the
   producer is identifiable from the next journal occurrence.
3. **`start_streamed_restore` no longer blindly resubmits an existing
   restore whose window read or H2D is still outstanding.** A storage-lookup
   reissue (the journal shows `reissue cap reached attempts=8` before crash
   1) reaching the old resubmit path would allocate a second window for the
   same range and clobber `state.operation`/`state.host_indices` under the
   in-flight window, leaving the registered fill ack pointing at corrupted
   state. Phases `consume`/`load` and any inflight fetch now return
   "progressing"; a deferral (`fetch`, not inflight) still retries.
4. **`loading_check` pops `ongoing_load_back` defensively**: an unmatched
   ack id is logged with full context (the ack's remaining node ids, the
   ongoing key sample, buffer-pipeline presence) and skipped instead of
   crashing the scheduler; the remaining node ids of the same ack still
   process.

The drain-time double-free assert is deliberately not touched: it only
fired during the teardown that followed the KeyError, so removing the
KeyError removes its trigger. An independent periodic double-free would
still assert loudly.

## Validation

`tests/check_hicache_ack_guard.py` (CPU, no GPU, no SGLang runtime):
extracts the patched methods from the replayed tree and drives them with
fakes — the deferred-next-window ack must return True, a duplicate synthetic
ack must be consumed by `try_finish_load_back` with an error log, an unknown
non-synthetic id must still return False, a reissue must not resubmit an
in-flight window, and `loading_check` must skip an unknown ack id (including
the exact crash-1 id `-(2**40 + 43)`) while still processing the known ids
of the same ack. Wired into `tests/check_patches.py`'s trial-profile gate.

`tests/check_hicache_stream.py` (patch 67's gate) encodes the old ack
verdict in two assertions; both are updated to the corrected contract, with
comments: "a short arena defers the next window instead of settling" now
expects `try_finish_load_back` to return True while `state.deferred` still
holds (the old `False` is the KeyError), and "a repeated late ack is a
no-op" now expects the duplicate synthetic ack to be consumed (True) while
remaining a state-wise no-op (sizes, idleness and progress counters
unchanged).

## Files

* `mem_cache/buffer_mode/pipeline.py` — fixes 1-3
* `mem_cache/unified_radix_cache.py` — fix 4 (loading_check)
