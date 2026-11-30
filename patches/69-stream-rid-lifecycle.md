# Patch 69: exact-RID outward stream dispatch, abort and retirement

## What the pin does

`Scheduler.abort_request` matches a target with

```python
recv_req.abort_all or req.rid.startswith(recv_req.rid)
```

for the chunked request, the waiting queue, the grammar queue, the
disaggregation queues and the running batch. That contract exists for two
administrative callers: a client disconnect (`abort_request(rid)`) and a
control-plane abort (`abort_request(abort_all=True)`).

It is not a safe transport contract. A failed outward response only knows the
child RIDs it actually dispatched, but an abort built from a short RID also
hits every live request whose RID begins with it. A prefix collision is
plausible whenever request IDs share a stem, and a repeated failure can
re-abort a sibling that has already finished or already received its abort.
The scheduler cannot tell "abort exactly this child" from "abort this
administrative prefix".

## Change

`AbortReq` gains an optional exact target set:

```python
exact_rids: Optional[List[str]] = None

def matches(self, rid: str) -> bool:
    if self.exact_rids is not None:
        return rid in self.exact_rids
    return self.abort_all or rid.startswith(self.rid)
```

When `exact_rids` is absent, `matches` is byte-for-byte the old predicate, so
administrative aborts are unchanged. When it is present, membership is the
whole contract and `rid` is unused (the tokenizer sends `""`, which would
prefix-match everything under the old predicate).

Every abort comparison in the scheduler, the grammar manager, the dLLM queue
helper and the encoder waiting list now calls `matches(...)`. The deferred
chunked-prefill path replays the saved `AbortReq` only for an `exact_rids`
transport abort, so an exact abort stays exact after the chunk finishes. A
legacy prefix or `abort_all` request keeps the pin's
`AbortReq(rid=req.rid)` retry: the broad administrative selector applied once,
when the abort arrived, never again at retry time, so a request admitted
between the deferral and the retry is not swept.

## Tokenizer seam

`OutwardStream` is the lifecycle owner for one outward streaming response:

* `note_dispatched` runs from `_mark_state_dispatched`, i.e. after
  `_dispatch_to_scheduler` accepted the child. A state created but never sent
  is not in the stream.
* `live_rids()` is exactly the registered children still in `rid_to_state`
  with `abort_sent` false. `blocked_rids()` is the abort-sent subset still
  waiting for the existing cleanup/ack path. `retired_rids()` records the
  children whose `rid_to_state` entry the tokenizer removed.
* `abort()` calls `_abort_rids_exact`, which marks every live child
  `abort_sent`, sends **one** `AbortReq(exact_rids=[...])`, and counts one
  aborted request per RID. A second call has nothing live and sends nothing;
  a child finished by a racing result is already gone.
* `_drop_req_state` is the single removal point for `rid_to_state` (normal
  batch output, terminal abort frame, scheduler abort echo, undispatched
  failure cleanup) and retires the RID from its stream.

`generate_request` opens the stream and attaches it to every child state,
including the hidden non-streaming warmup child of `n > 1` and each fanout
child. The failure path `_release_req_states_on_failure` now drops
undispatched states and sends one exact abort for the dispatched ones instead
of one prefix abort each. `abort_request(rid)` and `abort_request(abort_all=)`
are untouched.

## Tests

`tests/check_stream_rid_lifecycle.py` runs on the pinned replay tree (host
Python, no GPU) and covers:

* `AbortReq.matches`: exact membership vs. the unchanged `abort_all`/prefix
  contract.
* the real `Scheduler.abort_request`: an exact abort removes only the exact
  waiting RID and marks only the exact running RID (`to_finish`); a
  prefix-colliding peer and a healthy mixed peer stay queued/running, so the
  planner's next candidate set excludes the cancelled request and includes
  the peers.
* the real deferred chunked-prefill retry (`process_pending_chunked_abort`)
  after the target moves on: a legacy prefix abort and an `abort_all` retry
  use the pin's `AbortReq(rid=req.rid)`, so a newly admitted prefix-matching
  peer survives; an exact abort replays its saved RID set and leaves both the
  prefix peer and a healthy peer alone.
* the real `OutwardStream` and `_abort_rids_exact`: registration only at
  dispatch, one exact message, idempotence after repeated failure, a racing
  finish excluded, blocked until retirement, and retired through the ordinary
  state-removal path.

`tests/check_prefill_heartbeat.py` adds an in-image end-to-end case over the
production Pickle-over-ZMQ sockets: dispatch registration for a live
`generate_request`, the exact `AbortReq` payload, the real scheduler abort
entry point, the ordinary abort echo, retirement, and duplicate-failure
idempotence.

No selection, capacity, cache, scheduler or serving setting changes. The
existing administrative prefix-abort path is preserved exactly.
