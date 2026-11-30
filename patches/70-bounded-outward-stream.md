# Patch 70: bounded outward streaming output and stream deadlines

## What the pin does

A streaming response is produced by one tokenizer generator per request. The
detokenizer appends every `BatchStrOutput` to `ReqState.out_list` and sets an
event; the generator drains the list and yields each output to the adapter,
which turns it into SSE frames and hands them to Starlette. Starlette writes
each frame with `await send(...)`.

Nothing bounds that path. If a connected client stops reading, the kernel and
uvicorn socket buffers fill, `await send(...)` never returns, and the request
generator is never resumed. The scheduler keeps decoding for a reader that is
gone, `out_list` grows without limit, and the response task, the request state
and the KV allocation stay alive indefinitely. There is also no upper bound on
the prefill heartbeat comments: an idle prefill can emit one every
`PREFILL_IDLE_HEARTBEAT_SECONDS` forever, and a long prompt whose comments
keep arriving could mask that no model content ever started.

## Change

`OutwardStream` (patch 69) becomes the owner of one streaming response's
output budget and clocks:

* `charge(nbytes)` runs in `_handle_batch_output` **before** the output is
  appended to `state.out_list` and records `(1, nbytes)` on the state.
  `release(chunks, nbytes)` runs when the consumer generator resumes, i.e.
  after the ASGI body write carrying that item completed. The write in flight
  is therefore charged too, and one tokenizer output that produced several
  SSE frames is counted once per handoff, not per frame.
* The default budget is 2048 pending chunks and 32 MiB of serialized output.
  The hidden `n > 1` prefill warmup child is marked non-streaming on its
  tokenizer-side copy, so it never enters the outward budget (its consumer
  reads exactly one output and leaves the generator suspended).
  A third consecutive producer output past either bound does not enter the
  queue: it is released immediately, dropped unless it is the terminal
  output, and the stream is failed with `output_backlog`. The already queued
  output is still delivered so the client can see the aborted request.
* `BoundedStreamingResponse` subclasses Starlette's `StreamingResponse` and
  wraps only non-empty `http.response.body` sends in `asyncio.wait_for`.
  A write that does not complete within the write deadline marks the stream
  failed with `write_deadline` and raises `OutwardStreamWriteTimeout`;
  uvicorn closes that connection. The default is 120 s, which a healthy
  long-poll-style slow reader does not hit: it measures one body write, not
  the time between tokens. The stream is found through
  `scope["sglang.outward_stream"]`, which `generate_request` sets from the
  FastAPI request scope; all five `StreamingResponse` sites (chat,
  completions, Anthropic messages, `/generate`, `/v1/responses`) use the
  wrapper.
* The first-content clock starts when the stream opens and stops only when
  the adapter sees a non-empty `text`/`output_ids` output
  (`OUTWARD_STREAM_FIRST_CONTENT_SECONDS`, default 1800 s). Setup frames and
  every heartbeat comment pass through without touching it. When it expires,
  the response fails with `first_content_deadline`.
* Heartbeat comments are gated by `note_heartbeat()`: at most
  `OUTWARD_STREAM_HEARTBEAT_MAX_COUNT` (512) and no comment at or after
  `OUTWARD_STREAM_HEARTBEAT_MAX_SECONDS` (1800 s) from stream open. The count
  and elapsed caps are independent of the content clock and of each other;
  after any failure the stream emits no further comments.
* `fail(reason, message)` is idempotent and goes through patch 69's exact-RID
  `OutwardStream.abort`: one `AbortReq(exact_rids=[...])` for exactly the
  live children, with a `finish_reason` `{"type": "abort", "status_code":
  500, "message": ...}`. The scheduler's ordinary abort echo becomes the
  explicit terminal SSE error frame and `[DONE]`, then retires the child
  through the existing `_drop_req_state` path. A writer that is itself
  blocked cannot receive the error frame; closing its connection is the
  explicit outcome.

The producer charges are released by the consumer in a `finally`, so a
cancelled or disconnected response cannot leak budget, and the bounds are
per outward stream, not global. Non-streaming requests skip every charge.

## Configuration

The defaults are module constants read from `environ` and unchanged by a
normal launch:

| variable | default |
| --- | --- |
| `SGLANG_OUTWARD_STREAM_MAX_PENDING_CHUNKS` | 2048 |
| `SGLANG_OUTWARD_STREAM_MAX_PENDING_BYTES` | 32 MiB |
| `SGLANG_OUTWARD_STREAM_WRITE_DEADLINE` | 120 s |
| `SGLANG_OUTWARD_STREAM_FIRST_CONTENT_DEADLINE` | 1800 s |
| `SGLANG_OUTWARD_STREAM_HEARTBEAT_MAX_COUNT` | 512 |
| `SGLANG_OUTWARD_STREAM_HEARTBEAT_MAX_SECONDS` | 1800 s |

They exist for the private timing fixtures in `check_prefill_heartbeat.py`;
they are not part of the production launch configuration.

## Tests

`tests/check_stream_rid_lifecycle.py` (host Python, both profiles) adds the
budget arithmetic: chunk and byte bounds trip independently, release clamps at
zero, the content clock ignores heartbeats, the count and elapsed caps bind
one at a time, a failed stream emits no comments, and `fail` is idempotent
over exactly the live children.

`tests/check_prefill_heartbeat.py` (in image, no GPU) adds:

* a real ASGI response whose first body write is held unfinished: the pending
  bound trips, the exact abort targets only that RID, the healthy peer
  response completes meanwhile, and the abort echo arrives as an error frame
  followed by `[DONE]`;
* the byte bound with a write in flight;
* a 0.2 s write deadline on an unfinished write (`OutwardStreamWriteTimeout`,
  exact abort, blocked then retired after the echo);
* a 0.3 s first-content deadline under setup frames and heartbeats;
* heartbeat count and elapsed caps with the content clock kept separate.

No selection, capacity, cache, scheduler, model or nonstreaming behavior
changes. Administrative prefix aborts and `abort_all` are untouched.
