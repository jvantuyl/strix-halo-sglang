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
  tokenizer-side copy, so it never enters the outward budget.
  A producer output past either bound does not enter the queue: it is
  released immediately and the stream is failed with `output_backlog`.
  Accepted terminal output stays charged through its own send. An
  over-budget terminal is the exception: the finished child has already been
  retired, so no abort echo can deliver its failure and it is not sent as a
  success. Instead the payload is dropped and replaced by the explicit error
  terminal: empty `text`/`output_ids`, the `{"type": "abort", "status_code":
  500}` `finish_reason`, and a `meta_info` rebuilt only from an allowlisted
  scalar set (`id`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens`,
  `cached_tokens`, `image_tokens`, `audio_tokens`, `video_tokens`; the id is
  capped at 64 characters). Payload-bearing metadata, top-level
  `prompt_token_ids` and every other key are dropped, so even native
  `/generate` (which serializes the dict directly) sends a small explicit
  error. Every adapter formats it as one terminal error frame. The already
  queued output is still delivered so the client can see the aborted request.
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
  the response fails with `first_content_deadline`. The same deadline is
  enforced inside the hidden `n > 1` warmup (`_stream_with_idle`), whether or
  not idle comments are enabled; the warmup child is non-streaming, so its own
  output never satisfies the clock. The pin raises `HTTPException` when a
  non-streaming child receives a 500 abort; the wrapper turns that into the
  outer response's explicit error terminal and stops before the fanout.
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
* a non-finishing hidden `n > 1` warmup (with and without heartbeat comments)
  whose first-content deadline expires, aborts exactly the warmup child and
  ends the response with its explicit error terminal;
* an accepted terminal whose charge is held until its send completes, and an
  over-budget terminal that is replaced by the explicit error terminal with
  no abort echo for the retired RID;
* raw ASGI wire contracts for the completion, Anthropic, native `/generate`
  and `/v1/responses` adapters, counting every finish-bearing frame: one
  `stop` and one requested-usage frame before the sole final `[DONE]` for
  completions; one `message_start` with input usage, one terminal
  `message_delta` with stop reason/output usage and a sole `message_stop` for
  Anthropic; one finish-bearing JSON frame with finish reason and token
  counts before the sole final `[DONE]` for native `/generate`;
* heartbeat count and elapsed caps with the content clock kept separate.

No selection, capacity, cache, scheduler, model or nonstreaming behavior
changes. Administrative prefix aborts and `abort_all` are untouched.

## Round-2 repair: terminal charge and warmup deadline

Round-1 scrutiny confirmed two lifetime gaps at the pin:

* The producer released an over-budget terminal's charge and still queued it.
  The finished child had already been retired, so `stream.fail()` had no live
  RID to abort and its echo never formed: the client could receive a
  successful terminal outside the budget. The producer now replaces that
  payload with the explicit error terminal; accepted terminals stay charged
  until their send resumes.
* The hidden `n > 1` warmup only used `_stream_with_idle` when idle
  comments were enabled, and that wrapper enforced only the heartbeat caps.
  It now always carries the outward first-content deadline when a stream
  exists, and idle comments are a separate flag. The warmup child stays
  non-streaming, so its own output does not satisfy the clock. When the pin
  raises `HTTPException` for the non-streaming child's 500 abort, the wrapper
  yields the outer response's explicit error terminal and the batch handler
  returns before expanding the fanout; the wrapper is explicitly closed
  rather than left suspended for the event-loop teardown (which segfaulted
  the in-image fixture).

## Round-3 repair: bounded terminal metadata and exact route terminals

Round-2 scrutiny kept two blockers.

* Retaining metadata: the round-1 replacement kept all of the original
  `meta_info` and top-level `prompt_token_ids` after releasing the terminal's
  only charge. Large logprobs, hidden states, sampling data, routed-expert
  data or prompt IDs therefore left the response uncharged, including through
  native `/generate`'s direct serialization. `_outward_terminal_error` now
  copies only the fixed scalar allowlist above and the abort finish reason,
  with an empty `text`/`output_ids` and no `prompt_token_ids`.
* Missing route assertions: the raw ASGI tests exercised real
  `BoundedStreamingResponse` paths but did not count finish-bearing frames or
  check route-specific usage/terminal fields. They now do (completions,
  Anthropic and native `/generate`, as listed under Tests).

New in-image case `test_over_budget_terminal_metadata_stays_bounded` drives a
native `/generate` victim whose `alpha` write is held pending, sets only the
byte budget (`in_flight + 512`, default chunk capacity), and overflows with a
terminal carrying `prompt_token_ids=range(4096)` and
`hidden_states=[range(4096)]`. It asserts the byte overflow (not chunks), a
healthy peer's ordered `alpha beta omega` completion during the stall, and a
victim error body under 4 KiB with one abort/500 terminal, the scalar
allowlist, no `prompt_token_ids`/`hidden_states`/`omega`, and one final
`[DONE]`. The previous candidate
(`sha256:b71cc1ab…f8bbc66`) fails this case because it retains
`prompt_token_ids` and the 4096-element hidden state; the repaired candidate
`strix-halo-sglang:hicache-trial-terminal-repair`
(`sha256:24298a22…b3a52968f`) passes the focused cases and the full 31-case
fixture. The pinned CPU gate passes both profiles (production 149/149, trial
152/152, focused 33/33, disk 155/155, stream 236/236, eviction 39/39).
