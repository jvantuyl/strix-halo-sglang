# 65: JSON SSE heartbeats for streamed generation

The OpenAI chat and completion handlers used to wait for the first model
output before returning a streaming HTTP response. A long queue or prefill
could consume a client's entire initial-response deadline, and after the
response opened a slow block or a decode stall produced no bytes at all.

With `SGLANG_PREFILL_HEARTBEAT=1`, the supported streaming generation
endpoints write one compact JSON object per heartbeat on an SSE comment line.
Standard `data:` frames keep their existing content, order and framing.

```text
: {"type":"heartbeat","state":"open"}

: {"type":"heartbeat","state":"queued","earlier_queue_entries":3}

: {"type":"heartbeat","state":"prefilling","tokens_remaining":6230}

: {"type":"heartbeat","state":"waiting"}

data: {"id":"...","choices":[...]}

data: [DONE]
```

Each comment is exactly `: ` + the object with no whitespace + `\n\n`.

## Lifecycle

- `open` is sent once after frontend validation and dispatch, before the
  scheduler has admitted the request. It does not claim a block completed.
  A request rejected before dispatch (validation, tokenization) gets no
  comment and no `200` stream; `/v1/responses` still emits its usual
  `response.created` / `response.in_progress` events first.
- `queued` requires actual initial wait-queue membership. The scheduler emits
  one transition when the request is appended to the initial wait queue and
  one when it is committed into a prefill batch. `earlier_queue_entries` is
  the nonnegative number of entries present before it at that one snapshot.
  Under `fsched` it is not a live rank, a FIFO promise or an ETA, and it is
  omitted for fanout when children entered at different snapshots.
- `prefilling` carries `tokens_remaining` from each completed initial-prefill
  block: the request's model prompt length minus the absolute end of that
  block, including the cached prefix. `0` marks the final block. The count is
  read from the completed batch's CPU lengths, never from the live request's
  mutable extension range (overlap may already be scheduling the next block).
- `waiting` is neutral: no phase is confirmed.
- No heartbeat includes request IDs, prompts, queue internals or other
  requests' details.

## Idle floor

One monotonic idle deadline per outward streaming response (the single
request waiter or the batch fanout harness, never a per-child timer) emits a
comment after about 15 seconds without an outward frame. Progress, ordinary
data, the opening frame and a previous heartbeat reset it; a missed tick
emits one comment, never a burst. The rendered state is the latest
request-scoped phase: `queued` with its stored snapshot while in the initial
queue, `prefilling` with the last actual remaining count, otherwise
`waiting`. The first decode output clears the prefill phase, so a later
decode stall reports `waiting`, not stale progress. The timer is a wait
timeout on the existing response loop: there is no extra task, it does not
consume or cancel the result stream, and terminal, error or disconnect ends
it with the existing abort/cancellation behavior.

## Routing and filtering

Queue transitions and prefill progress are typed messages on the existing
scheduler -> detokenizer -> tokenizer output IPC path, carrying the full
request ID and HTTP worker route. Aborted, invalid, separate pre-queue
grammar, retracted decode and already-admitted rows do not create or revive
initial queue status; one snapshot is kept per request and stale/reordered
`queued=True` updates are ignored after admission or real progress. Decode
rows in mixed batches do not emit prefill progress.

The streaming adapters for `/v1/chat/completions`, `/v1/completions`,
`/v1/responses`, Anthropic `/v1/messages` and native `/generate` pass the
comments through unchanged. Non-streaming and non-SSE engine consumers do not
opt in: they never ask for heartbeats and the tokenizer manager neither
yields comments nor arms the idle deadline.

## Scope and evidence

The image defaults to off. The Qwen deployment launcher enables it by
default; set `SGLANG_PREFILL_HEARTBEAT=0` in the unit environment to disable
all opening, queue, progress and idle comments.

`tests/check_prefill_heartbeat.py` is the CPU regression (15 cases): one raw
`stream: true` chat JSON POST through validation, the real adapter and a
uvicorn/Starlette streaming route; the RID decoded from the real request
Pickle-over-ZMQ socket; scheduler queue/progress/abort/terminal messages over
the production detokenizer and tokenizer paths; per-chunk gate exclusions;
fanout with cancellation and cleanup; flag-off and non-streaming paths;
repeated idle/reset timing; post-open system error and graceful abort; and a
real HTTP client disconnect that must send exactly one RID-scoped abort and
clean up after the scheduler acknowledgment.

The same probe is runnable against the prior immutable image. It opens the
legacy stream with `: stream open\n\n`, then sends no frame during a 0.9 s
scripted silence before real progress. Against the extended source it opens
with JSON `open`, emits idle comments at 0.25 s and 0.50 s, resets the
deadline on real progress, and ends with data/usage/`[DONE]`. The prior
image `sha256:0d98e210c078c73405369800c035c79862f6a93778e84ffbcbbb22b66d042626`
still passes its shipped 7-case suite. This demonstrates the missing idle
floor and its fix, not the reported cold 60k+ live incident: there is no
request-correlated trace for that incident and the single cold real-model
raw-curl probe remains deferred to a separately approved window. An
intermediary that buffers SSE can still delay every comment, and the deferred
probe is the only check of the real model, transport and client path.

The JSON comment form is staged in the inactive combined candidate
`sha256:62b2a13b2ff83d1f74c74a5d77791d5e2b006f0028ee1e7051bfd09afe634f14`
(source `158087e`). It is not active on the host; production still runs the
earlier patch-65 image with text comments.

Run the CPU regression in the patched serving image:

```bash
python3 tests/check_prefill_heartbeat.py -v
```
