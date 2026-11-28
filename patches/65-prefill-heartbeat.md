# 65: Open streaming responses before prefill and report completed blocks

The OpenAI chat and completion handlers used to wait for the first model
output before returning a streaming HTTP response. A long queue or prefill
could consume a client's entire initial-response deadline.

With `SGLANG_PREFILL_HEARTBEAT=1`, a streaming generation request yields
`: stream open\n\n` after frontend validation and scheduler dispatch. It does
not wait for scheduling, prefix matching, or a GPU forward. The opening
comment does **not** claim a block has completed. On `/v1/responses`, the
endpoint's usual `response.created` and `response.in_progress` events can
precede it.

Each completed prefill block then sends `: prefilling, N tokens remaining\n\n`
on that request's connection, including `0` for the final (or only) block.
The second newline terminates the SSE frame. The count is the request's model
prompt length minus the absolute end of that completed block, including the
cached prefix. It is not the batch token count or a prediction based on chunk
size. Overlap can already be scheduling the next block, so patch 65 reads the
completed batch's CPU lengths, not the request's mutable extension range.
Decode rows in mixed batches do not generate prefill comments.

Progress uses a separate typed message on the existing output IPC path, with
the full request ID and HTTP worker route. The tokenizer manager wakes the
request's existing waiter without treating progress as a token or coalescing
comments with token deltas. This preserves text, usage, and first-token
metrics. The streaming adapters for `/v1/chat/completions`, `/v1/completions`,
`/v1/responses`, Anthropic `/v1/messages`, and native `/generate` write the
comments directly. Non-streaming and non-SSE engine consumers don't opt in.

The image defaults to off. The Qwen deployment launcher enables it by
default; set `SGLANG_PREFILL_HEARTBEAT=0` in the unit environment to disable
both the opening and progress comments. There is no wall-clock timer: no
repeated bytes are promised during validation, a queue wait, a stalled
forward, or decode. An intermediary that buffers SSE or a client that resets
its deadline only on a `data:` event may not benefit.

Run `python3 tests/check_prefill_heartbeat.py -v` in the patched serving
image for the CPU regression. On deployment, a local chat stream on port
8000 opened in 28 ms, sent remaining counts 6230, 4246, 2262, 278 and 0,
and delivered first content at 10.82 s (32 output tokens). Neither that
loopback check nor the CPU fixture tests Droid's timeout or proxy behavior.
