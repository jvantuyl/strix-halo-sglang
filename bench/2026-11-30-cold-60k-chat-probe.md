# Cold 60k chat stream: one synthetic observation (2026-11-30)

**Outcome: one genuinely cold long-prefill chat stream was observed and it
qualified on final usage.** A single private, network-disabled
`/v1/chat/completions` POST on the validated fixed NEXTN control carried
62,011 prompt tokens with no cached tokens in the final usage, streamed 34
heartbeat comments while the prefill progressed, produced its first content at
84.4 s, and ended `[DONE]` with final usage. The scheduler, transport and
storage state drained to zero, and the owned container was removed. This is
one synthetic observation: it does not establish a latency bound, a heartbeat
quota, or the cause of any historical incident.

## Identities and isolation

- Source `59a13ee15e5e686008bb6ea87e64a2a365c6f801`; immutable trial image
  `sha256:b4a18a5a1f1b97a7b06e3617b81f517b75224b8b5eb99a95024c2df2e3a2a84b`
  (tag `strix-halo-sglang:hicache-trial-096666194bb9-census`). No rebuild and
  no repository code change: this is an operational probe of the validated
  core.
- One container, `coldchat-8f1d1a`: `--network none`, root filesystem
  read-only, exact target/draft/PLE/presharded/QSA assets mounted read-only,
  loopback `127.0.0.1:18038` only, no published port, no production service.
  The server was driven from a client inside the same netns, and the
  container was removed after the run.
- Effective settings read back from `/server_info`: `fsched`, context
  262,144, `max_total_tokens` 524,288, running cap 12, chunked prefill 2,048,
  mixed chunking on, prefill/decode interval 0, NEXTN `3/1/4`
  (`speculative_algorithm` reported as EAGLE by the API), BF16 Mamba pool 60,
  page 64, FP8 KV, Triton attention, `buffer_only`/`write_through` file
  HiCache with ratio 0.003 and `hicache_size` 0, metrics and cache report on,
  one tokenizer worker. `SGLANG_PREFILL_HEARTBEAT=1` was present in the
  container environment.
- The private file store started empty and was capped at **192 MiB** rather
  than the 256 MiB used by the adaptive/mixed controls. This is a scratch-only
  allocation reduction for the low-disk host, not a serving setting; it was
  chosen so the store's hard cap plus the 4 GiB filesystem reserve could both
  be met. Its measured peak was 167,571,472 B.

## Request

One direct unbuffered POST to `/v1/chat/completions` with `stream: true`,
`stream_options.include_usage: true`, `n: 1`, `temperature: 0`,
`max_tokens: 4`, a top-level fresh `cache_salt` (16 random bytes, hex), and a
fresh leading 32-hex-character nonce in a synthetic single-user message.
The chat template was rendered with `enable_thinking=false` and
`add_generation_prompt=true`; the request body was 247,268 B. The exact
tokenizer/template rendered 62,011 tokens for that nonce (a separate no-POST
preflight instance of the same code rendered 62,014 because a different nonce
changed a few digits' tokenization). No salt, nonce, prompt or completion text
was written to the retained evidence.

## Observed stream (monotonic from POST)

| Event | ms |
|---|---|
| response headers (`200`, `text/event-stream; charset=utf-8`, chunked) | 120.9 |
| heartbeat comment `state=open` | 120.9 |
| first `state=prefilling` comment, `tokens_remaining=60027` | 5,049.1 |
| last `state=prefilling` comment, `tokens_remaining=0` | 84,386.1 |
| first data frame | 84,387.4 |
| first non-empty content delta | 84,387.7 |
| final usage frame | 84,523.6 |
| `data: [DONE]` | 84,523.6 |

- 34 heartbeat comments: one `open` and 33 `prefilling` comments carrying
  numeric `tokens_remaining` from 60,027 down to 0. There were no `queued`,
  `waiting` or idle-state comments, and no gap of 15 s or more; the largest
  quiet gap was 4,928 ms between the `open` comment and the first
  `prefilling` comment. The client read the raw HTTP/1.1 body, so its
  recorded "other" lines are the chunked-transfer size lines (34 comments +
  5 data frames = 39 chunks), not application frames.
- The server log shows the probe prefill as 31 chunks of 1,984 tokens plus
  448 and 59 tokens (62,011 total), every one with `#cached-token: 0`.
  The only earlier prefill is the normal 122-token startup warmup. No
  scheduler exception or traceback appears.

## Usage and cold derivation

- Final usage: `prompt_tokens=62011`, `completion_tokens=2` (EOS before the
  4-token cap), `total_tokens=62013`, `reasoning_tokens=0`.
- `prompt_tokens_details` was absent. In this image
  `UsageProcessor._details_if_cached` omits `prompt_tokens_details` when the
  cached total is zero, so the effective cached count is 0 and the uncached
  prompt count is 62,011. That is 2,011 tokens above the 60,000 threshold.
  The HTTP 200, the offline estimate and the prompt length are not used as
  cold proof.

## Drain, resources and teardown

- Drain: at +88.5 s the scheduler census was already zero live and only the
  terminal HTTP write remained (`http_drain_reqs=1`); by +93.5 s live,
  queued, prefill, generation, blocked, finishing and outward counts were all
  zero and the store was stable at 160,583,712 B / 96 files; the first
  post-request `Scheduler idle` line appeared then and a second by +98.7 s.
- Host reserve: minimum `MemAvailable` 16.897 GiB against 10 GiB.
  VRAM: peak used 91.859 GiB, minimum free 4.141 GiB against 2 GiB.
- Disk (`/var`): preflight 4,872,212,480 B free; measured minimum
  4,689,256,448 B. That is about 376 MiB above the unchanged 4 GiB reserve and
  179.5 MB above the 4.20 GiB stop guard, which never tripped. The pre-boot
  working-budget check required 4,630,511,616 B (4.3125 GiB: 4 GiB reserve
  + 192 MiB store cap + 128 MiB allowance). The run's minimum remained
  58,744,832 B above that working budget.
- Teardown: graceful `docker stop`, exit 0, container removed, `kfd_pids`
  empty, VRAM read back at 303,775,744 B used. The task-owned store and
  compile-cache copy were deleted after their counts were recorded.

## Pre-POST client failure (not a probe attempt)

The first driver run failed before sending any POST: the in-container
tokenizer's Rust rayon pool could not create a thread under the container's
512-PID cgroup limit (`ThreadPoolBuildError ... WouldBlock`). The server had
only served its 122-token warmup, so no chat request reached it. The fix was
to raise the container PID limit to 4096, run the client with single-thread
BLAS/rayon/tokenizer settings, and add a no-POST tokenizer preflight in the
exact probe process before the POST. The successful run issued exactly one
chat request. The failed run's sanitized evidence is retained under
`attempt0-client-threadpool/`.

## Not established

- One synthetic prompt on one boot. No latency distribution, no TTFT or
  heartbeat-count threshold, and no comparison with a warm cached prefix.
- No storage restore or HiCache hit was exercised by the request; this probe
  only shows a cold prefill under a fresh store.
- Nothing here establishes the cause of the historical Droid/stream hang, and
  no production service, release setting or external listener was touched.
