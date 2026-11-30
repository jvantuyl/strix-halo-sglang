# Adaptive MTP experiment against fixed NEXTN 3/1/4 (no-go)

**Outcome: honest no-go for qualification.** One serial private A/B on the real
Qwen target/draft completed at natural widths 1, 4, 12 and in a staggered
mixed prefill/decode run, with a real short storage-only HiCache round trip in
both arms. Adaptive MTP selected and verified at depth 2 and 3, but committed
greedy output IDs diverged from the fixed control on almost every request,
including runs where no depth change occurred. The experiment isolates the
cause to the opt-in mode's unconditional disable of QSA MTP index sharing.
Forcing that sharing back on at a fixed depth restores control IDs exactly.
A correct repair needs per-depth shared-index state and capture/lookup tied to
the active runtime state; that is a QSA feature, not the narrow opt-in repair
this stretch admitted. No repair or later stretch is included here.

This is a no-go for adaptive qualification, not a performance result. The
defaults, the fixed control, production files and the rollouts are unchanged.

## Identities and scope

- Fixed control source: `59a13ee15e5e686008bb6ea87e64a2a365c6f801`
  (validated core recorded by `4c5a392beb1e0f7e0223de4e3a947b6698edbc1f`).
- Immutable trial image used for both arms:
  `sha256:b4a18a5a1f1b97a7b06e3617b81f517b75224b8b5eb99a95024c2df2e3a2a84b`
  (tag `strix-halo-sglang:hicache-trial-096666194bb9-census`), upstream pin
  `70b5b03e78612c94f86ac98eb4d2d8d19ceda738`. No rebuild: the same image
  boots both arms and the adaptive knobs are startup flags.
- Every arm booted once, serially, in a fresh `--rm` container:
  `--network none`, loopback `127.0.0.1:18038`, no published port, read-only
  model/PLE/presharded/QSA assets, unique scratch store and cache, full
  524,288-token device pool, cap 12, BF16 Mamba 60, `fsched`, chunk 2048,
  mixed chunking, `prefill-decode-interval 0`, file HiCache
  (`buffer_only`, `write_through`, 0.5 GiB backend cap). Startup readback in
  both arms: EAGLE `3/1/4`, `fsched`, `buffer_only`, file backend, ratio
  0.003; adaptive arm additionally
  `--speculative-adaptive --speculative-adaptive-config /work/adaptive.json`.
- Menus: natural `{"1":{"candidate_steps":[2,3]},"4":{…[2,3]},"12":{…[2,3]}}`
  and fixed-depth `{"1":{"candidate_steps":[3]},…}`. The default depth-0/7
  menu was not used.
- Host floors held at every sample: minimum `MemAvailable` 17.33 GiB against
  the 10 GiB reserve; peak VRAM 92.12 GiB of 96 GiB (3.88 GiB free) against
  the 2 GiB reserve; `/var` stayed above 5.5 GB free with the 4 GiB floor.
  Largest store was 279 files / 536,244,336 B; staging pinned 81,649,680 B,
  high-water 64,983,056 B, 2 write/2 read windows, 0 refusals. After each
  arm the container and host sampler were removed, VRAM returned to
  303,779,840 B, and only that arm's regenerable store payload was deleted
  after its manifest was recorded.

## Matched workloads

All requests are greedy (`temperature=0`, seed 1234, `ignore_eos`, unique
cache salt), sent to the private `/generate` stream.

- `warmup`: one 256-ID prompt, 16 new tokens.
- `w1`: six serial 512-ID prompts, 96 new tokens.
- `w4`: four concurrent 512-ID prompts, 96 new tokens.
- `w12`: twelve concurrent 512-ID prompts, 96 new tokens.
- `mixed`: four concurrent 512-ID/96-token requests plus one 8,192-ID/
  24-token request staggered by 0.8 s (five concurrent rows).
- Parity: the retained 1,985-ID `random.Random(1771)` fixture, 24 greedy
  tokens, cold, then flush, private device eviction, and a storage-only hit.

## Control and parity

The fixed control is reproducible: an independent second boot returned
byte-identical IDs and identical verify/accept counts for warmup and all six
`w1` prompts, and the same 1,985-token parity hash.

All parity arms (control, natural adaptive, fixed-depth adaptive) returned
the same cold and storage-hit IDs,
`d278073d061aee2c8b340da75d11962b12f1894b436c04ee1bf6bd74aab0cdde`, with
storage hit `device:0, host:0, storage:1984`, 10 verifies, 13 accepted
drafts, 63 store files / 87,080,976 B (31 KV + 1 Mamba + 31 indexer), a
successful drain and flush (0.61–0.87 s), 2 write/2 read staging windows and
no refusals. The short storage-only restore is therefore intact in both
arms; it does not exercise adaptive depth because the fixture's 24-token
generation stays at the startup shape.

## Adaptive selection and real work

The natural arm switched depth during `w1` and `w12`. The retained server
log shows 9 parameter updates and 9 runtime state switches during warmup and
`w1`, for example:

```
Adaptive spec params updated: steps 3 -> 2 (ema_accept_len=1.09)
Switch adaptive runtime state: steps 3 -> 2, draft_tokens 4 -> 3
Adaptive spec params updated: steps 2 -> 3 (ema_accept_len=1.59)
Switch adaptive runtime state: steps 2 -> 3, draft_tokens 3 -> 4
```

The `/metrics` samples independently show `sglang:spec_num_steps` =
{0, 2, 3} with `sglang:spec_num_draft_tokens` = {0, 3, 4} during `w1`, and
{2, 3} during `w12`. Requests completed at both shapes, and verify calls
continued (239 verifies / 338 accepted drafts in natural `w1`; 438 / 695 in
natural `w12`). So the depth-2 path did real draft and verify work; it is
not a claimed fallback.

The mixed run reached `max_prefill=1` with `running_max=5` and completed all
five requests. The control's log retains 11 literal "Mixed batch" lines. The
first natural adaptive boot's server log was overwritten by the later
fixed-depth boot before it was archived, so the adaptive "Mixed batch" line
itself is not retained; only its probe JSON with the simultaneous
prefill/generation sample survives. That is a documentation gap, not an
unrun workload.

## Committed output divergence

Control IDs are byte-identical across its two boots. Adaptive IDs are not
equal to control, and natural adaptive is not reproducible across its own
two boots. First differing index per request:

| Scenario | Control vs natural adaptive | Control vs fixed-depth `[3]` |
|---|---|---|
| warmup (16 tok) | diff @ 6 | identical |
| w1 r0–r5 | 32, 56, 40, 79, 17, 81 | identical, identical, identical, identical, 48, 81 |
| w4 r0–r3 | 5, 20, 2, 29 | not run |
| w12 r0–r11 | 5, 5, 41, match, 0, 38, 3, 32, 0, 0, 12, 10 | not run |
| mixed short/long | 32, 5, 30, 29, 9 | not run |

The fixed-depth `[3]` menu never switched (0 "Switch adaptive runtime
state" lines), yet still changed two of six `w1` outputs and their counts
(control r4: 44 verifies / 51 accepted; fixed-depth: 52 / 43). A second
identical fixed-depth run reproduced exactly the same IDs and counts, so
this is deterministic, not timing noise. Natural adaptive `w1` itself
differed between its two boots for r0–r3, consistent with switch timing
changing the draft chain.

Note that control itself gives different greedy IDs at different widths
(1, 4, 12); comparisons here are only same-width, same-schedule, and each
control value is a same-boot repeatable baseline.

## Root-cause isolation

`EagleDraftWorker._configure_qsa_mtp_index_share` returns early when
`speculative_adaptive` is true, logging "index_share_for_mtp_iteration is
disabled under adaptive speculative decoding". With sharing enabled, draft
decode steps reuse the QSA top-k selection captured by draft-extend; with it
disabled they recompute their own selection. That is the only draft/target
behavior change at a fixed menu.

A scratch-only diagnostic wrapped that one init call and temporarily set the
adaptive leaf false for the duration of the call (no repository or image
change; `ADAPTMTP_FORCE_INDEX_SHARE=1` in the private launcher). With the
fixed-depth `[3]` menu and everything else identical, all six `w1` outputs
and counts, and the warmup output, became byte-identical to the control
(248 verifies / 326 accepted / 744 proposed, exactly control's numbers).
Without the wrapper the same boot diverges as above. The disable is
therefore the sole differentiator at fixed depth.

Why this reaches committed tokens: on this stack the committed greedy token
is not invariant to the draft chain. The accepted/rejected pattern changes
the verify batch shape, and the QSA block-sparse numerics are batch-shape
sensitive; patch 22 documents the same mechanism ("changes how the following
verify steps are batched and, through the batch shape, the rounding of every
later logit"). The index-sharing disable changes the drafts directly, and
switching changes them further.

Why no narrow repair was committed: sharing is valid only when the capture
and the lookup use the same draft-token count. In the decode loop,
`activate_step_by_batch` runs at the start of an iteration, then `draft()`
looks up the selection captured by the *previous* iteration's
`_draft_extend_for_decode`. After a switch, that capture has the old
`tail_width = steps + 1` and cannot serve the new depth; the upstream
comment says exactly this. A correct fix needs one shared-index state per
candidate depth, capture and lookup bound to the active `SpecRuntimeState`,
and graph capture that respects the state. That is a new QSA capability, not
a narrow repair of the opt-in path, so it was not implemented and no later
stretch was admitted. Keeping sharing only for a single-depth menu would
qualify nothing (no adaptive selection) and would not repair a real menu.

## Performance and resources (not a benefit claim)

Medians across each scenario's requests; decode TPS is the mean per-stream
rate (wall TPS is aggregate tokens / wall):

| Scenario | Arm | TTFT p50 / max (s) | ITL p50 / p95 (s) | Decode TPS | Wall TPS | Verify / accepted | Accept len |
|---|---|---:|---:|---:|---:|---:|---:|
| w1 | control | 0.845 / 1.062 | 0.060 / 0.126 | 18.39 | 15.72 | 248 / 326 | 1.3145 |
| w1 | natural adaptive | 0.905 / 0.912 | 0.044 / 0.133 | 19.10 | 16.18 | 239 / 338 | 1.4142 |
| w1 | fixed-depth adaptive | 0.908 / 0.912 | 0.064 / 0.134 | 17.44 | 14.87 | 256 / 319 | 1.2461 |
| w4 | control | 3.561 / 3.562 | 0.083 / 0.244 | 9.54 | 27.23 | 158 / 223 | 1.4114 |
| w4 | natural adaptive | 3.300 / 3.300 | 0.097 / 0.247 | 10.59 | 29.62 | 158 / 226 | 1.4304 |
| w12 | control | 7.054 / 11.745 | 0.212 / 0.631 | 4.86 | 39.82 | 446 / 680 | 1.5247 |
| w12 | natural adaptive | 7.446 / 12.399 | 0.186 / 0.480 | 5.16 | 41.72 | 438 / 695 | 1.5868 |
| mixed | control | 3.805 / 19.590 | 0.173 / 1.091 | 4.54 | 15.96 | 141 / 246 | 1.7447 |
| mixed | natural adaptive | 3.662 / 18.973 | 0.135 / 0.816 | 5.16 | 17.35 | 150 / 232 | 1.5467 |

Natural adaptive's walls are 2–8% shorter, but the control's own two boots
spread by ~4% on `w1` (36.6 vs 38.0 s), and the outputs and verify/accept
counts differ, so this is not a repeatable benefit and cannot be promoted.
No timing claim is made.

`spec_num_proposed_drafts` is approximate under adaptation: the route
computes `verify_ct × (current draft_tokens − 1)`, using the depth after the
last switch. Control `w1` proposals are exact (744 = 248 × 3); natural
`w1`'s 717 assumes the final depth for every verify. Accepted drafts
(`spec_num_correct_drafts`) come from the verify kernel and are unaffected
by that accounting.

## Unrun checks and limits

- No QSA per-depth shared-index repair, kernel/attention change, or image
  rebuild. No admission or implementation of any later stretch.
- Only one natural boot was repeated at `w1`; `w4`/`w12`/mixed each have one
  natural run. The fixed-depth arm was repeated once. A full repeated timing
  matrix was not run.
- The adaptive mixed "Mixed batch" log line was not archived (see above);
  its probe sample and completion are retained.
- The probe's proposal counter inherits the serving approximation above.
- No production service, env file, store, default launcher or rollout
  overlay was touched; no push.

## Evidence and reproduction

Scratch root: `/var/tmp/adaptmtp-a7m4k2`. Raw evidence is in `runtime/`:

- `parity-{control,adaptive,adaptive-fixed3,control2}.json/.stdout`
- `probe-control-{warmup,w1,w4,w12,mixed}.json/.log`
- `probe-adaptive-{warmup,w1,w4,w12,mixed}.json/.log` (first natural boot)
- `probe-adaptive-natural2-{warmup,w1}.json/.log`
- `probe-adaptive-fixed3-{warmup,w1,w1b}.json/.log`
- `probe-adaptive-force-share-{warmup,w1}.json/.log`
- `server-{control,control2,adaptive-fixed3,adaptive-natural2,adaptive-force-share}.log`
- `memory-*.log`, `summary-metrics.json`, `*-sha256.txt`, `store-*.manifest`

The harness is at the scratch root: `launch.sh`, `await_ready.sh`,
`sampler.sh` and `sitecustomize.py`, plus `runtime/probe.py`,
`runtime/adaptive-natural.json` and `runtime/adaptive-fixed3.json`. The
copied compile seed under `runtime/sglang-cache` was released after the
runs; it is regenerable.

The launcher is the same argv as the validated HiCache trial plus, for the
adaptive arm, `--speculative-adaptive --speculative-adaptive-config
/work/adaptive.json`; `ADAPTMTP_FORCE_INDEX_SHARE=1` enables only the
scratch wrapper described above. The probe is the private in-container
`/generate`/`/v1/loads`/`/metrics` harness at `runtime/probe.py`; its
scenarios are named as in the workload table. Stores are deleted after each
arm's manifest is written; retained manifests and hashes are as listed.
