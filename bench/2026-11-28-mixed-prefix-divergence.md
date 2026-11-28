# Why the release 65 mixed-prefix repeat changed its greedy output

**Outcome:** The private `interior` candidate passed the original reproducer on both arms. [Three paired timing passes and the output-parity audit](2026-11-28-mtp-interior-results.md) show where MTP helped, and where concurrent outputs still varied. Production was restored without this candidate.

**The target changed its mind on token two.** On the exact 8193-token fixture, the first generated ID remained `220`. The target's first verification forward ranked `248046` above `248068` in the mixed workload, but ranked them in the opposite order on the isolated hit. Reusing **the same checkpoint** with four generators active flipped the target back and reproduced all eight original IDs. No serving fix was deployed. The exact-output gate remains intact.

## Evidence at the point of divergence

Release 65, native cache, greedy sampling, seed 1771 input IDs as in `tools/mtp_profile.py`. The instrumented rows below are the first **committed root** in target verification, not unaccepted draft nodes or probabilities returned later by an API. Scores are raw target logits.

| MTP-on request | Cached input tokens | Requests in first target verify | Score for 248046 | Score for 248068 | Emitted ID |
|---|---:|---:|---:|---:|---:|
| Cold, prefilled alongside four generators | 0 | 5 | 12.5625 | 11.9375 | 248046 |
| Same prompt, isolated repeat | 8192 | 1 | 12.1250 | 12.1875 | 248068 |
| Same checkpoint, repeat with four active generators | 8192 | 5 | 12.1250 | 12.0625 | 248046 |

Both hits processed the **one remaining prompt token in a single-request prefill**. They had the same first-token top four IDs and scores. The difference appeared during subsequent verification. The changed consumer batch includes width and row placement; the experiment does not separate those two. An untraced replay and two independent traced populations reproduced the original pair of output hashes. Non-streaming native JSON agreed with streamed IDs, ruling out SSE assembly for this mismatch.

## Checkpoint ownership versus computation

- For the mixed producer, the checkpoint at position 8192 matched the restored working state **byte-for-byte**: 36 GDN temporal tensors, 36 GDN convolution tensors, the PLE short-convolution tensor and the two-token PLE n-gram history. The n-gram IDs also matched input positions 8191 and 8192. These checks cover the recurrent state; they are not a checksum of all attention K/V pages.
- A separate 8192-token producer ended exactly on the boundary. Its **final** recurrent state matched the 8193-token producer's **interior** checkpoint in every component. Both gave the same eight-token continuation on an 8192-token hit. This argues against an off-by-one in the intermediate-state gather for this case. The two producers have different inputs and their own next tokens must not be compared.
- Matching producer shapes gave matching recurrent checkpoint bytes with MTP on and off. With MTP off, the original mixed case passed, but **serial cold versus serial hit still differed on token two**, both at decode width one. Neither mixed scheduling nor a speculative draft is necessary for every instance of divergence.

## A precision change that did not generalize

In `QwenSparseAttnBackend.forward_extend`, the `not any(prefix_lens)` fast path reads current K/V directly. If any other row has a prefix, even a cold row reads its first chunk back from the FP8 pool. A private intervention substituted the unrounded current K/V for just that cold row of the first mixed chunk. The chunk attention kernel and saved FP8 K/V remained in use. The hook fired in all 12 target QSA layers and, with MTP on, also in the draft's QSA layer.

That change moved the result: it **removed the mismatch with MTP on but introduced one with MTP off**. In the off arm, the changed producer emitted `248068` on token two; the repeat emitted `248046`. The state copy remained exact. This identifies first-chunk attention precision as a contributor, not a universal fix. A hot checkpoint does not imply the target ran numerically identical operations to the original forward.

The tests establish dependence on both the production of the prefix and the shape of its consumer. They do **not** identify one faulty verify kernel, prove all K/V pages correct, or imply that small logit gaps always explain a mismatch. In particular, serial cold versus hit and the MTP-off precision intervention produced larger ranking shifts than the original isolated MTP-on margin. A kernel-level investigation should replay identical target inputs and state while varying one implementation at a time, checking the first differing layer (including attention selection and expert routing), not infer a kernel bug from the final logits.

## Reproduce or audit

The private investigation used the immutable release 65 image. Only the private workers had diagnostic file mounts. The untraced control used normal precision and no per-request trace. There were 25 recorded cases per arm, plus generator traffic. **No headline performance comparison** was run. Minimum observed free VRAM was 4381 MiB on and 10055 MiB off.

On cerebro, the preserved scripts, logs and raw measurements are under `~/scratch/window65.GK7ugA/probe65/`. `run1/probe-{on,off}-0/cases.jsonl` contains actual token IDs, cache counts and observed prefill shapes. Each arm's `ipc/trace.jsonl` contains request-scoped SHA-256 hashes, target scores and accepted-node indices. To analyze existing data **without a GPU or restart**:

```sh
cd ~/scratch/window65.GK7ugA/probe65
python3 analyze.py run1
```

The completed controller is bound to an old invocation; do not rerun it against production. The public service returned on release 65 with MTP on, all 18 saved settings, native reuse `0/0/1984`, and no restart loop. Neighboring services kept their invocations.

## Operation-level follow-up: the first unequal result

The private release-65 target reproduced both controls with GPU graph replay. On the cache-hit pair, root ID `220`, position, RoPE coordinates, root tree mask, embedding, and all **10,240 normalized inputs** to the first attention hyperconnection (HC) mix agreed. The first unequal captured result was the output of that mix at layer 0: **119/2,560** BF16 components differed, maximum absolute difference **0.015625**. A second solo and a second wide control separately reproduced **every saved tensor**, including all 248,320 target logits.

One request means 4 packed verification positions; five requests mean 20. The HIP split kernel at 4 positions keeps the down projection in FP32 until after SiLU, and the up projection in FP32 until after sigmoid and the branch mean. The compiled 20-position path stores each projection to BF16 **before** the nonlinearity. Holding the real normalized input and weights fixed, varying just those stores with FP64 arithmetic changes 118/2,560 outputs. This is not a bit-exact GPU emulator: the narrow prediction misses 3 components; the wide prediction misses 12. At component **728** it predicts values `3.8665150` and `3.8685460` on opposite sides of the BF16 midpoint `3.8671875`. The actual GPU outputs are the predicted adjacent numbers, **3.859375** and **3.875**.

These substitutions applied only to the marked wide request's four positions on its **first** target verification. The margin is `logit[248046] - logit[248068]`; no tie-breaking heuristic was introduced.

| First target verification | 248046 | 248068 | Margin |
|---|---:|---:|---:|
| Solo, original | 12.1250 | 12.1875 | −0.0625 |
| Wide, original | 12.1250 | 12.0625 | +0.0625 |
| Wide, narrow first HC mix only | 12.2500 | 11.0000 | +1.2500 |
| Wide, narrow all HC mixes | 12.2500 | 11.0625 | +1.1875 |
| Wide, narrow QSA-Q8 projections only | 12.3125 | 11.6875 | +0.6250 |
| Wide, narrow both | 12.4375 | 11.4375 | +1.0000 |

The first-HC substitution made the entire first mix, the GDN QKVZ and BA projections and the 6,144-value recurrent output match solo exactly. **13/2,560 attention-output values still differed** after gated normalization and the output projection. The tap brackets those operations; it does not separate them. An FP64 reconstruction of that tail rounds to the solo value on five of the 13 and the wide value on eight. There is no basis for calling either batch width universally more accurate.

In the original controls, QSA at layer 3 lost the four selected positions `336..339` and gained `7456..7459`; a large change in ranking order was not a change of 1,312 selected *members*. The routed expert set first changed at layer 29 (expert 273 replaced by 463). These are downstream effects, not proof either selection kernel is faulty. All four wide interventions still emitted the original wide eight-token sequence: fixing the first rounding difference alone **does not** fix the request.

Artifacts: `~/scratch/window65.GK7ugA/round65/operation-run2/` holds the per-case IDs, shapes, captures, and `activation-comparisons.jsonl`. `reference.py`, `witness.py`, `analyze.py` and `postmortem.py` read these offline. Nine cases completed, minimum observed free VRAM 4,458 MiB. This was not a headline performance run.

## Fixed physical width: a diagnostic, not a fix

Private `--cuda-graph-bs-decode 12`, with the ordinary scheduler, prompt lengths, and cap unchanged, removed the **observed eight-ID mismatch** on both arms. The cold mixed producer, isolated hit, wide hit, and separate serial cold/hit all emitted the original `9c170f…` sequence. This does not mean the logits were equal:

| Request, first target root | MTP on: 248046 / 248068 | MTP off: 248046 / 248068 |
|---|---:|---:|
| Mixed producer | 12.0000 / 11.5000 | 12.2500 / 12.2500 |
| Isolated hit | 12.6250 / 12.1875 | 12.0000 / 11.1875 |
| Wide hit | 12.6250 / 12.1875 | 12.0000 / 11.1875 |

Every repeat had the expected cache count. The fixed-width MTP-on 1,985-token cold/cold/hit also agreed with itself, but **failed the pinned stock 24-token output hash**. The MTP-off arm passed its within-arm checks; its 1,985-token IDs differed from the on arm. The candidate was rejected, no public setting changed, and the benchmark gate was not relaxed. Logs and traces: `~/scratch/window65.GK7ugA/round65/candidate-fixedgraph-1/`.

## Same arithmetic for the consumer does not fix the producer

A private control ran the stateless parts of target verification in groups of four positions (one request), and plain decode in groups of one. It left recurrent state, attention history and prefill unchanged. On **both arms**, the isolated and five-request hits against the **same** 8,192-token checkpoint now agreed on the first committed root's top four IDs and scores and on all eight emitted IDs. MTP on also retained the stock 1,985-token, 24-output hash.

| Cold producer versus its isolated prefix hit | MTP on: first different emitted token | MTP off |
|---|---:|---:|
| 8,193 tokens, with four active generators | 2 | None of 8 |
| 8,193 tokens, serial | 6 | 2 |
| 4,096 cached tokens, rest populated with generators | None of 8 | None of 8 |

The cold mixed producer finished prefill with 769 prompt positions and four generation rows; its hit processed one prompt position alone. Even in the serial pair the last cold chunk had 257 positions versus one on the hit. In both cases the last prefill's top-four scores already differed. This control isolates a consumer improvement but fails the cold-versus-hit gate. It was not deployed or used for headline timing. Evidence: `~/scratch/window65.GK7ugA/round65/candidate-rows-1/`; `case_diff.py` compares its request traces.

## Matching the wide HC rounding points

A separate private trial changed only the small BF16 HIP HC split path: round the down-projection sum before SiLU and the up-projection sum before sigmoid, with both casts in registers. On the captured layer-0 input, the number of components unequal to wide dropped from 119 to 12 out of 2,560, at each of 1, 4 and 16 rows. Component 728 changed from 3.859375 to 3.875 as predicted. This measures compatibility with the wide implementation, **not** accuracy against the final-rounded high-precision reference.

With the stock graph and scheduler settings, mixed cold, isolated hit and five-request hit emitted the same eight IDs **in both arms**. But the serial cold and hit diverged on token two on **both** arms, and MTP-on failed the pinned 1,985-token output hash. Even the successful mixed-hit comparisons still had different first-root top-four scores across widths. The change was rejected. The public release 65 service passed its 18-setting, MTP-on, native-prefix and streaming checks after restoration. Evidence: `~/scratch/window65.GK7ugA/round65/candidate-casts-1/{kernel.jsonl,casts-on-0/,casts-off-0/}`.

## First candidate to pass all targeted controls

With the same per-request consumer arithmetic as the `rows` control, split the cold prefill at its last native checkpoint and run the remaining suffix without generation rows. This adds no HC rounding points. In the 8,193-token cold mixed case, **both arms** ran four `[1856 prefill, 4 decode]` forwards, then `[768, 4]` and `[1, 0]` instead of `[769, 4]`. The hit processed `[1, 0]` using 8,192 cached tokens. The first verification/decode still had five requests for the loaded case and one for the isolated case: this did not turn off batching or the prefix cache.

Both arms passed all targeted gates, including the serial and partially seeded pairs. MTP-on preserved the stock 1,985-token hash. The last prefill and first committed root's **top four IDs and scores** agreed in all five compared pairs in each arm; this does not establish equality of the entire logits tensor. The cold mixed producer on MTP-on now emitted the original isolated-hit sequence, not the original cold sequence. The MTP-off cold producer retained its original sequence. Minimum observed free VRAM in the targeted matrix: 4,336 MiB on, 9,813 MiB off.

This is private correctness evidence on 11 cases per arm, not a release or a performance result. The fixture tested one terminal prefill row; the scheduler change prevents mixing it with generation, not necessarily with another prefill request. The row-wise control uses graph buckets `[1,4,8,12]` and can execute more GPU kernels than stock. Results timed on it must not be labeled unmodified release-65 timings.

Artifacts: `~/scratch/window65.GK7ugA/round65/candidate-rows-suffix-1/`. Run `case_diff.py` on the two `rows-suffix-{on,off}-0` directories to audit the five pairs. The standalone gated-norm/projection replay missed the saved narrow and wide outputs by 15 and 7 components respectively, so it did **not** establish which of those operations caused the 13-component difference.

**Rejected by the unchanged fixture.** After the 1,985-token stock check passed on a fresh MTP-on boot, `prefill-128-hit` got the required 64 cached tokens but not the cold request's one-token output (SHA prefix `65487306a615` vs `991a26ff4eda`). The cold 128 and aligned no-hit repeat matched stock. Stock ran the 65-token seed in one forward; this candidate ran `[64, 1]` in two forwards. The seed's own emitted token stayed the same, but the consumer's did not. This implicates how the shared prefix was produced, not an incorrect hit count; it does not identify which stored state component changed. The run stopped there, without a fixture-off or headline pass. Production restoration passed.

**Keep the native first forward.** The next candidate limits the extra boundary split to requests already continuing from a nonempty prefix. A fresh prompt that fits stays in one forward; a long cold prompt that cannot fit still chunks normally, and its continuation can split before the final suffix. This changed only prefill admission relative to the previous candidate. The unchanged `native-prefix-v2` fixture completed all 22 cases in each arm with identical requested work and cache counts. Both 65-token seeds ran in one forward; both 128-token hits reused 64 tokens and recovered the cold hash `991a26ff4eda…`. Minimum recorded free VRAM was 4,539 MiB on and 9,799 MiB off. Results: `~/scratch/window65.GK7ugA/round65/candidate-rows-suffix-keepfirst-1/fixture-{on,off}-0/`. These fixture results alone do not establish the original unseeded 8,193-token case, extended quality or headline speed.

**The refined candidate also passed the original reproducer.** Its first targeted boot sent no requests because the host ZeroMQ socket path was too long. The controller restored production. A new run with a shorter private directory and the same pinned candidate sources completed all 11 targeted cases per arm. The 8,193-token mixed cold, 8,192-token-hit isolated, and five-request-hit outputs matched within each arm. All five comparison pairs in each arm also matched at the last prefill and first committed root on top-four IDs and scores. The loaded producers still ran five actual mixed chunks followed by one prompt position alone. Minimum recorded free VRAM was 4,462 MiB on and 10,067 MiB off. The two MTP arms still emitted different continuations from one another; these checks require repeatability within each arm, not cross-arm equivalence. Evidence: `~/scratch/window65.GK7ugA/round65/kf-1/targeted-{on,off}-0/`.

**Qualification without the request trace hooks:** Both arms passed the targeted output gates and completed the five original qualification cases with matched client work. Both scored 40/51 with no task-level gains or losses against the Q8 reference, including 7/7 retrievals. Both matched all 195 reference top-1 tokens and mean NLL was unchanged at 1.3981127366. This is not exact text parity on every task: in the original eight code cases, all still scored incorrect and text differed from the reference on two with MTP on and four with MTP off. The quality runs had at least 4,374 MiB and 9,622 MiB free VRAM, respectively. See `kf-1/qualify-{on,off}-0/` beside the targeted results. These are qualification results, not timings.

**Full diagnostic rejected the keep-first candidate.** In MTP-on `prefill-8192`, the cold prompt processed a 256-token final chunk (one-token output SHA prefix `a9af6e61e6a1`). The 8,129-token donor ended with chunks of 192 and 1. Its consumer correctly reused 8,128 tokens and processed the remaining 64, but emitted a different token (`06dac1fafbc1`). The stock diagnostic had matched on that pair. This is an aligned-length case distinct from the now-passing 8,193-token mixed case. The run stopped before the 32k/96k cells, off-arm diagnostic or any paired headline timing. Exact counts, hashes and frames: `kf-1/diagnostic-on-0/cases.jsonl`.

**Split at the last strictly interior grid boundary.** For an already-chunked aligned prompt, reserve the final 64-token page rather than letting the last forward cross the checkpoint that a hit can reuse. The original short single-forward path stays unchanged. The private aligned cold/seed/hit checks gave identical one-token outputs within each pair on **both arms**:

| Prompt tokens | Cached on hit | Last cold chunk(s) | Hit chunk | Token ID |
|---:|---:|---|---:|---:|
| 128 | 64 | 128 | 64 | 220 |
| 8,192 | 8,128 | 192 + 64 | 64 | 1947 |
| 32,000 | 31,936 | 192 + 64 | 64 | 220 |
| 96,000 | 95,936 | 704 + 64 | 64 | 220 |

Minimum observed free VRAM was 4,287 MiB on and 9,898 MiB off. These are correctness probes, not throughput timings. A new 8 GiB LZ4 zram swap device was active for both arms of this candidate only; disk swap remained available. Do not pool timing data across that change. Raw IDs, frame-derived chunk sizes, cache counts and memory: `int-1/aligned-{on,off}-0/cases.jsonl`.

The same candidate passed the original 8,193-token targeted reproducer, then the untraced output gates and extended quality gauntlet in both arms. Both scored 40/51 and agreed with the reference on all 195 scored top-1 tokens (mean NLL 1.3981127366). The unchanged fixture completed 22 rows per arm. The full diagnostic completed 64 rows per arm, including **all 38 measured scenarios**. Prompt hashes, token budgets and actual cached counts matched across arms, including seeds and controls. Minimum diagnostic free VRAM was 4,048 MiB on and 9,532 MiB off. Diagnostics collected forward metrics; only completed, matched headline passes without those metrics can establish speedup. See `int-1/{qualify,fixture,diagnostic}-{on,off}-0/`.
