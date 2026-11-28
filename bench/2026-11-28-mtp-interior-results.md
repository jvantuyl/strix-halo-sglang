# MTP on/off on the qualified private release-65 candidate

**The historical workload took 476 seconds with MTP versus 603 without.** Across three paired passes, MTP increased fixed-work throughput by 26.46% and cut elapsed time by 20.92%. It helped generation and mixed bursts, not one-output prefill. These are **not stock release-65 speeds**. The private `interior` candidate passed the unchanged cold/prefix-hit gates; it was not deployed. Production returned to release 65 with MTP on.

## What was compared

Both arms used the same image, native prefix cache, `fsched` policy (2:1, band 0.5), cap 12, KV pool, fixture `native-prefix-v2`, private PLE seed/warm-up and zram policy. The on arm loaded the real NEXTN draft (3 steps, top-1, 4 verification positions); the off arm did not. Both used per-request groups for stateless target operations, graph buckets `[1,4,8,12]`, and the same terminal prefill split at the last strictly interior 64-token boundary for continuations. A fresh prompt that fits is not split. The [divergence investigation](2026-11-28-mixed-prefix-divergence.md) explains what those changes fix and which simpler controls failed. They may cost speed relative to stock; this experiment did not measure that cost.

The fixture passed 22 rows in each arm. Untraced qualification passed the original 8,193-token cold/mixed/hit checks, the pinned 1,985-token MTP-on result and the quality gates: 40/51 tasks, 7/7 retrievals, and 195/195 reference top-1 tokens, with unchanged mean NLL (1.3981127366). The separate instrumented diagnostics completed 64 rows per arm, including all 38 measured scenarios. Minimum observed free VRAM: 4,048 MiB on, 9,532 MiB off.

## Uninstrumented client wall time

Six fresh blocks in order on/off, off/on, on/off; 64 rows per block, of which 38 were measured (114 measured rows per arm). Prompts, prompt lengths, actual cached counts and completion counts matched request by request in all six blocks. No incomplete requests or timing frames in headline rows. Minimum observed free VRAM: 4,050 MiB on, 9,452 MiB off, above the 2 GiB stop threshold. Seeds, controls, warm-ups and boots are not timed here.

| Fixed work per pass | Requests | MTP on: seconds, passes 1/2/3 | MTP off: seconds, passes 1/2/3 | Median throughput gain (range) | Median time saved |
|---|---:|---|---|---:|---:|
| Cold prefill, one output | 7 | 202.96 / 200.05 / 201.65 | 195.61 / 198.26 / 196.80 | −2.40% (−3.62 to −0.90%) | −2.46% |
| Seeded prefill, one output | 7 | 3.10 / 3.00 / 4.49 | 2.40 / 2.47 / 2.40 | −22.59% (−46.61 to −17.66%) | −29.19% |
| Generation, 12 configurations | 75 | 373.81 / 377.15 / 380.01 | 507.91 / 508.00 / 507.05 | +34.70% (+33.43 to +35.88%) | +25.76% |
| Forced mixed, cold and partial hit | 10 | 91.97 / 90.42 / 89.23 | 127.73 / 128.49 / 127.45 | +42.11% (+38.89 to +42.83%) | +29.63% |
| Long arrival queued at cap | 13 | 106.07 / 116.52 / 102.95 | 160.14 / 159.89 / 159.31 | +50.98% (+37.22 to +54.75%) | +33.77% |
| Historical baseline, eight scenarios | 48 | 476.30 / 477.50 / 474.80 | 603.69 / 602.56 / 600.43 | +26.46% (+26.19 to +26.74%) | +20.92% |
| Extra short single-request anchor | 1 | 6.01 / 6.37 / 6.49 | 9.82 / 9.16 / 9.14 | +43.90% (+40.74 to +63.39%) | +30.51% |

Sum scenario wall times within each group and pass first. Throughput gain is `off_seconds / on_seconds − 1`; time saved is `1 − on_seconds / off_seconds`. Take the median of three paired values, not the mean of per-scenario percentages. Ranges are the observed three values' extrema, not confidence intervals. In particular, the seeded prefill totals were only a few seconds; the relative loss varied considerably.

Prefill lengths were 128, 2,047, 2,048, 2,049, 8,192, 32,000 and 96,000. Generation used 128, 8,192 and 32,000 prompt tokens at widths 1/4/8/12 with 128 outputs per request. Forced mixed used four ongoing generators plus one 8,193-token prompt, cold or with 4,096 cached. The cap case had 12 generators plus a queued long arrival; it is not a guarantee of mixed service. The historical workload comprises four singles (2,048/8,192/16,384/32,000), three short concurrent bursts (4/8/12) and 18 short plus two 26k requests. It excludes the short single anchor.

## Client latency versus device service

- **Prefill:** At 96k cold, median time to first token (TTFT) was 137.80 s on vs 134.05 s off. In the diagnostic's 50 pure prefill forwards per arm, new prompt positions per active prefill second were 702.2 vs 722.3. On a 95,936-token hit, only 64 positions were new: TTFT 0.472 vs 0.361 s, device rate 194.8 vs 206.1 new positions/s. Dividing the full prompt length by TTFT on a hit does not measure compute throughput.
- **Generation:** At context 8,192, median aggregate client completion tokens/s at widths 1/4/8/12 were 18.47/23.76/24.99/25.44 on vs 13.58/17.50/18.94/19.47 off. Diagnostic committed tokens per active decode second were 19.2/23.4/25.4/26.5 vs 13.9/17.4/19.0/19.5.
- **Mixed:** For the below-cap cold arrival, median aggregate completion was 21.40 vs 15.55 tokens/s, but the long request's median TTFT was **16.07 vs 14.73 s** and the worst generator delivery gap across passes was **2.81 vs 2.46 s**. With a partial hit, the same metrics were 24.46 vs 16.80 tokens/s, 8.72 vs 7.93 s and 2.53 vs 2.46 s. MTP finished both bursts sooner, not every request's first token sooner.
- Diagnostic mixed forwards (on/off): cold 6/6 spanning 10.99/10.76 s; partial hit 3/4 spanning 5.35/5.90 s; historical 18+2 burst 32/30 spanning 69.15/68.99 s. These are whole-forward device spans, not independent costs for each request. Metrics collection itself shifted measured wall time: for the forced cold case the change vs the headline median was +6.1% on and +0.2% off. Use the uninstrumented table for speed.

## Output equality: where it held and where it did not

The prespecified cold/reuse controls passed **within each arm**. All 14 one-output prefill slots were stable both within and across arms. This does **not** establish bit-deterministic greedy generation under concurrent scheduling. The table counts request slots, not changed tokens. “Varied” means the same slot produced more than one output hash in its three runs on that arm.

| Workload | Slots/pass | Varied on | Varied off | Different on vs off in passes 1/2/3 |
|---|---:|---:|---:|---|
| Generation | 75 | 65 | 61 | 69 / 71 / 72 |
| Forced mixed | 10 | 8 | 7 | 8 / 9 / 9 |
| Queued at cap | 13 | 12 | 12 | 13 / 13 / 13 |
| Historical baseline | 48 | 38 | 37 | 46 / 46 / 46 |
| Extra short anchor | 1 | 0 | 0 | 1 / 1 / 1 |

The time comparison is for **equal client work and cache counts, not identical continuations**. The data do not identify the cause of each difference or imply identical expert routing, draft acceptance or memory traffic.

On-arm measured requests reported 28,623 verifies and 42,192 correct draft tokens; 85,869 runtime proposals are derived as `3 × verifies`, not independently counted. Off-arm acceptance is not applicable. PLE journal telemetry covered 114/114 measured rows on and 113/114 off. Recorded hits/lookups, fills and evictions were 3,358,553/9,509,598, 1,256,700 and 1,174,514 on vs 2,755,477/8,692,301, 1,036,465 and 976,315 off. The missing off row is not a zero.

## Restoration, zram and evidence

Production returned to the unmodified release-65 serving configuration: 18/18 saved settings matched, health 200, native 32-token generation with 10 verifies, chat smoke passed, and native cold/cold/hit counts were 0/0/1,984. The public SSE connection opened in 0.025 s, first content at 10.839 s, 32 output tokens with 11 verifies. Production invocation `d1b9886e2c224190bd81576029f2a89c`; private unit inactive, FLM and sdcpp invocations unchanged. The stock reproducer is **not fixed in production**.

The approved 8 GiB LZ4 zram device was active for all six blocks (priority 100, disk fallback −1, zswap off). At the end it held 1.97 GiB of logical pages in 0.80 GiB of physical RAM including allocator overhead, a difference of 1.17 GiB. Disk swap still held 8.96 GiB. Over 5.55 hours from activation, the disk swap device read 1,098,907,648 bytes and wrote 235,921,408. These are whole-host counters, not an MTP or zram-off A/B; the 1.17 GiB is not extra `MemAvailable` versus disk-only swap. Snapshots: `~/scratch/zram-trial.baHrun/{activated,after-mtp}.json`.

On cerebro, `~/scratch/window65.GK7ugA/round65/int-1/` contains the seven-overlay `candidate-manifest.json`, fixture, quality, diagnostics, six headline directories and `production-stream.json`. The official `comparison.json` SHA-256 is `661b3c948f6a76ed3593c8efce20d0c8dacf9780e840fa49d91849a9f6dce70f`. To verify the group arithmetic and output hashes without a model server:

```sh
cd ~/scratch/window65.GK7ugA/round65
python3 paired_totals.py int-1/comparison.json
python3 audit_headline.py
```
