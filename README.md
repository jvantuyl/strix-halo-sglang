# strix-halo-sglang

[SGLang](https://github.com/sgl-project/sglang) Docker image for **AMD Ryzen AI Max+ 395 / Radeon 8060S** (gfx1151, "Strix Halo").

AMD's official `rocm/sgl-dev` images only target MI300/MI350 data-center GPUs. This image fills the gap for consumer Strix Halo hardware.

## Status

| Capability | Status |
|---|---|
| Server starts, loads model | ✅ |
| Chat completion, tool calling | ✅ |
| RadixAttention prefix caching | ✅ |
| Continuous batching | ✅ — **4.76× Ollama at 8 concurrent streams** (Qwen3.5-35B-A3B, patches 7+8 + tuned MoE config) |
| Single-stream decode | ✅ **Parity with Ollama** (1.06×) on the 35B MoE with [patches 7+8](patches/07-wna16-rocm-linear.md) + [tuned MoE config](configs/moe/) — was 0.62×. See the quantization caveat in [`bench/results.md`](bench/results.md). |
| Quantized dense layers | ✅ — int4 attention/projection layers **and `lm_head`** on RDNA via [patch 7](patches/07-wna16-rocm-linear.md) + [patch 8](patches/08-lmhead-compressed-tensors.md); upstream is Marlin-only (CUDA) |
| AWQ-MoE inference | ✅ — Qwen3.5-35B-A3B-AWQ-4bit works end-to-end after [patch 4](patches/04-warp-size-wave32.md) |
| MXFP4 (Quark) inference | ✅ — Quark/MXFP4 checkpoints load and serve after [patch 9](patches/09-aiter-gfx1151-mxfp4.md); e.g. `Qwen3.5-27B-Quark-AWQ-MXFP4`. ⚠️ The generated gfx1151 GEMM configs are clamped to fit 64 KB of LDS, not tuned for it, and one model has been tried — treat it as working, not as fast. |

Tested on Fedora 43 host, ROCm 7.13 nightly, PyTorch 2.13.

## Tested models

| Model | Loads | Inference | GPU mem | Notes |
|---|:-:|:-:|---:|---|
| `Qwen/Qwen3-0.6B` | ✅ | ✅ | ~2 GB | Smoke test. Loads in seconds. |
| `Qwen/Qwen3.5-4B` | ✅ | ✅ | ~10 GB | Reference benchmark. 23.1 tps single-stream, 159.9 tps at 8 concurrent (warm TunableOp). |
| `Qwen/Qwen3.6-27B` | ✅ | ✅ | ~52 GB | Dense Mamba+attention hybrid, BF16. Comfortable on 96 GB+ GTT; on a 64 GB box squeeze it in with `--mem-fraction-static 0.96 --max-mamba-cache-size 16 --max-total-tokens 8192 --disable-cuda-graph`. ~1.7 tps single-stream — BF16 27B is GTT-bound on the iGPU. |
| `cyankiwi/Qwen3.6-27B-AWQ-BF16-INT4` | ❌ | — | — | 4-bit (compressed-tensors wNa16) calls `gptq_marlin_repack`, which is NVIDIA-only — same wall as the GPTQ row below. Run the BF16 model above instead. |
| `cyankiwi/Qwen3.5-35B-A3B-AWQ-4bit` | ✅ | ✅ | ~23 GB | Mamba+MoE hybrid; needs `--max-total-tokens N --max-mamba-cache-size M` to fit. See [docs/RUNNING_AWQ_MOE.md](docs/RUNNING_AWQ_MOE.md). |
| `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` | ❌ | — | — | GPTQ-on-MoE needs the `gptq_marlin` backend, which is NVIDIA-only today. Use the AWQ variant above instead. |
| `cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4` | ✅ | ✅ | ~91 GB + PLE on disk | Qwen4-Exp hybrid GDN + sparse attention MoE with a 51B n-gram (PLE) table. The table is converted to fp8 and read from a file on demand, never resident. Needs a 128 GB box with 96 GB VRAM carved out. 14.5 tps single-stream, 58 tps at 8 concurrent, ~500 tps prefill flat to the 131k context limit (decode CUDA graphs and [tuned MoE tiles](configs/moe/) on). Chat, thinking, tool calls, vision and 120k-token needle recall verified. See [docs/RUNNING_QWEN38.md](docs/RUNNING_QWEN38.md). |

Hardware tested: AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 61.7 GB GTT. If you've run this on a different Strix Halo SKU please open an issue with results.

## Disk-backed prefix cache (opt-in trial)

Qwen3.8 can back its prefix cache with the local file system, so a prefill
prefix survives an idle GPU cache flush and a later request restores the
matching KV, recurrent and indexer state from disk. This is a **private,
opt-in trial** for the exact Qwen3.8 target and fused draft: it is not built
into `strix-halo-sglang:dev`, no default or systemd unit enables it, and the
production Dockerfile step only asserts that the trial changes are absent.
The authoritative build, launch, validation and measured-limits recipe is in
[the Qwen3.8 runbook](docs/RUNNING_QWEN38.md#hicache-trial-private-build-and-launch).

Build the separate trial image (do not retag the production image):

```bash
docker build --build-arg SGLANG_BACKPORT_PROFILE=hicache-trial \
    -t strix-halo-sglang:hicache-mission .
```

Run it only as a private container: `--network none`, container loopback
`127.0.0.1:18038` with no host port published, the exact target, fused draft,
PLE table and presharded/Q8 assets mounted read-only, and a fresh private L3
store (`SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR`) on local disk. The verified
serving shape keeps context `262,144` and the full `524,288`-token effective
device KV pool, with `--schedule-policy fsched`, real NEXTN 3/1/4,
`--hicache-host-memory-mode buffer_only`, `--hicache-storage-backend file` and
`SGLANG_HICACHE_STAGING_BUDGET_BYTES=536870912`.

The production launcher (`start-qwen38.sh`) exposes the same shape behind an
explicit, default-off `QWEN38_HICACHE_ENABLE=1` switch for the separately
approved deployment: with the switch unset the serving command is unchanged,
and with it set the launcher refuses to start unless the store is the
dedicated ext4 mount and binds only that mount's data child at `/storage`.
See [the runbook](docs/RUNNING_QWEN38.md#hicache-production-launcher-opt-in-default-off).

Validation entry points:

```bash
# CPU: both build profiles replayed against the pin, plus the file-backend cases
TMPDIR=/var/tmp mise exec -- python tests/check_patches.py --test-hicache-disk

# Live: cold write-through, drain, private /flush_cache (files stay), disk-only repeat
HICACHE_TRIAL_CONTAINER=<trial-container> HICACHE_STORAGE_DIR=/storage \
    python3 tests/live_hicache_short_parity.py --disk --out disk.json
```

The live script checks `/server_info` and sends fixed synthetic IDs to
`/generate`; it refuses a non-empty store and never deletes files or model
assets. Private eviction is `/flush_cache`, which clears only the private GPU
tree and leaves the L3 files in place. The 512 MiB cap is pinned HiCache
staging only (charged against the device carve on this UMA box); it is not the
L3 files on disk, the reclaimable Linux page cache that serves their reads, or
the separate ~51 GB read-only PLE table.

The trial image also reports file-store reclamation through two cumulative
Prometheus counters on the existing storage collector labels:
`sglang:hicache_file_evicted_files_total` and
`sglang:hicache_file_evicted_bytes_total`. They count only a managed committed
page whose unlink actually succeeded, including the startup trim of an
over-cap store; failed unlinks, victims deleted outside the backend, an
explicit `clear()` and temporary/pending cleanup do not count or reset them.
Bytes are logical payload bytes, not disk blocks, I/O bytes or GPU KV
evictions. The counters are cumulative for the scheduler process (the first
scrape includes the startup trim, repeated scrapes never double-count, and a
process restart starts at zero), with no persistent state or backfill. See
[reading file eviction counters](docs/RUNNING_QWEN38.md#hicache-trial-reading-file-eviction-counters)
for semantics and example queries. The CPU regression is
`tests/check_hicache_eviction_metrics.py`; the private, GPU-free image fixture
`tests/check_hicache_eviction_export.py` drives the real backend, storage
collector and `/metrics` route and prints the exact samples.

Actual logical use is separate from those physical series. After a request's
first target prompt forward, the trial credits exactly one
`sglang:hicache_request_outcome_total{outcome}` (`disk`, then `host`, then
`gpu`, else `miss`; deepest consumed component wins) and its component units:
`sglang:hicache_used_full_tokens_total{source}` in FULL prompt tokens,
`sglang:hicache_used_mamba_checkpoints_total{source}` in request-level
recurrent states, and `sglang:hicache_used_qsa_pages_total{source,co_restore}`
in compressed-indexer pages (`co_restore=true` for host/disk anchors,
`false` for device-resident ones). Lookup, staging, ACK, transfer-only waits
and pre-forward aborts credit nothing; chunks, retractions and later
re-admits do not credit the same request twice. A GPU FULL span with a
disk-restored Mamba checkpoint is one `disk` request with GPU FULL and one
disk Mamba checkpoint, not disk FULL tokens. These counters never derive from
or replace the physical byte/transfer counters. See
[reading actual-use counters](docs/RUNNING_QWEN38.md#hicache-trial-reading-actual-use-counters).
The CPU regression is `tests/check_hicache_disk.py`; the private GPU-free
image fixture `tests/check_hicache_use_export.py` drives the real collector
and `/metrics` route. On the fixed 1,985- and 8,192-ID fixtures, each cold arm
added one `miss`, each device arm one `gpu` outcome (1,984/8,128 GPU FULL
tokens, one GPU Mamba checkpoint, 31/127 GPU QSA pages with
`co_restore=false`) and each disk restore one `disk` outcome (1,984/8,128 disk
FULL tokens, one disk Mamba checkpoint, 31/127 disk QSA pages with
`co_restore=true`), with the same 24 output IDs as the cold oracle.

Verified on 2026-11-29 with exact 24-output-token parity against fresh cold
runs at 1,984, 95,936 and 262,080 cached tokens restored from `storage` only,
and zero host-owned prefixes after drain. These are fixed synthetic fixtures:
exact parity qualifies the disk path for those inputs, not general output
equivalence for arbitrary prompts. The streamed 96k and full-context cases
kept pinned staging at 81,649,680 B under the 512 MiB cap.

A separately approved production rollout is live on this host as of
2026-11-29: an opt-in `hicache-trial` image loaded by a `zz-` drop-in ordered
after `99-release65.conf`. Its smoke check covered a compound disk write and
the audited short fixture's cold and device arms; production was not flushed
and no storage-only restore ran there. Throughput and restart/reboot
durability remain unverified. See
[the runbook](docs/RUNNING_QWEN38.md#measured-production-checks-and-scope-limits-2026-11-29).

### Qwen serving and diagnostics

For read-only AMDGPU troubleshooting during existing activity, see the
[AMDGPU profiling skill](.factory/skills/amdgpu-profiling/SKILL.md).

The locally validated runtime is source `59a13ee` (image `sha256:b4a18a5a…`).
Both build profiles skip optional checkpoint publication under
[Mamba slot pressure](docs/RUNNING_QWEN38.md#width-12-mamba-slot-pressure-patch-68)
without dropping the request's recurrent state. They also bound streaming
output and cancel only the affected request IDs, and share one request
census across scheduler logs, `/v1/loads` and Prometheus. See patches 69–71
in [What the image adds](docs/RUNNING_QWEN38.md#what-the-image-adds).

The `hicache-trial` profile alone reports
[actual cache consumption](docs/RUNNING_QWEN38.md#hicache-trial-reading-actual-use-counters)
at the first target prompt forward, not at lookup or transfer. An early
Dockerfile layer adds the HSA alias for
[bundled `rocprofv3`](docs/RUNNING_QWEN38.md#opt-in-kernel-profiling-bundled-rocprofv3);
normal serving never starts the profiler. The pinned CPU replay command
above passed 151/151 production-profile and 154/154 trial-profile checks.

At the operator's direction, cerebro's production service was restored to
the immutable image above with a decode log interval of `14`. All other
original serving flags, assets and the storage mount were retained, and
rollback copies remain intact. Independent checks `VAL-RESTORE-101` and
`VAL-RESTORE-102` passed on 2026-12-01. No experimental flags were deployed
as part of the restoration. This was adoption on one host, not a public
release or a change to defaults; the commits remain local.

## Quickstart

Build the image:

```bash
docker build -t strix-halo-sglang:dev .
```

Run it with the helper script:

```bash
./start-sglang.sh                          # defaults to Qwen3.5-4B
./start-sglang.sh Qwen/Qwen3.5-4B
```

Or with Docker Compose:

```bash
docker compose up -d
```

Or the long form if you prefer:

```bash
docker run -d --name sglang \
    --device=/dev/kfd --device=/dev/dri \
    --ipc=host --network=host \
    --security-opt seccomp=unconfined \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v ~/.cache/strix-halo-sglang-tunableop:/root/.tunableop \
    -e HF_TOKEN=$HF_TOKEN \
    -e SGLANG_FORCE_NATIVE_LAYERNORM=1 \
    strix-halo-sglang:dev \
    python3 -m sglang.launch_server \
        --model-path Qwen/Qwen3.5-4B \
        --host 0.0.0.0 --port 30000 \
        --mem-fraction-static 0.5 \
        --context-length 8192 \
        --attention-backend triton \
        --disable-cuda-graph
```

**Mount `~/.cache/strix-halo-sglang-tunableop:/root/.tunableop` — without it, the TunableOp cache is wiped on every restart and single-stream throughput collapses by ~50%.** `start-sglang.sh` and `compose.yaml` do this automatically; the long-form command above is the only invocation that needs the explicit volume.

Then:

```bash
curl http://localhost:30000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"Qwen/Qwen3.5-4B","messages":[{"role":"user","content":"hi"}]}'
```

Build takes ~10 min on first run; details in [docs/BUILDING.md](docs/BUILDING.md).

## What's in the image

- Base: [`kyuz0/vllm-therock-gfx1151:stable`](https://hub.docker.com/r/kyuz0/vllm-therock-gfx1151)
- PyTorch 2.13.0a0 + ROCm 7.13 (TheRock nightly)
- AITER pre-built for gfx1151
- SGLang pinned to a verified commit (see `SGL_BRANCH` in the [Dockerfile](Dockerfile)), built from source
- `sgl-kernel` compiled with `--amdgpu-target=gfx1151`

## Patches applied

For later Qwen3.8 patches, see the [serving runbook](docs/RUNNING_QWEN38.md),
including [QSA compression across cached prefixes in mixed prefill](patches/55-qsa-cross-prefix.md)
and the [opt-in service-time scheduler](patches/57-fsched.md).

Streaming generation can also carry opt-in JSON heartbeat comments with
`SGLANG_PREFILL_HEARTBEAT=1` (the Qwen launcher default): an `open` frame
after frontend dispatch, scheduler-confirmed `queued`/`waiting`/`prefilling`
state, actual remaining prefill tokens, and a 15-second per-response idle
floor. Standard `data:` frames and usage are unchanged, and `0` disables all
comments. The JSON form is staged in the inactive combined candidate
`sha256:62b2a13b…` (source `158087e`); the live production image still emits
the earlier text comments. See [patch 65](patches/65-prefill-heartbeat.md)
and [the runbook section](docs/RUNNING_QWEN38.md#streaming-heartbeats-patch-65).

Streaming output is bounded end to end by [patch 70](patches/70-bounded-outward-stream.md):
a response that stops being read has its pending chunks/bytes capped, an
ASGI body write that does not complete within 120 s closes that response, and
the first model content and heartbeat comments have their own finite clocks.
The failure uses the exact-RID abort seam from patch 69 and appears to a
readable client as a terminal error frame, so a stalled reader no longer keeps
a decode alive indefinitely. Healthy streaming, usage and nonstreaming
responses are unchanged.

Scheduler, `/v1/loads` and Prometheus now report one [request
census](patches/71-request-census.md): unique live request IDs split into
running (prefill + generation), queued (including grammar and cache waits),
blocked (abort pending cleanup) and finishing (terminal recorded, not yet
released). `num_running_reqs` is the direct running count, so a lone chunked
prefill reports 1 instead of 0. A tokenizer-side transport-blocked count and
an HTTP-only drain count are reported separately and never counted as
scheduler occupancy.

Four small patches let SGLang run on gfx1151:

1. **`sgl-kernel/setup_rocm.py`** — allow `gfx1151` in the arch list (upstream guards against anything but `gfx942`/`gfx950`).
2. **`sglang/srt/layers/layernorm.py`** — `SGLANG_FORCE_NATIVE_LAYERNORM=1` skips the aiter (CDNA-only inline asm) and vLLM (older 4-arg signature) RMSNorm paths.
3. **`sglang/srt/layers/quantization/awq/schemes/awq_moe.py`** — `SGLANG_AWQ_MOE_TRITON_ROCM=1` routes AWQ MoE through SGLang's existing Triton path on ROCm.
4. **`sgl-kernel/csrc/moe/moe_topk_{softmax,sigmoid}_kernels.cu`** — fix host/device `WARP_SIZE` mismatch that caused `hipErrorLaunchFailure` → GPU page fault on the first MoE forward pass for any wave32 (RDNA 3.5) target. **This is the patch that unlocks AWQ-MoE inference on consumer Strix Halo.** A root-cause version of this fix, bundled with the gfx1151 arch guard, is upstream in [sgl-project/sglang#28097](https://github.com/sgl-project/sglang/pull/28097) (open); this repo carries the narrower downstream form so the image works today.

All four are baked into the Dockerfile by default. See [`patches/`](patches/) for the diffs.

Plus **patches 7 and 8**, which unlock quantized *dense* layers and `lm_head` on RDNA:

7. **[`compressed_tensors_wNa16.py`](patches/07-wna16-rocm-linear.md)** — SGLang's int4 Linear path is Marlin-only and Marlin is CUDA-only, so on ROCm you can quantize a MoE's experts but not its attention/projection layers. Adds a ROCm branch using `gptq_gemm`. Apply with [`patches/patch_wna16_rocm.py`](patches/patch_wna16_rocm.py).
8. **[`compressed_tensors.py`](patches/08-lmhead-compressed-tensors.md)** — `get_quant_method` returns `None` for `ParallelLMHead`, so a quantized `lm_head` silently falls back to an unquantized parameter the checkpoint never fills, producing uninitialized logits. Adds the dispatch. Apply with [`patches/patch_lmhead_rocm.py`](patches/patch_lmhead_rocm.py).

Plus **patch 9**, which unlocks Quark/MXFP4 checkpoints on gfx1151:

9. **[aiter gfx1151 MXFP4 fix](patches/09-aiter-gfx1151-mxfp4.md)** — aiter's `is_fp4_avail()` only whitelists `gfx950`, and no gfx1151 GEMM configs are shipped (the `gfx950` ones need 100 KB shared memory, RDNA 3.5 only has 64 KB). Baked into the Dockerfile: allows `gfx1151` and generates clamped `gfx1151-*.json` configs from the `gfx950` ones. Verified with `Qwen3.5-27B-Quark-AWQ-MXFP4` on a Ryzen AI Max+ 395.

Together with [`tools/quantize_nonexpert.py`](tools/quantize_nonexpert.py) they take Qwen3.5-35B-A3B from **3.70 GB to 1.69 GB streamed per decode token** — just under Ollama's ~1.8 GB — and, with the [tuned MoE config](configs/moe/), single-stream from **23.4 → 39.6 tps (+69%)** and 8-stream from 127.0 → **199.3 tps (+52%)**. That brings single-stream to **parity with Ollama (1.06×)** and **4.76× at 8 concurrent**. Both engines re-measured in one session, one at a time. ⚠️ The single-stream margin is small and my checkpoint is quantized more aggressively than Ollama's Q4_K_M (21 GB vs 26 GB resident) with **no quality evaluation done** — treat it as parity, not a win.

Plus **patches 11 to 34**, which bring Qwen3.8-Flash-Next (Qwen4-Exp) up on gfx1151:

11. **[Qwen4-Exp on ROCm](patches/11-qwen4-exp-rocm.md)** — the PLE n-gram table gather is moved to the CPU (the GPU must not dereference host memory here), QSA decode is routed to upstream's pure-Triton kernel (registry-gated to SM121) with a 64 KB shared-memory schedule, and the JIT top-k kernel (which reads out of bounds on RDNA 3.5 and poisons the HIP queue) is bypassed. Apply with [`patches/patch_qwen4_exp_rocm.py`](patches/patch_qwen4_exp_rocm.py).
12. **[WNA16 Triton MoE zero points](patches/12-wna16-triton-zp.md)** — the ROCm compressed-tensors MoE path dropped the asymmetric zero points, so every expert weight was off by `(8 - zp) * scale`; the loader also left them untransposed, and post-load weight conversion leaked ~1.4 GiB of dead expert weights per MoE layer (OOM at layer ~14 of 48) until a GC is run between layers. Apply with [`patches/patch_wna16_zp.py`](patches/patch_wna16_zp.py).
13. **[PLE table reuse](patches/13-ple-table-reuse.md)** — upstream rewrites the 48 GiB file-backed PLE table from the checkpoint on every start. A fingerprinted completion marker lets later boots skip the PLE shards entirely. Apply with [`patches/patch_ple_table_reuse.py`](patches/patch_ple_table_reuse.py).
14. **[CUDA graphs with the CPU PLE gather](patches/14-cuda-graph-ple.md)** — the host-side gather cannot be captured, so the decode graph runner fills the static PLE prefetch buffer from the host before each replay. Apply with [`patches/patch_cuda_graph_ple.py`](patches/patch_cuda_graph_ple.py).
15. **[Dedicated QSA scratch for captured graphs](patches/15-qsa-graph-scratch.md)** — upstream's QSA attention backend shares one growable packed-KV scratch between captured decode graphs and eager decode; an eager step larger than any graph re-allocates it and the graphs keep writing into freed memory, which becomes a GPU page fault at the next `empty_cache`. Not gfx1151-specific. Apply with [`patches/patch_qsa_graph_scratch.py`](patches/patch_qsa_graph_scratch.py).
16. **[Dense compressed-tensors int4 Linear on ROCm](patches/16-wna16-rocm-dense.md)** — the dense WNA16 scheme is Marlin-only and Marlin is CUDA-only, so any checkpoint that quantizes attention `q/k/v/o`, shared experts or `lm_head` died with `NameError: gptq_marlin_repack`. Dequantize to bf16 once at load and serve with `F.linear`; unlocks e.g. the abliterated [`davetha/…DERISKED-W4A16-AWQ`](docs/RUNNING_QWEN38.md#running-the-abliterated-variant-derisked) requant. Apply with [`patches/patch_wna16_rocm_dense.py`](patches/patch_wna16_rocm_dense.py).
17. **[`SGLANG_MOE_CONFIG_DIR` as a search path](patches/17-moe-config-dir.md)** — upstream's only knob for external MoE tile configs replaces the builtin tree, requires its `configs/triton_x_y_z/` layout and crashes on a missing directory. It is now a list of directories searched first (flat or tree layout), so tuned tiles are mounted per checkpoint instead of baked into the image. Not gfx1151-specific. Apply with [`patches/patch_moe_config_dir.py`](patches/patch_moe_config_dir.py).
18. **[Deterministic HyperConnection mix on ROCm](patches/18-hc-mix-rocm.md)** — the sm_100 JIT mix is unavailable, so every decode step ran upstream's persistent Triton kernel, whose split-K `atomic_add` made greedy decode differ run to run (different logprobs from the first token, divergent text on near-ties) and whose software grid barrier assumes co-resident CTAs. A two-launch variant (per-split partials, fixed-order reduction, no barrier) is used on HIP: bit-identical across cold runs at the same decode speed, where falling back to the torch path cost 35%. Apply with [`patches/patch_hc_mix_rocm.py`](patches/patch_hc_mix_rocm.py).
19. **[Masked weight load on a partial K block in the GPTQ/AWQ MoE kernel](patches/19-moe-wna16-kmask.md)** — when K is not a multiple of `BLOCK_SIZE_K` the kernel masked the activations and scales but read the packed weights unmasked, past the last expert's rows: a layout-dependent GPU page fault that killed the tile tuner on the g128 checkpoint at its first `BLOCK_SIZE_K=128` config. Same code for even K; not gfx1151-specific. Apply with [`patches/patch_moe_wna16_kmask.py`](patches/patch_moe_wna16_kmask.py).
20. **[Decode QSA block selection honours the HIP top-k guard](patches/20-qsa-decode-topk.md)** — `select_decode_tokens` called the JIT `fast_topk` directly, bypassing patch 11's guard, so every decode step ran the kernel patch 11 found unsafe on RDNA 3.5; its output order also varies run to run past 512 compressed blocks, which left long-context greedy decode non-deterministic after patch 18. A vectorised, graph-capturable torch top-k replaces it on HIP (~1–1.5 ms per decode step across the 12 QSA layers). Apply with [`patches/patch_qsa_decode_topk.py`](patches/patch_qsa_decode_topk.py).
21. **[Tie-stable QSA block selection on ROCm](patches/21-qsa-topk-ties.md)** — `torch.topk` on this ROCm build returns tied entries in a different order per launch (and a different set when the tie sits on the k boundary), and the indexer's `relu` block scores tie constantly; both HIP selection paths ran through it, so prefill above ~1.4k tokens still drifted bit-wise. A stable sort (prefill) and a top-k over unique score+index keys (decode) break ties toward the lower block; the prefill form also replaces a per-row Python loop (119 → 3.5 ms per QSA layer at 1.5k tokens). Apply with [`patches/patch_qsa_topk_ties.py`](patches/patch_qsa_topk_ties.py).
22. **[Greedy first draft under rejection sampling](patches/22-spec-draft-greedy.md)** — HIP defaults EAGLE/NEXTN to rejection sampling, whose per-step proposal gives greedy rows their argmax, but the draft pass after prefill called `fast_sample` directly: the first draft token of every request was a random draw at `temperature=0`, so greedy MTP output differed run to run (through the verify batch shape, not through any emitted sampled token) and gave away accept length. Routes it through the same proposal. Not gfx1151-specific. Apply with [`patches/patch_spec_draft_greedy.py`](patches/patch_spec_draft_greedy.py).
23. **[MTP draft decode sees the drafted tokens](patches/23-qsa-mtp-tail.md)** — the shared MTP block selection appended the positions drafted since the capture after the captured row's `-1` padding, but the KV gather packs a row's valid entries as a prefix (a count, not a mask): the drafted positions were dropped and the packed slot they should fill was left unwritten, stale scratch on the FA2 path here (output depended on the previous request) and zeros on the paged path. Places the tail right after the captured entries; accept length rose 2.3 → 2.55 on short prompts. Not gfx1151-specific. Apply with [`patches/patch_qsa_mtp_tail.py`](patches/patch_qsa_mtp_tail.py).
24. **[Length-bounded Triton decode MQA for the QSA indexer](patches/24-qsa-mqa-triton.md)** — without TileLang (not installed on ROCm, nor on every CUDA build) the indexer's decode block scoring ran upstream's torch reference, which gathers the whole `context_length / 4` window per row on every decode step of all 12 QSA layers: 1.8 ms per layer at bs 20 with a 32k context, 6.0 ms at 131k. That was the entire 99 → 71 tok/s drop at 16–20 streams when the launcher's default context grew (bisected by rebuilding the old image and crossing image × context). One Triton launch bounded by each row's length, bit-identical, graph-capturable: 16 / 20 streams back to 89–105 / 95–104 tok/s at the full 131k context, MTP 42 / 47 / 52 → 50 / 60 / 68 at 4 / 8 / 10. `SGLANG_QSA_MQA_TRITON=0` for A/B. Apply with [`patches/patch_qsa_mqa_triton.py`](patches/patch_qsa_mqa_triton.py).
25. **[Row-sliced prefill block selection](patches/25-qsa-topk-slices.md)** — patch 21's stable sort ran over the whole 8192-row prefill chunk, ~1 GiB of transient buffers per QSA layer and 40% of the prefill's VRAM peak on a box that idles at 90 of 96 GiB with MTP and 20 requests. Sort in row slices into a preallocated output: identical indices, ~70 MiB. Apply with [`patches/patch_qsa_topk_slices.py`](patches/patch_qsa_topk_slices.py).
26. **[Triton prefill MQA for the QSA indexer](patches/26-qsa-mqa-prefill-triton.md)** — the prefill twin of patch 24: without TileLang the reference `einsum` materialises the per-head scores (4× the 128 MiB logits budget) plus three copies, ~1.15 GiB per layer per chunk. `tl.dot` kernel writing only the logits, 2.9e-6 from the reference, 5× faster; the prefill transient is now flat in prompt length (~2 GiB of per-chunk activations). Shares patch 24's `SGLANG_QSA_MQA_TRITON=0`. Apply with [`patches/patch_qsa_mqa_prefill_triton.py`](patches/patch_qsa_mqa_prefill_triton.py).
27. **[Bandwidth-free weights in pinned system memory](patches/27-host-parked-params.md)** — the token embedding (a `bs`-row gather per step, 1.18 GiB) and the vision tower (idle without images, 0.9 GiB) hardly get read, yet sit in a carve-out that idles at 90 of 96 GiB with MTP and 20 requests. Exactly sized `hipHostMalloc` buffers through ctypes, aliased as CUDA tensors via `__cuda_array_interface__`, owned by the tensor storage; `SGLANG_HOST_PARKED_PARAMS` name patterns, off when unset. ~2 GiB of VRAM back (worst-case headroom 1.6 → 3.3 GiB) for the same 2 GiB of host RAM; greedy output, vision and throughput unchanged. Apply with [`patches/patch_host_parked_params.py`](patches/patch_host_parked_params.py).
28. **[PLE short conv over the packed prefill batch](patches/28-ple-short-conv-packed.md)** — the PLE layers' depthwise conv padded every prefill request to the longest one in the batch, three copies of `[requests, longest, 10240]`: chunked prefill mixing 17 short prompts with a 6k-token slice of a long one was 6.3 GiB (9.6 at the cap) and 714 ms per layer, found when the benchmark suite's mixed scenario hit 117 MiB of free VRAM. One conv over the packed tokens with each request's state spliced in: bit-identical, 431 MiB, 60× faster. Apply with [`patches/patch_ple_short_conv_packed.py`](patches/patch_ple_short_conv_packed.py).
29. **[A request's `reasoning_effort` beats `--default-chat-template-kwargs`](patches/29-default-effort-override.md)** — the OpenAI endpoint pops a request's `reasoning_effort` out of its `chat_template_kwargs`, `setdefault`s the server defaults into the emptied slot, then merges the kwargs over the request field, so once the server default is `medium` every request renders at `medium` (`prompt_tokens` identical for low / medium / xhigh). Seed the merge with the request's effort first. Not gfx1151-specific; same code on upstream `main`. Apply with [`patches/patch_default_effort_override.py`](patches/patch_default_effort_override.py).
30. **[The MTP draft loads only the shards that hold MTP tensors](patches/30-draft-mtp-shards.md)** — the draft's `load_weights` drops every name without `mtp`, yet its loader walked all 34 shards (222,718 mostly 25 KiB expert tensors plus the 26 PLE shards) to keep 31 tensors from three files: 49 s of every boot. A `weight_files_to_skip` hook on the MTP class, decided from the safetensors index. Apply with [`patches/patch_draft_mtp_shards.py`](patches/patch_draft_mtp_shards.py).
31. **[Presharded dump/reload with a host-resident PLE table](patches/31-presharded-host-tables.md)** — upstream's `--load-format presharded` copies the post-processed state back on later boots instead of walking the checkpoint's 222,718 small tensors (the load is per-tensor overhead, not I/O: 0.68 ms each, disk at 4.2 GB/s). On this model the 47.7 GB file-backed PLE table is a `Parameter` the dump would hash and rewrite, its completion marker is only checked from `load_weights` (never called on reload), and `load_weights` ends with the GDN in_proj fusion. Skip host tensors, check the marker before trusting a dump (fall back to a normal load otherwise), run the fusion after the copy. The dump is named `TP-1-v<version>-m<model>`: an explicit cache version from the launcher (`QWEN38_PRESHARDED_VERSION`, bumped when a patch changes how weights are post-processed, so an image rebuild alone keeps the dump) and a hash of the checkpoint's `config.json` (content and mtime) so two models never share one; the stored configuration is still compared on reload. An interrupted or mismatched dump of the current key is removed and redone, other subfolders are reported and left alone. The weight load, the dump's hash and write phases and the copy-back log progress every 15 s (tensors or files, GiB, rate, time left) instead of running silently for minutes. `QWEN38_PRESHARDED_DIR` in the launcher. Apply with [`patches/patch_presharded_host_tables.py`](patches/patch_presharded_host_tables.py).
32. **[Content can never become a control token](patches/32-control-token-encoder.md)** — the chat endpoint renders the template to one string and tokenizes it with the added tokens enabled, so a tool result quoting `<|im_end|>` is the real end-of-turn id and a quoted `</think>` the real end of thinking: under strict thinking the sampler masks them and the model's turn structure breaks (the early `</think>` agents saw under Droid), and the model never reads the quoted text at all. The repo template wraps every control token it emits in private-use marks (`U+E000 name U+E001`); a split encoder turns the marks into ids and tokenizes everything else, content included, with the added-token table emptied, and request strings are escaped so none can forge a mark. Nothing is rewritten in either direction; ids are byte-identical to stock for prompts that quote nothing (`tests/check_control_token_encoder.py`, 66 checks). Same bug class as transformers #47386 and SGLang #30962, neither at the pin. Apply with [`patches/patch_control_token_encoder.py`](patches/patch_control_token_encoder.py).
33. **[Reasoning and tool-call parsers match control tokens by id](patches/33-control-token-parsers.md)** — the output half: `--reasoning-parser qwen3` and `--tool-call-parser qwen3_coder` work on detokenized text, so a `</think>` the model spells with ordinary tokens (quoting a template, explaining the format) ends the thinking block, and a spelled-out `<tool_call>` opens a call. A per-choice `ControlTokenStream` decodes the output ids the serving layer already receives beside the text and records where real control tokens begin; the parsers search a same-length view with every look-alike defused and slice the real text, in streaming and one-shot paths alike, falling back to text matching with one warning if ids and text ever disagree (`tests/check_control_token_parsers.py`, 148 checks, streaming equals one-shot under 11 chunkings). Apply with [`patches/patch_control_token_parsers.py`](patches/patch_control_token_parsers.py).
34. **[Requests with images or video keep the split-encoded prompt ids](patches/34-control-token-media.md)** — the media half of 32: with an image or video attached the chat endpoint had to send the rendered text, because the Qwen-VL processor expands placeholders in text and tokenizes the whole prompt with the added tokens enabled (ids were decoded back to text first), so a quoted `<|im_end|>` next to a screenshot was a control token again. The processor now accepts prompt ids: the unchanged media pipeline runs on a placeholder-only text derived from the ids, and SGLang's own id-level expansion (`build_input_ids_with_timestamps`) rebuilds the final ids in place, after the same expansion is checked token for token against what the processor produced; item offsets are remapped. Any disagreement falls back to the text path with one warning (`tests/check_control_token_media.py`, 21 checks: image, video with timestamps, video plus image equal the HF processor's ids). Apply with [`patches/patch_control_token_mm.py`](patches/patch_control_token_mm.py).

The prompts behind patches 32 to 34, and the text-level edges that remain (a `</parameter>` inside a tool argument, client `stop` strings naming control tokens, a user message shaped like a tool response, raw `/v1/completions` prompts), are collected in [`docs/CONTROL_TOKEN_EDGES.md`](docs/CONTROL_TOKEN_EDGES.md) with a live probe, [`tests/live_control_token_edges.py`](tests/live_control_token_edges.py), that fails on a regression and reports whether each known edge still reproduces.
On top of those, [`configs/moe/`](configs/moe/) ships fused-MoE Triton tiles for `E=512,N=320,int4_w4a16` found by [`tools/tune_moe_gfx1151.py`](tools/tune_moe_gfx1151.py) (upstream's tuner with a gfx1151 search space and an early bail-out that cuts the sweep by ~4×): the generic tile was 2.2× slower at decode sizes; end to end +15% single-stream and +35% at 8 streams. The launchers and `compose.yaml` mount one profile directory per checkpoint (`configs/moe/qwen38-flash-next`, `configs/moe/qwen3.5-35b-a3b`) at `/moe-configs` via patch 17; the image itself carries no tuning data.

Note: with the current upstream pin, patch 1 (gfx1151 arch guard) and patch 4 (wave32 `WARP_SIZE`) are applied by upstream's own [`docker/patches/sgl-kernel-gfx1151.sh`](patches/sgl-kernel-gfx1151.sh) (vendored here), patch 3 is no longer needed (upstream auto-routes ROCm compressed-tensors MoE to the Triton path), patch 5 was fixed upstream, patch 7 is superseded by patch 16 (dense WNA16 dequantized at load instead of routed to `gptq_gemm`) and patch 8 was fixed upstream (`compressed_tensors.py` dispatches `ParallelLMHead` at the pin). [`tests/check_patches.py`](tests/check_patches.py) applies every step the Dockerfile runs to a clone of the pinned revision, so a script that stops applying, or one left behind without being listed as retired, fails CI.

Two more are documented but not part of the serving path:

Plus **patch 10**, which stops an idle server from spinning a CPU core:

10. **[`server_args.py`](patches/10-sleep-on-idle-default.md)** — upstream's scheduler busy-polls for requests, pinning one core at 100% while the server is idle (Tctl 38 → 71 °C on a Ryzen AI Max+ 395). The image defaults `--sleep-on-idle` to on: idle CPU drops to 1%, with no measurable latency or throughput cost. `--no-sleep-on-idle` restores upstream behaviour.

5. **[`benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py`](patches/05-moe-tuner-n-mismatch.md)** — the MoE tuner halves `N` a second time for int4, so it writes config files the runtime never opens. Tuning an AWQ/GPTQ MoE silently no-ops. Fixed in the Dockerfile.
6. **[GPTQ MoE on ROCm](patches/06-gptq-moe-rocm.md)** — `moe_wna16` is denied by a blanket ROCm list, and `gptq_gemm`/`gptq_shuffle` are imported only under `if _is_cuda`. Patching both makes a GPTQ MoE checkpoint load and serve on gfx1151, but generation is still numerically wrong, so this is **not** enabled by default.

## Benchmarks

Reference result — the 35B MoE, same family on both engines (`qwen3.5:35b-a3b` GGUF vs `cyankiwi/Qwen3.5-35B-A3B-AWQ-4bit`):

| Concurrent streams | Ollama tps | SGLang, experts-only int4 | SGLang, **patches 7+8** | advantage |
|---:|---:|---:|---:|---:|
| 1 | 37.6 | 23.4 | **39.7** | 1.06× |
| 4 | 38.7 | 73.2 | **126.5** | 3.27× |
| 8 | 38.9 | 131.1 | **185.1** | **4.76×** |

The middle column is the stock experts-only checkpoint every public release ships; the right
column adds int4 dense layers and `lm_head`, which upstream cannot load on AMD at all. Bytes
streamed per decode token drop 3.70 GB → 1.69 GB. Details: [`bench/results.md`](bench/results.md).

Qwen3.5-4B, with the caveats below:

| Concurrent streams | Ollama (llama.cpp) tps | strix-halo-sglang tps | SGLang advantage |
|---:|---:|---:|---:|
| 1 | 43.3 | 23.1 | 0.53× |
| 4 | 44.6 | 85.8 | 1.92× |
| 8 | 45.1 | 159.9 | **3.55×** |


Ollama serializes; SGLang's continuous batching keeps per-stream throughput nearly flat (4B: 23.1 → 20.0 tps, 35B-A3B: 23.4 → 16.4 tps from 1 → 8 streams) while aggregate scales near-linearly. Full numbers + what-didn't-work table: [`bench/results.md`](bench/results.md). Script: [`bench/concurrent_throughput.py`](bench/concurrent_throughput.py). **Benchmark one engine at a time** — the script needs both endpoints live, which makes cross-contamination easy.

The image enables TunableOp (`PYTORCH_TUNABLEOP_ENABLED=1`) by default — first request to each unique GEMM shape autotunes; results persist to a mounted volume at `/root/.tunableop`. Subsequent runs use the cached tunings (warm cache = the numbers above). **You must mount this path** — `start-sglang.sh` and `compose.yaml` do it automatically.

## Known limitations

- **AWQ MoE page fault — fixed.** Early builds crashed on the first MoE forward pass; the cause was a host/device `WARP_SIZE` mismatch in the topk gating kernels, fixed by [patch 4](patches/04-warp-size-wave32.md) (baked into the default build). Qwen3.5-35B-A3B-AWQ-4bit now runs end-to-end — see [docs/RUNNING_AWQ_MOE.md](docs/RUNNING_AWQ_MOE.md). The debugging record lives in [docs/AWQ_MOE_DEBUG.md](docs/AWQ_MOE_DEBUG.md).
- **Idle CPU spin — fixed for SGLang.** An idle server used to hold one core at 100%, fixed by [patch 10](patches/10-sleep-on-idle-default.md). A separate ROCm runtime spin (`AsyncEventsLoop`) can still pin a core on some kernels — see [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md#an-idle-server-pins-a-cpu-core).
- **No aiter Flash Attention on gfx1151.** aiter's MHA kernels use Composable Kernel templates that assume wave64; gfx1151 is wave32. Falls back to Triton attention (slower).
- **No aiter RMSNorm.** `rmsnorm_quant_kernels.cu` uses CDNA-only `v_pk_mul_f32` inline asm.
- **CUDA graphs engage but the bottleneck is in-kernel.** Measured on the 35B: 23.1 tps with graphs vs 23.4 without — noise. Capture costs 8 s and 0.60 GB, so they are cheap, just not useful here.
- **Adaptive MTP is not qualified.** The opt-in `--speculative-adaptive` path changes committed greedy IDs on this stack (the mode disables QSA MTP index sharing, which changes the draft chain and the verify batch shape). Fixed NEXTN 3/1/4 remains the qualified path; the no-go record is [`bench/2026-11-30-adaptive-mtp-experiment.md`](bench/2026-11-30-adaptive-mtp-experiment.md).
- **Mixed-block prefill graphs are not qualified.** A matched `1 x 1856` pure prefill and a matched `1 x 1856 + 4 x 1` mixed prefill both run as eager model forwards. Full prefill capture aborts when mixed chunking is on (only the segmented breakable backend accepts that batch shape), and the one real capture that works, a 1.74 ms `o_proj` segment, is slower with its input copy than eager. Record: [`bench/2026-11-30-mixed-block-graph-capture.md`](bench/2026-11-30-mixed-block-graph-capture.md).
- **One genuinely cold 60k chat stream was observed (2026-11-30).** A private SSE `/v1/chat/completions` request on the fixed 3/1/4 control reported 62,011 prompt tokens with zero cached tokens in final usage, streamed 34 `prefilling`/`open` heartbeat comments, and reached first content at 84.4 s before `[DONE]`; the request drained and the instance was removed. This is a single synthetic observation, not a latency guarantee. Record: [`bench/2026-11-30-cold-60k-chat-probe.md`](bench/2026-11-30-cold-60k-chat-probe.md).

## Why this exists

The `strix-halo-toolboxes` ecosystem (notably [kyuz0's vLLM toolbox](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes)) covers vLLM, PyTorch, ComfyUI, fine-tuning, and voice. SGLang has been the missing piece. SGLang's RadixAttention prefix caching and continuous batching are exactly what consumer homelab AI servers need — multiple agents and users hitting the same model concurrently.

## Acknowledgments

- **[kyuz0](https://github.com/kyuz0)** for `vllm-therock-gfx1151` — the base image, AITER build pattern, and proof that this is possible.
- **[paudley/ai-notes](https://github.com/paudley/ai-notes)** for the original Strix Halo build research.
- **[sgl-project/sglang](https://github.com/sgl-project/sglang)** maintainers.
- **AMD's TheRock** team for the ROCm 7.13 nightlies that made gfx1151 PyTorch viable.

## License

Apache 2.0. See [LICENSE](LICENSE).
