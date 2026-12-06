# strix-halo-sglang — SGLang for AMD Strix Halo (gfx1151)
#
# Build:   docker build -t strix-halo-sglang:dev .
# Run:     see README.md
#
# SGLang at upstream 70b5b03e (2026-09-21): brings official Qwen4-Exp support
# (PR #37500) with the PLE n-gram offload (PR #37068, --ple-offload-backend
# file) and the upstream rocm-gfx1151 kernel patches (PR #33939, vendored as
# patches/sgl-kernel-gfx1151.sh, replacing the old fork patches 1/1b).

# Base is pinned by digest so `:stable` can't drift under us (same rationale as
# the SGL_BRANCH pin below). Override BASE_IMAGE to bump the base or to use a
# registry mirror when Docker Hub is unreachable,
# e.g. --build-arg BASE_IMAGE=mirror.gcr.io/kyuz0/vllm-therock-gfx1151:stable
# See docs/BUILDING.md for details.
ARG BASE_IMAGE=kyuz0/vllm-therock-gfx1151:latest@sha256:f8a7433d662b37b200ca19996d4013288071341ad514e66de69ea4871cfa3966
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive
ENV SGLANG_FORCE_NATIVE_LAYERNORM=1
ENV HF_HOME=/root/.cache/huggingface
ENV PYTORCH_ROCM_ARCH=gfx1151

# Perf flags — measured ~38% throughput uplift on gfx1151 vs disabled defaults.
# TunableOp autotunes GEMM kernels per-shape; results cached at $PYTORCH_TUNABLEOP_FILENAME.
# Mount /root/.tunableop as a volume to persist tunings across container restarts.
ENV PYTORCH_TUNABLEOP_ENABLED=1
ENV PYTORCH_TUNABLEOP_FILENAME=/root/.tunableop/tunableop_results.csv
ENV HIP_FORCE_DEV_KERNARG=1
ENV TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

# aiter's compiled attention/MoE kernels are CDNA-only; keep sglang on the
# Triton paths. This is load-bearing beyond attention: aiter's RMSNorm uses
# v_pk_mul_f32, a CDNA-only instruction, and its CK attention templates
# assume wave64. (Matches upstream docker/rocm-gfx1151.Dockerfile.)
ENV SGLANG_USE_AITER=0

# --- bundled ROCProfiler SDK: unversioned HSA library name (opt-in profiling only) ---
# The pinned base already ships ROCm 10.0.0 with the ROCProfiler SDK 1.3.5
# (/opt/venv/bin/rocprofv3), but its core library directory exports only
# libhsa-runtime64.so.1, while rocprofv3's tool library links the unversioned
# name: wrap-launching an otherwise unchanged server failed to load it. Mirror
# the base's existing libamdhip64.so -> libamdhip64.so.7 alias with one
# relative symlink beside the canonical HSA library. Its sibling
# rocm_sysdeps/ directory already satisfies the runtime's $ORIGIN lookup, so
# no second copy, devel-path or loader configuration is involved. Kept in the
# earliest layer (before the SGLang checkout and every patch step) so
# patch-only rebuilds reuse it, and nothing on the default serving path loads
# it: no preload, wrapper, entrypoint, PATH or environment change. See
# docs/RUNNING_QWEN38.md, "Opt-in kernel profiling (bundled rocprofv3)".
RUN core=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib \
    && test -f "$core/libhsa-runtime64.so.1" \
    && test -d "$core/rocm_sysdeps" \
    && if [ -e "$core/libhsa-runtime64.so" ] || [ -L "$core/libhsa-runtime64.so" ]; then \
         [ "$(readlink "$core/libhsa-runtime64.so")" = libhsa-runtime64.so.1 ] \
           || { echo "refusing: $core/libhsa-runtime64.so exists with a different provider" >&2; exit 1; }; \
       fi \
    && ln -sfn libhsa-runtime64.so.1 "$core/libhsa-runtime64.so" \
    && test "$(readlink "$core/libhsa-runtime64.so")" = libhsa-runtime64.so.1 \
    && python3 -c 'import ctypes, os; d = "/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib"; a = os.path.join(d, "libhsa-runtime64.so"); t = a + ".1"; s, u = os.stat(a), os.stat(t); assert (s.st_dev, s.st_ino) == (u.st_dev, u.st_ino), "alias must resolve to the bundled core library"; [ctypes.CDLL(n) for n in ("libhsa-runtime64.so", "libhsa-runtime64.so.1")]; print("bundled HSA alias ok:", os.path.realpath(a))'

WORKDIR /sgl-workspace

ARG SGL_REPO=https://github.com/sgl-project/sglang.git
# Pinned to a commit verified against this base image. Unpinned `main` drifts,
# which is what broke fresh builds in issue #5. SGL_BRANCH accepts any ref —
# a branch, tag, or commit SHA — because we fetch+checkout rather than clone -b.
ARG SGL_BRANCH=70b5b03e78612c94f86ac98eb4d2d8d19ceda738
RUN git init sglang \
    && cd sglang \
    && git remote add origin ${SGL_REPO} \
    && git fetch --depth 1 origin ${SGL_BRANCH} \
    && git checkout FETCH_HEAD

WORKDIR /sgl-workspace/sglang

# Patches 1/1b — gfx1151 arch gate + wave32 WARP_SIZE pin, now via the
# upstream script (python/sglang/kernels moved from sgl-kernel/ to
# python/sglang/kernels/aot/; see patches/01-allow-gfx1151.md and
# patches/04-warp-size-wave32.md for the history this replaces).
COPY patches/sgl-kernel-gfx1151.sh /tmp/sgl-kernel-gfx1151.sh

# Patch 2 — RMSNorm native fallback on gfx1151 (see patches/02-layernorm-native-fallback.md).
RUN python3 - <<'PYEOF'
p = '/sgl-workspace/sglang/python/sglang/srt/layers/layernorm.py'
old = '''elif _is_hip:
    try:
        from vllm._custom_ops import fused_add_rms_norm, rms_norm

        _has_vllm_rms_norm = True
    except ImportError:
        # Fallback: vllm not available, will use forward_native
        _has_vllm_rms_norm = False'''
new = '''elif _is_hip:
    try:
        from vllm._custom_ops import fused_add_rms_norm, rms_norm

        _has_vllm_rms_norm = True
        import os as _os
        if _os.environ.get('SGLANG_FORCE_NATIVE_LAYERNORM', '0') == '1':
            _has_vllm_rms_norm = False
    except ImportError:
        _has_vllm_rms_norm = False'''
t = open(p).read()
assert old in t, 'layernorm.py: elif _is_hip block not found, upstream layout changed'
open(p, 'w').write(t.replace(old, new))
PYEOF

# Compile the AOT kernels for gfx1151. Upstream moved sgl-kernel to
# python/sglang/kernels/aot with a pyproject_rocm.toml swap; the vendored
# script lifts the arch gate and pins WARP_SIZE=32 across both compiler
# passes (see patches/sgl-kernel-gfx1151.sh header).
WORKDIR /sgl-workspace/sglang/python/sglang/kernels/aot
RUN rm -f pyproject.toml \
    && mv pyproject_rocm.toml pyproject.toml \
    && sh /tmp/sgl-kernel-gfx1151.sh setup_rocm.py \
    && AMDGPU_TARGET=gfx1151 MAX_JOBS=16 python3 setup_rocm.py install

# setuptools-rust builds the sglang-mm extension during the pip install below
# if the base image doesn't already ship cargo. Fail loudly if the rustup
# installer produces nothing (e.g. a truncated download) instead of erroring
# much later inside pip with a confusing 127.
RUN command -v cargo >/dev/null || { \
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; \
      test -x /root/.cargo/bin/rustc; }
ENV PATH="/root/.cargo/bin:${PATH}"

# Install SGLang. At this pin the extras compose through self-references
# (srt_hip -> sglang[runtime_common] -> sglang[runtime_base]) and pip's
# resolver chokes on that cycle from an editable source checkout, so flatten
# the three groups and install the requirements, then the package itself
# without dependency solving (same flow as upstream's rocm-gfx1151.Dockerfile).
#
# The torch/torchvision constraints file still freezes the base image's
# gfx1151-compiled builds — the root cause of issue #5, where a fresh build
# pulled generic PyPI wheels and failed at runtime with `libc10_hip.so: cannot
# open shared object file` — so a future incompatibility fails the build
# loudly instead of silently breaking at runtime.
WORKDIR /sgl-workspace/sglang
RUN cp python/pyproject_other.toml python/pyproject.toml \
    && python3 -c "import torch, torchvision; open('/tmp/rocm-constraints.txt', 'w').write(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n')"
RUN python3 - <<'PYEOF'
import os
import subprocess
import sys
import tomllib
from pathlib import Path

project = tomllib.loads(Path("python/pyproject.toml").read_text())["project"]
extras = project["optional-dependencies"]
requirements = list(project["dependencies"])
for group in ("runtime_base", "runtime_common", "srt_hip"):
    requirements.extend(
        r
        for r in extras[group]
        if not r.startswith("sglang[") and r != "torch"
    )
requirements = list(dict.fromkeys(requirements))
env = {**os.environ, "PIP_CONSTRAINT": "/tmp/rocm-constraints.txt"}
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", *requirements], env=env
)
PYEOF
RUN PIP_CONSTRAINT=/tmp/rocm-constraints.txt pip install --no-deps -e python \
    && (pip cache purge 2>/dev/null || true)

# Video input needs a decoder backend: sglang.srt.utils.video_decoder imports
# torchcodec, else decord, and the srt_hip extras install neither, so every
# video_url request failed with "No module named 'decord'". torchcodec must
# match the torch build (none for the base image's gfx1151 torch); decord's
# CPU wheel bundles its own FFmpeg and only needs numpy (13 MB).
RUN PIP_CONSTRAINT=/tmp/rocm-constraints.txt pip install decord==0.6.0 \
    && python3 -c "import decord" \
    && (pip cache purge 2>/dev/null || true)
# --- gfx1151 Qwen4-Exp fixes (patch 11) ---
# CPU-side PLE gather (the UVA kernel would fault on Strix Halo), QSA decode
# via the pure-Triton sm121 kernel, fast_topk fallback chain. See
# patches/11-qwen4-exp-rocm.md.
COPY patches/patch_qwen4_exp_rocm.py /tmp/patch_qwen4_exp_rocm.py
RUN python3 /tmp/patch_qwen4_exp_rocm.py && rm /tmp/patch_qwen4_exp_rocm.py

# --- WNA16 Triton MoE zero points (patch 12) ---
# Upstream's ROCm auto-route drops the zero points of asymmetric
# compressed-tensors checkpoints; the Triton kernel then silently computes
# wrong MoE outputs (Qwen3.8-Flash-Next-AWQ-INT4 is symmetric: false, g32).
# See patches/12-wna16-triton-zp.md.
COPY patches/patch_wna16_zp.py /tmp/patch_wna16_zp.py
RUN python3 /tmp/patch_wna16_zp.py && rm /tmp/patch_wna16_zp.py

# --- reuse the file-backed PLE table across boots (patch 13) ---
# Upstream rewrites the whole 48 GiB table from the checkpoint on every start.
# Record a fingerprinted completion marker and skip the PLE shards when it
# matches. See patches/13-ple-table-reuse.md.
COPY patches/patch_ple_table_reuse.py /tmp/patch_ple_table_reuse.py
RUN python3 /tmp/patch_ple_table_reuse.py && rm /tmp/patch_ple_table_reuse.py

# --- CUDA graphs with the CPU-side PLE gather (patch 14) ---
# Patch 11's host gather cannot be recorded into a graph. Fill the static PLE
# prefetch buffer from the host before each decode replay instead; the graph
# only reads it. Anchors on patch 11. See patches/14-cuda-graph-ple.md.
COPY patches/patch_cuda_graph_ple.py /tmp/patch_cuda_graph_ple.py
RUN python3 /tmp/patch_cuda_graph_ple.py && rm /tmp/patch_cuda_graph_ple.py

# --- dedicated QSA packed-KV scratch for captured graphs (patch 15) ---
# Upstream shares one growable scratch between captured decode graphs and
# eager decode; an eager step larger than any graph re-allocates it and the
# graphs keep writing into freed memory (page fault after the next
# empty_cache). Key the scratch on is_cuda_graph. See patches/15-qsa-graph-scratch.md.
COPY patches/patch_qsa_graph_scratch.py /tmp/patch_qsa_graph_scratch.py
RUN python3 /tmp/patch_qsa_graph_scratch.py && rm /tmp/patch_qsa_graph_scratch.py

# --- compressed-tensors int4 dense Linear on ROCm (patch 16) ---
# The wNa16 dense scheme is Marlin-only and Marlin is CUDA-only, so any
# checkpoint that quantizes attention / shared-expert / lm_head layers dies
# in process_weights_after_loading. Dequantize the packed weight to bf16 once
# at load and serve it with F.linear. See patches/16-wna16-rocm-dense.md.
COPY patches/patch_wna16_rocm_dense.py /tmp/patch_wna16_rocm_dense.py
RUN python3 /tmp/patch_wna16_rocm_dense.py && rm /tmp/patch_wna16_rocm_dense.py

# --- idle scheduler sleeps instead of spinning a core (patch 10) ---
# Upstream busy-polls its ZMQ sockets while idle, pinning one CPU core at 100%
# forever (Tctl 38 -> 71 C on an idle Strix Halo). Default --sleep-on-idle to on;
# --no-sleep-on-idle restores upstream behaviour. Re-anchored for the
# arg_groups restructure. See patches/10-sleep-on-idle-default.md
COPY patches/patch_sleep_on_idle.py /tmp/patch_sleep_on_idle.py
RUN python3 /tmp/patch_sleep_on_idle.py && rm /tmp/patch_sleep_on_idle.py

# --- aiter gfx1151 MXFP4 fix (patch 9) ---
# Unlocks Quark/MXFP4 checkpoints on gfx1151. Two blockers in the base image's aiter:
#   1. is_fp4_avail() only whitelists gfx950 -> allow gfx1151.
#   2. no gfx1151 GEMM configs; gfx950 configs need 100KB smem, RDNA3.5 only has 64KB.
#      Copy the FP4 gfx950 configs to gfx1151 with block sizes clamped to fit 64KB.
# Every anchor is asserted: aiter lives in the base image, so CI cannot check it and
# a layout change has to fail the build here rather than at the first FP4 request.
# See patches/09-aiter-gfx1151-mxfp4.md
COPY patches/fix_aiter_gfx1151_mxfp4.py /tmp/fix_aiter_gfx1151_mxfp4.py
RUN python3 /tmp/fix_aiter_gfx1151_mxfp4.py && rm /tmp/fix_aiter_gfx1151_mxfp4.py

# --- mounted fused-MoE tile configs (patch 17) ---
# Upstream ships no Radeon_8060S_Graphics configs and its SGLANG_MOE_CONFIG_DIR
# replaces the builtin tree (fixed configs/triton_x_y_z layout, crashes on a
# missing directory). Make it a search path checked before the builtin tree,
# flat or tree layout, so tuned tiles are mounted per checkpoint at run time
# (configs/moe/<profile>, see configs/moe/README.md) instead of baked here.
COPY patches/patch_moe_config_dir.py /tmp/patch_moe_config_dir.py
RUN python3 /tmp/patch_moe_config_dir.py && rm /tmp/patch_moe_config_dir.py

# --- deterministic HyperConnection mix at decode sizes (patch 18) ---
# The sm_100 JIT mix is unavailable here, so every decode step used the
# persistent Triton kernel whose split-K atomic_add made greedy decode differ
# run to run (and whose software grid barrier assumes co-resident CTAs). Add a
# two-launch variant (per-split partials, fixed-order reduction) and use it on
# HIP. See patches/18-hc-mix-rocm.md.
COPY patches/patch_hc_mix_rocm.py /tmp/patch_hc_mix_rocm.py
RUN python3 /tmp/patch_hc_mix_rocm.py && rm /tmp/patch_hc_mix_rocm.py

# --- GPTQ/AWQ MoE kernel: mask the weight load on a partial K block (patch 19) ---
# When K % BLOCK_SIZE_K != 0 the kernel masks a and the scales but read the
# packed weights unmasked, past the last expert's rows: a layout-dependent GPU
# page fault (killed the tuner on the g128 checkpoint). Same code for even K.
# See patches/19-moe-wna16-kmask.md.
COPY patches/patch_moe_wna16_kmask.py /tmp/patch_moe_wna16_kmask.py
RUN python3 /tmp/patch_moe_wna16_kmask.py && rm /tmp/patch_moe_wna16_kmask.py

# --- decode QSA block selection honours the HIP top-k guard (patch 20) ---
# select_decode_tokens called the JIT fast_topk directly, bypassing patch 11's
# guard: unsafe on RDNA 3.5 and its output order varies past 512 blocks, so
# long-context greedy decode drifted. Use a vectorised, graph-capturable torch
# top-k on HIP (the reference loop syncs per row). Anchors on patch 11.
# See patches/20-qsa-decode-topk.md.
COPY patches/patch_qsa_decode_topk.py /tmp/patch_qsa_decode_topk.py
RUN python3 /tmp/patch_qsa_decode_topk.py && rm /tmp/patch_qsa_decode_topk.py

# --- tie-stable QSA block selection on ROCm (patch 21) ---
# torch.topk orders tied entries differently per launch on this ROCm build,
# and QSA block scores (relu sums) tie constantly, so prefill above ~1.4k
# tokens and patch 20's decode selection still drifted bit-wise. Stable sort
# (prefill) / topk over unique composite keys (decode), ties toward the lower
# block; also removes the per-row host sync from prefill. Anchors on patch 20.
# See patches/21-qsa-topk-ties.md.
COPY patches/patch_qsa_topk_ties.py /tmp/patch_qsa_topk_ties.py
RUN python3 /tmp/patch_qsa_topk_ties.py && rm /tmp/patch_qsa_topk_ties.py

# --- greedy first draft under rejection sampling (patch 22) ---
# HIP defaults EAGLE/NEXTN to rejection sampling, whose per-step proposal
# hands greedy rows their argmax; the post-prefill draft extend called
# fast_sample directly, so the first draft token was random at temperature 0
# and greedy MTP output differed run to run. Route it through the same
# proposal. Not gfx1151-specific. See patches/22-spec-draft-greedy.md.
COPY patches/patch_spec_draft_greedy.py /tmp/patch_spec_draft_greedy.py
RUN python3 /tmp/patch_spec_draft_greedy.py && rm /tmp/patch_spec_draft_greedy.py

# --- MTP draft decode sees the drafted tokens (patch 23) ---
# The shared MTP selection wrote the drafted positions after the captured
# row's -1 padding, but the KV gather packs a row's valid entries as a
# prefix (count, not mask): the drafted positions were dropped and the packed
# slot left unwritten (stale scratch here, zeros on the paged path). Place
# the tail right after the captured entries. See patches/23-qsa-mtp-tail.md.
COPY patches/patch_qsa_mtp_tail.py /tmp/patch_qsa_mtp_tail.py
RUN python3 /tmp/patch_qsa_mtp_tail.py && rm /tmp/patch_qsa_mtp_tail.py

# --- length-bounded Triton decode MQA for the QSA indexer (patch 24) ---
# TileLang is not installed here, so the indexer's decode scoring ran the
# torch reference, which gathers the whole context/4 window per row on every
# decode step (6 ms per layer at bs 20 with a 131k context, 1.8 ms at 32k:
# the entire 85 -> 72 tok/s drop at 16-20 streams when the default context
# grew). One Triton launch bounded by each row's length; graph-capturable,
# bit-identical. SGLANG_QSA_MQA_TRITON=0 forces the reference.
# See patches/24-qsa-mqa-triton.md.
COPY patches/patch_qsa_mqa_triton.py /tmp/patch_qsa_mqa_triton.py
RUN python3 /tmp/patch_qsa_mqa_triton.py && rm /tmp/patch_qsa_mqa_triton.py

# --- row-sliced prefill block selection (patch 25) ---
# Patch 21's stable sort ran over the whole 8192-row prefill chunk: ~1 GiB of
# transient buffers per QSA layer at a few thousand blocks per row, 40% of the
# prefill's VRAM peak on top of ~90 GiB of resident weights and pools. Sort in
# row slices into a preallocated output: same indices, ~70 MiB.
# See patches/25-qsa-topk-slices.md.
COPY patches/patch_qsa_topk_slices.py /tmp/patch_qsa_topk_slices.py
RUN python3 /tmp/patch_qsa_topk_slices.py && rm /tmp/patch_qsa_topk_slices.py

# --- Triton prefill MQA for the QSA indexer (patch 26) ---
# The prefill twin of patch 24: without TileLang the torch reference
# materialises the per-head scores (4x the 128 MiB logits budget) plus three
# copies, ~1.15 GiB per QSA layer per prefill chunk and the largest piece of
# the prefill VRAM peak. tl.dot kernel writing only the logits; 5x faster.
# See patches/26-qsa-mqa-prefill-triton.md.
COPY patches/patch_qsa_mqa_prefill_triton.py /tmp/patch_qsa_mqa_prefill_triton.py
RUN python3 /tmp/patch_qsa_mqa_prefill_triton.py && rm /tmp/patch_qsa_mqa_prefill_triton.py

# --- weights parked in pinned system memory (patch 27) ---
# SGLANG_HOST_PARKED_PARAMS=<name substrings>: after load, those parameters
# are copied into exactly sized hipHostMalloc buffers aliased as CUDA tensors
# (zero-copy via __cuda_array_interface__, owned by the tensor storage) and
# the VRAM is released. For the token embedding (gather only) and the vision
# tower (idle without images) the slower IOMMU path costs nothing measurable;
# 2.0 GiB of VRAM back on this box. Unset: no-op; draft runners skipped.
# See patches/27-host-parked-params.md.
COPY patches/patch_host_parked_params.py /tmp/patch_host_parked_params.py
RUN python3 /tmp/patch_host_parked_params.py && rm /tmp/patch_host_parked_params.py

# --- PLE short conv over the packed prefill batch (patch 28) ---
# Upstream pads the prefill batch to [requests, longest request, 10240
# channels] for the PLE conv1d and makes three copies of it: a chunked
# prefill of 17 short prompts plus a 6k-token chunk of a long one is 6.3 GiB
# for 7,231 tokens (9.6 GiB at the cap), and 60x slower than the conv over
# the packed tokens with each request's 9 state columns spliced in. Verify
# keeps the padded layout (row width 4). See patches/28-ple-short-conv-packed.md.
COPY patches/patch_ple_short_conv_packed.py /tmp/patch_ple_short_conv_packed.py
RUN python3 /tmp/patch_ple_short_conv_packed.py && rm /tmp/patch_ple_short_conv_packed.py

# --- request reasoning_effort beats --default-chat-template-kwargs (patch 29) ---
# The OpenAI endpoint pops a request's reasoning_effort out of its
# chat_template_kwargs, then setdefaults the server defaults into the
# emptied slot and merges kwargs over the request field, so with a server
# default every request renders at the default level. Seed the merge with
# the request's effort first. See patches/29-default-effort-override.md.
COPY patches/patch_default_effort_override.py /tmp/patch_default_effort_override.py
RUN python3 /tmp/patch_default_effort_override.py && rm /tmp/patch_default_effort_override.py

# --- MTP draft loads only the shards with mtp tensors (patch 30) ---
# The draft's load_weights drops every name without "mtp", yet its loader
# walked all 34 shards (222k expert tensors + 26 PLE shards) to keep 31
# tensors from three files: 49 s of the boot. weight_files_to_skip on the
# MTP class, decided from the safetensors index. See patches/30-draft-mtp-shards.md.
COPY patches/patch_draft_mtp_shards.py /tmp/patch_draft_mtp_shards.py
RUN python3 /tmp/patch_draft_mtp_shards.py && rm /tmp/patch_draft_mtp_shards.py

# --- presharded dump/reload with a host-resident PLE table (patch 31) ---
# --load-format presharded copies the post-processed state back on later
# boots instead of walking 222k small tensors. On this model the 47.7 GB
# file-backed PLE table is a Parameter (dump would hash and rewrite it), its
# completion marker is only checked from load_weights (which the reload never
# calls), and load_weights ends with the GDN in_proj fusion. Skip host tensors,
# check the marker before trusting a dump, run the fusion after the copy.
# The dump is named by an explicit cache version (SGLANG_PRESHARDED_VERSION,
# the launcher's QWEN38_PRESHARDED_VERSION) and a hash of the model's
# config.json; an interrupted or mismatched dump is removed and redone, other
# subfolders are reported, never removed.
# The weight load, hash, write and copy-back phases log progress every 15 s;
# upstream's CR-redrawn tqdm shard bars stay off unless stderr is a TTY.
# See patches/31-presharded-host-tables.md.
COPY patches/patch_presharded_host_tables.py /tmp/patch_presharded_host_tables.py
RUN python3 /tmp/patch_presharded_host_tables.py && rm /tmp/patch_presharded_host_tables.py

# --- content can never become a control token (patch 32) ---
# The chat endpoint renders the template to one string and tokenizes it with
# the added tokens enabled, so a tool result quoting "<|im_end|>" or
# "</think>" becomes the real control token: strict thinking then masks it
# and the turn structure breaks, and the model never sees the quoted text.
# The repo template marks the control tokens it emits (U+E000 name U+E001);
# a split encoder turns the marks into ids and tokenizes everything else
# with the added-token table emptied. Request strings are escaped so they
# cannot forge a mark. Ids are unchanged for prompts that quote nothing.
# Inert with a template that carries no marks. See patches/32-control-token-encoder.md.
COPY patches/patch_control_token_encoder.py /tmp/patch_control_token_encoder.py
RUN python3 /tmp/patch_control_token_encoder.py && rm /tmp/patch_control_token_encoder.py

# --- reasoning and tool-call parsers match control tokens by id (patch 33) ---
# The qwen3 reasoning parser and the qwen3_coder tool parser work on text, so
# a "</think>" or "<tool_call>" the model spells with ordinary tokens ends the
# thinking block or opens a call. A per-choice ControlTokenStream decodes the
# output ids beside the text and the parsers search a view in which only
# real control tokens keep their first character. Falls back to text matching
# with one warning if ids and text ever disagree. See patches/33-control-token-parsers.md.
COPY patches/patch_control_token_parsers.py /tmp/patch_control_token_parsers.py
RUN python3 /tmp/patch_control_token_parsers.py && rm /tmp/patch_control_token_parsers.py

# --- requests with images or video keep the split-encoded prompt ids (patch 34) ---
# With media the chat endpoint sent the rendered text, because the Qwen-VL
# processor expands image and video placeholders in text and tokenizes the
# whole prompt with the added tokens enabled (a list of ids was decoded back
# to text first), so a quoted "<|im_end|>" next to an image was a control
# token again. The processor now accepts prompt ids: the media pipeline runs
# on a placeholder-only text derived from them, and SGLang's own id-level
# expansion rebuilds the final ids in place after it is checked against the
# processor's result token for token. Falls back to the text path with one
# warning on any disagreement. See patches/34-control-token-media.md.
COPY patches/patch_control_token_mm.py /tmp/patch_control_token_mm.py
RUN python3 /tmp/patch_control_token_mm.py && rm /tmp/patch_control_token_mm.py

# --- low-level event stream over ZMQ PUB (patch 35) ---
# SGLANG_EVENT_STREAM_PORT=<port>: the scheduler publishes prefill/decode batch
# events with per-request lists (rid, prompt length, cached, prefilled so far,
# generated so far, age; waiting queue with wait times) on tcp://127.0.0.1:<port>,
# the API process publishes req_received / req_first_token / req_finished on
# <port+1>. SGLANG_EVENT_STREAM_STEPS=1 adds a per-forward step event. Off when
# unset; non-blocking sends, so no subscriber ever stalls the server.
# See patches/35-event-stream.md.
COPY patches/patch_event_stream.py /tmp/patch_event_stream.py
RUN python3 /tmp/patch_event_stream.py && rm /tmp/patch_event_stream.py

# --- tool-call parameters survive a missing closer and an unread schema (patch 36) ---
# The qwen3_coder parser hands an array/object value the model ended one
# closer short ("...}}" for "...}}}") to the client as a string, which then
# fails the client's schema check as the wrong shape; 14 of 18 journal cases
# were exactly that. A value that ends outside a string with containers still
# open is closed and accepted only when its type matches the schema, with one
# warning. get_schema_properties() also merges anyOf/oneOf/allOf branches with
# top-level properties and resolves local $ref, so a property it could not see
# is typed instead of returned as text. See patches/36-tool-param-recovery.md.
COPY patches/patch_tool_param_recovery.py /tmp/patch_tool_param_recovery.py
RUN python3 /tmp/patch_tool_param_recovery.py && rm /tmp/patch_tool_param_recovery.py

# --- QSA opts into seq_lens_cpu: no per-forward device readback in spec (patch 37) ---
# decide_needs_cpu_seq_lens() ORs the spec-chain backends' opt-out; QSA declared
# False (mirroring upstream DSA, whose metadata is device-side) while its
# speculative metadata path consumes the host copy and otherwise falls back to
# int(sequence_lengths.max()) per forward — 4 syncs+D2H per MTP round. Opting in
# reuses the per-round host copy the eagle worker already materializes. See
# patches/37-qsa-cpu-seq-lens.md.
COPY patches/patch_qsa_cpu_seq_lens.py /tmp/patch_qsa_cpu_seq_lens.py
RUN python3 /tmp/patch_qsa_cpu_seq_lens.py && rm /tmp/patch_qsa_cpu_seq_lens.py

# Patch 38: split hc-mix down kernel launch config (num_warps 8->2 + pipelining);
# 56 -> 27 us per down+up pair at the model's shapes, same reduction order.
# See patches/38-hc-mix-launch-tuning.md.
COPY patches/patch_hc_mix_tune.py /tmp/patch_hc_mix_tune.py
RUN python3 /tmp/patch_hc_mix_tune.py && rm /tmp/patch_hc_mix_tune.py

# Patch 39: QSA speculative metadata builds from host-known lengths; removes
# the per-round plan-stream .item() sync (thread-bound prefill chunks, part
# of every decode round). See patches/39-qsa-host-metadata.md.
COPY patches/patch_qsa_host_metadata.py /tmp/patch_qsa_host_metadata.py
RUN python3 /tmp/patch_qsa_host_metadata.py && rm /tmp/patch_qsa_host_metadata.py

# Patch 40: QSA indexer rope cache grows from a host-side bound; removes the
# positions.max().item() stream sync per layer per chunk (83% of the
# scheduler thread during 64k prefill). See patches/40-qsa-rope-host-bound.md.
COPY patches/patch_qsa_rope_host_bound.py /tmp/patch_qsa_rope_host_bound.py
RUN python3 /tmp/patch_qsa_rope_host_bound.py && rm /tmp/patch_qsa_rope_host_bound.py

# Patch 41: QSA prefill MQA inputs from host mirrors; drops the per-layer
# sequence_lengths.tolist() and cu_q max readbacks from the chunk-prefill
# path. See patches/41-qsa-prefill-host-mirrors.md.
COPY patches/patch_qsa_prefill_host_mirrors.py /tmp/patch_qsa_prefill_host_mirrors.py
RUN python3 /tmp/patch_qsa_prefill_host_mirrors.py && rm /tmp/patch_qsa_prefill_host_mirrors.py

# Patch 42: presharded reload reads one file ahead with fadvise(WILLNEED|
# SEQUENTIAL) so NVMe readahead overlaps the GPU copies (758 MiB/s -> NVMe
# ceiling). See patches/42-presharded-load-readahead.md.
COPY patches/patch_presharded_load_readahead.py /tmp/patch_presharded_load_readahead.py
RUN python3 /tmp/patch_presharded_load_readahead.py && rm /tmp/patch_presharded_load_readahead.py

# gfx1151 patch 43: budget the KV pool from the dedicated VRAM carve (96 GiB
# on this Strix Halo) instead of Linux MemAvailable. Device allocations live
# in the carve; the old psutil-based metric measured the 32 GB Linux side,
# where page-cache noise at load-end moved max_total_num_tokens between load
# paths (477k mmap vs 270k O_DIRECT for identical device footprints). See
# patches/43-umem-carve-budget.md.
COPY patches/patch_umem_carve_budget.py /tmp/patch_umem_carve_budget.py
RUN python3 /tmp/patch_umem_carve_budget.py && rm /tmp/patch_umem_carve_budget.py

# gfx1151 patch 45: report PLE row/page-cache hit statistics on the Prefill
# batch status line. Residency comes from mincore(2) on the table mapping
# (kernel ground truth, no estimates); counters drain per report interval.
# Diagnostics-only: recording disables itself on its first internal error.
# See patches/45-ple-hit-stats.md.
COPY patches/patch_ple_hit_stats.py /tmp/patch_ple_hit_stats.py
RUN python3 /tmp/patch_ple_hit_stats.py && rm /tmp/patch_ple_hit_stats.py

# gfx1151 patch 46: PLE hot-set SHADOW cache (SIEVE over row ids) —
# measurement only, no serving-behavior change; reports what a real
# read-through cache would hit, on the Prefill status line. See
# patches/46-ple-hotset-shadow.md.
COPY patches/patch_ple_hotset_shadow.py /tmp/patch_ple_hotset_shadow.py
RUN python3 /tmp/patch_ple_hotset_shadow.py && rm /tmp/patch_ple_hotset_shadow.py

# File-level verification (build host has no GPU; runtime check on container start).
# The AOT build installs the sgl_kernel package into site-packages.
RUN python3 -c "import glob, os, sgl_kernel; sos = glob.glob(os.path.join(os.path.dirname(sgl_kernel.__file__), '*.so')); assert sos, 'no built sgl_kernel extensions found'; print(sos)"

EXPOSE 30000

CMD ["python3", "-m", "sglang.launch_server", "--help"]

# --- gfx1151 patch 47: unregistered model_type fallback (ROCm 10 base) ---
# The ROCm 10 base ships transformers >= 5.12, whose AutoConfig raises for
# model types outside its registry (5.5 returned a generic config); Qwen4Exp
# checkpoints are exactly such an unregistered type. Keep the resolver's
# transformers; fall back to a manual config.json load in the loader.
COPY patches/patch_hf_unknown_model_type.py /tmp/patch_hf_unknown_model_type.py
RUN python3 /tmp/patch_hf_unknown_model_type.py && rm /tmp/patch_hf_unknown_model_type.py

# --- gfx1151 patch 48: SGLANG_QSA_TILELANG gate (ROCm 10 base) ---
# The base's tilelang cannot compile the QSA indexer decode GEMM for our
# geometry and dies at graph capture; SGLANG_QSA_TILELANG=0 selects the
# validated Triton MQA kernels (patches 24/26). Default stays TileLang.
COPY patches/patch_qsa_tilelang_gate.py /tmp/patch_qsa_tilelang_gate.py
RUN python3 /tmp/patch_qsa_tilelang_gate.py && rm /tmp/patch_qsa_tilelang_gate.py

# --- gfx1151 patch 49: flash-attn availability probe without importing it ---
# The probe's `import flash_attn` pulled in flash_attn_interface -> aiter,
# and aiter's JIT rebuilt module_aiter_core (~14 s) in EVERY process start
# (server boot, tuner workers, precompile generations) even with
# SGLANG_USE_AITER=0. Probe via find_spec + __init__ source instead.
COPY patches/patch_hf_flash_attn_probe.py /tmp/patch_hf_flash_attn_probe.py
RUN python3 /tmp/patch_hf_flash_attn_probe.py && rm /tmp/patch_hf_flash_attn_probe.py

# --- patch 50: gate mxfp4.py's module-level aiter import on SGLANG_USE_AITER ---
# mxfp4.py imported aiter unconditionally on HIP (the _use_aiter flag only
# gates kernel USE), so aiter's JIT rebuilt module_aiter_core (~15 s) in
# every process that imports the quantization package — server boots, tuner
# workers, precompile generations. Models that are not mxfp4 never call the
# imported functions.
COPY patches/patch_mxfp4_aiter_gate.py /tmp/patch_mxfp4_aiter_gate.py
RUN python3 /tmp/patch_mxfp4_aiter_gate.py && rm /tmp/patch_mxfp4_aiter_gate.py

# --- gfx1151 patch 51: color-code scheduler status-line fields ---
# Journal status-line fields get ANSI color (gen tps bright green, prefill
# tps bright cyan, #pending-token bright yellow, #running-req bright magenta,
# #queue-req red) on every log emitter (status lines, decode tail,
# flush-cache refusal); API-response spellings stay plain. Whole
# label+value segments are wrapped, keeping the inner text byte-identical
# so field-extraction regexes (bench/journal_stats.py, grep -o
# pipelines) keep matching. SGLANG_QWEN4_STATUS_COLOR=0 disables.
COPY patches/patch_status_color.py /tmp/patch_status_color.py
RUN python3 /tmp/patch_status_color.py && rm /tmp/patch_status_color.py

# --- gfx1151 patch 52: mlock2(MLOCK_ONFAULT) for the PLE hot-set ---
# Patch 46's _mlock used plain mlock on a fresh calloc'd array, faulting
# every page in at attach: 320 MiB per hotset x 2 per boot at 2M rows =
# ~4 min of silent boot cost under host-RAM pressure. ONFAULT locks pages
# as the cache touches them — identical steady state, no boot penalty.
# Fallbacks: syscall(325), then plain mlock, then unlocked (patch 46).
COPY patches/patch_ple_hotset_mlock2.py /tmp/patch_ple_hotset_mlock2.py
RUN python3 /tmp/patch_ple_hotset_mlock2.py && rm /tmp/patch_ple_hotset_mlock2.py

# --- gfx1151 patch 53: keys-only hotset warm start (lazy refill) ---
# Patch 46's warm start eagerly re-gathered ~160 MiB of payload rows from
# the 47.7 GiB table mmap at every attach (1:44 on the 2026-11-23 cold-
# cache boot). Restored keys now occupy slots as SIEVE fodder but probe
# as MISSES until first touch refills the payload in place; the reads
# amortize over live traffic and only touched rows become resident.
COPY patches/patch_ple_lazy_warmstart.py /tmp/patch_ple_lazy_warmstart.py
RUN python3 /tmp/patch_ple_lazy_warmstart.py && rm /tmp/patch_ple_lazy_warmstart.py

# --- gfx1151 patch 54: opt-in native Q8 target QSA QKV ---
COPY patches/patch_qsa_native_q8.py /tmp/patch_qsa_native_q8.py
RUN python3 /tmp/patch_qsa_native_q8.py && rm /tmp/patch_qsa_native_q8.py

# --- gfx1151 patch 55: QSA compression across an unaligned extend prefix ---
COPY patches/patch_qsa_cross_prefix.py /tmp/patch_qsa_cross_prefix.py
RUN python3 /tmp/patch_qsa_cross_prefix.py && rm /tmp/patch_qsa_cross_prefix.py

# --- patch 56: preserve non-lazy Mamba checkpoints in MIXED forwards ---
COPY patches/patch_mixed_mamba_checkpoint.py /tmp/patch_mixed_mamba_checkpoint.py
RUN python3 /tmp/patch_mixed_mamba_checkpoint.py && rm /tmp/patch_mixed_mamba_checkpoint.py

# --- patch 57: opt-in measured-service cohort scheduler ---
COPY patches/fsched/runtime.py /tmp/fsched/runtime.py
COPY patches/patch_fsched_scheduler.py /tmp/patch_fsched_scheduler.py
RUN python3 /tmp/patch_fsched_scheduler.py && rm /tmp/patch_fsched_scheduler.py /tmp/fsched/runtime.py

# --- patch 58: distinguish mixed forwards in scheduler status reports ---
COPY patches/patch_mixed_batch_logging.py /tmp/patch_mixed_batch_logging.py
RUN python3 /tmp/patch_mixed_batch_logging.py && rm /tmp/patch_mixed_batch_logging.py

# --- patch 59: scheduler/parser/timing by default; restore pair in trial images only ---
ARG SGLANG_BACKPORT_PROFILE=production
LABEL org.strix-halo.sglang.backport-profile=${SGLANG_BACKPORT_PROFILE}
COPY patches/backports59/ /tmp/backports59/
COPY patches/patch_upstream_backports.py /tmp/patch_upstream_backports.py
RUN python3 /tmp/patch_upstream_backports.py && rm /tmp/patch_upstream_backports.py /tmp/backports59/*.patch && rmdir /tmp/backports59

# --- patch 60: advertise the registered GigaChat 3.5 parsers in the CLI ---
COPY patches/patch_gigachat35_parser_names.py /tmp/patch_gigachat35_parser_names.py
RUN python3 /tmp/patch_gigachat35_parser_names.py && rm /tmp/patch_gigachat35_parser_names.py

# --- patch 61: bounded PLE hotset replacement and accurate fill counts ---
COPY patches/patch_ple_hotset_eviction.py /tmp/patch_ple_hotset_eviction.py
RUN python3 /tmp/patch_ple_hotset_eviction.py && rm /tmp/patch_ple_hotset_eviction.py

# The HiCache file backend JITs its CPU hash extension on first use.
RUN apt-get update && apt-get install -y --no-install-recommends libssl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -c 'from sglang.srt.mem_cache.cpp_utils.native_hash import get_native_hash; import hashlib, struct; assert get_native_hash([11,22], None) == hashlib.sha256(struct.pack("<II",11,22)).hexdigest()'

# --- patch 62: log the fully-idle transition after real inference work ---
COPY patches/patch_scheduler_idle_log.py /tmp/patch_scheduler_idle_log.py
RUN python3 /tmp/patch_scheduler_idle_log.py && rm /tmp/patch_scheduler_idle_log.py

# --- patch 63: underline the leading batch heading in scheduler status lines ---
COPY patches/patch_batch_heading_underline.py /tmp/patch_batch_heading_underline.py
RUN python3 /tmp/patch_batch_heading_underline.py && rm /tmp/patch_batch_heading_underline.py

# --- patch 64: allow fsched with native non-speculative decode ---
COPY patches/patch_fsched_mtp_off.py /tmp/patch_fsched_mtp_off.py
RUN python3 /tmp/patch_fsched_mtp_off.py && rm /tmp/patch_fsched_mtp_off.py

# --- patch 65: request-scoped SSE prefill progress comments ---
COPY patches/patch_prefill_heartbeat.py /tmp/patch_prefill_heartbeat.py
RUN python3 /tmp/patch_prefill_heartbeat.py && rm /tmp/patch_prefill_heartbeat.py

# --- patch 66: buffer-only Mamba/side-state disk lifecycle (trial profile only) ---
COPY patches/patch_hicache_disk.py /tmp/patch_hicache_disk.py
RUN python3 /tmp/patch_hicache_disk.py && rm /tmp/patch_hicache_disk.py

# --- patch 67: budgeted page-aligned write/restore windows (trial profile only) ---
COPY patches/patch_hicache_stream.py /tmp/patch_hicache_stream.py
RUN python3 /tmp/patch_hicache_stream.py && rm /tmp/patch_hicache_stream.py

# --- patch 68: unfinished Mamba insert skips optional publication at slot pressure ---
# The pin asserts "Can not alloc mamba cache" when admission has already
# consumed every reclaimable BF16 checkpoint slot (retry-8 width 12). The
# chunk insert is optional; keep the request's state and return 0 instead.
# Applies to both profiles: with a replacement available nothing changes.
COPY patches/patch_mamba_slot_pressure.py /tmp/patch_mamba_slot_pressure.py
RUN python3 /tmp/patch_mamba_slot_pressure.py && rm /tmp/patch_mamba_slot_pressure.py

# --- patch 69: exact-RID outward stream abort and retirement seam ---
# A failed streaming response must abort only the child RIDs it actually
# dispatched: the pin's abort contract matches by rid prefix, so one short RID
# (or a repeated failure) could sweep an unrelated live request.  AbortReq
# gains an exact-RID set; the tokenizer registers children at real dispatch and
# retires them when the existing cleanup path removes their state.  Applies to
# both profiles: administrative prefix/abort_all semantics are unchanged.
COPY patches/patch_stream_rid_lifecycle.py /tmp/patch_stream_rid_lifecycle.py
RUN python3 /tmp/patch_stream_rid_lifecycle.py && rm /tmp/patch_stream_rid_lifecycle.py

# --- patch 70: bounded outward streaming output and stream deadlines ---
# A connected client that stops reading accumulates producer output in its
# request state forever, because the detokenizer/tokenizer path has no bound
# and the ASGI body write has no deadline.  Charge both the pending handoff and
# the write in flight against one per-response budget, fail the response
# explicitly through patch 69's exact-RID seam, and give the first model
# content and heartbeat comments their own independent finite clocks.
# Applies to both profiles; passing healthy responses are unchanged.
COPY patches/patch_outward_stream_bounds.py /tmp/patch_outward_stream_bounds.py
RUN python3 /tmp/patch_outward_stream_bounds.py && rm /tmp/patch_outward_stream_bounds.py

# --- patch 71: one scheduler-owned request census ---
# The pin's num_running_reqs is a forward-row count: a lone chunked prefill or
# a grammar wait reports zero and the split between prefill and generation is
# not exported at all.  Build one snapshot of unique live scheduler RIDs
# (running prefill/generation, queued including grammar/cache waits, blocked
# until abort cleanup, finishing until scheduler release) and feed /v1/loads,
# the Prometheus gauges and the batch log lines from it.  The tokenizer reports
# transport-blocked and HTTP-only drain separately.  Applies to both profiles;
# selection, capacity, cache and serving behaviour are unchanged.
COPY patches/patch_request_census.py /tmp/patch_request_census.py
RUN python3 /tmp/patch_request_census.py && rm /tmp/patch_request_census.py

# --- patch 72: actual HiCache use per logical request (trial profile only) ---
# The trial exports physical backups/load-backs and admission-time expected
# hits, but not whether a request actually consumed adopted state at its first
# target prompt forward.  Build a provisional attribution at the final
# admitted splice and commit it once, in run_batch, after the extend forward:
# one disk/host/gpu/miss outcome plus separate logical FULL tokens, Mamba
# checkpoints and QSA pages (with an explicit co_restore label).  Lookup,
# staging, ACK and transfer paths never credit.  The production profile
# asserts the pin's scheduler/cache/collector are untouched.
COPY patches/patch_hicache_actual_use.py /tmp/patch_hicache_actual_use.py
RUN python3 /tmp/patch_hicache_actual_use.py && rm /tmp/patch_hicache_actual_use.py

# --- patch 73: stream-ack consumption guard (trial profile only) ---
# A streamed-restore window's H2D fill ack is a synthetic id (-(1<<40)-n).
# _try_finish_stream_load returned False when the NEXT window deferred
# (aux_capacity), so loading_check popped ongoing_load_back[synthetic_id]
# and KeyError-crashed the scheduler (three crashes on 2026-12-04, each
# right after an aux_capacity window deferral, plus the teardown-time
# double-free assert).  The ack consumer now returns True whenever it popped
# a state, synthetic ids never reach ongoing_load_back (consumed with a
# producer-context error log), a storage-lookup reissue cannot resubmit an
# in-flight window, and loading_check skips and logs any unmatched ack id
# instead of crashing.  The production profile asserts the cache is
# untouched.
COPY patches/patch_hicache_ack_guard.py /tmp/patch_hicache_ack_guard.py
RUN python3 /tmp/patch_hicache_ack_guard.py && rm /tmp/patch_hicache_ack_guard.py

# --- patch 74: prefill-allocation backpressure instead of a scheduler crash ---
# When the paged KV token pool saturates at admission time (full-token
# usage 1.00 with pinned radix nodes freeing nothing -- two scheduler
# kills on 2026-12-02 and 2026-12-04), alloc_paged_token_slots_extend
# raised RuntimeError and the unit auto-restart lost all in-flight work.
# The failure now raises a dedicated PrefillAllocExhaustedError and
# get_new_batch_prefill backs the admitted-but-unlaunched batch out:
# new requests are requeued (one-tick deferral), a chunked continuation is
# aborted cleanly through patch 69's exact-RID seam, and the running
# decode batch is untouched (mixed-chunk decode rows merge only after a
# successful alloc).  Every other raise out of prepare_for_extend stays a
# hard error.  Applies to both profiles.
COPY patches/patch_prefill_alloc_backpressure.py /tmp/patch_prefill_alloc_backpressure.py
RUN python3 /tmp/patch_prefill_alloc_backpressure.py && rm /tmp/patch_prefill_alloc_backpressure.py

# --- patch 75: fsched accepts --max-running-requests 2..12 ---
# Patch 57's gate demanded exactly cap 12.  The startup gate now admits the
# whole graph-covered, curve-calibrated range (2..12 inclusive; above 12 the
# recorded cost curves and captured decode graphs end, and an unset cap
# still fails so the flag stays explicit under fsched), and the validated
# cap is threaded into FairScheduler: the admission clamp and the
# N-dispatch skip guard (one full cohort rotation without service) scale
# with the actual cap instead of the calibration ceiling.  Cap 12 behavior
# is unchanged.  Applies to both profiles.
COPY patches/patch_fsched_cap_range.py /tmp/patch_fsched_cap_range.py
RUN python3 /tmp/patch_fsched_cap_range.py && rm /tmp/patch_fsched_cap_range.py

# --- patch 76: provisioned request source identity (label only, never the key) ---
# Clients send a per-source API key (Authorization: Bearer/x-api-key); the
# server maps sha256(key) -> provisioned label via SGLANG_SOURCE_KEY_MAP (a
# JSON list of {sha256, label}; the raw key and its digest never surface in
# logs/events/errors). Unknown keys -> "unknown", no key -> "anonymous".
# x-sglang-session passes through sanitized (control chars stripped, 128
# chars). SGLANG_REQUIRE_SOURCE_KEY=1 (default off) rejects anonymous/unknown
# with 401. Labels ride the req_received/req_finished events (patch 35) and
# TokenizedGenerateReqInput. Provision with tools/provision_source_key.py.
# See patches/76-source-identity.md.
COPY patches/patch_source_identity.py /tmp/patch_source_identity.py
RUN python3 /tmp/patch_source_identity.py && rm /tmp/patch_source_identity.py

# --- patch 77: periodic cache-state snapshot event on the event stream ---
# SGLANG_SNAPSHOT_INTERVAL=<seconds> (default 5, <=0 disables): one
# cache_snapshot event per interval on patch 35's scheduler PUB socket with
# token/Mamba pool occupancy, radix evictable size, HiCache host/staging/file
# tiers, cumulative PLE gather + hotset stats and fsched debt/cohort state.
# Read-only serialization of existing counters; one interval check per
# scheduler iteration. See patches/77-cache-snapshot.md.
COPY patches/patch_cache_snapshot.py /tmp/patch_cache_snapshot.py
RUN python3 /tmp/patch_cache_snapshot.py && rm /tmp/patch_cache_snapshot.py
