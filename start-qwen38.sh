#!/bin/bash
# Start Qwen3.8-Flash-Next (cyankiwi AWQ-INT4, FP8-converted PLE table) on
# gfx1151 with the PLE n-gram table read from disk via --ple-offload-backend file.
#
# Requires:
#   - image strix-halo-sglang:dev (built from this Dockerfile)
#   - converted checkpoint at $MODEL_DIR (see tools/convert_ple_fp8.py)
#   - the GPU to yourself: resident weights alone are ~76 GiB and the server
#     uses ~94 GiB of the 96 GiB VRAM carve-out once KV/mamba pools are up.
#
# Usage:
#   ./start-qwen38.sh [extra sglang args...]
#   SGLANG_PORT=30000 ./start-qwen38.sh
#   SGLANG_DOCKER_ARGS="-e SGLANG_ENABLE_QWEN4_PLE_FUSION=0" ./start-qwen38.sh   # extra docker run args
#
# Another checkpoint of the same architecture (e.g. an abliterated variant,
# see docs/RUNNING_QWEN38.md) is a matter of pointing MODEL_DIR at its
# converted directory and giving it its own PLE_DIR (the table file name is
# the same for every checkpoint, so two models must not share one), plus a
# distinct SGLANG_CONTAINER / QWEN38_SERVED_NAME so results stay apart.
#
# Notes:
#   - Decode CUDA graphs are on for bs 1-20 (patch 14 fills the PLE prefetch
#     buffer from the host before each replay). QWEN38_CUDA_GRAPH_MAX_BS sets
#     the largest graph; QWEN38_MAX_RUNNING_REQUESTS (default: the same
#     number) sets the request cap, and the GDN state pool is sized from it
#     (--max-mamba-cache-size = 5 slots per request; the ratio-sized pool
#     came out at 99 and capped the server at 19). Eager decode above the
#     graph range is safe since patch 15. QWEN38_CUDA_GRAPH_MAX_BS=0 is not a
#     switch; pass --disable-cuda-graph as an extra argument instead.
#   - The PLE table file (~48 GiB fp8, sparse) is written on the first boot,
#     reused on later ones (patch 13) and random-read during decode; keep
#     $PLE_DIR on local NVMe.
#   - --mamba-ssm-dtype bfloat16 halves the GDN recurrent state (~54 MB per
#     slot instead of ~108), so 100 slots cost 5.4 GB instead of 10.8.
#   - TunableOp *tuning* is off by default (SGLANG_TUNABLEOP_TUNING=0): the
#     image enables TunableOp, and tuning benchmarks every GEMM solution for
#     each new prompt length, which cost 14-20 s of TTFT per novel length.
#     Recorded tunings (decode shapes etc.) are still used; untuned shapes
#     fall back to hipBLASLt heuristics. SGLANG_TUNABLEOP_TUNING=1 to record
#     more.
#   - The Triton/JIT kernel cache is persisted in $SGL_CACHE_DIR so restarts
#     do not recompile every kernel.
#   - Tuned fused-MoE tiles are not baked into the image: $MOE_CONFIG_DIR
#     (default configs/moe/qwen38-flash-next, tuned on the cyankiwi g32
#     checkpoint) is mounted at /moe-configs and searched first (patch 17).
#     Point it at another profile for another checkpoint so tuning data stays
#     per model; MOE_CONFIG_DIR= (empty) runs on upstream's generic tiles.
#   - KV cache is fp8_e4m3 (verified: identical answers, exact needle recall
#     at 3.9k tokens, same decode speed) and capped at 262144 tokens so the
#     halved pool becomes headroom (~3 GB) instead of a bigger pool. The
#     allocator uses expandable segments; headroom on this box is thin.
#   - The token embedding and the vision tower live in pinned host memory
#     (patch 27, QWEN38_HOST_PARKED_PARAMS): ~2 GiB of VRAM back for the same
#     2 GiB of host RAM on the scheduler's RSS. Neither is bandwidth-bound
#     (a bs-row gather per step; idle without images). Set it empty to keep
#     every weight in VRAM.
#   - SGLANG_PREFILL_HEARTBEAT (1 for this deployment): open generation SSE
#     after dispatch, report scheduler-confirmed queue/admission state and
#     remaining tokens per completed prompt block, and send a JSON comment
#     after ~15 s without an outward frame. Set to 0 to disable. Non-streaming
#     JSON is unchanged.
#   - Chat template: configs/chat/qwen38.jinja, the checkpoint's stock template
#     plus a `default_system_prompt` kwarg (QWEN38_CHAT_TEMPLATE= to use the
#     checkpoint's own file). The server-wide defaults go in through
#     --default-chat-template-kwargs and any request may override them:
#     QWEN38_REASONING_EFFORT (medium; the template's own default is xhigh,
#     which spends many times the thinking tokens on ordinary prompts) and
#     QWEN38_SYSTEM_PROMPT (one line asking the model to say when it is
#     unsure; it is rendered before the client's system message). Empty
#     disables either. Needs python3 on the host to build the JSON.
#   - QWEN38_STRICT_THINKING (on by default): --enable-strict-thinking masks
#     the EOS and <tool_call> tokens while the model is inside <think>, so a
#     stray end-of-turn mid-reasoning (the model's own habit on list-heavy
#     prompts) cannot end the request with reasoning_content and no answer.
#     0 disables.
#   - QWEN38_MAX_THINK_TOKENS (3000, only with strict thinking): the hard
#     budget for the thinking phase, passed as SGLANG_MAX_THINK_TOKENS. It is
#     required, not optional: masking EOS removes the only exit from a runaway
#     reasoning block, and _can_think_more() short-circuits true whenever
#     max_think_tokens < 0, so strict thinking with no budget can never force
#     </think>. At the cap the grammar allows only the think-end token and the
#     model has to answer. A per-request max_thinking_tokens is NOT honoured on
#     the OpenAI chat endpoint (silently dropped), so this is the only lever.
#     0 or negative restores the unbounded (unsafe) behaviour.
#   - QWEN38_PRESHARDED_DIR (off by default): upstream's `--load-format
#     presharded`. The first boot loads normally and dumps the post-processed
#     weights there (~75 GiB, target and draft in their own subtrees); later
#     boots copy them straight into the model instead of walking the
#     checkpoint's 222k small tensors, which is what makes the normal load
#     slow (see the runbook's Load time section). The dump lives in
#     <dir>/{target,draft}/TP-1-v<version>-m<sha1 of config.json content+mtime>
#     (patch 31): the model part tells checkpoints apart, the version is
#     QWEN38_PRESHARDED_VERSION (default below; QWEN38_PRESHARDED_DRAFT_VERSION
#     for the draft, same default). Bump the default here when a patch changes
#     how weights are post-processed (quantization unpacking, fusion, parking);
#     an image rebuild that does not touch the weights keeps the dump. The
#     stored configuration is still compared on reload: a dump made under
#     another configuration with the same name is removed and redone, as is
#     an interrupted one; other subfolders are only reported, never removed
#     (they may serve another deployment), so prune them by hand to get the
#     disk back. Keep it on local NVMe next to $PLE_DIR.
#   - QWEN38_HICACHE_ENABLE (off by default): explicit opt-in for the
#     disk-backed HiCache profile. It adds no flag, environment value or mount
#     while 0, so the serving command is unchanged. When 1, the launcher
#     requires the dedicated ext4 store mount from the runbook, binds only its
#     canonical data child at /storage and adds the audited buffer-only
#     file-backend flags and store limits. It fails closed on a missing store,
#     a non-ext4 filesystem, the root/home filesystem, a read-only mount, a
#     store that is not a strict child of that mount (including the mount root
#     itself), a store whose own nearest mount target, fstype or backing source
#     differs from the validated mount (a nested filesystem or bind mount), or
#     an unwritable store; it never creates or repairs the store. The image
#     must be the `hicache-trial` build profile.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${SGLANG_IMAGE:-strix-halo-sglang:dev}"
PORT="${SGLANG_PORT:-30001}"
NAME="${SGLANG_CONTAINER:-sglang-qwen38}"
SERVED_NAME="${QWEN38_SERVED_NAME:-qwen38-flash-next}"
CUDA_GRAPH_MAX_BS="${QWEN38_CUDA_GRAPH_MAX_BS:-20}"
MAX_RUNNING_REQUESTS="${QWEN38_MAX_RUNNING_REQUESTS:-$CUDA_GRAPH_MAX_BS}"
# With the radix cache on, SGLang reserves 5 GDN state slots per request.
MAMBA_CACHE_SIZE="${QWEN38_MAMBA_CACHE_SIZE:-$((5 * MAX_RUNNING_REQUESTS))}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen3.8-Flash-Next-AWQ-INT4-ple-fp8}"
PLE_DIR="${PLE_DIR:-/opt/llm/ple-cache}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
TUNABLE_DIR="${TUNABLE_DIR:-$HOME/.cache/strix-halo-sglang-tunableop}"
SGL_CACHE_DIR="${SGL_CACHE_DIR:-$HOME/.cache/strix-halo-sglang-cache}"
# `-` not `:-`: an explicitly empty MOE_CONFIG_DIR disables the mount.
MOE_CONFIG_DIR="${MOE_CONFIG_DIR-$SCRIPT_DIR/configs/moe/qwen38-flash-next}"
TUNABLEOP_TUNING="${SGLANG_TUNABLEOP_TUNING:-0}"
MEM_FRAC="${SGLANG_MEM_FRAC:-0.85}"
CONTEXT="${SGLANG_CONTEXT:-131072}"
KV_DTYPE="${QWEN38_KV_DTYPE:-fp8_e4m3}"
MAX_TOTAL_TOKENS="${QWEN38_MAX_TOTAL_TOKENS:-262144}"
ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Weights parked in pinned system memory instead of VRAM (patch 27): the token
# embedding (a bs-row gather per step) and the vision tower (idle without
# images), 2.0 GiB of VRAM back for 2.0 GiB of host RAM. `-` not `:-`: an
# explicitly empty QWEN38_HOST_PARKED_PARAMS keeps everything in VRAM.
HOST_PARKED_PARAMS="${QWEN38_HOST_PARKED_PARAMS-embed_tokens.weight,visual.}"
# Chat template and its server-wide kwargs (see header). `-` not `:-` throughout.
CHAT_TEMPLATE="${QWEN38_CHAT_TEMPLATE-$SCRIPT_DIR/configs/chat/qwen38.jinja}"
REASONING_EFFORT="${QWEN38_REASONING_EFFORT-medium}"
SYSTEM_PROMPT="${QWEN38_SYSTEM_PROMPT-If you are unsure or do not know something, say so plainly instead of guessing.}"
# Post-processed weight dump for fast restarts (see header); empty = normal load.
PRESHARDED_DIR="${QWEN38_PRESHARDED_DIR:-}"
# Cache version of the dump (see header). Bump when a patch changes how the
# weights are post-processed; patches 1-33 all produce the v1 layout.
PRESHARDED_VERSION="${QWEN38_PRESHARDED_VERSION:-1}"
PRESHARDED_DRAFT_VERSION="${QWEN38_PRESHARDED_DRAFT_VERSION:-$PRESHARDED_VERSION}"
# Disk-backed HiCache (explicit opt-in, default off; see the header). The store
# must be its own ext4 mount, not the root or $HOME filesystem. The values are
# the audited buffer-only serving shape and the approved store/staging limits.
HICACHE_ENABLE="${QWEN38_HICACHE_ENABLE:-0}"
HICACHE_MOUNT="${QWEN38_HICACHE_MOUNT:-$HOME/.local/share/qwen38-hicache/mnt}"
HICACHE_STORE="${QWEN38_HICACHE_STORE:-$HICACHE_MOUNT/data}"
HICACHE_HOST_SIZE="${QWEN38_HICACHE_HOST_SIZE:-0}"           # GB; 0 = ratio sizing
HICACHE_HOST_RATIO="${QWEN38_HICACHE_HOST_RATIO:-0.003}"     # tiny host pools
HICACHE_STAGING_BUDGET_BYTES="${QWEN38_HICACHE_STAGING_BUDGET_BYTES:-536870912}"
HICACHE_FILE_MAX_SIZE="${QWEN38_HICACHE_FILE_MAX_SIZE:-9663676416}"  # 9 GiB
HICACHE_MIN_FREE_SPACE="${QWEN38_HICACHE_MIN_FREE_SPACE:-536870912}"  # 512 MiB
HICACHE_EVICTION_RATIO="${QWEN38_HICACHE_EVICTION_RATIO:-0.9}"
# QWEN38_VISION=0 skips the vision tower (~0.9 GB of weights, text-only API).
MODEL_OVERRIDE='{}'
if [ "${QWEN38_VISION:-1}" = "0" ]; then
    MODEL_OVERRIDE='{"language_model_only": true}'
fi

test -d "$MODEL_DIR" || { echo "missing $MODEL_DIR (run tools/convert_ple_fp8.py first)" >&2; exit 1; }
mkdir -p "$PLE_DIR" "$HF_CACHE" "$TUNABLE_DIR" "$SGL_CACHE_DIR"

MOE_ARGS=()
if [ -n "$MOE_CONFIG_DIR" ]; then
    test -d "$MOE_CONFIG_DIR" || { echo "missing $MOE_CONFIG_DIR (MOE_CONFIG_DIR= to run without tuned tiles)" >&2; exit 1; }
    MOE_ARGS=(-v "$MOE_CONFIG_DIR:/moe-configs:ro" -e SGLANG_MOE_CONFIG_DIR=/moe-configs)
fi
TEMPLATE_ARGS=()
TEMPLATE_KWARGS=()
if [ -n "$CHAT_TEMPLATE" ]; then
    test -f "$CHAT_TEMPLATE" || { echo "missing $CHAT_TEMPLATE (QWEN38_CHAT_TEMPLATE= to use the checkpoint's template)" >&2; exit 1; }
    TEMPLATE_ARGS+=(-v "$CHAT_TEMPLATE:/chat-template.jinja:ro")
    TEMPLATE_KWARGS+=(--chat-template /chat-template.jinja)
fi
if [ -n "$REASONING_EFFORT$SYSTEM_PROMPT" ]; then
    DEFAULT_KWARGS="$(REASONING_EFFORT="$REASONING_EFFORT" SYSTEM_PROMPT="$SYSTEM_PROMPT" python3 -c '
import json, os
kw = {}
if os.environ["REASONING_EFFORT"]:
    kw["reasoning_effort"] = os.environ["REASONING_EFFORT"]
if os.environ["SYSTEM_PROMPT"]:
    kw["default_system_prompt"] = os.environ["SYSTEM_PROMPT"]
print(json.dumps(kw))
')"
    TEMPLATE_KWARGS+=(--default-chat-template-kwargs "$DEFAULT_KWARGS")
fi
if [ -n "$SYSTEM_PROMPT" ] && [ -z "$CHAT_TEMPLATE" ]; then
    echo "QWEN38_SYSTEM_PROMPT needs the repo template (default_system_prompt kwarg); the checkpoint's template ignores it" >&2
fi
# The model sometimes makes <|im_end|> its top token while still inside
# <think> (Qwen3.8 issue 216: list-heavy reasoning, worst at xhigh, roughly
# one call in five), which ends the turn with reasoning_content only and no
# answer or tool call. Strict thinking masks the EOS and <tool_call> tokens in
# the logits until </think> has been emitted, so the model takes its next-best
# token and finishes the block. Clients can cap a loop with max_thinking_tokens.
STRICT_THINKING_FLAGS=()
STRICT_THINKING_ARGS=()
if [ "${QWEN38_STRICT_THINKING:-1}" != "0" ]; then
    STRICT_THINKING_FLAGS=(--enable-strict-thinking)
    # Pair the mask with a budget; see QWEN38_MAX_THINK_TOKENS in the header.
    STRICT_THINKING_ARGS=(-e "SGLANG_MAX_THINK_TOKENS=${QWEN38_MAX_THINK_TOKENS:-3000}")
fi
PRESHARDED_ARGS=()
PRESHARDED_FLAGS=()
if [ -n "$PRESHARDED_DIR" ]; then
    mkdir -p "$PRESHARDED_DIR/target" "$PRESHARDED_DIR/draft"
    # The explicit cache version names the dump (with the model's config.json
    # hash); the loader adds the hash itself. See the header.
    PRESHARDED_ARGS=(-v "$PRESHARDED_DIR:/presharded"
        -e "SGLANG_PRESHARDED_VERSION=$PRESHARDED_VERSION"
        -e "SGLANG_PRESHARDED_DRAFT_VERSION=$PRESHARDED_DRAFT_VERSION")
    # 1 GiB files: the dumper stages a whole file's tensors in host RAM before
    # writing it, and the 20 GiB default OOM-killed the scheduler on this
    # 32 GB box. Hash threads each hold a host copy of one tensor (up to 0.84 GB).
    PRESHARDED_FLAGS=(--load-format presharded
        --model-loader-extra-config '{"presharded_path": "/presharded/target", "draft_presharded_path": "/presharded/draft", "max_file_bytes": 1073741824, "hash_num_threads": 4}')
fi
hicache_fail() {
    echo "QWEN38_HICACHE_ENABLE=1: $*" >&2
    echo "Set QWEN38_HICACHE_ENABLE=0 to serve without HiCache; see docs/RUNNING_QWEN38.md" >&2
    exit 1
}

HICACHE_ARGS=()
HICACHE_FLAGS=()
if [ "$HICACHE_ENABLE" != "0" ] && [ "$HICACHE_ENABLE" != "1" ]; then
    echo "QWEN38_HICACHE_ENABLE must be 0 or 1 (got '$HICACHE_ENABLE')" >&2
    exit 1
fi
if [ "$HICACHE_ENABLE" = "1" ]; then
    [ -d "$HICACHE_MOUNT" ] || hicache_fail "missing mount point $HICACHE_MOUNT"
    [ -d "$HICACHE_STORE" ] || hicache_fail "missing store $HICACHE_STORE"
    command -v findmnt >/dev/null 2>&1 || hicache_fail "findmnt is required to verify the store mount"
    HC_MOUNT_TARGET="$(findmnt -n -o TARGET -T "$HICACHE_MOUNT" 2>/dev/null || true)"
    HC_MOUNT_TYPE="$(findmnt -n -o FSTYPE -T "$HICACHE_MOUNT" 2>/dev/null || true)"
    HC_MOUNT_OPTS="$(findmnt -n -o OPTIONS -T "$HICACHE_MOUNT" 2>/dev/null || true)"
    HC_MOUNT_SOURCE="$(findmnt -n -o SOURCE -T "$HICACHE_MOUNT" 2>/dev/null || true)"
    HC_HOME_TARGET="$(findmnt -n -o TARGET -T "$HOME" 2>/dev/null || true)"
    HC_HOME_SOURCE="$(findmnt -n -o SOURCE -T "$HOME" 2>/dev/null || true)"
    HC_MOUNT_REAL="$(realpath -e "$HICACHE_MOUNT" 2>/dev/null || true)"
    HC_STORE_REAL="$(realpath -e "$HICACHE_STORE" 2>/dev/null || true)"
    [ "$HC_MOUNT_TYPE" = "ext4" ] || \
        hicache_fail "$HICACHE_MOUNT is not an ext4 mount (fstype '${HC_MOUNT_TYPE:-unknown}')"
    [ -n "$HC_MOUNT_TARGET" ] && [ "$HC_MOUNT_TARGET" = "$HC_MOUNT_REAL" ] || \
        hicache_fail "$HICACHE_MOUNT is not its own mount point (mount target '$HC_MOUNT_TARGET')"
    [ "$HC_MOUNT_TARGET" != "/" ] || hicache_fail "the store mount is the root filesystem"
    [ "$HC_MOUNT_TARGET" != "$HC_HOME_TARGET" ] || \
        hicache_fail "the store mount is the same filesystem as \$HOME ($HC_HOME_TARGET)"
    [ -n "$HC_MOUNT_SOURCE" ] && [ "$HC_MOUNT_SOURCE" != "$HC_HOME_SOURCE" ] || \
        hicache_fail "the store mount shares \$HOME's backing device (${HC_MOUNT_SOURCE:-unknown})"
    case ",$HC_MOUNT_OPTS," in
        *,ro,*) hicache_fail "the store mount is read-only" ;;
    esac
    case "$HC_STORE_REAL" in
        "$HC_MOUNT_REAL"/?*) ;;
        *) hicache_fail "$HICACHE_STORE must be a strict child of the dedicated mount $HICACHE_MOUNT (not the mount root or outside the dedicated mount)" ;;
    esac
    # Validate the store's own filesystem, not just the configured parent: a
    # nested mount (foreign filesystem or same-device bind) keeps the path
    # under the approved mount while escaping its filesystem.
    HC_STORE_TARGET="$(findmnt -n -o TARGET -T "$HICACHE_STORE" 2>/dev/null || true)"
    HC_STORE_TYPE="$(findmnt -n -o FSTYPE -T "$HICACHE_STORE" 2>/dev/null || true)"
    HC_STORE_SOURCE="$(findmnt -n -o SOURCE -T "$HICACHE_STORE" 2>/dev/null || true)"
    [ -n "$HC_STORE_TARGET" ] && [ -n "$HC_STORE_TYPE" ] && [ -n "$HC_STORE_SOURCE" ] || \
        hicache_fail "cannot determine the filesystem of store $HICACHE_STORE"
    [ "$HC_STORE_TARGET" = "$HC_MOUNT_TARGET" ] || \
        hicache_fail "store $HICACHE_STORE is on a nested mount '$HC_STORE_TARGET', not the dedicated mount '$HC_MOUNT_TARGET'"
    [ "$HC_STORE_TYPE" = "$HC_MOUNT_TYPE" ] || \
        hicache_fail "store $HICACHE_STORE is on fstype '$HC_STORE_TYPE', not the dedicated mount's '$HC_MOUNT_TYPE'"
    [ "$HC_STORE_SOURCE" = "$HC_MOUNT_SOURCE" ] || \
        hicache_fail "store $HICACHE_STORE is backed by '$HC_STORE_SOURCE', not the dedicated mount's '$HC_MOUNT_SOURCE'"
    [ -w "$HICACHE_STORE" ] || hicache_fail "store $HICACHE_STORE is not writable"
    HICACHE_ARGS=(
        -v "$HC_STORE_REAL:/storage"
        -e SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/storage
        -e "SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=$HICACHE_FILE_MAX_SIZE"
        -e "SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE=$HICACHE_MIN_FREE_SPACE"
        -e "SGLANG_HICACHE_FILE_BACKEND_EVICTION_RATIO=$HICACHE_EVICTION_RATIO"
        -e "SGLANG_HICACHE_STAGING_BUDGET_BYTES=$HICACHE_STAGING_BUDGET_BYTES"
    )
    HICACHE_FLAGS=(
        --enable-hierarchical-cache
        --hicache-host-memory-mode buffer_only
        --hicache-storage-backend file
        --hicache-write-policy write_through
        --hicache-size "$HICACHE_HOST_SIZE"
        --hicache-ratio "$HICACHE_HOST_RATIO"
        --enable-metrics
    )
fi

# Extra `docker run` arguments (word-split), e.g. -e VAR=1 for engine env knobs.
read -r -a DOCKER_ARGS <<< "${SGLANG_DOCKER_ARGS:-}"

# Optional command prefix inside the container (word-split), e.g. wrap the
# server in a profiler: SGLANG_COMMAND_PREFIX="rocprofv3 --kernel-trace ..." 
read -r -a COMMAND_PREFIX <<< "${SGLANG_COMMAND_PREFIX:-}"

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "Note: removing existing container '$NAME'." >&2
    docker rm -f "$NAME" >/dev/null
fi

set -x

# Run the container in the foreground without exec: systemd sends SIGTERM to
# this script on stop, and the trap forwards it to `docker run`, which proxies
# it to the server for the same graceful shutdown `exec docker run` gave via
# the client's signal proxying. SGLang's launcher exits 0 even when a scheduler
# child segfaulted (it logs "crashed with exit code" and does SIGQUIT cleanup),
# which made Restart=on-failure never fire — so scan the container log for
# that marker and exit nonzero on a crash; a deliberate stop has no marker and
# still exits as success.
docker run --name "$NAME" \
    --device=/dev/kfd --device=/dev/dri \
    --ipc=host --network=host \
    --security-opt seccomp=unconfined \
    -v "$MODEL_DIR:/models/qwen38:ro" \
    -v "$PLE_DIR:/ple" \
    -v "$HF_CACHE:/root/.cache/huggingface" \
    -v "$TUNABLE_DIR:/root/.tunableop" \
    -v "$SGL_CACHE_DIR:/root/.cache/sglang" \
    "${MOE_ARGS[@]}" \
    "${TEMPLATE_ARGS[@]}" \
    "${PRESHARDED_ARGS[@]}" \
    "${HICACHE_ARGS[@]}" \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e PYTORCH_TUNABLEOP_TUNING="$TUNABLEOP_TUNING" \
    -e PYTORCH_CUDA_ALLOC_CONF="$ALLOC_CONF" \
    -e SGLANG_FORCE_NATIVE_LAYERNORM=1 \
    -e SGLANG_USE_AITER=0 \
    -e SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK=1 \
    -e SGLANG_HOST_PARKED_PARAMS="$HOST_PARKED_PARAMS" \
    -e SGLANG_PREFILL_HEARTBEAT="${SGLANG_PREFILL_HEARTBEAT:-1}" \
    "${STRICT_THINKING_ARGS[@]}" \
    "${DOCKER_ARGS[@]}" \
    "$IMAGE" \
    "${COMMAND_PREFIX[@]}" \
    python3 -m sglang.launch_server \
        --model-path /models/qwen38 \
        --served-model-name "$SERVED_NAME" \
        --host 0.0.0.0 --port "$PORT" \
        --ple-offload-embedding \
        --ple-offload-backend file \
        --ple-offload-dir /ple \
        --mem-fraction-static "$MEM_FRAC" \
        --context-length "$CONTEXT" \
        --kv-cache-dtype "$KV_DTYPE" \
        --max-total-tokens "$MAX_TOTAL_TOKENS" \
        --json-model-override-args "$MODEL_OVERRIDE" \
        --attention-backend triton \
        --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS" \
        --max-running-requests "$MAX_RUNNING_REQUESTS" \
        --max-mamba-cache-size "$MAMBA_CACHE_SIZE" \
        --mamba-ssm-dtype bfloat16 \
        --reasoning-parser qwen3 \
        --tool-call-parser qwen3_coder \
        "${STRICT_THINKING_FLAGS[@]}" \
        "${TEMPLATE_KWARGS[@]}" \
        "${PRESHARDED_FLAGS[@]}" \
        "${HICACHE_FLAGS[@]}" \
        "$@" &
RUN_PID=$!
STOP_REQUESTED=0
# A backgrounded `docker run` client does not reliably proxy signals, so stop
# the container directly through the daemon (SIGTERM to the server, then the
# 90 s grace; TimeoutStopSec=120 leaves the rest of the budget to the unit).
trap 'STOP_REQUESTED=1; docker stop -t 90 "$NAME" >/dev/null 2>&1 || true' TERM INT
RUN_RC=0
wait "$RUN_PID" || RUN_RC=$?
# After a forwarded stop signal, docker is still shutting the container down;
# reap it before reading the log.
wait "$RUN_PID" 2>/dev/null || RUN_RC=$?
if [ "$STOP_REQUESTED" = 1 ]; then
    # Deliberate stop: report success regardless of the signal exit code, so
    # Restart=on-failure does not undo the stop.
    exit 0
fi
if docker logs "$NAME" 2>&1 | grep -q "crashed with exit code"; then
    echo "scheduler crash detected in container log; exiting nonzero so systemd restarts" >&2
    exit 1
fi
exit "$RUN_RC"
