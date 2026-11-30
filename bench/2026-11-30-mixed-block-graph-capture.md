# Mixed-block prefill graph capture (no-go, narrow segment only)

**Outcome: no full mixed replay on the tested configuration.** On the
validated fixed NEXTN Qwen control, a matched pure `1 x 1856` prefill and a
matched mixed `1 x 1856 + 4 x 1` prefill were both measured as single eager
model forwards. The mixed forward exists as `ForwardMode.MIXED` and is
rewritten to EXTEND inside the eager runner; no prefill graph runner is
built in the eager control, and the captured verify graph is decode-shaped
and cannot run it. With mixed chunking on, the startup guard rejects `full`
before any full mixed replay and explicitly requires `breakable`
(`Mixed chunk prefill requires the breakable prefill CUDA graph backend`).
The guard admits the segmented `breakable` backend, but it was not attempted,
so its compatibility on the tested gfx1151/Qwen stack remains unestablished.
The trial contract was not to force an incompatible piecewise mode, not to
exclude piecewise capture outright.

After the real mixed forward returned, one fixed-width projection from that
forward (a full-attention `o_proj`, `1860 x 6144`) was captured and replayed
in isolation. Replays with changed tensor values, not fresh request state,
were bit-identical to eager. The projection took 1.737 ms eager versus
2.028 ms with replay and copy-in, or 2.143 ms with replay, copy-in and an
output clone, against a ~2.28 s eager mixed forward. No serving change, flag
or model edit was made; eager remains the default and no later stretch is
admitted.

## Identities and scope

- Fixed control source: `59a13ee15e5e686008bb6ea87e64a2a365c6f801`
  (validated core recorded by `4c5a392beb1e0f7e0223de4e3a947b6698edbc1f`).
- Immutable trial image used for every arm:
  `sha256:b4a18a5a1f1b97a7b06e3617b81f517b75224b8b5eb99a95024c2df2e3a2a84b`
  (tag `strix-halo-sglang:hicache-trial-096666194bb9-census`), upstream pin
  `70b5b03e78612c94f86ac98eb4d2d8d19ceda738`. No rebuild: both arms are
  startup flags on the same image.
- Two arms, serial, each in a fresh `--rm` container: `--network none`,
  loopback only on `127.0.0.1:18038`, no published port, read-only
  model/PLE/presharded/QSA assets, unique writable store and cache, full
  524,288-token device pool, `--max-running-requests 12`, context 262,144,
  BF16 Mamba 60, `fsched`, chunk 2048, `--enable-mixed-chunk`,
  `--prefill-decode-interval 0`, EAGLE 3/1/4, file HiCache
  (`buffer_only`, `write_through`, ratio 0.003, 256 MiB cap), metrics on.
  The control arm additionally ran `--cuda-graph-max-bs-decode 12`.
- Control arm startup readback: `cuda_graph_config.decode.backend=full`,
  `bs=[1,2,3,4,5,6,7,8,10,12]`; `cuda_graph_config.prefill.backend=disabled`
  with the scheduler's log line
  `Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled'`;
  target verify graph `0.75 GB / 5.78 s`, draft decode graph
  `0.14 GB / 2.17 s`, `graph_gb` 0.753 in `/v1/loads`.
- Host floors held at every sample: minimum `MemAvailable` 17.18 GiB against
  the 10 GiB reserve; peak VRAM 91.92 GiB, 4.08 GiB free against the 2 GiB
  reserve; `/var` stayed at or above 4.9 GB free against the 4 GiB floor.
- After each arm the container was removed, the host sampler was stopped,
  `kfd_pids` was empty and VRAM read back at 303,775,744 B used /
  102,775,439,360 B free. Only regenerable task-owned store payloads were
  deleted.

## Workload and realized shapes

One private loopback client, deterministic requests (`temperature 0`,
`sampling_seed 1234`, `ignore_eos`, unique `cache_salt`, random token IDs
from a fixed seed so the prefix cache is cold; every arm reported
`#cached-token: 0`).

- Pure arm: server idle before each of three requests of 1,856 prompt tokens,
  `max_new_tokens=1`.
- Mixed arm: the same three requests, each preceded by `wait_idle`, then
  exactly four peer requests (64-token prompts, 200 tokens each) confirmed
  decoding, and only then the 1,856-token prefill. A fourth matched mixed
  request in the same setup carried the segment trigger.

Realized scheduler lines (control arm):

```text
Prefill batch, #new-seq: 1, #new-token: 1856, #cached-token: 0, ... mamba usage: 0.00,
  ... #generation-req: 0, ... cuda graph: False
Mixed batch, prefill rows/positions: 1/1856, decode rows/positions: 4/4,
  total positions: 1860, ... mamba usage: 0.27, ... #generation-req: 4,
  ... cuda graph: False
```

The scratch forward probe recorded the exact batch tensors behind those
lines. It measured host wall time around `ModelRunner._forward_raw` and
synchronized the device after the call before stopping the timer:

| arm | mode | `extend_seq_lens_cpu` | `extend_prefix_lens_cpu` | `num_tokens` | `can_run_graph` |
|---|---|---|---|---:|---|
| pure | EXTEND | `[1856]` | `[0]` | 1856 | false |
| mixed | MIXED | `[1856, 1, 1, 1, 1]` | `[0, 72, 73, 69, 75]` | 1860 | false |

No target-mode DECODE forward appears in the run: peer decoding is served by
the captured TARGET_VERIFY graph (24/24 sampled forwards reported
`can_run_graph=true`, `num_tokens_per_req=4`). The mixed forward is one
whole-model forward covering all 1,860 positions.

## Matched forward timings (eager, same control)

| arm | forward ms, measured | request seconds |
|---|---|---|
| pure EXTEND 1856 | 2336.4, 2358.5, 2360.6 | 2.5505, 2.5746, 2.6687 |
| mixed MIXED 1860 (4 decode rows) | 2274.3, 2279.2, 2283.3 | 3.3365, 3.3921, 4.1932 |
| mixed trigger (same shape) | 2274.5 | 3.5360 |

The synchronized host wall timings for the mixed forwards were 53–87 ms
lower than those for the pure forwards. The arms ran pure first, then mixed
on one boot, so warm-up drift could explain the gap. Both measured forwards
were eager; these timings do not establish a speedup from mixed batching
or for the workload. Mixed request latency is not like-for-like either: it
includes launching and waiting for the four peers.

## Why there is no supported whole-forward mixed capture

- `ModelRunner._forward_raw` only takes the capture runner when
  `forward_mode.is_cuda_graph()` (decode, target verify, idle,
  DLLM_EXTEND). `ForwardMode.MIXED` is extend-shaped, so with the prefill
  backend resolved to `disabled` it enters `EagerRunner.execute`, which
  rewrites MIXED to EXTEND for non-NPU devices. The probe sees exactly that:
  `is_cuda_graph_mode=False`, a 5-request INT32 batch, one EXTEND forward.
- The captured target-verify graph is `num_tokens_per_req=4` and sized by
  decode batch, with no prefill `qo_indptr`/prefix-cache write path, no
  29,760-row PLE gather and no Mamba prefill checkpoints. It cannot express
  the mixed batch.
- Full prefill capture with mixed chunking enabled is rejected at startup.
  The `fullcg` arm (`--cuda-graph-backend-prefill full`,
  `--cuda-graph-bs-prefill 1860 2048 992`,
  `--cuda-graph-max-bs-prefill 12`) reached

  ```text
  Capture target prefill CUDA graph begin. backend=full, num_tokens=[992, 1860, 2048], avail mem=4.98 GB
  AssertionError: Mixed chunk prefill requires the breakable prefill CUDA graph backend; got 'full'.
  ```

  at `prefill_cuda_graph_runner.py:292`, after model and GQA resolution, so
  the mixed-chunk guard is the first hard gate and not a size or memory
  failure. No full mixed replay completed. The container exited 137 because
  the scheduler's own `kill_process_tree` ran after the child failed;
  teardown and VRAM readback were clean.
- The guard admits `breakable`, whose module docstring describes "segmented
  capture ... replays it with live batch metadata; ... attention metadata and
  the LM-head/logits tail outside the captured body", and the runner
  recomputes forward metadata for replay. Default selection in
  `default_prefill_backend` and HIP's auto-disable of `tc_piecewise` do not
  establish whether explicitly selecting `breakable` works on HIP. No
  `breakable` arm was attempted, so compatibility on this gfx1151/Qwen
  stack was not established.
- Turning mixed chunking off would remove the schedule under test: the
  scheduler would no longer merge a prefill chunk with decoding requests, so
  there would be no mixed forward to capture. The mission's normal recurrent,
  QSA, storage and scheduler behavior is kept.
- Even a breakable-style capture would have to arbitrate per-forward host
  planning that the mixed forward performs: QSA prefill MQA inputs and the
  kernel launch bound from host extend lengths (patch 41), extend metadata
  rebuilt per forward (`qo_indptr`, `max_extend_len`), Mamba ping-pong
  checkpoint planning and its preservation across the mixed merge (patch 56),
  and the per-layer PLE CPU gather with hotset selection
  (`PLE: 29760/29760 rows`). Each is a full-model seam, not a narrow one.

## Narrow segment: the one real capture that works

The probe took a real fixed-width module call from the measured mixed
forward and, after that forward returned, captured the projection in
isolation on a side stream (`torch.cuda.CUDAGraph`):

- Module: `model.layers.3.o_proj`, class `RowParallelLinear` (full-attention
  decoder layer), input `[1860, 6144]` bf16, output structure `tuple`.
- Capture: 3 eager warmup iterations, then capture; replay 2 and 3 used
  different input tensor values (`replay_inputs_differ=true`), not fresh
  request state, and returned outputs bit-identical to eager
  (`max_abs_diff = 0.0` on both).
- Timings at that shape: eager 1.737 ms; replay only 1.628 ms (-6.3%,
  launch-overhead amortization); replay + copy-in 2.028 ms (+16.7%);
  replay + copy-in + output clone 2.143 ms (+23.4%); replay + copy-in
  was 0.291 ms slower than eager.
- Share: 1.74 ms is 0.08% of the ~2.28 s mixed forward. The isolated replay
  with copies was slower than eager; no forward or workload speedup was
  measured. Avoiding the measured input copy by having the producing
  attention layer write directly into the graph's static input buffer would
  require a buffer-binding change beyond this narrow seam.

A first calibration run was discarded: its "mixed" batch held 11 decoders
(1,867 positions) and the segment fired at a 122-row warmup forward. The
numbers above come from the corrected run where the scheduler log and probe
both show `1/1856` prefill plus `4/4` decode rows.

## Not run

- No captured mixed forward exists, so there is no graph-vs-eager mixed
  forward comparison, no captured-vs-eager output parity over multiple
  mixed requests, and no changed-request-state check through a mixed replay.
- No `breakable` arm was attempted, and its compatibility on this
  gfx1151/Qwen stack remains unknown. No mixed-chunk-disabled arm was run
  (it removes the mixed schedule rather than capturing it).
- The segment result is one module at one shape, one shot. It was not swept
  across layers or shapes and was not integrated into any serving path.
- No route-level or storage-prefetch measurement under a captured path.
  Storage ran eager: the file backend wrote 27 entries / 187,920,432 B
  (cap 268,435,456 B), staging pinned 81,649,680 B, and the store was then
  cleared as task-owned scratch after recording those counts.

## Consequences

- The serving default stays eager for mixed prefill, unchanged. No flag,
  patch, Dockerfile step or deployment file was added.
- The only graph-captured paths observed in the control remain draft decode
  and target verify, both already validated.
- The startup guard rules out `full` with mixed chunking on the tested
  image, not `breakable`. Any future whole-forward attempt would need to
  establish backend compatibility on this stack and account for QSA
  metadata, PLE gather and Mamba checkpoint planning. The isolated
  projection result does not justify advancing to another stretch.
