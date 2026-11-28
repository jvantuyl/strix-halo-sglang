# 64. Allow plain decode with fsched

Deployed in release 65; production keeps NEXTN enabled. Select `--schedule-policy fsched` with
**no speculative algorithm or draft arguments** for the plain arm. There
is no new mode switch: the scheduler uses its resolved speculation mode.
The production 3/1/4 guard still applies when speculation is enabled,
and cap 12, overlap, 2,048-position mixed chunks, interval zero and the
native-prefix restrictions remain mandatory in both modes. Nothing changes
the launcher defaults or how non-fsched schedulers run.

Ordinary generation commits one token per active row per target forward.
For planning and provisional billing we estimate seconds per plain forward
from `1 / per_stream_decode_tps`, not the NEXTN acceptance estimate. The
initial estimates come from the warm plain-graphs pass of the [historical
DERISKED A/B](../docs/RUNNING_QWEN38.md#speculative-decoding-mtp):
15.76/9.24/7.91/6.45 tok/s per stream at 1/4/8/16 streams (interpolate
through 12; the 16-stream observation does not raise the cap). These are
starting estimates, **not measured device times on current production**.
Both modes retain the existing estimates for prefill and one-position
mixed tails. Completed stream events still correct estimated service;
attribution *within* a mixed forward is an estimate. No change to the
service split, packing, allocator, native target/draft execution or results.

Patch 57 copies the shared [runtime](fsched/runtime.py). Patch 64
[wires the resolved mode](patch_fsched_mtp_off.py) into it after the
existing patches. The [CPU regression](../tests/check_fsched_mtp_off.py)
exercises the installed startup method, planner, accounting and outstanding
event correction; GPU behavior is a separate gate in the
[maintenance A/B](../bench/mtp-on-off-baseline-plan.md).
