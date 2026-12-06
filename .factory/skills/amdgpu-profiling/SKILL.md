---
name: amdgpu-profiling
description: Diagnose AMDGPU utilization dips during existing workloads with bounded, read-only GPU, Linux memory, and scheduler observations; use kernel tracing only in an authorized private or maintenance run.
---

# AMDGPU profiling

## Passive capture

Start a [short host capture](capture.md) as soon as the symptom occurs during
natural activity. Don't wait to design a benchmark or generate a request.
Use the host's AMDGPU sysfs and `/proc`, with the intended device explicitly
selected. Take about 20 seconds of samples at 200 ms spacing, timestamped in
UTC and on the host monotonic clock. Record GPU busy, active GFX and memory
clock levels, `pswpin`, `pswpout`, `pgmajfault`, reclaim counters, and
cumulative memory PSI. If you already know the scheduler's host PID or
cgroup v2 directory and can read it, record its fault counters in the same
window. Missing or unreadable counters are unavailable, not zero.

Passive means no requests (including `/health`, which can trigger inference
on some builds), restarts, config changes, cache flushes, clock writes,
profiler attach, or privilege changes. Keep captures local and retain only
allowlisted numerical telemetry and time fields, not raw logs or per-client
data. Prefer sysfs first; use AMDGPU Top as an optional cross-check, with
performance-counter polling off when comparing with the passive baseline.

## Align GPU and scheduler evidence

Use the capture bounds to select existing scheduler journal reports for the
same interval. Export only report kind, timestamp, and allowlisted numbers:
new/cached tokens, prefill and decode rows or positions when reported, and
running/queued counts. Existing aggregate snapshots from the documented
[`/v1/loads` census](../../../patches/71-request-census.md) are an alternative;
don't make new requests for this capture. If neither exists, report the
scheduler evidence as unavailable.

Use monotonic times to compare intervals on the same host and boot, and UTC
to join sources that only report wall time. Check for clock steps, sampling
gaps, and journal ingestion delay. Compare intervals between prefill, decode,
and mixed reports with the GPU series, allowing for sampling resolution and
report delay. A scheduler report is not a GPU submission, a completed kernel,
or a fence. Decode reports can aggregate multiple iterations. A recurring
cadence supports an association, not a one-report-to-one-dip mapping. Label
overlapping versus independent captures explicitly; never overlay separate
windows as though they shared an origin.

## Interpretation

- Compare **deltas** of cumulative counters across consecutive valid samples
  using the actual elapsed time. Swap counts are in pages; PSI `total` is in
  microseconds. Reclaim counters can overlap; don't add categories together.
  Discard intervals spanning resets or process/cgroup replacement. GPU busy
  is a device-wide driver gauge with its own averaging window; 200 ms reads
  can alias or miss short stalls and cannot identify kernels or clients.
- **Paging hypothesis:** look for swap-in or major fault bursts around dips
  versus matched busy spans. Check scheduler/cgroup deltas for localization,
  and PSI, reclaim, and swap-out separately for contemporaneous pressure.
  `pswpin` is host swap traffic; `pgmajfault` can also include file-backed
  misses. Swap-in can occur without fresh swap-out or reclaim. A host-only
  increase does not prove the scheduler faulted or waited. If valid same-window
  counters repeatedly stay flat through dips, those dips do not support the
  measured paging explanation; consider scheduling, host work, or GPU work
  mix. Compare `MemAvailable` to `MemFree`: cached memory can be reclaimable,
  and low free memory alone doesn't establish pressure.
- **Clock/thermal hypothesis:** compare clock levels across high-busy spans
  and troughs. A clock gauge dropping with busy may simply reflect lower
  demand. A sustained drop under comparable load warrants checking readable
  temperature, throttle status and power limits before claiming thermal
  throttling. Unavailable sensors aren't evidence for or against throttling.
- **Subsystem attribution:** GPU busy, host VM traffic and scheduler cadence
  do not identify a cache path. For example, without same-window HiCache
  counters, make no claim about HiCache restores, misses, or stalls.

## Full kernel traces

Use the [bundled `rocprofv3` runbook](../../../docs/RUNNING_QWEN38.md#opt-in-kernel-profiling-bundled-rocprofv3)
when per-kernel timing is needed. Wrap the launch with `SGLANG_COMMAND_PREFIX`
and the matching in-image profiler, not an arbitrary host ROCm installation.
Run only in an authorized private instance or maintenance window, with bounded
work, a private output directory, enough disk space, and an agreed drain/trace
flush plan. Compare with an unprofiled control because tracing changes timing.
Never attach to or restart a live production service by default.

## Worked example

**Illustrative, rounded values:** In one capture, GPU busy repeatedly peaked
near 99% and dipped into the low 80s while mixed reports were about 4.6 seconds
apart. Some troughs coincided with host swap-in and major-fault bursts, with
no corresponding rise in swap-out or reclaim. A separate AMDGPU Top window
showed a similar utilization range, not the same events. This supports
checking both the mixed-work cadence and page-in latency; it doesn't establish
that either caused the dips, that the scheduler incurred the host faults, or
that a particular cache was involved. Compare scheduler/cgroup deltas and look
for similar dips in matched intervals without page-ins.
