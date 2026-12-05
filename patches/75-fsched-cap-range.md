# 75. Let fsched run at any request cap from 2 to 12

Production runs fsched pinned to `--max-running-requests 12` because patch
57's startup gate demanded exactly that. The long-generation saturation
tail that exhausts prefill allocation (patch 74) shrinks at a lower cap, so
this patch relaxes the gate to the whole range the pin's hardware data
covers: **2 through 12 inclusive**. Anything above 12 stays rejected because
the recorded cost curves end at 12 generation rows and the CUDA decode
graphs are captured only up to bs 12; an unset cap (the server default
`None`) also stays rejected, keeping the flag explicit under fsched.

Every load-bearing `12` was audited:

* **Startup gate** (`patch_fsched_scheduler.py`, as amended here): the
  `self.max_running_requests == 12` term becomes
  `self.max_running_requests in range(2, 13)`; the error message now reads
  `cap 2..12`. All other conditions (overlap, NEXTN 3/1/4 or plain decode
  per patch 64, 2048 mixed chunks, interval 0, TP/PP/DP=1, native prefix
  cache, no priority scheduling/LoRA/preemption, the patch 66 trial HiCache
  exception) are unchanged, in both build profiles.
* **Cost curves** (`fsched/runtime.py` `cost`): the prefill curve is a
  function of positions only; the generation curve interpolates between the
  recorded anchors (1, 4, 8, 12) rows, so any generation width a cap-2..12
  server can produce is priced by the same calibration. `CAP = 12` remains
  the **calibration ceiling** and `cost` still refuses `g > 12`; it is no
  longer the running cap. The 2.7 s verify bound and `position_limit` are
  cap-independent (a round's positions depend on the generation rows
  present, never on the cap constant).
* **Admission clamp** (`Round.slots`): was `min(slots, 12 - gen)`; now
  `min(slots, cap - gen)` with the cap passed from the scheduler. At cap 12
  this is byte-identical; at cap 8 the FIFO eligibility window cannot
  propose more prefill rows than the cap leaves free.
* **Skip guard** (the "0.5 service-second or 12-dispatch skip guard"): the
  `12` is *dispatches across a full cohort rotation* — at cap 12, twelve
  consecutive dispatches could each have paid one of the twelve rows. The
  faithful parameterization is **N-dispatch where N is the actual cap**
  (`skips >= cap`, and the edge-owner tiebreak likewise), preserving the
  per-row semantics: a guard fires once a request has been skipped through
  one full rotation of the cohort it competes in. At cap 12, unchanged.
* **CUDA decode graphs**: captured for bs 1,2,3,4,5,6,7,8,10,12, so every
  cap in 2..12 is graph-covered. A cap below 12 simply leaves some captured
  graphs unused — `--cuda-graph-max-bs-decode 12` captures a superset and
  the server picks the graph for the actual batch size, so no flag change is
  needed and none is made.
* **Mamba cache**: `--max-mamba-cache-size` is sized by the launcher as
  5 slots per request from `QWEN38_MAX_RUNNING_REQUESTS` (see
  `start-qwen38.sh`), so a lower cap automatically shrinks the GDN state
  pool; the fsched side holds no second assumption about it.

The `FairScheduler` constructor now takes `cap` (default 12), validates
`2 <= cap <= 12` itself, and threads it to every `Round`; direct `Round`
users keep the default. No scheduler flag, pool, context, protocol or
cache setting changes, and cap 12 behavior is bit-for-bit the previous
behavior (covered by the unchanged `tests/check_fsched_server.py` and
`tests/check_fsched_mtp_off.py` suites).

Implementation: [anchored patch](patch_fsched_cap_range.py) (rewrites the
gate region installed by patches 57/64 — the repo's convention is to
evolve patched regions through later numbered scripts, as patch 64 did),
[amended runtime module](fsched/runtime.py), CPU checks
[check_fsched_cap_range.py](../tests/check_fsched_cap_range.py).
Cap-8 validation used the CPU simulator
([the fsched sim tooling](../bench/2026-11-26-fsched-sim.md)) with its
`Config(cap=8)`.
