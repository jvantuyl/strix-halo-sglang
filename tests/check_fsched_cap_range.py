"""Patch 75 checks: fsched accepts cap 2..12 and parameterizes cap use."""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from check_fsched_server import Req

root = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else Path("/sgl-workspace/sglang")
managers = root / "python/sglang/srt/managers"
sys.path.insert(0, str(managers))
import fsched


def init_policy():
    # Same extraction as check_fsched_mtp_off: the trial profile's HiCache
    # helper is carried along when present; the production tree has none.
    src = managers / "scheduler.py"
    module = ast.parse(src.read_text())
    cls = next(n for n in module.body
               if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    method = next(f for f in cls.body if isinstance(f, ast.FunctionDef)
                  and f.name == "init_schedule_policy")
    helpers = [n for n in module.body if isinstance(n, ast.FunctionDef)
               and n.name == "_fsched_hicache_trial_allowed"]
    get_memory = lambda: MEMORY
    ns = dict(SchedulePolicy=Mock(), get_memory=get_memory,
              SpeculativeAlgorithm=NS(EAGLE=object()),
              get_parallel=lambda: NS(tp_size=1, pp_size=1, dp_size=1),
              get_disagg=lambda: NS(disaggregation_mode="null"),
              get_schedule=lambda: NS(enable_prefill_delayer=False),
              RecentPrefillBatchSizeTracker=Mock(), NewTokenRatioTracker=Mock(),
              envs=NS(SGLANG_PREFILL_DELAYER_MAX_PREFILL_BS_WINDOW_SIZE=Mock()))
    exec(compile(ast.Module(body=[method] + helpers, type_ignores=[]), str(src), "exec"), ns)
    return ns[method.name]


MEMORY = NS(hicache_host_memory_mode="page_first", hicache_storage_backend=None)

INIT = init_policy()


def boot(cap=12, **overrides):
    options = dict(schedule_policy="fsched", enable_overlap=True, is_generation=True,
                   is_mixed_chunk=True, chunked_prefill_size=2048, max_running_requests=cap,
                   prefill_decode_interval=0, enable_priority_scheduling=False, enable_lora=False,
                   enable_hierarchical_cache=False, enable_hisparse=False, dllm_config=None,
                   enable_pdmux=False, tree_cache=NS(disable=False), page_size=64,
                   model_config=NS(hf_config=NS(architectures=["Qwen4ExpForConditionalGeneration"])),
                   draft_worker=None,
                   schedule_low_priority_values_first=False,
                   spec_algorithm=NS(is_eagle=lambda: True, is_none=lambda: False))
    options.update(overrides)
    s = NS(**options)
    spec = NS(speculative_num_steps=3, speculative_eagle_topk=1, speculative_num_draft_tokens=4)
    with patch.dict(sys.modules, {"sglang.srt.managers.fsched": fsched,
                                  "sglang.srt.runtime_context": NS(mamba_checkpoint_grid=lambda p: p)}), \
         patch.dict(INIT.__globals__, get_spec=lambda: spec):
        INIT(s)
    return s.fsched


class CapRange(unittest.TestCase):
    def test_gate_accepts_the_graph_covered_range(self):
        for cap in (2, 3, 8, 11, 12):
            s = boot(cap)
            self.assertIsNotNone(s)
            self.assertEqual(s.cap, cap)

    def test_gate_rejects_out_of_range_and_unset_caps(self):
        for cap in (0, 1, 13, 20, None, "8"):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                boot(cap)

    def test_gate_keeps_rejecting_other_mismatches_at_cap_8(self):
        for kw in [dict(enable_overlap=False), dict(is_mixed_chunk=False),
                  dict(chunked_prefill_size=1024), dict(prefill_decode_interval=1),
                  dict(tree_cache=NS(disable=True))]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                boot(8, **kw)
        # A non-fsched policy never enters the gate at any cap: fsched stays
        # unselected rather than raising (the policy is opt-in).
        self.assertIsNone(boot(8, schedule_policy="shortest-prefill-first"))

    def test_scheduler_passes_cap_into_fairscheduler(self):
        self.assertEqual(boot(8).cap, 8)
        self.assertEqual(fsched.FairScheduler(64, 64).cap, 12)

    def test_fairscheduler_validates_the_range_itself(self):
        for cap in (1, 13, None):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                fsched.FairScheduler(64, 64, cap=cap)


class CapSemantics(unittest.TestCase):
    def test_slots_clamp_uses_the_actual_cap(self):
        p = Req(range(244))
        gen3 = [Req([i]) for i in range(3)]
        gen2 = [Req([i]) for i in range(2)]
        self.assertEqual(fsched.Round([p], None, gen3, 20, 64, 64, cap=8).slots, 5)
        self.assertEqual(fsched.Round([p], None, gen3, 20, 64, 64).slots, 9)
        self.assertEqual(fsched.Round([p], None, gen2, 20, 64, 64, cap=2).slots, 0)

    def test_skip_guard_scales_with_the_cap(self):
        # The skip guard fires after one full cohort rotation (cap dispatches).
        p, g = Req(range(244)), Req([777])
        fsched.account(p).skips = 8
        self.assertIs(fsched.Round([p], None, [g], 7, 64, 64, cap=8).guard, fsched.account(p))
        fsched.account(p).skips = 7
        self.assertIsNone(fsched.Round([p], None, [g], 7, 64, 64, cap=8).guard)
        # The prefill side of the guard overrides a generation-leaning debt.
        fsched.account(p).skips = 8
        self.assertNotEqual(fsched.Round([p], None, [g], 7, 64, 64, cap=8).choose(1)[0], "generation")

    def test_cap_12_semantics_are_unchanged(self):
        # Default and explicit cap 12 agree with the original constants:
        # the guard needs 12 skips, the clamp is 12 - gen rows, and plan
        # output is identical for the same inputs.
        p, g = Req(range(244)), Req([9])
        fsched.account(p).skips = 12
        self.assertIs(fsched.Round([p], None, [g], 11, 64, 64).guard, fsched.account(p))
        fsched.account(p).skips = 11
        self.assertIsNone(fsched.Round([p], None, [g], 11, 64, 64).guard)
        a, b = fsched.FairScheduler(64, 64), fsched.FairScheduler(64, 64, cap=12)
        for s in (a, b):
            s.plan([p], None, [g], 11)
        self.assertEqual(a.name, b.name)
        self.assertEqual(a.round.slots, b.round.slots)
        self.assertEqual(a.round.choose(1.5)[1:], b.round.choose(1.5)[1:])

    def test_cost_curves_cover_every_cap_subset(self):
        # The recorded generation anchors (1, 4, 8, 12) interpolate for every
        # width a cap-2..12 cohort can run, and the prefill component does
        # not depend on the generation width.
        for g in range(1, 13):
            pt, gt = fsched.cost(0, g)
            self.assertGreater(gt, 0)
        self.assertEqual(fsched.cost(128, 4)[0], fsched.cost(128, 8)[0])
        with self.assertRaises(ValueError):
            fsched.cost(0, 13)


if __name__ == "__main__":
    unittest.main()
