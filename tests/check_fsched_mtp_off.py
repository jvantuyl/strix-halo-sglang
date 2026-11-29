"""Exercise the replayed scheduler's actual startup guard and mode accounting on CPU."""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from check_fsched_server import Req, batch

root = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else Path("/sgl-workspace/sglang")
managers = root / "python/sglang/srt/managers"
sys.path.insert(0, str(managers))
import fsched


def init_policy():
    src = managers / "scheduler.py"
    module = ast.parse(src.read_text())
    cls = next(n for n in module.body
               if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    method = next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "init_schedule_policy")
    # Patch 66 makes the trial profile's HiCache arm read the installed
    # host-memory mode and the audited model/spec configuration. Carry its
    # module-level predicate into this namespace; the production tree has
    # none, and the default memory namespace keeps the guard closed.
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


def boot(algo, steps=3, topk=1, draft=4, **overrides):
    options = dict(schedule_policy="fsched", enable_overlap=True, is_generation=True,
                   is_mixed_chunk=True, chunked_prefill_size=2048, max_running_requests=12,
                   prefill_decode_interval=0, enable_priority_scheduling=False, enable_lora=False,
                   enable_hierarchical_cache=False, enable_hisparse=False, dllm_config=None,
                   enable_pdmux=False, tree_cache=NS(disable=False), page_size=64,
                   model_config=NS(hf_config=NS(architectures=["Qwen4ExpForConditionalGeneration"])),
                   draft_worker=None,
                   schedule_low_priority_values_first=False,
                   spec_algorithm=NS(is_eagle=lambda: algo == "NEXTN", is_none=lambda: algo is None))
    options.update(overrides)
    s = NS(**options)
    spec = NS(speculative_num_steps=steps, speculative_eagle_topk=topk, speculative_num_draft_tokens=draft)
    with patch.dict(sys.modules, {"sglang.srt.managers.fsched": fsched,
                                  "sglang.srt.runtime_context": NS(mamba_checkpoint_grid=lambda p: p)}), \
         patch.dict(INIT.__globals__, get_spec=lambda: spec):
        INIT(s)
    return s.fsched


class MtpOff(unittest.TestCase):
    def test_startup(self):
        self.assertIsNotNone(boot(None, None, None, None))
        self.assertIsNotNone(boot("NEXTN"))
        self.assertIsNone(boot(None, schedule_policy="shortest-prefill-first"))

    def test_other_modes_and_limits_stay_guarded(self):
        for args in [("NGRAM",), ("NEXTN", 2, 1, 4), ("NEXTN", 3, 2, 4), ("NEXTN", 3, 1, 3)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                boot(*args)
        for algo in [None, "NEXTN"]:
            for kw in [dict(enable_overlap=False), dict(max_running_requests=13),
                       dict(is_mixed_chunk=False), dict(tree_cache=NS(disable=True)),
                       dict(enable_hierarchical_cache=True)]:
                with self.subTest(algo=algo, kw=kw), self.assertRaises(ValueError):
                    boot(algo, **kw)

    def test_hicache_trial_needs_the_audited_nextn_configuration(self):
        if "_fsched_hicache_trial_allowed" not in INIT.__globals__:
            self.skipTest("production profile has no trial HiCache exception")
        # The buffer-only file exception must not reopen plain decode: the
        # lifecycle was only qualified for real NEXTN with the exact target.
        with patch.object(MEMORY, "hicache_host_memory_mode", "buffer_only"), \
             patch.object(MEMORY, "hicache_storage_backend", "file"):
            with self.assertRaises(ValueError):
                boot(None, enable_hierarchical_cache=True)

    def test_pure_generation_is_one_step_not_a_verify(self):
        plain, nextn = boot(None), boot("NEXTN")
        for n in range(1, 13):
            gen = [Req([i]) for i in range(n)]
            b = batch({}, gen)
            b.extend_lens = b.decoding_reqs = None  # native pure decode
            p, s = plain.snapshot(b), nextn.snapshot(b)
            self.assertEqual(p[-1][1:], ("generation", 0, n))
            self.assertEqual(p[5], 1.)
            self.assertAlmostEqual(s[0], fsched.cost(0, n)[1])
            self.assertLess(p[0], s[0])
            if n in (1, 4, 8):
                self.assertAlmostEqual(p[0], 1 / {1:15.76, 4:9.24, 8:7.91}[n])

    def test_planner_prices_the_selected_generation_mode(self):
        # Same debt and physical shape: within a verify-sized switching band
        # but outside a single-token one. Check the real path from startup.
        for algo, expected in [(None, "generation"), ("NEXTN", "mixed")]:
            s = boot(algo)
            s.debt = .03
            self.assertEqual(s.plan([Req(range(244))], None, [Req([9])], 11)[0], expected)

    def test_three_modes_and_overlapping_correction(self):
        for algo in [None, "NEXTN"]:
            s = boot(algo)
            p, g = Req(range(244)), Req([9])
            def plan(debt):
                s.debt = debt
                return s.plan([p], None, [g], 11)[0]
            self.assertEqual([plan(d) for d in (-1, 0, 1)], ["prefill", "mixed", "generation"])
            plan(0)
            e = s.snapshot(batch({p:128}, [g]))
            self.assertEqual(e[-1], ("mixed", "mixed", 128, 1))
            self.assertAlmostEqual(sum(e[4].values()), 1.)
            # Allocator can run pure prefill instead; correct the old GPU event
            # after the next forward without paying the mixed row twice.
            pre = s.snapshot(batch({p:128}, []))
            s.apply(e, .5 - e[0], correction=True)
            self.assertAlmostEqual(s.debt, .5*(1/3-e[5]) + pre[0]/3)
            self.assertEqual(fsched.account(g).last_paid, e[1])


if __name__ == "__main__":
    unittest.main()
