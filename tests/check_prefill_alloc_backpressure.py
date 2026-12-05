#!/usr/bin/env python3
"""Focused CPU checks for the prefill-allocation backpressure (patch 74).

Runs on host Python against a replayed SGLang tree (no GPU, no server):

    python3 tests/check_prefill_alloc_backpressure.py /sgl-workspace/sglang

The methods under test are extracted from the replayed source with ``ast``
and compiled against a stub namespace, so the host needs none of SGLang's
runtime dependencies. The control flow, exception kinds and requeue/abort
contracts are the real patched code; everything they touch is a fake.

Covered:

  * the real ``alloc_paged_token_slots_extend`` with a failing allocator
    raises ``PrefillAllocExhaustedError`` (a ``RuntimeError`` subclass)
    with the wanted-token diagnostics, after logging and pretty-printing;
  * the non-paged ``alloc_token_slots`` keeps its anonymous hard
    ``RuntimeError`` (decode and dLLM reuse must stay fail-loud);
  * the real ``_defer_prefill_alloc_exhausted``: new requests are requeued
    with their staged Mamba state cleaned up, admission is throttled
    (``batch_is_full``) and the running decode batch is returned untouched;
  * a chunked continuation inside the failed batch is aborted through the
    real ``abort_request`` deferred chunked-abort seam: exact-RID spec,
    503 finished_reason, this tick's ``inflight_middle_chunks`` increment
    undone, and it is *not* requeued while its batch peers are;
  * a chunk split created by the same tick is undone (``chunked_req``
    cleared, request requeued whole, no abort);
  * a continuation that was not part of the failed batch stays in place;
  * hard-error preservation: the admission site catches only
    ``PrefillAllocExhaustedError`` (no broad ``except RuntimeError``), and
    the module's anonymous raises survive in the source.
"""

from __future__ import annotations

import ast
import sys
import textwrap
import unittest
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

ROOT = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else Path("/sgl-workspace/sglang")
SRT = ROOT / "python/sglang/srt"
ALLOCATION = SRT / "mem_cache/allocation.py"
SCHEDULER = SRT / "managers/scheduler.py"
IO_STRUCT = SRT / "managers/io_struct.py"

for p in (ALLOCATION, SCHEDULER, IO_STRUCT):
    assert p.is_file(), f"patch 74 not applied or tree missing: {p}"


class LogCapture:
    def __init__(self):
        self.records = []

    def _record(self, level):
        def _log(msg, *args):
            self.records.append((level, msg % args if args else msg))
        return _log

    def __getattr__(self, level):
        return self._record(level)


def node_of(path: Path, name: str):
    tree = ast.parse(path.read_text())
    return next(
        n for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and n.name == name
    )


def class_node(path: Path, name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text())
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def function_node(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    return next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name
    )


def exec_functions(path: Path, class_name: str, names, ns: dict, out_name=None):
    cls = class_node(path, class_name)
    body = [
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    found = {n.name for n in body}
    assert found == set(names), f"{class_name}: missing {set(names) - found}"
    source = "from __future__ import annotations\n"
    source += f"class {out_name or class_name}(object):\n"
    source += textwrap.indent("\n\n".join(ast.unparse(n) for n in body), "    ")
    exec(compile(source, str(path), "exec"), ns)
    return ns[out_name or class_name]


# ---------------------------------------------------------------------------
# allocation.py: the real raise sites against fakes
# ---------------------------------------------------------------------------

def load_allocation():
    ns = {
        "logger": LogCapture(),
        "evict_from_tree_cache": lambda tc, n: None,
        "page_interleave_shard_size": lambda a: 1,
        "available_and_evictable_str": lambda tc: tc.available_and_evictable_str(),
    }
    nodes = [
        node_of(ALLOCATION, "PrefillAllocExhaustedError"),
        node_of(ALLOCATION, "alloc_paged_token_slots_extend"),
        node_of(ALLOCATION, "alloc_token_slots"),
    ]
    source = (
        "from __future__ import annotations\n"
        + "\n\n".join(ast.unparse(n) for n in nodes)
    )
    exec(compile(source, str(ALLOCATION), "exec"), ns)
    return ns


ALLOC = load_allocation()
PrefillAllocExhaustedError = ALLOC["PrefillAllocExhaustedError"]


class FailingAllocator:
    page_size = 16

    def alloc_extend(self, *a, **k):
        return None

    def alloc(self, n):
        return None


def fake_tree_cache(allocator):
    pretty = Mock()
    return NS(
        token_to_kv_pool_allocator=allocator,
        available_and_evictable_str=lambda: "available=0 evictable=0",
        pretty_print=pretty,
    ), pretty


class AllocationRaiseTest(unittest.TestCase):
    def test_paged_extend_raises_the_catchable_kind(self):
        tc, pretty = fake_tree_cache(FailingAllocator())
        with self.assertRaises(PrefillAllocExhaustedError) as ctx:
            ALLOC["alloc_paged_token_slots_extend"](
                tree_cache=tc,
                prefix_lens=[0],
                prefix_lens_cpu=[0],
                seq_lens=[8],
                seq_lens_cpu=[8],
                last_loc=[-1],
                extend_num_tokens=4096,
            )
        self.assertIsInstance(ctx.exception, RuntimeError)
        self.assertIn("Prefill out of memory", str(ctx.exception))
        self.assertIn("4096", str(ctx.exception))
        self.assertIn("available=0 evictable=0", str(ctx.exception))
        self.assertTrue(any(lvl == "error" for lvl, _ in ALLOC["logger"].records))
        pretty.assert_called_once()

    def test_non_paged_alloc_stays_a_hard_anonymous_error(self):
        tc, _ = fake_tree_cache(FailingAllocator())
        with self.assertRaises(RuntimeError) as ctx:
            ALLOC["alloc_token_slots"](tc, 128)
        self.assertNotIsInstance(
            ctx.exception, PrefillAllocExhaustedError,
            "decode/dLLM allocation must stay fail-loud",
        )
        self.assertIn("Out of memory", str(ctx.exception))

    def test_source_keeps_the_other_hard_raises(self):
        text = ALLOCATION.read_text()
        self.assertIn("raise RuntimeError(error_msg)", text)
        self.assertIn("alloc_req_slots runs out of memory", text)
        self.assertEqual(text.count("PrefillAllocExhaustedError(error_msg)"), 1)


# ---------------------------------------------------------------------------
# scheduler.py: the real handler + the real abort_request
# ---------------------------------------------------------------------------

def real_abort_req_class():
    """The pin's AbortReq with its real ``matches`` (patch 69 exact-RID)."""
    fn = function_node(class_node(IO_STRUCT, "AbortReq"), "matches")
    ns = {}
    exec(
        compile(
            "from __future__ import annotations\n" + ast.unparse(fn),
            str(IO_STRUCT), "exec",
        ),
        ns,
    )

    class AbortReq:
        def __init__(self, rid="", abort_all=False, finished_reason=None,
                     abort_message=None, weight_versions=None, exact_rids=None):
            self.rid = rid
            self.abort_all = abort_all
            self.finished_reason = finished_reason
            self.abort_message = abort_message
            self.weight_versions = weight_versions
            self.exact_rids = exact_rids

        matches = ns["matches"]

    return AbortReq


AbortReq = real_abort_req_class()


class FINISH_ABORT:
    def __init__(self, message="Aborted", status_code=None, err_type=None):
        self.message = message
        self.status_code = status_code
        self.err_type = err_type


class Idx:
    def __init__(self, v):
        self.v = v

    def unsqueeze(self, _):
        return ("unsqueeze", self.v)


class FakeReq:
    def __init__(self, rid, holds_mamba=False, inflight=0):
        self.rid = rid
        self.finished_reason = None
        self.to_finish = None
        self.priority = None
        self.inflight_middle_chunks = inflight
        self.session = None
        self.kv = NS(
            holds_mamba=holds_mamba,
            mamba_pool_idx=Idx(7) if holds_mamba else None,
            mamba_cow_src_index=Idx(1) if holds_mamba else None,
            mamba_needs_clear=holds_mamba,
            holds_kv=True,
        )

    def finished(self):
        return self.finished_reason is not None


def make_scheduler_class():
    ns = {
        "logger": LogCapture(),
        "DisaggregationMode": NS(NULL=0, PREFILL=1, DECODE=2),
        "release_kv_cache": Mock(),
        "maybe_release_metadata_buffer": Mock(),
        "prepare_abort": Mock(),
        "FINISH_ABORT": FINISH_ABORT,
        "HTTPStatus": HTTPStatus,
        "_make_abort_req": lambda req, finished_reason=None: NS(
            rid=req.rid, finished_reason=finished_reason
        ),
        "List": list,
        "Optional": object,
        "Tuple": tuple,
        "Set": set,
        "AbortReq": AbortReq,
        "CacheRequestOutcome": NS(ABORT="abort"),
        "get_parallel": lambda: NS(pp_size=1),
    }
    return exec_functions(
        SCHEDULER,
        "Scheduler",
        {"abort_request", "_defer_prefill_alloc_exhausted", "collect_inflight_reqs"},
        ns,
        out_name="SchedulerBackpressure",
    )


SchedulerBP = make_scheduler_class()


def running_batch(reqs):
    rb = NS(
        reqs=list(reqs),
        batch_is_full=False,
        is_empty=lambda: not reqs,
    )
    return rb


def scheduler(**overrides):
    runner = SchedulerBP()
    runner.chunked_req = None
    runner._pending_chunked_abort_req = None
    runner._pending_chunked_abort_spec = None
    runner.waiting_queue = []
    runner.running_batch = running_batch([])
    runner.last_batch = None
    runner.running_mbs = []
    runner.mbs = []
    runner.mm_receiver = None
    runner.disaggregation_mode = 0
    runner.dllm_config = None
    runner.grammar_manager = NS(abort_requests=Mock())
    runner.beam_coordinator = NS(retire_group=Mock())
    runner.ipc_channels = NS(send_to_tokenizer=NS(send_output=Mock()))
    runner.tree_cache = NS(finish=Mock())
    runner.req_to_token_pool = NS(mamba_allocator=NS(free=Mock()))
    runner.enable_hierarchical_cache = False
    runner.enable_unified_cache_external_linker = False
    runner._add_request_to_queue = lambda req, is_retracted=False: (
        runner.waiting_queue.append(req)
    )
    for k, v in overrides.items():
        setattr(runner, k, v)
    return runner


class DeferHandlerTest(unittest.TestCase):
    def test_new_requests_deferred_decode_batch_untouched(self):
        decode_rows = [FakeReq("d1"), FakeReq("d2")]
        rb = running_batch(decode_rows)
        a = FakeReq("a", holds_mamba=True)
        b = FakeReq("b")
        freed = []
        expected_free = a.kv.mamba_pool_idx.unsqueeze(-1)
        runner = scheduler()
        runner.req_to_token_pool.mamba_allocator.free = freed.append
        adder = NS(new_chunked_req=None, can_run_list=[a, b])

        out_batch, out_running = runner._defer_prefill_alloc_exhausted(
            RuntimeError("pool exhausted"), [a, b], adder, rb
        )

        self.assertIsNone(out_batch)
        self.assertIs(out_running, rb, "running batch must be returned as-is")
        self.assertEqual([r.rid for r in decode_rows], ["d1", "d2"])
        self.assertTrue(rb.batch_is_full, "admission must be throttled")
        self.assertEqual({r.rid for r in runner.waiting_queue}, {"a", "b"})
        # The not-added mamba cleanup ran for the holder and not for b.
        self.assertEqual(freed, [expected_free])
        self.assertIsNone(a.kv.mamba_pool_idx)
        self.assertIsNone(a.kv.mamba_cow_src_index)
        self.assertFalse(a.kv.mamba_needs_clear)
        # No abort was issued.
        self.assertIsNone(runner._pending_chunked_abort_req)
        self.assertEqual(rb.reqs, decode_rows)

    def test_continuation_in_failed_batch_aborted_exactly(self):
        cont = FakeReq("cont", inflight=2)  # 1 pre-existing + this tick's += 1
        peer = FakeReq("peer")
        rb = running_batch([FakeReq("d1")])
        runner = scheduler()
        runner.chunked_req = cont
        adder = NS(new_chunked_req=None, can_run_list=[cont, peer])

        out_batch, out_running = runner._defer_prefill_alloc_exhausted(
            PrefillAllocExhaustedError("wanted 4096"), [cont, peer], adder, rb
        )

        self.assertIsNone(out_batch)
        self.assertTrue(rb.batch_is_full)
        # Deferred chunked-abort seam armed, exact-RID spec preserved.
        self.assertIs(runner._pending_chunked_abort_req, cont)
        spec = runner._pending_chunked_abort_spec
        self.assertIsNotNone(spec)
        self.assertEqual(spec.exact_rids, ["cont"])
        self.assertTrue(spec.matches("cont"))
        self.assertFalse(spec.matches("co"))
        self.assertEqual(spec.finished_reason["status_code"],
                         HTTPStatus.SERVICE_UNAVAILABLE)
        self.assertIn("Prefill out of memory", spec.finished_reason["message"])
        # The continuation stays the chunked req until the deferred teardown.
        self.assertIs(runner.chunked_req, cont)
        # This tick's inflight increment was undone (1 pre-existing + 1 this
        # tick - 1 undo == 1).
        self.assertEqual(cont.inflight_middle_chunks, 1)
        # The continuation was NOT requeued; its peer was.
        self.assertEqual([r.rid for r in runner.waiting_queue], ["peer"])

    def test_fresh_chunk_split_undone_request_requeued_whole(self):
        fresh = FakeReq("fresh", inflight=1)  # this tick's += 1 only
        peer = FakeReq("peer2")
        rb = running_batch([])
        runner = scheduler()
        runner.chunked_req = fresh
        adder = NS(new_chunked_req=fresh, can_run_list=[fresh, peer])

        out_batch, out_running = runner._defer_prefill_alloc_exhausted(
            PrefillAllocExhaustedError("wanted 8192"), [fresh, peer], adder, rb
        )

        self.assertIsNone(out_batch)
        self.assertIsNone(runner.chunked_req, "the fresh split must be undone")
        self.assertIsNone(runner._pending_chunked_abort_req, "no abort expected")
        self.assertEqual({r.rid for r in runner.waiting_queue}, {"fresh", "peer2"})
        self.assertEqual(fresh.inflight_middle_chunks, 0)
        self.assertTrue(rb.batch_is_full)

    def test_continuation_outside_failed_batch_left_in_place(self):
        cont = FakeReq("cont-out", inflight=3)  # 2 pre-existing + this tick's += 1
        new = FakeReq("n1")
        rb = running_batch([FakeReq("d1")])
        runner = scheduler()
        runner.chunked_req = cont
        adder = NS(new_chunked_req=None, can_run_list=[new])

        out_batch, _ = runner._defer_prefill_alloc_exhausted(
            PrefillAllocExhaustedError("wanted 1"), [new], adder, rb
        )

        self.assertIsNone(out_batch)
        self.assertIs(runner.chunked_req, cont, "uninvolved continuation retries")
        self.assertIsNone(runner._pending_chunked_abort_req)
        self.assertEqual([r.rid for r in runner.waiting_queue], ["n1"])
        self.assertEqual(cont.inflight_middle_chunks, 2)

    def test_hard_error_paths_preserved_in_source(self):
        sched_text = SCHEDULER.read_text()
        self.assertEqual(sched_text.count(
            "except PrefillAllocExhaustedError as e:"), 1)
        # No broad except near the admission site.
        wrap = sched_text.index("new_batch.prepare_for_extend()")
        self.assertNotIn("except RuntimeError", sched_text[wrap - 200:wrap + 400])
        self.assertIn("_defer_prefill_alloc_exhausted", sched_text)
        # The exception import is wired.
        self.assertIn(
            "from sglang.srt.mem_cache.allocation import PrefillAllocExhaustedError",
            sched_text,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
