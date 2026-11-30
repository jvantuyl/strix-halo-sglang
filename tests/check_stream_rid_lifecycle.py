"""Exercise patch 69's exact-RID seam against the replayed pin.

Runs on host Python (the pinned replay tree), no GPU, no server.  The real
``AbortReq.matches``, ``Scheduler.abort_request``, ``GrammarManager.abort_requests``
and the tokenizer's ``OutwardStream`` / exact-abort / failure-cleanup methods
are extracted from the replayed source and driven with minimal stubs.
"""

from __future__ import annotations

import ast
import concurrent.futures as futures
import sys
import textwrap
import time
import unittest
import weakref
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

ROOT = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else Path("/sgl-workspace/sglang")
IO_STRUCT = ROOT / "python/sglang/srt/managers/io_struct.py"
SCHEDULER = ROOT / "python/sglang/srt/managers/scheduler.py"
GRAMMAR = ROOT / "python/sglang/srt/constrained/grammar_manager.py"
TOKENIZER = ROOT / "python/sglang/srt/managers/tokenizer_manager.py"


def class_node(path: Path, name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text())
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def function_node(path: Path, class_name: str, name: str) -> ast.FunctionDef:
    cls = class_node(path, class_name)
    return next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


def exec_functions(path: Path, class_name: str, names, ns: dict, out_name=None):
    """Build a class with only ``names`` from the real source class."""
    cls = class_node(path, class_name)
    body = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    found = {n.name for n in body}
    assert found == set(names), f"{class_name}: missing {set(names) - found}"
    source = "from __future__ import annotations\n"
    source += f"class {out_name or class_name}(object):\n"
    source += textwrap.indent("\n\n".join(ast.unparse(n) for n in body), "    ")
    exec(compile(source, str(path), "exec"), ns)
    return ns[out_name or class_name]


def abort_req_class(io_path: Path):
    """The real ``matches`` on a minimal constructor-compatible stub."""
    fn = function_node(io_path, "AbortReq", "matches")
    ns: dict = {}
    exec(
        compile(
            "from __future__ import annotations\n" + ast.unparse(fn),
            str(io_path),
            "exec",
        ),
        ns,
    )
    matches = ns["matches"]

    class AbortReq:
        def __init__(
            self,
            rid=None,
            abort_all=False,
            finished_reason=None,
            abort_message=None,
            weight_versions=None,
            exact_rids=None,
        ):
            self.rid = rid
            self.abort_all = abort_all
            self.finished_reason = finished_reason
            self.abort_message = abort_message
            self.weight_versions = weight_versions
            self.exact_rids = exact_rids

    AbortReq.matches = matches
    return AbortReq


class Req:
    def __init__(self, rid):
        self.rid = rid
        self.to_finish = None
        self.kv = NS(holds_mamba=False, holds_kv=True)
        self.grammar = None
        self.set_finish_with_abort = Mock()

    def finished(self):
        return self.to_finish is not None


def scheduler_class():
    ns = {
        "logger": Mock(),
        "DisaggregationMode": NS(NULL=0, PREFILL=1, DECODE=2),
        "release_kv_cache": Mock(),
        "maybe_release_metadata_buffer": Mock(),
        "prepare_abort": Mock(),
        "FINISH_ABORT": lambda msg="Aborted", status=None: NS(
            message=msg, status=status
        ),
        "HTTPStatus": HTTPStatus,
        "_make_abort_req": lambda req, finished_reason=None: NS(
            rid=req.rid, finished_reason=finished_reason
        ),
        "List": list,
        "Optional": object,
        "Tuple": tuple,
        "AbortReq": abort_req_class(IO_STRUCT),
        "get_parallel": lambda: NS(pp_size=1),
    }
    return exec_functions(
        SCHEDULER,
        "Scheduler",
        {
            "abort_request",
            "collect_inflight_reqs",
            "process_pending_chunked_abort",
        },
        ns,
        out_name="SchedulerAbort",
    )


def grammar_class():
    ns = {"logger": Mock(), "futures": futures}
    return exec_functions(
        GRAMMAR, "GrammarManager", {"abort_requests"}, ns, out_name="GrammarAbort"
    )


def stream_classes():
    ns = {
        "logger": Mock(),
        "time": time,
        "List": list,
        "Dict": dict,
        "Tuple": tuple,
        "Optional": object,
        "Iterable": object,
        "weakref": weakref,
        "AbortReq": abort_req_class(IO_STRUCT),
        # Patch 70's OutwardStream bounds (module constants in the source).
        "OUTWARD_STREAM_MAX_PENDING_CHUNKS": 2048,
        "OUTWARD_STREAM_MAX_PENDING_BYTES": 32 * 1024 * 1024,
        "OUTWARD_STREAM_WRITE_DEADLINE_SECONDS": 120.0,
        "OUTWARD_STREAM_FIRST_CONTENT_SECONDS": 1800.0,
        "OUTWARD_STREAM_HEARTBEAT_MAX_COUNT": 512,
        "OUTWARD_STREAM_HEARTBEAT_MAX_SECONDS": 1800.0,
    }
    OutwardStream = exec_functions(
        TOKENIZER, "OutwardStream", {
            "__init__",
            "note_dispatched",
            "note_retired",
            "dispatched_rids",
            "live_rids",
            "blocked_rids",
            "retired_rids",
            "note_http_drain_started",
            "note_http_drained",
            "http_drain_rids",
            "abort",
            "charge",
            "release",
            "note_content",
            "first_content_remaining",
            "note_heartbeat",
            "fail",
        }, ns,
    )
    ns["OutwardStream"] = OutwardStream
    ManagerBase = exec_functions(
        TOKENIZER, "TokenizerManager", {
            "open_outward_stream",
            "abort_outward_stream",
            "_abort_rids_exact",
            "_drop_req_state",
            "_mark_state_dispatched",
            "_release_req_states_on_failure",
            "outward_request_counts",
            "_update_outward_census",
        }, ns, out_name="StreamManager",
    )
    return OutwardStream, ManagerBase


class AbortMatchTest(unittest.TestCase):
    def setUp(self):
        self.AbortReq = abort_req_class(IO_STRUCT)

    def test_exact_rids_never_prefix_match(self):
        req = self.AbortReq(rid="", exact_rids=["job", "run"])
        self.assertTrue(req.matches("job"))
        self.assertTrue(req.matches("run"))
        self.assertFalse(req.matches("job-peer"))
        self.assertFalse(req.matches("run-peer"))

    def test_administrative_prefix_and_abort_all_unchanged(self):
        prefix = self.AbortReq(rid="job")
        self.assertTrue(prefix.matches("job"))
        self.assertTrue(prefix.matches("job-peer"))
        self.assertFalse(prefix.matches("other"))
        everything = self.AbortReq(rid="", abort_all=True)
        self.assertTrue(everything.matches("anything"))
        self.assertFalse(self.AbortReq(rid="").abort_all)


class SchedulerAbortTest(unittest.TestCase):
    def setUp(self):
        self.AbortReq = abort_req_class(IO_STRUCT)
        self.Scheduler = scheduler_class()
        self.Grammar = grammar_class()

    def make(self, waiting, running, grammar=(), last=()):
        s = self.Scheduler()
        s.AbortReq = self.AbortReq
        s.chunked_req = None
        s._pending_chunked_abort_req = None
        s._pending_chunked_abort_spec = None
        s.mm_receiver = None
        s.waiting_queue = list(waiting)
        s.dllm_config = None
        gm = self.Grammar()
        gm.grammar_queue = list(grammar)
        s.grammar_manager = gm
        s.disaggregation_mode = 0
        s._release_aborted_request = Mock()
        s.beam_coordinator = Mock()
        s.echoes = []
        s.ipc_channels = NS(
            send_to_tokenizer=NS(send_output=lambda req, _receiver: s.echoes.append(req))
        )
        s.running_batch = NS(reqs=list(running))
        s.last_batch = NS(reqs=list(last)) if last else None
        return s

    def test_exact_abort_leaves_prefix_and_mixed_peers(self):
        job, job_peer, other = Req("job"), Req("job-peer"), Req("other")
        run, run_peer = Req("job-run"), Req("job-run-peer")
        # enable_overlap keeps the previous forward in `last_batch`; both
        # batches must be walked, and only the exact RIDs marked.
        last, last_peer = Req("job-last"), Req("job-last-peer")
        grammar = Req("job-grammar")
        s = self.make(
            [job, job_peer, other], [run, run_peer], [grammar, Req("other-g")],
            [last, last_peer])

        s.abort_request(
            self.AbortReq(
                rid="",
                exact_rids=["job", "job-run", "job-last", "job-grammar"],
            )
        )

        # The cancelled exact RIDs are gone from the planner's waiting input;
        # the prefix-colliding and healthy peers remain selectable.
        self.assertEqual([r.rid for r in s.waiting_queue], ["job-peer", "other"])
        self.assertNotIn("job", [r.rid for r in s.waiting_queue])
        # Grammar work is marked aborted in place; the unrelated grammar peer
        # is not touched.
        grammar.set_finish_with_abort.assert_called_once()
        self.assertFalse(any(
            r.set_finish_with_abort.called
            for r in s.grammar_manager.grammar_queue
            if r.rid == "other-g"))
        # Running and overlapping work is marked to finish on its next
        # commit; only the exact RIDs are marked, so peers keep progressing.
        for exact in (run, last):
            self.assertIsNotNone(exact.to_finish)
        for peer in (run_peer, last_peer, job_peer, other):
            self.assertIsNone(peer.to_finish)
        # The scheduler echoes exactly the queued target it removed; the
        # running, overlapping and grammar ones retire through their normal
        # result paths.
        self.assertEqual([e.rid for e in s.echoes], ["job"])

    def test_administrative_prefix_abort_still_sweeps(self):
        a, b = Req("job"), Req("job-peer")
        s = self.make([a, b], [])
        s.abort_request(self.AbortReq(rid="job"))
        self.assertEqual(s.waiting_queue, [])
        self.assertEqual(
            sorted(e.rid for e in s.echoes), ["job", "job-peer"]
        )

    def deferred(self, abort_req, chunked_rid, admitted):
        """Defer an abort on the chunked request, then retry after a move."""
        chunked = Req(chunked_rid)
        s = self.make([], [])
        s.chunked_req = chunked
        s.abort_request(abort_req)
        self.assertIs(s._pending_chunked_abort_req, chunked)
        # The chunk finishes and the request moves to the waiting queue; a new
        # request may have been admitted between the abort and this retry.
        s.chunked_req = None
        s.waiting_queue.extend([chunked, *admitted])
        s.process_pending_chunked_abort()
        return s, chunked

    def test_deferred_legacy_prefix_retry_uses_the_request_rid(self):
        # Administrative AbortReq(rid="job") targets a prefix; the pin retried
        # a deferred chunked prefill with AbortReq(rid=req.rid).  A newly
        # admitted "job-b" must survive that retry.
        s, chunked = self.deferred(self.AbortReq(rid="job"), "job-a", [Req("job-b")])
        self.assertEqual([r.rid for r in s.waiting_queue], ["job-b"])
        self.assertEqual([e.rid for e in s.echoes], ["job-a"])
        self.assertIsNone(s._pending_chunked_abort_spec)

    def test_deferred_abort_all_retry_does_not_sweep_a_new_peer(self):
        # abort_all is administrative too: its deferred retry stays on the
        # chunked request's own RID, as at the pin.
        s, chunked = self.deferred(
            self.AbortReq(rid="", abort_all=True), "job-a", [Req("job-b")]
        )
        self.assertEqual([r.rid for r in s.waiting_queue], ["job-b"])
        self.assertEqual([e.rid for e in s.echoes], ["job-a"])

    def test_deferred_exact_abort_stays_exact_after_the_chunk(self):
        # The transport abort is replayed from its saved exact set; a peer
        # that shares a prefix with the chunked request is never swept.
        s, chunked = self.deferred(
            self.AbortReq(rid="", exact_rids=["job-a"]),
            "job-a",
            [Req("job-a-peer"), Req("job-b")],
        )
        self.assertEqual(
            [r.rid for r in s.waiting_queue], ["job-a-peer", "job-b"]
        )
        self.assertEqual([e.rid for e in s.echoes], ["job-a"])


class OutwardStreamTest(unittest.TestCase):
    def setUp(self):
        self.OutwardStream, ManagerBase = stream_classes()

        class Manager(ManagerBase):
            def __init__(self):
                self.rid_to_state = {}
                self.encoder_dispatch_ready = {}
                self.enable_metrics = False
                self.metrics_collector = Mock()
                self.sent = []
                self._outward_streams = weakref.WeakSet()

            def _dispatch_to_scheduler(self, obj):
                self.sent.append(obj)

        self.Manager = Manager

    def registered(self, manager, stream, *rids):
        for rid in rids:
            state = NS(abort_sent=False, dispatched=True, outward_stream=stream)
            manager.rid_to_state[rid] = state
            manager._mark_state_dispatched(rid)

    def test_registration_only_at_dispatch_and_single_abort(self):
        m = self.Manager()
        stream = m.open_outward_stream()
        # Created but never dispatched: not part of the outward stream.
        m.rid_to_state["never"] = NS(
            abort_sent=False, dispatched=False, outward_stream=stream
        )
        self.registered(m, stream, "child-0", "child-1")
        self.assertEqual(stream.dispatched_rids, ["child-0", "child-1"])

        self.assertEqual(stream.abort(abort_message="transport failed"),
                         ["child-0", "child-1"])
        self.assertEqual(len(m.sent), 1)
        message = m.sent[0]
        self.assertEqual(message.rid, "")
        self.assertEqual(message.exact_rids, ["child-0", "child-1"])
        self.assertEqual(message.abort_message, "transport failed")
        self.assertEqual(stream.live_rids(), [])
        self.assertEqual(stream.blocked_rids(), ["child-0", "child-1"])
        self.assertNotIn("never", message.exact_rids)

        # Repeated failure: no duplicate message and no new target.
        self.assertEqual(stream.abort(), [])
        self.assertEqual(len(m.sent), 1)

    def test_racing_finish_and_retirement_follow_state_removal(self):
        m = self.Manager()
        stream = m.open_outward_stream()
        self.registered(m, stream, "child-0", "child-1", "child-2")
        self.assertEqual(len(stream.abort()), 3)
        sent = m.sent[0]
        self.assertEqual(sent.exact_rids, ["child-0", "child-1", "child-2"])

        # Normal completion of one blocked child retires it through the
        # tokenizer's single removal point; the others stay blocked.
        m._drop_req_state("child-0")
        self.assertEqual(stream.blocked_rids(), ["child-1", "child-2"])
        self.assertEqual(stream.retired_rids, ["child-0"])

        # A racing finish removes another child before the next failure
        # attempt: it is neither re-aborted nor left blocked.
        m._drop_req_state("child-1")
        self.assertEqual(stream.abort(), [])
        self.assertEqual(len(m.sent), 1)
        self.assertEqual(stream.blocked_rids(), ["child-2"])
        self.assertEqual(
            stream.retired_rids,
            ["child-0", "child-1"],
        )

        # The scheduler's abort echo removes the last child.
        m._drop_req_state("child-2")
        self.assertEqual(stream.blocked_rids(), [])
        self.assertEqual(stream.dispatched_rids, ["child-0", "child-1", "child-2"])
        self.assertEqual(len(m.sent), 1)

    def test_failure_cleanup_aborts_exactly_dispatched_children(self):
        m = self.Manager()
        m.enable_metrics = True
        m.rid_to_state["dispatched"] = NS(
            abort_sent=False, dispatched=True, outward_stream=None
        )
        m.rid_to_state["gone"] = NS(
            abort_sent=False, dispatched=True, outward_stream=None
        )
        m.rid_to_state["reserved"] = NS(
            abort_sent=False, dispatched=False, outward_stream=None
        )
        m.rid_to_state["already"] = NS(
            abort_sent=True, dispatched=True, outward_stream=None
        )
        m._release_req_states_on_failure(
            ["dispatched", "gone", "reserved", "already", "missing"]
        )

        # Undispatched and unknown states are dropped locally; only live
        # dispatched requests ride one exact abort.
        self.assertNotIn("reserved", m.rid_to_state)
        self.assertNotIn("missing", m.rid_to_state)
        self.assertEqual(len(m.sent), 1)
        self.assertEqual(m.sent[0].exact_rids, ["dispatched", "gone"])
        self.assertEqual(m.metrics_collector.observe_one_aborted_request.call_count, 2)


    def test_pending_budget_counts_chunks_and_bytes(self):
        m = self.Manager()
        stream = m.open_outward_stream()
        stream.max_pending_chunks = 2
        stream.max_pending_bytes = 10
        self.assertTrue(stream.charge(6))
        self.assertTrue(stream.charge(4))
        # The chunk bound trips before the byte bound on a third handoff.
        self.assertFalse(stream.charge(0))
        self.assertEqual((stream.pending_chunks, stream.pending_bytes), (3, 10))
        stream.release(1, 4)
        stream.max_pending_chunks = 4
        self.assertTrue(stream.charge(0))
        self.assertFalse(stream.charge(5))
        # Release is driven by the consumer and never underflows.
        stream.release(4, 11)
        self.assertEqual((stream.pending_chunks, stream.pending_bytes), (0, 0))
        stream.release(5, 5)

    def test_first_content_and_heartbeat_clocks_are_independent(self):
        m = self.Manager()
        stream = m.open_outward_stream()
        stream.first_content_seconds = 0.5
        stream.heartbeat_seconds = 10.0
        stream.max_heartbeats = 2
        self.assertTrue(stream.note_heartbeat())
        self.assertTrue(stream.note_heartbeat())
        self.assertFalse(stream.note_heartbeat())
        # Heartbeats neither reset nor consume the content clock.
        self.assertGreater(stream.first_content_remaining(), 0.4)
        stream.note_content()
        self.assertIsNone(stream.first_content_remaining())

        # The elapsed cap binds on its own even with count budget left.
        m2 = self.Manager()
        elapsed = m2.open_outward_stream()
        elapsed.max_heartbeats = 10
        elapsed.heartbeat_seconds = 0.0
        self.assertFalse(elapsed.note_heartbeat())

        # A failed stream never emits another comment.
        m3 = self.Manager()
        failed = m3.open_outward_stream()
        self.assertTrue(failed.fail("output_backlog", "too much pending output"))
        self.assertFalse(failed.note_heartbeat())

    def test_fail_is_once_and_aborts_exactly_the_live_children(self):
        m = self.Manager()
        stream = m.open_outward_stream()
        self.registered(m, stream, "child-0", "child-1")
        self.assertTrue(stream.fail("write_deadline", "no write completed"))
        self.assertEqual(stream.failure, "write_deadline")
        self.assertEqual(m.sent[0].exact_rids, ["child-0", "child-1"])
        self.assertEqual(m.sent[0].finished_reason["status_code"], 500)
        self.assertEqual(stream.blocked_rids(), ["child-0", "child-1"])
        self.assertFalse(stream.fail("output_backlog", "again"))
        self.assertEqual(len(m.sent), 1)


if __name__ == "__main__":
    unittest.main()
