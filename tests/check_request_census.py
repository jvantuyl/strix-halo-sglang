"""Exercise patch 71's request census against the replayed pin.

Runs on host Python (the pinned replay tree), no GPU, no server.  The real
``SchedulerRequestCensus`` module, ``Scheduler.abort_request``/cleanup and the
tokenizer's ``OutwardStream`` drain lifecycle are loaded from the replayed
source and driven with minimal stubs.
"""

from __future__ import annotations

import ast
import concurrent.futures as futures
import importlib.util
import sys
import textwrap
import unittest
import weakref
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

ROOT = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else Path("/sgl-workspace/sglang")
SRT = ROOT / "python/sglang/srt"
CENSUS = SRT / "managers/scheduler_components/request_census.py"
IO_STRUCT = SRT / "managers/io_struct.py"
SCHEDULER = SRT / "managers/scheduler.py"
TOKENIZER = SRT / "managers/tokenizer_manager.py"

assert CENSUS.is_file(), f"patch 71 not applied: {CENSUS}"


def load_census():
    spec = importlib.util.spec_from_file_location("request_census", CENSUS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CENSUS_MOD = load_census()


def class_node(path: Path, name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text())
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def function_node(path: Path, class_name: str, name: str) -> ast.FunctionDef:
    cls = class_node(path, class_name)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


def exec_functions(path: Path, class_name: str, names, ns: dict, out_name=None):
    cls = class_node(path, class_name)
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    found = {n.name for n in body}
    assert found == set(names), f"{class_name}: missing {set(names) - found}"
    source = "from __future__ import annotations\n"
    source += f"class {out_name or class_name}(object):\n"
    source += textwrap.indent("\n\n".join(ast.unparse(n) for n in body), "    ")
    exec(compile(source, str(path), "exec"), ns)
    return ns[out_name or class_name]


class FINISH_ABORT:
    def __init__(self, message="Aborted", status_code=None, err_type=None):
        self.message = message
        self.status_code = status_code
        self.err_type = err_type

    def to_json(self):
        return {
            "type": "abort",
            "message": self.message,
            "status_code": self.status_code,
            "err_type": self.err_type,
        }


class FINISH_LENGTH:
    def __init__(self, length=1):
        self.length = length

    def to_json(self):
        return {"type": "length", "length": self.length}


class Mode:
    def __init__(self, name):
        self.name = name

    def is_mixed(self):
        return self.name == "mixed"

    def is_decode(self):
        return self.name == "decode"

    def is_target_verify(self):
        return self.name == "target_verify"

    def is_prebuilt(self):
        return self.name == "prebuilt"


EXTEND = Mode("extend")
MIXED = Mode("mixed")
DECODE = Mode("decode")


class Req:
    def __init__(self, rid, to_finish=None, finished_reason=None, priority=None):
        self.rid = rid
        self.to_finish = to_finish
        self.finished_reason = finished_reason
        self.priority = priority

    def finished(self):
        return self.finished_reason is not None


class CacheHandle:
    """The real ``CacheRequestHandle`` shape (``rid`` + ``attempt_id``)."""

    def __init__(self, rid, attempt_id=0):
        self.rid = rid
        self.attempt_id = attempt_id


def batch(reqs, mode=EXTEND, decoding_reqs=None):
    reqs = list(reqs)
    return NS(
        reqs=reqs,
        forward_mode=mode,
        decoding_reqs=list(decoding_reqs) if decoding_reqs else None,
        is_empty=lambda: not reqs,
    )


def scheduler(**overrides):
    base = dict(
        running_batch=batch([]),
        last_batch=None,
        chunked_req=None,
        _pending_chunked_abort_req=None,
        waiting_queue=[],
        grammar_manager=None,
        tree_cache=None,
        dllm_manager=None,
        running_mbs=[],
        mbs=[],
    )
    base.update(overrides)
    return NS(**base)


def buckets(census):
    return {
        "prefill": set(census.prefill_rids),
        "generation": set(census.generation_rids),
        "queued": set(census.queued_rids),
        "blocked": set(census.blocked_rids),
        "finishing": set(census.finishing_rids),
    }


class CensusStateTest(unittest.TestCase):
    def snapshot(self, sched):
        return CENSUS_MOD.SchedulerRequestCensus(sched).snapshot()

    def assert_partition(self, census, unique):
        groups = list(buckets(census).values())
        all_rids = [rid for group in groups for rid in group]
        self.assertEqual(len(all_rids), len(set(all_rids)), "RID counted twice")
        self.assertEqual(set(all_rids), set(unique), "RID omitted")
        self.assertEqual(census.total, len(unique))
        self.assertEqual(
            census.running + census.queued + census.blocked + census.finishing,
            census.total,
        )
        self.assertEqual(census.running, census.running_prefill + census.running_generation)

    def test_prefill_only_one_request(self):
        census = self.snapshot(scheduler(running_batch=batch([Req("p1")])))
        self.assertEqual(
            (census.running, census.running_prefill, census.running_generation),
            (1, 1, 0),
        )
        self.assertEqual((census.queued, census.blocked, census.finishing), (0, 0, 0))
        self.assert_partition(census, {"p1"})

    def test_chunked_prefill_is_running(self):
        census = self.snapshot(scheduler(chunked_req=Req("c1")))
        self.assertEqual((census.running, census.running_prefill), (1, 1))
        self.assert_partition(census, {"c1"})

    def test_mixed_split_and_duplicates(self):
        prefill = Req("p1")
        decode = [Req(f"d{i}") for i in range(1, 5)]
        mixed = batch([prefill, *decode], MIXED, decoding_reqs=decode)
        # The same request also appears in the overlap batch and as the
        # retained chunk: still one count each.
        census = self.snapshot(
            scheduler(
                running_batch=mixed,
                last_batch=batch([prefill]),
                chunked_req=prefill,
            )
        )
        self.assertEqual(
            (census.running, census.running_prefill, census.running_generation),
            (5, 1, 4),
        )
        self.assertEqual(
            (census.queued, census.blocked, census.finishing, census.total),
            (0, 0, 0, 5),
        )
        self.assertEqual(buckets(census)["prefill"], {"p1"})
        self.assertEqual(buckets(census)["generation"], {"d1", "d2", "d3", "d4"})
        self.assert_partition(census, {"p1", *[r.rid for r in decode]})

    def test_grammar_and_cache_waits_are_queued(self):
        grammar = NS(grammar_queue=[Req("g1")])
        cache = NS(ongoing_prefetch={"x1": ("state", None, None), "q1": None})
        census = self.snapshot(
            scheduler(
                running_batch=batch([Req("p1")]),
                waiting_queue=[Req("q1"), Req("q2")],
                grammar_manager=grammar,
                tree_cache=cache,
            )
        )
        self.assertEqual(census.queued, 4)  # q1, q2, g1, x1; q1 deduplicated
        self.assertEqual(buckets(census)["queued"], {"q1", "q2", "g1", "x1"})
        self.assert_partition(census, {"p1", "q1", "q2", "g1", "x1"})

    def test_handle_fixture_matches_pinned_handle(self):
        # The fixture mirrors the real cache-handle key the buffer-mode
        # pipeline stores in ``tree_cache.ongoing_prefetch``.
        base = SRT / "mem_cache/base_prefix_cache.py"
        self.assertTrue(base.is_file(), f"missing {base}")
        cls = class_node(base, "CacheRequestHandle")
        fields = {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)}
        self.assertEqual(fields, {"rid", "attempt_id"})

    def test_prefetch_handles_resolve_to_logical_rids(self):
        # Real file HiCache mixes representations in ``ongoing_prefetch``:
        # the hiradix cache and the waiting queue use request-ID strings while
        # the buffer-mode pipeline uses ``CacheRequestHandle`` objects.  One
        # logical request must appear once, and the queued partition must be
        # a stable sorted RID list.
        prefetch = {
            "x1": object(),          # string-only key
            CacheHandle("q1"): object(),  # overlaps the waiting queue
            CacheHandle("h1"): object(),  # handle-only RID
            "h1": object(),          # same logical RID via the string key
        }
        census = self.snapshot(
            scheduler(
                waiting_queue=[Req("q1"), Req("q2")],
                tree_cache=NS(ongoing_prefetch=prefetch),
            )
        )
        self.assertEqual(census.queued_rids, ("h1", "q1", "q2", "x1"))
        self.assertEqual((census.queued, census.total), (4, 4))
        self.assertEqual(
            [type(rid) for rid in census.queued_rids], [str] * 4,
            "a cache handle leaked into the census buckets",
        )
        self.assert_partition(census, {"h1", "q1", "q2", "x1"})

    def test_abort_stays_blocked_until_release(self):
        dying = Req("b1", to_finish=FINISH_ABORT("transport", 500))
        running = batch([dying], DECODE)
        census = self.snapshot(scheduler(running_batch=running))
        self.assertEqual((census.running, census.blocked), (0, 1))
        self.assertEqual(buckets(census)["blocked"], {"b1"})

        # The pin's final forward moves to_finish into finished_reason; the
        # request is still scheduler-owned, so it must remain blocked.
        dying.finished_reason = dying.to_finish
        dying.to_finish = None
        census = self.snapshot(scheduler(running_batch=running))
        self.assertEqual((census.running, census.blocked, census.finishing), (0, 1, 0))

        # The ordinary batch filter removes it: now it is retired.
        census = self.snapshot(scheduler(running_batch=batch([])))
        self.assertEqual(census.total, 0)

    def test_pending_chunked_abort_marker_is_blocked(self):
        pending = Req("c1")
        census = self.snapshot(
            scheduler(chunked_req=None, _pending_chunked_abort_req=pending)
        )
        self.assertEqual((census.blocked, census.running), (1, 0))
        self.assert_partition(census, {"c1"})

    def test_finished_row_is_finishing_not_running(self):
        done = Req("f1", finished_reason=FINISH_LENGTH(8))
        census = self.snapshot(scheduler(running_batch=batch([done], DECODE)))
        self.assertEqual((census.running, census.finishing), (0, 1))
        self.assert_partition(census, {"f1"})

    def test_log_suffix_reports_every_bucket(self):
        prefill = Req("p1")
        decode = [Req(f"d{i}") for i in range(4)]
        census = self.snapshot(
            scheduler(
                running_batch=batch([prefill, *decode], MIXED, decoding_reqs=decode),
                waiting_queue=[Req("q1")],
            )
        )
        self.assertEqual(
            census.log_suffix(),
            "#prefill-req: 1, #generation-req: 4, #queued-req: 1, "
            "#blocked-req: 0, #finishing-req: 0, ",
        )
        self.assertEqual(
            census.fields(),
            {
                "num_running_reqs": 5,
                "num_prefill_reqs": 1,
                "num_generation_reqs": 4,
                "num_queued_reqs": 1,
                "num_blocked_reqs": 0,
                "num_finishing_reqs": 0,
                "num_live_reqs": 6,
            },
        )


class SchedulerAbortTest(unittest.TestCase):
    def scheduler_class(self):
        ns = {
            "logger": Mock(),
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
            "AbortReq": object,
            "get_parallel": lambda: NS(pp_size=1),
        }
        return exec_functions(
            SCHEDULER,
            "Scheduler",
            {"abort_request", "collect_inflight_reqs"},
            ns,
            out_name="SchedulerAbort",
        )

    def test_real_abort_marks_the_running_request_blocked(self):
        SchedulerAbort = self.scheduler_class()
        req = Req("b1")
        runner = SchedulerAbort()
        runner.chunked_req = None
        runner._pending_chunked_abort_req = None
        runner.running_batch = batch([req], DECODE)
        runner.mm_receiver = None
        runner.disaggregation_mode = 0
        runner.last_batch = None
        runner.waiting_queue = []
        runner.dllm_config = None
        runner.grammar_manager = NS(abort_requests=Mock())

        class AbortReq:
            rid = ""
            exact_rids = ["b1"]
            abort_message = "transport"
            finished_reason = None
            abort_all = False

            def matches(self, rid):
                return rid in self.exact_rids

        runner.abort_request(AbortReq())
        self.assertIsInstance(req.to_finish, FINISH_ABORT)

        census = CENSUS_MOD.SchedulerRequestCensus(
            scheduler(running_batch=runner.running_batch)
        ).snapshot()
        self.assertEqual((census.running, census.blocked), (0, 1))

        req.finished_reason = req.to_finish
        req.to_finish = None
        runner.running_batch = batch([])
        census = CENSUS_MOD.SchedulerRequestCensus(
            scheduler(running_batch=runner.running_batch)
        ).snapshot()
        self.assertEqual(census.total, 0)


def abort_req_class(io_path: Path):
    fn = function_node(io_path, "AbortReq", "matches")
    ns: dict = {}
    exec(
        compile("from __future__ import annotations\n" + ast.unparse(fn), str(io_path), "exec"),
        ns,
    )
    matches = ns["matches"]

    class AbortReq:
        def __init__(self, rid="", abort_all=False, finished_reason=None,
                     abort_message=None, weight_versions=None, exact_rids=None):
            self.rid = rid
            self.abort_all = abort_all
            self.finished_reason = finished_reason
            self.abort_message = abort_message
            self.weight_versions = weight_versions
            self.exact_rids = exact_rids

    AbortReq.matches = matches
    return AbortReq


class FakeCollector:
    def __init__(self):
        self.calls = []
        self.labels = {}

    def set_outward_request_counts(self, *, transport_blocked, http_drain):
        self.calls.append((transport_blocked, http_drain))

    def observe_one_aborted_request(self, labels):
        pass


def stream_classes():
    ns = {
        "logger": Mock(),
        "time": NS(monotonic=lambda: 0.0),
        "List": list,
        "Dict": dict,
        "Optional": object,
        "Iterable": object,
        "Tuple": tuple,
        "AbortReq": abort_req_class(IO_STRUCT),
        "OUTWARD_STREAM_MAX_PENDING_CHUNKS": 2048,
        "OUTWARD_STREAM_MAX_PENDING_BYTES": 32 * 1024 * 1024,
        "OUTWARD_STREAM_WRITE_DEADLINE_SECONDS": 120.0,
        "OUTWARD_STREAM_FIRST_CONTENT_SECONDS": 1800.0,
        "OUTWARD_STREAM_HEARTBEAT_MAX_COUNT": 512,
        "OUTWARD_STREAM_HEARTBEAT_MAX_SECONDS": 1800.0,
        "weakref": weakref,
    }
    OutwardStream = exec_functions(
        TOKENIZER,
        "OutwardStream",
        {
            "__init__",
            "note_dispatched",
            "note_retired",
            "live_rids",
            "blocked_rids",
            "retired_rids",
            "note_http_drain_started",
            "note_http_drained",
            "http_drain_rids",
            "finish_http_drain",
            "abort",
        },
        ns,
    )
    ns["OutwardStream"] = OutwardStream
    Manager = exec_functions(
        TOKENIZER,
        "TokenizerManager",
        {
            "open_outward_stream",
            "outward_request_counts",
            "_update_outward_census",
            "abort_outward_stream",
            "_abort_rids_exact",
            "_drop_req_state",
            "_mark_state_dispatched",
        },
        ns,
        out_name="StreamManager",
    )
    return OutwardStream, Manager


class OutwardCensusTest(unittest.TestCase):
    def setUp(self):
        self.OutwardStream, Manager = stream_classes()
        self.manager = Manager()
        self.manager.rid_to_state = {}
        self.manager._outward_streams = weakref.WeakSet()
        self.manager.enable_metrics = False
        self.collector = FakeCollector()
        self.manager.metrics_collector = self.collector
        self.manager._dispatch_to_scheduler = Mock()

    def state(self, rid):
        state = NS(outward_stream=None, abort_sent=False, dispatched=False)
        self.manager.rid_to_state[rid] = state
        return state

    def test_blocked_until_scheduler_ack_then_http_drain_is_separate(self):
        dying_stream = self.manager.open_outward_stream()
        healthy_stream = self.manager.open_outward_stream()
        healthy = self.state("healthy")
        dying = self.state("dying")
        for stream, rid in ((dying_stream, "dying"), (healthy_stream, "healthy")):
            self.manager.rid_to_state[rid].outward_stream = stream
            stream.note_dispatched(rid, self.manager.rid_to_state[rid])

        # One response fails: only its own child is blocked until cleanup; the
        # unrelated healthy response is untouched.
        dying_stream.abort(abort_message="transport")
        self.assertEqual(self.manager.outward_request_counts(), (1, 0))
        self.assertEqual(self.collector.calls[-1], (1, 0))
        self.assertEqual(healthy_stream.blocked_rids(), [])

        # The scheduler's abort echo removes the state: blocked is released.
        self.manager._drop_req_state("dying")
        self.assertEqual(self.manager.outward_request_counts(), (0, 0))

        # The healthy peer completes normally; its terminal frame is being
        # written (HTTP-only drain), not scheduler occupation.
        healthy_stream.note_retired("healthy")
        healthy_stream.note_http_drain_started("healthy")
        self.manager._update_outward_census()
        self.assertEqual(self.manager.outward_request_counts(), (0, 1))
        self.assertEqual(self.collector.calls[-1], (0, 1))

        census = CENSUS_MOD.SchedulerRequestCensus(scheduler()).snapshot()
        self.assertEqual(census.total, 0)  # scheduler side drained
        self.assertEqual(census.running + census.queued + census.blocked + census.finishing, 0)

        healthy_stream.note_http_drained("healthy")
        self.manager._update_outward_census()
        self.assertEqual(self.manager.outward_request_counts(), (0, 0))
        self.assertEqual(self.collector.calls[-1], (0, 0))

    def test_outer_response_releases_drain_once_at_final_send(self):
        """The outer response, not the tokenizer generator, ends HTTP drain."""
        stream = self.manager.open_outward_stream()
        state = self.state("terminal")
        state.outward_stream = stream
        stream.note_dispatched("terminal", state)

        # The scheduler released the child and the adapter is still writing
        # its finish/usage/[DONE] frames: drain is visible, occupancy is not.
        stream.note_retired("terminal")
        stream.note_http_drain_started("terminal")
        self.manager._update_outward_census()
        self.assertEqual(self.manager.outward_request_counts(), (0, 1))
        self.assertEqual(self.collector.calls[-1], (0, 1))

        before = len(self.collector.calls)
        stream.finish_http_drain()
        self.assertEqual(self.manager.outward_request_counts(), (0, 0))
        self.assertEqual(stream.http_drain_rids(), [])
        self.assertEqual(len(self.collector.calls), before + 1)
        self.assertEqual(self.collector.calls[-1], (0, 0))

        # A repeated completion or teardown is idempotent.
        stream.finish_http_drain()
        self.assertEqual(len(self.collector.calls), before + 1)

        census = CENSUS_MOD.SchedulerRequestCensus(scheduler()).snapshot()
        self.assertEqual(census.total, 0)

    def test_undispatched_children_are_never_blocked(self):
        stream = self.manager.open_outward_stream()
        stream.note_dispatched("only", NS())
        self.manager.rid_to_state["only"] = NS(outward_stream=stream, abort_sent=False)
        self.assertEqual(stream.blocked_rids(), [])
        self.assertEqual(self.manager.outward_request_counts(), (0, 0))


if __name__ == "__main__":
    unittest.main()
