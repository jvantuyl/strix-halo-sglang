#!/usr/bin/env python3
"""Patch 71: one scheduler-owned request census for loads, metrics and logs.

Every serving surface must report the same picture of live scheduler work:
unique request IDs, each assigned to exactly one of running (prefill or
generation), queued (waiting / grammar / cache waits), blocked (an abort is
pending until the ordinary cleanup releases the request) or finishing (its
terminal result is recorded but the scheduler has not released it yet).
The pin reports ``len(running_batch.reqs)`` instead, which is a forward-row
count: a chunked prefill that is the only request in flight shows zero.

This patch builds that snapshot once, in a component that reads only
duck-typed scheduler state, and feeds it into:

  * ``LoadSnapshot`` / ``/v1/loads`` (direct fields, no legacy reinterpretation);
  * the scheduler Prometheus gauges and the periodic batch log lines;
  * the tokenizer-side transport-blocked and HTTP-only drain counts, which
    are intentionally separate from scheduler occupancy.

HTTP-only drain is owned by the outer streaming response: a child enters it
when its terminal frame is handed to the adapter and leaves it only after the
adapter's finish, usage and final sends complete (or on teardown), cleared
once by ``BoundedStreamingResponse``.  A non-streaming result is drained by
its tokenizer generator.  It is never counted as a scheduler request.
"""

from __future__ import annotations

import sys
from pathlib import Path


def replace_once(source: str, old: str, new: str, label: str) -> str:
    assert source.count(old) == 1, f"{label}: anchor count {source.count(old)}"
    return source.replace(old, new, 1)


CENSUS_MODULE = '''"""Scheduler-owned request census (patch 71).

One snapshot of the live scheduler request IDs, each in exactly one state:

``running``
    Admitted work that is in a forward batch right now.  ``prefill`` is the
    extend side (including a retained chunked request) and ``generation`` is
    the decode side.  A mixed batch is split by its committed
    ``decoding_reqs``, so running == prefill + generation.
``queued``
    Owned but not admitted: the waiting queue, grammar compilation waits and
    HiCache/storage prefetch waits share this bucket.
``blocked``
    An abort has been received for a request the scheduler still owns.  The
    request stays blocked through the pin's one final forward and only leaves
    when the ordinary cleanup/filter removes it.
``finishing``
    A non-abort terminal result is recorded but the request is still in a
    scheduler structure (the overlap scheduler keeps finished rows until the
    next batch filter).

A request ID that appears in several structures (running and last batch,
chunked request and its batch, waiting and prefetch, ...) is counted once.
The buckets therefore partition every live scheduler RID.  Transport-only
states (an abort awaiting the scheduler's echo, a terminal frame still being
written) belong to the tokenizer and are reported separately.

The module deliberately has no SGLang imports: it reads scheduler state by
attribute so the same builder can run in the scheduler process and in the
pinned CPU regression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

BLOCKED = "blocked"
FINISHING = "finishing"
GENERATION = "generation"
PREFILL = "prefill"
QUEUED = "queued"

# Resolution order for a RID seen in more than one structure.  An abort stays
# blocked until the scheduler's cleanup actually releases it; a live decode
# row outranks a stale prefill row; queued is the fallback.
_PRECEDENCE = (BLOCKED, FINISHING, GENERATION, PREFILL, QUEUED)


def _reason_is_abort(reason: Any) -> bool:
    """True for the pin's FINISH_ABORT, without importing its module."""
    if reason is None:
        return False
    to_json = getattr(reason, "to_json", None)
    if to_json is not None:
        try:
            encoded = to_json()
        except Exception:  # a diagnostic reason must not break reporting
            return False
        return isinstance(encoded, dict) and encoded.get("type") == "abort"
    return type(reason).__name__ == "FINISH_ABORT"


def _classify(req: Any, default: str) -> str:
    if _reason_is_abort(getattr(req, "to_finish", None)):
        return BLOCKED
    if _reason_is_abort(getattr(req, "finished_reason", None)):
        return BLOCKED
    if getattr(req, "finished_reason", None) is not None:
        return FINISHING
    return default


@dataclass(frozen=True)
class RequestCensus:
    """Disjoint request-ID buckets plus the count aliases the surfaces use."""

    prefill_rids: Tuple[str, ...] = ()
    generation_rids: Tuple[str, ...] = ()
    queued_rids: Tuple[str, ...] = ()
    blocked_rids: Tuple[str, ...] = ()
    finishing_rids: Tuple[str, ...] = ()
    # Running requests in RID order, for the optional priority breakdown.
    running_reqs: Tuple[Any, ...] = ()

    @property
    def running_prefill(self) -> int:
        return len(self.prefill_rids)

    @property
    def running_generation(self) -> int:
        return len(self.generation_rids)

    @property
    def running(self) -> int:
        return self.running_prefill + self.running_generation

    @property
    def queued(self) -> int:
        return len(self.queued_rids)

    @property
    def blocked(self) -> int:
        return len(self.blocked_rids)

    @property
    def finishing(self) -> int:
        return len(self.finishing_rids)

    @property
    def total(self) -> int:
        return (
            self.running
            + self.queued
            + self.blocked
            + self.finishing
        )

    def buckets(self) -> Dict[str, Tuple[str, ...]]:
        return {
            PREFILL: self.prefill_rids,
            GENERATION: self.generation_rids,
            QUEUED: self.queued_rids,
            BLOCKED: self.blocked_rids,
            FINISHING: self.finishing_rids,
        }

    def fields(self) -> Dict[str, int]:
        """The direct snapshot fields shared by loads, metrics and logs."""
        return {
            "num_running_reqs": self.running,
            "num_prefill_reqs": self.running_prefill,
            "num_generation_reqs": self.running_generation,
            "num_queued_reqs": self.queued,
            "num_blocked_reqs": self.blocked,
            "num_finishing_reqs": self.finishing,
            "num_live_reqs": self.total,
        }

    def log_suffix(self) -> str:
        """Phase/bucket fields appended to a batch status line."""
        return (
            f"#prefill-req: {self.running_prefill}, "
            f"#generation-req: {self.running_generation}, "
            f"#queued-req: {self.queued}, "
            f"#blocked-req: {self.blocked}, "
            f"#finishing-req: {self.finishing}, "
        )


def _forward_batches(scheduler: Any) -> Iterable[Any]:
    """Live forward batches, deduplicated by object identity."""
    seen = set()

    def take(batch: Any) -> bool:
        if batch is None:
            return False
        key = id(batch)
        if key in seen:
            return False
        is_empty = getattr(batch, "is_empty", None)
        if is_empty is not None and is_empty():
            return False
        if not getattr(batch, "reqs", None):
            return False
        seen.add(key)
        return True

    for name in ("running_batch", "last_batch"):
        batch = getattr(scheduler, name, None)
        if take(batch):
            yield batch
    for name in ("running_mbs", "mbs"):
        for batch in getattr(scheduler, name, None) or ():
            if take(batch):
                yield batch


def _queue_requests(holder: Any) -> Iterable[Any]:
    """Requests in a plain list or in a queue object with known containers."""
    if holder is None:
        return ()
    if isinstance(holder, (list, tuple)):
        return holder
    requests: List[Any] = []
    for attr in ("queue", "retracted_queue"):
        requests.extend(getattr(holder, attr, None) or ())
    return requests


class SchedulerRequestCensus:
    """Builds one :class:`RequestCensus` from live scheduler state."""

    def __init__(self, scheduler: Any):
        self._scheduler = scheduler

    def snapshot(self) -> RequestCensus:
        scheduler = self._scheduler
        candidates: Dict[str, set] = {}
        requests: Dict[str, Any] = {}

        def add(req: Any, state: str) -> None:
            rid = getattr(req, "rid", None)
            if not rid:
                return
            candidates.setdefault(rid, set()).add(state)
            requests.setdefault(rid, req)

        def add_rid(rid: str, state: str) -> None:
            if rid:
                candidates.setdefault(rid, set()).add(state)

        # 1. Admitted work: current and overlap batches plus the retained chunk.
        for batch in _forward_batches(scheduler):
            mode = getattr(batch, "forward_mode", None)
            is_mixed = mode is not None and mode.is_mixed()
            is_decode = mode is not None and (
                mode.is_decode() or mode.is_target_verify() or mode.is_prebuilt()
            )
            decode_ids = (
                {id(req) for req in getattr(batch, "decoding_reqs", None) or ()}
                if is_mixed
                else None
            )
            for req in getattr(batch, "reqs", ()):
                if is_mixed:
                    default = GENERATION if id(req) in decode_ids else PREFILL
                elif is_decode:
                    default = GENERATION
                else:
                    default = PREFILL
                add(req, _classify(req, default))

        chunked_req = getattr(scheduler, "chunked_req", None)
        if chunked_req is not None:
            add(chunked_req, _classify(chunked_req, PREFILL))
        # A chunked abort marker can outlive the request's chunked slot for
        # one scheduling round; it remains scheduler-owned and blocked.
        pending_chunked_abort = getattr(
            scheduler, "_pending_chunked_abort_req", None
        )
        if pending_chunked_abort is not None:
            add(pending_chunked_abort, BLOCKED)

        # 2. Waiting, grammar and cache waits share the queued bucket.
        for req in getattr(scheduler, "waiting_queue", ()) or ():
            add(req, _classify(req, QUEUED))

        grammar_manager = getattr(scheduler, "grammar_manager", None)
        for req in getattr(grammar_manager, "grammar_queue", ()) or ():
            add(req, _classify(req, QUEUED))

        tree_cache = getattr(scheduler, "tree_cache", None)
        prefetch = getattr(tree_cache, "ongoing_prefetch", None)
        if isinstance(prefetch, Mapping):
            for key in prefetch:
                # The buffer-mode pipeline keys this mapping by its
                # ``CacheRequestHandle``; the hiradix cache and every other
                # structure use the request-ID string.  Resolve the logical
                # RID at ingestion so deduplication, precedence and sorting
                # all see one identity.  The operational map is only read.
                add_rid(getattr(key, "rid", key), QUEUED)

        # dLLM staging work is owned but not admitted.
        dllm_manager = getattr(scheduler, "dllm_manager", None)
        for attr in ("staging_queue", "waiting_queue"):
            for req in getattr(dllm_manager, attr, None) or ():
                add(req, _classify(req, QUEUED))

        # 3. PD disaggregation queues (monolithic serving sees none of these).
        for name in (
            "disagg_prefill_bootstrap_queue",
            "disagg_prefill_inflight_queue",
            "disagg_decode_prealloc_queue",
            "disagg_decode_transfer_queue",
        ):
            for item in _queue_requests(getattr(scheduler, name, None)):
                req = getattr(item, "req", item)
                add(req, _classify(req, QUEUED))

        # 4. Resolve every RID exactly once, in precedence order.
        buckets: Dict[str, List[str]] = {name: [] for name in _PRECEDENCE}
        running_reqs: List[Any] = []
        for rid, states in candidates.items():
            state = next(name for name in _PRECEDENCE if name in states)
            buckets[state].append(rid)
            if state in (PREFILL, GENERATION):
                running_reqs.append(requests[rid])
        for rids in buckets.values():
            rids.sort()
        return RequestCensus(
            prefill_rids=tuple(buckets[PREFILL]),
            generation_rids=tuple(buckets[GENERATION]),
            queued_rids=tuple(buckets[QUEUED]),
            blocked_rids=tuple(buckets[BLOCKED]),
            finishing_rids=tuple(buckets[FINISHING]),
            running_reqs=tuple(running_reqs),
        )
'''


def write_census_module(srt: Path) -> None:
    path = srt / "managers/scheduler_components/request_census.py"
    path.write_text(CENSUS_MODULE)
    compile(CENSUS_MODULE, str(path), "exec")


def patch_load_snapshot(srt: Path) -> None:
    path = srt / "managers/load_snapshot.py"
    source = path.read_text()
    source = replace_once(
        source,
        """    num_running_reqs: int = 0
    num_waiting_reqs: int = 0
""",
        """    num_running_reqs: int = 0
    # Direct request census (patch 71): unique scheduler request IDs, each in
    # exactly one bucket. num_running_reqs is prefill + generation, not a
    # forward-row count. HTTP-only drain is owned by the tokenizer and is not
    # part of this snapshot.
    num_prefill_reqs: int = 0
    num_generation_reqs: int = 0
    num_queued_reqs: int = 0
    num_blocked_reqs: int = 0
    num_finishing_reqs: int = 0
    num_live_reqs: int = 0
    num_waiting_reqs: int = 0
""",
        "LoadSnapshot census fields",
    )
    path.write_text(source)


def patch_load_inquirer(srt: Path) -> None:
    path = srt / "managers/scheduler_components/load_inquirer.py"
    source = path.read_text()
    source = replace_once(
        source,
        """    get_running_batch: Callable
    get_waiting_queue: Callable
""",
        """    get_running_batch: Callable
    get_request_census: Callable
    get_waiting_queue: Callable
""",
        "load inquirer census callable",
    )
    source = replace_once(
        source,
        """        stats = self.get_stats()
        num_running_reqs = len(self.get_running_batch().reqs)
""",
        """        stats = self.get_stats()
        # One census feeds the running count and its phase split; the
        # waiting/queue counters below stay their own detail measures.
        census = self.get_request_census()
""",
        "load inquirer census use",
    )
    source = replace_once(
        source,
        """            num_running_reqs=num_running_reqs,
            num_waiting_reqs=num_waiting_reqs,
""",
        """            num_running_reqs=census.running,
            num_prefill_reqs=census.running_prefill,
            num_generation_reqs=census.running_generation,
            num_queued_reqs=census.queued,
            num_blocked_reqs=census.blocked,
            num_finishing_reqs=census.finishing,
            num_live_reqs=census.total,
            num_waiting_reqs=num_waiting_reqs,
""",
        "LoadSnapshot census wiring",
    )
    path.write_text(source)


def patch_scheduler(srt: Path) -> None:
    path = srt / "managers/scheduler.py"
    source = path.read_text()
    source = replace_once(
        source,
        "from sglang.srt.managers.scheduler_components.load_inquirer import SchedulerLoadInquirer\n",
        "from sglang.srt.managers.scheduler_components.load_inquirer import SchedulerLoadInquirer\n"
        "from sglang.srt.managers.scheduler_components.request_census import (\n"
        "    SchedulerRequestCensus,\n"
        ")\n",
        "scheduler census import",
    )
    source = replace_once(
        source,
        """    def init_load_inquirer(self) -> None:
        self.total_prefill_uncached_tokens = 0
""",
        """    def init_load_inquirer(self) -> None:
        # One snapshot owner for /v1/loads, Prometheus and the batch logs.
        self.request_census = SchedulerRequestCensus(self)
        self.total_prefill_uncached_tokens = 0
""",
        "scheduler census init",
    )
    source = replace_once(
        source,
        """            get_running_batch=lambda: self.running_batch,
            get_waiting_queue=lambda: self.waiting_queue,
""",
        """            get_running_batch=lambda: self.running_batch,
            get_request_census=lambda: self.request_census.snapshot(),
            get_waiting_queue=lambda: self.waiting_queue,
""",
        "scheduler census callable",
    )
    path.write_text(source)


def patch_metrics_collector(srt: Path) -> None:
    path = srt / "observability/metrics_collector.py"
    source = path.read_text()
    source = replace_once(
        source,
        """    num_grammar_queue_reqs: int = 0
    gen_throughput: float = 0.0
""",
        """    num_grammar_queue_reqs: int = 0
    # Direct request census (patch 71): unique scheduler RIDs, one bucket each.
    num_prefill_reqs: int = 0
    num_generation_reqs: int = 0
    num_queued_reqs: int = 0
    num_blocked_reqs: int = 0
    num_finishing_reqs: int = 0
    num_live_reqs: int = 0
    gen_throughput: float = 0.0
""",
        "SchedulerStats census fields",
    )
    source = replace_once(
        source,
        """        self.num_grammar_queue_reqs = Gauge(
            name="sglang:num_grammar_queue_reqs",
            documentation="The number of requests in the grammar waiting queue.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
""",
        """        self.num_grammar_queue_reqs = Gauge(
            name="sglang:num_grammar_queue_reqs",
            documentation="The number of requests in the grammar waiting queue.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_prefill_reqs = Gauge(
            name="sglang:num_prefill_reqs",
            documentation="Unique requests currently running prefill/extend work.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_generation_reqs = Gauge(
            name="sglang:num_generation_reqs",
            documentation="Unique requests currently running generation/decode work.",
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_queued_reqs = Gauge(
            name="sglang:num_queued_reqs",
            documentation=(
                "Unique requests queued for admission, including grammar and "
                "cache waits."
            ),
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_blocked_reqs = Gauge(
            name="sglang:num_blocked_reqs",
            documentation=(
                "Unique scheduler requests with a pending abort awaiting cleanup."
            ),
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_finishing_reqs = Gauge(
            name="sglang:num_finishing_reqs",
            documentation=(
                "Unique scheduler requests with a recorded terminal result that "
                "the scheduler has not released yet."
            ),
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_live_reqs = Gauge(
            name="sglang:num_live_reqs",
            documentation=(
                "Unique live scheduler requests: running + queued + blocked + "
                "finishing."
            ),
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
""",
        "scheduler census gauges",
    )
    source = replace_once(
        source,
        """        self._log_gauge(self.num_grammar_queue_reqs, stats.num_grammar_queue_reqs)
        self._log_gauge(self.gen_throughput, stats.gen_throughput)
""",
        """        self._log_gauge(self.num_grammar_queue_reqs, stats.num_grammar_queue_reqs)
        self._log_gauge(self.num_prefill_reqs, stats.num_prefill_reqs)
        self._log_gauge(self.num_generation_reqs, stats.num_generation_reqs)
        self._log_gauge(self.num_queued_reqs, stats.num_queued_reqs)
        self._log_gauge(self.num_blocked_reqs, stats.num_blocked_reqs)
        self._log_gauge(self.num_finishing_reqs, stats.num_finishing_reqs)
        self._log_gauge(self.num_live_reqs, stats.num_live_reqs)
        self._log_gauge(self.gen_throughput, stats.gen_throughput)
""",
        "scheduler census gauge writes",
    )
    source = replace_once(
        source,
        """        self.num_aborted_requests_total = Counter(
            name="sglang:num_aborted_requests_total",
            documentation="Number of requests aborted.",
            labelnames=labels.keys(),
        )
""",
        """        self.num_aborted_requests_total = Counter(
            name="sglang:num_aborted_requests_total",
            documentation="Number of requests aborted.",
            labelnames=labels.keys(),
        )

        # Tokenizer-owned transport lifecycle (patch 71). These are deliberately
        # separate from the scheduler census: a blocked child's abort may have
        # reached the scheduler while its state is still here, and HTTP-only
        # drain is work the scheduler already released.
        self.num_transport_blocked_reqs = Gauge(
            name="sglang:num_transport_blocked_reqs",
            documentation=(
                "Dispatched children whose exact abort was sent and whose "
                "tokenizer state has not yet been released by the scheduler."
            ),
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
        self.num_http_drain_reqs = Gauge(
            name="sglang:num_http_drain_reqs",
            documentation=(
                "Requests the scheduler released whose terminal HTTP frame is "
                "still being written (not counted as scheduler occupancy)."
            ),
            labelnames=labels.keys(),
            multiprocess_mode="mostrecent",
        )
""",
        "tokenizer outward gauges",
    )
    # Setter lives on the tokenizer collector, next to its other helpers.
    source = replace_once(
        source,
        """    def observe_one_aborted_request(self, labels: Dict[str, str]):
        self.num_aborted_requests_total.labels(**labels).inc(1)
""",
        """    def observe_one_aborted_request(self, labels: Dict[str, str]):
        self.num_aborted_requests_total.labels(**labels).inc(1)

    def set_outward_request_counts(
        self, *, transport_blocked: int, http_drain: int
    ) -> None:
        \"\"\"Publish the tokenizer-owned transport lifecycle counts.\"\"\"
        self.num_transport_blocked_reqs.labels(**self.labels).set(
            transport_blocked
        )
        self.num_http_drain_reqs.labels(**self.labels).set(http_drain)
""",
        "tokenizer outward setter",
    )
    path.write_text(source)


def patch_metrics_reporter(srt: Path) -> None:
    path = srt / "managers/scheduler_components/metrics_reporter.py"
    source = path.read_text()
    source = replace_once(
        source,
        "from collections import defaultdict, deque\n",
        "from collections import Counter, defaultdict, deque\n",
        "metrics reporter Counter import",
    )
    source = replace_once(
        source,
        """from sglang.srt.managers.schedule_batch import ScheduleBatch
""",
        """from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.request_census import RequestCensus
""",
        "metrics reporter census import",
    )
    source = replace_once(
        source,
        """    def _current_gen_throughput(self, now: float) -> float:
""",
        """    def _apply_request_census(self, census: RequestCensus) -> None:
        \"\"\"Copy the one census snapshot onto the exported scheduler stats.\"\"\"
        by_priority = None
        if self.scheduler.enable_priority_scheduling:
            by_priority = dict(
                Counter(req.priority for req in census.running_reqs)
            )
        self.stats.num_running_reqs = QueueCount(
            total=census.running, by_priority=by_priority
        )
        self.stats.num_prefill_reqs = census.running_prefill
        self.stats.num_generation_reqs = census.running_generation
        self.stats.num_queued_reqs = census.queued
        self.stats.num_blocked_reqs = census.blocked
        self.stats.num_finishing_reqs = census.finishing
        self.stats.num_live_reqs = census.total

    def _current_gen_throughput(self, now: float) -> float:
""",
        "metrics reporter census helper",
    )
    # Prefill log line and event.
    source = replace_once(
        source,
        """        self._emit_step("P", prefill_stats.num_new_seqs, prefill_stats.log_input_tokens,
                        prefill_stats.log_hit_tokens)
        now = time.perf_counter()
""",
        """        census = self.scheduler.request_census.snapshot()
        self._emit_step("P", prefill_stats.num_new_seqs, prefill_stats.log_input_tokens,
                        prefill_stats.log_hit_tokens)
        now = time.perf_counter()
""",
        "prefill census snapshot",
    )
    source = replace_once(
        source,
        """            f"{_CLR_RUN}#running-req: {prefill_stats.num_running_reqs.total}{_CLR_END}, "
            f"{_CLR_QUEUE}#queue-req: {len(self.scheduler.waiting_queue)}{_CLR_END}, "
""",
        """            f"{_CLR_RUN}#running-req: {census.running}{_CLR_END}, "
            f"{census.log_suffix()}"
            f"{_CLR_QUEUE}#queue-req: {len(self.scheduler.waiting_queue)}{_CLR_END}, "
""",
        "prefill census log line",
    )
    source = replace_once(
        source,
        """            "running_req": prefill_stats.num_running_reqs.total,
            "queue_req": len(self.scheduler.waiting_queue),
""",
        """            "running_req": census.running,
            "prefill_req": census.running_prefill,
            "generation_req": census.running_generation,
            "queued_req": census.queued,
            "blocked_req": census.blocked,
            "finishing_req": census.finishing,
            "queue_req": len(self.scheduler.waiting_queue),
""",
        "prefill census event",
    )
    source = replace_once(
        source,
        """            # Basics
            if (
                self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL
                and batch is not None
            ):
                # running_batch is never populated in PD prefill, so count the
                # current forward batch instead.
                self.stats.num_running_reqs = QueueCount.from_reqs(
                    batch.reqs, priority_enabled
                )
            else:
                self.stats.num_running_reqs = prefill_stats.num_running_reqs
""",
        """            # Basics: one census for every serving surface. In PD prefill
            # running_batch is never populated, but the census also reads the
            # forward batch, so no separate adapter is needed.
            self._apply_request_census(census)
""",
        "prefill census stats",
    )
    # Decode log line and event.
    source = replace_once(
        source,
        """        gap_latency = time.perf_counter() - self.last_decode_stats_tic
        self.last_decode_stats_tic = time.perf_counter()
        self.last_gen_throughput = self.num_generated_tokens / gap_latency

        self.num_generated_tokens = 0
        num_running_reqs = len(batch.reqs)
""",
        """        gap_latency = time.perf_counter() - self.last_decode_stats_tic
        self.last_decode_stats_tic = time.perf_counter()
        self.last_gen_throughput = self.num_generated_tokens / gap_latency

        self.num_generated_tokens = 0
        census = self.scheduler.request_census.snapshot()
        # Forward-row statistics stay separate from the request census.
        batch_rows = len(batch.reqs) if batch is not None else 0
        num_running_reqs = census.running
""",
        "decode census snapshot",
    )
    source = replace_once(
        source,
        """        if RECORD_STEP_TIME:
            self.step_time_dict[num_running_reqs].append(
                gap_latency / self.decode_log_interval
            )
""",
        """        if RECORD_STEP_TIME:
            self.step_time_dict[batch_rows].append(
                gap_latency / self.decode_log_interval
            )
""",
        "decode step time rows",
    )
    source = replace_once(
        source,
        """        msg = f"{_BATCH_UL}Decode batch{iter_msg}{_BATCH_UL_END}, {_CLR_RUN}#running-req: {num_running_reqs}{_CLR_END}, {token_usage_msg}"
""",
        """        msg = f"{_BATCH_UL}Decode batch{iter_msg}{_BATCH_UL_END}, {_CLR_RUN}#running-req: {num_running_reqs}{_CLR_END}, {census.log_suffix()}{token_usage_msg}"
""",
        "decode census log line",
    )
    source = replace_once(
        source,
        """        self._emit_batch_event("decode_batch", batch, {
            "running_req": num_running_reqs,
            "queue_req": len(self.scheduler.waiting_queue),
""",
        """        self._emit_batch_event("decode_batch", batch, {
            "running_req": num_running_reqs,
            "prefill_req": census.running_prefill,
            "generation_req": census.running_generation,
            "queued_req": census.queued,
            "blocked_req": census.blocked,
            "finishing_req": census.finishing,
            "queue_req": len(self.scheduler.waiting_queue),
""",
        "decode census event",
    )
    source = replace_once(
        source,
        """            # Basics
            self.stats.num_running_reqs = QueueCount.from_reqs(
                batch.reqs, priority_enabled
            )
""",
        """            # Basics: one census for every serving surface.
            self._apply_request_census(census)
""",
        "decode census stats",
    )
    # Idle path.
    source = replace_once(
        source,
        """        gauge_stale = self.stats.num_running_reqs.total != len(
            self.scheduler.running_batch.reqs
        )
        if (
""",
        """        census = self.scheduler.request_census.snapshot()
        gauge_stale = (
            self.stats.num_running_reqs.total != census.running
            or self.stats.num_prefill_reqs != census.running_prefill
            or self.stats.num_generation_reqs != census.running_generation
            or self.stats.num_queued_reqs != census.queued
            or self.stats.num_blocked_reqs != census.blocked
            or self.stats.num_finishing_reqs != census.finishing
            or self.stats.num_live_reqs != census.total
        )
        if (
""",
        "idle census staleness",
    )
    source = replace_once(
        source,
        """        priority_enabled = self.scheduler.enable_priority_scheduling
        self.stats.num_running_reqs = QueueCount.from_reqs(
            self.scheduler.running_batch.reqs, priority_enabled
        )
        self.stats.gen_throughput = 0
""",
        """        priority_enabled = self.scheduler.enable_priority_scheduling
        self._apply_request_census(census)
        self.stats.gen_throughput = 0
""",
        "idle census stats",
    )
    path.write_text(source)


def patch_tokenizer_manager(srt: Path) -> None:
    path = srt / "managers/tokenizer_manager.py"
    source = path.read_text()
    source = replace_once(
        source,
        "import uvloop\nimport zmq\n",
        "import uvloop\nimport weakref\nimport zmq\n",
        "tokenizer weakref import",
    )
    source = replace_once(
        source,
        """    def __init__(self, manager: "TokenizerManager"):
        self._manager = manager
        self._children: Dict[str, ReqState] = {}
        self._retired: Dict[str, None] = {}
""",
        """    def __init__(self, manager: "TokenizerManager"):
        self._manager = manager
        self._children: Dict[str, ReqState] = {}
        self._retired: Dict[str, None] = {}
        # Children whose terminal frame has started but not completed its
        # outward write. Scheduler occupancy excludes this set.
        self._http_drain: Dict[str, None] = {}
""",
        "OutwardStream drain init",
    )
    source = replace_once(
        source,
        """    @property
    def retired_rids(self) -> List[str]:
        return list(self._retired)
""",
        """    @property
    def retired_rids(self) -> List[str]:
        return list(self._retired)

    def note_http_drain_started(self, rid: str) -> None:
        \"\"\"The scheduler released this child; its terminal send is pending.\"\"\"
        if rid in self._children:
            self._http_drain.setdefault(rid, None)

    def note_http_drained(self, rid: str) -> None:
        self._http_drain.pop(rid, None)

    def http_drain_rids(self) -> List[str]:
        \"\"\"Retired children whose terminal HTTP frame is still being written.\"\"\"
        return list(self._http_drain)

    def finish_http_drain(self) -> None:
        \"\"\"Release every HTTP-only drain child once the response is done.

        The outer streaming response owns this boundary: it calls the method
        after its adapter's finish/usage/final sends complete (or on teardown),
        so a retired child is not reported as drained while the outer frame is
        still pending.  The tokenizer generator no longer clears a streaming
        child early.
        \"\"\"
        if not self._http_drain:
            return
        self._http_drain.clear()
        manager = getattr(self, "_manager", None)
        update = getattr(manager, "_update_outward_census", None)
        if update is not None:
            update()
""",
        "OutwardStream drain members",
    )
    source = replace_once(
        source,
        """    def init_running_status(self):
        # Request states
        self.rid_to_state: Dict[str, ReqState] = {}
""",
        """    def init_running_status(self):
        # Request states
        self.rid_to_state: Dict[str, ReqState] = {}
        # Outward responses that still own a transport lifecycle. Weak so a
        # finished response leaves no registry entry behind.
        self._outward_streams: "weakref.WeakSet[OutwardStream]" = weakref.WeakSet()
""",
        "tokenizer stream registry",
    )
    source = replace_once(
        source,
        """    def open_outward_stream(self) -> "OutwardStream":
        \"\"\"Create the child-RID lifecycle owner for one outward response.\"\"\"
        return OutwardStream(self)
""",
        """    def open_outward_stream(self) -> "OutwardStream":
        \"\"\"Create the child-RID lifecycle owner for one outward response.\"\"\"
        stream = OutwardStream(self)
        self._outward_streams.add(stream)
        return stream

    def outward_request_counts(self) -> Tuple[int, int]:
        \"\"\"(transport blocked, HTTP-only drain) for live outward responses.

        Blocked children are dispatched RIDs whose exact abort was sent and
        whose tokenizer state has not yet been removed by the scheduler's
        cleanup/ack. HTTP drain children were already released by the
        scheduler and only their terminal write is outstanding; they are not
        scheduler occupancy.
        \"\"\"
        blocked = 0
        http_drain = 0
        for stream in list(self._outward_streams):
            blocked += len(stream.blocked_rids())
            http_drain += len(stream.http_drain_rids())
        return blocked, http_drain

    def _update_outward_census(self) -> None:
        collector = getattr(self, "metrics_collector", None)
        if collector is None:
            return
        blocked, http_drain = self.outward_request_counts()
        collector.set_outward_request_counts(
            transport_blocked=blocked, http_drain=http_drain
        )
""",
        "tokenizer outward counts",
    )
    source = replace_once(
        source,
        """        state = self.rid_to_state.pop(rid, None)
        if state is not None and state.outward_stream is not None:
            state.outward_stream.note_retired(rid)
        return state
""",
        """        state = self.rid_to_state.pop(rid, None)
        if state is not None and state.outward_stream is not None:
            state.outward_stream.note_retired(rid)
        # Blocked children are released by exactly this removal.
        self._update_outward_census()
        return state
""",
        "_drop_req_state census update",
    )
    source = replace_once(
        source,
        """        if self.enable_metrics:
            for _ in pending:
                self.metrics_collector.observe_one_aborted_request(
                    self.metrics_collector.labels
                )
        return pending
""",
        """        self._update_outward_census()
        if self.enable_metrics:
            for _ in pending:
                self.metrics_collector.observe_one_aborted_request(
                    self.metrics_collector.labels
                )
        return pending
""",
        "exact abort census update",
    )
    # Drain lifecycle in the response generator.
    source = replace_once(
        source,
        """        stream = state.outward_stream if is_stream else None
        # The charge of a yielded item is released only when this generator
        # resumes, i.e. after the ASGI body write carrying it completed.
""",
        """        stream = state.outward_stream if is_stream else None
        # Drain tracking applies to non-streaming responses too, but does not
        # enable the streaming-only clocks and budgets.
        drain_stream = state.outward_stream
        # The charge of a yielded item is released only when this generator
        # resumes, i.e. after the ASGI body write carrying it completed.
""",
        "drain stream variable",
    )
    source = replace_once(
        source,
        """                        if abort_out is not None:
                            held = unreleased
                            unreleased = (0, 0)
                            yield abort_out
                            break
""",
        """                        if abort_out is not None:
                            held = unreleased
                            unreleased = (0, 0)
                            if drain_stream is not None:
                                drain_stream.note_http_drain_started(obj.rid)
                                self._update_outward_census()
                            yield abort_out
                            break
""",
        "abort terminal drain",
    )
    source = replace_once(
        source,
        """                    state.prefill_remaining = None
                    mark_content(out)
                    held = unreleased
                    unreleased = (0, 0)
                    yield out
                    last_out = time.monotonic()
                    break
""",
        """                    state.prefill_remaining = None
                    mark_content(out)
                    held = unreleased
                    unreleased = (0, 0)
                    if drain_stream is not None:
                        drain_stream.note_http_drain_started(obj.rid)
                        self._update_outward_census()
                    yield out
                    last_out = time.monotonic()
                    break
""",
        "finished terminal drain",
    )
    source = replace_once(
        source,
        """        finally:
            if held is not None:
                release(*held)
            release(*unreleased)
""",
        """        finally:
            if held is not None:
                release(*held)
            release(*unreleased)
            if drain_stream is not None and not is_stream:
                # A streaming response owns its drain entry through the outer
                # response's adapter finish, usage and final sends; only a
                # non-streaming result is drained here.
                drain_stream.note_http_drained(obj.rid)
                self._update_outward_census()
""",
        "terminal drain release",
    )
    path.write_text(source)


def patch_outward_response(srt: Path) -> None:
    path = srt / "entrypoints/outward_stream.py"
    source = path.read_text()
    source = replace_once(
        source,
        """        await super().__call__(scope, receive, send_with_deadline)
""",
        """        try:
            await super().__call__(scope, receive, send_with_deadline)
        finally:
            # The response owns the HTTP-only drain entry through its last
            # send (or teardown); clear it once when the response finishes.
            stream = scope.get(OUTWARD_STREAM_SCOPE_KEY)
            finish = getattr(stream, "finish_http_drain", None)
            if finish is not None:
                finish()
""",
        "outward response drain ownership",
    )
    compile(source, str(path), "exec")
    path.write_text(source)


def patch_v1_loads(srt: Path) -> None:
    path = srt / "entrypoints/v1_loads.py"
    source = path.read_text()
    source = replace_once(
        source,
        """def _format_loads_prometheus(load_results, include=None) -> Response:
""",
        """def _format_loads_prometheus(load_results, include=None, outward=None) -> Response:
""",
        "loads prometheus signature",
    )
    source = replace_once(
        source,
        """    lines = []
    for metric_name, samples in metric_samples.items():
""",
        """    if outward is not None:
        transport_blocked, http_drain = outward
        lines = [
            "# TYPE sglang_outward_transport_blocked_reqs gauge",
            f"sglang_outward_transport_blocked_reqs {transport_blocked}",
            "# TYPE sglang_outward_http_drain_reqs gauge",
            f"sglang_outward_http_drain_reqs {http_drain}",
        ]
    else:
        lines = []
    for metric_name, samples in metric_samples.items():
""",
        "loads prometheus outward lines",
    )
    source = replace_once(
        source,
        """    include_set = set(include_list) if include_list else None

    if format == "prometheus":
        return _format_loads_prometheus(load_results, include_set)
""",
        """    include_set = set(include_list) if include_list else None
    outward = tokenizer_manager.outward_request_counts()

    if format == "prometheus":
        return _format_loads_prometheus(load_results, include_set, outward)
""",
        "loads outward counts",
    )
    source = replace_once(
        source,
        """        "num_accelerators": _num_accelerators_per_dp_rank(
            get_parallel().tp_size,
            get_parallel().pp_size,
            get_parallel().dp_size,
            get_parallel().enable_dp_attention,
        ),
        "loads": loads,
""",
        """        "num_accelerators": _num_accelerators_per_dp_rank(
            get_parallel().tp_size,
            get_parallel().pp_size,
            get_parallel().dp_size,
            get_parallel().enable_dp_attention,
        ),
        # Frontend-owned transport lifecycle, deliberately outside the
        # scheduler census: a retired request with only its terminal HTTP
        # write left appears here and nowhere in ``loads``.
        "outward": {
            "transport_blocked_reqs": outward[0],
            "http_drain_reqs": outward[1],
        },
        "loads": loads,
""",
        "loads outward json",
    )
    path.write_text(source)


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
    srt = root / "python/sglang/srt"
    assert srt.is_dir(), f"missing srt tree: {srt}"
    write_census_module(srt)
    patch_load_snapshot(srt)
    patch_load_inquirer(srt)
    patch_scheduler(srt)
    patch_metrics_collector(srt)
    patch_metrics_reporter(srt)
    patch_tokenizer_manager(srt)
    patch_outward_response(srt)
    patch_v1_loads(srt)
    print("patch 71: one request census for loads, metrics and logs")


if __name__ == "__main__":
    main()
