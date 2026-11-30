#!/usr/bin/env python3
"""Patch 69: exact-RID dispatch/abort/retirement for one outward stream.

The pin aborts a request by matching ``req.rid.startswith(recv_req.rid)``
unless ``abort_all`` is set.  That administrative contract is right for a
client disconnect (``abort_request(rid)``) and for a control-plane abort, but
it is wrong for a failed outward response: aborting child ``abc`` also hits a
live ``abc-peer`` that merely shares the prefix, and a repeated failure can
re-abort siblings that already finished or already received their abort.

This patch adds the exact seam the streaming transport needs:

* ``AbortReq.exact_rids`` with ``AbortReq.matches(rid)``.  When the set is
  present it is the whole target list (no prefix match); without it the
  historical ``abort_all`` / ``rid`` prefix semantics are unchanged.
* ``OutwardStream`` registers a child RID only when ``_mark_state_dispatched``
  runs, i.e. after ``_dispatch_to_scheduler`` accepted it, and retires it when
  the tokenizer removes that child's ``rid_to_state`` entry (normal finish,
  the scheduler's abort echo, or a terminal error frame).  A transport abort
  therefore stays visible as blocked until the existing cleanup path has
  actually released the request.
* ``abort_outward_stream`` / ``_abort_rids_exact`` send one exact-RID
  ``AbortReq`` for the still-live dispatched children only.  Repeated failure
  and a racing finish are skipped, and no unrelated prefix-matching RID is
  ever part of the message.  The failure cleanup path uses the same exact
  abort instead of one prefix abort per RID.

The scheduler keeps the pin's cleanup mechanics (waiting pop, grammar queue,
chunked-prefill deferral, running-batch ``to_finish``) and only changes the
predicate it matches with.  A deferred chunked abort replays the saved abort
spec only for an ``exact_rids`` transport abort; a legacy prefix or
``abort_all`` request keeps the pin's ``AbortReq(rid=req.rid)`` retry, so a
newly admitted peer is never swept by the original broad selector.

Applies to both build profiles: the seam changes no selection, capacity,
cache or serving setting, and without an exact-RID abort nothing changes.
"""
import sys
from pathlib import Path

SRT = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang") / "python/sglang/srt"


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    assert count == 1, f"expected one {label} anchor, got {count}: {old[:120]}"
    return source.replace(old, new, 1)


def replace_all(source: str, old: str, new: str, expected: int, label: str) -> str:
    count = source.count(old)
    assert count == expected, (
        f"expected {expected} {label} anchors, got {count}: {old[:120]}"
    )
    return source.replace(old, new)


def patch_io_struct() -> None:
    path = SRT / "managers/io_struct.py"
    source = path.read_text()
    source = replace_once(
        source,
        '''class AbortReq(BaseReq, kw_only=True):
    # Whether to abort all requests
    abort_all: bool = False
    # The finished reason data (from BaseFinishReason.to_json())
    finished_reason: Optional[FinishReasonDict] = None
    abort_message: Optional[str] = None
    weight_versions: Optional[WeightVersionSpans] = None

    def __post_init__(self):
        # FIXME: This is a hack to keep the same with the old code
        if self.rid is None:
            self.rid = ""
''',
        '''class AbortReq(BaseReq, kw_only=True):
    # Whether to abort all requests
    abort_all: bool = False
    # The finished reason data (from BaseFinishReason.to_json())
    finished_reason: Optional[FinishReasonDict] = None
    abort_message: Optional[str] = None
    weight_versions: Optional[WeightVersionSpans] = None
    # Exact target RIDs for a transport abort.  When set, membership is the
    # whole contract: it never prefix-matches another request, and `rid` is
    # unused (the tokenizer sends "").  When None, `abort_all`/`rid` keep the
    # historical administrative prefix semantics.
    exact_rids: Optional[List[str]] = None

    def __post_init__(self):
        # FIXME: This is a hack to keep the same with the old code
        if self.rid is None:
            self.rid = ""

    def matches(self, rid: str) -> bool:
        """Whether this abort targets the request `rid`."""
        if self.exact_rids is not None:
            return rid in self.exact_rids
        return self.abort_all or rid.startswith(self.rid)
''',
        "AbortReq",
    )
    path.write_text(source)


def patch_scheduler() -> None:
    path = SRT / "managers/scheduler.py"
    source = path.read_text()

    source = replace_once(
        source,
        '''        self.chunked_req = None
        self._pending_chunked_abort_req = None
        self.is_mixed_chunk = (
''',
        '''        self.chunked_req = None
        self._pending_chunked_abort_req = None
        self._pending_chunked_abort_spec = None
        self.is_mixed_chunk = (
''',
        "pending chunked abort init",
    )

    source = replace_once(
        source,
        '''        if (chunked_req := self.chunked_req) is not None:
            if recv_req.abort_all or chunked_req.rid.startswith(recv_req.rid):
                self._pending_chunked_abort_req = chunked_req
''',
        '''        if (chunked_req := self.chunked_req) is not None:
            if recv_req.matches(chunked_req.rid):
                self._pending_chunked_abort_req = chunked_req
                # Only an exact transport abort replays its target set after
                # the chunk finishes.  A legacy prefix/abort-all request must
                # keep the pin's req.rid retry below, so a request admitted in
                # between cannot be swept by the original broad selector.
                if recv_req.exact_rids is not None:
                    self._pending_chunked_abort_spec = recv_req
                else:
                    self._pending_chunked_abort_spec = None
''',
        "chunked abort target",
    )

    source = replace_all(
        source,
        "if recv_req.abort_all or req.rid.startswith(recv_req.rid):",
        "if recv_req.matches(req.rid):",
        3,
        "queue abort match",
    )
    source = replace_all(
        source,
        "if recv_req.abort_all or decode_req.req.rid.startswith(recv_req.rid):",
        "if recv_req.matches(decode_req.req.rid):",
        2,
        "decode queue abort match",
    )
    source = replace_once(
        source,
        "if recv_req.abort_all or decode_req.rid.startswith(recv_req.rid):",
        "if recv_req.matches(decode_req.rid):",
        "retracted decode abort match",
    )
    source = replace_once(
        source,
        '''            if not req.finished() and (
                recv_req.abort_all or req.rid.startswith(recv_req.rid)
            ):
''',
        '''            if not req.finished() and recv_req.matches(req.rid):
''',
        "running abort match",
    )
    source = replace_once(
        source,
        '''        if self.dllm_config is not None:
            for req in self.dllm_manager.pop_aborted_reqs(
                recv_req.abort_all, recv_req.rid
            ):
''',
        '''        if self.dllm_config is not None:
            for req in self.dllm_manager.pop_aborted_reqs(recv_req):
''',
        "dllm abort target",
    )

    source = replace_once(
        source,
        '''        req = self._pending_chunked_abort_req
        if req is None:
            return
        if self.chunked_req is not req:
            # Already past chunked prefill; the running-batch abort path handles
            # it. Drop the marker once the request is actually gone.
            if req.finished() or not req.kv.holds_kv:
                self._pending_chunked_abort_req = None
                return
            # The request moved to another scheduler queue after abort_request
            # deferred it, so retry against its current location.
            self._pending_chunked_abort_req = None
            self.abort_request(AbortReq(rid=req.rid))
            return
''',
        '''        req = self._pending_chunked_abort_req
        if req is None:
            return
        if self.chunked_req is not req:
            # Already past chunked prefill; the running-batch abort path handles
            # it. Drop the marker once the request is actually gone.
            if req.finished() or not req.kv.holds_kv:
                self._pending_chunked_abort_req = None
                self._pending_chunked_abort_spec = None
                return
            # The request moved to another scheduler queue after abort_request
            # deferred it, so retry against its current location.  An exact
            # transport abort replays its saved RID set; a legacy prefix or
            # abort-all request keeps the pin's req.rid retry.
            spec = self._pending_chunked_abort_spec or AbortReq(rid=req.rid)
            self._pending_chunked_abort_req = None
            self._pending_chunked_abort_spec = None
            self.abort_request(spec)
            return
''',
        "deferred chunked abort retry",
    )
    source = replace_once(
        source,
        '''        self.chunked_req = None
        self._pending_chunked_abort_req = None
        self.ipc_channels.send_to_tokenizer.send_output(_make_abort_req(req), req)
''',
        '''        self.chunked_req = None
        self._pending_chunked_abort_req = None
        self._pending_chunked_abort_spec = None
        self.ipc_channels.send_to_tokenizer.send_output(_make_abort_req(req), req)
''',
        "deferred chunked abort clear",
    )

    path.write_text(source)


def patch_abort_helpers() -> None:
    path = SRT / "constrained/grammar_manager.py"
    source = path.read_text()
    source = replace_once(
        source,
        "            if recv_req.abort_all or req.rid.startswith(recv_req.rid):",
        "            if recv_req.matches(req.rid):",
        "grammar queue abort match",
    )
    path.write_text(source)

    path = SRT / "dllm/mixin/scheduler.py"
    source = path.read_text()
    source = replace_once(
        source,
        '''    def pop_aborted_reqs(self, abort_all: bool, rid: str) -> List[Req]:
        aborted_reqs: List[Req] = []
        seen: Set[int] = set()

        for queue_name in ("waiting_queue", "staging_queue"):
            queue = getattr(self, queue_name)
            kept_queue = []
            for req in queue:
                if abort_all or req.rid.startswith(rid):
''',
        '''    def pop_aborted_reqs(self, recv_req) -> List[Req]:
        aborted_reqs: List[Req] = []
        seen: Set[int] = set()

        for queue_name in ("waiting_queue", "staging_queue"):
            queue = getattr(self, queue_name)
            kept_queue = []
            for req in queue:
                if recv_req.matches(req.rid):
''',
        "dllm abort match",
    )
    path.write_text(source)

    path = SRT / "disaggregation/encoder/receiver.py"
    source = path.read_text()
    source = replace_once(
        source,
        "            if not (recv_req.abort_all or waiting_req.rid.startswith(recv_req.rid)):",
        "            if not recv_req.matches(waiting_req.rid):",
        "encoder waiting abort match",
    )
    path.write_text(source)


def patch_tokenizer_manager() -> None:
    path = SRT / "managers/tokenizer_manager.py"
    source = path.read_text()

    source = replace_once(
        source,
        '''    dispatched: bool = False
    abort_sent: bool = False

    prefill_progress: Optional[List[PrefillProgressOutput]] = None
''',
        '''    dispatched: bool = False
    abort_sent: bool = False
    # The outward response this child was actually dispatched for, if any.
    # Retirement follows this state's removal from rid_to_state.
    outward_stream: Optional["OutwardStream"] = None

    prefill_progress: Optional[List[PrefillProgressOutput]] = None
''',
        "ReqState stream field",
    )

    source = replace_once(
        source,
        '''def _slice_streaming_output_meta_info(
''',
        '''class OutwardStream:
    """Exact child-RID lifecycle of one outward streaming response.

    A child is registered when its tokenized request actually reached the
    scheduler (``_mark_state_dispatched``), not when the handler created its
    ``ReqState``. Retirement follows the tokenizer's existing ``rid_to_state``
    removal: normal finish, the scheduler's abort echo, or a terminal error
    frame.  A transport abort therefore stays visible as blocked until the
    existing cleanup path has released the request.
    """

    def __init__(self, manager: "TokenizerManager"):
        self._manager = manager
        self._children: Dict[str, ReqState] = {}
        self._retired: Dict[str, None] = {}

    def note_dispatched(self, rid: str, state: ReqState) -> None:
        self._children.setdefault(rid, state)

    def note_retired(self, rid: str) -> None:
        if rid in self._children:
            self._retired.setdefault(rid, None)

    @property
    def dispatched_rids(self) -> List[str]:
        return list(self._children)

    def live_rids(self) -> List[str]:
        """Dispatched children still owned by the tokenizer and not aborting."""
        return [
            rid
            for rid in self._children
            if rid in self._manager.rid_to_state
            and not self._manager.rid_to_state[rid].abort_sent
        ]

    def blocked_rids(self) -> List[str]:
        """Children whose abort was sent and whose cleanup is still pending."""
        return [
            rid
            for rid in self._children
            if rid in self._manager.rid_to_state
            and self._manager.rid_to_state[rid].abort_sent
        ]

    @property
    def retired_rids(self) -> List[str]:
        return list(self._retired)

    def abort(self, **kwargs) -> List[str]:
        """Abort exactly this stream's live dispatched children, once."""
        return self._manager.abort_outward_stream(self, **kwargs)


def _slice_streaming_output_meta_info(
''',
        "OutwardStream class",
    )

    source = replace_once(
        source,
        '''        state = self.rid_to_state.get(rid)
        if state is not None:
            state.dispatched = True

    async def _send_batch_request(
''',
        '''        state = self.rid_to_state.get(rid)
        if state is not None:
            state.dispatched = True
            if state.outward_stream is not None:
                state.outward_stream.note_dispatched(rid, state)

    def _drop_req_state(self, rid: str) -> Optional[ReqState]:
        """Remove one tokenizer request state and retire it from its stream."""
        state = self.rid_to_state.pop(rid, None)
        if state is not None and state.outward_stream is not None:
            state.outward_stream.note_retired(rid)
        return state

    async def _send_batch_request(
''',
        "_mark_state_dispatched",
    )

    source = replace_once(
        source,
        '''    def abort_request(self, rid: str = "", abort_all: bool = False):
''',
        '''    def open_outward_stream(self) -> "OutwardStream":
        """Create the child-RID lifecycle owner for one outward response."""
        return OutwardStream(self)

    def abort_outward_stream(
        self,
        stream: "OutwardStream",
        *,
        abort_message: Optional[str] = None,
        finished_reason: Optional[dict] = None,
    ) -> List[str]:
        """Abort exactly this outward stream's live dispatched children."""
        return self._abort_rids_exact(
            stream.live_rids(),
            abort_message=abort_message,
            finished_reason=finished_reason,
        )

    def _abort_rids_exact(
        self,
        rids: Iterable[str],
        *,
        abort_message: Optional[str] = None,
        finished_reason: Optional[dict] = None,
    ) -> List[str]:
        """Send one exact-RID abort for requests that are still live.

        Unlike ``abort_request``'s administrative ``rid`` prefix match (and
        ``abort_all``), this never targets a request merely because its RID
        starts with one of these.  A child that is already aborting or was
        removed by a racing finish is skipped, so a repeated failure cannot
        send a duplicate abort or sweep an unrelated prefix-matching request.
        """
        pending: List[str] = []
        for rid in dict.fromkeys(rids):
            state = self.rid_to_state.get(rid)
            if state is not None and not state.abort_sent:
                pending.append(rid)
        if not pending:
            return []
        for rid in pending:
            self.rid_to_state[rid].abort_sent = True
        req = AbortReq(
            rid="",
            exact_rids=pending,
            abort_message=abort_message,
            finished_reason=finished_reason,
        )
        try:
            self._dispatch_to_scheduler(req)
        except BaseException:
            for rid in pending:
                state = self.rid_to_state.get(rid)
                if state is not None:
                    state.abort_sent = False
            raise
        if self.enable_metrics:
            for _ in pending:
                self.metrics_collector.observe_one_aborted_request(
                    self.metrics_collector.labels
                )
        return pending

    def abort_request(self, rid: str = "", abort_all: bool = False):
''',
        "exact abort methods",
    )

    source = replace_once(
        source,
        '''        self._init_req_state(obj, request)
        request_rids = {obj.rid} if obj.is_single else set(obj.rid)
''',
        '''        outward_stream = None
        if isinstance(obj, GenerateReqInput):
            outward_stream = self.open_outward_stream()
            obj.outward_stream = outward_stream
        self._init_req_state(obj, request, outward_stream=outward_stream)
        request_rids = {obj.rid} if obj.is_single else set(obj.rid)
''',
        "generate_request stream",
    )

    source = replace_once(
        source,
        '''                    async for response in self._handle_batch_request(
                        obj, request, request_rids
                    ):
''',
        '''                    async for response in self._handle_batch_request(
                        obj, request, request_rids, outward_stream
                    ):
''',
        "batch stream pass-through",
    )

    source = replace_once(
        source,
        '''    async def _handle_batch_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request] = None,
        request_rids: Optional[set[str]] = None,
    ):
''',
        '''    async def _handle_batch_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request] = None,
        request_rids: Optional[set[str]] = None,
        outward_stream: Optional["OutwardStream"] = None,
    ):
''',
        "_handle_batch_request signature",
    )
    source = replace_all(
        source,
        "self._init_req_state(tmp_obj)",
        "self._init_req_state(tmp_obj, outward_stream=outward_stream)",
        2,
        "batch child state init",
    )

    source = replace_once(
        source,
        '''            if state.obj.rid in self.rid_to_state:
                del self.rid_to_state[state.obj.rid]
''',
        '''            self._drop_req_state(state.obj.rid)
''',
        "abort finish state removal",
    )
    source = replace_once(
        source,
        '''                self.rid_to_state[objs[i].rid].time_stats.set_finished_time()
                del self.rid_to_state[objs[i].rid]
''',
        '''                self.rid_to_state[objs[i].rid].time_stats.set_finished_time()
                self._drop_req_state(objs[i].rid)
''',
        "fanout parent state removal",
    )
    source = replace_once(
        source,
        '''                self._emit_req_finished(rid, state, recv_obj, meta_info, i)  # gfx1151 patch 35
                del self.rid_to_state[rid]
''',
        '''                self._emit_req_finished(rid, state, recv_obj, meta_info, i)  # gfx1151 patch 35
                self._drop_req_state(rid)
''',
        "batch output state removal",
    )
    source = replace_once(
        source,
        '''        del self.rid_to_state[recv_obj.rid]

        state.out_list.append(out)
''',
        '''        self._drop_req_state(recv_obj.rid)

        state.out_list.append(out)
''',
        "abort echo state removal",
    )

    source = replace_once(
        source,
        '''    def _init_req_state(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request] = None,
    ):
''',
        '''    def _init_req_state(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request] = None,
        *,
        outward_stream: Optional["OutwardStream"] = None,
    ):
''',
        "_init_req_state signature",
    )
    source = replace_once(
        source,
        '''            state = ReqState([], False, asyncio.Event(), sub_obj, time_stats)
''',
        '''            state = ReqState(
                [],
                False,
                asyncio.Event(),
                sub_obj,
                time_stats,
                outward_stream=outward_stream,
            )
''',
        "ReqState construction",
    )

    source = replace_once(
        source,
        '''    def _release_req_states_on_failure(self, rids: Iterable[str]):
        """Release rid_to_state entries created for a failed handler.

        Undelivered states are removed locally. Dispatched requests are aborted
        and retained until the scheduler response removes them.
        """
        for rid in rids:
            state = self.rid_to_state.get(rid)
            if state is not None:
                if state.dispatched:
                    try:
                        self.abort_request(rid)
                    except Exception:
                        logger.exception(
                            "Failed to abort request %s during cleanup", rid
                        )
                else:
                    del self.rid_to_state[rid]
            dispatch_ready = self.encoder_dispatch_ready.pop(rid, None)
            if dispatch_ready is not None:
                dispatch_ready.set()
''',
        '''    def _release_req_states_on_failure(self, rids: Iterable[str]):
        """Release rid_to_state entries created for a failed handler.

        Undelivered states are removed locally. Dispatched requests are
        aborted by exact RID (never the administrative prefix match) and
        retained until the scheduler response removes them.
        """
        dispatched: List[str] = []
        for rid in rids:
            state = self.rid_to_state.get(rid)
            if state is not None:
                if state.dispatched:
                    dispatched.append(rid)
                else:
                    self._drop_req_state(rid)
            dispatch_ready = self.encoder_dispatch_ready.pop(rid, None)
            if dispatch_ready is not None:
                dispatch_ready.set()
        if dispatched:
            try:
                self._abort_rids_exact(dispatched)
            except Exception:
                logger.exception(
                    "Failed to abort requests during cleanup: %s", dispatched
                )
''',
        "_release_req_states_on_failure",
    )

    path.write_text(source)


def main() -> None:
    patch_io_struct()
    patch_scheduler()
    patch_abort_helpers()
    patch_tokenizer_manager()
    for path in (
        SRT / "managers/io_struct.py",
        SRT / "managers/scheduler.py",
        SRT / "managers/tokenizer_manager.py",
        SRT / "constrained/grammar_manager.py",
        SRT / "dllm/mixin/scheduler.py",
        SRT / "disaggregation/encoder/receiver.py",
    ):
        compile(path.read_text(), str(path), "exec")
    print("patch 69: exact-RID outward stream abort and retirement seam")


if __name__ == "__main__":
    main()
