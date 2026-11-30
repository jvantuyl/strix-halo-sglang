#!/usr/bin/env python3
"""Patch 70: bounded outward streaming output and independent stream clocks.

One outward streaming response gets one budget and one clock set, independent
of how many child RIDs it fans out to:

* Every output the tokenizer hands to the response is charged one chunk plus
  its serialized size.  The charge is released only when the response asks for
  the next item, i.e. after the ASGI body write carrying the item completed.
  A blocked client therefore keeps its previous item charged while the
  scheduler keeps appending, and the bound covers queued items plus the write
  in flight (even when the queue itself is empty).
* A bound violation fails that stream explicitly through the exact-RID abort
  seam (patch 69).  The shared tokenizer receiver keeps dispatching; it never
  waits for the failed writer, and a healthy peer's outputs stay queued and
  ordered.
* `BoundedStreamingResponse` gives each non-empty ASGI body write a finite
  deadline.  An unfinished write past it fails the same stream and closes the
  response; the scheduler request is aborted while the client is still
  connected.
* First-model-content, write and heartbeat clocks are independent.  Heartbeat
  comments, progress events and adapter setup/usage frames are not model
  content and never restart the first-content clock.  Heartbeat count and
  elapsed bounds each stop comment emission on their own.

Defaults are conservative for legitimate long prefill/decode; the fixture
overrides them per case and the private trial may set the env knobs.  With no
stream (non-streaming responses) the historical path is unchanged.
"""
import sys
from pathlib import Path

SRT = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang") / "python/sglang/srt"


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    assert count == 1, f"expected one {label} anchor, got {count}: {old[:120]}"
    return source.replace(old, new, 1)


def edit(file: str, *pairs):
    path = SRT / (file + ".py")
    source = path.read_text()
    for old, new, label in pairs:
        source = replace_once(source, old, new, label)
    compile(source, str(path), "exec")
    path.write_text(source)


NEW_RESPONSE_MODULE = '''"""Bounded outward streaming writes (gfx1151 patch 70).

The tokenizer manager owns the producer-side budget of one outward streaming
response: every output it hands to the response is charged until the ASGI
write carrying it has completed.  This module supplies the matching response
class, which gives each non-empty body write a finite deadline and fails the
stream explicitly when a connected client stops reading.
"""

import asyncio
import logging
from typing import Optional

from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)

# The tokenizer manager publishes the per-response budget here so the HTTP
# response can read it without a second registry.  One outward response has
# one entry in its own ASGI scope.
OUTWARD_STREAM_SCOPE_KEY = "sglang.outward_stream"
DEFAULT_WRITE_DEADLINE_SECONDS = 120.0


class OutwardStreamWriteTimeout(TimeoutError):
    """An ASGI body write stayed unfinished past its write deadline."""


class BoundedStreamingResponse(StreamingResponse):
    """StreamingResponse whose body writes carry one outward-stream deadline."""

    async def __call__(self, scope, receive, send):
        async def send_with_deadline(message):
            # Header/empty terminal frames do not wait for client buffer
            # space in a way that can hold model output.
            if message.get("type") != "http.response.body" or not message.get(
                "body"
            ):
                await send(message)
                return
            # Resolve per send: the tokenizer creates the stream lazily, when
            # the body iterator first runs.
            stream = scope.get(OUTWARD_STREAM_SCOPE_KEY)
            deadline = (
                stream.write_deadline_seconds
                if stream is not None
                else DEFAULT_WRITE_DEADLINE_SECONDS
            )
            try:
                await asyncio.wait_for(send(message), deadline)
            except asyncio.TimeoutError:
                stream = scope.get(OUTWARD_STREAM_SCOPE_KEY)
                if stream is not None:
                    stream.fail(
                        "write_deadline",
                        f"no streaming write completed within {deadline:.1f}s; "
                        "the client is not reading the response",
                    )
                logger.warning(
                    "Outward stream write exceeded its %.1fs deadline; "
                    "closing the response (rids=%s)",
                    deadline,
                    list(stream.dispatched_rids[:4]) if stream is not None else [],
                )
                raise OutwardStreamWriteTimeout(
                    f"stream write deadline {deadline:.1f}s exceeded"
                ) from None

        await super().__call__(scope, receive, send_with_deadline)


def stream_from_scope(scope) -> Optional[object]:
    return scope.get(OUTWARD_STREAM_SCOPE_KEY)
'''


BOUNDS = '''# One streaming response owns these bounds.  A client that stops reading
# accumulates producer output in its ReqState, so both the pending handoff and
# the write in flight are charged against the same budget.  Defaults leave
# room for legitimate slow links and long contexts; fixtures override them.
OUTWARD_STREAM_MAX_PENDING_CHUNKS = envs.SGLANG_OUTWARD_STREAM_MAX_PENDING_CHUNKS.get()
OUTWARD_STREAM_MAX_PENDING_BYTES = envs.SGLANG_OUTWARD_STREAM_MAX_PENDING_BYTES.get()
OUTWARD_STREAM_WRITE_DEADLINE_SECONDS = (
    envs.SGLANG_OUTWARD_STREAM_WRITE_DEADLINE.get()
)
OUTWARD_STREAM_FIRST_CONTENT_SECONDS = (
    envs.SGLANG_OUTWARD_STREAM_FIRST_CONTENT_DEADLINE.get()
)
OUTWARD_STREAM_HEARTBEAT_MAX_COUNT = (
    envs.SGLANG_OUTWARD_STREAM_HEARTBEAT_MAX_COUNT.get()
)
OUTWARD_STREAM_HEARTBEAT_MAX_SECONDS = (
    envs.SGLANG_OUTWARD_STREAM_HEARTBEAT_MAX_SECONDS.get()
)
OUTWARD_STREAM_SCOPE_KEY = "sglang.outward_stream"


def _outward_output_bytes(out: Dict[Any, Any]) -> int:
    """Serialized-size estimate of one output at the producer handoff."""
    try:
        return len(json.dumps(out, default=str, separators=(",", ":")))
    except Exception:
        return 1024


# An over-budget terminal is rebuilt from these scalar fields only.  The
# usage counts keep the adapters' requested usage intact; the id keeps their
# chunk/error framing.  Payload-bearing fields (hidden states, routed experts,
# logprobs, sampling data, cached-token details), prompt token IDs and every
# unrecognised meta_info key are dropped, so the explicit error frame stays
# bounded no matter what the original terminal carried.
_OUTWARD_TERMINAL_META_KEYS = (
    "id",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "image_tokens",
    "audio_tokens",
    "video_tokens",
)
_OUTWARD_TERMINAL_ID_LIMIT = 64


def _outward_terminal_error(out: Dict[Any, Any], message: str) -> Dict[Any, Any]:
    """Replace an over-budget terminal output with the explicit error terminal.

    The terminal is the client's last frame; it is only accepted within the
    budget.  Its RID has already been retired when the producer sees it, so no
    scheduler abort echo can deliver the failure.  The adapter formats a
    streaming abort finish reason as a system error, keeping exactly one
    terminal error frame (and the model payload out of the response).
    """
    source = out.get("meta_info") or {}
    meta_info: Dict[Any, Any] = {}
    for key in _OUTWARD_TERMINAL_META_KEYS:
        value = source.get(key)
        if key == "id":
            if isinstance(value, str):
                meta_info[key] = value[:_OUTWARD_TERMINAL_ID_LIMIT]
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            meta_info[key] = value
    meta_info["finish_reason"] = {
        "type": "abort",
        "status_code": HTTPStatus.INTERNAL_SERVER_ERROR,
        "message": message,
    }
    return {"text": "", "output_ids": [], "meta_info": meta_info}


'''

ENV_DEFAULTS = '''    # Bounded outward streaming (patch 70).  One streaming response owns one
    # budget and one clock set; fixture/trial overrides only, not launch
    # defaults.
    SGLANG_OUTWARD_STREAM_MAX_PENDING_CHUNKS = EnvInt(2048)
    SGLANG_OUTWARD_STREAM_MAX_PENDING_BYTES = EnvInt(32 * 1024 * 1024)
    SGLANG_OUTWARD_STREAM_WRITE_DEADLINE = EnvFloat(120.0)
    SGLANG_OUTWARD_STREAM_FIRST_CONTENT_DEADLINE = EnvFloat(1800.0)
    SGLANG_OUTWARD_STREAM_HEARTBEAT_MAX_COUNT = EnvInt(512)
    SGLANG_OUTWARD_STREAM_HEARTBEAT_MAX_SECONDS = EnvFloat(1800.0)
'''


STREAM_MEMBERS = '''    def __init__(self, manager: "TokenizerManager"):
        self._manager = manager
        self._children: Dict[str, ReqState] = {}
        self._retired: Dict[str, None] = {}
        # Producer handoff charges.  Held until the consumer asks for the next
        # item, which happens only after the ASGI write completed.
        self.started_at = time.monotonic()
        self.pending_chunks = 0
        self.pending_bytes = 0
        self.max_pending_chunks = OUTWARD_STREAM_MAX_PENDING_CHUNKS
        self.max_pending_bytes = OUTWARD_STREAM_MAX_PENDING_BYTES
        self.write_deadline_seconds = OUTWARD_STREAM_WRITE_DEADLINE_SECONDS
        self.first_content_seconds = OUTWARD_STREAM_FIRST_CONTENT_SECONDS
        self.max_heartbeats = OUTWARD_STREAM_HEARTBEAT_MAX_COUNT
        self.heartbeat_seconds = OUTWARD_STREAM_HEARTBEAT_MAX_SECONDS
        self.first_content_at: Optional[float] = None
        self.heartbeats = 0
        self.failure: Optional[str] = None
        self.failure_message: Optional[str] = None

    def charge(self, nbytes: int) -> bool:
        """Charge one producer output; False means a pending bound is hit."""
        self.pending_chunks += 1
        self.pending_bytes += nbytes
        return (
            self.pending_chunks <= self.max_pending_chunks
            and self.pending_bytes <= self.max_pending_bytes
        )

    def release(self, chunks: int, nbytes: int) -> None:
        """Release charges after the consumer resumes past the sent item."""
        self.pending_chunks = max(0, self.pending_chunks - chunks)
        self.pending_bytes = max(0, self.pending_bytes - nbytes)

    def note_content(self) -> None:
        """The first actual model content ends the first-content clock."""
        if self.first_content_at is None:
            self.first_content_at = time.monotonic()

    def first_content_remaining(self) -> Optional[float]:
        if self.first_content_at is not None:
            return None
        return self.first_content_seconds - (time.monotonic() - self.started_at)

    def expire_first_content(self) -> bool:
        """Fail the stream once when the first-content deadline has passed.

        Shared by the ordinary response generator and the hidden ``n > 1``
        warmup: neither comments/setup frames nor the hidden child's own
        output satisfies or extends the original outward deadline.
        """
        if self.failure is not None:
            return False
        remaining = self.first_content_remaining()
        if remaining is None or remaining > 0:
            return False
        self.fail(
            "first_content_deadline",
            f"no model content within {self.first_content_seconds:.1f}s",
        )
        return True

    def note_heartbeat(self) -> bool:
        """Count one emitted heartbeat comment; False means a cap is hit."""
        if self.failure is not None:
            return False
        if self.heartbeats >= self.max_heartbeats:
            return False
        if time.monotonic() - self.started_at >= self.heartbeat_seconds:
            return False
        self.heartbeats += 1
        return True

    def fail(self, reason: str, message: str, *, status_code: int = 500) -> bool:
        """Fail this outward stream explicitly, once.

        The exact-RID abort keeps the affected children counted as blocked
        until the scheduler's ordinary cleanup/ack removes them.  The abort
        echo is the explicit terminal error frame for the client; a writer
        that is itself blocked is closed by the response's write deadline.
        """
        if self.failure is not None:
            return False
        self.failure = reason
        self.failure_message = message
        rids = self.abort(
            abort_message=message,
            finished_reason={
                "type": "abort",
                "status_code": status_code,
                "message": message,
            },
        )
        logger.warning(
            "Outward stream failed (%s): %s; aborted %s", reason, message, rids
        )
        return True

    def note_dispatched(self, rid: str, state: ReqState) -> None:'''


NEW_STREAM_FUNCTION = '''    async def _stream_one_response(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        state: ReqState,
        request: Optional[fastapi.Request] = None,
    ):
        # Not all request types have `stream` (e.g., EmbeddingReqInput). Default to non-streaming.
        is_stream = getattr(obj, "stream", False)
        idle_heartbeat = bool(getattr(obj, "prefill_heartbeat_idle", False))
        stream = state.outward_stream if is_stream else None
        # The charge of a yielded item is released only when this generator
        # resumes, i.e. after the ASGI body write carrying it completed.
        held: Optional[Tuple[int, int]] = None
        unreleased: Tuple[int, int] = (0, 0)

        def release(chunks: int, nbytes: int):
            if stream is not None and (chunks or nbytes):
                stream.release(chunks, nbytes)

        def charge_of(items):
            return (sum(c[0] for c in items), sum(c[1] for c in items))

        def heartbeat(frame: PrefillComment) -> bool:
            return stream is None or stream.note_heartbeat()

        def mark_content(out: dict):
            if stream is not None and (out.get("text") or out.get("output_ids")):
                stream.note_content()

        def expire_first_content():
            return stream is not None and stream.expire_first_content()

        last_out = time.monotonic()
        try:
            if getattr(obj, "prefill_heartbeat", False):
                # The waiter already owns its ReqState, even if a result arrives
                # while the HTTP server is flushing this first frame.
                if heartbeat(PREFILL_STREAM_OPEN):
                    yield PREFILL_STREAM_OPEN
                last_out = time.monotonic()
            while True:
                if held is not None:
                    release(*held)
                    held = None
                expire_first_content()
                timeout = _REQUEST_STATE_WAIT_TIMEOUT
                if idle_heartbeat:
                    timeout = min(
                        timeout,
                        max(
                            0.0,
                            PREFILL_IDLE_HEARTBEAT_SECONDS
                            - (time.monotonic() - last_out),
                        ),
                    )
                if stream is not None:
                    remaining = (
                        stream.first_content_remaining()
                        if stream.failure is None
                        else None
                    )
                    if remaining is not None:
                        timeout = min(timeout, max(0.0, remaining))
                try:
                    await asyncio.wait_for(state.event.wait(), timeout=timeout)
                except asyncio.TimeoutError:
                    if (
                        request is not None
                        and not obj.background
                        and await request.is_disconnected()
                    ):
                        # Abort the request for disconnected requests (non-streaming, waiting queue)
                        self.abort_request(obj.rid)
                        # Use exception to kill the whole call stack and asyncio task
                        raise ValueError(
                            f"Request is disconnected from the client side (type 1). Abort request {obj.rid=}"
                        )
                    if expire_first_content():
                        continue
                    if (
                        idle_heartbeat
                        and time.monotonic() - last_out
                        >= PREFILL_IDLE_HEARTBEAT_SECONDS
                    ):
                        frame = self._idle_prefill_comment((obj.rid,))
                        if heartbeat(frame):
                            yield frame
                        last_out = time.monotonic()
                    continue

                # Drain all pending outputs atomically.
                out_list = state.out_list
                state.out_list = []
                charges = state.outward_charges
                state.outward_charges = []
                unreleased = charge_of(charges)
                finished = state.finished
                state.event.clear()

                if state.prefill_progress is not None:
                    progress, state.prefill_progress = state.prefill_progress, None
                    for block in progress:
                        frame = _prefill_comment(
                            "prefilling", tokens_remaining=block.remaining
                        )
                        if heartbeat(frame):
                            yield frame
                        last_out = time.monotonic()
                    if not out_list:
                        release(*unreleased)
                        unreleased = (0, 0)
                        continue

                # With incremental streaming, each chunk is a delta — coalesce
                # multiple queued chunks to avoid dropping token ids.
                incremental_stream = is_stream and self.incremental_streaming_output
                if incremental_stream and len(out_list) > 1:
                    out = self._coalesce_streaming_chunks(
                        out_list,
                        obj.rid,
                        state.customized_info_accumulated.keys(),
                    )
                else:
                    out = out_list[-1]

                # Resolve deferred text for non-incremental streaming.
                # _handle_batch_output sets "text": None on intermediate chunks
                # to avoid O(n) string rebuild per step (O(n^2) total).
                if (
                    is_stream
                    and not incremental_stream
                    and "text" in out
                    and out["text"] is None
                ):
                    out["text"] = state.get_text()

                # Flattened so the downstream finished/logging/metrics logic is shared.
                if out.get("beam_results"):
                    if not finished:
                        # Intermediate beam output; skip until finished.
                        release(*unreleased)
                        unreleased = (0, 0)
                        continue
                    out = build_beam_search_out(out)

                if finished:
                    # Record response sent time right before we log finished results and metrics.
                    if not state.time_stats.response_sent_to_client_time:
                        state.time_stats.set_response_sent_to_client_time()
                        out["meta_info"]["response_sent_to_client_ts"] = (
                            state.time_stats.get_response_sent_to_client_realtime()
                        )
                    self.request_logger.log_finished_request(
                        obj,
                        out,
                        request=request,
                    )

                    if self.request_metrics_exporter_manager.exporter_enabled():
                        asyncio.create_task(
                            self.request_metrics_exporter_manager.write_record(obj, out)
                        )

                    # Check if this was an abort/error created by scheduler
                    if isinstance(out["meta_info"].get("finish_reason"), dict):
                        abort_out = await self._handle_abort_finish_reason(
                            out, state, is_stream
                        )
                        if abort_out is not None:
                            held = unreleased
                            unreleased = (0, 0)
                            yield abort_out
                            break

                    state.prefill_remaining = None
                    mark_content(out)
                    held = unreleased
                    unreleased = (0, 0)
                    yield out
                    last_out = time.monotonic()
                    break

                if is_stream:
                    # Record response sent time right before we send response.
                    if not state.time_stats.response_sent_to_client_time:
                        state.time_stats.set_response_sent_to_client_time()
                        out["meta_info"]["response_sent_to_client_ts"] = (
                            state.time_stats.get_response_sent_to_client_realtime()
                        )
                    # The first decode output ends the initial-prefill phase; an
                    # idle gap after it is neutral waiting, not stale progress.
                    state.prefill_remaining = None
                    mark_content(out)
                    held = unreleased
                    unreleased = (0, 0)
                    yield out
                    last_out = time.monotonic()
                else:
                    release(*unreleased)
                    unreleased = (0, 0)
                    if (
                        request is not None
                        and not obj.background
                        and await request.is_disconnected()
                    ):
                        # Abort the request for disconnected requests (non-streaming, running)
                        self.abort_request(obj.rid)
                        # Use exception to kill the whole call stack and asyncio task
                        raise ValueError(
                            f"Request is disconnected from the client side (type 3). Abort request {obj.rid=}"
                        )
        finally:
            if held is not None:
                release(*held)
            release(*unreleased)
'''


def patch_tokenizer_manager() -> None:
    edit(
        "environ",
        (
            "    SGLANG_PREFILL_HEARTBEAT = EnvBool(False)\n",
            "    SGLANG_PREFILL_HEARTBEAT = EnvBool(False)\n" + ENV_DEFAULTS,
            "outward stream env defaults",
        ),
    )
    edit(
        "managers/tokenizer_manager",
        (
            "PREFILL_IDLE_HEARTBEAT_SECONDS = 15.0\n",
            "PREFILL_IDLE_HEARTBEAT_SECONDS = 15.0\n\n\n" + BOUNDS,
            "bounds",
        ),
        (
            '''    def __init__(self, manager: "TokenizerManager"):
        self._manager = manager
        self._children: Dict[str, ReqState] = {}
        self._retired: Dict[str, None] = {}

    def note_dispatched(self, rid: str, state: ReqState) -> None:''',
            STREAM_MEMBERS,
            "OutwardStream members",
        ),
        (
            '''        outward_stream = None
        if isinstance(obj, GenerateReqInput):
            outward_stream = self.open_outward_stream()
            obj.outward_stream = outward_stream
''',
            '''        outward_stream = None
        if isinstance(obj, GenerateReqInput):
            outward_stream = self.open_outward_stream()
            obj.outward_stream = outward_stream
            # The streaming response reads its budget from its own ASGI scope.
            scope = getattr(request, "scope", None) if request is not None else None
            if scope is not None:
                scope[OUTWARD_STREAM_SCOPE_KEY] = outward_stream
''',
            "stream scope",
        ),
        (
            '''    outward_stream: Optional["OutwardStream"] = None

    prefill_progress''',
            '''    outward_stream: Optional["OutwardStream"] = None
    # (chunks, bytes) of outputs queued in out_list but not yet sent.
    outward_charges: List[Tuple[int, int]] = dataclasses.field(default_factory=list)

    prefill_progress''',
            "ReqState charges",
        ),
        (
            '''            if out_dict is not None:
                state.out_list.append(out_dict)
                pending_notify[rid] = state
''',
            '''            if out_dict is not None:
                stream = getattr(state, "outward_stream", None)
                if (
                    stream is not None
                    and getattr(state.obj, "stream", False)
                    and stream.failure is None
                ):
                    nbytes = _outward_output_bytes(out_dict)
                    if not stream.charge(nbytes):
                        stream.release(1, nbytes)
                        message = (
                            "stream output backlog exceeded "
                            f"({stream.pending_chunks} chunks / "
                            f"{stream.pending_bytes} bytes pending)"
                        )
                        if state.finished:
                            # Output that fits stays charged through its send
                            # completion; an over-budget terminal is replaced
                            # by the explicit error terminal instead of being
                            # retained and sent as a success.  Its RID is
                            # already retired, so the abort below cannot echo:
                            # the adapter formats this dict for the client.
                            out_dict = _outward_terminal_error(out_dict, message)
                        else:
                            # The newest output is the excess; the stream fails
                            # explicitly and the abort echo is the terminal
                            # frame.
                            out_dict = None
                        stream.fail("output_backlog", message)
                    else:
                        state.outward_charges.append((1, nbytes))
                elif stream is not None and stream.failure is not None:
                    # Already failed explicitly; do not retain more model
                    # output for a stream that is being torn down.
                    out_dict = None
                if out_dict is not None:
                    state.out_list.append(out_dict)
                    pending_notify[rid] = state
''',
            "producer charge",
        ),
        (
            '''                tokenized_obj.stream = False
                self._init_req_state(tmp_obj, outward_stream=outward_stream)''',
            '''                tokenized_obj.stream = False
                # The hidden n>1 warmup child has no outward writer, so its
                # output never enters the response's pending budget.
                tmp_obj.stream = False
                self._init_req_state(tmp_obj, outward_stream=outward_stream)''',
            "warmup stream flag",
        ),
    )

    path = SRT / "managers/tokenizer_manager.py"
    source = path.read_text()
    start = source.index("    async def _stream_one_response(")
    end = source.index("    async def _handle_batch_request(", start)
    source = source[:start] + NEW_STREAM_FUNCTION + "\n" + source[end:]
    source = replace_once(
        source,
        '''    async def _stream_with_idle(self, gen, rids):
        """Forward one child generator, adding the outward idle floor."""''',
        '''    async def _stream_with_idle(
        self, gen, rids, stream=None, idle_heartbeat=True
    ):
        """Forward one child generator, adding the outward idle floor.

        The hidden n>1 warmup has no adapter of its own, so this wrapper also
        carries the outward stream's first-model-content deadline.
        """''',
        "_stream_with_idle docstring",
    )
    source = replace_once(
        source,
        '''                remaining = PREFILL_IDLE_HEARTBEAT_SECONDS - (
                    time.monotonic() - last_out
                )
                done, _ = await asyncio.wait(
                    {task}, timeout=max(0.0, remaining)
                )
                if task not in done:
                    yield self._idle_prefill_comment(rids)
                    last_out = time.monotonic()
                    continue''',
        '''                timeout = None
                if idle_heartbeat:
                    timeout = max(
                        0.0,
                        PREFILL_IDLE_HEARTBEAT_SECONDS
                        - (time.monotonic() - last_out),
                    )
                if stream is not None and stream.failure is None:
                    remaining = stream.first_content_remaining()
                    if remaining is not None:
                        remaining = max(0.0, remaining)
                        timeout = (
                            remaining if timeout is None else min(timeout, remaining)
                        )
                done, _ = await asyncio.wait({task}, timeout=timeout)
                if task not in done:
                    # The hidden n>1 warmup also carries the outward
                    # first-model-content deadline; comments, setup and the
                    # hidden child's own output never satisfy it.
                    if stream is not None and stream.expire_first_content():
                        continue
                    if idle_heartbeat:
                        frame = self._idle_prefill_comment(rids)
                        if stream is None or stream.note_heartbeat():
                            yield frame
                        last_out = time.monotonic()
                    continue''',
        "_stream_with_idle deadline and heartbeat",
    )
    source = replace_once(
        source,
        '''                try:
                    output = task.result()
                except StopAsyncIteration:
                    return
                yield output''',
        '''                try:
                    output = task.result()
                except StopAsyncIteration:
                    return
                except fastapi.HTTPException as exc:
                    if stream is None or stream.failure is None:
                        raise
                    # The hidden warmup child is non-streaming, so the pin
                    # raises instead of yielding an abort terminal.  The
                    # failure belongs to the outer response, whose adapter
                    # needs the explicit error terminal as a dict.
                    yield {
                        "text": "",
                        "output_ids": [],
                        "meta_info": {
                            "id": rids[0],
                            "finish_reason": {
                                "type": "abort",
                                "status_code": HTTPStatus.INTERNAL_SERVER_ERROR,
                                "message": stream.failure_message
                                or str(exc.detail),
                            },
                        },
                    }
                    return
                yield output''',
        "_stream_with_idle warmup error terminal",
    )
    source = replace_once(
        source,
        '''                if getattr(obj, "prefill_heartbeat_idle", False):
                    stream = self._stream_with_idle(
                        self._wait_one_response(tmp_obj, request),
                        (tmp_obj.rid,),
                    )
                else:
                    stream = self._wait_one_response(tmp_obj, request)
                async for output in stream:
                    if isinstance(output, PrefillComment):
                        yield output
                    else:
                        break''',
        '''                if (
                    getattr(obj, "prefill_heartbeat_idle", False)
                    or outward_stream is not None
                ):
                    stream = self._stream_with_idle(
                        self._wait_one_response(tmp_obj, request),
                        (tmp_obj.rid,),
                        outward_stream,
                        idle_heartbeat=bool(
                            getattr(obj, "prefill_heartbeat_idle", False)
                        ),
                    )
                else:
                    stream = self._wait_one_response(tmp_obj, request)
                async for output in stream:
                    if isinstance(output, PrefillComment):
                        yield output
                    else:
                        if (
                            outward_stream is not None
                            and outward_stream.failure is not None
                        ):
                            # The hidden warmup failed this outward stream;
                            # its explicit error terminal is the response's.
                            yield output
                        break
                # The loop reads the warmup result, not the child's stream;
                # close the wrapper instead of leaving it suspended.
                await stream.aclose()
                if outward_stream is not None and outward_stream.failure is not None:
                    return''',
        "_stream_with_idle warmup enforcement",
    )
    source = replace_once(
        source,
        '''            async for response in self._stream_batch_responses(
                generators, rids,
                idle_heartbeat=bool(getattr(obj, "prefill_heartbeat_idle", False)),
            ):''',
        '''            async for response in self._stream_batch_responses(
                generators, rids,
                idle_heartbeat=bool(getattr(obj, "prefill_heartbeat_idle", False)),
                stream=outward_stream,
            ):''',
        "_stream_batch_responses call",
    )
    source = replace_once(
        source,
        "    async def _stream_batch_responses(self, generators, rids, idle_heartbeat=False):",
        "    async def _stream_batch_responses(\n"
        "        self, generators, rids, idle_heartbeat=False, stream=None\n"
        "    ):",
        "_stream_batch_responses signature",
    )
    source = replace_once(
        source,
        '''                if idle_heartbeat and not done:
                    yield self._idle_prefill_comment(rids)
                    last_out = time.monotonic()
                    continue''',
        '''                if idle_heartbeat and not done:
                    frame = self._idle_prefill_comment(rids)
                    if stream is None or stream.note_heartbeat():
                        yield frame
                    last_out = time.monotonic()
                    continue''',
        "_stream_batch_responses heartbeat",
    )
    compile(source, str(path), "exec")
    path.write_text(source)


def patch_responses() -> None:
    (SRT / "entrypoints/outward_stream.py").write_text(NEW_RESPONSE_MODULE)

    edit(
        "entrypoints/openai/serving_chat",
        (
            "from fastapi.responses import ORJSONResponse, StreamingResponse\n",
            "from fastapi.responses import ORJSONResponse, StreamingResponse\n\n"
            "from sglang.srt.entrypoints.outward_stream import BoundedStreamingResponse\n",
            "chat import",
        ),
        (
            "        return StreamingResponse(\n"
            "            prepend_first_chunk(),",
            "        return BoundedStreamingResponse(\n"
            "            prepend_first_chunk(),",
            "chat response",
        ),
    )
    edit(
        "entrypoints/openai/serving_completions",
        (
            "from fastapi.responses import ORJSONResponse, StreamingResponse\n",
            "from fastapi.responses import ORJSONResponse, StreamingResponse\n\n"
            "from sglang.srt.entrypoints.outward_stream import BoundedStreamingResponse\n",
            "completions import",
        ),
        (
            "        return StreamingResponse(\n"
            "            prepend_first_chunk(),",
            "        return BoundedStreamingResponse(\n"
            "            prepend_first_chunk(),",
            "completions response",
        ),
    )
    edit(
        "entrypoints/anthropic/serving",
        (
            "from fastapi.responses import JSONResponse, StreamingResponse\n",
            "from fastapi.responses import JSONResponse, StreamingResponse\n\n"
            "from sglang.srt.entrypoints.outward_stream import BoundedStreamingResponse\n",
            "anthropic import",
        ),
        (
            "        return StreamingResponse(\n"
            "            self._generate_anthropic_stream(",
            "        return BoundedStreamingResponse(\n"
            "            self._generate_anthropic_stream(",
            "anthropic response",
        ),
    )
    edit(
        "entrypoints/http_server",
        (
            "from fastapi.responses import ORJSONResponse, Response, StreamingResponse\n",
            "from fastapi.responses import ORJSONResponse, Response, StreamingResponse\n\n"
            "from sglang.srt.entrypoints.outward_stream import BoundedStreamingResponse\n",
            "http_server import",
        ),
        (
            '''        return StreamingResponse(
            stream_results(),
            media_type="text/event-stream",
            background=_global_state.tokenizer_manager.create_abort_task(obj),
        )''',
            '''        return BoundedStreamingResponse(
            stream_results(),
            media_type="text/event-stream",
            background=_global_state.tokenizer_manager.create_abort_task(obj),
        )''',
            "generate response",
        ),
        (
            '''    if isinstance(result, AsyncGenerator):
        return StreamingResponse(
            result,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )''',
            '''    if isinstance(result, AsyncGenerator):
        return BoundedStreamingResponse(
            result,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )''',
            "responses response",
        ),
    )


def main() -> None:
    patch_tokenizer_manager()
    patch_responses()
    for path in (
        SRT / "managers/tokenizer_manager.py",
        SRT / "entrypoints/outward_stream.py",
        SRT / "entrypoints/openai/serving_chat.py",
        SRT / "entrypoints/openai/serving_completions.py",
        SRT / "entrypoints/anthropic/serving.py",
        SRT / "entrypoints/http_server.py",
    ):
        compile(path.read_text(), str(path), "exec")
    print("patch 70: bounded outward streaming output and independent stream clocks")


if __name__ == "__main__":
    main()
