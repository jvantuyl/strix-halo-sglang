#!/usr/bin/env python3
"""Patch 65: JSON SSE heartbeats for streamed generation (opt-in).

The opening comment is emitted after frontend validation and dispatch, before
scheduler admission. Scheduler-confirmed initial-queue membership and committed
admission travel on the existing output IPC path, completed prefill blocks
report actual remaining tokens, and one idle deadline per outward stream
covers queue, inter-chunk and decode silence. Every heartbeat is one compact
JSON object on an SSE comment line; data frames are untouched.
"""
import sys
from pathlib import Path

SRT = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang") / "python/sglang/srt"


def edit(file, *pairs):
    path = SRT / (file + ".py")
    source = path.read_text()
    for old, new in pairs:
        assert source.count(old) == 1, (file, old)
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


def before(anchor, addition):
    return anchor, addition + anchor


def after(anchor, addition):
    return anchor, anchor + addition


edit("environ", before("    SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES =", "    SGLANG_PREFILL_HEARTBEAT = EnvBool(False)\n"))
edit("managers/io_struct",
     before("class MMInputsProcessError(", '''class PrefillComment(str):
    """Internal marker; only generation SSE adapters opt in."""


PREFILL_STREAM_OPEN = PrefillComment(': {"type":"heartbeat","state":"open"}\\n\\n')


class PrefillProgressOutput(BaseReq, kw_only=True):
    remaining: int


class PrefillQueueStatusOutput(BaseReq, kw_only=True):
    """Initial wait-queue membership transition for one request."""

    queued: bool
    earlier_queue_entries: Optional[int] = None


'''),
     before("    # Extra cache key for caller-defined request classification.\n    extra_key: Optional[Union",
            "    prefill_heartbeat: bool = field(default=False, init=False, repr=False)\n"
            "    # Only the outward stream owns the idle deadline; batch children do not.\n"
            "    prefill_heartbeat_idle: bool = field(default=False, init=False, repr=False)\n"),
     before("        cache[i] = sub\n        return sub\n\n\nclass TokenizedGenerateReqInput",
            "        sub.prefill_heartbeat = self.prefill_heartbeat\n"
            "        sub.prefill_heartbeat_idle = False\n"),
     after("    pp_prefetch_ticketed: bool = False\n", "    prefill_heartbeat: bool = False\n"))

edit("managers/scheduler",
     after("    PdRoleSwitchReqInput,\n", "    PrefillQueueStatusOutput,\n"),
     before("        if self.fsched is not None:\n            req.fsched_weight = recv_req.fsched_weight",
            "        req.prefill_heartbeat = recv_req.prefill_heartbeat\n"),
     after("            self.waiting_queue.append(req)\n"
           "            req.time_stats.set_wait_queue_entry_time()\n"
           "            req.arrival_processed_tokens = self.processed_tokens_counter\n",
           '''            if (
                req.prefill_heartbeat
                and not is_retracted
                and not req.finished()
                and not getattr(req, "_prefill_heartbeat_queued", False)
            ):
                # One snapshot at initial queue entry. Under fsched this is
                # "entries present before this one", not a live rank.
                req._prefill_heartbeat_queued = True
                self.output_streamer.send_to_detokenizer.send_output(
                    PrefillQueueStatusOutput(
                        rid=req.rid,
                        queued=True,
                        earlier_queue_entries=max(0, len(self.waiting_queue) - 1),
                    ),
                    req,
                )
'''),
     before("    def _reject_sampling_mask_request(", '''    def _notify_prefill_admitted(self, reqs):
        """Committed departure from the initial wait queue."""
        for req in reqs:
            if req.prefill_heartbeat and getattr(req, "_prefill_heartbeat_queued", False):
                req._prefill_heartbeat_queued = False
                self.output_streamer.send_to_detokenizer.send_output(
                    PrefillQueueStatusOutput(rid=req.rid, queued=False), req
                )

'''),
     after("        self.waiting_queue = [x for x in self.waiting_queue if x not in can_run_set]\n",
           "        self._notify_prefill_admitted(can_run_list)\n"))
edit("managers/schedule_batch",
     after("        self.stream = stream\n", "        self.prefill_heartbeat = False\n"),
     before("            seq_lens_cpu=self.seq_lens_cpu,\n            enable_overlap=", "            encoder_lens_cpu=self.encoder_lens_cpu,\n"))

edit("managers/scheduler_components/batch_result_processor",
     before("from sglang.srt.managers.schedule_batch import (",
            "from sglang.srt.managers.io_struct import PrefillProgressOutput\n"),
     before("                if req.inflight_middle_chunks <= 0:\n                    req.time_stats.set_prefill_finished_time()\n\n",
            '''                if (
                    req.prefill_heartbeat and not req.output_ids and not req.finished()
                    and req.to_finish is None and req not in (batch.decoding_reqs or ())
                ):
                    # Use the completed batch's CPU lengths, never the live Req's
                    # extend_range: overlap may already have advanced that range.
                    end = int(batch.seq_lens_cpu[i])
                    if batch.encoder_lens_cpu is not None:
                        end += batch.encoder_lens_cpu[i]
                    self.output_streamer.send_to_detokenizer.send_output(
                        PrefillProgressOutput(rid=req.rid, remaining=max(0, len(req.origin_input_ids) - end)),
                        req,
                    )

'''))

edit("managers/detokenizer_manager",
     after("from sglang.srt.managers.io_struct import (\n",
           "    PrefillProgressOutput,\n    PrefillQueueStatusOutput,\n"),
     before("                (BatchEmbeddingOutput, self.handle_batch_embedding_out),",
            "                (PrefillProgressOutput, lambda progress: progress),\n"
            "                (PrefillQueueStatusOutput, lambda status: status),\n"))

edit("managers/tokenizer_manager",
     after("from sglang.srt.managers.io_struct import (\n",
           "    PrefillProgressOutput,\n    PrefillQueueStatusOutput,\n"
           "    PREFILL_STREAM_OPEN,\n    PrefillComment,\n"),
     after("_REQUEST_STATE_WAIT_TIMEOUT = envs.SGLANG_REQUEST_STATE_WAIT_TIMEOUT.get()\n",
           '''
# Silence allowed on an outward streaming response before one heartbeat
# comment covers queue, inter-chunk and decode stalls.
PREFILL_IDLE_HEARTBEAT_SECONDS = 15.0


def _prefill_comment(state: str, **fields) -> PrefillComment:
    body = {"type": "heartbeat", "state": state}
    body.update(fields)
    return PrefillComment(": " + json.dumps(body, separators=(",", ":")) + "\\n\\n")
'''),
     before("    # For streaming output\n    last_output_offset:", '''    prefill_progress: Optional[List[PrefillProgressOutput]] = None

    # Initial-queue phase. `done` is set by a committed admission or real
    # prefill progress; a later queued=True is then stale and ignored.
    prefill_queue_queued: bool = False
    prefill_queue_done: bool = False
    prefill_queue_entries: Optional[int] = None
    # Last completed initial-prefill block, or None before any and after the
    # first decode output.
    prefill_remaining: Optional[int] = None

'''),
     before("                (AbortReq, self._handle_abort_req),",
            "                (PrefillProgressOutput, self._handle_prefill_progress),\n"
            "                (PrefillQueueStatusOutput, self._handle_prefill_queue_status),\n"),
     before("    async def generate_request(\n", '''    def _handle_prefill_progress(self, progress: PrefillProgressOutput):
        state = self.rid_to_state.get(progress.rid)
        if (state is None or state.abort_sent or state.finished
                or not getattr(state.obj, "prefill_heartbeat", False)):
            return
        state.prefill_queue_done = True
        state.prefill_queue_queued = False
        state.prefill_queue_entries = None
        state.prefill_remaining = progress.remaining
        if state.prefill_progress is None:
            state.prefill_progress = []
        state.prefill_progress.append(progress)
        state.event.set()

    def _handle_prefill_queue_status(self, status: PrefillQueueStatusOutput):
        state = self.rid_to_state.get(status.rid)
        if (state is None or state.abort_sent or state.finished
                or not getattr(state.obj, "prefill_heartbeat", False)):
            return
        if status.queued:
            if state.prefill_queue_done:
                return
            state.prefill_queue_queued = True
            state.prefill_queue_entries = status.earlier_queue_entries
        else:
            state.prefill_queue_done = True
            state.prefill_queue_queued = False
            state.prefill_queue_entries = None

    def _idle_prefill_comment(self, rids) -> PrefillComment:
        """Render the latest request-scoped phase for one outward stream."""
        queued, remaining = [], []
        for rid in rids:
            state = self.rid_to_state.get(rid)
            if state is None or state.finished or state.abort_sent:
                continue
            if state.prefill_queue_queued:
                queued.append(state.prefill_queue_entries)
            if state.prefill_remaining is not None:
                remaining.append(state.prefill_remaining)
        if queued:
            fields = {}
            # Fanout children can enter at different snapshots; a shared
            # number would invent a rank, so leave it out.
            if queued and None not in queued and len(set(queued)) == 1:
                fields["earlier_queue_entries"] = queued[0]
            return _prefill_comment("queued", **fields)
        if remaining:
            fields = {}
            if len(set(remaining)) == 1:
                fields["tokens_remaining"] = remaining[0]
            return _prefill_comment("prefilling", **fields)
        return _prefill_comment("waiting")

    async def _stream_with_idle(self, gen, rids):
        """Forward one child generator, adding the outward idle floor."""
        task = asyncio.create_task(gen.__anext__())
        last_out = time.monotonic()
        try:
            while True:
                remaining = PREFILL_IDLE_HEARTBEAT_SECONDS - (
                    time.monotonic() - last_out
                )
                done, _ = await asyncio.wait(
                    {task}, timeout=max(0.0, remaining)
                )
                if task not in done:
                    yield self._idle_prefill_comment(rids)
                    last_out = time.monotonic()
                    continue
                try:
                    output = task.result()
                except StopAsyncIteration:
                    return
                yield output
                last_out = time.monotonic()
                task = asyncio.create_task(gen.__anext__())
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await gen.aclose()

'''),
     before("    ):\n        self.auto_create_handle_loop()\n\n        if isinstance(obj, GenerateReqInput)",
            "        *,\n        prefill_heartbeat: bool = False,\n"),
     before("        # Normalize the request\n", '''        if isinstance(obj, GenerateReqInput):
            obj.prefill_heartbeat = bool(prefill_heartbeat and obj.stream and envs.SGLANG_PREFILL_HEARTBEAT.get())

'''),
     ("        # Normalize the request\n        obj.normalize_batch_and_arguments()\n",
      "        # Normalize the request\n        obj.normalize_batch_and_arguments()\n"
      "        if isinstance(obj, GenerateReqInput):\n"
      "            # The single-request waiter or the batch fanout harness owns the\n"
      "            # one idle deadline; per-item children do not.\n"
      "            obj.prefill_heartbeat_idle = obj.prefill_heartbeat\n"),
     after("                fsched_weight=obj.fsched_weight,\n", "                prefill_heartbeat=obj.prefill_heartbeat,\n"),
     ("        is_stream = getattr(obj, \"stream\", False)\n        while True:\n"
      "            try:\n"
      "                await asyncio.wait_for(\n"
      "                    state.event.wait(), timeout=_REQUEST_STATE_WAIT_TIMEOUT\n"
      "                )\n"
      "            except asyncio.TimeoutError:\n"
      "                if (\n"
      "                    request is not None\n"
      "                    and not obj.background\n"
      "                    and await request.is_disconnected()\n"
      "                ):\n"
      "                    # Abort the request for disconnected requests (non-streaming, waiting queue)\n"
      "                    self.abort_request(obj.rid)\n"
      "                    # Use exception to kill the whole call stack and asyncio task\n"
      "                    raise ValueError(\n"
      "                        f\"Request is disconnected from the client side (type 1). Abort request {obj.rid=}\"\n"
      "                    )\n"
      "                continue\n",
      '''        is_stream = getattr(obj, "stream", False)
        idle_heartbeat = bool(getattr(obj, "prefill_heartbeat_idle", False))
        last_out = time.monotonic()
        if getattr(obj, "prefill_heartbeat", False):
            # The waiter already owns its ReqState, even if a result arrives
            # while the HTTP server is flushing this first frame.
            yield PREFILL_STREAM_OPEN
            last_out = time.monotonic()
        while True:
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
                if (
                    idle_heartbeat
                    and time.monotonic() - last_out
                    >= PREFILL_IDLE_HEARTBEAT_SECONDS
                ):
                    yield self._idle_prefill_comment((obj.rid,))
                    last_out = time.monotonic()
                continue
'''),
     before("            # With incremental streaming, each chunk is a delta", '''            if state.prefill_progress is not None:
                progress, state.prefill_progress = state.prefill_progress, None
                for block in progress:
                    yield _prefill_comment(
                        "prefilling", tokens_remaining=block.remaining
                    )
                    last_out = time.monotonic()
                if not out_list:
                    continue

'''),
     ("                yield out\n                break\n\n            if is_stream:",
      "                state.prefill_remaining = None\n"
      "                yield out\n"
      "                last_out = time.monotonic()\n"
      "                break\n\n            if is_stream:"),
     ("                    out[\"meta_info\"][\"response_sent_to_client_ts\"] = (\n"
      "                        state.time_stats.get_response_sent_to_client_realtime()\n"
      "                    )\n"
      "                yield out\n"
      "            else:",
      "                    out[\"meta_info\"][\"response_sent_to_client_ts\"] = (\n"
      "                        state.time_stats.get_response_sent_to_client_realtime()\n"
      "                    )\n"
      "                # The first decode output ends the initial-prefill phase; an\n"
      "                # idle gap after it is neutral waiting, not stale progress.\n"
      "                state.prefill_remaining = None\n"
      "                yield out\n"
      "                last_out = time.monotonic()\n"
      "            else:"),
     ("                await self._wait_one_response(tmp_obj, request).__anext__()",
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
                        break'''),
     before("                    async for response in self._handle_batch_request(", "                    opened = False\n"),
     ('''                    async for response in self._handle_batch_request(
                        obj, request, request_rids
                    ):
                        yield response''',
      '''                    async for response in self._handle_batch_request(
                        obj, request, request_rids
                    ):
                        if response is PREFILL_STREAM_OPEN:
                            if opened:
                                continue
                            opened = True
                        yield response'''),
     ("            async for response in self._stream_batch_responses(generators, rids):\n",
      "            async for response in self._stream_batch_responses(\n"
      "                generators, rids,\n"
      "                idle_heartbeat=bool(getattr(obj, \"prefill_heartbeat_idle\", False)),\n"
      "            ):\n"),
     ('''    async def _stream_batch_responses(self, generators, rids):
        rid_to_index = {rid: i for i, rid in enumerate(rids)}
        task_map = {asyncio.create_task(gen.__anext__()): gen for gen in generators}
        try:
            while task_map:
                done, _ = await asyncio.wait(
                    task_map.keys(), return_when=asyncio.FIRST_COMPLETED
                )

                for task in done:
                    gen = task_map.pop(task)
                    try:
                        result = task.result()
                        result["index"] = rid_to_index[result["meta_info"]["id"]]
                        yield result
                        new_task = asyncio.create_task(gen.__anext__())
                        task_map[new_task] = gen
                    except StopAsyncIteration:
                        pass''',
      '''    async def _stream_batch_responses(self, generators, rids, idle_heartbeat=False):
        rid_to_index = {rid: i for i, rid in enumerate(rids)}
        task_map = {asyncio.create_task(gen.__anext__()): gen for gen in generators}
        last_out = time.monotonic()
        try:
            while task_map:
                timeout = None
                if idle_heartbeat:
                    timeout = max(
                        0.0,
                        PREFILL_IDLE_HEARTBEAT_SECONDS
                        - (time.monotonic() - last_out),
                    )
                done, _ = await asyncio.wait(
                    task_map.keys(),
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if idle_heartbeat and not done:
                    yield self._idle_prefill_comment(rids)
                    last_out = time.monotonic()
                    continue

                for task in done:
                    gen = task_map.pop(task)
                    try:
                        result = task.result()
                        if not isinstance(result, PrefillComment):
                            result["index"] = rid_to_index[result["meta_info"]["id"]]
                        yield result
                        last_out = time.monotonic()
                        new_task = asyncio.create_task(gen.__anext__())
                        task_map[new_task] = gen
                    except StopAsyncIteration:
                        pass'''))

# Keep comments out of every data parser, including the first-chunk/HTTP 400
# boundary, usage accounting, and Responses' tool-event buffering.
flat_import = ("from sglang.srt.managers.io_struct import GenerateReqInput\n",
               "from sglang.srt.managers.io_struct import GenerateReqInput, PrefillComment\n")
for endpoint in ("chat", "completions"):
    edit("entrypoints/openai/serving_" + endpoint, flat_import,
         ('''                adapted_request, raw_request
            ):
                index = content.get("index", 0)''',
          '''                adapted_request, raw_request, prefill_heartbeat=True
            ):
                if isinstance(content, PrefillComment):
                    stream_started = True
                    yield content
                    continue
                index = content.get("index", 0)'''))

edit("entrypoints/anthropic/serving",
     before('            if not sse_line.startswith("data: "):', '''            if sse_line.startswith(":"):
                yield sse_line
                continue
'''))
edit("entrypoints/http_server", after("from sglang.srt.managers.io_struct import (\n", "    PrefillComment,\n"),
     ('''                    obj, request
                ):
                    yield b"data: "''',
      '''                    obj, request, prefill_heartbeat=True
                ):
                    if isinstance(out, PrefillComment):
                        yield out.encode("ascii")
                        continue
                    yield b"data: "'''))
edit("entrypoints/openai/serving_responses", flat_import,
     ('''                adapted_request, raw_request
            )

            async for res in generator:
''', '''                adapted_request, raw_request, prefill_heartbeat=adapted_request.stream
            )

            async for res in generator:
                if isinstance(res, PrefillComment):
                    yield res
                    continue
'''),
     before("            for message in ctx.messages[num_messages:]:", '''            if isinstance(ctx, PrefillComment):
                yield ctx
                continue
'''),
     before("                if isinstance(ctx, dict):\n                    chunk = ctx", '''                if isinstance(ctx, PrefillComment):
                    yield ctx
                    continue
'''),
     ('            if not can_call_tools:\n                yield event', '            if not can_call_tools or event.startswith(":"):\n                yield event'))
