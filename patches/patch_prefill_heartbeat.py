#!/usr/bin/env python3
"""Patch 65: request-scoped prefill completion comments on generation SSE."""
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


PREFILL_STREAM_OPEN = PrefillComment(": stream open\\n\\n")


class PrefillProgressOutput(BaseReq, kw_only=True):
    remaining: int


'''),
     before("    # Extra cache key for caller-defined request classification.\n    extra_key: Optional[Union",
            "    prefill_heartbeat: bool = field(default=False, init=False, repr=False)\n"),
     before("        cache[i] = sub\n        return sub\n\n\nclass TokenizedGenerateReqInput", "        sub.prefill_heartbeat = self.prefill_heartbeat\n"),
     after("    pp_prefetch_ticketed: bool = False\n", "    prefill_heartbeat: bool = False\n"))

edit("managers/scheduler",
     before("        if self.fsched is not None:\n            req.fsched_weight = recv_req.fsched_weight",
            "        req.prefill_heartbeat = recv_req.prefill_heartbeat\n"))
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

imports = after("from sglang.srt.managers.io_struct import (\n", "    PrefillProgressOutput,\n")
edit("managers/detokenizer_manager", imports,
     before("                (BatchEmbeddingOutput, self.handle_batch_embedding_out),",
            "                (PrefillProgressOutput, lambda progress: progress),\n"))
edit("managers/tokenizer_manager", imports,
     after("    PrefillProgressOutput,\n", "    PREFILL_STREAM_OPEN,\n    PrefillComment,\n"),
     before("    # For streaming output\n    last_output_offset:", "    prefill_progress: Optional[List[PrefillProgressOutput]] = None\n\n"),
     before("                (AbortReq, self._handle_abort_req),", "                (PrefillProgressOutput, self._handle_prefill_progress),\n"),
     before("    async def generate_request(\n", '''    def _handle_prefill_progress(self, progress: PrefillProgressOutput):
        state = self.rid_to_state.get(progress.rid)
        if (state is None or state.abort_sent or state.finished
                or not getattr(state.obj, "prefill_heartbeat", False)):
            return
        if state.prefill_progress is None:
            state.prefill_progress = []
        state.prefill_progress.append(progress)
        state.event.set()

'''),
     before("    ):\n        self.auto_create_handle_loop()\n\n        if isinstance(obj, GenerateReqInput)",
            "        *,\n        prefill_heartbeat: bool = False,\n"),
     before("        # Normalize the request\n", '''        if isinstance(obj, GenerateReqInput):
            obj.prefill_heartbeat = bool(prefill_heartbeat and obj.stream and envs.SGLANG_PREFILL_HEARTBEAT.get())

'''),
     after("                fsched_weight=obj.fsched_weight,\n", "                prefill_heartbeat=obj.prefill_heartbeat,\n"),
     ('        is_stream = getattr(obj, "stream", False)\n        while True:',
      '''        is_stream = getattr(obj, "stream", False)
        if getattr(obj, "prefill_heartbeat", False):
            # The waiter already owns its ReqState, even if a result arrives
            # while the HTTP server is flushing this first frame.
            yield PREFILL_STREAM_OPEN
        while True:'''),
     before("            # With incremental streaming, each chunk is a delta", '''            if state.prefill_progress is not None:
                progress, state.prefill_progress = state.prefill_progress, None
                for block in progress:
                    yield PrefillComment(f": prefilling, {block.remaining} tokens remaining\\n\\n")
                if not out_list:
                    continue

'''),
     ("                await self._wait_one_response(tmp_obj, request).__anext__()",
      '''                async for output in self._wait_one_response(tmp_obj, request):
                    if isinstance(output, PrefillComment):
                        yield output
                    else:
                        break'''),
     before("                    async for response in self._handle_batch_request(", "                    opened = False\n"),
     ('''                        obj, request, request_rids
                    ):
                        yield response''',
      '''                        obj, request, request_rids
                    ):
                        if response is PREFILL_STREAM_OPEN:
                            if opened:
                                continue
                            opened = True
                        yield response'''),
     ("                        result[\"index\"] = rid_to_index[result[\"meta_info\"][\"id\"]]",
      '''                        if not isinstance(result, PrefillComment):
                            result["index"] = rid_to_index[result["meta_info"]["id"]]'''))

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
