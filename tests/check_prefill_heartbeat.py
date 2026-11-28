"""CPU test in the serving image. No model, GPU, or production endpoint needed."""
import asyncio
import json
import os
import socket
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import httpx
import torch
import uvicorn
from fastapi import FastAPI, Request

# The ROCm wheel probes device 0 at import; this fixture runs without /dev/kfd.
if not torch.cuda.is_available():
    torch.version.hip = None

from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
from sglang.srt.entrypoints.openai import serving_chat, serving_completions, serving_responses
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, CompletionRequest, ResponsesRequest
from sglang.srt.managers import io_struct as io, tokenizer_manager as tm
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor
from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper

OPEN = b": stream open\n\n"


class Heartbeat(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = m = object.__new__(tm.TokenizerManager)
        m.tokenizer = None
        m.auto_create_handle_loop = m._set_default_priority = Mock()
        m.is_pause_cond, m.is_pause = asyncio.Condition(), False
        m.model_update_lock = NS(reader_lock=nullcontext())  # concurrent readers
        m._validate_and_resolve_lora = AsyncMock()
        m.rid_to_state, m.encoder_dispatch_ready = {}, {}
        m.request_logger = Mock()
        m.request_metrics_exporter_manager = Mock()
        m.request_metrics_exporter_manager.exporter_enabled.return_value = False
        m.incremental_streaming_output = True
        m.preferred_sampling_params = {}
        m.model_config = NS(vocab_size=128)
        m.sampling_params_class = tm.SamplingParams
        m._tokenize_one_request = AsyncMock(side_effect=lambda obj: m._create_tokenized_object(obj, "", obj.input_ids))
        m.create_abort_task = Mock(return_value=None)
        self.dispatched = asyncio.Event()
        self.sent = {}

        async def dispatch(obj):
            self.sent[obj.rid] = obj
            m._mark_state_dispatched(obj.rid)
            self.dispatched.set()

        def init(obj, request=None):
            if getattr(obj, "is_single", True) is False:
                for i in range(len(obj.rid)):
                    init(obj[i])
                return
            stats = Mock(response_sent_to_client_time=0)
            stats.get_response_sent_to_client_realtime.return_value = 100.0
            m.rid_to_state[obj.rid] = tm.ReqState([], False, asyncio.Event(), obj, stats)

        m._init_req_state, m._send_one_request = init, dispatch
        self.start_patch(patch.object(tm, "get_schedule", return_value=NS(schedule_policy="lpm")))
        self.start_patch(patch.object(tm, "get_disagg", return_value=NS(language_only=False, disaggregation_transfer_backend=None)))
        self.start_patch(patch.dict(os.environ, SGLANG_PREFILL_HEARTBEAT="1"))
        serving = NS(incremental_streaming_output=True, stream_response_default_include_usage=True,
                     return_input_ids=False, return_output_ids=False, enable_cache_report=False)
        for mod in (serving_chat, serving_completions, serving_responses):
            self.start_patch(patch.object(mod, "get_serving", return_value=serving))
        self.chat = object.__new__(serving_chat.OpenAIServingChat)
        self.comp = object.__new__(serving_completions.OpenAIServingCompletion)
        self.chat.tokenizer_manager = self.comp.tokenizer_manager = m
        self.chat._control_token_ids = self.chat.reasoning_parser = self.chat.tool_call_parser = None
        self.chat.chat_encoding_spec = None
        self.req = ChatCompletionRequest(model="fixture", messages=[{"role": "user", "content": "hi"}])
        self.detok = object.__new__(DetokenizerManager)
        self.detok.init_request_dispatcher()

    def start_patch(self, p):
        result = p.start()
        self.addCleanup(p.stop)
        return result

    @staticmethod
    def obj(rid, stream=True):
        return io.GenerateReqInput(rid=rid, input_ids=list(range(19)), stream=stream)

    def finish(self, rid):
        state = self.manager.rid_to_state.pop(rid)
        state.out_list.append(dict(text="hello", output_ids=[11], meta_info=dict(
            id=rid, prompt_tokens=19, completion_tokens=1, finish_reason={"type": "stop"})))
        state.finished = True
        state.event.set()

    def block(self, rid, end, *, tail=False, aborted=False, retracted=False, enc=0):
        """Run the real prefill result loop. The live Req is already one block ahead."""
        row = Mock(rid=rid, origin_input_ids=range(19), output_ids=[], extend_range=NS(end=19),
                   prefill_heartbeat=self.sent[rid].prefill_heartbeat, to_finish=None, http_worker_ipc="worker",
                   is_retracted=retracted, inflight_middle_chunks=int(end < 19), beam_group=None,
                   return_sampling_mask=False, grammar=None)
        row.finished.return_value = aborted
        batch = NS(reqs=[row], seq_lens_cpu=[end - enc], encoder_lens_cpu=[enc] if enc else None,
                   return_logprob=False, return_hidden_states=False, prefill_stats=None,
                   decoding_reqs=[row] if tail else [], spec_algorithm=Mock(), forward_iter=1)
        result = Mock(next_token_ids=torch.tensor([11]), logits_output=None, auxiliary_host_output=None,
                      indexer_topk_output=None, routed_experts_output=None)
        processor = Mock(is_generation=True)
        sender = SenderWrapper(Mock())
        processor.output_streamer.send_to_detokenizer = sender
        received = []

        def send(sock, msg):
            result.copy_done.synchronize.assert_called_once()
            msg = self.detok._request_dispatcher(io.msgpack_decode(io.msgpack_encode(msg)))
            self.assertEqual((msg.rid, msg.http_worker_ipc), (rid, "worker"))
            self.manager._handle_prefill_progress(msg)
            received.append(msg.remaining)

        mod = SchedulerBatchResultProcessor.__module__
        with patch(SenderWrapper.__module__ + ".sock_send", side_effect=send), \
             patch(mod + ".maybe_cache_unfinished_req"), patch(mod + ".get_memory", return_value=NS(enable_hisparse=False)):
            SchedulerBatchResultProcessor.process_batch_result_prefill(processor, batch, result)
        return received

    async def test_wire(self):
        # Real uvicorn/Starlette transport and installed chat handler. No
        # scheduler result is released until the client has read the first bytes.
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat(raw: Request):
            return await self.chat._handle_streaming_request(self.obj("wire"), self.req, raw)

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(5):
                    while not server.started:
                        await asyncio.sleep(.01)
                async with httpx.AsyncClient(trust_env=False, timeout=4) as client:
                    async with client.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions") as response:
                        self.assertEqual(response.status_code, 200)
                        self.assertTrue(self.dispatched.is_set())
                        frames = response.aiter_bytes()
                        self.assertEqual(await anext(frames), OPEN)
                        self.assertEqual(self.block("wire", 12, enc=3), [7])  # 8 cached + 4 new
                        self.assertEqual(await anext(frames), b": prefilling, 7 tokens remaining\n\n")
                        self.assertEqual(self.block("wire", 16), [3])
                        self.assertEqual(self.block("wire", 19), [0])
                        self.manager.rid_to_state["wire"].time_stats.set_response_sent_to_client_time.assert_not_called()
                        self.finish("wire")  # queued alongside final progress, before the consumer drains
                        body = b"".join([x async for x in frames])
                        self.assertTrue(body.startswith(b": prefilling, 3 tokens remaining\n\n: prefilling, 0 tokens remaining\n\n"))
                        data = [json.loads(x[6:]) for x in body.split(b"\n\n") if x.startswith(b"data: {")]
                        self.assertEqual("".join(c["delta"].get("content") or "" for d in data for c in d["choices"]), "hello")
                        self.assertEqual(data[-1]["usage"]["completion_tokens"], 1)
                        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
            finally:
                server.should_exit = True
                await task

    async def test_prior_or_disabled_waits_for_model(self):
        # This test is also runnable against the unchanged release.
        os.environ["SGLANG_PREFILL_HEARTBEAT"] = "0"
        handle = asyncio.create_task(self.chat._handle_streaming_request(self.obj("wait"), self.req, None))
        await asyncio.wait_for(self.dispatched.wait(), 2)
        await asyncio.sleep(0)
        self.assertFalse(handle.done(), "returned HTTP response before any model output")
        self.finish("wait")
        response = await asyncio.wait_for(handle, 2)
        body = "".join([x async for x in response.body_iterator])
        self.assertTrue(body.startswith("data: "))
        self.assertNotIn(": prefilling,", body)
        self.assertTrue(body.endswith("data: [DONE]\n\n"))

    async def test_scope_and_isolation(self):
        obj = self.obj("a")
        a = self.manager.generate_request(obj, prefill_heartbeat=True)
        b = self.manager.generate_request(self.obj("b"), prefill_heartbeat=True)
        self.assertEqual(await anext(a), OPEN.decode())
        self.assertEqual(await anext(b), OPEN.decode())
        for opts in (dict(tail=True), dict(aborted=True), dict(retracted=True)):
            self.assertEqual(self.block("a", 12, **opts), [])
        self.assertEqual(self.block("a", 12), [7])
        self.assertFalse(self.manager.rid_to_state["b"].event.is_set())
        self.manager._handle_prefill_progress(io.PrefillProgressOutput(rid="gone", remaining=7))
        self.finish("a")
        self.finish("b")
        self.assertEqual(await anext(a), ": prefilling, 7 tokens remaining\n\n")
        for gen in (a, b):
            self.assertEqual((await anext(gen))["text"], "hello")
            self.assertEqual([x async for x in gen], [])
        for stream, opt in ((False, True), (True, False)):
            self.dispatched.clear()
            gen = self.manager.generate_request(self.obj("quiet", stream), prefill_heartbeat=opt)
            first = asyncio.create_task(anext(gen))
            await asyncio.wait_for(self.dispatched.wait(), 2)
            self.assertEqual(self.block("quiet", 12), [])
            self.finish("quiet")
            self.assertEqual((await first)["text"], "hello")
            self.assertEqual([x async for x in gen], [])

    async def test_validation_still_precedes_headers(self):
        self.manager._tokenize_one_request.side_effect = ValueError("invalid input")
        result = await self.chat._handle_streaming_request(self.obj("bad"), self.req, None)
        self.assertEqual(result.status_code, 400)
        self.assertFalse(self.dispatched.is_set())
        self.assertNotIn("bad", self.manager.rid_to_state)

    async def test_parallel_choices_open_once(self):
        # n>1 first pre-fills a hidden non-streaming warmup request; its
        # progress must reach the outer stream without ending the warmup wait.
        obj = self.obj(None)
        obj.sampling_params = {"n": 2}
        gen = self.manager.generate_request(obj, prefill_heartbeat=True)
        self.assertEqual(await asyncio.wait_for(anext(gen), 2), OPEN.decode())
        (warmup,) = self.sent
        self.assertFalse(self.sent[warmup].stream)
        self.assertEqual(self.block(warmup, 12), [7])
        self.assertEqual(await anext(gen), ": prefilling, 7 tokens remaining\n\n")
        self.assertEqual(self.block(warmup, 19), [0])
        self.finish(warmup)
        self.assertEqual(await anext(gen), ": prefilling, 0 tokens remaining\n\n")
        async def deliver(obj):
            self.sent[obj.rid] = obj
            asyncio.get_running_loop().call_soon(self.finish, obj.rid)
        self.manager._send_one_request = deliver
        async with asyncio.timeout(2):
            choices = [x async for x in gen]
        self.assertEqual(sorted(x["index"] for x in choices), [0, 1])

    async def test_other_generation_adapters(self):
        obj = self.obj("adapter")
        anth = object.__new__(AnthropicServing)
        anth.openai_serving_chat = self.chat
        anth_stream = anth._generate_anthropic_stream(obj, self.req, self.req, None)
        completion = CompletionRequest(model="fixture", prompt="hi")
        self.start_patch(patch.object(http_server, "_global_state", NS(tokenizer_manager=self.manager)))
        for gen, binary in ((anth_stream, False),
                            (self.comp._generate_completion_stream(obj, completion, None), False),
                            ((await http_server.generate_request(obj, None)).body_iterator, True)):
            self.assertEqual(await anext(gen), OPEN if binary else OPEN.decode())
            self.block("adapter", 19)
            self.finish("adapter")
            frame = await anext(gen)
            self.assertEqual(frame.decode() if binary else frame, ": prefilling, 0 tokens remaining\n\n")
            rest = [x async for x in gen]
            self.assertTrue(rest)
            self.assertFalse(any("error" in str(x).lower() for x in rest), rest)

    async def test_responses_with_tools(self):
        handler = object.__new__(serving_responses.OpenAIServingResponses)
        handler.tokenizer_manager = self.manager
        handler.tool_call_parser = handler.reasoning_parser = None
        handler.enable_response_store = handler.enable_prompt_tokens_details = False
        req = ResponsesRequest(model="fixture", input="hi", stream=True, tools=[
            {"type": "function", "name": "noop", "parameters": {"type": "object", "properties": {}}}])
        ctx = serving_responses.SimpleContext()
        engine = handler._generate_with_builtin_tools("resp", None, self.obj("resp"), {}, ctx)
        gen = handler.responses_stream_generator_non_harmony(
            req, {}, engine, "fixture", None, NS(), require_reasoning=False)
        self.assertTrue((await anext(gen)).startswith("event: response.created\n"))
        self.assertTrue((await anext(gen)).startswith("event: response.in_progress\n"))
        self.assertEqual(await anext(gen), OPEN.decode())
        self.block("resp", 19)
        self.finish("resp")
        self.assertEqual(await anext(gen), ": prefilling, 0 tokens remaining\n\n")
        frames = [frame async for frame in gen]
        self.assertTrue(frames[-1].startswith("event: response.completed\n"), frames)


if __name__ == "__main__":
    unittest.main()
