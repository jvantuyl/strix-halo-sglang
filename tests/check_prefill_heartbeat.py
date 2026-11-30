"""CPU test in the serving image. No model, GPU, or production endpoint needed."""
import asyncio
import json
import os
import socket
import time
import unittest
import uuid
import weakref
from contextlib import asynccontextmanager, nullcontext
from http import HTTPStatus
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import httpx
import torch
import uvicorn
import zmq
from fastapi import FastAPI, Request

# The ROCm wheel probes device 0 at import; this fixture runs without /dev/kfd.
if not torch.cuda.is_available():
    torch.version.hip = None

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
from sglang.srt.entrypoints.openai import serving_chat, serving_completions, serving_responses
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    MessageProcessingResult,
    ResponsesRequest,
)
from sglang.srt.managers import io_struct as io, tokenizer_manager as tm
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor
from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper

try:  # patch 70 only
    from sglang.srt.entrypoints.outward_stream import (
        OUTWARD_STREAM_SCOPE_KEY,
        OutwardStreamWriteTimeout,
        BoundedStreamingResponse,
    )
except ImportError:  # the baseline image keeps the unchanged streaming path
    OUTWARD_STREAM_SCOPE_KEY = "sglang.outward_stream"
    OutwardStreamWriteTimeout = None
    BoundedStreamingResponse = None

from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest


def comment(state, **fields):
    body = {"type": "heartbeat", "state": state}
    body.update(fields)
    return ": " + json.dumps(body, separators=(",", ":")) + "\n\n"


OPEN = comment("open").encode()


def decoded(frame):
    if isinstance(frame, bytes):
        frame = frame.decode()
    assert isinstance(frame, str) and frame.startswith(": "), frame
    return json.loads(frame[2:])


class SSEReader:
    """Timestamp complete SSE frames off a real HTTP response body."""

    def __init__(self, response):
        self.t0 = time.monotonic()
        self.frames = []
        self._pending = None
        self._queue = asyncio.Queue()
        self._task = asyncio.create_task(self._read(response))

    async def _read(self, response):
        buf = b""
        try:
            async for chunk in response.aiter_raw():
                buf += chunk
                while b"\n\n" in buf:
                    frame, buf = buf.split(b"\n\n", 1)
                    self.frames.append(frame + b"\n\n")
                    await self._queue.put((frame + b"\n\n", time.monotonic() - self.t0))
            if buf:
                self.frames.append(buf)
                await self._queue.put((buf, time.monotonic() - self.t0))
        finally:
            await self._queue.put(None)

    async def next(self, timeout=4):
        if self._pending is not None:
            item, self._pending = self._pending, None
            return item
        item = await asyncio.wait_for(self._queue.get(), timeout)
        if item is None:
            raise EOFError("stream ended")
        return item

    async def silent(self, seconds):
        """True if no complete frame arrived within the window."""
        if self._pending is not None:
            return False
        try:
            item = await asyncio.wait_for(self._queue.get(), seconds)
        except asyncio.TimeoutError:
            return True
        self._pending = item
        return False

    async def close(self):
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)


class ControlledASGI:
    """ASGI receive/send pair that can hold one response body write unfinished.

    No uvicorn socket is involved: the test controls exactly when the body
    write returns, so the producer-side charge and the write deadline can be
    observed while the write is still in flight.
    """

    def __init__(self, marker=None, block=True):
        self.marker = marker
        self.block = block
        self.sent = []
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()
        self.disconnect = asyncio.Event()
        self.blocked_at = None
        self.released_at = None

    async def send(self, message):
        body = message.get("body") or b""
        if (
            self.block
            and not self.blocked.is_set()
            and message.get("type") == "http.response.body"
            and body
            and (self.marker is None or self.marker in body)
        ):
            self.blocked_at = time.monotonic()
            self.blocked.set()
            await self.release.wait()
            self.released_at = time.monotonic()
        self.sent.append(message)

    async def receive(self):
        await self.disconnect.wait()
        return {"type": "http.disconnect"}

    @property
    def body(self):
        return b"".join(
            message.get("body") or b""
            for message in self.sent
            if message.get("type") == "http.response.body"
        )


def wire_mode():
    """The installed source's comment shape: legacy text or compact JSON."""
    return "json" if ": {" in str(io.PREFILL_STREAM_OPEN) else "legacy"


def prefilling_frame(remaining):
    if wire_mode() == "json":
        return comment("prefilling", tokens_remaining=remaining).encode()
    return f": prefilling, {remaining} tokens remaining\n\n".encode()


def batch_str(rid, text, output_ids, finish_reason, hidden_states=None):
    """A scheduler-style terminal decode batch for the real result handler."""
    none = [None]
    return io.BatchStrOutput(
        rids=[rid],
        finished_reasons=[finish_reason],
        output_strs=[text],
        output_ids=[list(output_ids)],
        prompt_tokens=[19],
        completion_tokens=[len(output_ids)],
        reasoning_tokens=[0],
        cached_tokens=[0],
        input_token_logprobs_val=none,
        input_token_logprobs_idx=none,
        output_token_logprobs_val=none,
        output_token_logprobs_idx=none,
        input_top_logprobs_val=none,
        input_top_logprobs_idx=none,
        output_top_logprobs_val=none,
        output_top_logprobs_idx=none,
        input_token_ids_logprobs_val=none,
        input_token_ids_logprobs_idx=none,
        output_token_ids_logprobs_val=none,
        output_token_ids_logprobs_idx=none,
        output_token_entropy_val=none,
        output_token_sampling_mask=None,
        output_token_sampling_logprobs=None,
        output_hidden_states=hidden_states,
        routed_experts=None,
        indexer_topk=None,
        placeholder_tokens_idx=none,
        placeholder_tokens_val=none,
        retraction_counts=[0],
    )


class Heartbeat(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = m = object.__new__(tm.TokenizerManager)
        m.tokenizer = None
        m.auto_create_handle_loop = m._set_default_priority = Mock()
        m.is_pause_cond, m.is_pause = asyncio.Condition(), False
        m.model_update_lock = NS(reader_lock=nullcontext())  # concurrent readers
        m._validate_and_resolve_lora = AsyncMock()
        m.rid_to_state, m.encoder_dispatch_ready = {}, {}
        m._outward_streams = weakref.WeakSet()
        m.request_logger = Mock()
        m.request_logger.log_requests = False
        m.request_metrics_exporter_manager = Mock()
        m.request_metrics_exporter_manager.exporter_enabled.return_value = False
        m.incremental_streaming_output = True
        m.preferred_sampling_params = {}
        m.enable_lora = False
        m.dump_requests_folder = None
        m.crash_dump_folder = None
        m.model_config = NS(
            vocab_size=128,
            is_multimodal=False,
            get_default_sampling_params=Mock(return_value=None),
        )
        m.sampling_params_class = tm.SamplingParams
        m._tokenize_one_request = AsyncMock(side_effect=lambda obj: m._create_tokenized_object(obj, "", obj.input_ids))
        m.create_abort_task = Mock(return_value=None)
        m.abort_request = Mock()
        # Tests that do not route the frontend still exercise failure cleanup
        # (the exact-RID abort); keep that send on an in-memory sink.
        m.send_to_scheduler = Mock()
        m.tokenizer_ipc_name = None
        m.enable_metrics = False
        m.init_communicators = Mock()
        tm.TokenizerManager.init_request_dispatcher(m)
        self.dispatched = asyncio.Event()
        self.sent = {}

        async def dispatch(obj):
            self.sent[obj.rid] = obj
            m._mark_state_dispatched(obj.rid)
            self.dispatched.set()

        def init(obj, request=None, outward_stream=None):
            if getattr(obj, "is_single", True) is False:
                for i in range(len(obj.rid)):
                    init(obj[i], outward_stream=outward_stream)
                return
            stats = Mock(response_sent_to_client_time=0)
            stats.get_response_sent_to_client_realtime.return_value = 100.0
            stats.get_e2e_latency.return_value = 0.0
            stats.get_first_token_latency.return_value = 0.0
            stats.first_token_time = 1.0
            stats.trace_ctx = NS(tracing_enable=False)
            m.rid_to_state[obj.rid] = tm.ReqState([], False, asyncio.Event(), obj, stats)
            m.rid_to_state[obj.rid].outward_stream = outward_stream

        m._init_req_state, m._send_one_request = init, dispatch
        self.start_patch(patch.object(tm, "get_schedule", return_value=NS(schedule_policy="lpm")))
        self.start_patch(patch.object(tm, "get_disagg", return_value=NS(language_only=False, disaggregation_transfer_backend=None)))
        self.start_patch(patch.dict(os.environ, SGLANG_PREFILL_HEARTBEAT="1"))
        serving = NS(incremental_streaming_output=True, stream_response_default_include_usage=True,
                     return_input_ids=False, return_output_ids=False, enable_cache_report=False,
                     allow_auto_truncate=False, batch_notify_size=1)
        for mod in (serving_chat, serving_completions, serving_responses):
            self.start_patch(patch.object(mod, "get_serving", return_value=serving))
        self.start_patch(patch.object(tm, "get_serving", return_value=serving))
        self.start_patch(patch.object(serving_chat, "get_model", return_value=NS(context_length=262144, revision=None)))
        self.chat = object.__new__(serving_chat.OpenAIServingChat)
        self.comp = object.__new__(serving_completions.OpenAIServingCompletion)
        self.chat.tokenizer_manager = self.comp.tokenizer_manager = m
        self.chat._control_token_ids = self.chat.reasoning_parser = self.chat.tool_call_parser = None
        self.chat.chat_encoding_spec = None
        self.chat.template_manager = NS(chat_template_name=None, reasoning_config=None)
        self.chat.default_chat_template_kwargs = {}
        self.chat.default_sampling_params = {}
        self.chat.is_gpt_oss = self.chat.is_gemma4 = False
        self.chat._reasoning_detector = self.chat._control_token_encoder = None
        self.chat._response_parser = None
        self.chat._prompt_text_round_trip_is_lossy = True
        self.chat._tokenizer_auto_adds_specials = True
        self.chat._dsv4_reasoning_effort_profile = None
        self.chat._inkling_default_reasoning_effort = None
        self.chat._dsv41_default_reasoning_effort = None
        self.chat.allowed_custom_labels = None
        self.req = ChatCompletionRequest(model="fixture", messages=[{"role": "user", "content": "hi"}])
        self.detok = object.__new__(DetokenizerManager)
        self.detok.init_request_dispatcher()

        # Production IPC is Pickle over ZMQ. Use a private inproc pair and the
        # real encoders/dispatchers on both hops.
        assert io._USE_PICKLE_IPC, "fixture must exercise the production Pickle IPC path"
        self.ctx = zmq.Context()
        self.pull = self.ctx.socket(zmq.PULL)
        self.pull.bind(f"inproc://heartbeat-{uuid.uuid4().hex}")
        self.push = self.ctx.socket(zmq.PUSH)
        self.push.connect(self.pull.getsockopt_string(zmq.LAST_ENDPOINT))

        def close():
            for sock in (self.push, self.pull):
                sock.close(linger=0)
            self.ctx.term()

        self.addCleanup(close)
        self.json_wire = wire_mode() == "json"

    def require_json_wire(self):
        if not self.json_wire:
            self.skipTest("candidate JSON heartbeat protocol only")

    def start_patch(self, p):
        result = p.start()
        self.addCleanup(p.stop)
        return result

    def recv(self):
        msg = io.sock_recv(self.pull)
        forwarded = self.detok._request_dispatcher(msg)
        self.assertIsNotNone(forwarded)
        self.manager._result_dispatcher(forwarded)
        return forwarded

    def drain(self):
        messages = []
        while self.pull.poll(100):
            messages.append(self.recv())
        return messages

    def scheduler(self):
        sched = object.__new__(Scheduler)
        sched.output_streamer = NS(send_to_detokenizer=SenderWrapper(self.push))
        sched.waiting_queue = []
        sched.disaggregation_mode = DisaggregationMode.NULL
        sched._set_or_validate_priority = Mock(return_value=True)
        sched._abort_on_queued_limit = Mock(return_value=False)
        sched._prefetch_kvcache = Mock()
        sched.processed_tokens_counter = 0
        return sched

    @staticmethod
    def queued_req(rid, heartbeat=True, finished=False):
        return NS(
            rid=rid,
            http_worker_ipc="worker",
            prefill_heartbeat=heartbeat,
            finished=lambda: finished,
            time_stats=Mock(),
        )

    def state(self, rid):
        obj = self.obj(rid)
        obj.prefill_heartbeat = True
        self.manager._init_req_state(obj)
        return self.manager.rid_to_state[rid]

    @staticmethod
    def obj(rid, stream=True):
        return io.GenerateReqInput(rid=rid, input_ids=list(range(19)), stream=stream)

    def finish(self, rid):
        state = self.manager.rid_to_state.pop(rid)
        state.out_list.append(dict(text="hello", output_ids=[11], meta_info=dict(
            id=rid, prompt_tokens=19, completion_tokens=1, finish_reason={"type": "stop"})))
        state.finished = True
        state.event.set()

    def block(self, rid, end, *, tail=False, aborted=False, retracted=False, enc=0,
              to_finish=None, output_ids=None):
        """Run the real prefill result loop. The live Req is already one block ahead."""
        row = Mock(rid=rid, origin_input_ids=range(19), output_ids=list(output_ids or []),
                   extend_range=NS(end=19), prefill_heartbeat=self.sent[rid].prefill_heartbeat,
                   to_finish=to_finish, http_worker_ipc="worker", is_retracted=retracted,
                   inflight_middle_chunks=int(end < 19), beam_group=None,
                   return_sampling_mask=False, grammar=None)
        row.finished.return_value = aborted
        batch = NS(reqs=[row], seq_lens_cpu=[end - enc], encoder_lens_cpu=[enc] if enc else None,
                   return_logprob=False, return_hidden_states=False, prefill_stats=None,
                   decoding_reqs=[row] if tail else [], spec_algorithm=Mock(), forward_iter=1)
        result = Mock(next_token_ids=torch.tensor([11]), logits_output=None, auxiliary_host_output=None,
                      indexer_topk_output=None, routed_experts_output=None)
        processor = Mock(is_generation=True)
        processor.output_streamer.send_to_detokenizer = SenderWrapper(self.push)
        received = []

        mod = SchedulerBatchResultProcessor.__module__
        with patch(mod + ".maybe_cache_unfinished_req"), \
             patch(mod + ".get_memory", return_value=NS(enable_hisparse=False)):
            SchedulerBatchResultProcessor.process_batch_result_prefill(processor, batch, result)
        for msg in self.drain():
            if isinstance(msg, io.PrefillProgressOutput):
                self.assertEqual((msg.rid, msg.http_worker_ipc), (rid, "worker"))
                received.append(msg.remaining)
        return received

    def use_frontend_ipc(self):
        """Route the real request encoder to a private Pickle-over-ZMQ socket."""
        ctx = zmq.Context()
        pull = ctx.socket(zmq.PULL)
        pull.bind(f"inproc://frontend-{uuid.uuid4().hex}")
        push = ctx.socket(zmq.PUSH)
        push.connect(pull.getsockopt_string(zmq.LAST_ENDPOINT))

        def close():
            for sock in (push, pull):
                sock.close(linger=0)
            ctx.term()

        self.addCleanup(close)
        self.frontend_pull = pull
        self.frontend_push = push
        self.manager.send_to_scheduler = push
        self.manager.tokenizer_ipc_name = None
        self.manager.enable_metrics = False
        self.manager.init_communicators = Mock()

        async def send(obj):
            self.sent[obj.rid] = obj
            # The scheduler-side fixture only decodes the real payload; the
            # production timing object is a test Mock and is not picklable.
            obj.time_stats = None
            io.sock_send(push, obj)
            self.manager._mark_state_dispatched(obj.rid)
            self.dispatched.set()

        self.manager._send_one_request = send
        return pull

    def recv_frontend(self, timeout=2000):
        self.assertTrue(self.frontend_pull.poll(timeout), "no frontend IPC dispatch")
        return io.sock_recv(self.frontend_pull)

    async def scheduler_result(self, rid, text="hello", output_ids=(11,),
                               finish_reason=None, hidden_states=None):
        """Deliver one real terminal decode batch over the scheduler IPC socket."""
        io.sock_send(self.push, batch_str(
            rid, text, output_ids, finish_reason or {"type": "stop"},
            hidden_states=hidden_states))
        msg = io.sock_recv(self.pull)
        self.assertIsInstance(msg, io.BatchStrOutput)
        await self.manager._handle_batch_output(msg)

    async def scheduler_delta(self, rid, text, output_ids=(11,)):
        """Deliver one real intermediate decode batch over the scheduler IPC."""
        io.sock_send(self.push, batch_str(rid, text, list(output_ids), None))
        msg = io.sock_recv(self.pull)
        self.assertIsInstance(msg, io.BatchStrOutput)
        await self.manager._handle_batch_output(msg)

    def scheduler_abort(self, rid, finished_reason=None):
        """Deliver the scheduler's abort echo over the real Pickle IPC path."""
        kwargs = {"rid": rid}
        if finished_reason is not None:
            kwargs["finished_reason"] = finished_reason
        io.sock_send(self.push, io.AbortReq(**kwargs))
        msg = io.sock_recv(self.pull)
        # The scheduler sends abort echoes straight to the tokenizer manager;
        # only scheduler frame outputs traverse the detokenizer.
        if isinstance(msg, io.AbortReq):
            self.manager._result_dispatcher(msg)
        else:
            forwarded = self.detok._request_dispatcher(msg)
            self.manager._result_dispatcher(forwarded)
        return msg

    async def assert_no_frames(self, reader, seconds):
        try:
            frame = await reader.next(seconds)
        except (EOFError, asyncio.TimeoutError):
            return
        self.fail(f"unexpected trailing frame: {frame!r}")

    def routed_setup(self):
        """Apply the shared seams and route the request onto real Pickle IPC."""
        self.start_patch(patch.object(
            self.chat, "_apply_jinja_template",
            return_value=MessageProcessingResult(
                prompt="hi", prompt_ids=list(range(19)), image_data=None,
                audio_data=None, video_data=None, modalities=[], stop=[])))
        self.manager.config_value = lambda name: None
        self.start_patch(patch.object(
            tm, "get_spec", return_value=NS(speculative_algorithm=None)))
        self.use_frontend_ipc()

    @asynccontextmanager
    async def loopback_chat(self):
        """A real uvicorn route calling the installed chat handler."""
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat(raw: Request):
            body = await raw.json()
            return await self.chat.handle_request(
                ChatCompletionRequest.model_validate(body), raw)

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            self.http_port = port
            server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(5):
                    while not server.started:
                        await asyncio.sleep(.01)
                async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
                    self.http_client = client

                    async def post(with_usage=True):
                        body = {"model": "fixture",
                                "messages": [{"role": "user", "content": "hi"}],
                                "stream": True, "max_tokens": 4}
                        if with_usage:
                            body["stream_options"] = {"include_usage": True}
                        return client.stream(
                            "POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=body)

                    yield post
            finally:
                server.should_exit = True
                try:
                    await asyncio.wait_for(task, 5)
                except asyncio.TimeoutError:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    @asynccontextmanager
    async def routed_stream(self):
        """Apply the shared seams and yield (post, response, reader, rid, at)."""
        self.routed_setup()
        async with self.loopback_chat() as post:
            async with await post() as response:
                self.assertEqual(response.status_code, 200)
                reader = SSEReader(response)
                try:
                    frame, at = await reader.next()
                    self.assertEqual(frame, str(io.PREFILL_STREAM_OPEN).encode())
                    tokenized = self.recv_frontend()
                    self.assertIsInstance(tokenized, io.TokenizedGenerateReqInput)
                    self.assertIn(tokenized.rid, self.manager.rid_to_state)
                    yield post, response, reader, tokenized.rid, at
                finally:
                    await reader.close()

    async def test_wire(self):
        self.require_json_wire()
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
                        self.assertEqual(await anext(frames), comment("prefilling", tokens_remaining=7).encode())
                        self.assertEqual(self.block("wire", 16), [3])
                        self.assertEqual(self.block("wire", 19), [0])
                        self.manager.rid_to_state["wire"].time_stats.set_response_sent_to_client_time.assert_not_called()
                        self.finish("wire")  # queued alongside final progress, before the consumer drains
                        body = b"".join([x async for x in frames])
                        self.assertTrue(body.startswith(
                            comment("prefilling", tokens_remaining=3).encode()
                            + comment("prefilling", tokens_remaining=0).encode()))
                        data = [json.loads(x[6:]) for x in body.split(b"\n\n") if x.startswith(b"data: {")]
                        self.assertEqual("".join(c["delta"].get("content") or "" for d in data for c in d["choices"]), "hello")
                        self.assertEqual(data[-1]["usage"]["completion_tokens"], 1)
                        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
            finally:
                server.should_exit = True
                await task

    async def test_chat_json_route(self):
        """Raw chat JSON through validation, the real adapter and the route."""
        self.require_json_wire()
        app = FastAPI()

        self.start_patch(patch.object(
            self.chat, "_apply_jinja_template",
            return_value=MessageProcessingResult(
                prompt="hi", prompt_ids=list(range(19)), image_data=None,
                audio_data=None, video_data=None, modalities=[], stop=[])))

        @app.post("/v1/chat/completions")
        async def chat(raw: Request):
            body = await raw.json()
            return await self.chat.handle_request(ChatCompletionRequest.model_validate(body), raw)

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
                    async with client.stream(
                        "POST", f"http://127.0.0.1:{port}/v1/chat/completions",
                        json={"model": "fixture", "messages": [{"role": "user", "content": "hi"}],
                              "stream": True, "max_tokens": 4,
                              "stream_options": {"include_usage": True}},
                    ) as response:
                        self.assertEqual(response.status_code, 200)
                        frames = response.aiter_bytes()
                        self.assertEqual(await anext(frames), OPEN)
                        self.assertTrue(self.dispatched.is_set())
                        (rid,) = self.sent
                        self.assertEqual(self.block(rid, 19), [0])
                        self.finish(rid)
                        body = b"".join([x async for x in frames])
                        self.assertTrue(body.startswith(
                            comment("prefilling", tokens_remaining=0).encode()))
                        data = [json.loads(x[6:]) for x in body.split(b"\n\n") if x.startswith(b"data: {")]
                        self.assertEqual("".join(c["delta"].get("content") or "" for d in data for c in d["choices"]), "hello")
                        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
            finally:
                server.should_exit = True
                await task

    async def test_queue_control_transport(self):
        self.require_json_wire()
        # Real scheduler queue entry plus the routed Pickle ZMQ hops.
        sched = self.scheduler()
        a, b = self.state("a"), self.state("b")
        assert a.obj.prefill_heartbeat and b.obj.prefill_heartbeat
        ra, rb = self.queued_req("a"), self.queued_req("b")

        sched._add_request_to_queue(ra)
        first = self.recv()
        self.assertIsInstance(first, io.PrefillQueueStatusOutput)
        self.assertEqual((first.rid, first.queued, first.earlier_queue_entries), ("a", True, 0))
        self.assertTrue(a.prefill_queue_queued)

        sched._add_request_to_queue(rb)
        second = self.recv()
        self.assertEqual((second.rid, second.queued, second.earlier_queue_entries), ("b", True, 1))

        # Retracted decode, aborted row and heartbeat-off rows never enqueue status.
        sched._add_request_to_queue(self.queued_req("retract"), is_retracted=True)
        sched._add_request_to_queue(self.queued_req("abort", finished=True))
        sched._add_request_to_queue(self.queued_req("quiet", heartbeat=False))
        self.assertEqual(self.drain(), [])

        sched._notify_prefill_admitted([ra])
        admitted = self.recv()
        self.assertEqual((admitted.rid, admitted.queued), ("a", False))
        self.assertFalse(a.prefill_queue_queued)
        sched._notify_prefill_admitted([ra])
        self.assertEqual(self.drain(), [])

        # A stale/reordered queued update cannot revive initial queue status.
        self.manager._result_dispatcher(
            io.PrefillQueueStatusOutput(rid="a", queued=True, earlier_queue_entries=9))
        self.assertFalse(a.prefill_queue_queued)
        self.assertTrue(a.prefill_queue_done)

    async def test_idle_and_phase_wire(self):
        self.require_json_wire()
        self.start_patch(patch.object(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS", 0.2))
        self.start_patch(patch.object(tm, "_REQUEST_STATE_WAIT_TIMEOUT", 0.05))
        sched = self.scheduler()
        req = self.queued_req("q")

        gen = self.manager.generate_request(self.obj("q"), prefill_heartbeat=True)
        self.assertEqual(await anext(gen), comment("open"))
        sched._add_request_to_queue(req)
        self.recv()

        start = time.monotonic()
        self.assertEqual(await asyncio.wait_for(anext(gen), 2),
                         comment("queued", earlier_queue_entries=0))
        self.assertGreaterEqual(time.monotonic() - start, 0.15)

        # No burst after a missed tick: the next comment needs a full interval.
        start = time.monotonic()
        self.assertEqual(await asyncio.wait_for(anext(gen), 2),
                         comment("queued", earlier_queue_entries=0))
        self.assertGreaterEqual(time.monotonic() - start, 0.15)
        await asyncio.sleep(0.45)
        await asyncio.wait_for(anext(gen), 2)  # one catch-up comment only
        start = time.monotonic()
        await asyncio.wait_for(anext(gen), 2)
        self.assertGreaterEqual(time.monotonic() - start, 0.15)

        sched._notify_prefill_admitted([req])
        self.recv()
        self.assertEqual(await asyncio.wait_for(anext(gen), 2), comment("waiting"))

        self.assertEqual(self.block("q", 12), [7])
        self.assertEqual(await asyncio.wait_for(anext(gen), 2),
                         comment("prefilling", tokens_remaining=7))
        self.assertEqual(await asyncio.wait_for(anext(gen), 2),
                         comment("prefilling", tokens_remaining=7))

        self.finish("q")
        self.assertIsInstance(await asyncio.wait_for(anext(gen), 2), dict)
        with self.assertRaises(StopAsyncIteration):
            await anext(gen)

    async def test_fanout_idle_omits_ambiguous_counts(self):
        self.require_json_wire()
        self.start_patch(patch.object(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS", 0.2))
        self.start_patch(patch.object(tm, "_REQUEST_STATE_WAIT_TIMEOUT", 0.05))
        obj = self.obj(None)
        obj.sampling_params = {"n": 2}
        gen = self.manager.generate_request(obj, prefill_heartbeat=True)
        self.assertEqual(await anext(gen), comment("open"))
        (warmup,) = self.sent
        self.finish(warmup)
        # Hidden warmup ends, children dispatch, then the outward stream idles.
        self.assertEqual(await asyncio.wait_for(anext(gen), 2), comment("waiting"))
        children = sorted(r for r, o in self.sent.items() if o.stream)
        self.assertEqual(len(children), 2)
        for rid in children:
            self.assertIn(rid, self.manager.rid_to_state)

        sched = self.scheduler()
        reqs = [self.queued_req(rid) for rid in children]
        for req in reqs:
            sched._add_request_to_queue(req)
        self.assertEqual(len(self.drain()), 2)
        self.assertEqual(await asyncio.wait_for(anext(gen), 2), comment("queued"))

        sched._notify_prefill_admitted(reqs)
        self.assertEqual(len(self.drain()), 2)
        self.assertEqual(self.block(children[0], 12), [7])
        self.assertEqual(self.block(children[1], 12), [7])
        got = {decoded(await asyncio.wait_for(anext(gen), 2))["tokens_remaining"]
               for _ in children}
        self.assertEqual(got, {7})
        self.assertEqual(await asyncio.wait_for(anext(gen), 2),
                         comment("prefilling", tokens_remaining=7))

        self.assertEqual(self.block(children[0], 16), [3])
        self.assertEqual(self.block(children[1], 12), [7])
        got = {decoded(await asyncio.wait_for(anext(gen), 2))["tokens_remaining"]
               for _ in children}
        self.assertEqual(got, {3, 7})
        self.assertEqual(await asyncio.wait_for(anext(gen), 2), comment("prefilling"))

        for rid in children:
            self.finish(rid)
        rest = [frame async for frame in gen]
        self.assertEqual(sorted(f["index"] for f in rest), [0, 1])

    async def test_cancel_leaves_no_task(self):
        self.require_json_wire()
        self.start_patch(patch.object(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS", 0.05))
        self.start_patch(patch.object(tm, "_REQUEST_STATE_WAIT_TIMEOUT", 0.05))
        obj = self.obj(None)
        obj.sampling_params = {"n": 2}
        gen = self.manager.generate_request(obj, prefill_heartbeat=True)
        self.assertEqual(await anext(gen), comment("open"))
        (warmup,) = self.sent
        self.finish(warmup)
        self.assertEqual(await asyncio.wait_for(anext(gen), 2), comment("waiting"))
        pending = asyncio.create_task(anext(gen))
        await asyncio.sleep(0.01)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await gen.aclose()
        await asyncio.sleep(0.05)
        me = asyncio.current_task()
        self.assertEqual(
            [t for t in asyncio.all_tasks() if t is not me and not t.done()], [])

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
        self.assertNotIn('"type":"heartbeat"', body)
        self.assertTrue(body.endswith("data: [DONE]\n\n"))

    async def test_scope_and_isolation(self):
        self.require_json_wire()
        obj = self.obj("a")
        a = self.manager.generate_request(obj, prefill_heartbeat=True)
        b = self.manager.generate_request(self.obj("b"), prefill_heartbeat=True)
        self.assertEqual(await anext(a), comment("open"))
        self.assertEqual(await anext(b), comment("open"))
        for opts in (dict(tail=True), dict(aborted=True), dict(retracted=True),
                     dict(to_finish={"type": "length", "length": 19}),
                     dict(output_ids=[5])):
            self.assertEqual(self.block("a", 12, **opts), [])
        self.assertEqual(self.block("a", 12), [7])
        self.assertFalse(self.manager.rid_to_state["b"].event.is_set())
        self.manager._handle_prefill_progress(io.PrefillProgressOutput(rid="gone", remaining=7))
        self.finish("a")
        self.finish("b")
        self.assertEqual(await anext(a), comment("prefilling", tokens_remaining=7))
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
        self.require_json_wire()
        # n>1 first pre-fills a hidden non-streaming warmup request; its
        # progress must reach the outer stream without ending the warmup wait.
        obj = self.obj(None)
        obj.sampling_params = {"n": 2}
        gen = self.manager.generate_request(obj, prefill_heartbeat=True)
        self.assertEqual(await asyncio.wait_for(anext(gen), 2), comment("open"))
        (warmup,) = self.sent
        self.assertFalse(self.sent[warmup].stream)
        self.assertEqual(self.block(warmup, 12), [7])
        self.assertEqual(await anext(gen), comment("prefilling", tokens_remaining=7))
        self.assertEqual(self.block(warmup, 19), [0])
        self.finish(warmup)
        self.assertEqual(await anext(gen), comment("prefilling", tokens_remaining=0))
        async def deliver(obj):
            self.sent[obj.rid] = obj
            asyncio.get_running_loop().call_soon(self.finish, obj.rid)
        self.manager._send_one_request = deliver
        async with asyncio.timeout(2):
            choices = [x async for x in gen]
        self.assertEqual(sorted(x["index"] for x in choices), [0, 1])
        # The hidden warmup child has no outward writer and must not leave a
        # pending charge on the response's budget.
        outward = getattr(obj, "outward_stream", None)
        if outward is not None and hasattr(outward, "pending_chunks"):
            self.assertEqual(outward.pending_chunks, 0)
            self.assertEqual(outward.pending_bytes, 0)

    async def test_other_generation_adapters(self):
        self.require_json_wire()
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
            self.assertEqual(frame.decode() if binary else frame,
                             comment("prefilling", tokens_remaining=0))
            rest = [x async for x in gen]
            self.assertTrue(rest)
            self.assertFalse(any("error" in str(x).lower() for x in rest), rest)

    async def test_responses_with_tools(self):
        self.require_json_wire()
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
        self.assertEqual(await anext(gen), comment("open"))
        self.block("resp", 19)
        self.finish("resp")
        self.assertEqual(await anext(gen), comment("prefilling", tokens_remaining=0))
        frames = [frame async for frame in gen]
        self.assertTrue(frames[-1].startswith("event: response.completed\n"), frames)

    async def test_routed_wire_probe(self):
        """One raw chat POST compared across the legacy and JSON source shapes."""
        json_wire = wire_mode() == "json"
        idle_floor = hasattr(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS")
        if idle_floor:
            self.start_patch(patch.object(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS", 0.25))
        self.start_patch(patch.object(tm, "_REQUEST_STATE_WAIT_TIMEOUT", 0.05))
        report = {"mode": wire_mode(), "idle_floor": idle_floor}

        async with self.routed_stream() as (post, response, reader, rid, at):
            report["open_s"] = round(at, 3)
            if json_wire:
                sched = self.scheduler()
                sched._add_request_to_queue(self.queued_req(rid))
                status = self.recv()
                self.assertEqual(
                    (status.rid, status.queued, status.earlier_queue_entries),
                    (rid, True, 0))
                first, t1 = await reader.next(2)
                second, t2 = await reader.next(2)
                expected = {"type": "heartbeat", "state": "queued",
                            "earlier_queue_entries": 0}
                self.assertEqual(decoded(first), expected)
                self.assertEqual(decoded(second), expected)
                self.assertGreaterEqual(t1 - at, 0.15)
                self.assertGreaterEqual(t2 - t1, 0.15)
                self.assertLess(t2 - t1, 1.5, "idle comments burst instead of ticking")
                report["idle_s"] = [round(t1, 3), round(t2, 3)]
            else:
                self.assertTrue(
                    await reader.silent(0.9),
                    "legacy source emitted an unsolicited idle frame")
                report["silent_s"] = 0.9

            # Real scheduler prefill progress over the production Pickle IPC.
            self.assertEqual(self.block(rid, 12), [7])
            frame, at = await reader.next(2)
            self.assertEqual(frame, prefilling_frame(7))
            report["progress_s"] = round(at, 3)
            if json_wire:
                reset, at2 = await reader.next(2)
                self.assertEqual(reset, prefilling_frame(7))
                self.assertGreaterEqual(at2 - at, 0.15)
                report["idle_after_progress_s"] = round(at2 - at, 3)
            else:
                self.assertTrue(await reader.silent(0.6))

            self.assertEqual(self.block(rid, 16), [3])
            frame, at = await reader.next(2)
            self.assertEqual(frame, prefilling_frame(3))

            # A real terminal decode batch over the scheduler IPC socket.
            await self.scheduler_result(rid, "hello", [11], {"type": "stop"})
            terminal = []
            while True:
                try:
                    terminal.append(await reader.next(2))
                except EOFError:
                    break
            body = b"".join(frame for frame, _ in terminal)
            data = [json.loads(x[6:]) for x in body.split(b"\n\n")
                    if x.startswith(b"data: {")]
            self.assertEqual(
                "".join(c["delta"].get("content") or "" for d in data
                        for c in d["choices"]), "hello")
            self.assertEqual(data[-1]["usage"]["completion_tokens"], 1)
            self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
            self.assertFalse(any(x.startswith(b": ") for x, _ in terminal))
            report["terminal_frames"] = len(terminal)
            await self.assert_no_frames(reader, 0.6)

        print("ROUTED_PROBE " + json.dumps(report, sort_keys=True))

    async def test_post_open_scheduler_error_and_abort(self):
        """Post-open system error and graceful abort keep terminal SSE semantics."""
        if hasattr(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS"):
            self.start_patch(patch.object(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS", 0.2))
        self.start_patch(patch.object(tm, "_REQUEST_STATE_WAIT_TIMEOUT", 0.05))

        async with self.routed_stream() as (post, response, reader, rid, at):
            self.scheduler_abort(rid, {
                "type": "abort",
                "status_code": HTTPStatus.INTERNAL_SERVER_ERROR,
                "message": "synthetic post-open failure",
            })
            error_frames = []
            while True:
                try:
                    error_frames.append(await reader.next(2))
                except EOFError:
                    break
            body = b"".join(frame for frame, _ in error_frames)
            self.assertIn(b'"error"', body)
            self.assertIn(b"synthetic post-open failure", body)
            self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
            self.assertFalse(any(x.startswith(b": ") for x, _ in error_frames[1:]),
                             "idle heartbeat leaked past a terminal error")
            self.assertNotIn(rid, self.manager.rid_to_state)
            await self.assert_no_frames(reader, 0.6)

        async with self.routed_stream() as (post, response, reader, rid, at):
            self.assertEqual(self.block(rid, 12), [7])
            frame, at = await reader.next(2)
            self.assertEqual(frame, prefilling_frame(7))
            self.scheduler_abort(rid, {"type": "abort", "message": "cancelled"})
            abort_frames = []
            while True:
                try:
                    abort_frames.append(await reader.next(2))
                except EOFError:
                    break
            body = b"".join(frame for frame, _ in abort_frames)
            data = [json.loads(x[6:]) for x in body.split(b"\n\n")
                    if x.startswith(b"data: {")]
            self.assertTrue(any(
                d["choices"] and d["choices"][0].get("finish_reason") == "abort"
                for d in data), data)
            self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
            self.assertNotIn(b'"error"', body)
            self.assertFalse(any(x.startswith(b": ") for x, _ in abort_frames[1:]),
                             "idle heartbeat leaked past a terminal abort")
            self.assertNotIn(rid, self.manager.rid_to_state)
            await self.assert_no_frames(reader, 0.6)

        me = asyncio.current_task()
        self.assertEqual([
            t for t in asyncio.all_tasks()
            if t is not me and not t.done()
            and ("_stream_one_response" in repr(t.get_coro())
                 or "_stream_with_idle" in repr(t.get_coro()))], [])

    async def test_client_disconnect_sends_one_abort(self):
        """Closing the raw HTTP stream aborts the RID exactly once and cleans up."""
        if hasattr(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS"):
            self.start_patch(patch.object(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS", 0.2))
        self.start_patch(patch.object(tm, "_REQUEST_STATE_WAIT_TIMEOUT", 0.05))
        self.manager.abort_request = tm.TokenizerManager.abort_request.__get__(
            self.manager)
        self.routed_setup()

        async with self.loopback_chat() as post:
            # A real HTTP/1.1 socket, so closing the transport is a genuine
            # client disconnect rather than a pooled-connection release.
            stream, writer = await asyncio.open_connection(
                "127.0.0.1", self.http_port)
            body = json.dumps({
                "model": "fixture",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "max_tokens": 4,
            }).encode()
            writer.write(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Connection: close\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n"
                + body)
            await writer.drain()
            buf = b""
            rid = None
            try:
                while b"\r\n\r\n" not in buf:
                    chunk = await asyncio.wait_for(stream.read(4096), 3)
                    self.assertTrue(chunk, "server closed before headers")
                    buf += chunk
                head, buf = buf.split(b"\r\n\r\n", 1)
                self.assertIn(b" 200 ", head.split(b"\r\n")[0])
                # Chunked transfer encoding frames the body; the open comment
                # itself is complete once its payload is present.
                open_marker = b'"state":"open"' if self.json_wire else b"stream open"
                while open_marker not in buf:
                    chunk = await asyncio.wait_for(stream.read(4096), 3)
                    self.assertTrue(chunk, "server closed before the open frame")
                    buf += chunk
                tokenized = self.recv_frontend()
                rid = tokenized.rid
                self.assertIn(rid, self.manager.rid_to_state)
            finally:
                writer.transport.abort()
                try:
                    await writer.wait_closed()
                except ConnectionError:
                    pass

            aborts = []
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                if self.frontend_pull.poll(0):
                    msg = io.sock_recv(self.frontend_pull)
                    if isinstance(msg, io.AbortReq):
                        aborts.append(msg)
                        break
                await asyncio.sleep(0.01)
            self.assertEqual(len(aborts), 1, "disconnect did not send exactly one abort")
            # The transport cleanup may target by exact RID (patch 69) instead
            # of the administrative prefix form; either names this request only.
            self.assertTrue(
                aborts[0].rid == rid
                or (aborts[0].rid == "" and aborts[0].exact_rids == [rid]),
                aborts[0])
            state = self.manager.rid_to_state[rid]
            self.assertTrue(state.abort_sent)

            # The scheduler's abort acknowledgment cleans the request up.
            ack = self.scheduler_abort(rid)
            self.assertIsInstance(ack, io.AbortReq)
            self.assertNotIn(rid, self.manager.rid_to_state)

            await asyncio.sleep(0.4)
            self.assertFalse(self.frontend_pull.poll(10), "a second abort was sent")

        me = asyncio.current_task()
        self.assertEqual([
            t for t in asyncio.all_tasks()
            if t is not me and not t.done()
            and ("_stream_one_response" in repr(t.get_coro())
                 or "_stream_with_idle" in repr(t.get_coro()))], [])


    async def test_exact_rid_stream_lifecycle(self):
        """Exact dispatch/abort/retirement for one outward stream (patch 69)."""
        if not hasattr(tm, "OutwardStream") or not hasattr(io.AbortReq, "matches"):
            self.skipTest("exact-RID outward stream seam only")
        self.routed_setup()
        m = self.manager
        m.config_value = lambda name: None

        # A real generate_request registers the child only after dispatch.
        obj = self.obj("stream-wire")
        gen = m.generate_request(obj, prefill_heartbeat=True)
        self.assertEqual(await anext(gen), comment("open"))
        await asyncio.wait_for(self.dispatched.wait(), 2)
        stream = obj.outward_stream
        self.assertIsInstance(stream, tm.OutwardStream)
        self.assertEqual(stream.dispatched_rids, ["stream-wire"])
        self.assertEqual(stream.live_rids(), ["stream-wire"])
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)
        await self.scheduler_result(
            "stream-wire", "hello", [11], {"type": "stop"})
        self.assertEqual((await anext(gen))["text"], "hello")
        with self.assertRaises(StopAsyncIteration):
            await anext(gen)
        self.assertNotIn("stream-wire", m.rid_to_state)
        self.assertEqual(stream.retired_rids, ["stream-wire"])

        # Two actually dispatched children; a created but undispatched
        # sibling is not part of the stream.
        stream = m.open_outward_stream()
        for rid in ("child-0", "child-1"):
            m._init_req_state(self.obj(rid), outward_stream=stream)
            m._mark_state_dispatched(rid)
        m._init_req_state(self.obj("child-never"), outward_stream=stream)
        self.assertEqual(stream.dispatched_rids, ["child-0", "child-1"])

        self.assertEqual(
            stream.abort(abort_message="transport failed"),
            ["child-0", "child-1"])
        msg = self.recv_frontend()
        self.assertIsInstance(msg, io.AbortReq)
        self.assertEqual(msg.rid, "")
        self.assertEqual(msg.exact_rids, ["child-0", "child-1"])
        self.assertEqual(msg.abort_message, "transport failed")
        self.assertEqual(stream.live_rids(), [])
        self.assertEqual(sorted(stream.blocked_rids()), ["child-0", "child-1"])
        # Repeated failure sends nothing new.
        self.assertEqual(stream.abort(), [])
        self.assertFalse(self.frontend_pull.poll(50))

        # The real scheduler abort entry point. Only the exact waiting RID is
        # removed, only the exact running RID is marked to finish, and the
        # prefix-colliding/healthy peers keep progressing.
        self.start_patch(patch.object(
            scheduler_module, "get_serving",
            return_value=NS(weight_version=None)))
        self.start_patch(patch.object(
            scheduler_module, "compute_weight_version_spans",
            return_value=None))
        sched = object.__new__(Scheduler)
        sched.chunked_req = None
        sched._pending_chunked_abort_req = None
        sched._pending_chunked_abort_spec = None
        sched.mm_receiver = None
        sched.dllm_config = None
        grammar = object.__new__(GrammarManager)
        grammar.grammar_queue = []
        sched.grammar_manager = grammar
        sched.disaggregation_mode = DisaggregationMode.NULL
        sched._release_aborted_request = Mock()
        sched.beam_coordinator = Mock()
        sched.echoes = []
        sched.ipc_channels = NS(send_to_tokenizer=NS(
            send_output=lambda req, _receiver: sched.echoes.append(req)))
        wait_exact = self.queued_req("wait-0")
        wait_peer = self.queued_req("wait-0-peer")
        wait_healthy = self.queued_req("healthy")
        for req in (wait_exact, wait_peer, wait_healthy):
            req.kv = NS(holds_mamba=False)
            req.weight_version_events = []
            req.output_ids = []
            req.finished = lambda: False
        run_exact = NS(rid="run-0", to_finish=None, kv=NS(holds_mamba=False),
                       finished=lambda: False)
        run_peer = NS(rid="run-0-peer", to_finish=None,
                      kv=NS(holds_mamba=False), finished=lambda: False)
        sched.waiting_queue = [wait_exact, wait_peer, wait_healthy]
        sched.collect_inflight_reqs = lambda: [run_exact, run_peer]

        sched.abort_request(io.AbortReq(rid="", exact_rids=["wait-0", "run-0"]))

        self.assertEqual(
            [r.rid for r in sched.waiting_queue], ["wait-0-peer", "healthy"])
        self.assertIsNotNone(run_exact.to_finish)
        self.assertIsNone(run_peer.to_finish)
        self.assertEqual([e.rid for e in sched.echoes], ["wait-0"])

        # The ordinary abort echo retires exactly the aborted children; the
        # undispatched sibling is untouched, and a later failure is a no-op.
        for rid in ("child-0", "child-1"):
            self.scheduler_abort(rid)
            self.assertNotIn(rid, m.rid_to_state)
        self.assertEqual(stream.blocked_rids(), [])
        self.assertEqual(stream.retired_rids, ["child-0", "child-1"])
        self.assertIn("child-never", m.rid_to_state)
        self.assertEqual(stream.abort(), [])
        self.assertFalse(self.frontend_pull.poll(50))


    def require_bounded(self):
        if not (
            hasattr(tm, "OUTWARD_STREAM_MAX_PENDING_CHUNKS")
            and hasattr(tm, "OutwardStream")
        ):
            self.skipTest("bounded outward stream only")

    async def chat_response(self, rid, block=True, marker=b"hello"):
        """Build one real chat streaming response with controlled ASGI writes."""
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [],
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 80),
        }
        asgi = ControlledASGI(marker=marker, block=block)
        raw = Request(scope, asgi.receive)
        response = await self.chat._handle_streaming_request(
            self.obj(rid), self.req, raw)
        self.assertTrue(hasattr(response, "body_iterator"), response)
        stream = scope.get(
            getattr(tm, "OUTWARD_STREAM_SCOPE_KEY", OUTWARD_STREAM_SCOPE_KEY))
        self.assertIsNotNone(
            stream, "the response scope did not receive the stream budget")
        task = asyncio.create_task(response(scope, asgi.receive, asgi.send))
        self.addAsyncCleanup(self._close_asgi, asgi, task)
        return asgi, stream, task, rid

    async def _close_asgi(self, asgi, task):
        asgi.release.set()
        asgi.disconnect.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    def failure_echo(self, stream):
        return {
            "type": "abort",
            "status_code": HTTPStatus.INTERNAL_SERVER_ERROR,
            "message": stream.failure_message,
        }

    async def test_pending_send_bounds_and_healthy_peer(self):
        """Charges cover the unfinished send; a healthy peer completes."""
        self.require_bounded()
        self.routed_setup()

        blocked, stream, task, rid = await self.chat_response("stream-blocked")
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)
        peer, peer_stream, peer_task, peer_rid = await self.chat_response(
            "stream-peer", block=False)
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)

        # Hold the first model-content write of the affected stream unfinished.
        await self.scheduler_delta(rid, "hello", [11])
        await asyncio.wait_for(blocked.blocked.wait(), 3)
        # The item was drained from out_list and yielded to the ASGI layer, but
        # its charge is still held because the write has not completed.
        self.assertEqual(stream.pending_chunks, 1)
        in_flight_bytes = stream.pending_bytes
        self.assertGreater(in_flight_bytes, len(b"hello"))

        # With the queue empty except that write, a one-item budget already
        # rejects the next producer output: the in-flight write is counted.
        stream.max_pending_chunks = 1
        await self.scheduler_delta(rid, "more", [12])
        self.assertEqual(stream.failure, "output_backlog")
        self.assertEqual(stream.pending_chunks, 1)
        abort = self.recv_frontend()
        self.assertIsInstance(abort, io.AbortReq)
        self.assertEqual(abort.rid, "")
        self.assertEqual(abort.exact_rids, [rid])

        # The shared receiver keeps delivering the healthy peer, in order,
        # while the failed writer is still blocked in its ASGI send.
        self.assertFalse(blocked.release.is_set())
        await self.scheduler_delta(peer_rid, "alpha", [21])
        await self.scheduler_delta(peer_rid, "beta", [22])
        await self.scheduler_result(peer_rid, "omega", [23], {"type": "stop"})
        await asyncio.wait_for(peer_task, 8)
        self.assertFalse(
            blocked.release.is_set(),
            "the healthy peer waited for the blocked writer",
        )
        body = peer.body
        data = [json.loads(x[6:]) for x in body.split(b"\n\n")
                if x.startswith(b"data: {")]
        self.assertEqual(
            "".join(c["delta"].get("content") or "" for d in data
                    for c in d["choices"]),
            "alpha" + "beta" + "omega",
        )
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        self.assertIsNone(peer_stream.failure)

        # The exact abort echo is the affected stream's explicit terminal
        # error; only then is the RID retired.
        self.scheduler_abort(rid, self.failure_echo(stream))
        self.assertNotIn(rid, self.manager.rid_to_state)
        blocked.release.set()
        await asyncio.wait_for(task, 8)
        body = blocked.body
        self.assertIn(b'"error"', body)
        self.assertIn(stream.failure_message.encode(), body)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        self.assertEqual(stream.pending_chunks, 0)
        self.assertEqual(stream.retired_rids, [rid])

    async def test_pending_byte_limit_counts_in_flight_send(self):
        """The byte bound alone can reject, covering the unfinished write."""
        self.require_bounded()
        self.routed_setup()
        asgi, stream, task, rid = await self.chat_response("byte-blocked")
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)

        await self.scheduler_delta(rid, "hello", [11])
        await asyncio.wait_for(asgi.blocked.wait(), 3)
        in_flight_bytes = stream.pending_bytes
        self.assertGreater(in_flight_bytes, 0)

        # Exactly the in-flight bytes fit, so the next output overflows even
        # though it is the first queued item.
        stream.max_pending_bytes = in_flight_bytes
        await self.scheduler_delta(rid, "more", [12])
        self.assertEqual(stream.failure, "output_backlog")
        self.assertEqual(stream.pending_bytes, in_flight_bytes)
        abort = self.recv_frontend()
        self.assertEqual(abort.exact_rids, [rid])

        self.scheduler_abort(rid, self.failure_echo(stream))
        asgi.release.set()
        await asyncio.wait_for(task, 8)
        self.assertIn(b'"error"', asgi.body)
        self.assertEqual(stream.pending_bytes, 0)

    async def test_write_deadline_fails_unfinished_write(self):
        """An unfinished write past its own deadline fails the stream."""
        self.require_bounded()
        self.routed_setup()
        asgi, stream, task, rid = await self.chat_response("write-deadline")
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)
        stream.write_deadline_seconds = 0.2
        stream.first_content_seconds = 5.0

        await self.scheduler_delta(rid, "hello", [11])
        await asyncio.wait_for(asgi.blocked.wait(), 3)
        # Model content already satisfied the first-content clock; it does not
        # exempt the later blocked write.
        self.assertIsNotNone(stream.first_content_at)
        start = asgi.blocked_at
        try:
            await asyncio.wait_for(task, 3)
        except BaseException as exc:
            caught = exc
        else:
            self.fail("the blocked write did not fail")
        elapsed = time.monotonic() - start
        self.assertIsInstance(caught, TimeoutError)
        if OutwardStreamWriteTimeout is not None:
            self.assertIsInstance(caught, OutwardStreamWriteTimeout)
        self.assertEqual(stream.failure, "write_deadline")
        self.assertGreaterEqual(elapsed, 0.15)
        self.assertLess(elapsed, 1.5)

        abort = self.recv_frontend()
        self.assertEqual(abort.rid, "")
        self.assertEqual(abort.exact_rids, [rid])
        # Blocked until the existing cleanup path acknowledges the abort.
        self.assertEqual(stream.blocked_rids(), [rid])
        self.scheduler_abort(rid, self.failure_echo(stream))
        self.assertEqual(stream.blocked_rids(), [])
        self.assertEqual(stream.retired_rids, [rid])
        self.assertNotIn(rid, self.manager.rid_to_state)

    async def test_first_content_deadline_ignores_comments_and_setup(self):
        """Heartbeats, role/setup frames and writes never restart the clock."""
        self.require_bounded()
        self.start_patch(patch.object(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS", 0.05))
        self.start_patch(patch.object(tm, "_REQUEST_STATE_WAIT_TIMEOUT", 0.05))
        self.routed_setup()
        asgi, stream, task, rid = await self.chat_response("first-content")
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)
        stream.first_content_seconds = 0.3
        stream.write_deadline_seconds = 60.0

        # A setup-only model output (no text, no ids) still produces the
        # adapter's role frame and heartbeats, never model content.
        await self.scheduler_delta(rid, "", [])
        await asyncio.sleep(0.05)
        self.assertIsNone(stream.first_content_at)
        t0 = time.monotonic()
        while stream.failure is None and time.monotonic() - t0 < 2:
            await asyncio.sleep(0.02)
        elapsed = time.monotonic() - t0
        self.assertEqual(stream.failure, "first_content_deadline")
        self.assertGreaterEqual(stream.heartbeats, 2)
        self.assertGreaterEqual(elapsed, 0.15)
        self.assertLess(elapsed, 1.5)

        abort = self.recv_frontend()
        self.assertEqual(abort.exact_rids, [rid])
        self.scheduler_abort(rid, self.failure_echo(stream))
        await asyncio.wait_for(task, 8)
        body = asgi.body
        self.assertIn(b'"error"', body)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        self.assertNotIn(rid, self.manager.rid_to_state)

    async def test_heartbeat_count_and_elapsed_caps(self):
        """Each heartbeat cap binds on its own and never resets other clocks."""
        self.require_bounded()
        self.start_patch(patch.object(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS", 0.05))
        self.start_patch(patch.object(tm, "_REQUEST_STATE_WAIT_TIMEOUT", 0.05))
        self.routed_setup()

        gen = self.manager.generate_request(
            self.obj("cap-count"), prefill_heartbeat=True)
        self.assertEqual(await anext(gen), comment("open"))
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)
        stream = self.manager.rid_to_state["cap-count"].outward_stream
        stream.max_heartbeats = 3
        stream.heartbeat_seconds = 60.0
        stream.first_content_seconds = 60.0
        pending = asyncio.create_task(anext(gen))
        for _ in range(2):
            done, _ = await asyncio.wait({pending}, timeout=1)
            self.assertTrue(done)
            frame = pending.result()
            self.assertTrue(
                isinstance(frame, str) and frame.startswith(": "), frame)
            pending = asyncio.create_task(anext(gen))
        self.assertEqual(stream.heartbeats, 3)
        # Keep the same pending request open: cancelling it would close the
        # generator instead of observing that no further comment arrives.
        done, _ = await asyncio.wait({pending}, timeout=0.3)
        self.assertFalse(done, "a comment exceeded the heartbeat count cap")
        self.finish("cap-count")
        done, _ = await asyncio.wait({pending}, timeout=1)
        self.assertTrue(done)
        self.assertIsInstance(pending.result(), dict)
        with self.assertRaises(StopAsyncIteration):
            await anext(gen)

        gen = self.manager.generate_request(
            self.obj("cap-time"), prefill_heartbeat=True)
        self.assertEqual(await anext(gen), comment("open"))
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)
        stream = self.manager.rid_to_state["cap-time"].outward_stream
        stream.max_heartbeats = 10_000
        stream.heartbeat_seconds = 0.2
        stream.first_content_seconds = 0.6
        t0 = time.monotonic()
        count = 0
        last_comment = None
        terminal = None
        pending = asyncio.create_task(anext(gen))
        while terminal is None and time.monotonic() - t0 < 3:
            done, _ = await asyncio.wait({pending}, timeout=0.05)
            if done:
                frame = pending.result()
                if isinstance(frame, dict):
                    terminal = frame
                    break
                self.assertIsInstance(frame, str)
                count += 1
                last_comment = time.monotonic() - t0
                pending = asyncio.create_task(anext(gen))
                continue
            if stream.failure is not None:
                abort = self.recv_frontend()
                self.assertEqual(abort.exact_rids, ["cap-time"])
                self.scheduler_abort("cap-time", self.failure_echo(stream))
                done, _ = await asyncio.wait({pending}, timeout=1)
                self.assertTrue(done)
                terminal = pending.result()
                break
        self.assertGreaterEqual(count, 1)
        # The elapsed cap stopped comments at its own bound.
        self.assertGreaterEqual(last_comment, 0.15)
        self.assertLess(last_comment, 0.6)
        self.assertEqual(stream.heartbeats, 1 + count)
        # The heartbeat cutoff does not stop or reset the first-content clock.
        self.assertEqual(stream.failure, "first_content_deadline")
        self.assertGreaterEqual(time.monotonic() - t0, 0.45)
        self.assertIsInstance(terminal, dict)
        self.assertEqual(
            terminal["meta_info"]["finish_reason"]["type"], "abort")
        await gen.aclose()

    # ---- Outward finalization: terminal charge, warmup deadline, drain, -----
    # ---- and the non-chat adapters' raw ASGI wire contracts. ---------------

    def response_scope(self, path):
        return {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [],
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 80),
        }

    async def wait_for_body(self, asgi, marker, timeout=3):
        t0 = time.monotonic()
        while marker not in asgi.body:
            if time.monotonic() - t0 > timeout:
                self.fail(f"response never wrote {marker!r}: {asgi.body!r}")
            await asyncio.sleep(0.01)

    async def recv_frontend_async(self, task=None, timeout=3):
        """Wait for the dispatch without blocking the loop the generator needs."""
        t0 = time.monotonic()
        while not self.frontend_pull.poll(0):
            if task is not None and task.done():
                task.result()  # surface an early adapter error
            if time.monotonic() - t0 > timeout:
                self.fail("no frontend IPC dispatch")
            await asyncio.sleep(0.005)
        return io.sock_recv(self.frontend_pull)

    async def drive_response(self, response, path, scope=None, asgi=None):
        """Run one real response through raw ASGI and the scheduler IPC."""
        self.manager.config_value = lambda name: None
        self.start_patch(patch.object(
            tm, "get_spec", return_value=NS(speculative_algorithm=None)))
        asgi = asgi or ControlledASGI(block=False)
        scope = scope or self.response_scope(path)
        task = asyncio.create_task(response(scope, asgi.receive, asgi.send))
        self.addAsyncCleanup(self._close_asgi, asgi, task)
        tokenized = await self.recv_frontend_async(task)
        rid = tokenized.rid
        await self.scheduler_delta(rid, "alpha", [11])
        await self.wait_for_body(asgi, b"alpha")
        await self.scheduler_result(rid, "omega", [12], {"type": "stop"})
        await asyncio.wait_for(task, 8)
        self.assertEqual(asgi.sent[0]["type"], "http.response.start")
        self.assertEqual(asgi.sent[0]["status"], HTTPStatus.OK)
        headers = {k.lower(): v for k, v in asgi.sent[0]["headers"]}
        self.assertIn(b"text/event-stream", headers[b"content-type"])
        return asgi, rid

    @staticmethod
    def sse_json(body):
        return [
            json.loads(frame[6:])
            for frame in body.split(b"\n\n")
            if frame.startswith(b"data: {")
        ]

    @staticmethod
    def sse_events(body):
        events = []
        for frame in body.split(b"\n\n"):
            lines = frame.split(b"\n")
            if len(lines) >= 2 and lines[0].startswith(b"event: "):
                events.append((lines[0][7:].decode(), json.loads(lines[1][6:])))
        return events

    @staticmethod
    def completion_text(frames):
        return "".join(
            choice.get("text") or ""
            for frame in frames
            for choice in frame.get("choices") or []
        )

    async def test_terminal_output_stays_charged_through_send(self):
        """An accepted terminal keeps its handoff charge until its write ends."""
        self.require_bounded()
        self.routed_setup()
        asgi, stream, task, rid = await self.chat_response(
            "terminal-charge", marker=b"omega")
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)

        await self.scheduler_delta(rid, "alpha", [11])
        await asyncio.wait_for(
            asyncio.create_task(self._wait_pending(stream, 0)), 3)
        await self.scheduler_result(rid, "omega", [12], {"type": "stop"})
        await asyncio.wait_for(asgi.blocked.wait(), 3)
        # The terminal was drained from out_list and handed to ASGI; its
        # charge is still held because that final write has not completed.
        self.assertEqual(stream.pending_chunks, 1)
        self.assertGreater(stream.pending_bytes, len(b"omega"))
        self.assertIsNone(stream.failure)
        self.assertEqual(stream.blocked_rids(), [])

        asgi.release.set()
        await asyncio.wait_for(task, 8)
        self.assertEqual(stream.pending_chunks, 0)
        self.assertEqual(stream.pending_bytes, 0)
        body = asgi.body
        self.assertEqual(
            "".join(c["delta"].get("content") or "" for d in self.sse_json(body)
                    for c in d["choices"]),
            "alphaomega",
        )
        self.assertNotIn(b'"error"', body)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))

    @staticmethod
    async def _wait_pending(stream, expected, timeout=3):
        t0 = time.monotonic()
        while stream.pending_chunks != expected:
            if time.monotonic() - t0 > timeout:
                raise AssertionError(
                    f"pending_chunks stayed {stream.pending_chunks}, "
                    f"expected {expected}")
            await asyncio.sleep(0.01)

    async def test_terminal_over_budget_fails_without_abort_echo(self):
        """An over-budget terminal is an explicit error, never a success."""
        self.require_bounded()
        self.routed_setup()
        asgi, stream, task, rid = await self.chat_response(
            "terminal-over", marker=b"alpha")
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)

        await self.scheduler_delta(rid, "alpha", [11])
        await asyncio.wait_for(asgi.blocked.wait(), 3)
        # Exactly the in-flight write fits; the terminal itself overflows.
        stream.max_pending_chunks = 1
        await self.scheduler_result(rid, "omega", [12], {"type": "stop"})
        self.assertEqual(stream.failure, "output_backlog")
        self.assertEqual(stream.pending_chunks, 1)
        # The finished RID was already retired, so no abort could echo and
        # the producer queued the explicit error terminal instead of payload.
        self.assertNotIn(rid, self.manager.rid_to_state)
        self.assertFalse(self.frontend_pull.poll(200), "an echo was expected")
        self.assertEqual(stream.retired_rids, [rid])

        asgi.release.set()
        await asyncio.wait_for(task, 8)
        body = asgi.body
        self.assertIn(b'"error"', body)
        self.assertIn(stream.failure_message.encode(), body)
        self.assertNotIn(b"omega", body)  # the over-budget payload is dropped
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        self.assertEqual(stream.pending_chunks, 0)
        self.assertEqual(stream.pending_bytes, 0)

    async def test_over_budget_terminal_metadata_stays_bounded(self):
        """Large terminal metadata/prompt IDs overflow bytes, not chunks."""
        self.require_bounded()
        self.routed_setup()
        self.start_patch(patch.object(
            http_server, "_global_state", NS(tokenizer_manager=self.manager)))

        # Victim: native /generate, first content write held unfinished.
        victim_asgi = ControlledASGI(marker=b"alpha", block=True)
        victim_scope = self.response_scope("/generate")
        victim_raw = Request(victim_scope, victim_asgi.receive)
        victim_resp = await http_server.generate_request(
            self.obj("meta-over"), victim_raw)
        victim_task = asyncio.create_task(
            victim_resp(victim_scope, victim_asgi.receive, victim_asgi.send))
        self.addAsyncCleanup(self._close_asgi, victim_asgi, victim_task)
        victim = await self.recv_frontend_async(victim_task)
        victim_rid = victim.rid
        stream = victim_scope[OUTWARD_STREAM_SCOPE_KEY]
        self.assertIsNotNone(stream)

        # Peer: an unrelated healthy native /generate response.
        peer_asgi = ControlledASGI(block=False)
        peer_scope = self.response_scope("/generate")
        peer_raw = Request(peer_scope, peer_asgi.receive)
        peer_resp = await http_server.generate_request(
            self.obj("meta-peer"), peer_raw)
        peer_task = asyncio.create_task(
            peer_resp(peer_scope, peer_asgi.receive, peer_asgi.send))
        self.addAsyncCleanup(self._close_asgi, peer_asgi, peer_task)
        peer = await self.recv_frontend_async(peer_task)
        peer_rid = peer.rid

        await self.scheduler_delta(victim_rid, "alpha", [11])
        await asyncio.wait_for(victim_asgi.blocked.wait(), 3)
        in_flight_bytes = stream.pending_bytes
        self.assertEqual(stream.pending_chunks, 1)
        # Chunk capacity is untouched: this overflow is driven only by the
        # terminal's metadata/prompt IDs against the byte bound.
        self.assertLess(stream.pending_chunks, stream.max_pending_chunks)
        stream.max_pending_bytes = in_flight_bytes + 512

        # Prompt IDs and payload-bearing metadata alone push the terminal far
        # past the byte budget while the alpha write is still pending.
        self.manager.rid_to_state[victim_rid].prompt_token_ids = list(
            range(4096))
        huge_hidden = [list(range(4096))]
        await self.scheduler_result(
            victim_rid, "omega", [12], {"type": "stop"},
            hidden_states=[huge_hidden])

        self.assertEqual(stream.failure, "output_backlog")
        self.assertEqual(stream.pending_chunks, 1)
        self.assertLess(stream.pending_chunks, stream.max_pending_chunks)
        self.assertFalse(
            self.frontend_pull.poll(200),
            "the retired terminal RID has no live child to abort",
        )

        # The shared receiver keeps serving the healthy peer's output in
        # order while the failed writer is still blocked in its ASGI send.
        await self.scheduler_delta(peer_rid, "alpha", [21])
        await self.scheduler_delta(peer_rid, "beta", [22])
        await self.scheduler_result(peer_rid, "omega", [23], {"type": "stop"})
        await asyncio.wait_for(peer_task, 8)
        self.assertFalse(victim_asgi.release.is_set())
        peer_body = peer_asgi.body
        peer_frames = self.sse_json(peer_body)
        self.assertEqual(
            "".join(f.get("text") or "" for f in peer_frames),
            "alpha" + "beta" + "omega",
        )
        self.assertTrue(peer_body.endswith(b"data: [DONE]\n\n"))
        self.assertNotIn(b'"error"', peer_body)
        self.assertIsNone(peer_scope[OUTWARD_STREAM_SCOPE_KEY].failure)

        victim_asgi.release.set()
        await asyncio.wait_for(victim_task, 8)
        body = victim_asgi.body
        frames = self.sse_json(body)
        finish = [
            f for f in frames
            if (f.get("meta_info") or {}).get("finish_reason")
        ]
        self.assertEqual(len(finish), 1)
        terminal = finish[0]
        self.assertEqual(terminal["text"], "")
        self.assertEqual(terminal["output_ids"], [])
        self.assertNotIn("prompt_token_ids", terminal)
        self.assertEqual(
            terminal["meta_info"]["finish_reason"]["type"], "abort")
        self.assertEqual(
            terminal["meta_info"]["finish_reason"]["status_code"], 500)
        self.assertEqual(
            terminal["meta_info"]["finish_reason"]["message"],
            stream.failure_message,
        )
        # Only bounded, allowlisted scalar metadata (plus the server-set send
        # timestamp added by the finalization path) survives the replacement.
        self.assertEqual(
            set(terminal["meta_info"]) - {"finish_reason"},
            {"id", "prompt_tokens", "completion_tokens", "reasoning_tokens",
             "cached_tokens", "response_sent_to_client_ts"},
        )
        self.assertEqual(terminal["meta_info"]["prompt_tokens"], 19)
        self.assertEqual(terminal["meta_info"]["completion_tokens"], 1)
        self.assertNotIn(b"hidden_states", body)
        self.assertNotIn(b"omega", body)
        self.assertLess(len(body), 4096)
        self.assertEqual(body.count(b"data: [DONE]"), 1)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        self.assertEqual(stream.pending_chunks, 0)
        self.assertEqual(stream.pending_bytes, 0)

    async def test_hidden_warmup_respects_first_content_deadline(self):
        """The n>1 hidden warmup cannot outlive the outward content deadline."""
        self.require_bounded()
        self.start_patch(
            patch.object(tm, "OUTWARD_STREAM_FIRST_CONTENT_SECONDS", 0.3))
        self.manager.config_value = lambda name: None
        self.use_frontend_ipc()

        async def run_warmup(heartbeat, rid):
            obj = self.obj(None)
            obj.sampling_params = {"n": 2}
            gen = self.manager.generate_request(obj, prefill_heartbeat=heartbeat)
            seen = []

            async def consume():
                while True:
                    item = await anext(gen)
                    seen.append(item)
                    if isinstance(item, dict):
                        return item

            consumer = asyncio.create_task(consume())
            self.addAsyncCleanup(self._close_gen, consumer, gen)
            tokenized = await self.recv_frontend_async(consumer)
            warmup = tokenized.rid
            self.assertFalse(tokenized.stream, "hidden warmup must not stream")
            stream = obj.outward_stream
            t0 = time.monotonic()
            while stream.failure is None and time.monotonic() - t0 < 2:
                await asyncio.sleep(0.02)
            elapsed = time.monotonic() - t0
            self.assertEqual(stream.failure, "first_content_deadline")
            # Warmup output, comments and setup never satisfy the clock.
            self.assertIsNone(stream.first_content_at)
            self.assertGreaterEqual(elapsed, 0.15)
            self.assertLess(elapsed, 1.5)
            abort = self.recv_frontend()
            self.assertEqual(abort.exact_rids, [warmup])
            self.scheduler_abort(warmup, self.failure_echo(stream))
            terminal = await asyncio.wait_for(consumer, 3)
            self.assertEqual(
                terminal["meta_info"]["finish_reason"]["type"], "abort")
            self.assertEqual(
                terminal["meta_info"]["finish_reason"]["message"],
                stream.failure_message,
            )
            if heartbeat:
                comments = [x for x in seen if isinstance(x, str)]
                self.assertGreaterEqual(len(comments), 1)
                self.assertTrue(all(c.startswith(": ") for c in comments))
            else:
                self.assertEqual(seen, [terminal])
            with self.assertRaises(StopAsyncIteration):
                await anext(gen)

        self.start_patch(patch.object(tm, "PREFILL_IDLE_HEARTBEAT_SECONDS", 0.05))
        await run_warmup(False, "warmup-quiet")
        await run_warmup(True, "warmup-comments")

    async def _close_gen(self, consumer, gen):
        if not consumer.done():
            consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        await gen.aclose()

    async def drain_case(self, rid, marker):
        asgi, stream, task, rid = await self.chat_response(rid, marker=marker)
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)
        await self.scheduler_delta(rid, "alpha", [11])
        await self.scheduler_result(rid, "omega", [12], {"type": "stop"})
        await asyncio.wait_for(asgi.blocked.wait(), 4)
        # Scheduler work is released; only the outer adapter write is left.
        self.assertNotIn(rid, self.manager.rid_to_state)
        self.assertEqual(stream.http_drain_rids(), [rid])
        self.assertEqual(self.manager.outward_request_counts(), (0, 1))
        self.assertEqual(
            self.collector.set_outward_request_counts.call_args.kwargs[
                "http_drain"],
            1,
        )
        asgi.release.set()
        await asyncio.wait_for(task, 8)
        self.assertEqual(stream.http_drain_rids(), [])
        self.assertEqual(self.manager.outward_request_counts(), (0, 0))
        self.assertTrue(asgi.body.endswith(b"data: [DONE]\n\n"))
        return stream

    async def test_http_drain_spans_adapter_finish_usage_and_done(self):
        """HTTP-only drain is owned by the outer response, not the generator."""
        self.require_bounded()
        self.routed_setup()
        self.collector = Mock()
        self.manager.metrics_collector = self.collector

        # Usage chunk pending: the terminal was yielded, the adapter is still
        # writing its finish/usage tail.
        stream = await self.drain_case("drain-usage", b'"usage"')
        calls = len(self.collector.set_outward_request_counts.call_args_list)
        self.assertEqual(
            self.collector.set_outward_request_counts.call_args.kwargs[
                "http_drain"],
            0,
        )
        # Completion cleared drain exactly once; a repeated teardown is a no-op.
        stream.finish_http_drain()
        self.assertEqual(
            len(self.collector.set_outward_request_counts.call_args_list), calls)

        # [DONE] pending: still visible through the final send.
        await self.drain_case("drain-done", b"[DONE]")
        self.assertEqual(self.manager.outward_request_counts(), (0, 0))

    async def test_http_drain_clears_on_response_teardown(self):
        """A cancelled response clears its own drain entry."""
        self.require_bounded()
        self.routed_setup()
        self.collector = Mock()
        self.manager.metrics_collector = self.collector
        asgi, stream, task, rid = await self.chat_response(
            "drain-teardown", marker=b"[DONE]")
        self.assertIsInstance(self.recv_frontend(), io.TokenizedGenerateReqInput)
        await self.scheduler_delta(rid, "alpha", [11])
        await self.scheduler_result(rid, "omega", [12], {"type": "stop"})
        await asyncio.wait_for(asgi.blocked.wait(), 4)
        self.assertEqual(self.manager.outward_request_counts(), (0, 1))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(stream.http_drain_rids(), [])
        self.assertEqual(self.manager.outward_request_counts(), (0, 0))

    async def test_completions_route_wire_contract(self):
        self.require_bounded()
        self.use_frontend_ipc()
        asgi = ControlledASGI(block=False)
        scope = self.response_scope("/v1/completions")
        raw = Request(scope, asgi.receive)
        request = CompletionRequest(
            model="fixture", prompt="hi", max_tokens=4, stream=True,
            stream_options={"include_usage": True})
        response = await self.comp._handle_streaming_request(
            self.obj("comp-wire"), request, raw)
        asgi, _ = await self.drive_response(
            response, "/v1/completions", scope=scope, asgi=asgi)
        body = asgi.body
        frames = self.sse_json(body)
        self.assertEqual(self.completion_text(frames), "alphaomega")
        # Exactly one finish-bearing choice, and it is the requested stop.
        finishes = [
            choice["finish_reason"]
            for frame in frames
            for choice in frame.get("choices") or []
            if choice.get("finish_reason") is not None
        ]
        self.assertEqual(finishes, ["stop"])
        # Requested usage appears once, before the sole final [DONE].
        usage = [f["usage"] for f in frames if f.get("usage")]
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["prompt_tokens"], 19)
        self.assertEqual(usage[0]["completion_tokens"], 1)
        self.assertEqual(body.count(b"data: [DONE]"), 1)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        self.assertLess(body.rindex(b'"usage"'), body.index(b"data: [DONE]"))
        self.assertNotIn(b'"error"', body)
        self.assertIn(b": {", body)  # heartbeat comments stay comments

    async def test_anthropic_route_wire_contract(self):
        self.require_bounded()
        if BoundedStreamingResponse is None:
            self.skipTest("bounded outward stream only")
        self.use_frontend_ipc()
        anthropic = object.__new__(AnthropicServing)
        anthropic.openai_serving_chat = self.chat
        request = AnthropicMessagesRequest(
            model="fixture", max_tokens=4, stream=True,
            messages=[{"role": "user", "content": "hi"}])
        # The real handler converts the request with stream usage enabled
        # before calling the stream generator; without it no chunk carries
        # the input usage the message_start must report.
        processed = ChatCompletionRequest(
            model="fixture", messages=[{"role": "user", "content": "hi"}],
            stream=True,
            stream_options={"include_usage": True,
                            "continuous_usage_stats": True})
        response = BoundedStreamingResponse(
            anthropic._generate_anthropic_stream(
                self.obj("anth-wire"), processed, request, None),
            media_type="text/event-stream",
        )
        asgi, _ = await self.drive_response(response, "/v1/messages")
        body = asgi.body
        events = self.sse_events(body)
        names = [name for name, _ in events]
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-1], "message_stop")
        self.assertEqual(names.count("message_stop"), 1)
        text = "".join(
            event["delta"].get("text") or ""
            for name, event in events
            if name == "content_block_delta"
            and event.get("delta", {}).get("type") == "text_delta"
        )
        self.assertEqual(text, "alphaomega")
        # Input usage is reported on the sole message_start.
        starts = [e for n, e in events if n == "message_start"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]["message"]["usage"]["input_tokens"], 19)
        self.assertEqual(starts[0]["message"]["usage"]["output_tokens"], 0)
        # Exactly one terminal delta, carrying the stop reason and output
        # usage, immediately before the sole message_stop.
        delta = [e for n, e in events if n == "message_delta"]
        self.assertEqual(len(delta), 1)
        self.assertEqual(delta[0]["delta"]["stop_reason"], "end_turn")
        self.assertEqual(delta[0]["usage"]["output_tokens"], 1)
        self.assertEqual(names[-2:], ["message_delta", "message_stop"])
        self.assertEqual(names.count("message_stop"), 1)
        self.assertNotIn(b"[DONE]", body)
        self.assertNotIn(b'"error"', body)

    async def test_generate_route_wire_contract(self):
        self.require_bounded()
        self.use_frontend_ipc()
        self.start_patch(patch.object(
            http_server, "_global_state", NS(tokenizer_manager=self.manager)))
        asgi = ControlledASGI(block=False)
        scope = self.response_scope("/generate")
        raw = Request(scope, asgi.receive)
        response = await http_server.generate_request(self.obj("gen-wire"), raw)
        asgi, _ = await self.drive_response(
            response, "/generate", scope=scope, asgi=asgi)
        body = asgi.body
        frames = self.sse_json(body)
        self.assertEqual("".join(f.get("text") or "" for f in frames),
                         "alphaomega")
        # Exactly one finish-bearing JSON frame, with the requested reason
        # and token counts, followed only by the sole final [DONE].
        terminals = [
            f for f in frames
            if (f.get("meta_info") or {}).get("finish_reason")
        ]
        self.assertEqual(len(terminals), 1)
        terminal = terminals[0]
        self.assertEqual(
            terminal["meta_info"]["finish_reason"]["type"], "stop")
        self.assertEqual(terminal["meta_info"]["prompt_tokens"], 19)
        self.assertEqual(terminal["meta_info"]["completion_tokens"], 1)
        self.assertEqual(body.count(b"data: [DONE]"), 1)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        # The terminal is the last JSON frame, i.e. it precedes only [DONE].
        self.assertIs(frames[-1], terminal)
        self.assertNotIn(b'"error"', body)

    async def test_responses_route_wire_contract(self):
        self.require_bounded()
        if BoundedStreamingResponse is None:
            self.skipTest("bounded outward stream only")
        self.use_frontend_ipc()
        handler = object.__new__(serving_responses.OpenAIServingResponses)
        handler.tokenizer_manager = self.manager
        handler.tool_call_parser = handler.reasoning_parser = None
        handler.enable_response_store = handler.enable_prompt_tokens_details = False
        request = ResponsesRequest(model="fixture", input="hi", stream=True)
        ctx = serving_responses.SimpleContext()
        engine = handler._generate_with_builtin_tools(
            "resp-wire", None, self.obj("resp-wire"), {}, ctx)
        generator = handler.responses_stream_generator_non_harmony(
            request, {}, engine, "fixture", None, NS(), require_reasoning=False)
        response = BoundedStreamingResponse(
            generator, media_type="text/event-stream")
        asgi, _ = await self.drive_response(response, "/v1/responses")
        body = asgi.body
        events = self.sse_events(body)
        names = [name for name, _ in events]
        self.assertEqual(names[0], "response.created")
        self.assertIn("response.in_progress", names)
        self.assertEqual(names[-1], "response.completed")
        self.assertEqual(names.count("response.completed"), 1)
        text = "".join(
            event.get("delta") or ""
            for name, event in events
            if name == "response.output_text.delta"
        )
        self.assertEqual(text, "alphaomega")
        completed = events[-1][1]
        usage = completed["response"]["usage"]
        self.assertEqual(usage["input_tokens"], 19)
        self.assertGreaterEqual(usage["output_tokens"], 1)
        self.assertNotIn("response.failed", names)
        self.assertNotIn(b'"status":"failed"', body)


if __name__ == "__main__":
    unittest.main()
