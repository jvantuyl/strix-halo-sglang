#!/usr/bin/env python3
"""Private CPU-only export fixture for patch 71's request census.

Run inside the candidate image by ID (no model, no GPU, no listening port):

    docker run --rm --network none --entrypoint python3 \
        -v "$PWD/tests:/fixture:ro" <image-id> \
        /fixture/check_request_census_export.py

The fixture drives the real scheduler metrics collector and the actual
``/metrics`` route, writes and reads a real ``LoadSnapshot`` through the SHM
writer, queries the real ``/v1/loads`` route (JSON and Prometheus), and checks
the tokenizer-owned blocked/HTTP-drain gauges.  It exposes no socket.
"""

from __future__ import annotations

import argparse
import enum
import json
import os
import shutil
import sys
import tempfile
import types

_TMP_ROOT = os.environ.get("CENSUS_FIXTURE_TMP", "/var/tmp")
if not os.path.isdir(_TMP_ROOT):
    _TMP_ROOT = tempfile.gettempdir()
_WORK = tempfile.mkdtemp(prefix="census-export-", dir=_TMP_ROOT)
_PROM_DIR = os.path.join(_WORK, "prom")
os.makedirs(_PROM_DIR, exist_ok=True)
os.environ["PROMETHEUS_MULTIPROC_DIR"] = _PROM_DIR

from fastapi import FastAPI  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

# The collector imports the disaggregation enum, whose package chain probes the
# GPU at import time. This fixture is CPU-only, so install the pin's unchanged
# three-value enum first (the same stub as the eviction export fixture).
_disagg_utils = types.ModuleType("sglang.srt.disaggregation.utils")


class DisaggregationMode(enum.Enum):
    NULL = "null"
    PREFILL = "prefill"
    DECODE = "decode"

    @staticmethod
    def to_engine_type(mode: str) -> str:
        if mode == "prefill":
            return "prefill"
        if mode == "decode":
            return "decode"
        return "unified"


_disagg_utils.DisaggregationMode = DisaggregationMode
sys.modules["sglang.srt.disaggregation.utils"] = _disagg_utils

# The scheduler collector and /v1/loads read process-wide config that a real
# engine publishes at startup. This fixture owns no engine, so install the few
# leaves they read as plain objects before those modules bind them by name.
from sglang.srt import runtime_context as _rc  # noqa: E402

_rc.exports_expert_balancedness_to_prometheus = lambda: False
_rc.get_schedule = lambda: types.SimpleNamespace(
    prefill_delayer_max_delay_passes=1,
    prefill_delayer_forward_passes_buckets=None,
    prefill_delayer_wait_seconds_buckets=None,
)
_rc.get_parallel = lambda: types.SimpleNamespace(
    tp_size=1,
    pp_size=1,
    dp_size=1,
    dp_rank=0,
    enable_dp_attention=False,
)
_rc.get_observability = lambda: types.SimpleNamespace(
    prompt_tokens_buckets=None,
    generation_tokens_buckets=None,
)

from sglang.srt.entrypoints import v1_loads  # noqa: E402
from sglang.srt.managers.load_snapshot import (  # noqa: E402
    LoadSnapshot,
    ShmLoadSnapshotReader,
    ShmLoadSnapshotWriter,
)
from sglang.srt.managers.scheduler_components.request_census import (  # noqa: E402
    RequestCensus,
)
from sglang.srt.observability.metrics_collector import (  # noqa: E402
    QueueCount,
    SchedulerMetricsCollector,
    SchedulerStats,
    TokenizerMetricsCollector,
)
from sglang.srt.utils.common import (  # noqa: E402
    add_prometheus_middleware,
    set_prometheus_multiproc_dir,
)

LABELS = {
    "model_name": "census-fixture",
    "engine_type": "unified",
    "tp_rank": 0,
    "pp_rank": 0,
    "moe_ep_rank": 0,
    "dp_rank": 0,
}

_RUNNING = "sglang:num_running_reqs"
_PREFILL = "sglang:num_prefill_reqs"
_GENERATION = "sglang:num_generation_reqs"
_QUEUED = "sglang:num_queued_reqs"
_BLOCKED = "sglang:num_blocked_reqs"
_FINISHING = "sglang:num_finishing_reqs"
_LIVE = "sglang:num_live_reqs"
_TRANSPORT_BLOCKED = "sglang:num_transport_blocked_reqs"
_HTTP_DRAIN = "sglang:num_http_drain_reqs"

_FAILURES: list[str] = []
_CHECKS = 0
_SAMPLES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    global _CHECKS
    _CHECKS += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" ({detail})" if detail and not ok else ""))
    if not ok:
        _FAILURES.append(label)


def label_text() -> str:
    return "{" + ",".join(f'{k}="{v}"' for k, v in sorted(LABELS.items())) + "}"


def sample(text: str, name: str, tag: str) -> float:
    prefix = name + "{"
    line = next((ln for ln in text.splitlines() if ln.startswith(prefix)), None)
    check(f"{tag}: {name} is present", line is not None)
    if line is None:
        return float("nan")
    _SAMPLES.append(line)
    return float(line.rsplit(" ", 1)[1])


def stats_from_census(census: RequestCensus) -> SchedulerStats:
    stats = SchedulerStats()
    stats.num_running_reqs = QueueCount(total=census.running)
    stats.num_queue_reqs = QueueCount(total=census.queued)
    stats.num_grammar_queue_reqs = 0
    stats.num_prefill_reqs = census.running_prefill
    stats.num_generation_reqs = census.running_generation
    stats.num_queued_reqs = census.queued
    stats.num_blocked_reqs = census.blocked
    stats.num_finishing_reqs = census.finishing
    stats.num_live_reqs = census.total
    return stats


class FakeTokenizerManager:
    def __init__(self, loads=None, outward=(0, 0)):
        self._loads = list(loads or [])
        self._outward = outward
        self.metrics_collector = None

    async def get_loads(self, include=None, dp_rank=None):
        if dp_rank is not None:
            return [load for load in self._loads if load.dp_rank == dp_rank]
        return list(self._loads)

    def outward_request_counts(self):
        return self._outward


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    print(f"fixture work dir: {_WORK}")
    print(f"sglang package: {__import__('sglang').__file__}")

    set_prometheus_multiproc_dir()
    app = FastAPI()
    add_prometheus_middleware(app)
    app.include_router(v1_loads.router)
    client = TestClient(app)

    collector = SchedulerMetricsCollector(labels=dict(LABELS), server_args=None)

    # 1) Held 1/1/0 prefill-only state.
    prefill_only = RequestCensus(prefill_rids=("p0",))
    collector.log_stats(stats_from_census(prefill_only))
    text = client.get("/metrics").text
    check("prefill-only: num_running_reqs is 1", sample(text, _RUNNING, "prefill-only") == 1.0)
    check("prefill-only: prefill 1 / generation 0",
          sample(text, _PREFILL, "prefill-only") == 1.0
          and sample(text, _GENERATION, "prefill-only") == 0.0)
    check("prefill-only: live 1", sample(text, _LIVE, "prefill-only") == 1.0)

    # 2) Held 5/1/4 mixed state: running == prefill + generation.
    decode = tuple(f"d{i}" for i in range(4))
    mixed = RequestCensus(prefill_rids=("p0",), generation_rids=decode)
    collector.log_stats(stats_from_census(mixed))
    text = client.get("/metrics").text
    held = {
        name: sample(text, name, "mixed")
        for name in (_RUNNING, _PREFILL, _GENERATION, _QUEUED, _BLOCKED, _FINISHING, _LIVE)
    }
    check("mixed: running 5, prefill 1, generation 4",
          (held[_RUNNING], held[_PREFILL], held[_GENERATION]) == (5.0, 1.0, 4.0))
    check("mixed: phase split equals running",
          held[_PREFILL] + held[_GENERATION] == held[_RUNNING])
    check("mixed: live 5", held[_LIVE] == 5.0)

    # 3) Queued, blocked and finishing are separate buckets of the same live set.
    buckets = RequestCensus(
        queued_rids=("q0", "q1"),
        blocked_rids=("b0",),
        finishing_rids=("f0",),
    )
    collector.log_stats(stats_from_census(buckets))
    text = client.get("/metrics").text
    values = {
        name: sample(text, name, "buckets")
        for name in (_RUNNING, _QUEUED, _BLOCKED, _FINISHING, _LIVE)
    }
    check("buckets: running 0, queued 2, blocked 1, finishing 1",
          (values[_RUNNING], values[_QUEUED], values[_BLOCKED], values[_FINISHING])
          == (0.0, 2.0, 1.0, 1.0))
    check("buckets: live is the sum", values[_LIVE] == 4.0)

    # 4) Drained zero.
    collector.log_stats(stats_from_census(RequestCensus()))
    text = client.get("/metrics").text
    check("drained: all scheduler census gauges are 0",
          all(sample(text, name, "drained") == 0.0 for name in
              (_RUNNING, _PREFILL, _GENERATION, _QUEUED, _BLOCKED, _FINISHING, _LIVE)))

    # 5) Real SHM LoadSnapshot round trip and the real /v1/loads route.
    path = os.path.join(_WORK, "loads.shm")
    writer = ShmLoadSnapshotWriter(path, dp_size=1, dp_rank=0)
    snapshot = LoadSnapshot(
        dp_rank=0,
        num_running_reqs=5,
        num_prefill_reqs=1,
        num_generation_reqs=4,
        num_queued_reqs=2,
        num_blocked_reqs=1,
        num_finishing_reqs=1,
        num_live_reqs=9,
    )
    writer.write(snapshot)
    reader = ShmLoadSnapshotReader(path, dp_size=1)
    readback = reader.read(0)
    check("SHM round trip keeps the direct census fields",
          readback is not None
          and (readback.num_running_reqs, readback.num_prefill_reqs,
               readback.num_generation_reqs, readback.num_queued_reqs,
               readback.num_blocked_reqs, readback.num_finishing_reqs,
               readback.num_live_reqs) == (5, 1, 4, 2, 1, 1, 9),
          repr(readback))

    fake = FakeTokenizerManager([readback], outward=(3, 2))
    app.dependency_overrides[v1_loads._get_tokenizer_manager] = lambda: fake
    response = client.get("/v1/loads")
    check("/v1/loads answers 200", response.status_code == 200, str(response.status_code))
    body = response.json()
    load = body["loads"][0]
    check("/v1/loads exposes the direct census fields",
          (load["num_running_reqs"], load["num_prefill_reqs"],
           load["num_generation_reqs"], load["num_queued_reqs"],
           load["num_blocked_reqs"], load["num_finishing_reqs"],
           load["num_live_reqs"]) == (5, 1, 4, 2, 1, 1, 9),
          repr(load))
    check("/v1/loads reports frontend outward counts separately",
          body.get("outward") == {"transport_blocked_reqs": 3, "http_drain_reqs": 2},
          repr(body.get("outward")))
    prom = client.get("/v1/loads", params={"format": "prometheus"})
    check("/v1/loads?format=prometheus exposes the outward gauges",
          "sglang_outward_transport_blocked_reqs 3" in prom.text
          and "sglang_outward_http_drain_reqs 2" in prom.text, prom.text)

    # 6) Tokenizer-owned transport gauges on the real /metrics route.
    tokenizer_collector = TokenizerMetricsCollector(
        server_args=None,
        labels={"model_name": "census-fixture", "engine_type": "unified"},
    )
    tokenizer_collector.set_outward_request_counts(transport_blocked=2, http_drain=1)
    text = client.get("/metrics").text
    check("tokenizer gauges carry the blocked/drain split",
          sample(text, _TRANSPORT_BLOCKED, "tokenizer") == 2.0
          and sample(text, _HTTP_DRAIN, "tokenizer") == 1.0)
    tokenizer_collector.set_outward_request_counts(transport_blocked=0, http_drain=0)
    text = client.get("/metrics").text
    check("tokenizer gauges drain to zero",
          sample(text, _TRANSPORT_BLOCKED, "tokenizer-zero") == 0.0
          and sample(text, _HTTP_DRAIN, "tokenizer-zero") == 0.0)

    writer.close()
    reader.close()

    summary = {
        "metric_names": [_RUNNING, _PREFILL, _GENERATION, _QUEUED, _BLOCKED,
                         _FINISHING, _LIVE, _TRANSPORT_BLOCKED, _HTTP_DRAIN],
        "labels": dict(LABELS),
        "held": {name: value for name, value in held.items()},
        "buckets": {name: value for name, value in values.items()},
        "sample_lines": _SAMPLES,
        "checks": _CHECKS,
        "failures": list(_FAILURES),
    }
    print("\nObserved samples:")
    for line in _SAMPLES:
        print(f"  {line}")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")
        print(f"\nJSON: {args.json}")

    print(f"\n{_CHECKS - len(_FAILURES)}/{_CHECKS} checks passed.")
    if _FAILURES:
        print("FAILED:\n  - " + "\n  - ".join(_FAILURES))
        return 1
    print("CENSUS_EXPORT_OK")
    return 0


def _cleanup() -> None:
    try:
        set_prometheus_multiproc_dir.__globals__["prometheus_multiproc_dir"].cleanup()
    except Exception:
        pass
    shutil.rmtree(_WORK, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        _cleanup()
