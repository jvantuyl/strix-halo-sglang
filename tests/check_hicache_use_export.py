#!/usr/bin/env python3
"""Private CPU-only Prometheus fixture for the actual-HiCache-use series.

Run inside the candidate image by ID (no model, no GPU, no listening port):

    docker run --rm --network none --entrypoint python3 \
        -v "$PWD/tests:/fixture:ro" <image-id> \
        /fixture/check_hicache_use_export.py --json /tmp/use.json

The fixture instantiates the real ``RadixCacheMetricsCollector``, drives its
patch-72 increment methods exactly as the scheduler commit hook does, and
scrapes the production ``/metrics`` route (the same
``add_prometheus_middleware`` mount) with private Prometheus multiprocess
state. It exposes no socket and starts no service.

Required observations (VAL-CACHEUSE-102):

  * one exclusive outcome per logical request, with the four outcome values
    ``disk``/``host``/``gpu``/``miss``;
  * FULL tokens, Mamba checkpoints and QSA pages are separate labelled
    counters, in their own logical units;
  * QSA carries an explicit ``co_restore`` label (``true`` for host/disk
    restores, ``false`` for device-resident pages);
  * every series carries the radix collector's scheduler labels plus only
    the extra logical dimension;
  * a repeat scrape without new increments changes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

_TMP_ROOT = os.environ.get("HICACHE_FIXTURE_TMP", "/var/tmp")
if not os.path.isdir(_TMP_ROOT):
    _TMP_ROOT = tempfile.gettempdir()
_WORK = tempfile.mkdtemp(prefix="hicache-use-export-", dir=_TMP_ROOT)
# Must be set before prometheus_client is imported for multiprocess counters.
_PROM_DIR = os.path.join(_WORK, "prom")
os.makedirs(_PROM_DIR, exist_ok=True)
os.environ["PROMETHEUS_MULTIPROC_DIR"] = _PROM_DIR

from fastapi import FastAPI  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

# ``metrics_collector`` imports the disaggregation enum, whose package chain
# reaches quantization kernels that probe the GPU at import time. This fixture
# is CPU-only, so install the pin's unchanged three-value enum before that
# import; nothing else from the disaggregation path is touched.
import enum  # noqa: E402
import types  # noqa: E402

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

from sglang.srt.observability.metrics_collector import (  # noqa: E402
    RadixCacheMetricsCollector,
)
from sglang.srt.utils.common import (  # noqa: E402
    add_prometheus_middleware,
    set_prometheus_multiproc_dir,
)

OUTCOME = "sglang:hicache_request_outcome_total"
FULL = "sglang:hicache_used_full_tokens_total"
MAMBA = "sglang:hicache_used_mamba_checkpoints_total"
QSA = "sglang:hicache_used_qsa_pages_total"
LABELS = {
    "cache_type": "UnifiedRadixCache",
    "tp_rank": 0,
    "pp_rank": 0,
    "dp_rank": 0,
}

_FAILURES: list[str] = []
_SAMPLES: list[str] = []
_CHECKS = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global _CHECKS
    _CHECKS += 1
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f" ({detail})" if detail and not ok else ""))
    if not ok:
        _FAILURES.append(label)


def expected_line(name: str, **extra) -> str:
    labels = {key: str(value) for key, value in LABELS.items()}
    labels.update({key: str(value) for key, value in extra.items()})
    return name + "{" + ",".join(
        f'{key}="{labels[key]}"' for key in sorted(labels)
    ) + "}"


def scrape(client: TestClient) -> dict[str, float]:
    response = client.get("/metrics")
    check("/metrics answers 200", response.status_code == 200, str(response.status_code))
    values = {}
    for line in response.text.splitlines():
        name = line.split("{", 1)[0]
        if name not in (OUTCOME, FULL, MAMBA, QSA):
            continue
        prefix, _, raw = line.rpartition(" ")
        try:
            values[prefix] = float(raw)
        except ValueError:
            continue
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None, help="write the observations here")
    args = parser.parse_args()

    print(f"fixture work dir: {_WORK}")
    print(f"sglang package: {__import__('sglang').__file__}")
    try:
        rev = subprocess.run(
            ["git", "-C", "/sgl-workspace/sglang", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        pin = rev.stdout.strip() if rev.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        pin = "unknown"
    print(f"SGLang pin: {pin}")

    set_prometheus_multiproc_dir()
    app = FastAPI()
    add_prometheus_middleware(app)
    client = TestClient(app)

    collector = RadixCacheMetricsCollector(labels=dict(LABELS))

    # A disk request consumes a 64-token FULL span (one QSA page), one Mamba
    # checkpoint and its co-restored QSA page. A GPU FULL boundary adds GPU
    # tokens without a Mamba or QSA component; the host case is driven too so
    # all three sources and both co_restore values are exercised. A request
    # that consumes nothing is a miss.
    collector.increment_hicache_request_outcome("disk")
    collector.increment_hicache_used_full_tokens(64, "disk")
    collector.increment_hicache_used_mamba_checkpoints(1, "disk")
    collector.increment_hicache_used_qsa_pages(1, "disk", True)

    collector.increment_hicache_request_outcome("gpu")
    collector.increment_hicache_used_full_tokens(128, "gpu")
    collector.increment_hicache_used_mamba_checkpoints(1, "gpu")
    collector.increment_hicache_used_qsa_pages(2, "gpu", False)

    collector.increment_hicache_request_outcome("host")
    collector.increment_hicache_used_full_tokens(32, "host")
    collector.increment_hicache_used_qsa_pages(1, "host", True)

    collector.increment_hicache_request_outcome("miss")

    expected = {
        expected_line(OUTCOME, outcome="disk"): 1.0,
        expected_line(OUTCOME, outcome="gpu"): 1.0,
        expected_line(OUTCOME, outcome="host"): 1.0,
        expected_line(OUTCOME, outcome="miss"): 1.0,
        expected_line(FULL, source="disk"): 64.0,
        expected_line(FULL, source="gpu"): 128.0,
        expected_line(FULL, source="host"): 32.0,
        expected_line(MAMBA, source="disk"): 1.0,
        expected_line(MAMBA, source="gpu"): 1.0,
        expected_line(QSA, source="disk", co_restore="true"): 1.0,
        expected_line(QSA, source="host", co_restore="true"): 1.0,
        expected_line(QSA, source="gpu", co_restore="false"): 2.0,
    }

    observed = scrape(client)
    for line, value in expected.items():
        check(f"series exists: {line}", line in observed)
        if line in observed:
            _SAMPLES.append(f"{line} {observed[line]}")
            check(
                f"exact value: {line}",
                observed[line] == value,
                f"{observed[line]} != {value}",
            )
    check(
        "the exported series are exactly the incremented ones",
        set(observed) == set(expected),
        repr(sorted(set(observed) ^ set(expected))),
    )
    check(
        "the four exclusive outcomes are one per logical request",
        sum(
            value
            for line, value in observed.items()
            if line.startswith(OUTCOME + "{")
        )
        == 4.0,
    )
    check(
        "FULL tokens are not bytes and are kept per source",
        observed[expected_line(FULL, source="disk")] == 64.0
        and observed[expected_line(FULL, source="gpu")] == 128.0
        and observed[expected_line(FULL, source="host")] == 32.0,
    )
    check(
        "QSA pages stay a page unit with an explicit co_restore label",
        observed[expected_line(QSA, source="disk", co_restore="true")] == 1.0
        and observed[expected_line(QSA, source="gpu", co_restore="false")] == 2.0,
    )

    repeated = scrape(client)
    check(
        "a repeat scrape without new increments changes nothing",
        repeated == observed,
        f"{len(observed)} vs {len(repeated)} series",
    )

    summary = {
        "pin": pin,
        "labels": {key: str(value) for key, value in LABELS.items()},
        "metric_names": [OUTCOME, FULL, MAMBA, QSA],
        "values": {line: observed.get(line) for line in expected},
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
    print("USE_EXPORT_OK")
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
