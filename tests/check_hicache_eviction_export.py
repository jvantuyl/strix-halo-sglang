#!/usr/bin/env python3
"""Private CPU-only Prometheus export fixture for the staged HiCache image.

Run inside the candidate image by ID (no model, no GPU, no listening port):

    docker run --rm --network none --entrypoint python3 \
        -v "$PWD/tests:/fixture:ro" <image-id> \
        /fixture/check_hicache_eviction_export.py --json /tmp/evictions.json

or, with the candidate image built from this tree and the repository test
directory mounted read-only, the staging worker records the returned JSON.

The fixture drives the installed ``HiCacheFile`` backend through real capped
page writes and a real startup trim, feeds the actual
``StorageMetricsCollector``, and scrapes the production ``/metrics`` route
(the same ``add_prometheus_middleware`` mount) with private Prometheus
multiprocess state. It exposes no socket and starts no service.

Required observations (VAL-EVICT-002):

  * a clean store's first poll/scrape is ``(0, 0)``;
  * an over-cap startup store reports its exact trim on the first poll;
  * a later eviction advances both counters by its exact amounts;
  * repeated polls and scrapes without new evictions stay unchanged;
  * replacing the backend under the same labels keeps the exported totals
    and adds the new source's evictions exactly once;
  * both ``sglang:hicache_file_evicted_{files,bytes}_total`` counters carry
    exactly the storage collector's existing label set.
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
_WORK = tempfile.mkdtemp(prefix="hicache-evict-export-", dir=_TMP_ROOT)
# Must be set before prometheus_client is imported for multiprocess counters.
_PROM_DIR = os.path.join(_WORK, "prom")
os.makedirs(_PROM_DIR, exist_ok=True)
os.environ["PROMETHEUS_MULTIPROC_DIR"] = _PROM_DIR

import torch  # noqa: E402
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

from sglang.srt.mem_cache.hicache_storage import (  # noqa: E402
    HiCacheFile,
    HiCacheStorageConfig,
)
from sglang.srt.observability.metrics_collector import (  # noqa: E402
    StorageMetricsCollector,
)
from sglang.srt.utils.common import (  # noqa: E402
    add_prometheus_middleware,
    set_prometheus_multiproc_dir,
)

FILES = "sglang:hicache_file_evicted_files_total"
BYTES = "sglang:hicache_file_evicted_bytes_total"
PAGE_BYTES = 40
CAP_BYTES = 100
LABELS = {
    "storage_backend": "file",
    "tp_rank": 0,
    "dp_rank": 0,
    "pp_rank": 0,
    "pp_size": 1,
    "attn_cp_rank": 0,
    "attn_cp_size": 1,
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


def store(name: str) -> str:
    path = os.path.join(_WORK, name)
    os.makedirs(path, exist_ok=True)
    return path


def config() -> HiCacheStorageConfig:
    return HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=True,
        is_page_first_layout=True,
        model_name="evict-export",
        tp_lcm_size=1,
        should_split_heads=False,
        dp_rank=0,
        extra_config={
            "max_size": CAP_BYTES,
            "min_free_space": 0,
            "eviction_ratio": 1.0,
        },
    )


def write(backend: HiCacheFile, key: str) -> bool:
    return backend.set(key, torch.arange(PAGE_BYTES, dtype=torch.uint8))


def expected_labels() -> str:
    return "{" + ",".join(
        f'{key}="{LABELS[key]}"' for key in sorted(LABELS)
    ) + "}"


def scrape(client: TestClient, tag: str) -> tuple[float, float, str]:
    response = client.get("/metrics")
    check(f"{tag}: /metrics answers 200", response.status_code == 200, str(response.status_code))
    text = response.text
    values = {}
    for name in (FILES, BYTES):
        line = next(
            (ln for ln in text.splitlines() if ln.startswith(name + "{")), None
        )
        check(f"{tag}: {name} is present", line is not None)
        if line is not None:
            _SAMPLES.append(line)
            values[name] = float(line.rsplit(" ", 1)[1])
        else:
            values[name] = -1.0
    labels = expected_labels()
    check(
        f"{tag}: both counters carry exactly the storage collector labels",
        f"{FILES}{labels}" in text and f"{BYTES}{labels}" in text,
        labels,
    )
    return values[FILES], values[BYTES], text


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

    # 1) Clean store: the first poll and scrape are (0, 0).
    backend = HiCacheFile(config(), file_path=store("clean"))
    collector = StorageMetricsCollector(labels=dict(LABELS))
    collector.log_storage_metrics(backend.get_stats())
    clean_files, clean_bytes, _ = scrape(client, "clean store")
    check(
        "clean store: first poll/scrape is (0, 0)",
        clean_files == 0.0 and clean_bytes == 0.0,
        f"{clean_files}/{clean_bytes}",
    )

    # 2) Write-triggered eviction: three 40-byte pages under a 100-byte cap.
    for key in ("a", "b", "c"):
        check(f"page {key} is written", write(backend, key))
    snap = backend.get_stats().file_evictions
    check(
        "the backend snapshot is one successful unlink of 40 logical bytes",
        snap.files == 1 and snap.logical_bytes == PAGE_BYTES,
        repr(snap),
    )
    collector.log_storage_metrics(backend.get_stats())
    evicted_files, evicted_bytes, _ = scrape(client, "first eviction")
    check(
        "first eviction: both counters advance by exactly one file and 40 B",
        evicted_files == 1.0 and evicted_bytes == float(PAGE_BYTES),
        f"{evicted_files}/{evicted_bytes}",
    )

    # 3) Repeated polls and scrapes without new evictions add nothing.
    for _ in range(2):
        collector.log_storage_metrics(backend.get_stats())
        repeated_files, repeated_bytes, _ = scrape(client, "repeat")
    check(
        "repeated polls/scrapes without new evictions stay unchanged",
        repeated_files == 1.0 and repeated_bytes == float(PAGE_BYTES),
        f"{repeated_files}/{repeated_bytes}",
    )

    # 4) Startup trim of a pre-existing over-cap store, under the same labels.
    trim_store = store("trim")
    suffix = backend.config_suffix
    for index, size in enumerate((10, 20, 30, 40, 50)):
        path = os.path.join(trim_store, f"old{index}{suffix}.bin")
        with open(path, "wb") as handle:
            handle.write(b"\x04" * size)
        os.utime(path, (float(index + 1), float(index + 1)))
    replacement = HiCacheFile(config(), file_path=trim_store)
    trim = replacement.get_stats().file_evictions
    check(
        "the replacement source trimmed exactly the three oldest pages",
        trim.source != snap.source and trim.files == 3 and trim.logical_bytes == 60,
        repr(trim),
    )
    collector.log_storage_metrics(replacement.get_stats())
    trim_files, trim_bytes, text = scrape(client, "startup trim")
    check(
        "startup trim adds its exact totals to the existing series",
        trim_files == 4.0 and trim_bytes == float(PAGE_BYTES + 60),
        f"{trim_files}/{trim_bytes}",
    )
    collector.log_storage_metrics(replacement.get_stats())
    final_files, final_bytes, _ = scrape(client, "final repeat")
    check(
        "a final poll/scrape keeps the accumulated totals",
        final_files == trim_files and final_bytes == trim_bytes,
        f"{final_files}/{final_bytes}",
    )

    summary = {
        "pin": pin,
        "labels": {key: str(value) for key, value in LABELS.items()},
        "metric_names": [FILES, BYTES],
        "values": {
            "clean_store": [clean_files, clean_bytes],
            "first_eviction": [evicted_files, evicted_bytes],
            "repeated": [repeated_files, repeated_bytes],
            "startup_trim": [trim_files, trim_bytes],
            "final": [final_files, final_bytes],
        },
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
    print("IMAGE_FIXTURE_OK")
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
