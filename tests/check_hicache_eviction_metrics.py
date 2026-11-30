#!/usr/bin/env python3
"""Focused CPU checks for HiCache file-LRU eviction telemetry (patch 67).

Run against a patched SGLang tree without a GPU or the image:

    python3 tests/check_hicache_eviction_metrics.py /sgl-workspace/sglang

The real ``HiCacheFile`` backend and ``LRUFileEvictor`` run against real
``.bin`` pages in a temporary directory. The storage metrics collector and
the production ``/metrics`` route helpers are loaded from the patched tree; a
child process drives the same backend and collector through the real FastAPI
route and Prometheus multiprocess registry, with no listening socket.

Covered here (VAL-EVICT-001 / VAL-EVICT-002):

  * write-triggered eviction: only the committed files the LRU actually
    unlinks increment the paired totals, by one file and their exact tracked
    logical payload bytes each;
  * startup trim: an already over-cap store reports its whole trim in the
    backend's first snapshot, with the same exact accounting;
  * exclusions: a failed unlink, a victim that was already missing, an
    explicit ``clear`` and temporary/pending cleanup never increment or reset
    the totals;
  * concurrency: taking a snapshot does not wait for the eviction I/O lock;
  * collector: the first poll contributes the backend's whole cumulative
    total, repeated polls add nothing, and a replacement backend under the
    same labels adds only its own new evictions onto the existing series;
  * export: the real ``/metrics`` route and registry expose both exact
    ``sglang:hicache_file_evicted_*_total`` counters with the storage
    collector's existing backend/rank labels, including ``(0, 0)`` on a clean
    store and the startup trim on the first scrape.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Dict, List

import prometheus_client
import torch

import check_hicache_disk as base
from check_hicache_disk import HiCacheFile, HiCacheStorageConfig, check

SRC = base.SRC
TMP_ROOT = os.environ.get("HICACHE_FIXTURE_TMP", tempfile.gettempdir())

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


# --------------------------------------------------------------------------
# Load the patched storage metrics collector and the real /metrics route.
# The full SGLang server modules cannot import on the host, so only the
# needed definitions are executed; the file backend itself is imported by
# check_hicache_disk for real.
# --------------------------------------------------------------------------
def _load_collector_module() -> types.ModuleType:
    module = base.load_defs(
        "sglang.srt.observability.metrics_collector",
        base.ROOT / "srt/observability/metrics_collector.py",
        ["_StatLoggerDIMixin", "StorageMetrics", "StorageMetricsCollector"],
        extra={
            "threading": threading,
            "dataclass": __import__("dataclasses").dataclass,
            "field": __import__("dataclasses").field,
            "List": List,
            "Dict": Dict,
        },
    )
    return module


metrics_mod = _load_collector_module()

# The real route builder from the pin (importable on the host; it imports
# prometheus_client lazily, so the child process can set multiprocess mode).
utils_common = base.importlib.import_module("sglang.srt.utils.common")
add_prometheus_middleware = utils_common.add_prometheus_middleware
set_prometheus_multiproc_dir = utils_common.set_prometheus_multiproc_dir


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def new_store(name: str = "store") -> str:
    directory = tempfile.mkdtemp(prefix=f"hicache-evict-{name}-", dir=TMP_ROOT)
    base._TEMP_DIRS.append(directory)
    return directory


def make_config(**overrides) -> HiCacheStorageConfig:
    extra = {
        "max_size": CAP_BYTES,
        "min_free_space": 0,
        "eviction_ratio": 1.0,
    }
    extra.update(overrides.pop("extra", {}))
    config = base._storage_config()
    config.enable_storage_metrics = True
    config.model_name = "evict"
    config.extra_config = extra
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def page(nbytes: int = PAGE_BYTES) -> torch.Tensor:
    return torch.arange(nbytes, dtype=torch.uint8)


def write(backend: HiCacheFile, key: str, nbytes: int = PAGE_BYTES) -> bool:
    return backend.set(key, page(nbytes))


def path_of(backend: HiCacheFile, key: str) -> str:
    return backend._get_component_path(key)


def snapshot(backend: HiCacheFile):
    stats = backend.get_stats()
    check(
        "the file backend publishes a StorageMetrics snapshot",
        isinstance(stats, metrics_mod.StorageMetrics),
        repr(type(stats)),
    )
    return stats.file_evictions


def sample(registry, name: str) -> float:
    # get_sample_value compares rendered label strings, so stringify the
    # numeric rank labels the collector was given.
    value = registry.get_sample_value(name, {k: str(v) for k, v in LABELS.items()})
    return -1.0 if value is None else float(value)


def isolated_collector():
    registry = prometheus_client.CollectorRegistry()
    Counter = prometheus_client.Counter
    Gauge = prometheus_client.Gauge
    Histogram = prometheus_client.Histogram

    class IsolatedCollector(metrics_mod.StorageMetricsCollector):
        _counter_cls = staticmethod(
            lambda *a, **k: Counter(*a, registry=registry, **k)
        )
        _gauge_cls = staticmethod(lambda *a, **k: Gauge(*a, registry=registry, **k))
        _histogram_cls = staticmethod(
            lambda *a, **k: Histogram(*a, registry=registry, **k)
        )

    return IsolatedCollector(labels=dict(LABELS)), registry


# --------------------------------------------------------------------------
# VAL-EVICT-001: exact successful-unlink accounting on the real backend
# --------------------------------------------------------------------------
def test_write_eviction_exact() -> None:
    store = new_store("write")
    backend = HiCacheFile(make_config(), file_path=store)
    first = snapshot(backend)
    check(
        "a clean capped store publishes (0 files, 0 bytes) with a source id",
        first.files == 0
        and first.logical_bytes == 0
        and isinstance(first.source, int),
        repr(first),
    )

    check("two 40-byte pages fit under a 100-byte cap", write(backend, "a") and write(backend, "b"))
    check(
        "no victim before the cap is crossed",
        backend.get_stats().file_evictions.files == 0,
    )

    check("the third page is admitted after one eviction", write(backend, "c"))
    snap = backend.get_stats().file_evictions
    check(
        "one successful write-triggered unlink increments both totals exactly",
        snap.files == 1 and snap.logical_bytes == PAGE_BYTES,
        repr(snap),
    )
    check(
        "the LRU victim is the oldest committed file and it is really gone",
        not os.path.exists(path_of(backend, "a")),
        path_of(backend, "a"),
    )
    check(
        "the newer committed files are still on disk",
        os.path.exists(path_of(backend, "b")) and os.path.exists(path_of(backend, "c")),
    )

    # Unequal sizes: 10 + 20 + 30 fit in 100, then a 60-byte page forces the
    # two oldest out (10 then 20), never the 30-byte one.
    store2 = new_store("unequal")
    backend2 = HiCacheFile(make_config(), file_path=store2)
    write(backend2, "small", 10)
    write(backend2, "medium", 20)
    write(backend2, "large", 30)
    check("the 60-byte page is admitted after two evictions", write(backend2, "tail", 60))
    snap2 = backend2.get_stats().file_evictions
    check(
        "unequal logical sizes count per victim, not per block or attempt",
        snap2.files == 2 and snap2.logical_bytes == 30,
        repr(snap2),
    )
    check(
        "the surviving files are exactly the two newest",
        os.path.exists(path_of(backend2, "large"))
        and os.path.exists(path_of(backend2, "tail"))
        and not os.path.exists(path_of(backend2, "small"))
        and not os.path.exists(path_of(backend2, "medium")),
    )


def test_startup_trim_exact() -> None:
    store = new_store("startup")
    seed = HiCacheFile(make_config(extra={"max_size": 10**9}), file_path=store)
    suffix = seed.config_suffix
    for name, size, mtime in (
        ("old10", 10, 1.0),
        ("old20", 20, 2.0),
        ("old30", 30, 3.0),
        ("keep40", 40, 4.0),
        ("keep50", 50, 5.0),
    ):
        path = os.path.join(store, f"{name}{suffix}.bin")
        with open(path, "wb") as handle:
            handle.write(b"\x01" * size)
        os.utime(path, (mtime, mtime))
    check(
        "the over-cap store holds 150 logical bytes",
        sum(os.path.getsize(os.path.join(store, n)) for n in os.listdir(store)) == 150,
    )

    backend = HiCacheFile(make_config(), file_path=store)
    snap = backend.get_stats().file_evictions
    check(
        "startup trim reports exactly the three oldest victims and 60 bytes",
        snap.files == 3 and snap.logical_bytes == 60,
        repr(snap),
    )
    check(
        "startup trim removed exactly those files, oldest first",
        not os.path.exists(os.path.join(store, f"old10{suffix}.bin"))
        and not os.path.exists(os.path.join(store, f"old20{suffix}.bin"))
        and not os.path.exists(os.path.join(store, f"old30{suffix}.bin"))
        and os.path.exists(os.path.join(store, f"keep40{suffix}.bin"))
        and os.path.exists(os.path.join(store, f"keep50{suffix}.bin")),
    )
    check(
        "the surviving bytes fit the cap without another trim",
        backend.get_stats().file_evictions.files == 3,
    )


def test_failed_unlink_excluded() -> None:
    store = new_store("unlink-fail")
    backend = HiCacheFile(make_config(), file_path=store)
    write(backend, "a")
    write(backend, "b")
    target = path_of(backend, "a")
    real_remove = os.remove

    def failing_remove(path, *args, **kwargs):
        if os.fspath(path) == target:
            raise OSError(5, "injected unlink failure")
        return real_remove(path, *args, **kwargs)

    os.remove = failing_remove
    try:
        admitted = write(backend, "c")
    finally:
        os.remove = real_remove

    snap = backend.get_stats().file_evictions
    check(
        "a failed unlink is not an eviction: no count and the page is refused",
        admitted is False and snap.files == 0 and snap.logical_bytes == 0,
        repr(snap),
    )
    check("the un-freed victim is still on disk", os.path.exists(target))
    check("the refused page was not written", not os.path.exists(path_of(backend, "c")))

    check("the retry admits the page after the real unlink", write(backend, "c"))
    snap = backend.get_stats().file_evictions
    check(
        "only the retried successful unlink counts",
        snap.files == 1 and snap.logical_bytes == PAGE_BYTES,
        repr(snap),
    )


def test_missing_victim_excluded() -> None:
    store = new_store("missing")
    backend = HiCacheFile(make_config(), file_path=store)
    write(backend, "a")
    write(backend, "b")
    target = path_of(backend, "a")
    os.remove(target)  # external deletion, behind the evictor's index

    check("the new page is admitted after the stale entry is dropped", write(backend, "c"))
    snap = backend.get_stats().file_evictions
    check(
        "an already-missing victim is not an eviction and adds no bytes",
        snap.files == 0 and snap.logical_bytes == 0,
        repr(snap),
    )
    check(
        "the index dropped only the stale entry; the newer pages remain",
        os.path.exists(path_of(backend, "b")) and os.path.exists(path_of(backend, "c")),
    )


def test_clear_and_temporary_excluded() -> None:
    store = new_store("clear")
    backend = HiCacheFile(make_config(), file_path=store)
    write(backend, "a")
    write(backend, "b")
    write(backend, "c")
    before = backend.get_stats().file_evictions
    check("the setup evicted exactly one page", before.files == 1, repr(before))

    check("explicit clear succeeds", backend.clear() is True)
    after = backend.get_stats().file_evictions
    check(
        "explicit clear neither counts nor resets the cumulative totals",
        after.files == before.files and after.logical_bytes == before.logical_bytes,
        repr(after),
    )

    pending_store = new_store("pending")
    pending = HiCacheFile(make_config(extra={"max_size": 10**9}), file_path=pending_store)
    reserved = pending._evictor.reserve("pending_key", PAGE_BYTES, key="pending_key")
    pending._evictor.abort("pending_key")
    snap = pending.get_stats().file_evictions
    check(
        "a reserved write that is aborted is not an eviction",
        reserved is True and snap.files == 0 and snap.logical_bytes == 0,
        repr(snap),
    )

    tmp_store = new_store("tmp")
    tmp_backend = HiCacheFile(make_config(extra={"max_size": 10**9}), file_path=tmp_store)
    real_replace = os.replace

    def failing_replace(src, dst):
        raise OSError(5, "injected replace failure")

    os.replace = failing_replace
    try:
        admitted = write(tmp_backend, "broken")
    finally:
        os.replace = real_replace
    snap = tmp_backend.get_stats().file_evictions
    leftovers = [n for n in os.listdir(tmp_store) if n.endswith(".tmp")]
    check(
        "a failed write cleans its temporary file without counting an eviction",
        admitted is False
        and snap.files == 0
        and snap.logical_bytes == 0
        and not leftovers,
        f"{snap!r} leftovers={leftovers}",
    )
    check(
        "the failed page never appears in the store",
        not os.path.exists(path_of(tmp_backend, "broken")),
    )


def test_snapshot_does_not_wait_for_io_lock() -> None:
    store = new_store("lock")
    backend = HiCacheFile(make_config(), file_path=store)
    write(backend, "a")
    results = []

    def take_snapshot():
        results.append(backend.get_stats())

    backend._evictor._lock.acquire()
    try:
        worker = threading.Thread(target=take_snapshot)
        worker.start()
        worker.join(timeout=1.0)
        finished = not worker.is_alive()
    finally:
        backend._evictor._lock.release()
        if worker.is_alive():
            worker.join(timeout=1.0)
    check(
        "a metrics snapshot does not wait for the long eviction I/O lock",
        finished and len(results) == 1 and results[0].file_evictions.files == 0,
        f"finished={finished}",
    )


# --------------------------------------------------------------------------
# Collector deltas (VAL-EVICT-002, in-process part)
# --------------------------------------------------------------------------
def test_collector_first_poll_and_repeats() -> None:
    store = new_store("collector")
    backend = HiCacheFile(make_config(), file_path=store)
    collector, registry = isolated_collector()
    files_name = "sglang:hicache_file_evicted_files_total"
    bytes_name = "sglang:hicache_file_evicted_bytes_total"

    collector.log_storage_metrics(backend.get_stats())
    check(
        "the clean store's first poll exposes (0, 0)",
        sample(registry, files_name) == 0.0 and sample(registry, bytes_name) == 0.0,
        f"{sample(registry, files_name)}/{sample(registry, bytes_name)}",
    )

    write(backend, "a")
    write(backend, "b")
    write(backend, "c")
    collector.log_storage_metrics(backend.get_stats())
    check(
        "the first poll after an eviction adds its exact totals",
        sample(registry, files_name) == 1.0
        and sample(registry, bytes_name) == float(PAGE_BYTES),
        f"{sample(registry, files_name)}/{sample(registry, bytes_name)}",
    )

    for _ in range(3):
        collector.log_storage_metrics(backend.get_stats())
    check(
        "repeated polls without new evictions add nothing",
        sample(registry, files_name) == 1.0
        and sample(registry, bytes_name) == float(PAGE_BYTES),
        f"{sample(registry, files_name)}/{sample(registry, bytes_name)}",
    )


def test_collector_backend_replacement() -> None:
    trim_store = new_store("replacement")
    seed = HiCacheFile(make_config(extra={"max_size": 10**9}), file_path=trim_store)
    suffix = seed.config_suffix
    for index, size in enumerate((10, 20, 30, 40, 50)):
        path = os.path.join(trim_store, f"trim{index}{suffix}.bin")
        with open(path, "wb") as handle:
            handle.write(b"\x02" * size)
        os.utime(path, (float(index + 1), float(index + 1)))

    first = HiCacheFile(make_config(), file_path=new_store("first"))
    collector, registry = isolated_collector()
    files_name = "sglang:hicache_file_evicted_files_total"
    bytes_name = "sglang:hicache_file_evicted_bytes_total"
    collector.log_storage_metrics(first.get_stats())
    check(
        "the first source starts at zero",
        sample(registry, files_name) == 0.0 and sample(registry, bytes_name) == 0.0,
    )

    write(first, "p")
    write(first, "q")
    write(first, "r")
    collector.log_storage_metrics(first.get_stats())
    check(
        "the first source contributes its one eviction",
        sample(registry, files_name) == 1.0
        and sample(registry, bytes_name) == float(PAGE_BYTES),
        f"{sample(registry, files_name)}/{sample(registry, bytes_name)}",
    )

    second = HiCacheFile(make_config(), file_path=trim_store)
    second_snapshot = second.get_stats().file_evictions
    check(
        "the replacement backend is a new source with its own startup trim",
        second_snapshot.source != first.get_stats().file_evictions.source
        and second_snapshot.files == 3
        and second_snapshot.logical_bytes == 60,
        repr(second_snapshot),
    )
    collector.log_storage_metrics(second.get_stats())
    check(
        "replacement adds only the new source's trims to the existing series",
        sample(registry, files_name) == 4.0
        and sample(registry, bytes_name) == float(PAGE_BYTES + 60),
        f"{sample(registry, files_name)}/{sample(registry, bytes_name)}",
    )

    for _ in range(2):
        collector.log_storage_metrics(second.get_stats())
    check(
        "repeated polls of the replacement keep the accumulated totals",
        sample(registry, files_name) == 4.0
        and sample(registry, bytes_name) == float(PAGE_BYTES + 60),
        f"{sample(registry, files_name)}/{sample(registry, bytes_name)}",
    )


# --------------------------------------------------------------------------
# VAL-EVICT-002, real route/registry part (child keeps multiprocess mode)
# --------------------------------------------------------------------------
def _parse_counter(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith(f"{name}{{"):
            return float(line.rsplit(" ", 1)[1])
    return -1.0


def _expected_labels() -> str:
    parts = ",".join(f'{key}="{LABELS[key]}"' for key in sorted(LABELS))
    return "{" + parts + "}"


def route_child(statedir: str) -> int:
    from fastapi import FastAPI
    from starlette.testclient import TestClient

    set_prometheus_multiproc_dir()
    app = FastAPI()
    add_prometheus_middleware(app)
    client = TestClient(app)
    files_name = "sglang:hicache_file_evicted_files_total"
    bytes_name = "sglang:hicache_file_evicted_bytes_total"
    expected = _expected_labels()

    def scrape(tag: str):
        response = client.get("/metrics")
        check(f"{tag}: /metrics answers 200", response.status_code == 200, str(response.status_code))
        text = response.text
        files = _parse_counter(text, files_name)
        total = _parse_counter(text, bytes_name)
        check(
            f"{tag}: both counters carry exactly the storage labels",
            f"{files_name}{expected}" in text and f"{bytes_name}{expected}" in text,
            expected,
        )
        return files, total, text

    store = new_store("route")
    backend = HiCacheFile(make_config(), file_path=store)
    collector = metrics_mod.StorageMetricsCollector(labels=dict(LABELS))
    collector.log_storage_metrics(backend.get_stats())

    files, total, text = scrape("baseline")
    check("baseline: a clean store exposes (0, 0)", files == 0.0 and total == 0.0, f"{files}/{total}")

    write(backend, "a")
    write(backend, "b")
    write(backend, "c")
    collector.log_storage_metrics(backend.get_stats())
    files, total, text = scrape("first eviction")
    check(
        "first eviction: the route shows one file and 40 logical bytes",
        files == 1.0 and total == float(PAGE_BYTES),
        f"{files}/{total}",
    )

    for _ in range(2):
        collector.log_storage_metrics(backend.get_stats())
        files, total, text = scrape("repeat")
    check(
        "repeated scrapes without new evictions stay unchanged",
        files == 1.0 and total == float(PAGE_BYTES),
        f"{files}/{total}",
    )

    trim_store = new_store("route-trim")
    seed = HiCacheFile(make_config(extra={"max_size": 10**9}), file_path=trim_store)
    suffix = seed.config_suffix
    for index, size in enumerate((10, 20, 30, 40, 50)):
        path = os.path.join(trim_store, f"trim{index}{suffix}.bin")
        with open(path, "wb") as handle:
            handle.write(b"\x03" * size)
        os.utime(path, (float(index + 1), float(index + 1)))
    replacement = HiCacheFile(make_config(), file_path=trim_store)
    collector.log_storage_metrics(replacement.get_stats())
    files, total, text = scrape("startup trim")
    check(
        "startup trim after source replacement adds exactly its three victims",
        files == 4.0 and total == float(PAGE_BYTES + 60),
        f"{files}/{total}",
    )
    sample_line = next(
        line for line in text.splitlines() if line.startswith(bytes_name + "{")
    )
    print(f"route sample: {sample_line}")
    print("ROUTE_CHILD_OK")
    return 0


def test_metrics_route() -> None:
    statedir = new_store("prom-dir")
    env = dict(os.environ)
    env["PROMETHEUS_MULTIPROC_DIR"] = statedir
    env.pop("SGLANG_BACKPORT_PROFILE", None)
    result = subprocess.run(
        [sys.executable, __file__, str(SRC), "--route-child", statedir],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.returncode != 0 and result.stderr:
        print(result.stderr, end="")
    check(
        "the real /metrics route and multiprocess registry expose the counters",
        result.returncode == 0 and "ROUTE_CHILD_OK" in result.stdout,
        (result.stderr or result.stdout)[-500:],
    )


def main() -> int:
    if "--route-child" in sys.argv:
        try:
            return route_child(sys.argv[sys.argv.index("--route-child") + 1])
        finally:
            import shutil

            for directory in base._TEMP_DIRS:
                shutil.rmtree(directory, ignore_errors=True)
    try:
        test_write_eviction_exact()
        test_startup_trim_exact()
        test_failed_unlink_excluded()
        test_missing_victim_excluded()
        test_clear_and_temporary_excluded()
        test_snapshot_does_not_wait_for_io_lock()
        test_collector_first_poll_and_repeats()
        test_collector_backend_replacement()
        test_metrics_route()
    finally:
        import shutil

        for directory in base._TEMP_DIRS:
            shutil.rmtree(directory, ignore_errors=True)
    print(f"\n{base._CHECKS - len(base._FAILURES)}/{base._CHECKS} checks passed.")
    if base._FAILURES:
        print("FAILED:\n  - " + "\n  - ".join(base._FAILURES))
        return 1
    print("HiCache file eviction telemetry checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
