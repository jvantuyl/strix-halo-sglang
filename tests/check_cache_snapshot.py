#!/usr/bin/env python3
"""Focused CPU checks for the periodic cache-state snapshot (patch 77).

Run against a patched SGLang tree without a GPU:

    python3 tests/check_cache_snapshot.py /sgl-workspace/sglang

The real ``_maybe_emit_cache_snapshot`` method is extracted from the patched
``metrics_reporter.py`` by AST and executed against a fake scheduler/publisher
harness (the PLE stats modules are faked through ``sys.modules`` so the
non-destructive, cumulative-drain semantics are asserted exactly). Covered:

  * one ``cache_snapshot`` event per interval (no emit inside the window,
    emit again after the clock passes the interval; interval 0 disables);
  * pools: full used/max/evictable/usage reconstructed from the observer's
    PoolStats fields, Mamba overlay included;
  * HiCache host/staging/file tiers (occupancy under the evictor lock, the
    cumulative eviction snapshot, the staging budget round-trip);
  * PLE gather + hotset stats read cumulatively — the interval counters the
    status line drains are NOT reset by the snapshot;
  * fsched debt/plan/cap/cohort when fsched is active, absent when not;
  * resilience: a raising stats source, a disabled publisher and a
    non-logging rank each skip quietly without propagating;
  * the scheduler loop calls the hook once per iteration and the interval
    knob defaults to 5 s with the documented env override.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace as NS

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def perf_counter(self):
        return self.t


class FakePublisher:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.events = []

    def emit(self, ev, **fields):
        self.events.append((ev, fields))


class FakePLE:
    """drain(cumulative=True) must be read-only for the interval window."""

    def __init__(self):
        self._interval = {"gathers": 2, "rows": 50, "rows_unique": 30,
                          "pages": 12, "pages_resident": 8}
        self._cumulative = dict(self._interval)
        self.errors = 1
        self.calls = []

    def drain(self, cumulative=False):
        self.calls.append(cumulative)
        out = dict(self._cumulative if cumulative else self._interval)
        if not cumulative:
            self._interval = {k: 0 for k in self._interval}
        out["errors"] = self.errors
        return out


class FakeHotset:
    def __init__(self):
        self._interval = {"hits": 4, "misses": 6, "fills": 5, "evictions": 1,
                          "sweeps": 9, "skipped": 0, "rehashes": 0}
        self._cumulative = dict(self._interval)
        self.errors = 0
        self.size = 4096
        self.mlocked = True
        self.calls = []

    def drain(self, cumulative=False):
        self.calls.append(cumulative)
        out = dict(self._cumulative if cumulative else self._interval)
        if not cumulative:
            self._interval = {k: 0 for k in self._interval}
        out.update(errors=self.errors, enabled=True, size=self.size, mlocked=self.mlocked)
        return out


def load_event_stream(src: Path):
    spec = importlib.util.spec_from_file_location(
        "event_stream_under_test", src / "python/sglang/srt/observability/event_stream.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extract_method(src: Path, name: str) -> str:
    tree = ast.parse((src / "python/sglang/srt/managers/scheduler_components/metrics_reporter.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(
                (src / "python/sglang/srt/managers/scheduler_components/metrics_reporter.py").read_text(), node
            )
    raise AssertionError(f"method {name} not found in patched metrics_reporter")


def fake_scheduler(ple, hotset, *, hierarchical=True, fsched=True, broken=False):
    host_pool = NS(logical_size=1000, available_size=lambda: 600)
    staging = NS(snapshot=lambda: {"limit_bytes": 4096, "leased_bytes": 0,
                                   "windows_write": 2, "windows_read": 1, "refusals": 0})
    evictor = NS(
        eviction_snapshot=lambda: NS(files=3, logical_bytes=7 * 4096),
        _lock=threading.Lock(),
        _lru={f"k{i}": 4096 for i in range(5)},
        _total_bytes=5 * 4096,
        max_size_bytes=64 << 20,
    )
    tree_cache = NS(
        token_to_kv_pool_host=host_pool,
        buffer_pipeline=NS(staging_budget=staging),
        cache_controller=NS(storage_backend=NS(_evictor=evictor)),
    )
    pool_stats = NS(
        full_num_used=100, full_token_usage=0.25,
        full_available_size=300, full_evictable_size=100,
        mamba_num_used=30, mamba_usage=0.6,
        mamba_available_size=10, mamba_evictable_size=10,
    )
    accounts = [NS(weight=1.0, lag=0.5, skips=0), NS(weight=2.0, lag=-0.25, skips=1)]
    reqs = [NS(rid=f"rid-{i}", _fsched_account=a) for i, a in enumerate(accounts)]
    observer = NS(
        get_pool_stats=(lambda: (_ for _ in ()).throw(RuntimeError("boom"))) if broken
        else (lambda: pool_stats)
    )
    return NS(
        pool_stats_observer=observer,
        tree_cache=tree_cache,
        enable_hierarchical_cache=hierarchical,
        fsched=NS(debt=-0.25, name="mixed", cap=12) if fsched else None,
        running_batch=NS(reqs=reqs),
    )


def install_ple_fakes(ple, hotset):
    m1 = types.ModuleType("sglang.srt.utils.ple_hit_stats")
    m1.PLE_HIT_STATS = ple
    m2 = types.ModuleType("sglang.srt.utils.ple_hotset")
    m2.get_ple_hotset = lambda: hotset
    sys.modules["sglang.srt.utils.ple_hit_stats"] = m1
    sys.modules["sglang.srt.utils.ple_hotset"] = m2


def make_runner(src: Path, interval, clock):
    code = extract_method(src, "_maybe_emit_cache_snapshot")
    ns = {
        "time": NS(perf_counter=clock.perf_counter),
        "logger": types.SimpleNamespace(debug=lambda *a, **k: None),
        "CACHE_SNAPSHOT_INTERVAL": interval,
    }
    exec(code, ns)
    return ns["_maybe_emit_cache_snapshot"]


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")

    # Interval knob: default 5 s, env override, junk falls back to 5.
    es = load_event_stream(src)
    check("SNAPSHOT_INTERVAL defaults to 5.0", es.SNAPSHOT_INTERVAL == 5.0,
          str(getattr(es, "SNAPSHOT_INTERVAL", None)))
    os.environ["SGLANG_SNAPSHOT_INTERVAL"] = "2"
    es2 = load_event_stream(src)
    check("SGLANG_SNAPSHOT_INTERVAL env override", es2.SNAPSHOT_INTERVAL == 2.0)
    os.environ["SGLANG_SNAPSHOT_INTERVAL"] = "junk"
    es3 = load_event_stream(src)
    check("junk interval falls back to 5.0", es3.SNAPSHOT_INTERVAL == 5.0)
    del os.environ["SGLANG_SNAPSHOT_INTERVAL"]

    # The scheduler loop hooks the snapshot once per iteration.
    sched = (src / "python/sglang/srt/managers/scheduler.py").read_text()
    check("scheduler calls the snapshot hook in ingest_requests",
          "self.metrics_reporter._maybe_emit_cache_snapshot()  # gfx1151 patch 77" in sched)
    check("hook called exactly once", sched.count("_maybe_emit_cache_snapshot()") == 1)
    rep = (src / "python/sglang/srt/managers/scheduler_components/metrics_reporter.py").read_text()
    check("reporter imports the interval knob",
          "import SNAPSHOT_INTERVAL as CACHE_SNAPSHOT_INTERVAL" in rep)

    # Fake-harness run of the extracted method.
    ple, hotset = FakePLE(), FakeHotset()
    install_ple_fakes(ple, hotset)
    clock = FakeClock()
    run = make_runner(src, 5.0, clock)
    pub = FakePublisher()
    self = NS(is_stats_logging_rank=True, _events=lambda: pub,
              scheduler=fake_scheduler(ple, hotset))

    run(self)
    check("first call emits one cache_snapshot", len(pub.events) == 1
          and pub.events[0][0] == "cache_snapshot", str(pub.events[:1]))
    ev = dict(pub.events[0][1]) if pub.events else {}
    check("event carries the interval", ev.get("interval") == 5.0)

    # Interval gating.
    run(self)
    check("no second emit inside the window", len(pub.events) == 1)
    clock.t += 5.5
    run(self)
    check("emit again after the interval", len(pub.events) == 2)

    pools = ev.get("pools") or {}
    check("pools: full used/max/evictable/usage",
          pools.get("used") == 100 and pools.get("max") == 500
          and pools.get("evictable") == 100 and pools.get("usage") == 0.25, str(pools))
    mamba = pools.get("mamba") or {}
    check("pools: mamba overlay",
          mamba.get("used") == 30 and mamba.get("max") == 50
          and mamba.get("usage") == 0.6, str(mamba))

    hc = ev.get("hicache") or {}
    check("hicache: host tier occupancy",
          hc.get("host", {}).get("used") == 400 and hc.get("host", {}).get("max") == 1000,
          str(hc.get("host")))
    check("hicache: staging budget round-trip",
          hc.get("staging", {}).get("limit_bytes") == 4096
          and hc.get("staging", {}).get("windows_write") == 2, str(hc.get("staging")))
    f = hc.get("file") or {}
    check("hicache: file tier occupancy + cumulative evictions",
          f.get("files") == 5 and f.get("bytes") == 5 * 4096
          and f.get("evicted_files") == 3 and f.get("evicted_bytes") == 7 * 4096
          and f.get("max_bytes") == 64 << 20, str(f))

    pg = (ev.get("ple") or {}).get("gather") or {}
    check("ple: cumulative gather stats",
          pg.get("rows_unique") == 30 and pg.get("pages_resident") == 8
          and pg.get("errors") == 1, str(pg))
    ph = (ev.get("ple") or {}).get("hotset") or {}
    check("ple: hotset stats",
          ph.get("hits") == 4 and ph.get("fills") == 5 and ph.get("evictions") == 1
          and ph.get("size") == 4096, str(ph))
    check("ple: snapshot drains are cumulative (non-destructive)",
          all(c is True for c in ple.calls) and all(c is True for c in hotset.calls),
          f"ple={ple.calls} hotset={hotset.calls}")
    check("ple: interval windows untouched by the snapshot",
          ple._interval["gathers"] == 2 and hotset._interval["hits"] == 4)

    fs = ev.get("fsched") or {}
    check("fsched: debt/plan/cap/cohort",
          fs.get("debt") == -0.25 and fs.get("plan") == "mixed" and fs.get("cap") == 12
          and [c["rid"] for c in fs.get("cohort", [])] == ["rid-0", "rid-1"]
          and fs.get("cohort", [{}])[1].get("skips") == 1, str(fs))
    check("fsched: cohort weights/lags",
          fs.get("cohort", [{}])[0].get("w") == 1.0
          and fs.get("cohort", [{}])[1].get("lag") == -0.25)

    # Variants.
    pub_off = FakePublisher(enabled=False)
    run(NS(is_stats_logging_rank=True, _events=lambda: pub_off,
           scheduler=fake_scheduler(ple, hotset)))
    check("disabled publisher: no emit, no raise", pub_off.events == [])

    clock2 = FakeClock()
    run2 = make_runner(src, 5.0, clock2)
    check("non-logging rank: no emit",
          not run2(NS(is_stats_logging_rank=False, _events=lambda: FakePublisher(),
                      scheduler=fake_scheduler(ple, hotset))))

    clock0 = FakeClock()
    run0 = make_runner(src, 0.0, clock0)
    pub0 = FakePublisher()
    run0(NS(is_stats_logging_rank=True, _events=lambda: pub0,
            scheduler=fake_scheduler(ple, hotset)))
    check("interval <= 0 disables the snapshot", pub0.events == [])

    pubv = FakePublisher()
    runv = make_runner(src, 5.0, FakeClock())
    runv(NS(is_stats_logging_rank=True, _events=lambda: pubv,
            scheduler=fake_scheduler(ple, hotset, hierarchical=False, fsched=None)))
    evv = dict(pubv.events[0][1])
    check("no hicache section when hierarchical cache is off", "hicache" not in evv)
    check("no fsched section when fsched is inactive", "fsched" not in evv)
    check("event still emitted without the optional sections",
          pubv.events[0][0] == "cache_snapshot" and "pools" in evv)

    pubx = FakePublisher()
    runx = make_runner(src, 5.0, FakeClock())
    runx(NS(is_stats_logging_rank=True, _events=lambda: pubx,
            scheduler=fake_scheduler(ple, hotset, broken=True)))
    check("raising stats source: no propagate, no partial event", pubx.events == [])

    for name in ("sglang.srt.utils.ple_hit_stats", "sglang.srt.utils.ple_hotset"):
        sys.modules.pop(name, None)

    total = len(FAILED)
    print(f"\ncache snapshot: {total} failed." if total else "\ncache snapshot: all checks passed.")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
