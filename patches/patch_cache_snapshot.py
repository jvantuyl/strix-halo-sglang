#!/usr/bin/env python3
"""Patch 77: periodic cache-state snapshot event on the event stream.

Every SGLANG_SNAPSHOT_INTERVAL seconds (default 5; <=0 disables) the
scheduler publishes one ``cache_snapshot`` event on patch 35's ZMQ PUB
socket: token/Mamba pool occupancy, radix evictable size, HiCache
host/staging/file tier state, PLE gather + hotset statistics (cumulative,
so the status line's interval drains are untouched) and the fsched
debt/cohort state when fsched is active. Read-only serialization of existing
in-memory counters; the only new work is the interval check per scheduler
iteration. See patches/77-cache-snapshot.md.
"""

import sys
from pathlib import Path


def patch(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:120])
    return text.replace(old, new)


EVENTS_INTERVAL = '''

try:
    SNAPSHOT_INTERVAL = float(os.environ.get("SGLANG_SNAPSHOT_INTERVAL", "5") or 5)
except ValueError:
    SNAPSHOT_INTERVAL = 5.0
'''


REPORTER_METHOD = '''    # gfx1151 patch 77: periodic cache-state snapshot on the event stream.
    def _maybe_emit_cache_snapshot(self):
        if CACHE_SNAPSHOT_INTERVAL <= 0 or not self.is_stats_logging_rank:
            return
        pub = self._events()
        if not pub.enabled:
            return
        now = time.perf_counter()
        tic = getattr(self, "_cache_snapshot_tic", None)
        if tic is not None and now - tic < CACHE_SNAPSHOT_INTERVAL:
            return
        self._cache_snapshot_tic = now
        try:
            fields = {"interval": CACHE_SNAPSHOT_INTERVAL}
            ps = self.scheduler.pool_stats_observer.get_pool_stats()
            full_max = ps.full_num_used + ps.full_available_size + ps.full_evictable_size
            pools = {
                "used": ps.full_num_used,
                "max": full_max,
                "evictable": ps.full_evictable_size,
                "usage": round(ps.full_token_usage, 4),
            }
            if getattr(ps, "mamba_num_used", None) is not None:
                mamba_max = (
                    ps.mamba_num_used
                    + (ps.mamba_available_size or 0)
                    + (ps.mamba_evictable_size or 0)
                )
                pools["mamba"] = {
                    "used": ps.mamba_num_used,
                    "max": mamba_max,
                    "evictable": ps.mamba_evictable_size,
                    "usage": round(ps.mamba_usage, 4) if ps.mamba_usage is not None else None,
                }
            fields["pools"] = pools
            tree_cache = self.scheduler.tree_cache
            if self.scheduler.enable_hierarchical_cache:
                hicache = {}
                host_pool = getattr(tree_cache, "token_to_kv_pool_host", None) or getattr(
                    tree_cache, "full_kv_pool_host", None
                )
                if host_pool is not None:
                    host_total = host_pool.logical_size
                    hicache["host"] = {
                        "used": host_total - host_pool.available_size(),
                        "max": host_total,
                    }
                pipeline = getattr(tree_cache, "buffer_pipeline", None)
                budget = getattr(pipeline, "staging_budget", None) if pipeline else None
                if budget is not None:
                    hicache["staging"] = budget.snapshot()
                evictor = getattr(
                    getattr(getattr(tree_cache, "cache_controller", None), "storage_backend", None),
                    "_evictor",
                    None,
                )
                if evictor is not None:
                    evicted = evictor.eviction_snapshot()
                    with evictor._lock:
                        file_entry = {
                            "files": len(evictor._lru),
                            "bytes": evictor._total_bytes,
                            "max_bytes": getattr(evictor, "max_size_bytes", 0) or 0,
                        }
                    file_entry["evicted_files"] = evicted.files
                    file_entry["evicted_bytes"] = evicted.logical_bytes
                    hicache["file"] = file_entry
                if hicache:
                    fields["hicache"] = hicache
            ple = {}
            try:
                from sglang.srt.utils.ple_hit_stats import PLE_HIT_STATS

                ple["gather"] = PLE_HIT_STATS.drain(cumulative=True)
            except Exception as e:
                logger.debug("cache_snapshot ple gather stats skipped: %r", e)
            try:
                from sglang.srt.utils.ple_hotset import get_ple_hotset

                hotset = get_ple_hotset()
                if hotset is not None:
                    ple["hotset"] = hotset.drain(cumulative=True)
            except Exception as e:
                logger.debug("cache_snapshot ple hotset skipped: %r", e)
            if ple:
                fields["ple"] = ple
            fsched = getattr(self.scheduler, "fsched", None)
            if fsched is not None:
                cohort = []
                running = getattr(self.scheduler, "running_batch", None)
                for req in (getattr(running, "reqs", None) or [])[:16]:
                    account = getattr(req, "_fsched_account", None)
                    if account is not None:
                        cohort.append({
                            "rid": str(req.rid)[:8],
                            "w": round(float(account.weight), 3),
                            "lag": round(float(account.lag), 3),
                            "skips": int(getattr(account, "skips", 0) or 0),
                        })
                fields["fsched"] = {
                    "debt": round(float(getattr(fsched, "debt", 0.0) or 0.0), 4),
                    "plan": getattr(fsched, "name", None),
                    "cap": getattr(fsched, "cap", None),
                    "cohort": cohort,
                }
            pub.emit("cache_snapshot", **fields)
        except Exception as e:  # telemetry must never take the scheduler down
            logger.debug("cache_snapshot skipped: %r", e)

    def _emit_batch_event(self, ev, batch, fields):
'''


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")

    # 1. event_stream.py: the interval knob lives with the other patch-35 envs.
    events = root / "python/sglang/srt/observability/event_stream.py"
    text = events.read_text()
    assert "SNAPSHOT_INTERVAL" not in text, "patch 77 already applied to event_stream"
    text = patch(
        text,
        'STEPS = PORT > 0 and os.environ.get("SGLANG_EVENT_STREAM_STEPS", "0").lower() in ("1", "true", "yes")\n',
        'STEPS = PORT > 0 and os.environ.get("SGLANG_EVENT_STREAM_STEPS", "0").lower() in ("1", "true", "yes")\n'
        + EVENTS_INTERVAL.lstrip("\n"),
    )
    events.write_text(text)
    print("patched", events)

    # 2. metrics_reporter.py: the snapshot method + interval import.
    reporter = root / "python/sglang/srt/managers/scheduler_components/metrics_reporter.py"
    text = reporter.read_text()
    assert "_maybe_emit_cache_snapshot" not in text, "patch 77 already applied to reporter"
    text = patch(
        text,
        "from sglang.srt.observability.event_stream import STEPS as EVENT_STEPS\n",
        "from sglang.srt.observability.event_stream import SNAPSHOT_INTERVAL as CACHE_SNAPSHOT_INTERVAL\n"
        "from sglang.srt.observability.event_stream import STEPS as EVENT_STEPS\n",
    )
    text = patch(text, "    def _emit_batch_event(self, ev, batch, fields):\n", REPORTER_METHOD)
    reporter.write_text(text)
    print("patched", reporter)

    # 3. scheduler.py: one interval check per loop iteration (both event loops
    # and the disagg variants all call ingest_requests at their top).
    sched = root / "python/sglang/srt/managers/scheduler.py"
    text = sched.read_text()
    assert "_maybe_emit_cache_snapshot" not in text, "patch 77 already applied to scheduler"
    text = patch(
        text,
        "        local_reqs = []\n"
        "        if (\n"
        "            get_parallel().pp_rank == 0\n",
        "        self.metrics_reporter._maybe_emit_cache_snapshot()  # gfx1151 patch 77\n"
        "        local_reqs = []\n"
        "        if (\n"
        "            get_parallel().pp_rank == 0\n",
    )
    sched.write_text(text)
    print("patched", sched)


if __name__ == "__main__":
    sys.exit(main())
