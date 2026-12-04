#!/usr/bin/env python3
"""Focused CPU checks for the stream-ack consumption guard (patch 73, trial).

Run against a patched SGLang tree without a GPU or the image:

    python3 tests/check_hicache_ack_guard.py /sgl-workspace/sglang

The methods under test are extracted from the replayed source with ``ast``
and compiled against a stub namespace, so the host Python needs none of
SGLang's runtime dependencies.  Everything they touch is a fake; the control
flow, return contracts and log context are the real patched code.

Covered (the 2026-12-04 incident, VAL follow-up):

  * the fill ack of a window whose NEXT window defers (the observed
    aux_capacity trigger) is consumed -- ``_try_finish_stream_load``
    returns True instead of the False that KeyError-crashed loading_check;
  * a terminal next-window failure and the final-window park still return
    True (the ack is consumed either way);
  * a duplicate synthetic stream ack (the exact crash ids
    -(2**40+43) / -(2**40+24) / -(2**40+16)) is consumed by
    ``try_finish_load_back`` with an error log carrying the id, instead of
    reaching ``ongoing_load_back``;
  * an unknown non-synthetic id still returns False (an honest miss for the
    generic path) and a registered buffer load-back entry still completes;
  * a storage-lookup reissue cannot resubmit a window whose read or H2D is
    still in flight (consume/load phases, inflight fetch), while a deferred
    fetch still retries through ``_submit_stream_window``;
  * ``loading_check`` skips and logs an unmatched ack id (no KeyError) and
    still processes the known ids of the same ack.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
PIPELINE = SRC / "python/sglang/srt/mem_cache/buffer_mode/pipeline.py"
CACHE = SRC / "python/sglang/srt/mem_cache/unified_radix_cache.py"

STREAM_LOAD_ACK_BASE = -(1 << 40)
CRASH_IDS = [
    -(1 << 40) - 43,
    -(1 << 40) - 24,
    -(1 << 40) - 16,
]

_FAILURES: list[str] = []
_CHECKS = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global _CHECKS
    _CHECKS += 1
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f" ({detail})" if detail and not ok else ""))
    if not ok:
        _FAILURES.append(label)


class LogCapture:
    def __init__(self) -> None:
        self.records: list[tuple[str, str]] = []

    def _record(self, level: str):
        def _log(msg, *args):
            self.records.append((level, msg % args if args else msg))

        return _log

    def __getattr__(self, level: str):
        return self._record(level)


def extract_methods(path: Path, names: tuple[str, ...]) -> dict:
    """Compile the named FunctionDefs of ``path`` against a stub namespace."""
    tree = ast.parse(path.read_text())
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            source = "from __future__ import annotations\n" + ast.unparse(node)
            module = types.ModuleType(f"<{path.name}:{node.name}>")
            exec(compile(source, f"<{path.name}:{node.name}>", "exec"), module.__dict__)
            found[node.name] = module.__dict__[node.name]
    missing = [n for n in names if n not in found]
    if missing:
        raise SystemExit(f"{path}: methods not found: {missing}")
    return found


class _Event:
    def synchronize(self) -> None:
        pass


def _ack(node_ids: list[int]):
    return types.SimpleNamespace(
        finish_event=_Event(),
        node_ids=list(node_ids),
        num_tokens_by_pool={},
        num_bytes=0,
        timing_enabled=False,
    )


class FakeBudget:
    def __init__(self) -> None:
        self.released = 0
        self.windows_read = 0

    def release(self, n: int) -> None:
        self.released += n


class FakeCC:
    def __init__(self) -> None:
        self.prefetch_tokens_occupied = 0
        self.mem_pool_host = types.SimpleNamespace(entry_map={})


class FakeCache:
    def __init__(self) -> None:
        self.cache_controller = FakeCC()
        self.finished_prefetches: list[tuple] = []

    def _finish_storage_prefetch(self, request, fulfilled_tokens, reason) -> None:
        self.finished_prefetches.append((request, fulfilled_tokens, reason))


class FakeState:
    """Minimal _StreamedRestore stand-in."""

    def __init__(self, ranges=2, phase="load", load_ack=0) -> None:
        self.request = types.SimpleNamespace(rid="req-1")
        self.ranges = [(i, i + 1) for i in range(ranges)]
        self.next_range = 0
        self.phase = phase
        self.load_ack = load_ack
        self.inflight = False
        self.host_indices = None
        self.operation = types.SimpleNamespace(completed_tokens=0)
        self.lease_bytes = 0
        self.prefetch_tokens = 0
        self.windows = []


class FakePipeline:
    """Fake ``self`` for the extracted pipeline methods."""

    def __init__(self) -> None:
        self._stream_load_acks = {}
        self.ongoing_buffer_load_back = {}
        self.streamed_restores = {}
        self._cache = FakeCache()
        self.staging_budget = FakeBudget()
        self.log = LogCapture()
        self.freed = []
        self.submitted = []
        self.parked = []
        self.anchor_locked_tokens_ = 0

    # stubs for the collaborators the extracted methods call on self
    def _free_staging_now(self, host_indices, aux_xfers) -> None:
        self.freed.append(host_indices)

    def _submit_stream_window(self, state) -> bool:
        self.submitted.append(state)
        return getattr(state, "_submit_result", True)

    def _park_streamed_restore(self, state) -> None:
        self.parked.append(state)


def main() -> int:
    if not PIPELINE.is_file() or not CACHE.is_file():
        raise SystemExit(f"not an SGLang tree: {SRC}")

    print("Patched-tree markers:")
    pipeline_text = PIPELINE.read_text()
    cache_text = CACHE.read_text()
    check(
        "pipeline carries the consumed-ack fix",
        "fill ack itself was consumed either way" in pipeline_text,
    )
    check(
        "pipeline carries the synthetic-ack guard",
        "stream load ack without a live entry" in pipeline_text,
    )
    check(
        "pipeline carries the reissue guard",
        "storage-lookup reissue reaching this" in pipeline_text,
    )
    check(
        "loading_check carries the defensive pop",
        "load-back ack without an ongoing entry" in cache_text,
    )
    if _FAILURES:
        print("\nTree is not patched with the ack guard; aborting behavior checks.")
        return 1

    pipe = extract_methods(
        PIPELINE,
        (
            "try_finish_load_back",
            "_try_finish_stream_load",
            "_stream_load_inflight",
            "start_streamed_restore",
        ),
    )
    load = extract_methods(CACHE, ("loading_check",))
    logger = LogCapture()

    def bind(name):
        fn = pipe[name]
        fn.__globals__["logger"] = logger
        fn.__globals__["STREAM_LOAD_ACK_BASE"] = STREAM_LOAD_ACK_BASE
        return fn

    try_finish = bind("try_finish_load_back")
    try_stream = bind("_try_finish_stream_load")
    inflight = bind("_stream_load_inflight")
    start_restore = bind("start_streamed_restore")
    # try_finish_load_back dispatches through self._try_finish_stream_load.
    FakePipeline._try_finish_stream_load = lambda self, ack_id: try_stream(self, ack_id)
    loading_check = load["loading_check"]
    loading_check.__globals__["logger"] = logger

    print("Fill-ack consumption contract (patch 73 fix 1):")
    # The observed trigger: the ack's own window copied, the NEXT window
    # deferred for aux_capacity. Old code returned False here.
    fake = FakePipeline()
    state = FakeState(ranges=2, phase="load", load_ack=CRASH_IDS[0])
    fake._stream_load_acks[CRASH_IDS[0]] = state
    state._submit_result = False  # next window defers (aux_capacity)
    result = try_stream(fake, CRASH_IDS[0])
    check(
        "deferred next window still consumes the fill ack",
        result is True,
        f"returned {result!r}",
    )
    check(
        "the deferred ack is not re-deliverable",
        CRASH_IDS[0] not in fake._stream_load_acks and state.load_ack == 0,
    )
    # Terminal next-window failure also consumes the ack.
    fake = FakePipeline()
    state = FakeState(ranges=2, phase="load")
    fake._stream_load_acks[-5] = state
    # emulate a failing submission flipping the phase to failed
    def _fail_submit(s):
        fake.submitted.append(s)
        s.phase = "failed"
        return False

    fake._submit_stream_window = _fail_submit
    result = try_stream(fake, -5)
    check(
        "terminal next-window failure still consumes the fill ack",
        result is True and state.phase == "failed",
        f"returned {result!r}",
    )
    # Final window: park path.
    fake = FakePipeline()
    state = FakeState(ranges=1, phase="load")
    fake._stream_load_acks[-6] = state
    result = try_stream(fake, -6)
    check(
        "final window parks and consumes the ack",
        result is True and fake.parked == [state],
    )

    print("try_finish_load_back routing (patch 73 fix 2):")
    for ack_id in CRASH_IDS:
        fake = FakePipeline()
        result = try_finish(fake, ack_id)
        check(
            f"duplicate synthetic ack {ack_id} is consumed, never falls through",
            result is True,
            f"returned {result!r}",
        )
    check(
        "the synthetic-ack guard logged the producer context",
        any(str(CRASH_IDS[0]) in msg for _, msg in logger.records),
    )
    fake = FakePipeline()
    check(
        "unknown non-synthetic id still returns False",
        try_finish(fake, -1) is False,
    )
    # A registered buffer load-back still completes through the entry path.
    fake = FakePipeline()
    entry = types.SimpleNamespace(
        request=types.SimpleNamespace(rid="req-2"),
        num_tokens=64,
        occupied_tokens=64,
        host_indices=None,
        aux_xfers=[],
        hash_values=[],
        aux_device_releases=[],
        lease_bytes=0,
    )
    fake.ongoing_buffer_load_back[-1] = entry
    result = try_finish(fake, -1)
    check(
        "registered buffer load-back entry completes",
        result is True and fake._cache.finished_prefetches,
    )

    print("Reissue reentry guard (patch 73 fix 3):")
    for phase, is_inflight, label in (
        ("load", False, "H2D in flight (phase=load)"),
        ("fetch", True, "storage read in flight (phase=fetch, inflight)"),
        ("consume", False, "read done, H2D pending (phase=consume)"),
    ):
        fake = FakePipeline()
        state = FakeState(ranges=4, phase=phase)
        state.inflight = is_inflight
        request = object()
        fake.streamed_restores[request] = state
        result = start_restore(fake, request, None, None, 1536)
        check(
            f"reissue cannot resubmit while {label}",
            result is True and fake.submitted == [],
            f"returned {result!r}, submitted={len(fake.submitted)}",
        )
    fake = FakePipeline()
    state = FakeState(ranges=4, phase="fetch")
    state.inflight = False  # deferred: the retry must go through
    request = object()
    fake.streamed_restores[request] = state
    result = start_restore(fake, request, None, None, 1536)
    check(
        "deferred fetch still retries through _submit_stream_window",
        result is True and fake.submitted == [state],
    )

    print("loading_check defensive pop (patch 73 fix 4):")
    # The exact crash-1 shape: a synthetic stream ack that the pipeline no
    # longer knows (duplicate), plus a real load-back id in the same ack.
    fake_cache_obj = types.SimpleNamespace(
        cache_controller=None,
        ongoing_load_back={7: ("node-7", "lock", "host-lock")},
        buffer_pipeline=types.SimpleNamespace(
            try_finish_load_back=lambda ack_id: False
        ),
        metrics_collector=None,
    )
    fake_cache_obj.dec_lock_ref = lambda *a: fake_cache_obj.__dict__.setdefault(
        "_dec", []
    ).append(a)
    fake_cache_obj.dec_host_lock_ref = fake_cache_obj.dec_lock_ref
    fake_cache_obj.tree_core = types.SimpleNamespace(
        finish_load_back=lambda node: fake_cache_obj.__dict__.setdefault(
            "_finish", []
        ).append(node)
    )
    cc = types.SimpleNamespace(ack_load_queue=[_ack([CRASH_IDS[0], 7])])
    fake_cache_obj.cache_controller = cc
    raised = None
    try:
        loading_check(fake_cache_obj, finish_count=1)
    except Exception as e:  # the old code raised KeyError here
        raised = e
    check(
        "unknown synthetic ack is skipped, not a KeyError",
        raised is None,
        f"raised {raised!r}",
    )
    check(
        "the known id of the same ack still processed",
        fake_cache_obj.__dict__.get("_finish") == ["node-7"],
    )
    check(
        "the unknown ack was logged with its id",
        any(str(CRASH_IDS[0]) in msg for _, msg in logger.records),
    )
    # A second ack batch still drains afterwards.
    cc.ack_load_queue.append(_ack([8]))
    fake_cache_obj.ongoing_load_back[8] = ("node-8", "lock", "host-lock")
    loading_check(fake_cache_obj, finish_count=1)
    check(
        "later acks still drain after a skip",
        "node-8" in fake_cache_obj.__dict__.get("_finish", []),
    )

    print(f"\n{_CHECKS - len(_FAILURES)}/{_CHECKS} checks passed.")
    if _FAILURES:
        print("FAILED:\n  - " + "\n  - ".join(_FAILURES))
        return 1
    print("Stream-ack consumption guard holds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
