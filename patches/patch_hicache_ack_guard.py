#!/usr/bin/env python3
"""Patch 73: stream-ack consumption guard for the buffer-mode load path.

Trial-only (``SGLANG_BACKPORT_PROFILE=hicache-trial``); the production
profile keeps the pin's cache untouched and this script only asserts that.

Root cause of the 2026-12-04 scheduler crashes (three within an hour, all
``KeyError: -10995116277xx`` in ``loading_check``):

* ``BufferModePipeline._load_streamed_window`` issues each restore window's
  H2D under a synthetic ack id from ``STREAM_LOAD_ACK_BASE`` (``-(1 << 40)``
  minus a monotone counter), registered in ``_stream_load_acks``.
* ``loading_check`` hands every finished ack id to
  ``buffer_pipeline.try_finish_load_back`` first and only pops
  ``ongoing_load_back`` when that returns False.
* ``try_finish_load_back`` -> ``_try_finish_stream_load`` pops the state, but
  when the *next* window could not take staging (the observed trigger was the
  final window's ``aux_capacity`` deferral, seen immediately before every
  crash) it returned ``state.phase in ("ready", "failed")`` -- **False** for a
  deferred restore.
* The ack was in fact consumed; returning False made ``loading_check`` fall
  through to ``self.ongoing_load_back.pop(ack_id)`` with a synthetic stream
  id that is by construction never a key there -> ``KeyError`` -> SIGQUIT ->
  the drain-time ``Double-free detected`` assertion in the teardown path
  (same corrupted ack bookkeeping surfacing while the queues are drained).

This patch fixes the producer and hardens both consumers:

1. ``_try_finish_stream_load`` returns True whenever it popped a state --
   the deferral of the *next* window is progress-tick business, not an ack
   verdict.  (This alone removes the KeyError.)
2. ``try_finish_load_back`` never lets a synthetic id (``<=
   STREAM_LOAD_ACK_BASE``, which also covers the write base) fall through to
   ``ongoing_load_back``: an unknown synthetic id is a duplicate, raced or
   reset-orphaned delivery; it is consumed with an error log carrying the
   live stream ack keys, so the producer is identifiable from the journal.
3. ``start_streamed_restore`` no longer blindly resubmits an existing
   restore whose window read or H2D is still outstanding: a storage-lookup
   reissue reaching it would allocate a second window for the same range and
   clobber ``state.operation``/``host_indices`` under the in-flight window.
4. ``loading_check`` pops ``ongoing_load_back`` defensively: an unmatched
   ack id is logged with full context (the ack's remaining node ids, the
   ongoing key sample, the buffer-pipeline presence) and skipped, never
   crashing the scheduler; the remaining node ids of the same ack still
   process.

The drain-time double-free assert is not touched: it only fired during the
teardown that followed the KeyError, and with the KeyError removed its
trigger is gone.  An independent periodic double-free would still assert.

Usage: python3 patch_hicache_ack_guard.py [sglang-root]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def patch_file(path: Path, *replacements: tuple[str, str]) -> None:
    text = path.read_text()
    for old, new in replacements:
        if old not in text:
            raise SystemExit(f"anchor not found in {path}:\n{old[:500]}")
        if text.count(old) != 1:
            raise SystemExit(f"anchor is not unique in {path}:\n{old[:500]}")
        text = text.replace(old, new, 1)
    path.write_text(text)


TRIAL_MARKERS = (
    "stream load ack without a live entry",
    "load-back ack without an ongoing entry",
    "fill ack itself was consumed either way",
    "storage-lookup reissue reaching this",
)


def patch_production(root: Path) -> None:
    """Assert the pin's cache is untouched; change nothing."""
    src = root / "python/sglang/srt"
    for rel in (
        "mem_cache/buffer_mode/pipeline.py",
        "mem_cache/unified_radix_cache.py",
    ):
        path = src / rel
        text = path.read_text()
        for marker in TRIAL_MARKERS:
            if marker in text:
                raise SystemExit(f"trial ack guard leaked into production: {marker} in {path}")
    print("hicache-ack-guard: production profile cache untouched; no trial changes applied")


# ---------------------------------------------------------------------------
# buffer_mode/pipeline.py
# ---------------------------------------------------------------------------
# 1. The fill ack was consumed: never return False after popping a state.
TRY_FINISH_OLD = """        if not self._submit_stream_window(state):
            # Deferred (staging short): keep the request waiting; the next
            # progress tick retries.  A terminal failure settles with zero.
            return state.phase in ("ready", "failed")
        return True
"""

TRY_FINISH_NEW = """        if not self._submit_stream_window(state):
            # Deferred (staging short): keep the request waiting; the next
            # progress tick retries.  A terminal failure settles with zero.
            # The fill ack itself was consumed either way: returning False
            # here made loading_check fall through to ongoing_load_back and
            # KeyError the scheduler on the synthetic ack id (2026-12-04:
            # three crashes, each right after an aux_capacity window
            # deferral).  Whether the *next* window deferred or failed is
            # progress-tick business, not an ack verdict.
            return True
        return True
"""

# 2. A synthetic ack id is never an ongoing_load_back key: consume it with
#    the producer context instead of letting loading_check crash.
TRY_LOAD_BACK_OLD = """        f = self.ongoing_buffer_load_back.pop(ack_id, None)
        if f is None:
            return False
"""

TRY_LOAD_BACK_NEW = """        f = self.ongoing_buffer_load_back.pop(ack_id, None)
        if f is None:
            if ack_id <= STREAM_LOAD_ACK_BASE:
                # A synthetic stream ack with no live entry: a duplicate or
                # raced delivery (the state was already popped, or a reset
                # cleared it while the H2D was still in flight).  Synthetic
                # ids can never be ongoing_load_back keys, so consume the
                # delivery here with the full producer context instead of
                # letting the scheduler KeyError on the pop below us.
                logger.error(
                    "HiCache stream load ack without a live entry: "
                    "ack_id=%d (counter=%d) live_stream_acks=%s "
                    "ongoing_buffer_load_back=%d",
                    ack_id,
                    STREAM_LOAD_ACK_BASE - ack_id,
                    sorted(self._stream_load_acks)[:8],
                    len(self.ongoing_buffer_load_back),
                )
                return True
            return False
"""

# 3. A reissue must not resubmit a window that is still in flight.
START_RESTORE_OLD = """        state = self.streamed_restores.get(request)
        if state is not None:
            if self._submit_stream_window(state):
                return True
            self.release_anchor_lock(request)
            return False
"""

START_RESTORE_NEW = """        state = self.streamed_restores.get(request)
        if state is not None:
            if state.phase in ("consume", "load") or state.inflight:
                # The current window's storage read or H2D is still
                # outstanding.  A storage-lookup reissue reaching this
                # resubmit path would allocate a second window for the same
                # range and clobber state.operation / state.host_indices
                # under the in-flight window, leaving the registered fill
                # ack pointing at corrupted state.  The progress tick
                # already drives every phase; a deferral (fetch, not
                # inflight) still retries through _submit_stream_window.
                return True
            if self._submit_stream_window(state):
                return True
            self.release_anchor_lock(request)
            return False
"""


# ---------------------------------------------------------------------------
# unified_radix_cache.py
# ---------------------------------------------------------------------------
# 4. loading_check: an unmatched ack id is logged and skipped, never a
#    scheduler crash; the remaining node ids of the same ack still process.
LOADING_CHECK_OLD = """            for ack_id in ack.node_ids:
                if (
                    self.buffer_pipeline is not None
                    and self.buffer_pipeline.try_finish_load_back(ack_id)
                ):
                    continue
                node, lock_params, host_lock_params = self.ongoing_load_back.pop(ack_id)
                self.dec_lock_ref(node, lock_params)
                self.dec_host_lock_ref(node, host_lock_params)
                # Unpin the loaded nodes; host copies stay as reclaimable duplicates.
                self.tree_core.finish_load_back(node)
"""

LOADING_CHECK_NEW = """            for ack_id in ack.node_ids:
                if (
                    self.buffer_pipeline is not None
                    and self.buffer_pipeline.try_finish_load_back(ack_id)
                ):
                    continue
                entry = self.ongoing_load_back.pop(ack_id, None)
                if entry is None:
                    # Never crash the scheduler on an unmatched ack.  Log
                    # the full context so the producer is identifiable from
                    # the next occurrence, then skip this id; the remaining
                    # node ids of the same ack still process.
                    logger.error(
                        "HiCache load-back ack without an ongoing entry: "
                        "ack_id=%d remaining_node_ids=%s ongoing_load_back=%d "
                        "ongoing_keys_sample=%s buffer_pipeline=%s",
                        ack_id,
                        [
                            nid
                            for nid in ack.node_ids
                            if nid != ack_id
                        ][:8],
                        len(self.ongoing_load_back),
                        list(self.ongoing_load_back)[:8],
                        self.buffer_pipeline is not None,
                    )
                    continue
                node, lock_params, host_lock_params = entry
                self.dec_lock_ref(node, lock_params)
                self.dec_host_lock_ref(node, host_lock_params)
                # Unpin the loaded nodes; host copies stay as reclaimable duplicates.
                self.tree_core.finish_load_back(node)
"""


def patch_trial(root: Path) -> None:
    src = root / "python/sglang/srt"
    pipeline = src / "mem_cache/buffer_mode/pipeline.py"
    cache = src / "mem_cache/unified_radix_cache.py"
    patch_file(
        pipeline,
        (TRY_FINISH_OLD, TRY_FINISH_NEW),
        (TRY_LOAD_BACK_OLD, TRY_LOAD_BACK_NEW),
        (START_RESTORE_OLD, START_RESTORE_NEW),
    )
    patch_file(cache, (LOADING_CHECK_OLD, LOADING_CHECK_NEW))
    print("hicache-ack-guard: trial stream-ack consumption guard applied")


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
    if not (root / "python/sglang/srt/mem_cache/buffer_mode/pipeline.py").is_file():
        raise SystemExit(f"not an SGLang tree: {root}")
    profile = os.environ.get("SGLANG_BACKPORT_PROFILE", "production")
    if profile == "production":
        patch_production(root)
        return 0
    if profile != "hicache-trial":
        raise SystemExit(f"unknown SGLANG_BACKPORT_PROFILE: {profile!r}")
    patch_trial(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
