#!/usr/bin/env python3
"""Patch 74: prefill-allocation backpressure instead of a scheduler crash.

Profile-independent (applies to both ``production`` and ``hicache-trial``).

Root cause of the 2026-12-02 08:12:56 and 2026-12-04 13:25:43 PST scheduler
crashes: when the full (paged KV) token pool saturates,
``alloc_paged_token_slots_extend`` -> ``allocator.alloc_extend`` returns
``None`` and ``mem_cache/allocation.py`` unconditionally raised
``RuntimeError("Prefill out of memory. Try to lower your batch size.")``,
killing the scheduler process (the unit auto-restarts, every in-flight
request is lost). Both incidents hit full-token usage 1.00 with several
long-context generations plus a deep ~40k prompt queue, and eviction freed
nothing because 349 radix nodes were full_lock-pinned (HiCache
streamed-restore pins plus running prefixes). The pin's own mitigation —
retract_decode on a ``check_decode_mem`` failure — only covers the decode
path, not this admission-time alloc.

Change:

1. ``allocation.py``: the paged extend failure raises a dedicated
   ``PrefillAllocExhaustedError`` (a ``RuntimeError`` subclass) with the
   same diagnostics instead of the anonymous one. Nothing else changes:
   request-slot exhaustion, the non-paged ``alloc_token_slots`` raise
   (also used by decode and the dLLM reuse path) and every other failure
   in the module stay hard errors.

2. ``scheduler.py``: ``get_new_batch_prefill`` wraps its
   ``new_batch.prepare_for_extend()`` call. On
   ``PrefillAllocExhaustedError`` the admitted-but-unlaunched batch is
   backed out through ``Scheduler._defer_prefill_alloc_exhausted``:
   the batch was never dispatched and holds no KV, so

   * every NEW request goes back to the waiting queue (one-tick
     deferral, mirroring the pin's not-added cleanup: staged mamba
     COW/clear state is reset and a freshly allocated mamba slot is
     freed), and admission is throttled via ``running_batch.batch_is_full``
     exactly like the pin's ``AddReqResult.NO_TOKEN`` handling;
   * a chunked-prefill CONTINUATION in the failed batch is aborted
     cleanly through the deferred chunked-abort seam with an explicit
     503 OOM finished_reason (its partial KV cannot simply be re-queued;
     patch 69's exact-RID semantics abort only that one request). This
     tick's ``inflight_middle_chunks`` increment is undone because no
     forward launched;
   * a chunk split created by THIS tick (``adder.new_chunked_req``) is
     undone instead (``chunked_req`` cleared, request re-queued whole);
   * a continuation that was not part of the failed batch stays in place
     and retries on a later tick;
   * the running (decode) batch is returned untouched: the mixed-chunk
     decode rows are merged only AFTER a successful
     ``prepare_for_extend`` (``mix_with_running``), so none of them is
     aborted, starved or retracted by this path.

The raise site stays a hard error for every other caller of
``prepare_for_extend`` (split prefill, dLLM, the dynamic chunk sizer): only
the scheduler's prefill admission catch converts it to backpressure.

Usage: python3 patch_prefill_alloc_backpressure.py [sglang-root]
"""

from __future__ import annotations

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


# ---------------------------------------------------------------------------
# mem_cache/allocation.py
# ---------------------------------------------------------------------------

# 1. The exception class, next to the module logger.
EXC_OLD = """logger = logging.getLogger(__name__)
"""

EXC_NEW = """logger = logging.getLogger(__name__)


class PrefillAllocExhaustedError(RuntimeError):
    \"\"\"Paged token-pool exhaustion at prefill admission time.

    Raised by ``alloc_paged_token_slots_extend`` when the extend allocation
    cannot be satisfied after eviction. A ``RuntimeError`` subclass, so any
    generic handler still sees the pin's original failure kind; the
    scheduler's prefill admission path catches it specifically and applies
    backpressure (defer the batch's new requests, abort a chunked
    continuation) instead of crashing the process. Every other raise in this
    module -- request slots, the non-paged ``alloc_token_slots`` (also used
    by decode allocation), dLLM reuse -- stays a hard error.
    \"\"\"
"""

# 2. The paged extend failure: the same diagnostics, a catchable kind.
PAGED_RAISE_OLD = """    if out_cache_loc is None:
        error_msg = (
            f"Prefill out of memory. Try to lower your batch size.\\n"
            f"Try to allocate {extend_num_tokens} tokens.\\n"
            f"{available_and_evictable_str(tree_cache)}"
        )
        logger.error(error_msg)
        if tree_cache is not None:
            tree_cache.pretty_print()
        raise RuntimeError(error_msg)
"""

PAGED_RAISE_NEW = """    if out_cache_loc is None:
        error_msg = (
            f"Prefill out of memory. Try to lower your batch size.\\n"
            f"Try to allocate {extend_num_tokens} tokens.\\n"
            f"{available_and_evictable_str(tree_cache)}"
        )
        logger.error(error_msg)
        if tree_cache is not None:
            tree_cache.pretty_print()
        # Patch 74: admission-time exhaustion is backpressure, not a process
        # kill. The scheduler's prefill admission path catches this and
        # defers/aborts only the affected batch; every other caller still
        # sees a hard RuntimeError subclass.
        raise PrefillAllocExhaustedError(error_msg)
"""

# ---------------------------------------------------------------------------
# managers/scheduler.py
# ---------------------------------------------------------------------------

# 3. The import (anchor is an upstream import line present in every profile).
IMPORT_OLD = """from sglang.srt.mem_cache import kv_cache_builder
"""

IMPORT_NEW = """from sglang.srt.mem_cache import kv_cache_builder
from sglang.srt.mem_cache.allocation import PrefillAllocExhaustedError
"""

# 4. Catch the exhaustion at the prefill admission call site.
WRAP_OLD = """        new_batch.prepare_for_extend()
"""

WRAP_NEW = """        try:
            new_batch.prepare_for_extend()
        except PrefillAllocExhaustedError as e:
            # Patch 74: admission-time paged-token exhaustion. Back out the
            # admitted-but-unlaunched batch instead of crashing the scheduler.
            return self._defer_prefill_alloc_exhausted(
                e, can_run_list, adder, running_batch
            )
"""

# 5. The handler, between get_new_batch_prefill and can_schedule_lora_req.
HANDLER_OLD = """        else:
            new_batch.decoding_reqs = None

        return new_batch, running_batch

    def can_schedule_lora_req(
"""

HANDLER_NEW = """        else:
            new_batch.decoding_reqs = None

        return new_batch, running_batch

    def _defer_prefill_alloc_exhausted(
        self, exc, can_run_list, adder, running_batch
    ):
        \"\"\"Back out an admitted prefill batch whose paged KV alloc failed.

        ``alloc_paged_token_slots_extend`` exhausted the token pool at
        admission time: the batch was never dispatched and holds no KV, and
        the mixed-chunk decode rows are merged only after a successful
        ``prepare_for_extend``, so ``running_batch`` is returned untouched
        and keeps decoding. New requests go back to the waiting queue for a
        later tick (one-tick deferral; like a retracted request they keep
        their radix lock until the request settles). A chunked-prefill
        continuation in the failed batch cannot be re-queued whole, so it is
        aborted through the deferred chunked-abort seam with an explicit OOM
        reason -- patch 69's exact-RID semantics abort only that request. A
        chunk split created by this very tick is simply undone. Everything
        else that raises out of ``prepare_for_extend`` remains a hard error.
        \"\"\"
        chunked = self.chunked_req
        fresh_split = adder.new_chunked_req is not None
        if fresh_split:
            # Undo this tick's fresh chunk split; the request is re-queued
            # whole below. The assert in get_new_batch_prefill guarantees
            # the slot was empty before this tick.
            assert chunked is adder.new_chunked_req
        if chunked is not None:
            # No forward launched for this chunk, so no result processor
            # will consume it: undo this tick's inflight accounting.
            chunked.inflight_middle_chunks -= 1
        aborted = None
        if not fresh_split and chunked is not None and any(
            req is chunked for req in can_run_list
        ):
            # A continuation's partial KV cannot be re-queued; abort it
            # cleanly. abort_request only records the deferred teardown
            # (mid-iteration teardown is unsafe), exactly like a client
            # disconnect, and the exact-RID spec keeps it surgical.
            self.abort_request(
                AbortReq(
                    rid=chunked.rid,
                    exact_rids=[chunked.rid],
                    finished_reason={
                        "type": "abort",
                        "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                        "message": (
                            "Prefill out of memory: the token pool is "
                            "exhausted and this chunked prefill continuation "
                            "could not allocate its next chunk. Please retry."
                        ),
                    },
                )
            )
            aborted = chunked
        if fresh_split:
            self.chunked_req = None
        for req in can_run_list:
            if req is aborted:
                continue
            # Mirror the not-added cleanup in get_new_batch_prefill:
            # init_next_round_input() may stage deferred Mamba COW/clear
            # metadata, and admission may have taken a mamba slot.
            req.kv.mamba_cow_src_index = None
            req.kv.mamba_needs_clear = False
            if req.kv.holds_mamba and not getattr(req, "session", None):
                self.req_to_token_pool.mamba_allocator.free(
                    req.kv.mamba_pool_idx.unsqueeze(-1)
                )
                req.kv.mamba_pool_idx = None
            self._add_request_to_queue(req)
        # Throttle admission exactly like the pin's NO_TOKEN handling.
        if self.enable_hierarchical_cache or self.enable_unified_cache_external_linker:
            running_batch.batch_is_full = len(adder.can_run_list) > 0 or (
                not running_batch.is_empty()
            )
        else:
            running_batch.batch_is_full = True
        logger.error(
            "Prefill allocation deferred under token-pool pressure; "
            f"requeued {len(can_run_list) - (1 if aborted is not None else 0)} "
            f"new request(s), aborted "
            f"{1 if aborted is not None else 0} continuation(s): {exc}"
        )
        return None, running_batch

    def can_schedule_lora_req(
"""


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/sgl-workspace/sglang")
    srt = root / "python/sglang/srt"

    alloc = srt / "mem_cache/allocation.py"
    patch_file(
        alloc,
        (EXC_OLD, EXC_NEW),
        (PAGED_RAISE_OLD, PAGED_RAISE_NEW),
    )
    print("prefill-alloc-backpressure: allocation.py raises PrefillAllocExhaustedError")

    sched = srt / "managers/scheduler.py"
    patch_file(
        sched,
        (IMPORT_OLD, IMPORT_NEW),
        (WRAP_OLD, WRAP_NEW),
        (HANDLER_OLD, HANDLER_NEW),
    )
    print("prefill-alloc-backpressure: scheduler defers an exhausted prefill batch")

    # Sanity: the hard raises must survive untouched.
    text = alloc.read_text()
    assert text.count("PrefillAllocExhaustedError(error_msg)") == 1
    # The non-paged twin (also used by decode) keeps the anonymous hard raise.
    assert 'raise RuntimeError(error_msg)' in text
    # Request-slot exhaustion stays fail-loud.
    assert "alloc_req_slots runs out of memory" in text
    stext = sched.read_text()
    assert stext.count("except PrefillAllocExhaustedError as e:") == 1
    # No bare/broad except at the admission site.
    assert "except RuntimeError" not in stext.split("_defer_prefill_alloc_exhausted")[0][-4000:]
    print("prefill-alloc-backpressure: hard-error paths preserved")


if __name__ == "__main__":
    main()
