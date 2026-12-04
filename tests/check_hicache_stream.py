#!/usr/bin/env python3
"""Focused CPU checks for the trial-only streamed HiCache windows (patch 67).

Run against a patched SGLang tree without a GPU or the image:

    python3 tests/check_hicache_stream.py /sgl-workspace/sglang

Reuses the fakes and the real ``HiCacheFile`` backend from
``check_hicache_disk.py``; every payload byte still crosses a real file.  The
prefetch buffer is a synchronous stand-in for the controller's IO thread: it
performs the same per-window reads and ack bookkeeping the pin's worker does.

Covered here (VAL-STREAM-003 / VAL-STREAM-004):

  * write: a three-page intent against a one-page arena streams through three
    page-aligned D2H/storage windows, publishes each pool only at its own
    storage ack (recurrent state only with the tail), releases the source pin
    once and produces byte-identical files to the single-window write;
  * restore: a three-page hit against a one-page arena restores three KV
    windows plus their QSA/draft sidecars and one recurrent state, submits
    each window's H2D while the request is still queued on its prefetch,
    publishes with one insert after the last window copy and credits only at
    the final fill ack;
  * budget: the aggregate limit counts every unique host backing (idle,
    auxiliary, recurrent), refuses over-budget backing and leases, and the
    high-water readback tracks both directions;
  * incomplete write: a final storage batch the backend did not store keeps
    that window's KV belief and the recurrent state unpublished, leaves the
    earlier windows published, and frees staging, pin and lease;
  * short page write: a segmented page write that returns a short positive
    count completes with the unwritten tail (the file is byte-exact and only
    each remaining slice is passed to ``write``), while zero progress, an
    invalid count or an I/O error fails before the rename, leaving no page,
    metadata or temp file and releasing only that page's reservation; a
    retry then stores the page; a short write of a required page in the
    compound tail window publishes neither that window's KV belief nor the
    recurrent state, and a retry stores the whole span;
  * short write arena: a window whose staging is still held defers with its
    group, queue head and source pin intact, holds no lease, and stores every
    window once the arena frees;
  * missing component: a deleted sidecar file fails the restore at that
    window, publishes and credits nothing, drains every lease and slot, and
    the same slots restore successfully on retry;
  * missing recurrent file: the compound restore fails ``aux_missing`` with no
    KV-only false hit, everything drains, and the retry restores KV and the
    recurrent slot together;
  * failed transfer: a partial window (one of two pages short) aborts the
    same way, drains before reuse and recomputes, then succeeds on retry;
  * short arena: the next window defers without settling the request, holds no
    lease, and the next tick restarts exactly that window;
  * abort: a window read in flight when the request is revoked frees its
    device windows and leases, publishes nothing, and the late ack drains the
    window exactly once;
  * H2D abort: a window whose fill copy is still outstanding when the request
    is revoked keeps its host source, device destination/sidecars and leases
    until the late fill ack, which drains them exactly once and never
    launches, stages, publishes or credits the aborted restore (nonfinal and
    final windows);
  * readback: the trial scheduler stats carry the budget snapshot into the
    Prometheus gauges and stay zero without a buffer-mode pipeline.
"""

from __future__ import annotations

import builtins
import contextlib
import dataclasses
import os
import sys
import types
from array import array
from pathlib import Path
from typing import NamedTuple, Optional

import torch

import check_hicache_disk as base
from check_hicache_disk import (
    ComponentType,
    PAGE_SIZE,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    RadixKey,
    check,
)

NUM_TOKENS = base.NUM_TOKENS
NUM_PAGES = NUM_TOKENS // PAGE_SIZE
HASHES = list(base.HASHES)
NODE_ID = base.NODE_ID
SOURCE_MAMBA_SLOT = base.SOURCE_MAMBA_SLOT
PAGE_BYTES = PAGE_SIZE * 4
MAMBA_SLOT_BYTES = 8


class _OngoingPrefetch(NamedTuple):
    last_host_node_id: int
    prefetch_key: object
    host_indices: object
    operation: object
    anchor_lock_params: object
    comp_xfers: dict


class WindowIO:
    """Synchronous stand-in for the controller's prefetch IO worker.

    Performs the same per-window reads the pin's worker does: KV plus
    KV-derived sidecars always, trailing auxiliary pools (recurrent/SWA) only
    after the KV window fully arrived, and writes the same ack fields.
    """

    def __init__(self, env):
        self.env = env
        self.ops = []
        self.fail: set[tuple[PoolName, str]] = set()

    def put(self, operation):
        self.ops.append(operation)
        transfers = [
            PoolTransfer(
                name=PoolName.KV,
                host_indices=operation.host_indices,
                keys=list(operation.hash_value),
            )
        ]
        for transfer in operation.pool_transfers or ():
            if transfer.indices_from_pool == PoolName.KV:
                transfers.append(
                    PoolTransfer(
                        name=transfer.name,
                        host_indices=operation.host_indices,
                        keys=list(operation.hash_value),
                        hit_policy=transfer.hit_policy,
                        indices_from_pool=PoolName.KV,
                    )
                )
            else:
                keys = (
                    list(operation.hash_value[-len(transfer.keys or ()) :])
                    if transfer.keys
                    else None
                )
                transfers.append(
                    PoolTransfer(
                        name=transfer.name,
                        host_indices=transfer.host_indices,
                        keys=keys,
                        hit_policy=transfer.hit_policy,
                    )
                )
        results = self.env.backend.batch_get_v2(transfers)
        for transfer in transfers:
            if not self.fail:
                continue
            flags = results.get(transfer.name, [])
            for index, key in enumerate(transfer.keys or ()):
                if (transfer.name, key) in self.fail and index < len(flags):
                    flags[index] = False
        kv_pages = sum(1 for ok in results.get(PoolName.KV, ()) if ok)
        clamped = kv_pages
        for transfer in transfers[1:]:
            if transfer.indices_from_pool == PoolName.KV:
                clamped = min(
                    clamped, sum(1 for ok in results.get(transfer.name, ()) if ok)
                )
        operation.completed_tokens = clamped * PAGE_SIZE
        operation.pool_transfers_done = True
        operation.pool_storage_result.extra_pool_hit_pages = {
            transfer.name: sum(1 for ok in results.get(transfer.name, ()) if ok)
            for transfer in transfers[1:]
        }
        self.env.controller.events.append(("fetch", len(operation.hash_value), clamped))
        # Mirrors the ACK drain: the read is complete, the state machine
        # validates it on the next progress tick.
        self.env.pipeline.note_stream_window_ack(operation.handle)
        # Mirrors the ACK drain's untransferred-tail guard: whatever the read
        # did not fill is released here, so the state machine only ever frees
        # the fetched prefix of a failed window (exactly once).
        if (
            getattr(operation, "ack_releases_incomplete_host_indices", False)
            and operation.host_indices is not None
        ):
            tail = operation.host_indices[operation.completed_tokens :]
            if tail.numel():
                self.env.controller.append_host_mem_release(host_indices=tail)
        return operation


def _mamba_transfer():
    return PoolTransfer(
        name=PoolName.MAMBA,
        keys=["__placeholder__"],
        hit_policy=PoolHitPolicy.TRAILING_PAGES,
    )


def _sidecar_transfers():
    return [
        PoolTransfer(
            name=name,
            keys=["__placeholder__"],
            hit_policy=PoolHitPolicy.ALL_PAGES,
            indices_from_pool=PoolName.KV,
        )
        for name in (PoolName.INDEXER, PoolName.DRAFT, PoolName.DRAFT_INDEXER)
    ]


def _restore_operation(handle, mamba):
    transfers = [mamba] + _sidecar_transfers()
    operation = base._StubPrefetchOperation(
        handle,
        [0] * NUM_TOKENS,
        None,
        prefix_keys=None,
        pool_transfers=transfers,
        assume_stored=True,
    )
    operation.id = 42
    operation.hash_value = list(HASHES)
    operation.all_hash_values = list(HASHES)
    operation.storage_hit_count = NUM_TOKENS
    operation.stats_requested_tokens = NUM_TOKENS
    operation.storage_start = 0
    return operation, transfers


def _restore_info(handle, operation, mamba):
    return _OngoingPrefetch(
        last_host_node_id=0,
        prefetch_key=RadixKey(list(range(NUM_TOKENS)), cache_salt=None),
        host_indices=None,
        operation=operation,
        anchor_lock_params=None,
        comp_xfers={ComponentType.MAMBA: [mamba]},
    )


def _wire_stream_env(env):
    """Point the pipeline at the synchronous window IO and canonical match."""
    io = WindowIO(env)
    env.controller.prefetch_buffer = io
    env.cache.events = env.controller.events
    original_insert = env.cache.insert

    def insert(params):
        result = original_insert(params)
        env.cache.canonical = params.value.clone()
        return result

    env.cache.insert = insert
    env.cache.match_prefix = lambda params: types.SimpleNamespace(
        device_indices=env.cache.canonical,
        last_device_node=1,
    )
    env.cache.canonical = torch.empty(0, dtype=torch.int64)
    return io


def write_stream(env, publish_log=None):
    """Drive one streamed backup to completion, recording each publication."""
    pipeline = env.pipeline
    beliefs = env.cache.storage_existence_cache
    pipeline.enqueue_backup_intent(NODE_ID)
    for _ in range(64):
        pipeline.flush_pending_writes()
        while pipeline.ongoing_write_through:
            ack = next(iter(pipeline.ongoing_write_through))
            pipeline.finish_backup_ack(ack)
        if pipeline.ongoing_backup:
            op = next(iter(pipeline.ongoing_backup))
            pipeline.finish_storage_write_ack(
                op, env.controller.storage_completed.get(op)
            )
            if publish_log is not None:
                publish_log.append(
                    (
                        beliefs.covers_all(PoolName.KV, HASHES[:1], extra_cover=()),
                        beliefs.covers_all(PoolName.KV, HASHES[1:2], extra_cover=()),
                        beliefs.covers_all(PoolName.KV, HASHES[2:], extra_cover=()),
                        beliefs.covers_all(
                            PoolName.MAMBA, [HASHES[-1]], extra_cover=()
                        ),
                    )
                )
            continue
        if not pipeline.streamed_backups:
            break
    else:
        raise AssertionError("streamed write did not drain")


def drive_restore(env, req, operation, info):
    pipeline = env.pipeline
    handle = req.cache_request_handle
    env.cache.ongoing_prefetch[handle] = info
    pipeline._prefetch_prefix_ctx[handle] = ([], None, None)
    pipeline.try_lock_anchor(handle, NUM_TOKENS)
    submitted = pipeline.start_streamed_restore(handle, info, operation, NUM_TOKENS)
    for _ in range(64):
        if pipeline.check_streamed_restore(handle):
            break
        for ack in list(pipeline._stream_load_acks):
            pipeline.try_finish_load_back(ack)
    else:
        raise AssertionError("streamed restore did not settle")
    return submitted


def drive_to_h2d(env, req, operation, info, drained):
    """Settle `drained` window copies, leaving the next fill ack outstanding."""
    pipeline = env.pipeline
    handle = req.cache_request_handle
    env.cache.ongoing_prefetch[handle] = info
    pipeline._prefetch_prefix_ctx[handle] = ([], None, None)
    pipeline.try_lock_anchor(handle, NUM_TOKENS)
    submitted = pipeline.start_streamed_restore(handle, info, operation, NUM_TOKENS)
    assert submitted is True
    completed = 0
    for _ in range(64):
        state = pipeline.streamed_restores[handle]
        if state.phase == "load":
            if completed == drained:
                return state
            assert pipeline.try_finish_load_back(state.load_ack) is True
            completed += 1
            continue
        pipeline.check_streamed_restore(handle)
    raise AssertionError("streamed restore never reached the requested H2D")


def finish_stream(env, req):
    """Plan, load back and drain the final fill ack; returns the plan."""
    pipeline = env.pipeline
    planned = pipeline.prepare_staged_prefetch(req)
    plan = req.staged_prefetch_plan
    loaded = pipeline.init_load_back(
        base.base.InitLoadBackParams(
            best_match_node=0, host_hit_length=req.host_hit_length, req=req
        )
    )
    for ack in list(pipeline.ongoing_buffer_load_back):
        pipeline.try_finish_load_back(ack)
    return planned, plan, loaded


def test_windowed_write() -> None:
    print("streamed write (intent larger than the arena):")
    env = base.make_pipeline(kv_pages=1)
    publish_log = []
    write_stream(env, publish_log)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    kv_host = env.pools[PoolName.KV].host_pool

    check(
        "one D2H window per page",
        [len(host) for host, _ in env.controller.write_ops] == [PAGE_SIZE] * NUM_PAGES,
        str([len(host) for host, _ in env.controller.write_ops]),
    )
    check(
        "one storage window per page",
        [entry[0][0].keys for entry in env.controller.storage_ops.values()]
        == [[h] for h in HASHES],
        str([entry[0][0].keys for entry in env.controller.storage_ops.values()]),
    )
    check(
        "each window publishes only its own KV page",
        len(publish_log) == NUM_PAGES
        and all(
            publish_log[index][index]
            and (index == 0 or not publish_log[index - 1][index])
            for index in range(NUM_PAGES)
        ),
        str(publish_log),
    )
    check(
        "recurrent state publishes only with the tail window",
        [entry[3] for entry in publish_log] == [False, False, True],
        str([entry[3] for entry in publish_log]),
    )
    beliefs = env.cache.storage_existence_cache
    check(
        "all-page beliefs after the last window",
        beliefs.covers_all(PoolName.KV, HASHES, extra_cover=())
        and beliefs.covers_all(PoolName.MAMBA, [HASHES[-1]], extra_cover=())
        and all(
            beliefs.covers_all(pool, HASHES, extra_cover=())
            for pool in (
                PoolName.INDEXER,
                PoolName.DRAFT,
                PoolName.DRAFT_INDEXER,
            )
        ),
    )
    check(
        "three write windows counted",
        budget.windows_write == NUM_PAGES,
        f"windows={budget.windows_write}",
    )
    check(
        "one arena page leased at a time",
        budget.peak_leased_bytes == PAGE_BYTES and budget.leased_bytes == 0,
        f"peak={budget.peak_leased_bytes} leased={budget.leased_bytes}",
    )
    check(
        "arena staging fully freed",
        kv_host.available_size() == kv_host.size,
        f"free={kv_host.available_size()}",
    )
    check(
        "source pinned once for the whole chain",
        env.cache.inc_lock_calls == 1 and env.cache.dec_lock_calls == 1,
        f"inc={env.cache.inc_lock_calls} dec={env.cache.dec_lock_calls}",
    )
    check(
        "stream group drained",
        not pipeline.streamed_backups
        and not pipeline.inflight_backup_node_ids
        and pipeline.write_staged_tokens_ == 0,
    )

    single = base.make_pipeline(kv_pages=16)
    base.write_node(single)
    names = sorted(os.listdir(env.backend_dir))
    check(
        "windowed and single writes produce the same file set",
        names == sorted(os.listdir(single.backend_dir)),
        f"{names} vs {sorted(os.listdir(single.backend_dir))}",
    )
    check(
        "windowed and single writes produce identical bytes",
        all(
            (Path(env.backend_dir) / name).read_bytes()
            == (Path(single.backend_dir) / name).read_bytes()
            for name in names
        ),
    )


def test_deferred_write_window() -> None:
    print("streamed write with the arena held by another transfer:")
    env = base.make_pipeline(kv_pages=1)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    kv_host = env.pools[PoolName.KV].host_pool
    pipeline.enqueue_backup_intent(NODE_ID)
    intent = pipeline.pending_write_queue[0]
    # Everything this window would stage is already held: the launch must
    # yield the head instead of dropping a span that can still be stored.
    held = kv_host.alloc(PAGE_SIZE)
    pipeline.flush_pending_writes()
    check(
        "a short arena defers the write instead of aborting the group",
        list(pipeline.streamed_backups) == [NODE_ID]
        and list(pipeline.pending_write_queue) == [intent]
        and not pipeline.ongoing_write_through
        and not pipeline.ongoing_backup,
        f"groups={list(pipeline.streamed_backups)}",
    )
    check(
        "the deferred write holds no lease or staging",
        budget.leased_bytes == 0 and pipeline.write_staged_tokens_ == 0,
        f"leased={budget.leased_bytes} staged={pipeline.write_staged_tokens_}",
    )
    check(
        "the deferred write keeps its source pin",
        env.cache.inc_lock_calls == 1 and env.cache.dec_lock_calls == 0,
        f"inc={env.cache.inc_lock_calls} dec={env.cache.dec_lock_calls}",
    )
    kv_host.free(held)
    for _ in range(64):
        pipeline.flush_pending_writes()
        while pipeline.ongoing_write_through:
            ack = next(iter(pipeline.ongoing_write_through))
            pipeline.finish_backup_ack(ack)
        if pipeline.ongoing_backup:
            op = next(iter(pipeline.ongoing_backup))
            pipeline.finish_storage_write_ack(
                op, env.controller.storage_completed.get(op)
            )
            continue
        if not pipeline.streamed_backups:
            break
    else:
        raise AssertionError("deferred streamed write did not drain")
    check(
        "the deferred write stores every window after the arena frees",
        len(env.controller.storage_ops) == NUM_PAGES
        and budget.windows_write == NUM_PAGES
        and not pipeline.pending_write_queue
        and pipeline.write_staged_tokens_ == 0,
        f"windows={budget.windows_write}",
    )
    check(
        "the resumed chain writes the span once, not twice",
        [entry[0][0].keys for entry in env.controller.storage_ops.values()]
        == [[h] for h in HASHES]
        and pipeline.write_backlog_tokens_ == 0,
        f"storage={len(env.controller.storage_ops)}"
        f" backlog={pipeline.write_backlog_tokens_}",
    )
    check(
        "the deferred write releases staging, pin and lease once",
        kv_host.available_size() == kv_host.size
        and budget.leased_bytes == 0
        and env.cache.inc_lock_calls == 1
        and env.cache.dec_lock_calls == 1,
        f"free={kv_host.available_size()}",
    )


def _stream_env(kv_pages=1):
    env = base.make_pipeline(kv_pages=kv_pages)
    io = _wire_stream_env(env)
    write_stream(env)
    return env, io


def _restore_req():
    req = base.FakeReq()
    req.kv.holds_mamba = False
    return req


def test_stalled_window_retry() -> None:
    print("streamed write whose second window could not stage at the ack:")
    env = base.make_pipeline(kv_pages=1)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    beliefs = env.cache.storage_existence_cache
    kv_host = env.pools[PoolName.KV].host_pool
    pipeline.enqueue_backup_intent(NODE_ID)
    pipeline.flush_pending_writes()
    window_lease = budget.leased_bytes
    ack = next(iter(pipeline.ongoing_write_through))
    pipeline.finish_backup_ack(ack)
    operation = next(iter(pipeline.ongoing_backup))
    # The arena is busy when the first window's storage acks, which is the
    # only place the second window can be launched from. Nothing is left in
    # the flush queue, so the group has no retry unless the gate resumes it.
    device_write = env.controller.write
    env.controller.write = lambda *a, **kw: None
    pipeline.finish_storage_write_ack(
        operation, env.controller.storage_completed.get(operation)
    )
    env.controller.write = device_write
    check(
        "a window that cannot stage at the ack keeps its group and pin",
        list(pipeline.streamed_backups) == [NODE_ID]
        and pipeline.streamed_backups[NODE_ID].batch is None
        and not pipeline.ongoing_write_through
        and not pipeline.ongoing_backup
        and budget.leased_bytes == 0
        and pipeline.write_staged_tokens_ == 0
        and env.cache.inc_lock_calls == 1
        and env.cache.dec_lock_calls == 0,
        f"groups={list(pipeline.streamed_backups)}"
        f" batch={pipeline.streamed_backups[NODE_ID].batch}"
        f" leased={budget.leased_bytes}",
    )
    check(
        "the stalled window is out of the flush queue",
        not pipeline.pending_write_queue,
        str(list(pipeline.pending_write_queue)),
    )
    pipeline.flush_pending_writes()
    check(
        "the gate resumes the stalled window on its own",
        pipeline.streamed_backups[NODE_ID].batch is not None
        and len(pipeline.ongoing_write_through) == 1
        and window_lease > 0
        and budget.leased_bytes == window_lease,
        f"batch={pipeline.streamed_backups[NODE_ID].batch}"
        f" leased={budget.leased_bytes}",
    )
    for _ in range(64):
        pipeline.flush_pending_writes()
        while pipeline.ongoing_write_through:
            ack = next(iter(pipeline.ongoing_write_through))
            pipeline.finish_backup_ack(ack)
        if pipeline.ongoing_backup:
            op = next(iter(pipeline.ongoing_backup))
            pipeline.finish_storage_write_ack(
                op, env.controller.storage_completed.get(op)
            )
            continue
        if not pipeline.streamed_backups:
            break
    else:
        raise AssertionError("the stalled streamed write never resumed")
    check(
        "the retried chain stores every remaining window",
        len(env.controller.storage_ops) == NUM_PAGES
        and budget.windows_write == NUM_PAGES
        and pipeline.write_staged_tokens_ == 0
        and not pipeline.pending_write_queue
        and not pipeline.streamed_backups
        and not pipeline.inflight_backup_node_ids,
        f"storage={len(env.controller.storage_ops)}"
        f" windows={budget.windows_write}",
    )
    check(
        "the retried chain publishes the full span and the tail recurrent",
        beliefs.covers_all(PoolName.KV, HASHES, extra_cover=())
        and beliefs.covers_all(PoolName.MAMBA, [HASHES[-1]], extra_cover=()),
    )
    check(
        "the retried chain frees staging, lease and the single source pin",
        kv_host.available_size() == kv_host.size
        and budget.leased_bytes == 0
        and env.cache.inc_lock_calls == 1
        and env.cache.dec_lock_calls == 1,
        f"free={kv_host.available_size()} leased={budget.leased_bytes}",
    )
    check(
        "the retry is wired into the flush gate",
        "if self.streamed_backups:\n"
        "            self._resume_stalled_streamed_backups()\n"
        "        if not self.pending_write_queue:"
        in (base.ROOT / "srt/mem_cache/buffer_mode/pipeline.py").read_text(),
    )


def test_duplicate_intent_dropped() -> None:
    print("a second intent for a node whose chain is already running:")
    env = base.make_pipeline(kv_pages=1)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    beliefs = env.cache.storage_existence_cache
    pipeline.enqueue_backup_intent(NODE_ID)
    pipeline.inflight_backup_node_ids.discard(NODE_ID)
    pipeline.enqueue_backup_intent(NODE_ID)
    check(
        "both hits for the node are queued",
        len(pipeline.pending_write_queue) == 2
        and pipeline.write_backlog_tokens_ == 2 * NUM_PAGES * PAGE_SIZE,
        f"queue={len(pipeline.pending_write_queue)}"
        f" backlog={pipeline.write_backlog_tokens_}",
    )
    for _ in range(64):
        pipeline.flush_pending_writes()
        while pipeline.ongoing_write_through:
            ack = next(iter(pipeline.ongoing_write_through))
            pipeline.finish_backup_ack(ack)
        if pipeline.ongoing_backup:
            op = next(iter(pipeline.ongoing_backup))
            pipeline.finish_storage_write_ack(
                op, env.controller.storage_completed.get(op)
            )
            continue
        if not pipeline.streamed_backups and not pipeline.pending_write_queue:
            break
    else:
        raise AssertionError("the duplicate-intent write never drained")
    check(
        "the duplicate intent is dropped, not written twice",
        [entry[0][0].keys for entry in env.controller.storage_ops.values()]
        == [[h] for h in HASHES]
        and budget.windows_write == NUM_PAGES
        and not pipeline.pending_write_queue
        and not pipeline.streamed_backups,
        f"storage={len(env.controller.storage_ops)}"
        f" windows={budget.windows_write}"
        f" queue={len(pipeline.pending_write_queue)}",
    )
    check(
        "both hits' backlog shares are released",
        pipeline.write_backlog_tokens_ == 0
        and pipeline.write_staged_tokens_ == 0
        and not pipeline.inflight_backup_node_ids,
        f"backlog={pipeline.write_backlog_tokens_}",
    )
    check(
        "the span and its tail recurrent state are stored once",
        beliefs.covers_all(PoolName.KV, HASHES, extra_cover=())
        and beliefs.covers_all(PoolName.MAMBA, [HASHES[-1]], extra_cover=()),
    )


def test_failed_write_batch() -> None:
    print("streamed write with an incomplete final storage batch:")
    env = base.make_pipeline(kv_pages=1)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    beliefs = env.cache.storage_existence_cache
    kv_host = env.pools[PoolName.KV].host_pool
    pipeline.enqueue_backup_intent(NODE_ID)
    batches = 0
    for _ in range(64):
        pipeline.flush_pending_writes()
        while pipeline.ongoing_write_through:
            ack = next(iter(pipeline.ongoing_write_through))
            pipeline.finish_backup_ack(ack)
        if pipeline.ongoing_backup:
            operation = next(iter(pipeline.ongoing_backup))
            completed = env.controller.storage_completed.get(operation)
            if batches == NUM_PAGES - 1:
                # The backend stored nothing of the tail batch.
                completed = 0
            pipeline.finish_storage_write_ack(operation, completed)
            batches += 1
            continue
        if not pipeline.streamed_backups:
            break
    else:
        raise AssertionError("streamed write did not drain")
    check(
        "every window still reached the store",
        batches == NUM_PAGES and len(env.controller.storage_ops) == NUM_PAGES,
        f"batches={batches}",
    )
    check(
        "the incomplete tail window publishes no KV belief",
        not beliefs.covers_all(PoolName.KV, HASHES[-1:], extra_cover=()),
    )
    check(
        "the recurrent state is never published alone",
        not beliefs.covers_all(PoolName.MAMBA, HASHES[-1:], extra_cover=()),
    )
    check(
        "the completed windows stay published",
        all(
            beliefs.covers_all(PoolName.KV, [digest], extra_cover=())
            for digest in HASHES[:-1]
        ),
    )
    check(
        "the group frees its staging, pin and lease",
        not pipeline.streamed_backups
        and not pipeline.ongoing_backup
        and kv_host.available_size() == kv_host.size
        and budget.leased_bytes == 0,
    )
    check(
        "only the completed windows are counted",
        budget.windows_write == NUM_PAGES - 1,
        f"windows={budget.windows_write}",
    )


def test_windowed_restore() -> None:
    print("streamed restore (hit larger than the arena):")
    env, io = _stream_env()
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    req = _restore_req()
    handle = req.cache_request_handle
    op, _ = _restore_operation(handle, _mamba_transfer())
    info = _restore_info(handle, op, op.pool_transfers[0])
    kicks = []
    # The scheduler only kicks H2D when it forms a batch; a request still
    # queued on its own prefetch must submit each window itself.
    env.cache.ready_to_load_host_cache = lambda: kicks.append(1)
    submitted = drive_restore(env, req, op, info)
    check("streamed restore submitted", submitted is True)
    check(
        "every window's H2D is submitted while the request is still queued",
        len(kicks) == NUM_PAGES,
        f"kicks={len(kicks)}",
    )
    check(
        "one fetch per window",
        len(io.ops) == NUM_PAGES,
        f"fetches={len(io.ops)}",
    )
    check(
        "window fetches cover one page each",
        [len(window_op.hash_value) for window_op in io.ops] == [1, 1, 1],
    )
    check(
        "three KV window loads plus the final auxiliary copy",
        sum(1 for host, _, _ in env.controller.load_ops if len(host) > 0) == NUM_PAGES,
        str([len(host) for host, _, _ in env.controller.load_ops]),
    )
    check(
        "all windows device-resident before the plan",
        pipeline.staged_prefetches.get(handle) is not None
        and pipeline.staged_prefetches[handle].device_indices.numel() == NUM_TOKENS,
    )
    check(
        "no credit before the final copy",
        env.cache.finished_prefetches == [] and "insert" not in [
            event[0] for event in env.controller.events
        ],
    )
    planned, plan, loaded = finish_stream(env, req)
    check("staged plan built", planned and plan is not None)
    check(
        "plan carries the full span and the recurrent slot",
        plan is not None
        and plan.full_tokens == NUM_TOKENS
        and plan.mamba_slots == 1,
    )
    check(
        "restore returns the committed span",
        loaded is not None and len(loaded[0]) == NUM_TOKENS,
    )
    check(
        "published once after the last copy",
        [event[0] for event in env.controller.events].count("insert") == 1
        and env.controller.events.index(("load", 0)) < env.controller.events.index(
            ("insert", NUM_TOKENS)
        ),
        str(env.controller.events),
    )
    check(
        "credited only after the final fill ack",
        env.cache.finished_prefetches == [("r1", NUM_TOKENS, None)],
        str(env.cache.finished_prefetches),
    )
    inserted = env.cache.inserted[-1]
    kv_device = env.devices[PoolName.KV]
    source = torch.tensor(
        [
            [row % 251] * 4
            for row in range(NUM_TOKENS)
        ],
        dtype=torch.uint8,
    )
    check(
        "every KV page restored from its own window file",
        torch.equal(kv_device.data[inserted.value], source),
        str(kv_device.data[inserted.value].tolist()[:4]),
    )
    indexer = env.devices[PoolName.INDEXER]
    expected_indexer = torch.tensor(
        [101 + page for page in range(NUM_PAGES)], dtype=torch.uint8
    )
    check(
        "QSA indexer pages restore per window",
        all(
            int(
                indexer.data[
                    int(inserted.value[page * PAGE_SIZE]) // PAGE_SIZE
                ][0]
            )
            == int(expected_indexer[page])
            for page in range(NUM_PAGES)
        ),
        str(
            [
                int(
                    indexer.data[
                        int(inserted.value[page * PAGE_SIZE]) // PAGE_SIZE
                    ][0]
                )
                for page in range(NUM_PAGES)
            ]
        ),
    )
    check(
        "recurrent state restored from its tail file",
        inserted.mamba_value is not None
        and int(env.devices[PoolName.MAMBA].data[int(inserted.mamba_value[0])][0])
        == (31 + SOURCE_MAMBA_SLOT) & 0xFF,
        str(inserted.mamba_value),
    )
    check("request state slot bound", req.kv.mamba_pool_idx is not None)
    check(
        "three read windows counted",
        budget.windows_read == NUM_PAGES,
        f"windows={budget.windows_read}",
    )
    check(
        "arena pages and the auxiliary slot leased at the high-water mark",
        budget.peak_leased_bytes == PAGE_BYTES + MAMBA_SLOT_BYTES,
        f"peak={budget.peak_leased_bytes}",
    )
    check(
        "every lease and staging slot drained",
        budget.leased_bytes == 0
        and env.pools[PoolName.KV].host_pool.available_size()
        == env.pools[PoolName.KV].host_pool.size
        and env.pools[PoolName.MAMBA].host_pool.available_size()
        == env.pools[PoolName.MAMBA].host_pool.size,
    )
    check(
        "no streamed state left behind",
        not pipeline.streamed_restores
        and not pipeline._stream_load_acks
        and not pipeline.staged_prefetches
        and not pipeline.ongoing_buffer_load_back,
    )


def test_budget_accounting() -> None:
    print("aggregate staging budget:")
    env, _ = _stream_env()
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    pools = env.pools
    expected_backing = sum(
        entry.host_pool.size * entry.host_pool.size_per_token
        for entry in pools.values()
    )
    check(
        "backing counts every unique pool, idle and recurrent included",
        budget.backing_bytes == expected_backing
        and set(budget.snapshot()["pools"]) == {name.value for name in pools},
        f"backing={budget.backing_bytes} expected={expected_backing}",
    )
    check(
        "the recurrent pool is part of the backing",
        budget.snapshot()["pools"][PoolName.MAMBA.value]
        == pools[PoolName.MAMBA].host_pool.size
        * pools[PoolName.MAMBA].host_pool.size_per_token,
    )
    check("no limit is a pass-through", budget.limit_bytes == 0)
    check(
        "a lease records its high-water mark",
        budget.lease(PAGE_BYTES, "write")
        and budget.snapshot()["high_water_bytes"] == PAGE_BYTES,
    )
    budget.release(PAGE_BYTES)
    check("release drains the lease", budget.leased_bytes == 0)

    over = base.pipe_mod.BufferStagingBudget(
        limit_bytes=PAGE_BYTES, kv_page_bytes=PAGE_BYTES
    )
    over.register(PoolName.KV, pools[PoolName.KV].host_pool)
    check(
        "an over-budget lease is refused",
        not over.lease(PAGE_BYTES * 2, "read") and over.refusals == 1,
    )
    old_env = os.environ.get(base.pipe_mod.HICACHE_STAGING_BUDGET_ENV)
    os.environ[base.pipe_mod.HICACHE_STAGING_BUDGET_ENV] = "64"
    try:
        raised = False
        try:
            pipeline._build_staging_budget()
        except base.pipe_mod.BufferStagingBudgetExceeded:
            raised = True
        check("over-budget backing refuses to start", raised)
    finally:
        if old_env is None:
            os.environ.pop(base.pipe_mod.HICACHE_STAGING_BUDGET_ENV, None)
        else:
            os.environ[base.pipe_mod.HICACHE_STAGING_BUDGET_ENV] = old_env

    # An exhausted budget refuses a new window rather than over-allocating:
    # the write intent below is the ordinary three-page stream, so a full
    # lease must make the planner drop it.
    pipeline.staging_budget = base.pipe_mod.BufferStagingBudget(
        limit_bytes=budget.backing_bytes, kv_page_bytes=PAGE_BYTES
    )
    pipeline.staging_budget.register(
        PoolName.KV, pools[PoolName.KV].host_pool
    )
    pipeline.staging_budget.lease(budget.backing_bytes, "write")
    before = len(env.controller.write_ops)
    pipeline.enqueue_backup_intent(NODE_ID)
    pipeline.flush_pending_writes()
    check(
        "an exhausted budget drops the write instead of over-allocating",
        not pipeline.pending_write_queue
        and not pipeline.streamed_backups
        and len(env.controller.write_ops) == before,
    )


def test_deferred_window() -> None:
    print("streamed restore with the next window's staging short:")
    env, io = _stream_env(kv_pages=1)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    kv_host = env.pools[PoolName.KV].host_pool
    req = _restore_req()
    handle = req.cache_request_handle
    operation, _ = _restore_operation(handle, _mamba_transfer())
    info = _restore_info(handle, operation, operation.pool_transfers[0])
    env.cache.ongoing_prefetch[handle] = info
    pipeline._prefetch_prefix_ctx[handle] = ([], None, None)
    pipeline.try_lock_anchor(handle, NUM_TOKENS)
    submitted = pipeline.start_streamed_restore(
        handle, info, operation, NUM_TOKENS
    )
    check("the first window fetched", submitted is True and len(io.ops) == 1)
    check(
        "the first window is validated and queued",
        pipeline.check_streamed_restore(handle) is False
        and len(pipeline._stream_load_acks) == 1,
    )

    # The arena is short while the first window's fill ack frees its staging.
    real_alloc = kv_host.alloc
    kv_host.alloc = lambda n: None
    progressed = False
    for ack in list(pipeline._stream_load_acks):
        progressed = pipeline.try_finish_load_back(ack)
    state = pipeline.streamed_restores.get(handle)
    check(
        # Patch 73: the fill ack itself was consumed, so the verdict is True
        # even though the next window deferred -- the old False verdict made
        # loading_check pop ongoing_load_back[synthetic_id] and KeyError.
        "a short arena defers the next window instead of settling",
        progressed is True and state is not None and state.deferred,
        f"progressed={progressed}",
    )
    check(
        "the deferred window holds no lease or fetch",
        budget.leased_bytes == 0 and len(io.ops) == 1,
        f"lease={budget.leased_bytes} fetches={len(io.ops)}",
    )
    check(
        "nothing is published or credited while deferred",
        not env.cache.inserted and not env.cache.finished_prefetches,
    )

    # Staging frees up: the next tick retries the window and the stream runs on.
    kv_host.alloc = real_alloc
    settled = False
    for _ in range(64):
        settled = pipeline.check_streamed_restore(handle)
        for ack in list(pipeline._stream_load_acks):
            pipeline.try_finish_load_back(ack)
        if settled:
            break
    check(
        "the deferred windows still restore the whole span",
        settled
        and pipeline.staged_prefetches.get(handle) is not None
        and pipeline.staged_prefetches[handle].device_indices.numel() == NUM_TOKENS,
    )
    check(
        "the deferral restarted exactly the missing window",
        len(io.ops) == NUM_PAGES,
        f"fetches={len(io.ops)}",
    )
    planned, plan, loaded = finish_stream(env, req)
    check(
        "the deferred restore credits once after the final copy",
        planned
        and plan is not None
        and loaded is not None
        and env.cache.finished_prefetches[-1] == ("r1", NUM_TOKENS, None),
        str(env.cache.finished_prefetches[-1:]),
    )
    check(
        "only the three completed windows are counted",
        budget.windows_read == NUM_PAGES,
        f"windows={budget.windows_read}",
    )


def test_missing_component() -> None:
    print("streamed restore with a missing required component:")
    env, io = _stream_env()
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    missing = Path(env.backend_dir) / "h2.indexer_trial_0_1.bin"
    backup = missing.read_bytes()
    missing.unlink()

    req = _restore_req()
    handle = req.cache_request_handle
    op, _ = _restore_operation(handle, _mamba_transfer())
    info = _restore_info(handle, op, op.pool_transfers[0])
    drive_restore(env, req, op, info)
    check("no staged hold after the fault", handle not in pipeline.staged_prefetches)
    check("nothing published", not env.cache.inserted)
    check("nothing credited", env.cache.finished_prefetches[-1][1] == 0)
    check(
        "every fetched window drained",
        not pipeline.streamed_restores
        and not pipeline._stream_load_acks
        and budget.leased_bytes == 0,
    )
    check(
        "host staging drained before reuse",
        env.pools[PoolName.KV].host_pool.available_size()
        == env.pools[PoolName.KV].host_pool.size
        and env.pools[PoolName.MAMBA].host_pool.available_size()
        == env.pools[PoolName.MAMBA].host_pool.size,
    )
    check(
        "partially arrived device windows were freed",
        len(env.devices[PoolName.KV].free)
        == env.devices[PoolName.KV].data.shape[0] - NUM_TOKENS,
        f"free={len(env.devices[PoolName.KV].free)}",
    )
    check(
        "the loaded token count is cleared for recompute",
        env.cache.prefetch_loaded_tokens_by_reqid.get(handle) == 0,
    )

    missing.write_bytes(backup)
    req2 = _restore_req()
    handle2 = req2.cache_request_handle
    op2, _ = _restore_operation(handle2, _mamba_transfer())
    info2 = _restore_info(handle2, op2, op2.pool_transfers[0])
    drive_restore(env, req2, op2, info2)
    planned, plan, loaded = finish_stream(env, req2)
    check(
        "the same drained slots restore on retry",
        planned and plan is not None and loaded is not None
        and len(loaded[0]) == NUM_TOKENS,
    )
    check(
        "the retry credits the full span",
        env.cache.finished_prefetches[-1] == ("r1", NUM_TOKENS, None),
        str(env.cache.finished_prefetches[-1]),
    )


def test_missing_recurrent() -> None:
    print("streamed restore missing the required recurrent file:")
    env, io = _stream_env(kv_pages=1)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    missing = Path(env.backend_dir) / "h2.mamba_trial_0_1.bin"
    backup = missing.read_bytes()
    missing.unlink()

    req = _restore_req()
    handle = req.cache_request_handle
    operation, _ = _restore_operation(handle, _mamba_transfer())
    info = _restore_info(handle, operation, operation.pool_transfers[0])
    drive_restore(env, req, operation, info)
    check(
        "the missing recurrent file fails the compound restore",
        env.cache.finished_prefetches[-1][1] == 0
        and env.cache.finished_prefetches[-1][2] == "aux_missing",
        str(env.cache.finished_prefetches[-1]),
    )
    check(
        "no KV-only false hit: nothing held, published or credited",
        handle not in pipeline.staged_prefetches
        and not env.cache.inserted
        and req.kv.mamba_pool_idx is None,
    )
    check(
        "all fetched KV windows drain before reuse",
        not pipeline.streamed_restores
        and not pipeline._stream_load_acks
        and env.pools[PoolName.KV].host_pool.available_size()
        == env.pools[PoolName.KV].host_pool.size
        and budget.leased_bytes == 0,
    )
    check(
        "the loaded token count is cleared for recompute",
        env.cache.prefetch_loaded_tokens_by_reqid.get(handle) == 0,
    )

    missing.write_bytes(backup)
    req2 = _restore_req()
    handle2 = req2.cache_request_handle
    operation2, _ = _restore_operation(handle2, _mamba_transfer())
    info2 = _restore_info(handle2, operation2, operation2.pool_transfers[0])
    drive_restore(env, req2, operation2, info2)
    planned, plan, loaded = finish_stream(env, req2)
    inserted = env.cache.inserted[-1]
    check(
        "the retry restores KV and the recurrent slot together",
        planned
        and plan is not None
        and loaded is not None
        and inserted.mamba_value is not None
        and int(env.devices[PoolName.MAMBA].data[int(inserted.mamba_value[0])][0])
        == (31 + SOURCE_MAMBA_SLOT) & 0xFF,
    )
    check(
        "the retry credits the full span",
        env.cache.finished_prefetches[-1] == ("r1", NUM_TOKENS, None),
        str(env.cache.finished_prefetches[-1]),
    )


def test_failed_transfer() -> None:
    print("streamed restore with a partial window transfer:")
    env, io = _stream_env(kv_pages=3)  # two-page read windows: 2 + 1
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    io.fail = {(PoolName.KV, HASHES[1])}
    req = _restore_req()
    handle = req.cache_request_handle
    op, _ = _restore_operation(handle, _mamba_transfer())
    info = _restore_info(handle, op, op.pool_transfers[0])
    drive_restore(env, req, op, info)
    check("partial I/O publishes nothing", not env.cache.inserted)
    check(
        "partial I/O credits zero for the faulted attempt",
        env.cache.finished_prefetches[-1][1] == 0,
    )
    check(
        "the partial window's staging is drained",
        env.pools[PoolName.KV].host_pool.available_size()
        == env.pools[PoolName.KV].host_pool.size
        and budget.leased_bytes == 0,
    )
    check(
        "arrived device windows were freed before reuse",
        len(env.devices[PoolName.KV].free)
        == env.devices[PoolName.KV].data.shape[0] - NUM_TOKENS,
    )
    check("no streamed state survives", not pipeline.streamed_restores)

    io.fail = set()
    req2 = _restore_req()
    handle2 = req2.cache_request_handle
    op2, _ = _restore_operation(handle2, _mamba_transfer())
    info2 = _restore_info(handle2, op2, op2.pool_transfers[0])
    drive_restore(env, req2, op2, info2)
    planned, plan, loaded = finish_stream(env, req2)
    check(
        "the retry restores the full span",
        planned and plan is not None and loaded is not None
        and len(loaded[0]) == NUM_TOKENS,
    )
    check(
        "only the two completed windows are counted",
        budget.windows_read == 2,
        f"windows={budget.windows_read}",
    )


def test_aborted_window() -> None:
    print("streamed restore aborted while a window read is in flight:")
    env, io = _stream_env(kv_pages=2)  # one-page read windows
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    kv_host = env.pools[PoolName.KV].host_pool
    req = _restore_req()
    handle = req.cache_request_handle
    operation, _ = _restore_operation(handle, _mamba_transfer())
    info = _restore_info(handle, operation, operation.pool_transfers[0])
    env.cache.ongoing_prefetch[handle] = info
    pipeline._prefetch_prefix_ctx[handle] = ([], None, None)
    pipeline.try_lock_anchor(handle, NUM_TOKENS)

    # Hold the first window's read in flight instead of completing it.
    original_put = io.put
    held = []
    io.put = lambda window: held.append(window) or window
    submitted = pipeline.start_streamed_restore(
        handle, info, operation, NUM_TOKENS
    )
    check(
        "the first window read is in flight",
        submitted is True and len(held) == 1,
        f"submitted={submitted} held={len(held)}",
    )
    window_op = held[0]
    check(
        "the window holds its arena slice and lease",
        window_op.host_indices.numel() == PAGE_SIZE
        and budget.leased_bytes == budget.kv_page_bytes,
        f"lease={budget.leased_bytes}",
    )

    # The client aborts before the read acks.
    aborted = pipeline.abort_streamed_restore(handle)
    check(
        "abort drops the state machine",
        aborted and not pipeline.streamed_restores,
    )
    check("abort terminates the queued read", window_op.is_terminated())
    check(
        "abort credits nothing",
        env.cache.finished_prefetches[-1] == ("r1", 0, "aborted"),
        str(env.cache.finished_prefetches[-1]),
    )
    check("abort publishes nothing", not env.cache.inserted)
    check(
        "abort releases the arena and auxiliary leases",
        budget.leased_bytes == 0,
        f"lease={budget.leased_bytes}",
    )
    check(
        "abort returns the accounted occupied span",
        env.controller.prefetch_tokens_occupied == 0,
        f"occupied={env.controller.prefetch_tokens_occupied}",
    )
    check(
        "no device window or fill is retained",
        not pipeline.staged_prefetches and not pipeline._stream_load_acks,
    )

    # The worker finishes part of the aborted window before it parks. The
    # ACK drain owns exactly this: the fetched prefix here, the tail in its
    # untransferred-tail guard.
    window_op.completed_tokens = PAGE_SIZE
    pipeline.release_stream_window_prefix(window_op)
    tail = window_op.host_indices[window_op.completed_tokens :]
    env.controller.append_host_mem_release(host_indices=tail)
    check(
        "the late ACK drains the aborted window exactly once",
        kv_host.available_size() == kv_host.size,
        f"available={kv_host.available_size()}/{kv_host.size}",
    )
    check(
        "the late ACK releases no fetched prefix twice",
        window_op.stream_host_prefix_released is True,
    )
    check(
        "the late ACK publishes and credits nothing",
        not env.cache.inserted
        and env.cache.finished_prefetches[-1] == ("r1", 0, "aborted"),
    )

    # The drained arena restores the same span on the next request.
    io.put = original_put
    req2 = _restore_req()
    handle2 = req2.cache_request_handle
    operation2, _ = _restore_operation(handle2, _mamba_transfer())
    info2 = _restore_info(handle2, operation2, operation2.pool_transfers[0])
    drive_restore(env, req2, operation2, info2)
    planned, plan, loaded = finish_stream(env, req2)
    check(
        "the aborted window's slots restore on retry",
        planned and plan is not None and loaded is not None
        and len(loaded[0]) == NUM_TOKENS,
    )
    check(
        "the retry credits the full span",
        env.cache.finished_prefetches[-1] == ("r1", NUM_TOKENS, None),
        str(env.cache.finished_prefetches[-1]),
    )
    check(
        "the aborted request never enters the read window count",
        budget.windows_read == NUM_PAGES,
        f"windows={budget.windows_read}",
    )


def _abort_h2d_env(drained, kv_pages=1):
    """Reach the `drained`-th window's H2D and abort before its fill ack."""
    env, io = _stream_env(kv_pages=kv_pages)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    req = _restore_req()
    handle = req.cache_request_handle
    operation, _ = _restore_operation(handle, _mamba_transfer())
    info = _restore_info(handle, operation, operation.pool_transfers[0])
    dev_kv_base = len(env.devices[PoolName.KV].free)
    mamba_base = env.pools[PoolName.MAMBA].host_pool.available_size()
    state = drive_to_h2d(env, req, operation, info, drained)
    aux_host = sum(
        int(t.host_indices.numel())
        for t in state.aux_staging
        if t.indices_from_pool is None and t.host_indices is not None
    )
    ack = state.load_ack
    windows_before = budget.windows_read
    loads_before = len(env.controller.load_ops)
    fetches_before = len(io.ops)
    return (
        env,
        io,
        req,
        handle,
        state,
        ack,
        windows_before,
        loads_before,
        fetches_before,
        dev_kv_base,
        mamba_base,
        aux_host,
    )


def _check_h2d_abort_retained(
    env,
    handle,
    state,
    ack,
    windows_before,
    loads_before,
    fetches_before,
    dev_kv_base,
    mamba_base,
    aux_host,
):
    """A fill copy still owns host source, device destination and lease."""
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    kv_host = env.pools[PoolName.KV].host_pool
    dev_kv = env.devices[PoolName.KV]
    retained_host = state.window_tokens
    retained_device = sum(len(window) for window in state.windows)
    check(
        "abort settles the failed request admission",
        env.cache.finished_prefetches == [("r1", 0, "aborted")]
        and env.cache.prefetch_loaded_tokens_by_reqid.get(handle) == 0
        and env.cache.prefetch_loaded_storage_start_by_reqid.get(handle) is None
        and handle not in env.cache.ongoing_prefetch
        and handle not in pipeline.streamed_restores
        and pipeline.anchor_locked_tokens_ == 0,
        f"finished={env.cache.finished_prefetches}"
        f" loaded={env.cache.prefetch_loaded_tokens_by_reqid}",
    )
    check(
        "the outstanding fill ack is retained for the aborted state",
        ack in pipeline._stream_load_acks
        and pipeline._stream_load_acks[ack] is state
        and state.phase == "failed"
        and not pipeline.streamed_restores
        and not pipeline.is_idle(),
        f"acks={list(pipeline._stream_load_acks)} phase={state.phase}",
    )
    check(
        "the H2D host source is not reusable before its ack",
        kv_host.available_size() == kv_host.size - retained_host
        and budget.leased_bytes >= budget.kv_page_bytes,
        f"host={kv_host.available_size()}/{kv_host.size}"
        f" lease={budget.leased_bytes}",
    )
    mamba_host = env.pools[PoolName.MAMBA].host_pool
    check(
        "the H2D destination and sidecars are not reusable before its ack",
        len(dev_kv.free) == dev_kv_base - retained_device
        and mamba_host.available_size() == mamba_base - aux_host
        and not state.aux_device,
        f"kv_free={len(dev_kv.free)}/{dev_kv_base}"
        f" mamba={mamba_host.available_size()}/{mamba_base}"
        f" windows={len(state.windows)}",
    )
    check(
        "abort launches no further window and publishes nothing",
        len(env.controller.load_ops) == loads_before
        and not pipeline.staged_prefetches
        and not env.cache.inserted
        and budget.windows_read == windows_before,
        f"loads={len(env.controller.load_ops)}/{loads_before}",
    )


def _check_h2d_abort_drained(
    env,
    io,
    handle,
    state,
    ack,
    windows_before,
    loads_before,
    fetches_before,
    dev_kv_base,
    mamba_base,
):
    """The late fill ack is cleanup-only: exactly once, no progress."""
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    kv_host = env.pools[PoolName.KV].host_pool
    mamba_host = env.pools[PoolName.MAMBA].host_pool
    dev_kv = env.devices[PoolName.KV]
    check(
        "the late fill ack drains the aborted window",
        pipeline.try_finish_load_back(ack) is True,
        f"acks={list(pipeline._stream_load_acks)}",
    )
    check(
        "every host source, destination and lease of the copy is released",
        kv_host.available_size() == kv_host.size
        and mamba_host.available_size() == mamba_base
        and len(dev_kv.free) == dev_kv_base
        and budget.leased_bytes == 0
        and env.controller.prefetch_tokens_occupied == 0,
        f"host={kv_host.available_size()}/{kv_host.size}"
        f" kv_free={len(dev_kv.free)} lease={budget.leased_bytes}"
        f" occupied={env.controller.prefetch_tokens_occupied}",
    )
    check(
        "the late fill ack never launches, stages, publishes or credits",
        len(env.controller.load_ops) == loads_before
        and len(io.ops) == fetches_before
        and not pipeline.streamed_restores
        and not pipeline.staged_prefetches
        and not pipeline._stream_load_acks
        and not env.cache.inserted
        and env.cache.finished_prefetches == [("r1", 0, "aborted")]
        and env.cache.prefetch_loaded_tokens_by_reqid.get(handle) == 0
        and env.cache.prefetch_loaded_storage_start_by_reqid.get(handle) is None
        and budget.windows_read == windows_before,
        f"loads={len(env.controller.load_ops)}/{loads_before}"
        f" fetches={len(io.ops)}/{fetches_before}"
        f" windows={budget.windows_read}/{windows_before}"
        f" staged={list(pipeline.staged_prefetches)}",
    )
    sizes = (
        kv_host.available_size(),
        mamba_host.available_size(),
        len(dev_kv.free),
        budget.leased_bytes,
    )
    check(
        # Patch 73: a synthetic stream ack with no live entry is consumed
        # (True) with an error log instead of returning False -- the old
        # False verdict made loading_check KeyError on the duplicate id.
        # State-wise it stays a no-op: sizes, idleness and no progress.
        "a repeated late ack is a no-op",
        pipeline.try_finish_load_back(ack) is True
        and (
            kv_host.available_size(),
            mamba_host.available_size(),
            len(dev_kv.free),
            budget.leased_bytes,
        )
        == sizes
        and pipeline.is_idle(),
        str(sizes),
    )


def test_aborted_h2d_nonfinal() -> None:
    print("streamed restore aborted with a nonfinal window's H2D in flight:")
    (
        env,
        io,
        req,
        handle,
        state,
        ack,
        windows_before,
        loads_before,
        fetches_before,
        dev_kv_base,
        mamba_base,
        aux_host,
    ) = _abort_h2d_env(drained=0)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    check(
        "the first window's fill copy is outstanding",
        state.next_range == 0 and state.load_ack == ack and len(state.windows) == 1,
        f"next={state.next_range} windows={len(state.windows)}",
    )
    check(
        "only the in-flight window was fetched",
        len(io.ops) == 1 and len(env.controller.load_ops) == 1,
        f"fetch={len(io.ops)} load={len(env.controller.load_ops)}",
    )
    check(
        "abort drops the state machine",
        pipeline.abort_streamed_restore(handle) is True,
    )
    _check_h2d_abort_retained(
        env,
        handle,
        state,
        ack,
        windows_before,
        loads_before,
        fetches_before,
        dev_kv_base,
        mamba_base,
        aux_host,
    )
    _check_h2d_abort_drained(
        env,
        io,
        handle,
        state,
        ack,
        windows_before,
        loads_before,
        fetches_before,
        dev_kv_base,
        mamba_base,
    )

    # The drained slots restore the same span on the next request.
    req2 = _restore_req()
    handle2 = req2.cache_request_handle
    operation2, _ = _restore_operation(handle2, _mamba_transfer())
    info2 = _restore_info(handle2, operation2, operation2.pool_transfers[0])
    drive_restore(env, req2, operation2, info2)
    planned, plan, loaded = finish_stream(env, req2)
    check(
        "the aborted nonfinal window's slots restore on retry",
        planned and plan is not None and loaded is not None
        and len(loaded[0]) == NUM_TOKENS,
    )
    check(
        "the retry credits the full span",
        env.cache.finished_prefetches[-1] == ("r1", NUM_TOKENS, None),
        str(env.cache.finished_prefetches[-1]),
    )
    check(
        "the aborted H2D never enters the read window count",
        budget.windows_read == windows_before + NUM_PAGES,
        f"windows={budget.windows_read}",
    )


def test_aborted_h2d_final() -> None:
    print("streamed restore aborted with the final window's H2D in flight:")
    (
        env,
        io,
        req,
        handle,
        state,
        ack,
        windows_before,
        loads_before,
        fetches_before,
        dev_kv_base,
        mamba_base,
        aux_host,
    ) = _abort_h2d_env(drained=NUM_PAGES - 1)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    check(
        "the final window's fill copy is outstanding",
        state.next_range == NUM_PAGES - 1
        and state.load_ack == ack
        and len(state.windows) == NUM_PAGES
        and bool(state.aux_staging),
        f"next={state.next_range} windows={len(state.windows)}"
        f" aux={len(state.aux_staging)}",
    )
    check(
        "the final auxiliary state is staged but not copied",
        len(env.controller.load_ops) == NUM_PAGES
        and all(
            t.host_indices is not None and t.device_indices is None
            for t in state.aux_staging
            if t.indices_from_pool is None
        ),
        str([(t.name, getattr(t, "device_indices", None)) for t in state.aux_staging]),
    )
    check(
        "abort drops the state machine",
        pipeline.abort_streamed_restore(handle) is True,
    )
    _check_h2d_abort_retained(
        env,
        handle,
        state,
        ack,
        windows_before,
        loads_before,
        fetches_before,
        dev_kv_base,
        mamba_base,
        aux_host,
    )
    check(
        "abort stages no full-span hit after the aborted final window",
        not pipeline.staged_prefetches
        and env.cache.prefetch_loaded_tokens_by_reqid.get(handle) == 0,
        f"staged={list(pipeline.staged_prefetches)}"
        f" loaded={env.cache.prefetch_loaded_tokens_by_reqid}",
    )
    _check_h2d_abort_drained(
        env,
        io,
        handle,
        state,
        ack,
        windows_before,
        loads_before,
        fetches_before,
        dev_kv_base,
        mamba_base,
    )

    # The drained slots restore the same span on the next request.
    req2 = _restore_req()
    handle2 = req2.cache_request_handle
    operation2, _ = _restore_operation(handle2, _mamba_transfer())
    info2 = _restore_info(handle2, operation2, operation2.pool_transfers[0])
    drive_restore(env, req2, operation2, info2)
    planned, plan, loaded = finish_stream(env, req2)
    inserted = env.cache.inserted[-1]
    check(
        "the aborted final window's slots restore on retry",
        planned
        and plan is not None
        and loaded is not None
        and len(loaded[0]) == NUM_TOKENS
        and inserted.mamba_value is not None,
    )
    check(
        "the retry credits the full span",
        env.cache.finished_prefetches[-1] == ("r1", NUM_TOKENS, None),
        str(env.cache.finished_prefetches[-1]),
    )
    check(
        "the aborted H2D never enters the read window count",
        budget.windows_read == windows_before + NUM_PAGES,
        f"windows={budget.windows_read}",
    )


def test_stats_readback() -> None:
    print("trial staging readback:")
    reporter = base.ROOT / "srt/managers/scheduler_components/metrics_reporter.py"
    source = reporter.read_text()
    tree = __import__("ast").parse(source)
    cls = next(
        node
        for node in tree.body
        if isinstance(node, __import__("ast").ClassDef)
        and node.name == "SchedulerMetricsReporter"
    )
    fn = next(
        node
        for node in cls.body
        if isinstance(node, __import__("ast").FunctionDef)
        and node.name == "_log_hicache_stats"
    )
    fn.decorator_list = []
    module = __import__("ast").Module(
        body=[__import__("ast").parse("from __future__ import annotations").body[0], fn],
        type_ignores=[],
    )
    __import__("ast").fix_missing_locations(module)
    env = {"__name__": "reporter_under_test", "getattr": getattr}
    exec(compile(module, str(reporter), "exec"), env)
    log_stats = env["_log_hicache_stats"]

    budget = base.pipe_mod.BufferStagingBudget(
        limit_bytes=4096, kv_page_bytes=PAGE_BYTES
    )
    budget.register(PoolName.KV, base.FakeHostPool(PAGE_SIZE, 4, 4))
    budget.register_scratch("indexer", PAGE_BYTES)
    budget.lease(PAGE_BYTES, "write")
    budget.windows_write = 3
    stats = types.SimpleNamespace()
    fake_self = types.SimpleNamespace(
        scheduler=types.SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=types.SimpleNamespace(
                token_to_kv_pool_host=types.SimpleNamespace(
                    logical_size=64, available_size=lambda: 16
                ),
                buffer_pipeline=types.SimpleNamespace(staging_budget=budget),
            ),
        ),
        stats=stats,
    )
    log_stats(fake_self)
    check(
        "stats carry the budget snapshot",
        stats.hicache_staging_limit_bytes == 4096
        and stats.hicache_staging_backing_bytes == budget.backing_bytes
        and stats.hicache_staging_pinned_allocated_bytes == budget.backing_bytes
        and stats.hicache_staging_pinned_current_bytes == budget.backing_bytes
        and stats.hicache_staging_pinned_peak_bytes == budget.backing_bytes
        and stats.hicache_staging_scratch_reserved_bytes == PAGE_BYTES
        and stats.hicache_staging_scratch_peak_bytes == 0
        and stats.hicache_staging_high_water_bytes == PAGE_BYTES
        and stats.hicache_staging_leased_bytes == PAGE_BYTES
        and stats.hicache_staging_windows_write == 3
        and stats.hicache_staging_windows_read == 0
        and stats.hicache_staging_refusals == 0,
    )
    empty = types.SimpleNamespace()
    log_stats(
        types.SimpleNamespace(
            scheduler=types.SimpleNamespace(
                enable_hierarchical_cache=True,
                tree_cache=types.SimpleNamespace(
                    token_to_kv_pool_host=types.SimpleNamespace(
                        logical_size=64, available_size=lambda: 64
                    )
                ),
            ),
            stats=empty,
        )
    )
    check(
        "no buffer pipeline leaves the readback at zero",
        not hasattr(empty, "hicache_staging_backing_bytes"),
    )
    for gauge in (
        "hicache_staging_limit_bytes",
        "hicache_staging_backing_bytes",
        "hicache_staging_high_water_bytes",
        "hicache_staging_leased_bytes",
        "hicache_staging_pinned_allocated_bytes",
        "hicache_staging_pinned_current_bytes",
        "hicache_staging_pinned_peak_bytes",
        "hicache_staging_scratch_reserved_bytes",
        "hicache_staging_scratch_peak_bytes",
        "hicache_staging_windows_write",
        "hicache_staging_windows_read",
        "hicache_staging_refusals",
    ):
        check(
            f"{gauge} is a Prometheus gauge",
            f"self.{gauge} = Gauge(" in (
                base.ROOT / "srt/observability/metrics_collector.py"
            ).read_text(),
        )


# ---------------------------------------------------------------------------
# Pre-pin reservation and the dummy-free file read path
# ---------------------------------------------------------------------------


def load_class_methods(path, class_name, names, extra=None):
    """AST-load selected methods of a class from the patched tree."""
    import ast

    tree = ast.parse(Path(path).read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    picked = [node for node in cls.body if getattr(node, "name", None) in names]
    assert {node.name for node in picked} == set(names), (path, class_name)
    module = ast.Module(
        body=ast.parse("from __future__ import annotations").body + picked,
        type_ignores=[],
    )
    import ast as _ast

    _ast.fix_missing_locations(module)
    env = {
        "__name__": class_name,
        "torch": torch,
        "np": __import__("numpy"),
        "Optional": Optional,
        "NamedTuple": NamedTuple,
        **(extra or {}),
    }
    exec(compile(module, str(path), "exec"), env)
    return type(class_name, (), {name: env[name] for name in names})


def load_module_defs(path, names, extra=None):
    import ast

    tree = ast.parse(Path(path).read_text())
    picked = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in picked} == set(names), (path, names)
    module = ast.Module(
        body=ast.parse("from __future__ import annotations").body + picked,
        type_ignores=[],
    )
    import ast as _ast

    _ast.fix_missing_locations(module)
    env = {
        "__name__": "defs_under_test",
        "torch": torch,
        "np": __import__("numpy"),
        "Optional": Optional,
        "NamedTuple": NamedTuple,
        **(extra or {}),
    }
    exec(compile(module, str(path), "exec"), env)
    return types.SimpleNamespace(**{name: env[name] for name in names})


def _base_defs():
    base_py = base.ROOT / "srt/mem_cache/pool_host/base.py"
    return load_module_defs(
        base_py,
        ["HostBacking", "sync_fixed_hicache_size", "resolve_host_capacity"],
    )


def _plan_math() -> None:
    print("pre-pin backing plan:")
    defs = _base_defs()
    resolve = defs.resolve_host_capacity
    page = PAGE_SIZE

    class FakeDtype:
        itemsize = 1

    class FakeDevicePool:
        row_dim = 8
        head_dim = 4
        layer_num = 3
        store_dtype = FakeDtype()
        size = 1000

    # Device capacity floors, then rounds the page count up the same way
    # HostKVCache.__init__ always has.
    size, page_num = resolve(
        size_per_token=7, host_to_device_ratio=0.02, host_size=0,
        device_size=1000, page_size=page,
    )
    check(
        "ratio sizing rounds capacity up one page",
        size == 24 and page_num == 6,
        f"size={size} page_num={page_num}",
    )
    size, page_num = resolve(
        size_per_token=1000, host_to_device_ratio=0, host_size=1,
        device_size=1000, page_size=page,
    )
    check(
        "host_size is consumed whole and reserved",
        size == 1_000_004 and page_num == 250_001,
        f"size={size} page_num={page_num}",
    )
    size, page_num = resolve(
        size_per_token=7, host_to_device_ratio=0, host_size=0,
        device_size=1000, page_size=page,
    )
    check(
        "hicache-size 0 without a ratio plans no backing",
        size == page and page_num == 1,
        f"size={size} page_num={page_num}",
    )

    mha = load_class_methods(
        base.ROOT / "srt/mem_cache/pool_host/mha.py",
        "MHATokenToKVPoolHost",
        ["plan_size_per_token", "plan_host_backing"],
        extra={
            "HostBacking": defs.HostBacking,
            "resolve_host_capacity": resolve,
        },
    )
    mha_spt = mha.plan_size_per_token(
        FakeDevicePool(), mtp_draft_device_pools=[FakeDevicePool()]
    )
    check(
        "MHA plan size counts target and draft layers",
        mha_spt == 4 * 2 * (3 + 1) * 1 * 2,
        str(mha_spt),
    )
    backing = mha.plan_host_backing(
        device_pool=FakeDevicePool(),
        host_to_device_ratio=0.02,
        host_size=0,
        page_size=page,
        mtp_draft_device_pools=[FakeDevicePool()],
    )
    check(
        "MHA plan reserves the exact rounded page allocation",
        backing.size == 24
        and backing.page_num == 6
        and backing.size_per_token == mha_spt
        and backing.nbytes == 24 * mha_spt,
        str(backing),
    )

    qsa = load_class_methods(
        base.ROOT / "srt/mem_cache/pool_host/qsa.py",
        "QSAIndexerPoolHost",
        ["_page_shape", "plan_host_backing"],
        extra={"HostBacking": defs.HostBacking},
    )
    qsa_pool = types.SimpleNamespace(
        qsa_compress_ratio=2,
        qsa_compressed_k_buffer_pool=[
            [torch.zeros(3, dtype=torch.uint8)],
            [torch.zeros(3, dtype=torch.uint8)],
        ],
    )
    buffers, item_bytes = qsa._page_shape(qsa_pool, page)
    check(
        "QSA page shape packs every indexer layer",
        len(buffers) == 2 and item_bytes == 6,
        f"buffers={len(buffers)} item_bytes={item_bytes}",
    )
    indexer = qsa.plan_host_backing(
        device_pool=qsa_pool, anchor_page_num=5, page_size=page
    )
    check(
        "QSA plan follows the anchor page count",
        indexer.size == 20 and indexer.nbytes == 2 * 5 * 6,
        str(indexer),
    )


def test_preflight_budget() -> None:
    print("pre-pin budget reservation:")
    mod = base.pipe_mod
    budget_cls = mod.BufferStagingBudget
    plan_cls = mod.BufferBackingPlan
    refused = mod.BufferStagingBudgetExceeded

    pins = []

    def pin_pool(name, nbytes):
        pins.append(name)
        return nbytes

    plan = plan_cls(
        pools=[("kv", 256), ("mamba", 64)],
        kv_page_bytes=64,
    )
    refused_early = False
    try:
        budget_cls.from_plan(plan, limit_bytes=256)
    except refused:
        refused_early = True
    check(
        "over-budget plan is refused before any pool is pinned",
        refused_early and pins == [],
        str(pins),
    )

    budget = budget_cls.from_plan(plan, limit_bytes=320)
    snap = budget.snapshot()
    check(
        "reserved backing is counted at plan time",
        snap["reserved_bytes"] == 320
        and snap["pinned_allocated_bytes"] == 320
        and snap["pinned_current_bytes"] == 320
        and snap["pinned_peak_bytes"] == 320
        and snap["backing_bytes"] == 0,
        str(snap),
    )
    check(
        "the reservation counts both pools",
        snap["pools"] == {"kv": 256, "mamba": 64},
        str(snap["pools"]),
    )

    class Planned:
        pinned_backing_bytes = 256

    kv_planned = Planned()
    budget.register("kv", kv_planned)
    snap = budget.snapshot()
    check(
        "register moves the reservation into backing",
        snap["reserved_bytes"] == 64
        and snap["backing_bytes"] == 256
        and snap["pinned_allocated_bytes"] == 320
        and snap["pinned_current_bytes"] == 320,
        str(snap),
    )

    class Wrong:
        pinned_backing_bytes = 32

    mismatch = False
    try:
        budget.register("mamba", Wrong())
    except refused:
        mismatch = True
    check("a pool that under-allocates fails registration", mismatch)
    check(
        "a refused mismatch leaves the reservation intact",
        budget.snapshot()["reserved_bytes"] == 64
        and budget.snapshot()["pinned_allocated_bytes"] == 320,
    )

    class Exact:
        pinned_backing_bytes = 64

    budget.register("mamba", Exact())
    check(
        "a fully registered plan has no reservation left",
        budget.snapshot()["reserved_bytes"] == 0
        and budget.snapshot()["backing_bytes"] == 320,
        str(budget.snapshot()),
    )

    post_pin = budget_cls(limit_bytes=100, kv_page_bytes=64)
    pinned_pool = types.SimpleNamespace(pinned_backing_bytes=100)
    post_pin.register("kv", pinned_pool)
    late = False
    try:
        post_pin.register(
            "extra", types.SimpleNamespace(pinned_backing_bytes=1)
        )
    except refused:
        late = True
    check(
        "post-pin registrations cannot exceed the cap",
        late and post_pin.snapshot()["pinned_allocated_bytes"] == 100,
        str(post_pin.snapshot()),
    )

    budget.register_scratch("indexer", 16)
    budget.note_scratch_live(16)
    snap = budget.snapshot()
    check(
        "scratch is tracked separately from pinned backing",
        snap["scratch_reserved_bytes"] == 16
        and snap["scratch_live_bytes"] == 16
        and snap["scratch_peak_bytes"] == 16
        and snap["pinned_allocated_bytes"] == 320
        and snap["backing_bytes"] == 320,
        str(snap),
    )
    check(
        "scratch does not count as a staging lease",
        budget.can_lease(PAGE_BYTES)
        and snap["leased_bytes"] == 0
        and snap["high_water_bytes"] == 0,
        str(snap),
    )
    budget.note_scratch_live(-16)
    check(
        "scratch idle keeps its reservation and peak",
        budget.snapshot()["scratch_live_bytes"] == 0
        and budget.snapshot()["scratch_peak_bytes"] == 16,
        str(budget.snapshot()),
    )


class SegmentHostPool(base.FakeHostPool):
    """Host pool whose pages are one contiguous run, like the real pools."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.segment_reads = 0
        self.dummy_reads = 0

    def page_contiguous_segments(self, offset):
        self.segment_reads += 1
        page = int(offset) // self.page_size
        return [self.data[page * self.page_size : (page + 1) * self.page_size].reshape(-1)]

    def get_dummy_flat_data_page(self):
        self.dummy_reads += 1
        return super().get_dummy_flat_data_page()


class ScratchHostPool(base.FakeHostPool):
    """Host pool without contiguous page runs; needs bounded pageable scratch."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scratch_pages = 0
        self.dummy_reads = 0

    def page_contiguous_segments(self, offset):
        return None

    def get_pageable_scratch_page(self):
        self.scratch_pages += 1
        return torch.empty(self.page_size * self.item_bytes, dtype=torch.uint8)

    def get_dummy_flat_data_page(self):
        self.dummy_reads += 1
        return super().get_dummy_flat_data_page()


def _file_backend(name="stream-read"):
    directory = __import__("tempfile").mkdtemp(prefix=f"hicache-{name}-")
    base._TEMP_DIRS.append(directory)
    return base.HiCacheFile(base._storage_config(), file_path=directory), directory


def _page_bytes(pool, page=0):
    return pool.data[page * pool.page_size : (page + 1) * pool.page_size].clone()


def test_segment_contract() -> None:
    print("contiguous page segments:")
    mha = load_class_methods(
        base.ROOT / "srt/mem_cache/pool_host/mha.py",
        "MHATokenToKVPoolHost",
        ["page_contiguous_segments"],
        extra={"HostBacking": _base_defs().HostBacking},
    )
    pages, layers, page, heads, dim = 4, 3, PAGE_SIZE, 2, 4
    real = 2

    class FakeMHA:
        page_size = page
        layer_num = layers
        head_dim = dim
        head_num = heads

        def __init__(self, layout):
            self.layout = layout
            size = pages * page
            if layout == "page_first_direct":
                shape = (2, pages, layers, page, heads, dim)
            elif layout == "page_first":
                shape = (2, size, layers, heads, dim)
            else:
                shape = (2, layers, size, heads, dim)
            self.kv_buffer = torch.arange(
                2 * size * layers * heads * dim, dtype=torch.uint8
            ).reshape(shape)

        @property
        def k_buffer(self):
            return self.kv_buffer[0]

        @property
        def v_buffer(self):
            return self.kv_buffer[1]

        def expected_page(self, index):
            if self.layout == "page_first_direct":
                return self.kv_buffer[:, index // page].reshape(-1)
            if self.layout == "page_first":
                return self.kv_buffer[
                    :, index : index + page
                ].reshape(-1)
            return self.kv_buffer[:, :, index : index + page].reshape(-1)

    for layout in ("page_first_direct", "page_first", "layer_first"):
        inst = FakeMHA(layout)
        inst.size_per_token = 2 * layers * heads * dim
        segments = mha.page_contiguous_segments(inst, real * page)
        expected = inst.expected_page(real * page)
        check(
            f"{layout} segments cover the flattened page exactly",
            segments is not None
            and torch.cat(segments).tolist() == expected.tolist()
            and sum(s.numel() for s in segments) == page * inst.size_per_token,
            f"segments={None if segments is None else len(segments)}",
        )
    inst = FakeMHA("page_first_direct")
    inst.size_per_token = 2 * layers * heads * dim
    check(
        "MHA segments refuse a misaligned page offset",
        mha.page_contiguous_segments(inst, real * page + 1) is None,
    )
    generic = load_class_methods(
        base.ROOT / "srt/mem_cache/pool_host/base.py",
        "HostKVCache",
        ["page_contiguous_segments"],
        extra={"HostBacking": _base_defs().HostBacking},
    )
    check(
        "the base pool keeps the scratch fallback",
        generic.page_contiguous_segments(types.SimpleNamespace(), 0) is None,
    )

    mamba_py = base.ROOT / "srt/mem_cache/pool_host/mamba.py"
    defs = _base_defs()
    mamba = load_class_methods(
        mamba_py,
        "MambaPoolHost",
        ["_iter_page_tensors", "page_contiguous_segments"],
        extra={
            "HostBacking": defs.HostBacking,
            "resolve_host_capacity": defs.resolve_host_capacity,
        },
    )

    class FakeMamba(mamba):
        layout = "page_first_direct"
        page_size = 1
        temporal_buffer = torch.arange(8, dtype=torch.uint8)
        conv_buffer = [torch.arange(4, dtype=torch.uint8).repeat(4, 1)]
        slot_state_buffers = [
            torch.arange(2, dtype=torch.uint8).repeat(4, 1),
            torch.arange(3, dtype=torch.uint8).repeat(4, 1),
        ]

    slot = 3
    mt = FakeMamba()
    mt.size_per_token = 1 + 4 + 2 + 3
    segments = mamba.page_contiguous_segments(mt, slot)
    expected = torch.cat(
        [
            t.contiguous().reshape(-1).view(torch.uint8)
            for t in mamba._iter_page_tensors(mt, slot)
        ]
    )
    check(
        "Mamba segments cover the page tensors in flat order",
        segments is not None and torch.cat(segments).tolist() == expected.tolist(),
        f"segments={None if segments is None else len(segments)}",
    )

    class FakeMambaLayerFirst(mamba):
        layout = "layer_first"
        page_size = 2
        num_mamba_layers = 2

        def __init__(self):
            self.temporal_buffer = torch.arange(16, dtype=torch.uint8).reshape(
                2, 8
            )
            self.conv_buffer = [
                torch.arange(32, dtype=torch.uint8).reshape(2, 8, 2)
            ]
            self.slot_state_buffers = [
                torch.arange(16, dtype=torch.uint8).reshape(8, 2)
            ]

    mt = FakeMambaLayerFirst()
    mt.size_per_token = 2 * 2 + 2 + 2
    segments = mamba.page_contiguous_segments(mt, 2)
    expected = torch.cat(
        [
            t.contiguous().reshape(-1).view(torch.uint8)
            for t in mamba._iter_page_tensors(mt, 2)
        ]
    )
    check(
        "layer_first Mamba segments cover the page tensors in flat order",
        segments is not None and torch.cat(segments).tolist() == expected.tolist(),
        f"segments={None if segments is None else len(segments)}",
    )

    paged_py = base.ROOT / "srt/mem_cache/memory_pool_host.py"
    paged = load_class_methods(
        paged_py, "DeepSeekV4PagedHostPool", ["page_contiguous_segments"]
    )

    class FakeIndexer:
        slot_page_size = 2
        item_bytes = 3
        layer_num = 2
        layout = "page_first_direct"

        def __init__(self):
            self.kv_buffer = torch.arange(
                4 * 2 * 3, dtype=torch.uint8
            ).reshape(4, 2, 1, 3)

    pool = FakeIndexer()
    segments = paged.page_contiguous_segments(pool, 4)
    expected = pool.kv_buffer[2].reshape(-1)
    check(
        "indexer segments cover one compressed page exactly",
        segments is not None and torch.cat(segments).tolist() == expected.tolist(),
        f"segments={None if segments is None else len(segments)}",
    )


def test_file_read_path() -> None:
    print("dummy-free file read path:")
    backend, directory = _file_backend()
    pool = SegmentHostPool(PAGE_SIZE, 4, 4, fill=7)
    backend.register_mem_host_pool_v2(pool, PoolName.KV)
    transfer = PoolTransfer(
        name=PoolName.KV,
        host_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        keys=["page-a"],
    )
    check(
        "segment write succeeds", backend.batch_set_v2([transfer])[PoolName.KV][0]
    )

    page = _page_bytes(pool)
    pool.data.zero_()
    result = backend.batch_get_v2([transfer])[PoolName.KV][0]
    check(
        "segment read lands the exact page bytes",
        result
        and torch.equal(_page_bytes(pool), page)
        and pool.segment_reads >= 1,
        f"segment_reads={pool.segment_reads}",
    )
    check(
        "the segment read path never asks for a pinned dummy",
        pool.dummy_reads == 0,
        f"dummy_reads={pool.dummy_reads}",
    )
    files = list(Path(directory).glob("page-a*.bin"))
    check(
        "the file backend wrote exactly one page file",
        len(files) == 1,
        str([p.name for p in files]),
    )
    stored = files[0].read_bytes() if files else b""
    check(
        "the stored file keeps the flat page layout",
        stored == page.numpy().tobytes(),
        f"len={len(stored)}",
    )

    # A short file must fail the read without publishing a partial page.
    if files:
        files[0].write_bytes(stored[:-4])
    pool.data.zero_()
    failed = backend.batch_get_v2([transfer])[PoolName.KV][0]
    check(
        "a truncated page fails the read and leaves the pool untouched",
        not failed and not torch.any(pool.data),
        f"success={failed}",
    )

    # Fallback: no contiguous runs, one pageable scratch page, no dummy.
    fallback, _ = _file_backend("stream-scratch")
    scratch_pool = ScratchHostPool(PAGE_SIZE, 4, 4, fill=9)
    fallback.register_mem_host_pool_v2(scratch_pool, PoolName.KV)
    check(
        "scratch-backed write succeeds",
        fallback.batch_set_v2([transfer])[PoolName.KV][0],
    )
    page = _page_bytes(scratch_pool)
    scratch_pool.data.zero_()
    scratch_pool.scratch_pages = 0
    budget = base.pipe_mod.BufferStagingBudget(
        limit_bytes=1 << 20, kv_page_bytes=PAGE_BYTES
    )
    fallback.staging_budget = budget
    result = fallback.batch_get_v2([transfer])[PoolName.KV][0]
    check(
        "scratch-backed read lands the exact page bytes",
        result and torch.equal(_page_bytes(scratch_pool), page),
        f"success={result}",
    )
    check(
        "scratch-backed read allocates one bounded page",
        scratch_pool.scratch_pages == 1,
        f"scratch_pages={scratch_pool.scratch_pages}",
    )
    check(
        "scratch-backed read never asks for a pinned dummy",
        scratch_pool.dummy_reads == 0,
        f"dummy_reads={scratch_pool.dummy_reads}",
    )
    snap = budget.snapshot()
    check(
        "pageable scratch peaks at one page",
        snap["scratch_peak_bytes"] == PAGE_BYTES and snap["scratch_live_bytes"] == 0,
        str(snap),
    )


class _GuardedFile:
    """Real binary file whose ``write`` counts come from a controller."""

    def __init__(self, raw, controller):
        self._raw = raw
        self._controller = controller

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._raw.close()

    def write(self, view):
        return self._controller(view, self._raw)

    def fileno(self):
        return self._raw.fileno()


@contextlib.contextmanager
def _short_writing(storage_mod, controller):
    """Route the file backend's ``open(..., "wb")`` through a short writer."""
    had_open = "open" in storage_mod.__dict__
    original = storage_mod.__dict__.get("open", builtins.open)

    def patched(path, mode="r", *args, **kwargs):
        raw = original(path, mode, *args, **kwargs)
        if mode == "wb":
            return _GuardedFile(raw, controller)
        return raw

    storage_mod.open = patched
    try:
        yield
    finally:
        if had_open:
            storage_mod.open = original
        else:
            del storage_mod.open


def _capped_file_backend(name="stream-short", cap=1 << 20):
    """A real store with eviction and metadata bookkeeping enabled."""
    directory = __import__("tempfile").mkdtemp(prefix=f"hicache-{name}-")
    base._TEMP_DIRS.append(directory)
    config = dataclasses.replace(
        base._storage_config(),
        extra_config={"max_size": cap, "enable_metadata_cache": True},
    )
    return base.HiCacheFile(config, file_path=directory), directory


def _page_transfer(key):
    return PoolTransfer(
        name=PoolName.KV,
        host_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        keys=[key],
    )


def test_short_segment_write() -> None:
    print("segmented page writes (short/zero/invalid/error):")
    storage_mod = sys.modules["sglang.srt.mem_cache.hicache_storage"]
    backend, directory = _capped_file_backend()
    evictor = backend._evictor
    pool = SegmentHostPool(PAGE_SIZE, 4, 4, fill=11)
    backend.register_mem_host_pool_v2(pool, PoolName.KV)
    expected = _page_bytes(pool).numpy().tobytes()
    total = len(expected)

    # The pre-fix path issued one unbuffered write per segment and ignored
    # its count: a real short write leaves a truncated file behind.
    legacy_path = os.path.join(directory, "legacy-short.bin")
    legacy_calls = []

    def cap_seven(view, raw):
        legacy_calls.append(view.nbytes)
        return raw.write(view[:7])

    with _GuardedFile(open(legacy_path, "wb", buffering=0), cap_seven) as f:
        f.write(memoryview(expected))
    legacy = Path(legacy_path).read_bytes()
    check(
        "the pre-fix single write silently truncates the page",
        legacy == expected[:7] and legacy_calls == [total],
        f"len={len(legacy)} calls={legacy_calls}",
    )
    os.remove(legacy_path)

    runtime_calls = []

    def cap_seven_runtime(view, raw):
        runtime_calls.append(view.nbytes)
        return raw.write(view[:7])

    with _short_writing(storage_mod, cap_seven_runtime):
        ok = backend.batch_set_v2([_page_transfer("short-page")])[PoolName.KV][0]
    short_key = backend._get_suffixed_key("short-page")
    stored = (Path(directory) / f"{short_key}.bin").read_bytes()
    remaining = []
    left = total
    while left:
        remaining.append(left)
        left -= min(7, left)
    check(
        "a positive partial count completes the page",
        ok and stored == expected,
        f"ok={ok} len={len(stored)}",
    )
    check(
        "each write receives only the unwritten tail",
        runtime_calls == remaining,
        f"calls={runtime_calls} expected={remaining}",
    )
    check(
        "the completed page is renamed and reserved exactly once",
        not any(name.startswith(".") for name in os.listdir(directory))
        and evictor._total_bytes == total
        and short_key in evictor._lru
        and not evictor._pending_writes
        and backend.metadata_cache.contains(short_key),
        f"bytes={evictor._total_bytes}",
    )

    before = {
        name: (Path(directory) / name).read_bytes()
        for name in os.listdir(directory)
    }

    def failed_page(key, mode, label):
        calls = []

        def controller(view, raw):
            calls.append(view.nbytes)
            if mode == "zero":
                return 0
            if mode == "over":
                return view.nbytes + 1
            raise OSError("injected write error")

        with _short_writing(storage_mod, controller):
            ok = backend.batch_set_v2([_page_transfer(key)])[PoolName.KV][0]
        suffixed = backend._get_suffixed_key(key)
        names = os.listdir(directory)
        after = {
            name: (Path(directory) / name).read_bytes() for name in names
        }
        check(f"{label} fails the page", ok is False)
        check(
            f"{label} leaves no page, metadata or temp file",
            not (Path(directory) / f"{suffixed}.bin").exists()
            and not any(name.startswith(".") for name in names)
            and not backend.metadata_cache.contains(suffixed)
            and not backend.exists(key),
        )
        check(
            f"{label} releases only its reservation and keeps other pages",
            evictor._total_bytes == total
            and suffixed not in evictor._lru
            and not evictor._pending_writes
            and after == before,
            f"bytes={evictor._total_bytes}",
        )
        return calls

    zero_calls = failed_page("zero-page", "zero", "a zero-progress write")
    check(
        "a zero-progress write stops after one attempt",
        zero_calls == [total],
        f"calls={zero_calls}",
    )
    failed_page("invalid-page", "over", "an over-count write")
    failed_page("error-page", "error", "an I/O error")

    for key in ("zero-page", "error-page"):
        ok = backend.batch_set_v2([_page_transfer(key)])[PoolName.KV][0]
        suffixed = backend._get_suffixed_key(key)
        stored = (Path(directory) / f"{suffixed}.bin").read_bytes()
        check(
            f"a failed page succeeds on retry ({key})",
            ok
            and stored == expected
            and not any(
                name.startswith(".") for name in os.listdir(directory)
            )
            and backend.metadata_cache.contains(suffixed),
            f"ok={ok} len={len(stored)}",
        )
    check(
        "the retried pages join the earlier reservation",
        evictor._total_bytes == 3 * total and not evictor._pending_writes,
        f"bytes={evictor._total_bytes}",
    )


def test_short_write_compound_batch() -> None:
    print("short page write in the compound tail window:")
    storage_mod = sys.modules["sglang.srt.mem_cache.hicache_storage"]
    env = base.make_pipeline(kv_pages=1)
    pipeline = env.pipeline
    budget = pipeline.staging_budget
    beliefs = env.cache.storage_existence_cache
    kv_host = env.pools[PoolName.KV].host_pool
    directory = Path(env.backend_dir)
    # Every host pool exposes its page runs, so this run writes through the
    # segmented page path (the pin's fallback ``set`` is not exercised).
    def pagelike_segments(pool, offset):
        page = int(offset) // pool.page_size
        return [
            pool.data[page * pool.page_size : (page + 1) * pool.page_size]
            .reshape(-1)
        ]

    for entry in env.pools.values():
        entry.host_pool.page_contiguous_segments = types.MethodType(
            pagelike_segments, entry.host_pool
        )
    tail_bytes = (
        env.devices[PoolName.KV]
        .data[NUM_TOKENS - PAGE_SIZE : NUM_TOKENS]
        .reshape(-1)
        .numpy()
        .tobytes()
    )
    writes = []

    def fail_tail(view, raw):
        writes.append(bytes(view))
        if bytes(view) == tail_bytes:
            return 0
        return raw.write(view)

    pipeline.enqueue_backup_intent(NODE_ID)
    batches = 0
    with _short_writing(storage_mod, fail_tail):
        for _ in range(64):
            pipeline.flush_pending_writes()
            while pipeline.ongoing_write_through:
                ack = next(iter(pipeline.ongoing_write_through))
                pipeline.finish_backup_ack(ack)
            if pipeline.ongoing_backup:
                operation = next(iter(pipeline.ongoing_backup))
                pipeline.finish_storage_write_ack(
                    operation,
                    env.controller.storage_completed.get(operation),
                )
                batches += 1
                continue
            if not pipeline.streamed_backups:
                break
        else:
            raise AssertionError("streamed write did not drain")

    check(
        "every window of the span was attempted once",
        batches == NUM_PAGES and writes.count(tail_bytes) == 1,
        f"batches={batches} tail={writes.count(tail_bytes)}",
    )
    check(
        "the failed required page publishes no tail KV belief",
        not beliefs.covers_all(PoolName.KV, HASHES[-1:], extra_cover=())
        and not beliefs.covers_all(
            PoolName.INDEXER, HASHES[-1:], extra_cover=()
        ),
    )
    check(
        "the incomplete compound batch publishes no recurrent state",
        not beliefs.covers_all(PoolName.MAMBA, HASHES[-1:], extra_cover=()),
    )
    check(
        "the completed windows stay published",
        all(
            beliefs.covers_all(PoolName.KV, [digest], extra_cover=())
            for digest in HASHES[:-1]
        ),
    )
    tail_key = env.backend._get_suffixed_key(HASHES[-1])
    check(
        "the failed page leaves no file or temp behind",
        not (directory / f"{tail_key}.bin").exists()
        and not any(name.startswith(".") for name in os.listdir(directory)),
        str(sorted(os.listdir(directory))),
    )
    check(
        "the group frees its staging, pin and lease",
        not pipeline.streamed_backups
        and not pipeline.ongoing_backup
        and kv_host.available_size() == kv_host.size
        and budget.leased_bytes == 0
        and pipeline.write_staged_tokens_ == 0,
    )
    check(
        "only the completed windows are counted",
        budget.windows_write == NUM_PAGES - 1,
        f"windows={budget.windows_write}",
    )

    # The same intent retried without the fault stores the whole span.
    write_stream(env)
    check(
        "the retry publishes every KV page and the recurrent tail",
        beliefs.covers_all(PoolName.KV, HASHES, extra_cover=())
        and beliefs.covers_all(PoolName.MAMBA, [HASHES[-1]], extra_cover=()),
    )
    check(
        "the retried span has no temp files left",
        not any(name.startswith(".") for name in os.listdir(directory)),
        str(sorted(os.listdir(directory))),
    )
    single = base.make_pipeline(kv_pages=16)
    base.write_node(single)
    names = sorted(os.listdir(directory))
    check(
        "the retried store matches a single-span store's files",
        names == sorted(os.listdir(single.backend_dir)),
        f"{names} vs {sorted(os.listdir(single.backend_dir))}",
    )
    check(
        "the retried store is byte-identical to a single-span store",
        all(
            (directory / name).read_bytes()
            == (Path(single.backend_dir) / name).read_bytes()
            for name in names
        ),
    )


def test_generic_page_get() -> None:
    print("generic page get:")
    controller_py = base.ROOT / "srt/managers/cache_controller.py"
    methods = load_class_methods(
        controller_py,
        "HiCacheController",
        ["_generic_page_get", "_generic_page_get_dummy"],
        extra={"logger": __import__("logging").getLogger("trial")},
    )

    backend, _ = _file_backend("stream-generic")
    pool = SegmentHostPool(PAGE_SIZE, 4, 4, fill=3)
    backend.register_mem_host_pool_v2(pool, PoolName.KV)
    transfer = PoolTransfer(
        name=PoolName.KV,
        host_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        keys=["hash-g"],
    )
    backend.batch_set_v2([transfer])

    operation = types.SimpleNamespace(
        request_id="op-1", is_terminated=lambda: False
    )
    fake_self = types.SimpleNamespace(
        storage_host_pool=pool,
        storage_backend=backend,
        page_size=PAGE_SIZE,
        staging_budget=base.pipe_mod.BufferStagingBudget(
            limit_bytes=1 << 20, kv_page_bytes=PAGE_BYTES
        ),
        _generic_page_get_dummy=methods._generic_page_get_dummy,
        _note_scratch=lambda _n: None,
    )
    page = _page_bytes(pool)
    pool.data.zero_()
    count = methods._generic_page_get(
        fake_self, operation, ["hash-g"], torch.tensor([0, 1, 2, 3])
    )
    check(
        "generic get reads the page into the host pool",
        count == 1 and torch.equal(_page_bytes(pool), page),
        f"count={count}",
    )
    check(
        "segmented generic get never pins a dummy",
        pool.dummy_reads == 0,
        f"dummy_reads={pool.dummy_reads}",
    )

    scratch_backend, _ = _file_backend("stream-generic-scratch")
    scratch_pool = ScratchHostPool(PAGE_SIZE, 4, 4, fill=5)
    scratch_backend.register_mem_host_pool_v2(scratch_pool, PoolName.KV)
    scratch_backend.batch_set_v2([transfer])
    page = _page_bytes(scratch_pool)
    scratch_pool.data.zero_()
    scratch_pool.scratch_pages = 0
    budget = base.pipe_mod.BufferStagingBudget(
        limit_bytes=1 << 20, kv_page_bytes=PAGE_BYTES
    )
    fake_self = types.SimpleNamespace(
        storage_host_pool=scratch_pool,
        storage_backend=scratch_backend,
        page_size=PAGE_SIZE,
        staging_budget=budget,
        _generic_page_get_dummy=methods._generic_page_get_dummy,
        _note_scratch=lambda _n: None,
    )
    count = methods._generic_page_get(
        fake_self, operation, ["hash-g"], torch.tensor([0, 1, 2, 3])
    )
    check(
        "generic get falls back to one pageable scratch page",
        count == 1
        and torch.equal(_page_bytes(scratch_pool), page)
        and scratch_pool.scratch_pages == 1
        and scratch_pool.dummy_reads == 0,
        f"count={count} scratch={scratch_pool.scratch_pages}",
    )
    check(
        "generic get scratch peak is one page",
        budget.snapshot()["scratch_peak_bytes"] == PAGE_BYTES,
        str(budget.snapshot()),
    )

    # Backends without batch_get_segments still avoid pinned dummies.
    class BatchGetOnly:
        def __init__(self, data):
            self.data = data

        def batch_get(self, keys, dst_pages):
            for key, dst in zip(keys, dst_pages):
                if key not in self.data:
                    return [None]
                dst.view(torch.uint8).copy_(
                    torch.frombuffer(self.data[key], dtype=torch.uint8)
                )
            return list(dst_pages)

    payload = bytes(range(PAGE_BYTES))
    plain_pool = ScratchHostPool(PAGE_SIZE, 4, 4)
    plain_pool.data.zero_()
    fake_self = types.SimpleNamespace(
        storage_host_pool=plain_pool,
        storage_backend=BatchGetOnly({"hash-g": payload}),
        page_size=PAGE_SIZE,
        staging_budget=None,
        _generic_page_get_dummy=methods._generic_page_get_dummy,
        _note_scratch=lambda _n: None,
    )
    count = methods._generic_page_get(
        fake_self, operation, ["hash-g"], torch.tensor([0, 1, 2, 3])
    )
    check(
        "legacy backends read through pageable scratch, not a dummy",
        count == 1
        and _page_bytes(plain_pool).numpy().tobytes() == payload
        and plain_pool.scratch_pages == 1
        and plain_pool.dummy_reads == 0,
        f"count={count} scratch={plain_pool.scratch_pages} dummy={plain_pool.dummy_reads}",
    )

    missing_pool = ScratchHostPool(PAGE_SIZE, 4, 4)
    fake_self = types.SimpleNamespace(
        storage_host_pool=missing_pool,
        storage_backend=BatchGetOnly({}),
        page_size=PAGE_SIZE,
        staging_budget=None,
        _generic_page_get_dummy=methods._generic_page_get_dummy,
        _note_scratch=lambda _n: None,
    )
    count = methods._generic_page_get(
        fake_self, operation, ["hash-g"], torch.tensor([0, 1, 2, 3])
    )
    check(
        "a missing page acknowledges zero without writing",
        count == 0 and not torch.any(missing_pool.data),
        f"count={count}",
    )


def test_prepin_wiring() -> None:
    print("pre-pin wiring:")
    assembler = (
        base.ROOT / "srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py"
    ).read_text()
    attach = assembler.split("def attach_hybrid_pool_to_unified_cache")[1].split(
        "\ndef "
    )[0]
    plan_at = attach.find("plan_buffer_backing(")
    reserve_at = attach.find("BufferStagingBudget.from_plan(")
    build_at = attach.find("strategy.build(")
    check(
        "the backing plan is resolved before any host pool is built",
        -1 < plan_at < reserve_at < build_at,
        f"plan={plan_at} reserve={reserve_at} build={build_at}",
    )

    pipeline = (base.ROOT / "srt/mem_cache/buffer_mode/pipeline.py").read_text()
    build_fn = pipeline.split("def _build_staging_budget")[1].split("\ndef ")[0]
    check(
        "the pipeline adopts the pre-pin reservation and registers scratch",
        "_trial_staging_budget" in build_fn
        and "register_scratch" in build_fn
        and "enforce()" in build_fn,
    )

    controller = (base.ROOT / "srt/managers/cache_controller.py").read_text()
    generic = controller.split("def _generic_page_get(")[1].split(
        "def _generic_page_get_dummy"
    )[0]
    check(
        "the generic page get never allocates a pinned dummy",
        "get_dummy_flat_data_page" not in generic
        and "get_pageable_scratch_page" in generic,
    )
    storage = (base.ROOT / "srt/mem_cache/hicache_storage.py").read_text()
    read_page = storage.split("def _read_page(")[1].split("\ndef ")[0]
    check(
        "the file page read prefers pool segments over any scratch page",
        "_read_into_segments" in read_page
        and read_page.find("_read_into_segments") < read_page.find("scratch"),
    )
    for name, marker in (
        ("srt/mem_cache/pool_host/base.py", "def pinned_backing_bytes"),
        ("srt/mem_cache/pool_host/mha.py", "def page_contiguous_segments"),
        ("srt/mem_cache/pool_host/mamba.py", "def page_contiguous_segments"),
        ("srt/mem_cache/pool_host/qsa.py", "def plan_host_backing"),
        ("srt/mem_cache/memory_pool_host.py", "def page_contiguous_segments"),
        ("srt/mem_cache/hicache_storage.py", "def batch_get_segments"),
        ("srt/managers/cache_controller.py", "batch_get_segments"),
    ):
        check(
            f"{name} carries the new hook",
            marker in (base.ROOT / name).read_text(),
        )


def main() -> int:
    try:
        test_windowed_write()
        test_deferred_write_window()
        test_stalled_window_retry()
        test_duplicate_intent_dropped()
        test_failed_write_batch()
        test_windowed_restore()
        test_budget_accounting()
        test_deferred_window()
        test_missing_component()
        test_missing_recurrent()
        test_failed_transfer()
        test_aborted_window()
        test_aborted_h2d_nonfinal()
        test_aborted_h2d_final()
        _plan_math()
        test_preflight_budget()
        test_segment_contract()
        test_file_read_path()
        test_short_segment_write()
        test_short_write_compound_batch()
        test_generic_page_get()
        test_prepin_wiring()
        test_stats_readback()
    finally:
        import shutil

        for directory in base._TEMP_DIRS:
            shutil.rmtree(directory, ignore_errors=True)
    print(f"\n{base._CHECKS - len(base._FAILURES)}/{base._CHECKS} checks passed.")
    if base._FAILURES:
        print("FAILED:\n  - " + "\n  - ".join(base._FAILURES))
        return 1
    print("HiCache streamed window checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
