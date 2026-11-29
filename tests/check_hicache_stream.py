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
    windows plus their QSA/draft sidecars and one recurrent state, publishes
    with one insert after the last window copy and credits only at the final
    fill ack;
  * budget: the aggregate limit counts every unique host backing (idle,
    auxiliary, recurrent), refuses over-budget backing and leases, and the
    high-water readback tracks both directions;
  * incomplete write: a final storage batch the backend did not store keeps
    that window's KV belief and the recurrent state unpublished, leaves the
    earlier windows published, and frees staging, pin and lease;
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
  * readback: the trial scheduler stats carry the budget snapshot into the
    Prometheus gauges and stay zero without a buffer-mode pipeline.
"""

from __future__ import annotations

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


def _stream_env(kv_pages=1):
    env = base.make_pipeline(kv_pages=kv_pages)
    io = _wire_stream_env(env)
    write_stream(env)
    return env, io


def _restore_req():
    req = base.FakeReq()
    req.kv.holds_mamba = False
    return req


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
    submitted = drive_restore(env, req, op, info)
    check("streamed restore submitted", submitted is True)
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
    progressed = True
    for ack in list(pipeline._stream_load_acks):
        progressed = pipeline.try_finish_load_back(ack)
    state = pipeline.streamed_restores.get(handle)
    check(
        "a short arena defers the next window instead of settling",
        progressed is False and state is not None and state.deferred,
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


def main() -> int:
    try:
        test_windowed_write()
        test_failed_write_batch()
        test_windowed_restore()
        test_budget_accounting()
        test_deferred_window()
        test_missing_component()
        test_missing_recurrent()
        test_failed_transfer()
        test_aborted_window()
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
