#!/usr/bin/env python3
"""Buffer-only file HiCache: budgeted page-aligned windows both directions.

Trial-only (``SGLANG_BACKPORT_PROFILE=hicache-trial``).  Production images
keep the pin's single-span staging; this script asserts that when the profile
is production, so a mis-gated Dockerfile step fails the build instead of
silently changing serving.

At the pin the buffer-mode pipeline stages a whole write intent or a whole
storage hit in one host span, so any span larger than the transient arena is
permanently dropped (backup) or can never stage (restore).  This patch:

* adds one aggregate staging budget over every unique host backing the
  buffer-mode stack owns (idle pools, KV staging, SWA/recurrent/sidecar
  auxiliary staging), with a high-water readback and refusal of over-budget
  allocations;
* streams a write intent larger than the write window through page-aligned
  batches: one D2H launch, one storage write and one staging free per batch,
  the source pinned for the whole chain, each batch's beliefs published only
  at its own storage ack, auxiliary state written with the final batch and
  the final batch's KV belief withheld when that write is incomplete;
* streams a restore larger than the read window through page-aligned windows
  driven by the existing prefetch and load ack machinery: fetch window,
  H2D the window, free its staging at the fill ack, repeat, then publish with
  one insert and credit only at the final copy ack;
* frees every window, lease and request slot on a missing component, partial
  I/O or cancellation, publishing and crediting nothing;
* exposes the budget through the trial scheduler stats/Prometheus gauges.

Usage: python3 patch_hicache_stream.py [sglang-root]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def patch_file(path: Path, *replacements: tuple[str, str]) -> None:
    text = path.read_text()
    for old, new in replacements:
        if old not in text:
            raise SystemExit(f"anchor not found in {path}:\n{old[:400]}")
        if text.count(old) != 1:
            raise SystemExit(f"anchor is not unique in {path}:\n{old[:400]}")
        text = text.replace(old, new, 1)
    path.write_text(text)


def insert_before(path: Path, anchor: str, body: str) -> None:
    text = path.read_text()
    if anchor not in text:
        raise SystemExit(f"insert anchor not found in {path}:\n{anchor[:400]}")
    if text.count(anchor) != 1:
        raise SystemExit(f"anchor is not unique in {path}:\n{anchor[:400]}")
    path.write_text(text.replace(anchor, body + anchor, 1))


def patch_production(root: Path) -> None:
    """Assert the production guards are intact; change nothing."""
    src = root / "python/sglang/srt"
    pipeline = src / "mem_cache/buffer_mode/pipeline.py"
    cache = src / "mem_cache/unified_radix_cache.py"
    metrics = src / "observability/metrics_collector.py"
    text = pipeline.read_text()
    for marker in (
        "BufferStagingBudget",
        "streamed_backups",
        "streamed_restores",
        "HICACHE_STAGING_BUDGET_ENV",
    ):
        if marker in text:
            raise SystemExit(f"trial streaming helper leaked into production: {pipeline}")
    cache_text = cache.read_text()
    for marker in ("start_streamed_restore", "has_streamed_restore", "_streamed"):
        if marker in cache_text:
            raise SystemExit(f"trial streaming hook leaked into production: {cache}")
    if "hicache_staging" in metrics.read_text():
        raise SystemExit(f"trial staging gauges leaked into production: {metrics}")
    expected = "            supported = {ComponentType.FULL, ComponentType.SWA}"
    if expected not in cache_text:
        raise SystemExit(
            "production buffer-only fence changed unexpectedly in " f"{cache}"
        )
    if "ComponentType.MAMBA}" in cache_text:
        raise SystemExit(f"production tree unexpectedly admits Mamba: {cache}")
    scheduler = src / "managers/scheduler.py"
    sched = scheduler.read_text()
    if "and not self.enable_hierarchical_cache and not self.enable_hisparse" not in sched:
        raise SystemExit(f"production fsched guard changed unexpectedly: {scheduler}")
    if "_fsched_staged_eligible" in sched or "_fsched_hicache_trial_allowed" in sched:
        raise SystemExit(f"trial fsched hook leaked into production: {scheduler}")
    print("hicache-stream: production profile guards intact; no windowing applied")


# ---------------------------------------------------------------------------
# pipeline.py
# ---------------------------------------------------------------------------
PIPELINE_IMPORTS_OLD = """import logging
from array import array
from collections import deque
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HICACHE_WRITE_STAGING_POOL_FRACTION
"""

PIPELINE_IMPORTS_NEW = """import logging
import os
from array import array
from collections import deque
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import (
    HICACHE_WRITE_STAGING_POOL_FRACTION,
    PrefetchOperation,
)
"""

BUDGET_BODY = '''logger = logging.getLogger(__name__)

# ---- aggregate buffer-mode staging budget (trial patch 67) ----
#
# One byte budget over every unique host backing the buffer-mode stack owns:
# idle pools, per-window KV staging and auxiliary (SWA/recurrent/sidecar)
# staging, including the recurrent state.  ``limit_bytes == 0`` keeps the
# pin's behavior (no cap) but the high-water readback stays available.
HICACHE_STAGING_BUDGET_ENV = "SGLANG_HICACHE_STAGING_BUDGET_BYTES"

# Synthetic ack ids live far below every node / operation id so a windowed
# transfer can never collide with a real ack in the same tables.
STREAM_WRITE_ACK_BASE = -(1 << 48)
STREAM_LOAD_ACK_BASE = -(1 << 40)


def _staging_budget_limit_bytes() -> int:
    raw = os.environ.get(HICACHE_STAGING_BUDGET_ENV, "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Ignoring %s=%r: expected an integer byte limit",
            HICACHE_STAGING_BUDGET_ENV,
            raw,
        )
        return 0


class BufferStagingBudgetExceeded(RuntimeError):
    """The configured aggregate staging backing exceeds its budget."""


class BufferStagingBudget:
    """Aggregate byte cap plus high-water readback for buffer-mode staging.

    ``register`` records each unique host pool's real pinned backing once
    (keyed by pool object identity, so a sidecar that aliases another pool's
    slots is not double-counted).  ``lease``/``release`` track the transient
    window bytes on top; an over-budget lease is refused with a counter.
    """

    def __init__(self, limit_bytes: int, kv_page_bytes: int):
        self.limit_bytes = max(0, int(limit_bytes))
        self.kv_page_bytes = max(1, int(kv_page_bytes))
        self._backing: dict[int, tuple[str, int]] = {}
        self.backing_bytes = 0
        self.leased_bytes = 0
        self.peak_leased_bytes = 0
        self.windows_write = 0
        self.windows_read = 0
        self.refusals = 0

    def register(self, name, host_pool) -> None:
        key = id(host_pool)
        if key in self._backing:
            return
        size = int(getattr(host_pool, "size", 0) or 0)
        per_token = int(getattr(host_pool, "size_per_token", 0) or 0)
        nbytes = max(0, size * per_token)
        self._backing[key] = (str(name), nbytes)
        self.backing_bytes += nbytes

    def can_lease(self, nbytes: int) -> bool:
        if nbytes <= 0:
            return True
        if not self.limit_bytes:
            return True
        return self.leased_bytes + int(nbytes) <= self.limit_bytes

    def lease(self, nbytes: int, direction: str) -> bool:
        if not self.can_lease(nbytes):
            self.refusals += 1
            logger.warning(
                "HiCache staging budget refused a %s lease: leased=%d "
                "want=%d limit=%d backing=%d",
                direction,
                self.leased_bytes,
                nbytes,
                self.limit_bytes,
                self.backing_bytes,
            )
            return False
        self.leased_bytes += max(0, int(nbytes))
        self.peak_leased_bytes = max(self.peak_leased_bytes, self.leased_bytes)
        return True

    def release(self, nbytes: int) -> None:
        self.leased_bytes = max(0, self.leased_bytes - max(0, int(nbytes)))

    def snapshot(self) -> dict:
        return {
            "limit_bytes": self.limit_bytes,
            "backing_bytes": self.backing_bytes,
            "high_water_bytes": self.peak_leased_bytes,
            "leased_bytes": self.leased_bytes,
            "windows_write": self.windows_write,
            "windows_read": self.windows_read,
            "refusals": self.refusals,
            "pools": dict(self._backing.values()),
        }

    def describe(self) -> str:
        return ", ".join(
            f"{name}={nbytes}" for name, nbytes in sorted(self._backing.values())
        )
'''

INTENT_OLD = """    snapshot: BufferBackupSnapshot


class _UnifiedBufferBackupEntry(msgspec.Struct):"""

INTENT_NEW = """    snapshot: BufferBackupSnapshot
    # >0: this intent streams through page-aligned batches of this many KV
    # pages (0 = one launch, the pin's path).
    stream_pages: int = 0


class _UnifiedBufferBackupEntry(msgspec.Struct):"""

ENTRY_OLD = """    intent: _UnifiedBackupIntent
    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    lock_params: DecLockRefParams
    keys_by_pool: Optional[dict[str, list[str]]] = None
    storage_xfers: Optional[list[PoolTransfer]] = None
"""

ENTRY_NEW = """    intent: _UnifiedBackupIntent
    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    lock_params: Optional[DecLockRefParams]
    keys_by_pool: Optional[dict[str, list[str]]] = None
    storage_xfers: Optional[list[PoolTransfer]] = None
    # Set only on a window of a streamed backup: (first page, page count),
    # the window's budget lease and its synthetic ack id.  The source pin is
    # held once by the stream group, not per window.
    stream_batch: Optional[tuple[int, int]] = None
    stream_lease: int = 0
    stream_ack: Optional[int] = None
"""

STAGED_OLD = """    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    hash_values: list[str]
    operation_id: int


class _OngoingBufferLoadBack(msgspec.Struct):"""

STAGED_NEW = """    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    hash_values: list[str]
    operation_id: int
    # Set only for a streamed restore: the device KV windows already copied
    # from storage (one per window, freed on drop/abort), the derived sidecar
    # device slices copied with them, and the auxiliary staging lease that
    # lives until the final admission copy ack.
    device_indices: Optional[torch.Tensor] = None
    device_aux: Optional[list[tuple[PoolName, torch.Tensor]]] = None
    stream_lease: int = 0


class _OngoingBufferLoadBack(msgspec.Struct):"""

ONGOING_OLD = """    hash_values: list[str]
    aux_device_releases: list[tuple[PoolName, torch.Tensor]]


class _AnchorLock(msgspec.Struct):"""

ONGOING_NEW = """    hash_values: list[str]
    aux_device_releases: list[tuple[PoolName, torch.Tensor]]
    lease_bytes: int = 0


class _AnchorLock(msgspec.Struct):"""

STREAM_STRUCTS = '''class _StreamedBackupBatch(msgspec.Struct):
    """One launched window of a streamed backup."""

    first_page: int
    pages: int
    ack_id: int
    lease: int


class _StreamedBackup(msgspec.Struct):
    """A write intent larger than the write window, split into batches.

    ``device_value`` snapshots the node's device rows at launch and the
    source pin (``lock_params``) keeps them alive for the whole chain.  At
    most one batch is in flight, so the arena holds one window.
    """

    snapshot: BufferBackupSnapshot
    device_value: torch.Tensor
    comp_xfers: dict[ComponentType, list[PoolTransfer]]
    ranges: list[tuple[int, int]]
    next_range: int
    lock_params: DecLockRefParams
    batch: Optional[_StreamedBackupBatch]


class _StreamedRestore(msgspec.Struct):
    """A storage hit larger than the read window, restored window by window.

    Phases: ``fetch`` (one prefetch op in flight for the current window),
    ``consume`` (fetched, waiting for device slots), ``load`` (window H2D
    queued, waiting for its fill ack), ``ready`` (all windows device-resident
    and parked as a staged prefetch), ``failed``.
    """

    request: CacheRequestHandle
    operation: object
    key_tokens: array
    extra_key: Optional[str]
    cache_salt: Optional[str]
    is_bigram: bool
    matched_len: int
    num_tokens: int
    hash_values: list[str]
    prefix_keys: Optional[list[str]]
    last_hash: Optional[str]
    all_hash_values: Optional[list[str]]
    storage_start: int
    ranges: list[tuple[int, int]]
    sidecar_kv: list[tuple[PoolName, PoolHitPolicy]]
    sidecar_other: list[PoolTransfer]
    next_range: int
    phase: str
    inflight: bool
    host_indices: Optional[torch.Tensor]
    fetch_hashes: list[str]
    fetch_aux: list[PoolTransfer]
    window_tokens: int
    prefetch_tokens: int
    lease_bytes: int
    aux_staging: list[PoolTransfer]
    aux_lease: int
    windows: list[torch.Tensor]
    aux_device: list[tuple[PoolName, torch.Tensor]]
    load_ack: int
    # The previous window's H2D completed but the next window's staging did
    # not fit yet; the next progress tick retries it instead of settling.
    deferred: bool = False


class _AnchorLock(msgspec.Struct):'''

INIT_OLD = """        self.reset()

    # Arbitrary: a deferral means the admission budget and the allocator disagree"""

INIT_NEW = """        self.staging_budget = self._build_staging_budget()
        self.reset()

    def _build_staging_budget(self) -> BufferStagingBudget:
        \"\"\"Register every unique host pool's real pinned backing, once.

        Idle pools and auxiliary pools count even while unused and the
        recurrent pool is registered like any other: the budget caps backing,
        not traffic.  An over-budget configuration refuses to start instead
        of silently over-allocating.
        \"\"\"
        host = self._cache.cache_controller.mem_pool_host
        kv_entry = host.entry_map[PoolName.KV]
        budget = BufferStagingBudget(
            limit_bytes=_staging_budget_limit_bytes(),
            kv_page_bytes=max(
                1,
                int(kv_entry.host_pool.page_size)
                * int(kv_entry.host_pool.size_per_token),
            ),
        )
        for name, entry in host.entry_map.items():
            budget.register(name, entry.host_pool)
        if budget.limit_bytes and budget.backing_bytes > budget.limit_bytes:
            raise BufferStagingBudgetExceeded(
                "HiCache buffer-mode host backing "
                f"{budget.backing_bytes} bytes exceeds "
                f"{HICACHE_STAGING_BUDGET_ENV}={budget.limit_bytes} "
                f"({budget.describe()})"
            )
        logger.info(
            "HiCache staging budget: limit=%d backing=%d (%s)",
            budget.limit_bytes,
            budget.backing_bytes,
            budget.describe(),
        )
        return budget

    # Arbitrary: a deferral means the admission budget and the allocator disagree"""

RESET_OLD = """        self.anchor_locks: dict[CacheRequestHandle, _AnchorLock] = {}
        self.anchor_locked_tokens_ = 0
        self._anchor_lock_cap_skips = 0
"""

RESET_NEW = """        self.anchor_locks: dict[CacheRequestHandle, _AnchorLock] = {}
        self.anchor_locked_tokens_ = 0
        self._anchor_lock_cap_skips = 0
        # Streamed (windowed) transfers, trial patch 67.  A write intent /
        # storage hit larger than its window lives here across acks; the
        # per-window entries above still own each batch's staging.
        self.streamed_backups: dict[NodeId, _StreamedBackup] = {}
        self.streamed_restores: dict[CacheRequestHandle, _StreamedRestore] = {}
        self._stream_load_acks: dict[int, _StreamedRestore] = {}
        self._stream_ack_counter = 0
        self._stream_load_counter = 0
"""

IDLE_OLD = """            or self.ongoing_write_through
            or self.ongoing_backup
        )
"""

IDLE_NEW = """            or self.ongoing_write_through
            or self.ongoing_backup
            or self.streamed_backups
            or self.streamed_restores
            or self._stream_load_acks
        )
"""

ENQUEUE_OLD = """        if not self._backup_parent_covered(state) or self._backup_oversize(
            snapshot.node_id, snapshot.hash_values, intent_tokens
        ):
            self._log_backup_dropped(intent_tokens)
            return

        intent = _UnifiedBackupIntent(snapshot=snapshot)
        self.pending_write_queue.append(intent)"""

ENQUEUE_NEW = """        stream_pages = self._backup_stream_pages(snapshot, intent_tokens)
        if not self._backup_parent_covered(state) or stream_pages is None:
            self._log_backup_dropped(intent_tokens)
            return

        intent = _UnifiedBackupIntent(snapshot=snapshot, stream_pages=stream_pages)
        self.pending_write_queue.append(intent)"""

FLUSH_OLD = """            device_value, comp_xfers = self._cache.tree_core.build_backup_spec(
                snapshot.node_id
            )
            sizing_xfers = self._build_aux_staging_transfers(
                snapshot.node_id, snapshot.hash_values, comp_xfers
            )
            if self._backup_oversize(
                snapshot.node_id,
                snapshot.hash_values,
                intent_tokens,
                sizing_xfers,
            ):
                # A permanently unstageable head must not block the queue.
                self.pending_write_queue.popleft()
                self.inflight_backup_node_ids.discard(snapshot.node_id)
                self.write_backlog_tokens_ -= intent_tokens
                self._log_backup_dropped(intent_tokens)
                continue
            if self._aux_budget_blocked(intent, sizing_xfers):
                # An aux pool lacks staging headroom: yield at the gate
                # instead of failing the alloc inside cc.write; acks free
                # aux staging, retry next round.
                break
            if not self._launch_backup_intent(intent, device_value, comp_xfers):
                # Pool full of in-flight staging and nothing reclaimable
                # (the tree never holds host values in buffer mode):
                # defer, head-of-line; pending acks will free slots.
                break
            self.pending_write_queue.popleft()"""

FLUSH_NEW = """            device_value, comp_xfers = self._cache.tree_core.build_backup_spec(
                snapshot.node_id
            )
            sizing_xfers = self._build_aux_staging_transfers(
                snapshot.node_id, snapshot.hash_values, comp_xfers
            )
            if intent.stream_pages:
                # A streamed intent was sized (window + aux tail) at
                # admission; its later windows launch from their acks.
                if not self._launch_streamed_backup(intent, device_value, comp_xfers):
                    break
                self.pending_write_queue.popleft()
                continue
            if self._backup_oversize(
                snapshot.node_id,
                snapshot.hash_values,
                intent_tokens,
                sizing_xfers,
            ):
                # A permanently unstageable head must not block the queue.
                self.pending_write_queue.popleft()
                self.inflight_backup_node_ids.discard(snapshot.node_id)
                self.write_backlog_tokens_ -= intent_tokens
                self._log_backup_dropped(intent_tokens)
                continue
            if self._aux_budget_blocked(intent, sizing_xfers):
                # An aux pool lacks staging headroom: yield at the gate
                # instead of failing the alloc inside cc.write; acks free
                # aux staging, retry next round.
                break
            if not self._launch_backup_intent(intent, device_value, comp_xfers):
                # Pool full of in-flight staging and nothing reclaimable
                # (the tree never holds host values in buffer mode):
                # defer, head-of-line; pending acks will free slots.
                break
            self.pending_write_queue.popleft()"""

FINISH_ACK_OLD = """        entry = self.ongoing_write_through.pop(ack_id)
        intent = entry.intent
        snapshot = intent.snapshot
        self._cache.dec_lock_ref(snapshot.node_id, entry.lock_params)
"""

FINISH_ACK_NEW = """        entry = self.ongoing_write_through.pop(ack_id)
        intent = entry.intent
        snapshot = intent.snapshot
        if entry.lock_params is not None:
            # A streamed batch rides the group's single source pin: the device
            # rows must stay alive until the last batch's D2H completes.
            self._cache.dec_lock_ref(snapshot.node_id, entry.lock_params)
"""

STORAGE_ACK_OLD = """    def finish_storage_write_ack(self, operation_id: int) -> None:
        \"\"\"Storage write acked (rank-synced drain): free the entry's staging
        outright. Existence entries are added unconditionally
        (completed_tokens can diverge across ranks under backend failure) to
        keep admission decisions TP-deterministic. No-op for operations this
        pipeline does not own (e.g. acks for already-reset state).\"\"\"
        entry = self.ongoing_backup.pop(operation_id, None)
        if entry is None:
            return
"""

STORAGE_ACK_NEW = """    def finish_storage_write_ack(
        self, operation_id: int, completed_tokens: Optional[int] = None
    ) -> None:
        \"\"\"Storage write acked (rank-synced drain): free the entry's staging
        outright. Existence entries are added unconditionally
        (completed_tokens can diverge across ranks under backend failure) to
        keep admission decisions TP-deterministic. A streamed batch instead
        publishes only its own complete window and aborts the chain on a
        short write. No-op for operations this pipeline does not own (e.g.
        acks for already-reset state).\"\"\"
        entry = self.ongoing_backup.pop(operation_id, None)
        if entry is None:
            return
        if entry.stream_batch is not None:
            self._complete_stream_batch(entry, completed_tokens)
            return
"""

WRITE_METHODS = '''    # ---- streamed backup (intent larger than the write window) ----

    def _next_stream_ack(self) -> int:
        self._stream_ack_counter += 1
        return STREAM_WRITE_ACK_BASE - self._stream_ack_counter

    def _next_stream_load_ack(self) -> int:
        self._stream_load_counter += 1
        return STREAM_LOAD_ACK_BASE - self._stream_load_counter

    def _budget_window_pages(self) -> int:
        budget = self.staging_budget
        if not budget.limit_bytes:
            return 1 << 30
        free = max(0, budget.limit_bytes - budget.leased_bytes)
        return free // budget.kv_page_bytes

    def _write_window_pages(self) -> int:
        cc = self._cache.cache_controller
        page = self._cache.page_size
        pool_tokens = cc.mem_pool_host.size
        live_cap = max(
            int(HICACHE_WRITE_STAGING_POOL_FRACTION * pool_tokens),
            pool_tokens - cc.prefetch_tokens_occupied - pool_tokens // 10,
        )
        return min(max(0, live_cap // page), self._budget_window_pages())

    def _read_window_pages(self) -> int:
        cc = self._cache.cache_controller
        page = self._cache.page_size
        pool_pages = max(1, cc.mem_pool_host.size // page)
        # Keep one page of slack for the final window's auxiliary staging
        # headroom and any other in-flight fetch.
        return min(max(1, pool_pages - 1), self._budget_window_pages())

    @staticmethod
    def _plan_ranges(pages: int, window: int, aux_pages: int) -> Optional[list]:
        """Page-aligned windows; the last one carries the auxiliary tail.

        Every window is at most ``window`` pages and the final window is at
        least ``aux_pages`` so the trailing-state keys line up with it.
        """
        if window <= 0 or pages <= 0:
            return None
        if aux_pages > window:
            return None
        ranges = [(i, min(i + window, pages)) for i in range(0, pages, window)]
        if len(ranges) > 1 and ranges[-1][1] - ranges[-1][0] < aux_pages:
            last_start = ranges[-1][1] - aux_pages
            if last_start <= ranges[-2][0]:
                return None
            ranges[-2] = (ranges[-2][0], last_start)
            ranges[-1] = (last_start, ranges[-1][1])
        return ranges

    def _backup_stream_pages(
        self, snapshot: BufferBackupSnapshot, intent_tokens: int
    ) -> Optional[int]:
        """0 = one launch, >0 = stream in windows, None = drop as oversize."""
        page = self._cache.page_size
        pages = len(snapshot.hash_values)
        aux = self._build_aux_staging_transfers(snapshot.node_id, snapshot.hash_values)
        # A pool that cannot hold its trailing window can never stage this
        # node, streamed or not: keep the pin's drop.
        if self._backup_oversize(snapshot.node_id, snapshot.hash_values, 0, aux):
            return None
        window = self._write_window_pages()
        if pages <= window:
            if intent_tokens > self._cache.cache_controller.mem_pool_host.size:
                return None
            return 0
        if window <= 0:
            return None
        cc = self._cache.cache_controller
        aux_pages = 0
        for t in aux:
            entry = cc.mem_pool_host.entry_map.get(t.name)
            if entry is None:
                continue
            aux_pages = max(
                aux_pages,
                (len(t.keys) * entry.host_pool.page_size) // page,
            )
        if self._plan_ranges(pages, window, aux_pages) is None:
            return None
        return window

    def _launch_streamed_backup(
        self,
        intent: _UnifiedBackupIntent,
        device_value: torch.Tensor,
        comp_xfers: dict[ComponentType, list[PoolTransfer]],
    ) -> bool:
        """Start the batch chain for an admitted oversize intent."""
        cache = self._cache
        snapshot = intent.snapshot
        page = cache.page_size
        pages = len(snapshot.hash_values)
        cc = cache.cache_controller
        aux_pages = 0
        for xfers in comp_xfers.values():
            for t in xfers:
                entry = cc.mem_pool_host.entry_map.get(t.name)
                if entry is None:
                    continue
                aux_pages = max(
                    aux_pages,
                    (len(t.device_indices) // entry.host_pool.page_size)
                    * entry.host_pool.page_size
                    // page,
                )
        ranges = self._plan_ranges(pages, intent.stream_pages, aux_pages)
        if ranges is None:
            self._log_backup_dropped(pages * page)
            return False
        group = _StreamedBackup(
            snapshot=snapshot,
            device_value=device_value,
            comp_xfers=comp_xfers,
            ranges=ranges,
            next_range=0,
            lock_params=cache.inc_lock_ref(snapshot.node_id).to_dec_params(),
            batch=None,
        )
        self.streamed_backups[snapshot.node_id] = group
        self.write_backlog_tokens_ -= pages * page
        return self._launch_stream_batch(group)

    def _launch_stream_batch(self, group: _StreamedBackup) -> bool:
        """Launch the next page-aligned batch: lease, D2H, storage at ack."""
        cache = self._cache
        cc = cache.cache_controller
        snapshot = group.snapshot
        page = cache.page_size
        node_id = snapshot.node_id
        if group.next_range >= len(group.ranges):
            return self._finish_stream_group(group, True)
        first, end = group.ranges[group.next_range]
        pages = end - first
        lease = pages * self.staging_budget.kv_page_bytes
        if not self.staging_budget.lease(lease, "write"):
            return self._finish_stream_group(group, False, "budget")
        device_slice = group.device_value[first * page : end * page]
        final = end == len(snapshot.hash_values)
        comps = group.comp_xfers if final else {}
        aux = [x for xfers in comps.values() for x in xfers]
        # Sidecars ride every batch (their pages are KV-derived); component
        # state (recurrent/SWA) attaches to the batch holding the tail.
        aux.extend(cache._build_backup_sidecar(device_slice, comps))
        ack_id = self._next_stream_ack()
        host_indices = cc.write(
            device_slice,
            node_id=ack_id,
            extra_pools=aux or None,
        )
        if host_indices is None:
            self.staging_budget.release(lease)
            return self._finish_stream_group(group, False, "staging")
        window_hashes = list(snapshot.hash_values[first:end])
        prefix_keys = snapshot.prefix_keys
        if prefix_keys is not None:
            prefix_keys = list(prefix_keys) + list(snapshot.hash_values[:first])
        window_key = RadixKey(
            array("q", list(snapshot.key.token_ids[first * page : end * page])),
            extra_key=snapshot.key.extra_key,
            is_bigram=snapshot.key.is_bigram,
            cache_salt=snapshot.key.cache_salt,
        )
        batch_snapshot = BufferBackupSnapshot(
            node_id=node_id,
            parent_node_id=snapshot.parent_node_id,
            parent_is_root=snapshot.parent_is_root,
            parent_last_hash=snapshot.parent_last_hash,
            hash_values=window_hashes,
            key=window_key,
            prefix_keys=prefix_keys,
        )
        group.batch = _StreamedBackupBatch(
            first_page=first, pages=pages, ack_id=ack_id, lease=lease
        )
        group.next_range += 1
        _track_content_refs(self.inflight_backup_hashes, window_hashes)
        self.ongoing_write_through[ack_id] = _UnifiedBufferBackupEntry(
            intent=_UnifiedBackupIntent(snapshot=batch_snapshot),
            host_indices=host_indices,
            aux_xfers=aux,
            lock_params=None,
            stream_batch=(first, pages),
            stream_lease=lease,
            stream_ack=ack_id,
        )
        self.write_staged_tokens_ += len(host_indices)
        return True

    def _complete_stream_batch(
        self, entry: _UnifiedBufferBackupEntry, completed_tokens: Optional[int]
    ) -> None:
        cache = self._cache
        snapshot = entry.intent.snapshot
        node_id = snapshot.node_id
        pages = entry.stream_batch[1]
        ok = completed_tokens is None or completed_tokens >= pages * cache.page_size
        if ok and entry.keys_by_pool:
            beliefs = cache.storage_existence_cache
            for pool, keys in entry.keys_by_pool.items():
                beliefs.add(pool, keys)
        self._free_staging_now(entry.host_indices, entry.aux_xfers)
        self.write_staged_tokens_ -= len(entry.host_indices)
        self.staging_budget.release(entry.stream_lease)
        if ok:
            self.staging_budget.windows_write += 1
        _untrack_content_refs(self.inflight_backup_hashes, snapshot.hash_values)
        group = self.streamed_backups.get(node_id)
        if group is None:
            return
        group.batch = None
        if not ok:
            self._finish_stream_group(group, False, "storage_transfer")
            return
        if group.next_range < len(group.ranges):
            self._launch_stream_batch(group)
        else:
            self._finish_stream_group(group, True)

    def _finish_stream_group(
        self, group: _StreamedBackup, ok: bool, reason: Optional[str] = None
    ) -> bool:
        cache = self._cache
        node_id = group.snapshot.node_id
        if group.lock_params is not None:
            cache.dec_lock_ref(node_id, group.lock_params)
            group.lock_params = None
        self.inflight_backup_node_ids.discard(node_id)
        self.streamed_backups.pop(node_id, None)
        if not ok:
            # Count the windows that will never be written, not zero: the
            # dropped-token metric is how a real run notices a short store.
            page = cache.page_size
            dropped = sum(end - first for first, end in group.ranges[group.next_range:])
            self._log_backup_dropped(dropped * page)
            logger.warning(
                "HiCache streamed backup aborted node=%s reason=%s pages=%d "
                "windows=%d",
                node_id,
                reason,
                len(group.snapshot.hash_values),
                len(group.ranges),
            )
        return ok

'''

RELEASE_HOLD_OLD = """        self._cache._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
        self._free_staging_now(staged.host_indices, staged.aux_xfers)
        self._cache.cache_controller.prefetch_tokens_occupied -= staged.occupied_tokens
        return True"""

RELEASE_HOLD_NEW = """        self._cache._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
        self._free_staging_now(staged.host_indices, staged.aux_xfers)
        if staged.device_indices is not None:
            self._release_streamed_device(staged)
        self._cache.cache_controller.prefetch_tokens_occupied -= staged.occupied_tokens
        return True

    def _release_streamed_device(self, staged: _StagedPrefetch) -> None:
        \"\"\"Free a streamed restore's pre-loaded device windows and lease.\"\"\"
        cache = self._cache
        cc = cache.cache_controller
        device = staged.device_indices
        if device is not None and device.numel() > 0:
            cache.token_to_kv_pool_allocator.free(device)
        for name, indices in staged.device_aux or ():
            entry = cc.mem_pool_host.entry_map.get(name)
            if entry is None:
                continue
            free_fn = entry.device_free_fn or entry.device_pool.free
            free_fn(indices)
        if staged.stream_lease:
            self.staging_budget.release(staged.stream_lease)
            staged.stream_lease = 0
        staged.device_indices = None
        staged.device_aux = None"""

LOAD_BACK_OLD = """        # Evict-before-alloc (mirrors _load_back_transfers): the budget gate
        # counts evictable pages, but cc.load draws from free slots only.
        if cache.supports_swa():
            avail = cache.token_to_kv_pool_allocator.full_available_size()
        else:
            avail = cache.token_to_kv_pool_allocator.available_size()
        if avail < load_tokens:
            needed = load_tokens - avail
            cache.evict_for_alloc(EvictParams(num_tokens=needed))
            if cache.supports_swa():
                avail = cache.token_to_kv_pool_allocator.full_available_size()
            else:
                avail = cache.token_to_kv_pool_allocator.available_size()
            if avail < load_tokens:
                return self.defer_staged_admission(req, "full")

        load_back_id = -(f.operation_id) - 1
"""

LOAD_BACK_NEW = """        # A streamed restore already owns its device KV windows: they left
        # the free list at each window's fill, so the admission gate must not
        # count them again (and evicting for them would over-free).
        streamed_device = f.device_indices
        if streamed_device is not None:
            assert len(streamed_device) == load_tokens, (
                f"streamed span changed req={req.rid}: "
                f"staged={len(streamed_device)} plan={load_tokens}"
            )
        else:
            # Evict-before-alloc (mirrors _load_back_transfers): the budget
            # gate counts evictable pages, but cc.load draws from free slots
            # only.
            if cache.supports_swa():
                avail = cache.token_to_kv_pool_allocator.full_available_size()
            else:
                avail = cache.token_to_kv_pool_allocator.available_size()
            if avail < load_tokens:
                needed = load_tokens - avail
                cache.evict_for_alloc(EvictParams(num_tokens=needed))
                if cache.supports_swa():
                    avail = cache.token_to_kv_pool_allocator.full_available_size()
                else:
                    avail = cache.token_to_kv_pool_allocator.available_size()
                if avail < load_tokens:
                    return self.defer_staged_admission(req, "full")

        load_back_id = -(f.operation_id) - 1
"""

CC_LOAD_OLD = """        device_indices = cc.load(
            host_indices=f.host_indices[trim_tokens:],
            node_id=load_back_id,
            extra_pools=load_xfers or None,
        )
        for load_context in component_load_contexts:
            load_context.finalize_allocation(success=device_indices is not None)
        if device_indices is None:
            # load() allocates all pools atomically before queueing H2D, so the
            # staged host buffers remain reusable after either pool is short.
            return self.defer_staged_admission(req, "full_or_aux")
"""

CC_LOAD_NEW = """        if streamed_device is not None:
            # KV is already device-resident: this op only copies the final
            # auxiliary state (recurrent node copy + request slot, SWA window)
            # from its staged host slots.  The trim head is ours alone.
            if trim_tokens:
                self._release_streamed_trim(f, trim_tokens)
            kv_host = torch.empty(0, dtype=torch.int64)
        else:
            kv_host = f.host_indices[trim_tokens:]
        loaded_kv = cc.load(
            host_indices=kv_host,
            node_id=load_back_id,
            extra_pools=load_xfers or None,
        )
        for load_context in component_load_contexts:
            load_context.finalize_allocation(success=loaded_kv is not None)
        if loaded_kv is None:
            # load() allocates all pools atomically before queueing H2D, so the
            # staged host buffers remain reusable after either pool is short.
            return self.defer_staged_admission(req, "full_or_aux")
        device_indices = streamed_device if streamed_device is not None else loaded_kv
"""

ONGOING_REG_OLD = """        self.ongoing_buffer_load_back[load_back_id] = _OngoingBufferLoadBack(
            request=f.request,
            num_tokens=load_tokens,
            occupied_tokens=f.occupied_tokens,
            aux_xfers=f.aux_xfers,
            # The full staged bounce (not the trimmed H2D source): the ack
            # frees it whole, trimmed head included.
            host_indices=f.host_indices,
            hash_values=f.hash_values,
            aux_device_releases=aux_device_releases,
        )
"""

ONGOING_REG_NEW = """        stream_lease = f.stream_lease
        f.stream_lease = 0
        self.ongoing_buffer_load_back[load_back_id] = _OngoingBufferLoadBack(
            request=f.request,
            num_tokens=load_tokens,
            occupied_tokens=f.occupied_tokens,
            aux_xfers=f.aux_xfers,
            # The full staged bounce (not the trimmed H2D source): the ack
            # frees it whole, trimmed head included.  A streamed restore has
            # no KV bounce left; its auxiliary staging lives until this ack.
            host_indices=f.host_indices if streamed_device is None else kv_host,
            hash_values=f.hash_values,
            aux_device_releases=aux_device_releases,
            lease_bytes=stream_lease,
        )
"""

TRY_FINISH_OLD = """        f = self.ongoing_buffer_load_back.pop(ack_id, None)
        if f is None:
            return False
        cache = self._cache
        cc = cache.cache_controller

        # The H2D consumed the bounce buffers; free them outright.
        self._free_staging_now(f.host_indices, f.aux_xfers)
"""

TRY_FINISH_NEW = """        streamed = self._try_finish_stream_load(ack_id)
        if streamed is not None:
            return streamed
        f = self.ongoing_buffer_load_back.pop(ack_id, None)
        if f is None:
            return False
        cache = self._cache
        cc = cache.cache_controller

        # The H2D consumed the bounce buffers; free them outright.
        self._free_staging_now(f.host_indices, f.aux_xfers)
        if f.lease_bytes:
            self.staging_budget.release(f.lease_bytes)
"""

READ_METHODS = '''    # ---- streamed restore (storage hit larger than the read window) ----

    def has_streamed_restore(self, request: CacheRequestHandle) -> bool:
        return request in self.streamed_restores

    def active_streamed_restore(self, request: CacheRequestHandle):
        return self.streamed_restores.get(request)

    def is_streamed_restore_operation(self, operation) -> bool:
        # Marker on the op itself: a window's ACK can arrive after the state
        # was parked or aborted, and it must never reach the generic
        # single-span handler.
        return bool(getattr(operation, "streamed_window", False))

    def release_stream_window_prefix(self, operation) -> None:
        """Free an aborted window's fetched prefix; the ACK owns the tail."""
        if getattr(operation, "stream_host_prefix_released", False):
            return
        operation.stream_host_prefix_released = True
        host_indices = operation.host_indices
        if host_indices is None or host_indices.numel() == 0:
            return
        completed = min(
            int(getattr(operation, "completed_tokens", 0) or 0), len(host_indices)
        )
        if completed > 0:
            self._free_staging_now(host_indices[:completed], [])

    def stream_restore_window_pages(self, hit_tokens: int) -> int:
        """Windows per hit: 0 when the hit fits one transfer unchanged."""
        page = self._cache.page_size
        window = self._read_window_pages()
        if window <= 0:
            return 0
        return window if hit_tokens // page > window else 0

    def start_streamed_restore(
        self,
        request: CacheRequestHandle,
        info,
        operation,
        hit_tokens: int,
    ) -> Optional[bool]:
        """Route an oversize hit through windows.

        Returns None when the hit fits the pin's single-span path, True when a
        window fetch was submitted, False when the window must be parked and
        retried (the caller releases the anchor and parks the hit).
        """
        state = self.streamed_restores.get(request)
        if state is not None:
            if self._submit_stream_window(state):
                return True
            self.release_anchor_lock(request)
            return False
        page = self._cache.page_size
        window = self.stream_restore_window_pages(hit_tokens)
        if window == 0:
            return None
        pages = hit_tokens // page
        cc = self._cache.cache_controller
        prefix_tokens, extra_key, cache_salt = self._prefetch_prefix_ctx[request]
        prefetch_key = info.prefetch_key
        aux_pages = 0
        for xfers in info.comp_xfers.values():
            for t in xfers:
                aux_pages = max(aux_pages, len(t.keys or ()))
        ranges = self._plan_ranges(pages, window, aux_pages)
        if ranges is None:
            self._cache._log_storage_prefetch_deferred(hit_tokens, "window_aux")
            self.release_anchor_lock(request)
            return False
        sidecar_kv = []
        sidecar_other = []
        for transfer in operation.pool_transfers or ():
            if transfer.indices_from_pool == PoolName.KV:
                sidecar_kv.append((transfer.name, transfer.hit_policy))
            elif transfer.indices_from_pool is not None:
                sidecar_other.append(transfer)
        key_tokens = array(
            "q",
            list(prefix_tokens)
            + list(
                prefetch_key.token_ids[
                    : hit_tokens + int(prefetch_key.is_bigram)
                ]
            ),
        )
        state = _StreamedRestore(
            request=request,
            operation=operation,
            key_tokens=key_tokens,
            extra_key=prefetch_key.extra_key,
            cache_salt=prefetch_key.cache_salt,
            is_bigram=prefetch_key.is_bigram,
            matched_len=len(prefix_tokens),
            num_tokens=hit_tokens,
            hash_values=list(operation.hash_value[:pages]),
            prefix_keys=(
                list(operation.prefix_keys) if operation.prefix_keys else None
            ),
            last_hash=operation.last_hash,
            all_hash_values=(
                list(operation.all_hash_values)
                if operation.all_hash_values is not None
                else None
            ),
            storage_start=operation.storage_start,
            ranges=ranges,
            sidecar_kv=sidecar_kv,
            sidecar_other=sidecar_other,
            next_range=0,
            phase="fetch",
            inflight=False,
            host_indices=None,
            fetch_hashes=[],
            fetch_aux=[],
            window_tokens=0,
            prefetch_tokens=0,
            lease_bytes=0,
            aux_staging=[],
            aux_lease=0,
            windows=[],
            aux_device=[],
            load_ack=0,
        )
        self.streamed_restores[request] = state
        if not self._submit_stream_window(state):
            self.streamed_restores.pop(request, None)
            self.release_anchor_lock(request)
            self._cache._log_storage_prefetch_deferred(hit_tokens, "window_capacity")
            return False
        return True

    def _submit_stream_window(self, state: _StreamedRestore) -> bool:
        """Fetch the next window into the arena (one window in flight)."""
        cache = self._cache
        cc = cache.cache_controller
        page = cache.page_size
        request = state.request
        first, end = state.ranges[state.next_range]
        pages = end - first
        final = end == len(state.hash_values)
        tokens = pages * page
        lease = pages * self.staging_budget.kv_page_bytes
        if not self.staging_budget.lease(lease, "read"):
            self._fail_streamed_restore(state, "budget")
            return False
        host_indices = cc.mem_pool_host.alloc(tokens)
        if host_indices is None:
            cache.evict_host(tokens)
            host_indices = cc.mem_pool_host.alloc(tokens)
        if host_indices is None:
            self.staging_budget.release(lease)
            state.phase = "fetch"
            state.inflight = False
            state.deferred = True
            self._log_stream_window_deferred(state, "host_capacity")
            return False
        hashes = list(state.hash_values[first:end])
        sidecars = [
            PoolTransfer(
                name=name,
                keys=list(hashes),
                hit_policy=policy,
                indices_from_pool=PoolName.KV,
            )
            for name, policy in state.sidecar_kv
        ]
        info = cache.ongoing_prefetch.get(request)
        aux = []
        if final:
            if not cache._alloc_prefetch_aux_staging(info, state.num_tokens):
                cc.mem_pool_host.free(host_indices)
                self.staging_budget.release(lease)
                state.phase = "fetch"
                state.inflight = False
                state.deferred = True
                self._log_stream_window_deferred(state, "aux_capacity")
                return False
            aux = [x for xfers in info.comp_xfers.values() for x in xfers]
            aux.extend(state.sidecar_other)
            aux_lease = 0
            for transfer in aux:
                if transfer.host_indices is None or transfer.indices_from_pool:
                    continue
                entry = cc.mem_pool_host.entry_map.get(transfer.name)
                if entry is None:
                    continue
                aux_lease += int(transfer.host_indices.numel()) * int(
                    entry.host_pool.size_per_token
                )
            if aux_lease and not self.staging_budget.lease(aux_lease, "read"):
                cc.mem_pool_host.free(host_indices)
                self.staging_budget.release(lease)
                cc.append_host_mem_release(
                    extra_pools=[
                        t
                        for t in aux
                        if t.host_indices is not None
                        and t.indices_from_pool is None
                    ]
                )
                state.phase = "fetch"
                state.inflight = False
                self._fail_streamed_restore(state, "aux_budget")
                return False
            state.aux_staging = list(aux)
            state.aux_lease = aux_lease
        transfers = sidecars + aux
        window_key = RadixKey(
            array("q", list(state.key_tokens[first * page : end * page])),
            extra_key=state.extra_key,
            is_bigram=state.is_bigram,
            cache_salt=state.cache_salt,
        )
        prev_hash = (
            state.hash_values[first - 1]
            if first > 0
            else state.last_hash
        )
        window_op = PrefetchOperation(
            request,
            window_key,
            prev_hash,
            prefix_keys=state.prefix_keys,
            pool_transfers=transfers or None,
            assume_stored=True,
        )
        window_op.streamed_window = True
        window_op.hash_value = list(hashes)
        window_op.all_hash_values = (
            list(state.all_hash_values)
            if state.all_hash_values is not None
            else list(state.hash_values)
        )
        window_op.storage_hit_count = tokens
        window_op.stats_requested_tokens = tokens
        window_op.storage_start = state.storage_start + first * page
        window_op.host_indices = host_indices
        cache.ongoing_prefetch[request] = info._replace(
            operation=window_op, host_indices=host_indices
        )
        cc.prefetch_tokens_occupied += tokens
        state.operation = window_op
        state.host_indices = host_indices
        state.fetch_hashes = hashes
        state.fetch_aux = list(aux)
        state.window_tokens = tokens
        state.prefetch_tokens = tokens
        state.lease_bytes = lease
        state.inflight = True
        state.phase = "fetch"
        cc.prefetch_buffer.put(window_op)
        return True

    def note_stream_window_ack(self, request: CacheRequestHandle) -> None:
        """The ACK drain completed the current window's storage read."""
        state = self.streamed_restores.get(request)
        if state is None or not state.inflight:
            return
        state.phase = "consume"
        state.inflight = False

    def check_streamed_restore(self, request: CacheRequestHandle) -> bool:
        """Drive one streamed restore tick; True once it is settled."""
        state = self.streamed_restores.get(request)
        if state is None:
            return True
        if state.phase in ("ready", "failed"):
            return True
        if state.phase == "fetch":
            if state.deferred:
                # The previous window completed its H2D but the next one could
                # not take staging yet: retry here, never settle the request.
                state.deferred = False
                self._submit_stream_window(state)
                return state.phase in ("ready", "failed")
            # One window read is in flight; the ACK drain flips it to
            # ``consume`` (a terminated read is settled here).
            if state.operation.is_terminated():
                self._fail_streamed_restore(state, "terminated")
                return True
            return False
        if state.phase == "load":
            return False
        # ``consume``: the window read acked; validate it before the H2D.
        operation = state.operation
        if operation.is_terminated():
            self._fail_streamed_restore(state, "terminated")
            return True
        if operation.completed_tokens < state.window_tokens:
            self._fail_streamed_restore(state, "partial_io")
            return True
        if not self._window_aux_complete(state, operation):
            self._fail_streamed_restore(state, "aux_missing")
            return True
        self._load_streamed_window(state)
        return False

    def _window_aux_complete(self, state: _StreamedRestore, operation) -> bool:
        if not state.fetch_aux:
            return True
        if not getattr(operation, "pool_transfers_done", False):
            return False
        hits = operation.pool_storage_result.extra_pool_hit_pages
        for transfer in state.fetch_aux:
            if transfer.indices_from_pool is not None:
                continue
            if hits.get(transfer.name, 0) < len(transfer.keys or ()):
                return False
        return True

    def _load_streamed_window(self, state: _StreamedRestore) -> bool:
        """Queue this window's H2D; the fill ack frees its staging."""
        cache = self._cache
        cc = cache.cache_controller
        transfers = [
            PoolTransfer(
                name=name,
                keys=list(state.fetch_hashes),
                hit_policy=policy,
                indices_from_pool=PoolName.KV,
            )
            for name, policy in state.sidecar_kv
        ]
        ack_id = self._next_stream_load_ack()
        device = cc.load(
            host_indices=state.host_indices,
            node_id=ack_id,
            extra_pools=transfers or None,
        )
        if device is None:
            state.phase = "consume"
            return False
        state.windows.append(device)
        for transfer in transfers:
            if transfer.device_indices is not None:
                state.aux_device.append((transfer.name, transfer.device_indices))
        state.load_ack = ack_id
        state.phase = "load"
        self._stream_load_acks[ack_id] = state
        return True

    def _try_finish_stream_load(self, ack_id: int) -> Optional[bool]:
        state = self._stream_load_acks.pop(ack_id, None)
        if state is None:
            return None
        cache = self._cache
        cc = cache.cache_controller
        if state.host_indices is not None:
            completed = min(
                int(getattr(state.operation, "completed_tokens", 0) or 0),
                len(state.host_indices),
            )
            # Only the fetched prefix is ours; the ACK drain released the tail.
            self._free_staging_now(state.host_indices[:completed], [])
            state.host_indices = None
        self.staging_budget.release(state.lease_bytes)
        state.lease_bytes = 0
        self.staging_budget.windows_read += 1
        cc.prefetch_tokens_occupied = max(
            0, cc.prefetch_tokens_occupied - state.prefetch_tokens
        )
        state.prefetch_tokens = 0
        state.next_range += 1
        if state.next_range >= len(state.ranges):
            self._park_streamed_restore(state)
            return True
        if not self._submit_stream_window(state):
            # Deferred (staging short): keep the request waiting; the next
            # progress tick retries.  A terminal failure settles with zero.
            return state.phase in ("ready", "failed")
        return True

    def _park_streamed_restore(self, state: _StreamedRestore) -> None:
        cache = self._cache
        request = state.request
        device = (
            torch.cat(state.windows)
            if state.windows
            else torch.empty(0, dtype=torch.int64)
        )
        staged = _StagedPrefetch(
            request=request,
            key_tokens=array("q", list(state.key_tokens)),
            extra_key=state.extra_key,
            cache_salt=state.cache_salt,
            matched_len=state.matched_len,
            num_tokens=state.num_tokens,
            occupied_tokens=0,
            host_indices=torch.empty(0, dtype=torch.int64),
            aux_xfers=list(state.aux_staging),
            hash_values=list(state.hash_values),
            operation_id=getattr(state.operation, "id", 0),
            device_indices=device,
            device_aux=list(state.aux_device),
            stream_lease=state.aux_lease,
        )
        state.aux_lease = 0
        state.aux_staging = []
        state.aux_device = []
        state.windows = []
        self.streamed_restores.pop(request, None)
        self.staged_prefetches[request] = staged
        cache.ongoing_prefetch.pop(request, None)
        self.pop_prefix_ctx(request)
        cache.prefetch_loaded_tokens_by_reqid[request] = state.num_tokens
        cache.prefetch_loaded_storage_start_by_reqid[request] = state.storage_start
        state.phase = "ready"
        state.inflight = False
        logger.info(
            "HiCache streamed restore staged req=%s tokens=%d windows=%d",
            request.rid,
            state.num_tokens,
            len(state.ranges),
        )

    def _fail_streamed_restore(self, state: _StreamedRestore, reason: str) -> None:
        if state.phase == "failed":
            return
        cache = self._cache
        request = state.request
        self.streamed_restores.pop(request, None)
        self._free_stream_state(state)
        self.pending_hit_allocs = deque(
            op for op in self.pending_hit_allocs if op.handle != request
        )
        cache._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
        cache.cache_controller.terminate_prefetch(state.operation)
        self.pop_prefix_ctx(request)
        self.release_anchor_lock(request)
        cache.ongoing_prefetch.pop(request, None)
        cache.prefetch_loaded_tokens_by_reqid[request] = 0
        cache.prefetch_loaded_storage_start_by_reqid.pop(request, None)
        state.phase = "failed"
        state.inflight = False
        logger.warning(
            "HiCache streamed restore failed req=%s reason=%s window=%d/%d "
            "restored_windows=%d",
            request.rid,
            reason,
            state.next_range,
            len(state.ranges),
            len(state.windows),
        )

    def _free_stream_state(self, state: _StreamedRestore) -> None:
        cache = self._cache
        cc = cache.cache_controller
        if state.host_indices is not None:
            completed = min(
                int(getattr(state.operation, "completed_tokens", 0) or 0),
                len(state.host_indices),
            )
            if state.phase != "fetch" or completed:
                self._free_staging_now(state.host_indices[:completed], [])
            state.host_indices = None
        if state.lease_bytes:
            self.staging_budget.release(state.lease_bytes)
            state.lease_bytes = 0
        if state.aux_lease:
            self.staging_budget.release(state.aux_lease)
            state.aux_lease = 0
        if state.prefetch_tokens:
            cc.prefetch_tokens_occupied = max(
                0, cc.prefetch_tokens_occupied - state.prefetch_tokens
            )
            state.prefetch_tokens = 0
        if state.aux_staging:
            cc.append_host_mem_release(
                extra_pools=[
                    t
                    for t in state.aux_staging
                    if t.host_indices is not None
                    and t.indices_from_pool is None
                ]
            )
            state.aux_staging = []
        staged = _StagedPrefetch(
            request=state.request,
            key_tokens=state.key_tokens,
            extra_key=state.extra_key,
            cache_salt=state.cache_salt,
            matched_len=state.matched_len,
            num_tokens=state.num_tokens,
            occupied_tokens=0,
            host_indices=torch.empty(0, dtype=torch.int64),
            aux_xfers=[],
            hash_values=state.hash_values,
            operation_id=0,
            device_indices=(
                torch.cat(state.windows)
                if state.windows
                else torch.empty(0, dtype=torch.int64)
            ),
            device_aux=list(state.aux_device),
        )
        state.windows = []
        state.aux_device = []
        self._release_streamed_device(staged)

    def _release_streamed_trim(self, staged: _StagedPrefetch, trim_tokens: int) -> None:
        """Free the leading device pages a later match covered on device."""
        cache = self._cache
        cc = cache.cache_controller
        page = cache.page_size
        device = staged.device_indices
        if device is not None and trim_tokens > 0:
            cache.token_to_kv_pool_allocator.free(device[:trim_tokens])
            staged.device_indices = device[trim_tokens:]
        for name, indices in staged.device_aux or ():
            if indices is None or indices.numel() < trim_tokens:
                continue
            entry = cc.mem_pool_host.entry_map.get(name)
            if entry is None:
                continue
            free_fn = entry.device_free_fn or entry.device_pool.free
            free_fn(indices[:trim_tokens])
        if staged.device_aux:
            staged.device_aux = [
                (name, indices[trim_tokens:]) for name, indices in staged.device_aux
            ]

    def _log_stream_window_deferred(self, state: _StreamedRestore, reason: str) -> None:
        self._cache._log_storage_prefetch_deferred(
            state.window_tokens or self._cache.page_size, reason
        )

    def abort_streamed_restore(self, request: CacheRequestHandle) -> bool:
        """Free a streamed restore on abort; publishes and credits nothing."""
        state = self.streamed_restores.get(request)
        if state is None:
            return False
        self._fail_streamed_restore(state, "aborted")
        return True

'''

TRIAL_PIPELINE_EDITS = [
    (PIPELINE_IMPORTS_OLD, PIPELINE_IMPORTS_NEW),
    ("logger = logging.getLogger(__name__)\n", BUDGET_BODY),
    (INTENT_OLD, INTENT_NEW),
    (ENTRY_OLD, ENTRY_NEW),
    (STAGED_OLD, STAGED_NEW),
    (ONGOING_OLD, ONGOING_NEW),
    ("class _AnchorLock(msgspec.Struct):", STREAM_STRUCTS),
    (INIT_OLD, INIT_NEW),
    (RESET_OLD, RESET_NEW),
    (IDLE_OLD, IDLE_NEW),
    (ENQUEUE_OLD, ENQUEUE_NEW),
    (FLUSH_OLD, FLUSH_NEW),
    # write-stream methods go in front of the aux window keys helper
    (
        "    def _aux_window_keys(",
        WRITE_METHODS + "    def _aux_window_keys(",
    ),
    (FINISH_ACK_OLD, FINISH_ACK_NEW),
    (STORAGE_ACK_OLD, STORAGE_ACK_NEW),
    (LOAD_BACK_OLD, LOAD_BACK_NEW),
    (CC_LOAD_OLD, CC_LOAD_NEW),
    (ONGOING_REG_OLD, ONGOING_REG_NEW),
    # read-stream methods go in front of release_staged_hold
    (
        "    def release_staged_hold(",
        READ_METHODS + "    def release_staged_hold(",
    ),
    (TRY_FINISH_OLD, TRY_FINISH_NEW),
    (RELEASE_HOLD_OLD, RELEASE_HOLD_NEW),
]


# ---------------------------------------------------------------------------
# unified_radix_cache.py
# ---------------------------------------------------------------------------
CACHE_HIT_ALLOC_OLD = """            else:
                aux_hit_tokens = hit_tokens
            alloc_len = hit_tokens
"""

CACHE_HIT_ALLOC_NEW = """            else:
                aux_hit_tokens = hit_tokens
            if buffer_mode:
                streamed = self.buffer_pipeline.start_streamed_restore(
                    request, info, operation, hit_tokens
                )
                if streamed is not None:
                    return streamed
            alloc_len = hit_tokens
"""

CACHE_PROGRESS_OLD = """        if request not in self.ongoing_prefetch:
            return True

        operation = self.ongoing_prefetch[request].operation
"""

CACHE_PROGRESS_NEW = """        if (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.has_streamed_restore(request)
        ):
            return self.buffer_pipeline.check_streamed_restore(request)

        if request not in self.ongoing_prefetch:
            return True

        operation = self.ongoing_prefetch[request].operation
"""

CACHE_ACK_OLD = """                if ack.completed_req:
                    if is_current:
                        # check_prefetch_progress() is not called for this rid yet.
                        # Let us insert the prefetch result into the radix tree.
                        self._handle_prefetch_result(operation)
                    if operation.ack_releases_incomplete_host_indices:
                        cc.append_host_mem_release(
"""

CACHE_ACK_NEW = """                if ack.completed_req:
                    streamed = (
                        self.buffer_pipeline is not None
                        and self.buffer_pipeline.is_streamed_restore_operation(
                            operation
                        )
                    )
                    if is_current and not streamed:
                        # check_prefetch_progress() is not called for this rid yet.
                        # Let us insert the prefetch result into the radix tree.
                        self._handle_prefetch_result(operation)
                    if streamed:
                        if (
                            self.buffer_pipeline.active_streamed_restore(
                                operation.handle
                            )
                            is not None
                        ):
                            # The window read finished; the state machine
                            # validates it on the next progress tick.
                            self.buffer_pipeline.note_stream_window_ack(
                                operation.handle
                            )
                        else:
                            # Parked or aborted while this window was in
                            # flight: release its fetched prefix now; the
                            # guard below releases the untransferred tail.
                            self.buffer_pipeline.release_stream_window_prefix(
                                operation
                            )
                    if operation.ack_releases_incomplete_host_indices:
                        # Frees this op's untransferred tail (empty for a
                        # fully fetched streamed window).
                        cc.append_host_mem_release(
"""


CACHE_BACKUP_OLD = """                if buffer_mode:
                    # Storage write acked: free the staging.
                    self.buffer_pipeline.finish_storage_write_ack(operation.id)
"""

CACHE_BACKUP_NEW = """                if buffer_mode:
                    # Storage write acked: free the staging.  A streamed batch
                    # also needs the backend's completed-token count to decide
                    # whether its window may be published.
                    self.buffer_pipeline.finish_storage_write_ack(
                        operation.id, operation.completed_tokens
                    )
"""

CACHE_REVOKE_OLD = """    def revoke_pending_prefetch(self, request: CacheRequestHandle) -> None:
        info = self.ongoing_prefetch.pop(request, None)
"""

CACHE_REVOKE_NEW = """    def revoke_pending_prefetch(self, request: CacheRequestHandle) -> None:
        if (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.abort_streamed_restore(request)
        ):
            # The streamed restore frees its windows, leases and slots and
            # credits nothing; the generic bounce path below owns no state
            # for it.
            return
        info = self.ongoing_prefetch.pop(request, None)
"""

CACHE_ABORT_OLD = """    def release_aborted_request(self, request: CacheRequestHandle) -> None:
        rid = request.rid
        if self.linker is not None:
"""

CACHE_ABORT_NEW = """    def release_aborted_request(self, request: CacheRequestHandle) -> None:
        rid = request.rid
        if (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.abort_streamed_restore(request)
        ):
            # In-flight streamed windows are drained by the abort path; nothing
            # host- or device-side survives for the generic cleanup below.
            self.prefetch_loaded_tokens_by_reqid.pop(request, None)
            self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
            self.storage_prefetch_retries.cancel(rid)
            return
        if self.linker is not None:
"""


def patch_cache(root: Path) -> None:
    cache = root / "python/sglang/srt/mem_cache/unified_radix_cache.py"
    patch_file(
        cache,
        (CACHE_HIT_ALLOC_OLD, CACHE_HIT_ALLOC_NEW),
        (CACHE_PROGRESS_OLD, CACHE_PROGRESS_NEW),
        (CACHE_ACK_OLD, CACHE_ACK_NEW),
        (CACHE_BACKUP_OLD, CACHE_BACKUP_NEW),
        (CACHE_REVOKE_OLD, CACHE_REVOKE_NEW),
        (CACHE_ABORT_OLD, CACHE_ABORT_NEW),
    )


# ---------------------------------------------------------------------------
# trial staging-budget readback (scheduler stats + Prometheus gauges)
# ---------------------------------------------------------------------------
STATS_OLD = """    # HiCache metrics
    hicache_host_used_tokens: int = 0
    hicache_host_total_tokens: int = 0
"""

STATS_NEW = """    # HiCache metrics
    hicache_host_used_tokens: int = 0
    hicache_host_total_tokens: int = 0
    # Buffer-mode staging budget (trial): unique host backing, its high-water
    # lease mark and the completed window counts.
    hicache_staging_limit_bytes: int = 0
    hicache_staging_backing_bytes: int = 0
    hicache_staging_high_water_bytes: int = 0
    hicache_staging_leased_bytes: int = 0
    hicache_staging_windows_write: int = 0
    hicache_staging_windows_read: int = 0
    hicache_staging_refusals: int = 0
"""

GAUGES_OLD = """            self.hicache_host_total_tokens = Gauge(
                name="sglang:hicache_host_total_tokens",
                documentation="Total capacity of the host KV cache in tokens.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
"""

GAUGES_NEW = GAUGES_OLD + """            self.hicache_staging_limit_bytes = Gauge(
                name="sglang:hicache_staging_limit_bytes",
                documentation="Aggregate bytes allowed for buffer-mode staging.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_backing_bytes = Gauge(
                name="sglang:hicache_staging_backing_bytes",
                documentation="Unique host backing bytes owned by buffer-mode staging.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_high_water_bytes = Gauge(
                name="sglang:hicache_staging_high_water_bytes",
                documentation="High-water leased buffer-mode staging bytes.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_leased_bytes = Gauge(
                name="sglang:hicache_staging_leased_bytes",
                documentation="Currently leased buffer-mode staging bytes.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_windows_write = Gauge(
                name="sglang:hicache_staging_windows_write",
                documentation="Completed streamed write windows.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_windows_read = Gauge(
                name="sglang:hicache_staging_windows_read",
                documentation="Completed streamed read windows.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
            self.hicache_staging_refusals = Gauge(
                name="sglang:hicache_staging_refusals",
                documentation="Staging leases refused by the byte budget.",
                labelnames=labels.keys(),
                multiprocess_mode="mostrecent",
            )
"""

LOG_STATS_OLD = """            self._log_gauge(
                self.hicache_host_total_tokens, stats.hicache_host_total_tokens
            )
"""

LOG_STATS_NEW = LOG_STATS_OLD + """            self._log_gauge(
                self.hicache_staging_limit_bytes, stats.hicache_staging_limit_bytes
            )
            self._log_gauge(
                self.hicache_staging_backing_bytes,
                stats.hicache_staging_backing_bytes,
            )
            self._log_gauge(
                self.hicache_staging_high_water_bytes,
                stats.hicache_staging_high_water_bytes,
            )
            self._log_gauge(
                self.hicache_staging_leased_bytes, stats.hicache_staging_leased_bytes
            )
            self._log_gauge(
                self.hicache_staging_windows_write, stats.hicache_staging_windows_write
            )
            self._log_gauge(
                self.hicache_staging_windows_read, stats.hicache_staging_windows_read
            )
            self._log_gauge(
                self.hicache_staging_refusals, stats.hicache_staging_refusals
            )
"""

REPORTER_OLD = """        host_total = host_pool.logical_size
        self.stats.hicache_host_used_tokens = host_total - host_pool.available_size()
        self.stats.hicache_host_total_tokens = host_total
"""

REPORTER_NEW = """        host_total = host_pool.logical_size
        self.stats.hicache_host_used_tokens = host_total - host_pool.available_size()
        self.stats.hicache_host_total_tokens = host_total
        # Trial buffer-mode staging readback: absent outside buffer_only, and
        # a budget-disabled pipeline still reports its backing/high-water.
        pipeline = getattr(self.scheduler.tree_cache, "buffer_pipeline", None)
        budget = getattr(pipeline, "staging_budget", None) if pipeline else None
        if budget is not None:
            snap = budget.snapshot()
            self.stats.hicache_staging_limit_bytes = snap["limit_bytes"]
            self.stats.hicache_staging_backing_bytes = snap["backing_bytes"]
            self.stats.hicache_staging_high_water_bytes = snap["high_water_bytes"]
            self.stats.hicache_staging_leased_bytes = snap["leased_bytes"]
            self.stats.hicache_staging_windows_write = snap["windows_write"]
            self.stats.hicache_staging_windows_read = snap["windows_read"]
            self.stats.hicache_staging_refusals = snap["refusals"]
"""


def patch_metrics(root: Path) -> None:
    src = root / "python/sglang/srt"
    patch_file(
        src / "observability/metrics_collector.py",
        (STATS_OLD, STATS_NEW),
        (GAUGES_OLD, GAUGES_NEW),
        (LOG_STATS_OLD, LOG_STATS_NEW),
    )
    patch_file(
        src / "managers/scheduler_components/metrics_reporter.py",
        (REPORTER_OLD, REPORTER_NEW),
    )


def patch_trial(root: Path) -> None:
    patch_file(
        root / "python/sglang/srt/mem_cache/buffer_mode/pipeline.py",
        *TRIAL_PIPELINE_EDITS,
    )
    patch_cache(root)
    patch_metrics(root)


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
    print("hicache-stream: trial budgeted write/restore windows applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
