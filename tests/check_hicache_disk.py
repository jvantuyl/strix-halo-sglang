#!/usr/bin/env python3
"""Focused CPU checks for the trial-only HiCache disk lifecycle (patch 66).

Run against a patched SGLang tree without a GPU or the image:

    python3 tests/check_hicache_disk.py /sgl-workspace/sglang

The tree is loaded by file path with small stubs, so the host Python does not
need SGLang's runtime dependencies. The file backend (``HiCacheFile``) is the
real implementation and every byte crosses a real file in a temporary
directory; only the pools, the cache controller and the tree core are fakes.

Covered here (VAL-SHORT-003 / VAL-SHORT-004):

  * write path: one storage file per pool, per-pool existence beliefs, and no
    belief before the storage ack; staging stays leased until that ack;
  * read path: distinct target/draft KV, QSA indexer pages and the recurrent
    Mamba state restored through a staged plan and component load-back
    contexts, with the request slot and the published node copy both bound;
  * missing side-state: a hole in one pool is visible to the existence query
    and re-arms the per-pool backup gate;
  * cancel/failure: a cancelled hold frees KV and Mamba staging, publishes
    nothing, and the slots are safe to reuse; a load failure after the
    request state slot is prepared gives that slot back before the retry;
  * admission pressure: an unavailable recurrent slot defers the request
    without charging it or consuming staging; the bounded retry drops the
    hold and falls back to recompute without leaking a reservation;
  * admission charge: a fresh staged hit debits its request slot and node
    copy exactly once, and a continuing chunk re-charges nothing;
  * copy ownership: a node copy the insert reports as already present is freed
    only at the fill ack, while a needed copy and the request slot survive;
  * fsched eligibility: pending I/O and oversized recurrent reservations skip
    the auction while unrelated runnable candidates stay eligible, deferred
    probes are still polled (and rejoin when they finish), an all-deferred
    queue runs no auction, and a continuing chunk keeps its already-owned
    slot without a re-charge;
  * finished request: a component floor below the adopted chunked-prefill
    prefix is clamped up, so the write-through hit-check still runs for the
    cached node and the tail free stops above the rows the tree owns;
  * terminal split: an already-chunked aligned prompt stops at the last
    strictly interior page so the final 64 tokens run as their own suffix,
    while non-terminal chunks, non-aligned prompts and one-forward prompts
    keep the native chunk;
  * endpoint depth: a recurrent checkpoint is published only at the key it
    was captured at; a deeper or absent depth publishes KV only, publishes
    no node value, and releases the request's own state through cleanup.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import os
import shutil
import sys
import tempfile
import types
from array import array
from enum import Enum
from pathlib import Path
from typing import NamedTuple, Optional

import torch

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
PKG = SRC / "python"
ROOT = PKG / "sglang"

_TEMP_DIRS: list[str] = []
_FAILURES: list[str] = []
_CHECKS = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global _CHECKS
    _CHECKS += 1
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f" ({detail})" if detail and not ok else ""))
    if not ok:
        _FAILURES.append(label)


# --------------------------------------------------------------------------
# Load the patched source by path. A stub ``sglang`` package keeps the real
# ``sglang/__init__.py`` (HF patches, lang API) out of the import.
# --------------------------------------------------------------------------
def _install_package_stubs() -> None:
    sglang_pkg = types.ModuleType("sglang")
    sglang_pkg.__path__ = [str(ROOT.parent)]
    sys.modules["sglang"] = sglang_pkg
    srt_pkg = types.ModuleType("sglang.srt")
    srt_pkg.__path__ = [str(ROOT / "srt")]
    sys.modules["sglang.srt"] = srt_pkg


_install_package_stubs()


def load_defs(module_name, path, names, extra=None):
    module = types.ModuleType(module_name)
    module.__path__ = []
    sys.modules[module_name] = module
    env = {
        "__name__": module_name,
        "dataclasses": dataclasses,
        "NamedTuple": NamedTuple,
        "Optional": Optional,
        "torch": torch,
        "array": array,
        "Union": __import__("typing").Union,
        "Iterator": __import__("typing").Iterator,
        "Tuple": __import__("typing").Tuple,
        "Sequence": __import__("typing").Sequence,
        "Any": object,
        "Enum": Enum,
        **(extra or {}),
    }
    tree = ast.parse(path.read_text())
    body = [n for n in tree.body if getattr(n, "name", None) in names]
    assert {n.name for n in body} == set(names), (path, names)
    future = ast.parse("from __future__ import annotations").body
    exec(
        compile(ast.Module(body=future + body, type_ignores=[]), str(path), "exec"),
        env,
    )
    for name in names:
        setattr(module, name, env[name])
    return module


radix = load_defs(
    "sglang.srt.mem_cache.radix_cache",
    ROOT / "srt/mem_cache/radix_cache.py",
    ["RadixKey"],
)
RadixKey = radix.RadixKey

base = load_defs(
    "sglang.srt.mem_cache.base_prefix_cache",
    ROOT / "srt/mem_cache/base_prefix_cache.py",
    [
        "CacheRequestHandle",
        "DecLockRefParams",
        "EvictParams",
        "IncLockRefResult",
        "InitLoadBackParams",
        "InsertParams",
        "InsertResult",
        "MatchPrefixParams",
        "MatchResult",
    ],
    extra={"RadixKey": RadixKey},
)

ComponentType = importlib.import_module(
    "sglang.srt.mem_cache.unified_cache.component_type"
).ComponentType

actual_use = importlib.import_module("sglang.srt.mem_cache.hicache_actual_use")


class _StubPoolStorageResult:
    def __init__(self):
        self.extra_pool_hit_pages = {}
        self.kv_hit_pages = 0

    def update_extra_pool_hit_pages(self, hits):
        self.extra_pool_hit_pages.update(hits)

    def update_kv_hit_pages(self, pages):
        self.kv_hit_pages = pages


class _StubPrefetchOperation:
    """Minimal PrefetchOperation for the streamed restore state machine."""

    counter = 0

    def __init__(
        self,
        handle,
        token_ids,
        last_hash=None,
        prefix_keys=None,
        pool_transfers=None,
        assume_stored=False,
    ):
        self.handle = handle
        self.request_id = handle.rid
        self.id = _StubPrefetchOperation.counter
        _StubPrefetchOperation.counter += 1
        self.token_ids = list(token_ids)
        self.last_hash = last_hash
        self.prefix_keys = list(prefix_keys) if prefix_keys else None
        self.pool_transfers = list(pool_transfers) if pool_transfers else None
        self.assume_stored = assume_stored
        self.host_indices = None
        self.hash_value = []
        self.all_hash_values = None
        self.completed_tokens = 0
        self.storage_hit_count = 0
        self.stats_requested_tokens = 0
        self.storage_start = 0
        self.pool_transfers_done = not bool(pool_transfers)
        self.pool_storage_result = _StubPoolStorageResult()
        # Mirrors the pin: the transfer worker leaves an unfinished tail to
        # the ACK drain.
        self.ack_releases_incomplete_host_indices = True
        self._terminated = False

    def is_terminated(self):
        return self._terminated


cc_mod = types.ModuleType("sglang.srt.managers.cache_controller")
cc_mod.HICACHE_WRITE_STAGING_POOL_FRACTION = 0.5
cc_mod.PrefetchOperation = _StubPrefetchOperation
sys.modules["sglang.srt.managers.cache_controller"] = cc_mod


class CacheTransferPhase(str, Enum):
    BACKUP_HOST = "backup_host"
    BACKUP_STORAGE = "backup_storage"
    LOAD_BACK = "load_back"
    PREFETCH = "prefetch"


comp_mod = types.ModuleType("sglang.srt.mem_cache.unified_cache.components")
comp_mod.ComponentType = ComponentType
comp_mod.CacheTransferPhase = CacheTransferPhase
comp_mod.BASE_COMPONENT_TYPE = ComponentType.FULL
sys.modules["sglang.srt.mem_cache.unified_cache.components"] = comp_mod

pipe_mod = importlib.import_module("sglang.srt.mem_cache.buffer_mode.pipeline")
BufferModePipeline = pipe_mod.BufferModePipeline
_StagedPrefetch = pipe_mod._StagedPrefetch

from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (  # noqa: E402
    StorageExistenceCache,
)
from sglang.srt.mem_cache.hicache_storage import (  # noqa: E402
    HiCacheFile,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.storage_prefetch import StagedPrefetchPlan  # noqa: E402
from sglang.srt.mem_cache.unified_cache.cache_action import (  # noqa: E402
    RebuildFullToSWAMapping,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (  # noqa: E402
    BufferBackupSnapshot,
    BufferBackupState,
)

pipe_mod.RebuildFullToSWAMapping = RebuildFullToSWAMapping

PAGE_SIZE = 4
NUM_TOKENS = 12
NUM_PAGES = NUM_TOKENS // PAGE_SIZE
HASHES = ["h0", "h1", "h2"]
NODE_ID = 7
SOURCE_MAMBA_SLOT = 5


# --------------------------------------------------------------------------
# Fake pools: just enough of HostKVCache / a paged allocator for the pipeline.
# --------------------------------------------------------------------------
class FakeHostPool:
    def __init__(self, page_size, pages, item_bytes, fill=0):
        self.page_size = page_size
        self.size = page_size * pages
        self.logical_size = self.size
        self.item_bytes = item_bytes
        self.data = torch.full((self.size, item_bytes), fill, dtype=torch.uint8)
        self.free_tokens = list(range(self.size))
        self.size_per_token = item_bytes

    def alloc(self, n):
        if n > len(self.free_tokens):
            return None
        out = self.free_tokens[:n]
        del self.free_tokens[:n]
        return torch.tensor(out, dtype=torch.int64)

    def free(self, indices):
        self.free_tokens.extend(int(i) for i in indices.tolist())
        self.free_tokens.sort()

    def available_size(self):
        return len(self.free_tokens)

    def get_data_page(self, offset, flat=True):
        page = int(offset) // self.page_size
        return self.data[
            page * self.page_size : (page + 1) * self.page_size
        ].reshape(-1)

    def set_from_flat_data_page(self, offset, data_page):
        page = int(offset) // self.page_size
        self.data[page * self.page_size : (page + 1) * self.page_size] = (
            data_page.reshape(self.page_size, self.item_bytes)
        )

    def get_dummy_flat_data_page(self):
        return torch.zeros(self.page_size * self.item_bytes, dtype=torch.uint8)


class DevicePool:
    def __init__(self, size, item_bytes):
        self.data = torch.zeros((size, item_bytes), dtype=torch.uint8)
        self.free = list(range(size))

    def alloc(self, n):
        if n > len(self.free):
            return None
        out = self.free[:n]
        del self.free[:n]
        return torch.tensor(out, dtype=torch.int64)

    def release(self, idx):
        self.free.extend(int(i) for i in idx.tolist())
        self.free.sort()


class Entry:
    def __init__(self, host_pool):
        self.host_pool = host_pool
        self.device_alloc_fn = None
        self.device_free_fn = None
        self.device_pool = None


class FakeGroup:
    def __init__(self, pools):
        self.entry_map = pools
        self.page_size = pools[PoolName.KV].host_pool.page_size
        self.layout = "page_first_direct"
        self.anchor_entry = pools[PoolName.KV]
        self.size = pools[PoolName.KV].host_pool.size

    def alloc(self, n):
        return self.entry_map[PoolName.KV].host_pool.alloc(n)

    def free(self, indices):
        self.entry_map[PoolName.KV].host_pool.free(indices)

    def available_size(self):
        return self.entry_map[PoolName.KV].host_pool.available_size()

    def resolve_host_transfers(
        self, transfers, primary_device_indices, primary_host_indices
    ):
        for transfer in transfers:
            if (
                transfer.indices_from_pool is not None
                or transfer.host_indices is not None
            ):
                continue
            entry = self.entry_map[transfer.name]
            host = entry.host_pool.alloc(len(transfer.device_indices))
            if host is None:
                return None
            transfer.host_indices = host
        return transfers


class FakeReqKV:
    def __init__(self):
        self.holds_mamba = False
        self.mamba_pool_idx = None
        self.cache_protected_len = 0
        self.mamba_cow_src_index = None
        self.mamba_needs_clear = False


class FakeReq:
    def __init__(self, rid="r1"):
        self.rid = rid
        self.cache_request_handle = base.CacheRequestHandle(rid, 0)
        self.kv = FakeReqKV()
        self.prefix_indices = torch.empty(0, dtype=torch.int64)
        self.last_node = 0
        self.host_hit_length = 0
        self.swa_host_hit_length = 0
        self.mamba_host_hit_length = 0
        self.storage_hit_length = 0
        self.storage_hit_start = None
        self.host_hit_is_storage = False
        self.host_loaded_length = 0
        self.staged_prefetch_plan = None
        self.extra_key = None
        self.cache_salt = None
        self.full_untruncated_fill_ids = list(range(64))
        self.sampling_params = types.SimpleNamespace(max_new_tokens=4)
        self.retracted_stain = False
        self.time_stats = types.SimpleNamespace(wait_queue_entry_time=0.0)


class FakeMambaAllocator:
    def __init__(self, pool):
        self.pool = pool
        self.allocs = 0

    def alloc(self, n):
        self.allocs += 1
        return self.pool.alloc(n)

    def free(self, idx):
        self.pool.release(idx)

    def schedulable_available_size(self):
        return len(self.pool.free)


class FakeReqPool:
    def __init__(self):
        self.mamba_pool = types.SimpleNamespace(replayssm_write_pos=None)
        self.mamba_allocator = FakeMambaAllocator(DevicePool(16, 8))
        self.translate_mamba_indices = lambda x: x


class FakeTreeCore:
    def __init__(self, kv_device, mamba_device):
        self.kv_device = kv_device
        self.mamba_device = mamba_device
        self.hash_values = list(HASHES)
        self.kv_rows = torch.arange(NUM_TOKENS, dtype=torch.int64)
        self.mamba_slot = torch.tensor([SOURCE_MAMBA_SLOT], dtype=torch.int64)
        self.is_eagle = False
        self.empty_match_result = types.SimpleNamespace(
            device_indices=torch.empty(0, dtype=torch.int64), last_device_node=0
        )

    def snapshot_buffer_backup(self, node_id, pass_prefix_keys):
        if node_id != NODE_ID:
            return None
        return BufferBackupSnapshot(
            node_id=NODE_ID,
            parent_node_id=0,
            parent_is_root=True,
            parent_last_hash=None,
            hash_values=list(self.hash_values),
            key=RadixKey(list(range(NUM_TOKENS)), cache_salt=None),
            prefix_keys=None,
        )

    def validate_buffer_backup(self, node_id, expected_key_length):
        return BufferBackupState(
            parent_node_id=0, parent_is_root=True, parent_last_hash=None
        )

    def build_backup_spec(self, node_id):
        return self.kv_rows.clone(), {
            ComponentType.MAMBA: [
                PoolTransfer(
                    name=PoolName.MAMBA, device_indices=self.mamba_slot.clone()
                )
            ]
        }

    def build_hicache_transfers(self, ct, node_id, phase, **kwargs):
        if ct == ComponentType.MAMBA and phase == CacheTransferPhase.BACKUP_HOST:
            return [
                PoolTransfer(
                    name=PoolName.MAMBA, device_indices=self.mamba_slot.clone()
                )
            ]
        if ct == ComponentType.MAMBA and phase == CacheTransferPhase.PREFETCH:
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=["__placeholder__"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]
        return None

    def match_full_device_prefix(self, key):
        return 0, 0, 0

    def collect_full_device_indices(self, node_id, root_id):
        return torch.empty(0, dtype=torch.int64)

    def is_root(self, node_id):
        return node_id == 0


class FakeKVAllocator:
    def __init__(self, pool):
        self.pool = pool

    def alloc(self, n):
        return self.pool.alloc(n)

    def free(self, idx):
        self.pool.release(idx)

    def available_size(self):
        return len(self.pool.free)

    def full_available_size(self):
        return len(self.pool.free)


class FakeCacheController:
    """Copies bytes between the fake pools; storage goes through HiCacheFile."""

    def __init__(self, group, backend, device_pools):
        self.mem_pool_host = group
        self.backend = backend
        self.device_pools = device_pools
        self.prefetch_tokens_occupied = 0
        self.write_ops = []
        self.storage_ops = {}
        self.storage_completed = {}
        self.events = []
        self._op = 100
        self.load_ops = []
        self.last_load = torch.empty(0, dtype=torch.int64)
        self.fail_next_load = False

    def start_writing(self):
        pass

    def terminate_prefetch(self, operation):
        operation._terminated = True
        return operation.completed_tokens, operation.hash_value

    def write(self, device_indices, node_id=-1, extra_pools=None, flush=True):
        host = self.mem_pool_host.alloc(len(device_indices))
        if host is None:
            return None
        if extra_pools and self.mem_pool_host.resolve_host_transfers(
            extra_pools, device_indices, host
        ) is None:
            self.mem_pool_host.free(host)
            return None
        self.device_pools["kv_host"].data[host] = self.device_pools["kv"].data[
            device_indices
        ]
        for transfer in extra_pools or ():
            if transfer.indices_from_pool is not None:
                continue
            self.mem_pool_host.entry_map[transfer.name].host_pool.data[
                transfer.host_indices
            ] = self.device_pools[str(transfer.name)].data[transfer.device_indices]
        # A derived sidecar reuses the source pool's host slots; stage its
        # device page (one per source KV page) into those slots.
        for transfer in extra_pools or ():
            if transfer.indices_from_pool != PoolName.KV:
                continue
            host_pool = self.mem_pool_host.entry_map[transfer.name].host_pool
            for i in range(len(device_indices) // PAGE_SIZE):
                host_page = int(host[i * PAGE_SIZE]) // PAGE_SIZE
                dev_page = int(device_indices[i * PAGE_SIZE]) // PAGE_SIZE
                host_pool.data[
                    host_page * PAGE_SIZE : (host_page + 1) * PAGE_SIZE
                ] = (
                    self.device_pools[str(transfer.name)]
                    .data[dev_page]
                    .unsqueeze(0)
                    .expand(PAGE_SIZE, -1)
                )
        self.write_ops.append((host, extra_pools))
        self.events.append(("write", len(device_indices)))
        return host

    def write_storage(
        self, host_indices, token_ids, hash_values, prefix_keys, extra_pools=None
    ):
        transfers = [
            PoolTransfer(
                name=PoolName.KV, host_indices=host_indices, keys=list(hash_values)
            )
        ]
        for transfer in extra_pools or ():
            if transfer.indices_from_pool == PoolName.KV:
                transfers.append(
                    PoolTransfer(
                        name=transfer.name,
                        host_indices=host_indices,
                        keys=list(hash_values),
                        hit_policy=transfer.hit_policy,
                    )
                )
            else:
                transfers.append(transfer)
        results = self.backend.batch_set_v2(transfers)
        self._op += 1
        self.storage_ops[self._op] = (transfers, results)
        self.storage_completed[self._op] = (
            len(results.get(PoolName.KV, ())) * PAGE_SIZE
            if all(results.get(PoolName.KV, ()))
            else 0
        )
        self.events.append(("storage", len(hash_values)))
        return self._op

    def append_host_mem_release(self, host_indices=None, extra_pools=None):
        """Mimic a drained release queue: free the slots immediately."""
        if host_indices is not None and host_indices.numel():
            self.mem_pool_host.free(host_indices)
        for transfer in extra_pools or ():
            if (
                transfer.host_indices is None
                or transfer.host_indices.numel() == 0
                or transfer.indices_from_pool is not None
            ):
                continue
            entry = self.mem_pool_host.entry_map.get(transfer.name)
            if entry is not None:
                entry.host_pool.free(transfer.host_indices)

    def load(self, host_indices, node_id=-1, extra_pools=None):
        if self.fail_next_load:
            self.fail_next_load = False
            return None
        kv_dst = self.device_pools["kv"].alloc(len(host_indices))
        if kv_dst is None:
            return None
        for transfer in extra_pools or ():
            if transfer.indices_from_pool == PoolName.KV:
                transfer.host_indices = host_indices
                transfer.device_indices = kv_dst
            elif transfer.device_indices is None:
                dst = self.device_pools[str(transfer.name)].alloc(
                    len(transfer.host_indices)
                )
                if dst is None:
                    self.device_pools["kv"].release(kv_dst)
                    return None
                transfer.device_indices = dst
        self.device_pools["kv"].data[kv_dst] = self.device_pools["kv_host"].data[
            host_indices
        ]
        for transfer in extra_pools or ():
            if transfer.name == PoolName.MAMBA:
                self.device_pools["mamba"].data[transfer.device_indices] = (
                    self.mem_pool_host.entry_map[
                        PoolName.MAMBA
                    ].host_pool.data[transfer.host_indices]
                )
            if (
                transfer.indices_from_pool == PoolName.KV
                and transfer.name != PoolName.KV
            ):
                host_pool = self.mem_pool_host.entry_map[transfer.name].host_pool
                dev_pool = self.device_pools[str(transfer.name)]
                for i in range(len(host_indices) // PAGE_SIZE):
                    src_page = int(host_indices[i * PAGE_SIZE]) // PAGE_SIZE
                    dst_page = int(kv_dst[i * PAGE_SIZE]) // PAGE_SIZE
                    dev_pool.data[dst_page] = host_pool.data[src_page * PAGE_SIZE]
        self.load_ops.append((host_indices, kv_dst, extra_pools))
        self.events.append(("load", len(host_indices)))
        self.last_load = kv_dst
        return kv_dst


class FakeCache:
    def __init__(self, controller, sidecars):
        self.enable_storage = True
        self.enable_storage_metrics = False
        self.hicache_storage_pass_prefix_keys = True
        self.page_size = PAGE_SIZE
        self.cache_controller = controller
        self.storage_existence_cache = StorageExistenceCache()
        self.tree_core = None
        self.tree_components = [ComponentType.FULL, ComponentType.MAMBA]
        self.components = {}
        self.sidecar_pool_specs = sidecars
        self.inserted = []
        self.supports_swa = lambda: False
        self.supports_mamba = lambda: True
        self.token_to_kv_pool_allocator = FakeKVAllocator(controller.device_pools["kv"])
        self.req_to_token_pool = FakeReqPool()
        self.deferred = []
        self._desc = "fake cache"
        self.mamba_exist_on_insert = False
        self.events = []
        self.inc_lock_calls = 0
        self.dec_lock_calls = 0
        self.finished_prefetches = []
        self.ongoing_prefetch = {}
        self.prefetch_loaded_tokens_by_reqid = {}
        self.prefetch_loaded_storage_start_by_reqid = {}

    def inc_lock_ref(self, node_id):
        self.inc_lock_calls += 1
        return base.IncLockRefResult(node_id=node_id)

    def dec_lock_ref(self, node_id, params=None):
        self.dec_lock_calls += 1

    def evict_for_alloc(self, params):
        pass

    def evict_host(self, num_tokens, *args, **kwargs):
        return 0

    def _build_backup_sidecar(self, device_value, comp_xfers):
        kv = PoolTransfer(name=PoolName.KV, device_indices=device_value)
        out = []
        for spec in self.sidecar_pool_specs:
            source = (
                kv
                if spec.indices_from_pool == PoolName.KV
                else (comp_xfers.get(ComponentType.MAMBA) or [None])[0]
            )
            if source is None or source.device_indices is None:
                continue
            out.append(
                PoolTransfer(
                    name=spec.pool_name,
                    keys=source.keys,
                    hit_policy=spec.hit_policy,
                    indices_from_pool=spec.indices_from_pool,
                )
            )
        return out

    def _alloc_prefetch_aux_staging(self, info, hit_tokens):
        """Mirror of the cache's all-or-none aux staging bind."""
        cc = self.cache_controller
        for ct, transfers in info.comp_xfers.items():
            for transfer in transfers:
                if transfer.host_indices is not None or transfer.indices_from_pool:
                    continue
                entry = cc.mem_pool_host.entry_map.get(transfer.name)
                pool_page = (
                    entry.host_pool.page_size if entry is not None else self.page_size
                )
                num_tokens = (
                    min(len(transfer.keys or ()), hit_tokens // self.page_size)
                    * pool_page
                )
                if num_tokens == 0:
                    continue
                host_indices = self.components[ct].alloc_prefetch_staging(num_tokens)
                if host_indices is None:
                    return False
                transfer.host_indices = host_indices
        return True

    def _log_storage_prefetch_deferred(self, num_tokens, reason):
        self.deferred.append((num_tokens, reason))

    def _resolve_storage_prefetch_tokens(self, request, tokens, reason=None):
        pass

    def _finish_storage_prefetch(self, request, fulfilled_tokens=0, reason=None):
        self.finished_prefetches.append((request.rid, fulfilled_tokens, reason))
        self.events.append(("credit", fulfilled_tokens))

    def insert(self, params):
        self.inserted.append(params)
        self.events.append(("insert", len(params.value)))
        return base.InsertResult(
            prefix_len=len(params.key),
            last_device_node=1,
            mamba_exist=self.mamba_exist_on_insert,
        )

    def match_prefix(self, params):
        return types.SimpleNamespace(
            device_indices=self.cache_controller.last_load,
            last_device_node=1,
        )


def load_mamba_component():
    """Load the real Mamba load-back methods without the components package."""
    module_name = "hicache_components_under_test"
    sys.modules[module_name] = types.ModuleType(module_name)
    env = {
        "__name__": module_name,
        "dataclasses": dataclasses,
        "Optional": Optional,
        "Any": object,
        "torch": torch,
        "PoolName": PoolName,
        "PoolTransfer": PoolTransfer,
        "InsertResult": base.InsertResult,
        "EvictParams": base.EvictParams,
        "CacheTransferPhase": CacheTransferPhase,
        "ComponentType": ComponentType,
        "PrepareLoadBackResult": None,
        "BufferLoadBackContext": None,
    }
    base_tree = ast.parse(
        (ROOT / "srt/mem_cache/unified_cache/components/base.py").read_text()
    )
    base_body = [
        n
        for n in base_tree.body
        if getattr(n, "name", None)
        in ("PrepareLoadBackResult", "BufferLoadBackContext")
    ]
    future = ast.parse("from __future__ import annotations").body
    exec(
        compile(
            ast.Module(body=future + base_body, type_ignores=[]), "base.py", "exec"
        ),
        env,
    )
    mamba_tree = ast.parse(
        (ROOT / "srt/mem_cache/unified_cache/components/mamba.py").read_text()
    )
    mamba_cls = next(
        n for n in mamba_tree.body if getattr(n, "name", None) == "MambaComponent"
    )
    wanted = {
        "prepare_load_back",
        "_alloc_request_state_slot",
        "alloc_prefetch_staging",
        "prepare_buffer_load_back",
        "finalize_load_back",
    }
    mamba_cls.body = [n for n in mamba_cls.body if getattr(n, "name", None) in wanted]
    mamba_cls.bases = []
    mamba_cls.decorator_list = []
    ctx_cls = next(
        n
        for n in mamba_tree.body
        if getattr(n, "name", None) == "_MambaBufferLoadBackContext"
    )
    module = ast.Module(body=future + [mamba_cls, ctx_cls], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, "mamba.py", "exec"), env)
    env["MambaComponent"].component_type = ComponentType.MAMBA
    return env["MambaComponent"], env["BufferLoadBackContext"]


def _storage_config():
    return HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="trial",
        tp_lcm_size=1,
        should_split_heads=False,
        dp_rank=0,
        extra_config=None,
    )


def make_pipeline(kv_pages=16):
    """Wire a buffer-only pipeline to a real HiCacheFile backend."""
    pools_host = {
        PoolName.KV: FakeHostPool(PAGE_SIZE, kv_pages, 4),
        PoolName.MAMBA: FakeHostPool(1, 16, 8),
        PoolName.INDEXER: FakeHostPool(PAGE_SIZE, 16, 2),
        PoolName.DRAFT: FakeHostPool(PAGE_SIZE, 16, 2),
        PoolName.DRAFT_INDEXER: FakeHostPool(PAGE_SIZE, 16, 2),
    }
    devices = {
        PoolName.KV: DevicePool(64, 4),
        PoolName.MAMBA: DevicePool(16, 8),
        PoolName.INDEXER: DevicePool(16, 2),
        PoolName.DRAFT: DevicePool(16, 2),
        PoolName.DRAFT_INDEXER: DevicePool(16, 2),
    }
    kv_rows = torch.arange(64, dtype=torch.int64)
    devices[PoolName.KV].data = (
        (kv_rows.view(64, 1) % 251).to(torch.uint8).expand(64, 4).clone()
    )
    for pool, base_value in (
        (PoolName.MAMBA, 31),
        (PoolName.INDEXER, 101),
        (PoolName.DRAFT, 151),
        (PoolName.DRAFT_INDEXER, 201),
    ):
        rows = torch.arange(16, dtype=torch.int64)
        devices[pool].data = (
            (rows.view(16, 1) + base_value)
            .to(torch.uint8)
            .expand(16, devices[pool].data.shape[1])
            .clone()
        )
    # The node's own KV pages and recurrent slot are already owned by a
    # request; only the free slots may be handed to a load-back.
    devices[PoolName.KV].free = [i for i in range(64) if i >= NUM_TOKENS]
    devices[PoolName.MAMBA].free = [
        i for i in range(16) if i != SOURCE_MAMBA_SLOT
    ]

    entries = {name: Entry(pool) for name, pool in pools_host.items()}
    group = FakeGroup(entries)
    backend_dir = tempfile.mkdtemp(prefix="hicache-disk-")
    _TEMP_DIRS.append(backend_dir)
    backend = HiCacheFile(_storage_config(), file_path=backend_dir)
    for name, host_pool in pools_host.items():
        backend.register_mem_host_pool_v2(host_pool, name)

    sidecars = [
        SidecarPoolSpec(
            pool_name=PoolName.INDEXER,
            indices_from_pool=PoolName.KV,
            hit_policy=PoolHitPolicy.ALL_PAGES,
        ),
        SidecarPoolSpec(
            pool_name=PoolName.DRAFT,
            indices_from_pool=PoolName.KV,
            hit_policy=PoolHitPolicy.ALL_PAGES,
        ),
        SidecarPoolSpec(
            pool_name=PoolName.DRAFT_INDEXER,
            indices_from_pool=PoolName.KV,
            hit_policy=PoolHitPolicy.ALL_PAGES,
        ),
    ]
    controller = FakeCacheController(
        group,
        backend,
        {
            "kv_host": pools_host[PoolName.KV],
            "mamba_host": pools_host[PoolName.MAMBA],
            **{str(name): pool for name, pool in devices.items()},
        },
    )
    tree = FakeTreeCore(devices[PoolName.KV], devices[PoolName.MAMBA])
    cache = FakeCache(controller, sidecars)
    cache.tree_core = tree
    entries[PoolName.MAMBA].device_free_fn = devices[PoolName.MAMBA].release
    for name in (PoolName.INDEXER, PoolName.DRAFT, PoolName.DRAFT_INDEXER):
        entries[name].device_pool = devices[name]
        entries[name].device_free_fn = devices[name].release

    mamba_cls, buffer_ctx = load_mamba_component()
    mamba_comp = mamba_cls.__new__(mamba_cls)
    mamba_comp.cache = cache
    mamba_comp._mamba_pool_host = pools_host[PoolName.MAMBA]
    cache.components = {
        ComponentType.FULL: types.SimpleNamespace(
            component_type=ComponentType.FULL,
            prepare_buffer_load_back=lambda req, staged: buffer_ctx(),
        ),
        ComponentType.MAMBA: mamba_comp,
    }
    cache.req_to_token_pool.mamba_allocator.pool = devices[PoolName.MAMBA]

    pipeline = BufferModePipeline.__new__(BufferModePipeline)
    pipeline._cache = cache
    pipeline._swa_window_pages = 0
    pipeline.write_backlog_cap = 10**9
    pipeline.anchor_lock_cap_tokens = 10**6
    pipeline.staging_budget = pipeline._build_staging_budget()
    pipeline.reset()
    return types.SimpleNamespace(
        cache=cache,
        pipeline=pipeline,
        controller=controller,
        backend=backend,
        pools=entries,
        devices=devices,
        tree=tree,
        backend_dir=backend_dir,
    )


def write_node(env):
    """One complete backup: intent, D2H ack, storage ack."""
    env.pipeline.enqueue_backup_intent(NODE_ID)
    env.pipeline.flush_pending_writes()
    ack = next(iter(env.pipeline.ongoing_write_through))
    env.pipeline.finish_backup_ack(ack)
    op = next(iter(env.pipeline.ongoing_backup))
    env.pipeline.finish_storage_write_ack(op)


def stage_fetch(env, hashes=None, include_mamba=True):
    """Real file fetch for KV + Mamba + sidecars, planned for admission."""
    hashes = hashes or list(HASHES)
    req = FakeReq()
    read_kv = env.pools[PoolName.KV].host_pool.alloc(NUM_TOKENS)
    read_mamba = (
        env.pools[PoolName.MAMBA].host_pool.alloc(1) if include_mamba else None
    )
    read_xfers = []
    if include_mamba:
        read_xfers.append(
            PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=read_mamba,
                keys=[hashes[-1]],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        )
    for name in (PoolName.INDEXER, PoolName.DRAFT, PoolName.DRAFT_INDEXER):
        read_xfers.append(
            PoolTransfer(
                name=name,
                host_indices=read_kv,
                keys=list(hashes),
                hit_policy=PoolHitPolicy.ALL_PAGES,
                indices_from_pool=PoolName.KV,
            )
        )
    results = env.backend.batch_get_v2(read_xfers)
    env.pipeline.staged_prefetches[req.cache_request_handle] = _StagedPrefetch(
        request=req.cache_request_handle,
        key_tokens=array("q", range(NUM_TOKENS)),
        extra_key=None,
        cache_salt=None,
        matched_len=0,
        num_tokens=NUM_TOKENS,
        occupied_tokens=NUM_TOKENS,
        host_indices=read_kv,
        aux_xfers=read_xfers,
        hash_values=list(hashes),
        operation_id=0,
    )
    planned = env.pipeline.prepare_staged_prefetch(req)
    return req, read_kv, read_mamba, read_xfers, results, planned


def load_back(env, req):
    return env.pipeline.init_load_back(
        base.InitLoadBackParams(
            best_match_node=0, host_hit_length=req.host_hit_length, req=req
        )
    )


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_round_trip() -> None:
    print("real file round trip (write/ack, restore, ownership):")
    env = make_pipeline()
    kv_host = env.pools[PoolName.KV].host_pool
    mamba_host = env.pools[PoolName.MAMBA].host_pool

    env.pipeline.enqueue_backup_intent(NODE_ID)
    check("intent admitted once", len(env.pipeline.pending_write_queue) == 1)
    env.pipeline.flush_pending_writes()
    check("one D2H launch", len(env.controller.write_ops) == 1)
    host_kv, aux = env.controller.write_ops[0]
    check(
        "staging stays leased before the D2H ack",
        int(host_kv[0]) not in kv_host.free_tokens,
    )
    check("no belief before the storage ack", len(env.cache.storage_existence_cache) == 0)

    ack = next(iter(env.pipeline.ongoing_write_through))
    env.pipeline.finish_backup_ack(ack)
    check(
        "D2H ack alone publishes no belief",
        len(env.cache.storage_existence_cache) == 0,
    )
    check(
        "staging stays leased until the storage ack",
        int(host_kv[0]) not in kv_host.free_tokens,
    )
    op = next(iter(env.pipeline.ongoing_backup))
    env.pipeline.finish_storage_write_ack(op)

    beliefs = env.cache.storage_existence_cache
    check(
        "KV belief covers all pages",
        beliefs.covers_all(PoolName.KV, HASHES, extra_cover=()),
    )
    for pool, keys in (
        (PoolName.INDEXER, HASHES),
        (PoolName.DRAFT, HASHES),
        (PoolName.DRAFT_INDEXER, HASHES),
        (PoolName.MAMBA, ["h2"]),
    ):
        check(
            f"{pool.value} belief recorded per pool",
            beliefs.covers_all(pool, keys, extra_cover=()),
        )
    check("one belief per written page per pool", len(beliefs) == 13,
          f"len={len(beliefs)}")
    check(
        "storage ack releases the staging lease",
        int(host_kv[0]) in kv_host.free_tokens
        and all(
            int(t.host_indices[0]) in mamba_host.free_tokens
            for t in aux
            if t.name == PoolName.MAMBA
        ),
    )

    files = set(os.listdir(env.backend_dir))
    expected = {
        "h0_trial_0_1.bin",
        "h1_trial_0_1.bin",
        "h2_trial_0_1.bin",
        "h0.indexer_trial_0_1.bin",
        "h0.draft_trial_0_1.bin",
        "h0.draft_indexer_trial_0_1.bin",
        "h2.mamba_trial_0_1.bin",
    }
    check(
        "real file backend wrote every pool",
        expected <= files,
        f"missing={sorted(expected - files)}",
    )

    req, read_kv, read_mamba, read_xfers, results, planned = stage_fetch(env)
    check(
        "backend fetch succeeds for every pool",
        all(all(v) for v in results.values()),
        str(results),
    )
    check("staged plan built", planned)
    check("plan carries the recurrent slot", req.staged_prefetch_plan.mamba_slots == 1)
    check(
        "admission metadata matches the plan",
        (req.host_hit_length, req.mamba_host_hit_length) == (NUM_TOKENS, 1),
    )

    loaded = load_back(env, req)
    check("load-back returns the committed span", loaded is not None and len(loaded[0]) == NUM_TOKENS)
    check("request state slot bound", req.kv.mamba_pool_idx is not None)
    inserted = env.cache.inserted[-1]
    check("node copy published through insert", inserted.mamba_value is not None)

    env.pipeline.try_finish_load_back(-1)
    kv_dst = env.controller.last_load
    kv_dev = env.devices[PoolName.KV]
    mamba_dev = env.devices[PoolName.MAMBA]
    draft_dev = env.devices[PoolName.DRAFT]
    indexer_dev = env.devices[PoolName.INDEXER]
    pages = torch.arange(NUM_PAGES) * PAGE_SIZE
    dst_pages = torch.tensor([int(kv_dst[int(p)]) // PAGE_SIZE for p in pages])

    check(
        "target KV restored",
        torch.equal(kv_dev.data[kv_dst], kv_dev.data[0:NUM_TOKENS]),
    )
    check(
        "draft KV restored from its own pool",
        torch.equal(draft_dev.data[dst_pages], draft_dev.data[pages // PAGE_SIZE]),
    )
    check(
        "draft KV is distinct from target KV",
        not torch.equal(
            draft_dev.data[dst_pages], kv_dev.data[kv_dst]
        ),
    )
    check(
        "QSA indexer pages restored",
        torch.equal(
            indexer_dev.data[dst_pages], indexer_dev.data[pages // PAGE_SIZE]
        ),
    )
    node_slot = int(inserted.mamba_value[0])
    req_slot = int(req.kv.mamba_pool_idx)
    check(
        "non-redundant node copy is retained past the ack",
        node_slot not in mamba_dev.free,
    )
    check(
        "node copy carries the recurrent checkpoint",
        torch.equal(mamba_dev.data[node_slot], mamba_dev.data[SOURCE_MAMBA_SLOT]),
    )
    check(
        "request slot carries the recurrent checkpoint",
        torch.equal(mamba_dev.data[req_slot], mamba_dev.data[SOURCE_MAMBA_SLOT]),
    )
    check(
        "node copy and request slot are distinct fresh slots",
        node_slot != req_slot
        and node_slot != SOURCE_MAMBA_SLOT
        and req_slot != SOURCE_MAMBA_SLOT,
    )
    check(
        "staging drained after the fill ack",
        int(read_kv[0]) in kv_host.free_tokens
        and int(read_mamba[0]) in mamba_host.free_tokens,
    )
    check(
        "no load-back entry survives its ack",
        not env.pipeline.ongoing_buffer_load_back,
    )


def test_side_state_hole() -> None:
    print("missing side-state is not credited and re-arms the write:")
    env = make_pipeline()
    write_node(env)

    missing = "h1.draft_indexer_trial_0_1.bin"
    os.unlink(os.path.join(env.backend_dir, missing))
    result = env.backend.batch_exists_v2(
        HASHES,
        [
            PoolTransfer(
                name=PoolName.DRAFT_INDEXER,
                keys=HASHES,
                hit_policy=PoolHitPolicy.ALL_PAGES,
            )
        ],
    )
    check(
        "hole shortens the usable prefix",
        result.kv_hit_pages == 1,
        f"kv_hit_pages={result.kv_hit_pages}",
    )
    check(
        "per-pool hit count reports the hole",
        result.extra_pool_hit_pages.get(PoolName.DRAFT_INDEXER.value) == 1
        or result.extra_pool_hit_pages.get(PoolName.DRAFT_INDEXER) == 1,
        str(result.extra_pool_hit_pages),
    )

    beliefs = StorageExistenceCache()
    for pool, keys in (
        (PoolName.KV, HASHES),
        (PoolName.INDEXER, HASHES),
        (PoolName.DRAFT, HASHES),
        (PoolName.MAMBA, ["h2"]),
    ):
        beliefs.add(pool, keys)
    env.cache.storage_existence_cache = beliefs
    env.pipeline.enqueue_backup_intent(NODE_ID)
    check(
        "KV cover alone does not skip a side-state hole",
        len(env.pipeline.pending_write_queue) == 1,
    )
    env.pipeline.flush_pending_writes()
    check(
        "sidecar-only rewrite keeps the write backlog balanced",
        env.pipeline.write_backlog_tokens_ == 0,
        f"backlog={env.pipeline.write_backlog_tokens_}",
    )
    ack = next(iter(env.pipeline.ongoing_write_through))
    env.pipeline.finish_backup_ack(ack)
    op = next(iter(env.pipeline.ongoing_backup))
    env.pipeline.finish_storage_write_ack(op)

    env.cache.storage_existence_cache = StorageExistenceCache()
    for pool, keys in (
        (PoolName.KV, HASHES),
        (PoolName.INDEXER, HASHES),
        (PoolName.DRAFT, HASHES),
        (PoolName.DRAFT_INDEXER, HASHES),
        (PoolName.MAMBA, ["h2"]),
    ):
        beliefs.add(pool, keys)
    env.cache.storage_existence_cache = beliefs
    env.pipeline.pending_write_queue.clear()
    env.pipeline.enqueue_backup_intent(NODE_ID)
    check(
        "fully covered node is not rewritten",
        len(env.pipeline.pending_write_queue) == 0,
    )


def test_cancel_and_reuse() -> None:
    print("cancel/failure drains staging; slots are safe to reuse:")
    env = make_pipeline()
    write_node(env)
    kv_host = env.pools[PoolName.KV].host_pool
    mamba_host = env.pools[PoolName.MAMBA].host_pool
    beliefs_before = len(env.cache.storage_existence_cache)

    req, read_kv, read_mamba, read_xfers, results, planned = stage_fetch(env)
    check("fetch completed before the cancel", planned)
    env.pipeline.release_staged_hold(req.cache_request_handle, reason="abort")
    check(
        "cancel drops the staged plan",
        req.cache_request_handle not in env.pipeline.staged_prefetches,
    )
    check(
        "cancel frees KV and Mamba staging",
        int(read_kv[0]) in kv_host.free_tokens
        and int(read_mamba[0]) in mamba_host.free_tokens,
    )
    check(
        "cancel publishes no belief",
        len(env.cache.storage_existence_cache) == beliefs_before,
    )
    check(
        "cancel surfaces no prefix",
        len(req.prefix_indices) == 0
        and not env.pipeline.ongoing_buffer_load_back,
    )

    # Reuse the very slots the cancelled fetch held, with new (hashed) content.
    new_hashes = ["n0", "n1", "n2"]
    env.cache.storage_existence_cache = StorageExistenceCache()
    env.tree.hash_values = list(new_hashes)
    env.devices[PoolName.KV].data[0:NUM_TOKENS] = 9
    env.devices[PoolName.MAMBA].data[SOURCE_MAMBA_SLOT] = 7
    write_node(env)
    req, read_kv, read_mamba, read_xfers, results, planned = stage_fetch(
        env, hashes=new_hashes
    )
    check("second fetch reuses the drained staging", planned)
    loaded = load_back(env, req)
    env.pipeline.try_finish_load_back(-1)
    check("second load-back succeeds", loaded is not None)
    check(
        "reused slots restore new KV content",
        torch.equal(
            env.devices[PoolName.KV].data[env.controller.last_load],
            torch.full((NUM_TOKENS, 4), 9, dtype=torch.uint8),
        ),
    )
    check(
        "reused slots restore new recurrent content",
        torch.equal(
            env.devices[PoolName.MAMBA].data[int(req.kv.mamba_pool_idx)],
            torch.full((8,), 7, dtype=torch.uint8),
        ),
    )


def test_load_back_failure_rollback() -> None:
    print("a failed load-back rolls back its slot and is safely retried:")
    env = make_pipeline()
    write_node(env)
    kv_host = env.pools[PoolName.KV].host_pool
    mamba_host = env.pools[PoolName.MAMBA].host_pool
    beliefs_before = len(env.cache.storage_existence_cache)
    inserts_before = len(env.cache.inserted)
    req, read_kv, read_mamba, _, _, planned = stage_fetch(env)
    check("fetch completed before the failure", planned)

    # The recurrent slot is prepared before cc.load runs; a load failure after
    # that allocation must give the slot back before the retry.
    alloc = env.cache.req_to_token_pool.mamba_allocator
    mamba_free_before = list(alloc.pool.free)
    allocs_before = alloc.allocs
    env.controller.fail_next_load = True
    env.pipeline.max_staged_admission_defers = 1
    check("failed load-back returns None", load_back(env, req) is None)
    check(
        "failure reached the prepared state slot",
        alloc.allocs == allocs_before + 1,
        f"allocs={alloc.allocs}",
    )
    check(
        "failure gives the request state slot back",
        req.kv.mamba_pool_idx is None and alloc.pool.free == mamba_free_before,
    )
    check(
        "failure publishes nothing",
        len(env.cache.inserted) == inserts_before
        and len(req.prefix_indices) == 0
        and len(env.cache.storage_existence_cache) == beliefs_before,
    )
    check(
        "exhausted failure drains staging and the hold",
        req.cache_request_handle not in env.pipeline.staged_prefetches
        and int(read_kv[0]) in kv_host.free_tokens
        and int(read_mamba[0]) in mamba_host.free_tokens
        and not env.pipeline.ongoing_buffer_load_back,
    )

    # The drained request slots and KV staging carry the next attempt.
    req2, _, _, _, _, planned2 = stage_fetch(env)
    check("retry after the failure stages again", planned2)
    loaded = load_back(env, req2)
    check("retry after the failure succeeds", loaded is not None)
    env.pipeline.try_finish_load_back(-1)
    check(
        "retry restores the recurrent checkpoint into a fresh slot",
        torch.equal(
            env.devices[PoolName.MAMBA].data[int(req2.kv.mamba_pool_idx)],
            env.devices[PoolName.MAMBA].data[SOURCE_MAMBA_SLOT],
        ),
    )


def test_redundant_node_copy_ack() -> None:
    print("a redundant node copy is freed only at the fill ack:")
    env = make_pipeline()
    write_node(env)
    env.cache.mamba_exist_on_insert = True
    req, read_kv, read_mamba, _, _, planned = stage_fetch(env)
    check("fetch completed before the redundant insert", planned)
    loaded = load_back(env, req)
    check("load-back publishes the span", loaded is not None)
    inserted = env.cache.inserted[-1]
    node_slot = int(inserted.mamba_value[0])
    req_slot = int(req.kv.mamba_pool_idx)
    mamba_dev = env.devices[PoolName.MAMBA]
    check(
        "node copy stays live until the fill ack",
        node_slot not in mamba_dev.free,
    )
    env.pipeline.try_finish_load_back(-1)
    check(
        "fill ack frees the redundant node copy",
        node_slot in mamba_dev.free,
    )
    check(
        "fill ack keeps the request slot and its state",
        req_slot not in mamba_dev.free
        and torch.equal(mamba_dev.data[req_slot], mamba_dev.data[SOURCE_MAMBA_SLOT]),
    )
    check(
        "fill ack frees the host bounce",
        int(read_kv[0]) in env.pools[PoolName.KV].host_pool.free_tokens
        and int(read_mamba[0]) in env.pools[PoolName.MAMBA].host_pool.free_tokens,
    )


def test_admission_pressure() -> None:
    print("recurrent pressure defers without charging or leaking:")
    env = make_pipeline()
    write_node(env)
    req, read_kv, read_mamba, read_xfers, results, planned = stage_fetch(env)
    handle = req.cache_request_handle
    alloc = env.cache.req_to_token_pool.mamba_allocator
    saved_free = list(alloc.pool.free)
    alloc.pool.free = []

    check("deferred load-back returns None", load_back(env, req) is None)
    check("deferral is visible to the scheduler", req._staged_admission_deferred)
    check(
        "deferral keeps the staged plan and estimate",
        handle in env.pipeline.staged_prefetches
        and req.host_hit_length == NUM_TOKENS
        and req.staged_prefetch_plan is not None,
    )
    check(
        "deferral charges no budget and binds no slot",
        req.kv.mamba_pool_idx is None and alloc.pool.free == [],
    )
    check(
        "deferral keeps the source staging leased",
        int(read_kv[0]) not in env.pools[PoolName.KV].host_pool.free_tokens
        and len(env.pipeline.ongoing_buffer_load_back) == 0,
    )

    alloc.pool.free = saved_free
    loaded = load_back(env, req)
    check("retry succeeds after a slot is released", loaded is not None)
    env.pipeline.try_finish_load_back(-1)

    # Bounded retry: exhausting it drops the hold and falls back to recompute.
    env2 = make_pipeline()
    write_node(env2)
    req2, read_kv2, read_mamba2, _, _, planned = stage_fetch(env2)
    env2.pipeline.max_staged_admission_defers = 1
    alloc2 = env2.cache.req_to_token_pool.mamba_allocator
    alloc2.pool.free = []
    check("exhausted retry returns None", load_back(env2, req2) is None)
    check(
        "exhausted retry releases the hold",
        req2.cache_request_handle not in env2.pipeline.staged_prefetches,
    )
    check(
        "fallback clears every charged field",
        req2.staged_prefetch_plan is None
        and req2.host_hit_length == 0
        and req2.swa_host_hit_length == 0
        and req2.mamba_host_hit_length == 0
        and req2.storage_hit_length == 0,
    )
    check(
        "fallback drains staging without a reservation",
        int(read_kv2[0]) in env2.pools[PoolName.KV].host_pool.free_tokens
        and int(read_mamba2[0]) in env2.pools[PoolName.MAMBA].host_pool.free_tokens
        and alloc2.pool.free == [],
    )
    check("fallback is logged as a deferral", bool(env2.cache.deferred))

    # A hit that did not stage the recurrent checkpoint is not credited.
    env3 = make_pipeline()
    write_node(env3)
    req3, read_kv3, _, _, _, planned = stage_fetch(env3, include_mamba=False)
    check(
        "KV-only hit carries no recurrent slot",
        planned and req3.staged_prefetch_plan.mamba_slots == 0,
    )
    env3.pipeline.max_staged_admission_defers = 1
    check("missing recurrent state defers admission", load_back(env3, req3) is None)
    check(
        "missing recurrent state falls back without credit or leak",
        req3.cache_request_handle not in env3.pipeline.staged_prefetches
        and req3.host_hit_length == 0
        and req3.mamba_host_hit_length == 0
        and int(read_kv3[0]) in env3.pools[PoolName.KV].host_pool.free_tokens
        and not env3.pipeline.ongoing_buffer_load_back,
    )


def _load_scheduler_methods():
    tree = ast.parse((ROOT / "srt/managers/scheduler.py").read_text())
    cls = next(n for n in tree.body if getattr(n, "name", None) == "Scheduler")
    wanted = {
        "_fsched_candidate_waiting",
        "_fsched_staged_eligible",
        "_fsched_eligible_waiting",
    }
    cls.body = [n for n in cls.body if getattr(n, "name", None) in wanted]
    cls.bases = []
    cls.decorator_list = []
    module = ast.Module(
        body=ast.parse("from __future__ import annotations").body + [cls],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    env = {"__name__": "scheduler_under_test"}
    exec(compile(module, "scheduler.py", "exec"), env)
    return env["Scheduler"]


class _Eligibility:
    def __init__(self, available=4, evictable=0, pending=(), supports=True):
        self.available = available
        self.evictable = evictable
        self.pending = set(pending)
        self._supports = supports
        self.polls = []
        self.complete_on_poll = set()

    def has_ongoing_prefetch(self, handle):
        return handle in self.pending

    def check_prefetch_progress(self, handle):
        self.polls.append(handle)
        if handle in self.complete_on_poll:
            self.pending.discard(handle)
        return handle not in self.pending

    def supports_mamba(self):
        return self._supports

    def mamba_evictable_size(self):
        return self.evictable


class _Alloc:
    def __init__(self, available=4):
        self.available = available

    def schedulable_available_size(self):
        return self.available


class _Sched:
    def __init__(self, eligible, fsched=True):
        self.fsched = object() if fsched else None
        self.enable_hicache_storage = True
        self.tree_cache = eligible
        self.req_to_token_pool = types.SimpleNamespace(
            mamba_allocator=_Alloc(eligible.available)
        )
        self.waiting_queue = []

    # Bound after the methods are loaded from the patched scheduler source.
    _fsched_candidate_waiting = None
    _fsched_staged_eligible = None
    _fsched_eligible_waiting = None


def test_fsched_eligibility() -> None:
    print("fsched eligibility/ownership:")
    Scheduler = _load_scheduler_methods()
    _Sched._fsched_candidate_waiting = Scheduler._fsched_candidate_waiting
    _Sched._fsched_staged_eligible = Scheduler._fsched_staged_eligible
    _Sched._fsched_eligible_waiting = Scheduler._fsched_eligible_waiting
    req = FakeReq()
    req.mamba_host_hit_length = 1

    eligible = _Eligibility(available=4, pending={req.cache_request_handle})
    check(
        "pending storage I/O leaves the candidate out of the auction",
        not Scheduler._fsched_staged_eligible(_Sched(eligible), req),
    )
    eligible.pending.clear()
    check(
        "eligibility resumes after the I/O completes",
        Scheduler._fsched_staged_eligible(_Sched(eligible), req),
    )

    eligible.available = 0
    check(
        "unavailable recurrent slots defer the candidate",
        not Scheduler._fsched_staged_eligible(_Sched(eligible), req),
    )
    eligible.evictable = 2
    check(
        "released/evictable slots restore eligibility",
        Scheduler._fsched_staged_eligible(_Sched(eligible), req),
    )
    req.kv.holds_mamba = True
    req.mamba_host_hit_length = 99
    eligible.evictable = 0
    check(
        "a continuing chunk owns its slot and stays eligible",
        Scheduler._fsched_staged_eligible(_Sched(eligible), req),
    )

    unrelated = FakeReq("r2")
    other = FakeReq("r3")
    other.mamba_host_hit_length = 99
    eligible.available = 4
    eligible.pending = {other.cache_request_handle}
    sched = _Sched(eligible)
    waiting = [other, unrelated]
    check(
        "an ineligible head does not stall unrelated candidates",
        Scheduler._fsched_eligible_waiting(sched, waiting) == [unrelated],
    )

    # The admission loop only polls auction winners, so a request filtered out
    # for pending I/O would never retire its probe. The candidate view polls
    # every waiting request first, then applies eligibility.
    other.mamba_host_hit_length = 0
    eligible.available = 4
    eligible.pending = {other.cache_request_handle}
    eligible.polls.clear()
    sched.waiting_queue = [other, unrelated]
    check(
        "a deferred storage probe is still polled",
        Scheduler._fsched_candidate_waiting(sched) == [unrelated]
        and other.cache_request_handle in eligible.polls,
    )
    eligible.complete_on_poll = {other.cache_request_handle}
    check(
        "a probe completed by the poll rejoins the same auction",
        Scheduler._fsched_candidate_waiting(sched) == [other, unrelated],
    )
    eligible.complete_on_poll.clear()
    eligible.pending = {
        other.cache_request_handle,
        unrelated.cache_request_handle,
    }
    check(
        "an all-deferred queue has no auction plan to run",
        Scheduler._fsched_candidate_waiting(sched) == [],
    )

    check(
        "native path keeps the full queue when fsched is off",
        Scheduler._fsched_eligible_waiting(_Sched(eligible, fsched=False), waiting)
        == waiting,
    )

    source = (ROOT / "srt/managers/scheduler.py").read_text()
    check(
        "scheduler wiring: trial fsched guard, eligibility filter, staged continue",
        'hicache_host_memory_mode == "buffer_only"' in source
        and "self._fsched_candidate_waiting()" in source
        and "if not fifo and self.chunked_req is None" in source
        and "check_prefetch_progress(" in source
        and "self._fsched_eligible_waiting(" in source
        and "staged_defer" in source
        and "and buffer_pipeline is not None" in source,
    )
    production_guard = (
        "and not self.enable_hierarchical_cache and not self.enable_hisparse"
    )
    trial_guard = "and not _fsched_hicache_trial_allowed("
    check(
        "fsched guard is exactly one of the two profiles",
        (production_guard in source) != (trial_guard in source),
    )
    check(
        "the trial guard is not the bare buffer-only/file pair",
        'and not (\n'
        "                    self.enable_hierarchical_cache\n"
        "                    and not (\n"
        '                        get_memory().hicache_host_memory_mode == "buffer_only"'
        not in source,
    )
    if production_guard in source:
        check("production fsched guard untouched", True)


def _load_fsched_hicache_guard(memory, spec, algorithm):
    module = ast.parse((ROOT / "srt/managers/scheduler.py").read_text())
    guards = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_fsched_hicache_trial_allowed"
    ]
    check("trial HiCache guard is one module-level predicate", len(guards) == 1)
    env = {
        "__name__": "scheduler_hicache_guard_under_test",
        "get_memory": lambda: memory,
        "get_spec": lambda: spec,
        "SpeculativeAlgorithm": algorithm,
    }
    future = ast.parse("from __future__ import annotations").body
    exec(
        compile(
            ast.Module(body=future + guards, type_ignores=[]),
            "scheduler.py",
            "exec",
        ),
        env,
    )
    return env["_fsched_hicache_trial_allowed"]


def test_fsched_hicache_guard() -> None:
    print("audited HiCache trial startup boundary:")
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    tree_module = types.ModuleType("sglang.srt.mem_cache.unified_radix_cache")

    class UnifiedRadixCache:
        pass

    tree_module.UnifiedRadixCache = UnifiedRadixCache
    sys.modules["sglang.srt.mem_cache.unified_radix_cache"] = tree_module

    memory = types.SimpleNamespace(
        hicache_host_memory_mode="buffer_only", hicache_storage_backend="file"
    )
    spec = types.SimpleNamespace(
        speculative_num_steps=3,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=4,
    )
    allowed = _load_fsched_hicache_guard(memory, spec, SpeculativeAlgorithm)

    def hf(*architectures):
        return types.SimpleNamespace(architectures=list(architectures))

    def draft(config):
        # The spec worker exposes its own draft worker; the draft runner is
        # what the MTP layer was loaded into.
        return types.SimpleNamespace(
            draft_worker=types.SimpleNamespace(
                draft_runner=types.SimpleNamespace(
                    model_config=types.SimpleNamespace(hf_config=config)
                )
            )
        )

    target = hf("Qwen4ExpForConditionalGeneration")
    draft_ok = draft(hf("Qwen4ExpForCausalLMMTP"))
    unified = UnifiedRadixCache()

    def case(algo=SpeculativeAlgorithm.EAGLE, target_hf=target, draft_worker=draft_ok, tree=unified):
        return allowed(algo, target_hf, draft_worker, tree)

    check("the audited Qwen3.8 NEXTN + MTP draft configuration is accepted", case())
    check(
        "the raw NEXTN spelling resolves to the accepted EAGLE enum",
        SpeculativeAlgorithm.from_string("nextn") == SpeculativeAlgorithm.EAGLE
        and case(algo=SpeculativeAlgorithm.from_string("nextn")),
    )

    # Reject the MTP-off arm patch 64 allows fsched to serve, and every other
    # speculation family that is not the resolved real EAGLE.
    check("MTP off is rejected", not case(algo=SpeculativeAlgorithm.NONE, draft_worker=None))
    check(
        "the resolved algorithm alone must be EAGLE, draft runner or not",
        not case(algo=SpeculativeAlgorithm.NONE),
    )
    check("a missing draft worker is rejected", not case(draft_worker=None))
    check(
        "EAGLE3 is rejected although is_eagle() is true",
        SpeculativeAlgorithm.EAGLE3.is_eagle()
        and not case(algo=SpeculativeAlgorithm.EAGLE3),
    )
    check(
        "FROZEN_KV_MTP is rejected although is_eagle() is true",
        SpeculativeAlgorithm.FROZEN_KV_MTP.is_eagle()
        and not case(algo=SpeculativeAlgorithm.FROZEN_KV_MTP),
    )
    check("NGRAM is rejected", not case(algo=SpeculativeAlgorithm.NGRAM))

    spec.speculative_num_steps = 2
    check("a 2/1/4 schedule is rejected", not case())
    spec.speculative_num_steps = 3
    spec.speculative_eagle_topk = 2
    check("a 3/2/4 schedule is rejected", not case())
    spec.speculative_eagle_topk = 1
    spec.speculative_num_draft_tokens = 3
    check("a 3/1/3 schedule is rejected", not case())
    spec.speculative_num_draft_tokens = 4

    check(
        "a wrong target architecture is rejected",
        not case(target_hf=hf("Qwen3_5ForConditionalGeneration")),
    )
    check(
        "a missing target architecture is rejected",
        not case(target_hf=types.SimpleNamespace(architectures=None)),
    )
    check(
        "the target architecture alone does not stand in for the draft",
        not case(draft_worker=draft(hf("Qwen4ExpForConditionalGeneration"))),
    )
    check(
        "a missing draft runner is rejected",
        not case(draft_worker=types.SimpleNamespace(draft_worker=None)),
    )
    check(
        "a draft without a loaded architecture is rejected",
        not case(draft_worker=draft(types.SimpleNamespace(architectures=[]))),
    )
    check(
        "a non-unified radix tree is rejected",
        not case(tree=types.SimpleNamespace(disable=False)),
    )

    memory.hicache_host_memory_mode = "cache"
    check("cached host memory mode is rejected", not case())
    memory.hicache_host_memory_mode = "buffer_only"
    memory.hicache_storage_backend = None
    check("a non-file storage backend is rejected", not case())
    memory.hicache_storage_backend = "file"
    check("the restored audited configuration is accepted", case())

    source = (ROOT / "srt/managers/scheduler.py").read_text()
    check(
        "fsched passes the resolved configuration to the trial guard",
        "and not _fsched_hicache_trial_allowed(" in source
        and "self.spec_algorithm,\n"
        "                        self.model_config.hf_config,\n"
        "                        self.draft_worker,\n"
        "                        self.tree_cache," in source,
    )


def test_admission_charge() -> None:
    print("recurrent admission charge (no double charge on continuation):")
    tree = ast.parse((ROOT / "srt/managers/schedule_policy.py").read_text())
    cls = next(n for n in tree.body if getattr(n, "name", None) == "PrefillAdder")
    wanted = {"_mamba_gap_budget_for_req", "_update_prefill_budget"}
    cls.body = [n for n in cls.body if getattr(n, "name", None) in wanted]
    cls.bases = []
    cls.decorator_list = []
    module = ast.Module(
        body=ast.parse("from __future__ import annotations").body + [cls],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    env = {"__name__": "policy_under_test"}
    exec(compile(module, "schedule_policy.py", "exec"), env)
    adder = env[cls.name].__new__(env[cls.name])
    adder._mamba_slot_cost = 16

    req = FakeReq()
    req.mamba_host_hit_length = 1
    check(
        "fresh admission reserves the request slot and the host copy",
        adder._mamba_gap_budget_for_req(req, include_host_hit=True) == 32,
    )
    check(
        "request-state reservation without the host copy",
        adder._mamba_gap_budget_for_req(req) == 16,
    )
    req.kv.holds_mamba = True
    check(
        "continuing chunk does not re-charge its owned slot",
        adder._mamba_gap_budget_for_req(req) == 0,
    )
    check(
        "continuing chunk still charges an unconsumed host hit",
        adder._mamba_gap_budget_for_req(req, include_host_hit=True) == 16,
    )

    # Commit the reservation exactly once: the fresh staged hit debits the
    # request slot plus its node copy; the continuation debits nothing.
    class _Budget:
        def __init__(self):
            self.calls = []

        def reserve(self, *args, **kwargs):
            self.calls.append((args, kwargs))

    adder.ceil_paged_tokens = lambda n: n
    adder.memory_budget = _Budget()
    adder.dllm_config = None
    adder.rem_chunk_tokens = None
    adder.rem_input_tokens = 1000
    adder.rem_mamba_slots = 4
    adder.log_hit_tokens = 0
    adder.log_input_tokens = 0
    adder.reprocessed_log_hit_tokens = 0
    adder.reprocessed_log_input_tokens = 0
    fresh = FakeReq()
    fresh.mamba_host_hit_length = 1
    adder._update_prefill_budget(
        0,
        10,
        4,
        False,
        mamba_gap_reserve=adder._mamba_gap_budget_for_req(
            fresh, include_host_hit=True
        ),
    )
    check(
        "fresh staged hit debits both reserved slots once",
        adder.rem_mamba_slots == 2,
        f"rem={adder.rem_mamba_slots}",
    )
    check(
        "the reservation rides the shared memory budget",
        len(adder.memory_budget.calls) == 1
        and adder.memory_budget.calls[0][1]["extra_tokens"] == 32,
    )
    continuing = FakeReq()
    continuing.kv.holds_mamba = True
    continuing.mamba_host_hit_length = 1
    adder._update_prefill_budget(
        0,
        10,
        4,
        False,
        mamba_gap_reserve=adder._mamba_gap_budget_for_req(continuing),
        is_chunked_continuation=True,
    )
    check(
        "a continuing chunk leaves the slot count untouched",
        adder.rem_mamba_slots == 2,
        f"rem={adder.rem_mamba_slots}",
    )

    adder._mamba_slot_cost = 0
    req.kv.holds_mamba = False
    check("no mamba pool means no charge", adder._mamba_gap_budget_for_req(req, include_host_hit=True) == 0)


def test_recurrent_terminal_split() -> None:
    print("terminal prefill split at the deepest restorable page:")
    tree = ast.parse((ROOT / "srt/managers/schedule_policy.py").read_text())
    cls = next(n for n in tree.body if getattr(n, "name", None) == "PrefillAdder")
    cls.body = [
        n for n in cls.body if getattr(n, "name", None) == "_recurrent_terminal_split"
    ]
    cls.bases = []
    cls.decorator_list = []
    module = ast.Module(
        body=ast.parse("from __future__ import annotations").body + [cls],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    env = {"__name__": "policy_split_under_test"}
    exec(compile(module, "schedule_policy.py", "exec"), env)
    adder = env[cls.name].__new__(env[cls.name])
    adder.page_size = 64

    class _Cache:
        trial_recurrent_terminal_split = True

    class _PlainCache:
        pass

    req = FakeReq()

    def prompt(total: int) -> None:
        req.full_untruncated_fill_ids = list(range(total))

    adder.tree_cache = _PlainCache()
    prompt(8_192)
    check(
        "the ordinary path keeps the native terminal chunk",
        adder._recurrent_terminal_split(req, 7_936, 256) == 256,
    )
    adder.tree_cache = _Cache()
    check(
        "an aligned 8,192 prompt stops at 8,128",
        adder._recurrent_terminal_split(req, 7_936, 256) == 192,
    )
    prompt(96_000)
    check(
        "an aligned 96,000 prompt stops at 95,936",
        adder._recurrent_terminal_split(req, 95_232, 768) == 704,
    )
    check(
        "the final page runs as its own suffix",
        adder._recurrent_terminal_split(req, 95_936, 64) == 64,
    )
    check(
        "a restored prefix already at the boundary is untouched",
        adder._recurrent_terminal_split(req, 95_936, 0) == 0,
    )
    prompt(96_032)
    check(
        "a non-aligned prompt already ends below the boundary",
        adder._recurrent_terminal_split(req, 96_000, 32) == 32,
    )
    check(
        "a non-aligned prompt whose last chunk crosses the boundary stops there",
        adder._recurrent_terminal_split(req, 95_232, 800) == 768,
    )
    # The M3 fixture: 262,081 IDs. The deepest restorable key is
    # page_align(262,081 - 1) = 262,080, one token below the prompt end, so
    # the terminal chunk must stop at that page floor and leave the last
    # token as its own suffix. A capture at the unaligned extend end (262,081)
    # would be keyed at 262,080 by the insert and is not the same state.
    prompt(262_081)
    check(
        "an unaligned 262,081 prompt stops at the 262,080 page floor",
        adder._recurrent_terminal_split(req, 261_888, 193) == 192,
    )
    check(
        "its last token runs as its own one-token suffix",
        adder._recurrent_terminal_split(req, 262_080, 1) == 1,
    )
    prompt(96_000)
    check(
        "a non-terminal chunk is not capped",
        adder._recurrent_terminal_split(req, 3_968, 1_984) == 1_984,
    )
    prompt(128)
    check(
        "a one-forward prompt has no prefix and is unchanged",
        adder._recurrent_terminal_split(req, 0, 128) == 128,
    )
    prompt(8_192)
    check(
        "a restored prefix below the boundary reserves only the final page",
        adder._recurrent_terminal_split(req, 4_096, 4_096) == 4_032,
    )
    adder.tree_cache = _PlainCache()
    check(
        "the plain cache has no trial split even at the boundary",
        adder._recurrent_terminal_split(req, 7_936, 256) == 256,
    )

    source = (ROOT / "srt/managers/schedule_policy.py").read_text()
    check(
        "both the chunk-continuation and admission seams use the shared logic",
        source.count("self._recurrent_terminal_split(") == 2
        and "new_len = self._recurrent_terminal_split(" in source
        and "split_len = self._recurrent_terminal_split(" in source,
    )
    check(
        "the capped continuation is reported as truncated",
        "truncated = new_len < cand_extend_input_len" in source,
    )
    cache_source = (ROOT / "srt/mem_cache/unified_radix_cache.py").read_text()
    check(
        "only the trial buffer-only fence enables the split",
        cache_source.count("self.trial_recurrent_terminal_split = (") == 1
        and "self.trial_recurrent_terminal_split = False" in cache_source,
    )
    check(
        "the gate follows the MAMBA component, not a path or tag",
        "ComponentType.MAMBA in self.tree_components" in cache_source,
    )


def _load_mamba_ownership():
    env = {
        "__name__": "mamba_ownership_under_test",
        "Optional": Optional,
        "torch": torch,
        "get_and_increase_time_counter": lambda: 1,
    }
    mamba_tree = ast.parse(
        (ROOT / "srt/mem_cache/unified_cache/components/mamba.py").read_text()
    )
    mamba_cls = next(
        n for n in mamba_tree.body if getattr(n, "name", None) == "MambaComponent"
    )
    wanted = {
        "verify_caching_value",
        "commit_insert_component_data",
        "cleanup_after_caching_req",
    }
    mamba_cls.body = [n for n in mamba_cls.body if getattr(n, "name", None) in wanted]
    mamba_cls.bases = []
    mamba_cls.decorator_list = []
    module = ast.Module(
        body=ast.parse("from __future__ import annotations").body + [mamba_cls],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    exec(compile(module, "mamba.py", "exec"), env)
    env["MambaComponent"].component_type = ComponentType.MAMBA
    return env["MambaComponent"]


def test_recurrent_endpoint_depth() -> None:
    print("recurrent checkpoint is published only at its capture depth:")
    Mamba = _load_mamba_ownership()

    def component(frees, int8=None):
        comp = Mamba.__new__(Mamba)
        comp.int8_ckpt_pool = int8
        comp._free_mamba_value = frees.append
        return comp

    # Unfinished inserts donate a fresh pool slot for the tree.
    frees = []
    matched = base.InsertParams(mamba_value=torch.tensor([7]), mamba_seqlen=8_128)
    component(frees).verify_caching_value(matched, 8_128, is_finished=False)
    check(
        "an unfinished checkpoint at the insertion key is published",
        matched.mamba_value is not None
        and matched.mamba_seqlen == 8_128
        and not frees,
    )
    donated = torch.tensor([8])
    deeper = base.InsertParams(mamba_value=donated, mamba_seqlen=8_192)
    component(frees).verify_caching_value(deeper, 8_128, is_finished=False)
    check(
        "a checkpoint captured one page deeper is rejected",
        deeper.mamba_value is None and deeper.mamba_seqlen is None,
    )
    check(
        "the rejected donation returns to the pool exactly once",
        frees == [donated],
        f"freed={frees}",
    )
    absent_value = torch.tensor([9])
    absent = base.InsertParams(mamba_value=absent_value, mamba_seqlen=None)
    component(frees).verify_caching_value(absent, 8_128, is_finished=False)
    check(
        "an absent checkpoint depth is rejected, not relabelled",
        absent.mamba_value is None and frees == [donated, absent_value],
    )

    # Finished non-int8 inserts publish the request's own keep-slot index;
    # rejection must leave that state to cleanup.
    frees = []
    finished_deeper = base.InsertParams(
        mamba_value=torch.tensor([11]), mamba_seqlen=8_192
    )
    component(frees).verify_caching_value(finished_deeper, 8_128, is_finished=True)
    check(
        "a finished re-touch drops the mismatched value without freeing request state",
        finished_deeper.mamba_value is None and not frees,
        f"freed={frees}",
    )
    finished_match = base.InsertParams(mamba_value=torch.tensor([12]), mamba_seqlen=8_128)
    component(frees).verify_caching_value(finished_match, 8_128, is_finished=True)
    check(
        "a finished checkpoint at the insertion key is still published",
        finished_match.mamba_value is not None and not frees,
    )
    int8_frees = []
    int8_value = torch.tensor([13])
    int8_finished = base.InsertParams(mamba_value=int8_value, mamba_seqlen=8_192)
    component(int8_frees, int8=object()).verify_caching_value(
        int8_finished, 8_128, is_finished=True
    )
    check(
        "the finished int8 committed copy is freed on rejection",
        int8_finished.mamba_value is None and int8_frees == [int8_value],
    )

    class _NodeData:
        value = None
        lock_ref = 0
        session_ref = 0
        session_ids = None
        host_value = None
        host_lock_ref = 0

    class _Node:
        def __init__(self):
            self.component_data = {ComponentType.MAMBA: _NodeData()}
            self.last_access_time = 0.0

    class _Lru:
        def __init__(self):
            self.touched = 0

        def insert_mru(self, node):
            pass

        def reset_node_mru(self, node):
            self.touched += 1

    class _TreeCore:
        def __init__(self):
            self.lru_lists = {ComponentType.MAMBA: _Lru()}
            self.component_evictable_size_ = {ComponentType.MAMBA: 0}

        def set_component_device_value(self, node_id, ct, value):
            raise AssertionError("a rejected value must not be attached")

    comp = component([])
    comp.mamba_max_states_per_path = -1
    comp.tree_core = _TreeCore()
    kv_only_node = _Node()
    kv_only_result = base.InsertResult(prefix_len=8_128)
    comp.commit_insert_component_data(
        node=kv_only_node,
        is_new_leaf=True,
        params=base.InsertParams(),
        result=kv_only_result,
        cache_actions=[],
    )
    check(
        "a rejected value publishes a KV-only leaf",
        kv_only_node.component_data[ComponentType.MAMBA].value is None
        and kv_only_result.mamba_exist,
    )

    existing = _NodeData()
    existing.value = torch.tensor([42])
    node2 = _Node()
    node2.component_data[ComponentType.MAMBA] = existing
    result2 = base.InsertResult(prefix_len=8_128)
    comp.commit_insert_component_data(
        node=node2,
        is_new_leaf=False,
        params=base.InsertParams(
            mamba_value=torch.tensor([43]), mamba_seqlen=8_128
        ),
        result=result2,
        cache_actions=[],
    )
    check(
        "an existing node keeps its original owned state",
        existing.value.tolist() == [42] and result2.mamba_exist,
    )

    # Cleanup after a rejected finished value must release every request
    # slot, not keep a ping-pong slot the tree never took.
    class _Pool:
        def __init__(self):
            self.calls = []

        def get_mamba_ping_pong_keep_idx(self, req):
            return 0

        def free_mamba_cache(self, req, mamba_ping_pong_track_buffer_to_keep=None):
            self.calls.append(mamba_ping_pong_track_buffer_to_keep)

    pool = _Pool()
    comp.cache = types.SimpleNamespace(
        enable_mamba_extra_buffer=True, req_to_token_pool=pool
    )
    comp.cleanup_after_caching_req(
        req=FakeReq(),
        is_finished=True,
        insert_result=base.InsertResult(prefix_len=8_128, mamba_exist=True),
        insert_params=base.InsertParams(),
    )
    check(
        "a rejected finished value frees the whole request state",
        pool.calls == [None],
        f"keep={pool.calls}",
    )

    # Both insert paths verify after the final key is settled and before the
    # insert; the finished one runs after the adopted-prefix clamp.
    source = (ROOT / "srt/mem_cache/unified_radix_cache.py").read_text()
    finished_at = source.index("def cache_finished_req(")
    unfinished_at = source.index("def cache_unfinished_req(")
    clamp_at = source.index("effective_cache_len = _protect_finished_cache_len(")
    insert_at = source.index("result = self.insert(insert_params)", finished_at)
    check(
        "the finished insert verifies after the clamp and before the insert",
        finished_at
        < clamp_at
        < source.index("_verify_recurrent_endpoint(", finished_at)
        < insert_at,
    )
    check(
        "the unfinished insert verifies before its insert too",
        unfinished_at
        < source.index("_verify_recurrent_endpoint(", unfinished_at)
        < source.index("result = self.insert(insert_params)", unfinished_at),
    )
    check(
        "the helper is called at both sites and defined once",
        source.count("_verify_recurrent_endpoint(") == 3,
    )
    mamba_source = (ROOT / "srt/mem_cache/unified_cache/components/mamba.py").read_text()
    check(
        "the component records its capture depth next to the value",
        "insert_params.mamba_seqlen = cache_len" in mamba_source
        and "if params.mamba_seqlen == key_len:" in mamba_source,
    )


def test_finished_protected_prefix() -> None:
    print("finished insert keeps the adopted prefix:")
    defs = load_defs(
        "sglang.srt.mem_cache.unified_radix_cache_finish",
        ROOT / "srt/mem_cache/unified_radix_cache.py",
        ["_protect_finished_cache_len"],
    )
    clamp = defs._protect_finished_cache_len
    check(
        "a zero component floor keeps the adopted chunked-prefill prefix",
        clamp(0, 1984, 2008) == 1984,
        f"got {clamp(0, 1984, 2008)}",
    )
    check(
        "a shorter recurrent boundary keeps the adopted prefix",
        clamp(1792, 1984, 2008) == 1984,
        f"got {clamp(1792, 1984, 2008)}",
    )
    check(
        "a longer component boundary stays, bounded by the owned span",
        clamp(2048, 1984, 2008) == 2008,
        f"got {clamp(2048, 1984, 2008)}",
    )
    check(
        "a request with no adopted prefix keeps its component floor",
        clamp(1024, 0, 2008) == 1024,
        f"got {clamp(1024, 0, 2008)}",
    )
    check("an empty owned span stays empty", clamp(0, 0, 0) == 0)
    source = (ROOT / "srt/mem_cache/unified_radix_cache.py").read_text()
    call = "effective_cache_len = _protect_finished_cache_len("
    finished_at = source.index("def cache_finished_req(")
    unfinished_at = source.index("def cache_unfinished_req(")
    check(
        "only the finished-request insert calls the clamp",
        source.count(call) == 1
        and finished_at < source.index(call) < unfinished_at,
    )
    names = {
        node.name
        for node in ast.parse(source).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    check(
        "the clamp keeps the surrounding module definitions",
        {"_protect_finished_cache_len", "_OngoingWriteThrough", "UnifiedRadixCache"}
        <= names
        and source.count("class _OngoingWriteThrough(NamedTuple):") == 1
        and source.count("# Truncate if needed") == 1,
        f"missing {names ^ {'_protect_finished_cache_len', '_OngoingWriteThrough', 'UnifiedRadixCache'}}",
    )


class _UseRecorder:
    """Recording stand-in for RadixCacheMetricsCollector's use methods."""

    def __init__(self):
        self.outcomes: dict[str, int] = {}
        self.full: dict[str, int] = {}
        self.mamba: dict[str, int] = {}
        self.qsa: dict[tuple[str, str], int] = {}
        self.calls = 0

    def increment_hicache_request_outcome(self, outcome):
        self.calls += 1
        self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1

    def increment_hicache_used_full_tokens(self, num_tokens, source):
        self.calls += 1
        self.full[source] = self.full.get(source, 0) + num_tokens

    def increment_hicache_used_mamba_checkpoints(self, num_checkpoints, source):
        self.calls += 1
        self.mamba[source] = self.mamba.get(source, 0) + num_checkpoints

    def increment_hicache_used_qsa_pages(self, num_pages, source, co_restore):
        self.calls += 1
        key = (source, "true" if co_restore else "false")
        self.qsa[key] = self.qsa.get(key, 0) + num_pages

    def snapshot(self):
        return (
            dict(self.outcomes),
            dict(self.full),
            dict(self.mamba),
            dict(self.qsa),
        )


def _use_req():
    return types.SimpleNamespace(
        cache_use_pending=None,
        cache_use_committed=False,
    )


def test_actual_use_real_file_adoption() -> None:
    print("actual HiCache use: real file adoption and once-only commit:")
    env = make_pipeline()
    write_node(env)
    req, *_rest, planned = stage_fetch(env)
    check("the staged disk plan is built", planned)
    loaded = load_back(env, req)
    check(
        "the real file restore commits the admitted span",
        loaded is not None and len(loaded[0]) == NUM_TOKENS,
        f"loaded={None if loaded is None else len(loaded[0])}",
    )
    check(
        "the adopted request records a storage-only compound restore",
        req.host_hit_is_storage
        and req.storage_hit_length == NUM_TOKENS
        and req.mamba_host_hit_length == 1,
        f"storage={req.storage_hit_length} host={req.host_hit_length} "
        f"mamba={req.mamba_host_hit_length} is_storage={req.host_hit_is_storage}",
    )

    collector = _UseRecorder()
    actual_use.note_admission(
        req,
        device_full_tokens=0,
        host_full_tokens=0,
        storage_full_tokens=req.storage_hit_length,
        mamba_source="disk",
        page_size=PAGE_SIZE,
        qsa_present=True,
    )
    check("admission/staging alone credits nothing", collector.snapshot() == ({}, {}, {}, {}))
    check(
        "no outcome before the prompt forward",
        getattr(req, "cache_use_committed", False) is False,
    )

    actual_use.commit_admitted_use(req, collector)
    check(
        "the first target prompt forward credits exactly one disk outcome",
        collector.outcomes == {"disk": 1},
        repr(collector.outcomes),
    )
    check(
        "FULL is credited in logical tokens from disk",
        collector.full == {"disk": NUM_TOKENS},
        repr(collector.full),
    )
    check(
        "Mamba is credited as one disk checkpoint",
        collector.mamba == {"disk": 1},
        repr(collector.mamba),
    )
    check(
        "QSA is credited in pages and labelled a disk co-restore",
        collector.qsa == {("disk", "true"): NUM_PAGES},
        repr(collector.qsa),
    )
    check(
        "component units stay separate: pages are not counted as tokens",
        NUM_PAGES != NUM_TOKENS and collector.full == {"disk": NUM_TOKENS},
    )

    before = collector.snapshot()
    actual_use.commit_admitted_use(req, collector)
    actual_use.note_admission(
        req,
        device_full_tokens=NUM_TOKENS,
        host_full_tokens=0,
        storage_full_tokens=0,
        mamba_source="gpu",
        page_size=PAGE_SIZE,
        qsa_present=True,
    )
    actual_use.discard_admission(req)
    actual_use.commit_admitted_use(req, collector)
    check(
        "a second forward/re-admission never credits the logical request again",
        collector.snapshot() == before,
    )


def test_actual_use_cancel_before_forward() -> None:
    print("actual HiCache use: cancellation before first prompt work:")
    collector = _UseRecorder()
    req = _use_req()
    actual_use.note_admission(
        req,
        device_full_tokens=0,
        host_full_tokens=0,
        storage_full_tokens=0,
        mamba_source=None,
        page_size=PAGE_SIZE,
        qsa_present=True,
    )
    check("a provisional miss exists before the forward", req.cache_use_pending is not None)
    actual_use.discard_admission(req)
    check(
        "a pre-forward abort drops the provisional attribution",
        req.cache_use_pending is None,
    )
    check(
        "a cancelled request credits nothing",
        actual_use.commit_admitted_use(req, collector) is None
        and collector.snapshot() == ({}, {}, {}, {}),
    )
    untouched = _use_req()
    check(
        "a transfer-only request that never reaches admission credits nothing",
        actual_use.commit_admitted_use(untouched, collector) is None
        and collector.snapshot() == ({}, {}, {}, {}),
    )

    retracted = _use_req()
    actual_use.note_admission(
        retracted,
        device_full_tokens=0,
        host_full_tokens=0,
        storage_full_tokens=0,
        mamba_source=None,
        page_size=PAGE_SIZE,
        qsa_present=True,
    )
    actual_use.discard_admission(retracted)
    actual_use.note_admission(
        retracted,
        device_full_tokens=NUM_TOKENS,
        host_full_tokens=0,
        storage_full_tokens=0,
        mamba_source="gpu",
        page_size=PAGE_SIZE,
        qsa_present=True,
    )
    actual_use.commit_admitted_use(retracted, collector)
    check(
        "a retracted then re-admitted request credits only its surviving forward once",
        collector.outcomes == {"gpu": 1}
        and collector.full == {"gpu": NUM_TOKENS}
        and collector.mamba == {"gpu": 1}
        and collector.qsa == {("gpu", "false"): NUM_PAGES},
        f"{collector.snapshot()}",
    )


def test_actual_use_outcomes_and_mixed_sources() -> None:
    print("actual HiCache use: four exclusive outcomes and mixed components:")

    def drive(collector, **kwargs):
        req = _use_req()
        actual_use.note_admission(
            req, page_size=PAGE_SIZE, qsa_present=True, **kwargs
        )
        return actual_use.commit_admitted_use(req, collector)

    collector = _UseRecorder()
    drive(
        collector,
        device_full_tokens=0,
        host_full_tokens=0,
        storage_full_tokens=0,
        mamba_source=None,
    )
    drive(
        collector,
        device_full_tokens=NUM_TOKENS,
        host_full_tokens=0,
        storage_full_tokens=0,
        mamba_source="gpu",
    )
    drive(
        collector,
        device_full_tokens=0,
        host_full_tokens=NUM_TOKENS,
        storage_full_tokens=0,
        mamba_source="host",
    )
    drive(
        collector,
        device_full_tokens=0,
        host_full_tokens=0,
        storage_full_tokens=NUM_TOKENS,
        mamba_source="disk",
    )
    check(
        "exactly the four outcomes are credited once each",
        collector.outcomes == {"miss": 1, "gpu": 1, "host": 1, "disk": 1},
        repr(collector.outcomes),
    )
    check(
        "the four exclusive outcome deltas sum to the requests reaching prefill",
        sum(collector.outcomes.values()) == 4,
        repr(collector.outcomes),
    )
    check(
        "FULL units carry the real source",
        collector.full == {"gpu": NUM_TOKENS, "host": NUM_TOKENS, "disk": NUM_TOKENS},
        repr(collector.full),
    )
    check(
        "QSA co-restores are explicit and never inflate FULL tokens",
        collector.qsa
        == {
            ("gpu", "false"): NUM_PAGES,
            ("host", "true"): NUM_PAGES,
            ("disk", "true"): NUM_PAGES,
        },
        repr(collector.qsa),
    )

    # Controlled mixed-tier case. The GPU FULL boundary is simulated: this CPU
    # fixture cannot move real device cache. The disk Mamba source is the
    # adoption path exercised by the real-file case above.
    mixed = _UseRecorder()
    drive(
        mixed,
        device_full_tokens=NUM_TOKENS,
        host_full_tokens=0,
        storage_full_tokens=0,
        mamba_source="disk",
    )
    check(
        "GPU FULL + disk Mamba credits exactly one disk request outcome",
        mixed.outcomes == {"disk": 1},
        repr(mixed.outcomes),
    )
    check(
        "the adopted FULL span is credited to GPU",
        mixed.full == {"gpu": NUM_TOKENS},
        repr(mixed.full),
    )
    check(
        "there are zero disk FULL tokens in the mixed case",
        mixed.full.get("disk", 0) == 0,
        repr(mixed.full),
    )
    check(
        "the recurrent state is credited as one disk Mamba checkpoint",
        mixed.mamba == {"disk": 1},
        repr(mixed.mamba),
    )


def test_actual_use_wiring() -> None:
    print("actual HiCache use: candidate admission/forward/export wiring:")
    policy = (ROOT / "srt/managers/schedule_policy.py").read_text()
    account_at = policy.index("def _account_prefill_cache_admission(")
    note_at = policy.index("note_hicache_use_admission(", account_at)
    finish_at = policy.index("finish_storage_prefetch_admission(", account_at)
    check(
        "the provisional attribution is built at the committed admission",
        account_at < note_at < finish_at,
    )
    check(
        "the Mamba source follows the real held slot, not a promised hit",
        "if req.mamba_host_hit_length > 0 and req.kv.holds_mamba:" in policy
        and 'mamba_source = "disk" if req.host_hit_is_storage else "host"' in policy
        and 'elif req.kv.holds_mamba:\n                mamba_source = "gpu"' in policy,
    )
    check(
        "QSA pages are gated on the real indexer sidecar pool",
        'str(getattr(spec, "pool_name", "")) == "indexer"' in policy,
    )

    scheduler = (ROOT / "srt/managers/scheduler.py").read_text()
    commit_def = scheduler.index("def _commit_hicache_use(")
    run_batch_at = scheduler.index("def run_batch(")
    call_at = scheduler.index("self._commit_hicache_use(batch)", commit_def)
    ret_at = scheduler.index("ret = batch_result", call_at)
    check(
        "the commit hook is defined before run_batch and called once inside it",
        commit_def < run_batch_at < call_at < ret_at
        and scheduler.count("self._commit_hicache_use(batch)") == 1,
    )
    check(
        "draft, verify and decode-only forwards never commit",
        "forward_mode.is_extend_without_speculative()" in scheduler
        and "decoding_ids = {id(req) for req in (batch.decoding_reqs or ())}" in scheduler,
    )

    batch = (ROOT / "srt/managers/schedule_batch.py").read_text()
    check(
        "every request starts uncommitted and a pending attribution dies on retract",
        "self.cache_use_pending = None\n        self.cache_use_committed = False" in batch
        and "if not self.cache_use_committed:" in batch,
    )

    collector = (ROOT / "srt/observability/metrics_collector.py").read_text()
    for name in (
        "sglang:hicache_request_outcome_total",
        "sglang:hicache_used_full_tokens_total",
        "sglang:hicache_used_mamba_checkpoints_total",
        "sglang:hicache_used_qsa_pages_total",
    ):
        check(f"{name} is exported", name in collector)
    check(
        "the QSA series carries an explicit co_restore label",
        'labelnames=list(labels.keys()) + ["source", "co_restore"]' in collector,
    )


def main() -> int:
    try:
        test_round_trip()
        test_side_state_hole()
        test_cancel_and_reuse()
        test_load_back_failure_rollback()
        test_redundant_node_copy_ack()
        test_admission_pressure()
        test_fsched_eligibility()
        test_fsched_hicache_guard()
        test_admission_charge()
        test_recurrent_terminal_split()
        test_recurrent_endpoint_depth()
        test_finished_protected_prefix()
        test_actual_use_real_file_adoption()
        test_actual_use_cancel_before_forward()
        test_actual_use_outcomes_and_mixed_sources()
        test_actual_use_wiring()
    finally:
        for directory in _TEMP_DIRS:
            shutil.rmtree(directory, ignore_errors=True)
    print(f"\n{_CHECKS - len(_FAILURES)}/{_CHECKS} checks passed.")
    if _FAILURES:
        print("FAILED:\n  - " + "\n  - ".join(_FAILURES))
        return 1
    print("HiCache disk lifecycle checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
