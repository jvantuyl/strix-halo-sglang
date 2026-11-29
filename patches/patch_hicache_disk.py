#!/usr/bin/env python3
"""Buffer-only file HiCache: Mamba state and per-pool side-state ownership.

Trial-only (``SGLANG_BACKPORT_PROFILE=hicache-trial``).  Production images
keep the upstream FULL/SWA fence and the native fsched guard; this script
asserts both when the profile is production, so a mis-gated Dockerfile step
fails the build instead of silently changing serving.

At the pin the buffer-mode pipeline already stages/writes a node's KV plus
SWA and KV-derived sidecars.  It is missing the recurrent (Mamba) state
channel and the per-pool existence/belief bookkeeping that makes a KV hit
without its side state invalid.  This patch:

* lifts the buffer-only fence for MAMBA and charges the staged request and
  node-copy slots at admission;
* sizes the Mamba host staging in the oversize/budget gates so a full
  recurrent pool cannot wedge the FIFO head;
* feeds and consults one existence belief per written pool, so a KV belief
  never suppresses a missing PLE/QSA/Mamba write;
* restores Mamba with two copies (node slot + request slot) under the
  upstream ownership/ack ordering, freeing redundant copies only at the H2D
  ack and retaining staged state on a deferred/failed admission;
* narrows fsched eligibility to requests whose storage I/O is complete and
  whose recurrent reservation fits; every waiting request is still polled so
  a deferred probe retires, and no auction runs when none is eligible.  The
  HiCache exception itself is limited to the audited configuration: the
  unified radix tree, the loaded Qwen4ExpForConditionalGeneration target and
  Qwen4ExpForCausalLMMTP draft runner, resolved real EAGLE/NEXTN 3/1/4,
  `buffer_only` and the file backend.  Paths, image tags and served names are
  not identities here, and `is_eagle()` is too broad (it also admits EAGLE3
  and FROZEN_KV_MTP).

Usage: python3 patch_hicache_disk.py [sglang-root]

The pinned tree is at /sgl-workspace/sglang in the image; the default here is
that path.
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
        raise SystemExit(f"insert anchor is not unique in {path}:\n{anchor[:400]}")
    path.write_text(text.replace(anchor, body + anchor, 1))


def patch_production(root: Path) -> None:
    """Assert the production guards are intact; change nothing."""
    src = root / "python/sglang/srt"
    cache = src / "mem_cache/unified_radix_cache.py"
    scheduler = src / "managers/scheduler.py"
    text = cache.read_text()
    expected = "            supported = {ComponentType.FULL, ComponentType.SWA}"
    if expected not in text:
        raise SystemExit(
            "production buffer-only fence changed unexpectedly in " f"{cache}"
        )
    if "ComponentType.MAMBA}" in text:
        raise SystemExit(f"production tree unexpectedly admits Mamba: {cache}")
    for leaked in (
        "trial_recurrent_terminal_split",
        "_verify_recurrent_endpoint",
        "mamba_seqlen",
    ):
        for path in (
            cache,
            src / "mem_cache/base_prefix_cache.py",
            src / "mem_cache/unified_cache/components/base.py",
            src / "mem_cache/unified_cache/components/mamba.py",
            src / "managers/schedule_policy.py",
        ):
            if leaked in path.read_text():
                raise SystemExit(f"trial recurrent ownership leaked: {leaked} in {path}")
    sched = scheduler.read_text()
    if "and not self.enable_hierarchical_cache and not self.enable_hisparse" not in sched:
        raise SystemExit(f"production fsched guard changed unexpectedly: {scheduler}")
    if "_fsched_staged_eligible" in sched or "_fsched_eligible_waiting" in sched:
        raise SystemExit(f"trial fsched exception leaked into production: {scheduler}")
    if "_fsched_hicache_trial_allowed" in sched:
        raise SystemExit(f"trial HiCache guard leaked into production: {scheduler}")
    print("hicache-disk: production profile guards intact; no trial changes applied")


def patch_trial(root: Path) -> None:
    src = root / "python/sglang/srt"

    # ---- components/base.py: a component's part in a buffer load-back ----
    base = src / "mem_cache/unified_cache/components/base.py"
    patch_file(
        base,
        (
            "from sglang.srt.mem_cache.hicache_storage import PoolTransfer, PoolTransferResult",
            "from sglang.srt.mem_cache.hicache_storage import (\n"
            "    PoolName,\n"
            "    PoolTransfer,\n"
            "    PoolTransferResult,\n"
            ")",
        ),
        (
            "@dataclasses.dataclass(frozen=True)\n"
            "class PreparePrefetchResult:\n"
            '    """Outcome of prepare_prefetch; default = the component takes no part."""\n',
            "class BufferLoadBackContext:\n"
            '    """A component\'s part in one buffer-mode load-back; the default has none.\n'
            "\n"
            "    ``load_xfers`` are H2D destinations beyond the staged transfers. After\n"
            "    ``cc.load``, ``finalize_allocation`` commits or rolls back preparation;\n"
            "    on success, ``get_insert_fields()`` supplies the node data for insert.\n"
            "    ``get_redundant_device_slots()`` returns slots to free after the H2D ack.\n"
            '    """\n'
            "\n"
            "    load_xfers: tuple[PoolTransfer, ...] = ()\n"
            "\n"
            "    def finalize_allocation(self, success: bool) -> None:\n"
            '        """Commit or roll back after allocation; H2D may still be pending."""\n'
            "        pass\n"
            "\n"
            "    def get_insert_fields(self) -> dict[str, Any]:\n"
            "        return {}\n"
            "\n"
            "    def get_redundant_device_slots(\n"
            "        self, insert_result: InsertResult\n"
            "    ) -> list[tuple[PoolName, torch.Tensor]]:\n"
            "        return []\n"
            "\n"
            "\n"
            "@dataclasses.dataclass(frozen=True)\n"
            "class PreparePrefetchResult:\n"
            '    """Outcome of prepare_prefetch; default = the component takes no part."""\n',
        ),
        (
            "    def build_hicache_transfers(\n",
            "    def prepare_buffer_load_back(\n"
            "        self, req: Req, staged: list[PoolTransfer]\n"
            "    ) -> Optional[BufferLoadBackContext]:\n"
            '        """Validate staged data and prepare this component\'s load-back context.\n'
            "\n"
            "        Return None on insufficient device capacity. Invalid staged data is\n"
            "        an invariant violation, not a capacity failure.\n"
            '        """\n'
            "        return BufferLoadBackContext()\n"
            "\n"
            "    def build_hicache_transfers(\n",
        ),
    )

    # ---- components/mamba.py: node copy + request copy, layer-gated ----
    mamba = src / "mem_cache/unified_cache/components/mamba.py"
    patch_file(
        mamba,
        (
            "from sglang.srt.mem_cache.unified_cache.components.base import (\n"
            "    CacheTransferPhase,",
            "from sglang.srt.mem_cache.unified_cache.components.base import (\n"
            "    BufferLoadBackContext,\n"
            "    CacheTransferPhase,",
        ),
        (
            "        dst = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
            "        if dst is None:\n"
            "            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))\n"
            "            dst = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
            '            assert dst is not None, "Cannot alloc mamba for load_back"\n'
            "        req.kv.mamba_pool_idx = dst[0]\n"
            "        return PrepareLoadBackResult(allocated_mamba_slot=dst)\n",
            "        dst = self._alloc_request_state_slot(req)\n"
            '        assert dst is not None, "Cannot alloc mamba for load_back"\n'
            "        return PrepareLoadBackResult(allocated_mamba_slot=dst)\n"
            "\n"
            "    def _alloc_request_state_slot(self, req: Req) -> Optional[torch.Tensor]:\n"
            "        dst = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
            "        if dst is None:\n"
            "            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))\n"
            "            dst = self.cache.req_to_token_pool.mamba_allocator.alloc(1)\n"
            "        if dst is not None:\n"
            "            req.kv.mamba_pool_idx = dst[0]\n"
            "        return dst\n",
        ),
        (
            "    def prepare_prefetch(\n",
            "    def prepare_buffer_load_back(\n"
            "        self, req: Req, staged: list[PoolTransfer]\n"
            "    ) -> Optional[BufferLoadBackContext]:\n"
            "        node_copy = next((t for t in staged if t.name == PoolName.MAMBA), None)\n"
            "        if node_copy is None:\n"
            "            # No recurrent checkpoint came with this hit: a KV-only\n"
            "            # prefix cannot be reused as state, so admission falls back.\n"
            "            return None\n"
            "        assert (\n"
            "            node_copy.host_indices is not None\n"
            "            and node_copy.host_indices.numel() == 1\n"
            '        ), "Mamba buffer load-back requires one staged checkpoint"\n'
            "        prep = PrepareLoadBackResult()\n"
            "        if not req.kv.holds_mamba:\n"
            "            dst = self._alloc_request_state_slot(req)\n"
            "            if dst is None:\n"
            "                return None\n"
            "            prep = PrepareLoadBackResult(allocated_mamba_slot=dst)\n"
            "        return _MambaBufferLoadBackContext(self, req, node_copy, prep)\n"
            "\n"
            "    def prepare_prefetch(\n",
        ),
    )
    mamba.write_text(
        mamba.read_text()
        + '''

class _MambaBufferLoadBackContext(BufferLoadBackContext):
    """Loads the staged state into the published node's slot and, layer-gated,
    into the request's own: a device CoW would run before the layer gate."""

    def __init__(
        self,
        component: MambaComponent,
        req: Req,
        node_copy: PoolTransfer,
        prep: PrepareLoadBackResult,
    ):
        self.component = component
        self.req = req
        self.node_copy = node_copy
        self.prep = prep
        self.load_xfers = (
            PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=node_copy.host_indices,
                device_indices=req.kv.mamba_pool_idx.unsqueeze(0),
            ),
        )

    def finalize_allocation(self, success: bool) -> None:
        req = self.req
        if not success:
            self.component.finalize_load_back(req, self.prep, success=False)
            return
        # The H2D supersedes the replay cursor and the deferred CoW/clear.
        req_to_token_pool = self.component.cache.req_to_token_pool
        write_pos = req_to_token_pool.mamba_pool.replayssm_write_pos
        if write_pos is not None:
            slot = req.kv.mamba_pool_idx.unsqueeze(0)
            write_pos[req_to_token_pool.translate_mamba_indices(slot)] = 0
        req.kv.mamba_cow_src_index = None
        req.kv.mamba_needs_clear = False

    def get_insert_fields(self) -> dict[str, torch.Tensor]:
        return {"mamba_value": self.node_copy.device_indices}

    def get_redundant_device_slots(
        self, insert_result: InsertResult
    ) -> list[tuple[PoolName, torch.Tensor]]:
        # A SWA-only repair can keep the tail's existing checkpoint.
        if not insert_result.mamba_exist:
            return []
        return [(PoolName.MAMBA, self.node_copy.device_indices)]
'''
    )

    # ---- recurrent endpoint ownership: publish only at the capture depth ----
    # A recurrent snapshot is only valid at the sequence length whose forward
    # captured it. Two paths can otherwise publish it at another key: the
    # finished-request clamp raises the insert key to an adopted prefix that no
    # forward captured state at, and a component floor can shorten the key
    # below the tracked depth. Neither may relabel the state. Record the
    # captured depth next to the value and reject the value when the final
    # page-aligned insertion key differs; the insert itself still runs, so the
    # write-through hit-check and backup of an already-owned node are kept.
    prefix_cache = src / "mem_cache/base_prefix_cache.py"
    patch_file(
        prefix_cache,
        (
            "    # Mamba specific\n"
            "    mamba_value: Optional[torch.Tensor] = None\n",
            "    # Mamba specific\n"
            "    mamba_value: Optional[torch.Tensor] = None\n"
            "    # Sequence length the recurrent snapshot above was captured at.\n"
            "    # It is publishable only at an insertion key of that depth.\n"
            "    mamba_seqlen: Optional[int] = None\n",
        ),
    )
    patch_file(
        base,
        (
            "    def floor_cache_len(self, cache_len: int) -> int:\n"
            '        """Constrain the combined effective cache length after every\n'
            "        component's `prepare_for_caching_req` truncation has been min'd.\"\"\"\n"
            "        return cache_len\n",
            "    def floor_cache_len(self, cache_len: int) -> int:\n"
            '        """Constrain the combined effective cache length after every\n'
            "        component's `prepare_for_caching_req` truncation has been min'd.\"\"\"\n"
            "        return cache_len\n"
            "\n"
            "    def verify_caching_value(\n"
            "        self, params: InsertParams, key_len: int, *, is_finished: bool\n"
            "    ) -> None:\n"
            '        """Drop a prepared value that was not captured at ``key_len``.\n'
            "\n"
            "        Called after every component floor and the finished-request\n"
            "        clamp have settled the final page-aligned insertion key, and\n"
            "        before the insert. The default component keeps its value.\n"
            '        """\n'
            "        return None\n",
        ),
    )
    patch_file(
        mamba,
        (
            "        if is_finished:\n"
            "            if cache_len is None:\n"
            "                cache_len = 0\n",
            "        # The snapshot is only valid at this depth; the cache compares it\n"
            "        # with the final page-aligned key before the insert.\n"
            "        insert_params.mamba_seqlen = cache_len\n"
            "        if is_finished:\n"
            "            if cache_len is None:\n"
            "                cache_len = 0\n",
        ),
        (
            "    def cleanup_after_caching_req(\n",
            "    def verify_caching_value(\n"
            "        self, params: InsertParams, key_len: int, *, is_finished: bool\n"
            "    ) -> None:\n"
            '        """Publish the recurrent checkpoint only where it was captured.\n'
            "\n"
            "        ``params.mamba_seqlen`` is the tracked depth the snapshot was\n"
            "        taken at (None when no checkpoint was tracked). The finished\n"
            "        insert is clamped to the adopted prefix so its write-through\n"
            "        hit-check can run, but the clamp must not relabel the current\n"
            "        request state at that shorter key. A mismatch drops the value:\n"
            "        the request keeps its own state, the insert publishes KV only,\n"
            "        and a restore still requires a checkpoint at the key.\n"
            '        """\n'
            "        if params.mamba_value is None:\n"
            "            return\n"
            "        if params.mamba_seqlen == key_len:\n"
            "            return\n"
            "        if not is_finished or self.int8_ckpt_pool is not None:\n"
            "            # Unfinished inserts donated a fresh pool slot; the finished\n"
            "            # int8 path committed a copy. The finished non-int8 value is\n"
            "            # the request's own keep-slot index, released by cleanup.\n"
            "            self._free_mamba_value(params.mamba_value)\n"
            "        params.mamba_value = None\n"
            "        params.mamba_seqlen = None\n"
            "\n"
            "    def cleanup_after_caching_req(\n",
        ),
        (
            "        assert params.mamba_value is not None\n"
            "        if is_new_leaf:\n",
            "        if params.mamba_value is None:\n"
            "            # No recurrent checkpoint was captured at this insertion key:\n"
            "            # publish the KV-only leaf. A restore requires the checkpoint\n"
            "            # too, so such a node is never a complete hit. Report the\n"
            "            # value as unused so cleanup releases the request's own\n"
            "            # state instead of keeping a slot the tree never took.\n"
            "            result.mamba_exist = True\n"
            "            return\n"
            "        if is_new_leaf:\n",
        ),
    )

    # ---- storage_prefetch.py: plan carries the staged recurrent slot ----
    plan = src / "mem_cache/storage_prefetch.py"
    patch_file(
        plan,
        (
            "    device_prefix_len: int\n    full_tokens: int\n    swa_tokens: int\n",
            "    device_prefix_len: int\n    full_tokens: int\n    swa_tokens: int\n    mamba_slots: int = 0\n",
        ),
    )

    # ---- pipeline.py ----
    pipeline = src / "mem_cache/buffer_mode/pipeline.py"
    patch_file(
        pipeline,
        (
            "class _UnifiedBufferBackupEntry(msgspec.Struct):\n"
            '    """A buffer-mode backup after its D2H launch: intent + staging slots.\n'
            "\n"
            "    ``host_indices`` are FULL-pool staging slots; ``aux_xfers`` carry the\n"
            "    staged aux-pool slots (e.g. the SWA window). All are freed at the\n"
            "    storage-write ack — host memory is never retained as a cache tier.\n"
            '    """\n'
            "\n"
            "    intent: _UnifiedBackupIntent\n"
            "    host_indices: torch.Tensor\n"
            "    aux_xfers: list[PoolTransfer]\n"
            "    lock_params: DecLockRefParams\n",
            "class _UnifiedBufferBackupEntry(msgspec.Struct):\n"
            '    """A buffer-mode backup after its D2H launch: intent + staging slots.\n'
            "\n"
            "    ``host_indices`` are FULL-pool staging slots; ``aux_xfers`` carry the\n"
            "    staged aux-pool slots (e.g. the SWA window). All are freed at the\n"
            "    storage-write ack — host memory is never retained as a cache tier.\n"
            "    ``keys_by_pool``/``storage_xfers`` are the per-pool storage record:\n"
            "    each written pool gets its own existence belief at the storage ack.\n"
            '    """\n'
            "\n"
            "    intent: _UnifiedBackupIntent\n"
            "    host_indices: torch.Tensor\n"
            "    aux_xfers: list[PoolTransfer]\n"
            "    lock_params: DecLockRefParams\n"
            "    keys_by_pool: Optional[dict[str, list[str]]] = None\n"
            "    storage_xfers: Optional[list[PoolTransfer]] = None\n",
        ),
        (
            "        # Admission cover: beliefs plus content past its D2H launch. The\n"
            "        # launched cover keeps republished content (fill inserts under new\n"
            "        # node ids) from re-writing while the original write drains.\n"
            "        if self._cache.storage_existence_cache.covers_all(\n"
            "            PoolName.KV,\n"
            "            snapshot.hash_values,\n"
            "            extra_cover=self.inflight_backup_hashes,\n"
            "        ):\n"
            "            return\n"
            "        intent_tokens = len(snapshot.hash_values) * self._cache.page_size\n",
            "        # Admission cover is per pool: a KV hit whose recurrent, SWA or\n"
            "        # sidecar state is missing is not a complete backup, and skipping\n"
            "        # it would leave a permanent side-state hole behind a KV belief.\n"
            "        pool_keys = self._backup_pool_keys(snapshot)\n"
            "        covered_pools = {\n"
            "            pool\n"
            "            for pool, keys in pool_keys.items()\n"
            "            if self._backup_pool_covered(pool, keys)\n"
            "        }\n"
            "        if len(covered_pools) == len(pool_keys):\n"
            "            return\n"
            "        # The launch stages the whole KV span plus aux state even when only\n"
            "        # a sidecar belief is missing, so the backlog is the full span.\n"
            "        intent_tokens = len(snapshot.hash_values) * self._cache.page_size\n",
        ),
        (
            "    def _build_aux_staging_transfers(\n",
            "    def _backup_pool_keys(\n"
            "        self, snapshot: BufferBackupSnapshot\n"
            "    ) -> dict[str, list[str]]:\n"
            '        """Every pool this node would write, keyed by its page hashes.\n'
            "\n"
            "        The pin only tracked KV. A node can become KV-covered while its\n"
            "        recurrent/PLE/QSA write was dropped, so the cover gate must ask\n"
            "        each required pool separately.\n"
            '        """\n'
            "        cache = self._cache\n"
            "        pools: dict[str, list[str]] = {\n"
            "            PoolName.KV: list(snapshot.hash_values)\n"
            "        }\n"
            "        for ct in cache.tree_components:\n"
            "            if ct == ComponentType.FULL:\n"
            "                continue\n"
            "            xfers = cache.tree_core.build_hicache_transfers(\n"
            "                ct, snapshot.node_id, CacheTransferPhase.BACKUP_HOST\n"
            "            )\n"
            "            for xfer in xfers or ():\n"
            "                if xfer.name == PoolName.KV or xfer.device_indices is None:\n"
            "                    continue\n"
            "                entry = cache.cache_controller.mem_pool_host.entry_map.get(\n"
            "                    xfer.name\n"
            "                )\n"
            "                page_size = (\n"
            "                    entry.host_pool.page_size if entry is not None else 1\n"
            "                )\n"
            "                num_pages = len(xfer.device_indices) // page_size\n"
            "                if num_pages > 0:\n"
            "                    pools[xfer.name] = list(snapshot.hash_values[-num_pages:])\n"
            "        for spec in cache.sidecar_pool_specs:\n"
            "            source = pools.get(spec.indices_from_pool)\n"
            "            if source:\n"
            "                pools[spec.pool_name] = list(source)\n"
            "        return pools\n"
            "\n"
            "    def _backup_pool_covered(self, pool: str, keys: list[str]) -> bool:\n"
            "        return self._cache.storage_existence_cache.covers_all(\n"
            "            pool, keys, extra_cover=self.inflight_backup_hashes\n"
            "        )\n"
            "\n"
            "    def _build_aux_staging_transfers(\n",
        ),
        (
            "        transfers: list[PoolTransfer] = []\n"
            "        if ComponentType.SWA in self._cache.components:\n"
            "            current = (\n"
            "                comp_xfers.get(ComponentType.SWA)\n"
            "                if comp_xfers is not None\n"
            "                else self._cache.tree_core.build_hicache_transfers(\n"
            "                    ComponentType.SWA,\n"
            "                    node_id,\n"
            "                    CacheTransferPhase.BACKUP_HOST,\n"
            "                )\n"
            "            )\n"
            "            for transfer in current or ():\n"
            "                if transfer.device_indices is None:\n"
            "                    continue\n"
            "                num_pages = len(transfer.device_indices) // self._cache.page_size\n"
            "                if num_pages > 0:\n"
            "                    transfers.append(\n"
            "                        PoolTransfer(\n"
            "                            name=PoolName.SWA,\n"
            "                            keys=hash_values[-num_pages:],\n"
            "                            hit_policy=PoolHitPolicy.TRAILING_PAGES,\n"
            "                        )\n"
            "                    )\n"
            "        return transfers\n",
            "        transfers: list[PoolTransfer] = []\n"
            "        cache = self._cache\n"
            "        for ct in cache.tree_components:\n"
            "            if ct == ComponentType.FULL:\n"
            "                continue\n"
            "            current = (\n"
            "                comp_xfers.get(ct)\n"
            "                if comp_xfers is not None\n"
            "                else cache.tree_core.build_hicache_transfers(\n"
            "                    ct, node_id, CacheTransferPhase.BACKUP_HOST\n"
            "                )\n"
            "            )\n"
            "            for transfer in current or ():\n"
            "                if transfer.device_indices is None:\n"
            "                    continue\n"
            "                entry = cache.cache_controller.mem_pool_host.entry_map.get(\n"
            "                    transfer.name\n"
            "                )\n"
            "                page_size = (\n"
            "                    entry.host_pool.page_size if entry is not None else cache.page_size\n"
            "                )\n"
            "                num_pages = len(transfer.device_indices) // page_size\n"
            "                if num_pages > 0:\n"
            "                    transfers.append(\n"
            "                        PoolTransfer(\n"
            "                            name=transfer.name,\n"
            "                            keys=hash_values[-num_pages:],\n"
            "                            hit_policy=PoolHitPolicy.TRAILING_PAGES,\n"
            "                        )\n"
            "                    )\n"
            "        return transfers\n",
        ),
    )

    # finish_backup_ack: record the per-pool key spans with the entry.
    patch_file(
        pipeline,
        (
            "        storage_xfers: list[PoolTransfer] = []\n"
            "        storage_sources = {\n"
            "            PoolName.KV: PoolTransfer(\n"
            "                name=PoolName.KV,\n"
            "                host_indices=entry.host_indices,\n"
            "                keys=snapshot.hash_values,\n"
            "            )\n"
            "        }\n",
            "        storage_xfers: list[PoolTransfer] = []\n"
            "        keys_by_pool: dict[str, list[str]] = {\n"
            "            PoolName.KV: list(snapshot.hash_values)\n"
            "        }\n"
            "        storage_sources = {\n"
            "            PoolName.KV: PoolTransfer(\n"
            "                name=PoolName.KV,\n"
            "                host_indices=entry.host_indices,\n"
            "                keys=snapshot.hash_values,\n"
            "            )\n"
            "        }\n",
        ),
        (
            "            storage_xfers.append(transfer)\n"
            "            storage_sources.setdefault(staged.name, transfer)\n",
            "            storage_xfers.append(transfer)\n"
            "            keys_by_pool[transfer.name] = list(keys)\n"
            "            storage_sources.setdefault(staged.name, transfer)\n",
        ),
        (
            "            storage_xfers.append(\n"
            "                PoolTransfer(\n"
            "                    name=staged.name,\n"
            "                    keys=source.keys,\n"
            "                    hit_policy=staged.hit_policy,\n"
            "                    indices_from_pool=staged.indices_from_pool,\n"
            "                )\n"
            "            )\n"
            "        operation_id = self._cache.cache_controller.write_storage(\n",
            "            storage_xfers.append(\n"
            "                PoolTransfer(\n"
            "                    name=staged.name,\n"
            "                    keys=source.keys,\n"
            "                    hit_policy=staged.hit_policy,\n"
            "                    indices_from_pool=staged.indices_from_pool,\n"
            "                )\n"
            "            )\n"
            "            keys_by_pool[staged.name] = list(source.keys)\n"
            "        entry.keys_by_pool = keys_by_pool\n"
            "        entry.storage_xfers = storage_xfers\n"
            "        operation_id = self._cache.cache_controller.write_storage(\n",
        ),
        (
            "        intent = entry.intent\n"
            "        snapshot = intent.snapshot\n"
            "        self._cache.storage_existence_cache.add(PoolName.KV, snapshot.hash_values)\n",
            "        intent = entry.intent\n"
            "        snapshot = intent.snapshot\n"
            "        beliefs = self._cache.storage_existence_cache\n"
            "        if entry.keys_by_pool:\n"
            "            for pool, keys in entry.keys_by_pool.items():\n"
            "                beliefs.add(pool, keys)\n"
            "        else:\n"
            "            beliefs.add(PoolName.KV, snapshot.hash_values)\n",
        ),
    )

    # stage_completed_prefetch: the fetch is evidence for every pool it
    # delivered, not only KV.
    patch_file(
        pipeline,
        (
            "        cache.storage_existence_cache.add(PoolName.KV, list(staged_hashes))\n"
            "        occupied_tokens = self._occupied_span(host_indices)\n",
            "        beliefs = cache.storage_existence_cache\n"
            "        beliefs.add(PoolName.KV, list(staged_hashes))\n"
            "        for transfer in aux_xfers:\n"
            "            if transfer.indices_from_pool == PoolName.KV:\n"
            "                beliefs.add(transfer.name, list(staged_hashes))\n"
            "            elif transfer.keys:\n"
            "                beliefs.add(transfer.name, list(transfer.keys))\n"
            "        occupied_tokens = self._occupied_span(host_indices)\n",
        ),
    )

    # prepare_staged_prefetch: surface the staged recurrent slot.
    patch_file(
        pipeline,
        (
            "        if full_tokens == 0 and swa_tokens == 0:\n"
            "            self._resolve_device_covered(req, f)\n"
            "            return True\n"
            "        req.host_hit_length = full_tokens\n"
            "        req.swa_host_hit_length = swa_tokens\n",
            "        mamba_slots = sum(\n"
            "            len(t.host_indices)\n"
            "            for t in f.aux_xfers\n"
            "            if t.name == PoolName.MAMBA and t.host_indices is not None\n"
            "        )\n"
            "        if full_tokens == 0 and swa_tokens == 0 and mamba_slots == 0:\n"
            "            self._resolve_device_covered(req, f)\n"
            "            return True\n"
            "        req.host_hit_length = full_tokens\n"
            "        req.swa_host_hit_length = swa_tokens\n"
            "        req.mamba_host_hit_length = mamba_slots\n",
        ),
        (
            "        req.staged_prefetch_plan = StagedPrefetchPlan(\n"
            "            f.operation_id, key, matched_len, full_tokens, swa_tokens\n"
            "        )\n",
            "        req.staged_prefetch_plan = StagedPrefetchPlan(\n"
            "            f.operation_id, key, matched_len, full_tokens, swa_tokens, mamba_slots\n"
            "        )\n",
        ),
        (
            "        req.host_hit_length = 0\n"
            "        req.swa_host_hit_length = 0\n"
            "        self._clear_storage_hit(req)\n",
            "        req.host_hit_length = 0\n"
            "        req.swa_host_hit_length = 0\n"
            "        req.mamba_host_hit_length = 0\n"
            "        self._clear_storage_hit(req)\n",
        ),
        (
            "        req.storage_hit_length = 0\n"
            "        req.storage_hit_start = None\n"
            "        req.host_hit_is_storage = False\n",
            "        req.storage_hit_length = 0\n"
            "        req.storage_hit_start = None\n"
            "        req.host_hit_is_storage = False\n"
            "        req.mamba_host_hit_length = 0\n",
        ),
    )

    # defer_staged_admission + component contexts in init_load_back.
    insert_before(
        pipeline,
        "    def init_load_back(\n",
        '''    def defer_staged_admission(self, req: Req, pool: str) -> None:
        """Retain staging for a bounded number of capacity retries.

        The scheduler marks this request as deferred for the current pass so
        unrelated candidates can still be considered; no budget is charged
        and the cache estimate is left untouched.
        """
        request = req.cache_request_handle
        f = self.staged_prefetches.get(request)
        if f is None:
            return
        req._staged_admission_deferred = True
        cache = self._cache
        defers = self._staged_admission_defers.get(request, 0) + 1
        self._staged_admission_defers[request] = defers
        cache._log_storage_prefetch_deferred(f.num_tokens, "device_capacity")
        if defers < self.max_staged_admission_defers:
            logger.warning(
                "HiCache staged prefetch deferred at admission req=%s "
                "reason=device_capacity pool=%s tokens=%d defers=%d",
                req.rid,
                pool,
                f.num_tokens,
                defers,
            )
            return
        # Still unmaterializable: drop the hold so the admission loop stops
        # breaking on this request, which recomputes on its next pass.
        logger.warning(
            "HiCache staged prefetch dropped after %d device_capacity "
            "deferrals req=%s pool=%s tokens=%d",
            defers,
            req.rid,
            pool,
            f.num_tokens,
        )
        self.release_staged_hold(request, reason="device_capacity")
        req.staged_prefetch_plan = None
        req.host_hit_length = 0
        req.swa_host_hit_length = 0
        req.mamba_host_hit_length = 0
        self._clear_storage_hit(req)

''',
    )

    patch_file(
        pipeline,
        (
            "        assert (req.host_hit_length, req.swa_host_hit_length) == (\n"
            "            plan.full_tokens,\n"
            "            plan.swa_tokens,\n"
            "        ), f\"staged load-back budget changed for {req.rid}\"\n"
            "\n"
            "        def _defer_for_capacity(pool: str) -> None:\n"
            "            defers = self._staged_admission_defers.get(request, 0) + 1\n"
            "            self._staged_admission_defers[request] = defers\n"
            "            cache._log_storage_prefetch_deferred(f.num_tokens, \"device_capacity\")\n"
            "            if defers < self.max_staged_admission_defers:\n"
            "                logger.warning(\n"
            "                    \"HiCache staged prefetch deferred at admission req=%s \"\n"
            "                    \"reason=device_capacity pool=%s tokens=%d defers=%d\",\n"
            "                    req.rid,\n"
            "                    pool,\n"
            "                    f.num_tokens,\n"
            "                    defers,\n"
            "                )\n"
            "                return\n"
            "            # Still unmaterializable: drop the hold so the admission loop stops\n"
            "            # breaking on this request, which recomputes on its next pass.\n"
            "            logger.warning(\n"
            "                \"HiCache staged prefetch dropped after %d device_capacity \"\n"
            "                \"deferrals req=%s pool=%s tokens=%d\",\n"
            "                defers,\n"
            "                req.rid,\n"
            "                pool,\n"
            "                f.num_tokens,\n"
            "            )\n"
            "            self.release_staged_hold(request, reason=\"device_capacity\")\n"
            "            req.staged_prefetch_plan = None\n",
            "        assert (\n"
            "            req.host_hit_length,\n"
            "            req.swa_host_hit_length,\n"
            "            req.mamba_host_hit_length,\n"
            "        ) == (\n"
            "            plan.full_tokens,\n"
            "            plan.swa_tokens,\n"
            "            plan.mamba_slots,\n"
            "        ), f\"staged load-back budget changed for {req.rid}\"\n",
        ),
        (
            "            if avail < load_tokens:\n"
            "                return _defer_for_capacity(\"full\")\n",
            "            if avail < load_tokens:\n"
            "                return self.defer_staged_admission(req, \"full\")\n",
        ),
    )

    patch_file(
        pipeline,
        (
            "        device_indices = cc.load(\n"
            "            host_indices=f.host_indices[trim_tokens:],\n"
            "            node_id=load_back_id,\n"
            "            extra_pools=load_xfers or None,\n"
            "        )\n"
            "        if device_indices is None:\n"
            "            # load() allocates all pools atomically before queueing H2D, so the\n"
            "            # staged host buffers remain reusable after either pool is short.\n"
            "            return _defer_for_capacity(\"full_or_aux\")\n",
            "        component_load_contexts = []\n"
            "        for component in cache.components.values():\n"
            "            load_context = component.prepare_buffer_load_back(req, f.aux_xfers)\n"
            "            if load_context is None:\n"
            "                for previous in component_load_contexts:\n"
            "                    previous.finalize_allocation(success=False)\n"
            "                return self.defer_staged_admission(\n"
            "                    req, component.component_type.name.lower()\n"
            "                )\n"
            "            component_load_contexts.append(load_context)\n"
            "            # Not staging, so these stay out of the aux_xfers the ack frees.\n"
            "            load_xfers.extend(load_context.load_xfers)\n"
            "        device_indices = cc.load(\n"
            "            host_indices=f.host_indices[trim_tokens:],\n"
            "            node_id=load_back_id,\n"
            "            extra_pools=load_xfers or None,\n"
            "        )\n"
            "        for load_context in component_load_contexts:\n"
            "            load_context.finalize_allocation(success=device_indices is not None)\n"
            "        if device_indices is None:\n"
            "            # load() allocates all pools atomically before queueing H2D, so the\n"
            "            # staged host buffers remain reusable after either pool is short.\n"
            "            return self.defer_staged_admission(req, \"full_or_aux\")\n",
        ),
        (
            "        insert_result = cache.insert(\n"
            "            InsertParams(\n"
            "                key=key,\n"
            "                value=torch.cat([req.prefix_indices, device_indices]),\n"
            "                prev_prefix_len=splice_base,\n"
            "                swa_evicted_seqlen=(span_end - staged_swa) if staged_swa else 0,\n"
            "            )\n"
            "        )\n",
            "        insert_fields = {}\n"
            "        for load_context in component_load_contexts:\n"
            "            insert_fields.update(load_context.get_insert_fields())\n"
            "        insert_result = cache.insert(\n"
            "            InsertParams(\n"
            "                key=key,\n"
            "                value=torch.cat([req.prefix_indices, device_indices]),\n"
            "                prev_prefix_len=splice_base,\n"
            "                swa_evicted_seqlen=(span_end - staged_swa) if staged_swa else 0,\n"
            "                **insert_fields,\n"
            "            )\n"
            "        )\n"
            "        for load_context in component_load_contexts:\n"
            "            aux_device_releases.extend(\n"
            "                load_context.get_redundant_device_slots(insert_result)\n"
            "            )\n",
        ),
    )

    # ---- unified_radix_cache.py: lift the trial fence ----
    cache = src / "mem_cache/unified_radix_cache.py"
    patch_file(
        cache,
        (
            "        if self.host_memory_mode == \"buffer_only\":\n"
            "            # TODO(Jialin): Extend buffer-only state handoff to Mamba in a\n"
            "            # follow-up to #34798 and #35769.\n"
            "            # FULL and FULL+SWA only: Mamba has no state-handoff channel on\n"
            "            # the admission-time load-back read path and is not layer-gated.\n"
            "            # Lifting the fence also needs the admission charge: a staged\n"
            "            # state slot is request-pinned at consumption and must ride\n"
            "            # req.mamba_host_hit_length the way the SWA window does.\n"
            "            supported = {ComponentType.FULL, ComponentType.SWA}\n",
            "        if self.host_memory_mode == \"buffer_only\":\n"
            "            # Trial profile only (the Dockerfile step is gated): the buffer\n"
            "            # load-back carries the recurrent checkpoint through a\n"
            "            # component context, and admission charges the request and\n"
            "            # node-copy slots via req.mamba_host_hit_length.\n"
            "            supported = {ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA}\n"
            "            # Trial recurrent endpoints: a terminal prefill chunk is capped\n"
            "            # at the last strictly interior tree page, so the checkpoint it\n"
            "            # donates and the radix key a restore can match are the same\n"
            "            # depth. Only the audited buffer-only recurrent stack has a\n"
            "            # Mamba checkpoint channel to align.\n"
            "            self.trial_recurrent_terminal_split = (\n"
            "                ComponentType.MAMBA in self.tree_components\n"
            "            )\n",
        ),
    )
    patch_file(
        cache,
        (
            '        self.host_memory_mode = "cache"\n',
            '        self.host_memory_mode = "cache"\n'
            "        # Set by the trial buffer-only fence below; the ordinary path and\n"
            "        # every non-recurrent stack keep the pin's prefill geometry.\n"
            "        self.trial_recurrent_terminal_split = False\n",
        ),
    )

    # ---- unified_radix_cache.py: keep the adopted prefix on finish ----
    # A chunked-prefill insert adopts its span and records it as
    # req.kv.cache_protected_len. At finish a component floor (a Mamba
    # checkpoint that did not advance during decode) can shorten the finished
    # span below that prefix -- to zero on the real short fixture. That skipped
    # the write-through hit-check for the already-cached node (no storage
    # backup ever ran) and moved the tail free below rows the tree owns.
    patch_file(
        cache,
        (
            "class _OngoingWriteThrough(NamedTuple):\n",
            "def _protect_finished_cache_len(\n"
            "    effective_cache_len: int, protected_len: int, total_len: int\n"
            ") -> int:\n"
            '    """Never shorten a finished insert below the already-cached prefix.\n'
            "\n"
            "    A chunked-prefill insert adopts its span into the tree and records\n"
            "    that length as ``cache_protected_len``. At finish a component floor\n"
            "    (for example a Mamba checkpoint that did not advance during decode)\n"
            "    may report a shorter boundary, or zero. Truncating below the\n"
            "    adopted prefix would skip the write-through hit-check for the node\n"
            "    that is already cached and let the tail free release KV rows the\n"
            "    tree owns. Clamp to the protected prefix so the finished insert\n"
            "    re-walks the cached span and its ownership stays intact.\n"
            '    """\n'
            "    total_len = max(0, total_len)\n"
            "    protected_len = min(max(0, protected_len), total_len)\n"
            "    return max(min(effective_cache_len, total_len), protected_len)\n"
            "\n"
            "\n"
            "class _OngoingWriteThrough(NamedTuple):\n",
        ),
    )
    patch_file(
        cache,
        (
            "            # Truncate if needed; the tail free is deferred and batched with\n",
            "            # The finished insert must re-walk the prefix chunked prefill\n"
            "            # already adopted, or a shorter component floor skips the\n"
            "            # write-through hit-check for the cached node and frees its rows.\n"
            "            effective_cache_len = _protect_finished_cache_len(\n"
            "                effective_cache_len,\n"
            "                req.kv.cache_protected_len,\n"
            "                len(token_ids),\n"
            "            )\n"
            "\n"
            "            # Truncate if needed; the tail free is deferred and batched with\n",
        ),
    )

    # ---- unified_radix_cache.py: verify the recurrent value's key depth ----
    # Both insert paths settle the final page-aligned key after the component
    # floors (and, on finish, after the adopted-prefix clamp). A recurrent
    # value captured at another depth must not be published at that key.
    patch_file(
        cache,
        (
            "class _OngoingWriteThrough(NamedTuple):\n",
            "def _verify_recurrent_endpoint(\n"
            "    components, insert_params: InsertParams, key_len: int, *, is_finished: bool\n"
            ") -> None:\n"
            '    """Drop component values captured away from the final insertion key.\n'
            "\n"
            "    The recurrent checkpoint in ``insert_params`` was captured by a\n"
            "    forward at one sequence length. The finished-request clamp can raise\n"
            "    the insertion key to an adopted prefix that no forward captured\n"
            "    state at, and a component floor can shorten it below the tracked\n"
            "    depth. Publishing either at the other key restores a state from the\n"
            "    wrong position, so each component drops its own value. The insert\n"
            "    still runs: the write-through hit-check and the backup of an\n"
            "    already-owned node are unchanged, and a KV-only node is never a\n"
            "    complete hit because a restore requires the checkpoint too.\n"
            '    """\n'
            "    for comp in components:\n"
            "        comp.verify_caching_value(\n"
            "            insert_params, key_len, is_finished=is_finished\n"
            "        )\n"
            "\n"
            "\n"
            "class _OngoingWriteThrough(NamedTuple):\n",
        ),
        (
            "            values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)\n"
            "\n"
            "            insert_params.key = radix_key\n",
            "            values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)\n"
            "            _verify_recurrent_endpoint(\n"
            "                self._components_tuple,\n"
            "                insert_params,\n"
            "                page_aligned_len,\n"
            "                is_finished=True,\n"
            "            )\n"
            "\n"
            "            insert_params.key = radix_key\n",
        ),
        (
            "        values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)\n"
            "\n"
            "        insert_params.key = radix_key\n",
            "        values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)\n"
            "        _verify_recurrent_endpoint(\n"
            "            self._components_tuple,\n"
            "            insert_params,\n"
            "            page_aligned_len,\n"
            "            is_finished=False,\n"
            "        )\n"
            "\n"
            "        insert_params.key = radix_key\n",
        ),
    )

    # ---- schedule_policy.py: charge the staged recurrent slot ----
    policy = src / "managers/schedule_policy.py"
    patch_file(
        policy,
        (
            "    def _mamba_gap_budget_for_req(self, req: Req) -> int:\n"
            '        """Shared-gap reservation (full-token-equivalents) for a request\'s new\n'
            "        mamba state. Charged only on the SHARED Mamba pool (`_mamba_slot_cost > 0`)\n"
            "        and only when the req has no state yet (`mamba_pool_idx is None`, mirroring\n"
            "        `HybridReqToTokenPool.alloc`); 0 keeps baseline / SWA / non-Mamba unchanged.\n"
            "\n"
            "        Conservative by design (`_mamba_slot_cost` rounds UP). Does NOT reserve\n"
            "        radix COW headroom or locked-but-evictable bytes — that residual is\n"
            "        backstopped by the fail-loud RuntimeError in `alloc_req_slots`. FIXME: if\n"
            "        over-admission crashes under pressure, make this more conservative (e.g.\n"
            "        multiply by `MAMBA_STATE_PER_REQ_PREFIX_CACHE`).\"\"\"\n"
            "        if self._mamba_slot_cost and not req.kv.holds_mamba:\n"
            "            return self._mamba_slot_cost\n"
            "        return 0\n",
            "    def _mamba_gap_budget_for_req(\n"
            "        self, req: Req, *, include_host_hit: bool = False\n"
            "    ) -> int:\n"
            '        """Reserve full-token equivalents for shared-pool Mamba state slots.\n'
            "\n"
            "        Admission includes the host checkpoint before load-back binds the\n"
            "        request slot. Continuing chunks only need the request-state budget;\n"
            "        their host-hit metadata may still describe an already consumed hit.\n"
            "        Tracking buffers and radix CoW headroom are not included here.\n"
            '        """\n'
            "        if not self._mamba_slot_cost:\n"
            "            return 0\n"
            "        slots = int(not req.kv.holds_mamba)\n"
            "        if include_host_hit:\n"
            "            slots += int(getattr(req, \"mamba_host_hit_length\", 0))\n"
            "        return slots * self._mamba_slot_cost\n",
        ),
        (
            "        # The new mamba slot also consumes one mamba-recoverable slot (gated\n"
            "        # separately so full_evictable can't cover it — see __init__).\n"
            "        if mamba_gap_reserve and self.rem_mamba_slots is not None:\n"
            "            self.rem_mamba_slots -= 1\n",
            "        # Debit every reserved state slot, including the load-back checkpoint.\n"
            "        if mamba_gap_reserve and self.rem_mamba_slots is not None:\n"
            "            self.rem_mamba_slots -= mamba_gap_reserve // self._mamba_slot_cost\n",
        ),
        (
            "        # Shared Mamba pool: fold the new mamba state's shared-gap cost into\n"
            "        # `total_tokens` so both `rem_total_tokens` gates reflect the joint budget.\n"
            "        # Read before `init_load_back` binds `req.mamba_pool_idx` — after that\n"
            "        # this returns 0, so the debit sites below reuse the value.\n"
            "        mamba_gap_reserve = self._mamba_gap_budget_for_req(req)\n"
            "        total_tokens += mamba_gap_reserve\n",
            "        # Reserve request and load-back state slots before init_load_back binds\n"
            "        # the request slot. Reuse this reservation when committing admission.\n"
            "        mamba_gap_reserve = self._mamba_gap_budget_for_req(\n"
            "            req, include_host_hit=True\n"
            "        )\n"
            "        total_tokens += mamba_gap_reserve\n"
            "        if self.rem_mamba_slots is not None:\n"
            "            required_mamba_slots = mamba_gap_reserve // self._mamba_slot_cost\n"
            "            if required_mamba_slots > self.rem_mamba_slots:\n"
            "                pipeline = getattr(self.tree_cache, \"buffer_pipeline\", None)\n"
            "                if pipeline is not None:\n"
            "                    pipeline.defer_staged_admission(req, \"mamba\")\n"
            "                return AddReqResult.NO_TOKEN\n",
        ),
    )

    # ---- schedule_policy.py: cap a terminal prefill at the restorable page ----
    # The trial tree's recurrent checkpoint lives at the prefill extend end,
    # while the largest span a restore can match is page_align(len - 1): one
    # page below a page-multiple prompt, and the page floor for any other
    # total. A terminal extend that crosses that boundary would capture its
    # state at a deeper position than the insert key (or, for a page multiple,
    # at the prompt end with the key a page shorter). Cap the already-chunked
    # or restored terminal prefill on the boundary and run the remainder as
    # its own suffix: the donation then lands exactly on the matchable
    # insertion key and the cold producer's last prefill has the same shape
    # the restore processes. The first chunk of a fresh prompt (empty prefix)
    # keeps the native shape, as does a prefix that already reaches the
    # boundary.
    patch_file(
        policy,
        (
            "    def add_chunked_req(self, req: Req):\n",
            "    def _recurrent_terminal_split(\n"
            "        self, req: Req, prefix_len: int, new_len: int\n"
            "    ) -> int:\n"
            '        """Reserve the deepest tree page a restore can ask for.\n'
            "\n"
            "        Only the trial recurrent stack opts in ``trial_recurrent_terminal_\n"
            "        split``. A chunked prompt would otherwise capture its checkpoint\n"
            "        at the extend end while the insert/restore key is\n"
            "        ``page_align(len - 1)``: one page shorter for a page-multiple\n"
            "        prompt, and the unaligned end's page floor for every other\n"
            "        total. End the terminal extend on that boundary so the\n"
            "        checkpoint is captured at the last tracked position and the\n"
            "        remainder runs as its own suffix, matching the shape a restore\n"
            "        processes. A non-terminal chunk and a prefix that already\n"
            "        reaches the boundary are unchanged.\n"
            '        """\n'
            "        cache = self.tree_cache\n"
            "        if not getattr(cache, \"trial_recurrent_terminal_split\", False):\n"
            "            return new_len\n"
            "        if prefix_len <= 0 or new_len <= 0:\n"
            "            return new_len\n"
            "        total = len(req.full_untruncated_fill_ids)\n"
            "        if prefix_len + new_len != total:\n"
            "            return new_len\n"
            "        boundary = ((total - 1) // self.page_size) * self.page_size\n"
            "        interior = boundary - prefix_len\n"
            "        if interior <= 0:\n"
            "            return new_len\n"
            "        return min(new_len, interior)\n"
            "\n"
            "    def add_chunked_req(self, req: Req):\n",
        ),
        (
            "        if _rem_tokens is None:\n"
            "            return req\n"
            "        truncated = cand_extend_input_len > _rem_tokens\n"
            "        new_len = min(cand_extend_input_len, _rem_tokens)\n"
            "        req.set_extend_range(len(req.prefix_indices), len(req.prefix_indices) + new_len)\n",
            "        if _rem_tokens is None:\n"
            "            return req\n"
            "        new_len = min(cand_extend_input_len, _rem_tokens)\n"
            "        new_len = self._recurrent_terminal_split(\n"
            "            req, len(req.prefix_indices), new_len\n"
            "        )\n"
            "        truncated = new_len < cand_extend_input_len\n"
            "        req.set_extend_range(len(req.prefix_indices), len(req.prefix_indices) + new_len)\n",
        ),
        (
            "        if (verdict := self._check_prefill_tile_budget(tile_tokens)) is not None:\n"
            "            return verdict\n"
            "\n"
            "        return _PrefillAdmission(prefix_len, extend_len, max_new_tokens, is_chunked)\n",
            "        if (\n"
            "            not is_chunked\n"
            "            and not has_chunked_req\n"
            "            and self.rem_chunk_tokens is not None\n"
            "        ):\n"
            "            # A restored or continuing prefix can reach a terminal prefill\n"
            "            # in one pass; keep the same interior-page reservation.\n"
            "            split_len = self._recurrent_terminal_split(\n"
            "                req, prefix_len, extend_len\n"
            "            )\n"
            "            if split_len < extend_len:\n"
            "                extend_len = split_len\n"
            "                is_chunked = True\n"
            "                max_new_tokens = 0\n"
            "                tile_tokens = extend_len\n"
            "\n"
            "        if (verdict := self._check_prefill_tile_budget(tile_tokens)) is not None:\n"
            "            return verdict\n"
            "\n"
            "        return _PrefillAdmission(prefix_len, extend_len, max_new_tokens, is_chunked)\n",
        ),
    )

    # ---- scheduler.py: narrow trial fsched exception ----
    # The trial exception is not just "HiCache buffer_only + file": patch 64
    # lets fsched run plain decode, so without a model/speculation boundary an
    # unaudited MTP-off (or other-model, other-eagle, non-unified) server would
    # enter a lifecycle that was only qualified for one configuration.
    scheduler = src / "managers/scheduler.py"
    insert_before(
        scheduler,
        "class Scheduler(\n",
        "def _fsched_hicache_trial_allowed(\n"
        "    spec_algorithm,\n"
        "    target_hf_config,\n"
        "    draft_worker,\n"
        "    tree_cache,\n"
        ") -> bool:\n"
        '    """Whether the audited HiCache trial may run under fsched.\n'
        "\n"
        "    Only the unified radix tree with the exact Qwen3.8 target and its\n"
        "    loaded MTP draft at real EAGLE/NEXTN 3/1/4 is qualified for the\n"
        "    buffer-only file lifecycle. The check reads the loaded target and\n"
        "    draft architectures and the resolved algorithm: paths, image tags,\n"
        "    served names and the raw ``nextn`` spelling are not identities here\n"
        "    (the pin canonicalizes NEXTN to EAGLE), and ``is_eagle()`` also\n"
        "    admits EAGLE3 and FROZEN_KV_MTP, which were never qualified.\n"
        "    The draft architecture is read from the runner the spec worker\n"
        "    actually loaded (``BaseSpecWorker.draft_worker`` -> ``draft_runner``),\n"
        "    not from the target's config or the draft checkout's file.\n"
        '    """\n'
        "\n"
        '    if get_memory().hicache_host_memory_mode != "buffer_only":\n'
        "        return False\n"
        '    if get_memory().hicache_storage_backend != "file":\n'
        "        return False\n"
        "    if spec_algorithm != SpeculativeAlgorithm.EAGLE:\n"
        "        return False\n"
        "    spec = get_spec()\n"
        "    if (\n"
        "        spec.speculative_num_steps != 3\n"
        "        or spec.speculative_eagle_topk != 1\n"
        "        or spec.speculative_num_draft_tokens != 4\n"
        "    ):\n"
        "        return False\n"
        "\n"
        "    def _first_architecture(config):\n"
        '        architectures = getattr(config, "architectures", None) or ()\n'
        "        return architectures[0] if architectures else None\n"
        "\n"
        "    if _first_architecture(target_hf_config) != (\n"
        '        "Qwen4ExpForConditionalGeneration"\n'
        "    ):\n"
        "        return False\n"
        "    draft = getattr(draft_worker, \"draft_worker\", draft_worker)\n"
        "    draft_model_config = getattr(\n"
        "        getattr(draft, \"draft_runner\", None), \"model_config\", None\n"
        "    )\n"
        "    if draft_model_config is None:\n"
        "        return False\n"
        "    if _first_architecture(draft_model_config.hf_config) != (\n"
        '        "Qwen4ExpForCausalLMMTP"\n'
        "    ):\n"
        "        return False\n"
        "    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache\n"
        "\n"
        "    return isinstance(tree_cache, UnifiedRadixCache)\n"
        "\n"
        "\n",
    )
    patch_file(
        scheduler,
        (
            "                and not self.enable_priority_scheduling and not self.enable_lora\n"
            "                and not self.enable_hierarchical_cache and not self.enable_hisparse\n",
            "                and not self.enable_priority_scheduling and not self.enable_lora\n"
            "                and not (\n"
            "                    self.enable_hierarchical_cache\n"
            "                    and not _fsched_hicache_trial_allowed(\n"
            "                        self.spec_algorithm,\n"
            "                        self.model_config.hf_config,\n"
            "                        self.draft_worker,\n"
            "                        self.tree_cache,\n"
            "                    )\n"
            "                )\n"
            "                and not self.enable_hisparse\n",
        ),
        (
            "                fifo = sorted(self.waiting_queue, key=lambda r: r.time_stats.wait_queue_entry_time)\n"
            "                slots = self.get_num_allocatable_reqs(running_bs, running_batch=running_batch)\n"
            "                name, candidate_queue, fsched_chunk_limit = self.fsched.plan(\n"
            "                    fifo, self.chunked_req, running_batch.reqs, slots)\n",
            "                fifo = self._fsched_candidate_waiting()\n"
            "                if not fifo and self.chunked_req is None:\n"
            "                    # Every waiting request is temporarily ineligible (a\n"
            "                    # storage probe or recurrent pressure). There is no\n"
            "                    # auction to run; retry next tick with no slot taken\n"
            "                    # and no prefix estimate advanced.\n"
            "                    return None, running_batch\n"
            "                slots = self.get_num_allocatable_reqs(running_bs, running_batch=running_batch)\n"
            "                name, candidate_queue, fsched_chunk_limit = self.fsched.plan(\n"
            "                    fifo, self.chunked_req, running_batch.reqs, slots)\n",
        ),
        (
            "            if res != AddReqResult.CONTINUE:\n"
            "                if res == AddReqResult.NO_TOKEN:\n",
            "            if res != AddReqResult.CONTINUE:\n"
            "                staged_defer = bool(getattr(req, \"_staged_admission_deferred\", False))\n"
            "                req._staged_admission_deferred = False\n"
            "                if res == AddReqResult.NO_TOKEN and not staged_defer:\n",
        ),
        (
            "                        self.tree_cache.req_to_token_pool.mamba_allocator.free(\n"
            "                            req.kv.mamba_pool_idx.unsqueeze(-1)\n"
            "                        )\n"
            "                        req.kv.mamba_pool_idx = None\n"
            "                break\n",
            "                        self.tree_cache.req_to_token_pool.mamba_allocator.free(\n"
            "                            req.kv.mamba_pool_idx.unsqueeze(-1)\n"
            "                        )\n"
            "                        req.kv.mamba_pool_idx = None\n"
            "                if (\n"
            "                    staged_defer\n"
            "                    and not added\n"
            "                    and buffer_pipeline is not None\n"
            "                    and self.fsched is not None\n"
            "                ):\n"
            "                    # Temporary I/O or recurrent pressure: leave this\n"
            "                    # candidate staging in place and keep scanning.\n"
            "                    continue\n"
            "                break\n",
        ),
        (
            "    def retire_unadmitted_request(self, req: Req) -> None:\n",
            "    def _fsched_candidate_waiting(self):\n"
            '        """Poll storage progress, then return the auction-eligible FIFO.\n'
            "\n"
            "        A request whose L3 probe is still in flight must stay out of the\n"
            "        auction, but it must still be polled: check_prefetch_progress is\n"
            "        what retires the in-flight operation, and the admission loop only\n"
            "        polls auction winners. Polling finalizes I/O only; it gives no\n"
            "        runnable slot, charges no KV, and leaves the prefix estimate as\n"
            "        the request reported it.\n"
            '        """\n'
            "        waiting = sorted(\n"
            "            self.waiting_queue,\n"
            "            key=lambda r: r.time_stats.wait_queue_entry_time,\n"
            "        )\n"
            "        if self.enable_hicache_storage:\n"
            "            for req in waiting:\n"
            "                self.tree_cache.check_prefetch_progress(\n"
            "                    req.cache_request_handle\n"
            "                )\n"
            "        return self._fsched_eligible_waiting(waiting)\n"
            "\n"
            "    def _fsched_staged_eligible(self, req: Req) -> bool:\n"
            '        """Narrow fsched eligibility for the audited buffer-only trial.\n'
            "\n"
            "        Pending storage I/O and a recurrent reservation that does not fit the\n"
            "        pool leave the request out of this auction; it keeps its queue\n"
            "        position and cache estimate and is reconsidered next tick.\n"
            '        """\n'
            "        if self.fsched is None:\n"
            "            return True\n"
            "        if self.enable_hicache_storage:\n"
            "            has_pending = getattr(\n"
            "                self.tree_cache, \"has_ongoing_prefetch\", None\n"
            "            )\n"
            "            if has_pending is not None and has_pending(req.cache_request_handle):\n"
            "                return False\n"
            "        allocator = getattr(self.req_to_token_pool, \"mamba_allocator\", None)\n"
            "        if allocator is None:\n"
            "            return True\n"
            "        available = allocator.schedulable_available_size()\n"
            "        if self.tree_cache.supports_mamba():\n"
            "            available += self.tree_cache.mamba_evictable_size()\n"
            "        if req.kv.holds_mamba:\n"
            "            # A continuing chunk already owns its request slot; its\n"
            "            # host-hit metadata may describe a consumed checkpoint.\n"
            "            return True\n"
            "        needed = 1 + int(getattr(req, \"mamba_host_hit_length\", 0))\n"
            "        return needed <= available\n"
            "\n"
            "    def _fsched_eligible_waiting(self, waiting):\n"
            "        if self.fsched is None:\n"
            "            return waiting\n"
            "        return [req for req in waiting if self._fsched_staged_eligible(req)]\n"
            "\n"
            "    def retire_unadmitted_request(self, req: Req) -> None:\n",
        ),
    )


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
    print("hicache-disk: trial buffer-only Mamba/side-state changes applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
