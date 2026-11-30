#!/usr/bin/env python3
"""Focused CPU checks for patch 68: unfinished Mamba inserts under slot pressure.

Run against a patched SGLang tree without a GPU or the image:

    python3 tests/check_mamba_slot_pressure.py /sgl-workspace/sglang

The fixture reproduces the retry-8 width-12 state: 60 BF16 Mamba slots, all
held once admission consumed the pool (12 live requests x one state slot and
two ping-pong tracking slots, plus the tree's donated checkpoints), and an
eviction pass that cannot reclaim an eligible replacement.  The real
``MambaComponent`` publication methods and the real
``HybridReqToTokenPool`` tracking/donation/release methods are loaded by AST
from the patched tree; only the allocator, request and tree hooks are
fixtures.

Covered here (VAL-MAMBA-101):

  * the held state reaches the unmodified ``_alloc_mamba_slot`` assertion
    (``Can not alloc mamba cache``) -- the retained baseline failure;
  * the unfinished insert skips only its optional publication: it donates
    and frees nothing, keeps the request's own state and tracking slots, and
    reports cache length 0 so no prefix without recurrent state is inserted;
  * cleanup after the skip releases no slot and clears the pending track
    length, so the request keeps tracking and continues;
  * with a replacement available the real donation path hands the previous
    tracked checkpoint to the tree, installs the fresh slot on the request,
    and (trial profile, where patch 66 adds the depth check) a
    rejected-depth checkpoint is freed exactly once instead of published;
  * continuation after a successful donation can skip again without losing
    ownership; the finished insert keeps the current checkpoint for the tree
    and ``free_mamba_cache`` releases the state and spare tracking slot
    exactly once, so every slot has one owner and is safely reusable;
  * the non-tracked (ReplaySSM) unfinished branch uses the same fallback and
    copies nothing when no replacement exists.
"""

from __future__ import annotations

import ast
import dataclasses
import sys
import types
from pathlib import Path
from typing import NamedTuple, Optional

import torch

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
ROOT = SRC / "python" / "sglang"

_FAILURES: list[str] = []
_CHECKS = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global _CHECKS
    _CHECKS += 1
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f" ({detail})" if detail and not ok else ""))
    if not ok:
        _FAILURES.append(label)


def _compile(nodes, path: str) -> types.CodeType:
    future = ast.parse("from __future__ import annotations").body
    module = ast.Module(body=future + nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    return compile(module, path, "exec")


def load_params():
    """Load the real InsertParams / InsertResult / EvictParams dataclasses."""
    path = ROOT / "srt/mem_cache/base_prefix_cache.py"
    tree = ast.parse(path.read_text())
    wanted = {"InsertParams", "InsertResult", "EvictParams"}
    body = [n for n in tree.body if getattr(n, "name", None) in wanted]
    assert {n.name for n in body} == wanted, path
    env = {
        "dataclasses": dataclasses,
        "torch": torch,
        "Optional": Optional,
        "Any": object,
        "NamedTuple": NamedTuple,
        "ComponentType": object,
        "RadixKey": object,
        "CacheAction": object,
        "ComponentAction": object,
    }
    exec(_compile(body, str(path)), env)
    return env


PARAMS = load_params()
InsertParams = PARAMS["InsertParams"]
InsertResult = PARAMS["InsertResult"]
EvictParams = PARAMS["EvictParams"]


def insert_params(seqlen=None):
    """Build InsertParams; the depth marker exists only in the trial tree."""
    params = InsertParams()
    if seqlen is not None:
        params.mamba_seqlen = seqlen
    return params


def load_mamba(methods, optional=()):
    """Load the real MambaComponent methods (and int8 property) by name.

    ``optional`` methods are loaded when the profile has them; patch 66 adds
    ``verify_caching_value`` only to the trial tree.
    """
    path = ROOT / "srt/mem_cache/unified_cache/components/mamba.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if getattr(n, "name", None) == "MambaComponent")
    available = {getattr(n, "name", None) for n in cls.body}
    wanted = set(methods) | (set(optional) & available)
    cls.body = [n for n in cls.body if getattr(n, "name", None) in wanted]
    missing = set(methods) - available
    assert not missing, (path, sorted(missing))
    assert {n.name for n in cls.body} == wanted, (path, wanted)
    cls.bases = []
    cls.decorator_list = []
    env = {
        "torch": torch,
        "Optional": Optional,
        "InsertParams": InsertParams,
        "InsertResult": InsertResult,
        "EvictParams": EvictParams,
    }
    exec(_compile([cls], str(path)), env)
    return env["MambaComponent"]


def load_pool_methods(methods):
    """Load the real HybridReqToTokenPool tracking/donation/release methods."""
    path = ROOT / "srt/mem_cache/memory_pool.py"
    tree = ast.parse(path.read_text())
    cls = next(
        n for n in tree.body if getattr(n, "name", None) == "HybridReqToTokenPool"
    )
    # Methods may be defined directly on the pool or its shared base; the
    # anchor patch targets HybridReqToTokenPool, so require them here.
    bodies = {n.name: n for n in cls.body if getattr(n, "name", None) in methods}
    assert set(bodies) == set(methods), (path, sorted(methods - set(bodies)))
    cls = ast.ClassDef(
        name="RealReqToTokenPool",
        bases=[],
        keywords=[],
        body=[bodies[name] for name in methods],
        decorator_list=[],
    )
    env = {"torch": torch, "Optional": Optional, "Req": object,
           "_MAMBA_DEBUG_ASSERTS": False}
    exec(_compile([cls], str(path)), env)
    return env["RealReqToTokenPool"]


MAMBA_METHODS = (
    "_try_alloc_mamba_slot",
    "_alloc_mamba_slot",
    "int8_ckpt_pool",
    "prepare_for_caching_req",
    "cleanup_after_caching_req",
    "_free_mamba_value",
)
MAMBA_OPTIONAL = ("verify_caching_value",)
POOL_METHODS = (
    "get_mamba_ping_pong_keep_idx",
    "get_mamba_ping_pong_other_idx",
    "set_mamba_ping_pong_slot",
    "donate_mamba_ping_pong_slot",
    "free_mamba_cache",
)

MambaComponent = load_mamba(MAMBA_METHODS, MAMBA_OPTIONAL)
HAS_DEPTH_CHECK = hasattr(MambaComponent, "verify_caching_value")
RealReqToTokenPool = load_pool_methods(POOL_METHODS)

POOL_SIZE = 60
LIVE_REQUESTS = 12
TRACK_DEPTH = 1536


class FakeAllocator:
    """A fixed-size slot allocator that records every take and release."""

    def __init__(self, free_ids):
        self.free_ids = sorted(free_ids)
        self.allocs = 0
        self.frees: list[int] = []

    def alloc(self, n):
        self.allocs += 1
        if n > len(self.free_ids):
            return None
        taken = self.free_ids[:n]
        del self.free_ids[:n]
        return torch.tensor(taken, dtype=torch.int64)

    def free(self, idx):
        values = idx.tolist() if isinstance(idx, torch.Tensor) else [idx]
        values = [int(i) for i in values]
        self.frees.extend(values)
        self.free_ids.extend(values)
        self.free_ids.sort()

    def available_size(self):
        return len(self.free_ids)


class FakeMambaPool:
    """Physical store; only copy_from matters for the non-tracked branch."""

    def __init__(self, rows=64, item_bytes=8):
        self.replayssm_write_pos = None
        self.data = torch.zeros((rows, item_bytes), dtype=torch.int64)
        self.copies: list[tuple[int, int]] = []

    def copy_from(self, src_index, dst_index):
        src = src_index.reshape(-1).tolist()
        dst = dst_index.reshape(-1).tolist()
        for s, d in zip(src, dst):
            self.data[int(d)] = self.data[int(s)]
            self.copies.append((int(s), int(d)))


class FakeReqKV:
    def __init__(self, state_slot, track_slots):
        self.mamba_pool_idx = torch.tensor(state_slot, dtype=torch.int64)
        self.mamba_ping_pong_track_buffer = torch.tensor(
            list(track_slots), dtype=torch.int64
        )
        self.mamba_next_track_idx = 0
        self.mamba_last_track_idx = 1
        self.mamba_last_track_seqlen = TRACK_DEPTH
        self.req_pool_idx = 0


class FakeReq:
    def __init__(self, state_slot, track_slots):
        self.kv = FakeReqKV(state_slot, track_slots)


class FakeReqToTokenPool(RealReqToTokenPool):
    def __init__(self, allocator):
        self.mamba_allocator = allocator
        self.mamba_pool = FakeMambaPool()
        self.mamba_ping_pong_track_buffer_size = 2
        self.enable_mamba_extra_buffer = True
        self.enable_mamba_extra_buffer_lazy = False
        self.req_index_to_mamba_ping_pong_track_buffer_mapping = {}
        self.translate_mamba_indices = lambda idx: idx


class FakeCache:
    def __init__(self, pool, *, extra_buffer=True):
        self.req_to_token_pool = pool
        self.enable_mamba_extra_buffer = extra_buffer
        self.enable_mamba_extra_buffer_lazy = False
        self.evictions = []
        self.replacement = []

    def evict_for_alloc(self, params):
        self.evictions.append(params)
        # A real pass evicts only eligible, unlocked checkpoints. The pressure
        # fixture's pool is held by admission, so it reclaims nothing unless
        # the case explicitly offers one replacement slot.
        for slot in self.replacement:
            if slot not in self.req_to_token_pool.mamba_allocator.free_ids:
                self.req_to_token_pool.mamba_allocator.free(slot)
        self.replacement.clear()
        return None


class FakeTree:
    """Tree-owned checkpoint values; eviction frees one back to the pool."""

    def __init__(self):
        self.values: dict[int, int] = {}

    def own(self, node_id, slot):
        self.values[node_id] = slot

    def evict(self, node_id, component):
        slot = self.values.pop(node_id)
        component._free_mamba_value(torch.tensor([slot], dtype=torch.int64))
        return slot


def new_env(*, extra_buffer=True):
    # All 60 slots are held: 12 requests x (1 state + 2 ping-pong) = 0..35,
    # and the tree's donated checkpoints occupy 36..59. The request under
    # test owns state 0 and tracking slots 12/13; its last tracked index is
    # 1, so `donate` would hand slot 13 to the tree.
    state_slots = list(range(LIVE_REQUESTS))
    track_slots = list(range(12, 12 + 2 * LIVE_REQUESTS))
    tree_slots = list(range(12 + 2 * LIVE_REQUESTS, POOL_SIZE))
    assert len(state_slots) + len(track_slots) + len(tree_slots) == POOL_SIZE, (
        state_slots,
        track_slots,
        tree_slots,
    )
    alloc = FakeAllocator([])
    pool = FakeReqToTokenPool(alloc)
    pool.enable_mamba_extra_buffer = extra_buffer
    cache = FakeCache(pool, extra_buffer=extra_buffer)
    comp = MambaComponent.__new__(MambaComponent)
    comp.cache = cache
    req = FakeReq(0, (12, 13))
    tree = FakeTree()
    return types.SimpleNamespace(
        alloc=alloc, pool=pool, cache=cache, comp=comp, req=req, tree=tree
    )


def snapshot(req):
    return (
        int(req.kv.mamba_pool_idx),
        tuple(int(i) for i in req.kv.mamba_ping_pong_track_buffer.tolist()),
        req.kv.mamba_last_track_idx,
    )


def test_asserting_branch_reached_under_pressure() -> None:
    print("pressure state reaches the unmodified asserting allocator branch:")
    env = new_env()
    check(
        "fixture starts with every slot held",
        env.alloc.free_ids == [] and env.alloc.available_size() == 0,
        f"free={env.alloc.free_ids}",
    )
    raised = None
    try:
        env.comp._alloc_mamba_slot()
    except AssertionError as exc:
        raised = str(exc)
    check(
        "required allocation asserts like the baseline width-12 crash",
        raised == "Can not alloc mamba cache",
        repr(raised),
    )
    check(
        "the assertion left the pool unchanged",
        env.alloc.free_ids == [] and env.alloc.frees == [],
        f"free={env.alloc.free_ids} frees={env.alloc.frees}",
    )


def test_skip_publication_keeps_request_state() -> None:
    print("unfinished insert skips only its optional publication:")
    env = new_env()
    before = snapshot(env.req)
    params = InsertParams()
    result = env.comp.prepare_for_caching_req(
        req=env.req, insert_params=params, token_ids_len=TRACK_DEPTH, is_finished=False
    )
    check("fallback reports cache length 0 so no insert is attempted", result == 0, result)
    check(
        "no checkpoint value is offered to the tree",
        params.mamba_value is None,
        params.mamba_value,
    )
    check(
        "eviction was attempted for exactly one recurrent slot",
        len(env.cache.evictions) == 1
        and env.cache.evictions[0].mamba_num == 1
        and env.cache.evictions[0].num_tokens == 0,
        env.cache.evictions,
    )
    check(
        "request keeps its state slot and both tracking slots",
        snapshot(env.req) == before,
        f"{before} -> {snapshot(env.req)}",
    )
    check(
        "no slot was allocated, donated or freed (only the two failed takes)",
        env.alloc.allocs == 2 and env.alloc.frees == [] and env.alloc.free_ids == [],
        f"allocs={env.alloc.allocs} frees={env.alloc.frees}",
    )

    env.comp.cleanup_after_caching_req(
        env.req, is_finished=False, insert_params=params
    )
    check(
        "cleanup after the skip releases nothing",
        env.alloc.frees == [] and snapshot(env.req)[:2] == before[:2],
        f"frees={env.alloc.frees}",
    )
    check(
        "cleanup clears the pending track depth so tracking continues",
        env.req.kv.mamba_last_track_seqlen is None,
        env.req.kv.mamba_last_track_seqlen,
    )


def test_replacement_publishes_and_releases_exactly_once() -> None:
    print("a reclaimed replacement is donated, then released exactly once:")
    env = new_env()
    tree_node = 900
    env.tree.own(tree_node, 40)  # an existing, unrelated valid checkpoint

    # The insert is retried when the request crosses its next tracking
    # boundary and a completion releases one pool slot.
    env.cache.replacement.append(59)
    env.req.kv.mamba_last_track_seqlen = TRACK_DEPTH
    params = insert_params(TRACK_DEPTH)
    cl = env.comp.prepare_for_caching_req(
        req=env.req, insert_params=params, token_ids_len=TRACK_DEPTH, is_finished=False
    )
    check("replacement path reports the tracked depth", cl == TRACK_DEPTH, cl)
    check(
        "the previous tracked checkpoint is donated, not the live one",
        params.mamba_value is not None
        and int(params.mamba_value[0]) == 13,
        None if params.mamba_value is None else params.mamba_value.tolist(),
    )
    check(
        "the request continues on its fresh tracking slot",
        int(env.req.kv.mamba_ping_pong_track_buffer[1]) == 59
        and int(env.req.kv.mamba_ping_pong_track_buffer[0]) == 12,
        env.req.kv.mamba_ping_pong_track_buffer.tolist(),
    )
    check(
        "the request still owns its state slot",
        int(env.req.kv.mamba_pool_idx) == 0,
        int(env.req.kv.mamba_pool_idx),
    )

    donated_node = 901
    env.tree.own(donated_node, int(params.mamba_value[0]))
    frees_before_cleanup = list(env.alloc.frees)
    env.comp.cleanup_after_caching_req(
        env.req, is_finished=False, insert_result=InsertResult(prefix_len=TRACK_DEPTH, mamba_exist=False),
        insert_params=params,
    )
    check(
        "the adopted checkpoint stays owned by the new node through cleanup",
        env.alloc.frees == frees_before_cleanup
        and env.tree.values[donated_node] == 13,
        f"frees={env.alloc.frees} tree={env.tree.values}",
    )
    check(
        "the existing valid checkpoint is untouched",
        env.tree.values[tree_node] == 40
        and env.tree.values[donated_node] == 13
        and 40 not in env.alloc.free_ids,
        env.tree.values,
    )

    # Continuation: the next tracked chunk again finds no replacement and
    # skips without losing the request's new slot.
    env.req.kv.mamba_last_track_seqlen = TRACK_DEPTH * 2
    params2 = insert_params(TRACK_DEPTH * 2)
    frees_before_skip = len(env.alloc.frees)
    check(
        "a later chunk can skip again",
        env.comp.prepare_for_caching_req(
            req=env.req, insert_params=params2,
            token_ids_len=TRACK_DEPTH * 2, is_finished=False,
        )
        == 0
        and params2.mamba_value is None,
    )
    env.comp.cleanup_after_caching_req(
        env.req, is_finished=False, insert_params=params2
    )
    check(
        "the skipped chunk kept the fresh tracking slot and freed nothing",
        snapshot(env.req)[1] == (12, 59)
        and len(env.alloc.frees) == frees_before_skip,
        snapshot(env.req),
    )

    # Finish: the live tracked slot is published to the tree; the release
    # gives back the request's state slot and its unused tracking slot.
    env.req.kv.mamba_last_track_seqlen = TRACK_DEPTH * 2
    params3 = insert_params(TRACK_DEPTH * 2)
    allocs_before = env.alloc.allocs
    frees_before_finish = len(env.alloc.frees)
    cl3 = env.comp.prepare_for_caching_req(
        req=env.req, insert_params=params3,
        token_ids_len=TRACK_DEPTH * 2, is_finished=True,
    )
    check(
        "finished insert publishes the current tracked slot without allocating",
        cl3 == TRACK_DEPTH * 2
        and int(params3.mamba_value[0]) == 59
        and env.alloc.allocs == allocs_before,
        f"cl={cl3} value={None if params3.mamba_value is None else params3.mamba_value.tolist()} allocs={env.alloc.allocs}",
    )
    env.comp.cleanup_after_caching_req(
        env.req, is_finished=True,
        insert_result=InsertResult(prefix_len=TRACK_DEPTH * 2, mamba_exist=False),
        insert_params=params3,
    )
    released = sorted(env.alloc.frees[frees_before_finish:])
    check(
        "finish releases the state and unused tracking slot exactly once",
        released == [0, 12] and env.alloc.free_ids == [0, 12],
        f"released={released} free={env.alloc.free_ids}",
    )
    check(
        "the tree keeps the published checkpoint",
        params3.mamba_value is not None and 59 not in env.alloc.free_ids,
        env.alloc.free_ids,
    )
    check(
        "the request's tracking fields are cleared",
        env.req.kv.mamba_pool_idx is None
        and env.req.kv.mamba_ping_pong_track_buffer is None
        and env.req.kv.mamba_last_track_seqlen is None,
    )

    # Safe reuse: evicting the new node returns the donated checkpoint exactly
    # once, while the unrelated original node keeps its slot and the finished
    # checkpoint (59) was never double-freed.
    evicted = env.tree.evict(donated_node, env.comp)
    check(
        "tree eviction returns the donated checkpoint exactly once",
        evicted == 13
        and sorted(env.alloc.free_ids) == [0, 12, 13]
        and 59 not in env.alloc.free_ids,
        f"evicted={evicted} free={env.alloc.free_ids}",
    )
    check(
        "the original node still owns its allocated slot",
        env.tree.values == {tree_node: 40} and 40 not in env.alloc.free_ids,
        env.tree.values,
    )
    taken = env.alloc.alloc(3)
    check(
        "all released slots can be reused",
        sorted(taken.tolist()) == [0, 12, 13],
        taken.tolist(),
    )


def test_wrong_depth_checkpoint_is_dropped_and_freed() -> None:
    print("a checkpoint captured away from the insert key is never published:")
    env = new_env()
    env.cache.replacement.append(59)
    params = insert_params(TRACK_DEPTH)
    cl = env.comp.prepare_for_caching_req(
        req=env.req, insert_params=params, token_ids_len=TRACK_DEPTH, is_finished=False
    )
    check("donation happened before the depth check", cl == TRACK_DEPTH and params.mamba_value is not None)
    frees_before = len(env.alloc.frees)
    env.comp.verify_caching_value(params, TRACK_DEPTH - 64, is_finished=False)
    check(
        "mismatched depth drops the value",
        params.mamba_value is None and params.mamba_seqlen is None,
        (params.mamba_value, params.mamba_seqlen),
    )
    check(
        "the dropped donation is freed exactly once",
        env.alloc.frees[frees_before:] == [13] and 13 in env.alloc.free_ids,
        f"released={env.alloc.frees[frees_before:]} free={env.alloc.free_ids}",
    )
    check(
        "the request keeps its fresh tracking slot and state",
        snapshot(env.req)[:2] == (0, (12, 59)),
        snapshot(env.req),
    )


def test_non_tracked_branch_falls_back() -> None:
    print("the non-tracked unfinished branch falls back the same way:")
    env = new_env(extra_buffer=False)
    before = snapshot(env.req)
    params = InsertParams()
    check(
        "no replacement -> no publication and no copy",
        env.comp.prepare_for_caching_req(
            req=env.req, insert_params=params,
            token_ids_len=TRACK_DEPTH, is_finished=False,
        )
        == 0
        and params.mamba_value is None
        and env.pool.mamba_pool.copies == [],
        f"value={None if params.mamba_value is None else params.mamba_value.tolist()} copies={env.pool.mamba_pool.copies}",
    )
    check(
        "nothing was allocated, donated or freed",
        snapshot(env.req) == before and env.alloc.frees == [] and env.alloc.free_ids == [],
    )

    env.cache.replacement.append(59)
    params2 = InsertParams()
    cl = env.comp.prepare_for_caching_req(
        req=env.req, insert_params=params2,
        token_ids_len=TRACK_DEPTH, is_finished=False,
    )
    check(
        "a replacement is copied into a fresh physical slot",
        cl == TRACK_DEPTH
        and params2.mamba_value is not None
        and int(params2.mamba_value[0]) == 59
        and env.pool.mamba_pool.copies == [(0, 59)],
        f"value={params2.mamba_value} copies={env.pool.mamba_pool.copies}",
    )
    check(
        "the request keeps its own state slot on the non-tracked path",
        int(env.req.kv.mamba_pool_idx) == 0,
    )


def main() -> int:
    test_asserting_branch_reached_under_pressure()
    test_skip_publication_keeps_request_state()
    test_replacement_publishes_and_releases_exactly_once()
    if HAS_DEPTH_CHECK:
        test_wrong_depth_checkpoint_is_dropped_and_freed()
    else:
        print("depth check: not in this profile (patch 66 is trial-only)")
    test_non_tracked_branch_falls_back()
    print(f"\n{_CHECKS - len(_FAILURES)}/{_CHECKS} checks passed.")
    if _FAILURES:
        print("FAILED:\n  - " + "\n  - ".join(_FAILURES))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
