#!/usr/bin/env python3
"""Patch 68: an unfinished Mamba checkpoint insert degrades under slot pressure.

At width 12 with a 32,000-token prompt the pool (60 BF16 Mamba slots) is all
that stands between admission and the per-chunk cache insert.  Each live
request holds its state slot and two ping-pong tracking slots, and every
chunked-prefill insert donates one fresh tracking slot as the node's
checkpoint.  Once admission has consumed the replenishable slots,
``MambaComponent._alloc_mamba_slot`` has nothing left to hand out and the
pin asserts inside the scheduler:

    cache_unfinished_req -> prepare_for_caching_req -> _alloc_mamba_slot
    AssertionError: Can not alloc mamba cache

The chunk insert is optional publication.  The request already owns a usable
tracked checkpoint; skipping the insert costs only the cache span for that
one chunk (the finished insert can still publish the prompt) and keeps every
ownership and exactness invariant: nothing is donated, nothing is freed, and
no node is advertised without its recurrent state.

Upstream's current implementation handles the same branch the same way
(``_try_alloc_mamba_slot`` returning None -> ``return 0``); this backport is
the narrow allocator-failure fallback only, not the larger state-slot lease
redesign.  The writable-checkpoint (int8) pool keeps its own allocator and
assertion: it is not the request pool the witnessed failure exhausted, and
it is not enabled by the audited configuration.

Applies to both build profiles.  The fallback changes nothing unless the
allocator is already exhausted, where the pin aborted the scheduler.
"""
import sys
from pathlib import Path

SRT = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang") / "python/sglang/srt"


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    assert count == 1, f"expected one mamba.py anchor, got {count}: {old[:120]}"
    return source.replace(old, new, 1)


def main() -> None:
    path = SRT / "mem_cache/unified_cache/components/mamba.py"
    source = path.read_text()

    source = replace_once(
        source,
        '''    def _alloc_mamba_slot(self) -> torch.Tensor:
        """Allocate one mamba pool slot, evicting if necessary."""
        slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
        if slot is None:
            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
            slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
            assert slot is not None, "Can not alloc mamba cache"
        return slot''',
        '''    def _try_alloc_mamba_slot(self) -> Optional[torch.Tensor]:
        """Allocate one mamba pool slot, evicting if necessary.

        Returns None when no replacement can be reclaimed.  An unfinished
        request's checkpoint donation is optional: it may fall back instead
        of failing the scheduler once admission holds every eligible slot.
        """
        slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
        if slot is None:
            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
            slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
        return slot

    def _alloc_mamba_slot(self) -> torch.Tensor:
        """Allocate one mamba pool slot, evicting if necessary."""
        slot = self._try_alloc_mamba_slot()
        assert slot is not None, "Can not alloc mamba cache"
        return slot''',
    )

    source = replace_once(
        source,
        '''            elif self.cache.enable_mamba_extra_buffer:
                new_slot = self._alloc_mamba_slot()
                mamba_value_donated = (
                    self.cache.req_to_token_pool.donate_mamba_ping_pong_slot(
                        req, new_slot
                    )
                )''',
        '''            elif self.cache.enable_mamba_extra_buffer:
                new_slot = self._try_alloc_mamba_slot()
                if new_slot is None:
                    # Optional publication under slot pressure: keep the
                    # request's own checkpoint and skip this chunk's insert.
                    # Nothing was donated or freed, and the skipped span is
                    # never advertised without its recurrent state.
                    return 0
                mamba_value_donated = (
                    self.cache.req_to_token_pool.donate_mamba_ping_pong_slot(
                        req, new_slot
                    )
                )''',
    )

    source = replace_once(
        source,
        '''            else:
                mamba_value_donated = self._alloc_mamba_slot()
                # mamba_pool is a pure PHYSICAL store; translate both slot ids''',
        '''            else:
                mamba_value_donated = self._try_alloc_mamba_slot()
                if mamba_value_donated is None:
                    # Same optional-publication fallback as the tracked path.
                    return 0
                # mamba_pool is a pure PHYSICAL store; translate both slot ids''',
    )

    compile(source, str(path), "exec")
    path.write_text(source)
    print("patch 68: unfinished Mamba inserts skip publication when no slot is reclaimable")


if __name__ == "__main__":
    main()
