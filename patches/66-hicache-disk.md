# 66. Buffer-only disk lifecycle for recurrent and side-state pages

Trial profile only (`SGLANG_BACKPORT_PROFILE=hicache-trial` with
`--hicache-host-memory-mode buffer_only` and
`--hicache-storage-backend file`). The production image runs the same
Dockerfile step and changes nothing: [patch_hicache_disk.py](patch_hicache_disk.py)
asserts the production buffer-only fence admits only FULL and FULL+SWA, that
the fsched guard still refuses HiCache, and that no trial exception leaked.

The pin's buffer pipeline already staged SWA windows and sidecars, but four
pieces needed for a Mamba hybrid prefix were missing:

1. **Per-pool write/ack beliefs.** Admission skipped a backup if the KV pages
   were believed present, so a node whose recurrent/PLE/QSA write had been
   dropped stayed a permanent side-state hole behind a KV belief. Every pool
   the node would write is now keyed (`_backup_pool_keys`) and the gate asks
   each pool separately; the storage ack records one belief per pool
   (`keys_by_pool`). Aux staging sizing iterates all non-FULL components
   instead of SWA alone, using each pool's own page size.
2. **Recurrent load-back.** `MambaComponent.prepare_buffer_load_back` validates
   the single staged checkpoint, allocates the request's state slot through
   `_alloc_request_state_slot` (the old `prepare_load_back` body), and returns
   a `BufferLoadBackContext` that queues an H2D into that slot next to
   `cc.load`'s node copy. On failure it frees the request slot; on success it
   zeroes the replay cursor and clears the deferred CoW/clear. The insert
   publishes the node copy as `mamba_value`; a node copy the insert reports as
   redundant is freed at the fill ack. `BufferLoadBackContext` lives on
   `TreeComponent`, so other components (SWA today) keep their no-op default.
3. **Admission charge.** A staged hit now rides `StagedPrefetchPlan.mamba_slots`
   and `req.mamba_host_hit_length`; `init_load_back` asserts all three lengths
   against the plan. `PrefillAdder` reserves `1 + mamba_host_hit_length` slots
   at admission and charges them through `_update_prefill_budget`, which also
   decrements `rem_mamba_slots`. A continuing chunk already owns its slot, so
   its chunk path charges only an unconsumed host hit (normally zero), not the
   slot again.
4. **Narrow fsched eligibility and the HiCache exception.** The guard is
   lifted only for the audited configuration, not merely for the
   `buffer_only` + `file` pair: the tree must be the unified radix cache, the
   loaded target architecture must be `Qwen4ExpForConditionalGeneration`, the
   actual draft runner's architecture must be `Qwen4ExpForCausalLMMTP`, and
   the resolved algorithm must be real EAGLE with steps/top-k/draft-tokens
   3/1/4. This boundary is needed because patch 64 lets fsched serve plain
   decode, so the old pair check would have admitted an unaudited MTP-off
   server into the buffer-only lifecycle. The check reads the loaded
   architectures and the resolved enum, not paths, image tags, served names,
   the raw `nextn` spelling (the pin canonicalizes it to EAGLE) or
   `is_eagle()` (which also matches EAGLE3 and FROZEN_KV_MTP). Even inside the
   audited configuration, the auction sees only requests without pending
   storage I/O whose recurrent reservation fits the schedulable pool. Every
   waiting request is still polled with `check_prefetch_progress` before that
   filter: the admission loop only polls auction winners, so a probe
   belonging to a filtered-out request would never retire and the request
   would never become eligible. Polling finalizes I/O only; it gives no slot
   and moves no prefix estimate. An auction with no eligible candidate does
   not call the planner at all (an empty `Round` has no plan); the tick
   returns without a prefill and retries after the probe or slot frees. A
   deferred candidate inside a non-empty auction is skipped with `continue`
   (not `break`), so temporary I/O or slot pressure never stalls unrelated
   runnable requests. `defer_staged_admission` keeps the staged hold for a
   bounded number of retries, charges nothing while deferred, then drops the
   hold, clears the plan and every charged field, and recomputes from scratch.
5. **Finish keeps the adopted prefix.** The first real write-through run left
   the file store empty. Tracing the scheduler process showed why: chunked
   prefill inserts the span and records it as `req.kv.cache_protected_len`,
   but at finish `MambaComponent.prepare_for_caching_req` returns
   `mamba_last_track_seqlen`, which is `None` for a request that decoded
   without crossing a tracked checkpoint boundary. The component floor then
   shortened the finished insert to **zero**, so `cache_finished_req` never
   re-walked the node the tree already owned: `_inc_hit_count_and_check`
   never ran for it, no `BackupKV` action was emitted, and no intent, D2H,
   storage write or file followed. The clamp
   `_protect_finished_cache_len` now floors the finished insert at
   `req.kv.cache_protected_len` (bounded by the owned span). The finished
   insert walks the cached prefix again and the write-through backup fires;
   the tail free also stops above rows the tree owns instead of releasing
   them.

The CPU gate is one command that replays both profiles:

```sh
TMPDIR=/var/tmp python3 tests/check_patches.py --test-hicache-disk
```

It runs the production replay first (patch 66 asserts the fence and fsched
guard, and that the trial helpers are absent), then the trial replay with the
focused checks. Setting `SGLANG_BACKPORT_PROFILE` explicitly keeps a
single-profile run, e.g.
`SGLANG_BACKPORT_PROFILE=hicache-trial python3 tests/check_patches.py --test-hicache-disk`.

The focused test ([check_hicache_disk.py](../tests/check_hicache_disk.py)) runs
the real `HiCacheFile` backend in a temporary directory and loads the patched
modules by path, so it needs no GPU and no SGLang runtime dependencies. It
covers: a real-file round trip restoring distinct target/draft KV, QSA indexer
pages and the recurrent slot into both the request and the published node;
belief publication only at the storage ack with staging leased until then; a
deleted sidecar shortening the existence query and re-arming the write; a
cancelled hold, and a load failure after the request state slot was prepared,
publishing nothing and safely reusing the drained slots; recurrent pressure
deferring without charge or reservation, bounded fallback, the one-time
request-slot plus node-copy debit on a fresh staged hit, the redundant node
copy freed only at the fill ack, and fsched eligibility/ownership including
probe polling for a deferred candidate, the empty-auction path, and the
continuing-chunk no-double-charge rule; and the finished-insert clamp, which
keeps an adopted prefix over a zero or shorter component floor, leaves an
uncached request alone, and is wired only into `cache_finished_req` with the
surrounding module definitions intact.

Not covered here: GPU numerics of the restored state, and multi-window
streaming. Both stay on the milestone's GPU gate.
