# 66. Buffer-only disk lifecycle for recurrent and side-state pages

Trial profile only (`SGLANG_BACKPORT_PROFILE=hicache-trial` with
`--hicache-host-memory-mode buffer_only` and
`--hicache-storage-backend file`). The production image runs the same
Dockerfile step and changes nothing: [patch_hicache_disk.py](patch_hicache_disk.py)
asserts the production buffer-only fence admits only FULL and FULL+SWA, that
the fsched guard still refuses HiCache, and that no trial exception leaked.

The pin's buffer pipeline already staged SWA windows and sidecars, but six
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
6. **Terminal split at the restorable page.** A recurrent checkpoint is
   only donated at a prefill extend end, and the pin ends a chunked request's
   extend at `min(chunk budget, remaining)`. A restore can only ask for
   `page_align(len - 1)`, so a terminal extend that crosses that boundary
   captures its state at a deeper position than the insert key names (or,
   for a page-multiple prompt, at the prompt end with the key one page
   shorter): 96,000 → 95,936 was missing, the deepest was 95,232, and
   262,081 → 262,080 was captured one token deep. `PrefillAdder` routes both
   seams through `_recurrent_terminal_split`: a chunk continuation with
   remaining tokens in `add_chunked_req`, and admission of a restored request
   whose batch reaches the prompt end in `_select_prefill_admission`. It caps
   such an extend at `page_align(len - 1)`, leaving the remainder as its own
   suffix chunk (one page at 96,000, one token at 262,081), and reports the
   capped chunk as truncated so it is stashed and continued as usual. Besides
   matching the insertion key, that makes the cold producer's final prefill
   the same shape the restore processes; the mixed-prefix investigation
   showed cold and hit can disagree on token two when only the cold final
   prefill carries the extra positions ([note](../bench/2026-11-28-mixed-prefix-divergence.md)).
   The helper is inert unless the buffer-only fence in
   `unified_radix_cache.py` sets `trial_recurrent_terminal_split` (MAMBA is a
   tree component), so the ordinary path, one-forward prompts, non-terminal
   chunks and an already-at-boundary prefix keep the native chunk; the
   requested prefix, the token grid and the recurrent reservation are
   unchanged (the suffix is charged like any continuation).
7. **A checkpoint publishes only at its capture depth.** The recurrent value
   is a ping-pong slot whose contents are the state after some extend, but
   the insert key is the page-aligned cache length, and the finished path
   raises that key to the adopted prefix (item 5) while the donated state was
   captured at the extend end. `InsertParams` now carries `mamba_seqlen`
   (recorded next to the value in `MambaComponent.prepare_for_caching_req`),
   `TreeComponent.verify_caching_value` is a no-op default, and
   `_verify_recurrent_endpoint` runs at both insert sites after the final key
   is settled (the finished clamp included) and before `insert`. A missing or
   mismatched depth drops the value: an unfinished donation is freed, a
   finished int8 copy is freed, and a finished non-int8 keep-slot index is
   left to `cleanup_after_caching_req`, which now also frees the whole request
   ping-pong buffer when the insert reports `mamba_exist`. The insert still
   walks the key, so an already-owned node keeps its original state and its
   write-through re-touch, and the KV-only leaf is never a complete hit
   because a restore needs the checkpoint too. All pools still share one
   `insert_params.key`, so target/draft KV and the QSA indexer write and ack
   at the same endpoint as the checkpoint they are paired with.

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
continuing-chunk no-double-charge rule; the finished-insert clamp, which
keeps an adopted prefix over a zero or shorter component floor, leaves an
uncached request alone, and is wired only into `cache_finished_req` with the
surrounding module definitions intact; the terminal split helper (inert
without the trial flag; 96,000 → 95,936 and 8,192 → 8,128 with the final
page as its own suffix, 262,081 → 262,080 with a one-token suffix, and a
non-aligned 96,032 last chunk capped at its page floor; while non-terminal,
one-forward and at-boundary requests keep the native chunk) and its two call
sites; and the
endpoint depth rule (matching depth published, deeper or absent depth
rejected with only a donated or int8 copy freed, an existing node's state
left intact, a KV-only commit, a full request-state release at cleanup, and
both insert sites verifying after the key is settled and before the insert).

Not covered here: GPU numerics of the restored state, and multi-window
streaming. Both stay on the milestone's GPU gate.

Live check of both fixes (2026-11-29, private `hicache-trial` container, full
524,288-token pool, `--hicache-size 0 --hicache-ratio 0.003`,
`SGLANG_HICACHE_STAGING_BUDGET_BYTES=536870912`): a bounded 8,192-token cold
producer (an exact page multiple, so the terminal split has real work) stores
128 KV pages, 6 recurrent states and 128 indexer pages (262 files,
469,983,328 B, `backuped_tokens_total 8192`); `/flush_cache` keeps every file
(`files_before == files_after == 262`) and the follow-up request reports
`storage: 8128` with the cold arm's exact 24 IDs and 10 NEXTN verifications.
The device arm reports `device: 8128` with the same IDs. The pinned staging
peak stayed at 81,649,680 B and the read-lease high-water at 64,983,056 B,
both under the cap, with zero refusals and zero leases after the drain.
