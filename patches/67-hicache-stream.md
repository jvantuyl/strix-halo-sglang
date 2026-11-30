# 67. Budgeted page-aligned write and restore windows

Trial profile only (`SGLANG_BACKPORT_PROFILE=hicache-trial` with
`--hicache-host-memory-mode buffer_only` and
`--hicache-storage-backend file`). The production image runs the same
Dockerfile step and changes nothing:
[patch_hicache_stream.py](patch_hicache_stream.py) asserts that the pin's
single-span staging, the `PrefetchOperation` shape, the buffer-only fence and
the fsched guard are unchanged, and that none of this patch's helpers exist.

At the pin the buffer-mode pipeline stages a whole write intent or a whole
storage hit in one host span. A span larger than the transient arena can
therefore never stage: the backup is dropped whole and the restore holds its
entire hit at once, so a real prefix larger than the arena cannot be backed up
or restored even though the file store and the beliefs support it.

This patch keeps the proven single-span path for spans that fit and adds a
windowed path for spans that do not:

1. **One aggregate pinned budget, reserved before the first pin.**
   `BufferBackingPlan` resolves the rounded capacity every pool of the stack
   will pin from the device pools and memory configuration alone:
   `HostKVCache`/`MambaPoolHost` round through `resolve_host_capacity`,
   `MHATokenToKVPoolHost` plans its size per token, and
   `QSAIndexerPoolHost` plans from the anchor page count, so the plan is the
   allocation, including the extra page upstream rounding always adds. `attach_hybrid_pool_to_unified_cache` calls
   `BufferStagingBudget.from_plan` *before* `strategy.build` constructs the
   first host pool, so an over-budget configuration raises with nothing
   pinned. `_build_staging_budget` adopts that reservation, and `register`
   verifies that each real pool pinned exactly the planned bytes (a mismatch
   raises) instead of trusting a post-pin sum. `pinned_allocated_bytes` is
   therefore the actual unique backing of every `entry_map` pool, idle or
   active, KV or recurrent/SWA/indexer/PLE, with `pinned_current` and
   `pinned_peak` tracking it. One bounded *pageable* scratch page per pool
   whose layout has no contiguous page runs is counted separately
   (`scratch_{reserved,live,peak}`), never as pinned backing. Leases are
   taken per window and direction (`lease(nbytes, "write"|"read")`),
   over-budget leases are refused (`BufferStagingBudgetExceeded` for backing,
   a boolean refusal for staging), and `SGLANG_HICACHE_STAGING_BUDGET_BYTES`
   (0 = no cap) caps the total. The readback carries limit, backing, reserved,
   pinned allocated/current/peak, scratch reserved/peak, the staging-lease
   high-water, currently leased, completed write/read window counts and
   refusal count; the trial scheduler stats expose
   `hicache_staging_{limit,backing,pinned_allocated,pinned_current,pinned_peak,scratch_reserved,scratch_peak,high_water,leased}_bytes`,
   `hicache_staging_windows_{write,read}` and `hicache_staging_refusals`, and
   Prometheus publishes the same names as `sglang:hicache_staging_*`.
   `high_water_bytes` is the **lease** high-water (a window reuses registered
   backing); the pinned figure is the separate `pinned_peak_bytes`. The
   backing figure deliberately counts *unique* allocations. M1's measured
   ~59 MB per Mamba slot is not used as a sizing target.
2. **Windowed write.** `enqueue_backup_intent` plans page-aligned batches over
   the intent (auxiliary state only on the final batch) and
   `flush_pending_writes` launches one batch at a time. Each batch takes a
   budget lease, slices its device rows into the arena, issues one D2H and one
   storage write with a synthetic in-process ack id, and builds a
   `BufferBackupSnapshot` carrying only that batch's hashes and the correct
   chained `prefix_keys`/`RadixKey`, so the file format and prefix hashes are
   those of the single-span path. `finish_storage_write_ack` publishes only
   the batch's own per-pool beliefs, frees the staging and lease, and launches
   the next batch. The source rows stay pinned for the whole chain; the
   compound component (recurrent/PLE/QSA) is written with the final batch and
   its belief withheld while that write is incomplete, so the KV belief never
   runs ahead of the state a restore needs.
3. **Windowed restore.** `start_streamed_restore` replaces the single
   `PrefetchOperation` for a hit larger than the read window. Each window is
   one ordinary `PrefetchOperation` (`assume_stored=True`, KV-derived
   sidecars, window hashes, chained prefix keys) fed through the controller's
   own `prefetch_buffer`, so the real IO worker, all-reduce and ack path are
   the pin's. The ack drain flags the window (`note_stream_window_ack`); the
   next progress tick validates completed tokens and per-pool aux hits, loads
   the window with `cc.load`, frees its staging at the fill ack, releases its
   lease and submits the next window. Only after the last window does the
   pipeline park a `_StagedPrefetch` holding the concatenated device windows,
   the recurrent request slot staged by patch 66, and the plan; the insert
   publishes the node once and the credit settles only at the final copy ack.
   Prefix hashes are unchanged and no recurrent endpoint is synthesized.
4. **Drain before reuse.** A missing required component (deleted sidecar
   file), a partial window transfer, a terminated read or an abort through
   `revoke_pending_prefetch`/`release_aborted_request` frees every loaded
   device window, the recurrent slot, host staging, aux staging and leases,
   clears `prefetch_loaded_tokens_by_reqid` for recompute, publishes nothing
   and credits zero. Host ownership across the two release paths is explicit:
   the state machine frees only the fetched prefix of a window, and the ack
   drain's untransferred-tail guard frees the remainder, so a partial window
   drains exactly once. A window whose ack arrives after the state was parked
   or aborted releases its fetched prefix from the drain instead of reaching
   the generic single-span handler. The storage-fetch phase and the H2D phase
   are distinct: an abort while `phase="load"` settles request admission but
   retains the copy-owned host source, accumulated device destinations (plus
   any independently allocated sidecar slots) and staging leases until the
   fill ack (`_stream_load_inflight`). That late ack is cleanup-only: it
   frees each retained allocation exactly once and never launches another
   window, parks a staged full-span hit, publishes or credits the aborted
   restore. A repeated late ack is a no-op.
5. **Ownership boundary unchanged.** The Mamba finish-time floor and the
   trial-only adopted-prefix clamp from patch 66 (`_protect_finished_cache_len`,
   commit `f2556fa`) are untouched: windows change *when* a span is staged,
   not who owns the finished insert or how the compound belief is published.
   The short fix stays as proven; no focused regression asked for a different
   component boundary.
6. **Dummy-free file I/O.** `HostKVCache.page_contiguous_segments(index)`
   exposes one stored page as flat contiguous runs in file byte order: MHA
   emits one run per (k/v, layer) for `page_first_direct`/`layer_first` and
   one per side for `page_first`; Mamba emits its temporal, conv and
   side-state buffers; `DeepSeekV4PagedHostPool` (the QSA indexer) emits its
   page rows.
   `HiCacheFile._read_page`/`_write_page`, the new `batch_get_segments`, and
   `_generic_page_get` then move the page straight into or out of those runs,
   preserving the exact flat page layout (one `.bin` per key, sidecars
   suffixed as before). A layout without contiguous runs uses one bounded
   *pageable* scratch page (`get_pageable_scratch_page`), freed immediately
   and booked only in the scratch counters; the old pinned dummy page remains
   only as the fallback for a host pool without the new hooks. The file size
   is checked before a read touches the pool, so a truncated page fails
   (`False`, no publication) without leaving a half-written staging page.
   `_write_segments` writes every byte of every segment before its rename:
   a short positive `FileIO.write` count is retried with the not-yet-written
   tail (`_write_all_bytes`), and zero progress, an invalid count, an I/O
   error or a final file length other than the page size fails the page
   before `os.replace`/`_evictor.commit`; only the temp file is removed and
   only that page's reservation is aborted. This removes the
   `STORAGE_BATCH_SIZE` pinned dummy batch in `_generic_page_get` and the
   per-page pinned dummy the file backend allocated for target/draft KV, QSA
   and Mamba sidecars outside the ledger.
7. **Corrections the live 96k run forced.** Each one showed up as a real
   failure on the private trial, not as a review note:
   (a) the restore has to build the *hybrid* prefetch operation
   (`type(info.operation)`), not the base `PrefetchOperation`, or the recurrent
   and sidecar fields it is carried with are lost;
   (b) sidecars whose indices come from another pool (`indices_from_pool=KV`,
   i.e. the QSA indexer rows) are *not* device-owned auxiliary slots: only
   transfers with no source pool are recorded in `state.aux_device`, and both
   release helpers free only device-owned indices, skipping a pool without
   `free` with a warning instead of raising (`QSATokenToKVPool` has no `free`,
   which used to abort every streamed restore);
   (c) a window whose D2H cannot start because every staging slot is busy now
   *defers* — it releases its lease but keeps the group, the source pin and the
   pending beliefs — and `flush_pending_writes` retries the head next tick
   instead of finishing the group as a `staging` failure; a second
   `_launch_streamed_backup` for the same request reuses the live group rather
   than creating a duplicate;
   (d) a restore window queues its H2D into the cache controller and then kicks
   it (`ready_to_load_host_cache()`, falling back to `start_loading()`): the
   scheduler only kicks that queue when it forms a batch, and a request waiting
   on its own prefetch never does, so without the kick the restore sat in phase
   `load` until the client's 900 s timeout;
   (e) an aborted stream marks the fetched prefix released, so a late window
   ack releases only the tail instead of freeing the prefix twice;
   (f) a window that cannot take staging *at its predecessor's ack* is
   resumed by `flush_pending_writes`: the ack path used to ignore
   `_launch_stream_batch`'s `False`, which left the group with no batch, no
   lease and no queue head, so its remaining windows never launched. The
   node's span stayed short in the store (a page-aligned 8,192-token node
   stored only 7,616 tokens) and the group's source pin kept `is_idle` false
   forever, which made `/flush_cache` time out. The gate now launches any
   group without a batch before it looks at the write queue;
   (g) one window per group in flight: a second intent queued for a node whose
   chain already runs is dropped at the gate (its own backlog share released;
   the group that charged that node's span keeps its share), and
   `_launch_stream_batch` itself refuses to stage beside an in-flight window.
   Before this the head waited behind the chain's staging (the gate's live
   cap) and then wrote the whole span a second time.
   Diagnostics the trial needed are kept: the restore plan (tokens, pages,
   window, aux pages, matched tokens, query hit), one line per submitted and
   copied window, a throttled deferral count, and a throttled state dump with
   the phase, inflight window, staging occupancy and prefetch-ack depth.
8. **H2D abort ownership (M2 scrutiny).** Aborting a restore while a window's
   H2D was outstanding used to free its host source, device window and lease
   before the copy event, so the buffers could be reused under the copier; the
   late fill ack then treated the failed state as a live window, incremented
   the read-window count and either rebuilt `ongoing_prefetch` from the
   already-popped request (crashing on `None`) or parked a staged full-span
   hit and restored `prefetch_loaded_tokens_by_reqid`. `_fail_streamed_restore`
   now detects the in-flight fill (`_stream_load_inflight`, keyed by the
   retained ack id), settles request admission immediately, and leaves the
   copy-owned allocations to `_try_finish_stream_load`; a failed state there is
   drained exactly once with no progress. The storage-fetch-in-flight abort
   path is unchanged and still releases through its own ack/tail split.

9. **File-LRU eviction telemetry.** The file backend already had all
   reclamation in `LRUFileEvictor`; this patch makes its successful work
   observable without inventing a second accounting path:
   `FileEvictionSnapshot(source, files, logical_bytes)` is one process-wide
   source id plus paired cumulative totals. A victim increments them only in
   `_evict_one_lru_locked` when `os.remove` really succeeded, and only for a
   tracked committed `.bin` page (the index guards uncommitted reservations):
   `files += 1` and `logical_bytes += ` the page's tracked payload size. The
   startup scan/trim of an over-cap store runs through the same helper, so its
   trims are in the first snapshot. A failed unlink (logged, re-pinned),
   a victim that is already missing (`FileNotFoundError`), an explicit
   `clear()` (which wipes files but keeps the cumulative totals), a reservation
   that is aborted, and temporary `.tmp` cleanup on a failed write never
   increment or reset the totals. Increments use a separate short telemetry
   lock; `eviction_snapshot()` takes only that lock, so a metrics poll never
   waits behind the eviction/filesystem `_lock` or its unlink I/O.
   `HiCacheFile.get_stats()` publishes the snapshot as
   `StorageMetrics.file_evictions` (the base class still returns `None`).
   `StorageMetricsCollector` creates
   `sglang:hicache_file_evicted_files_total` and
   `sglang:hicache_file_evicted_bytes_total` with its existing
   `storage_backend`/`tp_rank`/`dp_rank`/`pp_rank`/`pp_size`/`attn_cp_*`
   labels and binds both series at zero, so a clean store's first scrape is
   `(0, 0)` rather than absent. `log_storage_metrics` accumulates each poll
   as a per-source increment: the first poll of a source contributes its whole
   total (startup trim included), repeated polls and scrapes add nothing, and
   a backend replaced in the same process is a new source whose totals add
   onto the existing series instead of resetting or replaying it. A process
   restart starts new counters; there is no persistent state or backfill.
   These are logical payload bytes of managed files, not disk blocks, I/O
   bytes or GPU KV evictions, and one token page is normally one file per
   pool (KV and each sidecar). The production profile asserts every marker of
   this telemetry is absent, so the default build and any non-HiCache runtime
   behavior are unchanged.
   `tests/check_hicache_eviction_metrics.py` (39 checks) drives the real
   capped `HiCacheFile` with real pages: write-triggered eviction (equal and
   unequal sizes), startup trim of an over-cap store, an injected failed
   unlink, an externally deleted victim, `clear()`, aborted reservations and
   failed-write temp cleanup; it holds the eviction `_lock` to prove the
   snapshot does not wait for it; and it exercises the real collector's first
   poll, repeated polls and backend replacement. A child process in
   Prometheus multiprocess mode then drives the same backend/collector through
   the pin's real `add_prometheus_middleware` route with a private registry
   and no listening port, asserting both names, the exact label set, `(0, 0)`
   on a clean store, the first eviction, repeated scrapes and the startup trim
   after replacement.
   `tests/check_hicache_eviction_export.py` is the same real backend +
   collector + `/metrics` route fixture for the staged candidate image (no
   model, GPU or port); it prints the exact samples and a JSON summary, e.g.
   files `0.0 -> 1.0 -> 1.0 -> 4.0` and bytes `0.0 -> 40.0 -> 40.0 -> 100.0`
   for a clean store, one 40-byte eviction, repeated scrapes and a 3-file/60-B
   startup trim after replacement.

The CPU gate is the existing two-profile replay:

```sh
TMPDIR=/var/tmp python3 tests/check_patches.py --test-hicache-disk
```

Its trial replay now runs three focused files, `tests/check_hicache_disk.py`
(155 checks, patch 66), `tests/check_hicache_stream.py` (236 checks, this
patch) and `tests/check_hicache_eviction_metrics.py` (39 checks, this patch). The stream test drives a real `HiCacheFile` store in a temporary
directory and loads the patched modules by path, so it needs no GPU and no
SGLang runtime. It covers: a three-window write (one D2H/storage write/free
per batch, each batch publishing only its own KV page, the recurrent slot
only with the tail, one pin increase/decrease, the same bytes as a
single-window write, staging drained), a three-window restore (one fetch per
window, one load per window plus the aux-only final copy, no publication or
credit before the last copy, plan carrying the full span and the recurrent
slot, per-window KV and indexer bytes, recurrent value, lease peak equal to
one window plus the slot, one cache-controller H2D kick per window while the
request is still queued, everything drained), the budget (pinned backing over
all pools including idle and recurrent, lease high-water, refused over-budget
leases, a backing limit that refuses construction, a full budget that drops
the write), pre-pin accounting (the shared rounded-capacity formula, the exact
per-pool plan for MHA/QSA, an over-budget plan refused with no pool pinned, a
reservation verified on registration and a mismatch refused, post-pin
registration capped, scratch booked and peaked separately from pinned
backing), the page-segment contract (all three MHA layouts, Mamba buffers and
indexer rows reproduce the flat stored page exactly; a missing hook keeps the
fallback), the dummy-free file path (segments read/written in place with no
dummy, exact file bytes, a truncated file failing without touching the pool,
pageable scratch fallback with its peak, generic page get through segments,
through scratch for a legacy backend or a pool without runs, and a missing
page acknowledging zero), segmented page writes (the pre-fix one-call write
reproduced truncating a real file; a capped writer's positive partial counts
complete the page with only the unwritten tail passed each time; zero
progress, an over-count and an I/O error each fail before the rename with no
page/metadata/temp file and only that page's reservation refunded, then
succeed on retry; a short write of a required KV page in the compound tail
window publishes neither that window's KV nor the recurrent belief, leaves
the earlier windows published, counts only completed windows, and a retry
stores the whole span byte-identically to a single-span store), an incomplete
final storage batch (that window's KV
belief withheld, the recurrent state never published alone, earlier windows
still published, staging/pin/lease freed, only completed windows counted), a
deleted required sidecar (no hold, publication or credit, drained, device
windows freed, retry restores and credits), a deleted recurrent file (the
compound restore fails `aux_missing` with no KV-only false hit, everything
drains, the retry restores KV and the recurrent slot together), a partial KV
window (nothing published, zero credit, drained, retry restores, only
completed windows counted), a write window that cannot allocate a staging
slot (the group, queue head, source pin and pending beliefs stay put and every
window is stored once the arena frees), a short arena between windows (the next
window defers without settling, holding no lease, and the deferral restarts
exactly the missing window), a window deferred at its predecessor's storage
ack (the group and its source pin stay, the gate alone resumes it, and every
window plus the tail recurrent state is stored once), a second intent for a
node whose chain is already running (both hits' backlog shares released, the
span written once), an abort while a window read is in flight (nothing
published, lease and occupied span returned, the late ack draining exactly
once, the retry reusing the same slots), an abort while a window's H2D is in
flight on a nonfinal *and* on the final window (request admission settled,
host source/device windows/lease held until the fill ack, no new window or
staged hit, no publication or credit, exact-once drain, retry restoring the
same span), the pre-pin wiring order in the assembler, and the
stats/Prometheus readback.

Live qualification (2026-11-29, private `hicache-trial` container, full
524,288-token device pool, `--hicache-size 0 --hicache-ratio 0.003`,
`SGLANG_HICACHE_STAGING_BUDGET_BYTES=536870912`, fresh empty store): the
post-terminal-split cold 96,000-token run took 148.0 s and wrote 3,050 files
(1,500 KV, 50 recurrent, 1,500 indexer; 4,308,788,000 B, 4,309,508,096 B on
disk) through 96 write windows, `/flush_cache` left every file in place, and
the storage-only follow-up restored through 63 read windows in 3.15 s with
`storage: 95936`, the same 24 IDs and 12 NEXTN verifications (12/36). Pinned
peak stayed at 81,649,680 B and the lease high-water at 68,390,928 B, both
under the cap; post-drain host usage, leases and refusals were zero.
An earlier run of the pre-split code stored 3,049 files (49 recurrent) and
restored only 95,232 tokens, the deepest recurrent checkpoint it could name:
recurrent states are donated at prefill extend ends, fsched pins
`chunked-prefill-size 2048` and NEXTN reserves a page, so extends ended on
1,984-token boundaries and the 95,936-token page-aligned span
(`page_align(96,000 - 1)`) had no checkpoint. Patch 66's terminal split now
ends an aligned chunked prompt's last extend at that span and its depth rule
refuses to publish a checkpoint captured deeper than its insertion key, so
the current code stores one more recurrent state (50 total) and restores
`storage: 95936`. Without the split, forcing the endpoint is worse than
missing it: a truncated re-send stored a checkpoint whose recurrent state was
one page deeper than its key, and the next restore returned degenerate,
non-matching IDs (measured, then removed).

Not covered here: GPU numerics of the restored windows and SWA-only read
windows (the trial target is a FULL+recurrent hybrid; the window path reuses
the component staging untouched).

Corrections (f) and (g) were found and verified on a bounded private 8,192-token
cold producer instead of the 96k arm (2026-11-29, same serving shape, fresh
store, full 524,288-token pool): before the fix the store held 119 KV pages
(7,616 tokens) for a 128-page span and `/flush_cache` timed out with HTTP 400
because the stranded group kept `is_idle` false; after it the store holds 128
KV + 128 indexer + 6 recurrent records, `/flush_cache` returns
"Cache flushed" with every file intact, and the storage-only follow-up
restores `storage: 8128` with the cold arm's exact 24 IDs. Each node's write
still streams through 8 windows, the pinned peak stays at 81,649,680 B, the
read path's lease high-water is 64,983,056 B, and leases/refusals are zero
after the drain.
