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

1. **One aggregate staging budget.** `BufferStagingBudget` registers every
   unique host pool backing the buffer-mode stack, keyed by the pool object so
   KV and auxiliary pools shared across components are counted once:
   `backing_bytes = Σ size × size_per_token` for every `entry_map` pool,
   idle or active, KV or recurrent/SWA/sidecar. Leases are taken per window
   and direction (`lease(nbytes, "write"|"read")`), over-budget leases are
   refused (`BufferStagingBudgetExceeded` for backing, a boolean refusal for
   staging), and `SGLANG_HICACHE_STAGING_BUDGET_BYTES` (0 = no cap) caps the
   total. The readback carries limit, backing, high-water, currently leased,
   completed write/read window counts and refusal count; the trial scheduler
   stats expose `hicache_staging_{limit,backing,high_water,leased}_bytes`,
   `hicache_staging_windows_{write,read}` and `hicache_staging_refusals`, and
   Prometheus publishes the same names as `sglang:hicache_staging_*`. The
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
   the generic single-span handler.
5. **Ownership boundary unchanged.** The Mamba finish-time floor and the
   trial-only adopted-prefix clamp from patch 66 (`_protect_finished_cache_len`,
   commit `f2556fa`) are untouched: windows change *when* a span is staged,
   not who owns the finished insert or how the compound belief is published.
   The short fix stays as proven; no focused regression asked for a different
   component boundary.

The CPU gate is the existing two-profile replay:

```sh
TMPDIR=/var/tmp python3 tests/check_patches.py --test-hicache-disk
```

Its trial replay now runs both focused files, `tests/check_hicache_disk.py`
(124 checks, patch 66) and `tests/check_hicache_stream.py` (100 checks, this
patch). The stream test drives a real `HiCacheFile` store in a temporary
directory and loads the patched modules by path, so it needs no GPU and no
SGLang runtime. It covers: a three-window write (one D2H/storage write/free
per batch, each batch publishing only its own KV page, the recurrent slot
only with the tail, one pin increase/decrease, the same bytes as a
single-window write, staging drained), a three-window restore (one fetch per
window, one load per window plus the aux-only final copy, no publication or
credit before the last copy, plan carrying the full span and the recurrent
slot, per-window KV and indexer bytes, recurrent value, lease peak equal to
one window plus the slot, everything drained), the budget (backing over all
pools including idle and recurrent, high-water, refused over-budget leases,
a backing limit that refuses construction, a full budget that drops the
write), an incomplete final storage batch (that window's KV belief withheld,
the recurrent state never published alone, earlier windows still published,
staging/pin/lease freed, only completed windows counted), a deleted required
sidecar (no hold, publication or credit, drained, device windows freed, retry
restores and credits), a deleted recurrent file (the compound restore fails
`aux_missing` with no KV-only false hit, everything drains, the retry restores
KV and the recurrent slot together), a partial KV window (nothing published,
zero credit, drained, retry restores, only completed windows counted), a short
arena between windows (the next window defers without settling, holding no
lease, and the deferral restarts exactly the missing window), an abort while a
window read is in flight (nothing published, lease and occupied span
returned, the late ack draining exactly once, the retry reusing the same
slots), and the stats/Prometheus readback.

Not covered here: GPU numerics of the restored windows, the real 96k
streaming qualification (the next milestone feature), and SWA-only read
windows (the trial target is a FULL+recurrent hybrid; the window path reuses
the component staging untouched).
