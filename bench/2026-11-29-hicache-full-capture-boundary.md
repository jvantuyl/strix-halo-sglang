# Full-context disk reuse: the 262,080 capture boundary

**Outcome:** the 262,081-ID M3 fixture now restores from disk alone at exactly
262,080 tokens with the same 24 greedy IDs as its fresh cold producer, on the
full 524,288-token device pool and a 512 MiB HiCache staging cap. The
aligned-total terminal split (96,000 → 95,936) did not cover this fixture; the
last token had to become its own suffix.

## Pre-fix observation

An earlier private run on the unchanged fixture, the same full pool and the
same `--hicache-size 0 --hicache-ratio 0.003` shape stored the complete
compound record and reported `storage: 262080, host: 0, device: 0`, but the
restored arm disagreed with its cold producer from the second generated token:

| arm | prompt | output IDs (first 8) | verifies |
|---|---:|---|---:|
| cold | 262,081 | `[220, 15, 198, 248044, 248046, 198, 248045, 846, …]` | 13 (10/39) |
| disk | 262,081 (cached 262,080) | `[220, 248046, 198, 248045, 846, 198, 248068, 198, …]` | 12 (14/36) |

Evidence: `~/scratch/hicache-full.kuWHOd/runtime/disk-full.json`,
`disk-full.client.log`, `runtime/server.log`.

## Geometry

- The request prefix match is limited to `page_align(len - 1)`; for
  262,081 tokens that is `page_align(262,080) = 262,080` (4,095 pages).
- Chunked prefill under `fsched` ends extends on 1,984-token (31-page)
  boundaries; the last chunk is 193 tokens (261,888 → 262,081).
- The checkpoint grid is `lcm(mamba_cache_chunk_size=64, tree_page=64) = 64`,
  so that final extend's tracked depth is 262,080 while the extend itself
  ends at 262,081. The insert key is the page-aligned cache length, 262,080,
  so the depth check passes, but the donated state came from a forward that
  had consumed the extra token, and the cold producer's last prefill carried
  193 positions where the restore processes one.
- The 96k result did not cover this: 96,000 is a page multiple, its final
  64-token suffix is itself page-aligned, and cold and restore both end with
  a 64-token prefill. The mixed-prefix investigation independently measured
  that a cold final prefill with more positions than the hit can flip the
  target on token two even when the restored checkpoint bytes match
  ([2026-11-28-mixed-prefix-divergence.md](2026-11-28-mixed-prefix-divergence.md)).

## Fix

Patch 66's `_recurrent_terminal_split` caps a terminal extend at
`page_align(len - 1)` instead of only at the strictly interior page of a
page-multiple prompt. For 262,081 that is 262,080, so the last token runs as
a one-token suffix: the checkpoint is captured by a 192-token extend that
ends exactly on its insertion key (aligned last position, live recurrent
state), and the cold producer's final prefill has the same one-token shape
as the restore. Aligned prompts keep their previous behavior (96,000 →
95,936, 8,192 → 8,128), non-terminal chunks and a prefix already at the
boundary are unchanged.

CPU coverage: `tests/check_hicache_disk.py` (`test_recurrent_terminal_split`)
now drives 262,081 → 262,080 with a one-token suffix, a non-aligned
96,032 last chunk capped at its page floor, and the existing aligned and
inert cases.

## Measured result

Private, serial, `--network none`, loopback 18038, read-only assets, full
524,288-token pool, staging cap 536,870,912 B. Cold log shows the terminal
chunks as `#new-token: 1984`, then `192`, then `1`.

| check | result |
|---|---|
| `/server_info` | context 262,144, `max_total_tokens` 524,288, `fsched`, EAGLE 3/1/4, `buffer_only`/file |
| cold | 470.9 s, 24 IDs, SHA-256 `bd1b65c1c73c8cdc2a62d3eb6e22cad08c5abb2e2c57da543f48e729433b5fec`, 11 verifies (12/33) |
| store | 4,095 KV + 54 recurrent + 4,095 indexer = 6,893,900,640 B in 8,244 files; `backuped_tokens_total 262080` |
| eviction | `/flush_cache` 0.7 s, all files intact |
| disk restore | 7.2 s, `storage: 262080`, host/device 0, identical IDs and hash, 11 verifies |
| staging | 264 write / 171 read windows, pinned peak 81,649,680 B, lease high-water 71,798,800 B, refusals 0, scratch 0 |
| after drain | host tokens 0, leases 0, `storage_prefetch_hit_tokens_total 262080`, unfulfilled 0 |
| headroom | lowest `MemAvailable` 13.32 GiB (> 10 GiB reserve), VRAM peak 91.68 GiB |

Evidence: `~/scratch/hicache-full-m3.Ui1MpM/` (`runtime/disk-full-m3.json`,
`disk-full.client.log`, `server_info.json`, `runtime/server.log`,
`memory.log`, `build.log`).
