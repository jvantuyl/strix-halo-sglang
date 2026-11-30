# Patch 72: actual HiCache use per logical request

## What the pin and earlier trial patches report

The trial already exports physical work: `sglang:backuped_tokens_total`,
`load_back_{tokens,bytes}_total`, `hicache_backup_*`, the staging
windows/bytes gauges and the file-eviction counters. Admission also reports an
expected match (`Req.cached_tokens_*`, `sglang:prefetched_tokens_total`).

None of these answer "what did this request actually consume, at its first
prompt forward, and from which tier?" They can move on a lookup, a staged
fetch, an ACK, a drained or aborted transfer, or a retracted request, and a
token/byte/transfer count is not a request outcome. Conversely the same
logical request runs several forwards (prefill chunks, draft rows, target
verify, decode), so naively attributing each forward would double-count it.

## Change

`mem_cache/hicache_actual_use.py` defines a provisional
`CacheUseAttribution` and two operations:

* `note_admission` builds the attribution once, at the existing final
  admitted splice in `_account_prefill_cache_admission`, from what the tree
  actually gave the request: device/host/storage FULL token counts, the real
  Mamba source and the QSA sidecar presence/page size.
* `commit_admitted_use` credits it once, from `run_batch` after the first
  target prompt extend returns (the pin's `ret = batch_result`), only for
  `forward_mode.is_extend_without_speculative()` and only for `batch.reqs`
  (not `decoding_reqs`). It marks the request committed before any increment,
  clears the pending attribution, and then increments the collector.
* `discard_admission` drops an uncommitted attribution, and `reset_for_retract`
  clears it, so a lookup, transfer-only wait or pre-forward abort credits
  nothing and a retraction/replay starts clean.

Each request gets exactly one exclusive outcome, deepest tier first:
`disk`, then `host`, then `gpu`, else `miss`. A request that consumed a
GPU-resident FULL span but a disk-restored Mamba checkpoint is a `disk`
request, while its FULL tokens are still credited to `gpu`.

The component units are logical and separate:

| series | label | unit |
| --- | --- | --- |
| `sglang:hicache_request_outcome_total` | `outcome` = `disk`/`host`/`gpu`/`miss` | one logical request at its first target prompt forward |
| `sglang:hicache_used_full_tokens_total` | `source` = `disk`/`host`/`gpu` | FULL KV prompt tokens actually consumed |
| `sglang:hicache_used_mamba_checkpoints_total` | `source` | one request-level Mamba recurrent state, not a layer or transfer |
| `sglang:hicache_used_qsa_pages_total` | `source`, `co_restore` | one compressed-indexer page tied to one FULL anchor page; `co_restore=true` for host/disk restores, `false` for device-resident anchors |

Physical bytes, file transfers, load-backs and staging windows stay in their
existing series and are never derived from these counters. QSA pages are
counted only when the request really consumed an indexer sidecar for an
adopted FULL span; they are not inferred from a transfer.

### Surfaces

* `managers/schedule_policy.py`: the admission hook, immediately after the
  existing prefetch accounting in `_account_prefill_cache_admission` (guarded
  on a tree cache with a cache controller). Mamba source is `disk` when a
  held Mamba slot matches a storage hit (`host_hit_is_storage`), `host` when
  it matches a host hit, `gpu` when the device tree already holds it, else
  none. QSA presence comes from the resolved `indexer` sidecar pool.
* `managers/scheduler.py`: `Scheduler._commit_hicache_use(batch)` and its
  single call before `ret = batch_result`.
* `managers/schedule_batch.py`: `Req.cache_use_pending` and
  `Req.cache_use_committed`, cleared on retraction while uncommitted.
* `observability/metrics_collector.py`: the four counters on the radix
  collector's scheduler labels plus their methods.

## Boundaries

Scheduling, matching, admission decisions, cache contents, transfer behavior
and serving flags are unchanged; the accounting only observes an already
admitted splice and an already returned forward. The production profile
asserts none of these names or hooks leaked into the pin: the module and every
anchor edit are trial-only.

## Tests

* `tests/check_hicache_disk.py` (host Python, trial replay) drives the real
  file backend: a real staged/loaded compound record credits one `disk`
  outcome, 12 FULL tokens (the fixture's page size 4 and 12 tokens), one disk
  Mamba checkpoint and 3 disk QSA pages with `co_restore=true`; staging alone,
  a second commit and a re-admission add nothing; a cancelled/pre-forward
  aborted request credits nothing; four exclusive outcomes and a controlled
  mixed GPU-FULL + disk-Mamba case (one disk outcome, zero disk FULL, one disk
  Mamba, GPU FULL) are checked; the candidate admission/forward/retraction
  seams are asserted in source.
* `tests/check_hicache_use_export.py` (in image, CPU, no GPU): instantiates
  the real `RadixCacheMetricsCollector`, drives the increment methods and
  scrapes the production `/metrics` route with private multiprocess state,
  checking the exact label sets, values and repeat-scrape stability.
* `tests/live_hicache_short_parity.py`: samples the four families around each
  fixed-fixture request. A cold arm adds exactly one `miss`; the device arm
  exactly one `gpu` outcome with GPU FULL tokens, one GPU Mamba checkpoint and
  GPU QSA pages (`co_restore=false`); the disk restore exactly one `disk`
  outcome with disk FULL tokens, one disk Mamba and disk QSA pages
  (`co_restore=true`). A missing series fails the run.

## Limits of evidence

The CPU cases prove the accounting contract and the export labels on the real
collector and file backend. The fixed-model live arms prove the counters on
the exact Qwen parity fixtures (`1,985`/`8k`/`96k`/`full`, NEXTN 3/1/4, fixed
24-token outputs) on this host's hardware and flags. They do not establish
general output equivalence for arbitrary prompts, other models, other page
sizes, a different Mamba/QSA layout, or a multi-rank deployment; the
multiprocess `/metrics` aggregation is exercised only through the standard
Prometheus path.
