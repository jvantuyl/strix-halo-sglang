# 68. Unfinished Mamba checkpoint insert under slot pressure

Applies to both build profiles. Production behaviour is unchanged unless the
BF16 Mamba allocator is already exhausted, where the pin aborts the
scheduler; the trial profile exercises the fallback on the width-12 replay.

## Observed failure

The retry-8 width-12 reference on the pre-fix candidate died with the
scheduler assertion

```
process_batch_result_prefill -> maybe_cache_unfinished_req
  -> cache_unfinished_req -> MambaComponent.prepare_for_caching_req
  -> _alloc_mamba_slot -> AssertionError: Can not alloc mamba cache
```

after the 32,000-token seed had completed and the twelve requests were
admitted (`/var/tmp/qwen38-maint-201c7e6c31be3253/retry-8/baseline/server.log`,
`width-12.jsonl`). The audited configuration uses 60 BF16 Mamba slots
(`--max-mamba-cache-size 60`, `--mamba-ssm-dtype bfloat16`). Each live request
holds one state slot plus two ping-pong tracking slots (36 for twelve), and
each chunked-prefill insert donates the current tracking slot to the tree as
the new node's recurrent checkpoint in exchange for a fresh slot. Once
admission and the still-locked prefix chains hold the pool, `evict_for_alloc`
has no eligible victim, the second allocation returns `None`, and the pin
asserts inside the scheduler.

The chunk insert is optional cache publication: the request already owns a
usable tracked checkpoint at `mamba_last_track_seqlen`, and the finished
insert can still publish the prompt later. Failing the scheduler is not a
capacity requirement of the workload; the request cap, the pool size, the
scheduler and the model settings are all unchanged here.

## Change

`patches/patch_mamba_slot_pressure.py` splits the allocator into
`_try_alloc_mamba_slot()` (allocate, one eviction pass, may return `None`)
and the unchanged asserting `_alloc_mamba_slot()`. The two optional
unfinished-insert donations (tracked ping-pong and ReplaySSM copy) call the
non-asserting form:

```python
new_slot = self._try_alloc_mamba_slot()
if new_slot is None:
    return 0
```

Returning `0` is the component's existing "no publishable cache length"
sentinel. `cache_unfinished_req` then takes its existing
`effective_cache_len <= 0` early return: it keeps the request's own KV rows,
publishes no node, and calls `cleanup_after_caching_req`, which frees nothing
because no value was donated. Nothing is handed to the tree, no slot is
released, and no prefix is advertised without its recurrent state. Tracking
resumes at the next checkpoint boundary and the finished insert can publish
the prompt normally.

The writable-checkpoint (int8) pool keeps its own allocator and assertion:
it is a separate pool that the witnessed request pool exhaustion did not
involve, and the audited configuration is BF16 (`mamba_ssm_dtype=bfloat16`).

Upstream main reaches the same decision in its later state-slot redesign
(`_try_alloc_mamba_slot` -> `return 0` for the same branches); this backport
is only the allocator-failure fallback, not the lease/deferral redesign.

## Ownership and exactness

- Skip: the request keeps its state slot and both tracking slots; the
  allocator's free set and released-slot history are unchanged. Cleanup
  clears `mamba_last_track_seqlen` and leaves ownership intact.
- Replacement available: the previous tracked checkpoint is donated as the
  node value, the request continues on the freshly allocated tracking slot,
  and the node copy is not freed by the unfinished cleanup. A checkpoint
  captured away from the final insertion key is still dropped and its
  donation freed exactly once (patch 66's depth check).
- Finish: the live tracking slot is published without allocating; the
  request's state and spare tracking slot are released exactly once and are
  immediately reusable. The tree keeps the published checkpoint until
  eviction returns it once.

## Regression coverage

`tests/check_mamba_slot_pressure.py` loads the real `MambaComponent`
publication methods and the real `HybridReqToTokenPool` tracking, donation
and release methods from the patched tree. The fixture models the audited
60-slot pool with all slots held (12 requests x 3 + 24 tree checkpoints),
shows the held state reaches the unmodified `_alloc_mamba_slot` assertion,
and then drives skip, retry-with-replacement, continuation, finish, eviction,
safe reuse and the non-tracked branch. It is run for both profiles by
`tests/check_patches.py`; the trial-only depth check runs where patch 66 is
present. The tracked-donation and release bodies are the real pin code; only
the allocator, request and tree hooks are fixtures.
