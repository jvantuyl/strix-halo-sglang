# Patch 76: request source identity via provisioned API keys

**Files:** `python/sglang/srt/observability/source_identity.py` (new),
`python/sglang/srt/managers/io_struct.py`,
`python/sglang/srt/managers/tokenizer_manager.py`
**Script:** [`patch_source_identity.py`](patch_source_identity.py)
**Switch:** off by default; label resolution is always on, the reject gate is
`SGLANG_REQUIRE_SOURCE_KEY=1` (default `0`)
**Tool:** [`tools/provision_source_key.py`](../tools/provision_source_key.py)

## Why

Every consumer of this box (droid-kosh, firecrawl, hindsight, hermes) reaches
the server with a dummy or absent API key, so telemetry cannot attribute a
request — or a malformed tool call, a blocked stream, an OOM backpressure
event — to the client that caused it. Coining one unique key per source fixes
that, but the key values themselves must never be captured: a client whose
*real* credentials accidentally hit this endpoint must not leak its secret
into our telemetry, and storing only hashes raises tampering resistance.

## Key handling (the privacy contract)

* The server reads the key from the `Authorization` header (`Bearer <value>`
  or the raw value) or `x-api-key`. **At this pin request bodies carry no
  `api_key` field** (checked: `GenerateReqInput` has none and the OpenAI
  protocol has none, so a body `api_key` is silently dropped by the model
  parsing — headers are the only real channel; the resolver still honours an
  `obj.api_key` attribute if a caller sets one).
* The map file (`SGLANG_SOURCE_KEY_MAP`, default unset → empty map) is a JSON
  list of `{"sha256": <64 hex>, "label": "droid-kosh"}`; a `{"keys": [...]}`
  wrapper object is also accepted. Loaded once and cached per path; hot reload
  is not required.
* `sha256(key)` is computed inside `label_for`, looked up, and **discarded**:
  the digest is local to that frame. Everything downstream — the request
  object, both event-stream events, any log line — carries only the label
  (≤ 64 chars, control-char-stripped, itself sanitized at map load).
* Unknown/unprovisioned keys (including real-looking secrets) map to the
  label `unknown`; requests with no key at all map to `anonymous`. A missing
  or unreadable map file behaves as "no keys provisioned" (everything unknown)
  — never as "reject everything".
* `x-sglang-session` (free-form, client-chosen, non-secret) passes through as
  a sanitized session string: C0/C1 control characters stripped anywhere in
  the value, capped at 128 chars, empty → absent.

## Wiring

`tokenizer_manager.generate_request` resolves the label exactly where patch
57 reads `x-sglang-priority`, and sets `obj.source_label` /
`obj.source_session` on the `GenerateReqInput` **before** normalization, so
`_init_req_state`'s per-item sub-objects inherit it. The fields are
`init=False` on the dataclass: a request body can never forge a label — only
the tokenizer manager sets them. Batch slicing (`__getitem__`) copies them
onto each sub-object after construction. They are carried through to the
scheduler on `TokenizedGenerateReqInput` (msgspec struct — the same-field
precedent is patch 57's `fsched_weight`; the wire format changes only
image-internally) and into:

* the patch-35 `req_received` event: new `source` and `session` fields;
* the patch-35 `req_finished` event: the same two fields, read from the
  retained per-request state.

## Mandatory-key gate (implemented, OFF)

`SGLANG_REQUIRE_SOURCE_KEY=1` makes `generate_request` reject any request
whose label is `anonymous` or `unknown` with HTTP 401. Default `0`. Note the
caveat before ever enabling it: the server's own warmup/health probes also
arrive without a provisioned key, so enabling the gate also rejects those
(hence the staged, default-off design — flip it only together with client
provisioning, and expect health checks to need an exempted path).

## Provisioning

```
python3 tools/provision_source_key.py droid-kosh /etc/sglang/source-keys.json
```

Prints the key **once** for the operator to hand to the client; only the
SHA-256 digest is appended to the map. Never re-print an existing key (it is
not stored anywhere in the clear). Client side: send
`Authorization: Bearer <key>` (and optionally `x-sglang-session: <id>`).

Mount and env (the launcher word-splits `SGLANG_DOCKER_ARGS`):

```
SGLANG_DOCKER_ARGS="-v /etc/sglang/source-keys.json:/etc/sglang/source-keys.json:ro -e SGLANG_SOURCE_KEY_MAP=/etc/sglang/source-keys.json"
```

## Validation

`tests/check_source_identity.py` (CPU-only, runs in both profile replays):
known key → label; unknown key → exactly `"unknown"` with neither the raw key
nor its digest anywhere in the (JSON-serialized) result; no key →
`"anonymous"`; Bearer/x-api-key extraction and precedence; malformed map
entries skipped; session sanitization (control chars, 128-char cap, empty →
absent); gate default-off, rejects anonymous/unknown and accepts a
provisioned label when on; structural wiring (init=False fields, batch
slicing copy, tokenized carry, both event emits, 401 gate, and that the
tokenizer manager never touches the `Authorization` header itself).

Applies to both profiles. With `SGLANG_SOURCE_KEY_MAP` unset, every request is
`anonymous` and nothing else changes.
