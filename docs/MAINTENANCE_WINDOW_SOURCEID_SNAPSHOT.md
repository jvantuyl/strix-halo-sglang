# Maintenance window: enable the event stream, source identity and cache snapshots

Prepared 2026-12 (patches 76 + 77, staged — NOT deployed). For the
orchestrator to execute at window time. Read together with
`docs/RUNNING_QWEN38.md` (the authoritative runbook) and
`patches/76-source-identity.md` / `patches/77-cache-snapshot.md`.

Current production state: image `strix-halo-sglang:rocpro10` (sha256:9b073cd0…,
hicache-trial backport profile), `SGLANG_EVENT_STREAM_PORT` unset (patch 35
dormant), `SGLANG_DOCKER_ARGS` = the TileLang/flash-attn/hotset line shown
below. Both new patches apply to both profiles, so the successor image must be
built on **hicache-trial** (what production runs today).

## 0. Pre-window (no restart, no client impact)

Provision one key per client source, on the host:

```
mkdir -p /etc/sglang
python3 tools/provision_source_key.py droid-kosh   /etc/sglang/source-keys.json
python3 tools/provision_source_key.py firecrawl   /etc/sglang/source-keys.json
python3 tools/provision_source_key.py hindsight   /etc/sglang/source-keys.json
python3 tools/provision_source_key.py hermes      /etc/sglang/source-keys.json
chmod 600 /etc/sglang/source-keys.json
```

Each run prints the key ONCE — hand it to that client's owner immediately and
do not store it anywhere else (only the SHA-256 digest is in the map). Client
side: send `Authorization: Bearer <key>` and optionally
`x-sglang-session: <free-form id>`. Client config edits themselves are
coordinated separately (out of scope for this window's first step: without
client changes every request is `anonymous`/`unknown`, which is still valid
telemetry).

## 1. Ports (rationale)

Patch 35's convention: one `SGLANG_EVENT_STREAM_PORT` value N binds the
scheduler's ZMQ PUB on `tcp://127.0.0.1:N` and the API process on `N+1`. The
established choices on this box (env file comment, `~/scratch/sgl_top.py`
consumer) are **8010 / 8011** — kept. The launcher runs `--network=host`, so
host consumers reach both at the same addresses. The cache_snapshot events
(patch 77) ride the scheduler socket (8010); `req_received` with `source` /
`session` (patch 76) rides the API socket (8011).

## 2. Build the successor image (from the patch-76/77 commit)

```
cd ~/strix-halo-sglang
docker build --build-arg SGLANG_BACKPORT_PROFILE=hicache-trial \
  -t strix-halo-sglang:hicache-trial-<commit>-sourceid .
```

Layer cache makes this a tail-only rebuild (a few minutes); the running
container keeps its old image layers. Check `df -h /var/lib/containerd` first
(containerd is on its own volume, not /home).

## 3. Env file changes (`~/.config/qwen38-sglang.env`)

Archive first: `cp ~/.config/qwen38-sglang.env ~/.config/qwen38-sglang.env.pre-sourceid`.
Then, in the active env file:

* `SGLANG_IMAGE=strix-halo-sglang:hicache-trial-<commit>-sourceid`
  (replaces `strix-halo-sglang:rocpro10`)
* Extend the existing `SGLANG_DOCKER_ARGS` line (one line, word-split by the
  launcher; keep the current TileLang/flash-attn/hotset flags) with the
  event stream, the key-map mount, and — optionally, the default is 5 — the
  snapshot interval:

```
SGLANG_DOCKER_ARGS=-e SGLANG_QSA_TILELANG=0 -e SGLANG_QSA_DECODE_FLASH_ATTN=1 -e SGLANG_QWEN4_PLE_HOTSET_ROWS=2097152 -e SGLANG_EVENT_STREAM_PORT=8010 -e SGLANG_EVENT_STREAM_STEPS=1 -v /etc/sglang/source-keys.json:/etc/sglang/source-keys.json:ro -e SGLANG_SOURCE_KEY_MAP=/etc/sglang/source-keys.json
```

  (Drop `-e SGLANG_EVENT_STREAM_STEPS=1` if the per-forward `step` events are
  not wanted; patch 77 needs only `SGLANG_EVENT_STREAM_PORT`.
  `SGLANG_SNAPSHOT_INTERVAL` may be added, e.g. `-e SGLANG_SNAPSHOT_INTERVAL=5`,
  but 5 s is already the default. Do NOT set
  `SGLANG_REQUIRE_SOURCE_KEY=1` in this window: the gate also rejects the
  server's own warmup/health probes and every client that has not been handed
  a key yet — enable it only after all clients send keys and an exempted
  health path exists.)

Everything else in the env file (MODEL_DIR, PLE_DIR, presharded dir, context,
MTP flags, system prompt) is unchanged; the model on disk and its caches are
untouched, so the boot reuses the PLE table and presharded dump as usual.

## 4. Deploy + verify

```
systemctl --user restart qwen38-sglang.service
journalctl --user -a -u qwen38-sglang.service -f
```

Watch for the usual boot (`PLE table: reusing`, presharded reload, ready line)
plus two new lines: `event stream (scheduler) publishing on tcp://127.0.0.1:8010`
and `event stream (api) publishing on tcp://127.0.0.1:8011`, and (if any key
map entries are provisioned) `source key map: 4 provisioned label(s) from
/etc/sglang/source-keys.json`.

Verify (host, or use `~/scratch/sgl_top.py`, which already subscribes to
8010/8011):

```
python3 - <<'EOF'
import json, zmq
ctx = zmq.Context()
s = ctx.socket(zmq.SUB)
s.setsockopt(zmq.SUBSCRIBE, b"")
s.connect("tcp://127.0.0.1:8010")
s.connect("tcp://127.0.0.1:8011")
for _ in range(30):
    print(json.loads(s.recv().decode()))
EOF
```


* a `cache_snapshot` event every ~5 s with `pools`, `ple`, `hicache` (trial
  profile) and `fsched` (fsched is NOT active in production today —
  schedule-policy is shortest-prefill-first, so the section is absent);
* on any real request, `req_received` / `req_finished` carrying
  `source` (`anonymous` until clients send keys, then their label) and
  `session`.

## 5. Rollback

```
cp ~/.config/qwen38-sglang.env.pre-sourceid ~/.config/qwen38-sglang.env
systemctl --user restart qwen38-sglang.service
```

That restores image `strix-halo-sglang:rocpro10` and the old docker args
(event stream off, no key-map mount) — the two patches are inert without the
env, and the model/caches were never touched. The successor image can stay
on the host (or be deleted; rebuild is cheap from the commit).
