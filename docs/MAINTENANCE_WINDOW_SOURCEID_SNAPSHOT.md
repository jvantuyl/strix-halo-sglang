# Maintenance window: enable the event stream, source identity and cache snapshots

Prepared 2026-12 (patches 76 + 77, staged — NOT deployed). For the
orchestrator to execute at window time. Read together with
`docs/RUNNING_QWEN38.md` (the authoritative runbook) and
`patches/76-source-identity.md` / `patches/77-cache-snapshot.md`.

Current production state: image `strix-halo-sglang:prod`
(sha256:9b073cd092be74eaead1d496f5ea288353984d6f5423bce3e0f5792361a8765e,
commit ddcafa4, hicache-trial backport profile — do NOT let the surviving
transitional `hicache-trial-*` docker tags fool you; the env pins the
digest), loaded by `zz-production.conf` from
`~/.config/qwen38-sglang.production.env`. `SGLANG_EVENT_STREAM_PORT` is
unset (patch 35 dormant). The *effective* `SGLANG_DOCKER_ARGS` is set by
`~/.config/qwen38-sglang.env.release62` (hotset 4194304 plus the draft and
QSA-Q8 mounts — not the 2097152 line in the base env, which it masks).
`--schedule-policy fsched` IS active (the production env re-declares
`QWEN38_EXTRA_ARGS` with fsched). Both new patches apply to both profiles,
so the successor image must be built on **hicache-trial** (what production
runs today).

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
  -t strix-halo-sglang:prod-next .
```

(The successor image for commit 8c02240 is already built and staged on
cerebro as `strix-halo-sglang:prod-next`,
sha256:8c8387ca4d6f09b392b01b576579921c25a705c15cbb00a00b507b19fcade4fb;
skip the build there.)

Layer cache makes the build a tail-only rebuild (a few minutes); the running
container keeps its old image layers. Check `df -h /var/lib/containerd` first
(containerd is on its own volume, not /home).

## 3. Env file changes (`~/.config/qwen38-sglang.dev.env`)

Under the prod/dev convention this window IS the dev cycle: deploy on the
dev override, roll over to production only after validation (section 6).
`~/.config/qwen38-sglang.dev.env` is already prepared as a copy of
`qwen38-sglang.production.env` with the image pin at the staged digest.
Archive first:

`cp ~/.config/qwen38-sglang.dev.env ~/.config/qwen38-sglang.dev.env.pre-sourceid`

Then, in that file:

* `SGLANG_IMAGE=sha256:8c8387ca4d6f09b392b01b576579921c25a705c15cbb00a00b507b19fcade4fb`
  (already set: digest pin, per the env convention; human tag
  `strix-halo-sglang:prod-next` = the dev tag during this cycle, commit 8c02240)
* ADD a full `SGLANG_DOCKER_ARGS` line here (zzz-dev.conf loads this file
  after zz-production.conf, so it masks release62's value) — do not
  "extend" a line in place: the effective value currently lives in
  `~/.config/qwen38-sglang.env.release62` (hotset 4194304 plus the draft
  and QSA-Q8 mounts), and the line below is that value extended with the
  event stream, the key-map mount, and — optionally, the default is 5 —
  the snapshot interval:

```
SGLANG_DOCKER_ARGS="-e SGLANG_QSA_TILELANG=0 -e SGLANG_QSA_DECODE_FLASH_ATTN=1 -e SGLANG_QWEN4_PLE_HOTSET_ROWS=4194304 -v /home/llm/scratch/qwen38-draft-int4-fused-bf16:/models/qwen38-draft:ro -v /home/llm/scratch/qwen38-draft-fused-bf16-dump:/presharded/draft -e SGLANG_QSA_Q8_DIR=/qsa-q8 -v /home/llm/.local/share/qwen38-qsa-q8/TP-1-v2-m1a651b05:/qsa-q8:ro -e SGLANG_EVENT_STREAM_PORT=8010 -e SGLANG_EVENT_STREAM_STEPS=1 -v /etc/sglang/source-keys.json:/etc/sglang/source-keys.json:ro -e SGLANG_SOURCE_KEY_MAP=/etc/sglang/source-keys.json"
```

  (Drop `-e SGLANG_EVENT_STREAM_STEPS=1` if the per-forward `step` events are
  not wanted; patch 77 needs only `SGLANG_EVENT_STREAM_PORT`.
  `SGLANG_SNAPSHOT_INTERVAL` may be added, e.g. `-e SGLANG_SNAPSHOT_INTERVAL=5`,
  but 5 s is already the default. Do NOT set
  `SGLANG_REQUIRE_SOURCE_KEY=1` in this window: the gate also rejects the
  server's own warmup/health probes and every client that has not been handed
  a key yet — enable it only after all clients send keys and an exempted
  health path exists.)

Everything else in the dev env file (MODEL_DIR, PLE_DIR, presharded dir,
context, MTP flags, system prompt — inherited from the production copy) is
unchanged; the model on disk and its caches are untouched, so the boot
reuses the PLE table and presharded dump as usual.

## 4. Deploy + verify

Install the dev override (loads the dev env last; remove it at rollover):

```
cp ~/strix-halo-sglang/systemd/zz-dev.conf.example \
   ~/.config/systemd/user/qwen38-sglang.service.d/zzz-dev.conf
systemctl --user daemon-reload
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
  profile) and `fsched` (fsched IS active in production — the production env
  re-declares `QWEN38_EXTRA_ARGS` with `--schedule-policy fsched` — so the
  section should be present);
* on any real request, `req_received` / `req_finished` carrying
  `source` (`anonymous` until clients send keys, then their label) and
  `session`.

## 5. Rollback (during the dev cycle)

`~/.config/qwen38-sglang.production.env` was never touched — rollback is
just removing the dev override:

```
rm ~/.config/systemd/user/qwen38-sglang.service.d/zzz-dev.conf
systemctl --user daemon-reload
systemctl --user restart qwen38-sglang.service
```

That restores image sha256:9b073cd0… (`strix-halo-sglang:prod`, commit
ddcafa4) and the old effective docker args (release62's line, event stream
off, no key-map mount) — the two patches are inert without the env, and the
model/caches were never touched. The successor image can stay on the host
(or be deleted; rebuild is cheap from the commit).

## 6. Post-window rollover (dev -> prod), after validation

Once the event stream, source telemetry and cache snapshots are verified
over real traffic:

```
# 1. Freeze the validated digest as the new prod tag (old :prod left in
#    place as the rollback target; retag only on validated rollover).
docker tag strix-halo-sglang:prod-next strix-halo-sglang:prod
# 2. Archive and switch the production env pin (the digest, not the tag).
cp ~/.config/qwen38-sglang.production.env ~/.config/qwen38-sglang.production.env.pre-8c02240
$EDITOR ~/.config/qwen38-sglang.production.env   # SGLANG_IMAGE=sha256:8c8387ca…,
                                                 # plus the window's SGLANG_DOCKER_ARGS
# 3. Remove the dev override (the production env now carries everything).
rm ~/.config/systemd/user/qwen38-sglang.service.d/zzz-dev.conf
systemctl --user daemon-reload
systemctl --user restart qwen38-sglang.service
# 4. Stable again: re-sync :dev to the same digest.
docker tag strix-halo-sglang:prod-next strix-halo-sglang:dev
```

Rollback after rollover: restore `qwen38-sglang.production.env.pre-8c02240`
(re-pins sha256:9b073cd0…) — that image is still tagged (the old `:prod`
alias was not moved) and its presharded dump/PLE caches are on disk.
