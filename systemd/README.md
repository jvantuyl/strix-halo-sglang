# systemd user units

Templates for running the server as a *user* unit (started by the user's
own systemd manager, kept alive across logouts and reboots with linger).
Nothing here is specific to one box: the deployment values go in an
environment file.

| File | Installs as | Purpose |
|---|---|---|
| `qwen38-sglang.service` | `~/.config/systemd/user/qwen38-sglang.service` | Runs `start-qwen38.sh` (the `docker run` in the foreground) with the variables from the env file |
| `qwen38-sglang.env.example` | `~/.config/qwen38-sglang.env` | Checkpoint, PLE cache dir, container name, request cap, extra sglang flags (MTP) |
| `zz-boot-memgate.conf` | `~/.config/systemd/user/qwen38-sglang.service.d/zz-boot-memgate.conf` | Boot gate (refuse to start under a `MemAvailable` floor) plus restart pacing (`RestartSec`, `StartLimit*`) so an OOM crash cannot become a 4-hour boot loop. Tune the 4 GB floor to the host. |
| `zz-production.conf.example` | `~/.config/systemd/user/qwen38-sglang.service.d/zz-production.conf` | Final site-local overlay loader: adds `EnvironmentFile=%h/.config/qwen38-sglang.production.env` last (zz- sorts after every numbered drop-in), where the running image digest and deployment opt-ins (e.g. `QWEN38_HICACHE_ENABLE=1`) live. Copy and adapt; the env file itself is site-local and not shipped. |
| `zz-dev.conf.example` | `~/.config/systemd/user/qwen38-sglang.service.d/zzz-dev.conf` (only during a dev cycle) | Dev override loader, template only. Copied in by hand for the duration of a dev/test cycle and removed after; loads `~/.config/qwen38-sglang.dev.env` (zzz- sorts after every zz- drop-in). Never present in a production start by accident — see the tag workflow below. |

## Tag workflow: prod / dev

Docker tags, per the deployment convention:

- **Stable (not developing):** the running deployment is tagged BOTH
  `strix-halo-sglang:prod` AND `strix-halo-sglang:dev` (same digest).
  `:prod` is permanent — always kept as the rollback target, moved only on
  a validated rollover, never `docker rmi`'d. The production env pins the
  digest (`SGLANG_IMAGE=sha256:…`), not the tag.
- **Developing:** `:dev` moves ahead to the candidate build (prod stays
  frozen). The candidate is tested via the dev override (below), which
  loads `~/.config/qwen38-sglang.dev.env` — a copy of the production env
  with the candidate digest and the deliberate deltas. Production env
  files are never the testbed.
- **Rollover (after validation):** retag the candidate digest to `:prod`
  (`docker tag <digest> strix-halo-sglang:prod`), switch
  `SGLANG_IMAGE` in `~/.config/qwen38-sglang.production.env` to the new
  digest (archive it first per the `.pre-*` convention), remove the dev
  drop-in, daemon-reload, restart, then re-sync `:dev` to the same digest
  (stable again: prod == dev). Rollback is the archived env or re-pinning
  the old digest — `:prod` on the previous image was never deleted.

Dev-cycle usage (unit/env/image testing without touching production files):

```bash
cp ~/.config/qwen38-sglang.production.env ~/.config/qwen38-sglang.dev.env
$EDITOR ~/.config/qwen38-sglang.dev.env                # candidate digest + deltas
cp systemd/zz-dev.conf.example \
   ~/.config/systemd/user/qwen38-sglang.service.d/zzz-dev.conf
systemctl --user daemon-reload && systemctl --user restart qwen38-sglang.service
# ... validate ...
rm ~/.config/systemd/user/qwen38-sglang.service.d/zzz-dev.conf
systemctl --user daemon-reload && systemctl --user restart qwen38-sglang.service
```

The template lives in the repo rather than the drop-in dir precisely so a
stray `.conf` file can never load a dev env on a production start.

## Install

```bash
# once, as root: keep the user's manager running without a login session
sudo loginctl enable-linger "$USER"

# the unit
install -d ~/.config/systemd/user ~/.config/systemd/user/qwen38-sglang.service.d
install -m 644 systemd/qwen38-sglang.service ~/.config/systemd/user/
install -m 644 systemd/zz-boot-memgate.conf \
        ~/.config/systemd/user/qwen38-sglang.service.d/
install -m 600 systemd/qwen38-sglang.env.example ~/.config/qwen38-sglang.env
$EDITOR ~/.config/qwen38-sglang.env      # MODEL_DIR, PLE_DIR, names, cap, MTP flags
systemctl --user daemon-reload
systemctl --user enable --now qwen38-sglang.service
```

For the layered production profile (per-release image digests and opt-ins
stacked via drop-ins), also install a site-local final overlay:

```bash
install -m 644 systemd/zz-production.conf.example \
        ~/.config/systemd/user/qwen38-sglang.service.d/zz-production.conf
install -m 600 /dev/null ~/.config/qwen38-sglang.production.env
$EDITOR ~/.config/qwen38-sglang.production.env   # SGLANG_IMAGE digest, opt-ins
systemctl --user daemon-reload
```

`qwen38-sglang.service` expects the repository at `~/strix-halo-sglang`;
edit `ExecStart` if it lives elsewhere. From a shell without a session
(`sudo -u`, cron) point `systemctl --user` at the manager with
`XDG_RUNTIME_DIR=/run/user/$(id -u)`.

## Notes

- A user unit cannot order itself after `docker.service` (a system unit),
  so `ExecStartPre` polls `docker info` until the daemon answers. Loading
  takes 3–4 minutes, or 2–3 with `QWEN38_PRESHARDED_DIR` set (one 7-minute
  boot per image to write the dump; see the runbook's Load time section);
  `Restart=always` covers a failed load (with `zz-boot-memgate.conf`, at a
  paced `RestartSec=30` and a 5-in-10-min start limit).
- Stopping the unit with requests in flight takes the full 120 s
  `TimeoutStopSec`: the server drains them until it is killed. An idle
  server stops in about 15 s.
- Stopping the unit sends SIGTERM to the `docker run` client, which proxies
  it to the server. `ExecStopPost` removes the container regardless, and
  the launcher removes a stale one of the same name on the next start.
- Logs: `journalctl --user -u qwen38-sglang -f` (the server log, including
  the load and the per-batch lines).
