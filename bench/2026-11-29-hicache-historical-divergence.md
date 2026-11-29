# Historical unified-cache A/B/A divergence (diagnostic reproduction)

**Outcome:** The rollout61 cold-versus-device mismatch was reproduced with one
private diagnostic boot of the archived image
`sha256:475b5a1d4bea20ce85463ab24cacff4940e76499e3ac24d263d4709391eee599`
(tag `rollout61-hash-bjgbzl`). Cold A and cold B returned the same 24 greedy
IDs, the first being `248046`; the 1,984-token device hit returned `220` first,
so the first difference is at index 0. The device arm reported
`device:1984, host:0, storage:0` with 12 draft verifies. Its 24 IDs are
byte-identical to the archived device arm. The cold arm matched the archived
cold through index 18 and differed at index 19, with 8 verifies instead of 9.
That tail difference is reported as observed.

This is a historical pre-fix observation on a different scheduler, cache mode
and smaller pool. It is not current validation: the intended
`fsched` + `buffer_only` path at the full pool already matched the native
reference ([M1 parity](2026-11-28-hicache-m1-parity.md),
[disk-only hit](2026-11-29-hicache-disk-short.md), hash
`d278073d061aee2c8b340da75d11962b12f1894b436c04ee1bf6bd74aab0cdde`). No
numerical patch was added or implied, and no before/after pair is claimed.

## Scope of the run

- One private boot, one A/B/A control: cold A (salt `rollout61-control-01`),
  cold B (salt `rollout61-control-01-independent`), then A again with the
  device cache resident.
- No disk arm, churn, flush or benchmark. The write-through file backend was
  configured because it is part of the archived diagnostic shape, but no
  restore or eviction was exercised.
- `--network none` container, loopback `127.0.0.1:18038` only, fresh private
  scratch, assets mounted read-only through the tested readiness adapter. No
  production unit or environment file was read, and no production service was
  started.

## Archived diagnostic-only configuration (runtime readback)

| Setting | Value |
|---|---|
| image | `sha256:475b5a1d…e599` |
| fixture | 1,985 IDs, `random.Random(1771)`, SHA-256 `0408cbc2…bb4c` |
| sampling | greedy, seed 1234, `ignore_eos`, 24 new tokens |
| radix | `UnifiedRadixCache`, `hicache_attached=True`, `hybrid_ssm=True` |
| schedule policy | `shortest-prefill-first` |
| context / device KV | 4,096 / 8,192 tokens |
| request cap / graph | 4 / 4 |
| Mamba slots | 24, BF16 |
| NEXTN | EAGLE 3/1/4, draft model loaded |
| HiCache | retained `cache` mode, `direct` / `page_first_direct`, ratio 1.6 |
| storage | `file` backend, `write_through`, `wait_complete` |
| KV / attention | `fp8_e4m3` / `triton` |
| overlap / radix disable | both false |

The smaller pool and context are reproduction settings only. They are not the
current gate or delivery profile.

## Paired result

| Arm | Cached | Tier details | Verify | IDs SHA-256 | First ID |
|---|---:|---|---:|---|---:|
| cold A | 0 | none | 8 | `0dccb691…9434` | 248046 |
| cold B | 0 | none | 8 | `0dccb691…9434` | 248046 |
| device A | 1,984 | device 1984, host 0, storage 0 | 12 | `f74c44cd…2bb` | 220 |

Raw 24-ID lists:

```text
cold A/B:
[248046, 198, 248045, 74455, 198, 248068, 198, 760, 1156, 579, 1876,
 7701, 310, 381, 264, 3349, 2424, 314, 4055, 4691, 277, 36412, 1414, 421]

device A:
[220, 248068, 271, 248069, 271, 1206, 4884, 279, 1510, 77318, 25, 33508,
 1301, 5706, 314, 5438, 318, 5961, 359, 2117, 837, 7561, 488, 1144]
```

First differences: cold/cold `None`; cold/device `0`. The archived control
recorded the same pair, cold starting `248046` and device starting `220` with
first difference 0, and the same device ID list and tier counts. The archived
cold list agrees through index 18 and then continues `1414, 11, 1970, 66320,
11` where this run has `4691, 277, 36412, 1414, 421`; its verifies were 9/9/11
against 8/8/12 here. The acceptance cadence therefore differed slightly while
preserving the reported cold-versus-device mismatch.

The server log confirms the attribution: cold A and cold B each prefilled
1,985 new tokens with `#cached-token: 0`; device A prefilled 1 new token with
`#cached-token: 1984`. The no-host-retention claim is only the reported tier
counter for this arm; no drain or ownership readback belongs to this
reproduction.

## Resources and cleanup

- `MemAvailable`: 25.50 GB before boot, 14.67 GB after readiness (4.67 GB
  above the unchanged 10 GiB host reserve).
- VRAM: 86.50 GB used of the 103.08 GB carve while serving.
- The private container exited 0 on `docker stop` and was removed. The
  retained-cache write-through left 131 files in the private store; they were
  not read back, counted as a disk hit or reused.
- The PLE table, presharded dumps, QSA sidecar and model stayed read-only; the
  adapter preflight validated their fingerprints and rejected writes.

## Reproduce

Evidence, including the private launcher, preflight, raw server log and arm
JSON, is under `~/scratch/hist-repro.zc4F5b/`. The launcher is self-contained
and reads no production configuration:

```sh
bash ~/scratch/hist-repro.zc4F5b/launch.sh preflight   # adapter + resolved flags
bash ~/scratch/hist-repro.zc4F5b/launch.sh start       # private 127.0.0.1:18038
docker exec hist-repro-zc4f5b python3 -B /client/run_aba.py
bash ~/scratch/hist-repro.zc4F5b/launch.sh stop
```

`run_aba.py` writes `out/aba.json`; `comparison.json` diffs it against the
archived `restore-control-result.json`.
