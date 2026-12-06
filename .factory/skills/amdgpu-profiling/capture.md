# Passive capture recipes

## GPU and Linux memory together

Run on the host with existing read permissions. Identify the AMDGPU card
first (for example, inspect `readlink /sys/class/drm/card*/device/driver`);
replace `cardN` with that card. Optionally set `SCHED_PID` to the scheduler's
host PID and/or `SCHED_CGROUP` to its cgroup v2 directory under `/sys/fs/cgroup`.
A broader cgroup includes other tasks. Leave those unset if unsure; don't
delay the capture. Output is newline-delimited JSON on stdout. If saving it,
use a private directory and retain only what is necessary.

```sh
GPU=/sys/class/drm/cardN/device python3 -u - <<'PY'
import datetime as dt
import json
import os
from pathlib import Path
import re
import time


def read(path):
    try:
        return path.read_text()
    except OSError:
        return ""


def integer(value):
    return int(value) if re.fullmatch(r"[0-9]+", value) else None


def fields(path, keys):
    result = {}
    for line in filter(str.strip, read(path).splitlines()):
        key, *rest = line.split()
        key = key.removesuffix(":")
        if key in keys and rest and (n := integer(rest[0])) is not None:
            result[key] = n
    return result


def psi(path):
    result = {}
    for line in filter(str.strip, read(path).splitlines()):
        scope, *values = line.split()
        if scope in {"some", "full"}:
            for value in values:
                if value.startswith("total=") and (n := integer(value[6:])) is not None:
                    result[scope] = n
    return result


def clock_mhz(path):
    match = re.search(r"^[ \t]*\d+:[ \t]*([0-9]+)[ \t]*MHz[ \t]*\*[ \t]*$",
                      read(path), re.M | re.I)
    return int(match[1]) if match else None


def task_stat(path):
    # comm may have spaces and parentheses. After the final ')' field 3 starts.
    tail = read(path).rpartition(")")[-1].split()
    if len(tail) >= 20:
        return tuple(integer(tail[i]) for i in (19, 7, 9))  # starttime, minflt, majflt
    return None, None, None


gpu = Path(os.environ["GPU"])
if gpu.joinpath("driver").resolve().name != "amdgpu":
    raise SystemExit("Select the intended AMDGPU device directory")
pid = os.environ.get("SCHED_PID", "")
task = Path("/proc") / pid / "stat" if integer(pid) else None
task_start = task_stat(task)[0] if task else None
cgroup = Path(os.environ["SCHED_CGROUP"]) if os.environ.get("SCHED_CGROUP") else None
vm_keys = {
    "pswpin", "pswpout", "pgmajfault", "pgscan_direct", "pgscan_kswapd",
    "pgsteal_direct", "pgsteal_kswapd", "pgscan_anon", "pgscan_file",
    "pgsteal_anon", "pgsteal_file", "allocstall",
    "allocstall_dma", "allocstall_dma32", "allocstall_normal", "allocstall_movable",
}

period = 200_000_000  # ns
start = time.monotonic_ns()
stop = start + 100 * period
due = start
while due < stop:
    time.sleep(max(0, due - time.monotonic_ns()) / 1e9)
    sampled = time.monotonic_ns()
    if sampled >= stop:
        break
    row = {
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds"),
        "monotonic_ns": sampled,
        "gpu_busy_pct": integer(read(gpu / "gpu_busy_percent").strip()),
        "gfx_mhz": clock_mhz(gpu / "pp_dpm_sclk"),
        "mem_mhz": clock_mhz(gpu / "pp_dpm_mclk"),
        "vm": fields(Path("/proc/vmstat"), vm_keys),
        "mem_kib": fields(Path("/proc/meminfo"), {"MemFree", "MemAvailable"}),
        "memory_psi_us": psi(Path("/proc/pressure/memory")),
    }
    if task_start is not None:
        identity, minor, major = task_stat(task)
        if identity == task_start:
            row["scheduler_faults"] = {"minflt": minor, "majflt": major}
    if cgroup is not None:
        row["cgroup_faults"] = fields(cgroup / "memory.stat", {"pgfault", "pgmajfault"})
        row["cgroup_memory_psi_us"] = psi(cgroup / "memory.pressure")
    finished = time.monotonic_ns()
    row["read_span_ns"] = finished - sampled
    print(json.dumps(row, separators=(",", ":")))
    # Skip missed slots instead of emitting a catch-up burst.
    due = start + ((max(finished, time.monotonic_ns()) - start) // period + 1) * period
PY
```

Each timestamp marks the start of a sequential read, not an atomic snapshot;
check `read_span_ns` and actual sample spacing. `null`, omitted fields, and
empty counter objects indicate unavailable readings. The starred DPM level is
the driver-reported active level, not a direct measurement of realized clock.

## Existing scheduler journal

Afterward, set `UNIT` and UTC `SINCE`/`UNTIL` to the authorized journal unit
and capture bounds (including `UTC` in the date strings). The example uses the
user journal and current boot; use the appropriate journal scope. It streams
entries through a filter without saving or displaying raw messages. If your
log format differs, adapt the field allowlist rather than collecting raw logs.

```sh
journalctl --user -b -a --no-pager -o json -u "$UNIT" --since "$SINCE" --until "$UNTIL" |
python3 -c '
import json, re, sys

keys = (
    "#new-seq", "#new-token", "#cached-token", "#running-req", "#queue-req",
    "#prefill-req", "#generation-req", "prefill rows/positions", "decode rows/positions",
    "total positions",
)
for line in sys.stdin:
    try:
        entry = json.loads(line)
        msg = entry.get("MESSAGE", "")
        if isinstance(msg, list):
            msg = bytes(msg).decode("utf-8", "replace")
        msg = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", msg)
        report = re.match(r"^(?:\[[^\]\n]+\]\s*)*(Prefill|Decode|Mixed) batch(?: \[\d+\])?,", msg)
        if not report:
            continue
        row = {"kind": report[1].lower()}
        for source, target in (("__REALTIME_TIMESTAMP", "journal_utc_us"),
                               ("__MONOTONIC_TIMESTAMP", "journal_monotonic_us")):
            value = entry.get(source)
            if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
                row[target] = int(value)
        for key in keys:
            match = re.search(r"(?:^|, )" + re.escape(key) + r": ([0-9]+)(?:/([0-9]+))?(?=,|$)", msg)
            if match:
                row[key] = [int(match[1]), int(match[2])] if match[2] else int(match[1])
        print(json.dumps(row, separators=(",", ":")))
    except (ValueError, AttributeError, TypeError):
        continue
'
```

Use `journal_monotonic_us * 1000` for comparison with host `monotonic_ns` on
the same boot. An empty result means no matching readable reports, not an idle
scheduler. Check for command errors and verify the report grammar and bounds.

## Optional AMDGPU Top cross-check

AMDGPU Top 0.11.5 accepts `amdgpu_top --apu --single --json -s 200ms -n 75`:
75 JSON records took about 15 seconds. Check `--help` for your version and
device selection; `--single` is not necessary on a single-device host, and
on a multi-device host verify the selected device. Add `--no-pc` for the
lower-impact cross-check: polling GRBM performance counters can inhibit GPU
power saving, and those counters are not needed for the sysfs baseline.

Before collecting, set `TOP_PATHS` to a JSON object mapping output names
(`gpu_busy_pct`, `gfx_mhz`, `mem_mhz`) to explicit device-level key/index
arrays from your version's schema. Verify the device index and units; omit
unsupported fields. Don't preserve whole objects, use recursive number
extraction, or save raw JSON: fdinfo can contain PIDs, process names and
per-client data. If you can't identify the fields, use the sysfs recipe alone.

```sh
amdgpu_top --apu --single --json --no-pc -s 200ms -n 75 |
python3 -u -c '
import datetime as dt
import json, math, sys, time

paths = json.loads(sys.argv[1])
if (not isinstance(paths, dict) or not paths
        or paths.keys() - {"gpu_busy_pct", "gfx_mhz", "mem_mhz"}
        or any(not isinstance(p, list) or not p or any(
            not (type(k) is str or type(k) is int and k >= 0) for k in p
        ) for p in paths.values())):
    raise SystemExit("Set TOP_PATHS to explicit device-level numeric field paths")
for line in sys.stdin:
    sampled = time.monotonic_ns()
    utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")
    try:
        record = json.loads(line)
    except ValueError:
        continue
    fields = {}
    for name, path in paths.items():
        value = record
        try:
            for part in path:
                if not (isinstance(value, dict) and type(part) is str
                        or isinstance(value, list) and type(part) is int):
                    raise TypeError
                value = value[part]
        except (IndexError, KeyError, TypeError):
            continue
        if type(value) is int or type(value) is float and math.isfinite(value):
            fields[name] = value
    if fields:
        print(json.dumps({"utc": utc, "monotonic_ns": sampled, **fields}))
' "$TOP_PATHS"
```

Timestamps mark receipt, not hardware sampling time. Startup, buffering, and
delivery can vary; don't synthesize times from record index times `200 ms`.
If no rows survive, report unavailable fields or check the schema and errors.
