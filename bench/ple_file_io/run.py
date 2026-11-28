"""Paired mmap benchmark; only the short-lived libbpf observer runs as root."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import threading
import time

CASES = [("cold", 0, "random"), ("half", 50, "random"), ("mostly-hot", 95, "random"),
         ("warm", 100, "random"), ("mapped-repeat", 100, "repeat"),
         ("readahead", 0, "seq"), ("unrelated-cold", 0, "random")]


@contextmanager
def observer(build, file):
    # Starts no daemon; EOF or process exit releases all links. Do not use sudo
    # for the coordinator, file generation, or workload.
    start = time.monotonic()
    with subprocess.Popen(["sudo", "-n", str(build / "observer"), str(build / "trace.bpf.o"), str(file)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        try:
            ready = p.stdout.readline().split()
            if len(ready) != 2 or ready[0] != "READY":
                raise RuntimeError("probe failed to attach (see stderr)")

            lock = threading.Lock()
            def snapshot():
                with lock:
                    p.stdin.write("read\n")
                    p.stdin.flush()
                    row = list(map(int, p.stdout.readline().split()))
                if len(row) != 3:
                    raise RuntimeError("incomplete counter snapshot")
                return row

            stop = threading.Event()
            errors = []
            def poll():
                try:
                    while not stop.wait(1):
                        snapshot()
                except Exception as exc:
                    errors.append(exc)
            poller = threading.Thread(target=poll)
            poller.start()
            try:
                yield snapshot, time.monotonic() - start, int(ready[1])
            finally:
                stop.set()
                poller.join()
            if errors:
                raise errors[0]
        finally:
            p.stdin.close()
            if p.wait(timeout=10):
                raise RuntimeError("observer error; discard measurements")


def trial(build, file, case, seed, snapshot=None):
    _, pct, mode = case
    with subprocess.Popen([str(build / "gather"), str(file), str(pct), mode, str(seed)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        try:
            if p.stdout.readline().strip() != "READY":
                raise RuntimeError(f"{case}: file preparation failed")
            before = snapshot() if snapshot else None
            p.stdin.write("g\n")
            p.stdin.flush()
            row = json.loads(p.stdout.readline())
            if snapshot:
                delta = [a-b for a,b in zip(snapshot(), before, strict=True)]
                row.update(zip(("bios","bytes","major"), delta, strict=True))
        finally:
            p.stdin.close()
            if p.wait(timeout=30):
                raise RuntimeError("gather failed")
    return row


def validate(row, case, traced):
    name, _, mode = case
    expected = (row["pages"]-row["resident"])*os.sysconf("SC_PAGESIZE")
    # This platform's MADV_RANDOM single-page test deliberately suppresses
    # readahead. If that contract changes, fail rather than call I/O requests
    # cache misses. For sequential readahead check bytes, not demand faults.
    if row["read_bytes"] != expected:
        raise ValueError(f"{name}: task read_bytes {row['read_bytes']} != expected {expected}")
    if mode != "seq" and row["majflt"] != row["pages"]-row["resident"]:
        raise ValueError(f"{name}: task major faults disagree with verified initial residency: {row}")
    if not traced:
        return
    if name == "unrelated-cold":
        if row["bios"] or row["bytes"] or row["major"]:
            raise ValueError(f"non-target I/O leaked into trace: {row}")
    elif row["bytes"] != expected or (row["bios"] > 0) != (expected > 0) or row["major"] != row["majflt"]:
        raise ValueError(f"probe disagrees with independent counters: {row}")


def summarize(rows):
    rng = random.Random(2701)
    for case, _, _ in CASES:
        by_pair = {}
        for r in rows:
            if r["case"] == case:
                by_pair.setdefault(r["pair"], {})[r["trace"]] = r
        pairs = list(by_pair.values())
        if any(p[True]["checksum"] != p[False]["checksum"] for p in pairs):
            raise ValueError(f"{case}: paired workloads differ")
        ratios = [(p[True]["wall"]/p[False]["wall"]-1)*100 for p in pairs]
        boot = sorted(statistics.median(rng.choices(ratios,k=len(ratios))) for _ in range(5000))
        print(f"{case:16s} off {statistics.median(p[False]['wall'] for p in pairs)*1000:9.3f} ms"
              f" on {statistics.median(p[True]['wall'] for p in pairs)*1000:9.3f} ms"
              f" paired median {statistics.median(ratios):+6.2f}%"
              f" bootstrap95 [{boot[124]:+.2f}, {boot[4874]:+.2f}]"
              f" range [{min(ratios):+.2f}, {max(ratios):+.2f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--mib", type=int, default=64)
    args = ap.parse_args()
    if args.pairs < 1 or not 1 <= args.mib <= 1024:
        ap.error("positive pairs and 1..1024 MiB per file required")
    build = args.build.resolve()
    rows = []
    with args.out.open("x", buffering=1) as out, tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        files = [Path(tmp)/name for name in ("a.bin","b.bin")]
        chunk = random.Random(63).randbytes(1024*1024)
        # Alternate allocation between the two files. On XFS this exercises
        # multiple extents (the production table had 23); log the actual count.
        with files[0].open("xb") as a, files[1].open("xb") as b:
            size = args.mib*len(chunk)
            for i in range(23):
                lo, hi = (size//4096*i//23)*4096, (size//4096*(i+1)//23)*4096
                for stream in (a,b):
                    os.posix_fallocate(stream.fileno(),lo,hi-lo)
            for stream in (a,b):
                for _ in range(args.mib):
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        for pair in range(args.pairs):
            order = list(CASES)
            random.Random(117+pair).shuffle(order)
            # Balance file assignment and attached/detached order independently.
            target, twin = files[::1 if (pair//2)%2==0 else -1]
            for traced in ([False,True] if pair%2==0 else [True,False]):
                def run(snapshot=None, attach=0, extents=None):
                    for case in order:
                        file = (twin if case[0]=="unrelated-cold" else target) if traced else (
                            target if case[0]=="unrelated-cold" else twin)
                        row = trial(build, file, case, 9271+pair, snapshot)
                        row.update(case=case[0],pair=pair,trace=traced,file=file.name,
                                   attach_seconds=attach,extents=extents)
                        out.write(json.dumps(row)+"\n")
                        validate(row,case,traced)
                        rows.append(row)
                if traced:
                    with observer(build,target) as obs:
                        run(*obs)
                else:
                    run()
            print(f"pair {pair+1}/{args.pairs} passed", flush=True)
    summarize(rows)


if __name__ == "__main__":
    main()
