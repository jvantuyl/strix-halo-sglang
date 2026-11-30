#!/usr/bin/env python3
"""CPU-only same-image gate for the bundled opt-in profiler (VAL-PROFOPT-101).

Run inside the candidate image by ID, with no GPU and no devices:

    docker run --rm --pull=never --network none --cap-drop ALL \
        --security-opt=no-new-privileges --cpus=1 --memory=512m \
        -v "$PWD/tests:/fixture:ro" --entrypoint python3 <image-id> \
        /fixture/check_profiler_packaging.py

Everything here runs under the image's untouched default environment: no
``LD_PRELOAD``, no appended ``LD_LIBRARY_PATH``, no devel path. The fixture
checks the packaging, not a wrapped run:

  1. the only addition is one relative symlink,
     ``libhsa-runtime64.so -> libhsa-runtime64.so.1``, beside the canonical
     core library (a link, not a copied binary);
  2. in fresh child interpreters loading the two HSA names in either order,
     both names share one loaded object and map exactly the canonical
     ``_rocm_sdk_core`` library -- no devel or system provider;
  3. the profiler's ELF closure resolves with no missing dependency and no
     devel provider;
  4. ``/opt/venv/bin/rocprofv3`` reports the shipped ROCProfiler SDK 1.3.5 /
     ROCm 10.0.0 and its wrap-launch options are present;
  5. one SDK copy exists (the shipped wheel); no system ROCProfiler, and no
     profiler tool or SDK is on the default loading path.

Prints ``PROFILER_PACKAGING_OK`` and exits 0 only when every check passes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys

SITE = "/opt/venv/lib/python3.12/site-packages"
CORE = os.path.join(SITE, "_rocm_sdk_core")
DEVEL = os.path.join(SITE, "_rocm_sdk_devel")
CANONICAL = os.path.join(CORE, "lib", "libhsa-runtime64.so.1")
ALIAS = os.path.join(CORE, "lib", "libhsa-runtime64.so")
TOOL = os.path.join(CORE, "lib", "rocprofiler-sdk", "librocprofiler-sdk-tool.so.1")
SDK = os.path.join(CORE, "lib", "librocprofiler-sdk.so.1")

failures: list[str] = []
checks = 0
evidence: dict = {}


def check(label: str, ok: bool, detail: object = "") -> None:
    global checks
    checks += 1
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f" — {detail}" if detail != "" and not ok else ""))
    if not ok:
        failures.append(label)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


PROBE = r'''
import ctypes, json, os, sys
names = sys.argv[1:]
handles = []
for name in names:
    handles.append(int(ctypes.CDLL(name)._handle))
mapped = set()
with open("/proc/self/maps") as f:
    for line in f:
        parts = line.rstrip("\n").split(None, 5)
        if len(parts) == 6:
            path = parts[5]
            if "libhsa-runtime64" in os.path.basename(path) and not path.endswith(" (deleted)"):
                mapped.add(path)
print(json.dumps({
    "order": names,
    "handles": handles,
    "mapped": sorted(mapped),
    "real_mapped": sorted({os.path.realpath(p) for p in mapped}),
    "profiler_mapped": sorted(
        p for p in mapped if "rocprofiler-sdk" in p or "rocprofv3" in p
    ),
}))
'''


def child_probe(order: list[str]) -> dict:
    r = subprocess.run(
        [sys.executable, "-c", PROBE, *order],
        capture_output=True,
        text=True,
        timeout=120,
    )
    check(
        f"fresh interpreter, load order {' -> '.join(n.rsplit('.', 1)[-1] for n in order)}",
        r.returncode == 0,
        (r.stderr or r.stdout).strip()[-300:],
    )
    if r.returncode != 0:
        return {}
    probe = json.loads(r.stdout.strip().splitlines()[-1])
    real = os.path.realpath(CANONICAL)
    check(
        "both HSA names share one loaded object",
        len(set(probe["handles"])) == 1,
        probe["handles"],
    )
    check(
        "both HSA names map exactly the canonical core library",
        probe["real_mapped"] == [real],
        probe["real_mapped"],
    )
    check(
        "no devel/system HSA provider mapped",
        all("_rocm_sdk_devel" not in p for p in probe["mapped"]),
        probe["mapped"],
    )
    check(
        "loading the HSA runtime loads no profiler SDK/tool",
        not probe["profiler_mapped"],
        probe["profiler_mapped"],
    )
    return probe


def ldd_closure(path: str, label: str) -> None:
    check(f"{label} exists", os.path.isfile(path), path)
    if not os.path.isfile(path):
        return
    r = subprocess.run(["ldd", path], capture_output=True, text=True, timeout=120)
    out = (r.stdout + r.stderr).strip()
    check(f"{label}: linker closure resolves", r.returncode == 0, out[-400:])
    check(f"{label}: no missing dependency", "not found" not in out, out[-400:])
    devel = [line.strip() for line in out.splitlines() if "_rocm_sdk_devel" in line]
    check(f"{label}: no devel provider", not devel, devel)
    evidence.setdefault("ldd", {})[label] = [
        line.split("=>", 1)[1].strip() if "=>" in line else line.strip()
        for line in out.splitlines()
        if "=>" in line
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the evidence record here")
    args = ap.parse_args()

    print("Packaging:")
    check("canonical core HSA runtime exists", os.path.isfile(CANONICAL), CANONICAL)
    if not os.path.isfile(CANONICAL):
        return 1
    check("alias exists and is a symlink", os.path.islink(ALIAS), ALIAS)
    if not os.path.islink(ALIAS):
        print(json.dumps({"checks": checks, "failures": failures}))
        print(f"PROFILER_PACKAGING_FAILED ({len(failures)} of {checks})")
        return 1
    target = os.readlink(ALIAS) if os.path.islink(ALIAS) else ""
    check(
        "alias is relative to the sibling canonical name",
        target == "libhsa-runtime64.so.1",
        target,
    )
    link_size = os.lstat(ALIAS).st_size if os.path.islink(ALIAS) else None
    check("alias footprint is link text only", link_size == len("libhsa-runtime64.so.1"), link_size)
    a, c = os.stat(ALIAS), os.stat(CANONICAL)
    check(
        "alias and canonical are one file",
        (a.st_dev, a.st_ino) == (c.st_dev, c.st_ino),
        (a.st_dev, a.st_ino, c.st_dev, c.st_ino),
    )
    core_sha = sha256(CANONICAL)
    check(
        "canonical library is the shipped core HSA 1.21.0",
        core_sha == "815364af872593e577206ff22a29141af63e800a78488b2ee02cf04532e14a46",
        core_sha,
    )
    evidence["alias"] = {
        "path": ALIAS,
        "target": target,
        "lstat_size": link_size,
        "realpath": os.path.realpath(ALIAS),
        "sha256": core_sha,
    }

    print("Untouched default environment:")
    check("no LD_PRELOAD", not os.environ.get("LD_PRELOAD"), os.environ.get("LD_PRELOAD"))
    loader = os.environ.get("LD_LIBRARY_PATH", "")
    parts = loader.split(":")
    check(
        "LD_LIBRARY_PATH is the shipped core then libraries order",
        parts[:2]
        == [
            os.path.join(CORE, "lib"),
            os.path.join(SITE, "_rocm_sdk_libraries", "lib"),
        ],
        parts,
    )
    check(
        "devel path is not on the loader path",
        all("_rocm_sdk_devel" not in p for p in parts),
        parts,
    )
    evidence["env"] = {
        "LD_PRELOAD": os.environ.get("LD_PRELOAD"),
        "LD_LIBRARY_PATH": loader,
        "PATH": os.environ.get("PATH"),
    }

    print("Default lookup, both name orders:")
    order_ab = child_probe([ALIAS, CANONICAL])
    order_ba = child_probe([CANONICAL, ALIAS])
    evidence["lookup"] = {"bare_first": order_ab, "versioned_first": order_ba}

    print("Profiler ELF closure:")
    ldd_closure(TOOL, "rocprofiler-sdk-tool")
    ldd_closure(SDK, "librocprofiler-sdk")
    ldd_closure(CANONICAL, "core HSA runtime")

    print("Profiler version and CLI:")
    rocprofv3 = shutil.which("rocprofv3")
    check("rocprofv3 resolves from the shipped venv", rocprofv3 == "/opt/venv/bin/rocprofv3", rocprofv3)
    version = subprocess.run(
        [rocprofv3 or "", "--version"], capture_output=True, text=True, timeout=120
    )
    version_text = (version.stdout + version.stderr).strip()
    check("rocprofv3 --version exits 0", version.returncode == 0, version_text[-300:])
    check("ROCProfiler SDK 1.3.5", "1.3.5" in version_text, version_text)
    check("ROCm 10.0.0 runtime", "10.0.0" in version_text, version_text)
    help_run = subprocess.run(
        [rocprofv3 or "", "--help"], capture_output=True, text=True, timeout=120
    )
    help_text = help_run.stdout + help_run.stderr
    check("rocprofv3 --help exits 0", help_run.returncode == 0, help_text[-300:])
    check("wrap-launch kernel trace option available", "--kernel-trace" in help_text, "missing --kernel-trace")
    check("wrap-launch output option available", "--output-directory" in help_text, "missing --output-directory")
    check("roc-sdk-core distribution is 10.0.0", importlib.metadata.version("rocm-sdk-core") == "10.0.0",
          importlib.metadata.version("rocm-sdk-core"))
    evidence["rocprofv3"] = {
        "path": rocprofv3,
        "version": version_text,
        "version_rc": version.returncode,
        "help_rc": help_run.returncode,
    }

    print("Single shipped copy:")
    # The pinned base's rocm-sdk-devel wheel exposes the same SDK libraries
    # under a second directory as dev names; they are hardlinks of the core
    # files, so there is one copy and no duplicate binary. Prove that rather
    # than assuming the directory is absent.
    devel_dir = os.path.join(DEVEL, "lib")
    devel_libs = sorted(
        entry for entry in (os.listdir(devel_dir) if os.path.isdir(devel_dir) else [])
        if entry.startswith("librocprofiler-sdk")
    )
    core_inodes = set()
    core_dir = os.path.join(CORE, "lib")
    for entry in os.listdir(core_dir):
        if entry.startswith("librocprofiler-sdk") and not os.path.islink(os.path.join(core_dir, entry)):
            st = os.stat(os.path.join(core_dir, entry))
            core_inodes.add((st.st_dev, st.st_ino))
    separate = []
    inodes = set()
    for entry in devel_libs:
        path = os.path.join(devel_dir, entry)
        if os.path.islink(path):
            continue
        st = os.stat(path)
        inodes.add((st.st_dev, st.st_ino))
        if (st.st_dev, st.st_ino) not in core_inodes:
            separate.append(entry)
    check("devel SDK names are hardlinks of the one core copy", not separate, separate)
    check(
        "one ROCProfiler SDK binary set in the image",
        len(core_inodes) == 5 and inodes <= core_inodes,
        {"devel": sorted(inodes), "core_count": len(core_inodes)},
    )
    system = []
    for base in ("/opt/rocm", "/usr/lib", "/usr/local/lib"):
        if os.path.isdir(base):
            for root, _dirs, files in os.walk(base):
                system += [os.path.join(root, f) for f in files if f.startswith("librocprofiler-sdk")]
    check("no system ROCProfiler SDK copy", not system, system)
    check("no system rocprofv3 binary", not os.path.exists("/usr/bin/rocprofv3"))
    evidence["copies"] = {
        "devel_names": devel_libs,
        "devel_separate": separate,
        "core_binary_inodes": len(core_inodes),
        "system": system,
    }

    print(json.dumps({"checks": checks, "failures": failures}))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"checks": checks, "failures": failures, "evidence": evidence}, f, indent=2)
    if failures:
        print(f"PROFILER_PACKAGING_FAILED ({len(failures)} of {checks})")
        return 1
    print(f"PROFILER_PACKAGING_OK ({checks} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
