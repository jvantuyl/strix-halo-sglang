#!/usr/bin/env python3
"""Guard against the failure modes behind issue #5, without an image build.

A fresh build broke because the Dockerfile tracked an unpinned upstream `main`,
and because a transitive dependency silently downgraded the base image's
gfx1151 ROCm torch. This script makes drift loud and deterministic in CI, with
no GPU and no 50 GB image build:

  1. The Dockerfile pins SGLang to an immutable ref (not a moving branch), and
     still freezes torch/torchvision through a pip constraint.
  2. Every patch step the Dockerfile runs is applied, in Dockerfile order, to a
     shallow clone of that pinned revision: the vendored sgl-kernel script, the
     inline heredoc patch and every patches/*.py it invokes. The scripts assert
     their own anchors, so a step that no longer applies fails here first. The
     files they touched must still compile.
  3. Bookkeeping: every script the Dockerfile references exists, every script in
     patches/ is either referenced or listed as retired below, and the pinned
     pyproject_other.toml still has the dependency groups the install flattens.

Run locally with: python3 tests/check_patches.py

The trial build profile replays the same steps with its restore pair:

    TMPDIR=/var/tmp SGLANG_BACKPORT_PROFILE=hicache-trial \\
        python3 tests/check_patches.py --test-hicache-disk

``--test-hicache-disk`` replays both build profiles in one invocation
(production first, then the trial profile) and runs the focused buffer-only
file-backend, fsched eligibility/ownership and streamed-window checks against
the trial tree.
Setting ``SGLANG_BACKPORT_PROFILE`` explicitly keeps the single-profile run.
"""
from __future__ import annotations

import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (ROOT / "Dockerfile").read_text()
PATCHES = ROOT / "patches"
IMAGE_TREE = "/sgl-workspace/sglang"

# Scripts kept for their write-ups but no longer run by the Dockerfile. A new
# orphan fails the bookkeeping check until it is wired in or listed here.
RETIRED = {
    # Superseded by patch 16: the dense WNA16 scheme is dequantized to bf16 at
    # load instead of routed to gptq_gemm.
    "patch_wna16_rocm.py": "superseded by patch 16 (patches/16-wna16-rocm-dense.md)",
    # Fixed upstream: compressed_tensors.py dispatches ParallelLMHead itself.
    "patch_lmhead_rocm.py": "fixed upstream (ParallelLMHead dispatch at the pin)",
    # Drafted 2026-11-21, never applied: fadvise WILLNEED is a no-op on this
    # kernel, but forensics showed the churn it targets is first-touch of new
    # rows on pathological probe content, not eviction. Decision parked on a
    # fair natural-prose re-baseline (patches/44-ple-warm-prefetch.md).
    "patch_ple_warm_prefetch.py": "drafted, not applied; decision parked on the re-baseline",
}
# Patches the base image, not the SGLang tree; only an image build can check it.
BASE_IMAGE_PATCHES = {"fix_aiter_gfx1151_mxfp4.py"}
# The dependency groups the install step flattens out of pyproject_other.toml.
DEP_GROUPS = ("runtime_base", "runtime_common", "srt_hip")

failures: list[str] = []
checks = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global checks
    checks += 1
    mark = "✓" if ok else "✗"
    print(f"  {mark} {label}" + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(label)


def arg_default(name: str) -> str | None:
    m = re.search(rf"^ARG {re.escape(name)}=(.+)$", DOCKERFILE, re.MULTILINE)
    return m.group(1).strip() if m else None


def clone_pinned(repo: str, ref: str) -> Path:
    d = Path(tempfile.mkdtemp(prefix="sglang-src-"))
    run = lambda *a: subprocess.run(a, check=True, capture_output=True)
    run("git", "init", "-q", str(d))
    run("git", "-C", str(d), "remote", "add", "origin", repo)
    run("git", "-C", str(d), "fetch", "-q", "--depth", "1", "origin", ref)
    run("git", "-C", str(d), "checkout", "-q", "FETCH_HEAD")
    return d


def dockerfile_steps() -> list[tuple[str, str]]:
    """The patch steps in Dockerfile order: ("script", name) for
    `RUN python3 /tmp/<name>`, ("heredoc", body) for `RUN python3 - <<'PYEOF'`,
    ("kernel", args) for the vendored sgl-kernel script."""
    steps: list[tuple[str, str]] = []
    lines = DOCKERFILE.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"RUN python3 /tmp/([A-Za-z0-9_]+\.py)", line)
        if m:
            steps.append(("script", m.group(1)))
        elif re.match(r"RUN python3 - <<'(\w+)'\s*$", line):
            tag = re.match(r"RUN python3 - <<'(\w+)'\s*$", line).group(1)
            body = []
            i += 1
            while i < len(lines) and lines[i] != tag:
                body.append(lines[i])
                i += 1
            steps.append(("heredoc", "\n".join(body) + "\n"))
        elif re.search(r"(^RUN|&&)\s+sh /tmp/sgl-kernel-gfx1151\.sh", line):
            # The COPY line also mentions the script; only the invocation counts.
            steps.append(("kernel", line.strip()))
        i += 1
    return steps


def run_step(cmd: list[str], cwd: Path | None = None) -> tuple[bool, str]:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    return r.returncode == 0, " | ".join(tail)


def run_both_profiles() -> int:
    """The milestone gate: replay production, then the trial profile.

    One clone applies one profile's patches, so the two replays are separate
    child runs. Only the trial tree carries the focused file/ownership cases,
    and the production replay proves they did not leak into it.
    """
    base_args = [a for a in sys.argv[1:] if a != "--test-hicache-disk"]
    script = str(Path(__file__).resolve())
    for profile in ("production", "hicache-trial"):
        cmd = [sys.executable, script, *base_args]
        if profile == "hicache-trial":
            cmd.append("--test-hicache-disk")
        print(f"\n===== {profile} profile replay =====", flush=True)
        result = subprocess.run(
            cmd, env=dict(os.environ, SGLANG_BACKPORT_PROFILE=profile)
        )
        if result.returncode != 0:
            print(f"\n{profile} profile replay FAILED (exit {result.returncode}).")
            return result.returncode
    return 0


def main() -> int:
    if "--test-hicache-disk" in sys.argv and not os.environ.get(
        "SGLANG_BACKPORT_PROFILE"
    ):
        # The approved CPU command has no profile: prove both build profiles.
        return run_both_profiles()
    print("Dockerfile invariants:")
    repo = arg_default("SGL_REPO") or ""
    ref = arg_default("SGL_BRANCH") or ""
    # A pinned ref is an immutable tag or 40-char SHA — never a moving branch.
    pinned = bool(re.fullmatch(r"[0-9a-f]{40}", ref)) or ref.startswith("v")
    check("SGLang pinned to an immutable ref (issue #5)", pinned, f"SGL_BRANCH={ref!r}")
    check("build freezes torch/torchvision via PIP_CONSTRAINT",
          "PIP_CONSTRAINT" in DOCKERFILE and "rocm-constraints.txt" in DOCKERFILE)
    check("build installs from pyproject_other.toml, flattening " + ", ".join(DEP_GROUPS),
          "cp python/pyproject_other.toml python/pyproject.toml" in DOCKERFILE
          and all(f'"{g}"' in DOCKERFILE for g in DEP_GROUPS))

    steps = dockerfile_steps()
    referenced = {name for kind, name in steps if kind == "script"} | {"sgl-kernel-gfx1151.sh"}
    for name in sorted(referenced):
        check(f"referenced script exists: patches/{name}", (PATCHES / name).is_file())
    present = {p.name for p in PATCHES.iterdir() if p.suffix in (".py", ".sh")}
    for name in sorted(present - referenced):
        check(f"unreferenced script is listed as retired: {name}", name in RETIRED,
              "add it to the Dockerfile or to RETIRED with the reason")
    for name in sorted(RETIRED):
        check(f"retired script is not also run by the build: {name}", name not in referenced)
    check("Dockerfile runs the vendored sgl-kernel script in the aot tree",
          any(kind == "kernel" for kind, _ in steps)
          and "WORKDIR /sgl-workspace/sglang/python/sglang/kernels/aot" in DOCKERFILE)

    if not repo or not ref:
        print("\nCould not read SGL_REPO/SGL_BRANCH from Dockerfile — aborting.")
        return 1

    print(f"\nCloning pinned SGLang {ref[:12]}…")
    try:
        src = clone_pinned(repo, ref)
    except subprocess.CalledProcessError as e:
        print(f"  ✗ fetch failed: {e.stderr.decode()[:300]}")
        return 1
    # The clone is ~175 MB and lands under TMPDIR, often a tmpfs; never leave it.
    try:
        return check_pinned_tree(src, steps)
    finally:
        shutil.rmtree(src, ignore_errors=True)


def check_pinned_tree(src: Path, steps: list[tuple[str, str]]) -> int:
    print("Dependency groups at the pin:")
    pyproject = src / "python" / "pyproject_other.toml"
    text = pyproject.read_text() if pyproject.is_file() else ""
    try:
        import tomllib
        extras = tomllib.loads(text)["project"]["optional-dependencies"] if text else {}
        for g in DEP_GROUPS:
            check(f"pyproject_other.toml has [{g}]", g in extras)
    except ImportError:  # python < 3.11: a textual check is still better than none
        for g in DEP_GROUPS:
            check(f"pyproject_other.toml has [{g}]", re.search(rf"^{g} = \[", text, re.M) is not None)

    print("Patch steps applied to the pin, in Dockerfile order:")
    for kind, arg in steps:
        if kind == "kernel":
            setup = src / "python/sglang/kernels/aot/setup_rocm.py"
            ok, tail = run_step(["sh", str(PATCHES / "sgl-kernel-gfx1151.sh"), str(setup)])
            check("sgl-kernel-gfx1151.sh (arch gate + wave32 WARP_SIZE)", ok, tail)
        elif kind == "heredoc":
            if "pip" in arg:
                continue  # the install step; its inputs are checked above
            body = arg.replace(IMAGE_TREE, str(src))
            # Patch 2 and any future inline step name their file in the body.
            label = re.search(r"/([\w/.-]+\.py)'", arg)
            ok, tail = run_step([sys.executable, "-c", body])
            check(f"inline patch: {label.group(1) if label else 'heredoc'}", ok, tail)
        elif arg in BASE_IMAGE_PATCHES:
            print(f"  - {arg}: patches the base image's site-packages, checked at image build only")
        else:
            ok, tail = run_step([sys.executable, str(PATCHES / arg), str(src)])
            check(f"patches/{arg}", ok, tail)

    print("Patched files compile:")
    changed = subprocess.run(
        ["git", "-C", str(src), "status", "--porcelain"], capture_output=True, text=True
    ).stdout.splitlines()
    py_files = [l[3:].strip() for l in changed if l[3:].strip().endswith(".py")]
    check("patches touched the tree", bool(changed))
    bad = []
    for rel in py_files:
        try:
            py_compile.compile(str(src / rel), doraise=True)
        except py_compile.PyCompileError as e:
            bad.append(f"{rel}: {e.msg.splitlines()[-1]}")
    check(f"{len(py_files)} patched .py files compile", not bad, "; ".join(bad))

    result = subprocess.run(
        [sys.executable, str(ROOT / "tests/check_scheduler_idle_log.py"), str(src)]
    )
    check("scheduler idle transition regressions", result.returncode == 0)

    result = subprocess.run([sys.executable, str(ROOT / "tests/check_fsched_mtp_off.py"), str(src)])
    check("fsched MTP-on/off startup and service accounting", result.returncode == 0)

    # Patch 75 is profile-independent: the cap-range gate and the cap-scaled
    # clamp/skip guard must hold in both replays.
    result = subprocess.run([sys.executable, str(ROOT / "tests/check_fsched_cap_range.py"), str(src)])
    check("fsched cap range (gate, clamp, skip guard, cap-12 parity)", result.returncode == 0)

    # Patch 68 is profile-independent: the unfinished-checkpoint fallback must
    # hold in both replays, so run it before the trial-only disk gate.
    result = subprocess.run(
        [sys.executable, str(ROOT / "tests/check_mamba_slot_pressure.py"), str(src)]
    )
    check(
        "unfinished Mamba checkpoint publication under slot pressure",
        result.returncode == 0,
    )

    # Patch 69 is profile-independent: the exact-RID transport seam must hold
    # in both replays.
    result = subprocess.run(
        [sys.executable, str(ROOT / "tests/check_stream_rid_lifecycle.py"), str(src)]
    )
    check(
        "exact-RID outward stream abort and retirement",
        result.returncode == 0,
    )

    # Patch 74 is profile-independent: prefill-allocation backpressure must
    # hold in both replays (new-request defer, continuation abort, decode
    # protection, hard-error preservation).
    result = subprocess.run(
        [sys.executable, str(ROOT / "tests/check_prefill_alloc_backpressure.py"), str(src)]
    )
    check(
        "prefill-allocation backpressure (defer, continuation abort, decode safety)",
        result.returncode == 0,
    )

    # Patch 71 is profile-independent: one request census must hold in both
    # replays, including the blocked -> retired -> HTTP-drain transition.
    result = subprocess.run(
        [sys.executable, str(ROOT / "tests/check_request_census.py"), str(src)]
    )
    check(
        "shared scheduler request census and outward drain separation",
        result.returncode == 0,
    )

    # Patch 76 is profile-independent: the source-identity contract must hold
    # in both replays (labels only, no key material, session sanitization,
    # default-off gate, event wiring).
    result = subprocess.run(
        [sys.executable, str(ROOT / "tests/check_source_identity.py"), str(src)]
    )
    check(
        "provisioned source identity (labels only, session sanitize, gate)",
        result.returncode == 0,
    )

    # Patch 77 is profile-independent: the cache_snapshot event must hold in
    # both replays (interval gating, counter reconstruction, non-destructive
    # PLE drains, resilience).
    result = subprocess.run(
        [sys.executable, str(ROOT / "tests/check_cache_snapshot.py"), str(src)]
    )
    check(
        "periodic cache-state snapshot event (interval, counters, resilience)",
        result.returncode == 0,
    )

    if "--test-ple-hotset" in sys.argv:
        # Exercise the replayed source before the temporary checkout is removed.
        test = ROOT / "tests/check_ple_hotset_eviction.py"
        env = dict(os.environ, PLE_HOTSET_SRC=str(src / "python/sglang/srt/utils/ple_hotset.py"))
        result = subprocess.run([sys.executable, str(test), "-v"], env=env)
        check("PLE hotset eviction regressions", result.returncode == 0)

    profile = os.environ.get("SGLANG_BACKPORT_PROFILE", "production")
    if "--test-hicache-disk" in sys.argv:
        if profile != "hicache-trial":
            check(
                "--test-hicache-disk replays the trial profile",
                False,
                "set SGLANG_BACKPORT_PROFILE=hicache-trial",
            )
        else:
            # Focused CPU gate for the buffer-only disk lifecycle (patch 66).
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tests/check_hicache_disk.py"),
                    str(src),
                ]
            )
            check(
                "buffer-only disk lifecycle (real file backend, eligibility/ownership)",
                result.returncode == 0,
            )
            # Focused CPU gate for the budgeted write/restore windows (patch 67).
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tests/check_hicache_stream.py"),
                    str(src),
                ]
            )
            check(
                "budgeted write/restore windows (real file backend, budget/faults)",
                result.returncode == 0,
            )
            # Focused CPU gate for the file LRU eviction telemetry (patch 67).
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tests/check_hicache_eviction_metrics.py"),
                    str(src),
                ]
            )
            check(
                "file LRU eviction telemetry (real capped backend, Prometheus route)",
                result.returncode == 0,
            )
            # Focused CPU gate for the stream-ack consumption guard (patch 73).
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tests/check_hicache_ack_guard.py"),
                    str(src),
                ]
            )
            check(
                "stream-ack consumption guard (deferred windows, duplicates, unknown acks)",
                result.returncode == 0,
            )

    check("Dockerfile defaults to the production backport profile",
          arg_default("SGLANG_BACKPORT_PROFILE") == "production")
    for path in ("test/registered/unit/mem_cache/test_hicache_mamba_slot_side_states.py",
                 "python/sglang/srt/mem_cache/pool_host/qsa.py"):
        check(f"{profile} restore selection: {path}",
              (src / path).is_file() == (profile == "hicache-trial"))

    print(f"\n{checks - len(failures)}/{checks} checks passed.")
    if failures:
        print("FAILED:\n  - " + "\n  - ".join(failures))
        return 1
    print("All patch steps apply to the pinned SGLang; invariants intact.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
