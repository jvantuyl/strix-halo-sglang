#!/usr/bin/env python3
"""CPU boundary checks for the opt-in HiCache wiring in start-qwen38.sh.

The real launcher runs with stubbed ``docker`` and ``findmnt`` binaries, so no
container, GPU, mount or service is touched:

* default/off leaves the serving command, mounts and environment unchanged and
  never probes the filesystem;
* the explicit opt-in accepts only the dedicated ext4 store mount and adds the
  audited buffer-only flags, the 512 MiB staging cap and the approved file-store
  limits;
* a missing store, wrong filesystem type, root/home filesystem, read-only
  mount, store outside the mount, store equal to the mount root, a store on a
  nested foreign or same-device bind mount, a non-writable store or a non-0/1
  switch fails closed before Docker is invoked and never creates the store.
"""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "start-qwen38.sh"

DOCKER_STUB = """#!/bin/sh
{
    echo "== docker $1"
    for arg in "$@"; do printf '%s\\n' "$arg"; done
} >> "$STUB_DOCKER_LOG"
case "$1" in
    ps|run|logs|rm) exit 0 ;;
esac
exit 0
"""

FINDMNT_STUB = """#!/bin/sh
echo "$*" >> "$STUB_FINDMNT_LOG"
field=
target=
while [ $# -gt 0 ]; do
    case "$1" in
        -o) field="$2"; shift 2 ;;
        -T) target="$2"; shift 2 ;;
        *) shift ;;
    esac
done
fstype="${STUB_FSTYPE:-ext4}"
mount_target="${STUB_TARGET:-$target}"
source="${STUB_SOURCE:-$target}"
# A normal store child reports the approved mount as its nearest mount; the
# STUB_STORE_* knobs model a nested mount or bind mount instead.
if [ -n "${STUB_STORE_PATH:-}" ] && [ "$target" = "$STUB_STORE_PATH" ]; then
    fstype="${STUB_STORE_FSTYPE:-$fstype}"
    mount_target="${STUB_STORE_TARGET:-${STUB_MOUNT_PATH:-$mount_target}}"
    source="${STUB_STORE_SOURCE:-${STUB_MOUNT_SOURCE:-$source}}"
fi
case "$field" in
    FSTYPE) printf '%s\\n' "$fstype" ;;
    TARGET) printf '%s\\n' "$mount_target" ;;
    SOURCE) printf '%s\\n' "$source" ;;
    OPTIONS) printf '%s\\n' "${STUB_OPTIONS:-rw,relatime}" ;;
esac
exit 0
"""


def docker_calls(text: str) -> list[list[str]]:
    calls: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("== docker "):
            calls.append([])
        elif calls:
            calls[-1].append(line)
    return calls


class LauncherBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="hicache-launcher-")
        cls.tmp = Path(cls._tmp.name)
        cls.bin = cls.tmp / "bin"
        cls.bin.mkdir()
        for name, body in (("docker", DOCKER_STUB), ("findmnt", FINDMNT_STUB)):
            path = cls.bin / name
            path.write_text(body)
            path.chmod(0o755)
        cls.model = cls.tmp / "model"
        cls.ple = cls.tmp / "ple"
        cls.hf = cls.tmp / "hf"
        cls.tunable = cls.tmp / "tunable"
        cls.sglcache = cls.tmp / "sglcache"
        for path in (cls.model, cls.ple, cls.hf, cls.tunable, cls.sglcache):
            path.mkdir()
        cls.mount = cls.tmp / "mnt"
        cls.mount.mkdir()
        cls.store = cls.mount / "data"
        cls.store.mkdir()
        cls.outside = cls.tmp / "outside-store"
        cls.outside.mkdir()
        cls.docker_log = cls.tmp / "docker.log"
        cls.findmnt_log = cls.tmp / "findmnt.log"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def environment(self, **overrides: str) -> dict[str, str]:
        env = os.environ.copy()
        for key in (
            "QWEN38_HICACHE_ENABLE",
            "STUB_FSTYPE",
            "STUB_TARGET",
            "STUB_SOURCE",
            "STUB_OPTIONS",
            "STUB_STORE_PATH",
            "STUB_STORE_FSTYPE",
            "STUB_STORE_TARGET",
            "STUB_STORE_SOURCE",
            "STUB_MOUNT_PATH",
            "STUB_MOUNT_SOURCE",
        ):
            env.pop(key, None)
        env.update(
            {
                "PATH": f"{self.bin}{os.pathsep}{env['PATH']}",
                "STUB_DOCKER_LOG": str(self.docker_log),
                "STUB_FINDMNT_LOG": str(self.findmnt_log),
                "STUB_STORE_PATH": str(self.store),
                "STUB_MOUNT_PATH": str(self.mount),
                "STUB_MOUNT_SOURCE": str(self.mount),
                "MODEL_DIR": str(self.model),
                "PLE_DIR": str(self.ple),
                "HF_CACHE": str(self.hf),
                "TUNABLE_DIR": str(self.tunable),
                "SGL_CACHE_DIR": str(self.sglcache),
                "MOE_CONFIG_DIR": "",
                "QWEN38_CHAT_TEMPLATE": "",
                "QWEN38_PRESHARDED_DIR": "",
                "QWEN38_REASONING_EFFORT": "",
                "QWEN38_SYSTEM_PROMPT": "",
                "QWEN38_STRICT_THINKING": "0",
                "SGLANG_DOCKER_ARGS": "",
                "QWEN38_HICACHE_MOUNT": str(self.mount),
                "QWEN38_HICACHE_STORE": str(self.store),
            }
        )
        env.update(overrides)
        return env

    def run_launcher(self, **overrides: str):
        self.docker_log.write_text("")
        self.findmnt_log.write_text("")
        result = subprocess.run(
            ["bash", str(LAUNCHER)],
            cwd=ROOT,
            env=self.environment(**overrides),
            capture_output=True,
            text=True,
            timeout=120,
        )
        return (
            result,
            docker_calls(self.docker_log.read_text()),
            self.findmnt_log.read_text(),
        )

    def run_args(self, calls: list[list[str]]) -> list[str]:
        for call in calls:
            if call and call[0] == "run":
                return call
        self.fail(f"launcher did not invoke docker run: {calls!r}")

    def assert_pair(self, args: list[str], flag: str, value: str) -> None:
        indices = [i for i, arg in enumerate(args) if arg == flag]
        self.assertTrue(indices, f"missing {flag} in {args!r}")
        self.assertTrue(
            any(i + 1 < len(args) and args[i + 1] == value for i in indices),
            f"{flag} does not take {value!r} in {args!r}",
        )

    def test_default_off_is_unchanged(self) -> None:
        for value in (None, "0"):
            overrides = {} if value is None else {"QWEN38_HICACHE_ENABLE": value}
            result, calls, findmnt = self.run_launcher(**overrides)
            args = self.run_args(calls)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(findmnt, "", "findmnt must not run when HiCache is off")
            self.assertNotIn("--enable-hierarchical-cache", args)
            self.assertNotIn("--hicache-storage-backend", args)
            self.assertFalse(any("SGLANG_HICACHE_" in arg for arg in args), args)
            self.assertFalse(any(arg.endswith(":/storage") for arg in args), args)
            # Unrelated defaults survive the wiring.
            self.assert_pair(args, "--context-length", "131072")
            self.assert_pair(args, "--max-total-tokens", "262144")

    def test_opt_in_adds_exact_shape_and_limits(self) -> None:
        result, calls, findmnt = self.run_launcher(QWEN38_HICACHE_ENABLE="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(self.mount), findmnt)
        args = self.run_args(calls)
        self.assertIn(f"{self.store}:/storage", args)
        self.assertIn("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/storage", args)
        self.assertIn("SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=9663676416", args)
        self.assertIn("SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE=536870912", args)
        self.assertIn("SGLANG_HICACHE_FILE_BACKEND_EVICTION_RATIO=0.9", args)
        self.assertIn("SGLANG_HICACHE_STAGING_BUDGET_BYTES=536870912", args)
        self.assertIn("--enable-hierarchical-cache", args)
        self.assert_pair(args, "--hicache-host-memory-mode", "buffer_only")
        self.assert_pair(args, "--hicache-storage-backend", "file")
        self.assert_pair(args, "--hicache-write-policy", "write_through")
        self.assert_pair(args, "--hicache-size", "0")
        self.assert_pair(args, "--hicache-ratio", "0.003")
        self.assertIn("--enable-metrics", args)
        # The production serving flags are not rewritten by the opt-in.
        self.assert_pair(args, "--context-length", "131072")
        self.assert_pair(args, "--max-total-tokens", "262144")
        self.assertFalse(any("QWEN38_EXTRA_ARGS" in arg for arg in args), args)

    def assert_fails(self, needle: str, **overrides: str) -> None:
        result, calls, _ = self.run_launcher(**overrides)
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn(needle, result.stderr)
        self.assertEqual(calls, [], "docker must not run when the guard refuses")

    def test_missing_store_fails_closed(self) -> None:
        missing = self.mount / "absent"
        self.assert_fails(
            "missing store",
            QWEN38_HICACHE_ENABLE="1",
            QWEN38_HICACHE_STORE=str(missing),
        )
        self.assertFalse(missing.exists(), "the launcher must not create the store")

    def test_missing_mount_fails_closed(self) -> None:
        self.assert_fails(
            "missing mount point",
            QWEN38_HICACHE_ENABLE="1",
            QWEN38_HICACHE_MOUNT=str(self.tmp / "absent-mount"),
        )

    def test_wrong_filesystem_fails_closed(self) -> None:
        self.assert_fails(
            "not an ext4 mount",
            QWEN38_HICACHE_ENABLE="1",
            STUB_FSTYPE="xfs",
        )

    def test_plain_directory_is_not_its_own_mount(self) -> None:
        self.assert_fails(
            "not its own mount point",
            QWEN38_HICACHE_ENABLE="1",
            STUB_TARGET=os.path.realpath(str(self.tmp)),
        )

    def test_root_filesystem_fails_closed(self) -> None:
        self.assert_fails(
            "root filesystem",
            QWEN38_HICACHE_ENABLE="1",
            QWEN38_HICACHE_MOUNT="/",
            STUB_TARGET="/",
        )

    def test_home_filesystem_fails_closed(self) -> None:
        home = os.path.realpath(os.path.expanduser("~"))
        self.assert_fails(
            "same filesystem as $HOME",
            QWEN38_HICACHE_ENABLE="1",
            QWEN38_HICACHE_MOUNT=home,
            STUB_TARGET=home,
        )

    def test_bind_mount_of_home_fails_closed(self) -> None:
        self.assert_fails(
            "shares $HOME's backing device",
            QWEN38_HICACHE_ENABLE="1",
            STUB_SOURCE="/dev/mapper/vg00-home",
        )

    def test_read_only_mount_fails_closed(self) -> None:
        self.assert_fails(
            "read-only",
            QWEN38_HICACHE_ENABLE="1",
            STUB_OPTIONS="rw,nosuid,ro",
        )

    def test_store_outside_mount_fails_closed(self) -> None:
        self.assert_fails(
            "outside the dedicated mount",
            QWEN38_HICACHE_ENABLE="1",
            QWEN38_HICACHE_STORE=str(self.outside),
        )

    def test_store_equal_to_mount_fails_closed(self) -> None:
        # The bind must be the private data child, never the mount root.
        self.assert_fails(
            "strict child",
            QWEN38_HICACHE_ENABLE="1",
            QWEN38_HICACHE_STORE=str(self.mount),
        )

    def test_nested_foreign_mount_fails_closed(self) -> None:
        # A different filesystem mounted at the store path stays under the
        # approved parent by path, so the store's own nearest mount is checked.
        self.assert_fails(
            "nested mount",
            QWEN38_HICACHE_ENABLE="1",
            STUB_STORE_TARGET=str(self.store),
            STUB_STORE_FSTYPE="tmpfs",
            STUB_STORE_SOURCE="tmpfs",
        )

    def test_nested_same_device_bind_mount_fails_closed(self) -> None:
        # A bind mount of the same ext4 device is still a nested mount, not the
        # validated dedicated mount, so it must not be bound at /storage.
        self.assert_fails(
            "nested mount",
            QWEN38_HICACHE_ENABLE="1",
            STUB_STORE_TARGET=str(self.store),
            STUB_STORE_FSTYPE="ext4",
            STUB_STORE_SOURCE=str(self.mount),
        )

    def test_unwritable_store_fails_closed(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("root bypasses the mode check")
        original = stat.S_IMODE(self.store.stat().st_mode)
        try:
            self.store.chmod(0o500)
            self.assert_fails(
                "not writable",
                QWEN38_HICACHE_ENABLE="1",
            )
        finally:
            self.store.chmod(original)

    def test_invalid_switch_fails_closed(self) -> None:
        for value in ("true", "2", "-1"):
            self.assert_fails(
                "must be 0 or 1",
                QWEN38_HICACHE_ENABLE=value,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
