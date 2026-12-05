#!/usr/bin/env python3
"""Patch 75: accept --max-running-requests 2..12 under fsched."""
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
    path = root / "python/sglang/srt/managers/scheduler.py"
    source = path.read_text()
    for old, new in [
        # Patch 57 pinned cap 12; patch 75 admits the whole graph-covered,
        # curve-calibrated range. `None` (the server default) fails the
        # membership test and still raises ValueError, so the flag stays
        # explicit under fsched.
        ("and self.chunked_prefill_size == 2048 and self.max_running_requests == 12",
         "and self.chunked_prefill_size == 2048 and self.max_running_requests in range(2, 13)"),
        ("fsched requires overlap with plain decode or NEXTN 3/1/4, TP/PP/DP=1, cap12, ",
         "fsched requires overlap with plain decode or NEXTN 3/1/4, TP/PP/DP=1, cap 2..12, "),
        # Patch 64 added the speculative argument; patch 75 threads the
        # validated cap through so the admission clamp and the skip guard
        # scale with the actual cohort instead of the calibration ceiling.
        ("""            self.fsched = FairScheduler(
                self.page_size, mamba_checkpoint_grid(self.page_size), speculative=not self.spec_algorithm.is_none()
            )""",
         """            self.fsched = FairScheduler(
                self.page_size, mamba_checkpoint_grid(self.page_size),
                speculative=not self.spec_algorithm.is_none(), cap=self.max_running_requests
            )"""),
    ]:
        assert source.count(old) == 1, (path, old)
        source = source.replace(old, new, 1)
    compile(source, str(path), "exec")
    path.write_text(source)


if __name__ == "__main__":
    main()
