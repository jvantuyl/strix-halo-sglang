#!/usr/bin/env python3
"""Patch 63: underline only the leading scheduler batch heading."""

import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
    path = root / "python/sglang/srt/managers/scheduler_components/metrics_reporter.py"
    source = path.read_text()
    anchor = r'    _CLR_END = "\033[0m"'
    assert source.count(anchor) == 1 and "_BATCH_UL" not in source, "patch 51 styling block moved or patch 63 already applied"
    source = source.replace(anchor, anchor + r'''

_BATCH_UL, _BATCH_UL_END = ("\033[4m", "\033[24m") if _CLR_END else ("", "")''')
    for kind in ("Mixed", "Decode", "Prefill"):
        heading = kind + " batch{iter_msg}"
        old = 'f"' + heading + ', '
        assert source.count(old) == 1, f"{kind} heading moved"
        source = source.replace(old, 'f"{_BATCH_UL}' + heading + '{_BATCH_UL_END}, ')
    path.write_text(source)
    print("patch 63: underline mixed, decode and prefill journal headings")


if __name__ == "__main__":
    main()
