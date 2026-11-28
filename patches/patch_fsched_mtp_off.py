#!/usr/bin/env python3
"""Patch 64: allow the native single-token path as well as NEXTN 3/1/4."""
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
    path = root / "python/sglang/srt/managers/scheduler.py"
    source = path.read_text()
    for old, new in [
        ("""and not self.prefill_decode_interval and self.spec_algorithm.is_eagle()
                and get_spec().speculative_num_steps == 3 and get_spec().speculative_eagle_topk == 1
                and get_spec().speculative_num_draft_tokens == 4""",
         """and not self.prefill_decode_interval
                and (self.spec_algorithm.is_none() or (
                    self.spec_algorithm.is_eagle() and get_spec().speculative_num_steps == 3
                    and get_spec().speculative_eagle_topk == 1 and get_spec().speculative_num_draft_tokens == 4
                ))"""),
        ("fsched requires overlap NEXTN 3/1/4,", "fsched requires overlap with plain decode or NEXTN 3/1/4,"),
        ("self.fsched = FairScheduler(self.page_size, mamba_checkpoint_grid(self.page_size))",
         """self.fsched = FairScheduler(
                self.page_size, mamba_checkpoint_grid(self.page_size), speculative=not self.spec_algorithm.is_none()
            )"""),
    ]:
        assert source.count(old) == 1, (path, old)
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


if __name__ == "__main__":
    main()
