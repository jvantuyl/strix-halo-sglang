#!/usr/bin/env python3
"""Live short-prefix parity probe for the opt-in HiCache trial.

This is the real-mode entry point for the M1 fixture. It talks to a running
private trial server (no host port publishing) and checks that the unified
cache's cold and GPU-resident paths reproduce the verified native reference
exactly, before any disk qualification.

Launch the private trial first (see "HiCache trial: short parity" in
docs/RUNNING_QWEN38.md). The server must run the `hicache-trial` image with
`--enable-hierarchical-cache --hicache-host-memory-mode buffer_only
--hicache-storage-backend file --schedule-policy fsched` and real NEXTN
3/1/4, at context 262,144 and the full 524,288-token device KV pool.

    # inside the private trial container, or with a host-reachable URL
    HICACHE_TRIAL_CONTAINER=hicache-m1-pjg0jO \\
        python3 tests/live_hicache_short_parity.py --out parity.json

    # host-reachable alternative
    SGLANG_URL=http://127.0.0.1:18038 python3 tests/live_hicache_short_parity.py

The fixture is fixed: 1,985 IDs from
`random.Random(1771).choices(range(256, 12000), k=1985)`, greedy with
sampling seed 1234, ignore_eos, 24 new tokens. Arms are fresh salt A, fresh
salt B, then A again with the device cache resident. All three must return
the same 24 IDs whose compact JSON SHA-256 is
`d278073d061aee2c8b340da75d11962b12f1894b436c04ee1bf6bd74aab0cdde`,
cold arms report zero cached tokens, and the third reports
`device: 1984, host: 0, storage: 0` with real draft verification. Any
mismatch is printed with the raw IDs and the first differing index; this
script never retries until it passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import urllib.request

URL = os.environ.get("SGLANG_URL", "http://127.0.0.1:18038")
CONTAINER = os.environ.get("HICACHE_TRIAL_CONTAINER", "")
REFERENCE = "d278073d061aee2c8b340da75d11962b12f1894b436c04ee1bf6bd74aab0cdde"
PROMPT_IDS = random.Random(1771).choices(range(256, 12000), k=1985)
PROMPT_SHA256 = hashlib.sha256(
    json.dumps(PROMPT_IDS, separators=(",", ":")).encode()
).hexdigest()


def post(path: str, payload: dict, timeout: int = 120) -> dict:
    body = json.dumps(payload).encode()
    if CONTAINER:
        args = [
            "docker", "exec", "-i", CONTAINER,
            "curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout),
            "-H", "Content-Type: application/json", "--data-binary", "@-",
            URL + path,
        ]
        out = subprocess.check_output(args, input=body, timeout=timeout + 15)
    else:
        request = urllib.request.Request(
            URL + path, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            out = response.read()
    return json.loads(out)


def get(path: str, timeout: int = 15):
    if CONTAINER:
        args = [
            "docker", "exec", CONTAINER,
            "curl", "--noproxy", "*", "-fsS", "--max-time", str(timeout),
            URL + path,
        ]
        return json.loads(subprocess.check_output(args, timeout=timeout + 5))
    with urllib.request.urlopen(URL + path, timeout=timeout) as response:
        return json.loads(response.read())


def request(salt: str, expected_cached: int, label: str, prefix: str):
    payload = {
        "input_ids": PROMPT_IDS,
        "cache_salt": prefix + salt,
        "stream": False,
        "sampling_params": {
            "temperature": 0,
            "sampling_seed": 1234,
            "ignore_eos": True,
            "max_new_tokens": 24,
        },
    }
    started = time.monotonic()
    response = post("/generate", payload)
    meta = response["meta_info"]
    ids = response["output_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    details = meta.get("cached_tokens_details") or {}
    row = {
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "cached_tokens": meta.get("cached_tokens"),
        "cached_tokens_details": details,
        "spec_verify_ct": meta.get("spec_verify_ct"),
        "spec_num_correct_drafts": meta.get("spec_num_correct_drafts"),
        "spec_num_proposed_drafts": meta.get("spec_num_proposed_drafts"),
        "finish_reason": meta.get("finish_reason"),
        "output_ids": ids,
        "output_sha256": digest,
        "label": label,
        "cache_salt": payload["cache_salt"],
        "seconds": round(time.monotonic() - started, 3),
    }
    print(json.dumps(row), flush=True)

    problems = []
    if row["prompt_tokens"] != len(PROMPT_IDS):
        problems.append(f"prompt_tokens={row['prompt_tokens']}")
    if row["completion_tokens"] != len(ids) or len(ids) != 24:
        problems.append(f"completion_tokens={row['completion_tokens']}")
    if row["cached_tokens"] != expected_cached:
        problems.append(f"cached_tokens={row['cached_tokens']} != {expected_cached}")
    if not row["spec_verify_ct"]:
        problems.append("no draft verification")
    if row["finish_reason"] != {"type": "length", "length": 24}:
        problems.append(f"finish_reason={row['finish_reason']}")
    if digest != REFERENCE:
        problems.append(f"output_sha256={digest} != native reference")
    return row, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salt-prefix", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    config = get("/server_info")
    keys = (
        "schedule_policy",
        "speculative_algorithm",
        "speculative_num_steps",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
        "max_total_tokens",
        "context_length",
        "max_running_requests",
        "page_size",
        "enable_hierarchical_cache",
        "hicache_host_memory_mode",
        "hicache_storage_backend",
        "disable_radix_cache",
        "disable_overlap_schedule",
        "kv_cache_dtype",
    )
    server = {key: config.get(key) for key in keys}
    print(json.dumps({"server_info": server}), flush=True)

    problems = []
    expected = {
        "schedule_policy": "fsched",
        "max_total_tokens": 524288,
        "context_length": 262144,
        "max_running_requests": 12,
        "page_size": 64,
        "enable_hierarchical_cache": True,
        "hicache_host_memory_mode": "buffer_only",
        "hicache_storage_backend": "file",
        "disable_radix_cache": False,
        "disable_overlap_schedule": False,
    }
    for key, value in expected.items():
        if server.get(key) != value:
            problems.append(f"server_info {key}={server.get(key)!r} != {value!r}")
    if server.get("speculative_algorithm") not in ("EAGLE", "NEXTN"):
        problems.append(
            f"speculative_algorithm={server.get('speculative_algorithm')!r}"
        )
    if [
        server.get("speculative_num_steps"),
        server.get("speculative_eagle_topk"),
        server.get("speculative_num_draft_tokens"),
    ] != [3, 1, 4]:
        problems.append("NEXTN 3/1/4 not resolved")

    arms = {}
    for salt, label, cached in (
        ("parity-a", "cold_a", 0),
        ("parity-b", "cold_b", 0),
        ("parity-a", "device_a", 1984),
    ):
        row, arm_problems = request(salt, cached, label, args.salt_prefix)
        arms[label] = row
        problems.extend(f"{label}: {p}" for p in arm_problems)

    if arms["device_a"]["cached_tokens_details"].get("device") != 1984:
        problems.append("device_a: cached_tokens_details.device != 1984")
    for label in ("cold_a", "cold_b"):
        details = arms[label]["cached_tokens_details"]
        if any(int(details.get(tier, 0)) for tier in ("device", "host", "storage")):
            problems.append(f"{label}: unexpected cache attribution {details}")

    comparisons = {}
    for left, right in (("cold_a", "cold_b"), ("cold_a", "device_a")):
        comparisons[f"{left}/{right}"] = next(
            (
                index
                for index, (a, b) in enumerate(
                    zip(arms[left]["output_ids"], arms[right]["output_ids"])
                )
                if a != b
            ),
            None,
        )
    print("FIRST DIVERGENCE (zero based, None = identical):", flush=True)
    print(json.dumps(comparisons), flush=True)
    for pair, index in comparisons.items():
        if index is not None:
            left, right = pair.split("/")
            print(
                f"{pair}: index={index} {left}={arms[left]['output_ids'][index]} "
                f"{right}={arms[right]['output_ids'][index]}",
                flush=True,
            )
            print(f"{pair} raw {left}={arms[left]['output_ids']}", flush=True)
            print(f"{pair} raw {right}={arms[right]['output_ids']}", flush=True)
            problems.append(f"{pair} diverges at index {index}")

    result = {
        "fixture": {
            "input_ids": "random.Random(1771).choices(range(256, 12000), k=1985)",
            "prompt_sha256": PROMPT_SHA256,
            "sampling_seed": 1234,
            "temperature": 0,
            "max_new_tokens": 24,
        },
        "reference_sha256": REFERENCE,
        "server_info": server,
        "arms": arms,
        "first_differences": comparisons,
        "problems": problems,
    }
    if args.out:
        with open(args.out, "x") as handle:
            json.dump(result, handle, indent=1)
        print(f"RESULT {args.out}", flush=True)
    if problems:
        print("PARITY FAIL: " + "; ".join(problems), flush=True)
        return 1
    print(
        "PARITY OK: cold/cold/device IDs match the native reference; "
        "cached 0/0/1984",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
