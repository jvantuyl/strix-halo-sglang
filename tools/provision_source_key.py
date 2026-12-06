#!/usr/bin/env python3
"""Coin one provisioned source API key and append it to the key map.

Patch 76 maps request API keys to labels through a table that stores only
SHA-256 hashes (never the key). This tool is the provisioning side:

    python3 tools/provision_source_key.py droid-kosh /etc/sglang/source-keys.json

The key is generated with secrets.token_urlsafe(32), printed ONCE for the
operator to hand to the client, and only its SHA-256 digest is written to the
map. The digest is never printed (it goes only into the file). Re-run for each
new source (firecrawl, hindsight, hermes, ...); multiple keys per label are
allowed (rotate by adding a new entry, then removing the old one by hand).

The map file is read by the server through SGLANG_SOURCE_KEY_MAP and mounted
read-only into the container (see patches/76-source-identity.md for the exact
docker run -v line). To re-key a client, delete its sha256 entry from the JSON
by hand — this tool never removes or prints existing entries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import sys
from pathlib import Path

LABEL_MAX = 64
_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label", help="source label to provision (e.g. droid-kosh)")
    ap.add_argument("map_file", nargs="?",
                    default="/etc/sglang/source-keys.json",
                    help="key map path (default: %(default)s; the server reads "
                         "the same file via SGLANG_SOURCE_KEY_MAP)")
    ap.add_argument("--key", help="use an operator-supplied key instead of a "
                                  "fresh random one (e.g. re-provisioning)")
    args = ap.parse_args()

    label = _CTRL.sub("", args.label).strip()[:LABEL_MAX]
    if not label:
        ap.error("label is empty after sanitization")
    if label in ("anonymous", "unknown"):
        ap.error(f"label {label!r} is reserved")

    path = Path(args.map_file)
    try:
        entries = json.loads(path.read_text()) if path.exists() else []
    except (OSError, ValueError) as e:
        sys.exit(f"refusing to touch {path}: {e!r}")
    if isinstance(entries, dict):
        entries = entries.get("keys", [])
    if not isinstance(entries, list):
        sys.exit(f"{path} is not a JSON list of {{sha256, label}} entries")

    key = args.key or secrets.token_urlsafe(32)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    for entry in entries:
        if isinstance(entry, dict) and entry.get("sha256") == digest:
            sys.exit(f"that key is already provisioned (label {entry.get('label')!r}); nothing written")

    entries.append({"sha256": digest, "label": label})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2) + "\n")

    print(f"provisioned source label: {label}")
    print(f"key map: {path} ({len(entries)} entries)")
    print()
    print("API key (shown ONCE — hand it to the client, never store it here):")
    print()
    print(f"  {key}")
    print()
    print("The server needs: -e SGLANG_SOURCE_KEY_MAP=<in-container path> and a")
    print("read-only mount of this file. See patches/76-source-identity.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
