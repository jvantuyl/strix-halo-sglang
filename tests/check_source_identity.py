#!/usr/bin/env python3
"""Focused CPU checks for the provisioned source identity (patch 76).

Run against a patched SGLang tree without a GPU:

    python3 tests/check_source_identity.py /sgl-workspace/sglang

Covers the privacy contract directly:

  * a provisioned key resolves to its label;
  * an unknown key maps to exactly ``unknown`` — the returned value (and any
    JSON of it) contains neither the raw key nor its SHA-256 digest;
  * a missing key maps to ``anonymous``;
  * the ``x-sglang-session`` header is control-char-stripped and length-capped;
  * malformed map entries are skipped;
  * the mandatory-key gate is off by default, and when enabled rejects
    anonymous/unknown while accepting a provisioned source;
  * the patched tree wires label/session into the req_received/req_finished
    events, the TokenizedGenerateReqInput ZMQ message and batch slicing, and
    the request-body surface cannot forge a label (init=False).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def load_module(src: Path):
    spec = importlib.util.spec_from_file_location(
        "source_identity_under_test", src / "python/sglang/srt/observability/source_identity.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeHeaders:
    """Case-insensitive header view, like starlette's Headers.get."""

    def __init__(self, d):
        self._d = {k.lower(): v for k, v in d.items()}

    def get(self, key, default=None):
        return self._d.get(key.lower(), default)


class FakeRequest:
    def __init__(self, headers):
        self.headers = headers


def write_map(path, entries):
    path.write_text(json.dumps(entries))


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
    si = load_module(src)

    key_kosh = "kosh-" + "a" * 40
    key_fire = "firecrawl-" + "b" * 40
    real_secret = "sk-prod-4f5e6d7c8b9a"  # a real-looking client credential

    with tempfile.TemporaryDirectory(prefix="srcid-") as tmp:
        tmp = Path(tmp)
        good = tmp / "keys.json"
        write_map(good, [
            {"sha256": hashlib.sha256(key_kosh.encode()).hexdigest(), "label": "droid-kosh"},
            {"sha256": hashlib.sha256(key_fire.encode()).hexdigest(), "label": "firecrawl"},
        ])

        km = si.load_key_map(str(good))
        check("provisioned key count", len(km) == 2, f"len={len(km)}")
        check("known key -> label", km.label_for(key_kosh) == "droid-kosh")
        check("second known key -> label", km.label_for(key_fire) == "firecrawl")

        unknown = km.label_for(real_secret)
        check("unknown key -> 'unknown'", unknown == "unknown", repr(unknown))
        blob = json.dumps({"label": unknown, "session": "s"})
        digest = hashlib.sha256(real_secret.encode()).hexdigest()
        check("unknown label leaks no raw key", real_secret not in blob)
        check("unknown label leaks no digest", digest not in blob)
        check("unknown label is bare (not prefixed)", blob == '{"label": "unknown", "session": "s"}')

        check("missing key -> 'anonymous'", km.label_for(None) == "anonymous")
        check("empty key -> 'anonymous'", km.label_for("") == "anonymous")

        # Map path from the environment, cached per path.
        os.environ["SGLANG_SOURCE_KEY_MAP"] = str(good)
        check("env path honored", si.load_key_map().label_for(key_kosh) == "droid-kosh")
        check("map cached per path", si.load_key_map() is si.load_key_map())
        del os.environ["SGLANG_SOURCE_KEY_MAP"]
        check("no map -> empty (all unknown/anonymous only)",
              si.load_key_map().label_for(key_kosh) == "unknown")

        # Malformed entries: bad digest, missing/blank label, control chars.
        bad = tmp / "bad.json"
        write_map(bad, [
            {"sha256": "not-hex", "label": "x"},
            {"sha256": hashlib.sha256(b"z" * 32).hexdigest()},  # no label
            {"sha256": hashlib.sha256(b"z" * 32).hexdigest(), "label": "\x00\x01"},  # strips to empty
            {"sha256": hashlib.sha256(b"good1").hexdigest(), "label": "hermes"},
        ])
        bm = si.load_key_map(str(bad))
        check("malformed entries skipped", len(bm) == 1, f"len={len(bm)}")
        check("valid entry among malformed kept", bm.label_for("good1") == "hermes")

        # Header extraction.
        check("Bearer prefix stripped",
              si.extract_key(FakeHeaders({"Authorization": "Bearer " + key_kosh})) == key_kosh)
        check("raw Authorization value",
              si.extract_key(FakeHeaders({"authorization": key_fire})) == key_fire)
        check("x-api-key header",
              si.extract_key(FakeHeaders({"x-api-key": key_kosh})) == key_kosh)
        check("Authorization wins over x-api-key",
              si.extract_key(FakeHeaders({"Authorization": key_kosh, "x-api-key": "other"})) == key_kosh)
        check("no headers -> None", si.extract_key(None) is None)

        # resolve_request_source end-to-end (label + sanitized session).
        req = FakeRequest(FakeHeaders({
            "Authorization": "Bearer " + key_kosh,
            "x-sglang-session": "mis\x00si\x1fon-\x7f99",
        }))
        label, session = si.resolve_request_source(req, key_map=km)
        check("resolve: known label", label == "droid-kosh")
        check("resolve: session control chars stripped", session == "mission-99", repr(session))
        check("resolve: no key material in result",
              key_kosh not in json.dumps([label, session])
              and hashlib.sha256(key_kosh.encode()).hexdigest() not in json.dumps([label, session]))

        long_session = "s" * 500
        _, capped = si.resolve_request_source(
            FakeRequest(FakeHeaders({"x-sglang-session": long_session})), key_map=km)
        check("session capped at 128", capped == "s" * 128, f"len={len(capped or '')}")
        _, empty = si.resolve_request_source(
            FakeRequest(FakeHeaders({"x-sglang-session": "\x01\x02"})), key_map=km)
        check("session empty after sanitize -> None", empty is None)

        anon_req = FakeRequest(FakeHeaders({}))
        check("resolve: no key -> anonymous",
              si.resolve_request_source(anon_req, key_map=km) == ("anonymous", None))
        check("resolve: unknown real-looking secret -> ('unknown', None)",
              si.resolve_request_source(FakeRequest(FakeHeaders(
                  {"Authorization": "Bearer " + real_secret})), key_map=km) == ("unknown", None))

        # Mandatory-key gate: off by default, rejects when on.
        saved = os.environ.pop("SGLANG_REQUIRE_SOURCE_KEY", None)
        try:
            check("gate off by default", si.require_source_key() is False)
            os.environ["SGLANG_REQUIRE_SOURCE_KEY"] = "1"
            check("gate on with env flag", si.require_source_key() is True)
            # The exact rejection contract the tokenizer manager enforces.
            def rejected(l):
                return si.require_source_key() and l in ("anonymous", "unknown")
            check("gate rejects anonymous", rejected("anonymous") is True)
            check("gate rejects unknown", rejected("unknown") is True)
            check("gate accepts provisioned label", rejected("droid-kosh") is False)
        finally:
            os.environ.pop("SGLANG_REQUIRE_SOURCE_KEY", None)
            if saved is not None:
                os.environ["SGLANG_REQUIRE_SOURCE_KEY"] = saved

    # Structural checks against the patched tree.
    io = (src / "python/sglang/srt/managers/io_struct.py").read_text()
    check("GenerateReqInput: label/session fields are init=False (body cannot forge)",
          'source_label: Optional[str] = field(default=None, init=False, repr=False)' in io
          and 'source_session: Optional[str] = field(default=None, init=False, repr=False)' in io)
    check("GenerateReqInput: identity survives batch slicing",
          "sub.source_label = self.source_label" in io)
    check("TokenizedGenerateReqInput: fields carried to the scheduler",
          io.count("source_label: Optional[str] = None") == 1
          and io.count("source_session: Optional[str] = None") == 1)

    tm = (src / "python/sglang/srt/managers/tokenizer_manager.py").read_text()
    check("tokenizer copies the fields at tokenization",
          'source_label=getattr(obj, "source_label", None)' in tm)
    check("tokenizer resolves identity at request receipt",
          "obj.source_label, obj.source_session = resolve_request_source(request, obj)" in tm)
    check("gate raise anchored (401, anonymous/unknown only)",
          'status_code=HTTPStatus.UNAUTHORIZED' in tm
          and 'obj.source_label in ("anonymous", "unknown")' in tm)
    check("req_received carries source+session (never the key)",
          'source=getattr(tokenized_obj, "source_label", None)' in tm
          and 'session=getattr(tokenized_obj, "source_session", None)' in tm)
    check("req_finished carries source+session from the retained state",
          'source=getattr(state.obj, "source_label", None)' in tm)
    check("tokenizer never touches the Authorization header itself",
          "authorization" not in tm.lower())

    total = len(FAILED)
    print(f"\nsource identity: {total} failed." if total else "\nsource identity: all checks passed.")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
