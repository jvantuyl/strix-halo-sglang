#!/usr/bin/env python3
"""Patch 76: request source identity via provisioned API keys.

Clients authenticate with a per-source API key sent in the Authorization
header (``Bearer <key>`` or the raw value) or ``x-api-key``. The server maps
the key to a provisioned label through a JSON table that stores only SHA-256
hashes (SGLANG_SOURCE_KEY_MAP); the raw key value and its hash never appear
in logs, events, errors or responses. Unknown keys map to ``unknown`` (label
only), missing keys to ``anonymous``. The client-chosen, non-secret
``x-sglang-session`` header passes through as a sanitized, length-capped
string. SGLANG_REQUIRE_SOURCE_KEY=1 (default off) rejects anonymous/unknown
sources with 401. See patches/76-source-identity.md.
"""

import sys
from pathlib import Path


def patch(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:120])
    return text.replace(old, new)


MODULE_SRC = '''"""gfx1151 patch 76: request source identity from provisioned API keys.

The raw key value — and even its hash — must never surface anywhere: a client
with real credentials that accidentally hits this endpoint must not leak its
secret into our telemetry, and hashing raises tampering resistance. Only the
mapped label and a sanitized session string travel on. See
patches/76-source-identity.md.
"""

import hashlib
import json
import logging
import os
import re

logger = logging.getLogger(__name__)

ANONYMOUS = "anonymous"
UNKNOWN = "unknown"

MAX_LABEL = 64
MAX_SESSION = 128
_CTRL_CHARS = re.compile("[\\x00-\\x1f\\x7f-\\x9f]")


def sanitize(value, cap):
    """Control-char-stripped, length-capped copy of ``value`` (None if empty)."""
    if not value:
        return None
    text = _CTRL_CHARS.sub("", str(value))[:cap]
    return text or None


class SourceKeyMap:
    """SHA-256(key) hex -> provisioned label. Holds no key material."""

    def __init__(self, entries):
        self._by_hash = {}
        for entry in entries or []:
            try:
                digest = str(entry.get("sha256", "")).strip().lower()
                label = sanitize(entry.get("label"), MAX_LABEL)
            except AttributeError:
                logger.warning("source key map: skipping non-object entry")
                continue
            if re.fullmatch(r"[0-9a-f]{64}", digest) and label:
                self._by_hash[digest] = label
            else:
                # Log the (already sanitized) label only; never the digest.
                logger.warning(
                    "source key map: skipping malformed entry (label=%r)", label
                )

    def label_for(self, key):
        """Label for a raw key: provisioned label, ``unknown``, or ``anonymous``.

        The digest stays local to this frame; only the label is returned.
        """
        if not key:
            return ANONYMOUS
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self._by_hash.get(digest, UNKNOWN)

    def __len__(self):
        return len(self._by_hash)


_map_cache = {}


def load_key_map(path=None):
    """Load (and cache) the key map at ``path`` / SGLANG_SOURCE_KEY_MAP."""
    path = path or os.environ.get("SGLANG_SOURCE_KEY_MAP", "")
    if not path:
        return _map_cache.setdefault("", SourceKeyMap([]))
    cached = _map_cache.get(path)
    if cached is not None:
        return cached
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception as e:  # unreadable/absent map: no provisioned sources
        logger.warning("source key map %s not loaded: %r", path, e)
        data = []
    if isinstance(data, dict):
        data = data.get("keys", [])
    key_map = _map_cache[path] = SourceKeyMap(data)
    logger.info("source key map: %d provisioned label(s) from %s", len(key_map), path)
    return key_map


def require_source_key(flag=None):
    """SGLANG_REQUIRE_SOURCE_KEY gate (default off)."""
    if flag is None:
        flag = os.environ.get("SGLANG_REQUIRE_SOURCE_KEY", "0")
    return str(flag).lower() in ("1", "true", "yes", "on")


def extract_key(headers, obj=None):
    """Raw key from Authorization (Bearer prefix stripped) / x-api-key.

    A ``api_key`` attribute on the request object is honoured if a caller set
    one; at this pin the parsed request bodies carry no such field, so headers
    are the only real source.
    """
    get = headers.get if headers is not None else None
    auth = get("authorization") if get else None
    if isinstance(auth, str) and auth.strip():
        value = auth.strip()
        return value[7:].strip() if value[:7].lower() == "bearer " else value
    alt = get("x-api-key") if get else None
    if isinstance(alt, str) and alt.strip():
        return alt.strip()
    body = getattr(obj, "api_key", None)
    return body.strip() if isinstance(body, str) else None


def resolve_request_source(request, obj=None, key_map=None):
    """(source_label, sanitized_session) for one incoming request.

    The key value and its hash never leave this frame.
    """
    headers = getattr(request, "headers", None)
    key = extract_key(headers, obj)
    if key_map is None:
        key_map = load_key_map()
    label = key_map.label_for(key)
    raw_session = headers.get("x-sglang-session") if headers is not None else None
    return label, sanitize(raw_session, MAX_SESSION)
'''


def patch_io_struct(root: Path) -> None:
    path = root / "python/sglang/srt/managers/io_struct.py"
    text = path.read_text()
    assert "source_label" not in text, "patch 76 already applied to io_struct"

    # GenerateReqInput (dataclass): server-set only — init=False so a request
    # body can never forge a label.
    text = patch(
        text,
        "    priority: Optional[int] = None\n"
        "    fsched_weight: float = 1.0\n"
        "    prefill_heartbeat: bool = field(default=False, init=False, repr=False)\n",
        "    priority: Optional[int] = None\n"
        "    fsched_weight: float = 1.0\n"
        "    # gfx1151 patch 76: server-set source identity. init=False: never\n"
        "    # accepted from a request body; set by the tokenizer manager after\n"
        "    # resolving the provisioned-key label. Never the raw key or hash.\n"
        "    source_label: Optional[str] = field(default=None, init=False, repr=False)\n"
        "    source_session: Optional[str] = field(default=None, init=False, repr=False)\n"
        "    prefill_heartbeat: bool = field(default=False, init=False, repr=False)\n",
    )
    # Batch slicing (__getitem__): the identity survives per-item sub-objects
    # (constructed with init=False fields, so it is copied after construction).
    text = patch(
        text,
        "            received_time=self.received_time,\n"
        "            multi_item_delimiter_indices=(\n"
        "                self.multi_item_delimiter_indices[i]\n"
        "                if self.multi_item_delimiter_indices is not None\n"
        "                else None\n"
        "            ),\n"
        "        )\n",
        "            received_time=self.received_time,\n"
        "            multi_item_delimiter_indices=(\n"
        "                self.multi_item_delimiter_indices[i]\n"
        "                if self.multi_item_delimiter_indices is not None\n"
        "                else None\n"
        "            ),\n"
        "        )\n"
        "        # gfx1151 patch 76: server-set identity survives batch slicing.\n"
        "        sub.source_label = self.source_label\n"
        "        sub.source_session = self.source_session\n",
    )
    # TokenizedGenerateReqInput (msgspec.Struct): carries the label/session to
    # the scheduler over ZMQ (same-field precedent: fsched_weight, patch 57).
    text = patch(
        text,
        "    fsched_weight: float = 1.0\n"
        "    # Extra cache key for caller-defined request classification.\n"
        "    extra_key: Optional[str] = None\n",
        "    fsched_weight: float = 1.0\n"
        "    # gfx1151 patch 76: provisioned source identity label and sanitized\n"
        "    # session string, copied from GenerateReqInput at tokenization.\n"
        "    source_label: Optional[str] = None\n"
        "    source_session: Optional[str] = None\n"
        "    # Extra cache key for caller-defined request classification.\n"
        "    extra_key: Optional[str] = None\n",
    )
    path.write_text(text)
    print("patched", path)


def patch_tokenizer(root: Path) -> None:
    path = root / "python/sglang/srt/managers/tokenizer_manager.py"
    text = path.read_text()
    assert "resolve_request_source" not in text, "patch 76 already applied to tokenizer_manager"

    text = patch(
        text,
        "from sglang.srt.observability.event_stream import get_publisher as get_event_publisher\n",
        "from sglang.srt.observability.event_stream import get_publisher as get_event_publisher\n"
        "from sglang.srt.observability.source_identity import require_source_key\n"
        "from sglang.srt.observability.source_identity import resolve_request_source\n",
    )

    # generate_request: resolve the label right where x-sglang-priority is read.
    text = patch(
        text,
        "        if isinstance(obj, GenerateReqInput) and get_schedule().schedule_policy == \"fsched\":\n"
        "            from sglang.srt.managers.fsched import header_weight\n"
        "            headers = getattr(request, \"headers\", None)\n"
        "            obj.fsched_weight = header_weight(headers.getlist(\"x-sglang-priority\") if headers else [])\n",
        "        if isinstance(obj, GenerateReqInput) and get_schedule().schedule_policy == \"fsched\":\n"
        "            from sglang.srt.managers.fsched import header_weight\n"
        "            headers = getattr(request, \"headers\", None)\n"
        "            obj.fsched_weight = header_weight(headers.getlist(\"x-sglang-priority\") if headers else [])\n"
        "        # gfx1151 patch 76: provisioned source identity. The raw key and\n"
        "        # its hash never leave resolve_request_source's frame; only the\n"
        "        # mapped label and the sanitized session string travel on.\n"
        "        if isinstance(obj, GenerateReqInput):\n"
        "            obj.source_label, obj.source_session = resolve_request_source(request, obj)\n"
        "            if require_source_key() and obj.source_label in (\"anonymous\", \"unknown\"):\n"
        "                raise fastapi.HTTPException(\n"
        "                    status_code=HTTPStatus.UNAUTHORIZED,\n"
        "                    detail=\"This server requires a provisioned source API key.\",\n"
        "                )\n",
    )

    # TokenizedGenerateReqInput construction: copy the fields through.
    text = patch(
        text,
        "                fsched_weight=obj.fsched_weight,\n"
        "                prefill_heartbeat=obj.prefill_heartbeat,\n",
        "                fsched_weight=obj.fsched_weight,\n"
        "                source_label=getattr(obj, \"source_label\", None),  # gfx1151 patch 76\n"
        "                source_session=getattr(obj, \"source_session\", None),\n"
        "                prefill_heartbeat=obj.prefill_heartbeat,\n",
    )

    # req_received event: carry the label/session (label only, never the key).
    text = patch(
        text,
        "            get_event_publisher(\"api\").emit(  # gfx1151 patch 35\n"
        "                \"req_received\", rid=str(tokenized_obj.rid)[:8],\n"
        "                **{\"in\": len(getattr(tokenized_obj, \"input_ids\", None) or ())},\n"
        "                stream=bool(getattr(tokenized_obj, \"stream\", False)))\n",
        "            get_event_publisher(\"api\").emit(  # gfx1151 patch 35\n"
        "                \"req_received\", rid=str(tokenized_obj.rid)[:8],\n"
        "                **{\"in\": len(getattr(tokenized_obj, \"input_ids\", None) or ())},\n"
        "                stream=bool(getattr(tokenized_obj, \"stream\", False)),\n"
        "                source=getattr(tokenized_obj, \"source_label\", None),  # patch 76\n"
        "                session=getattr(tokenized_obj, \"source_session\", None))\n",
    )

    # req_finished event: same fields from the retained per-request state.
    text = patch(
        text,
        "                     accept_len=meta_info.get(\"spec_accept_length\"))\n",
        "                     accept_len=meta_info.get(\"spec_accept_length\"),\n"
        "                     source=getattr(state.obj, \"source_label\", None),   # patch 76\n"
        "                     session=getattr(state.obj, \"source_session\", None))\n",
    )
    path.write_text(text)
    print("patched", path)


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/sgl-workspace/sglang")
    module = root / "python/sglang/srt/observability/source_identity.py"
    assert not module.exists(), f"{module} exists"
    module.write_text(MODULE_SRC)
    print("wrote", module)
    patch_io_struct(root)
    patch_tokenizer(root)


if __name__ == "__main__":
    sys.exit(main())
