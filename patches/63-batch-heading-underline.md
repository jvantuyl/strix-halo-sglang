# 63: Underline scheduler batch headings

The journal underlines `Mixed batch`, `Decode batch`, and `Prefill batch`,
including the forward iteration (e.g. `Mixed batch [42]`) when shown. SGR 4
starts the underline; SGR 24 ends it before the first comma without changing
the foreground color. The remaining fields, the gray idle notice, and
structured events are unchanged.

`SGLANG_QWEN4_STATUS_COLOR=0` keeps the headings plain along with the other
status fields. Run `tests/check_mixed_batch_logging.py` in the patched image
with that variable unset and again with it set to `0` to check both forms.
