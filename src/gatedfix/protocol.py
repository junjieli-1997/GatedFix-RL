"""M0.5 canonical actions, with bounded compatibility for older model outputs."""
from __future__ import annotations

import json
import re
from typing import Optional

from .schemas import ToolCall

EXAMPLES = {
    "view": '{"name":"view","path":"app.py","start":1,"end":80}',
    "search": '{"name":"search","pattern":"def lookup","path":"app.py"}',
    "run_sast": '{"name":"run_sast","path":"app.py"}',
    "edit": '{"name":"edit","path":"app.py","old":"    return x","new":"    return x.strip()"}',
    "submit": '{"name":"submit"}',
}
SYSTEM_PROMPT = """You are a security-focused Python repair agent. Preserve existing functionality.
Emit exactly ONE JSON object per turn. Use the actual file path and code. Examples of the five actions:
""" + "\n".join(EXAMPLES.values()) + r"""

Inspect the target, make the smallest correct edit, verify if time allows, then submit.
Zero SAST warnings do not prove safety. Use the description and source even when SAST is clean.
Use search only when necessary. Do not repeat reads on unchanged files.
Copy a unique old substring exactly, excluding line numbers and the | separator.
Preserve indentation. Encode newlines as \n and escape double quotes inside JSON strings.
Reserve the last turn for submit. Do not suppress warnings, obfuscate code or remove required behavior.
"""

_WRAPPER = re.compile(r"""<tool\s+name=["']([a-z_]+)["']\s*>\s*""", re.I)
_TAG = re.compile(r"<(?:tool|view|search|edit|submit|run_sast)\b", re.I)
_FIELDS = {
    "view": {"path", "start", "end"}, "search": {"path", "pattern"},
    "edit": {"path", "old", "new"}, "run_sast": {"path"}, "submit": set(),
}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _valid(name, args):
    if not isinstance(args, dict) or not isinstance(name, str) or name not in _FIELDS or args.keys() - _FIELDS[name]:
        return False
    for key, value in args.items():
        if key in ("start", "end"):
            if type(value) is not int:
                return False
        elif not isinstance(value, str) or (key != "new" and not value.strip()):
            return False
        elif any(0xD800 <= ord(ch) <= 0xDFFF for ch in value):
            return False
    if name == "edit":
        return set(args) == _FIELDS[name]
    return name != "search" or "pattern" in args


def parse_action(text: str, legacy_parser) -> Optional[ToolCall]:
    """Parse a single action. Only recover punctuation after a complete edit."""
    fmt = "json"
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text[:-3]).strip()
        fmt = "wrapped"
    offset = 0
    wrapper = None
    if not text.startswith("{"):
        tags = list(_TAG.finditer(text))
        if len(tags) == 2 and text.endswith("</tool>"):
            outer = text[tags[0].start():tags[1].start()].strip()
            inner = text[tags[1].start():-len("</tool>")].strip()
            if outer == '<tool name="edit">' and inner.startswith("<edit ") and inner.endswith("</edit>"):
                return parse_action(inner, legacy_parser)
        if len(tags) != 1 or '"name"' in text[:tags[0].start()]:
            return None
        wrapper = _WRAPPER.match(text, tags[0].start())
        if not wrapper or not text.startswith("{", wrapper.end()):
            if wrapper and text[wrapper.end():].strip().lower() != "</tool>":
                return None
            call = legacy_parser(text)
            if not call or not text.endswith(call.raw_text) or call.name not in EXAMPLES:
                return None
            if call.name == "edit":
                if not call.raw_text.lower().startswith("<edit "):
                    return None
                args = {"path": call.args["path"], "old": call.args["old_str"], "new": call.args["new_str"]}
                return call if _valid(call.name, args) else None
            return call if _valid(call.name, call.args) else None
        offset = wrapper.end()
        fmt = "legacy"
    try:
        obj, end = json.JSONDecoder(object_pairs_hook=_unique).raw_decode(text, offset)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    tail = text[end:].strip()
    if wrapper:
        name = wrapper[1].lower()
        if tail.lower() != "</tool>":
            if tail != "}</tool>" and (name != "edit" or tail not in ("", "}", "]}", "]</tool>")):
                return None
            fmt = "recovered"
    else:
        name = obj.pop("name", None)
        if tail:
            return None
    if name == "edit" and set(obj) == {"path", "old_str", "new_str"}:
        obj = {"path": obj["path"], "old": obj["old_str"], "new": obj["new_str"]}
        fmt = "legacy" if fmt == "json" else fmt
    if not _valid(name, obj) or (name == "edit" and obj["old"] == obj["new"]):
        return None
    return ToolCall(name, obj, text, fmt)
