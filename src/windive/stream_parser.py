"""Incremental per-line streaming action parser (DSL + JSONL).

Instead of waiting for the full LLM completion, each newline-delimited action
is parsed and yielded the instant its line arrives over SSE.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Iterator, List, Optional

from .actions import Action, VALID_ACTIONS

_CALL_RE = re.compile(r"^(?:[-*]\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*;?$")


def _parse_json_line(line: str) -> Optional[Action]:
    if not line.startswith("{"):
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    kind = str(obj.get("action") or obj.get("kind") or "").strip().lower()
    if kind not in VALID_ACTIONS:
        return None
    keys_raw = obj.get("keys") or ()
    keys = tuple(str(k) for k in keys_raw) if isinstance(keys_raw, (list, tuple)) else ()
    return Action(
        kind=kind,
        x=int(obj["x"]) if obj.get("x") is not None else None,
        y=int(obj["y"]) if obj.get("y") is not None else None,
        x2=int(obj["x2"]) if obj.get("x2") is not None else None,
        y2=int(obj["y2"]) if obj.get("y2") is not None else None,
        text=str(obj.get("text") or obj.get("value") or obj.get("app") or obj.get("key") or ""),
        keys=keys,
        delta=int(obj.get("delta") or 0),
        ms=int(obj.get("ms") or 0),
        normalized=bool(obj.get("normalized", True)),
        raw=line,
    )


def _split_args(arg_str: str) -> List[object]:
    s = arg_str.strip()
    if not s:
        return []
    try:
        parsed = ast.literal_eval(f"({s},)")
        return list(parsed)
    except Exception:
        # Fallback: bare unquoted string for simple forms like OPEN(notepad)
        return [part.strip().strip("\"'") for part in s.split(",") if part.strip()]


def parse_action_line(raw_line: str) -> Optional[Action]:
    """Parse a single line into an ``Action`` or return None if it's commentary/blank."""
    line = raw_line.strip()
    if not line or line.startswith("#") or line.startswith("```") or line.startswith("//"):
        return None

    js = _parse_json_line(line)
    if js is not None:
        return js

    m = _CALL_RE.match(line)
    if not m:
        return None
    kind = m.group(1).lower()
    if kind not in VALID_ACTIONS:
        return None
    args = _split_args(m.group(2))

    try:
        if kind in ("click", "double_click", "right_click", "move"):
            if len(args) < 2:
                return None
            norm = bool(args[2]) if len(args) >= 3 else True
            return Action(kind=kind, x=int(args[0]), y=int(args[1]), normalized=norm, raw=line)
        if kind == "drag":
            if len(args) < 4:
                return None
            return Action(
                kind="drag",
                x=int(args[0]),
                y=int(args[1]),
                x2=int(args[2]),
                y2=int(args[3]),
                raw=line,
            )
        if kind == "scroll":
            if not args:
                return None
            return Action(kind="scroll", delta=int(args[0]), raw=line)
        if kind == "wait":
            ms = int(args[0]) if args else 200
            return Action(kind="wait", ms=ms, raw=line)
        if kind in ("type", "key", "open", "done", "say"):
            text = str(args[0]) if args else ""
            return Action(kind=kind, text=text, raw=line)
        if kind == "hotkey":
            if len(args) == 1 and "+" in str(args[0]):
                keys = tuple(p.strip() for p in str(args[0]).split("+") if p.strip())
            else:
                keys = tuple(str(a).strip() for a in args if str(a).strip())
            if not keys:
                return None
            return Action(kind="hotkey", keys=keys, raw=line)
    except (TypeError, ValueError):
        return None
    return None


class IncrementalActionParser:
    """Line-buffered streaming parser fed arbitrary SSE text deltas."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> Iterator[Action]:
        if not chunk:
            return
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            act = parse_action_line(line)
            if act is not None:
                yield act

    def flush(self) -> Iterator[Action]:
        if self._buf.strip():
            act = parse_action_line(self._buf)
            self._buf = ""
            if act is not None:
                yield act
        else:
            self._buf = ""
