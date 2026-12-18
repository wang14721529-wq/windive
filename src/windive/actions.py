"""Action schema, coordinate normalization, and safety guardrails."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Normalized coordinate grid (0..1000 in both axes), independent of display DPI.
NORM_SCALE = 1000.0

VALID_ACTIONS = {
    "click",
    "double_click",
    "right_click",
    "move",
    "drag",
    "scroll",
    "type",
    "key",
    "hotkey",
    "open",
    "wait",
    "done",
    "say",
}

SENSITIVE_PATTERNS = (
    re.compile(r"\b(rm\s+-rf|del\s+/[fq]|format\s+[a-z]:|shutdown|diskpart)\b", re.I),
    re.compile(r"\b(pay|checkout|purchase|transfer\s+money|wire\s+transfer|confirm\s+order)\b", re.I),
    re.compile(r"(付款|支付|转账|确认下单|删除全部|格式化)"),
)

SENSITIVE_HOTKEYS = {
    ("alt", "f4"),
    ("ctrl", "alt", "delete"),
    ("win", "l"),
}


@dataclass(frozen=True)
class Action:
    """Single executable desktop action emitted by the vision model or local verb."""

    kind: str
    x: Optional[int] = None
    y: Optional[int] = None
    x2: Optional[int] = None
    y2: Optional[int] = None
    text: str = ""
    keys: Tuple[str, ...] = ()
    delta: int = 0
    ms: int = 0
    normalized: bool = True
    raw: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"kind": self.kind, "normalized": self.normalized}
        if self.x is not None:
            d["x"] = self.x
        if self.y is not None:
            d["y"] = self.y
        if self.x2 is not None:
            d["x2"] = self.x2
        if self.y2 is not None:
            d["y2"] = self.y2
        if self.text:
            d["text"] = self.text
        if self.keys:
            d["keys"] = list(self.keys)
        if self.delta:
            d["delta"] = self.delta
        if self.ms:
            d["ms"] = self.ms
        return d


def norm_to_pixel(
    x: int,
    y: int,
    screen_w: int,
    screen_h: int,
    normalized: bool = True,
) -> Tuple[int, int]:
    """Map normalized [0..1000] coordinates (or raw pixels) onto physical screen pixels."""
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError(f"invalid screen size: {screen_w}x{screen_h}")
    if normalized:
        px = int(round(max(0.0, min(NORM_SCALE, float(x))) / NORM_SCALE * (screen_w - 1)))
        py = int(round(max(0.0, min(NORM_SCALE, float(y))) / NORM_SCALE * (screen_h - 1)))
    else:
        px = max(0, min(screen_w - 1, int(x)))
        py = max(0, min(screen_h - 1, int(y)))
    return px, py


def pixel_to_norm(px: int, py: int, screen_w: int, screen_h: int) -> Tuple[int, int]:
    """Inverse mapping from physical pixels to [0..1000] normalized coordinates."""
    if screen_w <= 1 or screen_h <= 1:
        return 0, 0
    nx = int(round(max(0, min(screen_w - 1, px)) / (screen_w - 1) * NORM_SCALE))
    ny = int(round(max(0, min(screen_h - 1, py)) / (screen_h - 1) * NORM_SCALE))
    return nx, ny


@dataclass
class GuardDecision:
    allowed: bool
    requires_confirmation: bool = False
    reason: str = ""


@dataclass
class SafetyGuard:
    """Blocks or asks confirmation for destructive / sensitive actions."""

    require_confirm_sensitive: bool = True
    blocked_apps: Tuple[str, ...] = ("diskpart", "regedit", "format")
    custom_patterns: List[re.Pattern] = field(default_factory=list)

    def check(self, action: Action) -> GuardDecision:
        if action.kind not in VALID_ACTIONS:
            return GuardDecision(False, False, f"unknown action kind: {action.kind!r}")

        if action.kind == "open":
            target = action.text.strip().lower()
            for bad in self.blocked_apps:
                if bad in target:
                    return GuardDecision(False, True, f"blocked sensitive app: {action.text!r}")

        if action.kind == "hotkey":
            combo = tuple(k.strip().lower() for k in action.keys)
            if combo in SENSITIVE_HOTKEYS:
                return GuardDecision(
                    not self.require_confirm_sensitive,
                    self.require_confirm_sensitive,
                    f"sensitive hotkey: {'+'.join(combo)}",
                )

        if action.text:
            for pat in (*SENSITIVE_PATTERNS, *self.custom_patterns):
                if pat.search(action.text):
                    return GuardDecision(
                        not self.require_confirm_sensitive,
                        self.require_confirm_sensitive,
                        f"sensitive text matched rule: {pat.pattern}",
                    )
        return GuardDecision(True, False, "")
