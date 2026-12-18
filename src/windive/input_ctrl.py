"""Native Windows DPI-aware SendInput backend, DryRun backend, and Escape kill-switch."""
from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass, field
from typing import List, Protocol, Tuple

from .actions import Action, norm_to_pixel

IS_WINDOWS = sys.platform == "win32"

# Virtual key table for common keys (Windows VK codes)
VK_MAP = {
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "backspace": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "super": 0x5B,
    "meta": 0x5B,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}


class InputBackend(Protocol):
    """Interface for desktop input execution."""

    def screen_size(self) -> Tuple[int, int]: ...
    def execute(self, action: Action) -> str: ...


@dataclass
class DryRunBackend:
    """Records planned actions without moving the real cursor or sending keystrokes."""

    width: int = 1920
    height: int = 1080
    history: List[Tuple[Action, str]] = field(default_factory=list)

    def screen_size(self) -> Tuple[int, int]:
        return self.width, self.height

    def execute(self, action: Action) -> str:
        if action.kind in ("click", "double_click", "right_click", "move") and action.x is not None and action.y is not None:
            px, py = norm_to_pixel(action.x, action.y, self.width, self.height, action.normalized)
            summary = f"[dry-run] {action.kind}({px}, {py})"
        elif action.kind == "drag" and None not in (action.x, action.y, action.x2, action.y2):
            p1 = norm_to_pixel(action.x, action.y, self.width, self.height, action.normalized)
            p2 = norm_to_pixel(action.x2, action.y2, self.width, self.height, action.normalized)
            summary = f"[dry-run] drag({p1[0]}, {p1[1]} -> {p2[0]}, {p2[1]})"
        elif action.kind == "type":
            summary = f"[dry-run] type({action.text!r})"
        elif action.kind == "hotkey":
            summary = f"[dry-run] hotkey({'+'.join(action.keys)})"
        elif action.kind == "key":
            summary = f"[dry-run] key({action.text})"
        elif action.kind == "scroll":
            summary = f"[dry-run] scroll({action.delta})"
        elif action.kind == "wait":
            summary = f"[dry-run] wait({action.ms}ms)"
        else:
            summary = f"[dry-run] {action.kind}({action.text!r})"
        self.history.append((action, summary))
        return summary


class KillSwitch:
    """Detects double-Escape press within ``window_s`` to abort an active agent run."""

    def __init__(self, window_s: float = 0.6) -> None:
        self.window_s = window_s
        self._triggered = False
        self._last_esc = 0.0
        self._was_down = False

    def trigger(self) -> None:
        self._triggered = True

    def reset(self) -> None:
        self._triggered = False
        self._last_esc = 0.0
        self._was_down = False

    def feed_escape(self, now: float | None = None) -> bool:
        """Manually feed an Escape key-down event (useful for cross-platform tests)."""
        ts = time.monotonic() if now is None else now
        if self._last_esc and (ts - self._last_esc) <= self.window_s:
            self._triggered = True
        self._last_esc = ts
        return self._triggered

    def poll(self) -> bool:
        if self._triggered:
            return True
        if IS_WINDOWS:
            state = ctypes.windll.user32.GetAsyncKeyState(0x1B)
            down = bool(state & 0x8000)
            if down and not self._was_down:
                self.feed_escape()
            self._was_down = down
        return self._triggered


def key_to_vk(name: str) -> int:
    low = name.strip().lower()
    if low in VK_MAP:
        return VK_MAP[low]
    if len(low) == 1:
        ch = low.upper()
        if "A" <= ch <= "Z" or "0" <= ch <= "9":
            return ord(ch)
    raise ValueError(f"unsupported key name: {name!r}")


def _set_dpi_aware() -> None:
    if not IS_WINDOWS:
        return
    try:
        # Per-monitor DPI aware v2 (-4)
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


if IS_WINDOWS:
    from ctypes import wintypes

    INPUT_MOUSE = 0
    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_UNICODE = 0x0004
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_WHEEL = 0x0800
    MOUSEEVENTF_ABSOLUTE = 0x8000

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


class WindowsSendInputBackend:
    """Zero-dependency Windows desktop controller backed by Win32 SendInput."""

    def __init__(self) -> None:
        if not IS_WINDOWS:
            raise RuntimeError("WindowsSendInputBackend is only available on Windows")
        _set_dpi_aware()
        self._u32 = ctypes.windll.user32

    def screen_size(self) -> Tuple[int, int]:
        w = int(self._u32.GetSystemMetrics(0))
        h = int(self._u32.GetSystemMetrics(1))
        return max(1, w), max(1, h)

    def _send(self, *inputs: "INPUT") -> None:
        arr = (INPUT * len(inputs))(*inputs)
        self._u32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))

    def _move_abs(self, px: int, py: int) -> None:
        w, h = self.screen_size()
        ax = int(round(px * 65535 / max(1, w - 1)))
        ay = int(round(py * 65535 / max(1, h - 1)))
        inp = INPUT(type=INPUT_MOUSE)
        inp.u.mi = MOUSEINPUT(ax, ay, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, 0, 0)
        self._send(inp)

    def _mouse_btn(self, down_flag: int, up_flag: int) -> None:
        d = INPUT(type=INPUT_MOUSE)
        d.u.mi = MOUSEINPUT(0, 0, 0, down_flag, 0, 0)
        u = INPUT(type=INPUT_MOUSE)
        u.u.mi = MOUSEINPUT(0, 0, 0, up_flag, 0, 0)
        self._send(d, u)

    def _type_unicode(self, text: str) -> None:
        items = []
        for ch in text:
            code = ord(ch)
            d = INPUT(type=INPUT_KEYBOARD)
            d.u.ki = KEYBDINPUT(0, code, KEYEVENTF_UNICODE, 0, 0)
            u = INPUT(type=INPUT_KEYBOARD)
            u.u.ki = KEYBDINPUT(0, code, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 0)
            items.extend((d, u))
        if items:
            self._send(*items)

    def _press_vk(self, vk: int, keyup: bool = False) -> INPUT:
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.u.ki = KEYBDINPUT(vk, 0, KEYEVENTF_KEYUP if keyup else 0, 0, 0)
        return inp

    def execute(self, action: Action) -> str:
        w, h = self.screen_size()
        if action.kind in ("click", "double_click", "right_click", "move"):
            if action.x is None or action.y is None:
                raise ValueError(f"{action.kind} requires x and y")
            px, py = norm_to_pixel(action.x, action.y, w, h, action.normalized)
            self._move_abs(px, py)
            if action.kind == "click":
                self._mouse_btn(MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP)
            elif action.kind == "double_click":
                self._mouse_btn(MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP)
                time.sleep(0.04)
                self._mouse_btn(MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP)
            elif action.kind == "right_click":
                self._mouse_btn(MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP)
            return f"{action.kind}({px}, {py})"

        if action.kind == "drag":
            if None in (action.x, action.y, action.x2, action.y2):
                raise ValueError("drag requires x, y, x2, y2")
            p1 = norm_to_pixel(action.x, action.y, w, h, action.normalized)
            p2 = norm_to_pixel(action.x2, action.y2, w, h, action.normalized)
            self._move_abs(*p1)
            d = INPUT(type=INPUT_MOUSE)
            d.u.mi = MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0)
            self._send(d)
            time.sleep(0.03)
            self._move_abs(*p2)
            u = INPUT(type=INPUT_MOUSE)
            u.u.mi = MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0)
            self._send(u)
            return f"drag({p1[0]}, {p1[1]} -> {p2[0]}, {p2[1]})"

        if action.kind == "scroll":
            inp = INPUT(type=INPUT_MOUSE)
            inp.u.mi = MOUSEINPUT(0, 0, int(action.delta) * 120, MOUSEEVENTF_WHEEL, 0, 0)
            self._send(inp)
            return f"scroll({action.delta})"

        if action.kind == "type":
            self._type_unicode(action.text)
            return f"type({len(action.text)} chars)"

        if action.kind == "key":
            vk = key_to_vk(action.text)
            self._send(self._press_vk(vk, False), self._press_vk(vk, True))
            return f"key({action.text})"

        if action.kind == "hotkey":
            vks = [key_to_vk(k) for k in action.keys]
            downs = [self._press_vk(v, False) for v in vks]
            ups = [self._press_vk(v, True) for v in reversed(vks)]
            self._send(*downs, *ups)
            return f"hotkey({'+'.join(action.keys)})"

        if action.kind == "wait":
            time.sleep(max(0.0, action.ms / 1000.0))
            return f"wait({action.ms}ms)"

        return f"noop({action.kind})"
