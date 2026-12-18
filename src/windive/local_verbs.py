"""Local deterministic verbs that execute immediately without an LLM round-trip."""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

IS_WINDOWS = sys.platform == "win32"

# Safe short aliases for launching common apps locally.
APP_ALIASES: Dict[str, Dict[str, List[str]]] = {
    "notepad": {"win32": ["notepad.exe"], "linux": ["gedit"]},
    "calc": {"win32": ["calc.exe"], "linux": ["gnome-calculator"]},
    "calculator": {"win32": ["calc.exe"], "linux": ["gnome-calculator"]},
    "explorer": {"win32": ["explorer.exe"], "linux": ["xdg-open", "."]},
    "cmd": {"win32": ["cmd.exe"], "linux": ["bash"]},
    "terminal": {"win32": ["wt.exe"], "linux": ["x-terminal-emulator"]},
    "edge": {"win32": ["msedge.exe"], "linux": ["microsoft-edge"]},
    "chrome": {"win32": ["chrome.exe"], "linux": ["google-chrome"]},
}


@dataclass(frozen=True)
class VerbResult:
    handled: bool
    ok: bool = True
    message: str = ""
    latency_ms: float = 0.0


def list_windows() -> List[Tuple[int, str]]:
    """Return visible top-level (hwnd, title) pairs on Windows; empty list elsewhere."""
    if not IS_WINDOWS:
        return []
    user32 = ctypes.windll.user32
    results: List[Tuple[int, str]] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def enum_cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value.strip()
                if title:
                    results.append((int(hwnd), title))
        return True

    user32.EnumWindows(enum_cb, 0)
    return results


def focus_window(query: str) -> Optional[str]:
    """Bring the first visible window whose title contains ``query`` to foreground."""
    if not IS_WINDOWS:
        return None
    q = query.strip().lower()
    if not q:
        return None
    user32 = ctypes.windll.user32
    for hwnd, title in list_windows():
        if q in title.lower():
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
            return title
    return None


def resolve_app_command(name: str, platform: Optional[str] = None) -> Optional[List[str]]:
    plat = platform or sys.platform
    key = name.strip().lower()
    if key in APP_ALIASES:
        entry = APP_ALIASES[key]
        if plat in entry:
            return list(entry[plat])
        if "linux" in entry and plat.startswith("linux"):
            return list(entry["linux"])
    exe = shutil.which(name.strip())
    return [exe] if exe else None


def dispatch_local_verb(command: str, dry_run: bool = False) -> VerbResult:
    """Try to satisfy simple deterministic commands locally in <10 ms.

    Supported verbs:
      - ``open <app>``
      - ``focus <window substring>``
      - ``windows``
      - ``wait <ms>``
    """
    t0 = time.perf_counter()
    text = command.strip()
    if not text:
        return VerbResult(False)
    parts = text.split(None, 1)
    verb = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if verb == "windows":
        wins = list_windows()
        msg = "\n".join(f"{hwnd}: {title}" for hwnd, title in wins) or "(no visible windows)"
        return VerbResult(True, True, msg, round((time.perf_counter() - t0) * 1000.0, 2))

    if verb == "wait" and arg:
        try:
            ms = max(0, min(30_000, int(arg)))
        except ValueError:
            return VerbResult(True, False, f"invalid wait ms: {arg!r}")
        if not dry_run:
            time.sleep(ms / 1000.0)
        return VerbResult(
            True, True, f"{'[dry-run] ' if dry_run else ''}waited {ms}ms",
            round((time.perf_counter() - t0) * 1000.0, 2),
        )

    if verb == "focus" and arg:
        if dry_run:
            return VerbResult(True, True, f"[dry-run] focus({arg!r})", round((time.perf_counter() - t0) * 1000.0, 2))
        title = focus_window(arg)
        if title:
            return VerbResult(True, True, f"focused: {title}", round((time.perf_counter() - t0) * 1000.0, 2))
        return VerbResult(True, False, f"no window matching {arg!r}", round((time.perf_counter() - t0) * 1000.0, 2))

    if verb == "open" and arg:
        cmd = resolve_app_command(arg)
        if not cmd:
            return VerbResult(True, False, f"unknown app: {arg!r}", round((time.perf_counter() - t0) * 1000.0, 2))
        if dry_run:
            return VerbResult(True, True, f"[dry-run] launch {cmd}", round((time.perf_counter() - t0) * 1000.0, 2))
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return VerbResult(True, True, f"launched {cmd[0]}", round((time.perf_counter() - t0) * 1000.0, 2))

    return VerbResult(False)
