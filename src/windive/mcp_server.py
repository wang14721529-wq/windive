"""Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio.

Lets Claude Code, Cursor, Codex CLI, or any MCP host capture frames, inspect
windows, dispatch local deterministic verbs, execute desktop actions (with
safety guardrails / optional dry-run), and run latency benchmarks.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, IO, List, Optional

from . import __version__
from .actions import Action, SafetyGuard
from .benchmark import run_full_benchmark
from .capture import ScreenStreamer
from .input_ctrl import DryRunBackend, IS_WINDOWS, InputBackend, WindowsSendInputBackend
from .local_verbs import dispatch_local_verb, list_windows
from .providers import MockStreamProvider

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "screen_capture",
        "description": "Capture the current desktop frame as a resized JPEG (returns metadata and base64 JPEG).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_width": {"type": "integer", "default": 1280},
                "jpeg_quality": {"type": "integer", "default": 72},
                "include_image": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "desktop_action",
        "description": "Execute one desktop action (click, double_click, right_click, move, drag, scroll, type, key, hotkey, wait) on a 0..1000 normalized grid.",
        "inputSchema": {
            "type": "object",
            "required": ["kind"],
            "properties": {
                "kind": {"type": "string"},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "x2": {"type": "integer"},
                "y2": {"type": "integer"},
                "text": {"type": "string"},
                "keys": {"type": "array", "items": {"type": "string"}},
                "delta": {"type": "integer"},
                "ms": {"type": "integer"},
                "normalized": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "list_windows",
        "description": "List visible top-level desktop windows (Windows).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_local_verb",
        "description": "Run a fast local deterministic verb (open/focus/windows/wait) without an LLM call.",
        "inputSchema": {
            "type": "object",
            "required": ["command"],
            "properties": {"command": {"type": "string"}},
        },
    },
    {
        "name": "run_benchmark",
        "description": "Run the built-in Skydive-style reaction latency and perception FPS self-benchmark (mock backend by default).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reaction_trials": {"type": "integer", "default": 3},
                "perception_trials": {"type": "integer", "default": 4},
            },
        },
    },
]


class WindiveMCPServer:
    """Pure-Python stdio MCP server."""

    def __init__(
        self,
        streamer: Optional[ScreenStreamer] = None,
        backend: Optional[InputBackend] = None,
        guard: Optional[SafetyGuard] = None,
        dry_run: bool = False,
    ) -> None:
        self.streamer = streamer or ScreenStreamer()
        self.dry_run = dry_run
        if backend is not None:
            self.backend = backend
        elif dry_run or not IS_WINDOWS:
            self.backend = DryRunBackend()
        else:
            self.backend = WindowsSendInputBackend()
        self.guard = guard or SafetyGuard()

    def _call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "screen_capture":
            self.streamer.max_width = max(160, int(args.get("max_width", self.streamer.max_width)))
            self.streamer.jpeg_quality = max(20, min(95, int(args.get("jpeg_quality", self.streamer.jpeg_quality))))
            frame = self.streamer.capture(force=True)
            assert frame is not None
            meta = {
                "screen_w": frame.screen_w,
                "screen_h": frame.screen_h,
                "image_w": frame.image_w,
                "image_h": frame.image_h,
                "capture_ms": frame.capture_ms,
                "bytes": len(frame.jpeg_bytes),
                "diff_score": frame.diff_score,
            }
            content: List[Dict[str, Any]] = [{"type": "text", "text": json.dumps(meta)}]
            if args.get("include_image", True):
                content.append({"type": "image", "data": frame.b64(), "mimeType": "image/jpeg"})
            return {"content": content}

        if name == "desktop_action":
            act = Action(
                kind=str(args.get("kind", "")).lower(),
                x=args.get("x"),
                y=args.get("y"),
                x2=args.get("x2"),
                y2=args.get("y2"),
                text=str(args.get("text", "")),
                keys=tuple(str(k) for k in (args.get("keys") or ())),
                delta=int(args.get("delta", 0)),
                ms=int(args.get("ms", 0)),
                normalized=bool(args.get("normalized", True)),
            )
            dec = self.guard.check(act)
            if not dec.allowed:
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Blocked by SafetyGuard: {dec.reason}"}],
                }
            res = self.backend.execute(act)
            return {"content": [{"type": "text", "text": res}]}

        if name == "list_windows":
            wins = [{"hwnd": h, "title": t} for h, t in list_windows()]
            return {"content": [{"type": "text", "text": json.dumps(wins, ensure_ascii=False)}]}

        if name == "run_local_verb":
            vr = dispatch_local_verb(str(args.get("command", "")), dry_run=self.dry_run)
            return {
                "isError": not vr.ok,
                "content": [{"type": "text", "text": json.dumps({
                    "handled": vr.handled,
                    "ok": vr.ok,
                    "message": vr.message,
                    "latency_ms": vr.latency_ms,
                }, ensure_ascii=False)}],
            }

        if name == "run_benchmark":
            rt = max(1, min(20, int(args.get("reaction_trials", 3))))
            pt = max(1, min(20, int(args.get("perception_trials", 4))))
            prov = MockStreamProvider(first_token_delay_ms=10.0, chunk_delay_ms=2.0)
            rep = run_full_benchmark(prov, reaction_trials=rt, perception_trials=pt)
            return {"content": [{"type": "text", "text": json.dumps(rep.to_dict(), indent=2)}]}

        return {"isError": True, "content": [{"type": "text", "text": f"Unknown tool: {name}"}]}

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 request dict; returns response dict or None for notifications."""
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if req_id is None:
            # Notification (e.g. notifications/initialized) -> no response
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "windive", "version": __version__},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            try:
                res = self._call_tool(str(params.get("name", "")), dict(params.get("arguments") or {}))
                return {"jsonrpc": "2.0", "id": req_id, "result": res}
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: Optional[IO[str]] = None, stdout: Optional[IO[str]] = None) -> int:
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for line in inp:
            raw = line.lstrip("\ufeff").strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            else:
                resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
        return 0
