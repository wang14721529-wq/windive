"""Command-line interface for windive."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .agent import RealTimeAgent
from .benchmark import make_arena_server, run_full_benchmark
from .capture import ScreenStreamer
from .input_ctrl import DryRunBackend, IS_WINDOWS, WindowsSendInputBackend
from .local_verbs import dispatch_local_verb
from .mcp_server import WindiveMCPServer
from .providers import MockStreamProvider, OpenAICompatProvider, VisionProvider


def _make_provider(args: argparse.Namespace) -> VisionProvider:
    if getattr(args, "mock", False):
        def _harness_oracle(prompt: str, data_url: Optional[str]) -> List[str]:
            if data_url and "green CLICK button" in prompt:
                import base64
                import io
                from PIL import Image
                raw = base64.b64decode(data_url.split(",", 1)[1])
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                w, h = img.size
                xs, ys = [], []
                for y in range(0, h, 8):
                    for x in range(0, w, 8):
                        r, g, b = img.getpixel((x, y))
                        if g > 170 and r < 80:
                            xs.append(x)
                            ys.append(y)
                if xs:
                    nx = int(round((sum(xs) / len(xs)) / max(1, w - 1) * 1000))
                    ny = int(round((sum(ys) / len(ys)) / max(1, h - 1) * 1000))
                    return [f"CLICK({nx}, {ny})\n"]
            return ['CLICK(500, 500)\n', 'DONE("mock run complete")\n']

        return MockStreamProvider(
            responder=_harness_oracle,
            first_token_delay_ms=15.0,
            chunk_delay_ms=5.0,
            model="mock-harness-v1",
        )
    return OpenAICompatProvider.from_env(
        base_url=getattr(args, "api_base", None),
        model=getattr(args, "model", None),
        api_key=getattr(args, "api_key", None),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="windive",
        description="Windows-first real-time computer-use agent, MCP server, and latency/FPS benchmark.",
    )
    p.add_argument("--version", action="version", version=f"windive {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # run
    r = sub.add_parser("run", help="Run the real-time streaming vision agent for a goal")
    r.add_argument("goal", help="Natural language goal or local verb (e.g. 'open notepad')")
    r.add_argument("--dry-run", action="store_true", help="Plan and log actions without moving mouse/keyboard")
    r.add_argument("--mock", action="store_true", help="Use offline mock streaming provider")
    r.add_argument("--api-base", help="OpenAI-compatible API base URL (default: $WINDIVE_API_BASE or Ollama)")
    r.add_argument("--model", help="Vision model ID (default: $WINDIVE_MODEL or qwen2.5vl:7b)")
    r.add_argument("--api-key", help="API key (default: $WINDIVE_API_KEY / $OPENAI_API_KEY)")
    r.add_argument("--max-steps", type=int, default=6)
    r.add_argument("--max-width", type=int, default=1280)
    r.add_argument("--json", action="store_true", help="Print run report as JSON")

    # verb
    v = sub.add_parser("verb", help="Execute a fast local deterministic verb (open/focus/windows/wait)")
    v.add_argument("command", nargs="+", help="Verb and arguments")
    v.add_argument("--dry-run", action="store_true")

    # capture
    c = sub.add_parser("capture", help="Capture one desktop frame and report capture latency")
    c.add_argument("-o", "--out", help="Optional path to save JPEG frame")
    c.add_argument("--max-width", type=int, default=1280)
    c.add_argument("--quality", type=int, default=72)

    # bench
    b = sub.add_parser("bench", help="Run Skydive-style Reaction Time (ms) & Perception (FPS) benchmark")
    b.add_argument("--mock", action="store_true", help="Run offline with deterministic mock provider")
    b.add_argument("--api-base", help="OpenAI-compatible API base URL")
    b.add_argument("--model", help="Vision model ID")
    b.add_argument("--api-key", help="API key")
    b.add_argument("--reaction-trials", type=int, default=5)
    b.add_argument("--perception-trials", type=int, default=8)
    b.add_argument("--json", metavar="FILE", help="Write full benchmark report JSON to FILE")

    # bench-ui
    bu = sub.add_parser("bench-ui", help="Serve the interactive local web Reaction/Perception arena")
    bu.add_argument("--host", default="127.0.0.1")
    bu.add_argument("--port", type=int, default=8765)

    # mcp
    m = sub.add_parser("mcp", help="Start the stdio MCP JSON-RPC 2.0 server")
    m.add_argument("--dry-run", action="store_true", help="Expose desktop_action in safe dry-run mode")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    args = build_parser().parse_args(argv)

    if args.cmd == "verb":
        vr = dispatch_local_verb(" ".join(args.command), dry_run=args.dry_run)
        if not vr.handled:
            print("Not a recognized local verb (supported: open, focus, windows, wait).", file=sys.stderr)
            return 2
        print(vr.message)
        return 0 if vr.ok else 1

    if args.cmd == "capture":
        streamer = ScreenStreamer(max_width=args.max_width, jpeg_quality=args.quality)
        try:
            frame = streamer.capture(force=True)
        except OSError as exc:
            print(
                f"error: desktop screen capture failed ({exc}). "
                "Ensure you are in an active unlocked desktop session (not a headless service or locked screen).",
                file=sys.stderr,
            )
            return 1
        assert frame is not None
        if args.out:
            with open(args.out, "wb") as fh:
                fh.write(frame.jpeg_bytes)
        print(
            f"Captured {frame.screen_w}x{frame.screen_h} -> {frame.image_w}x{frame.image_h} "
            f"({len(frame.jpeg_bytes)} bytes) in {frame.capture_ms:.2f} ms"
        )
        return 0

    if args.cmd == "run":
        prov = _make_provider(args)
        be = DryRunBackend() if (args.dry_run or not IS_WINDOWS) else WindowsSendInputBackend()
        streamer = ScreenStreamer(max_width=args.max_width)
        agent = RealTimeAgent(
            provider=prov,
            streamer=streamer,
            backend=be,
            dry_run=args.dry_run,
            on_event=None if args.json else (lambda s: print(f"  -> {s}", flush=True)),
        )
        rep = agent.run(args.goal, max_steps=args.max_steps)
        if args.json:
            print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"Summary: {rep.summary} (steps={len(rep.steps)}, mode={rep.mode})")
        return 0 if rep.completed else 1

    if args.cmd == "bench":
        prov = _make_provider(args)
        rep = run_full_benchmark(
            prov,
            reaction_trials=args.reaction_trials,
            perception_trials=args.perception_trials,
        )
        print(rep.format_table())
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(rep.to_dict(), fh, ensure_ascii=False, indent=2)
        return 0

    if args.cmd == "bench-ui":
        srv = make_arena_server(args.host, args.port)
        print(f"windive benchmark arena running at http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    if args.cmd == "mcp":
        srv = WindiveMCPServer(dry_run=args.dry_run)
        return srv.serve_stdio()

    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
