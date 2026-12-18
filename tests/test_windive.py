import io
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image, ImageDraw

from windive.actions import Action, SafetyGuard, norm_to_pixel, pixel_to_norm
from windive.agent import RealTimeAgent
from windive.benchmark import (
    make_arena_server,
    render_perception_frame,
    render_reaction_frame,
    run_full_benchmark,
)
from windive.capture import FrameDiffGate, ScreenStreamer
from windive.cli import main
from windive.input_ctrl import DryRunBackend, KillSwitch, key_to_vk
from windive.local_verbs import dispatch_local_verb, resolve_app_command
from windive.mcp_server import WindiveMCPServer
from windive.providers import MockStreamProvider, OpenAICompatProvider
from windive.stream_parser import IncrementalActionParser, parse_action_line


class SyntheticSource:
    """In-memory frame source for headless tests."""

    def __init__(self, colors=None, size=(1920, 1080)):
        self.colors = list(colors or [(20, 20, 20)])
        self.size = size
        self.idx = 0

    def grab(self):
        c = self.colors[min(self.idx, len(self.colors) - 1)]
        self.idx += 1
        img = Image.new("RGB", self.size, c)
        return img, self.size[0], self.size[1]


# ---------- Actions, coordinates, safety ----------

def test_coordinate_roundtrip():
    px, py = norm_to_pixel(500, 250, 1920, 1080, normalized=True)
    assert px in (959, 960)
    assert py in (269, 270)
    nx, ny = pixel_to_norm(px, py, 1920, 1080)
    assert abs(nx - 500) <= 1 and abs(ny - 250) <= 1


def test_safety_guard_blocks_destructive_and_sensitive():
    guard = SafetyGuard(require_confirm_sensitive=True)
    assert guard.check(Action(kind="click", x=100, y=200)).allowed
    dec = guard.check(Action(kind="type", text="rm -rf /tmp/demo"))
    assert not dec.allowed and dec.requires_confirmation
    dec2 = guard.check(Action(kind="hotkey", keys=("alt", "f4")))
    assert not dec2.allowed and dec2.requires_confirmation
    dec3 = guard.check(Action(kind="open", text="diskpart"))
    assert not dec3.allowed
    dec4 = guard.check(Action(kind="type", text="点击确认下单并支付"))
    assert not dec4.allowed


def test_kill_switch_double_escape():
    ks = KillSwitch(window_s=0.5)
    assert not ks.feed_escape(now=10.0)
    assert not ks.feed_escape(now=10.8)  # too slow
    assert ks.feed_escape(now=11.0)      # double press within 0.5s
    assert ks.poll()
    ks.reset()
    assert not ks.poll()


def test_key_to_vk():
    assert key_to_vk("enter") == 0x0D
    assert key_to_vk("a") == ord("A")
    with pytest.raises(ValueError):
        key_to_vk("nonexistent_key_xyz")


# ---------- Capture & FrameDiffGate ----------

def test_frame_diff_gate_skips_static_frames():
    src = SyntheticSource(colors=[(10, 10, 10), (10, 10, 10), (240, 240, 240)], size=(1600, 900))
    streamer = ScreenStreamer(source=src, max_width=800, diff_threshold=0.01)
    f1 = streamer.capture(force=False)
    assert f1 is not None and f1.image_w == 800 and f1.image_h == 450
    f2 = streamer.capture(force=False)
    assert f2 is None  # identical frame suppressed
    f3 = streamer.capture(force=False)
    assert f3 is not None and f3.diff_score > 0.5


def test_diff_gate_reset():
    g = FrameDiffGate(threshold=0.05)
    img = Image.new("RGB", (100, 100), (50, 50, 50))
    assert g.changed(img)[0] is True
    assert g.changed(img)[0] is False
    g.reset()
    assert g.changed(img)[0] is True


# ---------- Per-line streaming action parser ----------

def test_parse_dsl_and_json_lines():
    a1 = parse_action_line("CLICK(512, 340)")
    assert a1 and a1.kind == "click" and a1.x == 512 and a1.y == 340
    a2 = parse_action_line('TYPE("hello, world")')
    assert a2 and a2.kind == "type" and a2.text == "hello, world"
    a3 = parse_action_line('HOTKEY("ctrl", "s")')
    assert a3 and a3.keys == ("ctrl", "s")
    a4 = parse_action_line('{"action": "scroll", "delta": -4}')
    assert a4 and a4.kind == "scroll" and a4.delta == -4
    assert parse_action_line("# thinking...") is None


def test_incremental_parser_emits_before_stream_ends():
    p = IncrementalActionParser()
    # Chunk arrives partially split across tokens
    assert list(p.feed("CLI")) == []
    emitted = list(p.feed("CK(100, 200)\nTY"))
    assert len(emitted) == 1 and emitted[0].kind == "click" and emitted[0].x == 100
    emitted2 = list(p.feed('PE("abc")\nDONE("ok")'))
    assert len(emitted2) == 1 and emitted2[0].kind == "type"
    flushed = list(p.flush())
    assert len(flushed) == 1 and flushed[0].kind == "done"


# ---------- Local verbs ----------

def test_local_verbs_dry_run():
    assert resolve_app_command("notepad", platform="win32") == ["notepad.exe"]
    assert resolve_app_command("notepad", platform="linux") == ["gedit"]
    r1 = dispatch_local_verb("open notepad", dry_run=True)
    assert r1.handled and r1.ok and "[dry-run] launch" in r1.message
    r2 = dispatch_local_verb("wait 50", dry_run=True)
    assert r2.handled and r2.ok
    r3 = dispatch_local_verb("click the green button", dry_run=True)
    assert not r3.handled


# ---------- OpenAI-compatible SSE streaming provider (real localhost HTTP server) ----------

def test_openai_compat_sse_streaming():
    sse_events = [
        'data: {"choices":[{"delta":{"content":"CLICK(300, "}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"400)\\n"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"DONE(\\"ok\\")\\n"}}]}\n\n',
        "data: [DONE]\n\n",
    ]
    received_bodies = []

    class SSEHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            received_bodies.append(json.loads(self.rfile.read(length).decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for evt in sse_events:
                self.wfile.write(evt.encode("utf-8"))
                self.wfile.flush()

        def log_message(self, fmt, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), SSEHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        prov = OpenAICompatProvider(base_url=f"http://127.0.0.1:{port}/v1", model="test-vlm")
        chunks = list(prov.stream_actions("click box", frame_data_url="data:image/jpeg;base64,AAAA"))
        assert "".join(chunks) == 'CLICK(300, 400)\nDONE("ok")\n'
        assert received_bodies[0]["stream"] is True
        assert received_bodies[0]["model"] == "test-vlm"
    finally:
        srv.shutdown()
        srv.server_close()


# ---------- Agent end-to-end (streaming execution, safety confirm, local verb, kill-switch) ----------

def test_agent_streams_and_records_latency():
    be = DryRunBackend(1920, 1080)
    src = SyntheticSource(size=(1920, 1080))
    prov = MockStreamProvider(
        responder=lambda _p, _f: ["CLICK(250, 500)\n", 'TYPE("hi")\n', 'DONE("all set")\n'],
        first_token_delay_ms=10.0,
        chunk_delay_ms=5.0,
    )
    agent = RealTimeAgent(provider=prov, streamer=ScreenStreamer(source=src), backend=be, dry_run=True)
    rep = agent.run("fill the box")
    assert rep.completed and rep.summary == "all set"
    assert len(be.history) == 2
    step = rep.steps[0]
    assert step.first_token_ms is not None
    assert step.first_command_ms is not None
    assert step.first_click_ms is not None
    assert step.first_command_ms <= step.total_ms


def test_agent_fast_path_skips_llm():
    prov = MockStreamProvider()
    agent = RealTimeAgent(provider=prov, streamer=ScreenStreamer(source=SyntheticSource()), dry_run=True)
    rep = agent.run("open notepad")
    assert rep.local_verb_used and rep.completed and prov.calls == 0


def test_agent_blocks_sensitive_unless_confirmed():
    prov = MockStreamProvider(responder=lambda _p, _f: ['TYPE("rm -rf /")\n', 'DONE("done")\n'], first_token_delay_ms=0, chunk_delay_ms=0)
    be = DryRunBackend()
    agent = RealTimeAgent(provider=prov, streamer=ScreenStreamer(source=SyntheticSource()), backend=be, dry_run=True)
    rep = agent.run("run command")
    assert len(be.history) == 0
    assert any("BLOCKED" in line for line in rep.steps[0].logs)


def test_agent_aborts_on_kill_switch():
    ks = KillSwitch()
    ks.trigger()
    prov = MockStreamProvider(first_token_delay_ms=0, chunk_delay_ms=0)
    agent = RealTimeAgent(provider=prov, streamer=ScreenStreamer(source=SyntheticSource()), kill_switch=ks, dry_run=True)
    rep = agent.run("do something")
    assert rep.aborted and not rep.completed and prov.calls == 0


# ---------- Benchmark suite + Web Arena ----------

def test_benchmark_reaction_and_perception_exact():
    # Vision oracle that finds the green pixel centroid in reaction frames and reads numbers deterministically
    def smart_mock(prompt: str, data_url: str):
        import base64
        raw = base64.b64decode(data_url.split(",", 1)[1])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if "green CLICK button" in prompt:
            w, h = img.size
            xs, ys = [], []
            for y in range(0, h, 8):
                for x in range(0, w, 8):
                    r, g, b = img.getpixel((x, y))
                    if g > 170 and r < 80:
                        xs.append(x)
                        ys.append(y)
            nx = int(round((sum(xs) / len(xs)) / (w - 1) * 1000))
            ny = int(round((sum(ys) / len(ys)) / (h - 1) * 1000))
            return [f"CLICK({nx}, {ny})\n"]
        return ['SAY("42")\n']

    prov = MockStreamProvider(responder=smart_mock, first_token_delay_ms=5.0, chunk_delay_ms=1.0, model="oracle-mock")
    rep = run_full_benchmark(prov, reaction_trials=3, perception_trials=3, seed=7)
    assert rep.reaction_hit_rate == 1.0
    assert rep.median_first_command_ms is not None and rep.median_click_ms is not None
    assert "Reaction — First command" in rep.format_table()


def test_render_frames_and_arena_http():
    img, bounds = render_reaction_frame(500, 500)
    assert img.size == (1280, 720) and bounds[0] < 500 < bounds[2]
    pimg = render_perception_frame(738)
    assert pimg.size == (640, 360)

    srv = make_arena_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as r:
            body = r.read().decode("utf-8")
            assert r.status == 200 and "Reaction time test" in body and "Perception test" in body
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8")) == {"ok": True}
    finally:
        srv.shutdown()
        srv.server_close()


# ---------- MCP Server (JSON-RPC 2.0 over stdio) ----------

def test_mcp_stdio_roundtrip():
    srv = WindiveMCPServer(
        streamer=ScreenStreamer(source=SyntheticSource(size=(1280, 720))),
        backend=DryRunBackend(1280, 720),
        dry_run=True,
    )
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "screen_capture", "arguments": {"include_image": False}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "desktop_action", "arguments": {"kind": "click", "x": 500, "y": 500}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "run_local_verb", "arguments": {"command": "open notepad"}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "run_benchmark", "arguments": {"reaction_trials": 2, "perception_trials": 2}}},
    ]
    inp = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
    out = io.StringIO()
    assert srv.serve_stdio(inp, out) == 0
    resps = [json.loads(line) for line in out.getvalue().strip().splitlines()]
    assert len(resps) == 6  # notification produces no response
    assert resps[0]["result"]["serverInfo"]["name"] == "windive"
    tool_names = {t["name"] for t in resps[1]["result"]["tools"]}
    assert {"screen_capture", "desktop_action", "list_windows", "run_local_verb", "run_benchmark"} <= tool_names
    meta = json.loads(resps[2]["result"]["content"][0]["text"])
    assert meta["screen_w"] == 1280
    assert "[dry-run] click" in resps[3]["result"]["content"][0]["text"]
    assert json.loads(resps[4]["result"]["content"][0]["text"])["ok"] is True
    bench = json.loads(resps[5]["result"]["content"][0]["text"])
    assert bench["reaction"]["trials"] == 2 and bench["perception"]["trials"] == 2


# ---------- CLI ----------

def test_cli_verb_and_bench(tmp_path, capsys):
    assert main(["verb", "open", "notepad", "--dry-run"]) == 0
    assert "[dry-run] launch" in capsys.readouterr().out
    out_json = tmp_path / "bench.json"
    assert main(["bench", "--mock", "--reaction-trials", "2", "--perception-trials", "2", "--json", str(out_json)]) == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["reaction"]["trials"] == 2
    assert data["reaction"]["hit_rate"] == 1.0


def test_cli_capture_handles_headless_error(monkeypatch, capsys):
    def boom(self, force=True):
        raise OSError("screen grab failed")

    monkeypatch.setattr(ScreenStreamer, "capture", boom)
    assert main(["capture"]) == 1
    assert "active unlocked desktop session" in capsys.readouterr().err
