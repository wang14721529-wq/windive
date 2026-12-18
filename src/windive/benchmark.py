"""Skydive-style real-time computer-use benchmark suite.

Measures two core axes:
1. Reaction time test (Latency):
   - First command (ms): frame ready -> first parsed action line from stream
   - Click (ms): frame ready -> click dispatched (+ hit accuracy on target box)
2. Perception test (FPS):
   - Numbers recalled per second: consecutive rapid number frames accurately read
     divided by total elapsed wall-clock seconds.

Also includes a zero-dependency local web arena (``serve_bench_arena``) for
testing any live desktop agent end-to-end inside a real browser window.
"""
from __future__ import annotations

import base64
import io
import json
import random
import re
import statistics
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from .actions import norm_to_pixel
from .input_ctrl import DryRunBackend, InputBackend
from .providers import VisionProvider
from .stream_parser import IncrementalActionParser

_NUM_RE = re.compile(r"\b(\d{2,4})\b")


def _encode_jpeg_data_url(img: Image.Image, quality: int = 80) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_reaction_frame(
    target_nx: int,
    target_ny: int,
    box_radius_norm: int = 55,
    width: int = 1280,
    height: int = 720,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Render a dark canvas with a bright green CLICK target centered at (target_nx, target_ny).

    Returns ``(image, (min_nx, min_ny, max_nx, max_ny))`` in normalized 0..1000 space.
    """
    img = Image.new("RGB", (width, height), (14, 17, 22))
    draw = ImageDraw.Draw(img)
    cx, cy = norm_to_pixel(target_nx, target_ny, width, height, normalized=True)
    rx = int(round(box_radius_norm / 1000.0 * width))
    ry = int(round(box_radius_norm / 1000.0 * height))
    draw.rounded_rectangle([cx - rx, cy - ry, cx + rx, cy + ry], radius=14, fill=(34, 197, 94), outline=(187, 247, 208), width=3)
    draw.text((cx - 22, cy - 6), "CLICK", fill=(9, 13, 18))
    bounds = (
        max(0, target_nx - box_radius_norm),
        max(0, target_ny - box_radius_norm),
        min(1000, target_nx + box_radius_norm),
        min(1000, target_ny + box_radius_norm),
    )
    return img, bounds


def render_perception_frame(number: int, width: int = 640, height: int = 360) -> Image.Image:
    """Render a high-contrast large numeral card for perception throughput testing."""
    img = Image.new("RGB", (width, height), (14, 17, 22))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, width - 20, height - 20], outline=(48, 56, 68), width=2)
    try:
        font = ImageFont.load_default(size=120)
    except TypeError:  # Pillow < 10.1 fallback
        font = ImageFont.load_default()
    text = str(number)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((width - tw) // 2, (height - th) // 2 - 10), text, fill=(74, 222, 128), font=font)
    return img


@dataclass
class ReactionTrial:
    trial: int
    target_nx: int
    target_ny: int
    first_token_ms: Optional[float]
    first_command_ms: Optional[float]
    click_ms: Optional[float]
    clicked_nx: Optional[int]
    clicked_ny: Optional[int]
    hit: bool


@dataclass
class PerceptionTrial:
    trial: int
    expected: int
    predicted: Optional[int]
    correct: bool
    latency_ms: float


@dataclass
class BenchmarkReport:
    model: str
    reaction_trials: List[ReactionTrial] = field(default_factory=list)
    perception_trials: List[PerceptionTrial] = field(default_factory=list)
    perception_wall_s: float = 0.0

    @property
    def median_first_command_ms(self) -> Optional[float]:
        vals = [t.first_command_ms for t in self.reaction_trials if t.first_command_ms is not None]
        return round(statistics.median(vals), 1) if vals else None

    @property
    def median_click_ms(self) -> Optional[float]:
        vals = [t.click_ms for t in self.reaction_trials if t.click_ms is not None]
        return round(statistics.median(vals), 1) if vals else None

    @property
    def reaction_hit_rate(self) -> float:
        if not self.reaction_trials:
            return 0.0
        return round(sum(1 for t in self.reaction_trials if t.hit) / len(self.reaction_trials), 4)

    @property
    def perception_recalled(self) -> int:
        return sum(1 for t in self.perception_trials if t.correct)

    @property
    def perception_accuracy(self) -> float:
        if not self.perception_trials:
            return 0.0
        return round(self.perception_recalled / len(self.perception_trials), 4)

    @property
    def numbers_recalled_per_sec(self) -> float:
        if self.perception_wall_s <= 0:
            return 0.0
        return round(self.perception_recalled / self.perception_wall_s, 2)

    def to_dict(self) -> Dict[str, object]:
        return {
            "model": self.model,
            "reaction": {
                "trials": len(self.reaction_trials),
                "median_first_command_ms": self.median_first_command_ms,
                "median_click_ms": self.median_click_ms,
                "hit_rate": self.reaction_hit_rate,
            },
            "perception": {
                "trials": len(self.perception_trials),
                "recalled": self.perception_recalled,
                "accuracy": self.perception_accuracy,
                "wall_seconds": round(self.perception_wall_s, 3),
                "numbers_recalled_per_sec": self.numbers_recalled_per_sec,
            },
        }

    def format_table(self) -> str:
        fc = f"{self.median_first_command_ms:.1f} ms" if self.median_first_command_ms is not None else "n/a"
        ck = f"{self.median_click_ms:.1f} ms" if self.median_click_ms is not None else "n/a"
        lines = [
            f"Model: {self.model}",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Reaction — First command (median) | {fc} |",
            f"| Reaction — Click (median) | {ck} |",
            f"| Reaction — Target hit rate | {self.reaction_hit_rate * 100:.1f}% ({sum(t.hit for t in self.reaction_trials)}/{len(self.reaction_trials)}) |",
            f"| Perception — Numbers recalled / sec | {self.numbers_recalled_per_sec:.2f} |",
            f"| Perception — Accuracy | {self.perception_accuracy * 100:.1f}% ({self.perception_recalled}/{len(self.perception_trials)}) |",
        ]
        return "\n".join(lines)


def run_reaction_benchmark(
    provider: VisionProvider,
    trials: int = 5,
    seed: int = 42,
    backend: Optional[InputBackend] = None,
) -> List[ReactionTrial]:
    """Run headless reaction latency trials against ``provider``."""
    rng = random.Random(seed)
    be = backend or DryRunBackend(1280, 720)
    results: List[ReactionTrial] = []

    for idx in range(1, max(1, trials) + 1):
        tx = rng.randint(150, 850)
        ty = rng.randint(180, 820)
        img, bounds = render_reaction_frame(tx, ty)
        data_url = _encode_jpeg_data_url(img)
        prompt = (
            "A bright green CLICK button just appeared. "
            "Emit CLICK(x, y) on the center of the green button immediately (0..1000 grid)."
        )

        parser = IncrementalActionParser()
        t0 = time.perf_counter()
        first_tok: Optional[float] = None
        first_cmd: Optional[float] = None
        click_ms: Optional[float] = None
        cx: Optional[int] = None
        cy: Optional[int] = None

        for chunk in provider.stream_actions(prompt, data_url):
            if first_tok is None:
                first_tok = (time.perf_counter() - t0) * 1000.0
            for act in parser.feed(chunk):
                if first_cmd is None:
                    first_cmd = (time.perf_counter() - t0) * 1000.0
                if act.kind in ("click", "double_click") and act.x is not None and act.y is not None:
                    be.execute(act)
                    click_ms = (time.perf_counter() - t0) * 1000.0
                    cx, cy = act.x, act.y
                    break
            if click_ms is not None:
                break

        if click_ms is None:
            for act in parser.flush():
                if first_cmd is None:
                    first_cmd = (time.perf_counter() - t0) * 1000.0
                if act.kind in ("click", "double_click") and act.x is not None and act.y is not None:
                    be.execute(act)
                    click_ms = (time.perf_counter() - t0) * 1000.0
                    cx, cy = act.x, act.y
                    break

        hit = (
            cx is not None
            and cy is not None
            and bounds[0] <= cx <= bounds[2]
            and bounds[1] <= cy <= bounds[3]
        )
        results.append(
            ReactionTrial(
                trial=idx,
                target_nx=tx,
                target_ny=ty,
                first_token_ms=round(first_tok, 2) if first_tok is not None else None,
                first_command_ms=round(first_cmd, 2) if first_cmd is not None else None,
                click_ms=round(click_ms, 2) if click_ms is not None else None,
                clicked_nx=cx,
                clicked_ny=cy,
                hit=hit,
            )
        )
    return results


def run_perception_benchmark(
    provider: VisionProvider,
    trials: int = 8,
    seed: int = 42,
) -> Tuple[List[PerceptionTrial], float]:
    """Run headless rapid number-recall trials against ``provider``."""
    rng = random.Random(seed)
    results: List[PerceptionTrial] = []
    t_wall0 = time.perf_counter()

    for idx in range(1, max(1, trials) + 1):
        expected = rng.randint(10, 999)
        img = render_perception_frame(expected)
        data_url = _encode_jpeg_data_url(img)
        prompt = 'Read the green number shown in the image and reply with SAY("<number>") only.'
        t0 = time.perf_counter()
        raw = "".join(provider.stream_actions(prompt, data_url))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        m = _NUM_RE.search(raw)
        pred = int(m.group(1)) if m else None
        results.append(
            PerceptionTrial(
                trial=idx,
                expected=expected,
                predicted=pred,
                correct=(pred == expected),
                latency_ms=round(elapsed_ms, 2),
            )
        )

    wall_s = time.perf_counter() - t_wall0
    return results, wall_s


def run_full_benchmark(
    provider: VisionProvider,
    reaction_trials: int = 5,
    perception_trials: int = 8,
    seed: int = 42,
) -> BenchmarkReport:
    r_trials = run_reaction_benchmark(provider, trials=reaction_trials, seed=seed)
    p_trials, wall_s = run_perception_benchmark(provider, trials=perception_trials, seed=seed + 100)
    return BenchmarkReport(
        model=getattr(provider, "model", type(provider).__name__),
        reaction_trials=r_trials,
        perception_trials=p_trials,
        perception_wall_s=wall_s,
    )


ARENA_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>windive — Reaction & Perception Benchmark Arena</title>
<style>
  body { margin:0; font-family: system-ui, sans-serif; background:#0d1015; color:#e5e7eb; display:flex; flex-direction:column; align-items:center; padding:24px; }
  h1 { font-size:20px; margin:0 0 16px; font-weight:600; color:#f3f4f6; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:20px; width:min(980px, 95vw); }
  .card { background:#141922; border:1px solid #262e3d; border-radius:14px; padding:20px; min-height:360px; position:relative; }
  .card h2 { margin:0 0 12px; font-size:15px; color:#9ca3af; font-weight:500; }
  .metrics { display:flex; gap:24px; margin-bottom:16px; }
  .val { font-size:34px; font-weight:700; color:#4ade80; line-height:1.1; }
  .lbl { font-size:12px; color:#9ca3af; margin-top:4px; }
  #stage { position:relative; height:220px; background:#0b0e13; border:1px dashed #2b3547; border-radius:10px; overflow:hidden; }
  #target { position:absolute; width:110px; height:52px; border-radius:10px; border:none; background:#22c55e; color:#091015; font-weight:700; font-size:15px; cursor:pointer; display:none; }
  #numBox { height:180px; display:flex; align-items:center; justify-content:center; font-size:92px; font-weight:800; color:#4ade80; background:#0b0e13; border-radius:10px; letter-spacing:4px; }
  .controls { display:flex; gap:10px; margin-top:12px; align-items:center; }
  button.ctrl { background:#1f2937; color:#f9fafb; border:1px solid #374151; border-radius:8px; padding:8px 14px; cursor:pointer; font-size:13px; }
  button.ctrl:hover { background:#374151; }
  input.ans { background:#0b0e13; border:1px solid #374151; color:#f9fafb; border-radius:8px; padding:7px 10px; width:110px; font-size:14px; }
</style>
</head>
<body>
  <h1>windive — Live Computer-Use Benchmark Arena</h1>
  <div class="grid">
    <div class="card">
      <h2>Reaction time test (Latency)</h2>
      <div class="metrics">
        <div><div class="val" id="lastClick">—</div><div class="lbl">Last Click (ms)</div></div>
        <div><div class="val" id="medClick">—</div><div class="lbl">Median Click (ms)</div></div>
      </div>
      <div id="stage"><button id="target">CLICK</button></div>
      <div class="controls">
        <button class="ctrl" id="startReact">Start Reaction Test</button>
        <span id="reactInfo" class="lbl"></span>
      </div>
    </div>
    <div class="card">
      <h2>Perception test (FPS)</h2>
      <div class="metrics">
        <div><div class="val" id="fpsVal">0.0</div><div class="lbl">Numbers recalled / sec</div></div>
        <div><div class="val" id="scoreVal">0</div><div class="lbl">Correct</div></div>
      </div>
      <div id="numBox">—</div>
      <div class="controls">
        <button class="ctrl" id="startPerc">Start 10s Test</button>
        <input class="ans" id="ansInput" placeholder="Type number" autocomplete="off">
      </div>
    </div>
  </div>
<script>
const target = document.getElementById('target');
const stage = document.getElementById('stage');
let shownAt = 0, clickSamples = [];
function spawnTarget() {
  const maxX = Math.max(10, stage.clientWidth - 120);
  const maxY = Math.max(10, stage.clientHeight - 62);
  target.style.left = Math.floor(Math.random() * maxX) + 'px';
  target.style.top = Math.floor(Math.random() * maxY) + 'px';
  target.style.display = 'block';
  shownAt = performance.now();
}
document.getElementById('startReact').onclick = () => {
  clickSamples = [];
  document.getElementById('reactInfo').textContent = 'Wait for green button...';
  target.style.display = 'none';
  setTimeout(spawnTarget, 400 + Math.random() * 800);
};
target.onclick = () => {
  const dt = Math.round(performance.now() - shownAt);
  clickSamples.push(dt);
  const sorted = [...clickSamples].sort((a,b)=>a-b);
  const med = sorted[Math.floor(sorted.length / 2)];
  document.getElementById('lastClick').textContent = dt + ' ms';
  document.getElementById('medClick').textContent = med + ' ms';
  document.getElementById('reactInfo').textContent = 'Trials: ' + clickSamples.length;
  target.style.display = 'none';
  setTimeout(spawnTarget, 500 + Math.random() * 700);
};
let curNum = null, percStart = 0, percCorrect = 0, percActive = false;
function nextNum() {
  curNum = Math.floor(10 + Math.random() * 90);
  document.getElementById('numBox').textContent = String(curNum);
}
document.getElementById('startPerc').onclick = () => {
  percCorrect = 0; percActive = true; percStart = performance.now();
  document.getElementById('scoreVal').textContent = '0';
  document.getElementById('fpsVal').textContent = '0.0';
  nextNum();
  document.getElementById('ansInput').value = '';
  document.getElementById('ansInput').focus();
  setTimeout(() => { percActive = false; document.getElementById('numBox').textContent = 'DONE'; }, 10000);
};
document.getElementById('ansInput').addEventListener('input', (e) => {
  if (!percActive) return;
  if (e.target.value.trim() === String(curNum)) {
    percCorrect += 1;
    const elapsed = Math.max(0.05, (performance.now() - percStart) / 1000);
    document.getElementById('scoreVal').textContent = String(percCorrect);
    document.getElementById('fpsVal').textContent = (percCorrect / elapsed).toFixed(1);
    e.target.value = '';
    nextNum();
  }
});
</script>
</body>
</html>
"""


def make_arena_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a local HTTP server hosting the live browser benchmark arena."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                body = ARENA_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, fmt: str, *args) -> None:
            return

    return ThreadingHTTPServer((host, port), Handler)
