# windive

[![CI](https://github.com/wang14721529-wq/windive/actions/workflows/ci.yml/badge.svg)](https://github.com/wang14721529-wq/windive/actions)
[![PyPI](https://img.shields.io/pypi/v/windive.svg)](https://pypi.org/project/windive/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Glama MCP Server](https://glama.ai/mcp/servers/wang14721529-wq/windive/badge)](https://glama.ai/mcp/servers/wang14721529-wq/windive)

**English** | [简体中文](README.zh-CN.md)

![windive demo](docs/demo.gif)

![windive preview](docs/preview.png)

A **Windows-first**, lightweight, open-source real-time computer-use agent, **MCP server**, and **Reaction Time / Perception FPS benchmark suite** — inspired by the wave of low-latency real-time desktop agents (Skydive, Freefall, Opensky), built from scratch in clean Python with zero vendor lock-in.

## Why windive?

Most real-time computer-use tools target macOS first, lock you into one cloud provider, or rely on slow wait-for-full-completion loops. `windive` focuses on four practical engineering ideas:

| Capability | How `windive` does it |
| --- | --- |
| **Per-line streaming action execution** | Parses newline-delimited DSL (`CLICK(x, y)`, `TYPE(...)`, `HOTKEY(...)`) or JSONL directly from SSE chunks and dispatches the first action *before* the model finishes reasoning. |
| **Windows-native DPI-aware control** | Zero-dependency `ctypes` Win32 `SendInput` backend with normalized `0..1000` coordinate mapping, plus `DryRunBackend` for safe planning without moving the mouse. |
| **Local deterministic fast-path** | Simple verbs (`open notepad`, `focus ...`, `windows`, `wait 200`) execute locally in milliseconds without an LLM round-trip. |
| **Frame-diff gating** | Thumbnail L1 diff gate suppresses unchanged frames to save bandwidth and vision tokens. |
| **Safety guardrails & kill-switch** | `SafetyGuard` intercepts destructive commands / sensitive hotkeys (`Alt+F4`, `rm -rf`, payment keywords) for confirmation; double-pressing `Esc` triggers an immediate kill-switch. |
| **Built-in MCP Server** | Pure-Python JSON-RPC 2.0 over stdio exposing `screen_capture`, `desktop_action`, `list_windows`, `run_local_verb`, and `run_benchmark` to Cursor / Claude Code / Codex CLI. |
| **Reaction & Perception Benchmark** | Reproducible headless benchmark + local web arena measuring **First command (ms)**, **Click (ms)**, target hit rate, and **Numbers recalled per second (FPS)** on any OpenAI-compatible vision API. |

## Install

Requires Python 3.9+ and `Pillow` (only runtime dependency).

```bash
pip install windive
# or from source
pip install .
# development & tests
pip install -e ".[dev]"
```

## Quick Start

### 1. Run the Reaction Time & Perception FPS benchmark

Measure your own local or cloud vision model (Ollama `qwen2.5vl`, OpenAI, vLLM, OpenRouter):

```bash
# Offline harness self-check (no API key required)
windive bench --mock --reaction-trials 5 --perception-trials 8

# Benchmark a local Ollama vision model
windive bench --api-base http://127.0.0.1:11434/v1 --model qwen2.5vl:7b --json bench_ollama.json

# Benchmark an OpenAI-compatible cloud API
set WINDIVE_API_BASE=https://api.openai.com/v1
set WINDIVE_API_KEY=sk-...
windive bench --model gpt-4o-mini --reaction-trials 10 --perception-trials 15
```

Or launch the interactive dark-theme **Web Benchmark Arena** to test any live desktop agent (or your own reaction time) inside a real browser window:

```bash
windive bench-ui --host 127.0.0.1 --port 8765
```

### 2. Run the real-time agent

```bash
# Fast local verb (no LLM call)
windive verb open notepad --dry-run

# Dry-run planning mode (never moves real cursor)
windive run "Click the search box and type hello" --dry-run --api-base http://127.0.0.1:11434/v1 --model qwen2.5vl:7b

# Live drive mode on Windows (press Esc twice rapidly to abort)
windive run "Open Settings and check Windows Update" --api-base http://127.0.0.1:11434/v1 --model qwen2.5vl:7b
```

### 3. Connect as an MCP Server

Browse `windive`'s tools, quality score, and test it with [MCP Inspector on Glama](https://glama.ai/mcp/servers/wang14721529-wq/windive) before installing.

Add to your MCP client (Cursor, Claude Code, Codex CLI):

```json
{
  "mcpServers": {
    "windive": {
      "command": "windive",
      "args": ["mcp", "--dry-run"]
    }
  }
}
```

Remove `--dry-run` when you want live desktop control.

## Configuration

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `WINDIVE_API_BASE` | `http://127.0.0.1:11434/v1` | OpenAI-compatible `/v1` base URL (loopback automatically bypasses HTTP proxies) |
| `WINDIVE_MODEL` | `qwen2.5vl:7b` | Vision model ID |
| `WINDIVE_API_KEY` | *(empty, falls back to `OPENAI_API_KEY`)* | Bearer token for remote providers |

## Honest Limitations

- **API latency ceiling**: `windive` minimizes harness overhead (frame diff, fast-path verbs, per-line SSE dispatch), but end-to-end latency on public HTTP APIs is still bounded by your model's TTFT and image encoding time.
- **Native input is Windows-first**: Live `SendInput` control and window enumeration target Windows; Linux/macOS run cleanly in `--dry-run`, benchmark, and MCP planning modes.
- **Interactive desktop required for live capture**: Screen capture requires an active unlocked desktop session (not a headless service or locked screen).
- **No voice/WebRTC audio pipeline bundled**: Focused cleanly on visual frame streaming, action execution, MCP, and benchmarking.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

## Roadmap

Tracked in [GitHub Issues](https://github.com/wang14721529-wq/windive/issues):

- [#1](https://github.com/wang14721529-wq/windive/issues/1) — Publish reproducible multi-model Reaction & Perception benchmark table (Ollama / OpenAI-compatible APIs)
- [#2](https://github.com/wang14721529-wq/windive/issues/2) — Optional click-through dry-run visual reticle overlay
- [#3](https://github.com/wang14721529-wq/windive/issues/3) — Cross-platform native `InputBackend` adapters for macOS (Quartz) and Linux (`xdotool`/`ydotool`)

## License

MIT
