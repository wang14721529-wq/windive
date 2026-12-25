# windive

[![CI](https://github.com/wang14721529-wq/windive/actions/workflows/ci.yml/badge.svg)](https://github.com/wang14721529-wq/windive/actions)
[![PyPI](https://img.shields.io/pypi/v/windive.svg)](https://pypi.org/project/windive/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Glama MCP Server](https://glama.ai/mcp/servers/wang14721529-wq/windive/badge)](https://glama.ai/mcp/servers/wang14721529-wq/windive)

[English](README.md) | **简体中文**

![windive demo](docs/demo.gif)

![windive preview](docs/preview.png)

一个 **Windows 优先**、轻量化、无厂商锁定的开源实时桌面操控智能体、**MCP Server** 与 **延迟/感知速度（Latency / FPS）基准评测套件**。受 Skydive / Freefall / Opensky 等新一代低延迟 Computer-Use 工具启发，从零用纯 Python 编写（仅依赖 Pillow）。

## 核心特性

| 能力 | 实现方式 |
| --- | --- |
| **逐行流式动作派发** | 直接解析 SSE 流中的单行指令（`CLICK(x, y)`、`TYPE(...)`、`HOTKEY(...)` 或 JSONL），不等整段推理结束就执行首条动作，压低首指令延迟。 |
| **Windows 原生 DPI 感知操控** | 零额外依赖 `ctypes` 封装 Win32 `SendInput`，统一使用 `0..1000` 归一化坐标；支持 `--dry-run` 仅规划不接管真实鼠标。 |
| **本地确定性快路径** | `open notepad`、`focus <窗口>`、`windows`、`wait` 等简单动作毫秒级本地直达，不绕大模型。 |
| **帧差分过滤（Frame Diff Gate）** | 缩略图 L1 差分跳过静止帧，减少冗余编码与视觉 Token 消耗。 |
| **安全护栏与双击 Esc 熔断** | `SafetyGuard` 拦截高危命令与敏感热键（`Alt+F4`、`rm -rf`、支付/转账关键词）；连按两次 `Esc` 触发全局急停。 |
| **内置 MCP Server（stdio）** | 原生 JSON-RPC 2.0 协议，向 Cursor / Claude Code / Codex CLI 暴露 `screen_capture`、`desktop_action`、`list_windows`、`run_local_verb`、`run_benchmark`。 |
| **Reaction & Perception 基准评测** | 内置可复现的无头基准测试 + 深色本地 Web 交互靶场，实测任意 OpenAI 兼容视觉模型的 **First command (ms)**、**Click (ms)**、命中率与 **每秒数字召回数（FPS）**。 |

## 安装

需要 Python 3.9+（仅依赖 `Pillow`）：

```bash
pip install windive
# 或从源码安装
pip install .
# 开发与测试
pip install -e ".[dev]"
```

## 快速上手

### 1. 跑 Reaction Time（延迟）& Perception（FPS）基准评测

```bash
# 离线管道自检（无需 API Key）
windive bench --mock --reaction-trials 5 --perception-trials 8

# 评测本机 Ollama 视觉模型（本地 127.0.0.1 自动绕过系统代理）
windive bench --api-base http://127.0.0.1:11434/v1 --model qwen2.5vl:7b --json bench_ollama.json

# 启动本地 Web 交互靶场（浏览器直测真实桌面 Agent 或人工反应速度）
windive bench-ui --host 127.0.0.1 --port 8765
```

### 2. 运行实时桌面操控

```bash
# 本地确定性快路径（不调大模型）
windive verb open notepad --dry-run

# 安全演练模式（只输出计划，不动真实键鼠）
windive run "点击搜索框并输入测试" --dry-run --api-base http://127.0.0.1:11434/v1 --model qwen2.5vl:7b

# Windows 实机模式（快速连按两次 Esc 急停）
windive run "打开设置检查更新" --api-base http://127.0.0.1:11434/v1 --model qwen2.5vl:7b
```

### 3. 作为 MCP Server 接入编辑器 / CLI

可在 [Glama MCP Server 页面](https://glama.ai/mcp/servers/wang14721529-wq/windive) 查看工具列表、质量评分，或通过 MCP Inspector 在线试用。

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

## 已知限制

- **端到端延迟受模型 API 制约**：`windive` 尽可能压缩本地捕获、解析与派发开销，但使用公开 HTTP API 时仍受底层模型的首字延迟（TTFT）限制。
- **实时键鼠控制面向 Windows**：Linux/macOS 可完整运行 `--dry-run`、基准评测与 MCP 规划模式。
- **实时截屏需处于已解锁的交互桌面会话**（锁屏或无头服务环境无法抓取桌面）。

## 开发与测试

```bash
pip install -e ".[dev]"
pytest -q
```

## 路线图（Roadmap）

对应追踪于 [GitHub Issues](https://github.com/wang14721529-wq/windive/issues)：

- [#1](https://github.com/wang14721529-wq/windive/issues/1) — 发布多模型 Reaction & Perception 实测基准表（Ollama / OpenAI 兼容接口）
- [#2](https://github.com/wang14721529-wq/windive/issues/2) — 可选的 `--dry-run` 穿透式屏幕落点预览准星
- [#3](https://github.com/wang14721529-wq/windive/issues/3) — 补充 macOS（Quartz）与 Linux（`xdotool`/`ydotool`）原生 `InputBackend` 适配器

## 许可证

MIT
