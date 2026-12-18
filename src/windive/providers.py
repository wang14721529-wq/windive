"""Model-agnostic streaming vision providers (OpenAI-compatible / Ollama / vLLM / Mock)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Protocol

SYSTEM_PROMPT = """You are a fast, precise desktop computer-use agent.
Look at the attached screenshot and emit ONE action per line so actions can execute immediately while streaming.
Coordinates use a normalized 0..1000 grid (0,0 = top-left; 1000,1000 = bottom-right).

Allowed commands (one per line, no explanations):
- CLICK(x, y)
- DOUBLE_CLICK(x, y)
- RIGHT_CLICK(x, y)
- MOVE(x, y)
- DRAG(x1, y1, x2, y2)
- SCROLL(delta)
- TYPE("text")
- KEY("enter")
- HOTKEY("ctrl", "c")
- OPEN("notepad")
- WAIT(ms)
- SAY("short answer")
- DONE("summary")
"""


class VisionProvider(Protocol):
    """Any streaming multimodal model backend."""

    model: str

    def stream_actions(
        self,
        user_prompt: str,
        frame_data_url: Optional[str] = None,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> Iterator[str]: ...


def _is_loopback(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


@dataclass
class OpenAICompatProvider:
    """Streams SSE chunks from any OpenAI-compatible ``/v1/chat/completions`` endpoint.

    Works with OpenAI, local Ollama (``http://127.0.0.1:11434/v1``), vLLM,
    OpenRouter, or any OpenAI-compatible gateway.
    """

    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen2.5vl:7b"
    api_key: str = ""
    timeout: float = 60.0
    max_tokens: int = 256
    temperature: float = 0.0

    @classmethod
    def from_env(
        cls,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> "OpenAICompatProvider":
        return cls(
            base_url=(base_url or os.environ.get("WINDIVE_API_BASE") or "http://127.0.0.1:11434/v1").rstrip("/"),
            model=model or os.environ.get("WINDIVE_MODEL") or "qwen2.5vl:7b",
            api_key=api_key or os.environ.get("WINDIVE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "",
        )

    def _build_payload(self, user_prompt: str, frame_data_url: Optional[str], system_prompt: str) -> bytes:
        content: List[dict] = [{"type": "text", "text": user_prompt}]
        if frame_data_url:
            content.append({"type": "image_url", "image_url": {"url": frame_data_url}})
        body = {
            "model": self.model,
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        return json.dumps(body).encode("utf-8")

    def stream_actions(
        self,
        user_prompt: str,
        frame_data_url: Optional[str] = None,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> Iterator[str]:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url,
            data=self._build_payload(user_prompt, frame_data_url, system_prompt),
            headers=headers,
            method="POST",
        )
        # Always bypass system proxies for local loopback (e.g. Ollama / vLLM behind Clash).
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if _is_loopback(url)
            else urllib.request.build_opener()
        )
        with opener.open(req, timeout=self.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    evt = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                choices = evt.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    yield piece


class MockStreamProvider:
    """Deterministic streaming provider for offline tests and benchmark smoke runs."""

    def __init__(
        self,
        responder: Optional[Callable[[str, Optional[str]], List[str]]] = None,
        first_token_delay_ms: float = 15.0,
        chunk_delay_ms: float = 5.0,
        model: str = "mock-stream-v1",
    ) -> None:
        self.model = model
        self.responder = responder
        self.first_token_delay_ms = first_token_delay_ms
        self.chunk_delay_ms = chunk_delay_ms
        self.calls: int = 0

    def stream_actions(
        self,
        user_prompt: str,
        frame_data_url: Optional[str] = None,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> Iterator[str]:
        self.calls += 1
        chunks = (
            self.responder(user_prompt, frame_data_url)
            if self.responder
            else ['CLICK(500, 500)\n', 'DONE("completed")\n']
        )
        if self.first_token_delay_ms > 0:
            time.sleep(self.first_token_delay_ms / 1000.0)
        for idx, ch in enumerate(chunks):
            if idx > 0 and self.chunk_delay_ms > 0:
                time.sleep(self.chunk_delay_ms / 1000.0)
            yield ch
