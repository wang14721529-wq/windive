"""Fast screen capture, resizing, JPEG encoding, and frame-diff gating."""
from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

from PIL import Image, ImageChops, ImageGrab


@dataclass
class CapturedFrame:
    """Single screen frame with timing metadata and base64-encoded JPEG bytes."""

    timestamp_ms: float
    capture_ms: float
    screen_w: int
    screen_h: int
    image_w: int
    image_h: int
    jpeg_bytes: bytes
    diff_score: float = 1.0  # 0.0 = identical to previous frame, 1.0 = max change

    def data_url(self) -> str:
        b64 = base64.b64encode(self.jpeg_bytes).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def b64(self) -> str:
        return base64.b64encode(self.jpeg_bytes).decode("ascii")


class FrameSource(Protocol):
    """Protocol for any frame producer (live desktop or synthetic test source)."""

    def grab(self) -> Tuple[Image.Image, int, int]:
        """Return (RGB PIL image, logical/physical screen_w, screen_h)."""


class FrameDiffGate:
    """Computes normalized L1 pixel difference on tiny thumbnails to skip static frames."""

    def __init__(self, threshold: float = 0.008, thumb_size: Tuple[int, int] = (96, 54)) -> None:
        self.threshold = max(0.0, float(threshold))
        self.thumb_size = thumb_size
        self._prev: Optional[Image.Image] = None

    def reset(self) -> None:
        self._prev = None

    def score(self, img: Image.Image) -> float:
        thumb = img.convert("L").resize(self.thumb_size, Image.Resampling.BILINEAR)
        if self._prev is None:
            self._prev = thumb
            return 1.0
        diff = ImageChops.difference(self._prev, thumb)
        # Fast mean via histogram (zero numpy dependency)
        hist = diff.histogram()
        total_px = sum(hist) or 1
        weighted = sum(i * c for i, c in enumerate(hist))
        score = weighted / (255.0 * total_px)
        self._prev = thumb
        return score

    def changed(self, img: Image.Image) -> Tuple[bool, float]:
        s = self.score(img)
        return (s >= self.threshold), s


class DesktopFrameSource:
    """Captures the live desktop via Pillow ImageGrab (Win32/macOS/X11)."""

    def __init__(self, bbox: Optional[Tuple[int, int, int, int]] = None) -> None:
        self.bbox = bbox

    def grab(self) -> Tuple[Image.Image, int, int]:
        img = ImageGrab.grab(bbox=self.bbox)
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        return img, w, h


class ScreenStreamer:
    """Grabs, downscales, JPEG-compresses, and optionally diff-gates screen frames."""

    def __init__(
        self,
        source: Optional[FrameSource] = None,
        max_width: int = 1280,
        jpeg_quality: int = 72,
        diff_threshold: float = 0.008,
    ) -> None:
        self.source: FrameSource = source or DesktopFrameSource()
        self.max_width = max(160, int(max_width))
        self.jpeg_quality = max(20, min(95, int(jpeg_quality)))
        self.diff_gate = FrameDiffGate(threshold=diff_threshold)

    def capture(self, force: bool = True) -> Optional[CapturedFrame]:
        """Capture one frame. When ``force=False``, returns None if the screen didn't change."""
        t0 = time.perf_counter()
        img, screen_w, screen_h = self.source.grab()
        changed, score = self.diff_gate.changed(img)
        if not force and not changed:
            return None

        out = img
        if out.width > self.max_width:
            ratio = self.max_width / float(out.width)
            new_h = max(1, int(round(out.height * ratio)))
            out = out.resize((self.max_width, new_h), Image.Resampling.BILINEAR)

        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=self.jpeg_quality, optimize=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CapturedFrame(
            timestamp_ms=time.time() * 1000.0,
            capture_ms=round(elapsed_ms, 2),
            screen_w=screen_w,
            screen_h=screen_h,
            image_w=out.width,
            image_h=out.height,
            jpeg_bytes=buf.getvalue(),
            diff_score=round(score, 5),
        )
