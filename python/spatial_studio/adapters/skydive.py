"""Skydive WebRTC streaming adapter with timestamped (`STIME`) parallax turntables & 4D play bursts.

Designed to plug directly into `pedrovhb/skydive` clients:
- Dispatches the 5 Spatial Studio tools (`build`, `add`, `edit`, `view`, `query`).
- Pushes live RGB frames (numpy uint8 HxWx3) into a timestamped frame queue with explicit
  presentation timestamps (`pts_s`) so Skydive models perceive true motion parallax during
  `view(mode="turntable")` and physical kinematics during `view(mode="play")`.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from spatial_studio.image_gen import ImageGenConfig
from spatial_studio.tools import StudioSession, ToolResult


@dataclass
class TimedFrame:
    rgb: np.ndarray  # shape (H, W, 3), dtype uint8
    pts_s: float
    label: str = ""


class SkydiveStudioAdapter:
    """Bridges a StudioSession to a Skydive WebRTC video stream + tool handler."""

    def __init__(
        self,
        session: StudioSession | None = None,
        width: int = 768,
        height: int = 768,
        image_gen: ImageGenConfig | bool | None = None,
    ) -> None:
        self.session = session or StudioSession(width=width, height=height, image_gen=image_gen)
        self.frame_history: list[TimedFrame] = []
        self._queue: asyncio.Queue[TimedFrame] = asyncio.Queue(maxsize=64)
        self._t0 = time.monotonic()

    @property
    def system_prompt(self) -> str:
        return self.session.system_prompt

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        return self.session.tool_schemas

    def _emit_rgb(self, raw_rgb: bytes, w: int, h: int, pts_s: float | None = None, label: str = "") -> TimedFrame:
        arr = np.frombuffer(raw_rgb, dtype=np.uint8).reshape((h, w, 3)).copy()
        ts = time.monotonic() - self._t0 if pts_s is None else float(pts_s)
        frame = TimedFrame(rgb=arr, pts_s=ts, label=label)
        self.frame_history.append(frame)
        if len(self.frame_history) > 120:
            self.frame_history.pop(0)
        try:
            if self._queue.full():
                self._queue.get_nowait()
            self._queue.put_nowait(frame)
        except asyncio.QueueFull:
            pass
        return frame

    def handle_tool_call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Synchronous Skydive custom-tool handler returning text response & pushing frames."""
        res: ToolResult = self.session.dispatch(name, args)
        if res.ok and res.frames_rgb and res.frame_size:
            w, h = res.frame_size
            for ts, raw in res.frames_rgb:
                self._emit_rgb(raw, w, h, pts_s=ts, label=f"{name}:{args.get('mode', '')}")
        elif res.ok and name in ("build", "add", "edit", "view") and args.get("mode") not in ("sheet", "pathtrace"):
            raw, w, h, _ = self.session.engine.render_rgb()
            self._emit_rgb(bytes(raw), w, h, label=name)
        elif res.ok and res.png is not None:
            from io import BytesIO
            from PIL import Image

            img = Image.open(BytesIO(res.png)).convert("RGB")
            arr = np.asarray(img, dtype=np.uint8)
            self._emit_rgb(arr.tobytes(), img.width, img.height, label=f"{name}:{args.get('mode', 'png')}")

        return {
            "ok": res.ok,
            "text": res.text,
            "stats": res.stats,
            "emitted_frames": len(res.frames_rgb) if res.frames_rgb else (1 if res.ok and name != "query" else 0),
        }

    async def next_frame(self, timeout_s: float = 1.0) -> TimedFrame | None:
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout_s)
        except asyncio.TimeoutError:
            return None

    def latest_frame(self) -> TimedFrame | None:
        return self.frame_history[-1] if self.frame_history else None
