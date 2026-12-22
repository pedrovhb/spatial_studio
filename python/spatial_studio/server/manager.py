"""Thread-safe per-session single-thread StudioEngine worker and WebSocket broadcast broker.

`StudioEngine` (PyO3/wgpu) is `unsendable` and thread-affine. Each `StudioSessionWorker`
owns a dedicated 1-thread `ThreadPoolExecutor` where its `StudioSession` and
`McpStudioServer` are constructed and exclusively accessed. Interactive WebSocket camera
drags coalesce to the latest requested pose so dragging never builds a render backlog.
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Callable

from spatial_studio.adapters.mcp import McpStudioServer
from spatial_studio.image_gen import ImageGenConfig, coerce_image_gen_config
from spatial_studio.replay import ReplayLog, ToolCallRecord
from spatial_studio.server.resources import EMPTY_PROJECT_JSON, parse_studio_screens
from spatial_studio.tools import StudioSession, ToolResult, _parse_cuts


def _summarize_args(tool: str, args: dict[str, Any]) -> str:
    if tool == "build":
        code = str(args.get("code", ""))
        lines = [ln.strip() for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        first = lines[0][:72] if lines else "(empty)"
        return f"{len(code.splitlines())} lines · {first}"
    if tool == "add":
        return f"name={args.get('name', '?')} ({len(str(args.get('code', '')).splitlines())} lines)"
    if tool == "edit":
        find = str(args.get("find", ""))[:36].replace("\n", "\\n")
        return f"name={args.get('name', '?')} find='{find}'"
    parts = [f"{k}={v}" for k, v in args.items() if v is not None]
    out = ", ".join(parts)
    return out[:110] + ("…" if len(out) > 110 else "")


def _extract_verify_summary(stats: dict[str, Any]) -> dict[str, Any] | None:
    if "verify_overlaps" not in stats and "overlaps" not in stats:
        return None
    return {
        "overlaps": int(stats.get("verify_overlaps", stats.get("overlaps", 0))),
        "floating": int(stats.get("verify_floating", stats.get("floating", 0))),
        "near_miss_gaps": int(stats.get("verify_near_miss_gaps", stats.get("near_miss_gaps", 0))),
        "budget_capped_pairs": int(
            stats.get("verify_budget_capped_pairs", stats.get("budget_capped_pairs", 0))
        ),
        "parts_checked": int(stats.get("verify_parts_checked", stats.get("parts_checked", 0))),
        "tol_mm": float(stats.get("verify_tol_mm", stats.get("tol_mm", 0.0))),
        "gap_mm": float(stats.get("verify_gap_mm", stats.get("gap_mm", 0.0))),
    }


def _format_verify_report(rep: dict[str, Any]) -> str:
    lines = [
        f"Verify '{rep.get('screen', '?')}': "
        f"{rep.get('overlaps', 0)} overlaps (> {float(rep.get('tol_mm', 0.0)):.1f}mm), "
        f"{rep.get('floating', 0)} floating (> {float(rep.get('gap_mm', 0.0)):.1f}mm), "
        f"{rep.get('near_miss_gaps', 0)} near_miss_gaps "
        f"(parts={rep.get('parts_checked', 0)}, {float(rep.get('verify_ms', 0.0)):.2f}ms)"
    ]
    if rep.get("budget_capped_pairs", 0):
        lines.append(f"  [budget_capped_pairs={rep['budget_capped_pairs']}]")
    grouped = rep.get("grouped") or []
    if grouped:
        lines.append(f"Grouped findings ({len(grouped)} groups):")
        for idx, g in enumerate(grouped[:20], 1):
            lines.append(
                f"  {idx:2d}. [{g['kind']}] {g['group_a']} <-> {g['group_b']} "
                f"(x{g['count']}, max {float(g['max_mm']):.2f}mm)"
            )
    else:
        findings = rep.get("findings") or []
        if findings:
            for idx, f in enumerate(findings[:20], 1):
                pt = f.get("point", [0.0, 0.0, 0.0])
                lines.append(
                    f"  {idx:2d}. [{f['severity']}/{f['kind']}] {f['part_a']} <-> {f['part_b']} | "
                    f"{float(f['metric_mm']):.2f}mm @ [{pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f}]"
                )
        else:
            lines.append("  All geometric checks passed.")
    return "\n".join(lines)


@dataclass
class FramePacket:
    format: str
    data_b64: str
    mode: str
    width: int
    height: int
    stats: dict[str, Any]
    camera: dict[str, Any]
    revision: int
    geometry_revision: int

    def to_message(self) -> dict[str, Any]:
        return {
            "type": "frame",
            "format": self.format,
            "data": self.data_b64,
            "mode": self.mode,
            "width": self.width,
            "height": self.height,
            "stats": self.stats,
            "camera": self.camera,
            "revision": self.revision,
            "geometry_revision": self.geometry_revision,
        }


class StudioSessionWorker:
    """Owns one live Spatial Studio session bound to a dedicated engine thread."""

    def __init__(
        self,
        session_id: str,
        width: int = 768,
        height: int = 768,
        bake_ao_rays: int = 12,
        image_gen: ImageGenConfig | bool | None = None,
    ) -> None:
        self.session_id = session_id
        self.width = width
        self.height = height
        self.bake_ao_rays = bake_ao_rays
        self.image_gen: ImageGenConfig = coerce_image_gen_config(image_gen)
        self.created_at = time.time()

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"studio-{session_id}")
        self._session: StudioSession | None = None
        self._mcp: McpStudioServer | None = None

        self.revision: int = 0
        self.geometry_revision: int = 0
        self.last_frame: FramePacket | None = None
        self.active_resource_id: str | None = None
        self.active_camera: str | None = None
        self.no_bloom: bool = False
        self.events: deque[dict[str, Any]] = deque(maxlen=250)
        self._event_seq: int = 0

        # Replay playback state
        self._replay_queue: list[ToolCallRecord] = []
        self._replay_cursor: int = 0
        self._replay_source_name: str = ""
        self._replay_task: asyncio.Task[Any] | None = None

        # Coalescing state for interactive camera / time drags
        self._drag_lock = threading.Lock()
        self._drag_seq: int = 0

        # Connected WebSocket subscriber queues
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

        # Construct the thread-affine engine synchronously on the dedicated thread
        self._executor.submit(self._init_on_worker).result()

    def _init_on_worker(self) -> None:
        self._session = StudioSession(
            width=self.width,
            height=self.height,
            bake_ao_rays=self.bake_ao_rays,
            image_gen=self.image_gen,
        )
        self._mcp = McpStudioServer(self._session)

    @property
    def _s(self) -> StudioSession:
        assert self._session is not None
        return self._session

    @property
    def _m(self) -> McpStudioServer:
        assert self._mcp is not None
        return self._mcp

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in list(self._subscribers):
            if q.full():
                # Drop oldest frame message if client is falling behind
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(message)
            except Exception:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    async def _run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

    def _record_event(
        self,
        origin: str,
        tool: str,
        args: dict[str, Any],
        ok: bool,
        text: str,
        stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._event_seq += 1
        evt = {
            "id": self._event_seq,
            "timestamp": time.time(),
            "origin": origin,
            "tool": tool,
            "args_summary": _summarize_args(tool, args),
            "ok": ok,
            "text": text,
            "stats": stats or {},
            "revision": self.revision,
            "geometry_revision": self.geometry_revision,
        }
        self.events.append(evt)
        return evt

    def _build_frame_packet(
        self,
        img_bytes: bytes,
        fmt: str,
        stats: dict[str, Any],
        mode_override: str | None = None,
    ) -> FramePacket:
        cam = dict(self._s.engine.camera_state())
        mode = mode_override or str(cam.get("mode", "lit"))
        pkt = FramePacket(
            format=fmt,
            data_b64=base64.b64encode(img_bytes).decode("ascii"),
            mode=mode,
            width=int(stats.get("width", self.width)),
            height=int(stats.get("height", self.height)),
            stats=dict(stats),
            camera=cam,
            revision=self.revision,
            geometry_revision=self.geometry_revision,
        )
        self.last_frame = pkt
        return pkt

    def _snapshot_on_worker(self) -> dict[str, Any]:
        eng = self._s.engine
        screen = eng.screen()
        has_world = bool(screen)
        cam = dict(eng.camera_state()) if has_world else {}
        tree = list(eng.scene_tree()) if has_world else []
        defs = list(eng.definitions())
        src = eng.source() if defs else ""
        screens = parse_studio_screens(src) if src else []
        if screen and screen not in screens:
            screens.append(screen)
        cameras = [str(c) for c in (cam.get("cameras") or [])]
        active_pass = str(cam.get("pass", "final"))
        stats = dict(self.last_frame.stats) if self.last_frame else {}
        if has_world and "verify_overlaps" not in stats:
            try:
                cur_stats = dict(eng.set_view())
                stats = {**cur_stats, **stats}
            except Exception:
                pass
        verify_summary = _extract_verify_summary(stats) if has_world else None
        return {
            "session_id": self.session_id,
            "screen": screen,
            "screens": screens,
            "cameras": cameras,
            "active_camera": self.active_camera if self.active_camera in cameras else None,
            "active_pass": active_pass,
            "active_resource_id": self.active_resource_id,
            "no_bloom": self.no_bloom,
            "verify_summary": verify_summary,
            "has_world": has_world,
            "revision": self.revision,
            "geometry_revision": self.geometry_revision,
            "camera": cam,
            "stats": stats,
            "definitions": defs,
            "tree": tree,
            "source": src,
            "events": list(self.events),
            "replay": self.replay_status(),
            "subscribers": len(self._subscribers),
        }

    def replay_status(self) -> dict[str, Any]:
        return {
            "source": self._replay_source_name,
            "total": len(self._replay_queue),
            "cursor": self._replay_cursor,
            "playing": bool(self._replay_task and not self._replay_task.done()),
        }

    async def get_state(self) -> dict[str, Any]:
        return await self._run(self._snapshot_on_worker)

    async def load_resource(
        self,
        resource_id: str,
        path: Path,
        *,
        screen: str | None = None,
        base_dir: Path | None = None,
        origin: str = "ui",
    ) -> dict[str, Any]:
        """Reset project cleanly, configure relative asset base_dir, compile & render a `.studio` file."""

        def _op() -> tuple[ToolResult, FramePacket | None, dict[str, Any]]:
            code = path.read_text(encoding="utf-8")
            eng = self._s.engine
            try:
                eng.load_snapshot_json(EMPTY_PROJECT_JSON)
                eng.set_base_dir(str(base_dir or path.parent))
                stats = dict(eng.build(code))
                if screen:
                    stats = dict(eng.set_screen(screen))
                # Reset cuts, time, mode, and pass cleanly for the newly loaded resource
                eng.set_view(
                    mode="lit",
                    pass_name="final",
                    cuts=[1.0e6, 1.0e6, 1.0e6],
                    cuts_min=[-1.0e6, -1.0e6, -1.0e6],
                    time=0.0,
                )
                raw_png, rstats = eng.render_png(no_bloom=self.no_bloom)
                self.active_resource_id = resource_id
                self.active_camera = None
                self.revision += 1
                self.geometry_revision += 1
                self._s.replay.record(ToolCallRecord(tool="build", args={"code": code}))
                frame_pkt = self._build_frame_packet(bytes(raw_png), "png", dict(rstats))
                res = ToolResult(
                    ok=True,
                    text=self._s._format_summary(f"Loaded {resource_id}", dict(rstats)),
                    stats=dict(rstats),
                    png=bytes(raw_png),
                )
            except Exception as exc:
                frame_pkt = None
                res = ToolResult(ok=False, text=f"load_resource error ({resource_id}): {exc}")
            snap = self._snapshot_on_worker()
            return res, frame_pkt, snap

        res, frame_pkt, snap = await self._run(_op)
        evt = self._record_event(
            origin,
            "load_resource",
            {"id": resource_id, **({"screen": screen} if screen else {})},
            res.ok,
            res.text,
            res.stats,
        )
        snap["events"] = list(self.events)

        await self.broadcast({"type": "tool_event", "event": evt})
        if res.ok:
            if frame_pkt is not None:
                await self.broadcast(frame_pkt.to_message())
            await self.broadcast({"type": "state", "state": snap})
        else:
            await self.broadcast({"type": "error", "message": res.text, "context": "load_resource"})

        return {
            "ok": res.ok,
            "text": res.text,
            "stats": res.stats,
            "event": evt,
            "state": snap,
            "frame": frame_pkt.to_message() if frame_pkt else None,
        }

    async def execute_tool(
        self,
        tool: str,
        args: dict[str, Any],
        origin: str = "ui",
        frame_format: str = "png",
        quality: int = 85,
    ) -> dict[str, Any]:
        def _op() -> tuple[ToolResult, FramePacket | None, dict[str, Any]]:
            vargs = dict(args)
            if tool == "view" and "no_bloom" not in vargs and self.no_bloom:
                vargs["no_bloom"] = True
            res = self._s.dispatch(tool, vargs)
            frame_pkt: FramePacket | None = None
            if res.ok:
                self.revision += 1
                if tool in ("build", "add", "edit"):
                    self.geometry_revision += 1
                    self.active_camera = None
                elif tool == "view":
                    if args.get("time") is not None or args.get("screen"):
                        self.geometry_revision += 1
                    if args.get("screen"):
                        self.active_camera = None
                    if args.get("camera"):
                        self.active_camera = str(args["camera"])
                    elif any(args.get(k) is not None for k in ("eye", "target", "az", "el", "path")):
                        self.active_camera = None
                    if "no_bloom" in args and args.get("no_bloom") is not None:
                        self.no_bloom = bool(args["no_bloom"])

                if res.png is not None:
                    mode_override = args.get("mode") if tool == "view" else None
                    frame_pkt = self._build_frame_packet(
                        res.png,
                        "png",
                        res.stats,
                        mode_override=mode_override,
                    )
                elif tool in ("build", "add", "edit", "view") and self._s.engine.screen():
                    raw, stats = self._s.engine.render_frame(
                        frame_format, quality, no_bloom=self.no_bloom
                    )
                    frame_pkt = self._build_frame_packet(bytes(raw), frame_format, stats)
            snap = self._snapshot_on_worker()
            return res, frame_pkt, snap

        res, frame_pkt, snap = await self._run(_op)
        evt = self._record_event(origin, tool, args, res.ok, res.text, res.stats)
        snap["events"] = list(self.events)

        await self.broadcast({"type": "tool_event", "event": evt})
        if res.ok:
            if frame_pkt is not None:
                await self.broadcast(frame_pkt.to_message())
            if tool in ("build", "add", "edit") or (
                tool == "view"
                and (
                    args.get("screen")
                    or args.get("time") is not None
                    or args.get("camera")
                    or args.get("pass")
                    or args.get("pass_name")
                    or "no_bloom" in args
                )
            ):
                await self.broadcast({"type": "state", "state": snap})
            elif tool == "query" and (args.get("verify") or str(args.get("kind", "")).lower() == "verify"):
                rep = res.stats.get("verify")
                await self.broadcast({"type": "verify", "report": rep, "text": res.text})
            elif tool == "query" and args.get("pick") is not None:
                await self.broadcast({"type": "pick", "pick": args["pick"], "text": res.text})
            elif tool == "query":
                await self.broadcast({"type": "measure", "path": args.get("path", ""), "text": res.text})
        else:
            await self.broadcast({"type": "error", "message": res.text, "context": tool})

        return {
            "ok": res.ok,
            "text": res.text,
            "stats": res.stats,
            "event": evt,
            "state": snap,
            "frame": frame_pkt.to_message() if frame_pkt else None,
        }

    async def handle_mcp(self, req: dict[str, Any]) -> dict[str, Any]:
        method = req.get("method", "")
        params = req.get("params") or {}

        def _op() -> tuple[dict[str, Any], FramePacket | None, dict[str, Any] | None, dict[str, Any] | None]:
            resp = self._m.handle_request(req)
            if method != "tools/call":
                return resp, None, None, None
            tool_name = str(params.get("name", ""))
            tool_args = dict(params.get("arguments") or {})
            result_obj = resp.get("result") or {}
            is_err = bool(result_obj.get("isError", False))
            content = result_obj.get("content") or []
            text = ""
            img_b64: str | None = None
            for item in content:
                if item.get("type") == "text":
                    text = str(item.get("text", ""))
                elif item.get("type") == "image":
                    img_b64 = str(item.get("data", ""))

            frame_pkt: FramePacket | None = None
            if not is_err:
                self.revision += 1
                if tool_name in ("build", "add", "edit"):
                    self.geometry_revision += 1
                    self.active_camera = None
                elif tool_name == "view" and (tool_args.get("time") is not None or tool_args.get("screen")):
                    self.geometry_revision += 1

                if img_b64 is not None:
                    cam = dict(self._s.engine.camera_state()) if self._s.engine.screen() else {}
                    stats = dict(self._s.engine.set_view()) if self._s.engine.screen() else {}
                    frame_pkt = FramePacket(
                        format="png",
                        data_b64=img_b64,
                        mode=str(tool_args.get("mode") or cam.get("mode", "lit")),
                        width=int(cam.get("width", self.width)),
                        height=int(cam.get("height", self.height)),
                        stats=stats,
                        camera=cam,
                        revision=self.revision,
                        geometry_revision=self.geometry_revision,
                    )
                    self.last_frame = frame_pkt
                elif self._s.engine.screen() and tool_name in ("build", "add", "edit", "view"):
                    raw, stats = self._s.engine.render_frame("png", 90, no_bloom=self.no_bloom)
                    frame_pkt = self._build_frame_packet(bytes(raw), "png", stats)

            evt = self._record_event("mcp", tool_name, tool_args, not is_err, text)
            snap = self._snapshot_on_worker()
            return resp, frame_pkt, evt, snap

        resp, frame_pkt, evt, snap = await self._run(_op)
        if evt is not None:
            await self.broadcast({"type": "tool_event", "event": evt})
        if frame_pkt is not None:
            await self.broadcast(frame_pkt.to_message())
        if snap is not None and method == "tools/call":
            await self.broadcast({"type": "state", "state": snap})
        return resp

    async def interactive_camera(
        self,
        *,
        eye: list[float] | None = None,
        target: list[float] | None = None,
        fov: float | None = None,
        ortho: bool = False,
        az: float | None = None,
        el: float | None = None,
        cuts: Any = None,
        cuts_min: list[float] | None = None,
        mode: str | None = None,
        pass_name: str | None = None,
        camera_name: str | None = None,
        time_val: float | None = None,
        path: str | None = None,
        interactive: bool = False,
        quality: int = 80,
    ) -> FramePacket | None:
        with self._drag_lock:
            self._drag_seq += 1
            my_seq = self._drag_seq

        def _op() -> tuple[FramePacket | None, bool]:
            # Coalesce stale interactive drag frames when newer drag poses arrived
            if interactive:
                with self._drag_lock:
                    if my_seq != self._drag_seq:
                        return None, False

            eng = self._s.engine
            if not eng.screen():
                return None, False

            parsed_min, parsed_max = _parse_cuts(cuts, cuts_min)
            raster_mode = mode if mode not in (None, "sheet", "pathtrace", "webgl") else None
            geom_changed = time_val is not None
            state_changed = geom_changed or pass_name is not None or camera_name is not None

            if camera_name is not None:
                self.active_camera = camera_name
            elif any(v is not None for v in (eye, target, az, el, path)):
                self.active_camera = None

            eng.set_view(
                az=az,
                el=el,
                eye=eye,
                target=target,
                fov=fov,
                ortho=ortho,
                path=path,
                mode=raster_mode,
                cuts=parsed_max,
                cuts_min=parsed_min,
                time=time_val,
                pass_name=pass_name,
                camera_name=camera_name,
            )
            self.revision += 1
            if geom_changed:
                self.geometry_revision += 1

            if mode == "sheet":
                raw, stats = eng.render_sheet_png("lit", no_bloom=self.no_bloom)
                return self._build_frame_packet(bytes(raw), "png", stats, mode_override="sheet"), state_changed

            fmt = "jpeg" if interactive else "png"
            raw, stats = eng.render_frame(fmt, quality, no_bloom=self.no_bloom)
            return self._build_frame_packet(bytes(raw), fmt, stats), state_changed

        pkt, state_changed = await self._run(_op)
        if pkt is not None:
            await self.broadcast(pkt.to_message())
            if state_changed and not interactive:
                snap = await self.get_state()
                await self.broadcast({"type": "state", "state": snap})
        return pkt

    async def set_screen(self, screen: str) -> FramePacket:
        def _op() -> tuple[FramePacket, dict[str, Any]]:
            eng = self._s.engine
            eng.set_screen(screen)
            self.active_camera = None
            self.revision += 1
            self.geometry_revision += 1
            raw, stats = eng.render_frame("png", 90, no_bloom=self.no_bloom)
            pkt = self._build_frame_packet(bytes(raw), "png", stats)
            snap = self._snapshot_on_worker()
            return pkt, snap

        pkt, snap = await self._run(_op)
        await self.broadcast(pkt.to_message())
        await self.broadcast({"type": "state", "state": snap})
        return pkt

    async def set_camera_name(self, camera: str) -> FramePacket:
        def _op() -> tuple[FramePacket, dict[str, Any]]:
            eng = self._s.engine
            if not camera:
                # Reset to default scene camera by re-selecting current screen view
                self.active_camera = None
                eng.set_screen(eng.screen())
            else:
                eng.set_view(camera_name=camera)
                self.active_camera = camera
            self.revision += 1
            raw, stats = eng.render_frame("png", 90, no_bloom=self.no_bloom)
            pkt = self._build_frame_packet(bytes(raw), "png", stats)
            snap = self._snapshot_on_worker()
            return pkt, snap

        pkt, snap = await self._run(_op)
        await self.broadcast(pkt.to_message())
        await self.broadcast({"type": "state", "state": snap})
        return pkt

    async def set_pass(self, pass_name: str) -> FramePacket:
        def _op() -> tuple[FramePacket, dict[str, Any]]:
            eng = self._s.engine
            eng.set_view(pass_name=pass_name)
            self.revision += 1
            raw, stats = eng.render_frame("png", 90, no_bloom=self.no_bloom)
            pkt = self._build_frame_packet(bytes(raw), "png", stats)
            snap = self._snapshot_on_worker()
            return pkt, snap

        pkt, snap = await self._run(_op)
        await self.broadcast(pkt.to_message())
        await self.broadcast({"type": "state", "state": snap})
        return pkt

    async def set_bloom(self, no_bloom: bool) -> FramePacket | None:
        def _op() -> tuple[FramePacket | None, dict[str, Any]]:
            self.no_bloom = bool(no_bloom)
            eng = self._s.engine
            pkt = None
            if eng.screen():
                self.revision += 1
                raw, stats = eng.render_frame("png", 90, no_bloom=self.no_bloom)
                pkt = self._build_frame_packet(bytes(raw), "png", stats)
            snap = self._snapshot_on_worker()
            return pkt, snap

        pkt, snap = await self._run(_op)
        if pkt is not None:
            await self.broadcast(pkt.to_message())
        await self.broadcast({"type": "state", "state": snap})
        return pkt

    async def run_verify(
        self,
        *,
        tol_mm: float | None = None,
        gap_mm: float | None = None,
        check_internal: bool = False,
    ) -> dict[str, Any]:
        def _op() -> tuple[dict[str, Any], str]:
            rep = dict(
                self._s.engine.query_verify(
                    tol_mm=tol_mm,
                    gap_mm=gap_mm,
                    check_internal=check_internal,
                )
            )
            return rep, _format_verify_report(rep)

        rep, text = await self._run(_op)
        payload = {"type": "verify", "report": rep, "text": text}
        await self.broadcast(payload)
        return payload

    async def render_pathtrace(
        self,
        width: int = 512,
        height: int = 512,
        spp: int = 16,
        bounces: int = 5,
        pass_name: str | None = None,
        clamp: float | None = None,
        no_denoise: bool = False,
        no_bloom: bool | None = None,
    ) -> FramePacket:
        def _op() -> FramePacket:
            eng = self._s.engine
            eff_no_bloom = self.no_bloom if no_bloom is None else bool(no_bloom)
            raw, stats = eng.pathtrace_png(
                width=width,
                height=height,
                spp=spp,
                bounces=bounces,
                pass_name=pass_name,
                clamp=clamp,
                no_denoise=no_denoise,
                no_bloom=eff_no_bloom,
            )
            self.revision += 1
            return self._build_frame_packet(bytes(raw), "png", stats, mode_override="pathtrace")

        pkt = await self._run(_op)
        await self.broadcast(pkt.to_message())
        return pkt

    async def resize(self, width: int, height: int) -> FramePacket | None:
        def _op() -> FramePacket | None:
            eng = self._s.engine
            eng.resize(width, height)
            self.width = width
            self.height = height
            if not eng.screen():
                return None
            raw, stats = eng.render_frame("png", 90, no_bloom=self.no_bloom)
            return self._build_frame_packet(bytes(raw), "png", stats)

        pkt = await self._run(_op)
        if pkt is not None:
            await self.broadcast(pkt.to_message())
        return pkt

    async def pick_pixel(self, px: float, py: float) -> dict[str, Any]:
        def _op() -> str:
            return self._s.engine.query_pick(px, py)

        text = await self._run(_op)
        payload = {"type": "pick", "px": px, "py": py, "text": text}
        await self.broadcast(payload)
        return payload

    async def measure_path(self, path: str = "") -> dict[str, Any]:
        def _op() -> str:
            return self._s.engine.query_measure(path)

        text = await self._run(_op)
        payload = {"type": "measure", "path": path, "text": text}
        await self.broadcast(payload)
        return payload

    async def export_bytes(self, fmt: str) -> tuple[bytes, str, str]:
        fmt_l = fmt.lower()

        def _op() -> tuple[bytes, str, str]:
            eng = self._s.engine
            screen = eng.screen() or self.session_id
            if fmt_l in ("glb", "gltf"):
                return bytes(eng.export_bytes("glb")), "model/gltf-binary", f"{screen}.glb"
            if fmt_l in ("usda", "usd"):
                return bytes(eng.export_bytes("usda")), "text/plain; charset=utf-8", f"{screen}.usda"
            if fmt_l in ("html", "htm"):
                return bytes(eng.export_bytes("html")), "text/html; charset=utf-8", f"{screen}.html"
            if fmt_l == "png":
                raw, _ = eng.render_png(no_bloom=self.no_bloom)
                return bytes(raw), "image/png", f"{screen}.png"
            if fmt_l in ("studio", "src"):
                return eng.source().encode("utf-8"), "text/plain; charset=utf-8", f"{screen}.studio"
            if fmt_l in ("replay", "jsonl"):
                lines = "\n".join(r.to_json() for r in self._s.replay.records) + ("\n" if self._s.replay.records else "")
                return lines.encode("utf-8"), "application/x-ndjson", f"{screen}.replay.jsonl"
            raise ValueError(f"Unsupported export format '{fmt}'")

        return await self._run(_op)

    # ---- Replay Player ----

    async def load_replay(
        self,
        *,
        jsonl_text: str | None = None,
        path: str | Path | None = None,
        name: str = "replay.jsonl",
    ) -> dict[str, Any]:
        await self.stop_replay()
        if path is not None:
            p = Path(path)
            log = ReplayLog.load(p)
            self._replay_source_name = p.name
        elif jsonl_text is not None:
            records = [
                ToolCallRecord.from_json(line)
                for line in jsonl_text.splitlines()
                if line.strip()
            ]
            log = ReplayLog(records)
            self._replay_source_name = name
        else:
            raise ValueError("Provide either jsonl_text or path")
        self._replay_queue = list(log.records)
        self._replay_cursor = 0
        status = self.replay_status()
        await self.broadcast({"type": "replay_status", "replay": status})
        return status

    async def step_replay(self, count: int = 1) -> dict[str, Any]:
        executed = []
        for _ in range(max(1, count)):
            if self._replay_cursor >= len(self._replay_queue):
                break
            rec = self._replay_queue[self._replay_cursor]
            self._replay_cursor += 1
            res = await self.execute_tool(rec.tool, rec.args, origin="replay")
            executed.append({"index": self._replay_cursor - 1, "tool": rec.tool, "ok": res["ok"], "text": res["text"]})
            if not res["ok"]:
                break
        status = self.replay_status()
        await self.broadcast({"type": "replay_status", "replay": status})
        return {"executed": executed, "replay": status}

    async def play_replay(self, delay_ms: int = 400) -> dict[str, Any]:
        await self.stop_replay()
        delay_s = max(0.02, min(10.0, delay_ms / 1000.0))

        async def _runner() -> None:
            try:
                while self._replay_cursor < len(self._replay_queue):
                    out = await self.step_replay(1)
                    if not out["executed"] or not out["executed"][-1]["ok"]:
                        break
                    await asyncio.sleep(delay_s)
            except asyncio.CancelledError:
                pass
            finally:
                await self.broadcast({"type": "replay_status", "replay": self.replay_status()})

        self._replay_task = asyncio.create_task(_runner())
        status = self.replay_status()
        await self.broadcast({"type": "replay_status", "replay": status})
        return status

    async def stop_replay(self) -> dict[str, Any]:
        if self._replay_task and not self._replay_task.done():
            self._replay_task.cancel()
            try:
                await self._replay_task
            except asyncio.CancelledError:
                pass
        self._replay_task = None
        return self.replay_status()

    async def reset_replay(self) -> dict[str, Any]:
        await self.stop_replay()
        self._replay_cursor = 0
        status = self.replay_status()
        await self.broadcast({"type": "replay_status", "replay": status})
        return status

    def _teardown_on_worker(self) -> None:
        self._mcp = None
        self._session = None

    async def close(self) -> None:
        await self.stop_replay()
        try:
            await self._run(self._teardown_on_worker)
        except Exception:
            pass
        self._executor.shutdown(wait=True, cancel_futures=True)


class SessionManager:
    """Registry of active `StudioSessionWorker` instances."""

    def __init__(
        self,
        default_width: int = 768,
        default_height: int = 768,
        bake_ao_rays: int = 12,
        image_gen: ImageGenConfig | bool | None = None,
    ) -> None:
        self.default_width = default_width
        self.default_height = default_height
        self.bake_ao_rays = bake_ao_rays
        self.image_gen: ImageGenConfig = coerce_image_gen_config(image_gen)
        self._sessions: dict[str, StudioSessionWorker] = {}

    def get(self, session_id: str) -> StudioSessionWorker | None:
        return self._sessions.get(session_id)

    def get_or_create(
        self,
        session_id: str,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> StudioSessionWorker:
        if session_id not in self._sessions:
            self._sessions[session_id] = StudioSessionWorker(
                session_id=session_id,
                width=width or self.default_width,
                height=height or self.default_height,
                bake_ao_rays=self.bake_ao_rays,
                image_gen=self.image_gen,
            )
        return self._sessions[session_id]

    def list_sessions(self) -> list[dict[str, Any]]:
        return [
            {
                "session_id": sid,
                "created_at": w.created_at,
                "revision": w.revision,
                "geometry_revision": w.geometry_revision,
                "active_resource_id": w.active_resource_id,
                "subscribers": len(w._subscribers),
                "width": w.width,
                "height": w.height,
            }
            for sid, w in self._sessions.items()
        ]

    async def delete(self, session_id: str) -> bool:
        w = self._sessions.pop(session_id, None)
        if w is None:
            return False
        await w.close()
        return True

    async def close_all(self) -> None:
        for w in list(self._sessions.values()):
            await w.close()
        self._sessions.clear()
