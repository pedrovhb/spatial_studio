"""FastAPI + WebSocket server exposing Spatial Studio IDE, hybrid 3D viewport, live HTTP MCP, and replay watch."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from spatial_studio.image_gen import ImageGenConfig, coerce_image_gen_config
from spatial_studio.server.manager import SessionManager, StudioSessionWorker

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _default_examples_dir() -> Path:
    # Support editable repo layout (<repo>/examples) and cwd fallback
    candidates = [
        Path(__file__).resolve().parents[3] / "examples",
        Path.cwd() / "examples",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


# ---- Pydantic Request Models ----


class CreateSessionReq(BaseModel):
    session_id: str | None = None
    width: int | None = None
    height: int | None = None
    example: str | None = None
    code: str | None = None


class BuildReq(BaseModel):
    code: str
    render: bool = True


class AddReq(BaseModel):
    name: str
    code: str
    render: bool = True


class EditReq(BaseModel):
    name: str
    find: str
    replace: str
    render: bool = True


class ViewReq(BaseModel):
    model_config = {"populate_by_name": True}
    screen: str | None = None
    camera: str | None = None
    mode: str | None = None
    pass_name: str | None = Field(default=None, alias="pass")
    az: float | None = None
    el: float | None = None
    eye: list[float] | None = None
    target: list[float] | None = None
    fov: float | None = None
    ortho: bool = False
    path: str | None = None
    cuts: Any = None
    cuts_min: list[float] | None = None
    time: float | None = None
    frames: int = 12
    t0: float = 0.0
    t1: float | None = None
    spp: int = 16
    bounces: int = 5
    no_bloom: bool = False
    clamp: float | None = None
    no_denoise: bool = False


class QueryReq(BaseModel):
    path: str = ""
    pick: list[float] | None = None
    read_source: str | None = None
    kind: str | None = None
    verify: bool = False
    tol_mm: float | None = None
    gap_mm: float | None = None
    check_internal: bool = False


class ToolCallReq(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    origin: str = "api"


class LoadExampleReq(BaseModel):
    name: str


class ReplayLoadReq(BaseModel):
    jsonl: str | None = None
    path: str | None = None
    name: str = "replay.jsonl"


class ReplayStepReq(BaseModel):
    count: int = 1


class ReplayPlayReq(BaseModel):
    delay_ms: int = 400


# ---- Application Factory ----


def create_app(
    *,
    examples_dir: str | Path | None = None,
    initial_scene: str | Path | None = None,
    initial_replay: str | Path | None = None,
    width: int = 768,
    height: int = 768,
    bake_ao_rays: int = 12,
    image_gen: ImageGenConfig | bool | None = None,
) -> FastAPI:
    ex_dir = Path(examples_dir) if examples_dir is not None else _default_examples_dir()
    image_gen_cfg = coerce_image_gen_config(image_gen)
    manager = SessionManager(
        default_width=width,
        default_height=height,
        bake_ao_rays=bake_ao_rays,
        image_gen=image_gen_cfg,
    )

    def _list_examples() -> list[dict[str, Any]]:
        if not ex_dir.is_dir():
            return []
        items = []
        for p in sorted(ex_dir.glob("*.studio")):
            first_comment = ""
            try:
                for line in p.read_text(encoding="utf-8").splitlines()[:6]:
                    s = line.strip()
                    if s.startswith("#"):
                        first_comment = s.lstrip("# ").strip()
                        break
            except Exception:
                pass
            items.append(
                {
                    "name": p.name,
                    "stem": p.stem,
                    "bytes": p.stat().st_size,
                    "description": first_comment,
                }
            )
        return items

    def _resolve_example(name: str) -> Path:
        safe_name = Path(name).name
        if not safe_name.endswith(".studio"):
            safe_name += ".studio"
        p = ex_dir / safe_name
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"Example '{name}' not found")
        return p

    async def _bootstrap_default_session() -> None:
        worker = manager.get_or_create("default")
        if initial_scene is not None:
            p = Path(initial_scene)
            if not p.is_file() and (ex_dir / p.name).is_file():
                p = ex_dir / p.name
            if not p.is_file() and (ex_dir / f"{p.name}.studio").is_file():
                p = ex_dir / f"{p.name}.studio"
            if p.is_file():
                code = p.read_text(encoding="utf-8")
                await worker.execute_tool("build", {"code": code, "render": True}, origin="init")
        elif initial_replay is None:
            # Auto-load first lightweight example if available so viewport opens ready
            for preferred in ("b1_organic_sculpt.studio", "b3_apothecary_workbench.studio"):
                cand = ex_dir / preferred
                if cand.is_file():
                    await worker.execute_tool(
                        "build",
                        {"code": cand.read_text(encoding="utf-8"), "render": True},
                        origin="init",
                    )
                    break

        if initial_replay is not None:
            rp = Path(initial_replay)
            if rp.is_file():
                await worker.load_replay(path=rp)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await _bootstrap_default_session()
        yield
        await manager.close_all()

    app = FastAPI(
        title="Spatial Studio Server",
        version="0.1.0",
        description="Hybrid WebGPU + WebGL2 3D/4D procedural modeling IDE and live agent watch server.",
        lifespan=lifespan,
    )
    app.state.manager = manager
    app.state.examples_dir = ex_dir

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    async def index() -> Response:
        idx = WEB_DIR / "index.html"
        if not idx.is_file():
            return JSONResponse({"status": "ok", "message": "Spatial Studio API active (web UI missing)"})
        return FileResponse(idx)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "sessions": len(manager.list_sessions()),
            "examples": len(_list_examples()),
            "image_gen_enabled": image_gen_cfg.enabled,
        }

    @app.get("/api/examples")
    async def list_examples() -> dict[str, Any]:
        return {"examples": _list_examples()}

    @app.get("/api/examples/{name}")
    async def get_example(name: str) -> dict[str, Any]:
        p = _resolve_example(name)
        return {"name": p.name, "code": p.read_text(encoding="utf-8")}

    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"sessions": manager.list_sessions()}

    @app.post("/api/sessions")
    async def create_session(req: CreateSessionReq) -> dict[str, Any]:
        sid = req.session_id or f"s{len(manager.list_sessions()) + 1}"
        worker = manager.get_or_create(sid, width=req.width, height=req.height)
        if req.example:
            p = _resolve_example(req.example)
            await worker.execute_tool("build", {"code": p.read_text(encoding="utf-8"), "render": True}, origin="api")
        elif req.code:
            await worker.execute_tool("build", {"code": req.code, "render": True}, origin="api")
        return {"session_id": sid, "state": await worker.get_state()}

    @app.delete("/api/sessions/{sid}")
    async def delete_session(sid: str) -> dict[str, Any]:
        if sid == "default":
            raise HTTPException(status_code=400, detail="Cannot delete default session")
        deleted = await manager.delete(sid)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session '{sid}' not found")
        return {"deleted": sid}

    def _get_worker(sid: str) -> StudioSessionWorker:
        return manager.get_or_create(sid)

    @app.get("/api/sessions/{sid}/state")
    async def get_session_state(sid: str) -> dict[str, Any]:
        worker = _get_worker(sid)
        state = await worker.get_state()
        return {
            "state": state,
            "frame": worker.last_frame.to_message() if worker.last_frame else None,
        }

    @app.post("/api/sessions/{sid}/load_example")
    async def load_example(sid: str, req: LoadExampleReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        p = _resolve_example(req.name)
        return await worker.execute_tool(
            "build",
            {"code": p.read_text(encoding="utf-8"), "render": True},
            origin="ui",
        )

    @app.post("/api/sessions/{sid}/build")
    async def session_build(sid: str, req: BuildReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        return await worker.execute_tool("build", req.model_dump(), origin="api")

    @app.post("/api/sessions/{sid}/add")
    async def session_add(sid: str, req: AddReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        return await worker.execute_tool("add", req.model_dump(), origin="api")

    @app.post("/api/sessions/{sid}/edit")
    async def session_edit(sid: str, req: EditReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        return await worker.execute_tool("edit", req.model_dump(), origin="api")

    @app.post("/api/sessions/{sid}/view")
    async def session_view(sid: str, req: ViewReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        args = {k: v for k, v in req.model_dump().items() if v is not None}
        return await worker.execute_tool("view", args, origin="api")

    @app.post("/api/sessions/{sid}/query")
    async def session_query(sid: str, req: QueryReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        args = {k: v for k, v in req.model_dump().items() if v is not None}
        return await worker.execute_tool("query", args, origin="api")

    @app.post("/api/sessions/{sid}/tool")
    async def session_tool(sid: str, req: ToolCallReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        return await worker.execute_tool(req.tool, req.args, origin=req.origin)

    @app.post("/api/sessions/{sid}/mcp")
    async def session_mcp(sid: str, request: Request) -> JSONResponse:
        worker = _get_worker(sid)
        body = await request.json()
        resp = await worker.handle_mcp(body)
        return JSONResponse(resp)

    @app.post("/mcp")
    async def default_mcp(request: Request) -> JSONResponse:
        worker = _get_worker("default")
        body = await request.json()
        resp = await worker.handle_mcp(body)
        return JSONResponse(resp)

    @app.post("/api/sessions/{sid}/replay/load")
    async def replay_load(sid: str, req: ReplayLoadReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        try:
            status = await worker.load_replay(jsonl_text=req.jsonl, path=req.path, name=req.name)
            return {"ok": True, "replay": status}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/sessions/{sid}/replay/step")
    async def replay_step(sid: str, req: ReplayStepReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        return await worker.step_replay(count=req.count)

    @app.post("/api/sessions/{sid}/replay/play")
    async def replay_play(sid: str, req: ReplayPlayReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        return {"ok": True, "replay": await worker.play_replay(delay_ms=req.delay_ms)}

    @app.post("/api/sessions/{sid}/replay/stop")
    async def replay_stop(sid: str) -> dict[str, Any]:
        worker = _get_worker(sid)
        return {"ok": True, "replay": await worker.stop_replay()}

    @app.post("/api/sessions/{sid}/replay/reset")
    async def replay_reset(sid: str) -> dict[str, Any]:
        worker = _get_worker(sid)
        return {"ok": True, "replay": await worker.reset_replay()}

    @app.get("/api/sessions/{sid}/export/{fmt}")
    async def session_export(sid: str, fmt: str) -> Response:
        worker = _get_worker(sid)
        try:
            data, media_type, filename = await worker.export_bytes(fmt)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return Response(
            content=data,
            media_type=media_type,
            headers={
                "Content-Disposition": f'inline; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    @app.websocket("/ws/{sid}")
    async def session_ws(websocket: WebSocket, sid: str) -> None:
        await websocket.accept()
        worker = _get_worker(sid)
        queue = worker.subscribe()

        # Send initial state and last frame right away
        try:
            init_state = await worker.get_state()
            await websocket.send_json({"type": "state", "state": init_state})
            if worker.last_frame is not None:
                await websocket.send_json(worker.last_frame.to_message())
        except Exception as exc:
            await websocket.send_json({"type": "error", "message": str(exc), "context": "init"})

        async def _sender() -> None:
            while True:
                msg = await queue.get()
                await websocket.send_json(msg)

        sender_task = asyncio.create_task(_sender())
        try:
            while True:
                msg = await websocket.receive_json()
                mtype = msg.get("type", "")
                try:
                    if mtype == "ping":
                        await websocket.send_json({"type": "pong", "ts": msg.get("ts")})
                    elif mtype == "camera":
                        await worker.interactive_camera(
                            eye=msg.get("eye"),
                            target=msg.get("target"),
                            fov=msg.get("fov"),
                            ortho=bool(msg.get("ortho", False)),
                            az=msg.get("az"),
                            el=msg.get("el"),
                            interactive=bool(msg.get("interactive", False)),
                            quality=int(msg.get("quality", 80)),
                        )
                    elif mtype == "mode":
                        mode = str(msg.get("mode", "lit"))
                        if mode == "pathtrace":
                            await worker.render_pathtrace(
                                width=int(msg.get("width", 512)),
                                height=int(msg.get("height", 512)),
                                spp=int(msg.get("spp", 16)),
                                bounces=int(msg.get("bounces", 5)),
                            )
                        else:
                            await worker.interactive_camera(mode=mode, interactive=False)
                    elif mtype == "cuts":
                        await worker.interactive_camera(
                            cuts=msg.get("cuts"),
                            cuts_min=msg.get("cuts_min"),
                            interactive=bool(msg.get("interactive", False)),
                        )
                    elif mtype == "time":
                        await worker.interactive_camera(
                            time_val=float(msg.get("time", 0.0)),
                            interactive=bool(msg.get("interactive", False)),
                        )
                    elif mtype == "focus":
                        await worker.interactive_camera(
                            path=str(msg.get("path", "")),
                            az=msg.get("az"),
                            el=msg.get("el"),
                            interactive=False,
                        )
                    elif mtype == "pick":
                        await worker.pick_pixel(float(msg.get("px", 0.0)), float(msg.get("py", 0.0)))
                    elif mtype == "measure":
                        await worker.measure_path(str(msg.get("path", "")))
                    elif mtype == "build":
                        await worker.execute_tool(
                            "build",
                            {"code": str(msg.get("code", "")), "render": True},
                            origin="ui",
                        )
                    elif mtype == "resize":
                        await worker.resize(
                            int(msg.get("width", 768)),
                            int(msg.get("height", 768)),
                        )
                    elif mtype == "refresh_state":
                        snap = await worker.get_state()
                        await websocket.send_json({"type": "state", "state": snap})
                    else:
                        await websocket.send_json(
                            {"type": "error", "message": f"Unknown WS message type '{mtype}'", "context": "ws"}
                        )
                except Exception as exc:
                    await websocket.send_json({"type": "error", "message": str(exc), "context": mtype})
        except WebSocketDisconnect:
            pass
        finally:
            sender_task.cancel()
            worker.unsubscribe(queue)
            try:
                await sender_task
            except asyncio.CancelledError:
                pass

    return app
