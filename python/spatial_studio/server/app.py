"""FastAPI + WebSocket server exposing Spatial Studio 3D Resource Browser, IDE, hybrid viewport, custom pages, live HTTP MCP, and replay watch."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Sequence

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from spatial_studio.image_gen import ImageGenConfig, coerce_image_gen_config
from spatial_studio.server.manager import SessionManager, StudioSessionWorker
from spatial_studio.server.resources import (
    PathTraversalError,
    ResourceCatalog,
    ThumbnailEngine,
    choose_asset_base_dir,
    discover_examples_dirs,
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _default_examples_dir() -> Path:
    roots = discover_examples_dirs()
    return roots[0].path


# ---- Pydantic Request Models ----


class CreateSessionReq(BaseModel):
    session_id: str | None = None
    width: int | None = None
    height: int | None = None
    example: str | None = None
    resource: str | None = None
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
    screen: str | None = None


class LoadResourceReq(BaseModel):
    id: str
    screen: str | None = None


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
    examples_dirs: Sequence[str | Path] | None = None,
    initial_scene: str | Path | None = None,
    initial_replay: str | Path | None = None,
    width: int = 768,
    height: int = 768,
    bake_ao_rays: int = 12,
    image_gen: ImageGenConfig | bool | None = None,
    thumb_cache_dir: str | Path = "/tmp/spatial_studio_thumbs",
) -> FastAPI:
    roots = discover_examples_dirs(examples_dir=examples_dir, examples_dirs=examples_dirs)
    catalog = ResourceCatalog(roots)
    thumb_engine = ThumbnailEngine(cache_dir=thumb_cache_dir)
    ex_dir = catalog.primary_root
    image_gen_cfg = coerce_image_gen_config(image_gen)
    manager = SessionManager(
        default_width=width,
        default_height=height,
        bake_ao_rays=bake_ao_rays,
        image_gen=image_gen_cfg,
    )

    def _list_examples() -> list[dict[str, Any]]:
        data = catalog.scan(kind="scene")
        return [
            {
                "id": item["id"],
                "name": item["name"] if not item["folder"] and not catalog.multi_root else item["id"],
                "filename": item["name"],
                "stem": item["stem"],
                "title": item["title"],
                "folder": item["folder"],
                "category": item["category"],
                "bytes": item["bytes"],
                "lines": item["lines"],
                "description": item["description"],
                "screens": item["screens"],
                "default_screen": item["default_screen"],
                "has_animation": item["has_animation"],
                "custom_page": item["custom_page"],
            }
            for item in data["resources"]
        ]

    def _resolve_scene_or_http(name_or_id: str) -> tuple[Path, Path, str]:
        try:
            root, path, res_id = catalog.resolve_scene(name_or_id)
            return root.path, path, res_id
        except PathTraversalError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _resolve_any_or_http(resource_id: str) -> tuple[Path, Path]:
        try:
            root, path = catalog.resolve_path(resource_id)
            return root.path, path
        except PathTraversalError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    async def _load_scene_into_worker(
        worker: StudioSessionWorker,
        scene_path: Path,
        resource_id: str,
        *,
        root_path: Path | None = None,
        screen: str | None = None,
        origin: str = "ui",
    ) -> dict[str, Any]:
        code = scene_path.read_text(encoding="utf-8")
        base_dir = choose_asset_base_dir(scene_path, code, root_path=root_path)
        return await worker.load_resource(
            resource_id=resource_id,
            path=scene_path,
            screen=screen,
            base_dir=base_dir,
            origin=origin,
        )

    async def _bootstrap_default_session() -> None:
        worker = manager.get_or_create("default")
        if initial_scene is not None:
            raw_p = Path(initial_scene)
            loaded = False
            if raw_p.is_file():
                resolved = raw_p.resolve()
                res_id = resolved.name
                matched_root: Path | None = None
                for r in catalog.roots:
                    r_res = r.path.resolve()
                    if resolved.is_relative_to(r_res):
                        rel = resolved.relative_to(r_res).as_posix()
                        res_id = f"{r.label}/{rel}" if catalog.multi_root else rel
                        matched_root = r.path
                        break
                await _load_scene_into_worker(
                    worker, resolved, res_id, root_path=matched_root, origin="init"
                )
                loaded = True
            else:
                try:
                    root, path, res_id = catalog.resolve_scene(str(initial_scene))
                    await _load_scene_into_worker(
                        worker, path, res_id, root_path=root.path, origin="init"
                    )
                    loaded = True
                except (PathTraversalError, FileNotFoundError):
                    pass
            if not loaded and raw_p.exists():
                code = raw_p.read_text(encoding="utf-8")
                await worker.execute_tool("build", {"code": code, "render": True}, origin="init")
        elif initial_replay is None:
            # Auto-load first preferred lightweight showcase scene so viewport opens ready
            preferred = (
                "v2_surveyor_lookdev.studio",
                "b1_organic_sculpt.studio",
                "b3_apothecary_workbench.studio",
            )
            loaded = False
            for cand in preferred:
                try:
                    root, path, res_id = catalog.resolve_scene(cand)
                    await _load_scene_into_worker(
                        worker, path, res_id, root_path=root.path, origin="init"
                    )
                    loaded = True
                    break
                except (PathTraversalError, FileNotFoundError):
                    continue
            if not loaded:
                scenes = catalog.scan(kind="scene")["resources"]
                if scenes:
                    first = scenes[0]
                    try:
                        root, path, res_id = catalog.resolve_scene(first["id"])
                        await _load_scene_into_worker(
                            worker, path, res_id, root_path=root.path, origin="init"
                        )
                    except (PathTraversalError, FileNotFoundError):
                        pass

        if initial_replay is not None:
            rp = Path(initial_replay)
            if rp.is_file():
                await worker.load_replay(path=rp)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await _bootstrap_default_session()
        yield
        await manager.close_all()
        thumb_engine.close()

    app = FastAPI(
        title="Spatial Studio Server",
        version="0.2.0",
        description="Hybrid WebGPU + WebGL2 3D/4D procedural resource browser, IDE, and live agent watch server.",
        lifespan=lifespan,
    )
    app.state.manager = manager
    app.state.catalog = catalog
    app.state.thumb_engine = thumb_engine
    app.state.examples_dir = ex_dir
    app.state.examples_dirs = [r.path for r in catalog.roots]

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
        scan_all = catalog.scan()
        scene_count = sum(1 for r in scan_all["resources"] if r["kind"] == "scene")
        return {
            "status": "ok",
            "sessions": len(manager.list_sessions()),
            "examples": scene_count,
            "resources": scan_all["total"],
            "roots": scan_all["roots"],
            "image_gen_enabled": image_gen_cfg.enabled,
        }

    # ---- Recursive Auto-Discovery Resource Catalog & Custom Pages ----

    @app.get("/api/resources")
    async def list_resources(
        q: str | None = Query(default=None),
        category: str | None = Query(default=None),
        kind: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return catalog.scan(q=q, category=category, kind=kind)

    @app.get("/api/resources/file/{resource_id:path}")
    async def get_resource_file(
        resource_id: str,
        format: str | None = Query(default=None),
    ) -> Response:
        _, path = _resolve_any_or_http(resource_id)
        if format == "json" and path.suffix.lower() in (".studio", ".usda", ".json", ".txt", ".html", ".htm"):
            return JSONResponse(
                {
                    "id": resource_id,
                    "name": path.name,
                    "code": path.read_text(encoding="utf-8", errors="replace"),
                }
            )
        return FileResponse(path)

    @app.get("/api/resources/thumb/{resource_id:path}")
    async def get_resource_thumb(resource_id: str) -> Response:
        root_path, path = _resolve_any_or_http(resource_id)
        try:
            png_bytes, cache_hit = await asyncio.to_thread(
                thumb_engine.get_thumbnail_bytes,
                path,
                root_path=root_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Thumbnail render failed: {exc}") from exc
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "Cache-Control": "public, max-age=60",
                "X-Thumb-Cache": "HIT" if cache_hit else "MISS",
            },
        )

    @app.get("/pages/{page_path:path}")
    async def serve_custom_page(page_path: str) -> Response:
        _, path = _resolve_any_or_http(page_path)
        return FileResponse(path)

    @app.get("/api/resources/page/{page_path:path}")
    async def serve_custom_page_api(page_path: str) -> Response:
        _, path = _resolve_any_or_http(page_path)
        return FileResponse(path)

    # ---- Backward-Compatible Examples Endpoints ----

    @app.get("/api/examples")
    async def list_examples() -> dict[str, Any]:
        return {"examples": _list_examples()}

    @app.get("/api/examples/{name:path}")
    async def get_example(name: str) -> dict[str, Any]:
        _, p, res_id = _resolve_scene_or_http(name)
        return {"id": res_id, "name": p.name, "code": p.read_text(encoding="utf-8")}

    # ---- Sessions ----

    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"sessions": manager.list_sessions()}

    @app.post("/api/sessions")
    async def create_session(req: CreateSessionReq) -> dict[str, Any]:
        sid = req.session_id or f"s{len(manager.list_sessions()) + 1}"
        worker = manager.get_or_create(sid, width=req.width, height=req.height)
        target_res = req.resource or req.example
        if target_res:
            root_path, p, res_id = _resolve_scene_or_http(target_res)
            await _load_scene_into_worker(worker, p, res_id, root_path=root_path, origin="api")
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

    @app.post("/api/sessions/{sid}/load_resource")
    async def load_resource(sid: str, req: LoadResourceReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        root_path, p, res_id = _resolve_scene_or_http(req.id)
        out = await _load_scene_into_worker(
            worker,
            p,
            res_id,
            root_path=root_path,
            screen=req.screen,
            origin="ui",
        )
        out["resource"] = catalog.get_resource_meta(res_id)
        return out

    @app.post("/api/sessions/{sid}/load_example")
    async def load_example(sid: str, req: LoadExampleReq) -> dict[str, Any]:
        worker = _get_worker(sid)
        root_path, p, res_id = _resolve_scene_or_http(req.name)
        return await _load_scene_into_worker(
            worker,
            p,
            res_id,
            root_path=root_path,
            screen=req.screen,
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
                    elif mtype == "load_resource":
                        rid = str(msg.get("id", ""))
                        root_path, path, res_id = catalog.resolve_scene(rid)
                        await _load_scene_into_worker(
                            worker,
                            path,
                            res_id,
                            root_path=root_path,
                            screen=msg.get("screen"),
                            origin="ui",
                        )
                    elif mtype == "screen":
                        await worker.set_screen(str(msg.get("screen", "")))
                    elif mtype == "camera_name":
                        await worker.set_camera_name(str(msg.get("camera", "")))
                    elif mtype == "pass":
                        await worker.set_pass(str(msg.get("pass", "final")))
                    elif mtype == "bloom":
                        await worker.set_bloom(bool(msg.get("no_bloom", False)))
                    elif mtype == "verify":
                        await worker.run_verify(
                            tol_mm=msg.get("tol_mm"),
                            gap_mm=msg.get("gap_mm"),
                            check_internal=bool(msg.get("check_internal", False)),
                        )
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
                            clamp_val = msg.get("clamp")
                            await worker.render_pathtrace(
                                width=int(msg.get("width", 512)),
                                height=int(msg.get("height", 512)),
                                spp=int(msg.get("spp", 16)),
                                bounces=int(msg.get("bounces", 5)),
                                pass_name=msg.get("pass"),
                                clamp=float(clamp_val) if clamp_val not in (None, "") else None,
                                no_denoise=bool(msg.get("no_denoise", False)),
                                no_bloom=msg.get("no_bloom"),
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
