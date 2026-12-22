"""Zero-GPU FastAPI server for the client-side WebGPU Spatial Studio 3D Browser.

Serves:
- Static frontend + compiled WebGPU WASM bundle (`/static/*` with `application/wasm` MIME type)
- Live multi-directory auto-discovered `.studio` scenes, companion assets, and custom HTML pages
- Strict root-containment validation on every resource, asset, and custom-page endpoint
"""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any, Sequence

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from spatial_studio.server.resources import (
    PathTraversalError,
    ResourceCatalog,
    discover_examples_dirs,
)

# Guarantee explicit WebAssembly & ES module MIME types across all platforms
mimetypes.init()
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class WasmStaticFiles(StaticFiles):
    """StaticFiles mount that enforces `application/wasm` Content-Type for `.wasm` modules."""

    async def get_response(self, path: str, scope: Any) -> Response:
        resp = await super().get_response(path, scope)
        if path.lower().endswith(".wasm") and resp.status_code == 200:
            resp.headers["content-type"] = "application/wasm"
        return resp


def create_app(
    *,
    examples_dir: str | Path | None = None,
    examples_dirs: Sequence[str | Path] | None = None,
    initial_scene: str | Path | None = None,
) -> FastAPI:
    roots = discover_examples_dirs(examples_dir=examples_dir, examples_dirs=examples_dirs)
    catalog = ResourceCatalog(roots)
    initial_scene_id = catalog.resolve_initial_scene_id(initial_scene)

    app = FastAPI(
        title="Spatial Studio Server",
        version="0.3.0",
        description="Zero-GPU resource discovery & static asset server for client-side WebGPU Spatial Studio.",
    )
    app.state.catalog = catalog
    app.state.examples_dir = catalog.primary_root
    app.state.examples_dirs = [r.path for r in catalog.roots]
    app.state.initial_scene = initial_scene_id

    if WEB_DIR.is_dir():
        app.mount("/static", WasmStaticFiles(directory=str(WEB_DIR)), name="static")

    def _resolve_any_or_http(resource_id: str) -> tuple[Path, Path]:
        try:
            root, path = catalog.resolve_path(resource_id)
            return root.path, path
        except PathTraversalError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/")
    async def index() -> Response:
        idx = WEB_DIR / "index.html"
        if not idx.is_file():
            return JSONResponse(
                {"status": "ok", "renderer": "client-webgpu", "message": "Spatial Studio API active"}
            )
        return FileResponse(idx)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        scan_all = catalog.scan()
        return {
            "status": "ok",
            "renderer": "client-webgpu",
            "roots": scan_all["roots"],
            "resources_count": scan_all["total"],
            "scenes_count": scan_all["counts"]["scenes"],
            "initial_scene": initial_scene_id,
        }

    @app.get("/api/resources")
    async def list_resources(
        q: str | None = Query(default=None),
        category: str | None = Query(default=None),
        kind: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return catalog.scan(q=q, category=category, kind=kind)

    @app.get("/api/resources/source/{resource_id:path}")
    async def get_resource_source(resource_id: str) -> dict[str, Any]:
        try:
            return catalog.resolve_scene_source(resource_id)
        except PathTraversalError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/resources/asset/{resource_id:path}")
    async def get_resource_asset(
        resource_id: str,
        path: str = Query(..., min_length=1, description="Relative companion asset path referenced in .studio"),
    ) -> Response:
        try:
            _, asset_path = catalog.resolve_scene_asset(resource_id, path)
        except PathTraversalError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(asset_path)

    @app.get("/api/resources/file/{resource_id:path}")
    async def get_resource_file(
        resource_id: str,
        format: str | None = Query(default=None),
    ) -> Response:
        _, file_path = _resolve_any_or_http(resource_id)
        if format == "json" and file_path.suffix.lower() in (
            ".studio",
            ".usda",
            ".json",
            ".txt",
            ".html",
            ".htm",
        ):
            return JSONResponse(
                {
                    "id": resource_id,
                    "name": file_path.name,
                    "source": file_path.read_text(encoding="utf-8", errors="replace"),
                }
            )
        return FileResponse(file_path)

    @app.get("/pages/{page_path:path}")
    async def serve_custom_page(page_path: str) -> Response:
        _, file_path = _resolve_any_or_http(page_path)
        return FileResponse(file_path)

    @app.get("/api/resources/page/{page_path:path}")
    async def serve_custom_page_api(page_path: str) -> Response:
        _, file_path = _resolve_any_or_http(page_path)
        return FileResponse(file_path)

    @app.get("/api/examples")
    async def list_examples() -> dict[str, Any]:
        data = catalog.scan(kind="scene")
        return {"examples": data["resources"]}

    @app.get("/api/examples/{name:path}")
    async def get_example(name: str) -> dict[str, Any]:
        try:
            info = catalog.resolve_scene_source(name)
        except PathTraversalError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"id": info["id"], "name": info["name"], "source": info["source"], "code": info["source"]}

    return app
