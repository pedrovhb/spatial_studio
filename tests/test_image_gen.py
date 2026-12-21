"""Unit tests for strictly opt-in image generation, look-dev paintover, and asset post-processors."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any
import urllib.request

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from spatial_studio import (
    IMAGE_GEN_WORKFLOW_GUIDE,
    SYSTEM_PROMPT,
    ImageAssetResult,
    ImageGenClient,
    ImageGenConfig,
    McpStudioServer,
    SkydiveStudioAdapter,
    StudioSession,
)
from spatial_studio.server.app import create_app


def _make_png_bytes(arr: np.ndarray, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def _make_synthetic_pbr_quad(size: int = 64) -> bytes:
    half = size // 2
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    # TL: warm bronze albedo
    arr[:half, :half] = [190, 140, 70]
    # TR: flat +Z OpenGL tangent normal
    arr[:half, half:] = [128, 128, 255]
    # BL: roughness ~0.35
    arr[half:, :half] = [90, 90, 90]
    # BR: height ramp
    arr[half:, half:] = [210, 210, 210]
    return _make_png_bytes(arr, mode="RGB")


def _make_synthetic_alpha_atlas(size: int = 128) -> bytes:
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    # Three distinct opaque islands on transparent background
    arr[12:40, 14:46] = [200, 50, 50, 255]
    arr[14:44, 76:112] = [50, 180, 60, 255]
    arr[74:110, 36:92] = [60, 110, 220, 255]
    return _make_png_bytes(arr, mode="RGBA")


def _make_synthetic_chrome_strip(panel: int = 64) -> bytes:
    w = panel * 3
    h = panel
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:panel]
    cx, cy, r = panel * 0.5, panel * 0.5, panel * 0.42
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    inside = dist2 <= r * r
    # Three exposures: -3 EV (dark), 0 EV (mid), +3 EV (bright) to verify exposure auto-ordering
    for idx, val in enumerate([40, 120, 225]):
        patch = np.zeros((h, panel, 3), dtype=np.uint8)
        patch[inside] = [val, int(val * 0.9), int(val * 0.8)]
        # Small sun highlight near upper-left of chrome sphere
        sun = ((xx - (cx - r * 0.3)) ** 2 + (yy - (cy - r * 0.3)) ** 2) <= (r * 0.14) ** 2
        patch[sun] = [255, 250, 240] if idx > 0 else [180, 175, 165]
        arr[:, idx * panel : (idx + 1) * panel] = patch
    return _make_png_bytes(arr, mode="RGB")


def test_default_config_is_strictly_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SPATIAL_STUDIO_IMAGE_GEN", raising=False)
    monkeypatch.delenv("SPATIAL_STUDIO_IMAGE_GEN_MODEL", raising=False)
    monkeypatch.delenv("SPATIAL_STUDIO_IMAGE_GEN_QUALITY", raising=False)

    cfg = ImageGenConfig()
    assert cfg.enabled is False
    assert cfg.provider == "openai"
    assert cfg.model == "gpt-image-2.6-sunburst"
    assert cfg.quality == "medium"

    env_cfg = ImageGenConfig.from_env()
    assert env_cfg.enabled is False

    # Pure-procedural default StudioSession: 5 tools only, clean system prompt, imagine raises RuntimeError
    session = StudioSession(width=192, height=192, bake_ao_rays=2)
    assert session.image_gen.enabled is False
    assert {t["name"] for t in session.tool_schemas} == {"build", "add", "edit", "view", "query"}
    assert session.system_prompt == SYSTEM_PROMPT
    assert IMAGE_GEN_WORKFLOW_GUIDE not in session.system_prompt

    with pytest.raises(RuntimeError, match="ImageGenConfig\\(enabled=True\\)"):
        session.imagine(mode="generate", prompt="test", name="blocked")

    disp = session.dispatch("imagine", {"mode": "generate", "prompt": "test", "name": "blocked"})
    assert disp.ok is False
    assert "--enable-image-gen" in disp.text

    # Default McpStudioServer exposes exact original 5 tools
    mcp = McpStudioServer(session)
    listed = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert {t["name"] for t in listed["result"]["tools"]} == {"build", "add", "edit", "view", "query"}

    # Default SkydiveStudioAdapter exposes exact original 5 tools & prompt
    skydive = SkydiveStudioAdapter(session=session)
    assert {t["name"] for t in skydive.tool_schemas} == {"build", "add", "edit", "view", "query"}
    assert skydive.system_prompt == SYSTEM_PROMPT

    # Default FastAPI server keeps 5 tools on /mcp and reports image_gen_enabled=False
    app = create_app(width=192, height=192, bake_ao_rays=2)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["image_gen_enabled"] is False
        tools_resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 10, "method": "tools/list"}).json()
        assert {t["name"] for t in tools_resp["result"]["tools"]} == {"build", "add", "edit", "view", "query"}


def test_from_env_honors_opt_in_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPATIAL_STUDIO_IMAGE_GEN", "true")
    monkeypatch.setenv("SPATIAL_STUDIO_IMAGE_GEN_MODEL", "gpt-image-custom")
    monkeypatch.setenv("SPATIAL_STUDIO_IMAGE_GEN_QUALITY", "high")

    cfg = ImageGenConfig.from_env()
    assert cfg.enabled is True
    assert cfg.model == "gpt-image-custom"
    assert cfg.quality == "high"


def test_enabled_mcp_skydive_generate_and_blockout_edit_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-api-key-never-used-on-network")

    requests_seen: list[dict[str, Any]] = []
    gen_png = _make_png_bytes(np.full((64, 64, 3), [180, 120, 60], dtype=np.uint8), mode="RGB")
    edit_png = _make_png_bytes(np.full((48, 72, 3), [70, 130, 190], dtype=np.uint8), mode="RGB")

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHttpResponse:
        url = req.full_url
        auth = req.get_header("Authorization")
        assert auth == "Bearer dummy-api-key-never-used-on-network"
        assert timeout > 0
        body = req.data or b""
        requests_seen.append(
            {
                "url": url,
                "content_type": req.get_header("Content-type") or "",
                "body": body,
            }
        )
        if url.endswith("/images/generations"):
            payload = json.loads(body.decode("utf-8"))
            assert payload["model"] == "gpt-image-2.6-sunburst"
            assert payload["output_format"] == "png"
            return _FakeHttpResponse({"data": [{"b64_json": base64.b64encode(gen_png).decode("ascii")}]})
        if url.endswith("/images/edits"):
            assert b'name="image"' in body
            assert b"\x89PNG\r\n\x1a\n" in body
            return _FakeHttpResponse({"data": [{"b64_json": base64.b64encode(edit_png).decode("ascii")}]})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    cfg = ImageGenConfig(enabled=True, asset_dir=str(tmp_path / "assets"))
    session = StudioSession(width=192, height=192, bake_ao_rays=2, image_gen=cfg)

    # Enabled session exposes 6th tool `imagine` and appends workflow guide
    assert {t["name"] for t in session.tool_schemas} == {"build", "add", "edit", "view", "query", "imagine"}
    assert IMAGE_GEN_WORKFLOW_GUIDE in session.system_prompt

    mcp = McpStudioServer(session)
    listed = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert {t["name"] for t in listed["result"]["tools"]} == {"build", "add", "edit", "view", "query", "imagine"}

    skydive = SkydiveStudioAdapter(session=session)
    assert {t["name"] for t in skydive.tool_schemas} == {"build", "add", "edit", "view", "query", "imagine"}
    assert IMAGE_GEN_WORKFLOW_GUIDE in skydive.system_prompt

    # 1. Mocked `/v1/images/generations` via MCP `tools/call`
    gen_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "imagine",
                "arguments": {
                    "mode": "generate",
                    "prompt": "Art Deco brass filigree",
                    "name": "deco_concept",
                    "size": "1024x1024",
                    "transparent": True,
                },
            },
        }
    )
    assert not gen_resp["result"]["isError"]
    content_types = [c["type"] for c in gen_resp["result"]["content"]]
    assert "text" in content_types and "image" in content_types
    assert (tmp_path / "assets" / "deco_concept.png").is_file()

    # 2. Build a real 3D blockout and run `imagine(mode="edit", source_view="current")` paintover
    built = session.build(
        """
        mat wall #7d8b96 rough=0.7
        scene blockout {
          sky #223042 0.6 0 studio=1
          sun #fff2dc 2.5 -0.4 0.9 0.5
          camera 1.2 0.9 1.6 0 0.3 0 42
          group tower { box wall 0 0.3 0 0.5 0.6 0.5 bevel=0.02 }
        }
        """
    )
    assert built.ok, built.text

    paintover = session.imagine(
        mode="edit",
        prompt="Ligne Claire gouache paintover of the blockout tower",
        name="tower_paintover",
        source_view="current",
        size="1536x1024",
    )
    assert paintover.ok, paintover.text
    assert paintover.png is not None
    assert paintover.stats["width"] == 72 and paintover.stats["height"] == 48
    assert (tmp_path / "assets" / "_source_tower_paintover.png").is_file()
    assert (tmp_path / "assets" / "tower_paintover.png").is_file()
    assert len(requests_seen) == 2
    assert requests_seen[0]["url"].endswith("/images/generations")
    assert requests_seen[1]["url"].endswith("/images/edits")

    # 3. Verify clay source_view restores original viewport mode cleanly
    clay_edit = session.imagine(
        mode="edit",
        prompt="Paint clay silhouette into ceramic glaze",
        name="clay_glaze",
        source_view="clay",
    )
    assert clay_edit.ok, clay_edit.text
    assert session.engine.camera_state()["mode"] == "lit"


def test_postprocessors_pbr_2x2_alpha_atlas_and_chrome_hdri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-api-key-never-used-on-network")

    responses = [
        _make_synthetic_pbr_quad(64),
        _make_synthetic_alpha_atlas(128),
        _make_synthetic_chrome_strip(64),
    ]

    def fake_urlopen(_req: urllib.request.Request, timeout: float = 0.0) -> _FakeHttpResponse:
        assert timeout > 0
        png = responses.pop(0)
        return _FakeHttpResponse({"data": [{"b64_json": base64.b64encode(png).decode("ascii")}]})

    cfg = ImageGenConfig(enabled=True, asset_dir=str(tmp_path / "assets"))
    client = ImageGenClient(cfg, urlopen=fake_urlopen)

    # 1. pbr_2x2 splitting
    pbr_res: ImageAssetResult = client.generate(
        prompt="2x2 PBR quad", name="bronze_panel", postprocess="pbr_2x2"
    )
    assert pbr_res.postprocess == "pbr_2x2"
    for key in ("raw", "albedo", "normal", "rough", "height"):
        p = Path(pbr_res.files[key])
        assert p.is_file(), f"missing {key}: {p}"
    assert Image.open(pbr_res.files["albedo"]).size == (32, 32)
    assert Image.open(pbr_res.files["normal"]).size == (32, 32)
    assert Image.open(pbr_res.files["rough"]).mode == "L"
    assert Image.open(pbr_res.files["height"]).mode == "L"
    assert "linear=true" in pbr_res.dsl_snippet

    # 2. alpha_atlas connected-component splitting
    atlas_res: ImageAssetResult = client.generate(
        prompt="3 botanical specimens", name="botanical", transparent=True, postprocess="alpha_atlas"
    )
    assert atlas_res.metadata["island_count"] == 3
    for tag in ("01", "02", "03"):
        out_p = tmp_path / "assets" / f"botanical_{tag}.png"
        assert out_p.is_file(), f"expected {out_p}"
        im = Image.open(out_p)
        assert im.mode == "RGBA"
        assert im.width >= 20 and im.height >= 20

    # 3. chrome_hdri 3-EV unwrap -> valid Radiance .hdr loadable by Spatial Studio `sky { hdri: ... }`
    hdri_res: ImageAssetResult = client.generate(
        prompt="3-EV chrome ball strip", name="courtyard_probe", size="1536x1024", postprocess="chrome_hdri"
    )
    hdr_path = Path(hdri_res.files["hdri"])
    assert hdr_path.is_file()
    raw_hdr = hdr_path.read_bytes()
    assert raw_hdr.startswith(b"#?RADIANCE\n")
    assert hdri_res.metadata["dynamic_range_stops"] > 1.0
    assert 'hdri: "courtyard_probe.hdr"' in hdri_res.dsl_snippet

    # Confirm the generated .hdr compiles and renders cleanly via `sky { hdri: "..." }`
    session = StudioSession(width=160, height=160, bake_ao_rays=2, workdir=tmp_path / "assets")
    r = session.build(
        f"""
        mat chrome #e0e0e0 rough=0.12 metal=0.95
        scene hdri_check {{
          sky {{
            hdri: "{hdr_path.name}"
            env_exposure: 1.0
            env_bg: 1
          }}
          sun #fff4e2 2.0 -0.4 0.9 0.5
          camera 0.9 0.6 1.2 0 0.25 0 40
          ball chrome 0 0.25 0 0.24 n=24
        }}
        """
    )
    assert r.ok and r.png is not None, r.text
