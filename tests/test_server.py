"""End-to-end automated tests for the zero-GPU client-WebGPU Spatial Studio server."""

from __future__ import annotations

import os
import re
from pathlib import Path

from fastapi.testclient import TestClient

from spatial_studio.server.app import WEB_DIR, create_app
from spatial_studio.server.resources import discover_examples_dirs

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"
SERVER_DIR = REPO_ROOT / "python" / "spatial_studio" / "server"


def _make_client() -> TestClient:
    app = create_app(
        examples_dir=EXAMPLES_DIR,
        initial_scene=EXAMPLES_DIR / "b1_organic_sculpt.studio",
    )
    return TestClient(app)


def test_static_web_ui_wasm_mime_and_kiss_architecture() -> None:
    # KISS architectural mandate: NO WebGL2 fallback and NO server-side session manager
    assert not (WEB_DIR / "gl_viewer.js").exists()
    assert not (SERVER_DIR / "manager.py").exists()

    with _make_client() as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "Spatial Studio" in index_resp.text
        assert 'id="viewport"' in index_resp.text

        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/studio_page_sdk.js").status_code == 200
        assert client.get("/static/gl_viewer.js").status_code == 404

        # WASM JS glue and binary served with explicit application/wasm MIME type
        wasm_js = client.get("/static/wasm/studio_wasm.js")
        assert wasm_js.status_code == 200
        assert "export class StudioEngine" in wasm_js.text
        assert "extract_assets" in wasm_js.text

        wasm_bin = client.get("/static/wasm/studio_wasm_bg.wasm")
        assert wasm_bin.status_code == 200
        assert wasm_bin.headers["content-type"].startswith("application/wasm")
        assert wasm_bin.content[:4] == b"\x00asm"
        assert len(wasm_bin.content) > 100_000

        # Zero-GPU health endpoint
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["renderer"] == "client-webgpu"
        assert health["resources_count"] >= 30
        assert health["scenes_count"] >= 10
        assert health["initial_scene"] == "b1_organic_sculpt.studio"
        assert len(health["roots"]) >= 1

        # Backward-compatible /api/examples endpoints
        ex_list = client.get("/api/examples").json()["examples"]
        names = {e["name"] for e in ex_list}
        assert "b1_organic_sculpt.studio" in names

        ex_src = client.get("/api/examples/b1_organic_sculpt.studio").json()
        assert "scene organic_sculpt" in ex_src["source"]
        assert ex_src["code"] == ex_src["source"]


def test_recursive_multi_directory_auto_discovery_and_live_refresh(tmp_path: Path, monkeypatch) -> None:
    # 1. Default examples dir recursive discovery
    with _make_client() as client:
        res = client.get("/api/resources").json()
        assert res["total"] >= 30
        assert res["counts"]["total"] == res["total"]
        assert res["counts"]["scenes"] >= 10
        ids = {r["id"] for r in res["resources"]}
        kinds = {r["id"]: r["kind"] for r in res["resources"]}
        assert "v2_surveyor_lookdev.studio" in ids
        assert "airship_bridge/final_bridge.studio" in ids
        assert kinds["airship_bridge/final_bridge.studio"] == "scene"
        assert any(r["kind"] == "image" and "assets/" in r["id"] for r in res["resources"])

        # Metadata extraction checks
        lookdev = next(r for r in res["resources"] if r["id"] == "v2_surveyor_lookdev.studio")
        assert "main" in lookdev["screens"]
        assert "toon_ink" in lookdev["screens"]
        assert lookdev["default_screen"] == "main"
        assert lookdev["category"] == "v2 Showcase"

        # Query & category & kind filtering
        filtered_q = client.get("/api/resources", params={"q": "surveyor", "kind": "scene"}).json()
        assert any(r["id"] == "v2_surveyor_lookdev.studio" for r in filtered_q["resources"])
        assert all(r["kind"] == "scene" for r in filtered_q["resources"])

        r3 = client.get("/api/resources", params={"category": "Round 3"}).json()
        assert r3["total"] >= 1
        assert all(r["category"] == "Round 3" for r in r3["resources"])

        # Backward-compatible /api/examples also resolves nested scenes
        ex_nested = client.get("/api/examples/airship_bridge/final_bridge.studio")
        assert ex_nested.status_code == 200
        assert "scene " in ex_nested.json()["source"]

    # 2. Multi-directory roots + live refresh without server restart
    root_a = tmp_path / "pack_alpha"
    root_b = tmp_path / "pack_beta"
    (root_a / "sub").mkdir(parents=True)
    root_b.mkdir(parents=True)
    (root_a / "sub" / "one.studio").write_text(
        "// Alpha scene\nmat m #aabbcc rough=0.3\nscene main {\n  box m 0 0.1 0 0.2 0.2 0.2\n}\n",
        encoding="utf-8",
    )
    (root_b / "two.studio").write_text(
        "# Beta scene\nmat m #ccaa88 rough=0.4\nscene beta {\n  ball m 0 0.2 0 0.2\n}\n",
        encoding="utf-8",
    )

    app_multi = create_app(examples_dirs=[root_a, root_b])
    with TestClient(app_multi) as client:
        data1 = client.get("/api/resources").json()
        ids1 = {r["id"] for r in data1["resources"]}
        assert "pack_alpha/sub/one.studio" in ids1
        assert "pack_beta/two.studio" in ids1
        assert len(data1["roots"]) == 2

        # Live auto-discovery: drop a new .studio file and call GET /api/resources again
        (root_b / "three_live.studio").write_text(
            "// Live dropped scene\nmat m #88ccaa rough=0.3\nscene live {\n  box m 0 0.1 0 0.3 0.2 0.3\n}\n",
            encoding="utf-8",
        )
        data2 = client.get("/api/resources").json()
        ids2 = {r["id"] for r in data2["resources"]}
        assert "pack_beta/three_live.studio" in ids2

    # 3. SPATIAL_STUDIO_EXAMPLES_DIRS env var support
    monkeypatch.setenv("SPATIAL_STUDIO_EXAMPLES_DIRS", f"{root_a}{os.pathsep}{root_b}")
    env_roots = discover_examples_dirs()
    assert [r.path for r in env_roots] == [root_a.resolve(), root_b.resolve()]


def test_scene_source_and_relative_asset_resolution(tmp_path: Path) -> None:
    # 1. Built-in nested airship_bridge/final_bridge.studio + relative companion PNG textures
    with _make_client() as client:
        src_resp = client.get("/api/resources/source/airship_bridge/final_bridge.studio")
        assert src_resp.status_code == 200
        src_data = src_resp.json()
        assert src_data["id"] == "airship_bridge/final_bridge.studio"
        assert "assets/celestial_chart.png" in src_data["source"]

        asset_resp = client.get(
            "/api/resources/asset/airship_bridge/final_bridge.studio",
            params={"path": "assets/celestial_chart.png"},
        )
        assert asset_resp.status_code == 200
        assert asset_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Companion image raw file serving
        images = client.get("/api/resources", params={"kind": "image"}).json()["resources"]
        assert images
        raw_img = client.get(f"/api/resources/file/{images[0]['id']}")
        assert raw_img.status_code == 200
        assert len(raw_img.content) > 100

        # JSON text mode on /api/resources/file for .studio
        json_src = client.get("/api/resources/file/b1_organic_sculpt.studio", params={"format": "json"})
        assert json_src.status_code == 200
        assert "scene organic_sculpt" in json_src.json()["source"]

    # 2. Isolated nested scene: scene-relative asset priority + root-dir fallback (including .hdr)
    root = tmp_path / "nested_examples"
    sub = root / "gallery_room"
    (sub / "textures").mkdir(parents=True)
    (root / "shared").mkdir(parents=True)
    (sub / "textures" / "panel.png").write_bytes(b"\x89PNG\r\n\x1a\nSCENE_LOCAL_PANEL")
    (root / "shared" / "studio.hdr").write_bytes(b"#?RADIANCE\nROOT_FALLBACK_HDR\n")
    (sub / "framed_panel.studio").write_text(
        'image panel_img "textures/panel.png"\n'
        'env "shared/studio.hdr"\n'
        "mat panel_mat { color = sample(panel_img, u, v) }\n"
        "scene main { box panel_mat 0 0.25 0 0.5 0.4 0.04 }\n",
        encoding="utf-8",
    )

    app = create_app(examples_dir=root)
    with TestClient(app) as client:
        r_local = client.get(
            "/api/resources/asset/gallery_room/framed_panel.studio",
            params={"path": "textures/panel.png"},
        )
        assert r_local.status_code == 200
        assert b"SCENE_LOCAL_PANEL" in r_local.content

        r_root = client.get(
            "/api/resources/asset/gallery_room/framed_panel.studio",
            params={"path": "shared/studio.hdr"},
        )
        assert r_root.status_code == 200
        assert b"ROOT_FALLBACK_HDR" in r_root.content

        r_missing = client.get(
            "/api/resources/asset/gallery_room/framed_panel.studio",
            params={"path": "textures/nonexistent.png"},
        )
        assert r_missing.status_code == 404


def test_path_traversal_and_symlink_escape_rejection(tmp_path: Path) -> None:
    root = tmp_path / "examples_safe"
    root.mkdir()
    outside = tmp_path / "secret.studio"
    outside.write_text("scene secret { box #fff 0 0 0 1 1 1 }\n", encoding="utf-8")
    outside_img = tmp_path / "secret.png"
    outside_img.write_bytes(b"\x89PNG\r\n\x1a\nSECRET")

    (root / "ok.studio").write_text(
        "mat m #99aabb rough=0.3\nscene ok { box m 0 0.1 0 0.3 0.2 0.3 }\n",
        encoding="utf-8",
    )
    # Symlinks escaping root must be hidden & rejected
    (root / "escape.studio").symlink_to(outside)
    (root / "escape.png").symlink_to(outside_img)

    app = create_app(examples_dir=root)
    with TestClient(app) as client:
        listed = {r["id"] for r in client.get("/api/resources").json()["resources"]}
        assert "ok.studio" in listed
        assert "escape.studio" not in listed
        assert "escape.png" not in listed

        for url in (
            "/api/resources/source/%2e%2e/secret.studio",
            "/api/resources/source/escape.studio",
            "/api/resources/file/%2e%2e/secret.studio",
            "/api/resources/file/escape.studio",
            "/api/resources/file/escape.png",
            "/pages/%2e%2e/secret.studio",
            "/pages/escape.studio",
            "/api/resources/page/%2e%2e/secret.studio",
            "/api/examples/%2e%2e/secret.studio",
            "/api/examples/escape.studio",
        ):
            r = client.get(url)
            assert r.status_code in (400, 404), f"Expected 400/404 for {url}, got {r.status_code}"

        for bad_asset in ("../secret.png", "../../etc/passwd", "/etc/passwd", "escape.png", "sub/../../secret.png"):
            r = client.get("/api/resources/asset/ok.studio", params={"path": bad_asset})
            assert r.status_code in (400, 404), f"Expected 400/404 for asset {bad_asset}, got {r.status_code}"


def test_custom_page_auto_discovery_and_client_webgpu_sdk(tmp_path: Path) -> None:
    # 1. Built-in reference custom page for v2_surveyor_lookdev.studio
    with _make_client() as client:
        res = client.get("/api/resources", params={"q": "v2_surveyor_lookdev"}).json()
        lookdev = next(r for r in res["resources"] if r["id"] == "v2_surveyor_lookdev.studio")
        assert lookdev["custom_page"] is not None
        assert lookdev["custom_page"]["url"] == "/pages/v2_surveyor_lookdev.html"
        assert lookdev["custom_page"]["path"] == "v2_surveyor_lookdev.html"

        src = client.get("/api/resources/source/v2_surveyor_lookdev.studio").json()
        assert src["custom_page"]["url"] == "/pages/v2_surveyor_lookdev.html"

        page_resp = client.get(lookdev["custom_page"]["url"])
        assert page_resp.status_code == 200
        assert "studio_page_sdk.js" in page_resp.text
        assert "createStudioPage" in page_resp.text
        assert "<canvas" in page_resp.text
        assert "Surveyor" in page_resp.text

        sdk_resp = client.get("/static/studio_page_sdk.js")
        assert sdk_resp.status_code == 200
        for fn in (
            "createStudioPage",
            "getContext",
            "fetchSceneSource",
            "preloadSceneAssets",
            "requestParentAction",
        ):
            assert f"export async function {fn}" in sdk_resp.text or f"export function {fn}" in sdk_resp.text

    # 2. Priority order: (a) # page: directive > (b) <stem>.html > (c) subfolder index.html
    root = tmp_path / "custom_pages_root"
    sub_dir = root / "workshop"
    sub_dir.mkdir(parents=True)
    (root / "index.html").write_text("<html>root index</html>", encoding="utf-8")
    (root / "plain_root.studio").write_text(
        "mat m #8899aa\nscene main { box m 0 0.1 0 0.2 0.2 0.2 }\n",
        encoding="utf-8",
    )

    (sub_dir / "index.html").write_text("<html>subfolder index</html>", encoding="utf-8")
    (sub_dir / "fallback_sub.studio").write_text(
        "mat m #8899aa\nscene main { box m 0 0.1 0 0.2 0.2 0.2 }\n",
        encoding="utf-8",
    )

    (sub_dir / "stem_match.html").write_text("<html>stem match page</html>", encoding="utf-8")
    (sub_dir / "stem_match.studio").write_text(
        "mat m #8899aa\nscene main { box m 0 0.1 0 0.2 0.2 0.2 }\n",
        encoding="utf-8",
    )

    (sub_dir / "directive_target.html").write_text("<html>directive page</html>", encoding="utf-8")
    (sub_dir / "has_directive.html").write_text("<html>ignored stem</html>", encoding="utf-8")
    (sub_dir / "has_directive.studio").write_text(
        "# page: directive_target.html\n// Scene with directive\nmat m #8899aa\nscene main { box m 0 0.1 0 0.2 0.2 0.2 }\n",
        encoding="utf-8",
    )

    # Traversal directive must be rejected (falls back to None)
    (root / "bad_directive.studio").write_text(
        "// page: ../outside.html\nmat m #8899aa\nscene main { box m 0 0.1 0 0.2 0.2 0.2 }\n",
        encoding="utf-8",
    )

    app = create_app(examples_dir=root)
    with TestClient(app) as client:
        items = {r["id"]: r for r in client.get("/api/resources", params={"kind": "scene"}).json()["resources"]}
        assert items["plain_root.studio"]["custom_page"] is None
        assert items["bad_directive.studio"]["custom_page"] is None
        assert items["workshop/fallback_sub.studio"]["custom_page"]["url"] == "/pages/workshop/index.html"
        assert items["workshop/stem_match.studio"]["custom_page"]["url"] == "/pages/workshop/stem_match.html"
        assert items["workshop/has_directive.studio"]["custom_page"]["url"] == "/pages/workshop/directive_target.html"

        assert "directive page" in client.get("/pages/workshop/directive_target.html").text
        assert "subfolder index" in client.get("/api/resources/page/workshop/index.html").text


def test_mobile_responsive_ui_touch_and_dom_integrity() -> None:
    with _make_client() as client:
        html = client.get("/").text
        css = client.get("/static/styles.css").text
        app_js = client.get("/static/app.js").text

        # Mobile viewport meta, bottom tab bar, custom-page toggle, offline assets (no external CDN)
        assert 'name="viewport"' in html
        assert "viewport-fit=cover" in html
        assert 'class="mobile-tabbar"' in html
        assert 'id="customPageControls"' in html
        assert 'id="customPageFrame"' in html
        assert "cdn." not in html and "unpkg.com" not in html and "jsdelivr.net" not in html

        # Responsive breakpoints, 100dvh, safe-area-inset, >=44px touch targets, touch-action
        assert "@media (max-width: 1100px)" in css
        assert "@media (max-width: 768px)" in css
        assert "100dvh" in css
        assert "safe-area-inset" in css
        assert "44px" in css
        assert "touch-action: none" in css

        # Pure client-side WebGPU hooks, touch gestures, progressive PT, and direct browser exports
        assert "StudioEngine" in app_js and "extract_assets" in app_js
        assert "pathtrace_step" in app_js and "render_frame" in app_js
        assert "export_glb" in app_js and "export_usda" in app_js
        assert "attachOrbit" in app_js
        orbit_js = client.get("/static/orbit.js").text
        assert "pointerdown" in orbit_js and "pointermove" in orbit_js

        # Responsiveness architecture: coalesced RAF, GPU backpressure, adaptive scale, yieldPaint, AO toggle
        assert "wait_gpu_done" in app_js and "gpuBusy" in app_js
        assert "yieldPaint" in app_js and "interactiveScale" in app_js
        assert "set_ao_rays" in app_js and 'id="aoToggleBtn"' in html
        assert "loading-spinner" in html and "studio-spin" in css
        assert "setTimeout(() => {" not in app_js or "runVerifier({ focusInspector: false })" not in app_js

        # Embedded custom-page SDK mirrors coalesced RAF, GPU fence, adaptive scale, and yieldPaint
        sdk_js = client.get("/static/studio_page_sdk.js").text
        assert "wait_gpu_done" in sdk_js and "gpuBusy" in sdk_js
        assert "yieldPaint" in sdk_js and "interactiveScale" in sdk_js

        # WASM bindings expose real GPU completion fence and runtime AO control
        wasm_js = client.get("/static/wasm/studio_wasm.js").text
        assert "wait_gpu_done(" in wasm_js
        assert "set_ao_rays(" in wasm_js
        assert "ao_rays(" in wasm_js

        # Strict DOM ID audit: every $("...") in app.js must exist in index.html
        html_ids = set(re.findall(r'\bid="([^"]+)"', html))
        js_ids = set(re.findall(r'\$\("([^"]+)"\)', app_js))
        missing = sorted(js_ids - html_ids)
        assert not missing, f"app.js references missing HTML element IDs: {missing}"
