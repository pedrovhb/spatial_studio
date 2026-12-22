"""End-to-end automated tests for the FastAPI + WebSocket hybrid Spatial Studio server."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from fastapi.testclient import TestClient

from spatial_studio.server.app import create_app

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _make_client() -> TestClient:
    app = create_app(
        examples_dir=EXAMPLES_DIR,
        initial_scene=EXAMPLES_DIR / "b1_organic_sculpt.studio",
        width=256,
        height=256,
        bake_ao_rays=4,
    )
    return TestClient(app)


def test_static_web_ui_and_examples_api() -> None:
    with _make_client() as client:
        assert client.get("/").status_code == 200
        assert "Spatial Studio" in client.get("/").text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/gl_viewer.js").status_code == 200

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["examples"] >= 4

        ex_list = client.get("/api/examples").json()["examples"]
        names = {e["name"] for e in ex_list}
        assert "b1_organic_sculpt.studio" in names

        ex_src = client.get("/api/examples/b1_organic_sculpt.studio").json()
        assert "scene organic_sculpt" in ex_src["code"]


def test_rest_session_tools_and_exports() -> None:
    with _make_client() as client:
        created = client.post(
            "/api/sessions",
            json={
                "session_id": "test-s1",
                "width": 256,
                "height": 256,
                "code": (
                    "mat brass #c99a44 rough=0.25 metal=0.92\n"
                    "scene tiny {\n"
                    "  sky #182230 0.7 0 studio=1\n"
                    "  sun #fff2dc 2.5 -0.4 0.9 0.5\n"
                    "  camera 0.9 0.7 1.1 0 0.2 0 40\n"
                    "  group pedestal { box brass 0 0.1 0 0.4 0.2 0.4 bevel=0.01 }\n"
                    "}\n"
                ),
            },
        )
        assert created.status_code == 200
        st = created.json()["state"]
        assert st["screen"] == "tiny"
        assert st["has_world"] is True
        assert len(st["tree"]) == 1

        # Add + Edit via REST
        r_add = client.post(
            "/api/sessions/test-s1/add",
            json={"name": "tiny", "code": "  group top_disc { disc brass 0 0.22 0 0.16 inner_r=0.04 h=0.02 }"},
        ).json()
        assert r_add["ok"], r_add["text"]
        assert len(r_add["state"]["tree"]) == 2

        r_edit = client.post(
            "/api/sessions/test-s1/edit",
            json={"name": "tiny", "find": "0.16", "replace": "0.19"},
        ).json()
        assert r_edit["ok"], r_edit["text"]

        # Query measure & pick
        r_q = client.post("/api/sessions/test-s1/query", json={"path": "top_disc"}).json()
        assert r_q["ok"] and "top_disc" in r_q["text"]

        # Export GLB, USDA, HTML, PNG, studio, replay
        glb_resp = client.get("/api/sessions/test-s1/export/glb")
        assert glb_resp.status_code == 200
        glb = glb_resp.content
        assert glb[:4] == b"glTF"
        json_len, json_type = struct.unpack("<II", glb[12:20])
        assert json_type == 0x4E4F534A
        gltf_doc = json.loads(glb[20 : 20 + json_len].decode("utf-8"))
        assert len(gltf_doc["nodes"]) >= 2
        assert sum(1 for n in gltf_doc["nodes"] if "mesh" in n) == 2

        assert client.get("/api/sessions/test-s1/export/usda").text.startswith("#usda 1.0")
        assert "webgl2" in client.get("/api/sessions/test-s1/export/html").text
        assert client.get("/api/sessions/test-s1/export/png").content[:8] == b"\x89PNG\r\n\x1a\n"
        assert "scene tiny" in client.get("/api/sessions/test-s1/export/studio").text
        assert "build" in client.get("/api/sessions/test-s1/export/replay").text

        assert client.delete("/api/sessions/test-s1").status_code == 200


def test_websocket_interactive_and_live_mcp_broadcast() -> None:
    with _make_client() as client:
        # 1. Verify HTTP MCP initialize & tools/list
        init = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).json()
        assert init["result"]["serverInfo"]["name"] == "spatial-studio"

        tools = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()
        assert {t["name"] for t in tools["result"]["tools"]} == {"build", "add", "edit", "view", "query"}

        # 2. Open WebSocket viewer on default session
        with client.websocket_connect("/ws/default") as ws:
            msg_state = ws.receive_json()
            assert msg_state["type"] == "state"
            assert msg_state["state"]["screen"] == "organic_sculpt"

            msg_frame = ws.receive_json()
            assert msg_frame["type"] == "frame"
            assert msg_frame["format"] == "png"
            assert len(msg_frame["data"]) > 100

            # Interactive camera drag -> JPEG frame
            ws.send_json({"type": "camera", "az": 50, "el": 24, "interactive": True, "quality": 80})
            drag_frame = ws.receive_json()
            assert drag_frame["type"] == "frame"
            assert drag_frame["format"] == "jpeg"

            # Settle camera -> PNG frame
            ws.send_json({"type": "camera", "az": 55, "el": 24, "interactive": False})
            settle_frame = ws.receive_json()
            assert settle_frame["type"] == "frame"
            assert settle_frame["format"] == "png"

            # Mode switch (clay) + bidirectional cut + pick
            ws.send_json({"type": "mode", "mode": "clay"})
            clay_frame = ws.receive_json()
            assert clay_frame["type"] == "frame" and clay_frame["mode"] == "clay"

            ws.send_json({"type": "cuts", "cuts": ["+x=0.25", "-z=-1.0"], "interactive": False})
            cut_frame = ws.receive_json()
            assert cut_frame["type"] == "frame"

            ws.send_json({"type": "pick", "px": 128, "py": 128})
            pick_msg = ws.receive_json()
            assert pick_msg["type"] == "pick"
            assert "Hit " in pick_msg["text"] or "No hit." in pick_msg["text"]

            # 3. External MCP tool call must broadcast live tool_event + frame + state to WS viewer!
            mcp_resp = client.post(
                "/api/sessions/default/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {
                        "name": "edit",
                        "arguments": {
                            "name": "organic_sculpt",
                            "find": "camera 1.12 1.14 1.62 0.0 0.74 0.0 38",
                            "replace": "camera 1.18 1.20 1.68 0.0 0.74 0.0 38",
                        },
                    },
                },
            ).json()
            assert not mcp_resp["result"]["isError"]

            received_types = set()
            for _ in range(3):
                m = ws.receive_json()
                received_types.add(m["type"])
                if m["type"] == "tool_event":
                    assert m["event"]["origin"] == "mcp"
                    assert m["event"]["tool"] == "edit"
            assert {"tool_event", "frame", "state"} <= received_types


def test_replay_player_endpoints() -> None:
    with _make_client() as client:
        jsonl = "\n".join(
            [
                json.dumps(
                    {
                        "tool": "build",
                        "args": {
                            "code": (
                                "mat m #88aacc rough=0.3\n"
                                "scene rep {\n"
                                "  sky #182230 0.7 0 studio=1\n"
                                "  sun #fff 2.2 -0.3 0.9 0.4\n"
                                "  group base { box m 0 0.1 0 0.5 0.2 0.5 }\n"
                                "}\n"
                            )
                        },
                    }
                ),
                json.dumps(
                    {
                        "tool": "add",
                        "args": {"name": "rep", "code": "  group cap { ball m 0 0.35 0 0.15 }"},
                    }
                ),
            ]
        )
        loaded = client.post(
            "/api/sessions/replay-s/replay/load",
            json={"jsonl": jsonl, "name": "demo.jsonl"},
        ).json()
        assert loaded["ok"] and loaded["replay"]["total"] == 2

        step1 = client.post("/api/sessions/replay-s/replay/step", json={"count": 1}).json()
        assert step1["replay"]["cursor"] == 1
        assert step1["executed"][0]["ok"]

        step2 = client.post("/api/sessions/replay-s/replay/step", json={"count": 1}).json()
        assert step2["replay"]["cursor"] == 2
        st = client.get("/api/sessions/replay-s/state").json()["state"]
        assert len(st["tree"]) == 2

        reset = client.post("/api/sessions/replay-s/replay/reset").json()
        assert reset["replay"]["cursor"] == 0


# ---- Wave 3: 3D Web Resource Browser, Custom Pages & Mobile/Touch Tests ----


def _png_dimensions(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def test_recursive_multi_directory_auto_discovery_and_live_refresh(tmp_path: Path, monkeypatch) -> None:
    # 1. Default examples dir recursive discovery
    with _make_client() as client:
        res = client.get("/api/resources").json()
        assert res["total"] >= 30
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

        # Query & category filtering
        filtered_q = client.get("/api/resources", params={"q": "surveyor", "kind": "scene"}).json()
        assert any(r["id"] == "v2_surveyor_lookdev.studio" for r in filtered_q["resources"])
        assert all(r["kind"] == "scene" for r in filtered_q["resources"])

        r3 = client.get("/api/resources", params={"category": "Round 3"}).json()
        assert r3["total"] >= 1
        assert all(r["category"] == "Round 3" for r in r3["resources"])

        # Backward-compatible /api/examples also lists nested scenes
        ex_nested = client.get("/api/examples/airship_bridge/final_bridge.studio")
        assert ex_nested.status_code == 200
        assert "scene " in ex_nested.json()["code"]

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

    app_multi = create_app(
        examples_dirs=[root_a, root_b],
        width=256,
        height=256,
        bake_ao_rays=2,
        thumb_cache_dir=tmp_path / "thumbs_multi",
    )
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
    import os
    from spatial_studio.server.resources import discover_examples_dirs

    monkeypatch.setenv("SPATIAL_STUDIO_EXAMPLES_DIRS", f"{root_a}{os.pathsep}{root_b}")
    env_roots = discover_examples_dirs()
    assert [r.path for r in env_roots] == [root_a.resolve(), root_b.resolve()]


def test_path_traversal_rejection(tmp_path: Path) -> None:
    root = tmp_path / "examples_safe"
    root.mkdir()
    outside = tmp_path / "secret.studio"
    outside.write_text("scene secret { box #fff 0 0 0 1 1 1 }\n", encoding="utf-8")
    (root / "ok.studio").write_text(
        "mat m #99aabb rough=0.3\nscene ok { box m 0 0.1 0 0.3 0.2 0.3 }\n",
        encoding="utf-8",
    )
    # Symlink escaping root must be rejected
    escape_link = root / "escape.studio"
    escape_link.symlink_to(outside)

    app = create_app(
        examples_dir=root,
        width=192,
        height=192,
        bake_ao_rays=2,
        thumb_cache_dir=tmp_path / "thumbs_sec",
    )
    with TestClient(app) as client:
        # Symlink escaping root is hidden from catalog scan
        listed = {r["id"] for r in client.get("/api/resources").json()["resources"]}
        assert "ok.studio" in listed
        assert "escape.studio" not in listed

        # URL-encoded traversal attempts on GET endpoints
        for url in (
            "/api/resources/file/%2e%2e/secret.studio",
            "/api/resources/thumb/%2e%2e/secret.studio",
            "/pages/%2e%2e/secret.studio",
            "/api/resources/page/%2e%2e/secret.studio",
            "/api/examples/%2e%2e/secret.studio",
            "/api/resources/file/escape.studio",
            "/pages/escape.studio",
        ):
            r = client.get(url)
            assert r.status_code in (400, 404), f"Expected 400/404 for {url}, got {r.status_code}"

        # Raw traversal & absolute paths in JSON POST payloads
        for bad_id in ("../secret.studio", "/etc/passwd", "sub/../../secret.studio", "escape.studio"):
            r_res = client.post("/api/sessions/default/load_resource", json={"id": bad_id})
            assert r_res.status_code in (400, 404)
            r_ex = client.post("/api/sessions/default/load_example", json={"name": bad_id})
            assert r_ex.status_code in (400, 404)


def test_thumbnail_generation_and_disk_cache(tmp_path: Path) -> None:
    app = create_app(
        examples_dir=EXAMPLES_DIR,
        initial_scene=EXAMPLES_DIR / "b1_organic_sculpt.studio",
        width=256,
        height=256,
        bake_ao_rays=4,
        thumb_cache_dir=tmp_path / "thumb_cache",
    )
    with TestClient(app) as client:
        r1 = client.get("/api/resources/thumb/b1_organic_sculpt.studio")
        assert r1.status_code == 200
        assert r1.headers.get("X-Thumb-Cache") == "MISS"
        w, h = _png_dimensions(r1.content)
        assert (w, h) == (360, 240)

        r2 = client.get("/api/resources/thumb/b1_organic_sculpt.studio")
        assert r2.status_code == 200
        assert r2.headers.get("X-Thumb-Cache") == "HIT"
        assert r2.content == r1.content

        # Companion image thumbnail
        images = client.get("/api/resources", params={"kind": "image"}).json()["resources"]
        assert images
        img_id = images[0]["id"]
        ri = client.get(f"/api/resources/thumb/{img_id}")
        assert ri.status_code == 200
        assert ri.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_nested_scene_load_and_relative_asset_resolution(tmp_path: Path) -> None:
    # 1. Built-in nested airship_bridge/final_bridge.studio loads cleanly with textures
    with _make_client() as client:
        resp = client.post(
            "/api/sessions/nested-s/load_resource",
            json={"id": "airship_bridge/final_bridge.studio"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"], body.get("text")
        assert body["state"]["active_resource_id"] == "airship_bridge/final_bridge.studio"
        assert body["state"]["has_world"] is True
        assert "missing" not in body.get("text", "").lower()

    # 2. Isolated nested scene with a local relative PNG texture
    from PIL import Image

    root = tmp_path / "nested_examples"
    sub = root / "gallery_room"
    (sub / "textures").mkdir(parents=True)
    img = Image.new("RGBA", (32, 32), (180, 120, 60, 255))
    img.save(sub / "textures" / "panel.png")

    (sub / "framed_panel.studio").write_text(
        'image panel_img "textures/panel.png"\n'
        "mat panel_mat {\n"
        "  color = sample(panel_img, u, v)\n"
        "  rough = 0.45\n"
        "}\n"
        "scene main {\n"
        "  sky #182230 0.7 0 studio=1\n"
        "  sun #fff2dc 2.4 -0.4 0.9 0.5\n"
        "  camera 0.8 0.5 1.1 0 0.25 0 40\n"
        "  group frame { box panel_mat 0 0.25 0 0.5 0.4 0.04 }\n"
        "}\n",
        encoding="utf-8",
    )
    app = create_app(
        examples_dir=root,
        width=256,
        height=256,
        bake_ao_rays=2,
        thumb_cache_dir=tmp_path / "thumbs_nested",
    )
    with TestClient(app) as client:
        r = client.post(
            "/api/sessions/tex-s/load_resource",
            json={"id": "gallery_room/framed_panel.studio"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["ok"], data.get("text")
        assert data["state"]["screen"] == "main"


def test_v2_v21_controls_screen_camera_pass_bloom_and_verify() -> None:
    with _make_client() as client:
        with client.websocket_connect("/ws/v2-s") as ws:
            _ = ws.receive_json()  # initial empty state

            ws.send_json({"type": "load_resource", "id": "v2_surveyor_lookdev.studio"})
            got_state = None
            got_frame = None
            for _ in range(4):
                m = ws.receive_json()
                if m["type"] == "state":
                    got_state = m["state"]
                elif m["type"] == "frame":
                    got_frame = m
                if got_state and got_frame:
                    break
            assert got_state is not None and got_frame is not None
            assert got_state["active_resource_id"] == "v2_surveyor_lookdev.studio"
            assert "main" in got_state["screens"]
            assert "toon_ink" in got_state["screens"]
            assert got_state["active_pass"] == "final"

            # Switch screen -> toon_ink
            ws.send_json({"type": "screen", "screen": "toon_ink"})
            seen_screen = None
            seen_screen_frame = None
            for _ in range(4):
                m = ws.receive_json()
                if m["type"] == "state":
                    seen_screen = m["state"]["screen"]
                elif m["type"] == "frame":
                    seen_screen_frame = m
                if seen_screen is not None and seen_screen_frame is not None:
                    break
            assert seen_screen == "toon_ink"
            assert seen_screen_frame is not None

            # Switch AOV pass -> albedo
            ws.send_json({"type": "pass", "pass": "albedo"})
            got_albedo_state = None
            got_albedo_frame = None
            for _ in range(4):
                m = ws.receive_json()
                if m["type"] == "state":
                    got_albedo_state = m["state"]
                elif m["type"] == "frame":
                    got_albedo_frame = m
                if got_albedo_state and got_albedo_frame:
                    break
            assert got_albedo_state["active_pass"] == "albedo"
            assert got_albedo_frame["format"] == "png"

            # Toggle bloom off
            ws.send_json({"type": "bloom", "no_bloom": True})
            got_bloom_state = None
            got_bloom_frame = None
            for _ in range(4):
                m = ws.receive_json()
                if m["type"] == "state":
                    got_bloom_state = m["state"]
                elif m["type"] == "frame":
                    got_bloom_frame = m
                if got_bloom_state and got_bloom_frame:
                    break
            assert got_bloom_state["no_bloom"] is True

            # Run Verifier 2.0
            ws.send_json({"type": "verify"})
            verify_msg = None
            for _ in range(4):
                m = ws.receive_json()
                if m["type"] == "verify":
                    verify_msg = m
                    break
            assert verify_msg is not None
            assert "report" in verify_msg
            assert isinstance(verify_msg["report"]["parts_checked"], int)
            assert "Verify" in verify_msg["text"]

        # REST verify + pass AOV
        rest_v = client.post("/api/sessions/v2-s/query", json={"kind": "verify"}).json()
        assert rest_v["ok"]
        rest_pass = client.post("/api/sessions/v2-s/view", json={"pass": "normal"}).json()
        assert rest_pass["ok"]


def test_custom_page_auto_discovery_and_serving(tmp_path: Path) -> None:
    # 1. Built-in reference custom page for v2_surveyor_lookdev.studio
    with _make_client() as client:
        res = client.get("/api/resources", params={"q": "v2_surveyor_lookdev"}).json()
        lookdev = next(r for r in res["resources"] if r["id"] == "v2_surveyor_lookdev.studio")
        assert lookdev["custom_page"] is not None
        assert lookdev["custom_page"]["url"] == "/pages/v2_surveyor_lookdev.html"
        assert lookdev["custom_page"]["path"] == "v2_surveyor_lookdev.html"

        page_resp = client.get(lookdev["custom_page"]["url"])
        assert page_resp.status_code == 200
        assert "studio_page_sdk.js" in page_resp.text
        assert "Surveyor" in page_resp.text

        sdk_resp = client.get("/static/studio_page_sdk.js")
        assert sdk_resp.status_code == 200
        for fn in ("loadResource", "setView", "renderUrl", "exportGlbUrl", "queryVerify"):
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

    # Subfolder with index.html only
    (sub_dir / "index.html").write_text("<html>subfolder index</html>", encoding="utf-8")
    (sub_dir / "fallback_sub.studio").write_text(
        "mat m #8899aa\nscene main { box m 0 0.1 0 0.2 0.2 0.2 }\n",
        encoding="utf-8",
    )

    # Subfolder with same-stem HTML overriding index.html
    (sub_dir / "stem_match.html").write_text("<html>stem match page</html>", encoding="utf-8")
    (sub_dir / "stem_match.studio").write_text(
        "mat m #8899aa\nscene main { box m 0 0.1 0 0.2 0.2 0.2 }\n",
        encoding="utf-8",
    )

    # Subfolder with explicit `# page:` directive overriding both same-stem and index.html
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

    app = create_app(
        examples_dir=root,
        width=192,
        height=192,
        bake_ao_rays=2,
        thumb_cache_dir=tmp_path / "thumbs_pages",
    )
    with TestClient(app) as client:
        items = {r["id"]: r for r in client.get("/api/resources", params={"kind": "scene"}).json()["resources"]}
        assert items["plain_root.studio"]["custom_page"] is None
        assert items["bad_directive.studio"]["custom_page"] is None
        assert items["workshop/fallback_sub.studio"]["custom_page"]["url"] == "/pages/workshop/index.html"
        assert items["workshop/stem_match.studio"]["custom_page"]["url"] == "/pages/workshop/stem_match.html"
        assert items["workshop/has_directive.studio"]["custom_page"]["url"] == "/pages/workshop/directive_target.html"

        assert "directive page" in client.get("/pages/workshop/directive_target.html").text
        assert "subfolder index" in client.get("/api/resources/page/workshop/index.html").text


def test_mobile_responsive_ui_and_touch_hooks() -> None:
    with _make_client() as client:
        html = client.get("/").text
        css = client.get("/static/styles.css").text
        app_js = client.get("/static/app.js").text
        gl_js = client.get("/static/gl_viewer.js").text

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

        # Touch gesture hooks in both viewports & recursive glTF node hierarchy in gl_viewer.js
        assert "pointerdown" in app_js and "pointermove" in app_js
        assert "pointerdown" in gl_js and "pointermove" in gl_js
        assert "node.children" in gl_js and "KHR_lights_punctual" in gl_js

