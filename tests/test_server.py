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
