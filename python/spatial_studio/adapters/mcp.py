"""Turn-based multimodal & Model Context Protocol (MCP) JSON-RPC stdio server adapter."""

from __future__ import annotations

import json
import sys
from typing import Any

from spatial_studio.image_gen import ImageGenConfig
from spatial_studio.tools import StudioSession


class McpStudioServer:
    """Minimal zero-dependency MCP JSON-RPC 2.0 server exposing the Spatial Studio tools."""

    def __init__(
        self,
        session: StudioSession | None = None,
        *,
        image_gen: ImageGenConfig | bool | None = None,
    ) -> None:
        self.session = session or StudioSession(image_gen=image_gen)

    @property
    def system_prompt(self) -> str:
        return self.session.system_prompt

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        return self.session.tool_schemas

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "spatial-studio", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            tools = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "inputSchema": t["parameters"],
                }
                for t in self.session.tool_schemas
            ]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}

        if method == "tools/call":
            name = params.get("name", "")
            arguments = params.get("arguments") or {}
            res = self.session.dispatch(name, arguments)
            content: list[dict[str, Any]] = [{"type": "text", "text": res.text}]
            b64 = res.png_base64()
            if b64 is not None:
                content.append({"type": "image", "data": b64, "mimeType": "image/png"})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": content, "isError": not res.ok},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_request(req)
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
