"""Optional persistent headless Blender Cycles daemon bridge.

Keeps a single background Blender process alive across look-dev render requests to eliminate
the 3-5 s per-edit process startup overhead observed in fresh-process Blender harnesses.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from spatial_studio.tools import StudioSession

_BLENDER_WORKER_SCRIPT = r"""
import json, sys, bpy

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=req["glb"])
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(req.get("samples", 32))
    scene.cycles.use_denoising = True
    scene.render.resolution_x = int(req.get("width", 512))
    scene.render.resolution_y = int(req.get("height", 512))
    scene.render.filepath = req["out"]
    bpy.ops.render.render(write_still=True)
    print(json.dumps({"ok": True, "out": req["out"]}), flush=True)
"""


class CyclesBridge:
    """Manages an optional persistent headless Blender Cycles worker process."""

    def __init__(self, blender_bin: str | None = None) -> None:
        self.blender_bin = blender_bin or shutil.which("blender")
        self._proc: subprocess.Popen[str] | None = None
        self._script_path: Path | None = None

    @property
    def available(self) -> bool:
        return self.blender_bin is not None

    def start(self) -> None:
        if not self.available:
            raise RuntimeError("Blender binary not found on PATH; use native WGSL pathtrace instead.")
        if self._proc is not None and self._proc.poll() is None:
            return
        tmp = Path(tempfile.mkdtemp(prefix="spatial_studio_cycles_"))
        self._script_path = tmp / "worker.py"
        self._script_path.write_text(_BLENDER_WORKER_SCRIPT, encoding="utf-8")
        self._proc = subprocess.Popen(
            [self.blender_bin, "--background", "--python", str(self._script_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def render_session(
        self,
        session: StudioSession,
        out_png: str | Path,
        width: int = 512,
        height: int = 512,
        samples: int = 32,
    ) -> dict[str, Any]:
        self.start()
        assert self._proc is not None and self._proc.stdin and self._proc.stdout
        with tempfile.TemporaryDirectory(prefix="studio_glb_") as td:
            glb_path = str(Path(td) / "scene.glb")
            session.engine.export(glb_path, "glb")
            req = {
                "glb": glb_path,
                "out": str(Path(out_png).resolve()),
                "width": width,
                "height": height,
                "samples": samples,
            }
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline()
            return json.loads(resp_line)

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
        self._proc = None
