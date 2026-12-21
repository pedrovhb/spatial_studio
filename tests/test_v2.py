"""End-to-end Python tests for Spatial Studio `.studio` v2 features (PR-9 & PR-10)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from spatial_studio import ImageGenConfig, StudioSession

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _parse_glb_json(glb: bytes) -> dict:
    assert glb[:4] == b"glTF"
    json_len, json_type = struct.unpack("<II", glb[12:20])
    assert json_type == 0x4E4F534A
    return json.loads(glb[20 : 20 + json_len].decode("utf-8"))


def test_v2_surveyor_transit_build_verify_and_compact_summary() -> None:
    session = StudioSession(width=256, height=256, bake_ao_rays=4)
    assert session.image_gen.enabled is False
    assert "imagine" not in {s["name"] for s in session.tool_schemas}

    src = (EXAMPLES_DIR / "v2_surveyor_transit.studio").read_text(encoding="utf-8")
    r_build = session.build(src)
    assert r_build.ok, r_build.text
    assert r_build.png is not None and r_build.png[:8] == b"\x89PNG\r\n\x1a\n"
    # Compact one-line verification summary must appear in build output & stats
    assert "verify:" in r_build.text
    assert "overlaps" in r_build.text
    assert "floating" in r_build.text
    assert "near_miss_gaps" in r_build.text
    assert r_build.stats["verify_overlaps"] == 0
    assert r_build.stats["verify_floating"] == 0

    # Structured verify via query(kind="verify") and query_verify()
    r_q = session.dispatch("query", {"kind": "verify"})
    assert r_q.ok, r_q.text
    rep = r_q.stats["verify"]
    assert rep["overlaps"] == 0
    assert rep["floating"] == 0
    assert rep["parts_checked"] > 0
    assert isinstance(rep["findings"], list)

    r_qv = session.query_verify(geometry_only=True)
    assert r_qv.ok, r_qv.text
    assert r_qv.stats["verify"]["geometry_only"] is True
    assert r_qv.stats["verify"]["overlaps"] == 0
    assert r_qv.stats["verify"]["floating"] == 0


def test_v2_verify_detects_overlap_and_floating_blocks() -> None:
    scene = """\
mat steel #8c96a0 rough=0.35 metal=0.85
mat brass #c49b45 rough=0.28 metal=0.90
scene calibration_bench {
  sky #1c2430 0.7 0 studio=1
  sun #fff2dc 2.2 -0.4 0.85 0.4
  group base_plate { box steel 0 0.05 0 1.2 0.10 0.8 }
  group block_a { box brass -0.05 0.20 0 0.30 0.20 0.30 }
  group block_b { box steel 0.05 0.20 0 0.30 0.20 0.30 }
  group floating_gauge { box brass 0.42 0.55 0 0.12 0.12 0.12 }
}
"""
    session = StudioSession(width=192, height=192, bake_ao_rays=2)
    r = session.build(scene)
    assert r.ok, r.text
    assert r.stats["verify_overlaps"] >= 1
    assert r.stats["verify_floating"] >= 1
    assert "verify:" in r.text

    q = session.query(kind="verify")
    assert q.ok, q.text
    rep = q.stats["verify"]
    assert rep["overlaps"] >= 1
    assert rep["floating"] >= 1
    kinds = {f["kind"] for f in rep["findings"]}
    assert "overlap" in kinds
    assert "floating" in kinds

    # Fix overlap and floating part via edit -> counts drop to 0
    r_edit1 = session.edit(
        "calibration_bench",
        "box steel 0.05 0.20 0",
        "box steel 0.26 0.20 0",
    )
    assert r_edit1.ok, r_edit1.text
    assert "verify:" in r_edit1.text
    r_edit2 = session.edit("calibration_bench", "0.42 0.55 0", "0.50 0.16 0")
    assert r_edit2.ok, r_edit2.text
    assert r_edit2.stats["verify_overlaps"] == 0
    assert r_edit2.stats["verify_floating"] == 0


def test_v2_intrinsic_aov_passes_and_pathtrace_pass() -> None:
    session = StudioSession(width=192, height=192, bake_ao_rays=2)
    src = (EXAMPLES_DIR / "v2_surveyor_transit.studio").read_text(encoding="utf-8")
    assert session.build(src, render=False).ok

    pngs: dict[str, bytes] = {}
    for pass_name in ("final", "albedo", "normal", "direct", "shadow", "indirect"):
        res = session.dispatch("view", {"pass": pass_name})
        assert res.ok, f"pass={pass_name} failed: {res.text}"
        assert res.png is not None and res.png[:8] == b"\x89PNG\r\n\x1a\n"
        assert res.stats["pass"] == pass_name
        pngs[pass_name] = res.png

    assert pngs["albedo"] != pngs["normal"]
    assert pngs["albedo"] != pngs["final"]

    # Path-traced intrinsic pass through Python toolkit
    pt_albedo = session.dispatch(
        "view",
        {"mode": "pathtrace", "pass": "albedo", "spp": 2, "bounces": 2},
    )
    assert pt_albedo.ok, pt_albedo.text
    assert pt_albedo.png is not None and pt_albedo.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert pt_albedo.stats["pass"] == "albedo"


def test_v2_layered_mat_extends_rig_and_response_toon() -> None:
    session = StudioSession(width=256, height=256, bake_ao_rays=4)
    lookdev_src = (EXAMPLES_DIR / "v2_surveyor_lookdev.studio").read_text(encoding="utf-8")
    r_ld = session.build(lookdev_src)
    assert r_ld.ok, r_ld.text
    assert r_ld.png is not None and r_ld.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert r_ld.stats["lights"] >= 3

    toon_scene = """\
mat machined_base {
  base metal
  color = #6a7d8c
  rough = 0.38
  metal = 0.75
}
mat weathered_housing extends machined_base {
  grime 0.45 color=#2b241c
  wear 0.30 color=#c8d0d6
}
rig instrument_rig {
  subject housing
  frame camera
  auto_clear 1 margin=0.04
  key az=35 elev=42 dist=2.6 ev=1.0 color=#fff4e2
  fill az=-55 elev=24 dist=3.0 ratio=0.40 color=#d6e6ff
  rim az=150 elev=30 dist=2.8 ratio=0.60 color=#ffe4be
  ambient 0.40
}
scene toon_instrument {
  sky #222a36 0.65 0 studio=1
  camera 0.9 0.7 1.1 0 0.22 0 38
  group plinth { box machined_base 0 0.08 0 0.8 0.16 0.6 bevel=0.01 }
  group housing { box weathered_housing 0 0.30 0 0.36 0.28 0.28 bevel=0.015 }
  rig instrument_rig
  response toon {
    bands 4
    softness 0.05
    ink_width 1.4
    ink_color #14171f
  }
}
"""
    r_toon = session.build(toon_scene)
    assert r_toon.ok, r_toon.text
    assert r_toon.png is not None and r_toon.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert r_toon.stats["verify_overlaps"] == 0
    assert r_toon.stats["verify_floating"] == 0
    assert r_toon.stats["lights"] >= 2


def test_v2_python_export_glb_usda_hierarchy_and_determinism(tmp_path: Path) -> None:
    session = StudioSession(width=192, height=192, bake_ao_rays=2)
    src = (EXAMPLES_DIR / "v2_surveyor_transit.studio").read_text(encoding="utf-8")
    assert session.build(src, render=False).ok

    glb_path = tmp_path / "transit.glb"
    usda_path = tmp_path / "transit.usda"
    r_glb = session.query(export_path=str(glb_path))
    r_usda = session.query(export_path=str(usda_path))
    assert r_glb.ok and glb_path.is_file()
    assert r_usda.ok and usda_path.is_file()

    glb1 = glb_path.read_bytes()
    glb2 = bytes(session.engine.export_bytes("glb"))
    assert glb1 == glb2

    doc = _parse_glb_json(glb1)
    assert "KHR_lights_punctual" in doc.get("extensionsUsed", [])
    assert len(doc.get("animations", [])) >= 1
    assert any("children" in n for n in doc["nodes"])

    usda1 = usda_path.read_text(encoding="utf-8")
    usda2 = bytes(session.engine.export_bytes("usda")).decode("utf-8")
    assert usda1 == usda2
    assert usda1.startswith("#usda 1.0")
    assert ".timeSamples = {" in usda1
    assert "def DistantLight" in usda1
    assert "def Xform" in usda1

    # Confirm ImageGenConfig remains strictly opt-in
    assert ImageGenConfig().enabled is False
