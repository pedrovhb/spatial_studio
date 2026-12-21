"""End-to-end Python tests for Round 3 (R3A + R3B + R3C) Spatial Studio features."""

from __future__ import annotations

import io
import json

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from spatial_studio import ImageGenConfig, StudioSession
from spatial_studio.server.app import create_app


def _png_array(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def test_r3_verify_v2_rules_grouped_summary_and_flags() -> None:
    """Verifier 2.0: grouped summary, budget_capped_pairs, allow/ignore/ignore_within, and verify=0/overlap=ok/floating=ok."""
    scene_raw = """\
mat steel #8c96a0 rough=0.35 metal=0.85
mat brass #c49b45 rough=0.28 metal=0.90
scene bench {
  sky #1c2430 0.5 0 studio=1
  sun #fff2dc 2.2 -0.4 0.85 0.4 shadow_extent=2.0 shadow_focus=(0, 0.2, 0)
  camera 1.4 0.9 1.6 0 0.2 0 42 near=0.05 far=40
  group base { box steel 0 0.05 0 1.2 0.10 0.8 }
  group pin_a { box brass -0.04 0.20 0 0.20 0.20 0.20 }
  group pin_b { box steel  0.04 0.20 0 0.20 0.20 0.20 }
  group floater { box brass 0.40 0.65 0 0.10 0.10 0.10 }
}
"""
    session = StudioSession(width=192, height=192, bake_ao_rays=2)
    r = session.build(scene_raw, render=False)
    assert r.ok, r.text
    assert r.stats["verify_overlaps"] >= 1
    assert r.stats["verify_floating"] >= 1
    assert "verify_budget_capped_pairs" in r.stats

    qv = session.query_verify(geometry_only=True)
    assert qv.ok, qv.text
    rep = qv.stats["verify"]
    assert rep["overlaps"] >= 1
    assert rep["floating"] >= 1
    assert "grouped" in rep and isinstance(rep["grouped"], list) and len(rep["grouped"]) >= 1
    assert "budget_capped_pairs" in rep

    # Verify JSON export carries Verifier 2.0 fields
    rep_json = json.loads(session.engine.query_verify_json(geometry_only=True))
    assert "budget_capped_pairs" in rep_json
    assert rep_json["overlaps"] == rep["overlaps"]

    # Suppress via verify { allow ...; ignore ... } and per-object flags (floating=ok, frame=0, ink=0, overlap=ok, verify=0)
    scene_clean = """\
mat steel #8c96a0 rough=0.35 metal=0.85
mat brass #c49b45 rough=0.28 metal=0.90
verify {
  tol_mm = 1.0
  gap_mm = 5.0
  allow pin_a/* <-> pin_b/* max_mm=150
  ignore floater/*
}
scene bench {
  sky #1c2430 0.5 0 studio=1
  sun #fff2dc 2.2 -0.4 0.85 0.4
  bloom=0
  group base { box steel 0 0.05 0 1.2 0.10 0.8 ink=0 }
  group pin_a { box brass -0.04 0.20 0 0.20 0.20 0.20 }
  group pin_b { box steel  0.04 0.20 0 0.20 0.20 0.20 }
  group floater { box brass 0.40 0.65 0 0.10 0.10 0.10 }
  group marker { box brass -0.40 0.60 0 0.06 0.06 0.06 floating=ok frame=0 }
  group proxy { box steel -0.40 0.15 0 0.08 0.08 0.08 overlap=ok verify=0 }
}
"""
    r2 = session.build(scene_clean)
    assert r2.ok, r2.text
    assert r2.stats["verify_overlaps"] == 0
    assert r2.stats["verify_floating"] == 0
    assert r2.png is not None and r2.png[:8] == b"\x89PNG\r\n\x1a\n"


def test_r3_scene_extends_named_cameras_and_rest_api() -> None:
    """R3C: transitive `scene extends`, named cameras in StudioSession and FastAPI `/view`."""
    src = """\
mat stone #8c8478 rough=0.72
mat brass #c89d46 rough=0.28 metal=0.90
mat accent #c0392b rough=0.45

scene base {
  sky #223042 0.40 0 studio=1
  sun #fff3de 2.2 -0.4 0.85 0.4
  camera 2.2 1.4 2.2 0 0.35 0 42
  camera overview 3.2 2.4 3.2 0 0.35 0 45
  group plinth { box stone 0 0.10 0 1.4 0.20 1.0 }
}

scene detailed extends base {
  camera hero 0.9 0.65 1.1 0 0.45 0 36 near=0.05 far=30
  camera top 0.01 2.2 0.01 0 0.20 0 40
  group turret { cyl brass 0 0.45 0 0.18 0.50 }
}

scene closeup extends detailed {
  group finial { ball accent 0 0.78 0 0.08 }
}
"""
    session = StudioSession(width=192, height=192, bake_ao_rays=2)
    r = session.build(src, render=False)
    assert r.ok, r.text

    # Switch to transitive child scene `closeup`
    v_screen = session.view(screen="closeup")
    assert v_screen.ok, v_screen.text
    assert v_screen.stats["parts"] == 3
    cams = set(v_screen.stats["cameras"])
    assert {"overview", "hero", "top"}.issubset(cams)

    cam_state = session.engine.camera_state()
    assert {"overview", "hero", "top"}.issubset(set(cam_state["cameras"]))

    r_hero = session.view(camera="hero", no_bloom=True)
    assert r_hero.ok, r_hero.text
    assert r_hero.png is not None
    eye_hero = session.engine.camera_state()["eye"]
    assert abs(eye_hero[0] - 0.9) < 1e-3

    r_top = session.view(camera="top")
    assert r_top.ok, r_top.text
    assert r_top.png is not None
    assert r_hero.png != r_top.png

    r_bad = session.view(camera="does_not_exist")
    assert not r_bad.ok
    assert "does_not_exist" in r_bad.text

    # REST API check for `camera` & `no_bloom`
    app = create_app(width=128, height=128, bake_ao_rays=2)
    with TestClient(app) as client:
        rb = client.post("/api/sessions/r3cam/build", json={"code": src, "render": False})
        assert rb.status_code == 200 and rb.json()["ok"]
        rv = client.post(
            "/api/sessions/r3cam/view",
            json={"screen": "closeup", "camera": "hero", "no_bloom": True},
        )
        assert rv.status_code == 200
        body = rv.json()
        assert body["ok"], body
        assert "hero" in body["stats"]["cameras"]


def test_r3_parameterized_materials_memoization_and_pick() -> None:
    """R3C: parameterized `mat name(params) [extends ...]`, deterministic memoization, and `pick()`."""
    src = """\
mat base_enamel {
  base painted
  color = #cccccc
  rough = 0.35
  coat = 0.25
}
mat swatch(c, r=0.28) extends base_enamel {
  color = c
  rough = r
}

scene palette_rack {
  sky #1f2530 0.45 0 studio=1
  sun #fff4e0 2.0 -0.4 0.85 0.4
  camera 0.0 0.9 2.2 0 0.25 0 42

  let m_red = swatch(#c0392b)
  let m_grn = swatch(#27ae60, 0.45)
  let m_blu = swatch(#2980b9)

  // Calling swatch(#c0392b) again must memoize to the exact same material ID as m_red
  let m_red_dup = swatch(#c0392b)

  group base { box swatch(#444c56, 0.6) 0 0.04 0 1.8 0.08 0.5 }
  for i 0..5 {
    let m = pick(i, m_red, m_grn, m_blu)
    box m (-0.65 + i * 0.26) 0.20 0 0.18 0.24 0.18
  }
  paint m_red -> m_red_dup {
    box m_red 0 0.40 0 0.20 0.16 0.18
  }
}
"""
    session = StudioSession(width=192, height=192, bake_ao_rays=2)
    r = session.build(src)
    assert r.ok, r.text
    assert r.png is not None and r.png[:8] == b"\x89PNG\r\n\x1a\n"
    # Base + 4 distinct parameterized swatches (red, grn, blu, slate) -> memoized, not 8+
    assert r.stats["materials"] <= 6
    assert r.stats["verify_overlaps"] == 0
    assert r.stats["verify_floating"] == 0


def test_r3_for_loop_handles_indexed_ports_path_lookup_and_curves() -> None:
    """R3C: `let list = for ...`, indexed ports, `port("path").face`, multi-stmt `fn`, tuple `let`, `span.frame(u)`, `along`."""
    src = """\
mat dark_metal #323840 rough=0.35 metal=0.82
mat brass #c9a14a rough=0.26 metal=0.90
mat cable #22262c rough=0.55
mat marker_m #d9534f rough=0.40

fn arc_xy(u) = {
  let a = -60 + u * 120
  let r = 0.55
  vec2(sin(a) * r, cos(a) * 0.25)
}

def Module w=0.22 h=0.36 d=0.14 {
  let body_p = box dark_metal w h d
  let body = place body_p 0 (h * 0.5) 0
  let jack_p = cyl brass 0.015 0.025
  for k 0..1 {
    let j = place jack_p (-0.05 + k * 0.10) (h * 0.5) (d * 0.5 + 0.0125) rx=90
    port jack[k] = j.front
  }
  port top = body.top
  port bottom = body.bottom
}

scene modular_rig {
  sky #1d2430 0.42 0 studio=1
  sun #fff3de 2.1 -0.4 0.85 0.4
  camera 0.0 0.85 1.85 0 0.28 0 42

  let base_p = box dark_metal 1.4 0.06 0.6
  let base = place base_p 0 0.03 0

  group Rack {
    let mods = for i 0..2 {
      place Module (-0.36 + i * 0.36) 0.06 0
    }
    let count = len(mods)
    // Patch cable connecting indexed ports across loop-collected handles
    let patch = span catenary cable from mods[0].jack[0] to mods[count - 1].jack[1] r=0.009 sag=0.08 segs=16

    // Attach a clip onto the mid-span curve frame
    let clip_p = box marker_m 0.03 0.03 0.03
    attach clip_p.bottom to patch.frame(0.5)

    // Path-based port lookup on middle module
    let cap_p = box brass 0.08 0.04 0.08
    attach cap_p.bottom to port("Rack/Module:2").top
  }

  // Multi-statement fn + tuple destructuring
  let (px, pz) = arc_xy(0.5)
  let pin_p = cyl brass 0.02 0.10
  place pin_p px 0.11 pz

  // Curve-aligned `along` placement along an arch
  group ArchBeacons {
    along 5 x=(-0.5 + u * 1.0) y=(0.56 + 0.18 * sin(u * 180)) z=-0.16 align=tangent {
      box brass 0 0 0 0.05 0.03 0.03 floating=ok
    }
  }
}
"""
    session = StudioSession(width=192, height=192, bake_ao_rays=2)
    r = session.build(src)
    assert r.ok, r.text
    assert r.png is not None and r.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert r.stats["parts"] >= 16


def test_r3_alpha_cut_pathtrace_parity_and_pt_controls() -> None:
    """R3A/R3B/R3C: `alpha_cut` transparent cutout parity in path tracer plus `clamp`, `no_denoise`, `no_bloom`."""
    src = """\
tex ring_mask 128 {
  clear #000000 alpha=0
  ring #f0c040 0.5 0.5 0.38 0.12 alpha=1
}
mat cutout_card {
  color = sample(ring_mask, u, v)
  alpha = sample_alpha(ring_mask, u, v)
  alpha_cut = 0.5
  rough = 0.45
}
mat back_red #d03030 rough=0.5 emit=0.8

scene alpha_parity {
  sky #101620 0.4 0 studio=1
  sun #ffffff 1.8 -0.2 0.8 0.6
  camera 0 0 1.4 0 0 0 40
  group card { decal cutout_card 0 0 0.20 0.70 0.70 }
  group backdrop { box back_red 0 0 -0.25 1.4 1.4 0.08 }
}
"""
    session = StudioSession(width=128, height=128, bake_ao_rays=2)
    r = session.build(src)
    assert r.ok, r.text

    # Path-trace with explicit clamp, no_denoise, no_bloom controls
    pt = session.view(
        mode="pathtrace",
        spp=4,
        bounces=3,
        clamp=6.0,
        no_denoise=True,
        no_bloom=True,
    )
    assert pt.ok, pt.text
    assert pt.png is not None and pt.png[:8] == b"\x89PNG\r\n\x1a\n"

    # Center pixel sees through the transparent hole of the ring mask to the red backdrop!
    arr = _png_array(pt.png)
    h, w, _ = arr.shape
    center_rgb = arr[h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4].mean(axis=(0, 1))
    assert center_rgb[0] > center_rgb[1] + 25 and center_rgb[0] > center_rgb[2] + 25, (
        f"Expected red backdrop visible through alpha_cut hole in path tracer, got RGB={center_rgb}"
    )

    # Confirm ImageGenConfig stays strictly opt-in
    assert ImageGenConfig().enabled is False
