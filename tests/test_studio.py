"""End-to-end Python test suite for Spatial Studio."""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image

from spatial_studio import (
    CyclesBridge,
    McpStudioServer,
    ReplayLog,
    SkydiveStudioAdapter,
    StudioSession,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _decode_png(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


def test_five_tool_session_and_incremental_cache(tmp_path: Path) -> None:
    session = StudioSession(width=320, height=320, bake_ao_rays=4)
    src = (EXAMPLES_DIR / "b1_organic_sculpt.studio").read_text(encoding="utf-8")

    # 1. Cold build
    r1 = session.build(src)
    assert r1.ok, r1.text
    assert r1.png is not None
    img1 = _decode_png(r1.png)
    assert img1.size == (320, 320)
    assert r1.stats["triangles"] > 500
    assert r1.stats["mesh_cache_misses"] > 0

    # 2. Surgical edit -> mesh cache hits should dominate
    r2 = session.edit(
        "organic_sculpt",
        "camera 1.12 1.14 1.62 0.0 0.74 0.0 38",
        "camera 1.20 1.22 1.70 0.0 0.74 0.0 38",
    )
    assert r2.ok, r2.text
    assert r2.stats["mesh_cache_misses"] == 0
    assert r2.stats["mesh_cache_hits"] >= 3

    # 3. Diagnostic modes + 2x2 turnaround sheet + BVH spatial query
    r_clay = session.view(mode="clay")
    assert r_clay.ok and r_clay.png is not None

    r_sheet = session.view(mode="sheet")
    assert r_sheet.ok and r_sheet.png is not None
    assert _decode_png(r_sheet.png).size == (320, 320)

    r_q = session.query(path="")
    assert r_q.ok and "root" in r_q.text

    r_pick = session.query(pick=[160, 160])
    assert r_pick.ok and ("Hit " in r_pick.text or "No hit." in r_pick.text)

    # 4. Native WGSL compute path tracer
    r_pt = session.view(mode="pathtrace", spp=4, bounces=3)
    assert r_pt.ok and r_pt.png is not None
    pt_img = _decode_png(r_pt.png)
    assert pt_img.size == (320, 320)

    # 5. Export GLB, USDA, HTML
    glb_out = tmp_path / "b1.glb"
    usd_out = tmp_path / "b1.usda"
    html_out = tmp_path / "b1.html"
    assert session.query(export_path=str(glb_out)).ok
    assert session.query(export_path=str(usd_out)).ok
    assert session.query(export_path=str(html_out)).ok
    assert glb_out.read_bytes()[:4] == b"glTF"
    assert usd_out.read_text(encoding="utf-8").startswith("#usda 1.0")
    assert "webgl2" in html_out.read_text(encoding="utf-8")

    # 6. Deterministic JSONL replay
    log_path = tmp_path / "replay.jsonl"
    session.replay.save(log_path)
    loaded = ReplayLog.load(log_path)
    fresh = StudioSession(width=256, height=256, bake_ao_rays=4)
    results = loaded.replay(fresh, render_each=False)
    assert all(res.ok for res in results)
    assert fresh.engine.source() == session.engine.source()


def test_skydive_adapter_turntable_and_4d_play() -> None:
    src = (EXAMPLES_DIR / "b4_animated_harbor.studio").read_text(encoding="utf-8")
    adapter = SkydiveStudioAdapter(width=256, height=256)

    out_build = adapter.handle_tool_call("build", {"code": src})
    assert out_build["ok"], out_build["text"]
    assert out_build["emitted_frames"] == 1
    assert adapter.latest_frame() is not None
    assert adapter.latest_frame().rgb.shape == (256, 256, 3)

    out_tt = adapter.handle_tool_call("view", {"mode": "turntable", "frames": 4})
    assert out_tt["ok"], out_tt["text"]
    assert out_tt["emitted_frames"] == 4

    out_play = adapter.handle_tool_call("view", {"mode": "play", "t0": 0.0, "t1": 2.0, "frames": 4})
    assert out_play["ok"], out_play["text"]
    assert out_play["emitted_frames"] == 4
    # Timestamps should reflect 4D clip progression
    play_frames = adapter.frame_history[-4:]
    assert play_frames[0].pts_s == 0.0
    assert play_frames[-1].pts_s > 1.9


def test_mcp_server_protocol() -> None:
    srv = McpStudioServer(StudioSession(width=256, height=256, bake_ao_rays=4))
    init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "spatial-studio"

    listed = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert names == {"build", "add", "edit", "view", "query"}

    src = (EXAMPLES_DIR / "b3_apothecary_workbench.studio").read_text(encoding="utf-8")
    called = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "build", "arguments": {"code": src}},
        }
    )
    assert not called["result"]["isError"]
    types = [c["type"] for c in called["result"]["content"]]
    assert "text" in types and "image" in types


def test_all_four_benchmarks_compile_and_render() -> None:
    session = StudioSession(width=256, height=256, bake_ao_rays=4)
    for fname in [
        "b1_organic_sculpt.studio",
        "b2_courtyard_facade.studio",
        "b3_apothecary_workbench.studio",
        "b4_animated_harbor.studio",
    ]:
        code = (EXAMPLES_DIR / fname).read_text(encoding="utf-8")
        res = session.build(code)
        assert res.ok, f"{fname} failed: {res.text}"
        assert res.png is not None and len(res.png) > 1000
        # Verify CyclesBridge reports availability cleanly without crashing
        _ = CyclesBridge().available


def test_expressiveness_features_end_to_end() -> None:
    code = """
const GOLD = #d8ab4a
fn ease_wave(u) = smoother(0, 1, 0.5 + 0.5 * sin(u * 360))

tex placard 256 {
  grad #182232 #0c121c dir=v
  ring GOLD 0.5 0.5 0.44 0.02
  arc #42d4ff 0.5 0.5 0.35 -140 50 0.024
  text #ffffff 0.5 0.30 0.09 "ORBITAL" align=center
  text GOLD 0.5 0.62 0.11 "MK-4" align=center
}

mat placard_mat {
  color = sample(placard, u, v)
  rough = remap(ease_wave(u), 0, 1, 0.25, 0.45)
}

mat brass GOLD rough=0.25 metal=0.92
mat steel #8d97a4 rough=0.35 metal=0.88

def branchlet d=2 len=0.14 r=0.018 {
  cyl brass 0 (len*0.5) 0 r len (r*0.7)
  if d > 0 {
    at 0 len 0 rx=30 ry=35 { branchlet d=(d-1) len=(len*0.72) r=(r*0.7) }
    at 0 len 0 rx=-28 ry=170 { branchlet d=(d-1) len=(len*0.72) r=(r*0.7) }
  }
}

scene expressiveness_check {
  sky #16202e 0.65 0.0 studio=1
  sun #fff3de 2.6 -0.5 0.9 0.4
  camera 1.4 1.0 1.6 0 0.25 0 38

  group base {
    sdf brass res=22 0 0.08 0 {
      sdiff 0.015 {
        cyl 0 0 0 0.26 0.14
        for a 0..300..60 {
          ball (0.26*cos(a)) 0 (0.26*sin(a)) 0.04
        }
      }
    }
  }
  radial 8 r=0.42 { box brass 0 0.05 0 0.05 0.10 0.03 bevel=0.004 }
  mirror x keep=1 { box brass 0.28 0.20 0 0.07 0.07 0.07 bevel=0.005 }
  paint steel { grid 2 2 dx=0.18 dz=0.18 { cyl brass 0 0.03 0 0.02 0.06 } }
  at 0 0.16 0 { branchlet d=2 len=0.14 r=0.018 }
  decal placard_mat 0 0.30 0.34 0.28 0.28
}
"""
    session = StudioSession(width=320, height=320, bake_ao_rays=4)
    res = session.build(code)
    assert res.ok, res.text
    assert res.png is not None and len(res.png) > 2000
    assert res.stats["parts"] == 23
    # Warm edit check: zero mesh misses
    res2 = session.view(time=1.0)
    assert res2.ok, res2.text
    assert res2.stats["mesh_cache_misses"] == 0


def test_tier1_and_tier2_end_to_end() -> None:
    code = """
tex wide_gauge 512x128 {
  rgrad #1c2c42 #080d14 0.5 0.5 0.6
  clip_circle 0.20 0.50 0.38 {
    ring #45d1ff 0.20 0.50 0.34 0.03
    arc_text #f4ecd8 0.20 0.50 0.23 -140 -40 0.09 "PRESSURE"
  }
  clip_rect 0.45 0.14 0.50 0.72 {
    for x 0.55, 0.70, 0.85 {
      if (x < 0.60) {
        rect #2f8f5b (x - 0.04) 0.25 0.08 0.50
      } else if (x < 0.75) {
        rect #e0a82e (x - 0.04) 0.35 0.08 0.40
      } else {
        rect #d1495b (x - 0.04) 0.20 0.08 0.55
      }
    }
    text #ffffff 0.70 0.82 0.14 "SYSTEM NOMINAL" align=center rot=6 max_w=0.44
  }
}

mat glass_hud {
  let nrm = normalize(vec3(nx, ny, nz))
  let s = sample(wide_gauge, u, v)
  let tinted = hsv(fract(u * 0.2 + luma(s) * 0.1), 0.35, saturate(dot(nrm, vec3(0, 1, 0)) + 0.5))
  color = mix(s, tinted, 0.15)
  rough = saturate(0.12 + 0.05 * length(cross(nrm, vec3(0, 1, 0))))
  trans = 0.25
  ior = 1.48
}

mat brass #c99a44 rough=0.25 metal=0.92
mat steel #8b96a6 rough=0.35 metal=0.88
mat copper #b5653d rough=0.30 metal=0.90

def module_pair {
  group left_cap { box brass -0.14 0.10 0 0.12 0.12 0.12 bevel=0.01 }
  group right_cap { box steel 0.14 0.10 0 0.12 0.12 0.12 bevel=0.01 }
}

scene tier_suite {
  sky #141c28 0.65 0.0 studio=1
  sun #fff3de 2.5 -0.4 0.9 0.5
  camera 0.0 0.45 1.35 0.0 0.16 0.0 38

  // Excluded huge backdrop
  box #1a2433 0 -1.5 0 60 0.1 60 bounds=0

  group chassis {
    paint brass -> copper {
      module_pair
    }
  }

  joint dial_arm 0.0 0.22 0.0 0 1 0 (sind(30) * 40 + sinr(0.0) * 10) local=1 {
    group hud_panel {
      decal glass_hud 0 0 0.18 0.48 0.14
    }
  }
}
"""
    session = StudioSession(width=320, height=240, bake_ao_rays=4)
    r = session.build(code)
    assert r.ok, r.text
    assert r.png is not None and len(r.png) > 1500
    assert _decode_png(r.png).size == (320, 240)

    # Glob and bare-segment path queries
    q_bare = session.query(path="hud_panel")
    assert q_bare.ok and "hud_panel" in q_bare.text, q_bare.text
    q_glob = session.query(path="**/left_cap")
    assert q_glob.ok and "left_cap" in q_glob.text, q_glob.text

    # Bidirectional signed cuts (string list, dict, and clear)
    r_cut1 = session.view(cuts=["+x=0.05", "-z=-0.5"])
    assert r_cut1.ok and r_cut1.png is not None, r_cut1.text
    # Clipping everything below x=1.0 should hide center scene from center pick
    r_cut_hide = session.view(cuts={"-x": 1.0})
    assert r_cut_hide.ok, r_cut_hide.text
    q_pick_cut = session.query(pick=[160, 120])
    assert q_pick_cut.ok and "No hit." in q_pick_cut.text, q_pick_cut.text

    # Reset cuts -> center pick should hit again
    r_reset = session.view(cuts=[])
    assert r_reset.ok and r_reset.png is not None, r_reset.text
    q_pick_open = session.query(pick=[160, 120])
    assert q_pick_open.ok and "Hit " in q_pick_open.text, q_pick_open.text

    # Cross-kind top-level collision must fail cleanly
    r_bad = session.build("def dup { box #888 0 0 0 0.1 0.1 0.1 }\nscene dup { box #888 0 0 0 0.1 0.1 0.1 }")
    assert not r_bad.ok and "dup" in r_bad.text


def test_tier3_geometry_and_web_hooks() -> None:
    code = """
mat brass #c99a44 rough=0.25 metal=0.92
mat slate #505b66 rough=0.65
mat cedar #8c5a34 rough=0.60
mat stone #8a867e rough=0.80
mat hull_mat #2b4c6f rough=0.35 metal=0.55

scene tier3_suite {
  sky #182232 0.65 0.0 studio=1
  sun #fff3de 2.5 -0.4 0.9 0.5
  camera 1.8 1.2 2.2 0 0.35 0 40

  group ground {
    box stone 0 -0.05 0 2.4 0.1 2.4
  }
  group keepout {
    box slate -0.6 0.15 0 0.5 0.3 0.5
  }
  group canopy {
    surface slate 10 8 (u*1.0 - 0.5) (0.75 + 0.08*sin(u*180)) (v*0.8 - 0.4) thickness=0.04 back_mat=cedar
  }
  group dial {
    disc brass 0.65 0.20 0.3 0.24 inner_r=0.06 h=0.015 n=48
    band brass 0.65 0.24 0.3 0.25 0.08 thickness=0.016 start=0 span=240 n=40
  }
  group tendril {
    tube brass 0.03 -0.9,0.02,0.4:0.06 -0.7,0.35,0.2:0.035 -0.5,0.62,0.0:0.015 n=12
  }
  group rocks {
    sdf stone res=20 0.7 0.18 -0.55 {
      displace fbm 4.0 0.03 seed=11 { ball 0 0 0 0.18 }
    }
  }
  group fairing {
    subd_loft hull_mat levels=2 sharp=65 cap=1 mirror=x {
      ring z=-0.45 0.0,-0.06 0.10,-0.04 0.12,0.06 0.0,0.09
      ring z=0.00 crease=1.5 0.0,-0.08 0.18,-0.05 0.20,0.09 0.0,0.14
      ring z=0.45 0.0,-0.04 0.08,-0.02 0.09,0.05 0.0,0.07
    }
  }
  scatter ground count=20 min_dist=0.14 exclude=keepout exclude_pad=0.05 avoid_occluded=1 seed=5 {
    cyl cedar 0 0.03 0 0.02 0.06
  }
}
"""
    session = StudioSession(width=320, height=240, bake_ao_rays=4)
    res = session.build(code)
    assert res.ok, res.text
    assert res.png is not None and len(res.png) > 1500
    assert _decode_png(res.png).size == (320, 240)

    # Verify PyO3 web-studio hooks
    jpg_bytes, jstats = session.engine.render_frame("jpeg", 82)
    assert bytes(jpg_bytes)[:2] == b"\xff\xd8"
    assert jstats["format"] == "jpeg"

    cam = session.engine.camera_state()
    assert cam["mode"] == "lit"
    assert len(cam["eye"]) == 3 and len(cam["target"]) == 3
    assert cam["width"] == 320 and cam["height"] == 240

    tree = session.engine.scene_tree()
    assert len(tree) == res.stats["parts"]
    assert any("canopy" in item["path"] and item["material"] == "cedar" for item in tree)
    assert any("fairing" in item["path"] for item in tree)

    glb = bytes(session.engine.export_bytes("glb"))
    assert glb[:4] == b"glTF" and len(glb) > 200
    usda = bytes(session.engine.export_bytes("usda")).decode("utf-8")
    assert usda.startswith("#usda 1.0")
    html = bytes(session.engine.export_bytes("html")).decode("utf-8")
    assert "webgl2" in html


def test_tier4_gpu_and_pathtrace_end_to_end() -> None:
    import numpy as np

    code = """
tex checker_dial 256 {
  clear #162230
  rect #d64545 0.05 0.05 0.40 0.40
  rect #3ec97c 0.55 0.55 0.40 0.40
  ring #e8c36a 0.5 0.5 0.44 0.025
  arc_text #ffffff 0.5 0.5 0.32 30 150 0.085 "BOTTOM" flip=1
}

mat dial_mat {
  color = sample(checker_dial, u, v)
  rough = 0.30
}

mat pow_neon {
  let p = pow(max(0.0, x), 1.8) + (max(0.0, y) ** 2.0)
  color = mix(#1d2a3a, #4285f4, clamp(p, 0.0, 1.0))
  emit = #38d6ff * (0.6 + 0.4 * sin(t * 180.0))
  rough = 0.25
}

mat wave_flag {
  color = #c93b4b
  rough = 0.65
  deform_y = 0.18 * sin(wx * 220.0 + t * 180.0) * clamp(u, 0.0, 1.0)
}

mat steel #96a0ad rough=0.28 metal=0.88
mat leather #4a2e22 rough=0.68

scene tier4_gpu {
  sky #182232 0.70 0.0 studio=1
  sun #fff3de 2.6 -0.4 0.9 0.5
  camera 0.0 0.65 2.15 0.0 0.35 0.0 42

  group floor {
    box steel 0 -0.05 0 3.0 0.1 3.0
  }
  group sphere_test {
    ball pow_neon -0.55 0.32 0.0 0.22 n=20
  }
  group dial_card {
    decal dial_mat 0.0 0.38 0.12 0.52 0.52
  }
  group waving {
    surface wave_flag 14 6 (0.35 + u * 0.65) (0.20 + v * 0.45) -0.10
  }
  group hull {
    subd_loft steel levels=2 mirror=x crease_cols=1 crease_weight=2.2 thickness=0.02 back_mat=leather 0 0.18 -0.65 {
      ring z=-0.35 0.0,0.0 0.20,0.04 0.22,0.16 0.0,0.22
      ring z=0.00  0.0,0.0 0.28,0.06 0.30,0.20 0.0,0.28
      ring z=0.35  0.0,0.0 0.18,0.04 0.20,0.14 0.0,0.20
    }
  }
  group blade {
    tube steel 0.06 -0.85,0.05,0.3:0.05 -0.75,0.35,0.2:0.07 -0.65,0.65,0.1:0.02 aspect=0.25 roll=30 n=14
  }
}
"""
    session = StudioSession(width=256, height=192, bake_ao_rays=4)
    r0 = session.build(code)
    assert r0.ok and r0.png is not None, r0.text
    arr0 = np.asarray(_decode_png(r0.png), dtype=np.int16)
    assert arr0.mean() > 15.0, "expected non-black lit raster frame"

    # Vertex deform animation across time must change pixels cleanly with 0 mesh misses
    r1 = session.view(time=0.5)
    assert r1.ok and r1.png is not None, r1.text
    assert r1.stats["mesh_cache_misses"] == 0
    arr1 = np.asarray(_decode_png(r1.png), dtype=np.int16)
    assert np.abs(arr1 - arr0).mean() > 0.3, "expected vertex deform + animated emit to move pixels across time"

    # Section-cut pochè shading should render cleanly without errors
    rcut = session.view(cuts=["+z=0.0"])
    assert rcut.ok and rcut.png is not None, rcut.text
    assert session.view(cuts=[]).ok

    # Progressive textured path trace + follow-up raster view stability check
    rpt = session.view(mode="pathtrace", spp=4, bounces=3)
    assert rpt.ok and rpt.png is not None, rpt.text
    pt_arr = np.asarray(_decode_png(rpt.png), dtype=np.float32)
    assert pt_arr.mean() > 15.0, "path trace should not produce black image"
    # Verify textured red & green quadrants from checker_dial appear in path-traced image
    red_px = np.sum((pt_arr[:, :, 0] > pt_arr[:, :, 1] + 25) & (pt_arr[:, :, 0] > 70))
    green_px = np.sum((pt_arr[:, :, 1] > pt_arr[:, :, 0] + 20) & (pt_arr[:, :, 1] > 70))
    assert red_px > 20 and green_px > 20, f"expected textured dial colors in pathtrace (red={red_px}, green={green_px})"

    # Follow-up raster call must succeed on the same persistent GPU context
    r_after = session.view(time=0.0)
    assert r_after.ok and r_after.png is not None, r_after.text




