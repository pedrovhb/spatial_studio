use studio_ir::SceneCompiler;
use studio_lang::Project;

const SAMPLE_SCENE: &str = r#"
tex label 64 {
  clear #efe3c8
  rect #2b2118 0.1 0.1 0.8 0.8
  circle #8c2d23 0.5 0.5 0.2
}

mat painted {
  color = sample(label, u, v)
  rough = 0.45
}

mat bronze {
  let e = smooth(0.1, 0.6, curv)
  color = mix(#5a432b, #d8b058, e)
  rough = clamp(0.35 - e * 0.1, 0.1, 0.9)
  metal = 0.9
}

def sculpture {
  sdf bronze res=20 0 0.4 0 {
    smin 0.05 {
      ball 0 0 0 0.15
      capsule 0 -0.1 0 0 0.2 0 0.08
    }
  }
  subd bronze levels=1 0 0.1 0 {
    v -0.2 0 -0.2
    v  0.2 0 -0.2
    v  0.2 0  0.2
    v -0.2 0  0.2
    v -0.2 0.2 -0.2
    v  0.2 0.2 -0.2
    v  0.2 0.2  0.2
    v -0.2 0.2  0.2
    f 0 1 2 3
    f 7 6 5 4
    f 0 4 5 1
    f 1 5 6 2
    f 2 6 7 3
    f 3 7 4 0
  }
}

scene demo {
  timeline duration=4 fps=24 loop=1
  sky #182030 0.6 0.0 studio=1
  sun #fff2dc 2.5 -0.5 0.8 0.4
  box #444 0 -0.05 0 2 0.1 2 bevel=0.01
  decal painted 0 0.5 0.5 0.3 0.3
  joint arm 0 0.2 0 0 1 0 t*90 {
    sculpture
  }
}
"#;

#[test]
fn test_incremental_dag_and_spatial_queries() {
    let mut project = Project::from_source(SAMPLE_SCENE).expect("parse sample");
    let mut compiler = SceneCompiler::new();
    compiler.bake_ao_rays = 4;

    let w0 = compiler.compile(&project, "demo", 0.0).expect("cold compile");
    assert!(w0.triangle_count > 100);
    assert_eq!(w0.textures.len(), 1);
    assert_eq!(w0.stats.mesh_cache_hits, 0);
    assert!(w0.stats.mesh_cache_misses >= 4);

    // Recompile at a different time t=1.5s: meshes & textures must be 100% cache hits!
    let w1 = compiler.compile(&project, "demo", 1.5).expect("time scrub");
    assert_eq!(w1.stats.mesh_cache_misses, 0);
    assert!(w1.stats.mesh_cache_hits >= 4);
    assert_eq!(w1.stats.tex_cache_hits, 1);
    assert_ne!(w0.ir_hash, w1.ir_hash);

    // Surgical edit on decal position preserves all unrelated mesh/texture caches
    project
        .apply_edit("demo", "decal painted 0 0.5 0.5 0.3 0.3", "decal painted 0.2 0.5 0.5 0.3 0.3")
        .expect("surgical edit");
    let w2 = compiler.compile(&project, "demo", 0.0).expect("warm edit compile");
    assert_eq!(w2.stats.mesh_cache_misses, 0);
    assert_eq!(w2.stats.tex_cache_hits, 1);

    // BVH spatial query
    let space = w2.build_space();
    let report = space.measure("").expect("root measure");
    assert!(report.contains("root"));
    let sub = space.measure("arm:1").expect("sub measure");
    assert!(sub.contains("Support:"));
    assert!(sub.contains("Overlap:"));
}

const EXPRESSIVE_SCENE: &str = r#"
const ACCENT = #d9a441
const BASE_R = 0.25
fn wave(v) = 0.5 + 0.5 * sin(v * 360)
fn shrink(r, d) = r * (0.72 ** d)

tex gauge 128 {
  grad #111824 #06090f dir=v
  ring ACCENT 0.5 0.5 0.44 0.02
  arc #40d0ff 0.5 0.5 0.34 -120 60 0.025
  for a 0..330..30 {
    let c = cos(a)
    let s = sin(a)
    line #e8e0cf (0.5 + 0.37 * c) (0.5 + 0.37 * s) (0.5 + 0.42 * c) (0.5 + 0.42 * s) 0.01
  }
  text #ffffff 0.5 0.25 0.09 "STUDIO 4D" align=center
  text ACCENT 0.5 0.70 0.10 "OK-100%" align=center
}

mat dial_mat {
  color = sample(gauge, u, v)
  rough = remap(wave(u), 0, 1, 0.2, 0.45)
  emit = step(0.5, u) * 0.2
}

mat gold_accent ACCENT rough=0.25 metal=0.92
mat blue_paint #2a5d8a rough=0.35 metal=0.3

def twig depth=2 len=0.18 r=0.022 {
  cyl gold_accent 0 (len * 0.5) 0 r len (r * 0.7)
  if depth > 0 {
    at 0 len 0 rx=32 ry=40 {
      twig depth=(depth - 1) len=(len * 0.72) r=(shrink(r, 1))
    }
    at 0 len 0 rx=-28 ry=165 {
      twig depth=(depth - 1) len=(len * 0.72) r=(shrink(r, 1))
    }
  }
}

scene expressive_demo {
  sky #151c28 0.6 0.0 studio=1
  sun #fff2dc 2.5 -0.4 0.8 0.4
  camera 1.5 1.1 1.6 0 0.3 0 40

  group plinth {
    sdf gold_accent res=22 0 0.12 0 {
      sdiff 0.015 {
        cyl 0 0 0 BASE_R 0.16
        for a 0..300..60 {
          ball (BASE_R * cos(a)) 0.0 (BASE_R * sin(a)) 0.045
        }
      }
    }
  }

  radial 6 r=0.45 {
    box gold_accent 0 0.06 0 0.05 0.12 0.03 bevel=0.005
  }

  mirror x keep=1 {
    box gold_accent 0.32 0.20 0 0.08 0.08 0.08
  }

  paint blue_paint {
    grid 2 2 dx=0.22 dz=0.22 {
      cyl gold_accent 0 0.04 0 0.025 0.08
    }
  }

  at 0 0.20 0 {
    twig depth=2 len=0.16 r=0.02
  }

  decal dial_mat 0 0.30 0.35 0.24 0.24
}
"#;

#[test]
fn test_expressiveness_upgrades() {
    let project = Project::from_source(EXPRESSIVE_SCENE).expect("parse expressive scene");
    assert_eq!(project.screen, "expressive_demo");
    let mut compiler = SceneCompiler::new();
    compiler.bake_ao_rays = 4;

    let w0 = compiler.compile(&project, "expressive_demo", 0.0).expect("compile expressive scene");
    // Ensure texture rendered non-blank pixels (text + grad + arc)
    assert_eq!(w0.textures.len(), 1);
    let non_zero_alpha = w0.textures[0].rgba.chunks_exact(4).filter(|p| p[3] > 0).count();
    assert_eq!(non_zero_alpha, 128 * 128);
    // Ensure recursive twig (1 + 2 + 4 = 7), radial (6), mirror (2), grid (4), plinth (1), decal (1) = 21 instances
    assert_eq!(w0.instances.len(), 21);
    // Verify warm compile keeps 0 mesh cache misses (including mirrored cached meshes!)
    let w1 = compiler.compile(&project, "expressive_demo", 0.5).expect("warm recompile");
    assert_eq!(w1.stats.mesh_cache_misses, 0);
    assert_eq!(w1.stats.tex_cache_hits, 1);
}

#[test]
fn test_tier1_compiler_fixes() {
    // 1. Cross-kind top-level name collision must be rejected cleanly
    let collision_src = r#"
def shared_name {
  box #888 0 0 0 0.2 0.2 0.2
}
scene shared_name {
  box #444 0 0 0 1 0.1 1
}
"#;
    let err = Project::from_source(collision_src).expect_err("expected cross-kind collision error");
    let msg = err.to_string();
    assert!(msg.contains("shared_name"), "unexpected error: {msg}");

    // Same-kind replacement via upsert must still succeed
    let mut proj = Project::from_source("def gadget { box #888 0 0 0 0.2 0.2 0.2 }\nscene s { gadget }")
        .expect("parse valid");
    proj.apply_build("def gadget { ball #999 0 0.1 0 0.1 }")
        .expect("same-kind replace should succeed");

    // 2. Line-numbered error annotation inside def/scene/mat
    let bad_src = r#"
scene broken {
  box #888 0 0 0 0.2 0.2 0.2
  box #888 0 0 0 unknown_ident 0.2 0.2
}
"#;
    let bad_proj = Project::from_source(bad_src).expect("parse syntax ok");
    let mut compiler = SceneCompiler::new();
    let cerr = compiler
        .compile(&bad_proj, "broken", 0.0)
        .expect_err("expected compile error on unknown_ident");
    let cmsg = cerr.to_string();
    assert!(
        cmsg.contains("broken") && cmsg.contains("line"),
        "expected annotated line/def error, got: {cmsg}"
    );

    // 3. Block mat `ior`, WGSL vector/color/trig helpers, general field swizzle,
    //    whitespace-safe `if / else if / else` and comma-list `for` in 3D, SDF, and tex.
    let tier1_src = r#"
tex strip 64 {
  clear #102030
  for x 0.2, 0.5, 0.8 {
    if (x < 0.3) {
      circle #ff3333 x 0.5 0.08
    } else if (x < 0.6) {
      circle #33ff33 x 0.5 0.08
    } else {
      circle #3333ff x 0.5 0.08
    }
  }
}

mat crystal_shader {
  let nrm = normalize(vec3(nx, ny, nz))
  let tex_col = sample(strip, u, v)
  let c = hsv(fract(u + luma(tex_col)), 0.65, saturate(dot(nrm, vec3(0, 1, 0)) + 0.35))
  let k = length(cross(nrm, vec3(1, 0, 0)))
  color = mix(c, vec3(tex_col.r, tex_col.g, tex_col.b), 0.25)
  rough = saturate(0.08 + 0.1 * k * sind(30) + 0.05 * cosr(0.5))
  trans = 0.85
  ior = 1.52
}

scene tier1_scene {
  for x -0.4, 0.0, 0.4 {
    if (x < -0.1) {
      box crystal_shader x (0.1 + sind(30) * 0.1) 0 0.12 0.12 0.12
    } else if (x > 0.1) {
      cyl crystal_shader x (0.1 + sinr(pi / 6) * 0.1) 0 0.06 0.12
    } else {
      sdf crystal_shader res=18 x 0.15 0 {
        smin 0.02 {
          for dx -0.05, 0.05 {
            if (dx < 0) {
              ball dx 0 0 0.06
            } else {
              ball dx 0 0 0.05
            }
          }
        }
      }
    }
  }
}
"#;
    let p = Project::from_source(tier1_src).expect("parse tier1_scene");
    let mut comp = SceneCompiler::new();
    comp.bake_ao_rays = 4;
    let w = comp.compile(&p, "tier1_scene", 0.0).expect("compile tier1_scene");
    assert_eq!(w.instances.len(), 3);
    let crystal = w
        .materials
        .iter()
        .find(|m| m.name == "crystal_shader")
        .expect("crystal_shader material");
    assert!(
        crystal.wgsl_body.contains("out.ior = clamp("),
        "expected emitted out.ior in WGSL:\n{}",
        crystal.wgsl_body
    );
    assert!(crystal.wgsl_body.contains("hsvToLinearRgb("));
    assert!(crystal.wgsl_body.contains("luma3("));
    assert!(crystal.wgsl_body.contains("dot("));
    assert!(crystal.wgsl_body.contains("cross("));
    assert!(crystal.wgsl_body.contains("safeNorm3("));
    assert!(crystal.wgsl_body.contains("length("));
    assert!(crystal.wgsl_body.contains("clamp("));
}

#[test]
fn test_tier2_ergonomics_canvas_cuts_and_queries() {
    use glam::Vec3;
    use studio_ir::View;

    let tier2_src = r#"
tex panel_hud 256x128 {
  rgrad #1b2c44 #090e18 0.5 0.5 0.6
  clip_circle 0.25 0.5 0.36 {
    ring #45d1ff 0.25 0.5 0.32 0.03
    arc_text #f4ecd8 0.25 0.5 0.22 -140 -40 0.09 "DEPTH"
  }
  clip_rect 0.52 0.15 0.44 0.70 {
    rect #132236 0.50 0.10 0.50 0.80
    text #ffd166 0.74 0.50 0.18 "WIDE LABEL TEXT" align=center rot=12 max_w=0.38
  }
}

mat hud_mat {
  color = sample(panel_hud, u, v)
  rough = 0.35
}
mat brass #c99a44 rough=0.25 metal=0.9
mat steel #8a95a5 rough=0.35 metal=0.88
mat copper #b8673a rough=0.30 metal=0.9

def twin_part {
  group left { box brass -0.1 0.1 0 0.1 0.1 0.1 }
  group right { box steel 0.1 0.1 0 0.1 0.1 0.1 }
}

scene tier2_scene {
  camera 0 0.5 2.0 0 0.2 0 40
  // Huge ocean floor excluded from bounds
  box #223344 0 -1.0 0 80 0.1 80 bounds=0

  // Targeted paint: remap only brass -> copper, leave steel intact
  group remapped {
    paint brass -> copper {
      twin_part
    }
  }

  // joint with local=1 places child directly at pivot (0.5, 0.2, 0.0)
  joint arm_local 0.5 0.2 0.0 0 1 0 90 local=1 {
    group tip { box brass 0 0 0 0.1 0.1 0.1 }
  }
  // Prefix-collision check: "arm_local_extra" must not be sliced when querying "arm_local"
  group arm_local_extra {
    box steel -0.6 0.2 0.0 0.1 0.1 0.1
  }

  decal hud_mat 0 0.35 0.4 0.4 0.2
}
"#;
    let p = Project::from_source(tier2_src).expect("parse tier2_scene");
    let mut comp = SceneCompiler::new();
    comp.bake_ao_rays = 4;
    let w = comp.compile(&p, "tier2_scene", 0.0).expect("compile tier2_scene");

    // 1. Rectangular texture dimensions & non-empty RGBA
    assert_eq!(w.textures.len(), 1);
    assert_eq!(w.textures[0].width, 256);
    assert_eq!(w.textures[0].height, 128);
    assert_eq!(w.textures[0].rgba.len(), 256 * 128 * 4);

    // 2. bounds=0 keeps world.bounds tight (< 5m span, NOT 80m)
    let span = w.bounds.max - w.bounds.min;
    assert!(span.x < 5.0 && span.z < 5.0, "bounds=0 was not excluded: span={span:?}");

    // 3. Targeted paint: remapped/left uses copper, remapped/right stays steel
    let copper_id = w.materials.iter().position(|m| m.name == "copper").expect("copper mat") as u32;
    let steel_id = w.materials.iter().position(|m| m.name == "steel").expect("steel mat") as u32;
    let left_inst = w.instances.iter().find(|i| i.path.contains("remapped") && i.path.contains("left")).expect("left");
    let right_inst = w.instances.iter().find(|i| i.path.contains("remapped") && i.path.contains("right")).expect("right");
    assert_eq!(left_inst.material_id, copper_id, "brass should have been remapped to copper");
    assert_eq!(right_inst.material_id, steel_id, "steel should remain untouched");

    // 4. joint local=1 puts child center at (0.5, 0.2, 0.0)
    let tip_inst = w.instances.iter().find(|i| i.path.contains("tip")).expect("tip");
    let tip_center = (tip_inst.world_bounds.min + tip_inst.world_bounds.max) * 0.5;
    assert!(
        (tip_center - Vec3::new(0.5, 0.2, 0.0)).length() < 0.02,
        "joint local=1 center mismatch: {tip_center:?}"
    );

    // 5. Glob and bare-segment locate + prefix boundary guard
    let space = w.build_space();
    assert!(!space.locate("tip").expect("bare locate").1.is_empty(), "bare segment match failed");
    assert!(!space.locate("**/tip").expect("recursive glob").1.is_empty(), "recursive glob failed");
    assert!(!space.locate("remapped/*").expect("single-star glob").1.is_empty(), "single-star glob failed");
    let m_report = space.measure("arm_local").expect("measure arm_local");
    assert!(m_report.contains("arm_local"));

    // 6. Bidirectional cuts in BVH pick: camera aimed straight at tip (0.5, 0.2, 0.0)
    let view = View {
        eye: Vec3::new(0.5, 0.2, 1.5),
        target: Vec3::new(0.5, 0.2, 0.0),
        near: 0.05,
        far: 20.0,
        span: 0.0,
        fov: 40.0,
    };
    let hit_uncut = space
        .pick(view, (Vec3::splat(-1.0e6), Vec3::splat(1.0e6)), 50.0, 50.0, 100, 100)
        .expect("pick uncut");
    assert!(hit_uncut.starts_with("Hit "), "expected uncut hit on tip, got: {hit_uncut}");
    // Clip x < 0.6 -> tip at x=0.5 is clipped away!
    let hit_cut_min = space
        .pick(view, (Vec3::new(0.6, -1.0e6, -1.0e6), Vec3::splat(1.0e6)), 50.0, 50.0, 100, 100)
        .expect("pick cut min");
    assert_eq!(hit_cut_min, "No hit.", "expected tip at x=0.5 to be clipped by cut_min.x=0.6");
}

#[test]
fn test_tier3_geometry_upgrades() {
    let tier3_src = r#"
mat bark #5b3c24 rough=0.75
mat tile #3a424e rough=0.45
mat cedar #8d5c34 rough=0.65
mat brass #c99a44 rough=0.25 metal=0.92
mat stone #7a7e82 rough=0.80
mat leaf #9e3223 rough=0.55

scene tier3_scene {
  // 1. Tapered per-point tube spline
  group trunk {
    tube bark 0.05 0,0,0:0.08 0.05,0.4,0.02:0.055 0.14,0.8,0.06:0.02 n=16
  }

  // 2. Seeded SDF displace (seed=1 vs seed=2 must produce distinct meshes; repeated seed=1 hits cache)
  group rock_a {
    sdf stone res=18 -0.6 0.15 0 {
      displace fbm 4.0 0.03 seed=1 { ball 0 0 0 0.14 }
    }
  }
  group rock_b {
    sdf stone res=18 -0.2 0.15 0 {
      displace fbm 4.0 0.03 seed=2 { ball 0 0 0 0.14 }
    }
  }
  group rock_a_dup {
    sdf stone res=18 0.2 0.15 0 {
      displace fbm 4.0 0.03 seed=1 { ball 0 0 0 0.14 }
    }
  }

  // 3. Solid surface shell with thickness= and dual back_mat=
  group canopy {
    surface tile 8 8 (u - 0.5) (0.8 + 0.12 * sin(u * 180)) (v - 0.5) thickness=0.04 back_mat=cedar
  }
  group thin_shell {
    surface tile 6 6 (u + 1.0) 0.5 (v - 0.5) thickness=0.03
  }

  // 4. Native disc (solid & annular) and band (full & partial arc)
  group dial_disc { disc brass 1.0 0.05 0.0 0.22 h=0.01 n=32 }
  group washer_disc { disc brass 1.5 0.05 0.0 0.22 inner_r=0.10 h=0.01 n=32 }
  group full_band { band brass 1.0 0.15 0.6 0.20 0.08 thickness=0.015 n=32 }
  group arc_band { band brass 1.5 0.15 0.6 0.20 0.08 thickness=0.015 start=0 span=120 n=24 }

  // 5. Exclusion-aware + occlusion-aware scatter on ground plane
  group ground {
    box stone 0 -0.02 0 4.0 0.04 4.0
  }
  group pond {
    box #224466 -1.2 0.01 1.0 1.2 0.08 1.2
  }
  group shelter_roof {
    box tile 1.2 0.60 1.0 1.2 0.06 1.2
  }
  scatter ground count=40 min_dist=0.12 seed=7 exclude=pond avoid_occluded=1 {
    group pebble { ball leaf 0 0.02 0 0.02 n=8 }
  }

  // 6. High-level subd_loft with mirror=x symmetry and procedural ring loop
  group fairing {
    subd_loft brass levels=2 mirror=x cap=1 0 0.35 -1.4 {
      for i 0..3 {
        let u = i / 3
        let z = -0.5 + u * 1.0
        let w = 0.08 + 0.24 * sin(u * 180)
        let h = 0.06 + 0.18 * sin(u * 180)
        ring z=z 0,h w,0 0,(-h)
      }
    }
  }
}
"#;

    let proj = Project::from_source(tier3_src).expect("parse tier3_scene");
    let mut comp = SceneCompiler::new();
    comp.bake_ao_rays = 4;
    let w = comp.compile(&proj, "tier3_scene", 0.0).expect("compile tier3_scene");

    // 1. Tapered tube exists with valid non-degenerate bounds
    let trunk = w.instances.iter().find(|i| i.path.contains("trunk")).expect("trunk");
    assert!(trunk.mesh.indices.len() > 100);
    assert!(trunk.world_bounds.max.y > 0.75);

    // 2. Seeded SDF displace: rock_a and rock_a_dup share mesh_id (cache hit!), rock_b differs
    let rock_a = w.instances.iter().find(|i| i.path.contains("rock_a:")).expect("rock_a");
    let rock_b = w.instances.iter().find(|i| i.path.contains("rock_b")).expect("rock_b");
    let rock_a_dup = w.instances.iter().find(|i| i.path.contains("rock_a_dup")).expect("rock_a_dup");
    assert_eq!(rock_a.mesh_id, rock_a_dup.mesh_id, "same seed should hit mesh cache");
    assert_ne!(rock_a.mesh_id, rock_b.mesh_id, "different seed must produce distinct SDF mesh");

    // 3. Dual-material solid surface shell emits both front (tile) and back (cedar) instances
    let tile_id = w.materials.iter().position(|m| m.name == "tile").expect("tile") as u32;
    let cedar_id = w.materials.iter().position(|m| m.name == "cedar").expect("cedar") as u32;
    let canopy_parts: Vec<_> = w.instances.iter().filter(|i| i.path.contains("canopy")).collect();
    assert_eq!(canopy_parts.len(), 2, "dual-material surface should emit front + back");
    assert!(canopy_parts.iter().any(|i| i.material_id == tile_id));
    assert!(canopy_parts.iter().any(|i| i.material_id == cedar_id));

    // 4. Native disc & band bounds check
    let dial = w.instances.iter().find(|i| i.path.contains("dial_disc")).expect("dial_disc");
    assert!((dial.world_bounds.max.x - dial.world_bounds.min.x - 0.44).abs() < 0.02);
    let washer = w.instances.iter().find(|i| i.path.contains("washer_disc")).expect("washer_disc");
    assert!(washer.mesh.indices.len() > dial.mesh.indices.len());
    let arc = w.instances.iter().find(|i| i.path.contains("arc_band")).expect("arc_band");
    assert!(arc.mesh.indices.len() > 20);

    // 5. Exclusion- and occlusion-aware scatter: zero pebbles inside pond or under shelter_roof
    let pebbles: Vec<_> = w.instances.iter().filter(|i| i.path.contains("pebble")).collect();
    assert!(!pebbles.is_empty(), "scatter should place pebbles in open areas");
    for p in &pebbles {
        let c = p.world_bounds.center();
        let in_pond = c.x >= -1.8 && c.x <= -0.6 && c.z >= 0.4 && c.z <= 1.6;
        assert!(!in_pond, "pebble spawned inside excluded pond at {c:?}");
        let under_roof = c.x >= 0.6 && c.x <= 1.8 && c.z >= 0.4 && c.z <= 1.6;
        assert!(!under_roof, "pebble spawned under occluding shelter_roof at {c:?}");
    }

    // 6. Mirrored subd_loft is symmetric around x=0 and has smooth subdivided faces
    let fairing = w.instances.iter().find(|i| i.path.contains("fairing")).expect("fairing");
    assert!(fairing.mesh.indices.len() > 200);
    assert!(
        (fairing.world_bounds.min.x + fairing.world_bounds.max.x).abs() < 0.01,
        "mirrored subd_loft should be symmetric in X: {:?}",
        fairing.world_bounds
    );

    // 7. Warm recompile must have zero mesh cache misses
    let w2 = comp.compile(&proj, "tier3_scene", 0.5).expect("warm recompile tier3");
    assert_eq!(w2.stats.mesh_cache_misses, 0);
}

#[test]
fn test_tier4_fixes_and_features() {
    use glam::Vec3;
    use studio_geom::primitives::{make_ball, make_shell_split};

    // 1. Bug 1: make_ball outward triangle winding
    let ball = make_ball(1.0, 1.0, 1.0, 16).expect("make_ball");
    for tri in ball.indices.chunks_exact(3) {
        let a = Vec3::from(ball.vertices[tri[0] as usize].pos);
        let b = Vec3::from(ball.vertices[tri[1] as usize].pos);
        let c = Vec3::from(ball.vertices[tri[2] as usize].pos);
        let fnrm = (b - a).cross(c - a);
        if fnrm.length_squared() > 1e-10 {
            let centroid = (a + b + c) / 3.0;
            assert!(
                fnrm.dot(centroid) > 0.0,
                "ball triangle has inward winding: centroid={centroid:?}, fnrm={fnrm:?}"
            );
        }
    }

    // 2. Bug 2: make_shell / make_shell_split on split-normal grid has zero internal diagonal rim fins
    let tier4_src = r#"
tex dial_tex 256 {
  clear #121a24
  ring #d8b460 0.5 0.5 0.45 0.02
  arc_text #f5ecd2 0.5 0.5 0.34 -145 -35 0.085 "RPM x1000"
  arc_text #f5ecd2 0.5 0.5 0.34 30 150 0.085 "OIL TEMP" flip=1
  arc_text #a0d8ff 0.5 0.5 0.24 150 30 0.070 "BAR" flip=1
}

mat pow_and_emit {
  let mask = pow(max(0.0, x), 2.2) + (max(0.0, y) ** 1.5)
  color = mix(#223344, #cc8844, clamp(mask, 0.0, 1.0))
  emit = #33ccff * (0.5 + 0.5 * sin(t * 3.0))
  rough = 0.35
}

mat waving_cloth {
  let wave = sin(wx * 4.0 + t * 5.0) * 0.08
  color = #8c2832
  rough = 0.72
  deform_y = wave * clamp(u, 0.0, 1.0)
}

mat dial_mat {
  color = sample(dial_tex, u, v)
  rough = 0.25
}

mat steel #8a95a5 rough=0.30 metal=0.90
mat interior #2c2420 rough=0.75

scene tier4_scene {
  camera 0 1.2 3.2 0 0.3 0 40

  // Multiline continuation with backslash and parenthesized multiline expression + inline comment
  group ground {
    box steel \
      0 (
        -0.05 // floor offset
        + 0.0
      ) 0 4.0 0.1 4.0
  }

  // Elliptical flattened tube with roll
  group leaf_blade {
    tube steel 0.08 0,0.1,0:0.06 0.2,0.5,0.05:0.10 0.5,0.8,0.1:0.02 aspect=0.28 roll=25 n=14
  }

  // Parametric dome with split normals + shell_split (no internal fins!) and flip=1 comparison
  group dome_up {
    surface pow_and_emit 8 6 (u - 0.5) (0.2 + 0.15 * sin(u * 180) * sin(v * 180)) (v - 0.5)
  }
  group dome_flip {
    surface pow_and_emit 8 6 (u - 0.5) (0.2 + 0.15 * sin(u * 180) * sin(v * 180)) (v - 0.5) flip=1
  }

  // subd_loft with longitudinal crease_cols + thickness + back_mat
  group fender {
    subd_loft steel levels=2 mirror=x crease_cols=1 crease_weight=2.5 thickness=0.025 back_mat=interior 0 0.4 0 {
      ring z=-0.5 0.0,0.0 0.25,0.05 0.30,0.22 0.0,0.28
      ring z=0.0  0.0,0.0 0.32,0.06 0.38,0.26 0.0,0.34
      ring z=0.5  0.0,0.0 0.22,0.04 0.26,0.20 0.0,0.24
    }
  }

  // GPU vertex-deformed banner
  group banner {
    surface waving_cloth 12 4 (u * 0.8) (0.6 + v * 0.4) -0.8
  }

  decal dial_mat 0.9 0.5 0.2 0.4 0.4

  scatter ground count=25 min_dist=0.15 seed=3 {
    ball steel 0 0.03 0 0.03 n=8
  }
}
"#;
    let proj = Project::from_source(tier4_src).expect("parse tier4_scene");
    let mut comp = SceneCompiler::new();
    comp.bake_ao_rays = 4;
    let w = comp.compile(&proj, "tier4_scene", 0.0).expect("compile tier4_scene");

    // 3. Bug 3: pow clamping in WGSL & colored emit
    let m_pow = w.materials.iter().find(|m| m.name == "pow_and_emit").expect("pow_and_emit");
    assert!(
        m_pow.wgsl_body.contains("pow(max(1e-6,"),
        "pow must clamp base >= 1e-6:\n{}",
        m_pow.wgsl_body
    );
    assert!(
        m_pow.wgsl_body.contains("out.emit_color =") && m_pow.wgsl_body.contains("out.emit_has_color = 1.0"),
        "vector emit must emit out.emit_color:\n{}",
        m_pow.wgsl_body
    );

    // 4. GPU vertex deform populated and included in shader_hash
    let m_wave = w.materials.iter().find(|m| m.name == "waving_cloth").expect("waving_cloth");
    assert!(
        m_wave.deform_wgsl_body.contains("d_out.y +=") && m_wave.deform_wgsl_body.contains("is_active = 1.0"),
        "deform_y must compile into deform_wgsl_body:\n{}",
        m_wave.deform_wgsl_body
    );

    // 5. surface flip=1 reverses average normal Y compared to flip=0
    let dome_up = w.instances.iter().find(|i| i.path.contains("dome_up")).expect("dome_up");
    let dome_flip = w.instances.iter().find(|i| i.path.contains("dome_flip")).expect("dome_flip");
    let avg_ny = |mesh: &studio_geom::Mesh| -> f32 {
        mesh.vertices.iter().map(|v| v.normal[1]).sum::<f32>() / mesh.vertices.len().max(1) as f32
    };
    assert!(
        avg_ny(&dome_up.mesh) * avg_ny(&dome_flip.mesh) < -0.5,
        "flip=1 should negate surface normals: up={}, flip={}",
        avg_ny(&dome_up.mesh),
        avg_ny(&dome_flip.mesh)
    );

    // Verify make_shell_split on dome_up produces exact perimeter rim count (no internal diagonal fins)
    let (front_s, back_s) = make_shell_split(&dome_up.mesh, 0.02, 85.0).expect("shell_split");
    let base_tris = dome_up.mesh.indices.len() / 3;
    let perimeter_edges = 2 * (8 + 6); // 28 boundary edges -> 56 rim triangles
    assert_eq!(back_s.indices.len() / 3, base_tris);
    assert_eq!(
        front_s.indices.len() / 3,
        base_tris + perimeter_edges * 2,
        "shell_split should only bridge true outer boundary edges, not internal split-normal seams"
    );

    // 6. subd_loft with crease_cols + back_mat emits front + back instances
    let fender_parts: Vec<_> = w.instances.iter().filter(|i| i.path.contains("fender")).collect();
    assert_eq!(fender_parts.len(), 2, "subd_loft with back_mat should emit front and back meshes");

    // 7. Elliptical tube aspect != 1 compiles with valid non-degenerate geometry
    let blade = w.instances.iter().find(|i| i.path.contains("leaf_blade")).expect("leaf_blade");
    assert!(blade.mesh.indices.len() > 200);

    // 8. arc_text flip=1 rendered non-background pixels onto dial_tex
    let dial_tex = &w.textures[0];
    let bright_px = dial_tex
        .rgba
        .chunks_exact(4)
        .filter(|px| px[0] > 180 && px[1] > 170)
        .count();
    assert!(bright_px > 200, "expected readable arc_text glyphs on dial_tex, got {bright_px}");

    // 9. Warm recompile across time hits mesh cache AND scatter cache
    let w2 = comp.compile(&proj, "tier4_scene", 0.5).expect("warm compile tier4");
    assert_eq!(w2.stats.mesh_cache_misses, 0);
    assert_eq!(w.instances.len(), w2.instances.len());

    // 10. Strict material type-checking rejects color assigned to scalar channel
    let bad_mat = Project::from_source(
        "mat bad { rough = #ff0000 }\nscene s { box bad 0 0 0 1 1 1 }",
    )
    .expect("parse bad_mat");
    let err_mat = comp.compile(&bad_mat, "s", 0.0).unwrap_err().to_string();
    assert!(
        err_mat.contains("expects scalar f32") && err_mat.contains("mat bad"),
        "expected strict material type error, got: {err_mat}"
    );

    // 11. Vertex deform rejects texture sample()
    let bad_deform = Project::from_source(
        "tex t 64 { clear #888 }\nmat m { color = #fff\n deform_y = luma(sample(t, u, v)) }\nscene s { box m 0 0 0 1 1 1 }",
    )
    .expect("parse bad_deform");
    let err_deform = comp.compile(&bad_deform, "s", 0.0).unwrap_err().to_string();
    assert!(
        err_deform.contains("sample()"),
        "expected deform texture error, got: {err_deform}"
    );

    // 12. SDF arity diagnostics hint `cone` when 6 args passed to `cyl`
    let bad_sdf = Project::from_source(
        "scene s { sdf #888 res=12 { cyl 0 0 0 0.2 0.1 0.5 } }",
    )
    .expect("parse bad_sdf");
    let err_sdf = comp.compile(&bad_sdf, "s", 0.0).unwrap_err().to_string();
    assert!(
        err_sdf.contains("sdf cyl expects 5 arguments") && err_sdf.contains("cone"),
        "expected SDF arity hint, got: {err_sdf}"
    );
}

#[test]
fn test_spatial_verifier_flush_overlap_floating_and_determinism() {
    use studio_ir::{FindingKind, VerifyConfig};

    // 1. Clean flush-seated stack (gap = 0): zero overlaps, zero floating, zero near-miss gaps
    let clean_src = r#"
scene clean_stack {
  group floor { box #555 0 -0.05 0 2.0 0.10 2.0 }
  group base  { box #888 0  0.10 0 0.6 0.20 0.6 }
  group top   { box #aaa 0  0.30 0 0.3 0.20 0.3 }
}
"#;
    let p_clean = Project::from_source(clean_src).expect("parse clean");
    let mut comp = SceneCompiler::new();
    comp.bake_ao_rays = 0;
    let w_clean = comp.compile(&p_clean, "clean_stack", 0.0).expect("compile clean");
    let rep_clean = w_clean.verify(&VerifyConfig::default());
    assert_eq!(rep_clean.overlaps, 0, "flush boxes must have 0 overlaps: {:?}", rep_clean.findings);
    assert_eq!(rep_clean.floating, 0, "flush stack must have 0 floating: {:?}", rep_clean.findings);
    assert_eq!(rep_clean.near_miss_gaps, 0, "flush stack must have 0 near-miss gaps: {:?}", rep_clean.findings);

    // 2. Deliberate overlaps (box + dense sphere penetrating wall by 15mm) + floating + near-miss + bounds=0 backdrop
    let defect_src = r#"
scene defect_scene {
  // Huge backdrop wall intersecting everything, excluded via bounds=0
  group backdrop bounds=0 { box #224466 0 0.5 0 10.0 10.0 10.0 }

  group floor { box #555 0 -0.05 0 4.0 0.10 4.0 }
  group wall  { box #777 0  0.50 -0.10 2.0 1.00 0.20 }
  // Dense curved sphere (r=0.10, n=48) penetrating wall front face (z=0.0) by 15 mm (z in [-0.015, 0.185])
  group dense_orb { ball #cc6633 0.0 0.50 0.085 0.10 n=48 }

  // Floating box 50 mm above floor (y in [0.05, 0.25])
  group floater { box #cc3333 1.0 0.15 0.5 0.2 0.2 0.2 }

  // Near-miss box 3 mm above floor (y in [0.003, 0.203])
  group near_box { box #33cc33 -1.0 0.103 0.5 0.2 0.2 0.2 }
}
"#;
    let p_def = Project::from_source(defect_src).expect("parse defect");
    let w_def = comp.compile(&p_def, "defect_scene", 0.0).expect("compile defect");
    let cfg = VerifyConfig::default(); // tol_mm=1.0, gap_mm=5.0
    let rep1 = w_def.verify(&cfg);
    let rep2 = w_def.verify(&cfg);

    // Backdrop excluded via bounds=0
    assert_eq!(rep1.parts_excluded_bounds0, 1);
    assert_eq!(rep1.parts_checked, 5);
    assert!(
        !rep1.findings.iter().any(|f| f.part_a.contains("backdrop") || f.part_b.contains("backdrop")),
        "bounds=0 backdrop must never be flagged: {:?}",
        rep1.findings
    );

    // Dense sphere <-> wall overlap detected with accurate ~15 mm penetration depth and focus point
    let orb_hit = rep1
        .findings
        .iter()
        .find(|f| {
            f.kind == FindingKind::Overlap
                && ((f.part_a.contains("dense_orb") && f.part_b.contains("wall"))
                    || (f.part_b.contains("dense_orb") && f.part_a.contains("wall")))
        })
        .expect("dense sphere penetrating wall must be detected");
    assert!(
        (orb_hit.metric_mm - 15.0).abs() < 1.5,
        "expected ~15 mm penetration depth, got {:.2} mm",
        orb_hit.metric_mm
    );
    assert!(
        orb_hit.point[2].abs() < 0.02 && (orb_hit.point[1] - 0.50).abs() < 0.05,
        "unexpected intersection focus point: {:?}",
        orb_hit.point
    );
    assert!(orb_hit.suggested_cut.starts_with("view(cuts="));

    // Floating box 50 mm above floor detected
    let float_hit = rep1
        .findings
        .iter()
        .find(|f| f.kind == FindingKind::Floating && f.part_a.contains("floater"))
        .expect("floating box must be detected");
    assert!(
        (float_hit.metric_mm - 50.0).abs() < 0.5,
        "expected 50 mm floating gap, got {:.2} mm",
        float_hit.metric_mm
    );
    assert!(float_hit.part_b.contains("floor"), "expected floor support, got {}", float_hit.part_b);

    // Near-miss box 3 mm above floor detected
    let near_hit = rep1
        .findings
        .iter()
        .find(|f| f.kind == FindingKind::NearMissGap && f.part_a.contains("near_box"))
        .expect("near-miss box must be detected");
    assert!(
        (near_hit.metric_mm - 3.0).abs() < 0.5,
        "expected 3 mm near-miss gap, got {:.2} mm",
        near_hit.metric_mm
    );

    // Strict deterministic reproducibility across repeated runs (ignoring wall-clock verify_ms)
    assert_eq!(rep1.overlaps, rep2.overlaps);
    assert_eq!(rep1.floating, rep2.floating);
    assert_eq!(rep1.near_miss_gaps, rep2.near_miss_gaps);
    assert_eq!(rep1.pairs_broadphase, rep2.pairs_broadphase);
    assert_eq!(rep1.pairs_narrowphase, rep2.pairs_narrowphase);
    assert_eq!(rep1.findings.len(), rep2.findings.len());
    for (a, b) in rep1.findings.iter().zip(rep2.findings.iter()) {
        assert_eq!(a.kind, b.kind);
        assert_eq!(a.part_a, b.part_a);
        assert_eq!(a.part_b, b.part_b);
        assert_eq!(a.metric_mm, b.metric_mm);
        assert_eq!(a.point, b.point);
        assert_eq!(a.suggested_cut, b.suggested_cut);
    }

    // 3. Deterministic budget cap test
    let tight_cfg = VerifyConfig {
        max_pair_node_visits: 2,
        max_pair_tri_tests: 2,
        ..VerifyConfig::default()
    };
    let rep_capped = w_def.verify(&tight_cfg);
    assert!(rep_capped.budget_capped, "expected budget_capped=true under tiny visit cap");
    assert!(rep_capped.budget_capped_pairs >= 1);
}

#[test]
fn test_spatial_verifier_unmarked_backdrop_decal_and_balanced_quotas() {
    use studio_ir::{FindingKind, VerifyConfig};

    let src = r#"
mat label #eee rough=0.8
scene tuned_edge_cases {
  // Distant unmarked sky panel dipping below y=0 (forgets bounds=0)
  group sky_panel { box #6699cc -8.0 1.0 -6.0 6.0 6.0 0.05 }

  // Canonical room floor straddling y=0 (y in [-0.10, 0.00])
  group floor { box #555 0 -0.05 0 4.0 0.10 4.0 }
  // Wall seated flush on floor (front face at z = -0.50)
  group wall  { box #777 0 0.50 -0.60 2.0 1.0 0.20 }

  // Intentional 3 mm anti-z-fighting decal in front of wall (z = -0.497) -> NOT a defect
  group good_sign { decal label 0 0.50 -0.497 0.30 0.20 }
  // Truly detached decal 50 mm in front of wall (z = -0.45) -> MUST be flagged as floating!
  group bad_sign  { decal label 0.6 0.50 -0.450 0.30 0.20 }

  // Deliberately overlapping boxes to generate multiple overlap errors + test balanced truncation
  group ov_a { box #aa4444 -0.8 0.10 0.5 0.30 0.20 0.30 }
  group ov_b { box #44aa44 -0.7 0.10 0.5 0.30 0.20 0.30 }
  group ov_c { box #4444aa -0.6 0.10 0.5 0.30 0.20 0.30 }
  group ov_d { box #aaaa44 -0.5 0.10 0.5 0.30 0.20 0.30 }
}
"#;
    let p = Project::from_source(src).expect("parse tuned_edge_cases");
    let mut comp = SceneCompiler::new();
    comp.bake_ao_rays = 2;
    let w = comp.compile(&p, "tuned_edge_cases", 0.0).expect("compile");

    let rep = w.verify(&VerifyConfig::default());
    // Floor and wall must be grounded despite sky_panel dipping to y=-2.0
    assert_eq!(
        rep.floating, 1,
        "only bad_sign should be floating, got {:?}",
        rep.findings
    );
    assert_eq!(
        rep.near_miss_gaps, 0,
        "good_sign (3mm decal) must not be a near_miss_gap"
    );
    let bad = rep
        .findings
        .iter()
        .find(|f| f.kind == FindingKind::Floating)
        .expect("bad_sign floating finding");
    assert!(bad.part_a.contains("bad_sign"));
    assert!(
        (bad.metric_mm - 50.0).abs() < 1.0,
        "expected ~50 mm detached decal gap, got {:.2} mm",
        bad.metric_mm
    );

    // Balanced truncation: even with max_findings=3 and 4+ overlaps, floating finding survives!
    let tiny_cap = VerifyConfig {
        max_findings: 3,
        ..VerifyConfig::default()
    };
    let rep_small = w.verify(&tiny_cap);
    assert_eq!(rep_small.findings.len(), 3);
    assert!(
        rep_small.findings.iter().any(|f| f.kind == FindingKind::Floating),
        "balanced truncation must preserve floating findings when overlaps exceed max_findings: {:?}",
        rep_small.findings
    );
}

#[test]
fn test_v2_unemitted_let_bindings_emit_zero_instances() {
    let src = r#"
mat brass { color #c99b49; metal 0.85; rough 0.25 }
def Spacer(h=0.08) {
  cyl brass 0.03 h
}
scene main {
  let raw_box = box brass 0.20 0.10 0.20
  let raw_def = Spacer(h=0.12)
  let raw_grp = group {
    box brass 0.10 0.05 0.10
  }
  let sentinel_p = box brass 0.05 0.05 0.05
  let sentinel = place sentinel_p 0 0.025 0
}
"#;
    let p = Project::from_source(src).expect("parse unemitted let");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile unemitted let");
    assert_eq!(
        w.instances.len(),
        1,
        "pure unemitted `let` bindings must emit 0 instances (only sentinel should emit): {:?}",
        w.instances.iter().map(|i| &i.path).collect::<Vec<_>>()
    );
    assert!(w.instances[0].path.contains("sentinel"));
}

#[test]
fn test_v2_distal_joint_port_animation_and_lexical_paint_group_isolation() {
    let src = r#"
mat steel { color #424852; metal 0.85; rough 0.35 }
mat brass { color #d4a64a; metal 0.90; rough 0.22 }
mat copper { color #c8643a; metal 0.88; rough 0.28 }

scene main {
  timeline duration=2.0 fps=24 loop=1
  let post_part = cyl steel 0.03 0.40
  let arm_part  = box steel 0.04 0.30 0.04
  let tip_part  = cyl brass 0.025 0.12

  let post = place post_part 0 0.20 0

  // Joint sits inside a `paint steel` + `group mechanism` lexical scope
  // Side-mounted trunnion hinge at post.front so +30 deg Z swing never clips post
  group mechanism {
    paint steel {
      joint arm_j at post.front axis=(0,0,1) angle=60*t {
        let arm = attach arm_part.back to post.front offset=(0, 0.12, 0)
        port distal = arm.top
      }
    }
  }

  // External attachment outside `paint steel` and `group mechanism`:
  // MUST animate with `arm_j` at t=0.5, MUST have copper paint (not steel),
  // and MUST have lexical group path `optics/...` (not `mechanism/...`)!
  group optics {
    paint copper {
      let eyepiece = attach tip_part.bottom to arm_j.distal
    }
  }
}
"#;
    let p = Project::from_source(src).expect("parse distal joint");
    let mut comp = SceneCompiler::new();
    let w0 = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile t=0");
    let w5 = comp
        .compile_with_options(&p, "main", 0.5, studio_ir::CompileOptions::geometry_only())
        .expect("compile t=0.5");

    assert_eq!(w0.instances.len(), 3);
    assert_eq!(w5.instances.len(), 3);

    let eye0 = w0
        .instances
        .iter()
        .find(|i| i.path.contains("eyepiece"))
        .expect("eyepiece at t=0");
    let eye5 = w5
        .instances
        .iter()
        .find(|i| i.path.contains("eyepiece"))
        .expect("eyepiece at t=0.5");

    // Lexical group path isolation
    assert!(
        eye0.path.starts_with("optics"),
        "expected lexical group 'optics', got '{}'",
        eye0.path
    );
    assert!(
        !eye0.path.contains("mechanism"),
        "distal attachment must NOT inherit joint's lexical group: '{}'",
        eye0.path
    );

    // Lexical paint material isolation (must be copper, not steel or brass)
    let eye_mat = &w0.materials[eye0.material_id as usize];
    assert_eq!(
        eye_mat.name, "copper",
        "distal attachment must preserve its own lexical paint ('copper'), got '{}'",
        eye_mat.name
    );

    // Kinematic animation: at t=0.5, angle = 30 deg about Z at post.top -> eyepiece moves in -X and lowers in Y!
    let c0 = eye0.world_bounds.center();
    let c5 = eye5.world_bounds.center();
    let disp = (c5 - c0).length();
    assert!(
        disp > 0.15,
        "distal eyepiece must animate with joint at t=0.5 (c0={c0:?}, c5={c5:?}, disp={disp:.4})"
    );
    assert!(
        c5.x < -0.10,
        "expected +30 deg Z rotation to swing eyepiece into -X, got c5={c5:?}"
    );
    // Verify spatial cleanliness at both t=0 and t=0.5
    let rep0 = w0.verify(&studio_ir::VerifyConfig::default());
    let rep5 = w5.verify(&studio_ir::VerifyConfig::default());
    assert_eq!(rep0.overlaps, 0, "t=0 overlaps: {:?}", rep0.findings);
    assert_eq!(rep0.floating, 0, "t=0 floating: {:?}", rep0.findings);
    assert_eq!(rep5.overlaps, 0, "t=0.5 overlaps: {:?}", rep5.findings);
    assert_eq!(rep5.floating, 0, "t=0.5 floating: {:?}", rep5.findings);
}

#[test]
fn test_v2_non_uniform_parent_scale_does_not_shear_child() {
    use glam::Mat3;

    let src = r#"
mat oak { color #8b6239; rough 0.65 }
mat brass { color #d4a64a; metal 0.9; rough 0.25 }

scene main {
  let beam_p = box oak 0.20 0.10 0.20
  let peg_p  = box brass 0.08 0.12 0.08

  // Parent is stretched 3x along X and tilted 20 deg around Z
  let beam = place beam_p 0 0.05 0 sx=3 sy=1 sz=1 rz=20
  let peg  = attach peg_p.bottom to beam.top inherit_scale=0
}
"#;
    let p = Project::from_source(src).expect("parse scale isolation");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile scale isolation");
    assert_eq!(w.instances.len(), 2);

    let peg = w
        .instances
        .iter()
        .find(|i| i.path.contains("peg"))
        .expect("peg instance");
    let lin = Mat3::from_mat4(peg.matrix);
    // Columns must be orthonormal (length == 1, pairwise dot == 0, det == +1): zero shear, zero stretch!
    assert!((lin.x_axis.length() - 1.0).abs() < 1e-4, "peg x_axis length = {}", lin.x_axis.length());
    assert!((lin.y_axis.length() - 1.0).abs() < 1e-4, "peg y_axis length = {}", lin.y_axis.length());
    assert!((lin.z_axis.length() - 1.0).abs() < 1e-4, "peg z_axis length = {}", lin.z_axis.length());
    assert!(lin.x_axis.dot(lin.y_axis).abs() < 1e-4, "peg sheared: x·y = {}", lin.x_axis.dot(lin.y_axis));
    assert!(lin.y_axis.dot(lin.z_axis).abs() < 1e-4, "peg sheared: y·z = {}", lin.y_axis.dot(lin.z_axis));
    assert!(lin.x_axis.dot(lin.z_axis).abs() < 1e-4, "peg sheared: x·z = {}", lin.x_axis.dot(lin.z_axis));
    assert!((lin.determinant() - 1.0).abs() < 1e-4, "peg det = {}", lin.determinant());
}

#[test]
fn test_v2_odd_parity_mirror_preserves_right_handed_det_and_outward_normals() {
    use glam::Mat3;

    let src = r#"
mat steel { color #505864; metal 0.85; rough 0.3 }
mat brass { color #d4a64a; metal 0.9; rough 0.25 }

scene main {
  let leg_p = box steel 0.06 0.30 0.06
  let cap_p = cyl brass 0.035 0.04

  mirror x keep=1 {
    let leg = place leg_p 0.20 0.15 0 rz=-15
  }
  // Attach to the mirrored leg's top port (`leg_m1.top`)
  let cap_r = attach cap_p.bottom to leg.top
  let cap_l = attach cap_p.bottom to leg_m1.top
}
"#;
    let p = Project::from_source(src).expect("parse odd mirror");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile odd mirror");
    assert_eq!(w.instances.len(), 4);

    for inst in &w.instances {
        let det = Mat3::from_mat4(inst.matrix).determinant();
        assert!(
            det > 0.99,
            "every emitted instance (including mirrored & attached) must have det > 0, got {} for {}",
            det,
            inst.path
        );
    }

    let cap_l = w
        .instances
        .iter()
        .find(|i| i.path.contains("cap_l"))
        .expect("cap_l");
    let cap_r = w
        .instances
        .iter()
        .find(|i| i.path.contains("cap_r"))
        .expect("cap_r");
    // Mirrored cap must sit symmetrically across X=0 with positive Y normal (upward, not inverted!)
    assert!(
        (cap_l.world_bounds.center().x + cap_r.world_bounds.center().x).abs() < 1e-3,
        "mirrored caps must be X-symmetric: L={:?}, R={:?}",
        cap_l.world_bounds.center(),
        cap_r.world_bounds.center()
    );
    let cap_l_up = Mat3::from_mat4(cap_l.matrix).y_axis;
    assert!(
        cap_l_up.y > 0.8,
        "mirrored cap must point upward (not inverted), got up={cap_l_up:?}"
    );

    let rep = w.verify(&studio_ir::VerifyConfig::default());
    assert_eq!(rep.overlaps, 0, "mirror attach overlaps: {:?}", rep.findings);
    assert_eq!(rep.floating, 0, "mirror attach floating: {:?}", rep.findings);
}

#[test]
fn test_v2_seat_on_25_deg_tilted_board_zero_overlaps_zero_floaters() {
    use glam::Mat3;

    let src = r#"
mat oak   { color #8a5e34; rough 0.65 }
mat brass { color #cfa146; metal 0.9; rough 0.25 }

def TransitBase {
  let plate = cyl brass 0.10 0.024
  let post  = cyl brass 0.025 0.16
  let p = place plate 0 0.012 0
  let s = attach post.bottom to p.top
}

scene main {
  let bench_p = box oak 1.20 0.04 0.80
  let board_p = box oak 0.80 0.03 0.56
  let stand_p = TransitBase

  // Ground bench + 25-degree tilted oak drawing board resting on bench
  let bench = place bench_p 0 0.02 0
  let board = seat board_p on bench rx=25
  // Seat mechanical stand cleanly onto the 25-degree tilted board with align=normal
  let stand = seat stand_p on board align=normal max_tilt=45
}
"#;
    let p = Project::from_source(src).expect("parse tilted seat");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile tilted seat");

    let stand_inst = w
        .instances
        .iter()
        .find(|i| i.path.contains("stand"))
        .expect("stand instance");
    let lin = Mat3::from_mat4(stand_inst.matrix);
    let up = lin.y_axis.normalize();
    // 25 deg tilt around X gives normal (0, cos(25°), sin(25°)) ~ (0, 0.9063, 0.4226)
    let expected_up = glam::Vec3::new(0.0, 25.0f32.to_radians().cos(), 25.0f32.to_radians().sin());
    assert!(
        up.dot(expected_up) > 0.99,
        "seated stand must align upright with tilted board normal (got up={up:?}, expected={expected_up:?})"
    );
    assert!(
        lin.determinant() > 0.99,
        "seated stand must remain right-handed (det={})",
        lin.determinant()
    );

    let rep = w.verify(&studio_ir::VerifyConfig::default());
    assert_eq!(rep.overlaps, 0, "tilted seat overlaps: {:?}", rep.findings);
    assert_eq!(rep.floating, 0, "tilted seat floating: {:?}", rep.findings);
}

#[test]
fn test_v2_project_onto_curved_sdf_and_subd_loft_mounts_badge_flush() {
    let src = r#"
mat steel { color #3d4450; metal 0.85; rough 0.35 }
mat brass { color #d8aa4a; metal 0.9; rough 0.22 }

scene main {
  let barrel_p = sdf steel res=40 {
    smin 0.02 {
      cyl 0 0.15 0 0.12 0.30
      ball 0 0.15 0 0.135
    }
  }
  let badge_p = box brass 0.05 0.03 0.008

  let barrel = place barrel_p 0 0 0
  // Project horizontally from +Z onto the curved SDF belly
  let mount = project((0, 0.15, 0.40), on=barrel, dir=(0, 0, -1))
  let badge = attach badge_p.back to mount
}
"#;
    let p = Project::from_source(src).expect("parse curved project");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile curved project");
    assert_eq!(w.instances.len(), 2);

    let badge = w
        .instances
        .iter()
        .find(|i| i.path.contains("badge"))
        .expect("badge instance");
    // Curved SDF belly around y=0.15 has radius ~0.135 -> badge center should sit near z ~ 0.139
    let bc = badge.world_bounds.center();
    assert!(
        bc.z > 0.12 && bc.z < 0.17,
        "projected badge must sit flush on curved SDF belly (z={:.4})",
        bc.z
    );

    let rep = w.verify(&studio_ir::VerifyConfig::default());
    assert_eq!(rep.overlaps, 0, "projected badge overlaps: {:?}", rep.findings);
    assert_eq!(rep.floating, 0, "projected badge floating: {:?}", rep.findings);
}

#[test]
fn test_v2_determinism_10x_rayon_compile_verify_byte_identical() {
    let src = r#"
mat oak   { color #8a5e34; rough 0.65 }
mat steel { color #3d4450; metal 0.85; rough 0.35 }
mat brass { color #d4a64a; metal 0.90; rough 0.22 }

verify {
  tol_mm = 1.0
  gap_mm = 5.0
}

scene main {
  let board_p = box oak 0.80 0.03 0.50
  let col_p   = cyl steel 0.03 0.24
  let cap_p   = cyl brass 0.04 0.03

  let board = place board_p 0 0.015 0
  let c1 = attach col_p.bottom to board.top offset=(-0.18, 0, 0)
  let c2 = attach col_p.bottom to board.top offset=(0.18, 0, 0)
  let cap1 = attach cap_p.bottom to c1.top
  let cap2 = attach cap_p.bottom to c2.top
  let tie  = span rod brass from c1.right to c2.left r=0.010
}
"#;
    let p = Project::from_source(src).expect("parse determinism scene");
    let mut baseline_json: Option<String> = None;

    for run in 0..10 {
        let mut comp = SceneCompiler::new();
        let w = comp
            .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
            .expect("compile");
        let cfg = w.verify_config.clone().unwrap_or_default();
        let mut rep = w.verify(&cfg);
        assert_eq!(rep.overlaps, 0, "run {run} overlaps: {:?}", rep.findings);
        assert_eq!(rep.floating, 0, "run {run} floating: {:?}", rep.findings);
        // Zero wall-clock timing field before checking byte-identical JSON determinism
        rep.verify_ms = 0.0;
        let payload = serde_json::json!({
            "ir_hash": w.ir_hash,
            "mesh_hashes": w.meshes.iter().map(|m| blake3::Hash::from(m.content_hash).to_hex().to_string()).collect::<Vec<_>>(),
            "report": rep,
        });
        let js = serde_json::to_string(&payload).expect("serialize");
        if let Some(ref base) = baseline_json {
            assert_eq!(
                &js, base,
                "run {run} diverged from run 0 deterministic compile+verify JSON!"
            );
        } else {
            baseline_json = Some(js);
        }
    }
}

#[test]
fn test_v2_geometry_only_check_mode_skips_ao_and_pbr_tex_but_keeps_relief_tex() {
    let src = r#"
tex pbr_grain 128 {
  clear #886644
  rect #775533 0.1 0.1 0.8 0.2
}
tex dial_height 64 {
  clear #404040
  circle #ffffff 0.5 0.5 0.35
}
mat oak {
  color = sample(pbr_grain, u, v)
  rough = 0.7
}
mat brass { color #cfa146; metal 0.9; rough 0.25 }

scene main {
  let slab = box oak 0.40 0.04 0.40
  let plate = relief_mesh brass dial_height 0.16 0.16 0.012 res=32 base=0.006
  let b = place slab 0 0.02 0
  let r = attach plate.bottom to b.top
}
"#;
    let p = Project::from_source(src).expect("parse geom_only test");
    let mut comp = SceneCompiler::new();
    let w_fast = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile geometry_only");
    let w_full = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::full())
        .expect("compile full");

    // Fast mode skips AO baking (ao_bake_ms == 0)
    assert_eq!(w_fast.stats.ao_bake_ms, 0.0, "geometry_only must skip AO baking");

    // PBR-only texture `pbr_grain` should be placeholder 1x1 in fast mode, while `dial_height` (used by relief_mesh) MUST stay 64x64!
    let pbr_t = w_fast.textures.iter().find(|t| t.name == "pbr_grain").expect("pbr_grain");
    let rel_t = w_fast.textures.iter().find(|t| t.name == "dial_height").expect("dial_height");
    assert_eq!((pbr_t.width, pbr_t.height), (1, 1), "PBR-only texture must be skipped in geometry_only mode");
    assert_eq!((rel_t.width, rel_t.height), (64, 64), "relief_mesh texture must still be decoded in geometry_only mode");

    // Identical triangle counts & bounds between fast and full compile
    assert_eq!(w_fast.triangle_count, w_full.triangle_count);
    let rep_fast = w_fast.verify(&studio_ir::VerifyConfig::default());
    let rep_full = w_full.verify(&studio_ir::VerifyConfig::default());
    assert_eq!(rep_fast.overlaps, rep_full.overlaps);
    assert_eq!(rep_fast.floating, rep_full.floating);
    assert_eq!(rep_fast.overlaps, 0);
    assert_eq!(rep_fast.floating, 0);
}

#[test]
fn test_v2_pr6_material_extends_param_hoisting_and_shader_hash_invariance() {
    let src_v1 = r#"
mat brass_base {
  base metal
  color = #c89d42
  rough = 0.25
  coat = 0.60
  emit = 0.40
}

mat aged_brass extends brass_base {
  grime 0.45 color=#241e18 rough=0.92
  wear 0.35 rough=0.22
  layer patina {
    mask cavity * 0.5
    color = #3e6b58
    rough = 0.78
    metal = 0.0
  }
}

scene main {
  let b = box aged_brass 0.3 0.3 0.3 bevel=0.02
  place b 0 0.15 0
}
"#;
    let src_v2 = r#"
mat brass_base {
  base metal
  color = #e0b85c
  rough = 0.48
  coat = 0.60
  emit = 0.40
}

mat aged_brass extends brass_base {
  grime 0.80 color=#1a1510 rough=0.96
  wear 0.65 rough=0.18
  layer patina {
    mask cavity * 0.85
    color = #2a5948
    rough = 0.84
    metal = 0.0
  }
}

scene main {
  let b = box aged_brass 0.3 0.3 0.3 bevel=0.02
  place b 0 0.15 0
}
"#;

    let p1 = Project::from_source(src_v1).expect("parse v1");
    let p2 = Project::from_source(src_v2).expect("parse v2");
    let mut comp = SceneCompiler::new();
    let w1 = comp
        .compile_with_options(&p1, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile v1");
    let w2 = comp
        .compile_with_options(&p2, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile v2");

    assert_eq!(
        w1.shader_hash(),
        w2.shader_hash(),
        "editing rough/color/grime/wear literals must keep shader_hash identical (0 GPU shader rebuilds)"
    );
    assert_ne!(
        w1.mat_params, w2.mat_params,
        "editing literals must update GpuMatParams buffer contents"
    );
    let aged = w1
        .materials
        .iter()
        .find(|m| m.name == "aged_brass")
        .expect("aged_brass");
    assert!(
        aged.wgsl_body.contains("mat_params[p_base +"),
        "expected hoisted mat_params references in wgsl_body:\n{}",
        aged.wgsl_body
    );
    assert!(
        aged.wgsl_body.contains("in_cavity") && aged.wgsl_body.contains("in_edge"),
        "expected grime/wear to reference normalized in_cavity and in_edge"
    );

    // Cycle check in `mat extends`
    let cyclic = r#"
mat a extends b { rough = 0.3 }
mat b extends a { rough = 0.4 }
scene main { box a 0 0 0 0.2 0.2 0.2 }
"#;
    let pc = Project::from_source(cyclic).expect("parse cyclic");
    let err = comp
        .compile_with_options(&pc, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect_err("expected cycle error");
    let emsg = err.to_string().to_lowercase();
    assert!(
        emsg.contains("cyclic") || emsg.contains("cycle"),
        "expected cycle diagnostic, got: {err}"
    );
}

#[test]
fn test_v2_pr6_grime_coupled_attenuation_of_coat_and_emit() {
    let src = r#"
mat coated_emitter {
  base ceramic
  color = #d8a040
  metal = 0.90
  coat = 0.85
  emit = 1.50
  trans = 0.40
  grime 1.0
}

scene main {
  let b = box coated_emitter 0.3 0.3 0.3
  place b 0 0.15 0
}
"#;
    let p = Project::from_source(src).expect("parse grime test");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile grime test");
    let m = w
        .materials
        .iter()
        .find(|m| m.name == "coated_emitter")
        .expect("coated_emitter");

    // WGSL must couple-attenuate coat, emit, emit_color, trans, metal
    assert!(m.wgsl_body.contains("out.coat = mix(out.coat, 0.0, lm)"));
    assert!(m.wgsl_body.contains("out.emit = mix(out.emit, 0.0, lm)"));
    assert!(m.wgsl_body.contains("out.trans = mix(out.trans, 0.0, lm)"));
    assert!(m.wgsl_body.contains("out.metal = mix(out.metal, 0.0, lm)"));

    // CPU exact layer evaluator at full cavity & fbm=1.0 -> mask == 1.0 -> coat=0, emit=0, metal=0, trans=0
    let prog = studio_lang::parse_program(src).expect("parse program");
    let mat_defs: std::collections::BTreeMap<String, studio_lang::Statement> = prog
        .into_iter()
        .filter(|t| t.kind == "mat")
        .map(|t| (t.name, t.stmt))
        .collect();
    let env = studio_lang::EvalContext::default();
    let evaluated = studio_ir::material::eval_weather_layers_cpu(
        &mat_defs,
        "coated_emitter",
        &env,
        m,
        0.0,
        1.0,
        0.0,
        1.0,
    )
    .expect("eval weather cpu");
    assert!(evaluated.coat.abs() < 1e-5, "grime 1.0 must zero coat, got {}", evaluated.coat);
    assert!(evaluated.emit.abs() < 1e-5, "grime 1.0 must zero emit, got {}", evaluated.emit);
    assert!(evaluated.metal.abs() < 1e-5, "grime 1.0 must zero metal, got {}", evaluated.metal);
    assert!(evaluated.trans.abs() < 1e-5, "grime 1.0 must zero trans, got {}", evaluated.trans);
    assert!(evaluated.rough > 0.90, "grime 1.0 must raise roughness, got {}", evaluated.rough);
}

#[test]
fn test_v2_pr6_rig_wall_clearance_and_post_pullin_irradiance() {
    let src = r#"
mat wall_mat { base matte; color = #666a70 }
mat hero_mat { base metal; color = #cfa048; rough = 0.25 }

rig studio_3pt {
  subject hero
  frame world
  auto_clear 1 margin=0.15
  key  az=35  elev=25 dist=8.0 ev=0.5 color=#fff4e4 shadow=1
  fill az=-55 elev=20 dist=8.0 ratio=0.25 color=#c8dcff shadow=0
  rim  az=165 elev=35 dist=8.0 ratio=0.45 color=#ffe8c8 shadow=0
  ambient 0.22
}

response toon {
  bands 4
  softness 0.05
  shadow_tint #1a2238
  spec_band 0.60
  ink_width 1.5
  ink_color #141210
  gi_weight 0.75
}

scene main {
  // Enclosing room box: inner clearance roughly [-0.95, 0.95] in X/Z, [0.05, 1.95] in Y
  group room {
    box wall_mat 0 0 0 2.0 0.1 2.0 bounds=0
    box wall_mat 0 2.0 0 2.0 0.1 2.0 bounds=0
    box wall_mat -1.0 1.0 0 0.1 2.0 2.0 bounds=0
    box wall_mat  1.0 1.0 0 0.1 2.0 2.0 bounds=0
    box wall_mat  0 1.0 -1.0 2.0 2.0 0.1 bounds=0
    box wall_mat  0 1.0  1.0 2.0 2.0 0.1 bounds=0
  }

  group hero {
    box hero_mat 0 0.5 0 0.30 0.30 0.30
  }

  rig studio_3pt
}
"#;
    let p = Project::from_source(src).expect("parse rig scene");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile rig scene");

    assert_eq!(w.lights.len(), 3, "expected key, fill, rim point lights");
    assert_eq!(w.response.mode, studio_ir::ResponseMode::Toon);
    assert!((w.response.bands - 4.0).abs() < 1e-5);
    assert!((w.response.ink_width - 1.5).abs() < 1e-5);
    assert!((w.response.gi_weight - 0.75).abs() < 1e-5);

    let center = glam::Vec3::new(0.0, 0.5, 0.0);
    // Cube 0.3x0.3x0.3 -> bounding sphere radius R_s = 0.5 * sqrt(3 * 0.3^2) ~ 0.2598
    let r_s = 0.5 * (0.3f32 * 0.3 * 3.0).sqrt();
    let e_key_expected = 2.0f32.powf(0.5) * studio_ir::rig::RIG_E_REF;
    let expected_irrad = [e_key_expected, 0.25 * e_key_expected, 0.45 * e_key_expected];

    for (idx, (l, e_exp)) in w.lights.iter().zip(expected_irrad.iter()).enumerate() {
        let lp = glam::Vec3::from(l.position);
        // Must be pulled strictly inside the enclosing walls (inner wall face at +/- 0.95)
        assert!(
            lp.x.abs() < 0.90 && lp.z.abs() < 0.90 && lp.y > 0.10 && lp.y < 1.90,
            "light {idx} was not pulled clear of enclosing room walls: pos={lp:?}"
        );
        // Must stay outside subject sphere (>= 1.15 * R_s)
        let d_eff = (lp - center).length();
        assert!(
            d_eff >= 1.14 * r_s,
            "light {idx} pulled inside subject clearance: d_eff={d_eff:.4}, 1.15*R_s={:.4}",
            1.15 * r_s
        );
        // Post-pull-in irradiance at subject surface must match E_target
        let d_surf = (d_eff - 0.65 * r_s).max(0.10 * r_s);
        let actual_e = studio_ir::eval_light_atten(d_surf, l.radius) * l.power;
        assert!(
            (actual_e - e_exp).abs() / e_exp < 0.02,
            "light {idx} post-pull-in irradiance mismatch: actual={actual_e:.4}, expected={e_exp:.4}"
        );
    }
}

fn r3a_q_bounds(w: &studio_ir::CompiledWorld, path: &str) -> studio_geom::Aabb {
    let idx = studio_ir::SpaceIndex::build(w);
    let (_, ids) = idx.locate(path).unwrap_or_else(|e| panic!("locate '{path}': {e}"));
    idx.group_bounds(&ids)
}

#[test]
fn test_r3a_b1_unary_minus_pow_in_scene() {
    let src = r#"
mat a #888888 rough=0.5
scene main {
  group hh { box a 9 0 0 1 (10+-2**2) 1 }
  group gg { box a 5 0 0 1 (10-2**2) 1 }
  group pp { box a 1 0 0 1 (2**-2) 1 }
  group gs { box a -3 0 0 1 (exp(-((1.5 - 0.5) / 0.5) ** 2)) 1 }
}
"#;
    let p = Project::from_source(src).expect("parse B1 scene");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, &p.screen, 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile B1 scene");

    let q_hh = r3a_q_bounds(&w, "hh");
    let q_gg = r3a_q_bounds(&w, "gg");
    let q_pp = r3a_q_bounds(&w, "pp");
    let q_gs = r3a_q_bounds(&w, "gs");

    assert!((q_hh.extent().y - 6.0).abs() < 1e-4, "hh height must be 6.0, got {}", q_hh.extent().y);
    assert!((q_gg.extent().y - 6.0).abs() < 1e-4, "gg height must be 6.0, got {}", q_gg.extent().y);
    assert!((q_pp.extent().y - 0.25).abs() < 1e-4, "pp height must be 0.25, got {}", q_pp.extent().y);
    let exp_g = (-4.0f32).exp();
    assert!(
        (q_gs.extent().y - exp_g).abs() < 1e-4,
        "gs height must be {exp_g}, got {}",
        q_gs.extent().y
    );
}

#[test]
fn test_r3a_b3_v2_joint_under_enclosing_translation_and_local_mode() {
    // Exact Claude B3 repro
    let src = r#"
mat a #888888 rough=0.5
mat b #c04020 rough=0.5
def an {
  box a 0 0.50 0 1.30 1.00 0.80
  joint lid at (0, 1.0, -0.40) axis=(1, 0, 0) angle=(-14) {
    box b 0 1.03 0.01 1.32 0.06 0.82
  }
}
scene main {
  box a 0 -0.05 0 8 0.1 8 bounds=0
  group g 0.75 0 -1.78 { an }
}
"#;
    let p = Project::from_source(src).expect("parse B3 repro");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, &p.screen, 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile B3 repro");
    let rep = studio_ir::verify_world(&w, &studio_ir::VerifyConfig::default());
    assert_eq!(
        rep.overlaps, 0,
        "B3 repro must have 0 overlaps, got findings: {:?}",
        rep.findings
    );
    assert_eq!(
        rep.floating, 0,
        "B3 repro must have 0 floating, got findings: {:?}",
        rep.findings
    );

    // local=1 under enclosing translation: box placed at pivot-local (0, 0.03, 0.41)
    let src_local = r#"
mat a #888888 rough=0.5
mat b #c04020 rough=0.5
def an_local {
  box a 0 0.50 0 1.30 1.00 0.80
  joint lid at (0, 1.0, -0.40) axis=(1, 0, 0) angle=(-14) local=1 {
    box b 0 0.03 0.41 1.32 0.06 0.82
  }
}
scene main {
  box a 0 -0.05 0 8 0.1 8 bounds=0
  group g 0.75 0 -1.78 { an_local }
}
"#;
    let p_loc = Project::from_source(src_local).expect("parse B3 local=1");
    let w_loc = comp
        .compile_with_options(&p_loc, &p_loc.screen, 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile B3 local=1");
    let rep_loc = studio_ir::verify_world(&w_loc, &studio_ir::VerifyConfig::default());
    assert_eq!(
        rep_loc.overlaps, 0,
        "B3 local=1 must have 0 overlaps, got findings: {:?}",
        rep_loc.findings
    );
    assert_eq!(
        rep_loc.floating, 0,
        "B3 local=1 must have 0 floating, got findings: {:?}",
        rep_loc.findings
    );

    // Compare world bounds of the lid in both forms — they must match!
    let q_world = r3a_q_bounds(&w, "g:1/an:1/lid:1/box:1");
    let q_local = r3a_q_bounds(&w_loc, "g:1/an_local:1/lid:1/box:1");
    let cw = q_world.center();
    let cl = q_local.center();
    assert!(
        (cw - cl).length() < 1e-4,
        "lid center mismatch: {cw:?} vs {cl:?}"
    );
}

#[test]
fn test_r3a_b6_seat_on_ordinary_targets() {
    // Exact Claude B6 repro + negative-Y slab + explicit at=(x, z)
    for gy in [1.0f32, -1.0f32] {
        let src = format!(
            r#"
mat a #888888 rough=0.8
mat b #c04020 rough=0.6
scene main {{
  let g_p = box a 10 0.2 10
  let ground = place g_p 0 {gy} 0
  let crate_p = box b 0.6 0.4 0.6
  at 2.5 3 1.5 {{ let c1 = seat crate_p on ground }}
  let c2 = seat crate_p on ground at=(-2.0, -1.5)
}}
"#
        );
        let p = Project::from_source(&src).expect("parse B6 repro");
        let mut comp = SceneCompiler::new();
        let w = comp
            .compile_with_options(&p, &p.screen, 0.0, studio_ir::CompileOptions::geometry_only())
            .expect("compile B6 repro");
        let rep = studio_ir::verify_world(&w, &studio_ir::VerifyConfig::default());
        assert_eq!(rep.overlaps, 0, "gy={gy}: expected 0 overlaps, got {:?}", rep.findings);
        assert_eq!(rep.floating, 0, "gy={gy}: expected 0 floating, got {:?}", rep.findings);

        let q1 = r3a_q_bounds(&w, "c1").center();
        let q2 = r3a_q_bounds(&w, "c2").center();
        let expected_y = gy + 0.1 + 0.2;
        assert!((q1.x - 2.5).abs() < 1e-3, "c1.x={}", q1.x);
        assert!((q1.y - expected_y).abs() < 2e-3, "c1.y={} exp={expected_y}", q1.y);
        assert!((q1.z - 1.5).abs() < 1e-3, "c1.z={}", q1.z);

        assert!((q2.x + 2.0).abs() < 1e-3, "c2.x={}", q2.x);
        assert!((q2.y - expected_y).abs() < 2e-3, "c2.y={} exp={expected_y}", q2.y);
        assert!((q2.z + 1.5).abs() < 1e-3, "c2.z={}", q2.z);
    }
}

#[test]
fn test_r3a_literal_ports_bounds_ports_and_3d_point_span() {
    let src = r#"
mat a #888888 rough=0.5
mat b #c04020 rough=0.5
mat c #4080c0 rough=0.5

def pedestal {
  box a 0 0.50 0 0.60 1.00 0.60
  port tip = (0, 1.00, 0) n=(0, 1, 0) t=(1, 0, 0)
  port top_b = bounds.top
}

scene main {
  box a 0 -0.05 0 8 0.1 8 bounds=0
  group g 1.5 0 -0.5 {
    let ped = place pedestal 0 0 0
    let cap_p = box b 0.30 0.20 0.30
    let cap = attach cap_p.bottom to ped.tip
    let finial_p = cyl c 0.05 0.30
    let fin = attach finial_p.bottom to cap.top
  }
  let ped2 = place pedestal -1.5 0 0
  let knob_p = box b 0.20 0.20 0.20
  let knob = attach knob_p.bottom to ped2.top_b

  // 3D-point span endpoints (literal tuple + vec3 let binding)
  let p0 = vec3(-1.5, 1.2, 0.0)
  let p1 = vec3(1.5, 1.2, -0.5)
  span rod c from (0, 0.0, 0) to (0, 0.8, 0) r=0.04
  span catenary b from p0 to p1 r=0.015 sag=0.15 segs=16
}
"#;
    let p = Project::from_source(src).expect("parse literal port & span scene");
    let mut comp = SceneCompiler::new();
    let w = comp
        .compile_with_options(&p, &p.screen, 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile literal port & span scene");

    let q_cap = r3a_q_bounds(&w, "g:1/cap:1").center();
    assert!((q_cap.x - 1.5).abs() < 1e-3, "cap.x={}", q_cap.x);
    assert!((q_cap.y - 1.1).abs() < 1e-3, "cap.y={}", q_cap.y);
    assert!((q_cap.z + 0.5).abs() < 1e-3, "cap.z={}", q_cap.z);

    let q_knob = r3a_q_bounds(&w, "knob").center();
    assert!((q_knob.x + 1.5).abs() < 1e-3, "knob.x={}", q_knob.x);
    assert!((q_knob.y - 1.1).abs() < 1e-3, "knob.y={}", q_knob.y);

    // Check span rod bounds span [0, 0.8] in Y
    let q_rod = r3a_q_bounds(&w, "rod");
    assert!((q_rod.min.y - 0.0).abs() < 0.02);
    assert!((q_rod.max.y - 0.8).abs() < 0.02);
}

#[test]
fn test_r3a_diagnostics_and_b14_fixes() {
    let mut comp = SceneCompiler::new();

    // 1. File-relative line numbers (line 8 in file inside def starting at line 4)
    let src_lines = "\
mat a #888888
// line 2
// line 3
def broken {
  box a 0 0 0 1 1 1
  // line 6
  // line 7
  box a 0 0 0 1 1
}
scene main { broken }
";
    let p_lines = Project::from_source(src_lines).expect("parse broken");
    let err = comp
        .compile_with_options(&p_lines, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect_err("expected arity error");
    let emsg = err.to_string();
    assert!(
        emsg.contains("line 8"),
        "expected file-relative line 8 in error, got: {emsg}"
    );

    // 2. Positional-argument whitespace-split hint
    let src_split = "\
mat a #888888
scene main {
  let q = 0.5
  box a q - 0.1 0.5 0 0.2 0.2 0.2
}
";
    let p_split = Project::from_source(src_split).expect("parse split");
    let err_split = comp
        .compile_with_options(&p_split, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect_err("expected split error");
    let split_msg = err_split.to_string();
    assert!(
        split_msg.contains("hint:") && split_msg.contains("(q - 0.1)"),
        "expected positional-split hint naming (q - 0.1), got: {split_msg}"
    );

    // 3. Chained field access f.p.x, reversed smooth on CPU, camera with scene let,
    //    lights-only def, 7-arg sdf box, single-line mat, light range= + small-radius warning, pi & %
    let src_b14 = r#"
mat single_line_m { color = #ff3020; emit = 4.0; rough = 0.2 }
mat base_m #888888 rough=0.5

def lamp_rig {
  light #ffe0b0 0 2.0 0 range=6.0 power=2.5
  light #ffaa55 0 1.0 0 range=0.03 power=1.0
}

scene main {
  let bx = 2.5
  let r_mod = 7 % 3
  let sm_rev = smooth(10, 2, 6)
  camera bx (1.0 + sm_rev) (4.0 + r_mod) 0 0.5 0 45

  let base_p = box base_m 1.0 0.4 1.0
  let base = place base_p 0 0.2 0
  let f = base.top

  // Chained f.p.x in primitive coordinates + pi constant
  box single_line_m (f.p.x + 0.0 * pi) (f.p.y + 0.15) f.p.z 0.3 0.3 0.3

  // 7-arg rounded sdf box
  sdf base_m res=24 {
    box 1.5 0.3 0 0.4 0.4 0.4 0.06
  }

  // Lights-only def placed inside transformed group
  group lamps 3.0 0 0 { lamp_rig }
}
"#;
    let p_b14 = Project::from_source(src_b14).expect("parse b14 scene");
    let w_b14 = comp
        .compile_with_options(&p_b14, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect("compile b14 scene");

    // Verify camera evaluated scene lets (bx=2.5, 1+0.5=1.5, 4+1=5.0)
    let cam = w_b14.camera.as_ref().expect("scene camera");
    assert!((cam.eye[0] - 2.5).abs() < 1e-4, "eye.x={}", cam.eye[0]);
    assert!((cam.eye[1] - 1.5).abs() < 1e-4, "eye.y={}", cam.eye[1]);
    assert!((cam.eye[2] - 5.0).abs() < 1e-4, "eye.z={}", cam.eye[2]);

    // Verify lights-only def placed and transformed to x=3.0
    assert_eq!(w_b14.lights.len(), 2, "expected 2 lights from lamp_rig");
    assert!((w_b14.lights[0].position[0] - 3.0).abs() < 1e-4);
    assert!((w_b14.lights[0].radius - 6.0).abs() < 1e-4);
    assert!((w_b14.lights[0].power - 2.5).abs() < 1e-4);
    assert!(
        w_b14.rig_warnings.iter().any(|w| w.contains("range") && w.contains("0.03")),
        "expected small-radius warning in rig_warnings, got {:?}",
        w_b14.rig_warnings
    );

    // Single-line mat without `;` should emit helpful semicolon hint
    let src_bad_mat = "mat m { color = #ff3020 emit = 4.0 }\nscene main { box m 0 0 0 1 1 1 }\n";
    let p_bad_mat = Project::from_source(src_bad_mat).expect("parse bad mat");
    let err_mat = comp
        .compile_with_options(&p_bad_mat, "main", 0.0, studio_ir::CompileOptions::geometry_only())
        .expect_err("expected missing semicolon error");
    assert!(
        err_mat.to_string().contains("';'"),
        "expected ';' hint in single-line mat error, got: {err_mat}"
    );
}


