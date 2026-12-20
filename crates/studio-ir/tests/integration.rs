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
    assert!(crystal.wgsl_body.contains("normalize("));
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




