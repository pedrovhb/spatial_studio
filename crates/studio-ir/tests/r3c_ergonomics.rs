use studio_ir::SceneCompiler;
use studio_lang::Project;

#[test]
fn test_r3c_for_loop_handles_indexed_ports_and_path_lookup() {
    let src = r#"
mat metal { color = #889098; metal = 0.8; rough = 0.3 }
mat cable { color = #c83020; rough = 0.5 }
mat pin_m { color = #e0b030; metal = 0.9; rough = 0.2 }

def Jack {
  box metal 0 0 0 0.04 0.04 0.04
}

def Module {
  box metal 0 0 0 0.24 0.40 0.16
  for k 0..2 {
    let j = place Jack (-0.06 + k * 0.06) 0.0 0.10
    port jack[k] = j.front
  }
}

def Cap {
  box pin_m 0 0 0 0.06 0.04 0.06
}

scene main {
  let mods = for i 0..3 {
    place Module (i * 0.35) 0.20 0
  }
  // Verify len(mods) and indexing in attach and span
  for i 0..(len(mods) - 1) {
    attach Cap.bottom to mods[i].top
  }
  span catenary cable from mods[0].jack[0] to mods[2].jack[2] r=0.008 sag=0.12
  // Verify path-based port lookup (1-based scene paths: Module:2 is i=1 at x=0.35)
  let p = port("Module:2").front
  box pin_m p.p.x p.p.y (p.p.z + 0.02) 0.02 0.02 0.02
}
"#;
    let proj = Project::from_source(src).expect("parse");
    let mut compiler = SceneCompiler::new();
    let world = compiler.compile(&proj, "main", 0.0).expect("compile");
    // 4 modules (each 1 body + 3 jacks = 4 insts -> 16) + 4 caps + 1 span + 1 path-lookup pin = 22
    assert_eq!(world.instances.len(), 22, "expected 22 instances, got {}", world.instances.len());

    // Check Cap positions match mods[i].top (y = 0.40 + half_cap 0.02 = 0.42)
    let caps: Vec<_> = world
        .instances
        .iter()
        .filter(|inst| inst.path.contains("Cap"))
        .collect();
    assert_eq!(caps.len(), 4);
    for (i, cap) in caps.iter().enumerate() {
        let cx = cap.world_bounds.center().x;
        let expected_x = i as f32 * 0.35;
        assert!(
            (cx - expected_x).abs() < 1e-3,
            "cap {i} x={cx} expected {expected_x}"
        );
        assert!(
            (cap.world_bounds.min.y - 0.40).abs() < 1e-3,
            "cap {i} bottom={} expected 0.40",
            cap.world_bounds.min.y
        );
    }

    // Check span endpoints lie near mods[0].jack[0].front (x=-0.06, z=0.12) and mods[2].jack[2].front (x=0.70+0.06=0.76, z=0.12)
    let span = world
        .instances
        .iter()
        .find(|inst| inst.path.contains("catenary") || inst.path.contains("span"))
        .expect("span instance");
    assert!(span.world_bounds.min.x < -0.04 && span.world_bounds.max.x > 0.74);

    // Check path lookup pin placed in front of Module:1 (x = 0.35)
    let pin = world.instances.last().expect("pin");
    assert!(
        (pin.world_bounds.center().x - 0.35).abs() < 1e-3,
        "path-lookup pin x={} expected 0.35",
        pin.world_bounds.center().x
    );
}

#[test]
fn test_r3c_scene_extends_and_named_cameras() {
    let src = r#"
mat stone { color = #888078; rough = 0.8 }
mat brass { color = #c8a048; metal = 0.9; rough = 0.25 }

scene base {
  camera 2.0 1.5 3.0 0 0.5 0 40
  camera hero 3.0 2.0 4.0 0 0.5 0 35 near=0.05 far=120
  camera detail 0.6 0.8 0.8 0 0.5 0 28
  box stone 0 0.5 0 1 1 1
}

scene mid extends base {
  camera detail 0.4 0.9 0.5 0 0.6 0 24
  box brass 0 1.1 0 0.2 0.2 0.2
}

scene close extends mid {
  camera 0.8 1.2 1.2 0 1.0 0 30
  camera macro 0.3 1.15 0.3 0 1.1 0 22
}
"#;
    let proj = Project::from_source(src).expect("parse");
    let mut compiler = SceneCompiler::new();
    let world = compiler.compile(&proj, "close", 0.0).expect("compile");

    // Inherited base + mid geometry
    assert_eq!(world.instances.len(), 2);
    // Default camera overridden by `close`
    let cam = world.camera.expect("default camera");
    assert!((cam.eye[0] - 0.8).abs() < 1e-4 && (cam.fov - 30.0).abs() < 1e-4);
    // Named cameras: hero from base, detail overridden in mid, macro added in close
    assert_eq!(world.cameras.len(), 3);
    let hero = world.cameras.get("hero").expect("hero");
    assert!((hero.fov - 35.0).abs() < 1e-4);
    assert_eq!(hero.near, Some(0.05));
    assert_eq!(hero.far, Some(120.0));
    let detail = world.cameras.get("detail").expect("detail");
    assert!((detail.fov - 24.0).abs() < 1e-4);
    let macro_cam = world.cameras.get("macro").expect("macro");
    assert!((macro_cam.fov - 22.0).abs() < 1e-4);

    // Cycle detection
    let cyc = r#"
mat m { color = #888888 }
scene a extends b { box m 0 0 0 1 1 1 }
scene b extends a { box m 1 0 0 1 1 1 }
"#;
    let p_cyc = Project::from_source(cyc).expect("parse");
    let err = compiler.compile(&p_cyc, "a", 0.0).unwrap_err();
    assert!(err.to_string().contains("cyclic"), "unexpected error: {err}");
}

#[test]
fn test_r3c_parameterized_materials_memoization_and_pick() {
    let src = r#"
mat glass_clear {
  color = #ffffff
  rough = 0.05
  trans = 0.9
  ior = 1.5
}

mat glass_tint(c, r=0.05) extends glass_clear {
  color = c
  rough = r
}

mat cab_red { color = #b83028; rough = 0.4 }
mat cab_yel { color = #d8a828; rough = 0.4 }
mat cab_blu { color = #2858a8; rough = 0.4 }

scene main {
  let g1 = glass_tint(#2060c0)
  let g2 = glass_tint(#2060c0, 0.05)
  box g1 0 0.5 0 0.4 0.4 0.4
  box g2 0.6 0.5 0 0.4 0.4 0.4
  box glass_tint(#2060c0) 1.2 0.5 0 0.4 0.4 0.4
  box glass_tint(#c02040, r=0.12) 1.8 0.5 0 0.4 0.4 0.4

  for i 0..2 {
    let m = pick(i, cab_red, cab_yel, cab_blu)
    box m (i * 0.5) 1.2 0 0.3 0.3 0.3
  }
  box pick(1, cab_red, cab_yel, cab_blu) 0 1.8 0 0.3 0.3 0.3

  paint cab_red -> glass_tint(#2060c0) {
    box cab_red 0.6 1.8 0 0.3 0.3 0.3
  }
}
"#;
    let proj = Project::from_source(src).expect("parse");
    let mut compiler = SceneCompiler::new();
    let world = compiler.compile(&proj, "main", 0.0).expect("compile");
    assert_eq!(world.instances.len(), 9);

    // First 3 boxes and the painted box must share the EXACT SAME memoized material_id!
    let m0 = world.instances[0].material_id;
    assert_eq!(world.instances[1].material_id, m0, "default arg should match explicit arg");
    assert_eq!(world.instances[2].material_id, m0, "direct call should hit memoization cache");
    assert_eq!(world.instances[8].material_id, m0, "paint remap should hit memoization cache");
    // 4th box has different color/rough -> distinct material_id
    assert_ne!(world.instances[3].material_id, m0);
    // pick(i, ...) produces 3 distinct materials and pick(1, ...) matches index 1
    assert_ne!(world.instances[4].material_id, world.instances[5].material_id);
    assert_ne!(world.instances[5].material_id, world.instances[6].material_id);
    assert_eq!(world.instances[7].material_id, world.instances[5].material_id);
}

#[test]
fn test_r3c_multistmt_fn_tuple_destructuring_and_surface_block() {
    let src = r#"
mat clay { color = #a89078; rough = 0.7 }

fn foot(th) = {
  let c = vec2(cos(th), sin(th))
  let r = 0.5 + 0.1 * c.x
  vec2(r * c.x, r * c.y)
}

fn helix(u, v) = {
  let a = u * 360.0
  let r = 0.3 + 0.1 * v
  vec3(r * cos(a), v * 0.8, r * sin(a))
}

scene main {
  let (fx, fy) = foot(0.0)
  box clay fx fy 0 0.1 0.1 0.1

  let (hx, hy, hz) = helix(0.25, 0.5)
  box clay hx hy hz 0.08 0.08 0.08

  surface clay 8 4 {
    let (x, y, z) = helix(u, v)
  }
}
"#;
    let proj = Project::from_source(src).expect("parse");
    let mut compiler = SceneCompiler::new();
    let world = compiler.compile(&proj, "main", 0.0).expect("compile");
    assert_eq!(world.instances.len(), 3);

    // foot(0) -> c=(1,0), r=0.6 -> (0.6, 0.0)
    let b0 = world.instances[0].world_bounds.center();
    assert!((b0.x - 0.6).abs() < 1e-4 && b0.y.abs() < 1e-4);

    // helix(0.25, 0.5) -> a=90 deg, r=0.35 -> (0, 0.4, 0.35)
    let b1 = world.instances[1].world_bounds.center();
    assert!(b1.x.abs() < 1e-4 && (b1.y - 0.4).abs() < 1e-4 && (b1.z - 0.35).abs() < 1e-4);

    // surface mesh should span y in [0, 0.8]
    let sb = world.instances[2].world_bounds;
    assert!(sb.min.y.abs() < 1e-3 && (sb.max.y - 0.8).abs() < 1e-3);
}

#[test]
fn test_r3c_span_curve_frame_and_along_placement() {
    let src = r#"
mat wood { color = #7a5230; rough = 0.7 }
mat rope_m { color = #c8b088; rough = 0.8 }
mat tag_m { color = #d04030; rough = 0.4 }

def Post {
  box wood 0 0.5 0 0.1 1.0 0.1
}

def Pennant {
  box tag_m 0 0.04 0 0.04 0.08 0.01
}

scene main {
  let p0 = place Post -1.0 0 0
  let p1 = place Post 1.0 0 0
  let rope = span catenary rope_m from p0.top to p1.top r=0.012 sag=0.30

  // Sample curve point and 6-DOF frame directly
  let mid_p = rope.at(0.5)
  box tag_m mid_p.x mid_p.y mid_p.z 0.03 0.03 0.03

  attach Pennant.bottom to rope.frame(0.25)
  at rope.frame(0.75) {
    box tag_m 0 0 0 0.03 0.03 0.03
  }

  // Parametric `along` with tangent alignment and handle collection
  let beads = along 5 x=(u * 2.0 - 1.0) y=(0.2 + 0.3 * sin(u * 180.0)) z=0.5 align=tangent {
    box tag_m 0 0 0 0.06 0.02 0.02
  }
  // Use collected handle from `along`
  let b2 = beads[2].top
  box wood b2.p.x (b2.p.y + 0.02) b2.p.z 0.02 0.02 0.02
}
"#;
    let proj = Project::from_source(src).expect("parse");
    let mut compiler = SceneCompiler::new();
    let world = compiler.compile(&proj, "main", 0.0).expect("compile");
    // 2 posts + 1 rope + 1 mid_p box + 1 attached pennant + 1 at-frame box + 5 along beads + 1 bead cap = 12
    assert_eq!(world.instances.len(), 12);

    // Midpoint of catenary from (-1, 1, 0) to (1, 1, 0) with sag 0.30 should be at (0, 0.70, 0)
    let mid_box = world.instances[3].world_bounds.center();
    assert!(mid_box.x.abs() < 1e-3, "mid_x={}", mid_box.x);
    assert!((mid_box.y - 0.70).abs() < 1e-2, "mid_y={} expected ~0.70", mid_box.y);

    // beads[2] is at u=0.5 -> x=0, y=0.5, z=0.5; bead cap sits right above it
    let cap = world.instances.last().expect("bead cap").world_bounds.center();
    assert!(cap.x.abs() < 1e-3 && (cap.y - 0.53).abs() < 2e-2 && (cap.z - 0.5).abs() < 1e-3);
}
