use studio_ir::{
    verify_world, FindingKind, SceneCompiler, VerifyConfig, View,
};
use studio_lang::Project;

fn compile_src(src: &str) -> studio_ir::CompiledWorld {
    let project = Project::from_source(src).expect("parse project");
    let mut compiler = SceneCompiler::new();
    compiler
        .compile(&project, &project.screen, 0.0)
        .expect("compile world")
}

/// B2: Orthogonal `frame=0`, `verify=0`, `bounds=0`, `all_bounds` vs `bounds`,
/// camera `far` derived from `all_bounds`, explicit `near=`/`far=`, `bounds_for_prefix`,
/// sun `shadow_extent`/`shadow_focus`, `ink=0`, `bloom=0`.
#[test]
fn test_r3b_b2_orthogonal_flags_bounds_camera_far_and_sun_shadow_options() {
    let src = r#"
mat m_stone {
  base matte
  color = #888888
  rough = 0.8
}
mat m_sky {
  base matte
  color = #6688cc
  rough = 1.0
  ink = 0
}

response pbr {
  bloom 0.0
}

scene main {
  sky #9ab0cc 0.5
  sun #fff5e0 2.0 0.5 0.9 0.4 shadow_extent=6.0 shadow_focus=hero
  camera 0.0 1.2 4.0 0.0 0.5 0.0 42 near=0.05 far=320.0

  let hero_box = box m_stone 1.0 1.0 1.0
  let floor_box = box m_stone 4.0 0.1 4.0
  let wall_far = box m_sky 40.0 20.0 1.0
  let roof_slab = box m_stone 6.0 0.1 6.0
  let ghost_box = box m_stone 0.5 0.5 0.5

  group hero {
    place hero_box 0.0 0.5 0.0
  }
  // frame=0 keeps verify=1 (participates in verification) while excluding from framing bounds
  place floor_box 0.0 -0.05 0.0 frame=0
  // bounds=0 is shorthand for frame=0 verify=0, still included in all_bounds!
  place wall_far 0.0 10.0 -140.0 bounds=0
  // roof with frame=0 ink=0
  place roof_slab 0.0 3.5 0.0 frame=0 verify=0 ink=0
  // verify=0 keeps frame=1 while excluding from verifier (even though overlapping hero_box)
  place ghost_box 0.0 0.5 0.0 verify=0
}
"#;
    let world = compile_src(src);

    // 1. Check world.bounds vs world.all_bounds
    assert!(
        world.bounds.min.z > -2.0 && world.bounds.max.z < 2.0,
        "framing bounds should exclude wall_far and floor_box: {:?}",
        world.bounds
    );
    assert!(
        world.all_bounds.min.z < -130.0,
        "all_bounds must enclose bounds=0 backdrop at z=-140: {:?}",
        world.all_bounds
    );
    assert!(
        world.all_bounds.max.y >= 3.5,
        "all_bounds must enclose frame=0 roof at y=3.5: {:?}",
        world.all_bounds
    );

    // 2. Check bounds_for_prefix
    let hb = world.bounds_for_prefix("hero").expect("hero bounds");
    assert!((hb.extent().x - 1.0).abs() < 1e-3);

    // 3. Check per-instance orthogonal flags & ink_enabled
    let floor = world
        .instances
        .iter()
        .find(|i| i.world_bounds.max.x > 1.8 && i.world_bounds.min.y < 0.0)
        .expect("floor");
    assert!(!floor.include_in_bounds, "frame=0 must set include_in_bounds=false");
    assert!(floor.include_in_verify, "frame=0 alone must keep include_in_verify=true");

    let ghost = world
        .instances
        .iter()
        .find(|i| !i.include_in_verify && i.include_in_bounds)
        .expect("verify=0 ghost");
    assert!(ghost.include_in_bounds);
    assert!(!ghost.include_in_verify);

    let no_ink_count = world.instances.iter().filter(|i| !i.ink_enabled).count();
    assert!(
        no_ink_count >= 2,
        "expected >=2 instances with ink_enabled=false (m_sky mat + roof ink=0), got {no_ink_count}"
    );

    // 4. Check explicit camera near/far and default auto far from all_bounds
    let cam = world.camera.expect("camera");
    assert_eq!(cam.near, Some(0.05));
    assert_eq!(cam.far, Some(320.0));
    let view_explicit = View::perspective_with_all(cam, world.bounds, world.all_bounds);
    assert!((view_explicit.near - 0.05).abs() < 1e-5);
    assert!((view_explicit.far - 320.0).abs() < 1e-3);

    let mut cam_auto = cam;
    cam_auto.near = None;
    cam_auto.far = None;
    let view_auto = View::perspective_with_all(cam_auto, world.bounds, world.all_bounds);
    assert!(
        view_auto.far > 160.0,
        "auto perspective far ({}) must cover 140m bounds=0 backdrop without clipping",
        view_auto.far
    );
    assert!(
        view_auto.near >= 0.005 && view_auto.near <= 0.2,
        "auto perspective near ({}) must stay well-conditioned for 1m foreground subject",
        view_auto.near
    );

    // 5. Sun shadow options & response bloom=0
    assert_eq!(world.sky.shadow_extent, Some(6.0));
    assert_eq!(world.sky.shadow_focus.as_deref(), Some("hero"));
    assert_eq!(world.response.bloom, 0.0);

    // 6. Verify that ghost (verify=0) causes zero overlaps with hero, and hero rests on floor (frame=0 verify=1) with zero floating!
    let cfg = world.verify_config.clone().unwrap_or_default();
    let rep = verify_world(&world, &cfg);
    assert_eq!(rep.overlaps, 0, "verify=0 ghost should not trigger overlaps: {:?}", rep.findings);
    assert_eq!(rep.floating, 0, "hero sitting on frame=0 floor should be grounded: {:?}", rep.findings);
}

/// Verifier 2.0: declarative `allow`, `ignore`, `ignore_within`, `overlap=ok`, `floating=ok`.
#[test]
fn test_r3b_verifier2_declarative_intent_and_flags() {
    let src = r#"
mat m { base matte  color = #888888  rough = 0.8 }

verify {
  allow "peg/*" <-> "socket/*" max_mm=25
  allow "pin/*" in "block/*"
  allow_overlap "clip/*" "rail/*"
  ignore "debris/*"
  ignore_within "pile/*"
}

scene main {
  let b = box m 0.4 0.4 0.4
  let floor = box m 8.0 0.1 8.0
  place floor 0.0 -0.05 0.0 bounds=0

  // 1. Allowed overlap (10 mm <= 25 mm)
  group peg    { place b 0.0 0.2 0.0 }
  group socket { place b 0.39 0.2 0.0 }

  // 2. Alias: allow "pin/*" in "block/*"
  group pin   { place b 1.5 0.2 0.0 }
  group block { place b 1.55 0.2 0.0 }

  // 3. Alias: allow_overlap "clip/*" "rail/*"
  group clip { place b 2.5 0.2 0.0 }
  group rail { place b 2.55 0.2 0.0 }

  // 4. Ignored debris (both overlapping across subgroups & floating!)
  group debris {
    group d1 { place b -2.0 1.5 0.0 }
    group d2 { place b -1.95 1.5 0.0 }
  }

  // 5. ignore_within "pile/*" across nested subgroups (not direct siblings!)
  group pile {
    group p1 { place b -1.0 0.2 0.0 }
    group p2 { place b -0.95 0.2 0.0 }
  }

  // 6. overlap=ok on group across nested subgroups
  group foliage overlap=ok {
    group f1 { place b -3.0 0.2 0.0 }
    group f2 { place b -2.95 0.2 0.0 }
  }

  // 7. floating=ok on hovering lantern
  group lantern floating=ok {
    place b 0.0 2.0 2.0
  }
}
"#;
    let world = compile_src(src);
    let cfg = world.verify_config.clone().expect("verify block compiled");
    let rep = verify_world(&world, &cfg);
    assert_eq!(rep.overlaps, 0, "expected 0 overlaps after declarative allow/ignore/overlap=ok: {:?}", rep.findings);
    assert_eq!(rep.floating, 0, "expected 0 floating after ignore + floating=ok: {:?}", rep.findings);

    // Exceeding `max_mm=25` on peg <-> socket MUST trigger an overlap!
    let src_exceed = src.replace("place b 0.39 0.2 0.0", "place b 0.30 0.2 0.0"); // 100mm overlap > 25mm
    let world_ex = compile_src(&src_exceed);
    let cfg_ex = world_ex.verify_config.clone().unwrap_or_default();
    let rep_ex = verify_world(&world_ex, &cfg_ex);
    assert_eq!(rep_ex.overlaps, 1, "100mm overlap should exceed allow max_mm=25: {:?}", rep_ex.findings);
}

/// Verifier 2.0: `ignore_same_parent` must be invariant to other objects in the scene (no common-prefix bug!)
/// and must ignore nested parts within the same `def` invocation while flagging overlaps across distinct `def` invocations.
#[test]
fn test_r3b_verifier2_ignore_same_parent_scene_invariance_and_def_instance() {
    let model_def = r#"
mat m { base matte  color = #888888  rough = 0.8 }
def widget() {
  let b = box m 0.4 0.4 0.4
  group sub_a { place b 0.0 0.2 0.0 }
  group sub_b { place b 0.35 0.2 0.0 }
}
"#;
    let solo = format!(
        "{model_def}\nscene main {{\n  let floor = box m 6.0 0.1 6.0\n  place floor 0.0 -0.05 0.0 bounds=0\n  group w1 {{ widget() }}\n}}\n"
    );
    let with_companion = format!(
        "{model_def}\nscene main {{\n  let floor = box m 6.0 0.1 6.0\n  place floor 0.0 -0.05 0.0 bounds=0\n  group w1 {{ widget() }}\n  group distant {{ let c = box m 0.3 0.3 0.3\n place c 2.5 0.15 0.0 }}\n}}\n"
    );
    let two_colliding_defs = format!(
        "{model_def}\nscene main {{\n  let floor = box m 6.0 0.1 6.0\n  place floor 0.0 -0.05 0.0 bounds=0\n  group w1 {{ widget() }}\n  group w2 0.2 0.0 0.0 {{ widget() }}\n}}\n"
    );

    let cfg = VerifyConfig::default(); // ignore_same_parent = true
    let r_solo = verify_world(&compile_src(&solo), &cfg);
    let r_comp = verify_world(&compile_src(&with_companion), &cfg);
    assert_eq!(r_solo.overlaps, 0, "nested parts inside same def should be ignored: {:?}", r_solo.findings);
    assert_eq!(r_comp.overlaps, r_solo.overlaps, "overlap count must be invariant to adding distant object");

    let r_two = verify_world(&compile_src(&two_colliding_defs), &cfg);
    assert!(r_two.overlaps > 0, "overlaps across two distinct def invocations must still be flagged");
}

/// Verifier 2.0: `span` auto-contacts exempt cable/rod ends seated in ports from spurious overlap errors.
#[test]
fn test_r3b_verifier2_span_auto_contacts() {
    let src = r#"
mat m { base matte  color = #888888  rough = 0.8 }
scene main {
  let floor = box m 6.0 0.1 6.0
  place floor 0.0 -0.05 0.0 bounds=0

  let post = box m 0.2 1.0 0.2
  let p1 = place post -1.0 0.5 0.0
  let p2 = place post  1.0 0.5 0.0
  // Span rod directly between centers of posts (intersects post ends by design)
  span rod m from p1.center to p2.center r=0.04
}
"#;
    let world = compile_src(src);
    let rep = verify_world(&world, &VerifyConfig::default());
    assert_eq!(rep.overlaps, 0, "span auto-contacts should suppress endpoint overlap with target posts: {:?}", rep.findings);
    assert_eq!(rep.floating, 0, "span rod should be bonded to grounded posts: {:?}", rep.findings);
}

/// B7: True nearest-neighbor `floating` reporting (actual gap in mm & nearest part including `bounds=0` floors)
/// AND zero false `Floating` findings when contact budget is capped.
#[test]
fn test_r3b_b7_true_nearest_neighbor_floating_and_budget_cap_suppression() {
    let src = r#"
mat m { base matte  color = #888888  rough = 0.8 }
scene main {
  let floor = box m 6.0 0.1 6.0
  place floor 0.0 -0.05 0.0 bounds=0

  let pillar = box m 0.4 0.8 0.4
  group pillar_g { place pillar 0.0 0.4 0.0 }

  // Hovering box: x in [0.22, 0.42] (20mm from pillar x=0.20), y in [0.05, 0.25] (50mm above floor y=0)
  let floater = box m 0.2 0.2 0.2
  group floater_g { place floater 0.32 0.15 0.0 }
}
"#;
    let world = compile_src(src);
    let rep = verify_world(&world, &VerifyConfig::default());
    let fl: Vec<_> = rep.findings.iter().filter(|f| f.kind == FindingKind::Floating).collect();
    assert_eq!(fl.len(), 1, "expected 1 floating finding, got {:?}", rep.findings);
    assert!(
        fl[0].part_b.contains("pillar_g"),
        "expected nearest neighbor to be pillar_g (~20mm), got {} ({:.2} mm)",
        fl[0].part_b,
        fl[0].metric_mm
    );
    assert!(
        (fl[0].metric_mm - 20.0).abs() < 1.5,
        "expected ~20mm surface gap to pillar_g, got {:.2} mm",
        fl[0].metric_mm
    );

    let src_floor_only = r#"
mat m { base matte  color = #888888  rough = 0.8 }
scene main {
  let floor = box m 6.0 0.1 6.0
  group floor_g { place floor 0.0 -0.05 0.0 bounds=0 }
  let floater = box m 0.2 0.2 0.2
  group floater_g { place floater 0.0 0.135 0.0 }
}
"#;
    let world_f = compile_src(src_floor_only);
    let rep_f = verify_world(&world_f, &VerifyConfig::default());
    let fl_f: Vec<_> = rep_f.findings.iter().filter(|f| f.kind == FindingKind::Floating).collect();
    assert_eq!(fl_f.len(), 1, "expected 1 floating finding, got {:?}", rep_f.findings);
    assert!(
        fl_f[0].part_b.contains("floor_g"),
        "expected nearest neighbor to be bounds=0 floor_g, got {}",
        fl_f[0].part_b
    );
    assert!(
        (fl_f[0].metric_mm - 35.0).abs() < 1.5,
        "expected ~35mm gap to bounds=0 floor, got {:.2} mm",
        fl_f[0].metric_mm
    );

    // Budget cap suppression: a stacked complex pair whose contact test hits a tiny node/tri cap
    // must NOT be falsely flagged as Floating and must report budget_capped_pairs > 0!
    let src_stack = r#"
mat m { base matte  color = #888888  rough = 0.8 }
scene main {
  let floor = box m 6.0 0.1 6.0
  place floor 0.0 -0.05 0.0 bounds=0
  let s1 = ball m 0.25 0.25 0.25 segs=24
  let s2 = ball m 0.25 0.25 0.25 segs=24
  group bottom { place s1 0.0 0.25 0.0 }
  group top    { place s2 0.0 0.75 0.0 }
}
"#;
    let world_s = compile_src(src_stack);
    let mut tight_cfg = VerifyConfig::default();
    tight_cfg.max_pair_node_visits = 2;
    tight_cfg.max_pair_tri_tests = 2;
    let rep_s = verify_world(&world_s, &tight_cfg);
    assert!(
        rep_s.budget_capped_pairs > 0,
        "expected tight budget to cap contact pair check"
    );
    assert_eq!(
        rep_s.floating, 0,
        "budget-capped component must NEVER be falsely flagged as Floating: {:?}",
        rep_s.findings
    );
}

/// B8: Exact lamp-shade / hollow-vessel lathe repro in `.studio` DSL:
/// a cylinder socket mounted inside a hollow lathe lamp shade touching only at the neck
/// must produce 0 false interior-containment overlaps and 0 floating parts.
#[test]
fn test_r3b_b8_hollow_lathe_lamp_shade_and_socket_zero_overlaps() {
    let src = r#"
mat brass { base metal  color = #c8a258  rough = 0.3 }
mat glass { base matte  color = #e8e0d0  rough = 0.4 }

scene main {
  let floor = box brass 4.0 0.04 4.0
  place floor 0.0 -0.02 0.0 bounds=0

  // Side stand + arm holding the lamp shade from its top cap at y=0.62 (does not enter the cavity)
  let post = cyl brass 0.015 0.62 0.015 segs=16
  place post -0.22 0.31 0.0
  let arm = box brass 0.24 0.02 0.02
  place arm -0.11 0.63 0.0

  // Hollow folded-wall lathe lamp shade hanging down around the socket (y from 0.40 to 0.62)
  let shade = lathe glass 0.0,0.62 0.04,0.62 0.08,0.58 0.18,0.40 0.165,0.40 0.065,0.57 0.03,0.60 0.0,0.60 segs=24
  place shade 0.0 0.0 0.0

  // Socket + bulb hanging inside the hollow shade cavity (radius 0.025 < inner 0.065), flush at y=0.60
  let socket = cyl brass 0.025 0.08 0.025 segs=16
  place socket 0.0 0.56 0.0
}
"#;
    let world = compile_src(src);
    let rep = verify_world(&world, &VerifyConfig::default());
    assert_eq!(
        rep.overlaps, 0,
        "hollow lathe lamp shade + interior socket must produce 0 overlaps, got: {:?}",
        rep.findings
    );
    assert_eq!(
        rep.floating, 0,
        "lamp assembly grounded on floor must produce 0 floating, got: {:?}",
        rep.findings
    );
}
