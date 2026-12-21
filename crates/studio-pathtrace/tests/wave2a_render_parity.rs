use glam::Vec3;
use image::RgbImage;
use std::sync::Mutex;
use studio_ir::{CameraSpec, SceneCompiler, View};
use studio_lang::Project;
use studio_pathtrace::PathTracer;
use studio_render::{GpuContext, PassMode, RenderMode, WgpuRenderer};

// Serialize software Vulkan/llvmpipe GPU contexts across parallel cargo test threads.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn compile_src(src: &str) -> studio_ir::CompiledWorld {
    let project = Project::from_source(src).expect("parse project");
    let mut compiler = SceneCompiler::new();
    compiler
        .compile(&project, &project.screen, 0.0)
        .expect("compile world")
}

fn default_view(world: &studio_ir::CompiledWorld) -> View {
    if let Some(cam) = world.camera {
        return View::perspective_with_all(cam, world.bounds, world.all_bounds);
    }
    let c = world.bounds.center();
    let d = world.bounds.extent().length().max(0.5);
    View::perspective_with_all(
        CameraSpec {
            eye: (c + Vec3::new(1.1, 0.85, 1.4).normalize() * (d * 1.6)).to_array(),
            target: c.to_array(),
            fov: 42.0,
            near: None,
            far: None,
        },
        world.bounds,
        world.all_bounds,
    )
}

fn image_stats(img: &RgbImage) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let n = (img.width() * img.height() * 3) as f64;
    for &b in img.as_raw() {
        let v = b as f64;
        sum += v;
        sum2 += v * v;
    }
    let mean = sum / n.max(1.0);
    let var = (sum2 / n.max(1.0) - mean * mean).max(0.0);
    (mean, var.sqrt())
}

fn image_l1_diff(a: &RgbImage, b: &RgbImage) -> f64 {
    assert_eq!(a.dimensions(), b.dimensions());
    let mut diff = 0.0f64;
    for (&x, &y) in a.as_raw().iter().zip(b.as_raw().iter()) {
        diff += (x as f64 - y as f64).abs();
    }
    diff / a.as_raw().len().max(1) as f64
}

#[test]
fn test_black_matte_cube_toon_no_nan_no_halo() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src = r#"
mat pitch_black {
  base matte
  color = #000000
  rough = 0.95
  metal = 0.0
}
mat light_floor {
  base matte
  color = #d8d4cc
  rough = 0.85
}
response toon {
  bands 3
  softness 0.05
  ink_width 1.5
  ink_color #111318
}
scene main {
  sky #d0d8e4 0.45
  sun #fff6e6 1.8 0.6 0.8 0.5
  camera 0.0 0.45 2.3 0.0 0.40 0.0 40
  let cube_p = box pitch_black 0.8 0.8 0.8
  let floor_p = box light_floor 4.0 0.04 4.0
  place cube_p 0.0 0.4 0.0
  place floor_p 0.0 -0.02 0.0 bounds=0
}
"#;
    let world = compile_src(src);
    let view = default_view(&world);
    let cuts = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));

    // Raster backend
    let mut renderer = WgpuRenderer::new(128, 128).expect("init WgpuRenderer");
    let (r_img, _) = renderer
        .render(&world, view, cuts, RenderMode::Lit)
        .expect("raster toon black cube");
    let c_r = r_img.get_pixel(64, 64).0;
    println!("Black matte cube toon center pixel: raster={c_r:?}");
    assert!(
        c_r[0] < 45 && c_r[1] < 45 && c_r[2] < 45,
        "raster black matte cube under response toon exploded/haloed: {:?}",
        c_r
    );

    // Path-tracer backend (2x2 locked-primary stylized path!)
    let space = world.build_space();
    let pt = PathTracer::new(&renderer.ctx);
    let (pt_img, _) = pt
        .render_with_options(&renderer.ctx, &world, &space, view, 128, 128, 4, 3, cuts, PassMode::Final)
        .expect("pathtrace toon black cube");
    let c_pt = pt_img.get_pixel(64, 64).0;
    println!("Black matte cube toon center pixel: pathtrace={c_pt:?}");
    assert!(
        c_pt[0] < 45 && c_pt[1] < 45 && c_pt[2] < 45,
        "pathtrace black matte cube under response toon exploded/haloed: {:?}",
        c_pt
    );

    // Confirm surrounding floor/sky is lit (scene isn't all black)
    let (r_mean, r_std) = image_stats(&r_img);
    let (pt_mean, pt_std) = image_stats(&pt_img);
    assert!(r_mean > 30.0 && r_std > 20.0, "raster frame too flat: mean={r_mean} std={r_std}");
    assert!(pt_mean > 30.0 && pt_std > 20.0, "pathtrace frame too flat: mean={pt_mean} std={pt_std}");
}

#[test]
fn test_all_six_aovs_raster_and_pathtrace() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src = r#"
mat brass_base {
  base metal
  color = #c9a452
  rough = 0.28
}
mat aged_brass extends brass_base {
  grime 0.55 color=#332a1d
  wear 0.45
}
mat stone_plinth {
  base stone
  color = #9a948a
  rough = 0.78
}
rig hero_rig {
  subject target_part
  frame camera
  auto_clear 1
  key az=35 elev=42 dist=2.8 ev=1.0
  fill az=-55 elev=24 dist=3.2 ratio=0.35
  rim az=150 elev=30 dist=2.8 ratio=0.55
}
scene main {
  sky #2b313a 0.35
  sun #fff4e0 1.4 0.5 0.85 0.4
  camera 1.2 0.95 1.5 0.0 0.45 0.0 42
  let col_p = cyl aged_brass 0.28 0.60 bevel=0.02 n=28
  let orb_p = ball aged_brass 0.22
  let plinth_p = box stone_plinth 3.0 0.05 3.0
  group target_part {
    place col_p 0.0 0.30 0.0
    place orb_p 0.0 0.68 0.0
  }
  place plinth_p 0.0 -0.025 0.0 bounds=0
  rig hero_rig
}
"#;
    let world = compile_src(src);
    let view = default_view(&world);
    let cuts = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));
    let space = world.build_space();

    let mut renderer = WgpuRenderer::new(96, 96).expect("init WgpuRenderer");
    let pt = PathTracer::new(&renderer.ctx);

    let passes = [
        PassMode::Albedo,
        PassMode::Normal,
        PassMode::Direct,
        PassMode::Shadow,
        PassMode::Indirect,
        PassMode::Final,
    ];

    let mut r_imgs = Vec::new();
    let mut pt_imgs = Vec::new();
    for &p in &passes {
        let (r_img, _) = renderer
            .render(&world, view, cuts, p.to_render_mode())
            .unwrap_or_else(|e| panic!("raster pass {:?} failed: {e}", p));
        let (pt_img, _) = pt
            .render_with_options(&renderer.ctx, &world, &space, view, 96, 96, 4, 3, cuts, p)
            .unwrap_or_else(|e| panic!("pathtrace pass {:?} failed: {e}", p));

        let (rm, rs) = image_stats(&r_img);
        let (pm, ps) = image_stats(&pt_img);
        println!("Pass {:8}: raster=(mean={rm:5.1}, std={rs:5.1}) | pt=(mean={pm:5.1}, std={ps:5.1})", p.name());
        assert!(rm > 2.0 && rs > 1.5, "raster pass {:?} blank/flat: mean={rm:.2}, std={rs:.2}", p);
        assert!(pm > 2.0 && ps > 1.5, "pathtrace pass {:?} blank/flat: mean={pm:.2}, std={ps:.2}", p);

        r_imgs.push((p, r_img));
        pt_imgs.push((p, pt_img));
    }

    // Verify every pair of passes produces genuinely distinct output on both backends
    for i in 0..passes.len() {
        for j in (i + 1)..passes.len() {
            let rd = image_l1_diff(&r_imgs[i].1, &r_imgs[j].1);
            let pd = image_l1_diff(&pt_imgs[i].1, &pt_imgs[j].1);
            assert!(
                rd > 1.5,
                "raster passes {:?} and {:?} unexpectedly identical (diff={rd:.2})",
                passes[i],
                passes[j]
            );
            assert!(
                pd > 1.5,
                "pathtrace passes {:?} and {:?} unexpectedly identical (diff={pd:.2})",
                passes[i],
                passes[j]
            );
        }
    }
}

#[test]
fn test_dual_backend_parity_layered_mat_cut_and_zero_pipeline_rebuild() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let make_src = |rough_val: f32, grime_val: f32| {
        format!(
            r#"
mat base_metal {{
  base metal
  color = #c69a47
  rough = {rough_val}
}}
mat weathered_part extends base_metal {{
  grime {grime_val} color=#2d2419
  wear 0.40
}}
mat matte_floor {{
  base matte
  color = #7f848c
  rough = 0.85
}}
scene main {{
  sky #252a32 0.25
  sun #fff4e2 0.8 0.4 0.85 0.35
  camera 0.0 0.75 2.2 0.0 0.45 0.0 42
  light #fff4e2 1.2 1.3 1.4 4.0 3.2
  let cyl_p = cyl weathered_part 0.35 1.0 bevel=0.02 n=28
  let floor_p = box matte_floor 3.0 0.04 3.0
  place cyl_p 0.0 0.5 0.0
  place floor_p 0.0 -0.02 0.0 bounds=0
}}
"#
        )
    };

    let world_a = compile_src(&make_src(0.25, 0.25));
    let world_b = compile_src(&make_src(0.70, 0.80));

    // Shader-hash invariance across literal edits!
    assert_eq!(
        world_a.shader_hash(),
        world_b.shader_hash(),
        "editing literal rough/grime must NOT change CompiledWorld::shader_hash()"
    );
    assert_ne!(
        world_a.mat_params, world_b.mat_params,
        "editing literal rough/grime must update hoisted mat_params"
    );

    let view = default_view(&world_a);
    // Active horizontal section cut at y = 0.55 (slices upper half of 1.0m cylinder!)
    let cuts = (Vec3::splat(-1.0e6), Vec3::new(1.0e6, 0.55, 1.0e6));

    let mut renderer = WgpuRenderer::new(96, 96).expect("init WgpuRenderer");
    let pt = PathTracer::new(&renderer.ctx);

    let space_a = world_a.build_space();
    let (r_a, _) = renderer
        .render(&world_a, view, cuts, RenderMode::Lit)
        .expect("raster world_a cut");
    let (pt_a, _) = pt
        .render_with_options(&renderer.ctx, &world_a, &space_a, view, 96, 96, 6, 3, cuts, PassMode::Final)
        .expect("pathtrace world_a cut");

    assert_eq!(renderer.pipeline_cache_len(), 1);
    assert_eq!(pt.pipeline_cache_len(), 1);

    // Re-render world_b: MUST hit cached pipeline (0 rebuilds on BOTH backends!)
    let space_b = world_b.build_space();
    let (r_b, _) = renderer
        .render(&world_b, view, cuts, RenderMode::Lit)
        .expect("raster world_b cut");
    let (pt_b, _) = pt
        .render_with_options(&renderer.ctx, &world_b, &space_b, view, 96, 96, 6, 3, cuts, PassMode::Final)
        .expect("pathtrace world_b cut");

    assert_eq!(
        renderer.pipeline_cache_len(),
        1,
        "raster rebuilt GPU pipeline on literal rough/grime edit!"
    );
    assert_eq!(
        pt.pipeline_cache_len(),
        1,
        "pathtrace rebuilt GPU pipeline on literal rough/grime edit!"
    );

    // Confirm literal edit actually changed rendered pixels on BOTH backends
    let r_edit_diff = image_l1_diff(&r_a, &r_b);
    let pt_edit_diff = image_l1_diff(&pt_a, &pt_b);
    println!("Literal rough/grime edit L1 diff (0 pipeline rebuilds): raster={r_edit_diff:.2}, pt={pt_edit_diff:.2}");
    assert!(
        r_edit_diff > 0.5,
        "raster output did not reflect hoisted mat_params change"
    );
    assert!(
        pt_edit_diff > 0.5,
        "pathtrace output did not reflect hoisted mat_params change"
    );

    // Confirm section cut actually removed top of cylinder on BOTH backends (comparing against uncut)
    let uncut = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));
    let (r_uncut, _) = renderer
        .render(&world_a, view, uncut, RenderMode::Lit)
        .expect("raster uncut");
    let (pt_uncut, _) = pt
        .render_with_options(&renderer.ctx, &world_a, &space_a, view, 96, 96, 4, 3, uncut, PassMode::Final)
        .expect("pathtrace uncut");
    let r_cut_diff = image_l1_diff(&r_a, &r_uncut);
    let pt_cut_diff = image_l1_diff(&pt_a, &pt_uncut);
    println!("Section cut L1 diff: raster={r_cut_diff:.2}, pt={pt_cut_diff:.2}");
    assert!(
        r_cut_diff > 3.0,
        "raster section cut had no visible effect"
    );
    assert!(
        pt_cut_diff > 3.0,
        "pathtrace section cut had no visible effect"
    );
}

#[test]
fn test_webgpu_default_limits_device() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Strictly enforces WebGPU default limits (maxColorAttachmentBytesPerSample <= 32,
    // maxStorageBuffersPerShaderStage <= 8, maxStorageBufferBindingSize <= 128 MiB)
    let ctx = GpuContext::new_default_limits().expect("create default-limits WebGPU device");
    let mut renderer = WgpuRenderer::with_context(ctx, 96, 96).expect("WgpuRenderer default limits");
    let pt = PathTracer::new(&renderer.ctx);

    let src = r#"
mat brass {
  base metal
  color = #c9a24b
  rough = 0.30
  grime 0.35
}
response ink {
  bands 3
  ink_width 1.4
}
scene main {
  sky #d8dde4 0.40
  sun #fff6e6 1.4 0.6 0.8 0.5
  camera 1.2 0.9 1.4 0.0 0.35 0.0 42
  let b_p = box brass 0.7 0.7 0.7 bevel=0.03
  place b_p 0.0 0.35 0.0
}
"#;
    let world = compile_src(src);
    let view = default_view(&world);
    let cuts = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));
    let space = world.build_space();

    let (r_img, _) = renderer
        .render(&world, view, cuts, RenderMode::Lit)
        .expect("raster under strict WebGPU default limits");
    let (pt_img, _) = pt
        .render_with_options(&renderer.ctx, &world, &space, view, 96, 96, 4, 3, cuts, PassMode::Final)
        .expect("pathtrace stylized under strict WebGPU default limits");

    let (rm, rs) = image_stats(&r_img);
    let (pm, ps) = image_stats(&pt_img);
    println!("WebGPU default-limits ink render: raster=(mean={rm:.1}, std={rs:.1}) | pt=(mean={pm:.1}, std={ps:.1})");
    assert!(rm > 20.0 && rs > 10.0, "default-limits raster output invalid");
    assert!(pm > 20.0 && ps > 10.0, "default-limits pathtrace output invalid");
}
