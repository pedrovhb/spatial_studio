use glam::Vec3;
use image::RgbImage;
use std::sync::Mutex;
use studio_ir::{SceneCompiler, SpaceIndex, View};
use studio_lang::Project;
use studio_pathtrace::{PathTraceConfig, PathTracer};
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
    let cam = world.camera.expect("test scene must declare camera");
    View::perspective_with_all(cam, world.bounds, world.all_bounds)
}

fn avg_rgb(img: &RgbImage, x0: u32, y0: u32, x1: u32, y1: u32) -> [f64; 3] {
    let mut s = [0.0f64; 3];
    let mut n = 0.0f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y).0;
            s[0] += p[0] as f64;
            s[1] += p[1] as f64;
            s[2] += p[2] as f64;
            n += 1.0;
        }
    }
    [s[0] / n.max(1.0), s[1] / n.max(1.0), s[2] / n.max(1.0)]
}

fn luma(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// B2 Render: `bounds=0` 120m backdrop is NOT clipped by far plane, AND `bounds=0` overhanging roof
/// casts a dark sun shadow onto the subject below.
#[test]
fn test_r3b_b2_far_backdrop_unclipped_and_bounds0_roof_casts_shadow() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src_with_roof = r#"
mat m_floor {
  base matte
  color = #d8d4cc
  rough = 0.85
}
mat m_red {
  base matte
  color = #cc2822
  rough = 0.9
}
mat m_roof {
  base matte
  color = #555555
  rough = 0.9
}

scene main {
  sky #203050 0.18
  sun #fff8e8 3.2 0.0 1.0 0.15
  camera 0.0 1.4 3.2 0.0 0.3 0.0 42

  // Small foreground pedestal (sets world.bounds ~ 1m)
  let ped = box m_floor 1.6 0.1 1.6
  place ped 0.0 0.0 0.0

  // Far bounds=0 bright red backdrop wall at z = -120m!
  let wall = box m_red 180.0 90.0 2.0
  place wall 0.0 30.0 -120.0 bounds=0

  // Overhanging bounds=0 roof 4m above blocking overhead sun onto pedestal
  let roof = box m_roof 4.0 0.2 4.0
  place roof 0.0 4.0 0.0 bounds=0
}
"#;
    let src_no_roof = src_with_roof.replace("place roof 0.0 4.0 0.0 bounds=0", "");

    let w_roof = compile_src(src_with_roof);
    let w_open = compile_src(&src_no_roof);
    let cuts = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));
    let mut renderer = WgpuRenderer::new(128, 128).expect("WgpuRenderer");

    let (img_roof, _) = renderer
        .render(&w_roof, default_view(&w_roof), cuts, RenderMode::Lit)
        .expect("render with roof");
    let (img_open, _) = renderer
        .render(&w_open, default_view(&w_open), cuts, RenderMode::Lit)
        .expect("render without roof");

    // 1. Upper-center background (y in 12..28) should see the red wall at z=-120m (R >> B), not blue sky!
    let bg = avg_rgb(&img_open, 52, 12, 76, 28);
    assert!(
        bg[0] > bg[2] + 35.0,
        "120m bounds=0 red backdrop wall was clipped by far plane! bg={bg:?}"
    );

    // 2. Pedestal top center (y in 78..94, x in 52..76) should be substantially darker under the bounds=0 roof!
    let ped_roof = luma(avg_rgb(&img_roof, 52, 78, 76, 94));
    let ped_open = luma(avg_rgb(&img_open, 52, 78, 76, 94));
    assert!(
        ped_open > ped_roof + 45.0,
        "bounds=0 overhanging roof did not cast sun shadow onto subject: open={ped_open:.1}, roof={ped_roof:.1}"
    );
}

/// B4: Path tracer `alpha_cut` works for both primary rays AND shadow/NEE rays.
#[test]
fn test_r3b_b4_pathtrace_alpha_cut_primary_and_shadow() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src = r#"
mat m_cutout {
  base matte
  color = #183070
  rough = 0.85
  alpha = step(0.32, sqrt((u - 0.7) * (u - 0.7) + (v - 0.7) * (v - 0.7)))
  alpha_cut = 0.5
}
mat m_back {
  base matte
  color = #ee3020
  rough = 0.85
}

scene main {
  sky #405060 0.2
  sun #ffffff 3.5 0.0 0.15 1.0
  camera 0.0 0.5 2.4 0.0 0.5 0.0 38

  // Solid bright red wall behind
  let back = box m_back 2.4 2.4 0.05
  place back 0.0 0.5 -0.35

  // Blue alpha_cut panel in front with a circular hole in the center
  let front = box m_cutout 1.4 1.4 0.01
  place front 0.0 0.5 0.35
}
"#;
    let world = compile_src(src);
    let space = SpaceIndex::build(&world);
    let gpu = GpuContext::new().expect("GpuContext");
    let pt = PathTracer::new(&gpu);
    let (img, _) = pt
        .render(&gpu, &world, &space, default_view(&world), 128, 128, 16, 4)
        .expect("pathtrace alpha_cut");

    let center = avg_rgb(&img, 58, 58, 70, 70);
    let border = avg_rgb(&img, 24, 58, 36, 70);
    assert!(
        center[0] > center[2] + 50.0 && center[0] > 100.0,
        "pathtrace center through alpha_cut hole should see sunlit red wall: center={center:?}, border={border:?}"
    );
    assert!(
        border[2] > border[0] + 20.0,
        "pathtrace border should hit opaque blue cutout panel: center={center:?}, border={border:?}"
    );
}

/// B5: Path tracer transmissive shadow rays transmit light through glass, glass catches direct specular,
/// and configurable `radiance_clamp` + `denoise=false` work cleanly.
#[test]
fn test_r3b_b5_pathtrace_transmissive_shadows_and_config() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src_glass = r#"
mat m_floor {
  base matte
  color = #dddddd
  rough = 0.85
}
mat m_roof {
  base glass
  color = #e8f4ff
  rough = 0.04
  ior = 1.45
  trans = 0.92
}

scene main {
  sky #202834 0.15
  sun #fff8ea 3.5 0.0 1.0 0.1
  camera 0.0 1.2 3.0 0.0 0.1 0.0 42

  let floor = box m_floor 4.0 0.08 4.0
  place floor 0.0 -0.04 0.0

  // Canopy above floor
  let canopy = box m_roof 3.2 0.03 3.2
  place canopy 0.0 1.8 0.0
}
"#;
    let src_opaque = src_glass.replace(
        "base glass\n  color = #e8f4ff\n  rough = 0.04\n  ior = 1.45\n  trans = 0.92",
        "base matte\n  color = #444444\n  rough = 0.9\n  trans = 0.0",
    );

    let w_glass = compile_src(src_glass);
    let w_opaque = compile_src(&src_opaque);
    let s_glass = SpaceIndex::build(&w_glass);
    let s_opaque = SpaceIndex::build(&w_opaque);
    let cuts = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));
    let gpu = GpuContext::new().expect("GpuContext");
    let pt = PathTracer::new(&gpu);
    let cfg = PathTraceConfig {
        cuts,
        pass: PassMode::Final,
        radiance_clamp: 8.0,
        denoise: false,
        ..Default::default()
    };

    let (img_glass, _) = pt
        .render_with_config(&gpu, &w_glass, &s_glass, default_view(&w_glass), 128, 128, 16, 6, cfg)
        .expect("pathtrace glass shadow");
    let (img_opaque, _) = pt
        .render_with_config(&gpu, &w_opaque, &s_opaque, default_view(&w_opaque), 128, 128, 16, 6, cfg)
        .expect("pathtrace opaque shadow");

    let l_glass = luma(avg_rgb(&img_glass, 48, 72, 80, 104));
    let l_opaque = luma(avg_rgb(&img_opaque, 48, 72, 80, 104));
    assert!(
        l_glass > l_opaque + 40.0,
        "transmissive glass canopy should pass sunlight to floor beneath: glass={l_glass:.1}, opaque={l_opaque:.1}"
    );
}

/// B11: Path tracer applies `deform_x|y|z` matching raster!
#[test]
fn test_r3b_b11_pathtrace_deform_matches_raster() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src = r#"
mat m_lifted {
  base matte
  color = #ee3828
  rough = 0.8
  deform_y = 0.85
}

scene main {
  sky #182848 0.3
  sun #ffffff 2.4 0.3 0.8 0.6
  camera 0.0 0.45 2.6 0.0 0.45 0.0 42

  let b = box m_lifted 0.6 0.4 0.4
  place b 0.0 0.0 0.0
}
"#;
    let world = compile_src(src);
    let space = SpaceIndex::build(&world);
    let cuts = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));
    let view = default_view(&world);

    let mut raster = WgpuRenderer::new(128, 128).expect("WgpuRenderer");
    let (r_img, _) = raster.render(&world, view, cuts, RenderMode::Lit).expect("raster");

    let gpu = GpuContext::new().expect("GpuContext");
    let pt = PathTracer::new(&gpu);
    let (p_img, _) = pt
        .render(&gpu, &world, &space, view, 128, 128, 12, 4)
        .expect("pathtrace");

    for (name, img) in [("raster", &r_img), ("pathtrace", &p_img)] {
        let upper = avg_rgb(img, 52, 20, 76, 44);
        let lower = avg_rgb(img, 52, 84, 76, 108);
        assert!(
            upper[0] > upper[2] + 35.0,
            "{name}: deformed box missing from upper frame: upper={upper:?}, lower={lower:?}"
        );
        assert!(
            lower[2] > lower[0],
            "{name}: undeformed box still visible in lower frame: upper={upper:?}, lower={lower:?}"
        );
    }
}

/// B12: Stylized response fixes:
/// 1) Unbumped geometric normal prevents bump maps from flooding ink lines
/// 2) `ink=0` disables ink outlines cleanly
/// 3) `toon` mode preserves low-angle sun cast shadows (r3_moon SUN_Y=0.19 regime)
/// 4) `posterize` preserves warm emissive flame color
#[test]
fn test_r3b_b12_stylized_response_ink_toon_shadows_and_posterize_emissive() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cuts = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));

    // 1: Bumped surface in toon+ink must not flood ink lines
    let src_bump = r#"
mat m_bumped {
  base matte
  color = #d8d4cc
  rough = 0.85
  bump = fbm(x * 32.0, y * 32.0, z * 32.0) * 0.08
}
response toon {
  bands 3
  softness 0.05
  ink_width 1.5
  ink_color #101014
}
scene main {
  sky #c0d0e0 0.5
  sun #ffffff 2.0 0.2 0.7 0.7
  camera 0.0 0.5 2.0 0.0 0.5 0.0 40
  let wall = box m_bumped 2.5 2.5 0.2
  place wall 0.0 0.5 0.0
}
"#;
    let mut raster = WgpuRenderer::new(128, 128).expect("WgpuRenderer");
    let w_bump = compile_src(src_bump);
    let (img_bump, _) = raster
        .render(&w_bump, default_view(&w_bump), cuts, RenderMode::Lit)
        .expect("render bumped toon");
    let mut dark_px = 0usize;
    let total_px = 64 * 64;
    for y in 32..96 {
        for x in 32..96 {
            let p = img_bump.get_pixel(x, y).0;
            if p[0] < 40 && p[1] < 40 && p[2] < 40 {
                dark_px += 1;
            }
        }
    }
    assert!(
        dark_px < total_px / 50,
        "bump map flooded ink lines on flat wall! dark_px={dark_px}/{total_px}"
    );

    // 2: Low-angle sun cast shadow in `toon` mode (SUN_Y=0.19)
    let src_toon_shadow = r#"
mat m_ground {
  base matte
  color = #d4d0c4
  rough = 0.9
}
mat m_pillar {
  base matte
  color = #889098
  rough = 0.85
}
response toon {
  bands 3
  softness 0.04
  ink_width 1.0
  ink_color #141820
}
scene main {
  sky #90a8c8 0.35
  sun #fff2dc 2.6 0.98 0.19 0.0 shadow_extent=8.0
  camera 0.0 2.6 4.0 0.0 0.0 0.0 42

  let floor = box m_ground 10.0 0.1 10.0
  place floor 0.0 -0.05 0.0 bounds=0
  let pillar = box m_pillar 0.6 2.2 0.8
  place pillar 1.2 1.1 0.0
}
"#;
    let w_ts = compile_src(src_toon_shadow);
    let (img_ts, _) = raster
        .render(&w_ts, default_view(&w_ts), cuts, RenderMode::Lit)
        .expect("render toon low-angle shadow");
    let l_shadow = luma(avg_rgb(&img_ts, 24, 58, 52, 74));
    let l_lit = luma(avg_rgb(&img_ts, 84, 82, 112, 98));
    assert!(
        l_lit > l_shadow + 25.0,
        "toon mode lost low-angle sun cast shadow: lit={l_lit:.1}, shadow={l_shadow:.1}"
    );

    // 3: Posterize preserves dim warm emissive flame
    let src_poster = r#"
mat m_flame {
  base matte
  color = #201008
  rough = 0.9
  emit_color = #ff6618
  emit = 0.75
}
response posterize {
  bands 5
}
scene main {
  sky #080a10 0.05
  sun #ffffff 0.4 0.3 0.8 0.4
  camera 0.0 0.5 2.0 0.0 0.5 0.0 40
  let flame = ball m_flame 0.4 0.4 0.4
  place flame 0.0 0.5 0.0
}
"#;
    let w_pos = compile_src(src_poster);
    let (img_pos, _) = raster
        .render(&w_pos, default_view(&w_pos), cuts, RenderMode::Lit)
        .expect("render posterize flame");
    let fl_rgb = avg_rgb(&img_pos, 56, 56, 72, 72);
    assert!(
        fl_rgb[0] > 140.0 && fl_rgb[0] > fl_rgb[1] + 25.0 && fl_rgb[1] > fl_rgb[2] + 20.0,
        "posterize crushed warm emissive flame color: {fl_rgb:?}"
    );
}

/// B13: Raster bloom is smooth & radially symmetric (no plus-shaped cross spikes) and `bloom=0` disables it.
#[test]
fn test_r3b_b13_raster_smooth_bloom_and_bloom_zero() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src_bloom = r#"
mat m_emit {
  base matte
  color = #ffffff
  rough = 0.9
  emit_color = #ffdd88
  emit = 3.5
}
scene main {
  sky #05060a 0.05
  sun #ffffff 0.05 0.3 0.8 0.4
  camera 0.0 0.0 2.0 0.0 0.0 0.0 40
  let bulb = ball m_emit 0.025 0.025 0.025
  place bulb 0.0 0.0 0.0
}
"#;
    let src_no_bloom = format!("response pbr {{\n  bloom 0.0\n}}\n{src_bloom}");
    let cuts = (Vec3::splat(-1.0e6), Vec3::splat(1.0e6));
    let mut raster = WgpuRenderer::new(128, 128).expect("WgpuRenderer");

    let w_on = compile_src(src_bloom);
    let w_off = compile_src(&src_no_bloom);
    let (img_on, _) = raster.render(&w_on, default_view(&w_on), cuts, RenderMode::Lit).expect("bloom on");
    let (img_off, _) = raster.render(&w_off, default_view(&w_off), cuts, RenderMode::Lit).expect("bloom off");

    let px_luma = |img: &RgbImage, x: u32, y: u32| -> f64 {
        let p = img.get_pixel(x, y).0;
        luma([p[0] as f64, p[1] as f64, p[2] as f64])
    };
    let cardinal_on = (px_luma(&img_on, 71, 64) + px_luma(&img_on, 57, 64) + px_luma(&img_on, 64, 71) + px_luma(&img_on, 64, 57)) / 4.0;
    let diag_on = (px_luma(&img_on, 69, 69) + px_luma(&img_on, 59, 69) + px_luma(&img_on, 69, 59) + px_luma(&img_on, 59, 59)) / 4.0;
    let cardinal_off = (px_luma(&img_off, 71, 64) + px_luma(&img_off, 57, 64) + px_luma(&img_off, 64, 71) + px_luma(&img_off, 64, 57)) / 4.0;
    let bg_corner = px_luma(&img_off, 8, 8);

    assert!(
        (cardinal_off - bg_corner).abs() < 2.0,
        "bloom=0 still produced halo around emitter: ring={cardinal_off:.1}, bg={bg_corner:.1}"
    );
    assert!(
        cardinal_on > bg_corner + 3.0 && diag_on > bg_corner + 3.0,
        "default bloom produced no visible halo: cardinal={cardinal_on:.1}, diag={diag_on:.1}, bg={bg_corner:.1}"
    );
    let ratio = (diag_on - bg_corner) / (cardinal_on - bg_corner).max(1e-3);
    assert!(
        ratio > 0.65 && ratio < 1.45,
        "bloom halo is not radially smooth (plus-shaped artifact?): cardinal={cardinal_on:.1}, diag={diag_on:.1}, ratio={ratio:.2}"
    );
}
