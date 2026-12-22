use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

use image::{ImageFormat, Rgba, RgbaImage};
use studio_ir::{extract_asset_paths, CompileOptions, SceneCompiler};
use studio_lang::Project;

fn make_test_png_bytes(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
    let img = RgbaImage::from_pixel(w, h, Rgba(rgba));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .expect("encode test PNG");
    buf.into_inner()
}

fn make_test_hdr_bytes(w: usize, h: usize) -> Vec<u8> {
    let mut out = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n").into_bytes();
    // Uncompressed RGBE pixels (r=128, g=128, b=128, e=129 => ~1.0 linear RGB)
    for _ in 0..(w * h) {
        out.extend_from_slice(&[128, 128, 128, 129]);
    }
    out
}

#[test]
fn extract_asset_paths_collects_deduplicates_and_sorts_all_references() {
    let src = r#"
image mural "assets/mural.png"
tex bump "./assets/bump.png" linear
tex proc_tex 64 {
  fill #ffffff
}
scene main {
  env "hdri/studio.hdr" exposure=1.2
  sky #111827 env="./hdri/alt.hdr"
  relief_mesh "./assets/height.png" 1.0 1.0 0.1
  cutout_mesh "assets/alpha.png" 1.0 1.0 0.05
  // Duplicate reference should be deduplicated
  cutout_mesh "assets/mural.png" 0.5 0.5 0.02
  box 0 0 0 1 1 1
}
"#;

    let paths = extract_asset_paths(src);
    assert_eq!(
        paths,
        vec![
            "./assets/bump.png".to_string(),
            "./assets/height.png".to_string(),
            "./hdri/alt.hdr".to_string(),
            "assets/alpha.png".to_string(),
            "assets/mural.png".to_string(),
            "hdri/studio.hdr".to_string(),
        ]
    );
}

#[test]
fn extract_asset_paths_ignores_named_tex_references_and_invalid_input() {
    let src = r#"
tex height_map 64 {
  fill #808080
}
scene main {
  relief_mesh height_map 1.0 1.0 0.1
  box 0 0 0 1 1 1
}
"#;
    assert!(extract_asset_paths(src).is_empty());
    // Unparseable source returns empty without panicking
    assert!(extract_asset_paths("scene broken { {{").is_empty());
}

#[test]
fn compile_uses_preloaded_assets_for_images_and_envmaps_with_path_normalization() {
    let src = r#"
image poster "./virtual/poster.png"
mat poster_mat {
  color = sample(poster, u, v)
  rough 0.4
}
scene main {
  sky #111827 envmap="virtual/studio.hdr" env_exposure=1.1
  box poster_mat 0 0 0 1 1 0.1
}
"#;

    let project = Project::from_source(src).expect("parse project");
    let mut assets = HashMap::new();
    // Register without leading `./` while `.studio` references `./virtual/poster.png`
    assets.insert(
        "virtual/poster.png".to_string(),
        make_test_png_bytes(4, 4, [240, 60, 40, 255]),
    );
    // Register with leading `./` while `.studio` references `virtual/studio.hdr`
    assets.insert("./virtual/studio.hdr".to_string(), make_test_hdr_bytes(4, 2));

    let opts = CompileOptions {
        skip_ao_bake: false,
        skip_pbr_textures: false,
        preloaded_assets: Arc::new(assets),
    };

    let mut compiler = SceneCompiler::new();
    let world = compiler
        .compile_with_options(&project, "main", 0.0, opts.clone())
        .expect("compile with preloaded assets");

    assert_eq!(world.textures.len(), 1);
    assert_eq!(world.textures[0].width, 4);
    assert_eq!(world.textures[0].height, 4);
    assert_eq!(world.stats.tex_cache_misses, 1);

    let env = world.envmap.as_ref().expect("preloaded HDR envmap decoded");
    assert_eq!(env.width, 4);
    assert_eq!(env.height, 2);
    assert_eq!(env.rgb.len(), 4 * 2 * 3);

    // Second compile with identical preloaded bytes must hit the texture cache
    let world2 = compiler
        .compile_with_options(&project, "main", 0.5, opts)
        .expect("second compile hits cache");
    assert_eq!(world2.stats.tex_cache_hits, 1);
    assert_eq!(world2.stats.tex_cache_misses, 0);
}
