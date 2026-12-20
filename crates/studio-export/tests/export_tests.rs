use studio_export::gltf::build_glb;
use studio_export::html::build_standalone_html;
use studio_export::usd::build_usda;
use studio_ir::SceneCompiler;
use studio_lang::Project;

const EXPORT_SCENE: &str = r#"
tex badge 64 {
  clear #ffffff
  circle #cc3322 0.5 0.5 0.3
}
mat badge_mat {
  color = sample(badge, u, v)
  rough = 0.3
  coat = 0.5
}
mat glass_mat #d8eef8 rough=0.05 trans=0.85 ior=1.52
scene export_demo {
  sky #203040 0.6
  sun #fff5e0 2.5 0.5 0.8 0.4
  light #ffaa55 0 1 1 0.2 3.0
  box badge_mat 0 0.5 0 0.6 0.6 0.6 bevel=0.02
  cyl glass_mat 0.9 0.5 0 0.2 0.8 0.2 n=20
}
"#;

#[test]
fn test_glb_usda_and_html_exports() {
    let project = Project::from_source(EXPORT_SCENE).unwrap();
    let mut compiler = SceneCompiler::new();
    compiler.bake_ao_rays = 4;
    let world = compiler.compile(&project, "export_demo", 0.0).unwrap();

    // 1. Validate GLB binary header, magic, chunk alignment, and JSON schema
    let glb = build_glb(&world).unwrap();
    assert!(glb.len() > 100);
    assert_eq!(&glb[0..4], b"glTF");
    let version = u32::from_le_bytes(glb[4..8].try_into().unwrap());
    let total_len = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
    assert_eq!(version, 2);
    assert_eq!(total_len, glb.len());
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    assert_eq!(&glb[16..20], b"JSON");
    let gltf_json: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    assert_eq!(gltf_json["asset"]["version"], "2.0");
    assert_eq!(gltf_json["images"].as_array().unwrap().len(), 1);
    assert!(gltf_json["extensionsUsed"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "KHR_materials_transmission"));

    // 2. Validate OpenUSD ASCII header and UsdPreviewSurface bindings
    let usda = build_usda(&world);
    assert!(usda.starts_with("#usda 1.0"));
    assert!(usda.contains("upAxis = \"Y\""));
    assert!(usda.contains("metersPerUnit = 1"));
    assert!(usda.contains("UsdPreviewSurface"));
    assert!(usda.contains("DistantLight"));
    assert!(usda.contains("SphereLight"));

    // 3. Validate standalone offline HTML viewer
    let html = build_standalone_html(&world, "Export Demo").unwrap();
    assert!(html.contains("<!doctype html>"));
    assert!(html.contains("webgl2"));
    assert!(html.contains("export_demo"));
}
