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

fn parse_glb_chunks(glb: &[u8]) -> (serde_json::Value, Vec<u8>) {
    assert!(glb.len() > 28);
    assert_eq!(&glb[0..4], b"glTF");
    let version = u32::from_le_bytes(glb[4..8].try_into().unwrap());
    let total_len = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
    assert_eq!(version, 2);
    assert_eq!(total_len, glb.len());
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    assert_eq!(&glb[16..20], b"JSON");
    let json: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let bin_off = 20 + json_len;
    let bin_len = u32::from_le_bytes(glb[bin_off..bin_off + 4].try_into().unwrap()) as usize;
    assert_eq!(&glb[bin_off + 4..bin_off + 8], b"BIN\0");
    let bin = glb[bin_off + 8..bin_off + 8 + bin_len].to_vec();
    (json, bin)
}

fn node_local_mat(node: &serde_json::Value) -> glam::Mat4 {
    if let Some(m) = node.get("matrix").and_then(|v| v.as_array()) {
        let mut cols = [0.0f32; 16];
        for (i, val) in m.iter().take(16).enumerate() {
            cols[i] = val.as_f64().unwrap() as f32;
        }
        return glam::Mat4::from_cols_array(&cols);
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .map(|a| {
            glam::Vec3::new(
                a[0].as_f64().unwrap() as f32,
                a[1].as_f64().unwrap() as f32,
                a[2].as_f64().unwrap() as f32,
            )
        })
        .unwrap_or(glam::Vec3::ZERO);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .map(|a| {
            glam::Quat::from_xyzw(
                a[0].as_f64().unwrap() as f32,
                a[1].as_f64().unwrap() as f32,
                a[2].as_f64().unwrap() as f32,
                a[3].as_f64().unwrap() as f32,
            )
            .normalize()
        })
        .unwrap_or(glam::Quat::IDENTITY);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .map(|a| {
            glam::Vec3::new(
                a[0].as_f64().unwrap() as f32,
                a[1].as_f64().unwrap() as f32,
                a[2].as_f64().unwrap() as f32,
            )
        })
        .unwrap_or(glam::Vec3::ONE);
    glam::Mat4::from_scale_rotation_translation(s, r, t)
}

fn gltf_hierarchy_stats(
    nodes: &[serde_json::Value],
    idx: usize,
    parent_mat: glam::Mat4,
    depth: usize,
    max_depth: &mut usize,
    mesh_mats: &mut Vec<(String, glam::Mat4)>,
) {
    *max_depth = (*max_depth).max(depth);
    let node = &nodes[idx];
    let world_mat = parent_mat * node_local_mat(node);
    if node.get("mesh").is_some() {
        let name = node
            .get("extras")
            .and_then(|e| e.get("instance_path"))
            .and_then(|v| v.as_str())
            .or_else(|| node.get("name").and_then(|v| v.as_str()))
            .unwrap_or("")
            .to_string();
        mesh_mats.push((name, world_mat));
    }
    if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
        for ch in children {
            let ci = ch.as_u64().unwrap() as usize;
            gltf_hierarchy_stats(nodes, ci, world_mat, depth + 1, max_depth, mesh_mats);
        }
    }
}

fn read_accessor_f32s(json: &serde_json::Value, bin: &[u8], acc_idx: usize) -> Vec<f32> {
    let acc = &json["accessors"][acc_idx];
    let bv_idx = acc["bufferView"].as_u64().unwrap() as usize;
    let count = acc["count"].as_u64().unwrap() as usize;
    let comp = match acc["type"].as_str().unwrap() {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        other => panic!("unexpected accessor type {other}"),
    };
    let bv = &json["bufferViews"][bv_idx];
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize
        + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let n = count * comp;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = off + i * 4;
        out.push(f32::from_le_bytes(bin[s..s + 4].try_into().unwrap()));
    }
    out
}

fn max_usda_xform_depth(usda: &str) -> usize {
    let mut stack: Vec<&str> = Vec::new();
    let mut max_xform_depth = 0usize;
    for raw_line in usda.lines() {
        let line = raw_line.trim();
        let opens = line.ends_with('{') || line.contains(" {");
        if opens {
            let kind = if line.starts_with("def Xform ") {
                "xform"
            } else {
                "other"
            };
            stack.push(kind);
            let cur_xforms = stack.iter().filter(|&&k| k == "xform").count();
            max_xform_depth = max_xform_depth.max(cur_xforms);
        }
        if line == "}" || line.starts_with('}') {
            stack.pop();
        }
    }
    max_xform_depth
}

fn verify_v2_example_export(rel_path: &str, expect_varying_joint: bool) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let path = root.join(rel_path);
    let src = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let project = Project::from_source(&src).unwrap();
    let screen = project.screen.clone();

    let mut compiler1 = SceneCompiler::new();
    compiler1.bake_ao_rays = 4;
    let world1 = compiler1.compile(&project, &screen, 0.0).unwrap();

    let mut compiler2 = SceneCompiler::new();
    compiler2.bake_ao_rays = 4;
    let world2 = compiler2.compile(&project, &screen, 0.0).unwrap();

    // Exact byte-for-byte determinism across repeated exports and independent compiles.
    let glb1 = build_glb(&world1).unwrap();
    let glb2 = build_glb(&world1).unwrap();
    let glb3 = build_glb(&world2).unwrap();
    assert_eq!(glb1, glb2, "{rel_path}: GLB not deterministic across repeated calls");
    assert_eq!(glb1, glb3, "{rel_path}: GLB not deterministic across independent compiles");

    let usda1 = build_usda(&world1);
    let usda2 = build_usda(&world1);
    let usda3 = build_usda(&world2);
    assert_eq!(usda1, usda2, "{rel_path}: USDA not deterministic across repeated calls");
    assert_eq!(usda1, usda3, "{rel_path}: USDA not deterministic across independent compiles");

    // --- glTF 2.0 validation ---
    let (json, bin) = parse_glb_chunks(&glb1);
    assert_eq!(json["asset"]["version"], "2.0");

    let nodes = json["nodes"].as_array().unwrap();
    let roots = json["scenes"][0]["nodes"].as_array().unwrap();
    let mut max_depth = 0usize;
    let mut mesh_mats = Vec::new();
    for r in roots {
        gltf_hierarchy_stats(
            nodes,
            r.as_u64().unwrap() as usize,
            glam::Mat4::IDENTITY,
            1,
            &mut max_depth,
            &mut mesh_mats,
        );
    }
    assert!(
        max_depth >= 3,
        "{rel_path}: expected multi-level glTF node nesting >= 3, got {max_depth}"
    );
    let non_root_parent_count = nodes
        .iter()
        .filter(|n| {
            n.get("children")
                .and_then(|c| c.as_array())
                .map(|c| !c.is_empty())
                .unwrap_or(false)
        })
        .count();
    assert!(
        non_root_parent_count >= 2,
        "{rel_path}: expected nested parent nodes with children arrays, got {non_root_parent_count}"
    );

    // Verify composed glTF world transforms match compiled world.instances matrices.
    assert_eq!(
        mesh_mats.len(),
        world1.instances.len(),
        "{rel_path}: exported mesh node count mismatch"
    );
    let mut gltf_by_path: std::collections::BTreeMap<String, glam::Mat4> =
        std::collections::BTreeMap::new();
    for (node_path, gltf_mat) in mesh_mats {
        let prev = gltf_by_path.insert(node_path.clone(), gltf_mat);
        assert!(prev.is_none(), "{rel_path}: duplicate exported mesh node path '{node_path}'");
    }
    for inst in &world1.instances {
        let gltf_mat = gltf_by_path
            .get(&inst.path)
            .unwrap_or_else(|| panic!("{rel_path}: missing exported mesh node for '{}'", inst.path));
        let expected = inst.matrix;
        let max_err = expected
            .to_cols_array()
            .iter()
            .zip(gltf_mat.to_cols_array().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "{rel_path}: composed glTF matrix mismatch on '{}' (max_err={max_err})",
            inst.path
        );
    }

    // Verify glTF animations for joints.
    let anims = json["animations"].as_array().expect("glTF animations array missing");
    assert!(!anims.is_empty(), "{rel_path}: expected non-empty glTF animations");
    let channels = anims[0]["channels"].as_array().unwrap();
    let samplers = anims[0]["samplers"].as_array().unwrap();
    assert!(!channels.is_empty(), "{rel_path}: expected non-empty animation channels");
    let mut saw_varying_rot = false;
    for ch in channels {
        let target_path = ch["target"]["path"].as_str().unwrap();
        assert_eq!(target_path, "rotation");
        let target_node = ch["target"]["node"].as_u64().unwrap() as usize;
        assert!(
            nodes[target_node].get("matrix").is_none(),
            "{rel_path}: animated glTF node must use TRS, not matrix"
        );
        let samp = &samplers[ch["sampler"].as_u64().unwrap() as usize];
        let times = read_accessor_f32s(&json, &bin, samp["input"].as_u64().unwrap() as usize);
        let quats = read_accessor_f32s(&json, &bin, samp["output"].as_u64().unwrap() as usize);
        assert!(times.len() >= 2);
        assert_eq!(quats.len(), times.len() * 4);
        for w in times.windows(2) {
            assert!(w[1] > w[0], "{rel_path}: animation keyframe times must be strictly increasing");
        }
        for q in quats.chunks_exact(4) {
            let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "{rel_path}: quaternion not unit length ({norm})");
        }
        if times.len() > 2 {
            let q0 = glam::Quat::from_xyzw(quats[0], quats[1], quats[2], quats[3]);
            let last = quats.len() - 4;
            let q1 = glam::Quat::from_xyzw(quats[last], quats[last + 1], quats[last + 2], quats[last + 3]);
            if (1.0 - q0.dot(q1).abs()) > 1e-4 {
                saw_varying_rot = true;
            }
        }
    }
    if expect_varying_joint {
        assert!(
            saw_varying_rot,
            "{rel_path}: expected time-varying rotation keyframes across animation range"
        );
    }

    // Verify KHR_lights_punctual extension + light nodes.
    let ext_used = json["extensionsUsed"].as_array().unwrap();
    assert!(
        ext_used.iter().any(|v| v == "KHR_lights_punctual"),
        "{rel_path}: missing KHR_lights_punctual in extensionsUsed"
    );
    let punctual_lights = json["extensions"]["KHR_lights_punctual"]["lights"]
        .as_array()
        .unwrap();
    assert!(
        punctual_lights.len() >= 1 + world1.lights.len(),
        "{rel_path}: expected Sun + world.lights in KHR_lights_punctual"
    );
    let light_nodes = nodes
        .iter()
        .filter(|n| {
            n.get("extensions")
                .and_then(|e| e.get("KHR_lights_punctual"))
                .is_some()
        })
        .count();
    assert_eq!(light_nodes, punctual_lights.len());

    // Verify all layered v2 materials exported valid PBR factors.
    for mat in json["materials"].as_array().unwrap() {
        let pbr = &mat["pbrMetallicRoughness"];
        for c in pbr["baseColorFactor"].as_array().unwrap() {
            let v = c.as_f64().unwrap();
            assert!(v.is_finite() && (0.0..=1.0).contains(&v));
        }
        let m = pbr["metallicFactor"].as_f64().unwrap();
        let r = pbr["roughnessFactor"].as_f64().unwrap();
        assert!(m.is_finite() && (0.0..=1.0).contains(&m));
        assert!(r.is_finite() && (0.0..=1.0).contains(&r));
    }

    // --- OpenUSD (.usda) validation ---
    assert!(usda1.starts_with("#usda 1.0"));
    assert!(usda1.contains("upAxis = \"Y\""));
    assert!(usda1.contains("metersPerUnit = 1"));
    assert!(usda1.contains("startTimeCode = 0"));
    assert!(usda1.contains("endTimeCode = "));
    let usda_depth = max_usda_xform_depth(&usda1);
    assert!(
        usda_depth >= 3,
        "{rel_path}: expected nested def Xform depth >= 3 in USDA, got {usda_depth}"
    );
    assert!(
        usda1.contains(".timeSamples = {"),
        "{rel_path}: expected animated joint timeSamples in USDA"
    );
    assert!(
        usda1.contains("def DistantLight \"Sun\""),
        "{rel_path}: expected UsdLux DistantLight in USDA"
    );
    if !world1.lights.is_empty() {
        assert!(
            usda1.contains("def SphereLight "),
            "{rel_path}: expected UsdLux SphereLight for world.lights in USDA"
        );
    }
    assert!(usda1.contains("UsdPreviewSurface"));
}

#[test]
fn test_v2_surveyor_transit_hierarchical_animated_export() {
    verify_v2_example_export("examples/v2_surveyor_transit.studio", true);
}

#[test]
fn test_v2_surveyor_lookdev_hierarchical_animated_export() {
    verify_v2_example_export("examples/v2_surveyor_lookdev.studio", false);
}

