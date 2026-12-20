use crate::{ExportError, Result};
use image::{ImageFormat, RgbaImage};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use studio_ir::CompiledWorld;

/// Build a spec-compliant glTF 2.0 binary (`.glb`) buffer from a compiled world.
pub fn build_glb(world: &CompiledWorld) -> Result<Vec<u8>> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();
    let mut extensions_used: BTreeSet<&'static str> = BTreeSet::new();

    let push_view = |bin: &mut Vec<u8>,
                     views: &mut Vec<Value>,
                     bytes: &[u8],
                     target: Option<u32>|
     -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let offset = bin.len();
        bin.extend_from_slice(bytes);
        let mut obj = json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": bytes.len(),
        });
        if let Some(t) = target {
            obj["target"] = json!(t);
        }
        let idx = views.len();
        views.push(obj);
        idx
    };

    // 1. Embed 2D canvas textures as PNG bufferViews
    for tex in &world.textures {
        let img = RgbaImage::from_raw(tex.width, tex.height, tex.rgba.clone())
            .ok_or_else(|| ExportError::Export("invalid RGBA texture buffer".into()))?;
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .map_err(|e| ExportError::Export(format!("PNG encode failed: {e}")))?;
        let bv = push_view(&mut bin, &mut buffer_views, &png_bytes, None);
        let img_idx = images.len();
        images.push(json!({
            "bufferView": bv,
            "mimeType": "image/png",
            "name": tex.name,
        }));
        textures.push(json!({
            "source": img_idx,
            "sampler": 0,
        }));
    }

    // 2. Pack unique meshes (position, normal, texcoord_0, indices)
    struct MeshAccessors {
        pos: usize,
        norm: usize,
        uv: usize,
        idx: usize,
    }
    let mut mesh_acc: Vec<MeshAccessors> = Vec::with_capacity(world.meshes.len());
    for mesh in &world.meshes {
        let mut pos_bytes = Vec::with_capacity(mesh.vertices.len() * 12);
        let mut norm_bytes = Vec::with_capacity(mesh.vertices.len() * 12);
        let mut uv_bytes = Vec::with_capacity(mesh.vertices.len() * 8);
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for v in &mesh.vertices {
            for k in 0..3 {
                min_p[k] = min_p[k].min(v.pos[k]);
                max_p[k] = max_p[k].max(v.pos[k]);
            }
            pos_bytes.extend_from_slice(bytemuck::bytes_of(&v.pos));
            norm_bytes.extend_from_slice(bytemuck::bytes_of(&v.normal));
            uv_bytes.extend_from_slice(bytemuck::bytes_of(&v.uv));
        }
        if mesh.vertices.is_empty() {
            min_p = [0.0; 3];
            max_p = [0.0; 3];
        }
        let idx_bytes: &[u8] = bytemuck::cast_slice(&mesh.indices);

        let bv_pos = push_view(&mut bin, &mut buffer_views, &pos_bytes, Some(34962));
        let bv_norm = push_view(&mut bin, &mut buffer_views, &norm_bytes, Some(34962));
        let bv_uv = push_view(&mut bin, &mut buffer_views, &uv_bytes, Some(34962));
        let bv_idx = push_view(&mut bin, &mut buffer_views, idx_bytes, Some(34963));

        let acc_pos = accessors.len();
        accessors.push(json!({
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": mesh.vertices.len(),
            "type": "VEC3",
            "min": min_p,
            "max": max_p,
        }));
        let acc_norm = accessors.len();
        accessors.push(json!({
            "bufferView": bv_norm,
            "componentType": 5126,
            "count": mesh.vertices.len(),
            "type": "VEC3",
        }));
        let acc_uv = accessors.len();
        accessors.push(json!({
            "bufferView": bv_uv,
            "componentType": 5126,
            "count": mesh.vertices.len(),
            "type": "VEC2",
        }));
        let acc_idx = accessors.len();
        accessors.push(json!({
            "bufferView": bv_idx,
            "componentType": 5125,
            "count": mesh.indices.len(),
            "type": "SCALAR",
        }));
        mesh_acc.push(MeshAccessors {
            pos: acc_pos,
            norm: acc_norm,
            uv: acc_uv,
            idx: acc_idx,
        });
    }

    // 3. Materials
    let mut gltf_materials: Vec<Value> = Vec::with_capacity(world.materials.len());
    for m in &world.materials {
        let mut pbr = json!({
            "baseColorFactor": [m.base_color[0], m.base_color[1], m.base_color[2], m.alpha],
            "metallicFactor": m.metal.clamp(0.0, 1.0),
            "roughnessFactor": m.rough.clamp(0.04, 1.0),
        });
        if let Some(tid) = m.primary_tex {
            if (tid as usize) < textures.len() {
                pbr["baseColorTexture"] = json!({ "index": tid });
            }
        }
        let mut mat = json!({
            "name": m.name,
            "pbrMetallicRoughness": pbr,
            "doubleSided": true,
        });
        if m.emit > 0.001 {
            let e = [
                (m.base_color[0] * m.emit).min(1.0),
                (m.base_color[1] * m.emit).min(1.0),
                (m.base_color[2] * m.emit).min(1.0),
            ];
            mat["emissiveFactor"] = json!(e);
        }
        if m.alpha < 0.999 {
            mat["alphaMode"] = json!("BLEND");
        } else if m.alpha_cut > 0.01 {
            mat["alphaMode"] = json!("MASK");
            mat["alphaCutoff"] = json!(m.alpha_cut);
        }

        let mut exts = serde_json::Map::new();
        if m.coat > 0.01 {
            extensions_used.insert("KHR_materials_clearcoat");
            exts.insert(
                "KHR_materials_clearcoat".into(),
                json!({
                    "clearcoatFactor": m.coat.clamp(0.0, 1.0),
                    "clearcoatRoughnessFactor": m.coat_rough.clamp(0.04, 1.0),
                }),
            );
        }
        if m.trans > 0.01 {
            extensions_used.insert("KHR_materials_transmission");
            exts.insert(
                "KHR_materials_transmission".into(),
                json!({ "transmissionFactor": m.trans.clamp(0.0, 1.0) }),
            );
            extensions_used.insert("KHR_materials_ior");
            exts.insert("KHR_materials_ior".into(), json!({ "ior": m.ior.clamp(1.0, 2.5) }));
        }
        if !exts.is_empty() {
            mat["extensions"] = Value::Object(exts);
        }
        gltf_materials.push(mat);
    }

    // 4. Deduplicate (mesh_id, material_id) pairs into glTF meshes and emit instanced nodes
    let mut pair_to_gltf_mesh: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut gltf_meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut root_children: Vec<usize> = Vec::new();

    for inst in &world.instances {
        let key = (inst.mesh_id, inst.material_id);
        let gmesh = *pair_to_gltf_mesh.entry(key).or_insert_with(|| {
            let acc = &mesh_acc[inst.mesh_id as usize];
            let idx = gltf_meshes.len();
            gltf_meshes.push(json!({
                "primitives": [{
                    "attributes": {
                        "POSITION": acc.pos,
                        "NORMAL": acc.norm,
                        "TEXCOORD_0": acc.uv,
                    },
                    "indices": acc.idx,
                    "material": inst.material_id,
                    "mode": 4,
                }]
            }));
            idx
        });
        let cols: [f32; 16] = inst.matrix.to_cols_array();
        let node_idx = nodes.len();
        nodes.push(json!({
            "name": inst.path,
            "mesh": gmesh,
            "matrix": cols,
        }));
        root_children.push(node_idx);
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let mut gltf = json!({
        "asset": {
            "version": "2.0",
            "generator": "spatial-studio 0.1.0",
            "extras": {
                "screen": world.screen,
                "time": world.time,
                "ir_hash": world.ir_hash,
            }
        },
        "scene": 0,
        "scenes": [{
            "name": world.screen,
            "nodes": root_children,
        }],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }],
    });
    if !images.is_empty() {
        gltf["images"] = json!(images);
        gltf["textures"] = json!(textures);
        gltf["samplers"] = json!([{
            "magFilter": 9729,
            "minFilter": 9987,
            "wrapS": 10497,
            "wrapT": 10497,
        }]);
    }
    if !extensions_used.is_empty() {
        gltf["extensionsUsed"] = json!(extensions_used.into_iter().collect::<Vec<_>>());
    }

    let mut json_bytes = serde_json::to_vec(&gltf)
        .map_err(|e| ExportError::Export(format!("glTF JSON serialize failed: {e}")))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    // GLB header: magic "glTF", version 2, total length
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    // BIN chunk
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}
