use crate::{ExportError, Result};
use glam::{Mat3, Mat4, Quat, Vec3};
use image::{ImageFormat, RgbaImage};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use studio_ir::{CompiledWorld, JointSpec};

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[inline]
fn sanitize_vec3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    [
        finite_or(v[0], fallback[0]),
        finite_or(v[1], fallback[1]),
        finite_or(v[2], fallback[2]),
    ]
}

#[inline]
fn safe_inv(m: Mat4) -> Mat4 {
    if Mat3::from_mat4(m).determinant().abs() > 1e-12 {
        m.inverse()
    } else {
        Mat4::IDENTITY
    }
}

#[inline]
fn is_near_identity(m: Mat4, eps: f32) -> bool {
    let a = m.to_cols_array();
    let id = Mat4::IDENTITY.to_cols_array();
    a.iter().zip(id.iter()).all(|(x, y)| (x - y).abs() <= eps)
}

#[inline]
fn is_pure_translation(m: Mat4, eps: f32) -> bool {
    let c = m.to_cols_array();
    let linear_id = [
        (c[0], 1.0),
        (c[1], 0.0),
        (c[2], 0.0),
        (c[3], 0.0),
        (c[4], 0.0),
        (c[5], 1.0),
        (c[6], 0.0),
        (c[7], 0.0),
        (c[8], 0.0),
        (c[9], 0.0),
        (c[10], 1.0),
        (c[11], 0.0),
        (c[15], 1.0),
    ];
    linear_id.iter().all(|(x, y)| (x - y).abs() <= eps)
}

#[inline]
fn quat_neg_z_to(dir: Vec3) -> Quat {
    let d = dir.normalize_or_zero();
    if d.length_squared() < 1e-8 {
        return Quat::IDENTITY;
    }
    let from = Vec3::NEG_Z;
    let dot = from.dot(d);
    if dot > 0.99999 {
        Quat::IDENTITY
    } else if dot < -0.99999 {
        Quat::from_axis_angle(Vec3::Y, std::f32::consts::PI)
    } else {
        Quat::from_rotation_arc(from, d).normalize()
    }
}

fn push_view(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    bytes: &[u8],
    target: Option<u32>,
) -> usize {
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
}

fn compute_node_effective_worlds(world: &CompiledWorld) -> Vec<Mat4> {
    world
        .nodes
        .iter()
        .map(|node| {
            if let Some(ref j) = node.joint {
                if j.local_frame {
                    node.world_matrix
                } else {
                    node.world_matrix * Mat4::from_translation(Vec3::from(j.pivot))
                }
            } else {
                node.world_matrix
            }
        })
        .collect()
}

fn collect_joint_keyframes(j: &JointSpec, duration: f32) -> Vec<(f32, f32)> {
    let dur = finite_or(duration, 1.0).max(0.1);
    let mut out: Vec<(f32, f32)> = Vec::new();
    if j.keyframes.len() >= 2 {
        for &(t, a) in &j.keyframes {
            if t.is_finite() && a.is_finite() {
                let t_clamped = t.max(0.0);
                if let Some(&(prev_t, _)) = out.last() {
                    if t_clamped > prev_t + 1e-6 {
                        out.push((t_clamped, a));
                    }
                } else {
                    out.push((t_clamped, a));
                }
            }
        }
    }
    if out.len() < 2 {
        let ang = finite_or(j.angle_rad, 0.0);
        out = vec![(0.0, ang), (dur, ang)];
    }
    out
}

/// Build a spec-compliant, byte-deterministic glTF 2.0 binary (`.glb`) buffer
/// from a compiled world, preserving `TransformNode` hierarchy, animated joint
/// keyframes, layered PBR material factors, and `KHR_lights_punctual` lighting.
pub fn build_glb(world: &CompiledWorld) -> Result<Vec<u8>> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();
    let mut extensions_used: BTreeSet<&'static str> = BTreeSet::new();

    // 1. Embed 2D canvas textures as deterministic PNG bufferViews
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

    // 3. Materials (including v2 layered PBR factors, clearcoat, transmission, IOR, emissive)
    let mut gltf_materials: Vec<Value> = Vec::with_capacity(world.materials.len());
    for m in &world.materials {
        let base_rgb = sanitize_vec3(m.base_color, [0.7, 0.7, 0.7]);
        let alpha = finite_or(m.alpha, 1.0).clamp(0.0, 1.0);
        let metal = finite_or(m.metal, 0.0).clamp(0.0, 1.0);
        let rough = finite_or(m.rough, 0.62).clamp(0.04, 1.0);
        let coat = finite_or(m.coat, 0.0).clamp(0.0, 1.0);
        let coat_rough = finite_or(m.coat_rough, 0.12).clamp(0.04, 1.0);
        let trans = finite_or(m.trans, 0.0).clamp(0.0, 1.0);
        let ior = finite_or(m.ior, 1.5).clamp(1.0, 2.5);
        let alpha_cut = finite_or(m.alpha_cut, 0.0).clamp(0.0, 1.0);

        let mut pbr = json!({
            "baseColorFactor": [
                base_rgb[0].clamp(0.0, 1.0),
                base_rgb[1].clamp(0.0, 1.0),
                base_rgb[2].clamp(0.0, 1.0),
                alpha
            ],
            "metallicFactor": metal,
            "roughnessFactor": rough,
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

        let mut exts = serde_json::Map::new();
        let emissive_rgb = if let Some(ec) = m.emit_color {
            let s = sanitize_vec3(ec, [0.0, 0.0, 0.0]);
            [s[0].max(0.0), s[1].max(0.0), s[2].max(0.0)]
        } else {
            let e = finite_or(m.emit, 0.0).max(0.0);
            if e > 0.001 {
                [
                    (base_rgb[0] * e).max(0.0),
                    (base_rgb[1] * e).max(0.0),
                    (base_rgb[2] * e).max(0.0),
                ]
            } else {
                [0.0, 0.0, 0.0]
            }
        };
        let max_emit = emissive_rgb[0].max(emissive_rgb[1]).max(emissive_rgb[2]);
        if max_emit > 0.001 {
            if max_emit > 1.0 {
                let inv_e = 1.0 / max_emit;
                mat["emissiveFactor"] = json!([
                    emissive_rgb[0] * inv_e,
                    emissive_rgb[1] * inv_e,
                    emissive_rgb[2] * inv_e,
                ]);
                extensions_used.insert("KHR_materials_emissive_strength");
                exts.insert(
                    "KHR_materials_emissive_strength".into(),
                    json!({ "emissiveStrength": max_emit }),
                );
            } else {
                mat["emissiveFactor"] = json!(emissive_rgb);
            }
        }

        if alpha < 0.999 {
            mat["alphaMode"] = json!("BLEND");
        } else if alpha_cut > 0.01 || m.has_alpha_cut {
            mat["alphaMode"] = json!("MASK");
            mat["alphaCutoff"] = json!(if alpha_cut > 0.01 { alpha_cut } else { 0.5 });
        }

        if coat > 0.01 {
            extensions_used.insert("KHR_materials_clearcoat");
            exts.insert(
                "KHR_materials_clearcoat".into(),
                json!({
                    "clearcoatFactor": coat,
                    "clearcoatRoughnessFactor": coat_rough,
                }),
            );
        }
        if trans > 0.01 {
            extensions_used.insert("KHR_materials_transmission");
            exts.insert(
                "KHR_materials_transmission".into(),
                json!({ "transmissionFactor": trans }),
            );
            extensions_used.insert("KHR_materials_ior");
            exts.insert("KHR_materials_ior".into(), json!({ "ior": ior }));
        }
        if !exts.is_empty() {
            mat["extensions"] = Value::Object(exts);
        }
        if !m.wgsl_body.is_empty() {
            mat["extras"] = json!({
                "studio_v2_material": {
                    "procedural": true,
                    "param_slot_count": m.param_slots.len(),
                    "content_hash": m.content_hash,
                }
            });
        }
        gltf_materials.push(mat);
    }

    // 4. Deduplicate (mesh_id, material_id) pairs into glTF meshes
    let mut pair_to_gltf_mesh: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut gltf_meshes: Vec<Value> = Vec::new();
    let mut inst_gltf_mesh: Vec<usize> = Vec::with_capacity(world.instances.len());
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
        inst_gltf_mesh.push(gmesh);
    }

    // 5. Build true parent-child glTF node hierarchy from `world.nodes`
    let mut nodes: Vec<Value> = Vec::new();
    let mut root_children: Vec<usize> = Vec::new();
    // Track (gltf_node_index, &JointSpec) for animated joint channel emission
    let mut animated_joints: Vec<(usize, &JointSpec)> = Vec::new();

    if world.nodes.is_empty() {
        for (ii, inst) in world.instances.iter().enumerate() {
            let node_idx = nodes.len();
            let mut obj = json!({
                "name": inst.path,
                "mesh": inst_gltf_mesh[ii],
            });
            if !is_near_identity(inst.matrix, 1e-6) {
                obj["matrix"] = json!(inst.matrix.to_cols_array());
            }
            nodes.push(obj);
            root_children.push(node_idx);
        }
    } else {
        let n_nodes = world.nodes.len();
        let eff_worlds = compute_node_effective_worlds(world);
        let mut child_nodes: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
        let mut root_ir_nodes: Vec<usize> = Vec::new();
        for (i, nd) in world.nodes.iter().enumerate() {
            if let Some(p) = nd.parent {
                if p < n_nodes && p != i {
                    child_nodes[p].push(i);
                } else {
                    root_ir_nodes.push(i);
                }
            } else {
                root_ir_nodes.push(i);
            }
        }
        let mut insts_on_node: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
        for (ii, inst) in world.instances.iter().enumerate() {
            let nid = if inst.node_id < n_nodes { inst.node_id } else { 0 };
            insts_on_node[nid].push(ii);
        }

        // Mark nodes that contribute geometry, joints, or active descendants
        let mut active = vec![false; n_nodes];
        fn mark_active(
            u: usize,
            world: &CompiledWorld,
            child_nodes: &[Vec<usize>],
            insts_on_node: &[Vec<usize>],
            active: &mut [bool],
        ) -> bool {
            let mut has = world.nodes[u].joint.is_some() || !insts_on_node[u].is_empty();
            for &c in &child_nodes[u] {
                if mark_active(c, world, child_nodes, insts_on_node, active) {
                    has = true;
                }
            }
            active[u] = has;
            has
        }
        for &r in &root_ir_nodes {
            mark_active(r, world, &child_nodes, &insts_on_node, &mut active);
        }

        // Recursive deterministic DFS builder emitting glTF nodes with `children` arrays
        #[allow(clippy::too_many_arguments)]
        fn emit_subtree<'a>(
            u: usize,
            parent_eff: Mat4,
            world: &'a CompiledWorld,
            eff_worlds: &[Mat4],
            child_nodes: &[Vec<usize>],
            insts_on_node: &[Vec<usize>],
            inst_gltf_mesh: &[usize],
            active: &[bool],
            nodes: &mut Vec<Value>,
            animated_joints: &mut Vec<(usize, &'a JointSpec)>,
        ) -> usize {
            let nd = &world.nodes[u];
            let my_eff = eff_worlds[u];

            // Determine whether this node can directly hold a single coincident mesh instance
            let single_coincident_inst = if nd.joint.is_none() && insts_on_node[u].len() == 1 {
                let ii = insts_on_node[u][0];
                let inst_local = safe_inv(my_eff) * world.instances[ii].matrix;
                if is_near_identity(inst_local, 1e-5) {
                    Some(ii)
                } else {
                    None
                }
            } else {
                None
            };

            let (top_idx, container_idx) = if let Some(ref j) = nd.joint {
                let axis = Vec3::from(j.axis).normalize_or_zero();
                let rest_rot = if axis.length_squared() > 0.5 {
                    Quat::from_axis_angle(axis, finite_or(j.angle_rad, 0.0)).normalize()
                } else {
                    Quat::IDENTITY
                };
                let eff_zero = my_eff * Mat4::from_quat(rest_rot.inverse());
                let rel_zero = safe_inv(parent_eff) * eff_zero;
                if is_pure_translation(rel_zero, 1e-4) {
                    let t = rel_zero.w_axis.truncate();
                    let j_idx = nodes.len();
                    let mut obj = json!({
                        "name": nd.name,
                        "rotation": [rest_rot.x, rest_rot.y, rest_rot.z, rest_rot.w],
                    });
                    if t.length_squared() > 1e-12 {
                        obj["translation"] = json!([t.x, t.y, t.z]);
                    }
                    nodes.push(obj);
                    if axis.length_squared() > 0.5 {
                        animated_joints.push((j_idx, j));
                    }
                    (j_idx, j_idx)
                } else {
                    let wrap_idx = nodes.len();
                    nodes.push(json!({
                        "name": format!("{}_frame", nd.name),
                        "matrix": rel_zero.to_cols_array(),
                    }));
                    let j_idx = nodes.len();
                    nodes.push(json!({
                        "name": nd.name,
                        "rotation": [rest_rot.x, rest_rot.y, rest_rot.z, rest_rot.w],
                    }));
                    nodes[wrap_idx]["children"] = json!([j_idx]);
                    if axis.length_squared() > 0.5 {
                        animated_joints.push((j_idx, j));
                    }
                    (wrap_idx, j_idx)
                }
            } else {
                let local_mat = safe_inv(parent_eff) * my_eff;
                let idx = nodes.len();
                let mut obj = json!({ "name": nd.name });
                if let Some(ii) = single_coincident_inst {
                    obj["mesh"] = json!(inst_gltf_mesh[ii]);
                    obj["extras"] = json!({ "instance_path": world.instances[ii].path });
                }
                if !is_near_identity(local_mat, 1e-6) {
                    obj["matrix"] = json!(local_mat.to_cols_array());
                }
                nodes.push(obj);
                (idx, idx)
            };

            let mut my_children: Vec<usize> = Vec::new();
            // Emit non-coincident instances attached to this node
            if single_coincident_inst.is_none() {
                for &ii in &insts_on_node[u] {
                    let inst = &world.instances[ii];
                    let inst_local = safe_inv(my_eff) * inst.matrix;
                    let inst_idx = nodes.len();
                    let mut iobj = json!({
                        "name": inst.path,
                        "mesh": inst_gltf_mesh[ii],
                        "extras": { "instance_path": inst.path },
                    });
                    if !is_near_identity(inst_local, 1e-6) {
                        iobj["matrix"] = json!(inst_local.to_cols_array());
                    }
                    nodes.push(iobj);
                    my_children.push(inst_idx);
                }
            }

            // Emit active child TransformNodes recursively
            for &c in &child_nodes[u] {
                if active[c] {
                    let c_idx = emit_subtree(
                        c,
                        my_eff,
                        world,
                        eff_worlds,
                        child_nodes,
                        insts_on_node,
                        inst_gltf_mesh,
                        active,
                        nodes,
                        animated_joints,
                    );
                    my_children.push(c_idx);
                }
            }

            if !my_children.is_empty() {
                nodes[container_idx]["children"] = json!(my_children);
            }
            top_idx
        }

        for &r in &root_ir_nodes {
            if !active[r] {
                continue;
            }
            let nd = &world.nodes[r];
            let elide_synthetic_root = r == 0
                && nd.name == "root"
                && nd.joint.is_none()
                && is_near_identity(eff_worlds[r], 1e-6);
            if elide_synthetic_root {
                for &ii in &insts_on_node[r] {
                    let inst = &world.instances[ii];
                    let inst_idx = nodes.len();
                    let mut iobj = json!({
                        "name": inst.path,
                        "mesh": inst_gltf_mesh[ii],
                        "extras": { "instance_path": inst.path },
                    });
                    if !is_near_identity(inst.matrix, 1e-6) {
                        iobj["matrix"] = json!(inst.matrix.to_cols_array());
                    }
                    nodes.push(iobj);
                    root_children.push(inst_idx);
                }
                for &c in &child_nodes[r] {
                    if active[c] {
                        let c_idx = emit_subtree(
                            c,
                            eff_worlds[r],
                            world,
                            &eff_worlds,
                            &child_nodes,
                            &insts_on_node,
                            &inst_gltf_mesh,
                            &active,
                            &mut nodes,
                            &mut animated_joints,
                        );
                        root_children.push(c_idx);
                    }
                }
            } else {
                let r_idx = emit_subtree(
                    r,
                    Mat4::IDENTITY,
                    world,
                    &eff_worlds,
                    &child_nodes,
                    &insts_on_node,
                    &inst_gltf_mesh,
                    &active,
                    &mut nodes,
                    &mut animated_joints,
                );
                root_children.push(r_idx);
            }
        }
    }

    // 6. Emit `KHR_lights_punctual` for Sun directional light + world/rig point lights
    let mut punctual_lights: Vec<Value> = Vec::new();
    let sun_strength = finite_or(world.sky.sun_strength, 0.0);
    if sun_strength > 1e-4 {
        let sun_col = sanitize_vec3(world.sky.sun_color, [1.0, 0.95, 0.85]);
        let sun_dir = Vec3::from(sanitize_vec3(world.sky.sun_dir, [0.5, 0.8, 0.4]));
        let light_idx = punctual_lights.len();
        punctual_lights.push(json!({
            "name": "Sun",
            "type": "directional",
            "color": [
                sun_col[0].clamp(0.0, 1.0),
                sun_col[1].clamp(0.0, 1.0),
                sun_col[2].clamp(0.0, 1.0),
            ],
            "intensity": sun_strength,
        }));
        let q = quat_neg_z_to(-sun_dir);
        let lnode_idx = nodes.len();
        nodes.push(json!({
            "name": "Sun",
            "rotation": [q.x, q.y, q.z, q.w],
            "extensions": {
                "KHR_lights_punctual": { "light": light_idx }
            }
        }));
        root_children.push(lnode_idx);
    }
    for (i, l) in world.lights.iter().enumerate() {
        let lcol = sanitize_vec3(l.color, [1.0, 1.0, 1.0]);
        let lpos = sanitize_vec3(l.position, [0.0, 1.0, 0.0]);
        let power = finite_or(l.power, 1.0).max(0.0);
        let radius = finite_or(l.radius, 1.0).max(0.05);
        let light_idx = punctual_lights.len();
        punctual_lights.push(json!({
            "name": format!("Light_{i}"),
            "type": "point",
            "color": [
                lcol[0].clamp(0.0, 1.0),
                lcol[1].clamp(0.0, 1.0),
                lcol[2].clamp(0.0, 1.0),
            ],
            "intensity": power * 10.0,
            "range": radius,
        }));
        let lnode_idx = nodes.len();
        nodes.push(json!({
            "name": format!("Light_{i}"),
            "translation": lpos,
            "extensions": {
                "KHR_lights_punctual": { "light": light_idx }
            }
        }));
        root_children.push(lnode_idx);
    }

    // 7. Emit glTF 2.0 `animations` for animated/articulated joint nodes
    let mut anim_channels: Vec<Value> = Vec::new();
    let mut anim_samplers: Vec<Value> = Vec::new();
    for (gltf_node_idx, jspec) in animated_joints {
        let axis = Vec3::from(jspec.axis).normalize_or_zero();
        if axis.length_squared() <= 0.5 {
            continue;
        }
        let keys = collect_joint_keyframes(jspec, world.timeline.duration);
        let mut times: Vec<f32> = Vec::with_capacity(keys.len());
        let mut quats: Vec<[f32; 4]> = Vec::with_capacity(keys.len());
        let mut prev_q: Option<Quat> = None;
        for (tk, ang_rad) in keys {
            let mut q = Quat::from_axis_angle(axis, ang_rad).normalize();
            if let Some(pq) = prev_q {
                if pq.dot(q) < 0.0 {
                    q = -q;
                }
            }
            prev_q = Some(q);
            times.push(tk);
            quats.push([q.x, q.y, q.z, q.w]);
        }
        if times.len() < 2 {
            continue;
        }
        let t_min = times[0];
        let t_max = *times.last().unwrap();
        let bv_time = push_view(&mut bin, &mut buffer_views, bytemuck::cast_slice(&times), None);
        let bv_rot = push_view(&mut bin, &mut buffer_views, bytemuck::cast_slice(&quats), None);

        let acc_time = accessors.len();
        accessors.push(json!({
            "bufferView": bv_time,
            "componentType": 5126,
            "count": times.len(),
            "type": "SCALAR",
            "min": [t_min],
            "max": [t_max],
        }));
        let acc_rot = accessors.len();
        accessors.push(json!({
            "bufferView": bv_rot,
            "componentType": 5126,
            "count": quats.len(),
            "type": "VEC4",
        }));

        let sampler_idx = anim_samplers.len();
        anim_samplers.push(json!({
            "input": acc_time,
            "output": acc_rot,
            "interpolation": "LINEAR",
        }));
        anim_channels.push(json!({
            "sampler": sampler_idx,
            "target": {
                "node": gltf_node_idx,
                "path": "rotation",
            }
        }));
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let mut gltf = json!({
        "asset": {
            "version": "2.0",
            "generator": "spatial-studio 0.2.0",
            "extras": {
                "screen": world.screen,
                "time": world.time,
                "ir_hash": world.ir_hash,
                "studio_v2_response": world.response,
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

    if !anim_channels.is_empty() {
        gltf["animations"] = json!([{
            "name": format!("{}_joints", world.screen),
            "channels": anim_channels,
            "samplers": anim_samplers,
        }]);
    }
    if !punctual_lights.is_empty() {
        extensions_used.insert("KHR_lights_punctual");
        gltf["extensions"] = json!({
            "KHR_lights_punctual": {
                "lights": punctual_lights,
            }
        });
    }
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
