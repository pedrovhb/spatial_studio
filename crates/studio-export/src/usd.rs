use glam::{Mat3, Mat4, Quat, Vec3};
use std::collections::BTreeMap;
use std::fmt::Write;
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

fn cardinal_axis_sign(axis: Vec3) -> Option<(usize, f32)> {
    let eps = 1e-4;
    if (axis.x.abs() - 1.0).abs() <= eps && axis.y.abs() <= eps && axis.z.abs() <= eps {
        Some((0, axis.x.signum()))
    } else if axis.x.abs() <= eps && (axis.y.abs() - 1.0).abs() <= eps && axis.z.abs() <= eps {
        Some((1, axis.y.signum()))
    } else if axis.x.abs() <= eps && axis.y.abs() <= eps && (axis.z.abs() - 1.0).abs() <= eps {
        Some((2, axis.z.signum()))
    } else {
        None
    }
}

fn format_timecode(tc: f32) -> String {
    let rounded = tc.round();
    if (tc - rounded).abs() < 1e-3 {
        format!("{:.0}", rounded.max(0.0))
    } else {
        format!("{:.3}", tc.max(0.0))
    }
}

fn write_indent(s: &mut String, depth: usize) {
    for _ in 0..depth {
        s.push_str("    ");
    }
}

fn write_matrix_op(s: &mut String, depth: usize, local_mat: Mat4) {
    // OpenUSD uses row-major transforms (v' = v * M), i.e. transpose of glam column-major Mat4
    let m = local_mat.transpose();
    let c0 = m.x_axis;
    let c1 = m.y_axis;
    let c2 = m.z_axis;
    let c3 = m.w_axis;
    write_indent(s, depth);
    let _ = writeln!(
        s,
        "matrix4d xformOp:transform = ( ({:.6}, {:.6}, {:.6}, {:.6}), ({:.6}, {:.6}, {:.6}, {:.6}), ({:.6}, {:.6}, {:.6}, {:.6}), ({:.6}, {:.6}, {:.6}, {:.6}) )",
        c0.x, c0.y, c0.z, c0.w,
        c1.x, c1.y, c1.z, c1.w,
        c2.x, c2.y, c2.z, c2.w,
        c3.x, c3.y, c3.z, c3.w
    );
    write_indent(s, depth);
    let _ = writeln!(s, "uniform token[] xformOpOrder = [\"xformOp:transform\"]");
}

fn unique_prim_name(used: &mut BTreeMap<String, usize>, raw: &str) -> String {
    let base = sanitize_prim(raw);
    let count = used.entry(base.clone()).or_insert(0);
    let idx = *count;
    *count += 1;
    if idx == 0 {
        base
    } else {
        format!("{base}_{idx}")
    }
}

fn write_mesh_prim(
    s: &mut String,
    depth: usize,
    prim_name: &str,
    inst_idx: usize,
    local_mat: Mat4,
    world: &CompiledWorld,
) {
    let inst = &world.instances[inst_idx];
    let mat = &world.materials[inst.material_id as usize];
    let mat_prim = sanitize_prim(&format!("mat_{}_{}", inst.material_id, mat.name));
    let mesh = &inst.mesh;

    write_indent(s, depth);
    let _ = writeln!(s, "def Mesh \"{prim_name}\" (");
    write_indent(s, depth + 1);
    let _ = writeln!(s, "prepend apiSchemas = [\"MaterialBindingAPI\"]");
    write_indent(s, depth);
    let _ = writeln!(s, ") {{");

    write_indent(s, depth + 1);
    let _ = writeln!(s, "rel material:binding = </World/Materials/{mat_prim}>");
    write_indent(s, depth + 1);
    let _ = writeln!(s, "uniform token subdivisionScheme = \"none\"");

    if !is_near_identity(local_mat, 1e-6) {
        write_matrix_op(s, depth + 1, local_mat);
    }

    let tri_count = mesh.indices.len() / 3;
    write_indent(s, depth + 1);
    let _ = write!(s, "int[] faceVertexCounts = [");
    for t in 0..tri_count {
        if t > 0 {
            s.push_str(", ");
        }
        s.push('3');
    }
    s.push_str("]\n");

    write_indent(s, depth + 1);
    let _ = write!(s, "int[] faceVertexIndices = [");
    for (k, &idx) in mesh.indices.iter().enumerate() {
        if k > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{idx}");
    }
    s.push_str("]\n");

    write_indent(s, depth + 1);
    let _ = write!(s, "point3f[] points = [");
    for (k, v) in mesh.vertices.iter().enumerate() {
        if k > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "({:.5}, {:.5}, {:.5})", v.pos[0], v.pos[1], v.pos[2]);
    }
    s.push_str("]\n");

    write_indent(s, depth + 1);
    let _ = write!(s, "normal3f[] normals = [");
    for (k, v) in mesh.vertices.iter().enumerate() {
        if k > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "({:.4}, {:.4}, {:.4})", v.normal[0], v.normal[1], v.normal[2]);
    }
    s.push_str("] (\n");
    write_indent(s, depth + 2);
    s.push_str("interpolation = \"vertex\"\n");
    write_indent(s, depth + 1);
    s.push_str(")\n");

    write_indent(s, depth + 1);
    let _ = write!(s, "texCoord2f[] primvars:st = [");
    for (k, v) in mesh.vertices.iter().enumerate() {
        if k > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "({:.4}, {:.4})", v.uv[0], v.uv[1]);
    }
    s.push_str("] (\n");
    write_indent(s, depth + 2);
    s.push_str("interpolation = \"vertex\"\n");
    write_indent(s, depth + 1);
    s.push_str(")\n");

    write_indent(s, depth);
    let _ = writeln!(s, "}}");
}

/// Build a valid, byte-deterministic OpenUSD ASCII (`.usda`) stage with Y-up,
/// metersPerUnit=1.0, nested `def Xform` hierarchy mirroring `world.nodes`,
/// deterministic `xformOp:*:timeSamples` for animated joints, `UsdPreviewSurface`
/// materials, and `UsdLux` lights (`DistantLight`, `SphereLight`).
pub fn build_usda(world: &CompiledWorld) -> String {
    let mut s = String::with_capacity(64 * 1024);
    let fps = finite_or(world.timeline.fps, 24.0).clamp(1.0, 60.0);
    let dur = finite_or(world.timeline.duration, 1.0).max(0.1);
    let end_frame = (dur * fps).max(1.0);
    let resp_mode = serde_json::to_string(&world.response.mode)
        .unwrap_or_else(|_| "\"pbr\"".into());

    let _ = writeln!(
        s,
        "#usda 1.0\n(\n    defaultPrim = \"World\"\n    metersPerUnit = 1\n    upAxis = \"Y\"\n    startTimeCode = 0\n    endTimeCode = {end_frame:.0}\n    timeCodesPerSecond = {fps:.1}\n    customLayerData = {{\n        string studioResponseMode = {resp_mode}\n        string studioIrHash = \"{}\"\n    }}\n    doc = \"Exported by spatial-studio (screen: {}, t: {:.3}s, ir: {})\"\n)\n",
        world.ir_hash, world.screen, world.time, world.ir_hash
    );

    let _ = writeln!(s, "def Xform \"World\" (");
    let _ = writeln!(s, "    kind = \"assembly\"");
    let _ = writeln!(s, ") {{");

    // 1. Materials scope
    let _ = writeln!(s, "    def Scope \"Materials\" {{");
    for (idx, m) in world.materials.iter().enumerate() {
        let mat_prim = sanitize_prim(&format!("mat_{idx}_{}", m.name));
        let base_rgb = sanitize_vec3(m.base_color, [0.7, 0.7, 0.7]);
        let rough = finite_or(m.rough, 0.62).clamp(0.04, 1.0);
        let metal = finite_or(m.metal, 0.0).clamp(0.0, 1.0);
        let coat = finite_or(m.coat, 0.0).clamp(0.0, 1.0);
        let coat_rough = finite_or(m.coat_rough, 0.12).clamp(0.04, 1.0);
        let trans = finite_or(m.trans, 0.0).clamp(0.0, 1.0);
        let alpha = finite_or(m.alpha, 1.0).clamp(0.0, 1.0);
        let ior = finite_or(m.ior, 1.5).clamp(1.0, 2.5);

        let _ = writeln!(s, "        def Material \"{mat_prim}\" {{");
        let _ = writeln!(
            s,
            "            token outputs:surface.connect = </World/Materials/{mat_prim}/PreviewSurface.outputs:surface>"
        );
        let _ = writeln!(s, "            def Shader \"PreviewSurface\" {{");
        let _ = writeln!(s, "                uniform token info:id = \"UsdPreviewSurface\"");
        let _ = writeln!(
            s,
            "                color3f inputs:diffuseColor = ({:.4}, {:.4}, {:.4})",
            base_rgb[0].clamp(0.0, 1.0),
            base_rgb[1].clamp(0.0, 1.0),
            base_rgb[2].clamp(0.0, 1.0)
        );
        let _ = writeln!(s, "                float inputs:roughness = {:.4}", rough);
        let _ = writeln!(s, "                float inputs:metallic = {:.4}", metal);
        let _ = writeln!(s, "                float inputs:clearcoat = {:.4}", coat);
        let _ = writeln!(
            s,
            "                float inputs:clearcoatRoughness = {:.4}",
            coat_rough
        );
        let opacity = if trans > 0.01 {
            (1.0 - trans * 0.85).clamp(0.08, 1.0)
        } else {
            alpha
        };
        let _ = writeln!(s, "                float inputs:opacity = {:.4}", opacity);
        let _ = writeln!(s, "                float inputs:ior = {:.4}", ior);

        let emissive_rgb = if let Some(ec) = m.emit_color {
            let e = sanitize_vec3(ec, [0.0, 0.0, 0.0]);
            [e[0].max(0.0), e[1].max(0.0), e[2].max(0.0)]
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
        if emissive_rgb[0].max(emissive_rgb[1]).max(emissive_rgb[2]) > 0.001 {
            let _ = writeln!(
                s,
                "                color3f inputs:emissiveColor = ({:.4}, {:.4}, {:.4})",
                emissive_rgb[0], emissive_rgb[1], emissive_rgb[2]
            );
        }
        let _ = writeln!(s, "                token outputs:surface");
        let _ = writeln!(s, "            }}");
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "    }}\n");

    // 2. UsdLux Lights scope
    let _ = writeln!(s, "    def Scope \"Lights\" {{");
    let sun_strength = finite_or(world.sky.sun_strength, 0.0);
    if sun_strength > 1e-4 {
        let sun_col = sanitize_vec3(world.sky.sun_color, [1.0, 0.95, 0.85]);
        let sun_dir = Vec3::from(sanitize_vec3(world.sky.sun_dir, [0.5, 0.8, 0.4]));
        let q = quat_neg_z_to(-sun_dir);
        let _ = writeln!(s, "        def DistantLight \"Sun\" {{");
        let _ = writeln!(s, "            float inputs:intensity = {:.3}", sun_strength);
        let _ = writeln!(
            s,
            "            color3f inputs:color = ({:.4}, {:.4}, {:.4})",
            sun_col[0].clamp(0.0, 1.0),
            sun_col[1].clamp(0.0, 1.0),
            sun_col[2].clamp(0.0, 1.0)
        );
        let _ = writeln!(
            s,
            "            quatf xformOp:orient = ({:.6}, {:.6}, {:.6}, {:.6})",
            q.w, q.x, q.y, q.z
        );
        let _ = writeln!(s, "            uniform token[] xformOpOrder = [\"xformOp:orient\"]");
        let _ = writeln!(s, "        }}");
    }
    for (i, l) in world.lights.iter().enumerate() {
        let lcol = sanitize_vec3(l.color, [1.0, 1.0, 1.0]);
        let lpos = sanitize_vec3(l.position, [0.0, 1.0, 0.0]);
        let power = finite_or(l.power, 1.0).max(0.0);
        let radius = finite_or(l.radius, 0.5).max(0.02);
        let _ = writeln!(s, "        def SphereLight \"Light_{i}\" {{");
        let _ = writeln!(s, "            float inputs:intensity = {:.3}", power * 20.0);
        let _ = writeln!(s, "            float inputs:radius = {:.4}", radius);
        let _ = writeln!(
            s,
            "            color3f inputs:color = ({:.4}, {:.4}, {:.4})",
            lcol[0].clamp(0.0, 1.0),
            lcol[1].clamp(0.0, 1.0),
            lcol[2].clamp(0.0, 1.0)
        );
        let _ = writeln!(
            s,
            "            double3 xformOp:translate = ({:.4}, {:.4}, {:.4})",
            lpos[0], lpos[1], lpos[2]
        );
        let _ = writeln!(s, "            uniform token[] xformOpOrder = [\"xformOp:translate\"]");
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "    }}\n");

    // 3. Hierarchical Geometry mirroring `world.nodes` with nested `def Xform` and joint `timeSamples`
    let _ = writeln!(s, "    def Scope \"Geometry\" {{");
    if world.nodes.is_empty() {
        let mut used = BTreeMap::new();
        for (ii, inst) in world.instances.iter().enumerate() {
            let pname = unique_prim_name(&mut used, &format!("inst_{ii}_{}", inst.path));
            write_mesh_prim(&mut s, 2, &pname, ii, inst.matrix, world);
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

        #[allow(clippy::too_many_arguments)]
        fn write_xform_subtree(
            s: &mut String,
            u: usize,
            depth: usize,
            parent_eff: Mat4,
            prim_name: &str,
            fps: f32,
            dur: f32,
            world: &CompiledWorld,
            eff_worlds: &[Mat4],
            child_nodes: &[Vec<usize>],
            insts_on_node: &[Vec<usize>],
            active: &[bool],
        ) {
            let nd = &world.nodes[u];
            let my_eff = eff_worlds[u];

            let mut wrapper_open = false;
            let body_depth;
            if let Some(ref j) = nd.joint {
                let axis = Vec3::from(j.axis).normalize_or_zero();
                let rest_rot = if axis.length_squared() > 0.5 {
                    Quat::from_axis_angle(axis, finite_or(j.angle_rad, 0.0)).normalize()
                } else {
                    Quat::IDENTITY
                };
                let eff_zero = my_eff * Mat4::from_quat(rest_rot.inverse());
                let rel_zero = safe_inv(parent_eff) * eff_zero;

                let (j_depth, translate_vec) = if is_pure_translation(rel_zero, 1e-4) {
                    write_indent(s, depth);
                    let _ = writeln!(s, "def Xform \"{prim_name}\" {{");
                    (depth, rel_zero.w_axis.truncate())
                } else {
                    wrapper_open = true;
                    write_indent(s, depth);
                    let _ = writeln!(s, "def Xform \"{prim_name}_frame\" {{");
                    write_matrix_op(s, depth + 1, rel_zero);
                    write_indent(s, depth + 1);
                    let _ = writeln!(s, "def Xform \"{prim_name}\" {{");
                    (depth + 1, Vec3::ZERO)
                };

                let mut op_order: Vec<&'static str> = Vec::new();
                if translate_vec.length_squared() > 1e-12 {
                    write_indent(s, j_depth + 1);
                    let _ = writeln!(
                        s,
                        "double3 xformOp:translate = ({:.6}, {:.6}, {:.6})",
                        translate_vec.x, translate_vec.y, translate_vec.z
                    );
                    op_order.push("\"xformOp:translate\"");
                }

                if axis.length_squared() > 0.5 {
                    let keys = collect_joint_keyframes(j, dur);
                    if let Some((ax_idx, sign)) = cardinal_axis_sign(axis) {
                        write_indent(s, j_depth + 1);
                        let _ = writeln!(s, "float3 xformOp:rotateXYZ.timeSamples = {{");
                        for (k_i, (tk, ang_rad)) in keys.iter().enumerate() {
                            let tc = format_timecode(tk * fps);
                            let deg = ang_rad.to_degrees() * sign;
                            let mut euler = [0.0f32; 3];
                            euler[ax_idx] = deg;
                            write_indent(s, j_depth + 2);
                            let comma = if k_i + 1 < keys.len() { "," } else { "" };
                            let _ = writeln!(
                                s,
                                "{tc}: ({:.4}, {:.4}, {:.4}){comma}",
                                euler[0], euler[1], euler[2]
                            );
                        }
                        write_indent(s, j_depth + 1);
                        let _ = writeln!(s, "}}");
                        op_order.push("\"xformOp:rotateXYZ\"");
                    } else {
                        write_indent(s, j_depth + 1);
                        let _ = writeln!(s, "quatf xformOp:orient.timeSamples = {{");
                        let mut prev_q: Option<Quat> = None;
                        for (k_i, (tk, ang_rad)) in keys.iter().enumerate() {
                            let tc = format_timecode(tk * fps);
                            let mut q = Quat::from_axis_angle(axis, *ang_rad).normalize();
                            if let Some(pq) = prev_q {
                                if pq.dot(q) < 0.0 {
                                    q = -q;
                                }
                            }
                            prev_q = Some(q);
                            write_indent(s, j_depth + 2);
                            let comma = if k_i + 1 < keys.len() { "," } else { "" };
                            let _ = writeln!(
                                s,
                                "{tc}: ({:.6}, {:.6}, {:.6}, {:.6}){comma}",
                                q.w, q.x, q.y, q.z
                            );
                        }
                        write_indent(s, j_depth + 1);
                        let _ = writeln!(s, "}}");
                        op_order.push("\"xformOp:orient\"");
                    }
                }

                if !op_order.is_empty() {
                    write_indent(s, j_depth + 1);
                    let _ = writeln!(s, "uniform token[] xformOpOrder = [{}]", op_order.join(", "));
                }
                body_depth = j_depth + 1;
            } else {
                write_indent(s, depth);
                let _ = writeln!(s, "def Xform \"{prim_name}\" {{");
                let local_mat = safe_inv(parent_eff) * my_eff;
                if !is_near_identity(local_mat, 1e-6) {
                    write_matrix_op(s, depth + 1, local_mat);
                }
                body_depth = depth + 1;
            }

            let mut used_names: BTreeMap<String, usize> = BTreeMap::new();
            for &ii in &insts_on_node[u] {
                let inst = &world.instances[ii];
                let inst_local = safe_inv(my_eff) * inst.matrix;
                let leaf = inst.path.rsplit('/').next().unwrap_or(&inst.path);
                let mname = unique_prim_name(&mut used_names, &format!("mesh_{leaf}"));
                write_mesh_prim(s, body_depth, &mname, ii, inst_local, world);
            }

            for &c in &child_nodes[u] {
                if active[c] {
                    let cname = unique_prim_name(&mut used_names, &world.nodes[c].name);
                    write_xform_subtree(
                        s,
                        c,
                        body_depth,
                        my_eff,
                        &cname,
                        fps,
                        dur,
                        world,
                        eff_worlds,
                        child_nodes,
                        insts_on_node,
                        active,
                    );
                }
            }

            if wrapper_open {
                write_indent(s, depth + 1);
                let _ = writeln!(s, "}}");
            }
            write_indent(s, depth);
            let _ = writeln!(s, "}}");
        }

        let mut root_used: BTreeMap<String, usize> = BTreeMap::new();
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
                    let mname = unique_prim_name(&mut root_used, &format!("inst_{ii}_{}", inst.path));
                    write_mesh_prim(&mut s, 2, &mname, ii, inst.matrix, world);
                }
                for &c in &child_nodes[r] {
                    if active[c] {
                        let cname = unique_prim_name(&mut root_used, &world.nodes[c].name);
                        write_xform_subtree(
                            &mut s,
                            c,
                            2,
                            eff_worlds[r],
                            &cname,
                            fps,
                            dur,
                            world,
                            &eff_worlds,
                            &child_nodes,
                            &insts_on_node,
                            &active,
                        );
                    }
                }
            } else {
                let rname = unique_prim_name(&mut root_used, &nd.name);
                write_xform_subtree(
                    &mut s,
                    r,
                    2,
                    Mat4::IDENTITY,
                    &rname,
                    fps,
                    dur,
                    world,
                    &eff_worlds,
                    &child_nodes,
                    &insts_on_node,
                    &active,
                );
            }
        }
    }
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    s
}

fn sanitize_prim(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 1);
    for (i, ch) in raw.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "Prim".into()
    } else {
        out
    }
}
