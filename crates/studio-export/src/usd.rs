use std::fmt::Write;
use studio_ir::CompiledWorld;

/// Build a valid OpenUSD ASCII (`.usda`) stage with Y-up, metersPerUnit=1.0,
/// UsdPreviewSurface materials, meshes, lights, and camera.
pub fn build_usda(world: &CompiledWorld) -> String {
    let mut s = String::with_capacity(64 * 1024);
    let end_frame = (world.timeline.duration * world.timeline.fps).max(1.0);
    let _ = writeln!(
        s,
        "#usda 1.0\n(\n    defaultPrim = \"World\"\n    metersPerUnit = 1\n    upAxis = \"Y\"\n    startTimeCode = 0\n    endTimeCode = {end_frame:.0}\n    timeCodesPerSecond = {:.1}\n    doc = \"Exported by spatial-studio (screen: {}, t: {:.3}s, ir: {})\"\n)\n",
        world.timeline.fps, world.screen, world.time, world.ir_hash
    );

    let _ = writeln!(s, "def Xform \"World\" (");
    let _ = writeln!(s, "    kind = \"assembly\"");
    let _ = writeln!(s, ") {{");

    // 1. Materials scope
    let _ = writeln!(s, "    def Scope \"Materials\" {{");
    for (idx, m) in world.materials.iter().enumerate() {
        let mat_prim = sanitize_prim(&format!("mat_{idx}_{}", m.name));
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
            m.base_color[0], m.base_color[1], m.base_color[2]
        );
        let _ = writeln!(s, "                float inputs:roughness = {:.4}", m.rough.clamp(0.04, 1.0));
        let _ = writeln!(s, "                float inputs:metallic = {:.4}", m.metal.clamp(0.0, 1.0));
        let _ = writeln!(s, "                float inputs:clearcoat = {:.4}", m.coat.clamp(0.0, 1.0));
        let _ = writeln!(
            s,
            "                float inputs:clearcoatRoughness = {:.4}",
            m.coat_rough.clamp(0.04, 1.0)
        );
        let opacity = if m.trans > 0.01 {
            (1.0 - m.trans * 0.85).clamp(0.08, 1.0)
        } else {
            m.alpha.clamp(0.0, 1.0)
        };
        let _ = writeln!(s, "                float inputs:opacity = {:.4}", opacity);
        let _ = writeln!(s, "                float inputs:ior = {:.4}", m.ior.clamp(1.0, 2.5));
        if m.emit > 0.001 {
            let _ = writeln!(
                s,
                "                color3f inputs:emissiveColor = ({:.4}, {:.4}, {:.4})",
                m.base_color[0] * m.emit,
                m.base_color[1] * m.emit,
                m.base_color[2] * m.emit
            );
        }
        let _ = writeln!(s, "                token outputs:surface");
        let _ = writeln!(s, "            }}");
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "    }}\n");

    // 2. Lights scope
    let _ = writeln!(s, "    def Scope \"Lights\" {{");
    let _ = writeln!(s, "        def DistantLight \"Sun\" {{");
    let _ = writeln!(s, "            float inputs:intensity = {:.3}", world.sky.sun_strength);
    let _ = writeln!(
        s,
        "            color3f inputs:color = ({:.4}, {:.4}, {:.4})",
        world.sky.sun_color[0], world.sky.sun_color[1], world.sky.sun_color[2]
    );
    let _ = writeln!(s, "        }}");
    for (i, l) in world.lights.iter().enumerate() {
        let _ = writeln!(s, "        def SphereLight \"Light_{i}\" {{");
        let _ = writeln!(s, "            float inputs:intensity = {:.3}", l.power * 20.0);
        let _ = writeln!(s, "            float inputs:radius = {:.4}", l.radius.max(0.02));
        let _ = writeln!(
            s,
            "            color3f inputs:color = ({:.4}, {:.4}, {:.4})",
            l.color[0], l.color[1], l.color[2]
        );
        let _ = writeln!(
            s,
            "            double3 xformOp:translate = ({:.4}, {:.4}, {:.4})",
            l.position[0], l.position[1], l.position[2]
        );
        let _ = writeln!(s, "            uniform token[] xformOpOrder = [\"xformOp:translate\"]");
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "    }}\n");

    // 3. Geometry instances
    let _ = writeln!(s, "    def Scope \"Geometry\" {{");
    for (ii, inst) in world.instances.iter().enumerate() {
        let prim_name = sanitize_prim(&format!("inst_{ii}_{}", inst.path));
        let mat = &world.materials[inst.material_id as usize];
        let mat_prim = sanitize_prim(&format!("mat_{}_{}", inst.material_id, mat.name));
        let mesh = &inst.mesh;

        let _ = writeln!(
            s,
            "        def Mesh \"{prim_name}\" (\n            prepend apiSchemas = [\"MaterialBindingAPI\"]\n        ) {{"
        );
        let _ = writeln!(
            s,
            "            rel material:binding = </World/Materials/{mat_prim}>"
        );
        let _ = writeln!(s, "            uniform token subdivisionScheme = \"none\"");

        // OpenUSD uses row-major transforms (v' = v * M), i.e. transpose of glam column-major Mat4
        let m = inst.matrix.transpose();
        let c0 = m.x_axis;
        let c1 = m.y_axis;
        let c2 = m.z_axis;
        let c3 = m.w_axis;
        let _ = writeln!(
            s,
            "            matrix4d xformOp:transform = ( ({:.6}, {:.6}, {:.6}, {:.6}), ({:.6}, {:.6}, {:.6}, {:.6}), ({:.6}, {:.6}, {:.6}, {:.6}), ({:.6}, {:.6}, {:.6}, {:.6}) )",
            c0.x, c0.y, c0.z, c0.w,
            c1.x, c1.y, c1.z, c1.w,
            c2.x, c2.y, c2.z, c2.w,
            c3.x, c3.y, c3.z, c3.w
        );
        let _ = writeln!(s, "            uniform token[] xformOpOrder = [\"xformOp:transform\"]");

        let tri_count = mesh.indices.len() / 3;
        let _ = write!(s, "            int[] faceVertexCounts = [");
        for t in 0..tri_count {
            if t > 0 {
                s.push_str(", ");
            }
            s.push('3');
        }
        s.push_str("]\n");

        let _ = write!(s, "            int[] faceVertexIndices = [");
        for (k, &idx) in mesh.indices.iter().enumerate() {
            if k > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "{idx}");
        }
        s.push_str("]\n");

        let _ = write!(s, "            point3f[] points = [");
        for (k, v) in mesh.vertices.iter().enumerate() {
            if k > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "({:.5}, {:.5}, {:.5})", v.pos[0], v.pos[1], v.pos[2]);
        }
        s.push_str("]\n");

        let _ = write!(s, "            normal3f[] normals = [");
        for (k, v) in mesh.vertices.iter().enumerate() {
            if k > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "({:.4}, {:.4}, {:.4})", v.normal[0], v.normal[1], v.normal[2]);
        }
        s.push_str("] (\n                interpolation = \"vertex\"\n            )\n");

        let _ = write!(s, "            texCoord2f[] primvars:st = [");
        for (k, v) in mesh.vertices.iter().enumerate() {
            if k > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "({:.4}, {:.4})", v.uv[0], v.uv[1]);
        }
        s.push_str("] (\n                interpolation = \"vertex\"\n            )\n");

        let _ = writeln!(s, "        }}");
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
