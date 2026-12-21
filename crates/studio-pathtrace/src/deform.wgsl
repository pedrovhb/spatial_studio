// GPU compute vertex-deformation prepass for studio-pathtrace (B11 parity with studio.wgsl::vsMain).
// Concatenated after `studio_render::COMMON_WGSL` by studio-pathtrace/src/lib.rs.

struct DeformFrame {
    eye: vec4f,
    camRight: vec4f,
    camUp: vec4f,
    texLinearMask: vec4u,
    timeParams: vec4f, // x = world.time, y = vertex_count, z = 0, w = 0
}

struct DeformVertIn {
    pos_ao: vec4f,   // xyz = local pos, w = ao
    nrm_curv: vec4f, // xyz = local normal, w = curv
    uv_inst: vec4f,  // xy = uv, z = bitcast<f32>(deform_inst_idx), w = 0
}

struct DeformInst {
    m0: vec4f,
    m1: vec4f,
    m2: vec4f,
    mat_meta: vec4u, // x = mat_id, y = mesh_id, z = 0, w = 0
}

struct DeformVertOut {
    world_pos: vec4f,
    world_nrm: vec4f,
}

// 6 storage buffers (<= 8 WebGPU default limit)
@group(0) @binding(0) var<uniform> frame: DeformFrame;
@group(0) @binding(1) var<storage, read> deform_in: array<DeformVertIn>;
@group(0) @binding(2) var<storage, read> deform_insts: array<DeformInst>;
@group(0) @binding(3) var<storage, read> materials: array<MaterialUniform>;
@group(0) @binding(4) var<storage, read> mat_params: array<vec4f>;
@group(0) @binding(5) var<storage, read> mesh_stats: array<MeshSurfaceStats>;
@group(0) @binding(6) var<storage, read_write> deform_out: array<DeformVertOut>;
@group(0) @binding(7) var texArray: texture_2d_array<f32>;
@group(0) @binding(8) var texSampler: sampler;

fn isTexLinear(layer: u32) -> bool {
    let word = layer >> 5u;
    let bit = 1u << (layer & 31u);
    if (word == 0u) { return (frame.texLinearMask.x & bit) != 0u; }
    if (word == 1u) { return (frame.texLinearMask.y & bit) != 0u; }
    if (word == 2u) { return (frame.texLinearMask.z & bit) != 0u; }
    if (word == 3u) { return (frame.texLinearMask.w & bit) != 0u; }
    return false;
}

fn sampleTex(layer: u32, uv: vec2f) -> vec4f {
    let raw = textureSampleLevel(texArray, texSampler, fract(uv), i32(layer), 0.0);
    if (isTexLinear(layer)) { return raw; }
    return vec4f(srgbToLinear(raw.rgb), raw.a);
}

fn sampleTexClamp(layer: u32, uv: vec2f) -> vec4f {
    let raw = textureSampleLevel(texArray, texSampler, clamp(uv, vec2f(0.001), vec2f(0.999)), i32(layer), 0.0);
    if (isTexLinear(layer)) { return raw; }
    return vec4f(srgbToLinear(raw.rgb), raw.a);
}

fn sampleMatcap(layer: u32, world_n: vec3f, rad: f32) -> vec3f {
    let vx = dot(world_n, frame.camRight.xyz);
    let vy = dot(world_n, frame.camUp.xyz);
    let xy = vec2f(vx, vy);
    let r = length(xy);
    let clamped = select(xy, xy * (0.98 / max(r, 1e-5)), r > 0.98);
    let uv = vec2f(0.5 + clamped.x * rad, 0.5 - clamped.y * rad);
    return sampleTexClamp(layer, uv).rgb;
}

fn evalDeform(
    mat_id: u32,
    mesh_id: u32,
    in_local: vec3f,
    in_world: vec3f,
    in_normal: vec3f,
    in_uv: vec2f,
    in_ao: f32,
    in_curv: f32
) -> vec4f {
    let st = mesh_stats[mesh_id];
    let in_edge = computeEdge(in_curv, st);
    let in_cavity = computeCavity(in_ao, in_curv, st);
    let p_base = materials[mat_id].paramMeta.x;
    var d_out = vec3f(0.0);
    var is_active = 0.0;
    switch mat_id {
        // DEFORM_CASES
        default: {}
    }
    return vec4f(sanitize3(d_out), is_active);
}

@compute @workgroup_size(64, 1, 1)
fn main_deform(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = u32(round(frame.timeParams.y));
    if (idx >= total) { return; }

    let vin = deform_in[idx];
    let di_idx = bitcast<u32>(vin.uv_inst.z);
    let inst = deform_insts[di_idx];
    let mat_id = inst.mat_meta.x;
    let mesh_id = inst.mat_meta.y;

    let pos = vin.pos_ao.xyz;
    let ao = vin.pos_ao.w;
    let nrm = vin.nrm_curv.xyz;
    let curv = vin.nrm_curv.w;
    let uv = vin.uv_inst.xy;

    let m3 = mat3x3f(inst.m0.xyz, inst.m1.xyz, inst.m2.xyz);
    var w = m3 * pos + vec3f(inst.m0.w, inst.m1.w, inst.m2.w);
    let cofactors = mat3x3f(
        cross(inst.m1.xyz, inst.m2.xyz),
        cross(inst.m2.xyz, inst.m0.xyz),
        cross(inst.m0.xyz, inst.m1.xyz)
    );
    var n = safeNorm3(cofactors * nrm);

    let d0 = evalDeform(mat_id, mesh_id, pos, w, n, uv, ao, curv);
    if (d0.w > 0.5) {
        let p0 = w + d0.xyz;
        let ln = safeNorm3(nrm);
        let lup = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(ln.y) < 0.99);
        let lt1 = safeNorm3(cross(lup, ln));
        let lt2 = cross(ln, lt1);
        let eps1 = 0.015 / max(0.05, length(m3 * lt1));
        let eps2 = 0.015 / max(0.05, length(m3 * lt2));
        let wt1 = m3 * (lt1 * eps1);
        let wt2 = m3 * (lt2 * eps2);
        let d1 = evalDeform(mat_id, mesh_id, pos + lt1 * eps1, w + wt1, n, uv, ao, curv);
        let d2 = evalDeform(mat_id, mesh_id, pos + lt2 * eps2, w + wt2, n, uv, ao, curv);
        let dp1 = (w + wt1 + d1.xyz) - p0;
        let dp2 = (w + wt2 + d2.xyz) - p0;
        var new_n = cross(dp1, dp2);
        if (dot(new_n, n) < 0.0) { new_n = -new_n; }
        if (length(new_n) > 1e-6) { n = normalize(new_n); }
        w = p0;
    }

    deform_out[idx] = DeformVertOut(vec4f(w, 0.0), vec4f(n, 0.0));
}
