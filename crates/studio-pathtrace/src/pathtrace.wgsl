// Native WGSL Compute BVH Path Tracer for on-demand photorealistic & stylized look-dev.
// Concatenated after `studio_render::COMMON_WGSL` by studio-pathtrace/src/lib.rs.
// Features: Dynamic MaterialIr.wgsl_body parity, hoisted mat_params, MeshSurfaceStats edge/cavity,
// PtTriAttr (local_pos, ao, curv, mesh_id), 2D canvas texArray + HDRI envTex, section cuts,
// 32 local lights with unified 0.15 attenuation, GGX NEE, 6 intrinsic AOVs, and 2x2 locked-primary
// demodulated stylized irradiance accumulation.

struct BvhNode {
    min_left: vec4f, // xyz = min, w = bitcast<f32>(left_or_first)
    max_cnt: vec4f,  // xyz = max, w = bitcast<f32>(count)
}

struct PtTri {
    v0_mat: vec4f, // xyz = v0, w = bitcast<f32>(mat_id)
    e1_pad: vec4f, // xyz = v1 - v0, w = bitcast<f32>(inst_id)
    e2_pad: vec4f, // xyz = v2 - v0, w = bitcast<f32>(ink_enabled)
    n0_pad: vec4f,
    n1_pad: vec4f,
    n2_pad: vec4f,
    uv0_uv1: vec4f, // xy = uv0, zw = uv1
    uv2_pad: vec4f, // xy = uv2
}

struct PtTriAttr {
    l0_ao0: vec4f,    // xyz = local pos v0, w = ao0
    l1_ao1: vec4f,    // xyz = local pos v1, w = ao1
    l2_ao2: vec4f,    // xyz = local pos v2, w = ao2
    curv_mesh: vec4f, // x = curv0, y = curv1, z = curv2, w = bitcast<f32>(mesh_id)
}

struct PtLight {
    pos_radius: vec4f,
    col_power: vec4f,
}

struct PtFrame {
    eye: vec4f,            // xyz = eye, w = studio_ibl (1.0 or 0.0)
    camRight: vec4f,       // xyz = camera right, w = 0
    camUp: vec4f,          // xyz = camera up, w = 0
    camBack: vec4f,        // xyz = camera back, w = 0
    sunDirStrength: vec4f, // xyz = dir toward sun, w = strength
    sunColorAmbient: vec4f,// rgb = sun color, w = ambient
    skyStudio: vec4f,      // rgb = sky color, w = studio_ibl
    envMeta: vec4f,        // x = has_envmap, y = env_exposure, z = env_rot_rad, w = env_bg
    texLinearMask: vec4u,  // 128-bit mask: bit i == 1 -> linear texture
    cutMin: vec4f,         // xyz = min section cut planes, w = radiance_clamp (<=0 -> 12.0)
    cutMax: vec4f,         // xyz = max section cut planes, w = num_lights
    timeParams: vec4f,     // x = time t, y = pass_mode (0..5), z = full_w, w = full_h
    dimsSppBounces: vec4u, // x = dispatch_w, y = dispatch_h, z = total_spp, w = max_bounces
    batchParams: vec4u,    // x = sample_offset, y = batch_spp, z = row_offset, w = stylized_mode (0|1)
    lensParams: vec4f,     // x = tan_half_fov, y = ortho_span, z = aspect, w = ss_factor
    response: ResponseUniforms,
    lights: array<PtLight, 32>,
}

// 7 storage buffers (<= 8 WebGPU default limit)
@group(0) @binding(0) var<uniform> frame: PtFrame;
@group(0) @binding(1) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> tris: array<PtTri>;
@group(0) @binding(3) var<storage, read> tri_attrs: array<PtTriAttr>;
@group(0) @binding(4) var<storage, read> materials: array<MaterialUniform>;
@group(0) @binding(5) var<storage, read> mat_params: array<vec4f>;
@group(0) @binding(6) var<storage, read> mesh_stats: array<MeshSurfaceStats>;
@group(0) @binding(7) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(8) var texArray: texture_2d_array<f32>;
@group(0) @binding(9) var texSampler: sampler;
@group(0) @binding(10) var envTex: texture_2d<f32>;
@group(0) @binding(11) var envSampler: sampler;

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

fn evalMaterial(
    mat_id: u32,
    mesh_id: u32,
    in_local: vec3f,
    in_world: vec3f,
    in_normal: vec3f,
    in_uv: vec2f,
    in_ao: f32,
    in_curv: f32
) -> PbrEval {
    let st = mesh_stats[mesh_id];
    let in_edge = computeEdge(in_curv, st);
    let in_cavity = computeCavity(in_ao, in_curv, st);
    let m = materials[mat_id];
    let p_base = m.paramMeta.x;
    var base_col = m.baseRough.rgb;
    if (m.paramMeta.y > 0u) {
        base_col = sampleTex(m.paramMeta.y - 1u, in_uv).rgb;
    }
    var out = PbrEval(
        base_col,
        m.baseRough.w,
        m.metalEmitAlphaCoat.x,
        m.metalEmitAlphaCoat.y,
        m.emitColorHas.rgb,
        m.emitColorHas.w,
        m.metalEmitAlphaCoat.z,
        m.metalEmitAlphaCoat.w,
        m.coatTransIorSss.x,
        m.coatTransIorSss.y,
        m.coatTransIorSss.z,
        m.coatTransIorSss.w,
        0.0,
        m.bumpCutTexPad.x,
        in_ao,
        m.bumpCutTexPad.y,
        vec3f(0.5, 0.5, 1.0),
        0.0,
        m.bumpCutTexPad.z
    );
    switch mat_id {
        // MATERIAL_CASES
        default: {}
    }
    out.color = max(sanitize3(out.color), vec3f(0.0));
    out.rough = clamp(sanitize1(out.rough), 0.04, 1.0);
    out.metal = clamp(sanitize1(out.metal), 0.0, 1.0);
    out.emit = max(0.0, sanitize1(out.emit));
    out.emit_color = max(sanitize3(out.emit_color), vec3f(0.0));
    out.coat = clamp(sanitize1(out.coat), 0.0, 1.0);
    out.coat_rough = clamp(sanitize1(out.coat_rough), 0.04, 1.0);
    out.trans = clamp(sanitize1(out.trans), 0.0, 1.0);
    out.ior = clamp(sanitize1(out.ior), 1.0, 2.6);
    out.sss = clamp(sanitize1(out.sss), 0.0, 1.0);
    return out;
}

// Lightweight material evaluator for alpha_cut / transmissive shadow rays:
// only dispatches materials whose procedural WGSL modifies alpha, alpha_cut, or trans.
fn evalShadowMat(
    mat_id: u32,
    mesh_id: u32,
    in_local: vec3f,
    in_world: vec3f,
    in_normal: vec3f,
    in_uv: vec2f,
    in_ao: f32,
    in_curv: f32
) -> PbrEval {
    let m = materials[mat_id];
    let st = mesh_stats[mesh_id];
    let in_edge = computeEdge(in_curv, st);
    let in_cavity = computeCavity(in_ao, in_curv, st);
    let p_base = m.paramMeta.x;
    var out = PbrEval(
        m.baseRough.rgb,
        m.baseRough.w,
        m.metalEmitAlphaCoat.x,
        m.metalEmitAlphaCoat.y,
        m.emitColorHas.rgb,
        m.emitColorHas.w,
        m.metalEmitAlphaCoat.z,
        m.metalEmitAlphaCoat.w,
        m.coatTransIorSss.x,
        m.coatTransIorSss.y,
        m.coatTransIorSss.z,
        m.coatTransIorSss.w,
        0.0,
        m.bumpCutTexPad.x,
        in_ao,
        m.bumpCutTexPad.y,
        vec3f(0.5, 0.5, 1.0),
        0.0,
        m.bumpCutTexPad.z
    );
    switch mat_id {
        // SHADOW_MATERIAL_CASES
        default: {}
    }
    out.color = max(sanitize3(out.color), vec3f(0.0));
    out.alpha = clamp(sanitize1(out.alpha), 0.0, 1.0);
    out.alpha_cut = clamp(sanitize1(out.alpha_cut), 0.0, 1.0);
    out.trans = clamp(sanitize1(out.trans), 0.0, 1.0);
    out.ior = clamp(sanitize1(out.ior), 1.0, 2.6);
    return out;
}

fn pcg(state: ptr<function, u32>) -> f32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    let res = (word >> 22u) ^ word;
    return f32(res) / 4294967296.0;
}

fn hitAabb(orig: vec3f, inv_dir: vec3f, bmin: vec3f, bmax: vec3f, tmax: f32) -> f32 {
    let t0 = (bmin - orig) * inv_dir;
    let t1 = (bmax - orig) * inv_dir;
    let tmin = min(t0, t1);
    let tmaxv = max(t0, t1);
    let enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    let exit = min(min(tmaxv.x, tmaxv.y), min(tmaxv.z, tmax));
    return select(1e30, enter, exit >= enter);
}

struct Hit {
    t: f32,
    tri: u32,
    u: f32,
    v: f32,
}

// Ultra-lean BVH traversal with section cutMin/cutMax clipping (never calls evalMaterial)
fn traceRay(orig: vec3f, dir: vec3f, max_t: f32) -> Hit {
    var best = Hit(max_t, 0xffffffffu, 0.0, 0.0);
    if (arrayLength(&nodes) == 0u) { return best; }
    let inv_dir = vec3f(
        select(1e12, 1.0 / dir.x, abs(dir.x) > 1e-10),
        select(1e12, 1.0 / dir.y, abs(dir.y) > 1e-10),
        select(1e12, 1.0 / dir.z, abs(dir.z) > 1e-10)
    );
    var stack: array<u32, 48>;
    var sp = 1u;
    stack[0] = 0u;
    while (sp > 0u) {
        sp -= 1u;
        let idx = stack[sp];
        let node = nodes[idx];
        if (hitAabb(orig, inv_dir, node.min_left.xyz, node.max_cnt.xyz, best.t) >= 1e29) {
            continue;
        }
        let cnt = bitcast<u32>(node.max_cnt.w);
        let first = bitcast<u32>(node.min_left.w);
        if (cnt > 0u) {
            for (var i = 0u; i < cnt; i++) {
                let ti = first + i;
                let tri = tris[ti];
                let p = cross(dir, tri.e2_pad.xyz);
                let det = dot(tri.e1_pad.xyz, p);
                if (abs(det) < 1e-9) { continue; }
                let inv_det = 1.0 / det;
                let s = orig - tri.v0_mat.xyz;
                let u = dot(s, p) * inv_det;
                if (u < 0.0 || u > 1.0) { continue; }
                let q = cross(s, tri.e1_pad.xyz);
                let v = dot(dir, q) * inv_det;
                if (v < 0.0 || u + v > 1.0) { continue; }
                let t = dot(tri.e2_pad.xyz, q) * inv_det;
                if (t > 1e-4 && t < best.t) {
                    let hp = orig + dir * t;
                    if (any(hp > frame.cutMax.xyz) || any(hp < frame.cutMin.xyz)) {
                        continue;
                    }
                    best = Hit(t, ti, u, v);
                }
            }
        } else {
            let left = first;
            let right = first + 1u;
            let dl = hitAabb(orig, inv_dir, nodes[left].min_left.xyz, nodes[left].max_cnt.xyz, best.t);
            let dr = hitAabb(orig, inv_dir, nodes[right].min_left.xyz, nodes[right].max_cnt.xyz, best.t);
            if (dl < 1e29 && dr < 1e29) {
                if (dl < dr) {
                    if (sp + 2u <= 48u) { stack[sp] = right; stack[sp + 1u] = left; sp += 2u; }
                } else {
                    if (sp + 2u <= 48u) { stack[sp] = left; stack[sp + 1u] = right; sp += 2u; }
                }
            } else if (dl < 1e29) {
                if (sp < 48u) { stack[sp] = left; sp += 1u; }
            } else if (dr < 1e29) {
                if (sp < 48u) { stack[sp] = right; sp += 1u; }
            }
        }
    }
    return best;
}

fn dirToEquirectUv(dir: vec3f) -> vec2f {
    let d = safeNorm3(dir);
    let phi = atan2(d.x, -d.z) + frame.envMeta.z;
    let u = fract(phi / 6.2831853 + 0.5);
    let v = clamp(acos(clamp(d.y, -1.0, 1.0)) / 3.14159265, 0.002, 0.998);
    return vec2f(u, v);
}

fn evalSky(dir: vec3f, is_primary_bg: bool) -> vec3f {
    let d = safeNorm3(dir);
    if (frame.envMeta.x > 0.5) {
        if (!is_primary_bg || frame.envMeta.w > 0.5) {
            let uv = dirToEquirectUv(d);
            let lod = select(1.2, 0.35, is_primary_bg);
            return textureSampleLevel(envTex, envSampler, uv, lod).rgb * frame.envMeta.y;
        }
        return frame.skyStudio.rgb;
    }
    if (frame.skyStudio.w > 0.5) {
        if (is_primary_bg) {
            return frame.skyStudio.rgb;
        }
        let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
        let base = mix(vec3f(0.14, 0.14, 0.16), vec3f(0.42, 0.46, 0.52), smoothstep(0.35, 0.85, up));
        let key = pow(max(1e-6, dot(d, normalize(vec3f(0.6, 0.72, 0.35)))), 18.0) * vec3f(1.8, 1.72, 1.58);
        let fill = pow(max(1e-6, dot(d, normalize(vec3f(-0.75, 0.45, 0.48)))), 10.0) * vec3f(0.65, 0.82, 1.15);
        let rim = pow(max(1e-6, dot(d, normalize(vec3f(-0.15, 0.5, -0.85)))), 14.0) * vec3f(1.0, 0.95, 0.85);
        return (base + key + fill + rim) * frame.sunColorAmbient.w;
    }
    let g = frame.skyStudio.rgb * 0.38 + vec3f(0.05, 0.045, 0.04);
    let h = mix(frame.skyStudio.rgb * 1.35, frame.sunColorAmbient.rgb * 0.55, 0.25);
    let z = frame.skyStudio.rgb * 1.15 + vec3f(0.06, 0.12, 0.24);
    var sky = mix(g, h, smoothstep(-0.22, 0.06, d.y));
    sky = mix(sky, z, smoothstep(0.04, 0.72, d.y));
    let sunAmt = max(1e-6, dot(d, frame.sunDirStrength.xyz));
    sky += frame.sunColorAmbient.rgb * frame.sunDirStrength.w * 0.22 * pow(sunAmt, 64.0);
    return sky * max(frame.sunColorAmbient.w, 0.0);
}

fn basis(n: vec3f) -> mat3x3f {
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.y) < 0.99);
    let t = safeNorm3(cross(up, n));
    let b = cross(n, t);
    return mat3x3f(t, b, n);
}

fn sampleCosHemi(n: vec3f, r1: f32, r2: f32) -> vec3f {
    let phi = 6.2831853 * r1;
    let r = sqrt(max(0.0, r2));
    let local = vec3f(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - r2)));
    return safeNorm3(basis(n) * local);
}

fn sampleGGX(n: vec3f, rough: f32, r1: f32, r2: f32) -> vec3f {
    let a = max(0.02, rough * rough);
    let phi = 6.2831853 * r1;
    let cosTheta = sqrt(max(0.0, (1.0 - r2) / max(1e-6, 1.0 + (a * a - 1.0) * r2)));
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let local = vec3f(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
    return safeNorm3(basis(n) * local);
}

struct SurfaceHit {
    pos: vec3f,
    n: vec3f,
    n_geom: vec3f,
    front: bool,
    mat_id: u32,
    inst_id: u32,
    ink_enabled: bool,
    pbr: PbrEval,
}

fn resolveSurface(orig: vec3f, dir: vec3f, hit: Hit) -> SurfaceHit {
    let tri = tris[hit.tri];
    let attr = tri_attrs[hit.tri];
    let mat_id = bitcast<u32>(tri.v0_mat.w);
    let inst_id = bitcast<u32>(tri.e1_pad.w);
    let ink_enabled = bitcast<u32>(tri.e2_pad.w) != 0u;
    let mesh_id = bitcast<u32>(attr.curv_mesh.w);
    let bw = 1.0 - hit.u - hit.v;
    let uv = tri.uv0_uv1.xy * bw + tri.uv0_uv1.zw * hit.u + tri.uv2_pad.xy * hit.v;
    let loc = attr.l0_ao0.xyz * bw + attr.l1_ao1.xyz * hit.u + attr.l2_ao2.xyz * hit.v;
    let ao = attr.l0_ao0.w * bw + attr.l1_ao1.w * hit.u + attr.l2_ao2.w * hit.v;
    let curv = attr.curv_mesh.x * bw + attr.curv_mesh.y * hit.u + attr.curv_mesh.z * hit.v;

    var n = safeNorm3(tri.n0_pad.xyz * bw + tri.n1_pad.xyz * hit.u + tri.n2_pad.xyz * hit.v);
    let front = dot(dir, n) < 0.0;
    if (!front) { n = -n; }
    let n_geom = n;
    let pos = orig + dir * hit.t;

    let pbr = evalMaterial(mat_id, mesh_id, loc, pos, n, uv, ao, curv);

    // Analytic triangle tangent-space normal map perturbation
    if (pbr.has_normal_map > 0.5 && pbr.normal_strength > 1e-4) {
        let duv1 = tri.uv0_uv1.zw - tri.uv0_uv1.xy;
        let duv2 = tri.uv2_pad.xy - tri.uv0_uv1.xy;
        let det_uv = duv1.x * duv2.y - duv1.y * duv2.x;
        if (abs(det_uv) > 1e-10) {
            let inv_det = 1.0 / det_uv;
            let t_raw = (tri.e1_pad.xyz * duv2.y - tri.e2_pad.xyz * duv1.y) * inv_det;
            let b_raw = (tri.e2_pad.xyz * duv1.x - tri.e1_pad.xyz * duv2.x) * inv_det;
            let t_perp = t_raw - n * dot(n, t_raw);
            let b_perp = b_raw - n * dot(n, b_raw);
            if (length(t_perp) > 1e-6 && length(b_perp) > 1e-6) {
                let T = normalize(t_perp);
                let B = normalize(b_perp);
                var map_n = pbr.normal_map * 2.0 - vec3f(1.0);
                map_n = safeNorm3(vec3f(map_n.xy * pbr.normal_strength, max(0.05, map_n.z)));
                n = safeNorm3(T * map_n.x - B * map_n.y + n * map_n.z);
            }
        }
    }

    return SurfaceHit(pos, n, n_geom, front, mat_id, inst_id, ink_enabled, pbr);
}

struct ResolvedTrace {
    hit: Hit,
    surf: SurfaceHit,
}

// Lightweight surface evaluation for alpha_cut / shadow transmittance (no normal maps, tiny switch)
fn evalShadowHit(orig: vec3f, dir: vec3f, hit: Hit) -> PbrEval {
    let tri = tris[hit.tri];
    let attr = tri_attrs[hit.tri];
    let mat_id = bitcast<u32>(tri.v0_mat.w);
    let m = materials[mat_id];
    let mesh_id = bitcast<u32>(attr.curv_mesh.w);
    if (m.paramMeta.z == 0u) {
        return PbrEval(
            m.baseRough.rgb, m.baseRough.w, m.metalEmitAlphaCoat.x, m.metalEmitAlphaCoat.y,
            m.emitColorHas.rgb, m.emitColorHas.w, m.metalEmitAlphaCoat.z, m.metalEmitAlphaCoat.w,
            m.coatTransIorSss.x, m.coatTransIorSss.y, m.coatTransIorSss.z, m.coatTransIorSss.w,
            0.0, m.bumpCutTexPad.x, 1.0, m.bumpCutTexPad.y, vec3f(0.5, 0.5, 1.0), 0.0, m.bumpCutTexPad.z
        );
    }
    let bw = 1.0 - hit.u - hit.v;
    let uv = tri.uv0_uv1.xy * bw + tri.uv0_uv1.zw * hit.u + tri.uv2_pad.xy * hit.v;
    let loc = attr.l0_ao0.xyz * bw + attr.l1_ao1.xyz * hit.u + attr.l2_ao2.xyz * hit.v;
    let ao = attr.l0_ao0.w * bw + attr.l1_ao1.w * hit.u + attr.l2_ao2.w * hit.v;
    let curv = attr.curv_mesh.x * bw + attr.curv_mesh.y * hit.u + attr.curv_mesh.z * hit.v;
    var n = safeNorm3(tri.n0_pad.xyz * bw + tri.n1_pad.xyz * hit.u + tri.n2_pad.xyz * hit.v);
    if (dot(dir, n) >= 0.0) { n = -n; }
    let pos = orig + dir * hit.t;
    return evalShadowMat(mat_id, mesh_id, loc, pos, n, uv, ao, curv);
}

// Primary & bounce ray trace that marches past alpha_cut cutouts (up to 16 skips) using lightweight evalShadowHit,
// then evaluates full resolveSurface() only ONCE for the final accepted hit.
fn traceSurfaceRay(orig: vec3f, dir: vec3f, max_t: f32) -> ResolvedTrace {
    var cur_orig = orig;
    var rem_t = max_t;
    var total_t = 0.0;
    var accepted = Hit(max_t, 0xffffffffu, 0.0, 0.0);
    for (var skip = 0u; skip < 16u; skip++) {
        let h = traceRay(cur_orig, dir, rem_t);
        if (h.tri == 0xffffffffu) {
            break;
        }
        let tri = tris[h.tri];
        let mat_id = bitcast<u32>(tri.v0_mat.w);
        let m = materials[mat_id];
        let might_cut = m.bumpCutTexPad.w > 0.5 || m.bumpCutTexPad.y > 0.0 || m.paramMeta.z > 0u;
        if (might_cut) {
            let pbr_s = evalShadowHit(cur_orig, dir, h);
            if (pbr_s.alpha_cut > 0.0 && pbr_s.alpha < pbr_s.alpha_cut) {
                let step = h.t + 1e-4;
                if (step >= rem_t) { break; }
                cur_orig = cur_orig + dir * step;
                total_t += step;
                rem_t -= step;
                continue;
            }
        }
        accepted = Hit(total_t + h.t, h.tri, h.u, h.v);
        break;
    }
    if (accepted.tri == 0xffffffffu) {
        var empty_surf: SurfaceHit;
        return ResolvedTrace(Hit(max_t, 0xffffffffu, 0.0, 0.0), empty_surf);
    }
    let surf = resolveSurface(orig, dir, accepted);
    return ResolvedTrace(accepted, surf);
}

// Shadow/NEE visibility ray: skips alpha_cut cutouts (up to 16) and attenuates through
// transmissive glass/water interfaces (up to 8 hits) instead of casting solid black shadows.
fn traceShadowTransmittance(orig: vec3f, dir: vec3f, max_t: f32) -> vec3f {
    var cur_orig = orig;
    var rem_t = max_t;
    var transmittance = vec3f(1.0);
    var trans_hits = 0u;
    for (var skip = 0u; skip < 20u; skip++) {
        let h = traceRay(cur_orig, dir, rem_t);
        if (h.tri == 0xffffffffu) {
            return transmittance;
        }
        let tri = tris[h.tri];
        let mat_id = bitcast<u32>(tri.v0_mat.w);
        let m = materials[mat_id];
        // Fast-path opaque non-procedural materials directly to black shadow
        let might_pass = m.bumpCutTexPad.w > 0.5
            || m.bumpCutTexPad.y > 0.0
            || m.coatTransIorSss.y > 0.01
            || m.paramMeta.z > 0u;
        if (!might_pass) {
            return vec3f(0.0);
        }
        let pbr_s = evalShadowHit(cur_orig, dir, h);
        if (pbr_s.alpha_cut > 0.0 && pbr_s.alpha < pbr_s.alpha_cut) {
            let step = h.t + 1e-4;
            if (step >= rem_t) { return transmittance; }
            cur_orig = cur_orig + dir * step;
            rem_t -= step;
            continue;
        }
        if (pbr_s.trans > 0.01 && trans_hits < 8u) {
            let bw = 1.0 - h.u - h.v;
            let n_s = safeNorm3(tri.n0_pad.xyz * bw + tri.n1_pad.xyz * h.u + tri.n2_pad.xyz * h.v);
            let cosI = clamp(abs(dot(dir, n_s)), 0.0, 1.0);
            let r0 = (1.0 - pbr_s.ior) / (1.0 + pbr_s.ior);
            let fresnel = r0 * r0 + (1.0 - r0 * r0) * pow(max(1e-6, 1.0 - cosI), 5.0);
            let pass_t = mix(vec3f(0.0), mix(vec3f(1.0), pbr_s.color, 0.35), pbr_s.trans)
                * (1.0 - fresnel * 0.5);
            transmittance *= pass_t;
            trans_hits += 1u;
            if (max(transmittance.x, max(transmittance.y, transmittance.z)) < 0.005) {
                return vec3f(0.0);
            }
            let step = h.t + 2e-4;
            if (step >= rem_t) { return transmittance; }
            cur_orig = cur_orig + dir * step;
            rem_t -= step;
            continue;
        }
        return vec3f(0.0);
    }
    return vec3f(0.0);
}

fn radianceClamp() -> f32 {
    return select(12.0, frame.cutMin.w, frame.cutMin.w > 0.0);
}

struct DirectEval {
    e_direct: vec3f,
    l_spec_direct: vec3f,
    vis_ratio: f32,
}

fn evalDirectNEE(
    surf: SurfaceHit,
    v_dir: vec3f,
    rng: ptr<function, u32>
) -> DirectEval {
    var e_dir = vec3f(0.0);
    var l_spec = vec3f(0.0);
    var vis_num = 0.0;
    var vis_den = 0.0;
    let diff_scale = clamp(1.0 - surf.pbr.trans, 0.0, 1.0);
    let spec_lim = vec3f(max(24.0, radianceClamp()));

    if (frame.sunDirStrength.w > 1e-5) {
        let sun_dir = safeNorm3(frame.sunDirStrength.xyz + sampleCosHemi(frame.sunDirStrength.xyz, pcg(rng), pcg(rng)) * 0.025);
        let snl = max(0.0, dot(surf.n, sun_dir));
        let sun_w = luma3(frame.sunColorAmbient.rgb) * frame.sunDirStrength.w * snl;
        vis_den += sun_w;
        if (snl > 0.0) {
            let vis_rgb = traceShadowTransmittance(surf.pos + surf.n * 0.0015, sun_dir, 1e20);
            let vis_l = luma3(vis_rgb);
            if (vis_l > 1e-4) {
                vis_num += sun_w * vis_l;
                let ggx = evalGGXSplit(
                    surf.n, v_dir, sun_dir,
                    surf.pbr.color, surf.pbr.rough, surf.pbr.metal,
                    surf.pbr.coat, surf.pbr.coat_rough, surf.pbr.sss
                );
                let sun_in = frame.sunColorAmbient.rgb * frame.sunDirStrength.w * vis_rgb;
                e_dir += sun_in * ggx.diff_irrad * diff_scale;
                l_spec += min(sun_in * ggx.spec_rad, spec_lim);
            }
        }
    }

    let nLights = min(u32(frame.cutMax.w), 32u);
    for (var li = 0u; li < nLights; li++) {
        let l = frame.lights[li];
        let delta = l.pos_radius.xyz - surf.pos;
        let dist = length(delta);
        if (dist >= l.pos_radius.w) { continue; }
        let ldir = delta / max(dist, 1e-5);
        let nl = max(0.0, dot(surf.n, ldir));
        let atten = evalLightAtten(dist, l.pos_radius.w);
        let lw = luma3(l.col_power.rgb) * l.col_power.w * atten * nl;
        vis_den += lw;
        if (nl <= 0.0) { continue; }
        let vis_rgb = traceShadowTransmittance(surf.pos + surf.n * 0.0015, ldir, max(dist - 0.005, 0.001));
        let vis_l = luma3(vis_rgb);
        if (vis_l > 1e-4) {
            vis_num += lw * vis_l;
            let ggx = evalGGXSplit(
                surf.n, v_dir, ldir,
                surf.pbr.color, surf.pbr.rough, surf.pbr.metal,
                surf.pbr.coat, surf.pbr.coat_rough, surf.pbr.sss
            );
            let l_in = l.col_power.rgb * l.col_power.w * atten * vis_rgb;
            e_dir += l_in * ggx.diff_irrad * diff_scale;
            l_spec += min(l_in * ggx.spec_rad, spec_lim);
        }
    }

    let v_ratio = select(1.0, clamp(vis_num / max(vis_den, 1e-5), 0.0, 1.0), vis_den > 1e-5);
    return DirectEval(e_dir, l_spec, v_ratio);
}

// Unified multi-bounce path integrator:
//   pass_mode == 0: standard unbiased PBR path from camera (or secondary bounce when is_camera_primary == false)
//   pass_mode == 1..5: intrinsic AOV passes on bounce 0 (albedo, normal, direct, shadow, pre-albedo indirect)
fn traceRadiance(
    start_orig: vec3f,
    start_dir: vec3f,
    start_throughput: vec3f,
    max_b: u32,
    is_camera_primary: bool,
    pass_mode: i32,
    rng: ptr<function, u32>
) -> vec3f {
    var orig = start_orig;
    var dir = start_dir;
    var throughput = start_throughput;
    var rad = vec3f(0.0);
    let r_clamp = radianceClamp();

    for (var bounce = 0u; bounce < max_b; bounce++) {
        let tr = traceSurfaceRay(orig, dir, 1e20);
        if (tr.hit.tri == 0xffffffffu) {
            if (bounce == 0u && pass_mode != 0) {
                if (pass_mode == 2) { return vec3f(0.5, 0.5, 1.0); }
                if (pass_mode == 4) { return vec3f(1.0); }
                return vec3f(0.0);
            }
            rad += throughput * evalSky(dir, is_camera_primary && bounce == 0u);
            break;
        }
        let surf = tr.surf;
        let pbr = surf.pbr;

        if (bounce == 0u && pass_mode != 0) {
            if (pass_mode == 1) { return pbr.color; }
            if (pass_mode == 2) { return surf.n * 0.5 + 0.5; }
            if (pass_mode == 3) {
                let d_eval = evalDirectNEE(surf, -dir, rng);
                return min(sanitize3(d_eval.e_direct + d_eval.l_spec_direct), vec3f(r_clamp));
            }
            if (pass_mode == 4) {
                let d_eval = evalDirectNEE(surf, -dir, rng);
                return vec3f(d_eval.vis_ratio);
            }
            // pass_mode == 5: Pre-albedo indirect irradiance (unit primary diffuse throughput)
            var b_dir = sampleCosHemi(surf.n, pcg(rng), pcg(rng));
            var b_tp = vec3f(1.0);
            if (pbr.metal > 0.5) {
                let cosV = clamp(dot(-dir, surf.n), 0.0, 1.0);
                let f0_v = mix(vec3f(0.04), pbr.color, pbr.metal);
                let hvec = sampleGGX(surf.n, pbr.rough, pcg(rng), pcg(rng));
                let refl = reflect(dir, hvec);
                if (dot(refl, surf.n) > 0.0) {
                    b_dir = safeNorm3(refl);
                    b_tp = f0_v + (vec3f(1.0) - f0_v) * pow(max(1e-6, 1.0 - cosV), 5.0);
                }
            }
            orig = surf.pos + surf.n * 0.0015;
            dir = b_dir;
            throughput = b_tp;
            continue;
        }

        let l_emit = select(pbr.color * pbr.emit, pbr.emit_color, pbr.emit_has_color > 0.5);
        rad += throughput * l_emit;

        let direct = evalDirectNEE(surf, -dir, rng);
        let spec_cap = select(vec3f(min(6.0, r_clamp)), vec3f(min(24.0, r_clamp * 2.0)), is_camera_primary && bounce == 0u);
        rad += throughput * (pbr.color * (1.0 - pbr.metal) * direct.e_direct + min(direct.l_spec_direct, spec_cap));

        if (bounce + 1u >= max_b) { break; }

        if (pbr.trans > 0.2 && pcg(rng) < pbr.trans) {
            let eta = select(pbr.ior, 1.0 / pbr.ior, surf.front);
            let cosI = clamp(dot(-dir, surf.n), 0.0, 1.0);
            let r0 = (1.0 - pbr.ior) / (1.0 + pbr.ior);
            let f = r0 * r0 + (1.0 - r0 * r0) * pow(max(1e-6, 1.0 - cosI), 5.0);
            let refr = refract(dir, surf.n, eta);
            if (length(refr) < 0.01 || pcg(rng) < f) {
                orig = surf.pos + surf.n * 0.0015;
                dir = safeNorm3(reflect(dir, sampleGGX(surf.n, pbr.rough * 0.4, pcg(rng), pcg(rng))));
            } else {
                orig = surf.pos - surf.n * 0.002;
                dir = safeNorm3(refr);
                throughput *= mix(vec3f(1.0), pbr.color, 0.35);
            }
            continue;
        }

        let cosV = clamp(dot(-dir, surf.n), 0.0, 1.0);
        let f0 = mix(0.04, 0.92, pbr.metal);
        let specProb = clamp(f0 + (1.0 - f0) * pow(max(1e-6, 1.0 - cosV), 5.0) + pbr.coat * 0.35, 0.05, 0.95);
        if (pcg(rng) < specProb) {
            let hvec = sampleGGX(surf.n, pbr.rough, pcg(rng), pcg(rng));
            let refl = reflect(dir, hvec);
            if (dot(refl, surf.n) <= 0.0) { break; }
            let specTint = mix(vec3f(1.0), pbr.color, pbr.metal);
            throughput *= specTint;
            orig = surf.pos + surf.n * 0.0015;
            dir = safeNorm3(refl);
        } else {
            throughput *= pbr.color * (1.0 - pbr.metal);
            orig = surf.pos + surf.n * 0.0015;
            dir = sampleCosHemi(surf.n, pcg(rng), pcg(rng));
        }
        throughput = min(throughput, vec3f(4.0));
    }
    return min(sanitize3(rad), vec3f(r_clamp));
}

fn makeCameraRay(px: f32, py: f32, full_w: f32, full_h: f32) -> array<vec3f, 2> {
    let ndc_x = (2.0 * px / full_w - 1.0) * frame.lensParams.z;
    let ndc_y = 1.0 - 2.0 * py / full_h;
    var orig: vec3f;
    var dir: vec3f;
    if (frame.lensParams.x > 0.0) {
        let t = frame.lensParams.x;
        orig = frame.eye.xyz;
        dir = safeNorm3(frame.camRight.xyz * (ndc_x * t) + frame.camUp.xyz * (ndc_y * t) - frame.camBack.xyz);
    } else {
        let span = frame.lensParams.y;
        orig = frame.eye.xyz + frame.camRight.xyz * (ndc_x * span) + frame.camUp.xyz * (ndc_y * span);
        dir = -frame.camBack.xyz;
    }
    return array<vec3f, 2>(orig, dir);
}

// ---- Entry Point 1: Standard Unbiased PBR & 6 Intrinsic AOV Passes ----
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let dw = frame.dimsSppBounces.x;
    let dh = frame.dimsSppBounces.y;
    if (gid.x >= dw || gid.y >= dh) { return; }

    let sample_offset = frame.batchParams.x;
    let batch_spp = frame.batchParams.y;
    let max_bounces = frame.dimsSppBounces.w;
    let pass_mode = i32(round(frame.timeParams.y));
    let full_w = frame.timeParams.z;
    let full_h = frame.timeParams.w;
    let eff_max_b = select(max_bounces, max(2u, max_bounces), pass_mode == 5);

    var batch_val = vec3f(0.0);
    for (var s = 0u; s < batch_spp; s++) {
        let sample_idx = sample_offset + s;
        var rng = (gid.y * dw + gid.x) * 1973u + sample_idx * 26699u + 9277u;
        let jx = pcg(&rng);
        let jy = pcg(&rng);
        let ray = makeCameraRay(f32(gid.x) + jx, f32(gid.y) + jy, full_w, full_h);
        batch_val += traceRadiance(ray[0], ray[1], vec3f(1.0), eff_max_b, true, pass_mode, &rng);
    }

    let pix = gid.y * dw + gid.x;
    let prev = accum[pix];
    accum[pix] = vec4f(prev.rgb + batch_val, prev.w + f32(batch_spp));
}

// ---- Entry Point 2: 2x2 Locked-Primary Sub-Pixel Demodulated Stylized Path Tracing ----
@compute @workgroup_size(8, 8, 1)
fn main_stylized(@builtin(global_invocation_id) gid: vec3u) {
    let dw = frame.dimsSppBounces.x;
    let dh = frame.dimsSppBounces.y;
    if (gid.x >= dw || gid.y >= dh) { return; }

    let sample_offset = frame.batchParams.x;
    let batch_spp = frame.batchParams.y;
    let row_offset = frame.batchParams.z;
    let max_bounces = frame.dimsSppBounces.w;
    let full_w = frame.timeParams.z;
    let full_h = frame.timeParams.w;
    let r_clamp = radianceClamp();

    let gx = gid.x;
    let gy = gid.y + row_offset;
    let base_idx = (gid.y * dw + gid.x) * 6u;
    let ray = makeCameraRay(f32(gx) + 0.5, f32(gy) + 0.5, full_w, full_h);
    let orig0 = ray[0];
    let dir0 = ray[1];
    let tr0 = traceSurfaceRay(orig0, dir0, 1e20);
    let hit0 = tr0.hit;

    if (hit0.tri == 0xffffffffu) {
        if (sample_offset == 0u) {
            let sky = evalSky(dir0, true);
            accum[base_idx + 0u] = vec4f(sky, -1.0);
            accum[base_idx + 1u] = vec4f(0.0, 0.0, 0.0, 1.0);
            accum[base_idx + 2u] = vec4f(0.0, 0.0, 0.0, 1.0);
            accum[base_idx + 3u] = vec4f(0.0, 0.0, 0.0, 1.0);
            accum[base_idx + 4u] = vec4f(0.0, 0.0, 0.0, 1e20);
            accum[base_idx + 5u] = vec4f(0.5, 0.5, 0.0, 0.0);
        }
        return;
    }

    let surf0 = tr0.surf;
    let pbr0 = surf0.pbr;
    let l_emit0 = select(pbr0.color * pbr0.emit, pbr0.emit_color, pbr0.emit_has_color > 0.5);

    if (sample_offset == 0u) {
        accum[base_idx + 0u] = vec4f(pbr0.color, pbr0.metal);
        accum[base_idx + 4u] = vec4f(l_emit0, hit0.t);
        if (surf0.ink_enabled) {
            let oct_n = octEncode(surf0.n_geom);
            let mat_f = f32((surf0.mat_id % 254u) + 1u) / 255.0;
            let inst_f = f32(((surf0.inst_id * 73u + 17u) % 254u) + 1u) / 255.0;
            accum[base_idx + 5u] = vec4f(oct_n.x, oct_n.y, mat_f, inst_f);
        } else {
            accum[base_idx + 5u] = vec4f(0.5, 0.5, 0.0, 1.0);
        }
    }

    var sum_ed = vec3f(0.0);
    var sum_ei = vec3f(0.0);
    var sum_ls = vec3f(0.0);
    let rem_b = select(0u, max_bounces - 1u, max_bounces > 1u);
    let want_spec = pbr0.trans > 0.2 || pbr0.metal > 0.05 || pbr0.rough < 0.65 || pbr0.coat > 0.05;

    for (var s = 0u; s < batch_spp; s++) {
        let sample_idx = sample_offset + s;
        var rng = (gy * u32(full_w) + gx) * 1973u + sample_idx * 26699u + 9277u;

        // 1. Pre-albedo direct diffuse irradiance + direct specular NEE
        let direct = evalDirectNEE(surf0, -dir0, &rng);
        sum_ed += direct.e_direct;
        var ls_sample = direct.l_spec_direct;

        // 2. Single unified secondary trace loop (branch 0 = pre-albedo GI, branch 1 = spec/glass)
        if (rem_b > 0u) {
            let n_branches = select(1u, 2u, want_spec);
            for (var br = 0u; br < n_branches; br++) {
                var sec_orig = surf0.pos + surf0.n * 0.0015;
                var sec_dir = vec3f(0.0, 1.0, 0.0);
                var sec_tp = vec3f(1.0);
                var branch_on = false;

                if (br == 0u) {
                    if (pbr0.trans < 0.85) {
                        sec_dir = sampleCosHemi(surf0.n, pcg(&rng), pcg(&rng));
                        sec_tp = vec3f(1.0 - pbr0.trans); // Pre-albedo diffuse throughput
                        branch_on = true;
                    }
                } else if (pbr0.trans > 0.2) {
                    let eta = select(pbr0.ior, 1.0 / pbr0.ior, surf0.front);
                    let cosI = clamp(dot(-dir0, surf0.n), 0.0, 1.0);
                    let r0 = (1.0 - pbr0.ior) / (1.0 + pbr0.ior);
                    let f = r0 * r0 + (1.0 - r0 * r0) * pow(max(1e-6, 1.0 - cosI), 5.0);
                    let refr = refract(dir0, surf0.n, eta);
                    if (length(refr) < 0.01 || pcg(&rng) < f) {
                        sec_dir = safeNorm3(reflect(dir0, sampleGGX(surf0.n, pbr0.rough * 0.4, pcg(&rng), pcg(&rng))));
                        sec_tp = vec3f(1.0);
                    } else {
                        sec_orig = surf0.pos - surf0.n * 0.002;
                        sec_dir = safeNorm3(refr);
                        sec_tp = mix(vec3f(1.0), pbr0.color, 0.35);
                    }
                    branch_on = true;
                } else {
                    let cosV = clamp(dot(-dir0, surf0.n), 0.0, 1.0);
                    let f0_v = mix(vec3f(0.04), pbr0.color, pbr0.metal);
                    let hvec = sampleGGX(surf0.n, pbr0.rough, pcg(&rng), pcg(&rng));
                    let refl = reflect(dir0, hvec);
                    if (dot(refl, surf0.n) > 0.0) {
                        sec_dir = safeNorm3(refl);
                        sec_tp = f0_v + (vec3f(1.0) - f0_v) * pow(max(1e-6, 1.0 - cosV), 5.0);
                        branch_on = true;
                    }
                }

                if (branch_on) {
                    let sec_rad = traceRadiance(sec_orig, sec_dir, sec_tp, rem_b, false, 0, &rng);
                    if (br == 0u) {
                        sum_ei += sec_rad;
                    } else {
                        ls_sample += sec_rad;
                    }
                }
            }
        }

        sum_ls += min(sanitize3(ls_sample), vec3f(r_clamp));
    }

    let p1 = accum[base_idx + 1u];
    let p2 = accum[base_idx + 2u];
    let p3 = accum[base_idx + 3u];
    accum[base_idx + 1u] = vec4f(p1.rgb + sum_ed, p1.w + f32(batch_spp));
    accum[base_idx + 2u] = vec4f(p2.rgb + sum_ei, p2.w + f32(batch_spp));
    accum[base_idx + 3u] = vec4f(p3.rgb + sum_ls, p3.w + f32(batch_spp));
}
