// Shared WGSL Core for Spatial Studio (studio-render & studio-pathtrace)
// Unified NaN-safe math, procedural noise, light attenuation (k = 0.15),
// per-mesh quantile edge/cavity masks, MaterialUniform, ResponseUniforms,
// AgX filmic tone mapping, octahedral normal packing, and demodulated evalResponse.

const STUDIO_LIGHT_ATTEN_K: f32 = 0.15;

struct MeshSurfaceStats {
    curv_p05: f32,
    curv_inv_span: f32,
    cav_p05: f32,
    cav_inv_span: f32,
}

struct MaterialUniform {
    baseRough: vec4f,          // rgb = base color, w = rough
    metalEmitAlphaCoat: vec4f, // x = metal, y = emit, z = alpha, w = coat
    coatTransIorSss: vec4f,    // x = coat_rough, y = trans, z = ior, w = sss
    bumpCutTexPad: vec4f,      // x = bump_scale, y = alpha_cut, z = normal_strength, w = has_alpha_cut
    emitColorHas: vec4f,       // rgb = emit_color, w = emit_has_color
    paramMeta: vec4u,          // x = param_offset, y = primary_tex_plus_1 (0 if none), z = 0, w = 0
}

struct ResponseUniforms {
    modeBandsSoftSpec: vec4f,  // x = mode (0=pbr,1=toon,2=cel,3=hatch,4=stipple,5=posterize,6=ink), y = bands, z = softness, w = spec_band
    shadowTintGi: vec4f,       // rgb = shadow_tint (linear), w = gi_weight
    inkColorWidth: vec4f,      // rgb = ink_color (linear), w = ink_width (px)
    inkTolsHatch: vec4f,       // x = ink_depth_tol, y = cos(radians(ink_normal_tol)), z = hatch_scale, w = 0.0
}

struct PbrEval {
    color: vec3f,
    rough: f32,
    metal: f32,
    emit: f32,
    emit_color: vec3f,
    emit_has_color: f32,
    alpha: f32,
    coat: f32,
    coat_rough: f32,
    trans: f32,
    ior: f32,
    sss: f32,
    bump: f32,
    bump_scale: f32,
    ao_mul: f32,
    alpha_cut: f32,
    normal_map: vec3f,
    has_normal_map: f32,
    normal_strength: f32,
}

struct GgxSplit {
    diff_irrad: f32,
    spec_rad: vec3f,
}

// ---- Unified Light Attenuation ----
fn evalLightAtten(dist: f32, radius: f32) -> f32 {
    let rad = max(radius, 1e-4);
    let r = clamp(dist / rad, 0.0, 1.0);
    let w = max(0.0, 1.0 - r * r);
    return (w * w) / (STUDIO_LIGHT_ATTEN_K + 4.0 * r * r);
}

// ---- Per-Mesh Quantile Edge & Cavity Masks ----
fn computeEdge(in_curv: f32, st: MeshSurfaceStats) -> f32 {
    return clamp((max(in_curv, 0.0) - st.curv_p05) * max(st.curv_inv_span, 0.0), 0.0, 1.0);
}

fn computeCavity(in_ao: f32, in_curv: f32, st: MeshSurfaceStats) -> f32 {
    if (st.cav_inv_span < 0.0) {
        return clamp(-in_curv * 2.0, 0.0, 1.0) * 0.5;
    }
    return clamp(((1.0 - in_ao) - st.cav_p05) * st.cav_inv_span, 0.0, 1.0);
}

// ---- NaN-Safe Math, Color & Procedural Noise Library ----
fn safeDiv(a: f32, b: f32) -> f32 {
    let denom = select(b, select(1e-6, -1e-6, b < 0.0), abs(b) < 1e-6);
    return a / denom;
}

fn safeDiv3(a: vec3f, b: vec3f) -> vec3f {
    return vec3f(safeDiv(a.x, b.x), safeDiv(a.y, b.y), safeDiv(a.z, b.z));
}

fn safeNorm3(v: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 < 1e-12) {
        return vec3f(0.0, 1.0, 0.0);
    }
    return v * inverseSqrt(l2);
}

fn sind(x: f32) -> f32 { return sin(radians(x)); }
fn cosd(x: f32) -> f32 { return cos(radians(x)); }
fn tand(x: f32) -> f32 { return tan(radians(x)); }
fn atan2d(y: f32, x: f32) -> f32 { return degrees(atan2(y, x)); }
fn modulo(x: f32, y: f32) -> f32 {
    let sy = select(y, select(1e-6, -1e-6, y < 0.0), abs(y) < 1e-6);
    return x - sy * floor(x / sy);
}
fn rand1(x: f32) -> f32 { return fract(sin(x * 12.9898 + 1.7) * 43758.5453); }
fn smoothstepSafe(lo: f32, hi: f32, x: f32) -> f32 {
    let diff = hi - lo;
    if (abs(diff) < 1e-6) {
        return select(1.0, 0.0, x < lo);
    }
    let t = clamp((x - lo) / diff, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn smootherstep(lo: f32, hi: f32, x: f32) -> f32 {
    let diff = hi - lo;
    if (abs(diff) < 1e-6) {
        return select(1.0, 0.0, x < lo);
    }
    let t = clamp((x - lo) / diff, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}
fn remap(x: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    let den = select(b - a, 1e-6, abs(b - a) < 1e-6);
    return c + (d - c) * ((x - a) / den);
}
fn luma3(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}
fn sanitize1(x: f32) -> f32 {
    return select(0.0, x, x == x && abs(x) < 1e20);
}
fn sanitize3(c: vec3f) -> vec3f {
    return vec3f(sanitize1(c.x), sanitize1(c.y), sanitize1(c.z));
}
fn linearToSrgb(c: vec3f) -> vec3f {
    let cl = clamp(sanitize3(c), vec3f(0.0), vec3f(1.0));
    return select(vec3f(0.0), pow(max(vec3f(1e-6), cl), vec3f(1.0 / 2.2)), cl > vec3f(1e-6));
}
fn srgbToLinear(c: vec3f) -> vec3f {
    let cl = clamp(c, vec3f(0.0), vec3f(1.0));
    return select(pow((cl + vec3f(0.055)) / 1.055, vec3f(2.4)), cl / 12.92, cl <= vec3f(0.04045));
}
fn hsvToLinearRgb(h: f32, s: f32, v: f32) -> vec3f {
    let k = vec3f(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3f(h) + k) * 6.0 - 3.0);
    let srgb = clamp(v, 0.0, 10.0) * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), clamp(s, 0.0, 1.0));
    return select(vec3f(0.0), pow(max(srgb, vec3f(1e-6)), vec3f(2.2)), srgb > vec3f(1e-6));
}

fn hash3(p: vec3f) -> f32 {
    var q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn noise3(x: f32, y: f32, z: f32) -> f32 {
    let p = vec3f(x, y, z);
    let i = floor(p);
    let f = fract(p);
    let t = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash3(i), hash3(i + vec3f(1, 0, 0)), t.x),
            mix(hash3(i + vec3f(0, 1, 0)), hash3(i + vec3f(1, 1, 0)), t.x), t.y),
        mix(mix(hash3(i + vec3f(0, 0, 1)), hash3(i + vec3f(1, 0, 1)), t.x),
            mix(hash3(i + vec3f(0, 1, 1)), hash3(i + vec3f(1, 1, 1)), t.x), t.y),
        t.z
    );
}

fn fbm3(x: f32, y: f32, z: f32) -> f32 {
    return 0.55 * noise3(x, y, z)
         + 0.30 * noise3(2.1 * x, 2.1 * y, 2.1 * z)
         + 0.15 * noise3(4.3 * x, 4.3 * y, 4.3 * z);
}

fn ridged3(x: f32, y: f32, z: f32) -> f32 {
    let n0 = 1.0 - abs(2.0 * noise3(x, y, z) - 1.0);
    let n1 = 1.0 - abs(2.0 * noise3(2.1 * x, 2.1 * y, 2.1 * z) - 1.0);
    let n2 = 1.0 - abs(2.0 * noise3(4.3 * x, 4.3 * y, 4.3 * z) - 1.0);
    return 0.55 * n0 + 0.30 * n1 + 0.15 * n2;
}

// Returns vec3f(dist_to_center, dist_to_edge, cell_hash)
fn voronoi3(x: f32, y: f32, z: f32) -> vec3f {
    let p = vec3f(x, y, z);
    let ip = floor(p);
    var f1 = 1e6;
    var f2 = 1e6;
    var cid = 0.0;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = ip + vec3f(f32(dx), f32(dy), f32(dz));
                let jitter = vec3f(
                    hash3(c + vec3f(1.1, 2.3, 3.7)),
                    hash3(c + vec3f(5.9, 7.1, 11.3)),
                    hash3(c + vec3f(13.7, 17.3, 19.1))
                );
                let d = length(c + jitter - p);
                if (d < f1) {
                    f2 = f1;
                    f1 = d;
                    cid = hash3(c + vec3f(31.1, 47.7, 61.3));
                } else if (d < f2) {
                    f2 = d;
                }
            }
        }
    }
    return vec3f(f1, max(0.0, f2 - f1), cid);
}

fn brickMask(u: f32, v: f32, mortar: f32) -> f32 {
    let row = floor(v);
    let su = fract(u + 0.5 * (row - 2.0 * floor(row * 0.5)));
    let sv = fract(v);
    let m = clamp(mortar, 0.005, 0.45);
    let bx = smoothstep(0.0, m, su) * smoothstep(0.0, m, 1.0 - su);
    let by = smoothstep(0.0, m, sv) * smoothstep(0.0, m, 1.0 - sv);
    return bx * by;
}

fn weaveMask(u: f32, v: f32) -> f32 {
    let cu = floor(u);
    let cv = floor(v);
    let fu = fract(u);
    let fv = fract(v);
    let parity = (cu + cv) - 2.0 * floor((cu + cv) * 0.5);
    let warp = sin(fu * 3.14159265) * (0.4 + 0.6 * sin(fv * 3.14159265));
    let weft = sin(fv * 3.14159265) * (0.4 + 0.6 * sin(fu * 3.14159265));
    return mix(warp, weft, parity);
}

// ---- Octahedral Unit-Normal Encoding (for Rgba8Unorm G-buffer attachment) ----
fn octEncode(n_in: vec3f) -> vec2f {
    let n = safeNorm3(n_in);
    let l1 = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy / l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (1.0 - abs(p.yx)) * vec2f(sx, sy);
    }
    return p * 0.5 + 0.5;
}

fn octDecode(e: vec2f) -> vec3f {
    let f = e * 2.0 - 1.0;
    var n = vec3f(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = clamp(-n.z, 0.0, 1.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return safeNorm3(n);
}

// ---- Analytic Pre-Albedo GGX Split (never divides by albedo!) ----
fn evalGGXSplit(
    n: vec3f,
    v: vec3f,
    l: vec3f,
    albedo: vec3f,
    rough: f32,
    metal: f32,
    coat: f32,
    coat_rough: f32,
    sss: f32
) -> GgxSplit {
    let nl = max(0.0, dot(n, l));
    let nv = max(0.001, dot(n, v));
    let h = safeNorm3(l + v);
    let nh = max(0.0, dot(n, h));
    let vh = max(0.0, dot(v, h));

    let a2 = max(0.0005, rough * rough * rough * rough);
    let d_den = nh * nh * (a2 - 1.0) + 1.0;
    let D = a2 / (3.14159265 * d_den * d_den);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let G = 0.25 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));

    let pow5 = pow(max(1e-6, 1.0 - clamp(vh, 0.0, 1.0)), 5.0);
    let f0 = mix(vec3f(0.04), albedo, metal);
    let F = f0 + (1.0 - f0) * pow5;
    // Dielectric Fresnel transmittance for diffuse layer (independent of albedo!)
    let F_diel = 0.04 + 0.96 * pow5;

    var spec = D * G * F;
    if (coat > 0.001) {
        let ca2 = max(0.0005, coat_rough * coat_rough * coat_rough * coat_rough);
        let cd = nh * nh * (ca2 - 1.0) + 1.0;
        let Dc = ca2 / (3.14159265 * cd * cd);
        spec += vec3f(Dc * 0.25 * F_diel * coat);
    }

    var diff_irrad = nl * (1.0 - F_diel) / 3.14159265;
    if (sss > 0.001) {
        let wrap = max(0.0, (dot(n, l) + 0.45) / 1.45);
        let back = pow(max(1e-6, clamp(dot(v, -l), 0.0, 1.0)), 3.0) * 0.45;
        diff_irrad += sss * (wrap * 0.22 + back * 0.35);
    }

    return GgxSplit(diff_irrad, nl * spec);
}

// ---- AgX-Inspired Filmic Tone Mapping ----
fn agxTonemap(x: vec3f) -> vec3f {
    let agx_mat = mat3x3f(
        0.84247906, 0.04232824, 0.04237565,
        0.07843360, 0.87846864, 0.07843360,
        0.07922375, 0.07916613, 0.87914297
    );
    let inv_mat = mat3x3f(
        1.19687900, -0.05289685, -0.05297163,
        -0.09802088, 1.15190313, -0.09804345,
        -0.09902974, -0.09896118, 1.15107367
    );
    var v = agx_mat * max(sanitize3(x), vec3f(0.0));
    v = clamp((log2(max(v, vec3f(1e-5))) + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0));
    let v2 = v * v;
    let v4 = v2 * v2;
    let sig = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
    return clamp(inv_mat * sig, vec3f(0.0), vec3f(1.0));
}

// ---- Demodulated Stylized Response Operator (Pre-Albedo Irradiance Space) ----
fn quantizeBand(val: f32, bands: f32, soft: f32) -> f32 {
    let n_steps = max(1.0, bands - 1.0);
    let scaled = clamp(val, 0.0, 1.0) * n_steps;
    let idx = floor(scaled);
    let frac = fract(scaled);
    let s = clamp(soft, 0.002, 0.48);
    let edge_t = smoothstep(0.5 - s, 0.5 + s, frac);
    return clamp((idx + edge_t) / n_steps, 0.0, 1.0);
}

fn evalResponse(
    resp: ResponseUniforms,
    albedo: vec3f,
    metal: f32,
    e_direct: vec3f,
    e_indirect: vec3f,
    l_spec: vec3f,
    l_emit: vec3f,
    l_trans: vec3f,
    px: vec2f
) -> vec3f {
    let mode = i32(round(resp.modeBandsSoftSpec.x));
    let alb = max(sanitize3(albedo), vec3f(0.0));
    let ed = max(sanitize3(e_direct), vec3f(0.0));
    let ei = max(sanitize3(e_indirect), vec3f(0.0));
    let ls = max(sanitize3(l_spec), vec3f(0.0));
    let le = max(sanitize3(l_emit), vec3f(0.0));
    let lt = max(sanitize3(l_trans), vec3f(0.0));

    // Mode 0: Unbiased PBR (exact algebraic identity)
    if (mode == 0) {
        return alb * (1.0 - metal) * (ed + ei) + ls + le + lt;
    }

    let bands = max(2.0, resp.modeBandsSoftSpec.y);
    let soft = clamp(resp.modeBandsSoftSpec.z, 0.002, 0.48);
    let spec_band = clamp(resp.modeBandsSoftSpec.w, 0.05, 0.99);
    let shadow_tint = max(sanitize3(resp.shadowTintGi.rgb), vec3f(0.0));
    let w_gi = clamp(resp.shadowTintGi.w, 0.0, 2.0);
    let hatch_scale = max(2.0, resp.inkTolsHatch.z);

    let e_tot = ed + w_gi * ei;
    let Y = luma3(e_tot);
    let C_e = select(vec3f(1.0), e_tot / max(Y, 1e-5), Y > 1e-5);
    // Perceptual HDR irradiance compression into [0, 1] tone drive:
    // keeps ambient-only cast shadows (ed == 0) cleanly in Band 0 while low-angle
    // grazing sunlight (e.g. SUN_Y=0.19) steps cleanly into Band 1 and full sun into Band 2.
    let y_raw = luma3(ed) * 1.85 + luma3(w_gi * ei) * 0.52;
    let y_drive = clamp(y_raw / (0.42 + 0.75 * y_raw), 0.0, 1.0);

    var r_val = quantizeBand(y_drive, bands, select(soft, soft * 0.5, mode == 2 || mode == 6));

    // Hatching (mode 3): screen-space multi-angle ink strokes driven by tone drive
    if (mode == 3) {
        let freq = hatch_scale * 0.045;
        let d1 = abs(fract((px.x + px.y) * freq) - 0.5);
        let d2 = abs(fract((px.x - px.y) * freq) - 0.5);
        let d3 = abs(fract(px.y * freq * 1.35) - 0.5);
        let s1 = smoothstep(0.08, 0.18, d1);
        let s2 = smoothstep(0.08, 0.18, d2);
        let s3 = smoothstep(0.06, 0.15, d3);
        var h_mask = 1.0;
        if (y_drive < 0.72) { h_mask = min(h_mask, mix(0.35, 1.0, s1)); }
        if (y_drive < 0.45) { h_mask = min(h_mask, mix(0.22, 1.0, s2)); }
        if (y_drive < 0.22) { h_mask = min(h_mask, mix(0.12, 1.0, s3)); }
        r_val = clamp(r_val * (0.25 + 0.75 * h_mask), 0.0, 1.0);
    }

    // Stippling (mode 4): screen-space halftone dots sized by darkness
    if (mode == 4) {
        let cell_p = px * (hatch_scale * 0.055);
        let cell_id = floor(cell_p);
        let local = fract(cell_p) - 0.5;
        let jit = (vec2f(hash3(vec3f(cell_id, 1.3)), hash3(vec3f(cell_id, 7.1))) - 0.5) * 0.22;
        let dist = length(local - jit);
        let dot_r = clamp((1.0 - y_drive) * 0.46, 0.0, 0.46);
        let dot_mask = smoothstep(dot_r - 0.05, dot_r + 0.05, dist);
        r_val = clamp(mix(0.14, 1.0, dot_mask) * (0.30 + 0.70 * r_val), 0.0, 1.0);
    }

    // Ink technical illustration (mode 6): clean high-key stepped shading
    let y_floor = select(0.20, 0.28, mode == 6);
    let e_lit_scale = select(1.28, 1.40, mode == 6);
    let e_stylized = mix(shadow_tint * y_floor + C_e * 0.12, C_e * (y_floor + e_lit_scale * r_val), clamp(r_val, 0.0, 1.0));

    // Specular banding (dielectric cel patch + banded metallic reflection)
    let sl = luma3(ls);
    let spec_col = select(vec3f(0.0), ls / max(sl, 1e-5), sl > 1e-5);
    let sl_drive = clamp(sl / (sl + 0.55), 0.0, 1.0);
    let spec_gate = smoothstep(spec_band - soft, spec_band + soft, sl_drive);
    let spec_diel = mix(ls * 0.18, spec_col * (0.55 + 0.55 * min(sl, 2.2)), spec_gate);
    let m_q = quantizeBand(clamp(sl / (sl + 0.85), 0.0, 1.0), bands, soft);
    let spec_metal = mix(alb * shadow_tint * 0.28, spec_col * (0.18 + 1.25 * m_q), m_q);
    let l_spec_out = mix(spec_diel, spec_metal, metal);

    var lit_rgb = alb * (1.0 - metal) * e_stylized + l_spec_out + lt;

    // Posterize (mode 5): hue-preserving luminance quantization on lit reflectance only
    // (emissive radiance `le` is added afterwards so dim flames/emitters stay bright & true-hue)
    if (mode == 5) {
        let p_steps = max(2.0, bands);
        let lit_l = luma3(lit_rgb);
        if (lit_l > 1e-5) {
            let l_n = clamp(lit_l / (lit_l + 0.85), 0.0, 1.0);
            let q_l = floor(l_n * p_steps + 0.5) / p_steps;
            let q_hdr = max(0.03, q_l * 1.45);
            lit_rgb = lit_rgb * (q_hdr / lit_l);
        }
    }

    return sanitize3(lit_rgb + le);
}
