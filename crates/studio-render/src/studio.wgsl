// spatial_studio PBR Rasterizer Shader (WGSL)
// Features: Multi-channel programmable PBR (albedo/ramp, rough, metal, coat, trans/IOR, SSS, bump, alpha_cut),
// baked vertex AO & curvature, world/local/normal/UV coordinates, 3D noise/fbm/ridged/voronoi/brick/weave,
// 2D procedural texture array, procedural Nishita/Studio IBL, PCF sun shadows, local point-light shadow atlas,
// GTAO, HDR bloom, AgX tone mapping, and diagnostic modes (lit, clay, wire, gbuf).

struct Light {
    positionRadius: vec4f, // xyz = pos, w = radius
    colorPower: vec4f,     // rgb = color, w = power
    shadowMeta: vec4f,     // x = shadow slot (-1 if none), y = far, z = bias, w = unused
}

struct MaterialUniform {
    baseRough: vec4f,      // rgb = base color, w = rough
    metalEmitAlphaCoat: vec4f, // x = metal, y = emit, z = alpha, w = coat
    coatTransIorSss: vec4f,    // x = coat_rough, y = trans, z = ior, w = sss
    bumpCutTexPad: vec4f,      // x = bump_scale, y = alpha_cut, z = normal_strength, w = has_alpha_cut
}

struct Frame {
    camera: mat4x4f,
    invCamera: mat4x4f,
    sunShadow: mat4x4f,
    eye: vec4f,            // xyz = eye, w = studio_ibl (1.0 or 0.0)
    camRight: vec4f,       // xyz = camera right basis (world), w = 0
    camUp: vec4f,          // xyz = camera up basis (world), w = 0
    sunDirStrength: vec4f, // xyz = dir toward sun, w = strength
    sunColorAmbient: vec4f,// rgb = sun color, w = ambient
    skyFog: vec4f,         // rgb = sky color, w = fog density
    envMeta: vec4f,        // x = has_envmap (1/0), y = env_exposure, z = env_rot_rad, w = env_bg (1/0)
    texLinearMask: vec4u,  // 128-bit mask: bit i == 1 -> texture layer i is linear (skip sRGB decode)
    cutLights: vec4f,      // xyz = max cut planes, w = num_lights
    cutMin: vec4f,         // xyz = min cut planes, w = unused
    lens: vec4f,           // x = near, y = far, z = ortho_span, w = persp_tan_half_fov
    timeParams: vec4f,     // x = time t, y = render_mode (0=lit,1=clay,2=wire,3=albedo,4=rough,5=normal,6=ao,7=curv,8=depth), z = width, w = height
    lights: array<Light, 32>,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> materials: array<MaterialUniform>;
@group(0) @binding(2) var sunShadowMap: texture_depth_2d;
@group(0) @binding(3) var localShadowAtlas: texture_depth_2d;
@group(0) @binding(4) var shadowSampler: sampler_comparison;
@group(0) @binding(5) var texArray: texture_2d_array<f32>;
@group(0) @binding(6) var texSampler: sampler;
@group(0) @binding(7) var hdrTex: texture_2d<f32>;
@group(0) @binding(8) var depthTex: texture_depth_multisampled_2d;
@group(0) @binding(9) var envTex: texture_2d<f32>;
@group(0) @binding(10) var envSampler: sampler;

// ---- Math & Procedural Noise Library ----
fn sind(x: f32) -> f32 { return sin(radians(x)); }
fn cosd(x: f32) -> f32 { return cos(radians(x)); }
fn tand(x: f32) -> f32 { return tan(radians(x)); }
fn atan2d(y: f32, x: f32) -> f32 { return degrees(atan2(y, x)); }
fn modulo(x: f32, y: f32) -> f32 { return x - y * floor(x / y); }
fn rand1(x: f32) -> f32 { return fract(sin(x * 12.9898 + 1.7) * 43758.5453); }
fn smootherstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = clamp((x - lo) / max(1e-6, hi - lo), 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}
fn remap(x: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    let den = select(b - a, 1e-6, abs(b - a) < 1e-6);
    return c + (d - c) * ((x - a) / den);
}
fn luma3(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}
fn sanitize3(c: vec3f) -> vec3f {
    return select(vec3f(0.0), c, c == c);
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

fn evalMaterial(
    mat_id: u32,
    in_local: vec3f,
    in_world: vec3f,
    in_normal: vec3f,
    in_uv: vec2f,
    in_ao: f32,
    in_curv: f32
) -> PbrEval {
    let m = materials[mat_id];
    var out = PbrEval(
        m.baseRough.rgb,
        m.baseRough.w,
        m.metalEmitAlphaCoat.x,
        m.metalEmitAlphaCoat.y,
        vec3f(0.0),
        0.0,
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
    return out;
}

// GPU-side vertex deformation evaluator (xyz = world-space displacement, w = 1.0 if active)
fn evalDeform(
    mat_id: u32,
    in_local: vec3f,
    in_world: vec3f,
    in_normal: vec3f,
    in_uv: vec2f,
    in_ao: f32,
    in_curv: f32
) -> vec4f {
    var d_out = vec3f(0.0);
    var is_active = 0.0;
    switch mat_id {
        // DEFORM_CASES
        default: {}
    }
    return vec4f(sanitize3(d_out), is_active);
}

// ---- Vertex & Shadow Passes ----
struct VertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) aoCurv: vec2f,
    @location(4) m0: vec4f,
    @location(5) m1: vec4f,
    @location(6) m2: vec4f,
    @location(7) matMeta: vec4u, // x = mat_id, y = inst_id
}

fn instWorld(v: VertexIn) -> vec3f {
    let m = mat3x3f(v.m0.xyz, v.m1.xyz, v.m2.xyz);
    return m * v.pos + vec3f(v.m0.w, v.m1.w, v.m2.w);
}

fn instNormal(v: VertexIn) -> vec3f {
    let a = v.m0.xyz;
    let b = v.m1.xyz;
    let c = v.m2.xyz;
    let cofactors = mat3x3f(cross(b, c), cross(c, a), cross(a, b));
    return normalize(cofactors * v.normal);
}

struct ShadowOut {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) local: vec3f,
    @location(2) normal: vec3f,
    @location(3) uv: vec2f,
    @location(4) aoCurv: vec2f,
    @location(5) @interpolate(flat) matId: u32,
}

@vertex fn castSunShadow(v: VertexIn) -> ShadowOut {
    var w = instWorld(v);
    let n = instNormal(v);
    let d0 = evalDeform(v.matMeta.x, v.pos, w, n, v.uv, v.aoCurv.x, v.aoCurv.y);
    w += d0.xyz;
    return ShadowOut(frame.sunShadow * vec4f(w, 1.0), w, v.pos, n, v.uv, v.aoCurv, v.matMeta.x);
}

@fragment fn clipShadow(i: ShadowOut) {
    if (any(i.world > frame.cutLights.xyz) || any(i.world < frame.cutMin.xyz)) { discard; }
    if (materials[i.matId].bumpCutTexPad.w > 0.5) {
        let pbr = evalMaterial(i.matId, i.local, i.world, normalize(i.normal), i.uv, i.aoCurv.x, i.aoCurv.y);
        if (pbr.alpha_cut > 0.0 && pbr.alpha < pbr.alpha_cut) { discard; }
    }
}

// Dual-paraboloid local point light shadow pass
struct LocalShadowUniform {
    lightPos: vec4f, // xyz = pos, w = far
    hemiSign: vec4f, // x = +1 or -1 hemisphere
}
@group(1) @binding(0) var<uniform> localShadow: LocalShadowUniform;

struct LocalShadowOut {
    @builtin(position) clip: vec4f,
    @location(0) clipZ: f32,
    @location(1) world: vec3f,
    @location(2) local: vec3f,
    @location(3) normal: vec3f,
    @location(4) uv: vec2f,
    @location(5) aoCurv: vec2f,
    @location(6) @interpolate(flat) matId: u32,
}

@vertex fn castLocalShadow(v: VertexIn) -> LocalShadowOut {
    var w = instWorld(v);
    let n = instNormal(v);
    let d0 = evalDeform(v.matMeta.x, v.pos, w, n, v.uv, v.aoCurv.x, v.aoCurv.y);
    w += d0.xyz;
    let d = w - localShadow.lightPos.xyz;
    let dist = length(d);
    let dir = d / max(dist, 1e-5);
    let hemi = dir.z * localShadow.hemiSign.x;
    let denom = max(0.05, 1.0 + hemi);
    let px = (dir.x * localShadow.hemiSign.x) / denom;
    let py = dir.y / denom;
    let depth = clamp(dist / max(localShadow.lightPos.w, 0.01), 0.0, 1.0);
    return LocalShadowOut(vec4f(px, py, depth, 1.0), hemi, w, v.pos, n, v.uv, v.aoCurv, v.matMeta.x);
}

@fragment fn clipLocalShadow(i: LocalShadowOut) {
    if (i.clipZ < -0.15) { discard; }
    if (materials[i.matId].bumpCutTexPad.w > 0.5) {
        let pbr = evalMaterial(i.matId, i.local, i.world, normalize(i.normal), i.uv, i.aoCurv.x, i.aoCurv.y);
        if (pbr.alpha_cut > 0.0 && pbr.alpha < pbr.alpha_cut) { discard; }
    }
}

// ---- Main PBR Pass ----
struct FragIn {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) local: vec3f,
    @location(2) normal: vec3f,
    @location(3) uv: vec2f,
    @location(4) aoCurv: vec2f,
    @location(5) @interpolate(flat) matId: u32,
}

@vertex fn vsMain(v: VertexIn) -> FragIn {
    var w = instWorld(v);
    var n = instNormal(v);
    let d0 = evalDeform(v.matMeta.x, v.pos, w, n, v.uv, v.aoCurv.x, v.aoCurv.y);
    if (d0.w > 0.5) {
        let p0 = w + d0.xyz;
        let ln = normalize(v.normal);
        let lup = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(ln.y) < 0.99);
        let lt1 = normalize(cross(lup, ln));
        let lt2 = cross(ln, lt1);
        let m3 = mat3x3f(v.m0.xyz, v.m1.xyz, v.m2.xyz);
        let eps1 = 0.015 / max(0.05, length(m3 * lt1));
        let eps2 = 0.015 / max(0.05, length(m3 * lt2));
        let wt1 = m3 * (lt1 * eps1);
        let wt2 = m3 * (lt2 * eps2);
        let d1 = evalDeform(v.matMeta.x, v.pos + lt1 * eps1, w + wt1, n, v.uv, v.aoCurv.x, v.aoCurv.y);
        let d2 = evalDeform(v.matMeta.x, v.pos + lt2 * eps2, w + wt2, n, v.uv, v.aoCurv.x, v.aoCurv.y);
        let dp1 = (w + wt1 + d1.xyz) - p0;
        let dp2 = (w + wt2 + d2.xyz) - p0;
        var new_n = cross(dp1, dp2);
        if (dot(new_n, n) < 0.0) { new_n = -new_n; }
        if (length(new_n) > 1e-6) { n = normalize(new_n); }
        w = p0;
    }
    return FragIn(
        frame.camera * vec4f(w, 1.0),
        w,
        v.pos,
        n,
        v.uv,
        v.aoCurv,
        v.matMeta.x
    );
}

fn sunVisibility(p: vec3f, n: vec3f) -> f32 {
    let bias = max(0.0004, 0.002 * (1.0 - max(0.0, dot(n, frame.sunDirStrength.xyz))));
    let s = frame.sunShadow * vec4f(p + n * 0.004, 1.0);
    let uv = s.xy * vec2f(0.5, -0.5) + 0.5;
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return 1.0; }
    let texel = 1.0 / vec2f(textureDimensions(sunShadowMap));
    var sum = 0.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            sum += textureSampleCompareLevel(
                sunShadowMap, shadowSampler, uv + texel * vec2f(f32(i), f32(j)), s.z - bias
            );
        }
    }
    return sum / 9.0;
}

// Dual-paraboloid atlas lookup: 4 shadow-casting lights x 2 hemispheres = 4x2 grid in atlas
fn localLightVisibility(light: Light, p: vec3f, n: vec3f) -> f32 {
    let slot = i32(round(light.shadowMeta.x));
    if (slot < 0 || slot >= 4) { return 1.0; }
    let d = (p + n * 0.008) - light.positionRadius.xyz;
    let dist = length(d);
    let farPlane = light.shadowMeta.y;
    if (dist >= farPlane) { return 0.0; }
    let dir = d / max(dist, 1e-5);
    let hemi = select(-1.0, 1.0, dir.z >= 0.0);
    let col = f32(slot);
    let row = select(1.0, 0.0, dir.z >= 0.0);
    let denom = 1.0 + dir.z * hemi;
    let px = (dir.x * hemi) / denom;
    let py = dir.y / denom;
    let local_uv = vec2f(px * 0.5 + 0.5, 0.5 - py * 0.5);
    let atlas_uv = (vec2f(col, row) + clamp(local_uv, vec2f(0.01), vec2f(0.99))) / vec2f(4.0, 2.0);
    let cmp_depth = clamp(dist / farPlane, 0.0, 1.0) - 0.006;
    return textureSampleCompareLevel(localShadowAtlas, shadowSampler, atlas_uv, cmp_depth);
}

fn dirToEquirectUv(dir: vec3f) -> vec2f {
    let d = normalize(dir);
    let phi = atan2(d.x, -d.z) + frame.envMeta.z;
    let u = fract(phi / 6.2831853 + 0.5);
    let v = clamp(acos(clamp(d.y, -1.0, 1.0)) / 3.14159265, 0.002, 0.998);
    return vec2f(u, v);
}

// Equirectangular HDRI (7-mip prefiltered) OR procedural Nishita/Studio IBL environment
fn sampleEnvIBL(dir: vec3f, rough: f32) -> vec3f {
    let d = normalize(dir);
    if (frame.envMeta.x > 0.5) {
        let uv = dirToEquirectUv(d);
        let lod = clamp(rough * rough * 5.2 + rough * 0.8, 0.0, 6.0);
        return textureSampleLevel(envTex, envSampler, uv, lod).rgb * frame.envMeta.y;
    }
    let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    if (frame.eye.w > 0.5) {
        // High-contrast 3-softbox studio dome for crisp hero-asset reflections
        let base = mix(vec3f(0.14, 0.14, 0.16), vec3f(0.42, 0.46, 0.52), smoothstep(0.35, 0.85, up));
        let sharpness = mix(28.0, 2.0, rough * rough);
        let key = pow(max(1e-6, dot(d, normalize(vec3f(0.6, 0.72, 0.35)))), sharpness) * vec3f(1.8, 1.72, 1.58);
        let fill = pow(max(1e-6, dot(d, normalize(vec3f(-0.75, 0.45, 0.48)))), sharpness * 0.6) * vec3f(0.65, 0.82, 1.15);
        let rim = pow(max(1e-6, dot(d, normalize(vec3f(-0.15, 0.5, -0.85)))), sharpness * 0.9) * vec3f(1.0, 0.95, 0.85);
        return base + (key + fill + rim) * (1.0 - 0.55 * rough);
    }
    let ground = frame.skyFog.rgb * 0.38 + vec3f(0.05, 0.045, 0.04);
    let horizon = mix(frame.skyFog.rgb * 1.35, frame.sunColorAmbient.rgb * 0.55, 0.25);
    let zenith = frame.skyFog.rgb * 1.15 + vec3f(0.06, 0.12, 0.22);
    var sky = mix(ground, horizon, smoothstep(-0.22, 0.06, d.y));
    sky = mix(sky, zenith, smoothstep(0.04, 0.72, d.y));
    let sunAmt = max(1e-6, dot(d, frame.sunDirStrength.xyz));
    let sunPow = mix(96.0, 3.0, rough * rough);
    sky += frame.sunColorAmbient.rgb * frame.sunDirStrength.w * 0.22 * pow(sunAmt, sunPow);
    return sky;
}

fn evalGGX(n: vec3f, v: vec3f, l: vec3f, albedo: vec3f, rough: f32, metal: f32, coat: f32, coat_rough: f32, sss: f32) -> vec3f {
    let nl = max(0.0, dot(n, l));
    let nv = max(0.001, dot(n, v));
    let h = normalize(l + v);
    let nh = max(0.0, dot(n, h));
    let vh = max(0.0, dot(v, h));

    let a2 = max(0.0005, rough * rough * rough * rough);
    let d_den = nh * nh * (a2 - 1.0) + 1.0;
    let D = a2 / (3.14159265 * d_den * d_den);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let G = 0.25 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));
    let f0 = mix(vec3f(0.04), albedo, metal);
    let F = f0 + (1.0 - f0) * pow(max(1e-6, 1.0 - clamp(vh, 0.0, 1.0)), 5.0);

    var spec = D * G * F;
    let diff = (1.0 - F) * (1.0 - metal) * albedo / 3.14159265;

    // Optional clearcoat GGX lobe
    if (coat > 0.001) {
        let ca2 = max(0.0005, coat_rough * coat_rough * coat_rough * coat_rough);
        let cd = nh * nh * (ca2 - 1.0) + 1.0;
        let Dc = ca2 / (3.14159265 * cd * cd);
        let Fc = 0.04 + 0.96 * pow(max(1e-6, 1.0 - clamp(vh, 0.0, 1.0)), 5.0);
        spec += vec3f(Dc * 0.25 * Fc * coat);
    }

    var direct = nl * (diff + spec);
    // Wrap diffuse + back-scatter approximation for leaves, wax, marble, skin
    if (sss > 0.001) {
        let wrap = max(0.0, (dot(n, l) + 0.45) / 1.45);
        let back = pow(max(1e-6, clamp(dot(v, -l), 0.0, 1.0)), 3.0) * 0.45;
        direct += albedo * sss * (wrap * 0.22 + back * 0.35);
    }
    return direct;
}

@fragment fn fsMain(i: FragIn, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    if (any(i.world > frame.cutLights.xyz) || any(i.world < frame.cutMin.xyz)) { discard; }
    var n = normalize(select(-i.normal, i.normal, front));
    let mode = i32(round(frame.timeParams.y));

    let pbr = evalMaterial(i.matId, i.local, i.world, n, i.uv, i.aoCurv.x, i.aoCurv.y);
    if (pbr.alpha_cut > 0.0 && pbr.alpha < pbr.alpha_cut) { discard; }

    // Screen-space UV Jacobian tangent-space normal mapping (OpenGL tangent convention: +X right, +Y up, +Z out)
    if (pbr.has_normal_map > 0.5 && pbr.normal_strength > 1e-4) {
        let dp1 = dpdx(i.world);
        let dp2 = dpdy(i.world);
        let duv1 = dpdx(i.uv);
        let duv2 = dpdy(i.uv);
        let det_uv = duv1.x * duv2.y - duv1.y * duv2.x;
        if (abs(det_uv) > 1e-10) {
            let inv_det = 1.0 / det_uv;
            let t_raw = (dp1 * duv2.y - dp2 * duv1.y) * inv_det;
            let b_raw = (dp2 * duv1.x - dp1 * duv2.x) * inv_det;
            let t_perp = t_raw - n * dot(n, t_raw);
            let b_perp = b_raw - n * dot(n, b_raw);
            if (length(t_perp) > 1e-6 && length(b_perp) > 1e-6) {
                let T = normalize(t_perp);
                let B = normalize(b_perp);
                var map_n = pbr.normal_map * 2.0 - vec3f(1.0);
                map_n = normalize(vec3f(map_n.xy * pbr.normal_strength, max(0.05, map_n.z)));
                n = normalize(T * map_n.x - B * map_n.y + n * map_n.z);
            }
        }
    }

    // Screen-space derivative bump mapping
    if (abs(pbr.bump_scale) > 1e-6) {
        let dx = dpdx(i.world);
        let dy = dpdy(i.world);
        let db = vec2f(dpdx(pbr.bump), dpdy(pbr.bump));
        let a = cross(dy, n);
        let b = cross(n, dx);
        let det = dot(dx, a);
        if (abs(det) > 1e-10) {
            n = normalize(n - pbr.bump_scale * (db.x * a + db.y * b) / det);
        }
    }

    // Diagnostic inspection modes (G-buffer & Clay/Wire)
    if (mode == 3) { return vec4f(sanitize3(pbr.color), 1.0); }
    if (mode == 4) { return vec4f(vec3f(pbr.rough), 1.0); }
    if (mode == 5) { return vec4f(n * 0.5 + 0.5, 1.0); }
    if (mode == 6) { return vec4f(vec3f(pbr.ao_mul), 1.0); }
    if (mode == 7) {
        let c = i.aoCurv.y;
        return vec4f(vec3f(max(0.0, c), 0.25, max(0.0, -c)), 1.0);
    }
    if (mode == 8) {
        let d = clamp(distance(frame.eye.xyz, i.world) / max(frame.lens.y, 1.0), 0.0, 1.0);
        return vec4f(vec3f(1.0 - d), 1.0);
    }

    let v = normalize(frame.eye.xyz - i.world);

    // Clay / Wireframe sculptor mode
    if (mode == 1 || mode == 2) {
        let clayCol = vec3f(0.58, 0.56, 0.53);
        let sunVis = sunVisibility(i.world, n);
        var c = clayCol * (0.34 * sampleEnvIBL(n, 0.9) * pbr.ao_mul);
        c += frame.sunColorAmbient.rgb * frame.sunDirStrength.w * 0.65 * sunVis *
             evalGGX(n, v, frame.sunDirStrength.xyz, clayCol, 0.55, 0.0, 0.0, 0.2, 0.0);
        // Subtle curvature crease highlight
        c *= 1.0 + i.aoCurv.y * 0.14;
        if (mode == 2) {
            let edge = clamp(length(fwidth(n)) * 2.2, 0.0, 1.0);
            c = mix(c, vec3f(0.06, 0.09, 0.14), edge * 0.65);
        }
        return vec4f(sanitize3(c), 1.0);
    }

    // Architectural section-cut pochè shading on interior backfaces revealed by cut planes
    let cutActive = any(frame.cutLights.xyz < vec3f(1e5)) || any(frame.cutMin.xyz > vec3f(-1e5));
    if (cutActive && !front && pbr.trans <= 0.01) {
        let pocheBase = mix(pbr.color * 0.30, vec3f(0.14, 0.14, 0.15), 0.50);
        let wrap = 0.45 + 0.55 * max(0.0, dot(n, frame.sunDirStrength.xyz));
        let pocheRgb = pocheBase * (0.55 + 0.45 * frame.sunColorAmbient.w * wrap) * (0.5 + 0.5 * pbr.ao_mul);
        let fog = 1.0 - exp(-frame.skyFog.w * distance(frame.eye.xyz, i.world));
        return vec4f(sanitize3(mix(pocheRgb, frame.skyFog.rgb, fog)), 1.0);
    }

    // Full Multi-Channel PBR + HDRI/Procedural IBL + Sun & Local Shadows
    let refl = reflect(-v, n);
    let envDiff = sampleEnvIBL(n, 0.95);
    let envSpec = sampleEnvIBL(refl, pbr.rough);
    let f0 = mix(vec3f(0.04), pbr.color, pbr.metal);
    let fresnel = f0 + (max(vec3f(1.0 - pbr.rough), f0) - f0) * pow(max(1e-6, 1.0 - clamp(dot(n, v), 0.0, 1.0)), 5.0);

    var rgb = pbr.color * (1.0 - pbr.metal) * envDiff * frame.sunColorAmbient.w * pbr.ao_mul;
    rgb += envSpec * fresnel * frame.sunColorAmbient.w * (0.45 + 0.55 * pbr.ao_mul);
    if (pbr.coat > 0.001) {
        let coatEnv = sampleEnvIBL(refl, pbr.coat_rough);
        let fc = 0.04 + 0.96 * pow(max(1e-6, 1.0 - clamp(dot(n, v), 0.0, 1.0)), 5.0);
        rgb += coatEnv * fc * pbr.coat * frame.sunColorAmbient.w;
    }
    rgb += select(pbr.color * pbr.emit, pbr.emit_color, pbr.emit_has_color > 0.5);

    // Directional Sun with PCF shadow
    let sunVis = sunVisibility(i.world, n);
    rgb += frame.sunColorAmbient.rgb * frame.sunDirStrength.w * sunVis *
           evalGGX(n, v, frame.sunDirStrength.xyz, pbr.color, pbr.rough, pbr.metal, pbr.coat, pbr.coat_rough, pbr.sss);

    // Local point lights with dual-paraboloid shadow atlas
    let nLights = u32(frame.cutLights.w);
    for (var li = 0u; li < nLights; li++) {
        let light = frame.lights[li];
        let delta = light.positionRadius.xyz - i.world;
        let dist = length(delta);
        let r = dist / light.positionRadius.w;
        if (r >= 1.0) { continue; }
        let falloff = max(0.0, 1.0 - r * r);
        let atten = falloff * falloff / (0.15 + 4.0 * r * r);
        let vis = localLightVisibility(light, i.world, n);
        let ldir = delta / max(dist, 1e-5);
        rgb += light.colorPower.rgb * light.colorPower.w * atten * vis *
               evalGGX(n, v, ldir, pbr.color, pbr.rough, pbr.metal, pbr.coat, pbr.coat_rough, pbr.sss);
    }

    // Physical Fresnel opacity boost for transmissive glass/water
    var outAlpha = pbr.alpha;
    if (pbr.trans > 0.01) {
        let refr = refract(-v, n, 1.0 / pbr.ior);
        let refrEnv = sampleEnvIBL(select(refl, refr, length(refr) > 0.01), pbr.rough * 0.5);
        let fGlass = 0.04 + 0.96 * pow(max(1e-6, 1.0 - clamp(dot(n, v), 0.0, 1.0)), 5.0);
        rgb = mix(refrEnv * pbr.color + rgb * 0.35, rgb + envSpec * 0.6, fGlass);
        outAlpha = clamp(mix(1.0 - pbr.trans * 0.78, 0.96, fGlass), 0.12, 1.0);
    }

    // Exponential distance fog
    let fog = 1.0 - exp(-frame.skyFog.w * distance(frame.eye.xyz, i.world));
    return vec4f(sanitize3(mix(rgb, frame.skyFog.rgb, fog)), outAlpha);
}

// ---- Equirectangular HDRI Skybox Pass ----
struct SkyOut {
    @builtin(position) clip: vec4f,
    @location(0) ndc: vec2f,
}

@vertex fn vsSky(@builtin(vertex_index) id: u32) -> SkyOut {
    let xy = vec2f(f32((id << 1u) & 2u), f32(id & 2u)) * 2.0 - 1.0;
    return SkyOut(vec4f(xy, 0.99999, 1.0), xy);
}

@fragment fn fsSky(i: SkyOut) -> @location(0) vec4f {
    let mode = i32(round(frame.timeParams.y));
    if (mode != 0 || frame.envMeta.x < 0.5 || frame.envMeta.w < 0.5) { discard; }
    let p_near = frame.invCamera * vec4f(i.ndc, 0.0, 1.0);
    let p_far = frame.invCamera * vec4f(i.ndc, 1.0, 1.0);
    let dir = normalize(p_far.xyz / p_far.w - p_near.xyz / p_near.w);
    let uv = dirToEquirectUv(dir);
    let col = textureSampleLevel(envTex, envSampler, uv, 0.35).rgb * frame.envMeta.y;
    return vec4f(sanitize3(col), 1.0);
}

// ---- Post-Processing: GTAO + Bloom + AgX Filmic Tone Mapping ----
@vertex fn vsFullscreen(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    let xy = vec2f(f32((id << 1u) & 2u), f32(id & 2u));
    return vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
}

fn viewDepth(p: vec2i) -> f32 {
    let dim = vec2i(textureDimensions(depthTex));
    let z = textureLoad(depthTex, clamp(p, vec2i(0), dim - 1), 0);
    let n = frame.lens.x;
    let f = frame.lens.y;
    return select(mix(n, f, z), n * f / (f - z * (f - n)), frame.lens.w > 0.0);
}

fn gtao(p: vec2i, side: f32) -> f32 {
    let z = viewDepth(p);
    if (z >= frame.lens.y * 0.998) { return 1.0; }
    let scale = 2.0 * (frame.lens.z + frame.lens.w * z) / side;
    let s1 = vec2f(viewDepth(p + vec2i(1, 0)) - z, viewDepth(p + vec2i(0, 1)) - z);
    let s2 = vec2f(z - viewDepth(p - vec2i(1, 0)), z - viewDepth(p - vec2i(0, 1)));
    let slope = select(s1, s2, abs(s1) > abs(s2));
    let n = normalize(vec3f(slope, scale));
    var sum = 0.0;
    for (var i = 0; i < 16; i++) {
        let a = f32(i) * 2.3999632;
        let step = vec2i(round(vec2f(cos(a), sin(a)) * (1.5 + f32(i * i) * side * 0.0001)));
        let diff = vec3f(vec2f(step) * scale, z - viewDepth(p + step));
        let d = length(diff);
        if (d > 1e-5) {
            sum += max(0.0, dot(n, diff) / d - 0.07) * (1.0 - smoothstep(0.0, side * scale * 0.07, d));
        }
    }
    return clamp(1.0 - sum * 0.105, 0.42, 1.0);
}

// AgX-inspired punchy filmic curve (preserves highlight hue cleanly without ACES orange clipping)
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

@fragment fn fsFinish(@builtin(position) pt: vec4f) -> @location(0) vec4f {
    let p = vec2i(pt.xy);
    let dim = vec2i(textureDimensions(hdrTex));
    let mode = i32(round(frame.timeParams.y));
    let raw = sanitize3(textureLoad(hdrTex, p, 0).rgb);
    if (mode >= 3) {
        // Diagnostic G-buffer modes bypass tonemapping/bloom
        return vec4f(linearToSrgb(raw), 1.0);
    }
    var color = raw * gtao(p, f32(dim.y));
    var bloom = vec3f(0.0);
    for (var i = 0; i < 16; i++) {
        let a = f32(i) * 2.3999632;
        let off = vec2i(vec2f(cos(a), sin(a)) * f32(i + 1) * f32(dim.y) * 0.0014);
        let sc = sanitize3(textureLoad(hdrTex, clamp(p + off, vec2i(0), dim - 1), 0).rgb);
        bloom += clamp(sc - 1.35, vec3f(0.0), vec3f(6.0));
    }
    let mapped = agxTonemap(color + bloom * 0.016);
    return vec4f(linearToSrgb(mapped), 1.0);
}
