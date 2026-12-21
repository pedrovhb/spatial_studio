// spatial_studio PBR & Stylized Rasterizer Shader (WGSL)
// Concatenated after `common.wgsl` by studio-render/src/lib.rs.
// Features: Multi-channel layered PBR + hoisted mat_params + MeshSurfaceStats edge/cavity,
// 6 intrinsic AOVs (albedo, normal, direct, shadow, indirect, final), demodulated stylized
// response (pbr/toon/cel/hatch/stipple/posterize/ink), 12 B/sample MSAA + normal/ID G-buffer
// for Sobel ink outlines, PCF sun shadows, dual-paraboloid local shadows, HDRI IBL, GTAO, AgX.

struct Light {
    positionRadius: vec4f, // xyz = pos, w = radius
    colorPower: vec4f,     // rgb = color, w = power
    shadowMeta: vec4f,     // x = shadow slot (-1 if none), y = far, z = bias, w = unused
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
    timeParams: vec4f,     // x = time t, y = render_mode (0=lit..11=aov_indirect), z = width, w = height
    response: ResponseUniforms,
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
@group(0) @binding(11) var<storage, read> mat_params: array<vec4f>;
@group(0) @binding(12) var<storage, read> mesh_stats: array<MeshSurfaceStats>;
@group(0) @binding(13) var gbufTex: texture_2d<f32>;
@group(0) @binding(14) var bloomTex: texture_2d<f32>;
@group(0) @binding(15) var bloomSampler: sampler;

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

// GPU-side vertex deformation evaluator (xyz = world-space displacement, w = 1.0 if active)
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

// ---- Vertex & Shadow Passes ----
struct VertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) aoCurv: vec2f,
    @location(4) m0: vec4f,
    @location(5) m1: vec4f,
    @location(6) m2: vec4f,
    @location(7) matMeta: vec4u, // x = mat_id, y = inst_id, z = mesh_id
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
    return safeNorm3(cofactors * v.normal);
}

struct ShadowOut {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) local: vec3f,
    @location(2) normal: vec3f,
    @location(3) uv: vec2f,
    @location(4) aoCurv: vec2f,
    @location(5) @interpolate(flat) matId: u32,
    @location(6) @interpolate(flat) meshId: u32,
}

@vertex fn castSunShadow(v: VertexIn) -> ShadowOut {
    var w = instWorld(v);
    let n = instNormal(v);
    let d0 = evalDeform(v.matMeta.x, v.matMeta.z, v.pos, w, n, v.uv, v.aoCurv.x, v.aoCurv.y);
    w += d0.xyz;
    return ShadowOut(frame.sunShadow * vec4f(w, 1.0), w, v.pos, n, v.uv, v.aoCurv, v.matMeta.x, v.matMeta.z);
}

@fragment fn clipShadow(i: ShadowOut) {
    if (any(i.world > frame.cutLights.xyz) || any(i.world < frame.cutMin.xyz)) { discard; }
    if (materials[i.matId].bumpCutTexPad.w > 0.5) {
        let pbr = evalMaterial(i.matId, i.meshId, i.local, i.world, safeNorm3(i.normal), i.uv, i.aoCurv.x, i.aoCurv.y);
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
    @location(7) @interpolate(flat) meshId: u32,
}

@vertex fn castLocalShadow(v: VertexIn) -> LocalShadowOut {
    var w = instWorld(v);
    let n = instNormal(v);
    let d0 = evalDeform(v.matMeta.x, v.matMeta.z, v.pos, w, n, v.uv, v.aoCurv.x, v.aoCurv.y);
    w += d0.xyz;
    let d = w - localShadow.lightPos.xyz;
    let dist = length(d);
    let dir = d / max(dist, 1e-5);
    let hemi = dir.z * localShadow.hemiSign.x;
    let denom = max(0.05, 1.0 + hemi);
    let px = (dir.x * localShadow.hemiSign.x) / denom;
    let py = dir.y / denom;
    let depth = clamp(dist / max(localShadow.lightPos.w, 0.01), 0.0, 1.0);
    return LocalShadowOut(vec4f(px, py, depth, 1.0), hemi, w, v.pos, n, v.uv, v.aoCurv, v.matMeta.x, v.matMeta.z);
}

@fragment fn clipLocalShadow(i: LocalShadowOut) {
    if (i.clipZ < -0.15) { discard; }
    if (any(i.world > frame.cutLights.xyz) || any(i.world < frame.cutMin.xyz)) { discard; }
    if (materials[i.matId].bumpCutTexPad.w > 0.5) {
        let pbr = evalMaterial(i.matId, i.meshId, i.local, i.world, safeNorm3(i.normal), i.uv, i.aoCurv.x, i.aoCurv.y);
        if (pbr.alpha_cut > 0.0 && pbr.alpha < pbr.alpha_cut) { discard; }
    }
}

// ---- Main PBR & Stylized Pass ----
struct FragIn {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) local: vec3f,
    @location(2) normal: vec3f,
    @location(3) uv: vec2f,
    @location(4) aoCurv: vec2f,
    @location(5) @interpolate(flat) matId: u32,
    @location(6) @interpolate(flat) instId: u32,
    @location(7) @interpolate(flat) meshId: u32,
    @location(8) @interpolate(flat) inkEnabled: u32,
}

struct FragOut {
    @location(0) color: vec4f,
    @location(1) gbuf: vec4f, // rg = octEncode(n_geom), b = (matId+1)/255 (0 = sky/no_ink), a = instHash/255 (1.0 = no_ink)
}

@vertex fn vsMain(v: VertexIn) -> FragIn {
    var w = instWorld(v);
    var n = instNormal(v);
    let d0 = evalDeform(v.matMeta.x, v.matMeta.z, v.pos, w, n, v.uv, v.aoCurv.x, v.aoCurv.y);
    if (d0.w > 0.5) {
        let p0 = w + d0.xyz;
        let ln = safeNorm3(v.normal);
        let lup = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(ln.y) < 0.99);
        let lt1 = safeNorm3(cross(lup, ln));
        let lt2 = cross(ln, lt1);
        let m3 = mat3x3f(v.m0.xyz, v.m1.xyz, v.m2.xyz);
        let eps1 = 0.015 / max(0.05, length(m3 * lt1));
        let eps2 = 0.015 / max(0.05, length(m3 * lt2));
        let wt1 = m3 * (lt1 * eps1);
        let wt2 = m3 * (lt2 * eps2);
        let d1 = evalDeform(v.matMeta.x, v.matMeta.z, v.pos + lt1 * eps1, w + wt1, n, v.uv, v.aoCurv.x, v.aoCurv.y);
        let d2 = evalDeform(v.matMeta.x, v.matMeta.z, v.pos + lt2 * eps2, w + wt2, n, v.uv, v.aoCurv.x, v.aoCurv.y);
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
        v.matMeta.x,
        v.matMeta.y,
        v.matMeta.z,
        v.matMeta.w
    );
}

fn sunVisibility(p: vec3f, n: vec3f) -> f32 {
    // Derive 1 / (far - near) directly from ortho sunShadow row 2 so deep all_bounds
    // shadow frustums (e.g. overhanging roofs or distant hills) do not peter-pan.
    let inv_z_span = length(vec3f(frame.sunShadow[0].z, frame.sunShadow[1].z, frame.sunShadow[2].z));
    let ndl = max(0.0, dot(n, frame.sunDirStrength.xyz));
    let world_bias = max(0.008, 0.032 * (1.0 - ndl));
    let bias = clamp(world_bias * inv_z_span, 0.00012, 0.0022);
    let s = frame.sunShadow * vec4f(p + n * 0.004, 1.0);
    let uv = s.xy * vec2f(0.5, -0.5) + 0.5;
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || s.z <= 0.0 || s.z >= 1.0) { return 1.0; }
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
    let d = safeNorm3(dir);
    let phi = atan2(d.x, -d.z) + frame.envMeta.z;
    let u = fract(phi / 6.2831853 + 0.5);
    let v = clamp(acos(clamp(d.y, -1.0, 1.0)) / 3.14159265, 0.002, 0.998);
    return vec2f(u, v);
}

// Equirectangular HDRI (7-mip prefiltered) OR procedural Nishita/Studio IBL environment
fn sampleEnvIBL(dir: vec3f, rough: f32) -> vec3f {
    let d = safeNorm3(dir);
    if (frame.envMeta.x > 0.5) {
        let uv = dirToEquirectUv(d);
        let lod = clamp(rough * rough * 5.2 + rough * 0.8, 0.0, 6.0);
        return textureSampleLevel(envTex, envSampler, uv, lod).rgb * frame.envMeta.y;
    }
    let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    if (frame.eye.w > 0.5) {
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

@fragment fn fsMain(i: FragIn, @builtin(front_facing) front: bool) -> FragOut {
    if (any(i.world > frame.cutLights.xyz) || any(i.world < frame.cutMin.xyz)) { discard; }
    var n = safeNorm3(select(-i.normal, i.normal, front));
    let n_geom = n;
    let mode = i32(round(frame.timeParams.y));

    let pbr = evalMaterial(i.matId, i.meshId, i.local, i.world, n, i.uv, i.aoCurv.x, i.aoCurv.y);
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
                map_n = safeNorm3(vec3f(map_n.xy * pbr.normal_strength, max(0.05, map_n.z)));
                n = safeNorm3(T * map_n.x - B * map_n.y + n * map_n.z);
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
            n = safeNorm3(n - pbr.bump_scale * (db.x * a + db.y * b) / det);
        }
    }

    // Encode UNBUMPED geometric normal into ink G-buffer so bump maps never flood ink lines.
    // When ink=0 (inkEnabled == 0u), mark gbuf as (0.5, 0.5, 0.0, 1.0) so evalInkEdge skips it.
    let gbuf = select(
        vec4f(0.5, 0.5, 0.0, 1.0),
        vec4f(
            octEncode(n_geom),
            f32(((i.matId % 254u) + 1u)) / 255.0,
            f32((((i.instId * 73u + 19u) % 254u) + 1u)) / 255.0
        ),
        i.inkEnabled != 0u
    );

    // Diagnostic inspection modes (G-buffer)
    if (mode == 3) { return FragOut(vec4f(sanitize3(pbr.color), 1.0), gbuf); }
    if (mode == 4) { return FragOut(vec4f(vec3f(pbr.rough), 1.0), gbuf); }
    if (mode == 5) { return FragOut(vec4f(n * 0.5 + 0.5, 1.0), gbuf); }
    if (mode == 6) { return FragOut(vec4f(vec3f(pbr.ao_mul), 1.0), gbuf); }
    if (mode == 7) {
        let c = i.aoCurv.y;
        return FragOut(vec4f(vec3f(max(0.0, c), 0.25, max(0.0, -c)), 1.0), gbuf);
    }
    if (mode == 8) {
        let d = clamp(distance(frame.eye.xyz, i.world) / max(frame.lens.y, 1.0), 0.0, 1.0);
        return FragOut(vec4f(vec3f(1.0 - d), 1.0), gbuf);
    }

    let v = safeNorm3(frame.eye.xyz - i.world);

    // Clay / Wireframe sculptor mode
    if (mode == 1 || mode == 2) {
        let clayCol = vec3f(0.58, 0.56, 0.53);
        let sunVis = sunVisibility(i.world, n);
        let clay_ggx = evalGGXSplit(n, v, frame.sunDirStrength.xyz, clayCol, 0.55, 0.0, 0.0, 0.2, 0.0);
        var c = clayCol * (0.34 * sampleEnvIBL(n, 0.9) * pbr.ao_mul);
        c += frame.sunColorAmbient.rgb * frame.sunDirStrength.w * 0.65 * sunVis *
             (clayCol * clay_ggx.diff_irrad + clay_ggx.spec_rad);
        c *= 1.0 + i.aoCurv.y * 0.14;
        if (mode == 2) {
            let edge = clamp(length(fwidth(n)) * 2.2, 0.0, 1.0);
            c = mix(c, vec3f(0.06, 0.09, 0.14), edge * 0.65);
        }
        return FragOut(vec4f(sanitize3(c), 1.0), gbuf);
    }

    // Architectural section-cut poche shading on interior backfaces revealed by cut planes
    let cutActive = any(frame.cutLights.xyz < vec3f(1e5)) || any(frame.cutMin.xyz > vec3f(-1e5));
    if (cutActive && !front && pbr.trans <= 0.01 && mode == 0) {
        let pocheBase = mix(pbr.color * 0.30, vec3f(0.14, 0.14, 0.15), 0.50);
        let wrap = 0.45 + 0.55 * max(0.0, dot(n, frame.sunDirStrength.xyz));
        let pocheRgb = pocheBase * (0.55 + 0.45 * frame.sunColorAmbient.w * wrap) * (0.5 + 0.5 * pbr.ao_mul);
        let fog = 1.0 - exp(-frame.skyFog.w * distance(frame.eye.xyz, i.world));
        return FragOut(vec4f(sanitize3(mix(pocheRgb, frame.skyFog.rgb, fog)), 1.0), gbuf);
    }

    // Analytic Pre-Albedo Irradiance & Specular Separation (NEVER divides by albedo!)
    let refl = reflect(-v, n);
    let envDiff = sampleEnvIBL(n, 0.95);
    let envSpec = sampleEnvIBL(refl, pbr.rough);
    let nv_clamped = clamp(dot(n, v), 0.0, 1.0);
    let f0 = mix(vec3f(0.04), pbr.color, pbr.metal);
    let fresnel = f0 + (max(vec3f(1.0 - pbr.rough), f0) - f0) * pow(max(1e-6, 1.0 - nv_clamped), 5.0);

    let e_indirect = envDiff * frame.sunColorAmbient.w * pbr.ao_mul;
    var l_spec_indirect = envSpec * fresnel * frame.sunColorAmbient.w * (0.45 + 0.55 * pbr.ao_mul);
    if (pbr.coat > 0.001) {
        let coatEnv = sampleEnvIBL(refl, pbr.coat_rough);
        let fc = 0.04 + 0.96 * pow(max(1e-6, 1.0 - nv_clamped), 5.0);
        l_spec_indirect += coatEnv * fc * pbr.coat * frame.sunColorAmbient.w;
    }
    let l_emit = select(pbr.color * pbr.emit, pbr.emit_color, pbr.emit_has_color > 0.5);

    var e_direct = vec3f(0.0);
    var l_spec_direct = vec3f(0.0);
    var vis_num = 0.0;
    var vis_den = 0.0;

    // Directional Sun with PCF shadow
    if (frame.sunDirStrength.w > 1e-5) {
        let sunVis = sunVisibility(i.world, n);
        let sun_nl = max(0.0, dot(n, frame.sunDirStrength.xyz));
        let sun_w = luma3(frame.sunColorAmbient.rgb) * frame.sunDirStrength.w * sun_nl;
        vis_num += sunVis * sun_w;
        vis_den += sun_w;
        let sun_ggx = evalGGXSplit(n, v, frame.sunDirStrength.xyz, pbr.color, pbr.rough, pbr.metal, pbr.coat, pbr.coat_rough, pbr.sss);
        let sun_in = frame.sunColorAmbient.rgb * frame.sunDirStrength.w * sunVis;
        e_direct += sun_in * sun_ggx.diff_irrad;
        l_spec_direct += sun_in * sun_ggx.spec_rad;
    }

    // Local point lights with dual-paraboloid shadow atlas & unified 0.15 attenuation
    let nLights = min(u32(frame.cutLights.w), 32u);
    for (var li = 0u; li < nLights; li++) {
        let light = frame.lights[li];
        let delta = light.positionRadius.xyz - i.world;
        let dist = length(delta);
        if (dist >= light.positionRadius.w) { continue; }
        let atten = evalLightAtten(dist, light.positionRadius.w);
        let vis = localLightVisibility(light, i.world, n);
        let ldir = delta / max(dist, 1e-5);
        let l_nl = max(0.0, dot(n, ldir));
        let lw = luma3(light.colorPower.rgb) * light.colorPower.w * atten * l_nl;
        vis_num += vis * lw;
        vis_den += lw;
        let l_ggx = evalGGXSplit(n, v, ldir, pbr.color, pbr.rough, pbr.metal, pbr.coat, pbr.coat_rough, pbr.sss);
        let l_in = light.colorPower.rgb * light.colorPower.w * atten * vis;
        e_direct += l_in * l_ggx.diff_irrad;
        l_spec_direct += l_in * l_ggx.spec_rad;
    }

    // Intrinsic AOV passes (0 extra color attachments!)
    if (mode == 9) {
        return FragOut(vec4f(sanitize3(e_direct + l_spec_direct), 1.0), gbuf);
    }
    if (mode == 10) {
        let v_ratio = select(1.0, clamp(vis_num / max(vis_den, 1e-5), 0.0, 1.0), vis_den > 1e-5);
        return FragOut(vec4f(vec3f(v_ratio), 1.0), gbuf);
    }
    if (mode == 11) {
        return FragOut(vec4f(sanitize3(e_indirect + l_spec_indirect), 1.0), gbuf);
    }

    let l_spec = l_spec_indirect + l_spec_direct;
    var rgb = evalResponse(
        frame.response,
        pbr.color,
        pbr.metal,
        e_direct,
        e_indirect,
        l_spec,
        l_emit,
        vec3f(0.0),
        i.clip.xy
    );

    // Physical Fresnel opacity boost for transmissive glass/water
    var outAlpha = pbr.alpha;
    if (pbr.trans > 0.01) {
        let refr = refract(-v, n, 1.0 / pbr.ior);
        let refrEnv = sampleEnvIBL(select(refl, refr, length(refr) > 0.01), pbr.rough * 0.5);
        let fGlass = 0.04 + 0.96 * pow(max(1e-6, 1.0 - nv_clamped), 5.0);
        rgb = mix(refrEnv * pbr.color + rgb * 0.35, rgb + envSpec * 0.6, fGlass);
        outAlpha = clamp(mix(1.0 - pbr.trans * 0.78, 0.96, fGlass), 0.12, 1.0);
    }

    // Exponential distance fog
    let fog = 1.0 - exp(-frame.skyFog.w * distance(frame.eye.xyz, i.world));
    return FragOut(vec4f(sanitize3(mix(rgb, frame.skyFog.rgb, fog)), outAlpha), gbuf);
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

@fragment fn fsSky(i: SkyOut) -> FragOut {
    let mode = i32(round(frame.timeParams.y));
    if (mode != 0 || frame.envMeta.x < 0.5 || frame.envMeta.w < 0.5) { discard; }
    let p_near = frame.invCamera * vec4f(i.ndc, 0.0, 1.0);
    let p_far = frame.invCamera * vec4f(i.ndc, 1.0, 1.0);
    let dir = safeNorm3(p_far.xyz / p_far.w - p_near.xyz / p_near.w);
    let uv = dirToEquirectUv(dir);
    let col = textureSampleLevel(envTex, envSampler, uv, 0.35).rgb * frame.envMeta.y;
    return FragOut(vec4f(sanitize3(col), 1.0), vec4f(0.5, 0.5, 0.0, 0.0));
}

// ---- Post-Processing: GTAO + Bloom + AgX + Sobel Ink Outlines ----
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
    let n = safeNorm3(vec3f(slope, scale));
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

fn evalInkEdge(p: vec2i, dim: vec2i) -> f32 {
    let ink_w = frame.response.inkColorWidth.w;
    if (ink_w <= 0.01) { return 0.0; }
    let rad = clamp(i32(round(ink_w * 0.7)), 1, 4);
    let depth_tol = max(0.002, frame.response.inkTolsHatch.x);
    let cos_norm_tol = frame.response.inkTolsHatch.y;

    let z0 = viewDepth(p);
    let g0 = textureLoad(gbufTex, clamp(p, vec2i(0), dim - 1), 0);
    let no_ink0 = g0.b < 0.002 && g0.a > 0.99;
    // Never draw ink lines on surfaces with ink=0 (sky walls, stars, decals, flames)
    if (no_ink0) { return 0.0; }
    let fg0 = g0.b > 0.002;
    let n0 = octDecode(g0.rg);

    var max_depth_e = 0.0;
    var max_norm_e = 0.0;
    var max_id_e = 0.0;
    var any_fg = fg0;

    let offs = array<vec2i, 8>(
        vec2i(-rad, 0), vec2i(rad, 0), vec2i(0, -rad), vec2i(0, rad),
        vec2i(-rad, -rad), vec2i(rad, -rad), vec2i(-rad, rad), vec2i(rad, rad)
    );
    for (var k = 0; k < 8; k++) {
        let q = clamp(p + offs[k], vec2i(0), dim - 1);
        let z1 = viewDepth(q);
        let g1 = textureLoad(gbufTex, q, 0);
        let no_ink1 = g1.b < 0.002 && g1.a > 0.99;
        let fg1 = g1.b > 0.002;
        if (fg1) { any_fg = true; }
        let z_ref = max(min(z0, z1), 0.05);
        let dz = abs(z1 - z0) / z_ref;
        let w_diag = select(1.0, 0.72, k >= 4);
        if (fg0 && fg1) {
            max_depth_e = max(max_depth_e, smoothstep(depth_tol * 0.65, depth_tol * 1.65, dz) * w_diag);
            let n1 = octDecode(g1.rg);
            let nd = dot(n0, n1);
            if (nd < cos_norm_tol) {
                let ne = smoothstep(cos_norm_tol + 0.04, cos_norm_tol - 0.14, nd) * w_diag;
                max_norm_e = max(max_norm_e, ne);
            }
            if (abs(g1.b - g0.b) > 0.003 || abs(g1.a - g0.a) > 0.003) {
                max_id_e = max(max_id_e, 0.65 * w_diag);
            }
        } else if (fg0 && no_ink1) {
            // Draw foreground silhouette against a background ink=0 sky wall, but NOT against flush decals/overlays
            if (z1 > z0 * 1.02) {
                max_depth_e = max(max_depth_e, smoothstep(depth_tol * 0.65, depth_tol * 1.65, dz) * w_diag);
                max_id_e = max(max_id_e, 0.95 * w_diag);
            }
        } else if (fg0 != fg1 && !no_ink1) {
            max_depth_e = max(max_depth_e, smoothstep(depth_tol * 0.65, depth_tol * 1.65, dz) * w_diag);
            max_id_e = max(max_id_e, 0.95 * w_diag);
        }
    }
    if (!any_fg) { return 0.0; }
    return clamp(max(max_depth_e, max(max_norm_e, max_id_e)), 0.0, 1.0);
}

// ---- Separable Half-Res Gaussian Bloom (Soft Knee + Hue-Preserving Shoulder) ----
fn bloomThreshold(c: vec3f) -> vec3f {
    let s = max(sanitize3(c), vec3f(0.0));
    let br = max(s.r, max(s.g, s.b));
    let thresh = 1.15;
    let knee = 0.55;
    let soft = clamp(br - thresh + knee, 0.0, 2.0 * knee);
    let contrib = max(br - thresh, (soft * soft) / (4.0 * knee + 1e-5));
    let raw = s * (contrib / max(br, 1e-5));
    let lum = luma3(raw);
    if (lum <= 1e-5) { return vec3f(0.0); }
    // Smooth shoulder prevents extreme point emitters from producing harsh blobs
    let capped_lum = lum / (1.0 + lum * 0.28);
    return raw * (capped_lum / lum);
}

@fragment fn fsBloomPrefilter(@builtin(position) pt: vec4f) -> @location(0) vec4f {
    let dst = vec2i(pt.xy);
    let src_dim = vec2i(textureDimensions(hdrTex));
    let base = dst * 2;
    let c00 = bloomThreshold(textureLoad(hdrTex, clamp(base + vec2i(0, 0), vec2i(0), src_dim - 1), 0).rgb);
    let c10 = bloomThreshold(textureLoad(hdrTex, clamp(base + vec2i(1, 0), vec2i(0), src_dim - 1), 0).rgb);
    let c01 = bloomThreshold(textureLoad(hdrTex, clamp(base + vec2i(0, 1), vec2i(0), src_dim - 1), 0).rgb);
    let c11 = bloomThreshold(textureLoad(hdrTex, clamp(base + vec2i(1, 1), vec2i(0), src_dim - 1), 0).rgb);
    return vec4f((c00 + c10 + c01 + c11) * 0.25, 1.0);
}

fn bloomBlur1D(pt: vec4f, dir: vec2i) -> vec4f {
    let p = vec2i(pt.xy);
    let dim = vec2i(textureDimensions(bloomTex));
    let w = array<f32, 7>(0.14533, 0.13635, 0.11261, 0.08186, 0.05238, 0.02951, 0.01463);
    var sum = sanitize3(textureLoad(bloomTex, clamp(p, vec2i(0), dim - 1), 0).rgb) * w[0];
    for (var k = 1; k <= 6; k++) {
        let off = dir * k;
        let cp = sanitize3(textureLoad(bloomTex, clamp(p + off, vec2i(0), dim - 1), 0).rgb);
        let cn = sanitize3(textureLoad(bloomTex, clamp(p - off, vec2i(0), dim - 1), 0).rgb);
        sum += (cp + cn) * w[k];
    }
    return vec4f(sum, 1.0);
}

@fragment fn fsBloomBlurH(@builtin(position) pt: vec4f) -> @location(0) vec4f {
    return bloomBlur1D(pt, vec2i(1, 0));
}

@fragment fn fsBloomBlurV(@builtin(position) pt: vec4f) -> @location(0) vec4f {
    return bloomBlur1D(pt, vec2i(0, 1));
}

@fragment fn fsFinish(@builtin(position) pt: vec4f) -> @location(0) vec4f {
    let p = vec2i(pt.xy);
    let dim = vec2i(textureDimensions(hdrTex));
    let mode = i32(round(frame.timeParams.y));
    let raw = sanitize3(textureLoad(hdrTex, p, 0).rgb);

    // Intrinsic AOV & diagnostic output transforms
    if (mode == 5 || mode == 10) {
        // Normal (0.5*N+0.5) & Shadow visibility ratio (linear grayscale)
        return vec4f(clamp(raw, vec3f(0.0), vec3f(1.0)), 1.0);
    }
    if (mode == 9 || mode == 11) {
        // Direct & Indirect irradiance AOVs: AgX tonemapped + sRGB
        return vec4f(linearToSrgb(agxTonemap(raw)), 1.0);
    }
    if (mode >= 3) {
        // Albedo / rough / ao / curv / depth bypass tonemapping/bloom
        return vec4f(linearToSrgb(raw), 1.0);
    }

    let resp_mode = i32(round(frame.response.modeBandsSoftSpec.x));
    var color = raw;
    if (resp_mode == 0) {
        color = raw * gtao(p, f32(dim.y));
        let bloom_strength = max(0.0, frame.response.inkTolsHatch.w);
        if (bloom_strength > 0.001) {
            let uv = pt.xy / vec2f(dim);
            let bloom_val = sanitize3(textureSampleLevel(bloomTex, bloomSampler, uv, 0.0).rgb);
            color += bloom_val * (0.28 * bloom_strength);
        }
    } else {
        // Subtle contact AO on stylized modes without bloom washing out crisp cel bands
        color = raw * mix(1.0, gtao(p, f32(dim.y)), 0.35);
    }

    // Optional screen-space Sobel ink outline composite
    if (mode == 0 && frame.response.inkColorWidth.w > 0.01) {
        let edge = evalInkEdge(p, dim);
        color = mix(color, frame.response.inkColorWidth.rgb, edge);
    }

    let mapped = agxTonemap(color);
    return vec4f(linearToSrgb(mapped), 1.0);
}
