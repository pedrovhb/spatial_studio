// Native WGSL Compute BVH Path Tracer for on-demand photorealistic look-dev.
// Shares the exact SAH BVH and material parameters from studio-ir/studio-geom.
// Supports: Multi-bounce GI (4 bounces), GGX metallic-roughness + clearcoat, dielectric glass transmission/refraction,
// emissive surfaces, sun & point-light Next-Event Estimation, procedural sky/studio HDRI, and AgX tone mapping.

struct BvhNode {
    min_left: vec4f, // xyz = min, w = bitcast<f32>(left_or_first)
    max_cnt: vec4f,  // xyz = max, w = bitcast<f32>(count)
}

struct PtTri {
    v0_mat: vec4f, // xyz = v0, w = bitcast<f32>(mat_id)
    e1_pad: vec4f, // xyz = v1 - v0
    e2_pad: vec4f, // xyz = v2 - v0
    n0_pad: vec4f,
    n1_pad: vec4f,
    n2_pad: vec4f,
    uv0_uv1: vec4f, // xy = uv0, zw = uv1
    uv2_pad: vec4f, // xy = uv2
}

struct PtMat {
    albedo_rough: vec4f,
    metal_emit_trans_ior: vec4f,
    coat_sss_tex_pad: vec4f, // x = coat, y = sss, z = bitcast<f32>(tex_layer_i32)
    emit_rgb_has: vec4f,     // rgb = emit_color, w = 1.0 if emit_color active
}

struct PtLight {
    pos_radius: vec4f,
    col_power: vec4f,
}

struct PtParams {
    eye: vec4f,
    cam_right: vec4f,
    cam_up: vec4f,
    cam_back: vec4f,
    sun_dir_str: vec4f,
    sun_col_amb: vec4f,
    sky_studio: vec4f,       // rgb = sky, w = studio_ibl
    dims_spp_bounces: vec4u, // x = w, y = h, z = total_spp, w = max_bounces
    batch_params: vec4u,     // x = sample_offset, y = batch_spp, z = total_spp, w = 0
    lens_lights: vec4f,      // x = tan_half_fov, y = ortho_span, z = aspect, w = num_lights
    lights: array<PtLight, 16>,
}

@group(0) @binding(0) var<uniform> params: PtParams;
@group(0) @binding(1) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> tris: array<PtTri>;
@group(0) @binding(3) var<storage, read> mats: array<PtMat>;
@group(0) @binding(4) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(5) var texArray: texture_2d_array<f32>;
@group(0) @binding(6) var texSampler: sampler;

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

fn evalSky(dir: vec3f) -> vec3f {
    let d = normalize(dir);
    if (params.sky_studio.w > 0.5) {
        let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
        let base = mix(vec3f(0.14, 0.14, 0.16), vec3f(0.45, 0.48, 0.55), smoothstep(0.35, 0.85, up));
        let key = pow(max(1e-6, dot(d, normalize(vec3f(0.6, 0.72, 0.35)))), 18.0) * vec3f(2.4, 2.25, 2.05);
        let fill = pow(max(1e-6, dot(d, normalize(vec3f(-0.75, 0.45, 0.48)))), 10.0) * vec3f(0.85, 1.05, 1.45);
        return (base + key + fill) * params.sun_col_amb.w;
    }
    let g = params.sky_studio.rgb * 0.35 + vec3f(0.05, 0.045, 0.04);
    let h = mix(params.sky_studio.rgb * 1.35, params.sun_col_amb.rgb * 0.55, 0.28);
    let z = params.sky_studio.rgb * 1.15 + vec3f(0.06, 0.12, 0.24);
    var sky = mix(g, h, smoothstep(-0.2, 0.06, d.y));
    sky = mix(sky, z, smoothstep(0.05, 0.75, d.y));
    let sunAmt = max(1e-6, dot(d, params.sun_dir_str.xyz));
    sky += params.sun_col_amb.rgb * params.sun_dir_str.w * 0.35 * pow(sunAmt, 64.0);
    return sky * max(0.35, params.sun_col_amb.w * 1.4);
}

fn basis(n: vec3f) -> mat3x3f {
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.y) < 0.99);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3f(t, b, n);
}

fn sampleCosHemi(n: vec3f, r1: f32, r2: f32) -> vec3f {
    let phi = 6.2831853 * r1;
    let r = sqrt(r2);
    let local = vec3f(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - r2)));
    return normalize(basis(n) * local);
}

fn sampleGGX(n: vec3f, rough: f32, r1: f32, r2: f32) -> vec3f {
    let a = max(0.02, rough * rough);
    let phi = 6.2831853 * r1;
    let cosTheta = sqrt((1.0 - r2) / (1.0 + (a * a - 1.0) * r2));
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let local = vec3f(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
    return normalize(basis(n) * local);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let w = params.dims_spp_bounces.x;
    let h = params.dims_spp_bounces.y;
    if (gid.x >= w || gid.y >= h) { return; }

    let sample_offset = params.batch_params.x;
    let batch_spp = params.batch_params.y;
    let max_bounces = params.dims_spp_bounces.w;
    var batch_radiance = vec3f(0.0);

    for (var s = 0u; s < batch_spp; s++) {
        let sample_idx = sample_offset + s;
        var rng = (gid.y * w + gid.x) * 1973u + sample_idx * 26699u + 9277u;
        let jx = pcg(&rng);
        let jy = pcg(&rng);
        let ndc_x = (2.0 * (f32(gid.x) + jx) / f32(w) - 1.0) * params.lens_lights.z;
        let ndc_y = 1.0 - 2.0 * (f32(gid.y) + jy) / f32(h);

        var orig: vec3f;
        var dir: vec3f;
        if (params.lens_lights.x > 0.0) {
            let t = params.lens_lights.x;
            orig = params.eye.xyz;
            dir = normalize(params.cam_right.xyz * (ndc_x * t) + params.cam_up.xyz * (ndc_y * t) - params.cam_back.xyz);
        } else {
            let span = params.lens_lights.y;
            orig = params.eye.xyz + params.cam_right.xyz * (ndc_x * span) + params.cam_up.xyz * (ndc_y * span);
            dir = -params.cam_back.xyz;
        }

        var sample_rad = vec3f(0.0);
        var throughput = vec3f(1.0);
        for (var bounce = 0u; bounce < max_bounces; bounce++) {
            let hit = traceRay(orig, dir, 1e20);
            if (hit.tri == 0xffffffffu) {
                sample_rad += throughput * evalSky(dir);
                break;
            }
            let tri = tris[hit.tri];
            let mat_id = bitcast<u32>(tri.v0_mat.w);
            let mat = mats[mat_id];
            let bw = 1.0 - hit.u - hit.v;
            let uv = tri.uv0_uv1.xy * bw + tri.uv0_uv1.zw * hit.u + tri.uv2_pad.xy * hit.v;
            let tex_layer = bitcast<i32>(mat.coat_sss_tex_pad.z);
            var albedo = mat.albedo_rough.rgb;
            if (tex_layer >= 0) {
                albedo = textureSampleLevel(texArray, texSampler, fract(uv), tex_layer, 0.0).rgb;
            }
            let rough = mat.albedo_rough.w;
            let metal = mat.metal_emit_trans_ior.x;
            let emit = mat.metal_emit_trans_ior.y;
            let trans = mat.metal_emit_trans_ior.z;
            let ior = mat.metal_emit_trans_ior.w;

            var n = normalize(tri.n0_pad.xyz * bw + tri.n1_pad.xyz * hit.u + tri.n2_pad.xyz * hit.v);
            let front = dot(dir, n) < 0.0;
            if (!front) { n = -n; }
            let pos = orig + dir * hit.t;

            if (mat.emit_rgb_has.w > 0.5) {
                sample_rad += throughput * mat.emit_rgb_has.rgb;
            } else if (emit > 0.001) {
                sample_rad += throughput * albedo * emit;
            }

            // Next-Event Estimation: Sun shadow ray + Local point lights
            if (trans < 0.5) {
                let sunJitter = normalize(params.sun_dir_str.xyz + sampleCosHemi(params.sun_dir_str.xyz, pcg(&rng), pcg(&rng)) * 0.03);
                let snl = dot(n, sunJitter);
                if (snl > 0.0 && params.sun_dir_str.w > 0.0) {
                    let sh = traceRay(pos + n * 0.0015, sunJitter, 1e20);
                    if (sh.tri == 0xffffffffu) {
                        sample_rad += throughput * (1.0 - metal) * albedo * (1.0 / 3.14159265) *
                                      params.sun_col_amb.rgb * params.sun_dir_str.w * snl;
                    }
                }
                let nLights = u32(params.lens_lights.w);
                for (var li = 0u; li < nLights; li++) {
                    let l = params.lights[li];
                    let delta = l.pos_radius.xyz - pos;
                    let dist = length(delta);
                    let r = dist / l.pos_radius.w;
                    if (r >= 1.0) { continue; }
                    let ldir = delta / max(dist, 1e-5);
                    let nl = dot(n, ldir);
                    if (nl <= 0.0) { continue; }
                    let sh = traceRay(pos + n * 0.0015, ldir, dist - 0.01);
                    if (sh.tri == 0xffffffffu) {
                        let falloff = max(0.0, 1.0 - r * r);
                        let atten = falloff * falloff / (0.18 + 4.0 * r * r);
                        sample_rad += throughput * (1.0 - metal) * albedo * (1.0 / 3.14159265) *
                                      l.col_power.rgb * l.col_power.w * atten * nl;
                    }
                }
            }

            // Dielectric glass refraction/reflection
            if (trans > 0.2 && pcg(&rng) < trans) {
                let eta = select(ior, 1.0 / ior, front);
                let cosI = clamp(dot(-dir, n), 0.0, 1.0);
                let r0 = (1.0 - ior) / (1.0 + ior);
                let f = r0 * r0 + (1.0 - r0 * r0) * pow(max(1e-6, 1.0 - cosI), 5.0);
                let refr = refract(dir, n, eta);
                if (length(refr) < 0.01 || pcg(&rng) < f) {
                    orig = pos + n * 0.0015;
                    dir = normalize(reflect(dir, sampleGGX(n, rough * 0.4, pcg(&rng), pcg(&rng))));
                } else {
                    orig = pos - n * 0.002;
                    dir = normalize(refr);
                    throughput *= mix(vec3f(1.0), albedo, 0.35);
                }
                continue;
            }

            // Metallic / Glossy / Diffuse BRDF bounce
            let cosV = clamp(dot(-dir, n), 0.0, 1.0);
            let f0 = mix(0.04, 0.92, metal);
            let specProb = clamp(f0 + (1.0 - f0) * pow(max(1e-6, 1.0 - cosV), 5.0) + mat.coat_sss_tex_pad.x * 0.35, 0.05, 0.95);
            if (pcg(&rng) < specProb) {
                let hvec = sampleGGX(n, rough, pcg(&rng), pcg(&rng));
                let refl = reflect(dir, hvec);
                if (dot(refl, n) <= 0.0) { break; }
                let specTint = mix(vec3f(1.0), albedo, metal);
                throughput *= specTint;
                orig = pos + n * 0.0015;
                dir = normalize(refl);
            } else {
                throughput *= albedo * (1.0 - metal);
                orig = pos + n * 0.0015;
                dir = sampleCosHemi(n, pcg(&rng), pcg(&rng));
            }
            // Clamp fireflies
            throughput = min(throughput, vec3f(4.0));
        }
        batch_radiance += min(select(vec3f(0.0), sample_rad, sample_rad == sample_rad), vec3f(12.0));
    }

    let pix = gid.y * w + gid.x;
    let prev = accum[pix];
    accum[pix] = vec4f(prev.rgb + batch_radiance, prev.w + f32(batch_spp));
}
