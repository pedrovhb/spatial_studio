//! Subject-relative `rig` lighting compiler (5-ray conservative wall clearance & post-pull-in
//! distance-compensated exposure calibration) and `response` block parser.

use glam::Vec3;
use studio_geom::bvh::BvhTri;
use studio_geom::{Aabb, Bvh};
use studio_lang::wgsl::hex_to_linear_rgb;
use studio_lang::{eval_expr, parse_expr, parse_response_stmt, EvalContext, Statement};

use crate::query::CameraSpec;
use crate::{InstanceIr, IrError, LightIr, ResponseIr, ResponseMode, Result, SkyIr};

fn path_matches_tag(path: &str, tag: &str) -> bool {
    if tag.is_empty() {
        return false;
    }
    if path == tag || path.starts_with(&format!("{tag}/")) || path.starts_with(&format!("{tag}:")) {
        return true;
    }
    let clean = |s: &str| {
        s.split('/')
            .map(|seg| seg.split(':').next().unwrap_or(seg))
            .collect::<Vec<_>>()
            .join("/")
    };
    let cp = clean(path);
    let ct = clean(tag);
    cp == ct || cp.starts_with(&format!("{ct}/"))
}

/// Unified local-light attenuation denominator constant shared by `studio.wgsl`,
/// `pathtrace.wgsl`, and `rig.rs` exposure calibration.
pub const STUDIO_LIGHT_ATTEN_K: f32 = 0.15;

/// Reference target irradiance at `ev = 0.0` matching Spatial Studio's AgX exposure baseline.
pub const RIG_E_REF: f32 = 1.5;

/// Spatial Studio's unified local-light distance attenuation law:
/// `A(r) = max(0, 1 - r^2)^2 / (0.15 + 4 r^2)`, where `r = dist / radius`.
pub fn eval_light_atten(dist: f32, radius: f32) -> f32 {
    let rad = radius.max(1e-4);
    let r = (dist / rad).clamp(0.0, 1.0);
    let w = (1.0 - r * r).max(0.0);
    (w * w) / (STUDIO_LIGHT_ATTEN_K + 4.0 * r * r)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigFrame {
    Camera,
    World,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigLightKind {
    Point,
    Sun,
}

#[derive(Debug, Clone)]
pub struct RigLightSpec {
    pub az_deg: f32,
    pub elev_deg: f32,
    pub dist: f32,
    /// True when distance was authored with explicit meter units (e.g. `2.5m` or `dist_m=...`).
    pub dist_is_meters: bool,
    pub ev: Option<f32>,
    pub ratio: Option<f32>,
    pub color: [f32; 3],
    pub explicit_radius: Option<f32>,
    pub shadow: bool,
    pub kind: RigLightKind,
}

#[derive(Debug, Clone)]
pub struct RigSpec {
    pub subject: Option<String>,
    pub frame: RigFrame,
    pub auto_clear: bool,
    pub margin: f32,
    pub key: Option<RigLightSpec>,
    pub fill: Option<RigLightSpec>,
    pub rim: Option<RigLightSpec>,
    pub ambient: Option<f32>,
    pub ambient_color: Option<[f32; 3]>,
}

impl Default for RigSpec {
    fn default() -> Self {
        Self {
            subject: None,
            frame: RigFrame::Camera,
            auto_clear: true,
            margin: 0.15,
            key: None,
            fill: None,
            rim: None,
            ambient: None,
            ambient_color: None,
        }
    }
}

fn eval_f32(s: &str, env: &EvalContext) -> Result<f32> {
    let val = eval_expr(&parse_expr(s)?, env)?;
    Ok(val.as_num()? as f32)
}

fn eval_color(s: &str, env: &EvalContext) -> Result<[f32; 3]> {
    let trimmed = s.trim();
    if trimmed.starts_with('#') {
        return Ok(hex_to_linear_rgb(trimmed).map_err(studio_lang::LangError::from)?);
    }
    let val = eval_expr(&parse_expr(trimmed)?, env)?;
    match val {
        studio_lang::Value::Str(hex) => {
            Ok(hex_to_linear_rgb(&hex).map_err(studio_lang::LangError::from)?)
        }
        studio_lang::Value::Vec3(v) => Ok([v[0] as f32, v[1] as f32, v[2] as f32]),
        _ => Err(IrError::Compile(format!("expected hex color, got '{s}'"))),
    }
}

fn has_meter_unit_suffix(raw: &str) -> bool {
    let t = raw.trim();
    t.ends_with("mm") || t.ends_with("cm") || t.ends_with('m')
}

fn parse_rig_light_opts(
    opts: &[(&str, &str)],
    default_az: f32,
    default_elev: f32,
    default_dist: f32,
    default_shadow: bool,
    env: &EvalContext,
) -> Result<RigLightSpec> {
    let mut spec = RigLightSpec {
        az_deg: default_az,
        elev_deg: default_elev,
        dist: default_dist,
        dist_is_meters: false,
        ev: None,
        ratio: None,
        color: [1.0, 0.96, 0.90],
        explicit_radius: None,
        shadow: default_shadow,
        kind: RigLightKind::Point,
    };
    for (k, v) in opts {
        match *k {
            "az" => spec.az_deg = eval_f32(v, env)?,
            "elev" | "el" => spec.elev_deg = eval_f32(v, env)?,
            "dist" => {
                spec.dist = eval_f32(v, env)?.max(0.05);
                spec.dist_is_meters = has_meter_unit_suffix(v);
            }
            "dist_m" => {
                spec.dist = eval_f32(v, env)?.max(0.05);
                spec.dist_is_meters = true;
            }
            "ev" => spec.ev = Some(eval_f32(v, env)?),
            "ratio" => spec.ratio = Some(eval_f32(v, env)?.max(0.0)),
            "color" => spec.color = eval_color(v, env)?,
            "radius" => spec.explicit_radius = Some(eval_f32(v, env)?.max(0.05)),
            "shadow" => spec.shadow = eval_f32(v, env)? != 0.0,
            "kind" => {
                spec.kind = match *v {
                    "point" => RigLightKind::Point,
                    "sun" => RigLightKind::Sun,
                    other => {
                        return Err(IrError::Compile(format!(
                            "rig light: unknown kind '{other}' (expected point|sun)"
                        )))
                    }
                };
            }
            other => {
                return Err(IrError::Compile(format!(
                    "rig light: unknown option '{other}'"
                )))
            }
        }
    }
    Ok(spec)
}

/// Parse a `rig` statement block (and optional header `subject=` / `frame=` overrides) into `RigSpec`.
pub fn parse_rig_block(
    base: Option<&RigSpec>,
    stmt: &Statement,
    override_opts: &[(String, String)],
    env: &EvalContext,
) -> Result<RigSpec> {
    let mut spec = base.cloned().unwrap_or_default();

    if let Some(block) = &stmt.block {
        for s in &block.statements {
            let (args, opts) = s.split_fields();
            match s.op.as_str() {
                "subject" => {
                    if let Some(sel) = args.first() {
                        spec.subject = Some((*sel).to_string());
                    }
                }
                "frame" => {
                    if let Some(f) = args.first() {
                        spec.frame = match *f {
                            "camera" => RigFrame::Camera,
                            "world" => RigFrame::World,
                            other => {
                                return Err(IrError::Compile(format!(
                                    "rig: unknown frame '{other}' (expected camera|world)"
                                )))
                            }
                        };
                    }
                }
                "auto_clear" => {
                    if let Some(flag) = args.first() {
                        spec.auto_clear = eval_f32(flag, env)? != 0.0;
                    }
                    for (k, v) in &opts {
                        if *k == "margin" {
                            spec.margin = eval_f32(v, env)?.max(0.0);
                        }
                    }
                }
                "key" => {
                    let mut l = parse_rig_light_opts(&opts, 35.0, 40.0, 2.8, true, env)?;
                    if l.ev.is_none() && l.ratio.is_none() {
                        l.ev = Some(0.0);
                    }
                    spec.key = Some(l);
                }
                "fill" => {
                    let mut l = parse_rig_light_opts(&opts, -55.0, 18.0, 3.2, false, env)?;
                    if l.ev.is_none() && l.ratio.is_none() {
                        l.ratio = Some(0.30);
                    }
                    spec.fill = Some(l);
                }
                "rim" => {
                    let mut l = parse_rig_light_opts(&opts, 150.0, 32.0, 2.6, false, env)?;
                    if l.ev.is_none() && l.ratio.is_none() {
                        l.ratio = Some(0.45);
                    }
                    spec.rim = Some(l);
                }
                "ambient" => {
                    if let Some(a) = args.first() {
                        spec.ambient = Some(eval_f32(a, env)?.max(0.0));
                    }
                    for (k, v) in &opts {
                        if *k == "color" {
                            spec.ambient_color = Some(eval_color(v, env)?);
                        }
                    }
                }
                other => {
                    return Err(IrError::Compile(format!(
                        "rig line {}: unknown directive '{other}'",
                        s.span.line
                    )))
                }
            }
        }
    }

    for (k, v) in override_opts {
        match k.as_str() {
            "subject" => spec.subject = Some(v.clone()),
            "frame" => {
                spec.frame = match v.as_str() {
                    "camera" => RigFrame::Camera,
                    "world" => RigFrame::World,
                    other => {
                        return Err(IrError::Compile(format!(
                            "rig: unknown frame '{other}' (expected camera|world)"
                        )))
                    }
                };
            }
            "auto_clear" => spec.auto_clear = eval_f32(v, env)? != 0.0,
            "margin" => spec.margin = eval_f32(v, env)?.max(0.0),
            other => {
                return Err(IrError::Compile(format!(
                    "rig: unknown option '{other}'"
                )))
            }
        }
    }

    Ok(spec)
}

/// Build an environment BVH excluding all instances belonging to the rig's subject.
fn build_env_bvh_excluding(instances: &[InstanceIr], subject_mask: &[bool]) -> Option<Bvh> {
    let mut tris: Vec<BvhTri> = Vec::new();
    for (idx, inst) in instances.iter().enumerate() {
        if subject_mask[idx] {
            continue;
        }
        let m = inst.matrix;
        let mesh = &inst.mesh;
        for (ti, tri) in mesh.indices.chunks_exact(3).enumerate() {
            let v0 = m.transform_point3(Vec3::from_array(mesh.vertices[tri[0] as usize].pos));
            let v1 = m.transform_point3(Vec3::from_array(mesh.vertices[tri[1] as usize].pos));
            let v2 = m.transform_point3(Vec3::from_array(mesh.vertices[tri[2] as usize].pos));
            let gn = (v1 - v0).cross(v2 - v0).normalize_or_zero();
            tris.push(BvhTri {
                v0,
                v1,
                v2,
                n0: gn,
                n1: gn,
                n2: gn,
                uv0: glam::Vec2::ZERO,
                uv1: glam::Vec2::ZERO,
                uv2: glam::Vec2::ZERO,
                item_index: idx as u32,
                tri_index: ti as u32,
            });
        }
    }
    if tris.is_empty() {
        None
    } else {
        Some(Bvh::build(tris))
    }
}

/// Resolve a `RigSpec` against the finalized scene geometry, camera, lights, and sky.
/// Uses a subject-excluded 5-ray conservative bundle for `auto_clear=1`, followed by
/// post-pull-in exposure calibration inverting Spatial Studio's unified attenuation law.
pub fn resolve_rig(
    spec: &RigSpec,
    instances: &[InstanceIr],
    camera: Option<&CameraSpec>,
    explicit_sun_authored: bool,
    lights: &mut Vec<LightIr>,
    sky: &mut SkyIr,
    warnings: &mut Vec<String>,
) -> Result<()> {
    // 1. Identify subject instances and subject bounding sphere (c_s, R_s)
    let mut subject_mask = vec![false; instances.len()];
    let mut subj_aabb = Aabb::empty();
    let mut matched_any = false;

    if let Some(ref sel) = spec.subject {
        for (i, inst) in instances.iter().enumerate() {
            if path_matches_tag(&inst.path, sel) {
                subject_mask[i] = true;
                subj_aabb.expand_aabb(inst.world_bounds);
                matched_any = true;
            }
        }
        if !matched_any {
            warnings.push(format!(
                "rig: subject selector '{sel}' matched 0 instances; falling back to scene bounds"
            ));
        }
    }
    if !matched_any {
        for (i, inst) in instances.iter().enumerate() {
            if inst.include_in_bounds {
                subject_mask[i] = true;
                subj_aabb.expand_aabb(inst.world_bounds);
                matched_any = true;
            }
        }
    }
    if !matched_any {
        for (i, inst) in instances.iter().enumerate() {
            subject_mask[i] = true;
            subj_aabb.expand_aabb(inst.world_bounds);
        }
    }

    let c_s = subj_aabb.center();
    let r_s = ((subj_aabb.max - subj_aabb.min).length() * 0.5).max(0.05);

    // 2. Determine horizontal basis vectors (forward_h, right_h, up) for `frame`
    let up = Vec3::Y;
    let forward_h = match spec.frame {
        RigFrame::World => Vec3::Z,
        RigFrame::Camera => {
            if let Some(cam) = camera {
                let mut v = Vec3::from_array(cam.eye) - c_s;
                v.y = 0.0;
                if v.length_squared() > 1e-6 {
                    v.normalize()
                } else {
                    Vec3::Z
                }
            } else {
                // Default studio 3/4 view direction when no explicit camera is set
                Vec3::new(0.55, 0.0, 0.835).normalize()
            }
        }
    };
    // Right of camera looking toward subject: cross(up, forward_h) where forward_h points from subject toward camera
    // Let's verify right-handedness: if camera is at +Z looking toward origin (-Z), forward_h = +Z,
    // camera's right vector is +X = cross(+Y, +Z)!
    let right_h = up.cross(forward_h).normalize_or_zero();
    let right_h = if right_h.length_squared() > 1e-6 {
        right_h
    } else {
        Vec3::X
    };

    // 3. Build subject-excluded environment BVH if auto_clear is enabled
    let env_bvh = if spec.auto_clear {
        build_env_bvh_excluding(instances, &subject_mask)
    } else {
        None
    };

    // Helper: compute light direction u(az, elev), pull-in distance d_eff, and position
    let mut place_and_calibrate = |role: &str,
                                   ls: &RigLightSpec,
                                   e_key_ref: f32,
                                   lights: &mut Vec<LightIr>,
                                   sky: &mut SkyIr|
     -> Result<f32> {
        let az = ls.az_deg.to_radians();
        let el = ls.elev_deg.to_radians();
        let horiz = forward_h * az.cos() + right_h * az.sin();
        let u = (horiz * el.cos() + up * el.sin()).normalize_or_zero();
        let u = if u.length_squared() > 1e-6 { u } else { Vec3::Y };

        let e_target = if let Some(ev) = ls.ev {
            2.0f32.powf(ev) * RIG_E_REF
        } else if let Some(ratio) = ls.ratio {
            ratio * e_key_ref
        } else {
            RIG_E_REF
        };

        if ls.kind == RigLightKind::Sun {
            sky.sun_dir = u.to_array();
            sky.sun_strength = e_target.max(0.0);
            sky.sun_color = ls.color;
            return Ok(e_target);
        }

        let d0 = if ls.dist_is_meters {
            ls.dist.max(1.15 * r_s)
        } else {
            (ls.dist * r_s).max(1.15 * r_s)
        };

        let mut d_eff = d0;
        if spec.auto_clear {
            if let Some(ref bvh) = env_bvh {
                let r_clear = spec.margin.max(0.15 * r_s);
                let ref_up = if u.y.abs() < 0.95 { Vec3::Y } else { Vec3::X };
                let t1 = ref_up.cross(u).normalize();
                let t2 = u.cross(t1).normalize();
                let offsets = [
                    Vec3::ZERO,
                    t1 * r_clear,
                    -t1 * r_clear,
                    t2 * r_clear,
                    -t2 * r_clear,
                ];

                // Start rays outside the subject sphere (`c_s + r_s * u`) toward `p0`
                let ray_len = (d0 - r_s).max(0.01);
                let mut min_d_hit = d0 + r_clear;
                let mut any_hit = false;
                for off in offsets {
                    let origin = c_s + u * r_s + off;
                    if let Some(hit) = bvh.intersect_ray(origin, u, ray_len) {
                        let d_hit = r_s + hit.t;
                        if d_hit < min_d_hit {
                            min_d_hit = d_hit;
                            any_hit = true;
                        }
                    }
                }
                if any_hit {
                    let cleared = min_d_hit - r_clear;
                    if cleared < 1.15 * r_s {
                        warnings.push(format!(
                            "rig {role}: enclosing geometry at {min_d_hit:.3}m is tighter than 1.15*R_s ({:.3}m); clamped to 1.15*R_s",
                            1.15 * r_s
                        ));
                    }
                    d_eff = cleared.clamp(1.15 * r_s, d0);
                }
            }
        }

        // Post-pull-in exposure calibration inverting A(r) = (1 - r^2)^2 / (0.15 + 4 r^2)
        let d_surf = (d_eff - 0.65 * r_s).max(0.10 * r_s);
        let r_light = (3.5 * d_eff).max(ls.explicit_radius.unwrap_or(0.0)).max(0.5);
        let atten = eval_light_atten(d_surf, r_light).max(1e-4);
        let power = (e_target / atten).clamp(0.0, 2000.0);

        let pos = c_s + u * d_eff;
        if lights.len() < 32 {
            lights.push(LightIr {
                position: pos.to_array(),
                color: ls.color,
                radius: r_light,
                power,
                cast_shadow: ls.shadow,
            });
        }
        Ok(e_target)
    };

    let mut e_key = RIG_E_REF;
    if let Some(ref key) = spec.key {
        e_key = place_and_calibrate("key", key, RIG_E_REF, lights, sky)?;
        // When the rig uses a point key and no explicit `sun` statement was authored,
        // disable the default sky sun so the calibrated rig controls key lighting cleanly.
        if key.kind == RigLightKind::Point && !explicit_sun_authored {
            sky.sun_strength = 0.0;
        }
    }
    if let Some(ref fill) = spec.fill {
        let _ = place_and_calibrate("fill", fill, e_key, lights, sky)?;
    }
    if let Some(ref rim) = spec.rim {
        let _ = place_and_calibrate("rim", rim, e_key, lights, sky)?;
    }
    if let Some(amb) = spec.ambient {
        sky.ambient = amb.max(0.0);
    }
    if let Some(col) = spec.ambient_color {
        sky.color = col;
    }

    Ok(())
}

/// Parse a `response <mode> [opts...] [{ ... }]` statement into `ResponseIr`.
pub fn parse_response_ir(stmt: &Statement, env: &EvalContext) -> Result<ResponseIr> {
    let header = parse_response_stmt(stmt)?;
    let mode = ResponseMode::from_str_name(&header.mode).ok_or_else(|| {
        IrError::Compile(format!(
            "line {}: unknown response mode '{}'",
            stmt.span.line, header.mode
        ))
    })?;
    let mut ir = ResponseIr {
        mode,
        ..ResponseIr::default()
    };
    if mode == ResponseMode::Ink {
        ir.ink_width = 1.5;
    }

    let apply_kv = |ir: &mut ResponseIr, k: &str, v: &str, line: usize| -> Result<()> {
        match k {
            "bands" => ir.bands = eval_f32(v, env)?.clamp(1.0, 16.0),
            "softness" => ir.softness = eval_f32(v, env)?.clamp(0.0, 0.5),
            "shadow_tint" => ir.shadow_tint = eval_color(v, env)?,
            "spec_band" => ir.spec_band = eval_f32(v, env)?.clamp(0.0, 1.0),
            "ink_width" => ir.ink_width = eval_f32(v, env)?.clamp(0.0, 8.0),
            "ink_color" => ir.ink_color = eval_color(v, env)?,
            "ink_depth_tol" => ir.ink_depth_tol = eval_f32(v, env)?.clamp(0.001, 1.0),
            "ink_normal_tol" => ir.ink_normal_tol = eval_f32(v, env)?.clamp(1.0, 180.0),
            "hatch_scale" => ir.hatch_scale = eval_f32(v, env)?.clamp(1.0, 128.0),
            "gi_weight" => ir.gi_weight = eval_f32(v, env)?.clamp(0.0, 2.0),
            "bloom" => ir.bloom = eval_f32(v, env)?.clamp(0.0, 4.0),
            other => {
                return Err(IrError::Compile(format!(
                    "response line {line}: unknown option '{other}'"
                )));
            }
        }
        Ok(())
    };

    for (k, v) in &header.opts {
        apply_kv(&mut ir, k, v, stmt.span.line)?;
    }

    if let Some(block) = &stmt.block {
        for s in &block.statements {
            let (k, v) = if let Some(idx) = s.op.find('=') {
                (s.op[..idx].to_string(), s.op[idx + 1..].to_string())
            } else if s.words.first().map(|w| w.as_str()) == Some("=") && s.words.len() >= 2 {
                (s.op.clone(), s.words[1..].join(" "))
            } else if !s.words.is_empty() {
                (s.op.clone(), s.words.join(" "))
            } else {
                continue;
            };
            apply_kv(&mut ir, &k, &v, s.span.line)?;
        }
    }

    Ok(ir)
}
