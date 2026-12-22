//! Client-side WebGPU WASM bindings for Spatial Studio (`studio-wasm`).
//!
//! Architecture (KISS — Client-Side WebGPU Only):
//! - Compiles `.studio` DSL scenes, evaluates 4D animation frames, builds world BVH,
//!   renders PBR / stylized frames, runs progressive GPU path tracing, runs Verifier 2.0,
//!   and exports binary glTF 2.0 (`.glb`) and OpenUSD (`.usda`) directly in the browser.
//! - Zero CPU pixel readback and zero PNG encoding on interactive frames: both `WgpuRenderer`
//!   and `PathTracer` present directly to the browser `<canvas>` WebGPU `wgpu::SurfaceTexture`.

use glam::{Vec3, Vec4};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use studio_ir::{
    extract_asset_paths, CameraSpec, CompileOptions, CompiledWorld, FindingKind, FindingSeverity,
    ResponseMode, SceneCompiler, SpaceIndex, SpatialFinding, VerifyConfig, VerifyReport, View,
};
use studio_lang::Project;
use studio_pathtrace::PathTraceConfig;
use studio_render::{PassMode, RenderMode, RenderOverrides};

#[cfg(target_arch = "wasm32")]
use serde_wasm_bindgen::Serializer;
#[cfg(target_arch = "wasm32")]
use studio_pathtrace::PathTracer;
#[cfg(target_arch = "wasm32")]
use studio_render::{GpuContext, WgpuRenderer};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// JSON-compatible DTOs shared between wasm32 exports and native unit tests
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BoundsJson {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub center: [f32; 3],
    pub radius: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileMetaJson {
    pub screens: Vec<String>,
    pub active_screen: String,
    pub cameras: Vec<String>,
    pub active_camera: Option<String>,
    pub parts: usize,
    pub unique_meshes: usize,
    pub triangles: usize,
    pub materials: usize,
    pub textures: usize,
    pub compile_ms: f64,
    pub gpu_upload_ms: f64,
    pub ao_rays: usize,
    pub bounds: BoundsJson,
    pub has_animation: bool,
    pub time_range: [f32; 2],
    pub fps: f32,
    pub looping: bool,
    pub time: f32,
    pub warnings: Vec<String>,
    pub response_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetTimeMetaJson {
    pub parts: usize,
    pub triangles: usize,
    pub compile_ms: f64,
    pub time: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CameraOrbitJson {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: [f32; 3],
    pub eye: [f32; 3],
    pub fov: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PickResultJson {
    pub hit: bool,
    pub part: Option<String>,
    pub world_pos: Option<[f32; 3]>,
    pub normal: Option<[f32; 3]>,
    pub distance: Option<f32>,
    pub material: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartBoundsJson {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub center: [f32; 3],
    pub size: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartInfoJson {
    pub path: String,
    pub material: String,
    pub bounds: PartBoundsJson,
    pub triangles: usize,
    pub include_in_bounds: bool,
    pub include_in_verify: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyGroupJson {
    pub kind: FindingKind,
    pub severity: FindingSeverity,
    pub part_a: String,
    pub part_b: String,
    pub count: usize,
    pub worst_mm: f32,
    pub point: [f32; 3],
    pub suggested_cut: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyPartGroupCount {
    pub group: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyResultJson {
    pub screen: String,
    pub parts: usize,
    pub unique_meshes: usize,
    pub triangles: usize,
    pub materials: usize,
    pub textures: usize,
    pub warnings: Vec<String>,
    pub parts_checked: usize,
    pub parts_excluded_bounds0: usize,
    pub pairs_broadphase: usize,
    pub pairs_narrowphase: usize,
    pub unique_pairs_tested: usize,
    pub budget_capped_pairs: usize,
    pub budget_capped: bool,
    pub verify_ms: f64,
    pub overlaps: usize,
    pub floating: usize,
    pub near_miss_gaps: usize,
    pub tol_mm: f32,
    pub gap_mm: f32,
    pub parts_by_group: Vec<VerifyPartGroupCount>,
    pub groups: Vec<VerifyGroupJson>,
    pub findings: Vec<SpatialFinding>,
}

/// Accepts either a boolean (`false` => `0.0`, `true` => `1.0`) or a number (`f32`) for `bloom`.
fn deserialize_opt_bloom<'de, D>(deserializer: D) -> Result<Option<f32>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum BloomVal {
        Bool(bool),
        Num(f32),
    }
    let opt = Option::<BloomVal>::deserialize(deserializer)?;
    Ok(opt.map(|v| match v {
        BloomVal::Bool(true) => 1.0,
        BloomVal::Bool(false) => 0.0,
        BloomVal::Num(n) => n.max(0.0),
    }))
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct FrameParams {
    pub yaw: Option<f32>,
    pub pitch: Option<f32>,
    pub distance: Option<f32>,
    pub target: Option<[f32; 3]>,
    pub eye: Option<[f32; 3]>,
    pub fov: Option<f32>,
    pub ortho: Option<bool>,
    pub span: Option<f32>,
    pub camera_name: Option<String>,
    /// Render pass or mode (`"lit"`, `"clay"`, `"wire"`, `"albedo"`, `"normal"`, `"direct"`,
    /// `"shadow"`, `"indirect"`, `"rough"`, `"ao"`, `"curv"`, `"depth"`).
    pub pass: Option<String>,
    /// Optional alias for `pass`.
    pub mode: Option<String>,
    /// Post-process bloom override: boolean or numeric multiplier (`0.0` disables bloom).
    #[serde(default, deserialize_with = "deserialize_opt_bloom")]
    pub bloom: Option<f32>,
    /// Background mode preset: `"scene"`, `"sky"`, `"hdri"`, `"dark"`, `"studio"`, `"light"`.
    pub bg_mode: Option<String>,
    /// Explicit linear RGB background color override `[r, g, b]`.
    pub bg_color: Option<[f32; 3]>,
    /// Explicit override for drawing the HDRI environment map as the skybox background.
    pub env_bg: Option<bool>,
    /// Fast interactive orbit/playback hint (skips 5-pass half-res bloom blur).
    pub interactive: Option<bool>,
    /// Optional section cut minimum world bounds `[x, y, z]`.
    pub cut_min: Option<[f32; 3]>,
    /// Optional section cut maximum world bounds `[x, y, z]`.
    pub cut_max: Option<[f32; 3]>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PathTraceParams {
    #[serde(flatten)]
    pub frame: FrameParams,
    /// Number of path-trace samples to accumulate in this step (default `1`, clamped `1..=16`).
    pub samples_per_step: Option<u32>,
    /// Target total samples per pixel before `done == true` (default `64`, clamped `1..=512`).
    pub target_spp: Option<u32>,
    /// Maximum ray bounce depth (default `6`, clamped `1..=8`).
    pub bounces: Option<u32>,
    /// Enable GPU 3x3 edge-stopping bilateral denoise during presentation (default `true`).
    pub denoise: Option<bool>,
    /// Per-sample firefly radiance clamp (default `12.0`).
    pub radiance_clamp: Option<f32>,
}

// ---------------------------------------------------------------------------
// Target-independent core helpers (unit-tested natively!)
// ---------------------------------------------------------------------------

pub fn parse_frame_params(params_json: &str) -> Result<FrameParams, String> {
    let trimmed = params_json.trim();
    if trimmed.is_empty() {
        return Ok(FrameParams::default());
    }
    serde_json::from_str(trimmed).map_err(|e| format!("invalid frame params JSON: {e}"))
}

pub fn parse_pathtrace_params(params_json: &str) -> Result<PathTraceParams, String> {
    let trimmed = params_json.trim();
    if trimmed.is_empty() {
        return Ok(PathTraceParams::default());
    }
    serde_json::from_str(trimmed).map_err(|e| format!("invalid pathtrace params JSON: {e}"))
}

pub fn list_project_screens(project: &Project) -> Vec<String> {
    let mut scenes = Vec::new();
    let mut fallback = Vec::new();
    for name in &project.order {
        let Some(src) = project.sources.get(name) else {
            continue;
        };
        let first_tok = src.split_whitespace().next().unwrap_or("");
        if first_tok == "scene" {
            scenes.push(name.clone());
        } else if matches!(first_tok, "tex" | "image" | "mat" | "def") {
            fallback.push(name.clone());
        }
    }
    if !scenes.is_empty() {
        scenes
    } else {
        fallback
    }
}

pub fn response_mode_name(mode: ResponseMode) -> &'static str {
    match mode {
        ResponseMode::Pbr => "pbr",
        ResponseMode::Toon => "toon",
        ResponseMode::Cel => "cel",
        ResponseMode::Hatch => "hatch",
        ResponseMode::Stipple => "stipple",
        ResponseMode::Posterize => "posterize",
        ResponseMode::Ink => "ink",
    }
}

pub fn detect_has_animation(source: &str, world: &CompiledWorld) -> bool {
    if world.nodes.iter().any(|n| n.joint.is_some()) {
        return true;
    }
    for line in source.lines() {
        // Strip // and # comments outside quotes (preserving #RRGGBB hex colors)
        let bytes = line.as_bytes();
        let mut in_str = false;
        let mut cut = bytes.len();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
                in_str = !in_str;
            } else if !in_str {
                if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    cut = i;
                    break;
                }
                if b == b'#' {
                    let rest = &line[i + 1..];
                    let is_hex = rest.len() >= 6
                        && rest.as_bytes()[..6].iter().all(|c| c.is_ascii_hexdigit());
                    if !is_hex {
                        cut = i;
                        break;
                    }
                }
            }
            i += 1;
        }
        let code = &line[..cut];
        for tok in code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if tok == "timeline" || tok == "joint" {
                return true;
            }
        }
    }
    false
}

pub fn world_bounds_json(world: &CompiledWorld) -> BoundsJson {
    let bb = if world.bounds.is_valid() {
        world.bounds
    } else if world.all_bounds.is_valid() {
        world.all_bounds
    } else {
        studio_geom::Aabb {
            min: Vec3::splat(-0.5),
            max: Vec3::splat(0.5),
        }
    };
    let center = bb.center();
    let radius = (bb.extent().length() * 0.5).max(0.05);
    BoundsJson {
        min: bb.min.to_array(),
        max: bb.max.to_array(),
        center: center.to_array(),
        radius,
    }
}

pub fn camera_spec_to_orbit(spec: CameraSpec) -> CameraOrbitJson {
    let eye = Vec3::from(spec.eye);
    let target = Vec3::from(spec.target);
    let offset = eye - target;
    let distance = offset.length().max(1e-4);
    let dir = offset / distance;
    let pitch = dir
        .y
        .clamp(-1.0, 1.0)
        .asin()
        .to_degrees()
        .clamp(-89.5, 89.5);
    let yaw = dir.x.atan2(dir.z).to_degrees();
    CameraOrbitJson {
        yaw,
        pitch,
        distance,
        target: target.to_array(),
        eye: eye.to_array(),
        fov: if spec.fov > 0.0 { spec.fov } else { 45.0 },
    }
}

pub fn default_camera_spec(world: &CompiledWorld, camera_name: Option<&str>) -> CameraSpec {
    if let Some(name) = camera_name.map(str::trim).filter(|s| !s.is_empty()) {
        if name != "default" {
            if let Some(&spec) = world.cameras.get(name) {
                return spec;
            }
        }
    }
    if let Some(spec) = world.camera {
        return spec;
    }
    if let Some(name) = camera_name.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(&spec) = world.cameras.get(name) {
            return spec;
        }
    }
    let bb = if world.bounds.is_valid() {
        world.bounds
    } else {
        world.all_bounds
    };
    let center = if bb.is_valid() { bb.center() } else { Vec3::ZERO };
    let diag = if bb.is_valid() {
        bb.extent().length().max(0.1)
    } else {
        2.0
    };
    let dir = View::direction(35.0, 22.0);
    let eye = center + dir * (diag * 1.45);
    CameraSpec {
        eye: eye.to_array(),
        target: center.to_array(),
        fov: 45.0,
        near: None,
        far: None,
    }
}

pub fn resolve_view_from_params(world: &CompiledWorld, params: &FrameParams) -> View {
    let base_spec = default_camera_spec(world, params.camera_name.as_deref());
    let base_orbit = camera_spec_to_orbit(base_spec);

    let target = params
        .target
        .map(Vec3::from)
        .unwrap_or_else(|| Vec3::from(base_spec.target));
    let fov = params.fov.unwrap_or(base_spec.fov).clamp(5.0, 150.0);

    let eye = if let Some(explicit_eye) = params.eye {
        Vec3::from(explicit_eye)
    } else if params.yaw.is_some()
        || params.pitch.is_some()
        || params.distance.is_some()
        || params.target.is_some()
    {
        let yaw = params.yaw.unwrap_or(base_orbit.yaw);
        let pitch = params.pitch.unwrap_or(base_orbit.pitch).clamp(-89.5, 89.5);
        let distance = params.distance.unwrap_or(base_orbit.distance).max(1e-3);
        target + View::direction(yaw, pitch) * distance
    } else {
        Vec3::from(base_spec.eye)
    };

    if params.ortho.unwrap_or(false) {
        let dir = (eye - target).normalize_or_zero();
        let dir = if dir.length_squared() < 1e-8 {
            View::direction(35.0, 22.0)
        } else {
            dir
        };
        let mut v = View::ortho_with_all(world.bounds, world.all_bounds, dir, 1.15);
        v.target = target;
        if let Some(span) = params.span {
            v.span = span.max(1e-4);
        } else if let Some(dist) = params.distance {
            v.span = (dist * (fov.to_radians() * 0.5).tan()).max(1e-4);
        }
        return v;
    }

    let spec = CameraSpec {
        eye: eye.to_array(),
        target: target.to_array(),
        fov,
        near: base_spec.near,
        far: base_spec.far,
    };
    View::perspective_with_all(spec, world.bounds, world.all_bounds)
}

pub fn resolve_cuts(params: &FrameParams) -> (Vec3, Vec3) {
    let cmin = params
        .cut_min
        .map(Vec3::from)
        .unwrap_or_else(|| Vec3::splat(-1.0e6));
    let cmax = params
        .cut_max
        .map(Vec3::from)
        .unwrap_or_else(|| Vec3::splat(1.0e6));
    (cmin, cmax)
}

pub fn resolve_render_mode(params: &FrameParams) -> RenderMode {
    let raw = params.pass.as_deref().or(params.mode.as_deref());
    raw.and_then(|s| RenderMode::from_name(&s.to_ascii_lowercase()))
        .unwrap_or(RenderMode::Lit)
}

pub fn resolve_pt_pass(params: &FrameParams) -> PassMode {
    let raw = params.pass.as_deref().or(params.mode.as_deref());
    raw.and_then(|s| PassMode::from_name(&s.to_ascii_lowercase()))
        .unwrap_or(PassMode::Final)
}

pub fn resolve_bg_overrides(params: &FrameParams) -> (Option<[f32; 3]>, Option<bool>) {
    let (mut bg_color, mut env_bg) = match params
        .bg_mode
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("dark") => (Some([0.025, 0.030, 0.042]), Some(false)),
        Some("studio") | Some("neutral") => (Some([0.11, 0.12, 0.14]), Some(false)),
        Some("light") | Some("white") => (Some([0.78, 0.80, 0.84]), Some(false)),
        Some("hdri") | Some("env") => (None, Some(true)),
        Some("solid") => (None, Some(false)),
        _ => (None, None),
    };
    if let Some(c) = params.bg_color {
        bg_color = Some(c);
    }
    if let Some(eb) = params.env_bg {
        env_bg = Some(eb);
    }
    (bg_color, env_bg)
}

pub fn resolve_render_overrides(params: &FrameParams) -> RenderOverrides {
    let (bg_color, env_bg) = resolve_bg_overrides(params);
    RenderOverrides {
        bloom: params.bloom,
        bg_color,
        env_bg,
        interactive: params.interactive.unwrap_or(false),
    }
}

pub fn build_compile_meta(
    project: &Project,
    source: &str,
    world: &CompiledWorld,
    ao_rays: usize,
    gpu_upload_ms: f64,
) -> CompileMetaJson {
    let screens = list_project_screens(project);
    let mut cameras: Vec<String> = Vec::new();
    if world.camera.is_some() && !world.cameras.contains_key("default") {
        cameras.push("default".to_string());
    }
    cameras.extend(world.cameras.keys().cloned());
    let active_camera = if world.camera.is_some() {
        Some("default".to_string())
    } else {
        None
    };

    CompileMetaJson {
        screens,
        active_screen: world.screen.clone(),
        cameras,
        active_camera,
        parts: world.instances.len(),
        unique_meshes: world.meshes.len(),
        triangles: world.triangle_count,
        materials: world.materials.len(),
        textures: world.textures.len(),
        compile_ms: world.stats.compile_ms,
        gpu_upload_ms,
        ao_rays,
        bounds: world_bounds_json(world),
        has_animation: detect_has_animation(source, world),
        time_range: [0.0, world.timeline.duration],
        fps: world.timeline.fps,
        looping: world.timeline.looping,
        time: world.time,
        warnings: world.rig_warnings.clone(),
        response_mode: response_mode_name(world.response.mode).to_string(),
    }
}

pub fn pick_in_world(
    world: &CompiledWorld,
    space: &SpaceIndex,
    width: u32,
    height: u32,
    nx: f32,
    ny: f32,
    params: &FrameParams,
) -> PickResultJson {
    if !nx.is_finite() || !ny.is_finite() || !(0.0..=1.0).contains(&nx) || !(0.0..=1.0).contains(&ny) {
        return PickResultJson {
            hit: false,
            part: None,
            world_pos: None,
            normal: None,
            distance: None,
            material: None,
        };
    }
    let view = resolve_view_from_params(world, params);
    let cuts = resolve_cuts(params);
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    let inv = view.matrix(aspect).inverse();
    let ndc_x = 2.0 * nx - 1.0;
    let ndc_y = 1.0 - 2.0 * ny;
    let p0 = inv * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let p1 = inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    let origin = p0.truncate() / p0.w;
    let far_pt = p1.truncate() / p1.w;
    let delta = far_pt - origin;
    let max_t = delta.length();
    let dir = delta / max_t.max(1e-8);

    if let Some(hit) = space
        .bvh
        .intersect_ray_filtered(origin, dir, max_t, Some(cuts), None)
    {
        let idx = hit.item_index as usize;
        let inst = world.instances.get(idx);
        let part = inst
            .map(|i| i.path.clone())
            .or_else(|| space.paths.get(idx).cloned());
        let material = inst.and_then(|i| {
            world
                .materials
                .iter()
                .find(|m| m.id == i.material_id)
                .map(|m| m.name.clone())
        });
        let distance = (hit.point - view.eye).length();
        PickResultJson {
            hit: true,
            part,
            world_pos: Some(hit.point.to_array()),
            normal: Some(hit.normal.to_array()),
            distance: Some(distance),
            material,
        }
    } else {
        PickResultJson {
            hit: false,
            part: None,
            world_pos: None,
            normal: None,
            distance: None,
            material: None,
        }
    }
}

pub fn build_parts_list(world: &CompiledWorld) -> Vec<PartInfoJson> {
    let mat_names: HashMap<u32, &str> = world
        .materials
        .iter()
        .map(|m| (m.id, m.name.as_str()))
        .collect();
    world
        .instances
        .iter()
        .map(|inst| {
            let bb = inst.world_bounds;
            let mat = mat_names
                .get(&inst.material_id)
                .copied()
                .unwrap_or("default")
                .to_string();
            PartInfoJson {
                path: inst.path.clone(),
                material: mat,
                bounds: PartBoundsJson {
                    min: bb.min.to_array(),
                    max: bb.max.to_array(),
                    center: bb.center().to_array(),
                    size: bb.extent().to_array(),
                },
                triangles: inst.mesh.indices.len() / 3,
                include_in_bounds: inst.include_in_bounds,
                include_in_verify: inst.include_in_verify,
            }
        })
        .collect()
}

fn normalize_finding_path(path: &str) -> String {
    path.split('/')
        .map(|seg| match seg.rfind(':') {
            Some(pos)
                if seg[pos + 1..].chars().all(|c| c.is_ascii_digit())
                    && pos + 1 < seg.len() =>
            {
                &seg[..pos]
            }
            _ => seg,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn kind_priority(kind: FindingKind) -> u8 {
    match kind {
        FindingKind::Floating => 0,
        FindingKind::Overlap => 1,
        FindingKind::NearMissGap => 2,
    }
}

pub fn build_verify_result(world: &CompiledWorld, report: VerifyReport) -> VerifyResultJson {
    // Top-level part group counts
    let mut group_counts: BTreeMap<String, usize> = BTreeMap::new();
    for inst in &world.instances {
        let seg = inst.path.split('/').next().unwrap_or(&inst.path);
        let clean = match seg.rfind(':') {
            Some(pos)
                if seg[pos + 1..].chars().all(|c| c.is_ascii_digit())
                    && pos + 1 < seg.len() =>
            {
                &seg[..pos]
            }
            _ => seg,
        };
        *group_counts.entry(clean.to_string()).or_insert(0) += 1;
    }
    let mut parts_by_group: Vec<VerifyPartGroupCount> = group_counts
        .into_iter()
        .map(|(group, count)| VerifyPartGroupCount { group, count })
        .collect();
    parts_by_group.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.group.cmp(&b.group)));

    // Grouped findings matching `spatial-studio check` default summary
    struct GroupBucket<'a> {
        kind: FindingKind,
        severity: FindingSeverity,
        norm_a: String,
        norm_b: String,
        count: usize,
        worst_mm: f32,
        sample: &'a SpatialFinding,
    }
    let mut buckets: BTreeMap<(u8, String, String), GroupBucket<'_>> = BTreeMap::new();
    for f in &report.findings {
        let na = normalize_finding_path(&f.part_a);
        let nb = normalize_finding_path(&f.part_b);
        let (ka, kb) = if f.kind == FindingKind::Overlap && nb < na {
            (nb, na)
        } else {
            (na, nb)
        };
        let key = (kind_priority(f.kind), ka.clone(), kb.clone());
        buckets
            .entry(key)
            .and_modify(|b| {
                b.count += 1;
                if f.metric_mm > b.worst_mm {
                    b.worst_mm = f.metric_mm;
                    b.sample = f;
                }
            })
            .or_insert(GroupBucket {
                kind: f.kind,
                severity: f.severity,
                norm_a: ka,
                norm_b: kb,
                count: 1,
                worst_mm: f.metric_mm,
                sample: f,
            });
    }
    let mut grouped: Vec<GroupBucket<'_>> = buckets.into_values().collect();
    grouped.sort_by(|a, b| {
        kind_priority(a.kind)
            .cmp(&kind_priority(b.kind))
            .then_with(|| b.worst_mm.total_cmp(&a.worst_mm))
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.norm_a.cmp(&b.norm_a))
            .then_with(|| a.norm_b.cmp(&b.norm_b))
    });
    let groups: Vec<VerifyGroupJson> = grouped
        .into_iter()
        .map(|g| VerifyGroupJson {
            kind: g.kind,
            severity: g.severity,
            part_a: g.norm_a,
            part_b: g.norm_b,
            count: g.count,
            worst_mm: g.worst_mm,
            point: g.sample.point,
            suggested_cut: g.sample.suggested_cut.clone(),
        })
        .collect();

    VerifyResultJson {
        screen: world.screen.clone(),
        parts: world.instances.len(),
        unique_meshes: world.meshes.len(),
        triangles: world.triangle_count,
        materials: world.materials.len(),
        textures: world.textures.len(),
        warnings: world.rig_warnings.clone(),
        parts_checked: report.parts_checked,
        parts_excluded_bounds0: report.parts_excluded_bounds0,
        pairs_broadphase: report.pairs_broadphase,
        pairs_narrowphase: report.pairs_narrowphase,
        unique_pairs_tested: report.unique_pairs_tested,
        budget_capped_pairs: report.budget_capped_pairs,
        budget_capped: report.budget_capped,
        verify_ms: report.verify_ms,
        overlaps: report.overlaps,
        floating: report.floating,
        near_miss_gaps: report.near_miss_gaps,
        tol_mm: report.tol_mm,
        gap_mm: report.gap_mm,
        parts_by_group,
        groups,
        findings: report.findings,
    }
}

/// Core target-independent scene session state (compilation, assets, BVH, verify, export).
#[derive(Default)]
pub struct CoreSession {
    pub compiler: SceneCompiler,
    pub preloaded_assets: Arc<HashMap<String, Vec<u8>>>,
    pub last_source: String,
    pub project: Option<Project>,
    pub active_screen: String,
    pub world: Option<CompiledWorld>,
    pub space: Option<SpaceIndex>,
}

impl CoreSession {
    pub fn new() -> Self {
        #[cfg_attr(not(target_arch = "wasm32"), allow(unused_mut))]
        let mut s = Self::default();
        // Fast-first browser load: skip CPU raycast vertex-AO baking on single-threaded WASM
        // by default while keeping curvature/edge/wear, real-time shadows, SSAO, IBL, and PBR.
        // Users can opt into baked vertex AO on demand via `set_ao_rays(rays)`.
        #[cfg(target_arch = "wasm32")]
        {
            s.compiler.set_bake_ao_rays(0);
        }
        s
    }

    pub fn set_ao_rays(&mut self, rays: usize) {
        self.compiler.set_bake_ao_rays(rays);
    }

    pub fn ao_rays(&self) -> usize {
        self.compiler.bake_ao_rays
    }

    pub fn clear_assets(&mut self) {
        Arc::make_mut(&mut self.preloaded_assets).clear();
    }

    pub fn set_asset(&mut self, path: &str, bytes: &[u8]) {
        Arc::make_mut(&mut self.preloaded_assets).insert(path.to_string(), bytes.to_vec());
    }

    pub fn compile(
        &mut self,
        source: &str,
        screen: Option<String>,
        time: f32,
    ) -> Result<CompileMetaJson, String> {
        let project = Project::from_source(source).map_err(|e| e.to_string())?;
        let target_screen = screen
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| project.default_screen())
            .ok_or_else(|| "scene contains no renderable screen or definition".to_string())?;

        let opts = CompileOptions {
            skip_ao_bake: false,
            skip_pbr_textures: false,
            preloaded_assets: Arc::clone(&self.preloaded_assets),
        };
        let world = self
            .compiler
            .compile_with_options(&project, &target_screen, time, opts)
            .map_err(|e| e.to_string())?;
        let meta = build_compile_meta(&project, source, &world, self.compiler.bake_ao_rays, 0.0);

        self.last_source = source.to_string();
        self.project = Some(project);
        self.active_screen = target_screen;
        self.world = Some(world);
        // Lazy BVH construction: built on first `pick()` or `pathtrace_step()` call.
        self.space = None;
        Ok(meta)
    }

    pub fn set_time(&mut self, time: f32) -> Result<SetTimeMetaJson, String> {
        let project = self
            .project
            .as_ref()
            .ok_or_else(|| "no compiled scene loaded; call compile() first".to_string())?;
        let opts = CompileOptions {
            skip_ao_bake: false,
            skip_pbr_textures: false,
            preloaded_assets: Arc::clone(&self.preloaded_assets),
        };
        let world = self
            .compiler
            .compile_with_options(project, &self.active_screen, time, opts)
            .map_err(|e| e.to_string())?;
        let meta = SetTimeMetaJson {
            parts: world.instances.len(),
            triangles: world.triangle_count,
            compile_ms: world.stats.compile_ms,
            time: world.time,
        };
        self.world = Some(world);
        // Lazy BVH construction: avoids rebuilding world BVH on every 4D frame.
        self.space = None;
        Ok(meta)
    }

    /// Lazily build and return `(&CompiledWorld, &SpaceIndex)` when needed for picking or path tracing.
    pub fn ensure_world_and_space(&mut self) -> Result<(&CompiledWorld, &SpaceIndex), String> {
        let world = self
            .world
            .as_ref()
            .ok_or_else(|| "no compiled scene loaded; call compile() first".to_string())?;
        let space = self.space.get_or_insert_with(|| SpaceIndex::build(world));
        Ok((world, space))
    }

    /// Exact BVH ray-pick at normalized canvas coordinates `(nx, ny)`, lazily building `SpaceIndex`.
    pub fn pick(
        &mut self,
        width: u32,
        height: u32,
        nx: f32,
        ny: f32,
        params: &FrameParams,
    ) -> PickResultJson {
        let Ok((world, space)) = self.ensure_world_and_space() else {
            return PickResultJson {
                hit: false,
                part: None,
                world_pos: None,
                normal: None,
                distance: None,
                material: None,
            };
        };
        pick_in_world(world, space, width, height, nx, ny, params)
    }

    pub fn verify(&self) -> Result<VerifyResultJson, String> {
        let world = self
            .world
            .as_ref()
            .ok_or_else(|| "no compiled scene loaded; call compile() first".to_string())?;
        let cfg = world
            .verify_config
            .clone()
            .unwrap_or_else(VerifyConfig::default);
        let report = world.verify(&cfg);
        Ok(build_verify_result(world, report))
    }

    pub fn list_parts(&self) -> Vec<PartInfoJson> {
        self.world
            .as_ref()
            .map(build_parts_list)
            .unwrap_or_default()
    }

    pub fn export_glb(&self) -> Result<Vec<u8>, String> {
        let world = self
            .world
            .as_ref()
            .ok_or_else(|| "no compiled scene loaded; call compile() first".to_string())?;
        studio_export::gltf::build_glb(world).map_err(|e| e.to_string())
    }

    pub fn export_usda(&self) -> Result<String, String> {
        let world = self
            .world
            .as_ref()
            .ok_or_else(|| "no compiled scene loaded; call compile() first".to_string())?;
        Ok(studio_export::usd::build_usda(world))
    }

    pub fn default_camera(&self, camera_name: Option<&str>) -> Option<CameraOrbitJson> {
        let world = self.world.as_ref()?;
        let spec = default_camera_spec(world, camera_name);
        Some(camera_spec_to_orbit(spec))
    }
}

/// Extract deduplicated, sorted external asset paths referenced by `.studio` source.
pub fn extract_assets_vec(source: &str) -> Vec<String> {
    extract_asset_paths(source)
}

/// Helper to build a `PathTraceConfig` from parsed `PathTraceParams`.
pub fn build_pathtrace_config(params: &PathTraceParams) -> PathTraceConfig {
    let cuts = resolve_cuts(&params.frame);
    let pass = resolve_pt_pass(&params.frame);
    let (bg_color, env_bg) = resolve_bg_overrides(&params.frame);
    PathTraceConfig {
        cuts,
        pass,
        radiance_clamp: params.radiance_clamp.unwrap_or(12.0),
        denoise: params.denoise.unwrap_or(true),
        bg_color,
        env_bg,
    }
}

// ---------------------------------------------------------------------------
// wasm32-unknown-unknown `#[wasm_bindgen]` WebGPU engine surface
// ---------------------------------------------------------------------------

#[cfg(target_arch = "wasm32")]
thread_local! {
    static GPU_DONE_NEXT_ID: std::cell::Cell<u32> = const { std::cell::Cell::new(1) };
    static GPU_DONE_RESOLVERS: std::cell::RefCell<HashMap<u32, js_sys::Function>> =
        std::cell::RefCell::new(HashMap::new());
}

#[cfg(target_arch = "wasm32")]
fn to_js<T: Serialize>(value: &T) -> Result<JsValue, JsValue> {
    value
        .serialize(&Serializer::json_compatible())
        .map_err(|e| JsValue::from_str(&format!("JS serialization error: {e}")))
}

#[cfg(target_arch = "wasm32")]
fn js_err(msg: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&msg.to_string())
}

/// Collect all external asset paths (`image`, `env`, `relief_mesh`, `cutout_mesh`) referenced
/// by `.studio` source text so the browser can pre-fetch them before `compile()`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn extract_assets(source: &str) -> JsValue {
    let paths = extract_asset_paths(source);
    to_js(&paths).unwrap_or(JsValue::NULL)
}

/// Client-side WebGPU Spatial Studio engine bound to a browser `<canvas>`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct StudioEngine {
    session: CoreSession,
    renderer: WgpuRenderer,
    pathtracer: PathTracer,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl StudioEngine {
    /// Initialize client-side WebGPU directly against an HTML `<canvas>` element.
    /// Installs `console_error_panic_hook` once for clean browser devtools stack traces.
    pub async fn create(canvas: web_sys::HtmlCanvasElement) -> Result<StudioEngine, JsValue> {
        console_error_panic_hook::set_once();
        let (ctx, surface, surface_config) = GpuContext::new_for_canvas(canvas)
            .await
            .map_err(js_err)?;
        let pathtracer = PathTracer::new(&ctx);
        let renderer =
            WgpuRenderer::with_context(ctx, surface_config.width, surface_config.height)
                .map_err(js_err)?;
        Ok(Self {
            session: CoreSession::new(),
            renderer,
            pathtracer,
            surface,
            surface_config,
        })
    }

    /// Resize the WebGPU swapchain surface and offscreen targets (width/height in physical pixels).
    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.surface_config.width == w && self.surface_config.height == h {
            return;
        }
        self.surface_config.width = w;
        self.surface_config.height = h;
        self.surface
            .configure(&self.renderer.ctx.device, &self.surface_config);
        self.renderer.resize(w, h);
        self.pathtracer.reset_accumulation();
    }

    /// Set baked CPU vertex-AO ray count (`0` = fast-first browser default, e.g. `8` = full baked AO).
    /// Call `compile()` afterwards to rebuild meshes with the new AO setting.
    pub fn set_ao_rays(&mut self, rays: u32) {
        self.session.set_ao_rays(rays as usize);
    }

    /// Return the current baked vertex-AO ray count.
    pub fn ao_rays(&self) -> u32 {
        self.session.ao_rays() as u32
    }

    /// Return a Promise that resolves once the browser WebGPU queue finishes all submitted work.
    pub fn wait_gpu_done(&self) -> js_sys::Promise {
        let queue = &self.renderer.ctx.queue;
        js_sys::Promise::new(&mut |resolve, _reject| {
            let id = GPU_DONE_NEXT_ID.with(|cell| {
                let cur = cell.get();
                cell.set(cur.wrapping_add(1).max(1));
                cur
            });
            GPU_DONE_RESOLVERS.with(|map| {
                map.borrow_mut().insert(id, resolve);
            });
            queue.on_submitted_work_done(move || {
                let maybe_fn = GPU_DONE_RESOLVERS.with(|map| map.borrow_mut().remove(&id));
                if let Some(resolve_fn) = maybe_fn {
                    let _ = resolve_fn.call0(&JsValue::UNDEFINED);
                }
            });
        })
    }

    /// Clear all preloaded external asset bytes.
    pub fn clear_assets(&mut self) {
        self.session.clear_assets();
    }

    /// Preload raw bytes (PNG, JPEG, Radiance `.hdr`) for an external asset path referenced in `.studio`.
    pub fn set_asset(&mut self, path: &str, bytes: &[u8]) {
        self.session.set_asset(path, bytes);
    }

    /// Compile `.studio` source at `time` (selecting `screen` or the project default screen),
    /// pre-upload GPU scene buffers, reset path-trace accumulation, and return scene metadata.
    pub fn compile(
        &mut self,
        source: &str,
        screen: Option<String>,
        time: f32,
    ) -> Result<JsValue, JsValue> {
        let mut meta = self
            .session
            .compile(source, screen, time)
            .map_err(js_err)?;
        if let Some(ref world) = self.session.world {
            meta.gpu_upload_ms = self.renderer.prepare_scene(world);
        }
        self.pathtracer.clear_scene_cache();
        to_js(&meta)
    }

    /// Re-evaluate the active compiled `.studio` project at animation timestamp `time` (seconds),
    /// leveraging persistent incremental AST/mesh/texture caches.
    pub fn set_time(&mut self, time: f32) -> Result<JsValue, JsValue> {
        let meta = self.session.set_time(time).map_err(js_err)?;
        if let Some(ref world) = self.session.world {
            let _ = self.renderer.prepare_scene(world);
        }
        self.pathtracer.clear_scene_cache();
        to_js(&meta)
    }

    /// Render a single WebGPU raster PBR/stylized frame directly to the `<canvas>` surface
    /// with zero CPU readback.
    pub fn render_frame(&mut self, params_json: &str) -> Result<(), JsValue> {
        let world = self
            .session
            .world
            .as_ref()
            .ok_or_else(|| js_err("no compiled scene loaded; call compile() first"))?;
        let params = parse_frame_params(params_json).map_err(js_err)?;
        let view = resolve_view_from_params(world, &params);
        let cuts = resolve_cuts(&params);
        let mode = resolve_render_mode(&params);
        let overrides = resolve_render_overrides(&params);
        let res = self.renderer.render_to_surface(
            world,
            view,
            cuts,
            mode,
            overrides,
            &self.surface,
            self.surface_config.format,
        );
        match res {
            Ok(_) => Ok(()),
            Err(_) => {
                // Reconfigure swapchain once on Lost/Outdated surface and retry cleanly.
                self.surface
                    .configure(&self.renderer.ctx.device, &self.surface_config);
                self.renderer
                    .render_to_surface(
                        world,
                        view,
                        cuts,
                        mode,
                        overrides,
                        &self.surface,
                        self.surface_config.format,
                    )
                    .map(|_| ())
                    .map_err(js_err)
            }
        }
    }

    /// Trace `samples_per_step` incremental WebGPU path-trace samples, accumulate on GPU,
    /// and blit directly to `<canvas>` with zero CPU readback.
    /// Returns `{ accumulated_spp, target_spp, done, step_ms }`.
    pub fn pathtrace_step(&mut self, params_json: &str) -> Result<JsValue, JsValue> {
        let (world, space) = self.session.ensure_world_and_space().map_err(js_err)?;
        let params = parse_pathtrace_params(params_json).map_err(js_err)?;
        let view = resolve_view_from_params(world, &params.frame);
        let config = build_pathtrace_config(&params);
        let samples_per_step = params.samples_per_step.unwrap_or(1).clamp(1, 16);
        let target_spp = params.target_spp.unwrap_or(64).clamp(1, 512);
        let bounces = params.bounces.unwrap_or(6).clamp(1, 8);

        let res = self.pathtracer.step_to_surface(
            &self.renderer.ctx,
            world,
            space,
            view,
            self.surface_config.width,
            self.surface_config.height,
            samples_per_step,
            target_spp,
            bounces,
            config,
            &self.surface,
            self.surface_config.format,
        );
        let step = match res {
            Ok(s) => s,
            Err(_) => {
                self.surface
                    .configure(&self.renderer.ctx.device, &self.surface_config);
                self.pathtracer
                    .step_to_surface(
                        &self.renderer.ctx,
                        world,
                        space,
                        view,
                        self.surface_config.width,
                        self.surface_config.height,
                        samples_per_step,
                        target_spp,
                        bounces,
                        config,
                        &self.surface,
                        self.surface_config.format,
                    )
                    .map_err(js_err)?
            }
        };
        to_js(&step)
    }

    /// Reset progressive path-trace sample accumulation (keeps cached BVH/material GPU buffers).
    pub fn reset_pathtrace(&mut self) {
        self.pathtracer.reset_accumulation();
    }

    /// Exact BVH ray-pick at normalized canvas coordinates `(nx, ny)` in `[0, 1]`.
    /// Lazily builds `SpaceIndex` on first call.
    /// Returns `{ hit, part, world_pos, normal, distance, material }`.
    pub fn pick(&mut self, nx: f32, ny: f32, params_json: &str) -> JsValue {
        let params = parse_frame_params(params_json).unwrap_or_default();
        let hit = self.session.pick(
            self.surface_config.width,
            self.surface_config.height,
            nx,
            ny,
            &params,
        );
        to_js(&hit).unwrap_or(JsValue::NULL)
    }

    /// Run Verifier 2.0 on the compiled world and return grouped summary + full diagnostics JSON.
    pub fn verify(&self) -> Result<JsValue, JsValue> {
        let report = self.session.verify().map_err(js_err)?;
        to_js(&report)
    }

    /// Return part list (`path`, `material`, `bounds`, `triangles`) for the Inspector panel.
    pub fn list_parts(&self) -> JsValue {
        let parts = self.session.list_parts();
        to_js(&parts).unwrap_or(JsValue::NULL)
    }

    /// Export hierarchical binary glTF 2.0 (`.glb`) directly in the browser.
    pub fn export_glb(&self) -> Result<Vec<u8>, JsValue> {
        self.session.export_glb().map_err(js_err)
    }

    /// Export hierarchical OpenUSD ASCII (`.usda`) directly in the browser.
    pub fn export_usda(&self) -> Result<String, JsValue> {
        self.session.export_usda().map_err(js_err)
    }

    /// Return `{ yaw, pitch, distance, target, eye, fov }` derived from the active screen/named
    /// camera or scene bounds so JS orbit controls match the scene camera cleanly.
    pub fn default_camera(&self, camera_name: Option<String>) -> JsValue {
        let cam = self
            .session
            .default_camera(camera_name.as_deref())
            .unwrap_or(CameraOrbitJson {
                yaw: 35.0,
                pitch: 22.0,
                distance: 3.0,
                target: [0.0, 0.0, 0.0],
                eye: (View::direction(35.0, 22.0) * 3.0).to_array(),
                fov: 45.0,
            });
        to_js(&cam).unwrap_or(JsValue::NULL)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_SCENE: &str = r#"
mat brass { color #c89d42; metal 0.9; rough 0.25 }
scene main {
  timeline duration=4.0 fps=24
  camera 0 1.2 3.0 0 0.5 0 42
  camera close 0.4 0.8 1.4 0 0.5 0 35
  group plinth {
    box brass 0 0 0 1.0 0.2 1.0
  }
  group hero {
    ball brass 0 0.5 0 0.3
  }
}
scene alt {
  box brass 0 0 0 0.5 0.5 0.5
}
"#;

    #[test]
    fn session_compile_camera_pick_verify_export_roundtrip() {
        let mut s = CoreSession::new();
        let meta = s.compile(SAMPLE_SCENE, None, 0.0).expect("compile");
        assert_eq!(meta.active_screen, "main");
        assert_eq!(meta.screens, vec!["main".to_string(), "alt".to_string()]);
        assert_eq!(meta.cameras, vec!["default".to_string(), "close".to_string()]);
        assert_eq!(meta.active_camera.as_deref(), Some("default"));
        assert!(meta.has_animation);
        assert_eq!(meta.time_range, [0.0, 4.0]);
        assert_eq!(meta.response_mode, "pbr");
        assert_eq!(meta.parts, 2);
        assert!(meta.triangles > 0);
        // Lazy BVH: compile() does NOT build SpaceIndex eagerly
        assert!(s.space.is_none());

        let cam_def = s.default_camera(None).expect("default cam");
        assert!((cam_def.fov - 42.0).abs() < 1e-3);
        let recomputed_eye =
            Vec3::from(cam_def.target) + View::direction(cam_def.yaw, cam_def.pitch) * cam_def.distance;
        assert!((recomputed_eye - Vec3::from(cam_def.eye)).length() < 1e-4);

        let cam_close = s.default_camera(Some("close")).expect("close cam");
        assert!((cam_close.fov - 35.0).abs() < 1e-3);

        let parts = s.list_parts();
        assert_eq!(parts.len(), 2);
        assert!(parts.iter().all(|p| p.material == "brass"));

        // First pick() builds SpaceIndex lazily and hits the ball at (0, 0.5, 0)
        let hit = s.pick(800, 600, 0.5, 0.5, &FrameParams::default());
        assert!(s.space.is_some());
        assert!(hit.hit);
        assert!(hit.part.as_deref().unwrap_or("").contains("hero"));
        assert_eq!(hit.material.as_deref(), Some("brass"));

        let verify = s.verify().expect("verify");
        assert_eq!(verify.screen, "main");
        assert_eq!(verify.parts_checked, 2);

        // set_time() clears lazy SpaceIndex without rebuilding eagerly
        let tmeta = s.set_time(1.5).expect("set_time");
        assert_eq!(tmeta.parts, 2);
        assert!((tmeta.time - 1.5).abs() < 1e-5);
        assert!(s.space.is_none());

        // Subsequent pick() rebuilds SpaceIndex lazily
        let hit2 = s.pick(800, 600, 0.5, 0.5, &FrameParams::default());
        assert!(s.space.is_some());
        assert!(hit2.hit);

        let glb = s.export_glb().expect("glb");
        assert_eq!(&glb[..4], b"glTF");
        let usda = s.export_usda().expect("usda");
        assert!(usda.starts_with("#usda 1.0"));
    }

    #[test]
    fn session_set_ao_rays_updates_meta_and_invalidates_ir_hash() {
        let mut s = CoreSession::new();
        s.set_ao_rays(0);
        let m0 = s.compile(SAMPLE_SCENE, None, 0.0).expect("compile ao=0");
        assert_eq!(m0.ao_rays, 0);
        let h0 = s.world.as_ref().unwrap().ir_hash.clone();

        s.set_ao_rays(8);
        let m8 = s.compile(SAMPLE_SCENE, None, 0.0).expect("compile ao=8");
        assert_eq!(m8.ao_rays, 8);
        let h8 = s.world.as_ref().unwrap().ir_hash.clone();
        assert_ne!(h0, h8, "toggling AO rays must change ir_hash so GPU buffers re-upload");
    }

    #[test]
    fn frame_params_parse_bloom_bool_and_number_and_bg_modes() {
        let p_bool =
            parse_frame_params(r#"{"bloom": false, "bg_mode": "dark", "pass": "clay", "interactive": true}"#)
                .expect("parse bool bloom");
        assert_eq!(p_bool.bloom, Some(0.0));
        assert_eq!(resolve_render_mode(&p_bool), RenderMode::Clay);
        let ov = resolve_render_overrides(&p_bool);
        assert_eq!(ov.bloom, Some(0.0));
        assert_eq!(ov.env_bg, Some(false));
        assert!(ov.bg_color.is_some());
        assert!(ov.interactive);

        let p_num = parse_frame_params(r#"{"bloom": 1.5, "bg_mode": "hdri"}"#)
            .expect("parse float bloom");
        assert_eq!(p_num.bloom, Some(1.5));
        let ov2 = resolve_render_overrides(&p_num);
        assert_eq!(ov2.env_bg, Some(true));
        assert!(ov2.bg_color.is_none());
        assert!(!ov2.interactive);
    }
}
