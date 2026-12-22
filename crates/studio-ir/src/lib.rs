//! Canonical Scene IR, content-addressed incremental DAG compiler, 4D time evaluator,
//! and exact BVH spatial query engine.

pub mod compiler;
pub mod material;
pub mod ports;
pub mod query;
pub mod rig;
pub mod verify;

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use studio_canvas2d::Texture2d;
use studio_geom::{Aabb, Mesh};

pub use compiler::{extract_asset_paths, CompileOptions, CompileStats, SceneCompiler};
pub use material::{compile_material_with_inheritance, MaterialLayerEval};
pub use ports::{AttachAlign, PortFrame, PortSnapKind};
pub use query::{CameraSpec, SpaceIndex, View};
pub use rig::{
    eval_light_atten, parse_response_ir, resolve_rig, RigSpec, STUDIO_LIGHT_ATTEN_K,
};
pub use verify::{
    verify_world, AllowRule, FindingKind, FindingSeverity, SpatialFinding, VerifyConfig,
    VerifyReport,
};

#[derive(Debug, thiserror::Error)]
pub enum IrError {
    #[error("Compile error: {0}")]
    Compile(String),
    #[error("Query error: {0}")]
    Query(String),
    #[error(transparent)]
    Lang(#[from] studio_lang::LangError),
    #[error(transparent)]
    Geom(#[from] studio_geom::GeomError),
    #[error(transparent)]
    Canvas2d(#[from] studio_canvas2d::Canvas2dError),
}

pub type Result<T> = std::result::Result<T, IrError>;

/// Stylized or physical tone-response transfer operator applied on pre-albedo irradiance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ResponseMode {
    #[default]
    Pbr = 0,
    Toon = 1,
    Cel = 2,
    Hatch = 3,
    Stipple = 4,
    Posterize = 5,
    Ink = 6,
}

impl ResponseMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "pbr" => Some(Self::Pbr),
            "toon" => Some(Self::Toon),
            "cel" => Some(Self::Cel),
            "hatch" => Some(Self::Hatch),
            "stipple" => Some(Self::Stipple),
            "posterize" => Some(Self::Posterize),
            "ink" => Some(Self::Ink),
            _ => None,
        }
    }
}

/// Complete scene response parameters shared across `studio-render` and `studio-pathtrace`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResponseIr {
    pub mode: ResponseMode,
    pub bands: f32,
    pub softness: f32,
    pub shadow_tint: [f32; 3],
    pub spec_band: f32,
    pub ink_width: f32,
    pub ink_color: [f32; 3],
    pub ink_depth_tol: f32,
    pub ink_normal_tol: f32,
    pub hatch_scale: f32,
    pub gi_weight: f32,
    /// Post-process HDR bloom strength multiplier (`0.0` disables bloom, default `1.0`).
    #[serde(default = "default_one")]
    pub bloom: f32,
}

impl Default for ResponseIr {
    fn default() -> Self {
        Self {
            mode: ResponseMode::Pbr,
            bands: 3.0,
            softness: 0.04,
            shadow_tint: [0.05, 0.07, 0.13],
            spec_band: 0.55,
            ink_width: 0.0,
            ink_color: [0.009, 0.007, 0.006], // ~#181412 linear
            ink_depth_tol: 0.03,
            ink_normal_tol: 32.0,
            hatch_scale: 16.0,
            gi_weight: 0.70,
            bloom: 1.0,
        }
    }
}

/// Multi-channel PBR material definition (both static scalar defaults for glTF/USD/pathtrace
/// and optional compiled WGSL shader body for per-pixel procedural PBR).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialIr {
    pub id: u32,
    pub name: String,
    pub base_color: [f32; 3],
    pub rough: f32,
    pub metal: f32,
    pub emit: f32,
    pub alpha: f32,
    pub coat: f32,
    pub coat_rough: f32,
    pub trans: f32,
    pub ior: f32,
    pub sss: f32,
    pub bump_scale: f32,
    pub alpha_cut: f32,
    #[serde(default = "default_normal_strength")]
    pub normal_strength: f32,
    #[serde(default)]
    pub has_alpha_cut: bool,
    /// Whether stylized ink outlines are enabled on this material (`ink = 0` disables ink outlines).
    #[serde(default = "default_true")]
    pub ink_enabled: bool,
    /// Optional static emissive RGB color (when `emit` or `emit_color` uses a color/vec3 expression).
    pub emit_color: Option<[f32; 3]>,
    /// Optional texture index if the material primarily references a 2D canvas texture (for glTF export / path tracer).
    pub primary_tex: Option<u32>,
    /// Starting offset in `CompiledWorld::mat_params` for hoisted literal constants.
    #[serde(default)]
    pub param_offset: u32,
    /// Hoisted literal constants (`vec4f` slots) referenced by `wgsl_body` as `mat_params[p_base + k]`.
    #[serde(default)]
    pub param_slots: Vec<[f32; 4]>,
    /// Compiled WGSL body statements evaluated inside `evalMaterial(id, ...)`. Empty => constant scalar PBR.
    pub wgsl_body: String,
    /// Compiled WGSL vertex deformation statements evaluated inside `evalDeform(id, ...)`. Empty => rigid.
    pub deform_wgsl_body: String,
    pub content_hash: String,
}

fn default_normal_strength() -> f32 {
    1.0
}

impl MaterialIr {
    pub fn solid_color(id: u32, name: String, rgb: [f32; 3]) -> Self {
        Self {
            id,
            name,
            base_color: rgb,
            rough: 0.62,
            metal: 0.0,
            emit: 0.0,
            alpha: 1.0,
            coat: 0.0,
            coat_rough: 0.12,
            trans: 0.0,
            ior: 1.5,
            sss: 0.0,
            bump_scale: 0.0,
            alpha_cut: 0.0,
            normal_strength: 1.0,
            has_alpha_cut: false,
            ink_enabled: true,
            emit_color: None,
            primary_tex: None,
            param_offset: 0,
            param_slots: Vec::new(),
            wgsl_body: String::new(),
            deform_wgsl_body: String::new(),
            content_hash: String::new(),
        }
    }

    pub fn is_transparent(&self) -> bool {
        self.alpha < 0.999 || self.trans > 0.01
    }
}

/// Articulated revolute joint parameters stored on a kinematic `TransformNode`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointSpec {
    pub pivot: [f32; 3],
    pub axis: [f32; 3],
    pub local_frame: bool,
    pub angle_rad: f32,
    /// Deterministic `(time_s, angle_rad)` keyframes sampled over `[0, timeline.duration]`.
    #[serde(default)]
    pub keyframes: Vec<(f32, f32)>,
}

/// First-class kinematic transform node decoupled from lexical `paint`/`group`/`bounds` scopes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformNode {
    pub id: usize,
    pub name: String,
    pub parent: Option<usize>,
    pub local_static: Mat4,
    pub joint: Option<JointSpec>,
    pub world_matrix: Mat4,
}

/// Relationship kind for declared spatial contacts emitted by `attach`, `seat`, and `span`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContactKind {
    Attach,
    Seat,
    Span,
}

/// Declared intentional contact between two emitted scene instances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContactLink {
    pub inst_a: usize,
    pub inst_b: usize,
    pub kind: ContactKind,
}

#[derive(Debug, Clone)]
pub struct InstanceIr {
    pub mesh_id: u32,
    pub mesh: Arc<Mesh>,
    pub matrix: Mat4,
    pub material_id: u32,
    pub path: String,
    pub world_bounds: Aabb,
    /// Controls framing bounds (`frame=0|1` or `bounds=0|1`).
    pub include_in_bounds: bool,
    /// Controls spatial verification membership (`verify=0|1` or `bounds=0|1`).
    pub include_in_verify: bool,
    /// Suppresses `Floating` findings for this instance (`floating=ok`).
    pub allow_floating: bool,
    /// Innermost enclosing `def` invocation path for context-invariant `ignore_same_parent`.
    pub def_instance: Option<String>,
    /// Whether stylized ink outlines are enabled on this instance (`ink=0|1`).
    pub ink_enabled: bool,
    pub node_id: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LightIr {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub radius: f32,
    pub power: f32,
    pub cast_shadow: bool,
}

/// Equirectangular linear-HDR environment map (`width * height * 3` f32 RGB).
#[derive(Debug, Clone)]
pub struct EnvMapHdr {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<f32>,
    pub content_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkyIr {
    pub color: [f32; 3],
    pub ambient: f32,
    pub fog: f32,
    pub sun_color: [f32; 3],
    pub sun_strength: f32,
    pub sun_dir: [f32; 3],
    pub studio_ibl: bool,
    #[serde(default)]
    pub envmap_path: Option<String>,
    #[serde(default = "default_one")]
    pub env_exposure: f32,
    #[serde(default)]
    pub env_rot: f32,
    #[serde(default = "default_true")]
    pub env_bg: bool,
    /// Optional explicit orthographic sun shadow XY full width in meters (`sun ... shadow_extent=<m>`).
    #[serde(default)]
    pub shadow_extent: Option<f32>,
    /// Optional group path prefix to focus sun shadow XY coverage (`sun ... shadow_focus=<group>`).
    #[serde(default)]
    pub shadow_focus: Option<String>,
}

fn default_one() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

impl Default for SkyIr {
    fn default() -> Self {
        Self {
            color: [0.06, 0.09, 0.16],
            ambient: 0.55,
            fog: 0.0,
            sun_color: [1.0, 0.92, 0.78],
            sun_strength: 2.8,
            sun_dir: Vec3::new(-0.45, 0.78, 0.43).normalize().to_array(),
            studio_ibl: false,
            envmap_path: None,
            env_exposure: 1.0,
            env_rot: 0.0,
            env_bg: true,
            shadow_extent: None,
            shadow_focus: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TimelineIr {
    pub duration: f32,
    pub fps: f32,
    pub looping: bool,
}

impl Default for TimelineIr {
    fn default() -> Self {
        Self {
            duration: 6.0,
            fps: 24.0,
            looping: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompiledWorld {
    pub screen: String,
    pub time: f32,
    pub meshes: Vec<Arc<Mesh>>,
    pub materials: Vec<MaterialIr>,
    /// Flattened GPU material parameter slots (`mat_params` storage buffer).
    pub mat_params: Vec<[f32; 4]>,
    pub textures: Vec<Arc<Texture2d>>,
    pub envmap: Option<Arc<EnvMapHdr>>,
    pub instances: Vec<InstanceIr>,
    pub nodes: Vec<TransformNode>,
    pub contact_links: Vec<ContactLink>,
    pub verify_config: Option<VerifyConfig>,
    pub lights: Vec<LightIr>,
    pub camera: Option<CameraSpec>,
    /// Named cameras declared in the scene (`camera <name> ex ey ez tx ty tz [fov]`).
    pub cameras: std::collections::BTreeMap<String, CameraSpec>,
    pub sky: SkyIr,
    pub response: ResponseIr,
    pub rig_warnings: Vec<String>,
    pub timeline: TimelineIr,
    /// Framing bounds (union of `include_in_bounds` instances).
    pub bounds: Aabb,
    /// Full drawn geometry bounds (union of ALL instances including `bounds=0` backdrops/roofs).
    pub all_bounds: Aabb,
    pub triangle_count: usize,
    pub stats: CompileStats,
    pub ir_hash: String,
}

impl CompiledWorld {
    pub fn build_space(&self) -> SpaceIndex {
        SpaceIndex::build(self)
    }

    pub fn verify(&self, config: &VerifyConfig) -> VerifyReport {
        verify_world(self, config)
    }

    /// Compute the tight world-space bounding box of all instances matching a group/path prefix
    /// (supports both raw names like `loom` / `drive/lever` and indexed paths like `loom:1`).
    pub fn bounds_for_prefix(&self, prefix: &str) -> Option<Aabb> {
        let trimmed = prefix.trim().trim_matches('/');
        if trimmed.is_empty() {
            return Some(self.bounds);
        }
        let q_segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
        if q_segs.is_empty() {
            return Some(self.bounds);
        }
        let seg_match = |pat: &str, seg: &str| -> bool {
            if pat == "*" {
                true
            } else if pat.contains(':') {
                pat == seg
            } else {
                seg.split(':').next().unwrap_or(seg) == pat
            }
        };
        let mut bb = Aabb::empty();
        let mut matched = false;
        // Pass 1: root-anchored prefix match
        for inst in &self.instances {
            let p_segs: Vec<&str> = inst.path.split('/').collect();
            if p_segs.len() >= q_segs.len()
                && q_segs.iter().zip(p_segs.iter()).all(|(q, p)| seg_match(q, p))
            {
                bb.expand_aabb(inst.world_bounds);
                matched = true;
            }
        }
        if matched && bb.is_valid() {
            return Some(bb);
        }
        // Pass 2: contiguous segment subsequence anywhere in hierarchy
        for inst in &self.instances {
            let p_segs: Vec<&str> = inst.path.split('/').collect();
            if p_segs.len() >= q_segs.len() {
                for start in 0..=(p_segs.len() - q_segs.len()) {
                    if q_segs
                        .iter()
                        .zip(&p_segs[start..start + q_segs.len()])
                        .all(|(q, p)| seg_match(q, p))
                    {
                        bb.expand_aabb(inst.world_bounds);
                        matched = true;
                        break;
                    }
                }
            }
        }
        if matched && bb.is_valid() {
            Some(bb)
        } else {
            None
        }
    }

    /// Hash only shader WGSL topology (`wgsl_body`, `deform_wgsl_body`, `response.mode`).
    /// Deliberately excludes raw `param_slots` and scalar `MaterialIr` defaults so editing
    /// numeric/color literals updates GPU storage buffers with ZERO shader rebuilds.
    pub fn shader_hash(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(&[self.response.mode as u8]);
        for m in &self.materials {
            h.update(m.id.to_le_bytes().as_slice());
            h.update(m.wgsl_body.as_bytes());
            h.update(&[0xff]);
            h.update(m.deform_wgsl_body.as_bytes());
        }
        h.finalize().to_hex().to_string()
    }
}
