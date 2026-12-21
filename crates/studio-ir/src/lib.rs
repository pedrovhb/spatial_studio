//! Canonical Scene IR, content-addressed incremental DAG compiler, 4D time evaluator,
//! and exact BVH spatial query engine.

pub mod compiler;
pub mod query;

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use studio_canvas2d::Texture2d;
use studio_geom::{Aabb, Bvh, Mesh};

pub use compiler::{CompileStats, SceneCompiler};
pub use query::{CameraSpec, SpaceIndex, View};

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
    /// Optional static emissive RGB color (when `emit` or `emit_color` uses a color/vec3 expression).
    pub emit_color: Option<[f32; 3]>,
    /// Optional texture index if the material primarily references a 2D canvas texture (for glTF export / path tracer).
    pub primary_tex: Option<u32>,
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
            emit_color: None,
            primary_tex: None,
            wgsl_body: String::new(),
            deform_wgsl_body: String::new(),
            content_hash: String::new(),
        }
    }

    pub fn is_transparent(&self) -> bool {
        self.alpha < 0.999 || self.trans > 0.01
    }
}

#[derive(Debug, Clone)]
pub struct InstanceIr {
    pub mesh_id: u32,
    pub mesh: Arc<Mesh>,
    pub matrix: Mat4,
    pub material_id: u32,
    pub path: String,
    pub world_bounds: Aabb,
    pub include_in_bounds: bool,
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
    pub textures: Vec<Arc<Texture2d>>,
    pub envmap: Option<Arc<EnvMapHdr>>,
    pub instances: Vec<InstanceIr>,
    pub lights: Vec<LightIr>,
    pub camera: Option<CameraSpec>,
    pub sky: SkyIr,
    pub timeline: TimelineIr,
    pub bounds: Aabb,
    pub triangle_count: usize,
    pub stats: CompileStats,
    pub ir_hash: String,
}

impl CompiledWorld {
    pub fn build_space(&self) -> SpaceIndex {
        SpaceIndex::build(self)
    }

    pub fn shader_hash(&self) -> String {
        let mut h = blake3::Hasher::new();
        for m in &self.materials {
            h.update(m.id.to_le_bytes().as_slice());
            h.update(m.wgsl_body.as_bytes());
            h.update(&[0xff]);
            h.update(m.deform_wgsl_body.as_bytes());
        }
        h.finalize().to_hex().to_string()
    }
}
