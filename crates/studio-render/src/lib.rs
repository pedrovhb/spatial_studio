//! Native offscreen WebGPU PBR rasterizer with persistent GPU device, pipeline cache,
//! 2D texture array upload, sun + dual-paraboloid local shadow maps, diagnostic modes,
//! 2x2 turnaround sheets, and fast multi-frame turntable/animation bursts.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
#[cfg(not(target_arch = "wasm32"))]
use image::{ImageBuffer, Rgb, RgbImage};
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(not(target_arch = "wasm32"))]
use studio_geom::bvh::Aabb;
use studio_geom::{MeshSurfaceStats, Vertex};
use studio_ir::{CompiledWorld, LightIr, MaterialIr, ResponseIr, ResponseMode, View};
#[cfg(target_arch = "wasm32")]
use web_time::Instant;
use wgpu::util::DeviceExt;

pub const COMMON_WGSL: &str = include_str!("common.wgsl");
const SHADER_TEMPLATE: &str = include_str!("studio.wgsl");

#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("No compatible WebGPU adapter found")]
    NoAdapter,
    #[error("WebGPU device error: {0}")]
    Device(String),
    #[error("Render error: {0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, RenderError>;

/// Orthogonal intrinsic AOV / output pass selector shared across `studio-render`,
/// `studio-pathtrace`, and `studio-cli`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PassMode {
    #[default]
    Final = 0,
    Albedo = 1,
    Normal = 2,
    Direct = 3,
    Shadow = 4,
    Indirect = 5,
}

impl PassMode {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "final" | "lit" | "beauty" => Some(Self::Final),
            "albedo" => Some(Self::Albedo),
            "normal" | "normals" => Some(Self::Normal),
            "direct" => Some(Self::Direct),
            "shadow" | "shadows" => Some(Self::Shadow),
            "indirect" | "gi" => Some(Self::Indirect),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Final => "final",
            Self::Albedo => "albedo",
            Self::Normal => "normal",
            Self::Direct => "direct",
            Self::Shadow => "shadow",
            Self::Indirect => "indirect",
        }
    }

    pub fn to_render_mode(self) -> RenderMode {
        match self {
            Self::Final => RenderMode::Lit,
            Self::Albedo => RenderMode::GbufAlbedo,
            Self::Normal => RenderMode::GbufNormal,
            Self::Direct => RenderMode::AovDirect,
            Self::Shadow => RenderMode::AovShadow,
            Self::Indirect => RenderMode::AovIndirect,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderMode {
    Lit = 0,
    Clay = 1,
    Wire = 2,
    GbufAlbedo = 3,
    GbufRough = 4,
    GbufNormal = 5,
    GbufAo = 6,
    GbufCurv = 7,
    GbufDepth = 8,
    AovDirect = 9,
    AovShadow = 10,
    AovIndirect = 11,
}

impl RenderMode {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "lit" | "pbr" | "final" => Some(Self::Lit),
            "clay" => Some(Self::Clay),
            "wire" | "wireframe" => Some(Self::Wire),
            "albedo" => Some(Self::GbufAlbedo),
            "rough" | "roughness" => Some(Self::GbufRough),
            "normal" | "normals" => Some(Self::GbufNormal),
            "ao" => Some(Self::GbufAo),
            "curv" | "curvature" => Some(Self::GbufCurv),
            "depth" => Some(Self::GbufDepth),
            "direct" => Some(Self::AovDirect),
            "shadow" | "shadows" => Some(Self::AovShadow),
            "indirect" | "gi" => Some(Self::AovIndirect),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Lit => "lit",
            Self::Clay => "clay",
            Self::Wire => "wire",
            Self::GbufAlbedo => "albedo",
            Self::GbufRough => "rough",
            Self::GbufNormal => "normal",
            Self::GbufAo => "ao",
            Self::GbufCurv => "curv",
            Self::GbufDepth => "depth",
            Self::AovDirect => "direct",
            Self::AovShadow => "shadow",
            Self::AovIndirect => "indirect",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLight {
    position_radius: [f32; 4],
    color_power: [f32; 4],
    shadow_meta: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuMaterial {
    pub base_rough: [f32; 4],
    pub metal_emit_alpha_coat: [f32; 4],
    pub coat_trans_ior_sss: [f32; 4],
    pub bump_cut_tex_pad: [f32; 4],
    pub emit_color_has: [f32; 4],
    pub param_meta: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuResponseUniforms {
    pub mode_bands_soft_spec: [f32; 4],
    pub shadow_tint_gi: [f32; 4],
    pub ink_color_width: [f32; 4],
    pub ink_tols_hatch: [f32; 4],
}

impl GpuResponseUniforms {
    pub fn from_ir(r: &ResponseIr) -> Self {
        Self {
            mode_bands_soft_spec: [r.mode as u32 as f32, r.bands, r.softness, r.spec_band],
            shadow_tint_gi: [r.shadow_tint[0], r.shadow_tint[1], r.shadow_tint[2], r.gi_weight],
            ink_color_width: [r.ink_color[0], r.ink_color[1], r.ink_color[2], r.ink_width],
            ink_tols_hatch: [
                r.ink_depth_tol,
                r.ink_normal_tol.to_radians().cos(),
                r.hatch_scale,
                r.bloom.max(0.0),
            ],
        }
    }
}

pub fn build_gpu_materials(materials: &[MaterialIr]) -> Vec<GpuMaterial> {
    if materials.is_empty() {
        return vec![GpuMaterial {
            base_rough: [0.5, 0.5, 0.5, 0.5],
            metal_emit_alpha_coat: [0.0, 0.0, 1.0, 0.0],
            coat_trans_ior_sss: [0.1, 0.0, 1.5, 0.0],
            bump_cut_tex_pad: [0.0, 0.0, 1.0, 0.0],
            emit_color_has: [0.0, 0.0, 0.0, 0.0],
            param_meta: [0, 0, 0, 0],
        }];
    }
    materials
        .iter()
        .map(|m| {
            let (ec, has_ec) = match m.emit_color {
                Some(rgb) => (rgb, 1.0),
                None => ([0.0, 0.0, 0.0], 0.0),
            };
            GpuMaterial {
                base_rough: [m.base_color[0], m.base_color[1], m.base_color[2], m.rough],
                metal_emit_alpha_coat: [m.metal, m.emit, m.alpha, m.coat],
                coat_trans_ior_sss: [m.coat_rough, m.trans, m.ior, m.sss],
                bump_cut_tex_pad: [
                    m.bump_scale,
                    m.alpha_cut,
                    m.normal_strength,
                    if m.has_alpha_cut { 1.0 } else { 0.0 },
                ],
                emit_color_has: [ec[0], ec[1], ec[2], has_ec],
                param_meta: [
                    m.param_offset,
                    m.primary_tex.map(|id| id + 1).unwrap_or(0),
                    if m.wgsl_body.contains("out.trans") || m.wgsl_body.contains("out.alpha") {
                        1
                    } else {
                        0
                    },
                    0,
                ],
            }
        })
        .collect()
}

pub fn pack_mat_params(world: &CompiledWorld) -> Vec<[f32; 4]> {
    if world.mat_params.is_empty() {
        vec![[0.0; 4]]
    } else {
        world.mat_params.clone()
    }
}

pub fn pack_mesh_stats(world: &CompiledWorld) -> Vec<MeshSurfaceStats> {
    if world.meshes.is_empty() {
        vec![MeshSurfaceStats::zeroed()]
    } else {
        world.meshes.iter().map(|m| m.surface_stats).collect()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuFrame {
    camera: [[f32; 4]; 4],
    inv_camera: [[f32; 4]; 4],
    sun_shadow: [[f32; 4]; 4],
    eye: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    sun_dir_strength: [f32; 4],
    sun_color_ambient: [f32; 4],
    sky_fog: [f32; 4],
    env_meta: [f32; 4],
    tex_linear_mask: [u32; 4],
    cut_lights: [f32; 4],
    cut_min: [f32; 4],
    lens: [f32; 4],
    time_params: [f32; 4],
    response: GpuResponseUniforms,
    lights: [GpuLight; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuInstance {
    m0: [f32; 4],
    m1: [f32; 4],
    m2: [f32; 4],
    mat_meta: [u32; 4], // x = mat_id, y = inst_id, z = mesh_id, w = 0
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LocalShadowUniform {
    light_pos: [f32; 4],
    hemi_sign: [f32; 4],
}

struct DrawBatch {
    index_start: u32,
    index_count: u32,
    base_vertex: i32,
    inst_start: u32,
    inst_count: u32,
    center: Vec3,
    transparent: bool,
}

struct PackedScene {
    ir_hash: String,
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    inst_buf: wgpu::Buffer,
    mat_buf: wgpu::Buffer,
    mat_params_buf: wgpu::Buffer,
    mesh_stats_buf: wgpu::Buffer,
    tex_view: wgpu::TextureView,
    env_view: wgpu::TextureView,
    tex_linear_mask: [u32; 4],
    has_envmap: bool,
    batches: Vec<DrawBatch>,
}

/// Optional per-frame presentation overrides for interactive viewport controls.
#[derive(Debug, Clone, Copy, Default)]
pub struct RenderOverrides {
    /// Override post-process bloom strength (`Some(0.0)` disables bloom).
    pub bloom: Option<f32>,
    /// Override background clear/sky RGB color (linear `[0, 1]`).
    pub bg_color: Option<[f32; 3]>,
    /// Override whether HDRI environment map is drawn as skybox background.
    pub env_bg: Option<bool>,
    /// Fast interactive orbit/playback hint: skips the 5-pass half-res bloom blur
    /// while preserving full PBR/shadows/stylized shading; bloom snaps back on idle frame.
    pub interactive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ShadowCacheKey {
    ir_hash: String,
    shader_hash: String,
    cut_min_bits: [u32; 3],
    cut_max_bits: [u32; 3],
    sun_dir_bits: [u32; 3],
    time_bits: u32,
    local_lights_bits: Vec<[u32; 4]>,
}

struct PipelineSet {
    module: wgpu::ShaderModule,
    layout_finish: wgpu::PipelineLayout,
    sun_shadow: wgpu::RenderPipeline,
    local_shadow: wgpu::RenderPipeline,
    opaque: wgpu::RenderPipeline,
    skybox: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
    bloom_prefilter: wgpu::RenderPipeline,
    bloom_blur_h: wgpu::RenderPipeline,
    bloom_blur_v: wgpu::RenderPipeline,
    finish_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    bgl_shadow: wgpu::BindGroupLayout,
    bgl_scene: wgpu::BindGroupLayout,
    bgl_bloom_prefilter: wgpu::BindGroupLayout,
    bgl_bloom_blur: wgpu::BindGroupLayout,
    bgl_finish: wgpu::BindGroupLayout,
    bgl_local_shadow: wgpu::BindGroupLayout,
}

impl PipelineSet {
    fn ensure_finish_pipeline(&mut self, dev: &wgpu::Device, format: wgpu::TextureFormat) {
        self.finish_pipelines
            .entry(format)
            .or_insert_with(|| create_finish_pipeline(dev, &self.module, &self.layout_finish, format));
    }
}

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
}

impl GpuContext {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self> {
        Self::create_with_limits(None)
    }

    /// Create a GPU context restricted strictly to WebGPU default limits
    /// (`maxColorAttachmentBytesPerSample = 32`, `maxStorageBuffersPerShaderStage = 8`, etc.).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_default_limits() -> Result<Self> {
        Self::create_with_limits(Some(wgpu::Limits::default()))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn create_with_limits(explicit_limits: Option<wgpu::Limits>) -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .ok_or(RenderError::NoAdapter)?;

        let info = adapter.get_info();
        let limits = explicit_limits.unwrap_or_else(|| adapter.limits());
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("spatial-studio-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| RenderError::Device(e.to_string()))?;

        Ok(Self {
            device,
            queue,
            adapter_name: format!("{} ({:?})", info.name, info.backend),
        })
    }

    /// Async client-side browser WebGPU context + configured `<canvas>` surface.
    /// Uses `Backends::BROWSER_WEBGPU` exclusively (no WebGL fallback) and selects a non-sRGB
    /// surface format (`Bgra8Unorm` / `Rgba8Unorm`) so `fsFinish`'s sRGB output matches native
    /// rendering with zero double-gamma.
    #[cfg(target_arch = "wasm32")]
    pub async fn new_for_canvas(
        canvas: web_sys::HtmlCanvasElement,
    ) -> Result<(Self, wgpu::Surface<'static>, wgpu::SurfaceConfiguration)> {
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..Default::default()
        });
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| RenderError::Device(format!("Failed to create WebGPU canvas surface: {e}")))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or(RenderError::NoAdapter)?;

        let info = adapter.get_info();
        // Request WebGPU default limits (intersected with adapter limits for maximum compatibility).
        let default_limits = wgpu::Limits::default().using_resolution(adapter.limits());
        let (device, queue) = match adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("spatial-studio-webgpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
        {
            Ok(pair) => pair,
            Err(_) => adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("spatial-studio-webgpu"),
                        required_features: wgpu::Features::empty(),
                        required_limits: default_limits,
                        memory_hints: wgpu::MemoryHints::Performance,
                    },
                    None,
                )
                .await
                .map_err(|e| RenderError::Device(e.to_string()))?,
        };

        let caps = surface.get_capabilities(&adapter);
        // `fsFinish` already emits gamma-encoded sRGB; pick non-sRGB Bgra8Unorm/Rgba8Unorm to avoid double-gamma.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .or_else(|| caps.formats.first().copied())
            .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);
        let alpha_mode = caps
            .alpha_modes
            .iter()
            .copied()
            .find(|m| matches!(m, wgpu::CompositeAlphaMode::Opaque))
            .or_else(|| caps.alpha_modes.first().copied())
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let name = if info.name.is_empty() {
            format!("{:?}", info.backend)
        } else {
            format!("{} ({:?})", info.name, info.backend)
        };
        Ok((
            Self {
                device,
                queue,
                adapter_name: name,
            },
            surface,
            config,
        ))
    }
}

pub struct WgpuRenderer {
    pub ctx: GpuContext,
    width: u32,
    height: u32,
    frame_buf: wgpu::Buffer,
    #[allow(dead_code)]
    sun_shadow_tex: wgpu::Texture,
    #[allow(dead_code)]
    local_shadow_tex: wgpu::Texture,
    sun_shadow_view: wgpu::TextureView,
    local_shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    tex_sampler: wgpu::Sampler,
    env_sampler: wgpu::Sampler,
    bloom_sampler: wgpu::Sampler,
    depth_tex: wgpu::Texture,
    msaa_color: wgpu::Texture,
    msaa_gbuf: wgpu::Texture,
    hdr_tex: wgpu::Texture,
    gbuf_tex: wgpu::Texture,
    bloom_a: wgpu::Texture,
    bloom_b: wgpu::Texture,
    depth_view: wgpu::TextureView,
    msaa_view: wgpu::TextureView,
    msaa_gbuf_view: wgpu::TextureView,
    hdr_view: wgpu::TextureView,
    gbuf_view: wgpu::TextureView,
    bloom_a_view: wgpu::TextureView,
    bloom_b_view: wgpu::TextureView,
    #[cfg(not(target_arch = "wasm32"))]
    out_tex: wgpu::Texture,
    pipelines: HashMap<String, PipelineSet>,
    packed: Option<PackedScene>,
    shadow_cache_key: Option<ShadowCacheKey>,
    shadow_passes_rendered: u64,
}

impl WgpuRenderer {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let ctx = GpuContext::new()?;
        Self::with_context(ctx, width, height)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn pipeline_cache_len(&self) -> usize {
        self.pipelines.len()
    }

    /// Number of times shadow passes (Passes 1 & 2) have actually been recorded on this renderer.
    pub fn shadow_passes_rendered(&self) -> u64 {
        self.shadow_passes_rendered
    }

    pub fn with_context(ctx: GpuContext, width: u32, height: u32) -> Result<Self> {
        let dev = &ctx.device;
        let frame_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame-uniform"),
            size: std::mem::size_of::<GpuFrame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sun_shadow_tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("sun-shadow"),
            size: wgpu::Extent3d { width: 2048, height: 2048, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let local_shadow_tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("local-shadow-atlas"),
            size: wgpu::Extent3d { width: 1024, height: 512, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sun_shadow_view = sun_shadow_tex.create_view(&Default::default());
        let local_shadow_view = local_shadow_tex.create_view(&Default::default());
        let shadow_sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let tex_sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let env_sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bloom_sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let width = width.max(1);
        let height = height.max(1);
        #[cfg(not(target_arch = "wasm32"))]
        let (depth_tex, msaa_color, msaa_gbuf, hdr_tex, gbuf_tex, bloom_a, bloom_b, out_tex) =
            create_targets(dev, width, height);
        #[cfg(target_arch = "wasm32")]
        let (depth_tex, msaa_color, msaa_gbuf, hdr_tex, gbuf_tex, bloom_a, bloom_b, _out_tex) =
            create_targets(dev, width, height);
        let depth_view = depth_tex.create_view(&Default::default());
        let msaa_view = msaa_color.create_view(&Default::default());
        let msaa_gbuf_view = msaa_gbuf.create_view(&Default::default());
        let hdr_view = hdr_tex.create_view(&Default::default());
        let gbuf_view = gbuf_tex.create_view(&Default::default());
        let bloom_a_view = bloom_a.create_view(&Default::default());
        let bloom_b_view = bloom_b.create_view(&Default::default());
        Ok(Self {
            ctx,
            width,
            height,
            frame_buf,
            sun_shadow_tex,
            local_shadow_tex,
            sun_shadow_view,
            local_shadow_view,
            shadow_sampler,
            tex_sampler,
            env_sampler,
            bloom_sampler,
            depth_tex,
            msaa_color,
            msaa_gbuf,
            hdr_tex,
            gbuf_tex,
            bloom_a,
            bloom_b,
            depth_view,
            msaa_view,
            msaa_gbuf_view,
            hdr_view,
            gbuf_view,
            bloom_a_view,
            bloom_b_view,
            #[cfg(not(target_arch = "wasm32"))]
            out_tex,
            pipelines: HashMap::new(),
            packed: None,
            shadow_cache_key: None,
            shadow_passes_rendered: 0,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;
        let (d, m, mg, h, g, ba, bb, _o) = create_targets(&self.ctx.device, width, height);
        self.depth_view = d.create_view(&Default::default());
        self.msaa_view = m.create_view(&Default::default());
        self.msaa_gbuf_view = mg.create_view(&Default::default());
        self.hdr_view = h.create_view(&Default::default());
        self.gbuf_view = g.create_view(&Default::default());
        self.bloom_a_view = ba.create_view(&Default::default());
        self.bloom_b_view = bb.create_view(&Default::default());
        self.depth_tex = d;
        self.msaa_color = m;
        self.msaa_gbuf = mg;
        self.hdr_tex = h;
        self.gbuf_tex = g;
        self.bloom_a = ba;
        self.bloom_b = bb;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.out_tex = _o;
        }
    }

    /// Record all shadow, HDR MSAA PBR, optional bloom, and final post-process passes directly
    /// into `target_view` (`target_format`), with zero CPU readback.
    #[allow(clippy::too_many_arguments)]
    fn record_frame_to_view(
        &mut self,
        world: &CompiledWorld,
        view: View,
        cuts: (Vec3, Vec3),
        mode: RenderMode,
        overrides: RenderOverrides,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
    ) -> wgpu::CommandEncoder {
        let (cut_min, cut_max) = cuts;
        let shader_hash = world.shader_hash();
        if !self.pipelines.contains_key(&shader_hash) {
            if self.pipelines.len() >= 8 {
                self.pipelines.clear();
            }
            let pset = build_pipelines(&self.ctx.device, &world.materials);
            self.pipelines.insert(shader_hash.clone(), pset);
        }
        self.pipelines
            .get_mut(&shader_hash)
            .unwrap()
            .ensure_finish_pipeline(&self.ctx.device, target_format);

        if self.packed.as_ref().map(|p| p.ir_hash.as_str()) != Some(world.ir_hash.as_str()) {
            self.packed = Some(pack_scene(&self.ctx.device, &self.ctx.queue, world));
        }

        let sun_dir = Vec3::from(world.sky.sun_dir).normalize_or_zero();
        let sun_view = compute_sun_shadow_view(world, sun_dir);
        let sun_mat = sun_view.matrix(1.0);

        // Select up to 4 nearest/strongest shadow-casting local lights for the dual-paraboloid atlas
        let mut shadow_lights: Vec<(usize, LightIr)> = world
            .lights
            .iter()
            .enumerate()
            .filter(|(_, l)| l.cast_shadow && l.power > 0.01)
            .map(|(i, l)| (i, *l))
            .collect();
        shadow_lights.sort_by(|a, b| b.1.power.total_cmp(&a.1.power));
        shadow_lights.truncate(4);
        let mut light_slot: HashMap<usize, i32> = HashMap::new();
        for (slot, (idx, _)) in shadow_lights.iter().enumerate() {
            light_slot.insert(*idx, slot as i32);
        }

        let shadow_key = ShadowCacheKey {
            ir_hash: world.ir_hash.clone(),
            shader_hash: shader_hash.clone(),
            cut_min_bits: [cut_min.x.to_bits(), cut_min.y.to_bits(), cut_min.z.to_bits()],
            cut_max_bits: [cut_max.x.to_bits(), cut_max.y.to_bits(), cut_max.z.to_bits()],
            sun_dir_bits: [sun_dir.x.to_bits(), sun_dir.y.to_bits(), sun_dir.z.to_bits()],
            time_bits: world.time.to_bits(),
            local_lights_bits: shadow_lights
                .iter()
                .map(|(_, l)| {
                    [
                        l.position[0].to_bits(),
                        l.position[1].to_bits(),
                        l.position[2].to_bits(),
                        l.radius.to_bits(),
                    ]
                })
                .collect(),
        };
        let shadow_cached = self.shadow_cache_key.as_ref() == Some(&shadow_key);
        if !shadow_cached {
            self.shadow_cache_key = Some(shadow_key);
            self.shadow_passes_rendered += 1;
        }

        let pipes = &self.pipelines[&shader_hash];
        let finish_pipeline = &pipes.finish_pipelines[&target_format];
        let packed = self.packed.as_ref().unwrap();
        let dev = &self.ctx.device;

        let aspect = self.width as f32 / self.height as f32;

        let mut gpu_lights = [GpuLight::zeroed(); 32];
        for (i, l) in world.lights.iter().take(32).enumerate() {
            let slot = light_slot.get(&i).copied().unwrap_or(-1) as f32;
            gpu_lights[i] = GpuLight {
                position_radius: [l.position[0], l.position[1], l.position[2], l.radius],
                color_power: [l.color[0], l.color[1], l.color[2], l.power],
                shadow_meta: [slot, l.radius, 0.005, 0.0],
            };
        }

        let mut response_ir = world.response;
        if let Some(bloom_override) = overrides.bloom {
            response_ir.bloom = bloom_override.max(0.0);
        }
        if overrides.interactive {
            response_ir.bloom = 0.0;
        }
        let sky_color = overrides.bg_color.unwrap_or(world.sky.color);
        let env_bg = overrides.env_bg.unwrap_or(world.sky.env_bg);

        let tan_half_fov = if view.fov > 0.0 {
            (view.fov.to_radians() * 0.5).tan()
        } else {
            0.0
        };
        let cam_mat = view.matrix(aspect);
        let inv_cam = cam_mat.inverse();
        let (cam_right, cam_up) = camera_right_up(view.eye - view.target);
        let frame_uniform = GpuFrame {
            camera: cam_mat.to_cols_array_2d(),
            inv_camera: inv_cam.to_cols_array_2d(),
            sun_shadow: sun_mat.to_cols_array_2d(),
            eye: [view.eye.x, view.eye.y, view.eye.z, if world.sky.studio_ibl { 1.0 } else { 0.0 }],
            cam_right: [cam_right.x, cam_right.y, cam_right.z, 0.0],
            cam_up: [cam_up.x, cam_up.y, cam_up.z, 0.0],
            sun_dir_strength: [sun_dir.x, sun_dir.y, sun_dir.z, world.sky.sun_strength],
            sun_color_ambient: [
                world.sky.sun_color[0],
                world.sky.sun_color[1],
                world.sky.sun_color[2],
                world.sky.ambient,
            ],
            sky_fog: [sky_color[0], sky_color[1], sky_color[2], world.sky.fog],
            env_meta: [
                if packed.has_envmap { 1.0 } else { 0.0 },
                world.sky.env_exposure,
                world.sky.env_rot.to_radians(),
                if env_bg { 1.0 } else { 0.0 },
            ],
            tex_linear_mask: packed.tex_linear_mask,
            cut_lights: [cut_max.x, cut_max.y, cut_max.z, world.lights.len().min(32) as f32],
            cut_min: [cut_min.x, cut_min.y, cut_min.z, 0.0],
            lens: [view.near, view.far, view.span, tan_half_fov],
            time_params: [world.time, mode as u32 as f32, self.width as f32, self.height as f32],
            response: GpuResponseUniforms::from_ir(&response_ir),
            lights: gpu_lights,
        };
        self.ctx
            .queue
            .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_uniform));

        let bg_scene = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene-bg"),
            layout: &pipes.bgl_scene,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: packed.mat_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.sun_shadow_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.local_shadow_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&packed.tex_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.tex_sampler) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&packed.env_view) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
                wgpu::BindGroupEntry { binding: 11, resource: packed.mat_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: packed.mesh_stats_buf.as_entire_binding() },
            ],
        });

        let bg_finish = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("finish-bg"),
            layout: &pipes.bgl_finish,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.hdr_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.depth_view) },
                wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(&self.gbuf_view) },
                wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&self.bloom_a_view) },
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&self.bloom_sampler) },
            ],
        });

        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("studio-frame"),
        });

        if !shadow_cached {
            let bg_shadow = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow-bg"),
                layout: &pipes.bgl_shadow,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.frame_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: packed.mat_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&packed.tex_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.tex_sampler) },
                    wgpu::BindGroupEntry { binding: 11, resource: packed.mat_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: packed.mesh_stats_buf.as_entire_binding() },
                ],
            });

            // 1. Directional Sun Shadow Pass
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sun-shadow-pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.sun_shadow_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&pipes.sun_shadow);
                pass.set_bind_group(0, &bg_shadow, &[]);
                pass.set_vertex_buffer(0, packed.vbuf.slice(..));
                pass.set_vertex_buffer(1, packed.inst_buf.slice(..));
                pass.set_index_buffer(packed.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                for b in &packed.batches {
                    if !b.transparent {
                        pass.draw_indexed(
                            b.index_start..(b.index_start + b.index_count),
                            b.base_vertex,
                            b.inst_start..(b.inst_start + b.inst_count),
                        );
                    }
                }
            }

            // 2. Local Point-Light Dual-Paraboloid Shadow Atlas Pass (up to 4 lights x 2 hemispheres)
            {
                let mut local_bgs = Vec::new();
                for (slot, (_, l)) in shadow_lights.iter().enumerate() {
                    for (row, sign) in [(0u32, 1.0f32), (1u32, -1.0f32)] {
                        let u = LocalShadowUniform {
                            light_pos: [l.position[0], l.position[1], l.position[2], l.radius],
                            hemi_sign: [sign, 0.0, 0.0, 0.0],
                        };
                        let buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("local-shadow-u"),
                            contents: bytemuck::bytes_of(&u),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("local-shadow-bg"),
                            layout: &pipes.bgl_local_shadow,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: buf.as_entire_binding(),
                            }],
                        });
                        local_bgs.push((slot as u32, row, bg));
                    }
                }
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("local-shadow-pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.local_shadow_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&pipes.local_shadow);
                pass.set_bind_group(0, &bg_shadow, &[]);
                pass.set_vertex_buffer(0, packed.vbuf.slice(..));
                pass.set_vertex_buffer(1, packed.inst_buf.slice(..));
                pass.set_index_buffer(packed.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                for (slot, row, bg) in &local_bgs {
                    pass.set_viewport(*slot as f32 * 256.0, *row as f32 * 256.0, 256.0, 256.0, 0.0, 1.0);
                    pass.set_bind_group(1, bg, &[]);
                    for b in &packed.batches {
                        if !b.transparent {
                            pass.draw_indexed(
                                b.index_start..(b.index_start + b.index_count),
                                b.base_vertex,
                                b.inst_start..(b.inst_start + b.inst_count),
                            );
                        }
                    }
                }
            }
        }

        // 3. Main HDR MSAA PBR/Stylized Pass (12 B/sample = Rgba16Float 8B + Rgba8Unorm 4B <= 32 B/sample)
        {
            let clear = match mode {
                RenderMode::Clay | RenderMode::Wire => {
                    wgpu::Color { r: 0.14, g: 0.15, b: 0.17, a: 1.0 }
                }
                RenderMode::GbufNormal => wgpu::Color { r: 0.5, g: 0.5, b: 1.0, a: 1.0 },
                RenderMode::GbufAlbedo | RenderMode::AovDirect | RenderMode::AovIndirect => wgpu::Color::BLACK,
                RenderMode::AovShadow => wgpu::Color::WHITE,
                _ => wgpu::Color {
                    r: sky_color[0] as f64,
                    g: sky_color[1] as f64,
                    b: sky_color[2] as f64,
                    a: 1.0,
                },
            };
            let gbuf_clear = wgpu::Color { r: 0.5, g: 0.5, b: 0.0, a: 0.0 };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pbr-pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.msaa_view,
                        resolve_target: Some(&self.hdr_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear),
                            store: wgpu::StoreOp::Discard,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.msaa_gbuf_view,
                        resolve_target: Some(&self.gbuf_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(gbuf_clear),
                            store: wgpu::StoreOp::Discard,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_vertex_buffer(0, packed.vbuf.slice(..));
            pass.set_vertex_buffer(1, packed.inst_buf.slice(..));
            pass.set_index_buffer(packed.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.set_bind_group(0, &bg_scene, &[]);

            pass.set_pipeline(&pipes.opaque);
            for b in &packed.batches {
                if !b.transparent {
                    pass.draw_indexed(
                        b.index_start..(b.index_start + b.index_count),
                        b.base_vertex,
                        b.inst_start..(b.inst_start + b.inst_count),
                    );
                }
            }

            if packed.has_envmap && env_bg && mode == RenderMode::Lit {
                pass.set_pipeline(&pipes.skybox);
                pass.draw(0..3, 0..1);
            }

            let mut glass_batches: Vec<&DrawBatch> = packed.batches.iter().filter(|b| b.transparent).collect();
            glass_batches.sort_by(|a, b| {
                let da = (a.center - view.eye).length_squared();
                let db = (b.center - view.eye).length_squared();
                db.total_cmp(&da)
            });
            pass.set_pipeline(&pipes.glass);
            for b in glass_batches {
                pass.draw_indexed(
                    b.index_start..(b.index_start + b.index_count),
                    b.base_vertex,
                    b.inst_start..(b.inst_start + b.inst_count),
                );
            }
        }

        // 3.5. Separable Half-Res Gaussian Bloom (skipped cleanly when bloom == 0, interactive, or non-PBR/AOV)
        if mode == RenderMode::Lit
            && response_ir.mode == ResponseMode::Pbr
            && response_ir.bloom > 0.001
        {
            let bg_bloom_prefilter = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom-prefilter-bg"),
                layout: &pipes.bgl_bloom_prefilter,
                entries: &[wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.hdr_view),
                }],
            });
            let bg_bloom_a = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom-a-bg"),
                layout: &pipes.bgl_bloom_blur,
                entries: &[wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&self.bloom_a_view),
                }],
            });
            let bg_bloom_b = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom-b-bg"),
                layout: &pipes.bgl_bloom_blur,
                entries: &[wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&self.bloom_b_view),
                }],
            });

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom-prefilter-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.bloom_a_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                pass.set_pipeline(&pipes.bloom_prefilter);
                pass.set_bind_group(0, &bg_bloom_prefilter, &[]);
                pass.draw(0..3, 0..1);
            }
            for _ in 0..2 {
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("bloom-blur-h"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.bloom_b_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(&pipes.bloom_blur_h);
                    pass.set_bind_group(0, &bg_bloom_a, &[]);
                    pass.draw(0..3, 0..1);
                }
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("bloom-blur-v"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.bloom_a_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(&pipes.bloom_blur_v);
                    pass.set_bind_group(0, &bg_bloom_b, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
        }

        // 4. Fullscreen Post-Process (GTAO + Bloom + AgX Tone Mapping -> target_view)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("finish-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(finish_pipeline);
            pass.set_bind_group(0, &bg_finish, &[]);
            pass.draw(0..3, 0..1);
        }

        encoder
    }

    /// Pre-upload GPU scene buffers and compile shaders for `world` without presenting a frame.
    /// Returns elapsed CPU+upload setup time in milliseconds.
    pub fn prepare_scene(&mut self, world: &CompiledWorld) -> f64 {
        let t0 = Instant::now();
        let shader_hash = world.shader_hash();
        if !self.pipelines.contains_key(&shader_hash) {
            if self.pipelines.len() >= 8 {
                self.pipelines.clear();
            }
            let pset = build_pipelines(&self.ctx.device, &world.materials);
            self.pipelines.insert(shader_hash, pset);
        }
        if self.packed.as_ref().map(|p| p.ir_hash.as_str()) != Some(world.ir_hash.as_str()) {
            self.packed = Some(pack_scene(&self.ctx.device, &self.ctx.queue, world));
            self.shadow_cache_key = None;
        }
        t0.elapsed().as_secs_f64() * 1000.0
    }

    /// Render a single frame directly into `target_view` (`target_format`) with ZERO CPU readback.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_texture_view(
        &mut self,
        world: &CompiledWorld,
        view: View,
        cuts: (Vec3, Vec3),
        mode: RenderMode,
        overrides: RenderOverrides,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
    ) -> Result<f64> {
        let t0 = Instant::now();
        let encoder = self.record_frame_to_view(
            world,
            view,
            cuts,
            mode,
            overrides,
            target_view,
            target_format,
        );
        self.ctx.queue.submit(Some(encoder.finish()));
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Render and present a single frame directly onto a `wgpu::Surface` with ZERO CPU readback.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_surface(
        &mut self,
        world: &CompiledWorld,
        view: View,
        cuts: (Vec3, Vec3),
        mode: RenderMode,
        overrides: RenderOverrides,
        surface: &wgpu::Surface<'_>,
        surface_format: wgpu::TextureFormat,
    ) -> Result<f64> {
        let frame = surface
            .get_current_texture()
            .map_err(|e| RenderError::Other(format!("surface acquire failed: {e}")))?;
        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let ms = self.render_to_texture_view(
            world,
            view,
            cuts,
            mode,
            overrides,
            &surface_view,
            surface_format,
        )?;
        frame.present();
        Ok(ms)
    }

    /// Render a single frame from `world` + `view` + `mode`, returning `(RgbImage, elapsed_ms)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render(
        &mut self,
        world: &CompiledWorld,
        view: View,
        cuts: (Vec3, Vec3),
        mode: RenderMode,
    ) -> Result<(RgbImage, f64)> {
        let t0 = Instant::now();
        let out_view = self.out_tex.create_view(&Default::default());
        let mut encoder = self.record_frame_to_view(
            world,
            view,
            cuts,
            mode,
            RenderOverrides::default(),
            &out_view,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let dev = &self.ctx.device;
        // 5. Copy Output Texture -> Readback Buffer
        let bytes_per_row = align_256(self.width * 4);
        let readback = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (bytes_per_row * self.height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.ctx.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        dev.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| RenderError::Other(e.to_string()))?
            .map_err(|e| RenderError::Other(format!("{e:?}")))?;

        let raw = slice.get_mapped_range();
        let mut rgb = Vec::with_capacity((self.width * self.height * 3) as usize);
        for y in 0..self.height as usize {
            let row = &raw[y * bytes_per_row as usize..y * bytes_per_row as usize + (self.width * 4) as usize];
            for px in row.chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
        }
        drop(raw);
        readback.unmap();

        let img = ImageBuffer::<Rgb<u8>, _>::from_raw(self.width, self.height, rgb)
            .ok_or_else(|| RenderError::Other("failed to construct RgbImage".into()))?;
        Ok((img, t0.elapsed().as_secs_f64() * 1000.0))
    }

    /// Render a 2x2 turnaround sheet (Front, Right, Top, 3/4 Hero) in one diagnostic image.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_sheet(
        &mut self,
        world: &CompiledWorld,
        cuts: (Vec3, Vec3),
        mode: RenderMode,
    ) -> Result<(RgbImage, f64)> {
        self.render_sheet_bounds(world, world.bounds, cuts, mode)
    }

    /// Render a 2x2 turnaround sheet tightly framed on `focus_bounds` while preserving
    /// full-scene depth (`world.all_bounds`) so surrounding backdrops are not clipped.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_sheet_bounds(
        &mut self,
        world: &CompiledWorld,
        focus_bounds: Aabb,
        cuts: (Vec3, Vec3),
        mode: RenderMode,
    ) -> Result<(RgbImage, f64)> {
        let t0 = Instant::now();
        let full_w = self.width;
        let full_h = self.height;
        let qw = (full_w / 2).max(64);
        let qh = (full_h / 2).max(64);
        self.resize(qw, qh);

        let views = [
            View::ortho_with_all(focus_bounds, world.all_bounds, View::direction(0.0, 0.0), 1.15),    // Front (+Z)
            View::ortho_with_all(focus_bounds, world.all_bounds, View::direction(90.0, 0.0), 1.15),   // Right (+X)
            View::ortho_with_all(focus_bounds, world.all_bounds, View::direction(0.0, 89.5), 1.15),   // Top (+Y)
            View::ortho_with_all(focus_bounds, world.all_bounds, View::direction(35.0, 22.0), 1.15),  // 3/4 Hero
        ];
        let mut sheet = RgbImage::new(qw * 2, qh * 2);
        let offsets = [(0, 0), (qw, 0), (0, qh), (qw, qh)];
        for (v, (ox, oy)) in views.into_iter().zip(offsets) {
            let (tile, _) = self.render(world, v, cuts, mode)?;
            for y in 0..qh {
                for x in 0..qw {
                    sheet.put_pixel(ox + x, oy + y, *tile.get_pixel(x, y));
                }
            }
        }
        // Thin 1px divider crosshair
        let div = Rgb([80, 90, 110]);
        for x in 0..(qw * 2) {
            sheet.put_pixel(x, qh, div);
        }
        for y in 0..(qh * 2) {
            sheet.put_pixel(qw, y, div);
        }
        self.resize(full_w, full_h);
        Ok((sheet, t0.elapsed().as_secs_f64() * 1000.0))
    }

    /// Render a smooth 360-degree parallax turntable burst (exploiting Skydive's native motion perception).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_turntable(
        &mut self,
        world: &CompiledWorld,
        frames: usize,
        elevation_deg: f32,
        cuts: (Vec3, Vec3),
        mode: RenderMode,
    ) -> Result<(Vec<RgbImage>, f64)> {
        let t0 = Instant::now();
        let n = frames.clamp(4, 36);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let az = (i as f32 / n as f32) * 360.0 + 25.0;
            let v = View::ortho_with_all(
                world.bounds,
                world.all_bounds,
                View::direction(az, elevation_deg),
                1.15,
            );
            let (img, _) = self.render(world, v, cuts, mode)?;
            out.push(img);
        }
        Ok((out, t0.elapsed().as_secs_f64() * 1000.0))
    }
}

/// Fit directional sun shadow ortho XY coverage tightly to `world.bounds` (or optional
/// `sun ... shadow_focus=<group>` / `shadow_extent=<m>`) while extending the shadow frustum
/// depth range toward the sun to enclose `world.all_bounds` so `bounds=0` roofs/walls cast shadows.
pub fn compute_sun_shadow_view(world: &CompiledWorld, sun_dir: Vec3) -> View {
    let focus_bounds = world
        .sky
        .shadow_focus
        .as_deref()
        .and_then(|prefix| world.bounds_for_prefix(prefix))
        .unwrap_or(world.bounds);
    let mut sun_view = View::ortho_with_all(focus_bounds, world.all_bounds, sun_dir, 1.08);
    if let Some(ext) = world.sky.shadow_extent {
        if ext.is_finite() && ext > 0.05 {
            sun_view.span = ext * 0.5;
        }
    }
    sun_view
}

#[cfg(not(target_arch = "wasm32"))]
fn align_256(n: u32) -> u32 {
    (n + 255) & !255
}

fn create_targets(
    dev: &wgpu::Device,
    width: u32,
    height: u32,
) -> (
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
    wgpu::Texture,
) {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let bloom_size = wgpu::Extent3d {
        width: (width / 2).max(1),
        height: (height / 2).max(1),
        depth_or_array_layers: 1,
    };
    let depth = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth-msaa"),
        size,
        mip_level_count: 1,
        sample_count: 4,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let msaa = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("hdr-msaa"),
        size,
        mip_level_count: 1,
        sample_count: 4,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let msaa_gbuf = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("gbuf-msaa"),
        size,
        mip_level_count: 1,
        sample_count: 4,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let hdr = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("hdr-resolve"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let gbuf = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("gbuf-resolve"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let bloom_a = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("bloom-a"),
        size: bloom_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let bloom_b = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("bloom-b"),
        size: bloom_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let out = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("out-rgba8"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    (depth, msaa, msaa_gbuf, hdr, gbuf, bloom_a, bloom_b, out)
}

fn pack_scene(dev: &wgpu::Device, queue: &wgpu::Queue, world: &CompiledWorld) -> PackedScene {
    let mut all_verts: Vec<Vertex> = Vec::new();
    let mut all_indices: Vec<u32> = Vec::new();
    let mut mesh_ranges: Vec<(i32, u32, u32)> = Vec::with_capacity(world.meshes.len());
    for m in &world.meshes {
        let base_v = all_verts.len() as i32;
        let idx_start = all_indices.len() as u32;
        all_verts.extend_from_slice(&m.vertices);
        all_indices.extend_from_slice(&m.indices);
        mesh_ranges.push((base_v, idx_start, m.indices.len() as u32));
    }

    // Group opaque instances by mesh_id for instanced draw calls; keep transparent instances separate for sorting
    let mut opaque_groups: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut trans_items: Vec<usize> = Vec::new();
    for (idx, inst) in world.instances.iter().enumerate() {
        let mat = &world.materials[inst.material_id as usize];
        if mat.is_transparent() {
            trans_items.push(idx);
        } else {
            opaque_groups.entry(inst.mesh_id).or_default().push(idx);
        }
    }

    let mut gpu_instances: Vec<GpuInstance> = Vec::with_capacity(world.instances.len());
    let mut batches: Vec<DrawBatch> = Vec::new();

    let mut mesh_ids: Vec<u32> = opaque_groups.keys().copied().collect();
    mesh_ids.sort_unstable();
    for mid in mesh_ids {
        let list = &opaque_groups[&mid];
        let inst_start = gpu_instances.len() as u32;
        for &ii in list {
            let inst = &world.instances[ii];
            let mat = &world.materials[inst.material_id as usize];
            gpu_instances.push(encode_instance(
                inst.matrix,
                inst.material_id,
                ii as u32,
                inst.mesh_id,
                inst.ink_enabled && mat.ink_enabled,
            ));
        }
        let (base_v, idx_start, idx_count) = mesh_ranges[mid as usize];
        batches.push(DrawBatch {
            index_start: idx_start,
            index_count: idx_count,
            base_vertex: base_v,
            inst_start,
            inst_count: list.len() as u32,
            center: Vec3::ZERO,
            transparent: false,
        });
    }
    for ii in trans_items {
        let inst = &world.instances[ii];
        let mat = &world.materials[inst.material_id as usize];
        let inst_start = gpu_instances.len() as u32;
        gpu_instances.push(encode_instance(
            inst.matrix,
            inst.material_id,
            ii as u32,
            inst.mesh_id,
            inst.ink_enabled && mat.ink_enabled,
        ));
        let (base_v, idx_start, idx_count) = mesh_ranges[inst.mesh_id as usize];
        batches.push(DrawBatch {
            index_start: idx_start,
            index_count: idx_count,
            base_vertex: base_v,
            inst_start,
            inst_count: 1,
            center: inst.world_bounds.center(),
            transparent: true,
        });
    }

    let gpu_mats = build_gpu_materials(&world.materials);
    let gpu_mat_params = pack_mat_params(world);
    let gpu_mesh_stats = pack_mesh_stats(world);

    // Pack 2D textures into a uniform 2D Rgba8Unorm array (linear/sRGB decoded per-layer via tex_linear_mask)
    let tex_w = world
        .textures
        .iter()
        .map(|t| t.width)
        .max()
        .unwrap_or(16)
        .clamp(16, 1024);
    let tex_h = world
        .textures
        .iter()
        .map(|t| t.height)
        .max()
        .unwrap_or(16)
        .clamp(16, 1024);
    let layers = world.textures.len().max(1) as u32;
    let tex_array = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("canvas2d-array"),
        size: wgpu::Extent3d {
            width: tex_w,
            height: tex_h,
            depth_or_array_layers: layers.max(2), // Always >=2 so D2Array view is universally valid
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut tex_linear_mask = [0u32; 4];
    for (layer, tex) in world.textures.iter().enumerate() {
        if tex.is_linear && layer < 128 {
            tex_linear_mask[layer >> 5] |= 1u32 << (layer & 31);
        }
        let data = if tex.width == tex_w && tex.height == tex_h {
            tex.rgba.clone()
        } else {
            let src = image::RgbaImage::from_raw(tex.width, tex.height, tex.rgba.clone()).unwrap();
            image::imageops::resize(&src, tex_w, tex_h, image::imageops::FilterType::Triangle)
                .into_raw()
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex_array,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 },
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tex_w * 4),
                rows_per_image: Some(tex_h),
            },
            wgpu::Extent3d { width: tex_w, height: tex_h, depth_or_array_layers: 1 },
        );
    }
    let tex_view = tex_array.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });

    let (env_view, has_envmap) = upload_envmap_texture(dev, queue, world.envmap.as_deref());

    if all_verts.is_empty() {
        all_verts.push(Vertex::zeroed());
    }
    if all_indices.is_empty() {
        all_indices.push(0);
    }
    if gpu_instances.is_empty() {
        gpu_instances.push(GpuInstance::zeroed());
    }

    let vbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vbuf"),
        contents: bytemuck::cast_slice(&all_verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ibuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ibuf"),
        contents: bytemuck::cast_slice(&all_indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    let inst_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("inst-buf"),
        contents: bytemuck::cast_slice(&gpu_instances),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let mat_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mat-buf"),
        contents: bytemuck::cast_slice(&gpu_mats),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mat_params_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mat-params-buf"),
        contents: bytemuck::cast_slice(&gpu_mat_params),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mesh_stats_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh-stats-buf"),
        contents: bytemuck::cast_slice(&gpu_mesh_stats),
        usage: wgpu::BufferUsages::STORAGE,
    });

    PackedScene {
        ir_hash: world.ir_hash.clone(),
        vbuf,
        ibuf,
        inst_buf,
        mat_buf,
        mat_params_buf,
        mesh_stats_buf,
        tex_view,
        env_view,
        tex_linear_mask,
        has_envmap,
        batches,
    }
}

fn camera_right_up(back_dir: Vec3) -> (Vec3, Vec3) {
    let back = back_dir.normalize_or_zero();
    let up_ref = if back.y.abs() < 0.999 {
        Vec3::Y
    } else {
        Vec3::new(0.0, 0.0, -back.y.signum())
    };
    let right = up_ref.cross(back).normalize_or_zero();
    let up = back.cross(right).normalize_or_zero();
    (right, up)
}

fn f32_to_f16(val: f32) -> u16 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let clamped = val.min(65000.0);
    let bits = clamped.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp < -14 {
        return 0;
    }
    let h_exp = ((exp + 15) as u32) << 10;
    let h_mant = mant >> 13;
    (h_exp | h_mant) as u16
}

pub fn upload_envmap_texture(
    dev: &wgpu::Device,
    queue: &wgpu::Queue,
    env: Option<&studio_ir::EnvMapHdr>,
) -> (wgpu::TextureView, bool) {
    const MIP_COUNT: u32 = 7;
    if let Some(em) = env {
        let base_w: usize = 512;
        let base_h: usize = 256;
        // Resample source HDR equirectangular map to 512x256 linear RGB
        let mut cur = vec![0.0f32; base_w * base_h * 3];
        let sw = em.width.max(1) as usize;
        let sh = em.height.max(1) as usize;
        for y in 0..base_h {
            let fy = (y as f32 + 0.5) * (sh as f32 / base_h as f32) - 0.5;
            let y0 = (fy.floor() as isize).clamp(0, sh as isize - 1) as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let ty = (fy - y0 as f32).clamp(0.0, 1.0);
            for x in 0..base_w {
                let fx = (x as f32 + 0.5) * (sw as f32 / base_w as f32) - 0.5;
                let x0 = (fx.floor() as isize).rem_euclid(sw as isize) as usize;
                let x1 = (x0 + 1) % sw;
                let tx = (fx - fx.floor()).clamp(0.0, 1.0);
                let dst = (y * base_w + x) * 3;
                for c in 0..3 {
                    let c00 = em.rgb[(y0 * sw + x0) * 3 + c];
                    let c10 = em.rgb[(y0 * sw + x1) * 3 + c];
                    let c01 = em.rgb[(y1 * sw + x0) * 3 + c];
                    let c11 = em.rgb[(y1 * sw + x1) * 3 + c];
                    let top = c00 + (c10 - c00) * tx;
                    let bot = c01 + (c11 - c01) * tx;
                    cur[dst + c] = (top + (bot - top) * ty).clamp(0.0, 65000.0);
                }
            }
        }

        let tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("envmap-hdri"),
            size: wgpu::Extent3d {
                width: base_w as u32,
                height: base_h as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: MIP_COUNT,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let mut mw = base_w;
        let mut mh = base_h;
        for mip in 0..MIP_COUNT {
            // Convert current mip RGB float32 -> RGBA16F
            let mut f16_buf: Vec<u16> = Vec::with_capacity(mw * mh * 4);
            let one_h = f32_to_f16(1.0);
            for px in cur.chunks_exact(3) {
                f16_buf.push(f32_to_f16(px[0]));
                f16_buf.push(f32_to_f16(px[1]));
                f16_buf.push(f32_to_f16(px[2]));
                f16_buf.push(one_h);
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: mip,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&f16_buf),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((mw * 8) as u32),
                    rows_per_image: Some(mh as u32),
                },
                wgpu::Extent3d {
                    width: mw as u32,
                    height: mh as u32,
                    depth_or_array_layers: 1,
                },
            );

            if mip + 1 < MIP_COUNT {
                // Downsample 2x2 with spherical wrap + extra separable blur for smooth prefiltered IBL lobes
                let nw = (mw / 2).max(1);
                let nh = (mh / 2).max(1);
                let mut next = vec![0.0f32; nw * nh * 3];
                for y in 0..nh {
                    let sy0 = (y * 2).min(mh - 1);
                    let sy1 = (y * 2 + 1).min(mh - 1);
                    for x in 0..nw {
                        let sx0 = (x * 2) % mw;
                        let sx1 = (x * 2 + 1) % mw;
                        let dst = (y * nw + x) * 3;
                        for c in 0..3 {
                            next[dst + c] = 0.25
                                * (cur[(sy0 * mw + sx0) * 3 + c]
                                    + cur[(sy0 * mw + sx1) * 3 + c]
                                    + cur[(sy1 * mw + sx0) * 3 + c]
                                    + cur[(sy1 * mw + sx1) * 3 + c]);
                        }
                    }
                }
                // Separable [1,2,1]/4 spherical blur pass (2 iterations for higher roughness mips)
                let blur_iters = if mip >= 2 { 2 } else { 1 };
                for _ in 0..blur_iters {
                    let mut tmp = vec![0.0f32; nw * nh * 3];
                    for y in 0..nh {
                        for x in 0..nw {
                            let xl = (x + nw - 1) % nw;
                            let xr = (x + 1) % nw;
                            let dst = (y * nw + x) * 3;
                            for c in 0..3 {
                                tmp[dst + c] = 0.25 * next[(y * nw + xl) * 3 + c]
                                    + 0.5 * next[(y * nw + x) * 3 + c]
                                    + 0.25 * next[(y * nw + xr) * 3 + c];
                            }
                        }
                    }
                    for y in 0..nh {
                        let yu = y.saturating_sub(1);
                        let yd = (y + 1).min(nh - 1);
                        for x in 0..nw {
                            let dst = (y * nw + x) * 3;
                            for c in 0..3 {
                                next[dst + c] = 0.25 * tmp[(yu * nw + x) * 3 + c]
                                    + 0.5 * tmp[(y * nw + x) * 3 + c]
                                    + 0.25 * tmp[(yd * nw + x) * 3 + c];
                            }
                        }
                    }
                }
                cur = next;
                mw = nw;
                mh = nh;
            }
        }
        return (tex.create_view(&Default::default()), true);
    }

    // Fallback dummy 1-mip black envmap when no HDRI is bound
    let tex = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("envmap-dummy"),
        size: wgpu::Extent3d {
            width: 8,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let zeros = vec![0u16; 8 * 4 * 4];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&zeros),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8 * 8),
            rows_per_image: Some(4),
        },
        wgpu::Extent3d { width: 8, height: 4, depth_or_array_layers: 1 },
    );
    (tex.create_view(&Default::default()), false)
}

fn encode_instance(mat: Mat4, mat_id: u32, inst_id: u32, mesh_id: u32, ink_enabled: bool) -> GpuInstance {
    // Store columns of 3x3 + translation in w of m0/m1/m2 (matching `instWorld` in WGSL)
    let c0 = mat.x_axis;
    let c1 = mat.y_axis;
    let c2 = mat.z_axis;
    let t = mat.w_axis;
    GpuInstance {
        m0: [c0.x, c0.y, c0.z, t.x],
        m1: [c1.x, c1.y, c1.z, t.y],
        m2: [c2.x, c2.y, c2.z, t.z],
        mat_meta: [mat_id, inst_id, mesh_id, u32::from(ink_enabled)],
    }
}

fn build_pipelines(dev: &wgpu::Device, materials: &[MaterialIr]) -> PipelineSet {
    let mut cases = String::new();
    let mut deform_cases = String::new();
    for m in materials {
        if !m.wgsl_body.is_empty() {
            cases.push_str(&format!("        case {}u: {{\n{}\n        }}\n", m.id, m.wgsl_body));
        }
        if !m.deform_wgsl_body.is_empty() {
            deform_cases.push_str(&format!(
                "        case {}u: {{\n{}\n        }}\n",
                m.id, m.deform_wgsl_body
            ));
        }
    }
    let wgsl_src = format!("{COMMON_WGSL}\n{SHADER_TEMPLATE}")
        .replace("// MATERIAL_CASES", &cases)
        .replace("// DEFORM_CASES", &deform_cases);
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("studio-pbr-wgsl"),
        source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
    });

    let bgl_shadow = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("shadow-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 12,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let bgl_scene = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("scene-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 12,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let bgl_bloom_prefilter = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bloom-prefilter-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });

    let bgl_bloom_blur = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bloom-blur-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 14,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });

    let bgl_finish = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("finish-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: true,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 13,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 14,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 15,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let bgl_local_shadow = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("local-shadow-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });

    let layout_shadow = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("shadow-pl"),
        bind_group_layouts: &[&bgl_shadow],
        push_constant_ranges: &[],
    });
    let layout_local = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("local-pl"),
        bind_group_layouts: &[&bgl_shadow, &bgl_local_shadow],
        push_constant_ranges: &[],
    });
    let layout_scene = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("scene-pl"),
        bind_group_layouts: &[&bgl_scene],
        push_constant_ranges: &[],
    });
    let layout_bloom_prefilter = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bloom-prefilter-pl"),
        bind_group_layouts: &[&bgl_bloom_prefilter],
        push_constant_ranges: &[],
    });
    let layout_bloom_blur = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bloom-blur-pl"),
        bind_group_layouts: &[&bgl_bloom_blur],
        push_constant_ranges: &[],
    });
    let layout_finish = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("finish-pl"),
        bind_group_layouts: &[&bgl_finish],
        push_constant_ranges: &[],
    });

    let vertex_layouts = [
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 32, shader_location: 3 },
            ],
        },
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 4 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 5 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 6 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32x4, offset: 48, shader_location: 7 },
            ],
        },
    ];

    let sun_shadow = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sun-shadow"),
        layout: Some(&layout_shadow),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("castSunShadow"),
            buffers: &vertex_layouts,
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("clipShadow"),
            targets: &[],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    let local_shadow = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("local-shadow"),
        layout: Some(&layout_local),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("castLocalShadow"),
            buffers: &vertex_layouts,
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("clipLocalShadow"),
            targets: &[],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 },
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    let opaque = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("opaque"),
        layout: Some(&layout_scene),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vsMain"),
            buffers: &vertex_layouts,
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fsMain"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: 4, ..Default::default() },
        multiview: None,
        cache: None,
    });

    let skybox = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("skybox"),
        layout: Some(&layout_scene),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vsSky"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fsSky"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: 4, ..Default::default() },
        multiview: None,
        cache: None,
    });

    let glass = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("glass"),
        layout: Some(&layout_scene),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vsMain"),
            buffers: &vertex_layouts,
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fsMain"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: 4, ..Default::default() },
        multiview: None,
        cache: None,
    });

    let make_bloom_pipe = |label: &str, layout: &wgpu::PipelineLayout, entry: &str| {
        dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vsFullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    };
    let bloom_prefilter = make_bloom_pipe("bloom-prefilter", &layout_bloom_prefilter, "fsBloomPrefilter");
    let bloom_blur_h = make_bloom_pipe("bloom-blur-h", &layout_bloom_blur, "fsBloomBlurH");
    let bloom_blur_v = make_bloom_pipe("bloom-blur-v", &layout_bloom_blur, "fsBloomBlurV");

    let mut finish_pipelines = HashMap::new();
    finish_pipelines.insert(
        wgpu::TextureFormat::Rgba8Unorm,
        create_finish_pipeline(dev, &module, &layout_finish, wgpu::TextureFormat::Rgba8Unorm),
    );

    PipelineSet {
        module,
        layout_finish,
        sun_shadow,
        local_shadow,
        opaque,
        skybox,
        glass,
        bloom_prefilter,
        bloom_blur_h,
        bloom_blur_v,
        finish_pipelines,
        bgl_shadow,
        bgl_scene,
        bgl_bloom_prefilter,
        bgl_bloom_blur,
        bgl_finish,
        bgl_local_shadow,
    }
}

fn create_finish_pipeline(
    dev: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout_finish: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("finish"),
        layout: Some(layout_finish),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vsFullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fsFinish"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use studio_ir::SceneCompiler;
    use studio_lang::Project;

    #[test]
    fn shadow_map_cache_preserves_identical_pixels_and_invalidates_on_cut() {
        let src = r#"
mat stone { color #b8b0a4; rough 0.72 }
mat brass { color #c99d44; metal 0.85; rough 0.28 }
scene shadow_test {
  sun #fff2dc 2.6 0.6 0.8 0.4
  light #ffd8a0 0.8 1.3 0.7 4.0 3.2 shadow=1
  box stone 0 0 0 3.0 0.1 3.0
  box brass -0.25 0.45 0 0.45 0.8 0.45
  ball brass 0.4 0.35 0.25 0.3
}
"#;
        let project = Project::from_source(src).expect("parse");
        let mut compiler = SceneCompiler::new();
        let world = compiler.compile(&project, "shadow_test", 0.0).expect("compile");

        let mut cached_renderer = WgpuRenderer::new(160, 120).expect("renderer 1");
        let mut cold_renderer = WgpuRenderer::new(160, 120).expect("renderer 2");

        let no_cut = (Vec3::splat(-1e6), Vec3::splat(1e6));
        let v1 = View::ortho_with_all(world.bounds, world.all_bounds, View::direction(30.0, 22.0), 1.15);
        let v2 = View::ortho_with_all(world.bounds, world.all_bounds, View::direction(115.0, 28.0), 1.15);

        // First view builds shadow maps once
        let (_img1, _) = cached_renderer.render(&world, v1, no_cut, RenderMode::Lit).expect("r1");
        assert_eq!(cached_renderer.shadow_passes_rendered(), 1);

        // Second orbit view reuses cached shadow maps (shadow_passes_rendered stays 1)
        let (img2_cached, _) = cached_renderer.render(&world, v2, no_cut, RenderMode::Lit).expect("r2");
        assert_eq!(cached_renderer.shadow_passes_rendered(), 1);

        // Cold renderer renders v2 from scratch -> must match pixel-for-pixel!
        let (img2_cold, _) = cold_renderer.render(&world, v2, no_cut, RenderMode::Lit).expect("cold r2");
        assert_eq!(cold_renderer.shadow_passes_rendered(), 1);
        assert_eq!(
            img2_cached.as_raw(),
            img2_cold.as_raw(),
            "cached shadow orbit frame must be pixel-identical to cold render"
        );

        // Changing section cut invalidates the shadow cache and re-renders shadows
        let cut = (Vec3::splat(-1e6), Vec3::new(0.0, 1e6, 1e6));
        let (img_cut_cached, _) = cached_renderer.render(&world, v2, cut, RenderMode::Lit).expect("cut cached");
        assert_eq!(cached_renderer.shadow_passes_rendered(), 2);

        let mut cold_cut = WgpuRenderer::new(160, 120).expect("renderer 3");
        let (img_cut_cold, _) = cold_cut.render(&world, v2, cut, RenderMode::Lit).expect("cut cold");
        assert_eq!(
            img_cut_cached.as_raw(),
            img_cut_cold.as_raw(),
            "post-cut shadow re-render must be pixel-identical to cold render"
        );
    }
}
