//! Native WGSL Compute BVH Path Tracer + edge-stopping bilateral denoiser + AgX tone mapping.
//! Supports full MaterialIr WGSL parity, hoisted mat_params, MeshSurfaceStats edge/cavity,
//! HDRI envmap, section cuts, 32 lights with unified 0.15 attenuation, 6 intrinsic AOVs,
//! and 2x2 locked-primary demodulated stylized rendering with Sobel ink outlines.

use bytemuck::{Pod, Zeroable};
#[cfg(not(target_arch = "wasm32"))]
use glam::{Vec2, Vec4};
use glam::Vec3;
#[cfg(not(target_arch = "wasm32"))]
use image::{ImageBuffer, Rgb, RgbImage};
use std::collections::HashMap;
use std::sync::Mutex;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(not(target_arch = "wasm32"))]
use studio_ir::{ResponseIr, ResponseMode};
use studio_ir::{query::camera_axes, CompiledWorld, MaterialIr, SpaceIndex, View};
use studio_render::{
    build_gpu_materials, pack_mat_params, pack_mesh_stats, upload_envmap_texture, GpuContext,
    GpuResponseUniforms, PassMode, COMMON_WGSL,
};
#[cfg(target_arch = "wasm32")]
use web_time::Instant;
use wgpu::util::DeviceExt;

const PT_WGSL_TEMPLATE: &str = include_str!("pathtrace.wgsl");
#[cfg(not(target_arch = "wasm32"))]
const DEFORM_WGSL_TEMPLATE: &str = include_str!("deform.wgsl");
const MAX_PT_LIGHTS: usize = 32;
#[cfg(not(target_arch = "wasm32"))]
const MAX_STRIP_BYTES: usize = 32 * 1024 * 1024; // Well below WebGPU 128 MiB storage binding limit

/// Fullscreen zero-readback tonemap + bilateral denoise + sRGB present shader for progressive PT.
const PT_PRESENT_WGSL: &str = r#"
struct PresentParams {
    dims_pass_denoise: vec4u, // x = width, y = height, z = pass_mode, w = denoise (0|1)
}

@group(0) @binding(0) var<uniform> params: PresentParams;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;

@vertex fn vsPresent(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    let xy = vec2f(f32((id << 1u) & 2u), f32(id & 2u));
    return vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
}

fn sanitize3(v: vec3f) -> vec3f {
    let x = select(0.0, v.x, v.x == v.x && abs(v.x) < 1e20);
    let y = select(0.0, v.y, v.y == v.y && abs(v.y) < 1e20);
    let z = select(0.0, v.z, v.z == v.z && abs(v.z) < 1e20);
    return vec3f(x, y, z);
}

fn luma3(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn loadPixel(x: i32, y: i32, w: i32, h: i32) -> vec3f {
    let cx = clamp(x, 0, w - 1);
    let cy = clamp(y, 0, h - 1);
    let v = accum[u32(cy) * u32(w) + u32(cx)];
    let denom = max(v.w, 1.0);
    return sanitize3(v.rgb / denom);
}

fn agxTonemap(x: vec3f) -> vec3f {
    let c = max(sanitize3(x), vec3f(0.0));
    let m0 = vec3f(0.84247906, 0.07843360, 0.07922375);
    let m1 = vec3f(0.04232824, 0.87846864, 0.07916613);
    let m2 = vec3f(0.04237565, 0.07843360, 0.87914297);
    let v = vec3f(dot(m0, c), dot(m1, c), dot(m2, c));
    let vc = max(v, vec3f(1e-5));
    let lv = clamp((log2(vc) + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0));
    let v2 = lv * lv;
    let v4 = v2 * v2;
    let sig = 15.5 * v4 * v2 - 40.14 * v4 * lv + 31.96 * v4 - 6.868 * v2 * lv
            + 0.4298 * v2 + 0.1191 * lv - vec3f(0.00232);
    let i0 = vec3f(1.19687900, -0.09802088, -0.09902974);
    let i1 = vec3f(-0.05289685, 1.15190313, -0.09896118);
    let i2 = vec3f(-0.05297163, -0.09804345, 1.15107367);
    return clamp(vec3f(dot(i0, sig), dot(i1, sig), dot(i2, sig)), vec3f(0.0), vec3f(1.0));
}

fn linearToSrgb(c: vec3f) -> vec3f {
    let cl = clamp(sanitize3(c), vec3f(0.0), vec3f(1.0));
    return pow(max(cl, vec3f(1e-6)), vec3f(1.0 / 2.2));
}

@fragment fn fsPresent(@builtin(position) pt: vec4f) -> @location(0) vec4f {
    let w = i32(params.dims_pass_denoise.x);
    let h = i32(params.dims_pass_denoise.y);
    let pass_mode = params.dims_pass_denoise.z;
    let denoise = params.dims_pass_denoise.w;
    let x = clamp(i32(pt.x), 0, w - 1);
    let y = clamp(i32(pt.y), 0, h - 1);

    let c0 = loadPixel(x, y, w, h);

    if (pass_mode == 1u) {
        return vec4f(linearToSrgb(clamp(c0, vec3f(0.0), vec3f(1.0))), 1.0);
    }
    if (pass_mode == 2u || pass_mode == 4u) {
        return vec4f(clamp(c0, vec3f(0.0), vec3f(1.0)), 1.0);
    }

    var col = c0;
    if (denoise != 0u) {
        let l0 = max(luma3(c0), 0.0);
        let sigma2 = 0.004 + 0.018 * l0 * l0;
        var sum = c0;
        var wsum = 1.0;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) { continue; }
                let c1 = loadPixel(x + dx, y + dy, w, h);
                let d = c1 - c0;
                let diff = dot(d, d);
                let spatial = select(0.40, 0.25, dx != 0 && dy != 0);
                let wt = exp(-diff / sigma2) * spatial;
                sum += c1 * wt;
                wsum += wt;
            }
        }
        col = sum / wsum;
    }

    return vec4f(linearToSrgb(agxTonemap(col)), 1.0);
}
"#;

#[derive(Debug, Clone, Copy)]
pub struct PathTraceConfig {
    pub cuts: (Vec3, Vec3),
    pub pass: PassMode,
    /// Per-sample path radiance clamp for firefly suppression (<= 0 falls back to 12.0).
    pub radiance_clamp: f32,
    /// Enable post-trace edge-stopping bilateral denoiser (default true).
    pub denoise: bool,
    /// Optional background sky color override (linear RGB).
    pub bg_color: Option<[f32; 3]>,
    /// Optional override for showing the HDRI environment map in the background.
    pub env_bg: Option<bool>,
}

impl Default for PathTraceConfig {
    fn default() -> Self {
        Self {
            cuts: (Vec3::splat(-1.0e6), Vec3::splat(1.0e6)),
            pass: PassMode::Final,
            radiance_clamp: 12.0,
            denoise: true,
            bg_color: None,
            env_bg: None,
        }
    }
}

/// Result returned by each incremental progressive path-trace step.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct ProgressiveStepResult {
    pub accumulated_spp: u32,
    pub target_spp: u32,
    pub done: bool,
    pub step_ms: f64,
}

#[derive(Debug, thiserror::Error)]
pub enum PathTraceError {
    #[error("Path tracer error: {0}")]
    Other(String),
    #[error(transparent)]
    Render(#[from] studio_render::RenderError),
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBvhNode {
    min_left: [f32; 4],
    max_cnt: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPtTri {
    v0_mat: [f32; 4],
    e1_pad: [f32; 4], // w = bitcast<f32>(inst_id)
    e2_pad: [f32; 4], // w = bitcast<f32>(ink_enabled)
    n0_pad: [f32; 4],
    n1_pad: [f32; 4],
    n2_pad: [f32; 4],
    uv0_uv1: [f32; 4],
    uv2_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPtTriAttr {
    l0_ao0: [f32; 4],
    l1_ao1: [f32; 4],
    l2_ao2: [f32; 4],
    curv_mesh: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPtLight {
    pos_radius: [f32; 4],
    col_power: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPtFrame {
    eye: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_back: [f32; 4],
    sun_dir_strength: [f32; 4],
    sun_color_ambient: [f32; 4],
    sky_studio: [f32; 4],
    env_meta: [f32; 4],
    tex_linear_mask: [u32; 4],
    cut_min: [f32; 4],
    cut_max: [f32; 4],
    time_params: [f32; 4],
    dims_spp_bounces: [u32; 4],
    batch_params: [u32; 4],
    lens_params: [f32; 4],
    response: GpuResponseUniforms,
    lights: [GpuPtLight; MAX_PT_LIGHTS],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDeformFrame {
    eye: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    tex_linear_mask: [u32; 4],
    time_params: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDeformVertIn {
    pos_ao: [f32; 4],
    nrm_curv: [f32; 4],
    uv_inst: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDeformInst {
    m0: [f32; 4],
    m1: [f32; 4],
    m2: [f32; 4],
    meta: [u32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDeformVertOut {
    world_pos: [f32; 4],
    world_nrm: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPresentParams {
    dims_pass_denoise: [u32; 4],
}

struct PtPipelines {
    module: wgpu::ShaderModule,
    standard: Option<wgpu::ComputePipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    stylized: Option<wgpu::ComputePipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    deform: Option<wgpu::ComputePipeline>,
}

struct CachedPtScene {
    ir_hash: String,
    nbuf: wgpu::Buffer,
    tbuf: wgpu::Buffer,
    abuf: wgpu::Buffer,
    mbuf: wgpu::Buffer,
    mpbuf: wgpu::Buffer,
    msbuf: wgpu::Buffer,
    tex_view: wgpu::TextureView,
    env_view: wgpu::TextureView,
    tex_linear_mask: [u32; 4],
    has_envmap: bool,
}

#[derive(Clone, PartialEq)]
struct ProgressiveKey {
    ir_hash: String,
    width: u32,
    height: u32,
    eye: [u32; 3],
    target: [u32; 3],
    fov: u32,
    span: u32,
    cut_min: [u32; 3],
    cut_max: [u32; 3],
    pass: u32,
    bounces: u32,
    rad_clamp: u32,
    bg_color: Option<[u32; 3]>,
    env_bg: Option<bool>,
}

impl ProgressiveKey {
    fn from_params(
        ir_hash: &str,
        width: u32,
        height: u32,
        view: View,
        bounces: u32,
        config: PathTraceConfig,
    ) -> Self {
        let f3 = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        Self {
            ir_hash: ir_hash.to_string(),
            width,
            height,
            eye: f3(view.eye),
            target: f3(view.target),
            fov: view.fov.to_bits(),
            span: view.span.to_bits(),
            cut_min: f3(config.cuts.0),
            cut_max: f3(config.cuts.1),
            pass: config.pass as u32,
            bounces,
            rad_clamp: config.radiance_clamp.to_bits(),
            bg_color: config
                .bg_color
                .map(|c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits()]),
            env_bg: config.env_bg,
        }
    }
}

#[derive(Default)]
struct ProgressivePtState {
    scene: Option<CachedPtScene>,
    key: Option<ProgressiveKey>,
    width: u32,
    height: u32,
    accum_buf: Option<wgpu::Buffer>,
    frame_buf: Option<wgpu::Buffer>,
    present_buf: Option<wgpu::Buffer>,
    accumulated_spp: u32,
    needs_clear: bool,
}

pub struct PathTracer {
    bgl: wgpu::BindGroupLayout,
    pl: wgpu::PipelineLayout,
    #[cfg(not(target_arch = "wasm32"))]
    deform_bgl: wgpu::BindGroupLayout,
    #[cfg(not(target_arch = "wasm32"))]
    deform_pl: wgpu::PipelineLayout,
    present_bgl: wgpu::BindGroupLayout,
    present_pl: wgpu::PipelineLayout,
    present_module: wgpu::ShaderModule,
    present_pipelines: Mutex<HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>>,
    tex_sampler: wgpu::Sampler,
    env_sampler: wgpu::Sampler,
    pipelines: Mutex<HashMap<String, PtPipelines>>,
    progressive: Mutex<ProgressivePtState>,
}

impl PathTracer {
    pub fn new(ctx: &GpuContext) -> Self {
        let dev = &ctx.device;
        let tex_sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pt-tex-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let env_sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pt-env-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt-bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro(1), // nodes
                storage_ro(2), // tris
                storage_ro(3), // tri_attrs
                storage_ro(4), // materials
                storage_ro(5), // mat_params
                storage_ro(6), // mesh_stats
                storage_rw(7), // accum
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pt-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        #[cfg(not(target_arch = "wasm32"))]
        let deform_bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt-deform-bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro(1), // deform_in
                storage_ro(2), // deform_insts
                storage_ro(3), // materials
                storage_ro(4), // mat_params
                storage_ro(5), // mesh_stats
                storage_rw(6), // deform_out
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        #[cfg(not(target_arch = "wasm32"))]
        let deform_pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pt-deform-pl"),
            bind_group_layouts: &[&deform_bgl],
            push_constant_ranges: &[],
        });

        let present_bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt-present-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let present_pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pt-present-pl"),
            bind_group_layouts: &[&present_bgl],
            push_constant_ranges: &[],
        });
        let present_module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pt-present-wgsl"),
            source: wgpu::ShaderSource::Wgsl(PT_PRESENT_WGSL.into()),
        });

        Self {
            bgl,
            pl,
            #[cfg(not(target_arch = "wasm32"))]
            deform_bgl,
            #[cfg(not(target_arch = "wasm32"))]
            deform_pl,
            present_bgl,
            present_pl,
            present_module,
            present_pipelines: Mutex::new(HashMap::new()),
            tex_sampler,
            env_sampler,
            pipelines: Mutex::new(HashMap::new()),
            progressive: Mutex::new(ProgressivePtState::default()),
        }
    }

    pub fn pipeline_cache_len(&self) -> usize {
        self.pipelines.lock().map(|g| g.len()).unwrap_or(0)
    }

    /// Reset progressive accumulation sample count (keeps cached scene BVH/material buffers).
    pub fn reset_accumulation(&self) {
        if let Ok(mut st) = self.progressive.lock() {
            st.accumulated_spp = 0;
            st.needs_clear = true;
        }
    }

    /// Drop cached scene buffers and reset progressive accumulation (call on scene recompile).
    pub fn clear_scene_cache(&self) {
        if let Ok(mut st) = self.progressive.lock() {
            st.scene = None;
            st.key = None;
            st.accumulated_spp = 0;
            st.needs_clear = true;
        }
    }

    fn ensure_present_pipeline(&self, dev: &wgpu::Device, format: wgpu::TextureFormat) {
        let mut cache = self.present_pipelines.lock().unwrap();
        cache.entry(format).or_insert_with(|| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("pt-present-pipe"),
                layout: Some(&self.present_pl),
                vertex: wgpu::VertexState {
                    module: &self.present_module,
                    entry_point: Some("vsPresent"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.present_module,
                    entry_point: Some("fsPresent"),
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
        });
    }

    fn ensure_pipeline(&self, dev: &wgpu::Device, world: &CompiledWorld, need_stylized: bool) -> String {
        let key = world.shader_hash();
        let mut cache = self.pipelines.lock().unwrap();
        let entry = cache.entry(key.clone()).or_insert_with(|| {
            let src = build_pathtrace_wgsl(&world.materials);
            let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pathtrace-dynamic-wgsl"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            #[cfg(not(target_arch = "wasm32"))]
            let deform = if world.materials.iter().any(|m| !m.deform_wgsl_body.is_empty()) {
                let dsrc = build_deform_wgsl(&world.materials);
                let dmod = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("pathtrace-deform-wgsl"),
                    source: wgpu::ShaderSource::Wgsl(dsrc.into()),
                });
                Some(dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("pt-compute-deform"),
                    layout: Some(&self.deform_pl),
                    module: &dmod,
                    entry_point: Some("main_deform"),
                    compilation_options: Default::default(),
                    cache: None,
                }))
            } else {
                None
            };
            PtPipelines {
                module,
                standard: None,
                #[cfg(not(target_arch = "wasm32"))]
                stylized: None,
                #[cfg(not(target_arch = "wasm32"))]
                deform,
            }
        });
        #[cfg(not(target_arch = "wasm32"))]
        if need_stylized {
            if entry.stylized.is_none() {
                entry.stylized = Some(dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("pt-compute-stylized"),
                    layout: Some(&self.pl),
                    module: &entry.module,
                    entry_point: Some("main_stylized"),
                    compilation_options: Default::default(),
                    cache: None,
                }));
            }
            return key;
        }
        let _ = need_stylized;
        if entry.standard.is_none() {
            entry.standard = Some(dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pt-compute-main"),
                layout: Some(&self.pl),
                module: &entry.module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            }));
        }
        key
    }

    /// Trace `samples_per_step` incremental path-trace samples into a persistent GPU accumulation
    /// buffer and blit directly to `target_view` (`target_format`) with ZERO CPU readback.
    #[allow(clippy::too_many_arguments)]
    pub fn step_to_view(
        &self,
        ctx: &GpuContext,
        world: &CompiledWorld,
        space: &SpaceIndex,
        view: View,
        width: u32,
        height: u32,
        samples_per_step: u32,
        target_spp: u32,
        bounces: u32,
        config: PathTraceConfig,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
    ) -> Result<ProgressiveStepResult, PathTraceError> {
        let t0 = Instant::now();
        let dev = &ctx.device;
        let width = width.max(1);
        let height = height.max(1);
        let pass = config.pass;
        let max_bounces = bounces.clamp(1, 8);
        let eff_target_spp = match pass {
            PassMode::Albedo | PassMode::Normal => target_spp.clamp(1, 4),
            _ => target_spp.clamp(1, 512),
        };
        let step_spp = samples_per_step.clamp(1, 16);

        let pipe_key = self.ensure_pipeline(dev, world, false);
        self.ensure_present_pipeline(dev, target_format);

        let mut st = self.progressive.lock().unwrap();

        // 1. Upload/cache scene BVH, triangle attributes, materials, textures, and HDRI envmap per ir_hash
        if st.scene.as_ref().map(|s| s.ir_hash.as_str()) != Some(world.ir_hash.as_str()) {
            st.scene = Some(upload_pt_scene(dev, &ctx.queue, world, &space.bvh));
            st.accumulated_spp = 0;
            st.needs_clear = true;
        }

        // 2. Allocate or resize persistent GPU accumulation & uniform buffers
        let out_bytes = (width as u64) * (height as u64) * 16;
        if st.accum_buf.is_none() || st.width != width || st.height != height {
            st.accum_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pt-prog-accum"),
                size: out_bytes.max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            st.width = width;
            st.height = height;
            st.accumulated_spp = 0;
            st.needs_clear = true;
        }
        if st.frame_buf.is_none() {
            st.frame_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pt-prog-frame"),
                size: std::mem::size_of::<GpuPtFrame>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if st.present_buf.is_none() {
            st.present_buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pt-prog-present"),
                size: std::mem::size_of::<GpuPresentParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }

        // 3. Detect camera / config changes -> GPU-side buffer clear
        let key = ProgressiveKey::from_params(&world.ir_hash, width, height, view, max_bounces, config);
        if st.key.as_ref() != Some(&key) {
            st.key = Some(key);
            st.accumulated_spp = 0;
            st.needs_clear = true;
        }

        let remaining = eff_target_spp.saturating_sub(st.accumulated_spp);
        let cur_batch = remaining.min(step_spp);
        let sample_offset = st.accumulated_spp;
        let do_clear = st.needs_clear;

        let scene = st.scene.as_ref().unwrap();
        let accum_buf = st.accum_buf.as_ref().unwrap();
        let frame_buf = st.frame_buf.as_ref().unwrap();
        let present_buf = st.present_buf.as_ref().unwrap();

        let (right, up, back) = camera_axes(view.eye - view.target);
        let tan_half_fov = if view.fov > 0.0 {
            (view.fov.to_radians() * 0.5).tan()
        } else {
            0.0
        };
        let mut gpu_lights = [GpuPtLight::zeroed(); MAX_PT_LIGHTS];
        for (i, l) in world.lights.iter().take(MAX_PT_LIGHTS).enumerate() {
            gpu_lights[i] = GpuPtLight {
                pos_radius: [l.position[0], l.position[1], l.position[2], l.radius],
                col_power: [l.color[0], l.color[1], l.color[2], l.power],
            };
        }
        let (cut_min, cut_max) = config.cuts;
        let rad_clamp = if config.radiance_clamp > 0.0 {
            config.radiance_clamp
        } else {
            12.0
        };
        let sky_col = config.bg_color.unwrap_or(world.sky.color);
        let env_bg = config.env_bg.unwrap_or(world.sky.env_bg);

        let frame = GpuPtFrame {
            eye: [view.eye.x, view.eye.y, view.eye.z, if world.sky.studio_ibl { 1.0 } else { 0.0 }],
            cam_right: [right.x, right.y, right.z, 0.0],
            cam_up: [up.x, up.y, up.z, 0.0],
            cam_back: [back.x, back.y, back.z, 0.0],
            sun_dir_strength: [
                world.sky.sun_dir[0],
                world.sky.sun_dir[1],
                world.sky.sun_dir[2],
                world.sky.sun_strength,
            ],
            sun_color_ambient: [
                world.sky.sun_color[0],
                world.sky.sun_color[1],
                world.sky.sun_color[2],
                world.sky.ambient,
            ],
            sky_studio: [
                sky_col[0],
                sky_col[1],
                sky_col[2],
                if world.sky.studio_ibl { 1.0 } else { 0.0 },
            ],
            env_meta: [
                if scene.has_envmap { 1.0 } else { 0.0 },
                world.sky.env_exposure,
                world.sky.env_rot.to_radians(),
                if env_bg { 1.0 } else { 0.0 },
            ],
            tex_linear_mask: scene.tex_linear_mask,
            cut_min: [cut_min.x, cut_min.y, cut_min.z, rad_clamp],
            cut_max: [cut_max.x, cut_max.y, cut_max.z, world.lights.len().min(MAX_PT_LIGHTS) as f32],
            time_params: [world.time, pass as u32 as f32, width as f32, height as f32],
            dims_spp_bounces: [width, height, eff_target_spp, max_bounces],
            batch_params: [sample_offset, cur_batch, 0, 0],
            lens_params: [tan_half_fov, view.span, width as f32 / height as f32, 1.0],
            response: GpuResponseUniforms::from_ir(&world.response),
            lights: gpu_lights,
        };
        ctx.queue.write_buffer(frame_buf, 0, bytemuck::bytes_of(&frame));

        let present_params = GpuPresentParams {
            dims_pass_denoise: [width, height, pass as u32, u32::from(config.denoise)],
        };
        ctx.queue
            .write_buffer(present_buf, 0, bytemuck::bytes_of(&present_params));

        let pt_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pt-prog-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: scene.nbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: scene.tbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: scene.abuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: scene.mbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: scene.mpbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: scene.msbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: accum_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&scene.tex_view) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&self.tex_sampler) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&scene.env_view) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
            ],
        });
        let present_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pt-present-bg"),
            layout: &self.present_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: present_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: accum_buf.as_entire_binding() },
            ],
        });

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pt-prog-enc"),
        });
        if do_clear {
            enc.clear_buffer(accum_buf, 0, None);
        }
        if cur_batch > 0 {
            let pcache = self.pipelines.lock().unwrap();
            let pipe = pcache.get(&pipe_key).unwrap().standard.as_ref().unwrap();
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pt-prog-compute"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(pipe);
            cpass.set_bind_group(0, &pt_bg, &[]);
            cpass.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
        }
        {
            let pres_cache = self.present_pipelines.lock().unwrap();
            let pres_pipe = pres_cache.get(&target_format).unwrap();
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pt-prog-present"),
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
            rpass.set_pipeline(pres_pipe);
            rpass.set_bind_group(0, &present_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        ctx.queue.submit(Some(enc.finish()));

        st.needs_clear = false;
        st.accumulated_spp = st.accumulated_spp.saturating_add(cur_batch);
        let accumulated_spp = st.accumulated_spp;
        let done = accumulated_spp >= eff_target_spp;

        Ok(ProgressiveStepResult {
            accumulated_spp,
            target_spp: eff_target_spp,
            done,
            step_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Trace `samples_per_step` incremental path-trace samples and present directly to a
    /// `wgpu::Surface` with ZERO CPU readback.
    #[allow(clippy::too_many_arguments)]
    pub fn step_to_surface(
        &self,
        ctx: &GpuContext,
        world: &CompiledWorld,
        space: &SpaceIndex,
        view: View,
        width: u32,
        height: u32,
        samples_per_step: u32,
        target_spp: u32,
        bounces: u32,
        config: PathTraceConfig,
        surface: &wgpu::Surface<'_>,
        surface_format: wgpu::TextureFormat,
    ) -> Result<ProgressiveStepResult, PathTraceError> {
        let frame = surface
            .get_current_texture()
            .map_err(|e| PathTraceError::Other(format!("surface acquire failed: {e}")))?;
        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let res = self.step_to_view(
            ctx,
            world,
            space,
            view,
            width,
            height,
            samples_per_step,
            target_spp,
            bounces,
            config,
            &surface_view,
            surface_format,
        )?;
        frame.present();
        Ok(res)
    }

    /// Path-trace `world` at `(width, height)` with `spp` samples per pixel and `bounces` max depth.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render(
        &self,
        ctx: &GpuContext,
        world: &CompiledWorld,
        space: &SpaceIndex,
        view: View,
        width: u32,
        height: u32,
        spp: u32,
        bounces: u32,
    ) -> Result<(RgbImage, f64), PathTraceError> {
        self.render_with_config(
            ctx,
            world,
            space,
            view,
            width,
            height,
            spp,
            bounces,
            PathTraceConfig::default(),
        )
    }

    /// Path-trace `world` with explicit section cuts and intrinsic AOV `PassMode`.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_options(
        &self,
        ctx: &GpuContext,
        world: &CompiledWorld,
        space: &SpaceIndex,
        view: View,
        width: u32,
        height: u32,
        spp: u32,
        bounces: u32,
        cuts: (Vec3, Vec3),
        pass: PassMode,
    ) -> Result<(RgbImage, f64), PathTraceError> {
        self.render_with_config(
            ctx,
            world,
            space,
            view,
            width,
            height,
            spp,
            bounces,
            PathTraceConfig {
                cuts,
                pass,
                ..PathTraceConfig::default()
            },
        )
    }

    /// Path-trace `world` with full `PathTraceConfig` (cuts, AOV pass, radiance clamp, denoiser toggle).
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_config(
        &self,
        ctx: &GpuContext,
        world: &CompiledWorld,
        space: &SpaceIndex,
        view: View,
        width: u32,
        height: u32,
        spp: u32,
        bounces: u32,
        config: PathTraceConfig,
    ) -> Result<(RgbImage, f64), PathTraceError> {
        let t0 = Instant::now();
        let dev = &ctx.device;
        let pass = config.pass;
        let stylized = pass == PassMode::Final && world.response.mode != ResponseMode::Pbr;
        let pipe_key = self.ensure_pipeline(dev, world, stylized);

        let gpu_mats = build_gpu_materials(&world.materials);
        let gpu_mat_params = pack_mat_params(world);
        let gpu_mesh_stats = pack_mesh_stats(world);

        // Pack 2D textures into Rgba8Unorm D2Array matching studio-render (linear/sRGB via tex_linear_mask)
        let tex_w = world.textures.iter().map(|t| t.width).max().unwrap_or(16).clamp(16, 1024);
        let tex_h = world.textures.iter().map(|t| t.height).max().unwrap_or(16).clamp(16, 1024);
        let layers = (world.textures.len().max(1) as u32).max(2);
        let tex_array = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("pt-canvas2d-array"),
            size: wgpu::Extent3d {
                width: tex_w,
                height: tex_h,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut tex_linear_mask = [0u32; 4];
        if world.textures.is_empty() {
            let white = vec![255u8; (tex_w * tex_h * 4) as usize];
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex_array,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &white,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(tex_w * 4),
                    rows_per_image: Some(tex_h),
                },
                wgpu::Extent3d { width: tex_w, height: tex_h, depth_or_array_layers: 1 },
            );
        } else {
            for (layer, tex) in world.textures.iter().enumerate() {
                if tex.is_linear && layer < 128 {
                    tex_linear_mask[layer >> 5] |= 1u32 << (layer & 31);
                }
                let data = if tex.width == tex_w && tex.height == tex_h {
                    tex.rgba.clone()
                } else {
                    let src = image::RgbaImage::from_raw(tex.width, tex.height, tex.rgba.clone()).unwrap();
                    image::imageops::resize(&src, tex_w, tex_h, image::imageops::FilterType::Triangle).into_raw()
                };
                ctx.queue.write_texture(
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
        }
        let tex_view = tex_array.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let (env_view, has_envmap) = upload_envmap_texture(dev, &ctx.queue, world.envmap.as_deref());
        let (right, up, back) = camera_axes(view.eye - view.target);

        let mbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-mats"),
            contents: bytemuck::cast_slice(&gpu_mats),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mpbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-mat-params"),
            contents: bytemuck::cast_slice(&gpu_mat_params),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let msbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-mesh-stats"),
            contents: bytemuck::cast_slice(&gpu_mesh_stats),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // B11: If any instance uses a material with `deform` / `deform_x|y|z`, run the GPU compute
        // vertex-deformation prepass matching `studio.wgsl::vsMain` and rebuild the BVH.
        let deformed_bvh = self.deform_bvh_if_needed(
            ctx,
            world,
            space,
            &pipe_key,
            view.eye,
            right,
            up,
            tex_linear_mask,
            &mbuf,
            &mpbuf,
            &msbuf,
            &tex_view,
        )?;
        let active_bvh = deformed_bvh.as_ref().unwrap_or(&space.bvh);

        // Pack triangles + per-triangle attributes in BVH prim_indices order
        let mut gpu_tris = Vec::with_capacity(active_bvh.prim_indices.len().max(1));
        let mut gpu_attrs = Vec::with_capacity(active_bvh.prim_indices.len().max(1));
        for &pi in &active_bvh.prim_indices {
            let t = active_bvh.tris[pi as usize];
            let inst = &world.instances[t.item_index as usize];
            let mat_id = inst.material_id;
            let mesh_id = inst.mesh_id;
            let mat = &world.materials[mat_id as usize];
            let ink_u32 = u32::from(inst.ink_enabled && mat.ink_enabled);
            let e1 = t.v1 - t.v0;
            let e2 = t.v2 - t.v0;
            gpu_tris.push(GpuPtTri {
                v0_mat: [t.v0.x, t.v0.y, t.v0.z, f32::from_bits(mat_id)],
                e1_pad: [e1.x, e1.y, e1.z, f32::from_bits(t.item_index)],
                e2_pad: [e2.x, e2.y, e2.z, f32::from_bits(ink_u32)],
                n0_pad: [t.n0.x, t.n0.y, t.n0.z, 0.0],
                n1_pad: [t.n1.x, t.n1.y, t.n1.z, 0.0],
                n2_pad: [t.n2.x, t.n2.y, t.n2.z, 0.0],
                uv0_uv1: [t.uv0.x, t.uv0.y, t.uv1.x, t.uv1.y],
                uv2_pad: [t.uv2.x, t.uv2.y, 0.0, 0.0],
            });
            let (l0, ao0, c0, l1, ao1, c1, l2, ao2, c2) = if let Some(mesh) = world.meshes.get(mesh_id as usize) {
                let bi = (t.tri_index as usize) * 3;
                if bi + 2 < mesh.indices.len() {
                    let i0 = mesh.indices[bi] as usize;
                    let i1 = mesh.indices[bi + 1] as usize;
                    let i2 = mesh.indices[bi + 2] as usize;
                    if i0 < mesh.vertices.len() && i1 < mesh.vertices.len() && i2 < mesh.vertices.len() {
                        let v0 = mesh.vertices[i0];
                        let v1 = mesh.vertices[i1];
                        let v2 = mesh.vertices[i2];
                        (
                            v0.pos, v0.ao, v0.curv,
                            v1.pos, v1.ao, v1.curv,
                            v2.pos, v2.ao, v2.curv,
                        )
                    } else {
                        ([0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0)
                    }
                } else {
                    ([0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0)
                }
            } else {
                ([0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0)
            };
            gpu_attrs.push(GpuPtTriAttr {
                l0_ao0: [l0[0], l0[1], l0[2], ao0],
                l1_ao1: [l1[0], l1[1], l1[2], ao1],
                l2_ao2: [l2[0], l2[1], l2[2], ao2],
                curv_mesh: [c0, c1, c2, f32::from_bits(mesh_id)],
            });
        }
        if gpu_tris.is_empty() {
            gpu_tris.push(GpuPtTri::zeroed());
            gpu_attrs.push(GpuPtTriAttr::zeroed());
        }

        let mut gpu_nodes: Vec<GpuBvhNode> = active_bvh
            .nodes
            .iter()
            .map(|n| GpuBvhNode {
                min_left: [n.min[0], n.min[1], n.min[2], f32::from_bits(n.left_or_first)],
                max_cnt: [n.max[0], n.max[1], n.max[2], f32::from_bits(n.count)],
            })
            .collect();
        if gpu_nodes.is_empty() {
            gpu_nodes.push(GpuBvhNode::zeroed());
        }

        let tan_half_fov = if view.fov > 0.0 {
            (view.fov.to_radians() * 0.5).tan()
        } else {
            0.0
        };
        let mut gpu_lights = [GpuPtLight::zeroed(); MAX_PT_LIGHTS];
        for (i, l) in world.lights.iter().take(MAX_PT_LIGHTS).enumerate() {
            gpu_lights[i] = GpuPtLight {
                pos_radius: [l.position[0], l.position[1], l.position[2], l.radius],
                col_power: [l.color[0], l.color[1], l.color[2], l.power],
            };
        }

        let total_spp = match pass {
            PassMode::Albedo | PassMode::Normal => spp.clamp(1, 4),
            _ => spp.clamp(1, 256),
        };
        let max_bounces = bounces.clamp(1, 8);
        let (cut_min, cut_max) = config.cuts;
        let rad_clamp = if config.radiance_clamp > 0.0 {
            config.radiance_clamp
        } else {
            12.0
        };

        let nbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-nodes"),
            contents: bytemuck::cast_slice(&gpu_nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-tris"),
            contents: bytemuck::cast_slice(&gpu_tris),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let abuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-tri-attrs"),
            contents: bytemuck::cast_slice(&gpu_attrs),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let make_frame = |dw: u32, dh: u32, full_w: u32, full_h: u32, row_off: u32, ss: f32| GpuPtFrame {
            eye: [view.eye.x, view.eye.y, view.eye.z, if world.sky.studio_ibl { 1.0 } else { 0.0 }],
            cam_right: [right.x, right.y, right.z, 0.0],
            cam_up: [up.x, up.y, up.z, 0.0],
            cam_back: [back.x, back.y, back.z, 0.0],
            sun_dir_strength: [
                world.sky.sun_dir[0],
                world.sky.sun_dir[1],
                world.sky.sun_dir[2],
                world.sky.sun_strength,
            ],
            sun_color_ambient: [
                world.sky.sun_color[0],
                world.sky.sun_color[1],
                world.sky.sun_color[2],
                world.sky.ambient,
            ],
            sky_studio: [
                world.sky.color[0],
                world.sky.color[1],
                world.sky.color[2],
                if world.sky.studio_ibl { 1.0 } else { 0.0 },
            ],
            env_meta: [
                if has_envmap { 1.0 } else { 0.0 },
                world.sky.env_exposure,
                world.sky.env_rot.to_radians(),
                if world.sky.env_bg { 1.0 } else { 0.0 },
            ],
            tex_linear_mask,
            cut_min: [cut_min.x, cut_min.y, cut_min.z, rad_clamp],
            cut_max: [cut_max.x, cut_max.y, cut_max.z, world.lights.len().min(MAX_PT_LIGHTS) as f32],
            time_params: [world.time, pass as u32 as f32, full_w as f32, full_h as f32],
            dims_spp_bounces: [dw, dh, total_spp, max_bounces],
            batch_params: [0, 1, row_off, if stylized { 1 } else { 0 }],
            lens_params: [tan_half_fov, view.span, width as f32 / height as f32, ss],
            response: GpuResponseUniforms::from_ir(&world.response),
            lights: gpu_lights,
        };

        let heavy_scene = gpu_tris.len() > 120_000 || (width as u64 * height as u64) > (512 * 512);
        let batch_spp_step: u32 = if heavy_scene { 1 } else { 2 };

        if !stylized {
            // ---- Standard Unbiased PBR & 6 Intrinsic AOVs ----
            let mut frame = make_frame(width, height, width, height, 0, 1.0);
            let pbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pt-frame"),
                contents: bytemuck::bytes_of(&frame),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let out_bytes = (width as u64) * (height as u64) * 16;
            let zeros = vec![0u8; out_bytes as usize];
            let accum_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pt-accum"),
                contents: &zeros,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let read_buf = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pt-read"),
                size: out_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pt-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: nbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: tbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: abuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: mbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: mpbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: msbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: accum_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&tex_view) },
                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&self.tex_sampler) },
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&env_view) },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
                ],
            });

            {
                let cache = self.pipelines.lock().unwrap();
                let pipeline = cache.get(&pipe_key).unwrap();
                let mut sample_offset = 0u32;
                while sample_offset < total_spp {
                    let cur_batch = (total_spp - sample_offset).min(batch_spp_step);
                    frame.batch_params = [sample_offset, cur_batch, 0, 0];
                    ctx.queue.write_buffer(&pbuf, 0, bytemuck::bytes_of(&frame));
                    let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pt-enc"),
                    });
                    {
                        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pt-pass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(pipeline.standard.as_ref().unwrap());
                        cpass.set_bind_group(0, &bg, &[]);
                        cpass.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
                    }
                    ctx.queue.submit(Some(enc.finish()));
                    dev.poll(wgpu::Maintain::Wait);
                    sample_offset += cur_batch;
                }
            }

            let mut copy_enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pt-copy"),
            });
            copy_enc.copy_buffer_to_buffer(&accum_buf, 0, &read_buf, 0, out_bytes);
            ctx.queue.submit(Some(copy_enc.finish()));

            let hdr = readback_vec4(dev, &read_buf)?;
            let pixels: Vec<Vec3> = hdr
                .iter()
                .map(|v| {
                    let denom = v.w.max(1.0);
                    let c = v.truncate() / denom;
                    if c.is_finite() { c } else { Vec3::ZERO }
                })
                .collect();

            let mut rgb = Vec::with_capacity((width * height * 3) as usize);
            match pass {
                PassMode::Albedo => {
                    for c in pixels {
                        push_srgb(&mut rgb, c.clamp(Vec3::ZERO, Vec3::ONE));
                    }
                }
                PassMode::Normal | PassMode::Shadow => {
                    for c in pixels {
                        let cl = c.clamp(Vec3::ZERO, Vec3::ONE);
                        rgb.push((cl.x * 255.0).round() as u8);
                        rgb.push((cl.y * 255.0).round() as u8);
                        rgb.push((cl.z * 255.0).round() as u8);
                    }
                }
                PassMode::Direct | PassMode::Indirect | PassMode::Final => {
                    let final_px = if config.denoise {
                        bilateral_denoise(&pixels, width as usize, height as usize)
                    } else {
                        pixels
                    };
                    for c in final_px {
                        push_srgb(&mut rgb, agx_tonemap(c));
                    }
                }
            }
            let img = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb)
                .ok_or_else(|| PathTraceError::Other("failed to construct RgbImage".into()))?;
            return Ok((img, t0.elapsed().as_secs_f64() * 1000.0));
        }

        // ---- Mode B: 2x2 Locked-Primary Sub-Pixel Demodulated Stylized Path Tracing ----
        let sw = width * 2;
        let sh = height * 2;
        let bytes_per_subrow = (sw as usize) * 6 * 16; // 6 vec4f = 96 bytes/sub-pixel
        let strip_h = (MAX_STRIP_BYTES / bytes_per_subrow.max(1)).clamp(16, sh as usize) as u32;
        let total_subpx = (sw as usize) * (sh as usize);

        let mut s_alb_metal = vec![Vec4::ZERO; total_subpx];
        let mut s_ed = vec![Vec3::ZERO; total_subpx];
        let mut s_ei = vec![Vec3::ZERO; total_subpx];
        let mut s_ls = vec![Vec3::ZERO; total_subpx];
        let mut s_emit_depth = vec![Vec4::ZERO; total_subpx];
        let mut s_gbuf = vec![Vec4::ZERO; total_subpx];

        let mut row_off = 0u32;
        while row_off < sh {
            let cur_h = (sh - row_off).min(strip_h);
            let mut frame = make_frame(sw, cur_h, sw, sh, row_off, 2.0);
            let pbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pt-stylized-frame"),
                contents: bytemuck::bytes_of(&frame),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let strip_bytes = (sw as u64) * (cur_h as u64) * 6 * 16;
            let zeros = vec![0u8; strip_bytes as usize];
            let accum_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pt-stylized-accum"),
                contents: &zeros,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let read_buf = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pt-stylized-read"),
                size: strip_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pt-stylized-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: nbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: tbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: abuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: mbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: mpbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: msbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: accum_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&tex_view) },
                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&self.tex_sampler) },
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&env_view) },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
                ],
            });

            {
                let cache = self.pipelines.lock().unwrap();
                let pipeline = cache.get(&pipe_key).unwrap();
                let mut sample_offset = 0u32;
                while sample_offset < total_spp {
                    let cur_batch = (total_spp - sample_offset).min(batch_spp_step);
                    frame.batch_params = [sample_offset, cur_batch, row_off, 1];
                    ctx.queue.write_buffer(&pbuf, 0, bytemuck::bytes_of(&frame));
                    let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pt-stylized-enc"),
                    });
                    {
                        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pt-stylized-pass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(pipeline.stylized.as_ref().unwrap());
                        cpass.set_bind_group(0, &bg, &[]);
                        cpass.dispatch_workgroups((sw + 7) / 8, (cur_h + 7) / 8, 1);
                    }
                    ctx.queue.submit(Some(enc.finish()));
                    dev.poll(wgpu::Maintain::Wait);
                    sample_offset += cur_batch;
                }
            }

            let mut copy_enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pt-stylized-copy"),
            });
            copy_enc.copy_buffer_to_buffer(&accum_buf, 0, &read_buf, 0, strip_bytes);
            ctx.queue.submit(Some(copy_enc.finish()));

            let raw = readback_vec4(dev, &read_buf)?;
            for ly in 0..cur_h as usize {
                let gy = row_off as usize + ly;
                for gx in 0..sw as usize {
                    let dst = gy * sw as usize + gx;
                    let src = (ly * sw as usize + gx) * 6;
                    let am = raw[src];
                    let ed = raw[src + 1];
                    let ei = raw[src + 2];
                    let ls = raw[src + 3];
                    let em = raw[src + 4];
                    let gb = raw[src + 5];
                    s_alb_metal[dst] = am;
                    s_ed[dst] = sanitize3(ed.truncate() / ed.w.max(1.0));
                    s_ei[dst] = sanitize3(ei.truncate() / ei.w.max(1.0));
                    s_ls[dst] = sanitize3(ls.truncate() / ls.w.max(1.0));
                    s_emit_depth[dst] = em;
                    s_gbuf[dst] = gb;
                }
            }
            row_off += cur_h;
        }

        // Edge-stopping G-buffer-guided denoise on E_indirect (and E_direct soft shadows)
        let sw_u = sw as usize;
        let sh_u = sh as usize;
        let (ei_clean, ed_clean) = if config.denoise {
            (
                guided_bilateral_denoise(&s_ei, &s_emit_depth, &s_gbuf, sw_u, sh_u),
                guided_bilateral_denoise(&s_ed, &s_emit_depth, &s_gbuf, sw_u, sh_u),
            )
        } else {
            (s_ei, s_ed)
        };

        // Evaluate demodulated response ONCE per converged sub-pixel + optional Sobel ink outlines
        let mut sub_hdr = vec![Vec3::ZERO; total_subpx];
        let resp = &world.response;
        for gy in 0..sh_u {
            for gx in 0..sw_u {
                let idx = gy * sw_u + gx;
                let am = s_alb_metal[idx];
                if am.w < 0.0 {
                    sub_hdr[idx] = sanitize3(am.truncate());
                } else {
                    sub_hdr[idx] = eval_response_cpu(
                        resp,
                        am.truncate(),
                        am.w,
                        ed_clean[idx],
                        ei_clean[idx],
                        s_ls[idx],
                        s_emit_depth[idx].truncate(),
                        Vec3::ZERO,
                        Vec2::new(gx as f32 * 0.5, gy as f32 * 0.5),
                    );
                }
            }
        }

        if resp.ink_width > 0.01 {
            let ink_col = Vec3::from_array(resp.ink_color);
            for gy in 0..sh_u {
                for gx in 0..sw_u {
                    let edge = eval_ink_edge_cpu(resp, &s_emit_depth, &s_gbuf, gx, gy, sw_u, sh_u, 2.0);
                    if edge > 1e-4 {
                        let idx = gy * sw_u + gx;
                        sub_hdr[idx] = sub_hdr[idx].lerp(ink_col, edge);
                    }
                }
            }
        }

        // 2x2 SSAA box downsample -> AgX tonemap -> sRGB
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height as usize {
            for x in 0..width as usize {
                let c00 = sub_hdr[(y * 2) * sw_u + (x * 2)];
                let c10 = sub_hdr[(y * 2) * sw_u + (x * 2 + 1)];
                let c01 = sub_hdr[(y * 2 + 1) * sw_u + (x * 2)];
                let c11 = sub_hdr[(y * 2 + 1) * sw_u + (x * 2 + 1)];
                let avg = (c00 + c10 + c01 + c11) * 0.25;
                push_srgb(&mut rgb, agx_tonemap(avg));
            }
        }

        let img = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb)
            .ok_or_else(|| PathTraceError::Other("failed to construct stylized RgbImage".into()))?;
        Ok((img, t0.elapsed().as_secs_f64() * 1000.0))
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn deform_bvh_if_needed(
        &self,
        ctx: &GpuContext,
        world: &CompiledWorld,
        space: &SpaceIndex,
        pipe_key: &str,
        eye: Vec3,
        right: Vec3,
        up: Vec3,
        tex_linear_mask: [u32; 4],
        mbuf: &wgpu::Buffer,
        mpbuf: &wgpu::Buffer,
        msbuf: &wgpu::Buffer,
        tex_view: &wgpu::TextureView,
    ) -> Result<Option<studio_geom::Bvh>, PathTraceError> {
        let mut deform_insts: Vec<GpuDeformInst> = Vec::new();
        let mut deform_verts: Vec<GpuDeformVertIn> = Vec::new();
        let mut inst_vert_base: Vec<Option<usize>> = vec![None; world.instances.len()];

        for (ii, inst) in world.instances.iter().enumerate() {
            let mat = match world.materials.get(inst.material_id as usize) {
                Some(m) if !m.deform_wgsl_body.is_empty() => m,
                _ => continue,
            };
            let _ = mat;
            let mesh = match world.meshes.get(inst.mesh_id as usize) {
                Some(m) if !m.vertices.is_empty() => m,
                _ => continue,
            };
            let di_idx = deform_insts.len() as u32;
            let c0 = inst.matrix.x_axis;
            let c1 = inst.matrix.y_axis;
            let c2 = inst.matrix.z_axis;
            let t = inst.matrix.w_axis;
            deform_insts.push(GpuDeformInst {
                m0: [c0.x, c0.y, c0.z, t.x],
                m1: [c1.x, c1.y, c1.z, t.y],
                m2: [c2.x, c2.y, c2.z, t.z],
                meta: [inst.material_id, inst.mesh_id, 0, 0],
            });
            inst_vert_base[ii] = Some(deform_verts.len());
            for v in &mesh.vertices {
                deform_verts.push(GpuDeformVertIn {
                    pos_ao: [v.pos[0], v.pos[1], v.pos[2], v.ao],
                    nrm_curv: [v.normal[0], v.normal[1], v.normal[2], v.curv],
                    uv_inst: [v.uv[0], v.uv[1], f32::from_bits(di_idx), 0.0],
                });
            }
        }

        if deform_verts.is_empty() {
            return Ok(None);
        }

        let dev = &ctx.device;
        let total_v = deform_verts.len();
        let dframe = GpuDeformFrame {
            eye: [eye.x, eye.y, eye.z, 0.0],
            cam_right: [right.x, right.y, right.z, 0.0],
            cam_up: [up.x, up.y, up.z, 0.0],
            tex_linear_mask,
            time_params: [world.time, total_v as f32, 0.0, 0.0],
        };
        let fbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-deform-frame"),
            contents: bytemuck::bytes_of(&dframe),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let vin_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-deform-in"),
            contents: bytemuck::cast_slice(&deform_verts),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let inst_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-deform-insts"),
            contents: bytemuck::cast_slice(&deform_insts),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (total_v * std::mem::size_of::<GpuDeformVertOut>()) as u64;
        let vout_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt-deform-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt-deform-read"),
            size: out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pt-deform-bg"),
            layout: &self.deform_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: fbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: vin_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: inst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: mbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: mpbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: msbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: vout_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(tex_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.tex_sampler) },
            ],
        });

        {
            let cache = self.pipelines.lock().unwrap();
            let Some(pipeline) = cache.get(pipe_key).and_then(|p| p.deform.as_ref()) else {
                return Ok(None);
            };
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pt-deform-enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pt-deform-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(((total_v as u32) + 63) / 64, 1, 1);
            }
            enc.copy_buffer_to_buffer(&vout_buf, 0, &read_buf, 0, out_bytes);
            ctx.queue.submit(Some(enc.finish()));
        }

        let raw = readback_vec4(dev, &read_buf)?;
        if raw.len() < total_v * 2 {
            return Ok(None);
        }

        let mut new_tris = space.bvh.tris.clone();
        for tri in &mut new_tris {
            let ii = tri.item_index as usize;
            let Some(base) = inst_vert_base.get(ii).copied().flatten() else {
                continue;
            };
            let inst = &world.instances[ii];
            let Some(mesh) = world.meshes.get(inst.mesh_id as usize) else {
                continue;
            };
            let bi = (tri.tri_index as usize) * 3;
            if bi + 2 >= mesh.indices.len() {
                continue;
            }
            let i0 = base + mesh.indices[bi] as usize;
            let i1 = base + mesh.indices[bi + 1] as usize;
            let i2 = base + mesh.indices[bi + 2] as usize;
            if i0 < total_v && i1 < total_v && i2 < total_v {
                tri.v0 = raw[i0 * 2].truncate();
                tri.n0 = raw[i0 * 2 + 1].truncate();
                tri.v1 = raw[i1 * 2].truncate();
                tri.n1 = raw[i1 * 2 + 1].truncate();
                tri.v2 = raw[i2 * 2].truncate();
                tri.n2 = raw[i2 * 2 + 1].truncate();
            }
        }
        Ok(Some(studio_geom::Bvh::build(new_tris)))
    }
}

fn upload_pt_scene(
    dev: &wgpu::Device,
    queue: &wgpu::Queue,
    world: &CompiledWorld,
    active_bvh: &studio_geom::Bvh,
) -> CachedPtScene {
    let gpu_mats = build_gpu_materials(&world.materials);
    let gpu_mat_params = pack_mat_params(world);
    let gpu_mesh_stats = pack_mesh_stats(world);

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
    let layers = (world.textures.len().max(1) as u32).max(2);
    let tex_array = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("pt-canvas2d-array"),
        size: wgpu::Extent3d {
            width: tex_w,
            height: tex_h,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut tex_linear_mask = [0u32; 4];
    if world.textures.is_empty() {
        let white = vec![255u8; (tex_w * tex_h * 4) as usize];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex_array,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &white,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tex_w * 4),
                rows_per_image: Some(tex_h),
            },
            wgpu::Extent3d {
                width: tex_w,
                height: tex_h,
                depth_or_array_layers: 1,
            },
        );
    } else {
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
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(tex_w * 4),
                    rows_per_image: Some(tex_h),
                },
                wgpu::Extent3d {
                    width: tex_w,
                    height: tex_h,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    let tex_view = tex_array.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let (env_view, has_envmap) = upload_envmap_texture(dev, queue, world.envmap.as_deref());

    let mut gpu_tris = Vec::with_capacity(active_bvh.prim_indices.len().max(1));
    let mut gpu_attrs = Vec::with_capacity(active_bvh.prim_indices.len().max(1));
    for &pi in &active_bvh.prim_indices {
        let t = active_bvh.tris[pi as usize];
        let inst = &world.instances[t.item_index as usize];
        let mat_id = inst.material_id;
        let mesh_id = inst.mesh_id;
        let mat = &world.materials[mat_id as usize];
        let ink_u32 = u32::from(inst.ink_enabled && mat.ink_enabled);
        let e1 = t.v1 - t.v0;
        let e2 = t.v2 - t.v0;
        gpu_tris.push(GpuPtTri {
            v0_mat: [t.v0.x, t.v0.y, t.v0.z, f32::from_bits(mat_id)],
            e1_pad: [e1.x, e1.y, e1.z, f32::from_bits(t.item_index)],
            e2_pad: [e2.x, e2.y, e2.z, f32::from_bits(ink_u32)],
            n0_pad: [t.n0.x, t.n0.y, t.n0.z, 0.0],
            n1_pad: [t.n1.x, t.n1.y, t.n1.z, 0.0],
            n2_pad: [t.n2.x, t.n2.y, t.n2.z, 0.0],
            uv0_uv1: [t.uv0.x, t.uv0.y, t.uv1.x, t.uv1.y],
            uv2_pad: [t.uv2.x, t.uv2.y, 0.0, 0.0],
        });
        let (l0, ao0, c0, l1, ao1, c1, l2, ao2, c2) =
            if let Some(mesh) = world.meshes.get(mesh_id as usize) {
                let bi = (t.tri_index as usize) * 3;
                if bi + 2 < mesh.indices.len() {
                    let i0 = mesh.indices[bi] as usize;
                    let i1 = mesh.indices[bi + 1] as usize;
                    let i2 = mesh.indices[bi + 2] as usize;
                    if i0 < mesh.vertices.len()
                        && i1 < mesh.vertices.len()
                        && i2 < mesh.vertices.len()
                    {
                        let v0 = mesh.vertices[i0];
                        let v1 = mesh.vertices[i1];
                        let v2 = mesh.vertices[i2];
                        (
                            v0.pos, v0.ao, v0.curv, v1.pos, v1.ao, v1.curv, v2.pos, v2.ao, v2.curv,
                        )
                    } else {
                        ([0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0)
                    }
                } else {
                    ([0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0)
                }
            } else {
                ([0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0, [0.0; 3], 1.0, 0.0)
            };
        gpu_attrs.push(GpuPtTriAttr {
            l0_ao0: [l0[0], l0[1], l0[2], ao0],
            l1_ao1: [l1[0], l1[1], l1[2], ao1],
            l2_ao2: [l2[0], l2[1], l2[2], ao2],
            curv_mesh: [c0, c1, c2, f32::from_bits(mesh_id)],
        });
    }
    if gpu_tris.is_empty() {
        gpu_tris.push(GpuPtTri::zeroed());
        gpu_attrs.push(GpuPtTriAttr::zeroed());
    }

    let mut gpu_nodes: Vec<GpuBvhNode> = active_bvh
        .nodes
        .iter()
        .map(|n| GpuBvhNode {
            min_left: [n.min[0], n.min[1], n.min[2], f32::from_bits(n.left_or_first)],
            max_cnt: [n.max[0], n.max[1], n.max[2], f32::from_bits(n.count)],
        })
        .collect();
    if gpu_nodes.is_empty() {
        gpu_nodes.push(GpuBvhNode::zeroed());
    }

    let nbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt-nodes"),
        contents: bytemuck::cast_slice(&gpu_nodes),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let tbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt-tris"),
        contents: bytemuck::cast_slice(&gpu_tris),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let abuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt-tri-attrs"),
        contents: bytemuck::cast_slice(&gpu_attrs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt-mats"),
        contents: bytemuck::cast_slice(&gpu_mats),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mpbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt-mat-params"),
        contents: bytemuck::cast_slice(&gpu_mat_params),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let msbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt-mesh-stats"),
        contents: bytemuck::cast_slice(&gpu_mesh_stats),
        usage: wgpu::BufferUsages::STORAGE,
    });

    CachedPtScene {
        ir_hash: world.ir_hash.clone(),
        nbuf,
        tbuf,
        abuf,
        mbuf,
        mpbuf,
        msbuf,
        tex_view,
        env_view,
        tex_linear_mask,
        has_envmap,
    }
}

fn build_pathtrace_wgsl(materials: &[MaterialIr]) -> String {
    let mut cases = String::new();
    let mut shadow_cases = String::new();
    for m in materials {
        if !m.wgsl_body.is_empty() {
            let entry = format!("        case {}u: {{\n{}\n        }}\n", m.id, m.wgsl_body);
            cases.push_str(&entry);
            if m.wgsl_body.contains("out.alpha") || m.wgsl_body.contains("out.trans") {
                shadow_cases.push_str(&entry);
            }
        }
    }
    format!("{COMMON_WGSL}\n{PT_WGSL_TEMPLATE}")
        .replace("// MATERIAL_CASES", &cases)
        .replace("// SHADOW_MATERIAL_CASES", &shadow_cases)
}

#[cfg(not(target_arch = "wasm32"))]
use native_post::*;

#[cfg(not(target_arch = "wasm32"))]
mod native_post {
    use super::*;

    pub(super) fn build_deform_wgsl(materials: &[MaterialIr]) -> String {
        let mut deform_cases = String::new();
        for m in materials {
            if !m.deform_wgsl_body.is_empty() {
                deform_cases.push_str(&format!(
                    "        case {}u: {{\n{}\n        }}\n",
                    m.id, m.deform_wgsl_body
                ));
            }
        }
        format!("{COMMON_WGSL}\n{DEFORM_WGSL_TEMPLATE}").replace("// DEFORM_CASES", &deform_cases)
    }

    pub(super) fn readback_vec4(
        dev: &wgpu::Device,
        read_buf: &wgpu::Buffer,
    ) -> Result<Vec<Vec4>, PathTraceError> {
        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        dev.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| PathTraceError::Other(e.to_string()))?
            .map_err(|e| PathTraceError::Other(format!("{e:?}")))?;
        let out = {
            let mapped = slice.get_mapped_range();
            let raw: &[Vec4] = bytemuck::cast_slice(&mapped);
            raw.to_vec()
        };
        read_buf.unmap();
        Ok(out)
    }

    pub(super) fn push_srgb(rgb: &mut Vec<u8>, c: Vec3) {
        let cl = sanitize3(c).clamp(Vec3::ZERO, Vec3::ONE);
        let to_u8 = |v: f32| -> u8 {
            let g = if v > 1e-6 { v.powf(1.0 / 2.2) } else { 0.0 };
            (g.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        rgb.push(to_u8(cl.x));
        rgb.push(to_u8(cl.y));
        rgb.push(to_u8(cl.z));
    }

    pub(super) fn sanitize3(v: Vec3) -> Vec3 {
    Vec3::new(
        if v.x.is_finite() && v.x.abs() < 1e20 { v.x } else { 0.0 },
        if v.y.is_finite() && v.y.abs() < 1e20 { v.y } else { 0.0 },
        if v.z.is_finite() && v.z.abs() < 1e20 { v.z } else { 0.0 },
    )
}

fn luma3(c: Vec3) -> f32 {
    c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn oct_decode(e: Vec2) -> Vec3 {
    let f = e * 2.0 - Vec2::ONE;
    let mut n = Vec3::new(f.x, f.y, 1.0 - f.x.abs() - f.y.abs());
    let t = (-n.z).clamp(0.0, 1.0);
    n.x += if n.x >= 0.0 { -t } else { t };
    n.y += if n.y >= 0.0 { -t } else { t };
    let len = n.length();
    if len > 1e-6 { n / len } else { Vec3::Y }
}

fn hash3_cpu(p: Vec3) -> f32 {
    let mut q = Vec3::new(
        (p.x * 0.1031).fract(),
        (p.y * 0.1030).fract(),
        (p.z * 0.0973).fract(),
    );
    let q_yxz = Vec3::new(q.y, q.x, q.z);
    let d = q.dot(q_yxz + Vec3::splat(33.33));
    q += Vec3::splat(d);
    ((q.x + q.y) * q.z).fract()
}

fn quantize_band(val: f32, bands: f32, soft: f32) -> f32 {
    let n_steps = (bands - 1.0).max(1.0);
    let scaled = val.clamp(0.0, 1.0) * n_steps;
    let idx = scaled.floor();
    let frac = scaled - idx;
    let s = soft.clamp(0.002, 0.48);
    let edge_t = smoothstep(0.5 - s, 0.5 + s, frac);
    ((idx + edge_t) / n_steps).clamp(0.0, 1.0)
}

/// Exact CPU mirror of `common.wgsl::evalResponse` (pre-albedo demodulated response).
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_response_cpu(
    resp: &ResponseIr,
    albedo: Vec3,
    metal: f32,
    e_direct: Vec3,
    e_indirect: Vec3,
    l_spec: Vec3,
    l_emit: Vec3,
    l_trans: Vec3,
    px: Vec2,
) -> Vec3 {
    let alb = sanitize3(albedo).max(Vec3::ZERO);
    let ed = sanitize3(e_direct).max(Vec3::ZERO);
    let ei = sanitize3(e_indirect).max(Vec3::ZERO);
    let ls = sanitize3(l_spec).max(Vec3::ZERO);
    let le = sanitize3(l_emit).max(Vec3::ZERO);
    let lt = sanitize3(l_trans).max(Vec3::ZERO);

    let mode = resp.mode as u32;
    if mode == 0 {
        return alb * (1.0 - metal) * (ed + ei) + ls + le + lt;
    }

    let bands = resp.bands.max(2.0);
    let soft = resp.softness.clamp(0.002, 0.48);
    let spec_band = resp.spec_band.clamp(0.05, 0.99);
    let shadow_tint = sanitize3(Vec3::from_array(resp.shadow_tint)).max(Vec3::ZERO);
    let w_gi = resp.gi_weight.clamp(0.0, 2.0);
    let hatch_scale = resp.hatch_scale.max(2.0);

    let e_tot = ed + ei * w_gi;
    let y = luma3(e_tot);
    let c_e = if y > 1e-5 { e_tot / y.max(1e-5) } else { Vec3::ONE };
    let y_raw = luma3(ed) * 1.85 + luma3(ei * w_gi) * 0.52;
    let y_drive = (y_raw / (0.42 + 0.75 * y_raw)).clamp(0.0, 1.0);

    let eff_soft = if mode == 2 || mode == 6 { soft * 0.5 } else { soft };
    let mut r_val = quantize_band(y_drive, bands, eff_soft);

    if mode == 3 {
        let freq = hatch_scale * 0.045;
        let d1 = (((px.x + px.y) * freq).rem_euclid(1.0) - 0.5).abs();
        let d2 = (((px.x - px.y) * freq).rem_euclid(1.0) - 0.5).abs();
        let d3 = ((px.y * freq * 1.35).rem_euclid(1.0) - 0.5).abs();
        let s1 = smoothstep(0.08, 0.18, d1);
        let s2 = smoothstep(0.08, 0.18, d2);
        let s3 = smoothstep(0.06, 0.15, d3);
        let mut h_mask = 1.0f32;
        if y_drive < 0.72 { h_mask = h_mask.min(0.35 + 0.65 * s1); }
        if y_drive < 0.45 { h_mask = h_mask.min(0.22 + 0.78 * s2); }
        if y_drive < 0.22 { h_mask = h_mask.min(0.12 + 0.88 * s3); }
        r_val = (r_val * (0.25 + 0.75 * h_mask)).clamp(0.0, 1.0);
    }

    if mode == 4 {
        let cell_p = px * (hatch_scale * 0.055);
        let cell_id = cell_p.floor();
        let local = (cell_p - cell_id) - Vec2::splat(0.5);
        let jit = (Vec2::new(
            hash3_cpu(Vec3::new(cell_id.x, cell_id.y, 1.3)),
            hash3_cpu(Vec3::new(cell_id.x, cell_id.y, 7.1)),
        ) - Vec2::splat(0.5))
            * 0.22;
        let dist = (local - jit).length();
        let dot_r = ((1.0 - y_drive) * 0.46).clamp(0.0, 0.46);
        let dot_mask = smoothstep(dot_r - 0.05, dot_r + 0.05, dist);
        r_val = ((0.14 + 0.86 * dot_mask) * (0.30 + 0.70 * r_val)).clamp(0.0, 1.0);
    }

    let y_floor = if mode == 6 { 0.28 } else { 0.20 };
    let e_lit_scale = if mode == 6 { 1.40 } else { 1.28 };
    let e_lo = shadow_tint * y_floor + c_e * 0.12;
    let e_hi = c_e * (y_floor + e_lit_scale * r_val);
    let e_stylized = e_lo.lerp(e_hi, r_val.clamp(0.0, 1.0));

    let sl = luma3(ls);
    let spec_col = if sl > 1e-5 { ls / sl.max(1e-5) } else { Vec3::ZERO };
    let sl_drive = (sl / (sl + 0.55)).clamp(0.0, 1.0);
    let spec_gate = smoothstep(spec_band - soft, spec_band + soft, sl_drive);
    let spec_diel = (ls * 0.18).lerp(spec_col * (0.55 + 0.55 * sl.min(2.2)), spec_gate);
    let m_q = quantize_band((sl / (sl + 0.85)).clamp(0.0, 1.0), bands, soft);
    let spec_metal = (alb * shadow_tint * 0.28).lerp(spec_col * (0.18 + 1.25 * m_q), m_q);
    let l_spec_out = spec_diel.lerp(spec_metal, metal);

    let mut lit_rgb = alb * (1.0 - metal) * e_stylized + l_spec_out + lt;
    if mode == 5 {
        // Hue-preserving luminance posterization on lit reflectance only; emissive `le` stays intact.
        let p_steps = bands.max(2.0);
        let lum = luma3(lit_rgb);
        if lum > 1e-5 {
            let l_n = (lum / (lum + 0.85)).clamp(0.0, 1.0);
            let q_l = (l_n * p_steps + 0.5).floor() / p_steps;
            let target_lum = (q_l * 0.85) / (1.0 - q_l).max(0.12);
            lit_rgb *= target_lum / lum;
        }
    }
    sanitize3(lit_rgb + le)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_ink_edge_cpu(
    resp: &ResponseIr,
    emit_depth: &[Vec4],
    gbuf: &[Vec4],
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    ss_factor: f32,
) -> f32 {
    if resp.ink_width <= 0.01 {
        return 0.0;
    }
    let rad = (resp.ink_width * 0.7 * ss_factor).round().clamp(1.0, 6.0) as isize;
    let depth_tol = resp.ink_depth_tol.max(0.002);
    let cos_norm_tol = resp.ink_normal_tol.to_radians().cos();

    let i0 = y * w + x;
    let z0 = emit_depth[i0].w;
    let g0 = gbuf[i0];
    // (0.5, 0.5, 0.0, 1.0) marks an `ink=0` surface (sky wall, starfield, decal)
    let no_ink0 = g0.z <= 0.002 && g0.w > 0.995;
    if no_ink0 {
        return 0.0;
    }
    let fg0 = g0.z > 0.002;
    let n0 = oct_decode(Vec2::new(g0.x, g0.y));

    let mut max_depth_e = 0.0f32;
    let mut max_norm_e = 0.0f32;
    let mut max_id_e = 0.0f32;
    let mut any_fg = fg0;

    let offs = [
        (-rad, 0), (rad, 0), (0, -rad), (0, rad),
        (-rad, -rad), (rad, -rad), (-rad, rad), (rad, rad),
    ];
    for (k, &(dx, dy)) in offs.iter().enumerate() {
        let qx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
        let qy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
        let iq = qy * w + qx;
        let z1 = emit_depth[iq].w;
        let g1 = gbuf[iq];
        let no_ink1 = g1.z <= 0.002 && g1.w > 0.995;
        let fg1 = g1.z > 0.002;
        if fg1 { any_fg = true; }
        let z_ref = z0.min(z1).max(0.05);
        let dz = (z1 - z0).abs() / z_ref;
        let w_diag = if k >= 4 { 0.72 } else { 1.0 };
        if fg0 && fg1 {
            max_depth_e = max_depth_e.max(smoothstep(depth_tol * 0.65, depth_tol * 1.65, dz) * w_diag);
            let n1 = oct_decode(Vec2::new(g1.x, g1.y));
            let nd = n0.dot(n1);
            if nd < cos_norm_tol {
                let ne = smoothstep(cos_norm_tol + 0.04, cos_norm_tol - 0.14, nd) * w_diag;
                max_norm_e = max_norm_e.max(ne);
            }
            if (g1.z - g0.z).abs() > 0.003 || (g1.w - g0.w).abs() > 0.003 {
                max_id_e = max_id_e.max(0.65 * w_diag);
            }
        } else if fg0 && no_ink1 {
            if z1 > z0 * 1.02 {
                max_depth_e = max_depth_e.max(smoothstep(depth_tol * 0.65, depth_tol * 1.65, dz) * w_diag);
                max_id_e = max_id_e.max(0.95 * w_diag);
            }
        } else if fg0 != fg1 && !no_ink1 {
            max_depth_e = max_depth_e.max(smoothstep(depth_tol * 0.65, depth_tol * 1.65, dz) * w_diag);
            max_id_e = max_id_e.max(0.95 * w_diag);
        }
    }
    if !any_fg {
        return 0.0;
    }
    max_depth_e.max(max_norm_e.max(max_id_e)).clamp(0.0, 1.0)
}

pub(super) fn guided_bilateral_denoise(
    src: &[Vec3],
    emit_depth: &[Vec4],
    gbuf: &[Vec4],
    w: usize,
    h: usize,
) -> Vec<Vec3> {
    let mut cur = src.to_vec();
    let mut nxt = vec![Vec3::ZERO; w * h];
    for step in [1isize, 2isize, 4isize] {
        for y in 0..h {
            for x in 0..w {
                let i0 = y * w + x;
                let g0 = gbuf[i0];
                if g0.z <= 0.002 && g0.w <= 0.002 {
                    nxt[i0] = cur[i0];
                    continue;
                }
                let c0 = cur[i0];
                let z0 = emit_depth[i0].w;
                let n0 = oct_decode(Vec2::new(g0.x, g0.y));
                let mut sum = c0;
                let mut wsum = 1.0f32;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = (x as isize + dx * step).clamp(0, w as isize - 1) as usize;
                        let ny = (y as isize + dy * step).clamp(0, h as isize - 1) as usize;
                        let i1 = ny * w + nx;
                        let g1 = gbuf[i1];
                        if (g1.z - g0.z).abs() > 0.003 || (g1.w - g0.w).abs() > 0.003 {
                            continue;
                        }
                        let z1 = emit_depth[i1].w;
                        let dz = (z1 - z0).abs() / z0.max(0.05);
                        if dz > 0.08 {
                            continue;
                        }
                        let n1 = oct_decode(Vec2::new(g1.x, g1.y));
                        let nd = n0.dot(n1);
                        if nd < 0.85 {
                            continue;
                        }
                        let c1 = cur[i1];
                        let diff = (c1 - c0).length_squared();
                        let weight = (-diff / 0.25).exp() * nd.powi(4) * 0.6;
                        sum += c1 * weight;
                        wsum += weight;
                    }
                }
                nxt[i0] = sum / wsum;
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
    }
    cur
}

pub(super) fn bilateral_denoise(src: &[Vec3], w: usize, h: usize) -> Vec<Vec3> {
    let mut out = vec![Vec3::ZERO; w * h];
    for y in 0..h {
        for x in 0..w {
            let c0 = src[y * w + x];
            let l0 = luma3(c0).max(0.0);
            let sigma2 = 0.004 + 0.018 * l0 * l0;
            let mut sum = c0;
            let mut wsum = 1.0f32;
            for dy in -1..=1isize {
                for dx in -1..=1isize {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    let c1 = src[ny * w + nx];
                    let diff = (c1 - c0).length_squared();
                    let spatial = if dx != 0 && dy != 0 { 0.25 } else { 0.40 };
                    let weight = (-diff / sigma2).exp() * spatial;
                    sum += c1 * weight;
                    wsum += weight;
                }
            }
            out[y * w + x] = sum / wsum;
        }
    }
    out
}

pub(super) fn agx_tonemap(x: Vec3) -> Vec3 {
    let c = sanitize3(x).max(Vec3::ZERO);
    let m0 = Vec3::new(0.84247906, 0.07843360, 0.07922375);
    let m1 = Vec3::new(0.04232824, 0.87846864, 0.07916613);
    let m2 = Vec3::new(0.04237565, 0.07843360, 0.87914297);
    let v = Vec3::new(m0.dot(c), m1.dot(c), m2.dot(c));
    let vc = v.max(Vec3::splat(1e-5));
    let lv = Vec3::new(
        ((vc.x.log2() + 12.47393) / 16.5).clamp(0.0, 1.0),
        ((vc.y.log2() + 12.47393) / 16.5).clamp(0.0, 1.0),
        ((vc.z.log2() + 12.47393) / 16.5).clamp(0.0, 1.0),
    );
    let v2 = lv * lv;
    let v4 = v2 * v2;
    let sig = 15.5 * v4 * v2 - 40.14 * v4 * lv + 31.96 * v4 - 6.868 * v2 * lv
        + 0.4298 * v2
        + 0.1191 * lv
        - Vec3::splat(0.00232);
    let i0 = Vec3::new(1.19687900, -0.09802088, -0.09902974);
    let i1 = Vec3::new(-0.05289685, 1.15190313, -0.09896118);
    let i2 = Vec3::new(-0.05297163, -0.09804345, 1.15107367);
    Vec3::new(i0.dot(sig), i1.dot(sig), i2.dot(sig)).clamp(Vec3::ZERO, Vec3::ONE)
}
}

