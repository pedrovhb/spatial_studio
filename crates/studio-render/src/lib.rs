//! Native offscreen WebGPU PBR rasterizer with persistent GPU device, pipeline cache,
//! 2D texture array upload, sun + dual-paraboloid local shadow maps, diagnostic modes,
//! 2x2 turnaround sheets, and fast multi-frame turntable/animation bursts.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use image::{ImageBuffer, Rgb, RgbImage};
use std::collections::HashMap;
use std::time::Instant;
use studio_geom::Vertex;
use studio_ir::{CompiledWorld, LightIr, MaterialIr, View};
use wgpu::util::DeviceExt;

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
}

impl RenderMode {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "lit" | "pbr" => Some(Self::Lit),
            "clay" => Some(Self::Clay),
            "wire" | "wireframe" => Some(Self::Wire),
            "albedo" => Some(Self::GbufAlbedo),
            "rough" | "roughness" => Some(Self::GbufRough),
            "normal" | "normals" => Some(Self::GbufNormal),
            "ao" => Some(Self::GbufAo),
            "curv" | "curvature" => Some(Self::GbufCurv),
            "depth" => Some(Self::GbufDepth),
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
struct GpuMaterial {
    base_rough: [f32; 4],
    metal_emit_alpha_coat: [f32; 4],
    coat_trans_ior_sss: [f32; 4],
    bump_cut_tex_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuFrame {
    camera: [[f32; 4]; 4],
    sun_shadow: [[f32; 4]; 4],
    eye: [f32; 4],
    sun_dir_strength: [f32; 4],
    sun_color_ambient: [f32; 4],
    sky_fog: [f32; 4],
    cut_lights: [f32; 4],
    cut_min: [f32; 4],
    lens: [f32; 4],
    time_params: [f32; 4],
    lights: [GpuLight; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuInstance {
    m0: [f32; 4],
    m1: [f32; 4],
    m2: [f32; 4],
    mat_meta: [u32; 4],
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
    tex_view: wgpu::TextureView,
    batches: Vec<DrawBatch>,
}

struct PipelineSet {
    sun_shadow: wgpu::RenderPipeline,
    local_shadow: wgpu::RenderPipeline,
    opaque: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
    finish: wgpu::RenderPipeline,
    bgl_shadow: wgpu::BindGroupLayout,
    bgl_scene: wgpu::BindGroupLayout,
    bgl_finish: wgpu::BindGroupLayout,
    bgl_local_shadow: wgpu::BindGroupLayout,
}

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
}

impl GpuContext {
    pub fn new() -> Result<Self> {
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
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("spatial-studio-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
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
}

pub struct WgpuRenderer {
    pub ctx: GpuContext,
    width: u32,
    height: u32,
    sun_shadow_tex: wgpu::Texture,
    local_shadow_tex: wgpu::Texture,
    shadow_sampler: wgpu::Sampler,
    tex_sampler: wgpu::Sampler,
    depth_tex: wgpu::Texture,
    msaa_color: wgpu::Texture,
    hdr_tex: wgpu::Texture,
    out_tex: wgpu::Texture,
    pipelines: HashMap<String, PipelineSet>,
    packed: Option<PackedScene>,
}

impl WgpuRenderer {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let ctx = GpuContext::new()?;
        Self::with_context(ctx, width, height)
    }

    pub fn with_context(ctx: GpuContext, width: u32, height: u32) -> Result<Self> {
        let dev = &ctx.device;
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
        let (depth_tex, msaa_color, hdr_tex, out_tex) = create_targets(dev, width, height);
        Ok(Self {
            ctx,
            width,
            height,
            sun_shadow_tex,
            local_shadow_tex,
            shadow_sampler,
            tex_sampler,
            depth_tex,
            msaa_color,
            hdr_tex,
            out_tex,
            pipelines: HashMap::new(),
            packed: None,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;
        let (d, m, h, o) = create_targets(&self.ctx.device, width, height);
        self.depth_tex = d;
        self.msaa_color = m;
        self.hdr_tex = h;
        self.out_tex = o;
    }

    /// Render a single frame from `world` + `view` + `mode`, returning `(RgbImage, elapsed_ms)`.
    pub fn render(
        &mut self,
        world: &CompiledWorld,
        view: View,
        cuts: (Vec3, Vec3),
        mode: RenderMode,
    ) -> Result<(RgbImage, f64)> {
        let (cut_min, cut_max) = cuts;
        let t0 = Instant::now();
        let shader_hash = world.shader_hash();
        if !self.pipelines.contains_key(&shader_hash) {
            if self.pipelines.len() >= 8 {
                self.pipelines.clear();
            }
            let pset = build_pipelines(&self.ctx.device, &world.materials);
            self.pipelines.insert(shader_hash.clone(), pset);
        }

        if self.packed.as_ref().map(|p| p.ir_hash.as_str()) != Some(world.ir_hash.as_str()) {
            self.packed = Some(pack_scene(&self.ctx.device, &self.ctx.queue, world));
        }

        let pipes = &self.pipelines[&shader_hash];
        let packed = self.packed.as_ref().unwrap();
        let dev = &self.ctx.device;

        let aspect = self.width as f32 / self.height as f32;
        let sun_dir = Vec3::from(world.sky.sun_dir).normalize_or_zero();
        let sun_view = View::ortho(world.bounds, sun_dir, 1.08);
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

        let mut gpu_lights = [GpuLight::zeroed(); 32];
        for (i, l) in world.lights.iter().take(32).enumerate() {
            let slot = light_slot.get(&i).copied().unwrap_or(-1) as f32;
            gpu_lights[i] = GpuLight {
                position_radius: [l.position[0], l.position[1], l.position[2], l.radius],
                color_power: [l.color[0], l.color[1], l.color[2], l.power],
                shadow_meta: [slot, l.radius, 0.005, 0.0],
            };
        }

        let tan_half_fov = if view.fov > 0.0 {
            (view.fov.to_radians() * 0.5).tan()
        } else {
            0.0
        };
        let frame_uniform = GpuFrame {
            camera: view.matrix(aspect).to_cols_array_2d(),
            sun_shadow: sun_mat.to_cols_array_2d(),
            eye: [view.eye.x, view.eye.y, view.eye.z, if world.sky.studio_ibl { 1.0 } else { 0.0 }],
            sun_dir_strength: [sun_dir.x, sun_dir.y, sun_dir.z, world.sky.sun_strength],
            sun_color_ambient: [
                world.sky.sun_color[0],
                world.sky.sun_color[1],
                world.sky.sun_color[2],
                world.sky.ambient,
            ],
            sky_fog: [world.sky.color[0], world.sky.color[1], world.sky.color[2], world.sky.fog],
            cut_lights: [cut_max.x, cut_max.y, cut_max.z, world.lights.len().min(32) as f32],
            cut_min: [cut_min.x, cut_min.y, cut_min.z, 0.0],
            lens: [view.near, view.far, view.span, tan_half_fov],
            time_params: [world.time, mode as u32 as f32, self.width as f32, self.height as f32],
            lights: gpu_lights,
        };
        let frame_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("frame-uniform"),
            contents: bytemuck::bytes_of(&frame_uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let sun_view_tex = self.sun_shadow_tex.create_view(&Default::default());
        let local_view_tex = self.local_shadow_tex.create_view(&Default::default());
        let hdr_view = self.hdr_tex.create_view(&Default::default());
        let depth_view = self.depth_tex.create_view(&Default::default());
        let msaa_view = self.msaa_color.create_view(&Default::default());
        let out_view = self.out_tex.create_view(&Default::default());

        let bg_shadow = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow-bg"),
            layout: &pipes.bgl_shadow,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
            ],
        });

        let bg_scene = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene-bg"),
            layout: &pipes.bgl_scene,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: packed.mat_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&sun_view_tex) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&local_view_tex) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&packed.tex_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.tex_sampler) },
            ],
        });

        let bg_finish = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("finish-bg"),
            layout: &pipes.bgl_finish,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&depth_view) },
            ],
        });

        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("studio-frame"),
        });

        // 1. Directional Sun Shadow Pass
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sun-shadow-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &sun_view_tex,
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
                    view: &local_view_tex,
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

        // 3. Main HDR MSAA PBR Pass (Opaque + Sorted Transparent/Transmissive)
        {
            let clear = if mode == RenderMode::Clay || mode == RenderMode::Wire {
                wgpu::Color { r: 0.14, g: 0.15, b: 0.17, a: 1.0 }
            } else {
                wgpu::Color {
                    r: world.sky.color[0] as f64,
                    g: world.sky.color[1] as f64,
                    b: world.sky.color[2] as f64,
                    a: 1.0,
                }
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pbr-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &msaa_view,
                    resolve_target: Some(&hdr_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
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

        // 4. Fullscreen Post-Process (GTAO + Bloom + AgX Tone Mapping)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("finish-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&pipes.finish);
            pass.set_bind_group(0, &bg_finish, &[]);
            pass.draw(0..3, 0..1);
        }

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
    pub fn render_sheet(
        &mut self,
        world: &CompiledWorld,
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
            View::ortho(world.bounds, View::direction(0.0, 0.0), 1.15),    // Front (+Z)
            View::ortho(world.bounds, View::direction(90.0, 0.0), 1.15),   // Right (+X)
            View::ortho(world.bounds, View::direction(0.0, 89.5), 1.15),   // Top (+Y)
            View::ortho(world.bounds, View::direction(35.0, 22.0), 1.15),  // 3/4 Hero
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
            let v = View::ortho(world.bounds, View::direction(az, elevation_deg), 1.15);
            let (img, _) = self.render(world, v, cuts, mode)?;
            out.push(img);
        }
        Ok((out, t0.elapsed().as_secs_f64() * 1000.0))
    }
}

fn align_256(n: u32) -> u32 {
    (n + 255) & !255
}

fn create_targets(
    dev: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::Texture, wgpu::Texture, wgpu::Texture) {
    let size = wgpu::Extent3d {
        width,
        height,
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
    (depth, msaa, hdr, out)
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
            gpu_instances.push(encode_instance(inst.matrix, inst.material_id, ii as u32));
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
        let inst_start = gpu_instances.len() as u32;
        gpu_instances.push(encode_instance(inst.matrix, inst.material_id, ii as u32));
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

    let gpu_mats: Vec<GpuMaterial> = world
        .materials
        .iter()
        .map(|m| GpuMaterial {
            base_rough: [m.base_color[0], m.base_color[1], m.base_color[2], m.rough],
            metal_emit_alpha_coat: [m.metal, m.emit, m.alpha, m.coat],
            coat_trans_ior_sss: [m.coat_rough, m.trans, m.ior, m.sss],
            bump_cut_tex_pad: [m.bump_scale, m.alpha_cut, if m.wgsl_body.is_empty() { 0.0 } else { 1.0 }, 0.0],
        })
        .collect();

    // Pack 2D textures into a uniform 2D texture array (resampling to common max width/height up to 1024)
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
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (layer, tex) in world.textures.iter().enumerate() {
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

    PackedScene {
        ir_hash: world.ir_hash.clone(),
        vbuf,
        ibuf,
        inst_buf,
        mat_buf,
        tex_view,
        batches,
    }
}

fn encode_instance(mat: Mat4, mat_id: u32, inst_id: u32) -> GpuInstance {
    // Store columns of 3x3 + translation in w of m0/m1/m2 (matching `instWorld` in WGSL)
    let c0 = mat.x_axis;
    let c1 = mat.y_axis;
    let c2 = mat.z_axis;
    let t = mat.w_axis;
    GpuInstance {
        m0: [c0.x, c0.y, c0.z, t.x],
        m1: [c1.x, c1.y, c1.z, t.y],
        m2: [c2.x, c2.y, c2.z, t.z],
        mat_meta: [mat_id, inst_id, 0, 0],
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
    let wgsl_src = SHADER_TEMPLATE
        .replace("// MATERIAL_CASES", &cases)
        .replace("// DEFORM_CASES", &deform_cases);
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("studio-pbr-wgsl"),
        source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
    });

    let bgl_shadow = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("shadow-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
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
                visibility: wgpu::ShaderStages::FRAGMENT,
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
        ],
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
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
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
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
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

    let finish = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("finish"),
        layout: Some(&layout_finish),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vsFullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fsFinish"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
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
    });

    PipelineSet {
        sun_shadow,
        local_shadow,
        opaque,
        glass,
        finish,
        bgl_shadow,
        bgl_scene,
        bgl_finish,
        bgl_local_shadow,
    }
}
