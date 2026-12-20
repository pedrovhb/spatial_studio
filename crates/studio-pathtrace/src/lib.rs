//! Native WGSL Compute BVH Path Tracer + edge-stopping bilateral denoiser + AgX tone mapping.

use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};
use image::{ImageBuffer, Rgb, RgbImage};
use std::time::Instant;
use studio_ir::{query::camera_axes, CompiledWorld, SpaceIndex, View};
use studio_render::GpuContext;
use wgpu::util::DeviceExt;

const PT_WGSL: &str = include_str!("pathtrace.wgsl");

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
    e1_pad: [f32; 4],
    e2_pad: [f32; 4],
    n0_pad: [f32; 4],
    n1_pad: [f32; 4],
    n2_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPtMat {
    albedo_rough: [f32; 4],
    metal_emit_trans_ior: [f32; 4],
    coat_sss_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPtLight {
    pos_radius: [f32; 4],
    col_power: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPtParams {
    eye: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_back: [f32; 4],
    sun_dir_str: [f32; 4],
    sun_col_amb: [f32; 4],
    sky_studio: [f32; 4],
    dims_spp_bounces: [u32; 4],
    lens_lights: [f32; 4],
    lights: [GpuPtLight; 16],
}

pub struct PathTracer {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

impl PathTracer {
    pub fn new(ctx: &GpuContext) -> Self {
        let dev = &ctx.device;
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pathtrace-wgsl"),
            source: wgpu::ShaderSource::Wgsl(PT_WGSL.into()),
        });
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pt-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pt-compute"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline, bgl }
    }

    /// Path-trace `world` at `(width, height)` with `spp` samples per pixel and `bounces` max depth.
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
        let t0 = Instant::now();
        let dev = &ctx.device;

        // Reorder triangles in BVH prim_indices order so leaves index contiguously!
        let mut gpu_tris = Vec::with_capacity(space.bvh.prim_indices.len());
        for &pi in &space.bvh.prim_indices {
            let t = space.bvh.tris[pi as usize];
            let mat_id = world.instances[t.item_index as usize].material_id;
            let e1 = t.v1 - t.v0;
            let e2 = t.v2 - t.v0;
            gpu_tris.push(GpuPtTri {
                v0_mat: [t.v0.x, t.v0.y, t.v0.z, f32::from_bits(mat_id)],
                e1_pad: [e1.x, e1.y, e1.z, 0.0],
                e2_pad: [e2.x, e2.y, e2.z, 0.0],
                n0_pad: [t.n0.x, t.n0.y, t.n0.z, 0.0],
                n1_pad: [t.n1.x, t.n1.y, t.n1.z, 0.0],
                n2_pad: [t.n2.x, t.n2.y, t.n2.z, 0.0],
            });
        }
        let gpu_nodes: Vec<GpuBvhNode> = space
            .bvh
            .nodes
            .iter()
            .map(|n| GpuBvhNode {
                min_left: [n.min[0], n.min[1], n.min[2], f32::from_bits(n.left_or_first)],
                max_cnt: [n.max[0], n.max[1], n.max[2], f32::from_bits(n.count)],
            })
            .collect();
        let gpu_mats: Vec<GpuPtMat> = world
            .materials
            .iter()
            .map(|m| GpuPtMat {
                albedo_rough: [m.base_color[0], m.base_color[1], m.base_color[2], m.rough],
                metal_emit_trans_ior: [m.metal, m.emit, m.trans, m.ior],
                coat_sss_pad: [m.coat, m.sss, 0.0, 0.0],
            })
            .collect();

        let (right, up, back) = camera_axes(view.eye - view.target);
        let tan_half_fov = if view.fov > 0.0 {
            (view.fov.to_radians() * 0.5).tan()
        } else {
            0.0
        };
        let mut gpu_lights = [GpuPtLight::zeroed(); 16];
        for (i, l) in world.lights.iter().take(16).enumerate() {
            gpu_lights[i] = GpuPtLight {
                pos_radius: [l.position[0], l.position[1], l.position[2], l.radius],
                col_power: [l.color[0], l.color[1], l.color[2], l.power],
            };
        }
        let params = GpuPtParams {
            eye: [view.eye.x, view.eye.y, view.eye.z, 0.0],
            cam_right: [right.x, right.y, right.z, 0.0],
            cam_up: [up.x, up.y, up.z, 0.0],
            cam_back: [back.x, back.y, back.z, 0.0],
            sun_dir_str: [
                world.sky.sun_dir[0],
                world.sky.sun_dir[1],
                world.sky.sun_dir[2],
                world.sky.sun_strength,
            ],
            sun_col_amb: [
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
            dims_spp_bounces: [width, height, spp.clamp(1, 256), bounces.clamp(1, 8)],
            lens_lights: [
                tan_half_fov,
                view.span,
                width as f32 / height as f32,
                world.lights.len().min(16) as f32,
            ],
            lights: gpu_lights,
        };

        let pbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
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
        let mbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt-mats"),
            contents: bytemuck::cast_slice(&gpu_mats),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (width * height * 16) as u64;
        let accum_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt-accum"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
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
                wgpu::BindGroupEntry { binding: 3, resource: mbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: accum_buf.as_entire_binding() },
            ],
        });

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pt-enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pt-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
        }
        enc.copy_buffer_to_buffer(&accum_buf, 0, &read_buf, 0, out_bytes);
        ctx.queue.submit(Some(enc.finish()));

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        dev.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| PathTraceError::Other(e.to_string()))?
            .map_err(|e| PathTraceError::Other(format!("{e:?}")))?;

        let hdr: Vec<Vec3> = {
            let mapped = slice.get_mapped_range();
            let raw: &[Vec4] = bytemuck::cast_slice(&mapped);
            raw.iter().map(|v| v.truncate()).collect()
        };
        read_buf.unmap();

        // Fast edge-stopping bilateral denoiser (2 iterations) + AgX tone mapping
        let denoised = bilateral_denoise(&hdr, width as usize, height as usize);
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for c in denoised {
            let mapped = agx_tonemap(c);
            rgb.push((mapped.x.powf(1.0 / 2.2).clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb.push((mapped.y.powf(1.0 / 2.2).clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb.push((mapped.z.powf(1.0 / 2.2).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        let img = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb)
            .ok_or_else(|| PathTraceError::Other("failed to construct RgbImage".into()))?;
        Ok((img, t0.elapsed().as_secs_f64() * 1000.0))
    }
}

fn bilateral_denoise(src: &[Vec3], w: usize, h: usize) -> Vec<Vec3> {
    let mut cur = src.to_vec();
    let mut nxt = vec![Vec3::ZERO; w * h];
    for step in [1isize, 2isize] {
        for y in 0..h {
            for x in 0..w {
                let c0 = cur[y * w + x];
                let mut sum = c0;
                let mut wsum = 1.0f32;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = (x as isize + dx * step).clamp(0, w as isize - 1) as usize;
                        let ny = (y as isize + dy * step).clamp(0, h as isize - 1) as usize;
                        let c1 = cur[ny * w + nx];
                        let diff = (c1 - c0).length_squared();
                        let weight = (-diff / 0.12).exp() * 0.5;
                        sum += c1 * weight;
                        wsum += weight;
                    }
                }
                nxt[y * w + x] = sum / wsum;
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
    }
    cur
}

fn agx_tonemap(x: Vec3) -> Vec3 {
    let c = x.max(Vec3::ZERO);
    // Clean filmic AgX curve matching studio.wgsl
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
