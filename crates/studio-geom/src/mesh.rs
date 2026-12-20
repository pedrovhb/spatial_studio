use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;

use crate::bvh::{Aabb, Bvh};
use crate::{GeomError, Result};

/// GPU-ready vertex layout (40 bytes): position, normal, UV, baked ambient occlusion, and curvature.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub ao: f32,
    pub curv: f32,
}

impl Vertex {
    pub fn new(pos: Vec3, normal: Vec3, uv: Vec2) -> Self {
        Self {
            pos: pos.to_array(),
            normal: normal.normalize_or_zero().to_array(),
            uv: uv.to_array(),
            ao: 1.0,
            curv: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub bounds: Aabb,
}

impl Mesh {
    pub fn new(vertices: Vec<Vertex>, indices: Vec<u32>) -> Result<Self> {
        if vertices.is_empty() || indices.is_empty() || indices.len() % 3 != 0 {
            return Err(GeomError::Invalid("empty or malformed triangle mesh".into()));
        }
        let mut bounds = Aabb::empty();
        for v in &vertices {
            let p = Vec3::from(v.pos);
            if !p.is_finite() {
                return Err(GeomError::Invalid("non-finite vertex coordinate".into()));
            }
            bounds.expand_point(p);
        }
        Ok(Self {
            vertices,
            indices,
            bounds,
        })
    }

    pub fn tri_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn transform(&self, mat: Mat4) -> Self {
        let normal_mat = mat.inverse().transpose();
        let mut bounds = Aabb::empty();
        let vertices = self
            .vertices
            .iter()
            .map(|v| {
                let p = mat.transform_point3(Vec3::from(v.pos));
                let n = normal_mat
                    .transform_vector3(Vec3::from(v.normal))
                    .normalize_or_zero();
                bounds.expand_point(p);
                Vertex {
                    pos: p.to_array(),
                    normal: n.to_array(),
                    uv: v.uv,
                    ao: v.ao,
                    curv: v.curv,
                }
            })
            .collect();
        let mut indices = self.indices.clone();
        if mat.determinant() < 0.0 {
            for tri in indices.chunks_exact_mut(3) {
                tri.swap(1, 2);
            }
        }
        Self {
            vertices,
            indices,
            bounds,
        }
    }

    /// Recompute smooth or sharp-split vertex normals given a crease threshold in degrees.
    pub fn with_split_normals(&self, sharp_deg: f32) -> Result<Self> {
        let cos_thresh = sharp_deg.clamp(0.0, 180.0).to_radians().cos();
        let tri_count = self.tri_count();
        let mut face_normals = Vec::with_capacity(tri_count);
        for tri in self.indices.chunks_exact(3) {
            let a = Vec3::from(self.vertices[tri[0] as usize].pos);
            let b = Vec3::from(self.vertices[tri[1] as usize].pos);
            let c = Vec3::from(self.vertices[tri[2] as usize].pos);
            face_normals.push((b - a).cross(c - a).normalize_or_zero());
        }

        // Quantize positions so coincident vertices across seams share smoothing groups when below crease angle.
        let mut pos_to_tris: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for (ti, tri) in self.indices.chunks_exact(3).enumerate() {
            for &vi in tri {
                let p = self.vertices[vi as usize].pos;
                let key = [
                    (p[0] * 100_000.0).round() as i64,
                    (p[1] * 100_000.0).round() as i64,
                    (p[2] * 100_000.0).round() as i64,
                ];
                pos_to_tris.entry(key).or_default().push(ti);
            }
        }

        let mut new_verts = Vec::with_capacity(self.indices.len());
        let mut new_indices = Vec::with_capacity(self.indices.len());
        for (ti, tri) in self.indices.chunks_exact(3).enumerate() {
            let fn0 = face_normals[ti];
            for &vi in tri {
                let mut v = self.vertices[vi as usize];
                let key = [
                    (v.pos[0] * 100_000.0).round() as i64,
                    (v.pos[1] * 100_000.0).round() as i64,
                    (v.pos[2] * 100_000.0).round() as i64,
                ];
                let mut accum = Vec3::ZERO;
                if let Some(neighbors) = pos_to_tris.get(&key) {
                    for &nt in neighbors {
                        let fn1 = face_normals[nt];
                        if fn0.dot(fn1) >= cos_thresh {
                            accum += fn1;
                        }
                    }
                }
                v.normal = if accum.length_squared() > 1e-12 {
                    accum.normalize().to_array()
                } else {
                    fn0.to_array()
                };
                new_indices.push(new_verts.len() as u32);
                new_verts.push(v);
            }
        }
        Self::new(new_verts, new_indices)
    }

    /// Merge multiple meshes into a single mesh.
    pub fn merge(meshes: &[Mesh]) -> Result<Self> {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for m in meshes {
            let base = vertices.len() as u32;
            vertices.extend_from_slice(&m.vertices);
            indices.extend(m.indices.iter().map(|&i| i + base));
        }
        Self::new(vertices, indices)
    }

    /// Subdivide each triangle edge into `n` parts (used before `warp`).
    pub fn refine(&self, n: usize) -> Result<Self> {
        if n <= 1 {
            return Ok(self.clone());
        }
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let nf = n as f32;
        for tri in self.indices.chunks_exact(3) {
            let va = self.vertices[tri[0] as usize];
            let vb = self.vertices[tri[1] as usize];
            let vc = self.vertices[tri[2] as usize];
            let pa = Vec3::from(va.pos);
            let pb = Vec3::from(vb.pos);
            let pc = Vec3::from(vc.pos);
            let uva = Vec2::from(va.uv);
            let uvb = Vec2::from(vb.uv);
            let uvc = Vec2::from(vc.uv);

            let mut grid: Vec<Vec<u32>> = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let mut row = Vec::with_capacity(n - i + 1);
                for j in 0..=(n - i) {
                    let u = i as f32 / nf;
                    let v = j as f32 / nf;
                    let w = 1.0 - u - v;
                    let p = pa * w + pb * u + pc * v;
                    let uv = uva * w + uvb * u + uvc * v;
                    let idx = vertices.len() as u32;
                    vertices.push(Vertex::new(p, Vec3::Y, uv));
                    row.push(idx);
                }
                grid.push(row);
            }
            for i in 0..n {
                for j in 0..(n - i) {
                    let a = grid[i][j];
                    let b = grid[i + 1][j];
                    let c = grid[i][j + 1];
                    indices.extend_from_slice(&[a, b, c]);
                    if j + 1 < n - i {
                        let d = grid[i + 1][j + 1];
                        indices.extend_from_slice(&[b, d, c]);
                    }
                }
            }
        }
        Self::new(vertices, indices)?.with_split_normals(50.0)
    }

    pub fn byte_size(&self) -> usize {
        self.vertices.len() * std::mem::size_of::<Vertex>() + self.indices.len() * 4
    }
}

/// Bake per-vertex discrete mean curvature (`curv` in [-1, 1], positive on convex edges, negative in cavities)
/// and short-range raytraced ambient occlusion (`ao` in [0, 1]) in parallel.
pub fn bake_ao_and_curvature(mesh: &mut Mesh, ao_rays: usize) {
    let n_verts = mesh.vertices.len();
    if n_verts == 0 {
        return;
    }

    // 1. Build welded spatial adjacency so sharp-split vertices still see true geometric neighbors for curvature.
    let mut key_to_group: HashMap<[i64; 3], usize> = HashMap::new();
    let mut v_group = vec![0usize; n_verts];
    let mut group_pos: Vec<Vec3> = Vec::new();
    let mut group_norm: Vec<Vec3> = Vec::new();
    for (i, v) in mesh.vertices.iter().enumerate() {
        let key = [
            (v.pos[0] * 50_000.0).round() as i64,
            (v.pos[1] * 50_000.0).round() as i64,
            (v.pos[2] * 50_000.0).round() as i64,
        ];
        let g = *key_to_group.entry(key).or_insert_with(|| {
            let idx = group_pos.len();
            group_pos.push(Vec3::from(v.pos));
            group_norm.push(Vec3::ZERO);
            idx
        });
        v_group[i] = g;
        group_norm[g] += Vec3::from(v.normal);
    }
    for n in &mut group_norm {
        *n = n.normalize_or_zero();
    }

    let n_groups = group_pos.len();
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
    for tri in mesh.indices.chunks_exact(3) {
        let g = [
            v_group[tri[0] as usize],
            v_group[tri[1] as usize],
            v_group[tri[2] as usize],
        ];
        for k in 0..3 {
            let a = g[k];
            let b = g[(k + 1) % 3];
            if a != b {
                neighbors[a].push(b);
                neighbors[b].push(a);
            }
        }
    }

    let diag = mesh.bounds.extent().length().max(1e-4);
    let group_curv: Vec<f32> = (0..n_groups)
        .into_par_iter()
        .map(|g| {
            let nbrs = &neighbors[g];
            if nbrs.is_empty() {
                return 0.0;
            }
            let p = group_pos[g];
            let n = group_norm[g];
            let mut sum = 0.0f32;
            for &nb in nbrs {
                let d = group_pos[nb] - p;
                let len = d.length();
                if len > 1e-6 {
                    // Positive when neighbors bend behind the tangent plane (convex edge).
                    sum += (-d.dot(n)) / len;
                }
            }
            let raw = (sum / nbrs.len() as f32) * 2.5;
            raw.clamp(-1.0, 1.0)
        })
        .collect();

    // 2. Raytraced short-range vertex AO using our SAH BVH.
    let ao_radius = (diag * 0.25).clamp(0.02, 1.5);
    let eps = (diag * 1e-4).clamp(1e-5, 1e-3);
    let group_ao: Vec<f32> = if ao_rays > 0 && mesh.tri_count() <= 120_000 {
        let bvh = Bvh::build_from_mesh(mesh);
        (0..n_groups)
            .into_par_iter()
            .map(|g| {
                let p = group_pos[g];
                let n = group_norm[g];
                if n.length_squared() < 1e-6 {
                    return 1.0;
                }
                let up = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
                let t1 = up.cross(n).normalize();
                let t2 = n.cross(t1);
                let mut occluded = 0.0f32;
                let golden = 2.399_963_2_f32;
                let seed_rot = ((g as f32) * 1.618_034).fract() * std::f32::consts::TAU;
                for k in 0..ao_rays {
                    let frac = (k as f32 + 0.5) / ao_rays as f32;
                    let r = frac.sqrt();
                    let theta = k as f32 * golden + seed_rot;
                    let lx = r * theta.cos();
                    let ly = r * theta.sin();
                    let lz = (1.0 - frac).max(0.0).sqrt();
                    let dir = (t1 * lx + t2 * ly + n * lz).normalize();
                    if let Some(hit) = bvh.intersect_ray(p + n * eps, dir, ao_radius) {
                        let w = 1.0 - (hit.t / ao_radius).clamp(0.0, 1.0);
                        occluded += w;
                    }
                }
                (1.0 - (occluded / ao_rays as f32) * 0.9).clamp(0.15, 1.0)
            })
            .collect()
    } else {
        vec![1.0; n_groups]
    };

    for (i, v) in mesh.vertices.iter_mut().enumerate() {
        let g = v_group[i];
        v.curv = group_curv[g];
        v.ao = group_ao[g];
    }
}
