use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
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

/// Topological solid provenance tag carried by every realized `Mesh` so the verifier can
/// safely gate Generalized Winding Number (GWN) containment and thin-shell nudging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SolidProvenance {
    /// Watertight orientable solid: valid for exact GWN inside/outside containment.
    ClosedSolid,
    /// Closed solid with thin wall (e.g. `shell`, `band`, `cutout_mesh`): GWN valid with
    /// local-thickness-capped inward nudge.
    ThinShell,
    /// Zero-thickness open surface (`decal`, bare `surface`, `subd_loft cap=0`, `drape`):
    /// triangle-triangle intersection only, NEVER GWN containment.
    OpenSheet,
    /// Arbitrary `subd` / `warp` / merged mesh checked via position-welded boundary audit.
    #[default]
    UnverifiedMesh,
}

/// Per-mesh area-weighted 5th/95th percentile normalization statistics for shader `edge` & `cavity`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Default, Serialize, Deserialize)]
pub struct MeshSurfaceStats {
    pub curv_p05: f32,
    /// `0.0` if flat/smooth; else `presence / max(p95 - p05, 0.08)`.
    pub curv_inv_span: f32,
    pub cav_p05: f32,
    /// `0.0` if unoccluded; `-1.0` sentinel if high-poly AO was skipped; else `presence / max(p95 - p05, 0.15)`.
    pub cav_inv_span: f32,
}

impl MeshSurfaceStats {
    /// Evaluate normalized `edge` signal in `[0, 1]` for a vertex's raw curvature.
    #[inline]
    pub fn normalized_edge(&self, raw_curv: f32) -> f32 {
        if self.curv_inv_span <= 0.0 {
            0.0
        } else {
            ((raw_curv.max(0.0) - self.curv_p05) * self.curv_inv_span).clamp(0.0, 1.0)
        }
    }

    /// Evaluate normalized `cavity` signal in `[0, 1]` for a vertex's AO and raw curvature.
    #[inline]
    pub fn normalized_cavity(&self, ao: f32, raw_curv: f32) -> f32 {
        if self.cav_inv_span < 0.0 {
            ((-raw_curv) * 2.0).clamp(0.0, 1.0) * 0.5
        } else if self.cav_inv_span == 0.0 {
            0.0
        } else {
            (((1.0 - ao).clamp(0.0, 1.0) - self.cav_p05) * self.cav_inv_span).clamp(0.0, 1.0)
        }
    }
}

#[inline]
fn canonical_f32_bits(x: f32) -> [u8; 4] {
    let v = if x == 0.0 { 0.0f32 } else { x };
    v.to_bits().to_le_bytes()
}

/// Deterministic `blake3` content hash over vertex positions, normals, UVs, and triangle indices.
pub fn compute_mesh_content_hash(vertices: &[Vertex], indices: &[u32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(vertices.len() as u64).to_le_bytes());
    hasher.update(&(indices.len() as u64).to_le_bytes());
    for v in vertices {
        for c in v.pos {
            hasher.update(&canonical_f32_bits(c));
        }
        for c in v.normal {
            hasher.update(&canonical_f32_bits(c));
        }
        for c in v.uv {
            hasher.update(&canonical_f32_bits(c));
        }
    }
    for &idx in indices {
        hasher.update(&idx.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

#[derive(Debug, Clone)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub bounds: Aabb,
    pub content_hash: [u8; 32],
    pub provenance: SolidProvenance,
    pub surface_stats: MeshSurfaceStats,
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
        let content_hash = compute_mesh_content_hash(&vertices, &indices);
        Ok(Self {
            vertices,
            indices,
            bounds,
            content_hash,
            provenance: SolidProvenance::UnverifiedMesh,
            surface_stats: MeshSurfaceStats::default(),
        })
    }

    pub fn with_provenance(mut self, provenance: SolidProvenance) -> Self {
        self.provenance = provenance;
        self
    }

    pub fn recompute_content_hash(&mut self) {
        self.content_hash = compute_mesh_content_hash(&self.vertices, &self.indices);
    }

    pub fn tri_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Position-welded watertight closed-solid audit (tolerant of split normals & UV seams).
    ///
    /// Quantizes vertex positions on a 20-micron grid (`* 50_000.0`), verifies that there are
    /// at least 4 non-degenerate triangles, every non-degenerate welded undirected edge has
    /// exact incidence == 2, and signed volume is strictly positive (`> 1e-9`).
    pub fn audit_welded_closed_solid(&self) -> bool {
        if self.indices.len() < 12 || self.vertices.len() < 4 {
            return false;
        }
        let mut key_to_id: HashMap<[i64; 3], usize> = HashMap::with_capacity(self.vertices.len());
        let mut v_welded = Vec::with_capacity(self.vertices.len());
        let mut welded_pos: Vec<glam::DVec3> = Vec::with_capacity(self.vertices.len());
        for v in &self.vertices {
            let key = [
                (v.pos[0] as f64 * 50_000.0).round() as i64,
                (v.pos[1] as f64 * 50_000.0).round() as i64,
                (v.pos[2] as f64 * 50_000.0).round() as i64,
            ];
            let id = *key_to_id.entry(key).or_insert_with(|| {
                let idx = welded_pos.len();
                welded_pos.push(glam::DVec3::new(
                    v.pos[0] as f64,
                    v.pos[1] as f64,
                    v.pos[2] as f64,
                ));
                idx
            });
            v_welded.push(id);
        }

        let mut edge_counts: HashMap<(usize, usize), u32> =
            HashMap::with_capacity(self.indices.len());
        let mut non_degen_tris = 0usize;
        let mut signed_vol6 = 0.0f64;

        for tri in self.indices.chunks_exact(3) {
            let a = v_welded[tri[0] as usize];
            let b = v_welded[tri[1] as usize];
            let c = v_welded[tri[2] as usize];
            if a == b || b == c || c == a {
                continue;
            }
            non_degen_tris += 1;
            let pa = welded_pos[a];
            let pb = welded_pos[b];
            let pc = welded_pos[c];
            signed_vol6 += pa.dot(pb.cross(pc));
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }

        if non_degen_tris < 4 || edge_counts.is_empty() {
            return false;
        }
        if edge_counts.values().any(|&cnt| cnt != 2) {
            return false;
        }
        (signed_vol6 / 6.0) > 1e-9
    }

    pub fn transform(&self, mat: Mat4) -> Self {
        let normal_mat = mat.inverse().transpose();
        let mut bounds = Aabb::empty();
        let vertices: Vec<Vertex> = self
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
        let content_hash = compute_mesh_content_hash(&vertices, &indices);
        Self {
            vertices,
            indices,
            bounds,
            content_hash,
            provenance: self.provenance,
            surface_stats: self.surface_stats,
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
        let mut out = Self::new(new_verts, new_indices)?;
        out.provenance = self.provenance;
        out.surface_stats = self.surface_stats;
        Ok(out)
    }

    /// Merge multiple meshes into a single mesh.
    pub fn merge(meshes: &[Mesh]) -> Result<Self> {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let first_prov = meshes.first().map(|m| m.provenance);
        let mut all_same_prov = true;
        for m in meshes {
            if Some(m.provenance) != first_prov {
                all_same_prov = false;
            }
            let base = vertices.len() as u32;
            vertices.extend_from_slice(&m.vertices);
            indices.extend(m.indices.iter().map(|&i| i + base));
        }
        let mut out = Self::new(vertices, indices)?;
        if all_same_prov {
            if let Some(p) = first_prov {
                out.provenance = p;
            }
        }
        Ok(out)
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
        let mut out = Self::new(vertices, indices)?.with_split_normals(50.0)?;
        out.provenance = self.provenance;
        Ok(out)
    }

    pub fn byte_size(&self) -> usize {
        self.vertices.len() * std::mem::size_of::<Vertex>() + self.indices.len() * 4
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Compute weighted quantile `q` in `[0, 1]` over `(value, weight)` samples.
fn weighted_quantile(samples: &mut [(f32, f32)], q: f32) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f64 = samples.iter().map(|&(_, w)| w as f64).sum();
    if total_w <= 1e-18 {
        return samples[0].0;
    }
    let target = (q.clamp(0.0, 1.0) as f64) * total_w;
    let mut accum = 0.0f64;
    for &(val, w) in samples.iter() {
        accum += w as f64;
        if accum >= target {
            return val;
        }
    }
    samples.last().map(|s| s.0).unwrap_or(0.0)
}

/// Bake per-vertex discrete mean curvature (`curv` in [-1, 1], positive on convex edges, negative in cavities),
/// short-range raytraced ambient occlusion (`ao` in [0, 1]), and area-weighted 5th/95th percentile
/// `MeshSurfaceStats` in parallel.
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
    let mut group_dual_area = vec![0.0f32; n_groups];
    for tri in mesh.indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let p0 = Vec3::from(mesh.vertices[i0].pos);
        let p1 = Vec3::from(mesh.vertices[i1].pos);
        let p2 = Vec3::from(mesh.vertices[i2].pos);
        let third_area = (p1 - p0).cross(p2 - p0).length() * (1.0 / 6.0);
        let g = [v_group[i0], v_group[i1], v_group[i2]];
        for k in 0..3 {
            group_dual_area[g[k]] += third_area;
            let a = g[k];
            let b = g[(k + 1) % 3];
            if a != b {
                neighbors[a].push(b);
                neighbors[b].push(a);
            }
        }
    }

    for nbrs in &mut neighbors {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let diag = mesh.bounds.extent().length().max(1e-4);
    let curv_scale = diag * 0.05;
    let curv_fn = |g: usize| {
        let nbrs = &neighbors[g];
        if nbrs.is_empty() {
            return 0.0;
        }
        let p = group_pos[g];
        let n = group_norm[g];
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for &nb in nbrs {
            let d = group_pos[nb] - p;
            let len_sq = d.length_squared();
            if len_sq > 1e-12 {
                // Normal-variation curvature (n_nb - n) · d / |d|^2 equals +1/R identically
                // everywhere on a smooth sphere regardless of UV tessellation edge lengths.
                let dn = group_norm[nb] - n;
                sum += dn.dot(d) / len_sq;
                count += 1;
            }
        }
        if count == 0 {
            return 0.0;
        }
        let raw = (sum / count as f32) * curv_scale;
        raw.clamp(-1.0, 1.0)
    };
    #[cfg(feature = "parallel")]
    let group_curv: Vec<f32> = (0..n_groups).into_par_iter().map(curv_fn).collect();
    #[cfg(not(feature = "parallel"))]
    let group_curv: Vec<f32> = (0..n_groups).map(curv_fn).collect();

    // 2. Raytraced short-range vertex AO using our SAH BVH.
    let ao_radius = (diag * 0.25).clamp(0.02, 1.5);
    let eps = (diag * 1e-4).clamp(1e-5, 1e-3);
    let high_poly_ao_skipped = ao_rays > 0 && mesh.tri_count() > 120_000;
    let ao_baked = ao_rays > 0 && !high_poly_ao_skipped;
    let group_ao: Vec<f32> = if ao_baked {
        let bvh = Bvh::build_from_mesh(mesh);
        let ao_fn = |g: usize| {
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
        };
        #[cfg(feature = "parallel")]
        {
            (0..n_groups).into_par_iter().map(ao_fn).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..n_groups).map(ao_fn).collect()
        }
    } else {
        vec![1.0; n_groups]
    };

    for (i, v) in mesh.vertices.iter_mut().enumerate() {
        let g = v_group[i];
        v.curv = group_curv[g];
        v.ao = group_ao[g];
    }

    // 3. Compute dual-area-weighted 5th/95th percentiles with min span floors & smoothstep presence gates.
    let mut curv_samples: Vec<(f32, f32)> = (0..n_groups)
        .map(|g| (group_curv[g].max(0.0), group_dual_area[g].max(1e-12)))
        .collect();
    let curv_p05 = weighted_quantile(&mut curv_samples, 0.05);
    let curv_p95 = weighted_quantile(&mut curv_samples, 0.95);
    let raw_curv_span = (curv_p95 - curv_p05).max(0.0);
    // Presence gate requires both non-trivial absolute curvature AND non-uniform contrast so
    // flat planes and smooth constant-curvature spheres cleanly yield `edge == 0.0`.
    let curv_presence = smoothstep(0.03, 0.10, curv_p95) * smoothstep(0.02, 0.08, raw_curv_span);
    let curv_span = raw_curv_span.max(0.08);
    let curv_inv_span = if curv_presence > 0.0 {
        curv_presence / curv_span
    } else {
        0.0
    };

    let (cav_p05, cav_inv_span) = if high_poly_ao_skipped {
        (0.0, -1.0)
    } else if ao_baked {
        let mut cav_samples: Vec<(f32, f32)> = (0..n_groups)
            .map(|g| {
                (
                    (1.0 - group_ao[g]).clamp(0.0, 1.0),
                    group_dual_area[g].max(1e-12),
                )
            })
            .collect();
        let p05 = weighted_quantile(&mut cav_samples, 0.05);
        let p95 = weighted_quantile(&mut cav_samples, 0.95);
        let presence = smoothstep(0.06, 0.18, p95);
        let span = (p95 - p05).max(0.15);
        let inv = if presence > 0.0 { presence / span } else { 0.0 };
        (p05, inv)
    } else {
        (0.0, 0.0)
    };

    mesh.surface_stats = MeshSurfaceStats {
        curv_p05,
        curv_inv_span,
        cav_p05,
        cav_inv_span,
    };
}

