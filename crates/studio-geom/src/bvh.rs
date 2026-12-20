use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};

use crate::mesh::Mesh;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    pub fn from_min_max(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    pub fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn expand_aabb(&mut self, other: Aabb) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn extent(&self) -> Vec3 {
        (self.max - self.min).max(Vec3::ZERO)
    }

    pub fn surface_area(&self) -> f32 {
        let e = self.extent();
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    pub fn intersect_ray(&self, origin: Vec3, inv_dir: Vec3, t_max: f32) -> Option<f32> {
        let t0 = (self.min - origin) * inv_dir;
        let t1 = (self.max - origin) * inv_dir;
        let tmin = t0.min(t1);
        let tmax = t0.max(t1);
        let enter = tmin.x.max(tmin.y).max(tmin.z).max(0.0);
        let exit = tmax.x.min(tmax.y).min(tmax.z).min(t_max);
        if exit >= enter {
            Some(enter)
        } else {
            None
        }
    }

    pub fn overlaps(&self, other: &Aabb, tol: f32) -> bool {
        self.max.x >= other.min.x - tol
            && self.min.x <= other.max.x + tol
            && self.max.y >= other.min.y - tol
            && self.min.y <= other.max.y + tol
            && self.max.z >= other.min.z - tol
            && self.min.z <= other.max.z + tol
    }
}

/// 32-byte GPU-compatible BVH node (aligned for direct WGSL `array<BvhNode>` upload).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BvhNode {
    pub min: [f32; 3],
    /// If `count > 0`, leaf start index into `prim_indices`; else left child index (`right = left + 1`).
    pub left_or_first: u32,
    pub max: [f32; 3],
    /// Triangle count (> 0 => leaf, 0 => interior node).
    pub count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct BvhTri {
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    pub n0: Vec3,
    pub n1: Vec3,
    pub n2: Vec3,
    pub uv0: Vec2,
    pub uv1: Vec2,
    pub uv2: Vec2,
    pub item_index: u32,
    pub tri_index: u32,
}

impl BvhTri {
    pub fn aabb(&self) -> Aabb {
        let mut b = Aabb::empty();
        b.expand_point(self.v0);
        b.expand_point(self.v1);
        b.expand_point(self.v2);
        b
    }

    pub fn centroid(&self) -> Vec3 {
        (self.v0 + self.v1 + self.v2) * (1.0 / 3.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RayHit {
    pub t: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub bary: [f32; 2],
    pub item_index: u32,
    pub tri_index: u32,
}

/// Flat binary SAH-binned BVH usable both on CPU (picking, drop, scatter, AO, contacts)
/// and uploaded directly to GPU storage buffers for the WGSL compute path tracer.
#[derive(Debug, Clone)]
pub struct Bvh {
    pub nodes: Vec<BvhNode>,
    pub tris: Vec<BvhTri>,
    pub prim_indices: Vec<u32>,
}

impl Bvh {
    pub fn build_from_mesh(mesh: &Mesh) -> Self {
        let mut tris = Vec::with_capacity(mesh.tri_count());
        for (ti, tri) in mesh.indices.chunks_exact(3).enumerate() {
            let va = mesh.vertices[tri[0] as usize];
            let vb = mesh.vertices[tri[1] as usize];
            let vc = mesh.vertices[tri[2] as usize];
            tris.push(BvhTri {
                v0: Vec3::from(va.pos),
                v1: Vec3::from(vb.pos),
                v2: Vec3::from(vc.pos),
                n0: Vec3::from(va.normal),
                n1: Vec3::from(vb.normal),
                n2: Vec3::from(vc.normal),
                uv0: Vec2::from(va.uv),
                uv1: Vec2::from(vb.uv),
                uv2: Vec2::from(vc.uv),
                item_index: 0,
                tri_index: ti as u32,
            });
        }
        Self::build(tris)
    }

    pub fn build(tris: Vec<BvhTri>) -> Self {
        let n = tris.len();
        let mut prim_indices: Vec<u32> = (0..n as u32).collect();
        let mut nodes = Vec::with_capacity(n * 2);
        if n == 0 {
            return Self {
                nodes,
                tris,
                prim_indices,
            };
        }
        let centroids: Vec<Vec3> = tris.iter().map(|t| t.centroid()).collect();
        let tri_aabbs: Vec<Aabb> = tris.iter().map(|t| t.aabb()).collect();

        nodes.push(BvhNode {
            min: [0.0; 3],
            left_or_first: 0,
            max: [0.0; 3],
            count: n as u32,
        });
        Self::update_bounds(0, &mut nodes, &prim_indices, &tri_aabbs);
        Self::subdivide(0, &mut nodes, &mut prim_indices, &centroids, &tri_aabbs);
        Self {
            nodes,
            tris,
            prim_indices,
        }
    }

    fn update_bounds(node_idx: usize, nodes: &mut [BvhNode], prims: &[u32], aabbs: &[Aabb]) {
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].count as usize;
        let mut b = Aabb::empty();
        for &pi in &prims[first..first + count] {
            b.expand_aabb(aabbs[pi as usize]);
        }
        nodes[node_idx].min = b.min.to_array();
        nodes[node_idx].max = b.max.to_array();
    }

    fn subdivide(
        node_idx: usize,
        nodes: &mut Vec<BvhNode>,
        prims: &mut [u32],
        centroids: &[Vec3],
        aabbs: &[Aabb],
    ) {
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].count as usize;
        if count <= 4 {
            return;
        }
        // Compute centroid bounds and pick longest axis + 8-bin SAH split.
        let mut cb = Aabb::empty();
        for &pi in &prims[first..first + count] {
            cb.expand_point(centroids[pi as usize]);
        }
        let ext = cb.extent();
        let mut best_axis = 0usize;
        if ext.y > ext.x {
            best_axis = 1;
        }
        if ext.z > ext[best_axis] {
            best_axis = 2;
        }
        if ext[best_axis] < 1e-6 {
            return;
        }

        const BINS: usize = 8;
        let mut bin_bounds = [Aabb::empty(); BINS];
        let mut bin_counts = [0usize; BINS];
        let scale = BINS as f32 / ext[best_axis];
        let cmin = cb.min[best_axis];
        for &pi in &prims[first..first + count] {
            let b = (((centroids[pi as usize][best_axis] - cmin) * scale) as usize).min(BINS - 1);
            bin_counts[b] += 1;
            bin_bounds[b].expand_aabb(aabbs[pi as usize]);
        }

        let mut left_area = [0.0f32; BINS - 1];
        let mut left_count = [0usize; BINS - 1];
        let mut lb = Aabb::empty();
        let mut lc = 0usize;
        for i in 0..(BINS - 1) {
            lc += bin_counts[i];
            lb.expand_aabb(bin_bounds[i]);
            left_count[i] = lc;
            left_area[i] = lb.surface_area();
        }
        let mut right_area = [0.0f32; BINS - 1];
        let mut right_count = [0usize; BINS - 1];
        let mut rb = Aabb::empty();
        let mut rc = 0usize;
        for i in (0..(BINS - 1)).rev() {
            rc += bin_counts[i + 1];
            rb.expand_aabb(bin_bounds[i + 1]);
            right_count[i] = rc;
            right_area[i] = rb.surface_area();
        }

        let mut best_cost = f32::INFINITY;
        let mut best_split = 0usize;
        for i in 0..(BINS - 1) {
            if left_count[i] == 0 || right_count[i] == 0 {
                continue;
            }
            let cost = left_count[i] as f32 * left_area[i] + right_count[i] as f32 * right_area[i];
            if cost < best_cost {
                best_cost = cost;
                best_split = i;
            }
        }
        let split_pos = if best_cost.is_finite() {
            cmin + (best_split + 1) as f32 / scale
        } else {
            cb.center()[best_axis]
        };

        let mut i = first;
        let mut j = first + count - 1;
        while i <= j {
            if centroids[prims[i] as usize][best_axis] < split_pos {
                i += 1;
            } else {
                prims.swap(i, j);
                if j == 0 {
                    break;
                }
                j -= 1;
            }
        }
        let left_n = i - first;
        if left_n == 0 || left_n == count {
            // Fallback median split
            let mid = count / 2;
            prims[first..first + count].select_nth_unstable_by(mid, |&a, &b| {
                centroids[a as usize][best_axis].total_cmp(&centroids[b as usize][best_axis])
            });
            let left_n = mid;
            if left_n == 0 || left_n == count {
                return;
            }
            let left_idx = nodes.len();
            nodes.push(BvhNode {
                min: [0.0; 3],
                left_or_first: first as u32,
                max: [0.0; 3],
                count: left_n as u32,
            });
            nodes.push(BvhNode {
                min: [0.0; 3],
                left_or_first: (first + left_n) as u32,
                max: [0.0; 3],
                count: (count - left_n) as u32,
            });
            nodes[node_idx].left_or_first = left_idx as u32;
            nodes[node_idx].count = 0;
            Self::update_bounds(left_idx, nodes, prims, aabbs);
            Self::update_bounds(left_idx + 1, nodes, prims, aabbs);
            Self::subdivide(left_idx, nodes, prims, centroids, aabbs);
            Self::subdivide(left_idx + 1, nodes, prims, centroids, aabbs);
            return;
        }

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            min: [0.0; 3],
            left_or_first: first as u32,
            max: [0.0; 3],
            count: left_n as u32,
        });
        nodes.push(BvhNode {
            min: [0.0; 3],
            left_or_first: i as u32,
            max: [0.0; 3],
            count: (count - left_n) as u32,
        });
        nodes[node_idx].left_or_first = left_idx as u32;
        nodes[node_idx].count = 0;
        Self::update_bounds(left_idx, nodes, prims, aabbs);
        Self::update_bounds(left_idx + 1, nodes, prims, aabbs);
        Self::subdivide(left_idx, nodes, prims, centroids, aabbs);
        Self::subdivide(left_idx + 1, nodes, prims, centroids, aabbs);
    }

    pub fn intersect_ray(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<RayHit> {
        self.intersect_ray_filtered(origin, dir, max_t, None, None)
    }

    pub fn intersect_ray_filtered(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        cuts: Option<(Vec3, Vec3)>,
        exclude_item: Option<u32>,
    ) -> Option<RayHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12 },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12 },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12 },
        );
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        let mut best_t = max_t;
        let mut best: Option<RayHit> = None;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            let aabb = Aabb::from_min_max(Vec3::from(node.min), Vec3::from(node.max));
            if aabb.intersect_ray(origin, inv_dir, best_t).is_none() {
                continue;
            }
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                for &pi in &self.prim_indices[first..end] {
                    let tri = self.tris[pi as usize];
                    if exclude_item == Some(tri.item_index) {
                        continue;
                    }
                    if let Some((t, u, v)) = intersect_tri(origin, dir, tri.v0, tri.v1, tri.v2) {
                        if t > 1e-5 && t < best_t {
                            let pt = origin + dir * t;
                            if let Some((cmin, cmax)) = cuts {
                                if pt.x < cmin.x
                                    || pt.y < cmin.y
                                    || pt.z < cmin.z
                                    || pt.x > cmax.x
                                    || pt.y > cmax.y
                                    || pt.z > cmax.z
                                {
                                    continue;
                                }
                            }
                            best_t = t;
                            let w = 1.0 - u - v;
                            let n = (tri.n0 * w + tri.n1 * u + tri.n2 * v).normalize_or_zero();
                            best = Some(RayHit {
                                t,
                                point: pt,
                                normal: n,
                                bary: [u, v],
                                item_index: tri.item_index,
                                tri_index: tri.tri_index,
                            });
                        }
                    }
                }
            } else {
                let left = node.left_or_first as usize;
                let right = left + 1;
                let lb = Aabb::from_min_max(
                    Vec3::from(self.nodes[left].min),
                    Vec3::from(self.nodes[left].max),
                );
                let rb = Aabb::from_min_max(
                    Vec3::from(self.nodes[right].min),
                    Vec3::from(self.nodes[right].max),
                );
                let dl = lb.intersect_ray(origin, inv_dir, best_t);
                let dr = rb.intersect_ray(origin, inv_dir, best_t);
                match (dl, dr) {
                    (Some(a), Some(b)) => {
                        if a < b {
                            if sp + 2 <= 64 {
                                stack[sp] = right;
                                stack[sp + 1] = left;
                                sp += 2;
                            }
                        } else if sp + 2 <= 64 {
                            stack[sp] = left;
                            stack[sp + 1] = right;
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < 64 {
                            stack[sp] = left;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < 64 {
                            stack[sp] = right;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }
}

#[inline]
pub fn intersect_tri(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let e1 = b - a;
    let e2 = c - a;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-10 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = origin - a;
    let u = s.dot(p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = dir.dot(q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv_det;
    if t >= 0.0 {
        Some((t, u, v))
    } else {
        None
    }
}
