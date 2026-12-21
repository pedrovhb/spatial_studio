use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use studio_geom::bvh::{Aabb, Bvh, BvhTri};

use crate::{CompiledWorld, IrError, Result};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CameraSpec {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov: f32,
    #[serde(default)]
    pub near: Option<f32>,
    #[serde(default)]
    pub far: Option<f32>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct View {
    pub eye: Vec3,
    pub target: Vec3,
    pub near: f32,
    pub far: f32,
    /// Vertical half-size for orthographic views; 0 for perspective.
    pub span: f32,
    /// Vertical FOV in degrees; 0 for orthographic.
    pub fov: f32,
}

impl View {
    pub fn direction(az_deg: f32, el_deg: f32) -> Vec3 {
        let a = az_deg.to_radians();
        let e = el_deg.clamp(-89.9, 89.9).to_radians();
        Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos()).normalize()
    }

    pub fn ortho(bounds: Aabb, dir: Vec3, margin: f32) -> Self {
        let center = bounds.center();
        let extent = bounds.extent();
        let depth = extent.length().max(1e-3);
        let (right, up, back) = camera_axes(dir);
        let rx = right.abs().dot(extent);
        let ry = up.abs().dot(extent);
        let span = (rx.max(ry) * margin * 0.5).max(1e-4);
        Self {
            eye: center + back * depth * 2.0,
            target: center,
            near: depth * 0.25,
            far: depth * 4.5,
            span,
            fov: 0.0,
        }
    }

    /// Orthographic view framed tightly on `frame_bounds` while extending depth to avoid clipping `all_bounds`.
    pub fn ortho_with_all(frame_bounds: Aabb, all_bounds: Aabb, dir: Vec3, margin: f32) -> Self {
        let center = frame_bounds.center();
        let extent = frame_bounds.extent();
        let depth = extent.length().max(1e-3);
        let (right, up, back) = camera_axes(dir);
        let rx = right.abs().dot(extent);
        let ry = up.abs().dot(extent);
        let span = (rx.max(ry) * margin * 0.5).max(1e-4);

        // Project all_bounds onto back axis relative to center so distant backdrops are not clipped
        let all_center = all_bounds.center();
        let all_half = all_bounds.extent() * 0.5;
        let all_rel = (all_center - center).dot(back);
        let all_rad = back.abs().dot(all_half);
        let max_front = (all_rel + all_rad).max(depth * 0.5);
        let max_back = (all_rel - all_rad).min(-depth * 0.5);
        let pullback = (depth * 2.0).max(max_front + depth * 0.5);
        let far = (pullback - max_back + depth * 0.5).max(depth * 4.5);
        let near = ((pullback - max_front) * 0.5).clamp(0.01, depth * 0.25);

        Self {
            eye: center + back * pullback,
            target: center,
            near,
            far,
            span,
            fov: 0.0,
        }
    }

    pub fn perspective(spec: CameraSpec, bounds: Aabb) -> Self {
        Self::perspective_with_all(spec, bounds, bounds)
    }

    /// Perspective view computing default `far` from `all_bounds` (so `bounds=0` backdrops never clip)
    /// while keeping `near` well-conditioned from distance to `frame_bounds` (the primary subject).
    pub fn perspective_with_all(spec: CameraSpec, frame_bounds: Aabb, all_bounds: Aabb) -> Self {
        let eye = Vec3::from(spec.eye);
        let target = Vec3::from(spec.target);
        let d_min = (all_bounds.min - eye).abs();
        let d_max = (all_bounds.max - eye).abs();
        let auto_far = d_min.max(d_max).length().max(1.0) * 1.15;
        let far = spec.far.map(|f| f.max(0.05)).unwrap_or(auto_far);

        let clamped_eye = eye.clamp(frame_bounds.min, frame_bounds.max);
        let dist_to_frame = (eye - clamped_eye).length();
        let dist_to_target = (target - eye).length();
        let ref_dist = if dist_to_frame > 1e-3 {
            dist_to_frame
        } else {
            dist_to_target * 0.25
        };
        let auto_near = (ref_dist * 0.01).clamp(0.01, 0.25).min(far * 0.1);
        let near = spec
            .near
            .map(|n| n.max(1e-4).min(far * 0.5))
            .unwrap_or(auto_near);

        Self {
            eye,
            target,
            near,
            far,
            span: 0.0,
            fov: spec.fov,
        }
    }

    /// Column-major WebGPU clip-space matrix (depth in `[0, 1]`).
    pub fn matrix(&self, aspect: f32) -> Mat4 {
        let (right, up, back) = camera_axes(self.eye - self.target);
        let view = Mat4::from_cols(
            Vec4::new(right.x, up.x, back.x, 0.0),
            Vec4::new(right.y, up.y, back.y, 0.0),
            Vec4::new(right.z, up.z, back.z, 0.0),
            Vec4::new(-right.dot(self.eye), -up.dot(self.eye), -back.dot(self.eye), 1.0),
        );
        let n = self.near;
        let f = self.far;
        let proj = if self.fov > 0.0 {
            let r = 1.0 / (self.fov.to_radians() * 0.5).tan();
            Mat4::from_cols(
                Vec4::new(r / aspect, 0.0, 0.0, 0.0),
                Vec4::new(0.0, r, 0.0, 0.0),
                Vec4::new(0.0, 0.0, f / (n - f), -1.0),
                Vec4::new(0.0, 0.0, n * f / (n - f), 0.0),
            )
        } else {
            let sx = self.span * aspect;
            let sy = self.span;
            Mat4::from_cols(
                Vec4::new(1.0 / sx, 0.0, 0.0, 0.0),
                Vec4::new(0.0, 1.0 / sy, 0.0, 0.0),
                Vec4::new(0.0, 0.0, 1.0 / (n - f), 0.0),
                Vec4::new(0.0, 0.0, n / (n - f), 1.0),
            )
        };
        proj * view
    }
}

pub fn camera_axes(back_dir: Vec3) -> (Vec3, Vec3, Vec3) {
    let back = back_dir.normalize_or_zero();
    let up_ref = if back.y.abs() < 0.999 {
        Vec3::Y
    } else {
        Vec3::new(0.0, 0.0, -back.y.signum())
    };
    let right = up_ref.cross(back).normalize();
    let up = back.cross(right).normalize();
    (right, up, back)
}

/// World-space BVH spatial index powering exact picking, raycasts, contacts, and clearance queries.
pub struct SpaceIndex {
    pub bvh: Bvh,
    pub paths: Vec<String>,
    pub bounds: Vec<Aabb>,
    pub root_bounds: Aabb,
}

impl SpaceIndex {
    pub fn build(world: &CompiledWorld) -> Self {
        let mut tris = Vec::with_capacity(world.triangle_count);
        let mut paths = Vec::with_capacity(world.instances.len());
        let mut bounds = Vec::with_capacity(world.instances.len());
        for (idx, inst) in world.instances.iter().enumerate() {
            paths.push(inst.path.clone());
            bounds.push(inst.world_bounds);
            let nmat = inst.matrix.inverse().transpose();
            for (ti, tri) in inst.mesh.indices.chunks_exact(3).enumerate() {
                let va = inst.mesh.vertices[tri[0] as usize];
                let vb = inst.mesh.vertices[tri[1] as usize];
                let vc = inst.mesh.vertices[tri[2] as usize];
                tris.push(BvhTri {
                    v0: inst.matrix.transform_point3(Vec3::from(va.pos)),
                    v1: inst.matrix.transform_point3(Vec3::from(vb.pos)),
                    v2: inst.matrix.transform_point3(Vec3::from(vc.pos)),
                    n0: nmat.transform_vector3(Vec3::from(va.normal)).normalize_or_zero(),
                    n1: nmat.transform_vector3(Vec3::from(vb.normal)).normalize_or_zero(),
                    n2: nmat.transform_vector3(Vec3::from(vc.normal)).normalize_or_zero(),
                    uv0: glam::Vec2::from(va.uv),
                    uv1: glam::Vec2::from(vb.uv),
                    uv2: glam::Vec2::from(vc.uv),
                    item_index: idx as u32,
                    tri_index: ti as u32,
                });
            }
        }
        let bvh = Bvh::build(tris);
        Self {
            bvh,
            paths,
            bounds,
            root_bounds: world.bounds,
        }
    }

    pub fn locate(&self, path: &str) -> Result<(String, Vec<usize>)> {
        let trimmed = path.trim().trim_matches('/');
        if trimmed.is_empty() {
            return Ok((String::new(), (0..self.paths.len()).collect()));
        }

        // 1. Glob pattern matching (`*` single-segment/substring wildcard, `**` multi-segment wildcard)
        if trimmed.contains('*') {
            let pat_segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
            let indices: Vec<usize> = self
                .paths
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    let segs: Vec<&str> = p.split('/').collect();
                    glob_matches_prefix_or_full(&pat_segs, &segs)
                })
                .map(|(i, _)| i)
                .collect();
            if indices.is_empty() {
                return Err(IrError::Query(format!("unknown path pattern '{path}'")));
            }
            return Ok((trimmed.to_string(), indices));
        }

        // 2. Exact / prefix hierarchical lookup (auto-appending `:1` where index omitted)
        let key: String = trimmed
            .split('/')
            .filter(|s| !s.is_empty())
            .map(|p| if p.contains(':') { p.to_string() } else { format!("{p}:1") })
            .collect::<Vec<_>>()
            .join("/");
        let indices: Vec<usize> = self
            .paths
            .iter()
            .enumerate()
            .filter(|(_, p)| *p == &key || p.starts_with(&format!("{key}/")))
            .map(|(i, _)| i)
            .collect();
        if !indices.is_empty() {
            return Ok((key, indices));
        }

        // 3. Fallback: match contiguous segment suffix/subsequence anywhere in the hierarchy
        //    (e.g. `saturn` matches `orrery_planets:1/saturn_sys:1/saturn:1/...`)
        let query_segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
        let mut matched_prefixes: BTreeSet<String> = BTreeSet::new();
        let mut fallback_indices: Vec<usize> = Vec::new();
        for (i, p) in self.paths.iter().enumerate() {
            let segs: Vec<&str> = p.split('/').collect();
            if let Some(end_idx) = find_segment_subsequence(&segs, &query_segs) {
                matched_prefixes.insert(segs[..=end_idx].join("/"));
                fallback_indices.push(i);
            }
        }
        if fallback_indices.is_empty() {
            return Err(IrError::Query(format!("unknown path '{path}'")));
        }
        let resolved_key = if matched_prefixes.len() == 1 {
            matched_prefixes.into_iter().next().unwrap()
        } else {
            trimmed.to_string()
        };
        Ok((resolved_key, fallback_indices))
    }

    pub fn group_bounds(&self, indices: &[usize]) -> Aabb {
        let mut b = Aabb::empty();
        for &i in indices {
            b.expand_aabb(self.bounds[i]);
        }
        b
    }

    pub fn measure(&self, path: &str) -> Result<String> {
        let (key, own) = self.locate(path)?;
        let gb = self.group_bounds(&own);
        let mut lines = vec![format!(
            "{} [{}]..[{}] m (size {})",
            if key.is_empty() { "root" } else { &key },
            fmt_vec3(gb.min),
            fmt_vec3(gb.max),
            fmt_vec3(gb.extent())
        )];

        let mut children: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for &i in &own {
            let tail = if key.is_empty() {
                self.paths[i].as_str()
            } else if let Some(rest) = self.paths[i].strip_prefix(&key) {
                rest.trim_start_matches('/')
            } else {
                self.paths[i].as_str()
            };
            if let Some(first) = tail.split('/').next() {
                if !first.is_empty() {
                    children.entry(first.to_string()).or_default().push(i);
                }
            }
        }
        for (child, rows) in children.iter().take(24) {
            let cb = self.group_bounds(rows);
            lines.push(format!("  {child} [{}]..[{}]", fmt_vec3(cb.min), fmt_vec3(cb.max)));
        }
        if children.len() > 24 {
            lines.push(format!("  +{} more", children.len() - 24));
        }

        // Exact BVH support & overlap check for selected sub-object
        if !key.is_empty() && own.len() < self.paths.len() {
            let own_set: BTreeSet<usize> = own.iter().copied().collect();
            let mut supports = BTreeSet::new();
            let mut overlaps = BTreeSet::new();

            // Cast 5 downward support rays across the footprint of `own`
            let c = gb.center();
            let ex = gb.extent() * 0.35;
            let probes = [
                Vec3::new(c.x, gb.min.y + 0.015, c.z),
                Vec3::new(c.x - ex.x, gb.min.y + 0.015, c.z - ex.z),
                Vec3::new(c.x + ex.x, gb.min.y + 0.015, c.z - ex.z),
                Vec3::new(c.x - ex.x, gb.min.y + 0.015, c.z + ex.z),
                Vec3::new(c.x + ex.x, gb.min.y + 0.015, c.z + ex.z),
            ];
            for orig in probes {
                if let Some(hit) = self.bvh.intersect_ray_filtered(orig, -Vec3::Y, 0.03, None, None) {
                    let idx = hit.item_index as usize;
                    if !own_set.contains(&idx) {
                        supports.insert(self.paths[idx].clone());
                    }
                }
            }

            // Precise overlap: AABB filter + ray penetration test between candidate part centers
            for (other_idx, ob) in self.bounds.iter().enumerate() {
                if own_set.contains(&other_idx) || !gb.overlaps(ob, -0.002) {
                    continue;
                }
                for &oi in &own {
                    let ib = self.bounds[oi];
                    if ib.overlaps(ob, -0.002) {
                        let oc = ib.center();
                        let target = ob.center();
                        let dir = (target - oc).normalize_or_zero();
                        let dist = (target - oc).length().max(0.001);
                        if let Some(hit) = self.bvh.intersect_ray_filtered(
                            oc,
                            dir,
                            dist,
                            None,
                            Some(oi as u32),
                        ) {
                            if hit.item_index as usize == other_idx {
                                overlaps.insert(self.paths[other_idx].clone());
                            }
                        }
                    }
                }
            }

            lines.push(format!(
                "Support: {}",
                if supports.is_empty() {
                    "none".into()
                } else {
                    supports.into_iter().take(6).collect::<Vec<_>>().join(", ")
                }
            ));
            lines.push(format!(
                "Overlap: {}",
                if overlaps.is_empty() {
                    "none".into()
                } else {
                    overlaps.into_iter().take(6).collect::<Vec<_>>().join(", ")
                }
            ));
        }
        Ok(lines.join("\n"))
    }

    /// Exact BVH ray pick at pixel `(px, py)` in an image of size `(width, height)`.
    pub fn pick(
        &self,
        view: View,
        cuts: (Vec3, Vec3),
        px: f32,
        py: f32,
        width: u32,
        height: u32,
    ) -> Result<String> {
        if px < 0.0 || py < 0.0 || px >= width as f32 || py >= height as f32 {
            return Err(IrError::Query("pick pixel out of bounds".into()));
        }
        let aspect = width as f32 / height as f32;
        let inv = view.matrix(aspect).inverse();
        let ndc_x = 2.0 * (px + 0.5) / width as f32 - 1.0;
        let ndc_y = 1.0 - 2.0 * (py + 0.5) / height as f32;
        let p0 = inv * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let p1 = inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let origin = p0.truncate() / p0.w;
        let far_pt = p1.truncate() / p1.w;
        let delta = far_pt - origin;
        let max_t = delta.length();
        let dir = delta / max_t.max(1e-8);

        if let Some(hit) = self
            .bvh
            .intersect_ray_filtered(origin, dir, max_t, Some(cuts), None)
        {
            Ok(format!(
                "Hit {} at [{}] m (normal [{}])",
                self.paths[hit.item_index as usize],
                fmt_vec3(hit.point),
                fmt_vec3(hit.normal)
            ))
        } else {
            Ok("No hit.".into())
        }
    }

    pub fn focus_view(&self, path: &str, az_deg: f32, el_deg: f32) -> Result<(View, String)> {
        let (key, own) = self.locate(path)?;
        let gb = self.group_bounds(&own);
        let center = gb.center();
        let diag = gb.extent().length().max(0.05);
        let dir = View::direction(az_deg, el_deg);
        let eye = center + dir * (diag * 1.45);
        let view = View::perspective(
            CameraSpec {
                eye: eye.to_array(),
                target: center.to_array(),
                fov: 45.0,
                near: None,
                far: None,
            },
            self.root_bounds,
        );
        let info = self.measure(&key)?;
        Ok((view, info))
    }
}

fn seg_matches(pat: &str, seg: &str) -> bool {
    if pat == "*" {
        return true;
    }
    if pat.contains('*') {
        return wildcard_match(pat, seg);
    }
    if pat.contains(':') {
        seg == pat
    } else {
        seg == pat || seg.starts_with(&format!("{pat}:"))
    }
}

fn wildcard_match(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn glob_matches_prefix_or_full(pat: &[&str], segs: &[&str]) -> bool {
    fn rec(pat: &[&str], segs: &[&str]) -> bool {
        if pat.is_empty() {
            // Matching a prefix of a hierarchy path selects the whole subtree
            return true;
        }
        if pat[0] == "**" {
            if rec(&pat[1..], segs) {
                return true;
            }
            if !segs.is_empty() && rec(pat, &segs[1..]) {
                return true;
            }
            return false;
        }
        if segs.is_empty() {
            return false;
        }
        seg_matches(pat[0], segs[0]) && rec(&pat[1..], &segs[1..])
    }
    rec(pat, segs)
}

fn find_segment_subsequence(segs: &[&str], query: &[&str]) -> Option<usize> {
    if query.is_empty() || query.len() > segs.len() {
        return None;
    }
    for start in 0..=(segs.len() - query.len()) {
        if query
            .iter()
            .enumerate()
            .all(|(k, q)| seg_matches(q, segs[start + k]))
        {
            return Some(start + query.len() - 1);
        }
    }
    None
}

fn fmt_vec3(v: Vec3) -> String {
    format!("{:.3},{:.3},{:.3}", v.x, v.y, v.z)
}
