//! Canonical 6-DOF right-handed port frames, rigid SE(3) `attach` algebra,
//! affine-invariant normal transport, right-handed `mirror` port recovery,
//! local-BVH `project`, and directional multi-contact `seat` sweep.

use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use studio_geom::bvh::{Aabb, Bvh, BvhTri};
use studio_geom::Mesh;

/// How a canonical or custom port frame was anchored to geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PortSnapKind {
    #[default]
    Analytic,
    SurfaceHit,
    ExtremalVertex,
    Explicit,
}

/// Alignment mode for `attach <part>.<port> to <target>.<port>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AttachAlign {
    /// Outward child normal opposes outward parent normal (`R * n_c = -n_p`, `det(R) = +1`).
    #[default]
    Oppose,
    /// Outward child normal aligns with outward parent normal (`R * n_c = +n_p`, `det(R) = +1`).
    Coalign,
}

/// Right-handed orthonormal 6-DOF port frame (`t × b = n`, `det([t, b, n]) = +1`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PortFrame {
    pub p: Vec3,
    pub t: Vec3,
    pub b: Vec3,
    pub n: Vec3,
    #[serde(default)]
    pub source_node: Option<usize>,
    #[serde(default)]
    pub snap_kind: PortSnapKind,
}

impl PortFrame {
    /// Construct a guaranteed right-handed orthonormal frame (`t × b = n`, `det = +1`)
    /// from an origin, outward normal, and optional tangent hint.
    pub fn from_origin_normal_tangent(
        p: Vec3,
        n_raw: Vec3,
        t_hint: Option<Vec3>,
        snap_kind: PortSnapKind,
    ) -> Self {
        let n = if n_raw.length_squared() > 1e-12 {
            n_raw.normalize()
        } else {
            Vec3::Y
        };
        let t = orthogonalize_tangent(n, t_hint);
        let b = n.cross(t).normalize_or_zero();
        // Re-orthogonalize t = b × n for exact machine-precision orthonormality
        let t = b.cross(n).normalize_or_zero();
        Self {
            p,
            t,
            b,
            n,
            source_node: None,
            snap_kind,
        }
    }

    /// Column basis matrix `Q = [t, b, n]` satisfying `det(Q) = +1`.
    #[inline]
    pub fn basis_mat3(&self) -> Mat3 {
        Mat3::from_cols(self.t, self.b, self.n)
    }

    /// Attach a kinematic `TransformNode` ID to this port frame.
    #[inline]
    pub fn with_node(mut self, node_id: usize) -> Self {
        self.source_node = Some(node_id);
        self
    }

    /// Affine-invariant right-handed transport of this port frame through an invertible
    /// 4x4 affine matrix `m` (supporting non-uniform scale, shear, and odd-parity reflections).
    ///
    /// Outward normal transforms via inverse-transpose `(A^{-1})^T n`, tangent is Gram-Schmidt
    /// orthogonalized from `A t`, and bitangent is reconstructed as `b = n × t` so
    /// `det([t, b, n]) == +1` always holds (including across odd-parity `mirror`).
    pub fn transform(&self, m: Mat4) -> Self {
        let p = m.transform_point3(self.p);
        let a = Mat3::from_mat4(m);
        let det_a = a.determinant();
        let n_w = if det_a.abs() > 1e-12 {
            (a.inverse().transpose() * self.n).normalize_or_zero()
        } else {
            (a * self.n).normalize_or_zero()
        };
        let n_w = if n_w.length_squared() > 1e-12 {
            n_w
        } else {
            Vec3::Y
        };
        let t_raw = a * self.t;
        let t_w = orthogonalize_tangent(n_w, Some(t_raw));
        let b_w = n_w.cross(t_w).normalize_or_zero();
        let t_w = b_w.cross(n_w).normalize_or_zero();
        Self {
            p,
            t: t_w,
            b: b_w,
            n: n_w,
            source_node: self.source_node,
            snap_kind: self.snap_kind,
        }
    }

    /// Right-handed mirror reflection across reflection matrix `r_mat` (`det(r_mat) = -1`):
    /// `p' = R p`, `n' = normalize(R n)`, `t' = normalize(R t)`, `b' = n' × t'` (`det = +1`).
    pub fn mirror(&self, r_mat: Mat4) -> Self {
        self.transform(r_mat)
    }
}

/// Deterministic Gram-Schmidt tangent orthogonalization against unit normal `n`.
/// Falls back to the smallest-magnitude world basis axis if `t_hint` is collinear with `n`.
pub fn orthogonalize_tangent(n: Vec3, t_hint: Option<Vec3>) -> Vec3 {
    if let Some(th) = t_hint {
        let proj = th - n * th.dot(n);
        if proj.length_squared() > 1e-10 {
            return proj.normalize();
        }
    }
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    let fallback = if ax <= ay && ax <= az {
        Vec3::X
    } else if ay <= az {
        Vec3::Y
    } else {
        Vec3::Z
    };
    (fallback - n * fallback.dot(n)).normalize()
}

/// Canonical 7-port table (`top`, `bottom`, `front`, `back`, `right`, `left`, `center`)
/// directly from an AABB in O(1), with exact right-handed bases (`det = +1`).
pub fn canonical_ports_for_aabb(bounds: Aabb) -> BTreeMap<String, PortFrame> {
    let mut map = BTreeMap::new();
    if !bounds.is_valid() {
        return map;
    }
    let c = bounds.center();
    let entries: [(&str, Vec3, Vec3, Vec3, Vec3); 7] = [
        (
            "top",
            Vec3::new(c.x, bounds.max.y, c.z),
            Vec3::X,
            -Vec3::Z,
            Vec3::Y,
        ),
        (
            "bottom",
            Vec3::new(c.x, bounds.min.y, c.z),
            -Vec3::X,
            -Vec3::Z,
            -Vec3::Y,
        ),
        (
            "front",
            Vec3::new(c.x, c.y, bounds.max.z),
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
        ),
        (
            "back",
            Vec3::new(c.x, c.y, bounds.min.z),
            -Vec3::X,
            Vec3::Y,
            -Vec3::Z,
        ),
        (
            "right",
            Vec3::new(bounds.max.x, c.y, c.z),
            -Vec3::Z,
            Vec3::Y,
            Vec3::X,
        ),
        (
            "left",
            Vec3::new(bounds.min.x, c.y, c.z),
            Vec3::Z,
            Vec3::Y,
            -Vec3::X,
        ),
        ("center", c, Vec3::X, -Vec3::Z, Vec3::Y),
    ];
    for (name, p, t, b, n) in entries {
        map.insert(
            name.to_string(),
            PortFrame {
                p,
                t,
                b,
                n,
                source_node: None,
                snap_kind: PortSnapKind::Analytic,
            },
        );
    }
    map
}

/// Build a local-space `Bvh` directly from a `Mesh`.
pub fn build_local_mesh_bvh(mesh: &Mesh) -> Bvh {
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
    Bvh::build(tris)
}

/// Canonical 7-port extraction for a single mesh:
/// - Analytic O(1) for analytic primitives (`box`, `ball`, `cyl`, `ring`, `disc`, etc.)
/// - Local-BVH centerline inward raycast + extremal-vertex fallback for realized meshes
///   (`sdf`, `subd`, `subd_loft`, `relief_mesh`, `cutout_mesh`, `lathe`, `surface`, etc.).
pub fn canonical_ports_for_mesh(mesh: &Mesh, analytic: bool) -> BTreeMap<String, PortFrame> {
    if analytic || mesh.tri_count() == 0 || !mesh.bounds.is_valid() {
        return canonical_ports_for_aabb(mesh.bounds);
    }
    let bounds = mesh.bounds;
    let c = bounds.center();
    let ext = bounds.extent();
    let diag = ext.length().max(1e-4);
    let bvh = build_local_mesh_bvh(mesh);

    let mut map = BTreeMap::new();
    let dirs: [(&str, Vec3, Vec3, Vec3, f32); 6] = [
        ("top", Vec3::Y, Vec3::X, -Vec3::Z, ext.y * 0.5),
        ("bottom", -Vec3::Y, -Vec3::X, -Vec3::Z, ext.y * 0.5),
        ("front", Vec3::Z, Vec3::X, Vec3::Y, ext.z * 0.5),
        ("back", -Vec3::Z, -Vec3::X, Vec3::Y, ext.z * 0.5),
        ("right", Vec3::X, -Vec3::Z, Vec3::Y, ext.x * 0.5),
        ("left", -Vec3::X, Vec3::Z, Vec3::Y, ext.x * 0.5),
    ];

    for (name, dir, t_canon, b_canon, half_ext) in dirs {
        let ray_origin = c + dir * (half_ext + 0.05 * diag);
        let max_t = 2.0 * half_ext + 0.1 * diag;
        if let Some(hit) = bvh.intersect_ray(ray_origin, -dir, max_t) {
            map.insert(
                name.to_string(),
                PortFrame {
                    p: hit.point,
                    t: t_canon,
                    b: b_canon,
                    n: dir,
                    source_node: None,
                    snap_kind: PortSnapKind::SurfaceHit,
                },
            );
        } else {
            // Extremal vertex support point fallback (mean of vertices within 1e-4 * diag of max)
            let mut max_proj = f32::NEG_INFINITY;
            for v in &mesh.vertices {
                let proj = Vec3::from(v.pos).dot(dir);
                if proj > max_proj {
                    max_proj = proj;
                }
            }
            let band = 1e-4 * diag;
            let mut sum = Vec3::ZERO;
            let mut cnt = 0usize;
            for v in &mesh.vertices {
                let p = Vec3::from(v.pos);
                if p.dot(dir) >= max_proj - band {
                    sum += p;
                    cnt += 1;
                }
            }
            let p_ext = if cnt > 0 {
                sum / cnt as f32
            } else {
                c + dir * half_ext
            };
            map.insert(
                name.to_string(),
                PortFrame {
                    p: p_ext,
                    t: t_canon,
                    b: b_canon,
                    n: dir,
                    source_node: None,
                    snap_kind: PortSnapKind::ExtremalVertex,
                },
            );
        }
    }

    map.insert(
        "center".to_string(),
        PortFrame {
            p: c,
            t: Vec3::X,
            b: -Vec3::Z,
            n: Vec3::Y,
            source_node: None,
            snap_kind: PortSnapKind::Analytic,
        },
    );
    map
}

/// Extract uniform isotropic RMS scale `(|det(A)|)^(1/3)` from an affine 4x4 matrix
/// (used when `attach ... inherit_scale=1`).
pub fn extract_isotropic_scale(m: Mat4) -> f32 {
    let det = Mat3::from_mat4(m).determinant().abs();
    if det > 1e-12 {
        det.cbrt()
    } else {
        1.0
    }
}

/// Proper-rotation SE(3) `attach` transform solver (`det(R) == +1`, zero reflection/shear):
///
/// - `align == Oppose`: `Q_target = [-t_p, +b_p, -n_p]` (`det = +1`), so `R * n_c = -n_p`.
/// - `align == Coalign`: `Q_target = [+t_p, +b_p, +n_p]` (`det = +1`), so `R * n_c = +n_p`.
/// - `R = R_axis(n_p, spin_deg) * Q_target * Q_c^T ∈ SO(3)`.
/// - `t_world = p_p + gap * n_p + offset.x * t_p + offset.y * b_p + offset.z * n_p - R * (scale * p_c)`.
pub fn compute_attach_transform(
    parent_port: &PortFrame,
    child_port: &PortFrame,
    align: AttachAlign,
    spin_deg: f32,
    gap: f32,
    offset_local: Vec3,
    scale: f32,
) -> Mat4 {
    let q_target = match align {
        AttachAlign::Oppose => Mat3::from_cols(-parent_port.t, parent_port.b, -parent_port.n),
        AttachAlign::Coalign => Mat3::from_cols(parent_port.t, parent_port.b, parent_port.n),
    };
    let r_spin = if spin_deg.abs() > 1e-6 {
        Mat3::from_axis_angle(parent_port.n, spin_deg.to_radians())
    } else {
        Mat3::IDENTITY
    };
    let q_c = child_port.basis_mat3();
    let r = r_spin * q_target * q_c.transpose();

    let s = if scale.is_finite() && scale > 1e-6 {
        scale
    } else {
        1.0
    };
    let linear = r * Mat3::from_diagonal(Vec3::splat(s));
    let t_world = parent_port.p
        + parent_port.n * gap
        + parent_port.t * offset_local.x
        + parent_port.b * offset_local.y
        + parent_port.n * offset_local.z
        - (linear * child_port.p);

    Mat4::from_cols(
        linear.x_axis.extend(0.0),
        linear.y_axis.extend(0.0),
        linear.z_axis.extend(0.0),
        t_world.extend(1.0),
    )
}

/// Project an origin point onto a target `Bvh` either along a direction ray (`dir = Some(d)`)
/// or via exact closest-point-on-triangle (`dir = None`), returning a right-handed `PortFrame`
/// whose outward normal faces back toward the approaching ray (or outward triangle normal).
pub fn project_onto_bvh(
    bvh: &Bvh,
    origin: Vec3,
    dir: Option<Vec3>,
    max_dist: f32,
    source_node: Option<usize>,
) -> Option<PortFrame> {
    if bvh.tris.is_empty() {
        return None;
    }
    if let Some(d_raw) = dir {
        let d = d_raw.normalize_or_zero();
        if d.length_squared() < 0.5 {
            return None;
        }
        let hit = bvh.intersect_ray(origin, d, max_dist)?;
        let n_out = if hit.normal.dot(-d) >= 0.0 {
            hit.normal
        } else {
            -hit.normal
        };
        let mut frame =
            PortFrame::from_origin_normal_tangent(hit.point, n_out, None, PortSnapKind::SurfaceHit);
        frame.source_node = source_node;
        Some(frame)
    } else {
        let hit = bvh.closest_point(origin, max_dist)?;
        let to_origin = origin - hit.point;
        let n_out = if to_origin.length_squared() > 1e-12 && hit.normal.dot(to_origin) < 0.0 {
            -hit.normal
        } else {
            hit.normal
        };
        let mut frame =
            PortFrame::from_origin_normal_tangent(hit.point, n_out, None, PortSnapKind::SurfaceHit);
        frame.source_node = source_node;
        Some(frame)
    }
}

/// Result of a directional multi-contact mesh-to-mesh `seat` sweep.
#[derive(Debug, Clone, Copy)]
pub struct SeatResult {
    /// World-space rigid delta matrix to left-multiply onto the child's initial world transform.
    pub delta: Mat4,
    /// Primary contact point in world space.
    pub contact_point: Vec3,
    /// Oriented outward support normal (`n_sup · (-d_hat) >= 0`).
    pub support_normal: Vec3,
}

/// Deterministically sample the contact band of a set of child instances along sweep direction `d_hat`.
fn sample_contact_band(child_meshes: &[(Arc<Mesh>, Mat4)], d_hat: Vec3) -> (Vec<Vec3>, f32, f32) {
    let mut all_pts: Vec<(f32, Vec3)> = Vec::new();
    let mut s_min = f32::INFINITY;
    let mut s_max = f32::NEG_INFINITY;

    for (mesh, mat) in child_meshes {
        for v in &mesh.vertices {
            let p = mat.transform_point3(Vec3::from(v.pos));
            let s = p.dot(d_hat);
            if s < s_min {
                s_min = s;
            }
            if s > s_max {
                s_max = s;
            }
            all_pts.push((s, p));
        }
    }
    if all_pts.is_empty() {
        return (Vec::new(), 0.0, 0.0);
    }

    let extent_d = (s_max - s_min).max(1e-4);
    let band_thresh = s_max - 0.05 * extent_d;

    // Build orthonormal tangent plane orthogonal to d_hat
    let u_ax = orthogonalize_tangent(d_hat, None);
    let v_ax = d_hat.cross(u_ax).normalize();

    let mut band: Vec<(f32, Vec3, Vec2)> = Vec::new();
    let mut sum_2d = Vec2::ZERO;
    for &(s, p) in &all_pts {
        if s >= band_thresh {
            let uv = Vec2::new(p.dot(u_ax), p.dot(v_ax));
            sum_2d += uv;
            band.push((s, p, uv));
        }
    }
    if band.is_empty() {
        return (Vec::new(), s_min, s_max);
    }

    let centroid_2d = sum_2d / band.len() as f32;
    let centroid_3d = d_hat * s_max + u_ax * centroid_2d.x + v_ax * centroid_2d.y;

    // Deterministic stratified selection:
    // 1. 16 angular extremes around centroid_2d + 2D bounding corners
    // 2. Plus up to 48 evenly strided vertices sorted by (s desc, u, v)
    band.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.2.x.total_cmp(&b.2.x))
            .then_with(|| a.2.y.total_cmp(&b.2.y))
    });

    let mut selected: Vec<Vec3> = Vec::with_capacity(68);
    selected.push(centroid_3d);

    // 16 radial sectors maximizing radius in each sector
    let mut sector_best: [Option<(f32, Vec3)>; 16] = [None; 16];
    for &(_, p, uv) in &band {
        let rel = uv - centroid_2d;
        let r2 = rel.length_squared();
        if r2 > 1e-12 {
            let ang = rel.y.atan2(rel.x); // [-pi, pi]
            let idx = (((ang + std::f32::consts::PI) / std::f32::consts::TAU) * 16.0)
                .floor()
                .clamp(0.0, 15.0) as usize;
            let replace = match sector_best[idx] {
                None => true,
                Some((best_r2, _)) => r2 > best_r2,
            };
            if replace {
                sector_best[idx] = Some((r2, p));
            }
        }
    }
    for item in sector_best.into_iter().flatten() {
        selected.push(item.1);
    }

    // Add up to 48 evenly stratified vertices from the sorted contact band
    let max_extra = 48usize;
    if band.len() <= max_extra {
        for &(_, p, _) in &band {
            selected.push(p);
        }
    } else {
        for k in 0..max_extra {
            let idx = (k * (band.len() - 1)) / (max_extra - 1);
            selected.push(band[idx].1);
        }
    }

    // Deduplicate near-identical sample points deterministically
    let mut unique: Vec<Vec3> = Vec::with_capacity(selected.len());
    for p in selected {
        if !unique.iter().any(|q| q.distance_squared(p) < 1e-10) {
            unique.push(p);
        }
    }

    (unique, s_min, s_max)
}

/// Deterministic multi-contact directional mesh-to-mesh `seat` sweep:
/// 1. Extracts child contact-band footprint samples along `dir`.
/// 2. Sweeps rays against target `Bvh` (trying local backup first, then approach-side of
///    target AABB if the child started below/past the target).
/// 3. If `align_normal`, orients support normal against sweep (`n_sup · (-d_hat) >= 0`),
///    clamps tilt to `min(max_tilt_deg, 85°)`, pivots around contact point, and performs a
///    second translational re-seat pass over the tilted footprint so no corner clips or floats.
pub fn compute_seat_transform(
    child_meshes: &[(Arc<Mesh>, Mat4)],
    target_bvh: &Bvh,
    dir: Vec3,
    align_normal: bool,
    max_tilt_deg: f32,
    recess: f32,
    max_dist: f32,
) -> Option<SeatResult> {
    if child_meshes.is_empty() || target_bvh.tris.is_empty() {
        return None;
    }
    let d_hat = if dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        -Vec3::Y
    };

    let (samples, s_min, s_max) = sample_contact_band(child_meshes, d_hat);
    if samples.is_empty() {
        return None;
    }
    let extent_d = (s_max - s_min).max(1e-4);

    // Compute target projection range along d_hat so we can fall back to approach-side sweep
    // when an unpositioned child starts below the target surface.
    let target_corners = aabb_corners(target_bvh.bounds());
    let mut target_s_min = f32::INFINITY;
    let mut target_s_max = f32::NEG_INFINITY;
    for c in target_corners {
        let s = c.dot(d_hat);
        target_s_min = target_s_min.min(s);
        target_s_max = target_s_max.max(s);
    }

    let sweep = |pts: &[Vec3], eps_back: f32, search_dist: f32| -> Option<(f32, Vec3, Vec3)> {
        let mut best_delta = f32::INFINITY;
        let mut best_pt = Vec3::ZERO;
        let mut best_n = -d_hat;
        let mut hits = 0usize;

        for &q in pts {
            let ray_o = q - d_hat * eps_back;
            if let Some(hit) = target_bvh.intersect_ray(ray_o, d_hat, search_dist + eps_back) {
                let delta = hit.t - eps_back;
                if delta < best_delta {
                    best_delta = delta;
                    best_pt = hit.point;
                    best_n = hit.normal;
                    hits += 1;
                }
            }
        }
        if hits > 0 {
            Some((best_delta, best_pt, best_n))
        } else {
            None
        }
    };

    let eps_back = (0.05 * extent_d).min(0.05).max(1e-3);
    let first_hit = sweep(&samples, eps_back, max_dist).or_else(|| {
        // Fallback: lift ray start to approach side of target AABB (`target_s_min - 0.05`)
        let needed_back = (s_max - (target_s_min - 0.05)).max(eps_back);
        let span = (target_s_max - target_s_min).max(0.1) + max_dist;
        sweep(&samples, needed_back, span)
    })?;

    let (delta1, contact_pt, raw_normal) = first_hit;
    // Outward-normal sign rule: ALWAYS face back toward approach direction (-d_hat)
    let n_sup = if raw_normal.dot(-d_hat) >= 0.0 {
        raw_normal.normalize_or_zero()
    } else {
        (-raw_normal).normalize_or_zero()
    };
    let n_sup = if n_sup.length_squared() > 0.5 {
        n_sup
    } else {
        -d_hat
    };

    if !align_normal {
        let shift = Mat4::from_translation(d_hat * (delta1 + recess));
        return Some(SeatResult {
            delta: shift,
            contact_point: contact_pt,
            support_normal: n_sup,
        });
    }

    // Align child up vector `u_c = -d_hat` to `n_sup`, clamped to `max_tilt` (hard ceiling 85 deg)
    let u_c = -d_hat;
    let cos_phi = u_c.dot(n_sup).clamp(-1.0, 1.0);
    let phi = cos_phi.acos();
    let max_tilt_rad = max_tilt_deg.clamp(0.0, 85.0).to_radians();
    let q_tilt = if phi > 1e-5 {
        let full = Quat::from_rotation_arc(u_c, n_sup);
        if phi > max_tilt_rad {
            Quat::IDENTITY.slerp(full, max_tilt_rad / phi)
        } else {
            full
        }
    } else {
        Quat::IDENTITY
    };

    let m_pass1 = Mat4::from_translation(contact_pt)
        * Mat4::from_quat(q_tilt)
        * Mat4::from_translation(-contact_pt)
        * Mat4::from_translation(d_hat * delta1);

    // 2nd-pass translational re-seat over tilted footprint along `d_hat` so no corner dips below
    // or floats above the sloped support surface!
    let tilted_meshes: Vec<(Arc<Mesh>, Mat4)> = child_meshes
        .iter()
        .map(|(m, x)| (Arc::clone(m), m_pass1 * *x))
        .collect();
    let (tilted_samples, _, tilted_s_max) = sample_contact_band(&tilted_meshes, d_hat);
    let back2 = (tilted_s_max - (target_s_min - 0.05))
        .max((0.25 * extent_d).max(0.05))
        .max(eps_back);
    let span2 = (target_s_max - target_s_min).max(0.1) + extent_d + 1.0;

    let delta2 = sweep(&tilted_samples, back2, span2)
        .map(|(d2, _, _)| d2)
        .unwrap_or(0.0);

    let final_delta = Mat4::from_translation(d_hat * (delta2 + recess)) * m_pass1;
    Some(SeatResult {
        delta: final_delta,
        contact_point: contact_pt + d_hat * (delta2 + recess),
        support_normal: n_sup,
    })
}

fn aabb_corners(b: Aabb) -> [Vec3; 8] {
    [
        Vec3::new(b.min.x, b.min.y, b.min.z),
        Vec3::new(b.max.x, b.min.y, b.min.z),
        Vec3::new(b.min.x, b.max.y, b.min.z),
        Vec3::new(b.max.x, b.max.y, b.min.z),
        Vec3::new(b.min.x, b.min.y, b.max.z),
        Vec3::new(b.max.x, b.min.y, b.max.z),
        Vec3::new(b.min.x, b.max.y, b.max.z),
        Vec3::new(b.max.x, b.max.y, b.max.z),
    ]
}
