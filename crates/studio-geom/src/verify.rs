//! Deterministic pure-Rust geometric verification primitives:
//! - Exact Möller triangle-triangle crossing intersection with flush/coplanar filtering
//! - Exact triangle-triangle & point-triangle distance queries
//! - Dual-BVH overlap and clearance traversal with strict deterministic visit/test budgets
//! - Ray-parity containment test and local-SAT + face-depth penetration depth estimation

use glam::Vec3;
use std::collections::BTreeSet;

use crate::bvh::{Aabb, Bvh, BvhTri};

/// Deterministic traversal and triangle-test budgets (zero wall-clock dependencies).
#[derive(Debug, Clone, Copy)]
pub struct PairBudget {
    pub max_node_visits: usize,
    pub max_tri_tests: usize,
}

impl Default for PairBudget {
    fn default() -> Self {
        Self {
            max_node_visits: 4_096,
            max_tri_tests: 16_384,
        }
    }
}

/// Shared scene-wide budget tracker across all pairs.
#[derive(Debug, Clone, Copy)]
pub struct SceneBudget {
    pub remaining_node_visits: usize,
    pub remaining_tri_tests: usize,
}

impl Default for SceneBudget {
    fn default() -> Self {
        Self {
            remaining_node_visits: 2_000_000,
            remaining_tri_tests: 4_000_000,
        }
    }
}

/// A detected non-coplanar crossing segment between triangle `tri_a` and triangle `tri_b`.
#[derive(Debug, Clone, Copy)]
pub struct TriCrossing {
    pub tri_a: usize,
    pub tri_b: usize,
    pub p0: Vec3,
    pub p1: Vec3,
}

/// Output of a deterministic dual-BVH overlap test between two meshes.
#[derive(Debug, Clone)]
pub struct PairOverlapResult {
    pub crossings: Vec<TriCrossing>,
    pub node_visits: usize,
    pub tri_tests: usize,
    pub budget_capped: bool,
}

/// Output of a deterministic dual-BVH minimum-distance test between two meshes.
#[derive(Debug, Clone, Copy)]
pub struct PairDistanceResult {
    pub dist: f32,
    pub point_a: Vec3,
    pub point_b: Vec3,
    pub node_visits: usize,
    pub tri_tests: usize,
    pub budget_capped: bool,
}

/// Squared minimum distance between two axis-aligned bounding boxes (0 if overlapping/touching).
#[inline]
pub fn aabb_distance_sq(a: &Aabb, b: &Aabb) -> f32 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Overlap extent along each axis of two AABBs (negative on any separating axis).
#[inline]
pub fn aabb_overlap_extent(a: &Aabb, b: &Aabb) -> Vec3 {
    a.max.min(b.max) - a.min.max(b.min)
}

/// Intersection AABB of two overlapping AABBs.
#[inline]
pub fn aabb_intersection(a: &Aabb, b: &Aabb) -> Option<Aabb> {
    let min = a.min.max(b.min);
    let max = a.max.min(b.max);
    if min.x <= max.x && min.y <= max.y && min.z <= max.z {
        Some(Aabb::from_min_max(min, max))
    } else {
        None
    }
}

/// Compute interval `[t0, t1]` along intersection line `L(t) = origin + t * dir` where a triangle
/// with vertices `(v0, v1, v2)` and signed distances `(d0, d1, d2)` to the other plane crosses it.
/// Requires vertices to strictly straddle zero by at least `eps`.
#[inline]
fn compute_crossing_interval(
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    d0: f32,
    d1: f32,
    d2: f32,
    line_origin: Vec3,
    line_dir: Vec3,
) -> Option<(f32, f32)> {
    let verts = [v0, v1, v2];
    let dists = [d0, d1, d2];
    let mut t_min = f32::INFINITY;
    let mut t_max = f32::NEG_INFINITY;
    let mut hits = 0usize;

    for e in 0..3 {
        let i = e;
        let j = (e + 1) % 3;
        let di = dists[i];
        let dj = dists[j];
        if (di > 0.0 && dj < 0.0) || (di < 0.0 && dj > 0.0) {
            let frac = di / (di - dj);
            let p = verts[i] + (verts[j] - verts[i]) * frac;
            let t = (p - line_origin).dot(line_dir);
            t_min = t_min.min(t);
            t_max = t_max.max(t);
            hits += 1;
        } else if di == 0.0 {
            let t = (verts[i] - line_origin).dot(line_dir);
            t_min = t_min.min(t);
            t_max = t_max.max(t);
            hits += 1;
        }
    }
    if hits >= 2 && t_max >= t_min {
        Some((t_min, t_max))
    } else {
        None
    }
}

/// Exact Möller (1997) non-coplanar triangle-triangle crossing test.
///
/// Rejects:
/// - Degenerate triangles
/// - Coplanar / nearly-coplanar triangles (flush face contact)
/// - Grazing / edge-touching triangles where all 3 vertices of either triangle lie on one side
///   of the other triangle's plane within `geom_eps` (default `1e-5` m = 0.01 mm).
///
/// Because `geom_eps` is tiny (0.01 mm) rather than the user's penetration tolerance (e.g. 1.0 mm),
/// dense meshes with sub-millimeter triangles crossing another surface are reliably detected
/// without suffering from the strict-straddling blind spot; macroscopic penetration depth is
/// evaluated separately across the full pair.
pub fn tri_tri_crossing(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
    geom_eps: f32,
) -> Option<(Vec3, Vec3)> {
    // Plane of B
    let nb_raw = (b1 - b0).cross(b2 - b0);
    let nb_len = nb_raw.length();
    if nb_len < 1e-12 {
        return None;
    }
    let nb = nb_raw / nb_len;
    let da0 = (a0 - b0).dot(nb);
    let da1 = (a1 - b0).dot(nb);
    let da2 = (a2 - b0).dot(nb);

    // Must have vertices strictly on BOTH sides of plane B beyond `geom_eps`
    let a_pos = da0.max(da1).max(da2);
    let a_neg = da0.min(da1).min(da2);
    if a_pos <= geom_eps || a_neg >= -geom_eps {
        return None;
    }

    // Plane of A
    let na_raw = (a1 - a0).cross(a2 - a0);
    let na_len = na_raw.length();
    if na_len < 1e-12 {
        return None;
    }
    let na = na_raw / na_len;
    let db0 = (b0 - a0).dot(na);
    let db1 = (b1 - a0).dot(na);
    let db2 = (b2 - a0).dot(na);

    // Must have vertices strictly on BOTH sides of plane A beyond `geom_eps`
    let b_pos = db0.max(db1).max(db2);
    let b_neg = db0.min(db1).min(db2);
    if b_pos <= geom_eps || b_neg >= -geom_eps {
        return None;
    }

    // Intersection line of the two planes: dir = na x nb
    let line_dir_raw = na.cross(nb);
    let line_dir_len = line_dir_raw.length();
    if line_dir_len < 1e-6 {
        // Coplanar / parallel planes
        return None;
    }
    let line_dir = line_dir_raw / line_dir_len;

    // Find a point on the intersection line by intersecting an edge of A with plane B
    let line_origin = if (da0 > 0.0) != (da1 > 0.0) {
        a0 + (a1 - a0) * (da0 / (da0 - da1))
    } else if (da1 > 0.0) != (da2 > 0.0) {
        a1 + (a2 - a1) * (da1 / (da1 - da2))
    } else {
        a2 + (a0 - a2) * (da2 / (da2 - da0))
    };

    let (ta0, ta1) = compute_crossing_interval(a0, a1, a2, da0, da1, da2, line_origin, line_dir)?;
    let (tb0, tb1) = compute_crossing_interval(b0, b1, b2, db0, db1, db2, line_origin, line_dir)?;

    let t_start = ta0.max(tb0);
    let t_end = ta1.min(tb1);
    if t_end - t_start <= geom_eps {
        return None;
    }

    Some((
        line_origin + line_dir * t_start,
        line_origin + line_dir * t_end,
    ))
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
pub fn closest_point_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Closest points `(q1, q2)` between line segments `(p1, q1_end)` and `(p2, q2_end)`.
fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// Exact squared minimum distance between two 3D triangles, returning `(dist_sq, pt_a, pt_b)`.
pub fn tri_tri_distance_sq(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
) -> (f32, Vec3, Vec3) {
    // Quick crossing check -> 0 distance if triangles intersect
    if let Some((p0, p1)) = tri_tri_crossing(a0, a1, a2, b0, b1, b2, 1e-7) {
        let mid = (p0 + p1) * 0.5;
        return (0.0, mid, mid);
    }

    let mut best_d2 = f32::INFINITY;
    let mut best_pa = a0;
    let mut best_pb = b0;

    let va = [a0, a1, a2];
    let vb = [b0, b1, b2];

    // Vertex-to-triangle candidates (6)
    for &p in &va {
        let q = closest_point_on_tri(p, b0, b1, b2);
        let d2 = p.distance_squared(q);
        if d2 < best_d2 {
            best_d2 = d2;
            best_pa = p;
            best_pb = q;
        }
    }
    for &q in &vb {
        let p = closest_point_on_tri(q, a0, a1, a2);
        let d2 = p.distance_squared(q);
        if d2 < best_d2 {
            best_d2 = d2;
            best_pa = p;
            best_pb = q;
        }
    }

    // Edge-to-edge candidates (9)
    for i in 0..3 {
        let ea0 = va[i];
        let ea1 = va[(i + 1) % 3];
        for j in 0..3 {
            let eb0 = vb[j];
            let eb1 = vb[(j + 1) % 3];
            let (p, q) = closest_points_segments(ea0, ea1, eb0, eb1);
            let d2 = p.distance_squared(q);
            if d2 < best_d2 {
                best_d2 = d2;
                best_pa = p;
                best_pb = q;
            }
        }
    }

    (best_d2, best_pa, best_pb)
}

/// Deterministic dual-BVH traversal collecting all non-coplanar triangle crossings between `bvh_a`
/// and `bvh_b`, bounded strictly by `pair_budget` and `scene_budget`.
pub fn bvh_find_crossings(
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    geom_eps: f32,
    pair_budget: PairBudget,
    scene_budget: &mut SceneBudget,
) -> PairOverlapResult {
    let mut crossings = Vec::new();
    let mut node_visits = 0usize;
    let mut tri_tests = 0usize;
    let mut budget_capped = false;

    if bvh_a.nodes.is_empty() || bvh_b.nodes.is_empty() {
        return PairOverlapResult {
            crossings,
            node_visits,
            tri_tests,
            budget_capped,
        };
    }

    // Explicit deterministic LIFO stack of (node_a, node_b)
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(128);
    stack.push((0, 0));

    while let Some((ia, ib)) = stack.pop() {
        if node_visits >= pair_budget.max_node_visits || scene_budget.remaining_node_visits == 0 {
            budget_capped = true;
            break;
        }
        node_visits += 1;
        scene_budget.remaining_node_visits -= 1;

        let na = bvh_a.nodes[ia];
        let nb = bvh_b.nodes[ib];
        let ba = Aabb::from_min_max(Vec3::from(na.min), Vec3::from(na.max));
        let bb = Aabb::from_min_max(Vec3::from(nb.min), Vec3::from(nb.max));
        if !ba.overlaps(&bb, geom_eps) {
            continue;
        }

        let a_leaf = na.count > 0;
        let b_leaf = nb.count > 0;

        if a_leaf && b_leaf {
            let fa = na.left_or_first as usize;
            let ea = fa + na.count as usize;
            let fb = nb.left_or_first as usize;
            let eb = fb + nb.count as usize;

            'leaf: for &pa in &bvh_a.prim_indices[fa..ea] {
                let ta = bvh_a.tris[pa as usize];
                let ta_box = ta.aabb();
                for &pb in &bvh_b.prim_indices[fb..eb] {
                    if tri_tests >= pair_budget.max_tri_tests || scene_budget.remaining_tri_tests == 0
                    {
                        budget_capped = true;
                        break 'leaf;
                    }
                    tri_tests += 1;
                    scene_budget.remaining_tri_tests -= 1;

                    let tb = bvh_b.tris[pb as usize];
                    if !ta_box.overlaps(&tb.aabb(), geom_eps) {
                        continue;
                    }
                    if let Some((p0, p1)) =
                        tri_tri_crossing(ta.v0, ta.v1, ta.v2, tb.v0, tb.v1, tb.v2, geom_eps)
                    {
                        crossings.push(TriCrossing {
                            tri_a: pa as usize,
                            tri_b: pb as usize,
                            p0,
                            p1,
                        });
                    }
                }
            }
            if budget_capped {
                break;
            }
        } else if !a_leaf && (b_leaf || ba.surface_area() >= bb.surface_area()) {
            let left = na.left_or_first as usize;
            // Push right then left for deterministic left-first traversal
            stack.push((left + 1, ib));
            stack.push((left, ib));
        } else {
            let left = nb.left_or_first as usize;
            stack.push((ia, left + 1));
            stack.push((ia, left));
        }
    }

    PairOverlapResult {
        crossings,
        node_visits,
        tri_tests,
        budget_capped,
    }
}

/// Fast deterministic early-exit dual-BVH probe: returns `true` as soon as ANY non-coplanar
/// triangle crossing is found between `bvh_a` and `bvh_b` (within `pair_budget` and `scene_budget`).
/// Used during contact-graph construction so dense meshes (`subd_loft`, `sdf`, `cutout_mesh`)
/// connect in microseconds without exhausting distance-traversal budgets.
pub fn bvh_has_any_crossing(
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    geom_eps: f32,
    pair_budget: PairBudget,
    scene_budget: &mut SceneBudget,
) -> bool {
    if bvh_a.nodes.is_empty() || bvh_b.nodes.is_empty() {
        return false;
    }

    let mut node_visits = 0usize;
    let mut tri_tests = 0usize;
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(128);
    stack.push((0, 0));

    while let Some((ia, ib)) = stack.pop() {
        if node_visits >= pair_budget.max_node_visits || scene_budget.remaining_node_visits == 0 {
            return false;
        }
        node_visits += 1;
        scene_budget.remaining_node_visits -= 1;

        let na = bvh_a.nodes[ia];
        let nb = bvh_b.nodes[ib];
        let ba = Aabb::from_min_max(Vec3::from(na.min), Vec3::from(na.max));
        let bb = Aabb::from_min_max(Vec3::from(nb.min), Vec3::from(nb.max));
        if !ba.overlaps(&bb, geom_eps) {
            continue;
        }

        let a_leaf = na.count > 0;
        let b_leaf = nb.count > 0;

        if a_leaf && b_leaf {
            let fa = na.left_or_first as usize;
            let ea = fa + na.count as usize;
            let fb = nb.left_or_first as usize;
            let eb = fb + nb.count as usize;

            for &pa in &bvh_a.prim_indices[fa..ea] {
                let ta = bvh_a.tris[pa as usize];
                let ta_box = ta.aabb();
                for &pb in &bvh_b.prim_indices[fb..eb] {
                    if tri_tests >= pair_budget.max_tri_tests
                        || scene_budget.remaining_tri_tests == 0
                    {
                        return false;
                    }
                    tri_tests += 1;
                    scene_budget.remaining_tri_tests -= 1;

                    let tb = bvh_b.tris[pb as usize];
                    if !ta_box.overlaps(&tb.aabb(), geom_eps) {
                        continue;
                    }
                    if tri_tri_crossing(ta.v0, ta.v1, ta.v2, tb.v0, tb.v1, tb.v2, geom_eps)
                        .is_some()
                    {
                        return true;
                    }
                }
            }
        } else if !a_leaf && (b_leaf || ba.surface_area() >= bb.surface_area()) {
            let left = na.left_or_first as usize;
            stack.push((left + 1, ib));
            stack.push((left, ib));
        } else {
            let left = nb.left_or_first as usize;
            stack.push((ia, left + 1));
            stack.push((ia, left));
        }
    }

    false
}

/// Deterministic dual-BVH minimum-distance query with upper-bound pruning (`max_dist`).
/// Returns `None` if the two meshes are provably separated by strictly more than `max_dist`.
pub fn bvh_min_distance(
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    max_dist: f32,
    early_stop_dist: f32,
    pair_budget: PairBudget,
    scene_budget: &mut SceneBudget,
) -> Option<PairDistanceResult> {
    if bvh_a.nodes.is_empty() || bvh_b.nodes.is_empty() {
        return None;
    }

    let root_a = Aabb::from_min_max(Vec3::from(bvh_a.nodes[0].min), Vec3::from(bvh_a.nodes[0].max));
    let root_b = Aabb::from_min_max(Vec3::from(bvh_b.nodes[0].min), Vec3::from(bvh_b.nodes[0].max));
    let mut best_d2 = max_dist * max_dist;
    let early_d2 = early_stop_dist * early_stop_dist;
    if aabb_distance_sq(&root_a, &root_b) > best_d2 {
        return None;
    }

    let mut found = false;
    let mut best_pa = Vec3::ZERO;
    let mut best_pb = Vec3::ZERO;
    let mut node_visits = 0usize;
    let mut tri_tests = 0usize;
    let mut budget_capped = false;

    let mut stack: Vec<(usize, usize, f32)> = Vec::with_capacity(128);
    stack.push((0, 0, aabb_distance_sq(&root_a, &root_b)));

    while let Some((ia, ib, lb_d2)) = stack.pop() {
        if lb_d2 > best_d2 {
            continue;
        }
        if node_visits >= pair_budget.max_node_visits || scene_budget.remaining_node_visits == 0 {
            budget_capped = true;
            break;
        }
        node_visits += 1;
        scene_budget.remaining_node_visits -= 1;

        let na = bvh_a.nodes[ia];
        let nb = bvh_b.nodes[ib];
        let a_leaf = na.count > 0;
        let b_leaf = nb.count > 0;

        if a_leaf && b_leaf {
            let fa = na.left_or_first as usize;
            let ea = fa + na.count as usize;
            let fb = nb.left_or_first as usize;
            let eb = fb + nb.count as usize;

            'leaf: for &pa in &bvh_a.prim_indices[fa..ea] {
                let ta = bvh_a.tris[pa as usize];
                let ta_box = ta.aabb();
                for &pb in &bvh_b.prim_indices[fb..eb] {
                    if tri_tests >= pair_budget.max_tri_tests || scene_budget.remaining_tri_tests == 0
                    {
                        budget_capped = true;
                        break 'leaf;
                    }
                    let tb = bvh_b.tris[pb as usize];
                    if aabb_distance_sq(&ta_box, &tb.aabb()) > best_d2 {
                        continue;
                    }
                    tri_tests += 1;
                    scene_budget.remaining_tri_tests -= 1;

                    let (d2, qa, qb) =
                        tri_tri_distance_sq(ta.v0, ta.v1, ta.v2, tb.v0, tb.v1, tb.v2);
                    if d2 <= best_d2 {
                        best_d2 = d2;
                        best_pa = qa;
                        best_pb = qb;
                        found = true;
                        if best_d2 <= early_d2 {
                            break 'leaf;
                        }
                    }
                }
            }
            if budget_capped || (found && best_d2 <= early_d2) {
                break;
            }
        } else {
            let ba = Aabb::from_min_max(Vec3::from(na.min), Vec3::from(na.max));
            let bb = Aabb::from_min_max(Vec3::from(nb.min), Vec3::from(nb.max));
            let (c1, c2) = if !a_leaf && (b_leaf || ba.surface_area() >= bb.surface_area()) {
                let l = na.left_or_first as usize;
                ((l, ib), (l + 1, ib))
            } else {
                let l = nb.left_or_first as usize;
                ((ia, l), (ia, l + 1))
            };
            let b1a = Aabb::from_min_max(
                Vec3::from(bvh_a.nodes[c1.0].min),
                Vec3::from(bvh_a.nodes[c1.0].max),
            );
            let b1b = Aabb::from_min_max(
                Vec3::from(bvh_b.nodes[c1.1].min),
                Vec3::from(bvh_b.nodes[c1.1].max),
            );
            let b2a = Aabb::from_min_max(
                Vec3::from(bvh_a.nodes[c2.0].min),
                Vec3::from(bvh_a.nodes[c2.0].max),
            );
            let b2b = Aabb::from_min_max(
                Vec3::from(bvh_b.nodes[c2.1].min),
                Vec3::from(bvh_b.nodes[c2.1].max),
            );
            let d1 = aabb_distance_sq(&b1a, &b1b);
            let d2 = aabb_distance_sq(&b2a, &b2b);
            // Visit closer child first (push farther child first onto LIFO stack)
            if d1 <= d2 {
                if d2 <= best_d2 {
                    stack.push((c2.0, c2.1, d2));
                }
                if d1 <= best_d2 {
                    stack.push((c1.0, c1.1, d1));
                }
            } else {
                if d1 <= best_d2 {
                    stack.push((c1.0, c1.1, d1));
                }
                if d2 <= best_d2 {
                    stack.push((c2.0, c2.1, d2));
                }
            }
        }
    }

    if found {
        Some(PairDistanceResult {
            dist: best_d2.sqrt(),
            point_a: best_pa,
            point_b: best_pb,
            node_visits,
            tri_tests,
            budget_capped,
        })
    } else if budget_capped {
        // Conservative fallback when budget ran out before finding a closer pair
        None
    } else {
        None
    }
}

/// Deterministic ray-parity containment check: returns true if `point` is strictly inside the
/// closed mesh represented by `bvh` (tested with 2 irrational-direction rays for robustness).
pub fn bvh_contains_point(bvh: &Bvh, point: Vec3) -> bool {
    if bvh.nodes.is_empty() || bvh.tris.len() < 4 {
        return false;
    }
    let root = Aabb::from_min_max(Vec3::from(bvh.nodes[0].min), Vec3::from(bvh.nodes[0].max));
    if point.x <= root.min.x
        || point.x >= root.max.x
        || point.y <= root.min.y
        || point.y >= root.max.y
        || point.z <= root.min.z
        || point.z >= root.max.z
    {
        return false;
    }
    let dirs = [
        Vec3::new(0.731_053, 0.517_289, 0.444_912).normalize(),
        Vec3::new(-0.391_771, 0.812_443, -0.431_685).normalize(),
    ];
    let mut inside_votes = 0usize;
    for dir in dirs {
        let mut hits = count_ray_hits(bvh, point, dir);
        // Deduplicate hits at nearly identical t (shared edges)
        hits.sort_by(|a, b| a.total_cmp(b));
        let mut unique = 0usize;
        let mut last_t = -1.0f32;
        for t in hits {
            if t - last_t > 1e-5 {
                unique += 1;
                last_t = t;
            }
        }
        if unique % 2 == 1 {
            inside_votes += 1;
        }
    }
    inside_votes == 2
}

fn count_ray_hits(bvh: &Bvh, origin: Vec3, dir: Vec3) -> Vec<f32> {
    let mut out = Vec::new();
    let inv_dir = Vec3::new(
        if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12 },
        if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12 },
        if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12 },
    );
    let mut stack = [0usize; 64];
    let mut sp = 1usize;
    stack[0] = 0;
    while sp > 0 {
        sp -= 1;
        let node = bvh.nodes[stack[sp]];
        let aabb = Aabb::from_min_max(Vec3::from(node.min), Vec3::from(node.max));
        if aabb.intersect_ray(origin, inv_dir, 1.0e6).is_none() {
            continue;
        }
        if node.count > 0 {
            let first = node.left_or_first as usize;
            let end = first + node.count as usize;
            for &pi in &bvh.prim_indices[first..end] {
                let tri = bvh.tris[pi as usize];
                if let Some((t, _, _)) =
                    crate::bvh::intersect_tri(origin, dir, tri.v0, tri.v1, tri.v2)
                {
                    if t > 1e-5 {
                        out.push(t);
                    }
                }
            }
        } else {
            let left = node.left_or_first as usize;
            if sp + 2 <= 64 {
                stack[sp] = left + 1;
                stack[sp + 1] = left;
                sp += 2;
            }
        }
    }
    out
}

/// Estimate macroscopic penetration depth (in meters) and representative focus point/normal for a
/// pair of meshes with non-empty `crossings`.
///
/// Combines:
/// 1. Multi-axis SAT projection overlap across world axes `{X, Y, Z}` and up to 16 deduplicated
///    normals from the crossed triangles.
/// 2. Local inward vertex depth behind crossed triangle planes (handles hollow/concave shells and
///    dense meshes with small triangles without any strict-straddling blind spot!).
///
/// Returns `(depth_m, focus_point, contact_normal)`.
pub fn estimate_penetration_depth(
    tris_a: &[BvhTri],
    tris_b: &[BvhTri],
    bounds_a: &Aabb,
    bounds_b: &Aabb,
    crossings: &[TriCrossing],
) -> (f32, Vec3, Vec3) {
    let ov_aabb = aabb_intersection(bounds_a, bounds_b).unwrap_or(*bounds_a);

    // 1. Focus point = deterministic centroid of crossing segment midpoints
    let mut sum_p = Vec3::ZERO;
    let mut crossed_a_set = BTreeSet::new();
    let mut crossed_b_set = BTreeSet::new();
    for c in crossings {
        sum_p += (c.p0 + c.p1) * 0.5;
        crossed_a_set.insert(c.tri_a);
        crossed_b_set.insert(c.tri_b);
    }
    let focus_point = sum_p / (crossings.len().max(1) as f32);

    // 2. Collect candidate vertices of A and B inside `ov_aabb` (plus crossed triangle vertices)
    let mut a_loc = collect_local_points(tris_a, &ov_aabb, &crossed_a_set);
    let mut b_loc = collect_local_points(tris_b, &ov_aabb, &crossed_b_set);
    for c in crossings {
        a_loc.push(c.p0);
        a_loc.push(c.p1);
        b_loc.push(c.p0);
        b_loc.push(c.p1);
    }

    // 3. Local inward depth of A behind crossed faces of B, and B behind crossed faces of A
    let (depth_a_into_b, norm_b) = max_inward_depth(&a_loc, tris_b, &crossed_b_set);
    let (depth_b_into_a, norm_a) = max_inward_depth(&b_loc, tris_a, &crossed_a_set);

    // 4. Multi-axis SAT overlap: O(1) exact world axes from AABBs + up to 8 distinct crossed face normals
    let ov_ext = aabb_overlap_extent(bounds_a, bounds_b);
    let mut sat_min = ov_ext.x.max(0.0);
    let mut sat_norm = Vec3::X;
    if ov_ext.y.max(0.0) < sat_min {
        sat_min = ov_ext.y.max(0.0);
        sat_norm = Vec3::Y;
    }
    if ov_ext.z.max(0.0) < sat_min {
        sat_min = ov_ext.z.max(0.0);
        sat_norm = Vec3::Z;
    }

    let mut axes: Vec<Vec3> = Vec::with_capacity(8);
    for &ti in crossed_a_set.iter().take(8) {
        let n = tri_face_normal(&tris_a[ti]);
        push_unique_non_cardinal_axis(&mut axes, n, 8);
    }
    for &ti in crossed_b_set.iter().take(8) {
        let n = tri_face_normal(&tris_b[ti]);
        push_unique_non_cardinal_axis(&mut axes, n, 8);
    }

    for axis in &axes {
        let (amin, amax) = project_tris(tris_a, *axis);
        let (bmin, bmax) = project_tris(tris_b, *axis);
        let ov = amax.min(bmax) - amin.max(bmin);
        if ov < sat_min {
            sat_min = ov.max(0.0);
            sat_norm = *axis;
        }
    }

    // Combine positive estimates: min(depth_a_into_b, depth_b_into_a, sat_min)
    let mut best_depth = sat_min;
    let mut best_norm = sat_norm;
    if depth_a_into_b > 1e-6 && depth_a_into_b < best_depth {
        best_depth = depth_a_into_b;
        best_norm = norm_b;
    }
    if depth_b_into_a > 1e-6 && depth_b_into_a < best_depth {
        best_depth = depth_b_into_a;
        best_norm = norm_a;
    }
    if !best_depth.is_finite() {
        best_depth = 0.0;
    }

    (best_depth, focus_point, best_norm)
}

#[inline]
fn tri_face_normal(t: &BvhTri) -> Vec3 {
    (t.v1 - t.v0).cross(t.v2 - t.v0).normalize_or_zero()
}

fn push_unique_non_cardinal_axis(axes: &mut Vec<Vec3>, n: Vec3, cap: usize) {
    if axes.len() >= cap || n.length_squared() < 0.5 {
        return;
    }
    if n.x.abs() > 0.995 || n.y.abs() > 0.995 || n.z.abs() > 0.995 {
        return;
    }
    for existing in axes.iter() {
        if existing.dot(n).abs() > 0.995 {
            return;
        }
    }
    axes.push(n);
}

fn collect_local_points(tris: &[BvhTri], ov_aabb: &Aabb, crossed: &BTreeSet<usize>) -> Vec<Vec3> {
    let mut pts = Vec::with_capacity(crossed.len() * 3 + 64);
    for &ti in crossed {
        let t = tris[ti];
        pts.push(t.v0);
        pts.push(t.v1);
        pts.push(t.v2);
    }
    // Include vertices inside `ov_aabb` (deterministic stride if very large)
    let stride = (tris.len() / 2048).max(1);
    let pad = Vec3::splat(1e-4);
    let bmin = ov_aabb.min - pad;
    let bmax = ov_aabb.max + pad;
    for t in tris.iter().step_by(stride) {
        for v in [t.v0, t.v1, t.v2] {
            if v.x >= bmin.x
                && v.x <= bmax.x
                && v.y >= bmin.y
                && v.y <= bmax.y
                && v.z >= bmin.z
                && v.z <= bmax.z
            {
                pts.push(v);
            }
        }
    }
    pts
}

fn max_inward_depth(
    other_pts: &[Vec3],
    tris: &[BvhTri],
    crossed: &BTreeSet<usize>,
) -> (f32, Vec3) {
    let mut crossed_faces: Vec<(BvhTri, Vec3)> = Vec::with_capacity(crossed.len().min(64));
    let c_stride = (crossed.len() / 64).max(1);
    for &ti in crossed.iter().step_by(c_stride).take(64) {
        let t = tris[ti];
        let n = tri_face_normal(&t);
        if n.length_squared() >= 0.5 {
            crossed_faces.push((t, n));
        }
    }
    if crossed_faces.is_empty() {
        return (0.0, Vec3::Y);
    }

    let p_stride = (other_pts.len() / 512).max(1);
    let mut max_d = 0.0f32;
    let mut best_n = Vec3::Y;
    for &p in other_pts.iter().step_by(p_stride) {
        let mut nearest_d2 = f32::INFINITY;
        let mut nearest_inward = 0.0f32;
        let mut nearest_n = Vec3::Y;
        for &(t, n) in &crossed_faces {
            let cp = closest_point_on_tri(p, t.v0, t.v1, t.v2);
            let d2 = p.distance_squared(cp);
            let inward = (-(p - t.v0).dot(n)).max(0.0);
            if d2 < nearest_d2 - 1e-10
                || ((d2 - nearest_d2).abs() <= 1e-10 && inward < nearest_inward)
            {
                nearest_d2 = d2;
                nearest_inward = inward;
                nearest_n = n;
            }
        }
        if nearest_inward > max_d {
            max_d = nearest_inward;
            best_n = nearest_n;
        }
    }
    (max_d, best_n)
}

fn project_tris(tris: &[BvhTri], axis: Vec3) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for t in tris {
        for v in [t.v0, t.v1, t.v2] {
            let d = v.dot(axis);
            if d < lo {
                lo = d;
            }
            if d > hi {
                hi = d;
            }
        }
    }
    (lo, hi)
}

/// Resolve an `UnverifiedMesh` via position-welded boundary auditing; preserves explicit tags.
pub fn effective_provenance(mesh: &crate::mesh::Mesh) -> crate::mesh::SolidProvenance {
    use crate::mesh::SolidProvenance;
    match mesh.provenance {
        SolidProvenance::UnverifiedMesh => {
            if mesh.audit_welded_closed_solid() {
                SolidProvenance::ClosedSolid
            } else {
                SolidProvenance::OpenSheet
            }
        }
        other => other,
    }
}

/// Estimate local wall thickness of a thin shell by probing inward along `inward_dir`.
pub fn local_shell_thickness(
    bvh: &Bvh,
    p: Vec3,
    inward_dir: Vec3,
    max_probe: f32,
) -> Option<f32> {
    let dir = inward_dir.normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return None;
    }
    let eps = 1e-4_f32.min(max_probe * 0.1);
    bvh.intersect_ray(p + dir * eps, dir, max_probe)
        .map(|hit| hit.t + eps)
}

/// Provenance-gated Generalized Winding Number (GWN) containment test for a single point.
///
/// Only evaluates GWN on `ClosedSolid` or `ThinShell`; returns `(false, false)` for `OpenSheet`
/// and `UnverifiedMesh` (callers should resolve `UnverifiedMesh` via `effective_provenance` first).
pub fn bvh_contains_point_gwn(
    bvh: &Bvh,
    point: Vec3,
    provenance: crate::mesh::SolidProvenance,
    visit_cap: u32,
) -> (bool, bool) {
    use crate::mesh::SolidProvenance;
    if !matches!(
        provenance,
        SolidProvenance::ClosedSolid | SolidProvenance::ThinShell
    ) {
        return (false, false);
    }
    if bvh.nodes.is_empty() || bvh.tris.len() < 4 {
        return (false, false);
    }
    let root = Aabb::from_min_max(Vec3::from(bvh.nodes[0].min), Vec3::from(bvh.nodes[0].max));
    if point.x < root.min.x
        || point.x > root.max.x
        || point.y < root.min.y
        || point.y > root.max.y
        || point.z < root.min.z
        || point.z > root.max.z
    {
        return (false, false);
    }
    let (w, capped) = bvh.winding_number(point, visit_cap);
    (w >= 0.5, capped)
}

/// Deterministic, provenance-gated, thickness-aware containment check testing whether `inner_bvh`
/// lies inside `outer_bvh` (used when AABBs overlap with zero surface crossings).
///
/// Samples up to 8 deterministic surface points on `inner_bvh`, nudges inward capped at
/// `min(0.25 * local_thickness, 1e-3)` for `ThinShell` so thin walls never tunnel through their
/// back face, and evaluates `outer_bvh.winding_number(q, visit_cap)`.
///
/// Returns `(Some(witness_point), any_capped)` if `inner_bvh` is contained inside `outer_bvh`.
pub fn check_mesh_containment_gwn(
    inner_bvh: &Bvh,
    inner_prov: crate::mesh::SolidProvenance,
    outer_bvh: &Bvh,
    outer_prov: crate::mesh::SolidProvenance,
    visit_cap: u32,
) -> (Option<Vec3>, bool) {
    use crate::mesh::SolidProvenance;
    if !matches!(
        outer_prov,
        SolidProvenance::ClosedSolid | SolidProvenance::ThinShell
    ) {
        return (None, false);
    }
    if inner_bvh.tris.is_empty() || outer_bvh.nodes.is_empty() {
        return (None, false);
    }
    let inner_root = Aabb::from_min_max(
        Vec3::from(inner_bvh.nodes[0].min),
        Vec3::from(inner_bvh.nodes[0].max),
    );
    let outer_root = Aabb::from_min_max(
        Vec3::from(outer_bvh.nodes[0].min),
        Vec3::from(outer_bvh.nodes[0].max),
    );
    if !inner_root.overlaps(&outer_root, 0.0) {
        return (None, false);
    }

    // Deterministically pick up to 8 representative (point, outward_normal) samples on inner_bvh:
    // 6 extremal vertices along +/-X, +/-Y, +/-Z + centroid-closest vertex + first triangle centroid.
    let center = inner_root.center();
    let mut best_ext = [(Vec3::ZERO, Vec3::Y, f32::NEG_INFINITY); 6];
    let mut best_center_d2 = f32::INFINITY;
    let mut best_center_pt = (inner_bvh.tris[0].centroid(), tri_face_normal(&inner_bvh.tris[0]));
    let dirs = [
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
    ];
    for t in &inner_bvh.tris {
        let fnrm = tri_face_normal(t);
        for (p, n) in [(t.v0, t.n0), (t.v1, t.n1), (t.v2, t.n2)] {
            let n_use = if n.length_squared() > 0.25 { n.normalize() } else { fnrm };
            for k in 0..6 {
                let proj = p.dot(dirs[k]);
                if proj > best_ext[k].2 {
                    best_ext[k] = (p, n_use, proj);
                }
            }
            let d2 = p.distance_squared(center);
            if d2 < best_center_d2 {
                best_center_d2 = d2;
                best_center_pt = (p, n_use);
            }
        }
    }

    let mut samples: Vec<(Vec3, Vec3)> = Vec::with_capacity(8);
    samples.push(best_center_pt);
    samples.push((
        inner_bvh.tris[0].centroid(),
        tri_face_normal(&inner_bvh.tris[0]),
    ));
    for (p, n, score) in best_ext {
        if score.is_finite() {
            samples.push((p, n));
        }
    }

    let inner_diag = inner_root.extent().length().max(1e-4);
    let mut inside_count = 0usize;
    let mut first_inside: Option<Vec3> = None;
    let mut any_capped = false;

    for (p, n_out) in &samples {
        let nudge = match inner_prov {
            SolidProvenance::ThinShell => {
                if let Some(thick) =
                    local_shell_thickness(inner_bvh, *p, -*n_out, (inner_diag * 0.5).max(0.05))
                {
                    (0.25 * thick).min(1e-3)
                } else {
                    0.0
                }
            }
            SolidProvenance::ClosedSolid => (inner_diag * 0.005).min(5e-4),
            SolidProvenance::OpenSheet | SolidProvenance::UnverifiedMesh => 0.0,
        };
        let q = *p - (*n_out) * nudge;
        let (inside, capped) = bvh_contains_point_gwn(outer_bvh, q, outer_prov, visit_cap);
        any_capped |= capped;
        if inside {
            inside_count += 1;
            if first_inside.is_none() {
                first_inside = Some(q);
            }
        }
    }

    // Require majority agreement so a single grazing vertex never triggers a false containment.
    let needed = (samples.len() / 2).max(1);
    if inside_count >= needed {
        (first_inside, any_capped)
    } else {
        (None, any_capped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{bake_ao_and_curvature, Mesh, SolidProvenance, Vertex};
    use crate::primitives::{make_ball, make_band, make_box, make_cyl};
    use glam::{Mat4, Vec2};

    #[test]
    fn test_flush_boxes_zero_crossings() {
        // Two 1m boxes sitting flush on y=0, rotated 35 deg around Z
        let rot = Mat4::from_rotation_z(35.0f32.to_radians());
        let a = make_box(1.0, 1.0, 1.0, 0.0, 1, 50.0)
            .unwrap()
            .transform(rot * Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)));
        let b = make_box(1.0, 1.0, 1.0, 0.0, 1, 50.0)
            .unwrap()
            .transform(rot * Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)));
        let ba = Bvh::build_from_mesh(&a);
        let bb = Bvh::build_from_mesh(&b);
        let mut sb = SceneBudget::default();
        let res = bvh_find_crossings(&ba, &bb, 1e-5, PairBudget::default(), &mut sb);
        assert!(
            res.crossings.is_empty(),
            "rotated flush boxes should have zero crossings, got {}",
            res.crossings.len()
        );
    }

    #[test]
    fn test_dense_sphere_wall_penetration_depth() {
        // High-res sphere (radius 0.10, n=48 => tiny ~3mm triangles!) penetrating flat box by 15 mm
        let wall = make_box(2.0, 2.0, 0.2, 0.0, 1, 50.0)
            .unwrap()
            .transform(Mat4::from_translation(Vec3::new(0.0, 0.0, -0.1))); // front face at z = 0
        let sphere = make_ball(0.10, 0.10, 0.10, 48)
            .unwrap()
            .transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.085))); // z in [-0.015, +0.185]
        let ba = Bvh::build_from_mesh(&wall);
        let bb = Bvh::build_from_mesh(&sphere);
        let mut sb = SceneBudget::default();
        let res = bvh_find_crossings(&ba, &bb, 1e-5, PairBudget::default(), &mut sb);
        assert!(
            !res.crossings.is_empty(),
            "dense sphere penetrating wall must be detected"
        );
        let (depth_m, pt, _) =
            estimate_penetration_depth(&ba.tris, &bb.tris, &wall.bounds, &sphere.bounds, &res.crossings);
        let depth_mm = depth_m * 1000.0;
        assert!(
            (depth_mm - 15.0).abs() < 1.0,
            "expected ~15.0 mm penetration depth, got {depth_mm:.2} mm (pt={pt:?})"
        );
    }

    #[test]
    fn test_bvh_min_distance_exact() {
        let a = make_box(0.2, 0.2, 0.2, 0.0, 1, 50.0)
            .unwrap()
            .transform(Mat4::from_translation(Vec3::new(0.0, 0.1, 0.0)));
        let b = make_box(0.2, 0.2, 0.2, 0.0, 1, 50.0)
            .unwrap()
            .transform(Mat4::from_translation(Vec3::new(0.0, 0.35, 0.0))); // 50 mm gap (0.20 to 0.25)
        let ba = Bvh::build_from_mesh(&a);
        let bb = Bvh::build_from_mesh(&b);
        let mut sb = SceneBudget::default();
        let res = bvh_min_distance(&ba, &bb, 1.0, 1e-5, PairBudget::default(), &mut sb)
            .expect("should find distance");
        assert!(
            (res.dist * 1000.0 - 50.0).abs() < 0.1,
            "expected 50.0 mm gap, got {:.3} mm",
            res.dist * 1000.0
        );
    }

    #[test]
    fn test_surface_stats_flat_smooth_vs_beveled() {
        // 1. Flat open quad sheet -> edge == 0, cavity == 0
        let verts = vec![
            Vertex::new(Vec3::new(-1.0, 0.0, -1.0), Vec3::Y, Vec2::new(0.0, 0.0)),
            Vertex::new(Vec3::new(1.0, 0.0, -1.0), Vec3::Y, Vec2::new(1.0, 0.0)),
            Vertex::new(Vec3::new(1.0, 0.0, 1.0), Vec3::Y, Vec2::new(1.0, 1.0)),
            Vertex::new(Vec3::new(-1.0, 0.0, 1.0), Vec3::Y, Vec2::new(0.0, 1.0)),
        ];
        let mut flat = Mesh::new(verts, vec![0, 2, 1, 0, 3, 2]).unwrap();
        bake_ao_and_curvature(&mut flat, 16);
        assert_eq!(flat.surface_stats.curv_inv_span, 0.0, "flat sheet must have zero edge span");
        assert_eq!(flat.surface_stats.cav_inv_span, 0.0, "flat sheet must have zero cavity span");
        for v in &flat.vertices {
            assert_eq!(flat.surface_stats.normalized_edge(v.curv), 0.0);
            assert_eq!(flat.surface_stats.normalized_cavity(v.ao, v.curv), 0.0);
        }

        // 2. Smooth convex sphere -> unoccluded (cavity == 0) and uniform curvature (edge == 0)
        let mut sphere = make_ball(0.5, 0.5, 0.5, 32).unwrap();
        bake_ao_and_curvature(&mut sphere, 16);
        assert_eq!(
            sphere.surface_stats.cav_inv_span, 0.0,
            "convex sphere must have zero cavity"
        );
        let max_sphere_edge = sphere
            .vertices
            .iter()
            .map(|v| sphere.surface_stats.normalized_edge(v.curv))
            .fold(0.0f32, f32::max);
        assert!(
            max_sphere_edge < 0.05,
            "smooth sphere should have near-zero edge signal, got {max_sphere_edge}"
        );

        // 3. Beveled box -> sharp contrast between flat faces and beveled corners -> edge > 0
        let mut b_box = make_box(1.0, 1.0, 1.0, 0.08, 4, 50.0).unwrap();
        bake_ao_and_curvature(&mut b_box, 16);
        assert!(
            b_box.surface_stats.curv_inv_span > 0.0,
            "beveled box must produce positive curv_inv_span, got {:?}",
            b_box.surface_stats
        );
        let max_box_edge = b_box
            .vertices
            .iter()
            .map(|v| b_box.surface_stats.normalized_edge(v.curv))
            .fold(0.0f32, f32::max);
        assert!(
            max_box_edge > 0.5,
            "beveled box corners should yield strong edge > 0.5, got {max_box_edge}"
        );
    }

    #[test]
    fn test_uv_split_cylinder_passes_welded_closed_solid_audit() {
        let cyl = make_cyl(0.25, 0.8, 0.25, 0.01, 32, 50.0).unwrap();
        assert_eq!(cyl.provenance, SolidProvenance::ClosedSolid);
        assert!(
            cyl.audit_welded_closed_solid(),
            "UV-split beveled cylinder must pass position-welded closed-solid audit"
        );

        // Open sheet must fail welded closed-solid audit
        let open = Mesh::new(
            vec![
                Vertex::new(Vec3::new(0.0, 0.0, 0.0), Vec3::Y, Vec2::ZERO),
                Vertex::new(Vec3::new(1.0, 0.0, 0.0), Vec3::Y, Vec2::X),
                Vertex::new(Vec3::new(0.0, 0.0, 1.0), Vec3::Y, Vec2::Y),
            ],
            vec![0, 1, 2],
        )
        .unwrap();
        assert!(!open.audit_welded_closed_solid());
    }

    #[test]
    fn test_gwn_containment_closed_solid_and_thin_shell() {
        // Inner small box completely inside outer large box -> detected by GWN
        let outer = make_box(1.0, 1.0, 1.0, 0.0, 1, 50.0).unwrap();
        let inner = make_box(0.2, 0.2, 0.2, 0.0, 1, 50.0).unwrap();
        let b_out = Bvh::build_from_mesh(&outer);
        let b_in = Bvh::build_from_mesh(&inner);

        let (w_in, capped_in) = b_out.winding_number(Vec3::ZERO, 16_384);
        assert!(!capped_in && (w_in - 1.0).abs() < 1e-3, "center winding = {w_in}");
        let (w_out, capped_out) = b_out.winding_number(Vec3::new(2.0, 0.0, 0.0), 16_384);
        assert!(!capped_out && w_out.abs() < 1e-3, "outside winding = {w_out}");

        let (witness, capped) = check_mesh_containment_gwn(
            &b_in,
            inner.provenance,
            &b_out,
            outer.provenance,
            16_384,
        );
        assert!(!capped && witness.is_some(), "inner box must be detected inside outer box");

        // Thin hollow band enclosing an inner box in its central hole -> NOT contained in wall!
        let band = make_band(0.4, 0.5, 0.02, 48, 0.0, 360.0, 50.0).unwrap();
        assert_eq!(band.provenance, SolidProvenance::ThinShell);
        let b_band = Bvh::build_from_mesh(&band);
        let (w_hole, _) = b_band.winding_number(Vec3::ZERO, 16_384);
        assert!(
            w_hole.abs() < 0.05,
            "center of hollow band is OUTSIDE the band wall, got w={w_hole}"
        );
        let (band_witness, _) = check_mesh_containment_gwn(
            &b_in,
            inner.provenance,
            &b_band,
            band.provenance,
            16_384,
        );
        assert!(
            band_witness.is_none(),
            "box sitting inside hollow band aperture must NOT be flagged as contained in wall"
        );

        // OpenSheet must NEVER report containment
        let (open_witness, _) = check_mesh_containment_gwn(
            &b_in,
            SolidProvenance::ClosedSolid,
            &b_out,
            SolidProvenance::OpenSheet,
            16_384,
        );
        assert!(open_witness.is_none());
    }

    #[test]
    fn test_mesh_content_hash_determinism() {
        let a = make_box(0.5, 0.3, 0.2, 0.02, 3, 50.0).unwrap();
        let b = make_box(0.5, 0.3, 0.2, 0.02, 3, 50.0).unwrap();
        let c = make_box(0.51, 0.3, 0.2, 0.02, 3, 50.0).unwrap();
        assert_eq!(a.content_hash, b.content_hash);
        assert_ne!(a.content_hash, c.content_hash);

        let hit = Bvh::build_from_mesh(&a)
            .closest_point(Vec3::new(0.0, 1.0, 0.0), 5.0)
            .expect("closest point must hit top face");
        assert!((hit.dist - 0.85).abs() < 1e-4, "expected 0.85m, got {}", hit.dist);
        assert!((hit.point.y - 0.15).abs() < 1e-4);
    }
}

