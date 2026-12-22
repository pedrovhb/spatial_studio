//! Signed Distance Field (SDF) sculpting kernel + Surface Nets polygonizer.
//!
//! Enables organic smooth-blended forms (`smin`, `sdiff`, `sinter`), universal filleting (`round`),
//! hollowing (`onion`), symmetry (`mirror`), and 3D noise/Voronoi surface displacement—all outputting
//! watertight meshes with analytical SDF normals.

use glam::{Mat4, Vec2, Vec3};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::HashMap;
use studio_lang::expr::{fbm3, ridged3, value_noise3, voronoi3};

use crate::bvh::{Aabb, Bvh};
use crate::mesh::{Mesh, Vertex};
use crate::{GeomError, Result};

#[derive(Debug, Clone)]
pub enum SdfNode {
    Ball {
        center: Vec3,
        radii: Vec3,
    },
    Box {
        center: Vec3,
        half: Vec3,
        round: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        r: f32,
    },
    Torus {
        center: Vec3,
        major: f32,
        minor: f32,
    },
    Cylinder {
        center: Vec3,
        radius: f32,
        half_h: f32,
        round: f32,
    },
    Cone {
        center: Vec3,
        r_bot: f32,
        r_top: f32,
        half_h: f32,
    },
    Transform {
        inv: Mat4,
        scale: f32,
        child: Box<SdfNode>,
    },
    Mirror {
        axes: [bool; 3],
        child: Box<SdfNode>,
    },
    Round {
        radius: f32,
        child: Box<SdfNode>,
    },
    Onion {
        thickness: f32,
        child: Box<SdfNode>,
    },
    Displace {
        kind: NoiseKind,
        freq: f32,
        amp: f32,
        seed: Vec3,
        child: Box<SdfNode>,
    },
    Union(Vec<SdfNode>),
    SmoothUnion {
        k: f32,
        children: Vec<SdfNode>,
    },
    Diff {
        a: Box<SdfNode>,
        b: Box<SdfNode>,
    },
    SmoothDiff {
        k: f32,
        a: Box<SdfNode>,
        b: Box<SdfNode>,
    },
    Intersect(Vec<SdfNode>),
    SmoothIntersect {
        k: f32,
        children: Vec<SdfNode>,
    },
    /// Signed distance wrapper around an arbitrary closed triangle mesh (for hybrid CSG).
    MeshSolid {
        bvh: Bvh,
        bounds: Aabb,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum NoiseKind {
    Fbm,
    Ridged,
    Voronoi,
    Noise,
}

impl SdfNode {
    pub fn bounds(&self) -> Aabb {
        match self {
            SdfNode::Ball { center, radii } => Aabb::from_min_max(*center - *radii, *center + *radii),
            SdfNode::Box { center, half, round } => {
                let e = *half + Vec3::splat(*round);
                Aabb::from_min_max(*center - e, *center + e)
            }
            SdfNode::Capsule { a, b, r } => {
                let rv = Vec3::splat(*r);
                Aabb::from_min_max(a.min(*b) - rv, a.max(*b) + rv)
            }
            SdfNode::Torus { center, major, minor } => {
                let e = Vec3::new(*major + *minor, *minor, *major + *minor);
                Aabb::from_min_max(*center - e, *center + e)
            }
            SdfNode::Cylinder { center, radius, half_h, round } => {
                let e = Vec3::new(*radius + *round, *half_h + *round, *radius + *round);
                Aabb::from_min_max(*center - e, *center + e)
            }
            SdfNode::Cone { center, r_bot, r_top, half_h } => {
                let r = r_bot.max(*r_top);
                let e = Vec3::new(r, *half_h, r);
                Aabb::from_min_max(*center - e, *center + e)
            }
            SdfNode::Transform { inv, child, .. } => {
                let fwd = inv.inverse();
                let b = child.bounds();
                let mut out = Aabb::empty();
                for ix in [b.min.x, b.max.x] {
                    for iy in [b.min.y, b.max.y] {
                        for iz in [b.min.z, b.max.z] {
                            out.expand_point(fwd.transform_point3(Vec3::new(ix, iy, iz)));
                        }
                    }
                }
                out
            }
            SdfNode::Mirror { axes, child } => {
                let mut b = child.bounds();
                if axes[0] {
                    let m = b.min.x.abs().max(b.max.x.abs());
                    b.min.x = -m;
                    b.max.x = m;
                }
                if axes[1] {
                    let m = b.min.y.abs().max(b.max.y.abs());
                    b.min.y = -m;
                    b.max.y = m;
                }
                if axes[2] {
                    let m = b.min.z.abs().max(b.max.z.abs());
                    b.min.z = -m;
                    b.max.z = m;
                }
                b
            }
            SdfNode::Round { radius, child } => {
                let b = child.bounds();
                let r = Vec3::splat(radius.abs());
                Aabb::from_min_max(b.min - r, b.max + r)
            }
            SdfNode::Onion { thickness, child } => {
                let b = child.bounds();
                let t = Vec3::splat(thickness.abs());
                Aabb::from_min_max(b.min - t, b.max + t)
            }
            SdfNode::Displace { amp, child, .. } => {
                let b = child.bounds();
                let a = Vec3::splat(amp.abs());
                Aabb::from_min_max(b.min - a, b.max + a)
            }
            SdfNode::Union(children) => {
                let mut b = Aabb::empty();
                for c in children {
                    b.expand_aabb(c.bounds());
                }
                b
            }
            SdfNode::SmoothUnion { k, children } => {
                let mut b = Aabb::empty();
                for c in children {
                    b.expand_aabb(c.bounds());
                }
                let pad = Vec3::splat(k.abs() * 0.5);
                Aabb::from_min_max(b.min - pad, b.max + pad)
            }
            SdfNode::Diff { a, .. } | SdfNode::SmoothDiff { a, .. } => a.bounds(),
            SdfNode::Intersect(children) | SdfNode::SmoothIntersect { children, .. } => {
                children.first().map(|c| c.bounds()).unwrap_or_else(Aabb::empty)
            }
            SdfNode::MeshSolid { bounds, .. } => *bounds,
        }
    }

    pub fn eval(&self, p: Vec3) -> f32 {
        match self {
            SdfNode::Ball { center, radii } => {
                let q = p - *center;
                if (radii.x - radii.y).abs() < 1e-6 && (radii.y - radii.z).abs() < 1e-6 {
                    q.length() - radii.x
                } else {
                    // IQ ellipsoid approximation (exact zero level set, smooth gradient)
                    let k0 = (q / *radii).length();
                    let k1 = (q / (*radii * *radii)).length();
                    if k0 < 1e-8 || k1 < 1e-8 {
                        -radii.min_element()
                    } else {
                        k0 * (k0 - 1.0) / k1
                    }
                }
            }
            SdfNode::Box { center, half, round } => {
                let q = (p - *center).abs() - (*half - Vec3::splat(*round)).max(Vec3::ZERO);
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0) - *round
            }
            SdfNode::Capsule { a, b, r } => {
                let pa = p - *a;
                let ba = *b - *a;
                let h = (pa.dot(ba) / ba.dot(ba).max(1e-8)).clamp(0.0, 1.0);
                (pa - ba * h).length() - *r
            }
            SdfNode::Torus { center, major, minor } => {
                let q = p - *center;
                let xz = Vec2::new(q.x, q.z).length() - *major;
                Vec2::new(xz, q.y).length() - *minor
            }
            SdfNode::Cylinder { center, radius, half_h, round } => {
                let q = p - *center;
                let d = Vec2::new(Vec2::new(q.x, q.z).length() - (*radius - *round).max(0.0), q.y.abs() - (*half_h - *round).max(0.0));
                d.x.max(d.y).min(0.0) + d.max(Vec2::ZERO).length() - *round
            }
            SdfNode::Cone { center, r_bot, r_top, half_h } => {
                let q = p - *center;
                let r = Vec2::new(q.x, q.z).length();
                let k1 = Vec2::new(*r_top, *half_h);
                let k2 = Vec2::new(*r_top - *r_bot, 2.0 * *half_h);
                let ca = Vec2::new(r - r.min(if q.y < 0.0 { *r_bot } else { *r_top }), q.y.abs() - *half_h);
                let cb_t = ((k1 - Vec2::new(r, q.y)).dot(k2) / k2.dot(k2).max(1e-8)).clamp(0.0, 1.0);
                let cb = Vec2::new(r, q.y) - k1 + k2 * cb_t;
                let s = if cb.x < 0.0 && ca.y < 0.0 { -1.0 } else { 1.0 };
                s * ca.dot(ca).min(cb.dot(cb)).sqrt()
            }
            SdfNode::Transform { inv, scale, child } => {
                child.eval(inv.transform_point3(p)) * *scale
            }
            SdfNode::Mirror { axes, child } => {
                let mp = Vec3::new(
                    if axes[0] { p.x.abs() } else { p.x },
                    if axes[1] { p.y.abs() } else { p.y },
                    if axes[2] { p.z.abs() } else { p.z },
                );
                child.eval(mp)
            }
            SdfNode::Round { radius, child } => child.eval(p) - *radius,
            SdfNode::Onion { thickness, child } => child.eval(p).abs() - *thickness,
            SdfNode::Displace { kind, freq, amp, seed, child } => {
                let base = child.eval(p);
                let q = p * *freq + *seed;
                let n = match kind {
                    NoiseKind::Fbm => fbm3(q.x as f64, q.y as f64, q.z as f64) as f32 * 2.0 - 1.0,
                    NoiseKind::Ridged => ridged3(q.x as f64, q.y as f64, q.z as f64) as f32 * 2.0 - 1.0,
                    NoiseKind::Voronoi => voronoi3(q.x as f64, q.y as f64, q.z as f64).0 as f32 * 2.0 - 1.0,
                    NoiseKind::Noise => value_noise3(q.x as f64, q.y as f64, q.z as f64) as f32 * 2.0 - 1.0,
                };
                base + n * *amp
            }
            SdfNode::Union(children) => children
                .iter()
                .map(|c| c.eval(p))
                .fold(f32::INFINITY, f32::min),
            SdfNode::SmoothUnion { k, children } => {
                let mut acc = f32::INFINITY;
                for c in children {
                    acc = smin(acc, c.eval(p), *k);
                }
                acc
            }
            SdfNode::Diff { a, b } => a.eval(p).max(-b.eval(p)),
            SdfNode::SmoothDiff { k, a, b } => -smin(-a.eval(p), b.eval(p), *k),
            SdfNode::Intersect(children) => children
                .iter()
                .map(|c| c.eval(p))
                .fold(f32::NEG_INFINITY, f32::max),
            SdfNode::SmoothIntersect { k, children } => {
                let mut acc = f32::NEG_INFINITY;
                for (i, c) in children.iter().enumerate() {
                    let d = c.eval(p);
                    acc = if i == 0 { d } else { -smin(-acc, -d, *k) };
                }
                acc
            }
            SdfNode::MeshSolid { bvh, bounds } => mesh_signed_distance(p, bvh, bounds),
        }
    }

    pub fn normal(&self, p: Vec3, eps: f32) -> Vec3 {
        let ex = Vec3::new(eps, 0.0, 0.0);
        let ey = Vec3::new(0.0, eps, 0.0);
        let ez = Vec3::new(0.0, 0.0, eps);
        Vec3::new(
            self.eval(p + ex) - self.eval(p - ex),
            self.eval(p + ey) - self.eval(p - ey),
            self.eval(p + ez) - self.eval(p - ez),
        )
        .normalize_or_zero()
    }
}

#[inline]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 || !a.is_finite() {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Exact unsigned distance to closest triangle + ray-parity sign for closed meshes.
fn mesh_signed_distance(p: Vec3, bvh: &Bvh, bounds: &Aabb) -> f32 {
    let mut min_sq = f32::INFINITY;
    // Quick lower bound if far outside AABB
    let clamped = p.clamp(bounds.min, bounds.max);
    let box_d2 = (p - clamped).length_squared();
    let max_d = bounds.extent().length() * 0.5;
    if box_d2 > max_d * max_d {
        return box_d2.sqrt();
    }
    for tri in &bvh.tris {
        let d2 = point_tri_dist_sq(p, tri.v0, tri.v1, tri.v2);
        if d2 < min_sq {
            min_sq = d2;
        }
    }
    let dist = min_sq.sqrt();
    // Parity raycast along +X with jittered direction to avoid edges
    let dir = Vec3::new(1.0, 0.0137, 0.0073).normalize();
    let mut hits = 0usize;
    let mut orig = p;
    for _ in 0..32 {
        if let Some(hit) = bvh.intersect_ray(orig, dir, 1e6) {
            hits += 1;
            orig = hit.point + dir * 1e-4;
        } else {
            break;
        }
    }
    if hits % 2 == 1 { -dist } else { dist }
}

fn point_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

/// Polygonize an `SdfNode` into a smooth, watertight triangle mesh using parallel Surface Nets.
pub fn polygonize_sdf(node: &SdfNode, resolution: usize) -> Result<Mesh> {
    let raw_bounds = node.bounds();
    let ext = raw_bounds.extent();
    let max_ext = ext.max_element();
    if !max_ext.is_finite() || max_ext <= 1e-6 {
        return Err(GeomError::Invalid("SDF has empty or invalid bounds".into()));
    }
    let res = resolution.clamp(12, 96);
    let pad = max_ext * 0.08;
    let min = raw_bounds.min - Vec3::splat(pad);
    let max = raw_bounds.max + Vec3::splat(pad);
    let size = max - min;
    let cell = size.max_element() / res as f32;
    let nx = ((size.x / cell).ceil() as usize).clamp(4, res + 4);
    let ny = ((size.y / cell).ceil() as usize).clamp(4, res + 4);
    let nz = ((size.z / cell).ceil() as usize).clamp(4, res + 4);

    let gnx = nx + 1;
    let gny = ny + 1;
    let gnz = nz + 1;
    let idx3 = |x: usize, y: usize, z: usize| (z * gny + y) * gnx + x;

    // 1. Parallel (or sequential on wasm32) SDF grid evaluation
    let eval_cell = |flat: usize| {
        let x = flat % gnx;
        let y = (flat / gnx) % gny;
        let z = flat / (gnx * gny);
        let p = min + Vec3::new(x as f32, y as f32, z as f32) * cell;
        node.eval(p)
    };
    #[cfg(feature = "parallel")]
    let field: Vec<f32> = (0..(gnx * gny * gnz)).into_par_iter().map(eval_cell).collect();
    #[cfg(not(feature = "parallel"))]
    let field: Vec<f32> = (0..(gnx * gny * gnz)).map(eval_cell).collect();

    // 2. Surface Nets vertex placement: one vertex per sign-changing cell at average edge-crossing point
    const CUBE_CORNERS: [[usize; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];
    const CUBE_EDGES: [[usize; 2]; 12] = [
        [0, 1], [2, 3], [4, 5], [6, 7],
        [0, 2], [1, 3], [4, 6], [5, 7],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ];

    let mut cell_to_vert: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut vertices: Vec<Vertex> = Vec::new();
    let eps = cell * 0.35;

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut vals = [0.0f32; 8];
                let mut neg = 0u8;
                for c in 0..8 {
                    let [dx, dy, dz] = CUBE_CORNERS[c];
                    vals[c] = field[idx3(x + dx, y + dy, z + dz)];
                    if vals[c] < 0.0 {
                        neg += 1;
                    }
                }
                if neg == 0 || neg == 8 {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                let mut count = 0u32;
                for [a, b] in CUBE_EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let ca = CUBE_CORNERS[a];
                        let cb = CUBE_CORNERS[b];
                        let pa = Vec3::new((x + ca[0]) as f32, (y + ca[1]) as f32, (z + ca[2]) as f32);
                        let pb = Vec3::new((x + cb[0]) as f32, (y + cb[1]) as f32, (z + cb[2]) as f32);
                        sum += pa.lerp(pb, t);
                        count += 1;
                    }
                }
                if count == 0 {
                    continue;
                }
                let mut p = min + (sum / count as f32) * cell;
                // 1 Newton step onto exact zero-isosurface for crisp surface fidelity!
                let n = node.normal(p, eps);
                let d = node.eval(p);
                if n.length_squared() > 0.5 && d.abs() < cell * 0.75 {
                    p -= n * d;
                }
                let n_final = node.normal(p, eps);
                let na = n_final.abs();
                let uv = if na.y >= na.x && na.y >= na.z {
                    Vec2::new(p.x, p.z)
                } else if na.x >= na.z {
                    Vec2::new(p.z, p.y)
                } else {
                    Vec2::new(p.x, p.y)
                };
                let vid = vertices.len() as u32;
                vertices.push(Vertex::new(p, n_final, uv));
                cell_to_vert.insert((x, y, z), vid);
            }
        }
    }

    if vertices.is_empty() {
        return Err(GeomError::Invalid("SDF produced an empty surface (no sign change)".into()));
    }

    // 3. Emit quads across every interior sign-changing grid edge
    let mut indices = Vec::new();
    let emit_quad = |indices: &mut Vec<u32>, a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if flip {
            indices.extend_from_slice(&[a, c, b, a, d, c]);
        } else {
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    };

    for z in 1..nz {
        for y in 1..ny {
            for x in 1..nx {
                let v0 = field[idx3(x, y, z)] < 0.0;
                // X-axis edge (x,y,z) -> (x+1,y,z)
                if x < nx {
                    let v1 = field[idx3(x + 1, y, z)] < 0.0;
                    if v0 != v1 {
                        if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                            cell_to_vert.get(&(x, y - 1, z - 1)),
                            cell_to_vert.get(&(x, y, z - 1)),
                            cell_to_vert.get(&(x, y, z)),
                            cell_to_vert.get(&(x, y - 1, z)),
                        ) {
                            emit_quad(&mut indices, a, b, c, d, !v0);
                        }
                    }
                }
                // Y-axis edge
                if y < ny {
                    let v1 = field[idx3(x, y + 1, z)] < 0.0;
                    if v0 != v1 {
                        if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                            cell_to_vert.get(&(x - 1, y, z - 1)),
                            cell_to_vert.get(&(x - 1, y, z)),
                            cell_to_vert.get(&(x, y, z)),
                            cell_to_vert.get(&(x, y, z - 1)),
                        ) {
                            emit_quad(&mut indices, a, b, c, d, !v0);
                        }
                    }
                }
                // Z-axis edge
                if z < nz {
                    let v1 = field[idx3(x, y, z + 1)] < 0.0;
                    if v0 != v1 {
                        if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                            cell_to_vert.get(&(x - 1, y - 1, z)),
                            cell_to_vert.get(&(x, y - 1, z)),
                            cell_to_vert.get(&(x, y, z)),
                            cell_to_vert.get(&(x - 1, y, z)),
                        ) {
                            emit_quad(&mut indices, a, b, c, d, !v0);
                        }
                    }
                }
            }
        }
    }

    Ok(Mesh::new(vertices, indices)?.with_provenance(crate::mesh::SolidProvenance::ClosedSolid))
}
