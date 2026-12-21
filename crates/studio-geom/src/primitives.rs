use glam::{Mat4, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

use crate::mesh::{Mesh, SolidProvenance, Vertex};
use crate::{GeomError, Result};

/// Rounded or sharp box centered at origin with full dimensions `(w, h, d)`.
pub fn make_box(w: f32, h: f32, d: f32, bevel: f32, segs: usize, sharp_deg: f32) -> Result<Mesh> {
    if w <= 0.0 || h <= 0.0 || d <= 0.0 {
        return Err(GeomError::Invalid("box dimensions must be positive".into()));
    }
    let hw = w * 0.5;
    let hh = h * 0.5;
    let hd = d * 0.5;
    let r = bevel.clamp(0.0, hw.min(hh).min(hd) * 0.49);
    if r <= 1e-5 {
        // Exact 24-vertex box with clean per-face UVs
        let mut verts = Vec::with_capacity(24);
        let mut idx = Vec::with_capacity(36);
        let faces: [(Vec3, Vec3, Vec3, f32, f32); 6] = [
            (Vec3::Z, Vec3::X, Vec3::Y, w, h),
            (-Vec3::Z, -Vec3::X, Vec3::Y, w, h),
            (Vec3::X, -Vec3::Z, Vec3::Y, d, h),
            (-Vec3::X, Vec3::Z, Vec3::Y, d, h),
            (Vec3::Y, Vec3::X, -Vec3::Z, w, d),
            (-Vec3::Y, Vec3::X, Vec3::Z, w, d),
        ];
        let half = Vec3::new(hw, hh, hd);
        for (n, u_ax, v_ax, su, sv) in faces {
            let base = verts.len() as u32;
            let center = n * (n.abs().dot(half));
            let du = u_ax * (u_ax.abs().dot(half));
            let dv = v_ax * (v_ax.abs().dot(half));
            let corners = [
                (center - du - dv, Vec2::new(0.0, 0.0)),
                (center + du - dv, Vec2::new(su, 0.0)),
                (center + du + dv, Vec2::new(su, sv)),
                (center - du + dv, Vec2::new(0.0, sv)),
            ];
            for (p, uv) in corners {
                verts.push(Vertex::new(p, n, uv));
            }
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        return Ok(Mesh::new(verts, idx)?.with_provenance(SolidProvenance::ClosedSolid));
    }

    // Rounded box via spherified cube grid projected onto inner box + radius r!
    // Guarantees watertight quad topology, smooth catchlight bevels, and exact dimensions.
    let segs = segs.clamp(2, 16);
    let n_grid = segs * 2 + 1;
    let inner = Vec3::new(hw - r, hh - r, hd - r);

    // Map 1D grid index in [0..=n_grid] to a coordinate on [-1, 1] clustered near edges for crisp bevels
    let sample_axis = |i: usize| -> (f32, f32) {
        // Returns (inner_sign_frac in [-1, 1], bevel_angle_frac in [-1, 1])
        if i <= segs {
            let t = i as f32 / segs as f32; // 0 -> -1 edge, 1 -> inner corner
            (-1.0, -(1.0 - t))
        } else {
            let t = (i - segs - 1) as f32 / segs as f32;
            (1.0, t)
        }
    };

    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let face_axes: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::Z, Vec3::X, Vec3::Y),
        (-Vec3::Z, -Vec3::X, Vec3::Y),
        (Vec3::X, -Vec3::Z, Vec3::Y),
        (-Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::X, -Vec3::Z),
        (-Vec3::Y, Vec3::X, Vec3::Z),
    ];
    for (n_ax, u_ax, v_ax) in face_axes {
        let base = verts.len() as u32;
        for iv in 0..=n_grid {
            let (sv_in, sv_b) = sample_axis(iv);
            for iu in 0..=n_grid {
                let (su_in, su_b) = sample_axis(iu);
                // Spherified bevel normal on the cube corner/edge
                let mut dir = n_ax;
                if su_b.abs() > 0.0 || sv_b.abs() > 0.0 {
                    let ang_u = su_b * (PI * 0.25);
                    let ang_v = sv_b * (PI * 0.25);
                    dir = (n_ax + u_ax * ang_u.tan() + v_ax * ang_v.tan()).normalize();
                }
                let anchor = n_ax * (n_ax.abs().dot(inner))
                    + u_ax * (su_in * u_ax.abs().dot(inner))
                    + v_ax * (sv_in * v_ax.abs().dot(inner));
                let p = anchor + dir * r;
                let uv = Vec2::new(
                    p.dot(u_ax) + u_ax.abs().dot(Vec3::new(hw, hh, hd)),
                    p.dot(v_ax) + v_ax.abs().dot(Vec3::new(hw, hh, hd)),
                );
                verts.push(Vertex::new(p, dir, uv));
            }
        }
        let stride = (n_grid + 1) as u32;
        for iv in 0..n_grid as u32 {
            for iu in 0..n_grid as u32 {
                let a = base + iv * stride + iu;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
    }
    Ok(Mesh::new(verts, indices)?
        .with_split_normals(sharp_deg)?
        .with_provenance(SolidProvenance::ClosedSolid))
}

/// Ellipsoid centered at origin with radii `(rx, ry, rz)`.
pub fn make_ball(rx: f32, ry: f32, rz: f32, segs: usize) -> Result<Mesh> {
    if rx <= 0.0 || ry <= 0.0 || rz <= 0.0 {
        return Err(GeomError::Invalid("ball radii must be positive".into()));
    }
    let nu = segs.clamp(6, 96);
    let nv = (nu / 2).clamp(4, 64);
    let mut verts = Vec::with_capacity((nu + 1) * (nv + 1));
    let mut indices = Vec::with_capacity(nu * nv * 6);
    for iv in 0..=nv {
        let v = iv as f32 / nv as f32;
        let phi = v * PI;
        let sp = phi.sin();
        let cp = phi.cos();
        for iu in 0..=nu {
            let u = iu as f32 / nu as f32;
            let theta = u * TAU;
            let st = theta.sin();
            let ct = theta.cos();
            let unit = Vec3::new(sp * ct, cp, sp * st);
            let p = Vec3::new(unit.x * rx, unit.y * ry, unit.z * rz);
            let n = Vec3::new(unit.x / rx, unit.y / ry, unit.z / rz).normalize_or_zero();
            verts.push(Vertex::new(p, n, Vec2::new(u, 1.0 - v)));
        }
    }
    let stride = (nu + 1) as u32;
    for iv in 0..nv as u32 {
        for iu in 0..nu as u32 {
            let a = iv * stride + iu;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            if iv > 0 {
                indices.extend_from_slice(&[a, b, d]);
            }
            if iv + 1 < nv as u32 {
                indices.extend_from_slice(&[a, d, c]);
            }
        }
    }
    Ok(Mesh::new(verts, indices)?.with_provenance(SolidProvenance::ClosedSolid))
}

/// Cylinder or cone centered on Y with optional top/bottom chamfer bevel.
pub fn make_cyl(
    r_bot: f32,
    height: f32,
    r_top: f32,
    bevel: f32,
    segs: usize,
    sharp_deg: f32,
) -> Result<Mesh> {
    if r_bot < 0.0 || r_top < 0.0 || (r_bot == 0.0 && r_top == 0.0) || height <= 0.0 {
        return Err(GeomError::Invalid("invalid cylinder radii or height".into()));
    }
    let hh = height * 0.5;
    let b = bevel.clamp(0.0, (height * 0.4).min(r_bot.max(r_top) * 0.4));
    let mut profile = Vec::new();
    profile.push(Vec2::new(0.0, -hh));
    if b > 1e-5 && r_bot > b * 1.1 {
        profile.push(Vec2::new(r_bot - b, -hh));
        profile.push(Vec2::new(r_bot - b * 0.29, -hh + b * 0.29));
        profile.push(Vec2::new(r_bot, -hh + b));
    } else if r_bot > 0.0 {
        profile.push(Vec2::new(r_bot, -hh));
    }
    if b > 1e-5 && r_top > b * 1.1 {
        profile.push(Vec2::new(r_top, hh - b));
        profile.push(Vec2::new(r_top - b * 0.29, hh - b * 0.29));
        profile.push(Vec2::new(r_top - b, hh));
    } else if r_top > 0.0 {
        profile.push(Vec2::new(r_top, hh));
    }
    profile.push(Vec2::new(0.0, hh));
    make_lathe(&profile, segs, sharp_deg)
}

/// Horizontal torus in XZ plane centered at origin.
pub fn make_ring(major_r: f32, minor_r: f32, segs: usize) -> Result<Mesh> {
    if major_r <= minor_r || minor_r <= 0.0 {
        return Err(GeomError::Invalid("ring requires majorRadius > tubeRadius > 0".into()));
    }
    let nu = segs.clamp(8, 96);
    let nv = (nu / 2).clamp(8, 48);
    let mut verts = Vec::with_capacity((nu + 1) * (nv + 1));
    let mut indices = Vec::with_capacity(nu * nv * 6);
    for iu in 0..=nu {
        let u = iu as f32 / nu as f32;
        let theta = u * TAU;
        let (st, ct) = theta.sin_cos();
        let center = Vec3::new(ct * major_r, 0.0, st * major_r);
        let radial = Vec3::new(ct, 0.0, st);
        for iv in 0..=nv {
            let v = iv as f32 / nv as f32;
            let phi = v * TAU;
            let (sp, cp) = phi.sin_cos();
            let n = radial * cp + Vec3::Y * sp;
            let p = center + n * minor_r;
            verts.push(Vertex::new(p, n, Vec2::new(u, v)));
        }
    }
    let stride = (nv + 1) as u32;
    for iu in 0..nu as u32 {
        for iv in 0..nv as u32 {
            let a = iu * stride + iv;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    Ok(Mesh::new(verts, indices)?.with_provenance(SolidProvenance::ClosedSolid))
}

/// Revolve a 2D `(radius, y)` profile around the Y axis.
pub fn make_lathe(profile: &[Vec2], segs: usize, sharp_deg: f32) -> Result<Mesh> {
    if profile.len() < 2 {
        return Err(GeomError::Invalid("lathe needs at least 2 profile points".into()));
    }
    if profile.iter().any(|p| p.x < -1e-6) {
        return Err(GeomError::Invalid("lathe radii must be nonnegative".into()));
    }
    let n = segs.clamp(3, 96);
    let m = profile.len();
    // Arc-length parameterization for V
    let mut v_coords = vec![0.0f32; m];
    for i in 1..m {
        v_coords[i] = v_coords[i - 1] + (profile[i] - profile[i - 1]).length();
    }
    let total_v = v_coords.last().copied().unwrap_or(1.0).max(1e-6);

    let mut verts = Vec::with_capacity((n + 1) * m);
    let mut indices = Vec::with_capacity(n * (m - 1) * 6);
    for iu in 0..=n {
        let u = iu as f32 / n as f32;
        let theta = u * TAU;
        let (st, ct) = theta.sin_cos();
        for (ip, pt) in profile.iter().enumerate() {
            let r = pt.x.max(0.0);
            let p = Vec3::new(r * ct, pt.y, r * st);
            verts.push(Vertex::new(p, Vec3::Y, Vec2::new(1.0 - u, v_coords[ip] / total_v)));
        }
    }
    let stride = m as u32;
    for iu in 0..n as u32 {
        for ip in 0..(m - 1) as u32 {
            let a = iu * stride + ip;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            // Skip degenerate triangles at poles
            let r0 = profile[ip as usize].x;
            let r1 = profile[(ip + 1) as usize].x;
            if r0 > 1e-6 {
                indices.extend_from_slice(&[a, b, c]);
            }
            if r1 > 1e-6 {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }
    let closed_poles = profile.first().map(|p| p.x <= 1e-5).unwrap_or(false)
        && profile.last().map(|p| p.x <= 1e-5).unwrap_or(false);
    let y_min = profile.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    let y_max = profile.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
    let y_extent = (y_max - y_min).max(1e-6);
    let total_abs_dy: f32 = profile.windows(2).map(|w| (w[1].y - w[0].y).abs()).sum();
    let non_folded = total_abs_dy <= y_extent * 1.15;
    let prov = if closed_poles && non_folded {
        SolidProvenance::ClosedSolid
    } else {
        SolidProvenance::OpenSheet
    };
    Ok(Mesh::new(verts, indices)?
        .with_split_normals(sharp_deg)?
        .with_provenance(prov))
}

/// Simple ear-clipping triangulation of a 2D simple polygon (CCW normalized).
fn triangulate_2d(pts: &[Vec2]) -> Result<(Vec<Vec2>, Vec<[usize; 3]>)> {
    if pts.len() < 3 {
        return Err(GeomError::Invalid("polygon requires at least 3 vertices".into()));
    }
    let mut poly = pts.to_vec();
    // Ensure CCW winding
    let area: f32 = (0..poly.len())
        .map(|i| {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            a.x * b.y - b.x * a.y
        })
        .sum();
    if area < 0.0 {
        poly.reverse();
    }
    let mut rem: Vec<usize> = (0..poly.len()).collect();
    let mut tris = Vec::with_capacity(poly.len() - 2);
    let mut guard = 0usize;
    while rem.len() > 3 && guard < poly.len() * poly.len() + 16 {
        guard += 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = rem[(i + m - 1) % m];
            let curr = rem[i];
            let next = rem[(i + 1) % m];
            let a = poly[prev];
            let b = poly[curr];
            let c = poly[next];
            let cross = (b - a).perp_dot(c - a);
            if cross <= 1e-8 {
                continue;
            }
            let mut inside = false;
            for &k in &rem {
                if k == prev || k == curr || k == next {
                    continue;
                }
                if pt_in_tri_2d(poly[k], a, b, c) {
                    inside = true;
                    break;
                }
            }
            if !inside {
                tris.push([prev, curr, next]);
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback fan for slightly self-touching polygons
            let a = rem[0];
            for k in 1..(rem.len() - 1) {
                tris.push([a, rem[k], rem[k + 1]]);
            }
            return Ok((poly, tris));
        }
    }
    if rem.len() == 3 {
        tris.push([rem[0], rem[1], rem[2]]);
    }
    Ok((poly, tris))
}

fn pt_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let s1 = (b - a).perp_dot(p - a);
    let s2 = (c - b).perp_dot(p - b);
    let s3 = (a - c).perp_dot(p - c);
    s1 >= -1e-7 && s2 >= -1e-7 && s3 >= -1e-7
}

/// Extrude a 2D XY polygon symmetrically through Z with optional bevel caps, twist, and top scale.
pub fn make_extrude(
    polygon: &[Vec2],
    depth: f32,
    bevel: f32,
    twist_deg: f32,
    top_scale: f32,
    steps: usize,
    sharp_deg: f32,
) -> Result<Mesh> {
    if depth <= 0.0 || top_scale < 0.0 {
        return Err(GeomError::Invalid("extrude needs depth > 0 and top >= 0".into()));
    }
    let (poly, cap_tris) = triangulate_2d(polygon)?;
    let n = poly.len();
    let centroid = poly.iter().copied().fold(Vec2::ZERO, |a, b| a + b) / n as f32;
    let b = bevel.clamp(0.0, depth * 0.25);

    // Build vertical stations (z, scale, twist_frac)
    let mut stations: Vec<(f32, f32, f32)> = Vec::new();
    let hz = depth * 0.5;
    let core_steps = if twist_deg.abs() > 1e-4 { steps.clamp(4, 64) } else { 1 };
    if b > 1e-5 {
        stations.push((-hz, 1.0 - b * 0.5, 0.0));
        stations.push((-hz + b, 1.0, 0.0));
    } else {
        stations.push((-hz, 1.0, 0.0));
    }
    for s in 1..core_steps {
        let f = s as f32 / core_steps as f32;
        let z = (-hz + b) + (depth - 2.0 * b) * f;
        let sc = 1.0 + (top_scale - 1.0) * f;
        stations.push((z, sc, f));
    }
    if b > 1e-5 {
        stations.push((hz - b, top_scale, 1.0));
        stations.push((hz, (top_scale - b * 0.5).max(0.01), 1.0));
    } else {
        stations.push((hz, top_scale, 1.0));
    }

    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let eval_ring = |st: (f32, f32, f32)| -> Vec<Vec3> {
        let (z, sc, frac) = st;
        let ang = (twist_deg * frac).to_radians();
        let (sa, ca) = ang.sin_cos();
        poly.iter()
            .map(|&p| {
                let d = (p - centroid) * sc;
                let rx = d.x * ca - d.y * sa + centroid.x;
                let ry = d.x * sa + d.y * ca + centroid.y;
                Vec3::new(rx, ry, z)
            })
            .collect()
    };

    let rings: Vec<Vec<Vec3>> = stations.iter().map(|&s| eval_ring(s)).collect();
    // Side walls
    for r in 0..(rings.len() - 1) {
        let a_ring = &rings[r];
        let b_ring = &rings[r + 1];
        for i in 0..n {
            let j = (i + 1) % n;
            let base = verts.len() as u32;
            let p0 = a_ring[i];
            let p1 = a_ring[j];
            let p2 = b_ring[j];
            let p3 = b_ring[i];
            let normal = (p1 - p0).cross(p3 - p0).normalize_or_zero();
            let u0 = i as f32 / n as f32;
            let u1 = (i + 1) as f32 / n as f32;
            let v0 = r as f32 / (rings.len() - 1) as f32;
            let v1 = (r + 1) as f32 / (rings.len() - 1) as f32;
            verts.push(Vertex::new(p0, normal, Vec2::new(u0, v0)));
            verts.push(Vertex::new(p1, normal, Vec2::new(u1, v0)));
            verts.push(Vertex::new(p2, normal, Vec2::new(u1, v1)));
            verts.push(Vertex::new(p3, normal, Vec2::new(u0, v1)));
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    // Bottom cap (-Z)
    let bot_base = verts.len() as u32;
    for p in &rings[0] {
        verts.push(Vertex::new(*p, -Vec3::Z, Vec2::new(p.x, p.y)));
    }
    for [a, b, c] in &cap_tris {
        indices.extend_from_slice(&[bot_base + *a as u32, bot_base + *c as u32, bot_base + *b as u32]);
    }
    // Top cap (+Z)
    let top_base = verts.len() as u32;
    for p in rings.last().unwrap() {
        verts.push(Vertex::new(*p, Vec3::Z, Vec2::new(p.x, p.y)));
    }
    for [a, b, c] in &cap_tris {
        indices.extend_from_slice(&[top_base + *a as u32, top_base + *b as u32, top_base + *c as u32]);
    }
    Ok(Mesh::new(verts, indices)?
        .with_split_normals(sharp_deg)?
        .with_provenance(SolidProvenance::ClosedSolid))
}

/// Catmull-Rom curve interpolation through 3D control points.
pub fn catmull_rom_path(control: &[Vec3], substeps: usize) -> Result<Vec<Vec3>> {
    if control.len() < 2 {
        return Err(GeomError::Invalid("path requires at least 2 control points".into()));
    }
    let mut padded = Vec::with_capacity(control.len() + 2);
    padded.push(control[0]);
    padded.extend_from_slice(control);
    padded.push(*control.last().unwrap());

    let mut out = Vec::with_capacity((control.len() - 1) * substeps + 1);
    for seg in 0..(control.len() - 1) {
        let a = padded[seg];
        let b = padded[seg + 1];
        let c = padded[seg + 2];
        let d = padded[seg + 3];
        for s in 0..substeps {
            let t = s as f32 / substeps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let p = 0.5
                * (2.0 * b
                    + (-a + c) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
                    + (-a + 3.0 * b - 3.0 * c + d) * t3);
            out.push(p);
        }
    }
    out.push(*control.last().unwrap());
    Ok(out)
}

/// Catmull-Rom curve interpolation through 3D control points with per-point radii.
pub fn catmull_rom_path_with_radii(
    control: &[(Vec3, f32)],
    substeps: usize,
) -> Result<(Vec<Vec3>, Vec<f32>)> {
    if control.len() < 2 {
        return Err(GeomError::Invalid("path requires at least 2 control points".into()));
    }
    let mut padded = Vec::with_capacity(control.len() + 2);
    padded.push(control[0]);
    padded.extend_from_slice(control);
    padded.push(*control.last().unwrap());

    let n_out = (control.len() - 1) * substeps + 1;
    let mut pts = Vec::with_capacity(n_out);
    let mut radii = Vec::with_capacity(n_out);
    for seg in 0..(control.len() - 1) {
        let (a, ra) = padded[seg];
        let (b, rb) = padded[seg + 1];
        let (c, rc) = padded[seg + 2];
        let (d, rd) = padded[seg + 3];
        let r_floor = (rb.min(rc) * 0.25).max(1e-4);
        for s in 0..substeps {
            let t = s as f32 / substeps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let p = 0.5
                * (2.0 * b
                    + (-a + c) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
                    + (-a + 3.0 * b - 3.0 * c + d) * t3);
            let r = 0.5
                * (2.0 * rb
                    + (-ra + rc) * t
                    + (2.0 * ra - 5.0 * rb + 4.0 * rc - rd) * t2
                    + (-ra + 3.0 * rb - 3.0 * rc + rd) * t3);
            pts.push(p);
            radii.push(r.max(r_floor));
        }
    }
    let last = *control.last().unwrap();
    pts.push(last.0);
    radii.push(last.1.max(1e-4));
    Ok((pts, radii))
}

/// Sweep an arbitrary 2D cross-section polygon along a 3D path with per-station scale & twist.
/// This powers `tube`, `sweep`, `loft`/`sweep_profile`, `catenary`, and `branch`!
pub fn sweep_profile_along_path(
    path: &[Vec3],
    profile: &[Vec2],
    scales: &[f32],
    twists_rad: &[f32],
    cap_ends: bool,
    sharp_deg: f32,
) -> Result<Mesh> {
    if path.len() < 2 || profile.len() < 3 {
        return Err(GeomError::Invalid("sweep needs >=2 path points and >=3 profile points".into()));
    }
    let m = path.len();
    let n = profile.len();
    let mut tangents = Vec::with_capacity(m);
    for i in 0..m {
        let d = if i == 0 {
            path[1] - path[0]
        } else if i + 1 == m {
            path[m - 1] - path[m - 2]
        } else {
            path[i + 1] - path[i - 1]
        };
        let len = d.length();
        if len < 1e-8 {
            return Err(GeomError::Invalid("coincident points in sweep path".into()));
        }
        tangents.push(d / len);
    }

    // Parallel-transported Bishop frame
    let mut right = {
        let t0 = tangents[0];
        let seed = if t0.y.abs() < 0.95 { Vec3::Y } else { Vec3::X };
        seed.cross(t0).normalize()
    };
    let mut frames = Vec::with_capacity(m);
    for &t in &tangents {
        right = (right - t * right.dot(t)).normalize_or_zero();
        if right.length_squared() < 1e-6 {
            let seed = if t.y.abs() < 0.95 { Vec3::Y } else { Vec3::X };
            right = seed.cross(t).normalize();
        }
        let up = t.cross(right).normalize();
        frames.push((right, up, t));
    }

    let mut verts = Vec::with_capacity(m * (n + 1));
    let mut indices = Vec::new();
    let mut arc = 0.0f32;
    for i in 0..m {
        if i > 0 {
            arc += (path[i] - path[i - 1]).length();
        }
        let (r_ax, u_ax, _) = frames[i];
        let sc = scales[i].max(1e-5);
        let tw = twists_rad[i];
        let (st, ct) = tw.sin_cos();
        for j in 0..=n {
            let pt = profile[j % n] * sc;
            let rx = pt.x * ct - pt.y * st;
            let ry = pt.x * st + pt.y * ct;
            let offset = r_ax * rx + u_ax * ry;
            let p = path[i] + offset;
            let nrm = offset.normalize_or_zero();
            verts.push(Vertex::new(p, nrm, Vec2::new(j as f32 / n as f32, arc)));
        }
    }
    let stride = (n + 1) as u32;
    for i in 0..(m - 1) as u32 {
        for j in 0..n as u32 {
            let a = i * stride + j;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    if cap_ends {
        let (_, cap_tris) = triangulate_2d(profile)?;
        // Start cap (outward normal = -t0)
        let s_base = verts.len() as u32;
        let t0 = -tangents[0];
        for j in 0..n {
            let mut v = verts[j];
            v.normal = t0.to_array();
            verts.push(v);
        }
        for [a, b, c] in &cap_tris {
            indices.extend_from_slice(&[s_base + *a as u32, s_base + *c as u32, s_base + *b as u32]);
        }
        // End cap (outward normal = +tn)
        let e_base = verts.len() as u32;
        let last_row = (m - 1) * (n + 1);
        let tn = tangents[m - 1];
        for j in 0..n {
            let mut v = verts[last_row + j];
            v.normal = tn.to_array();
            verts.push(v);
        }
        for [a, b, c] in &cap_tris {
            indices.extend_from_slice(&[e_base + *a as u32, e_base + *b as u32, e_base + *c as u32]);
        }
    }
    let prov = if cap_ends {
        SolidProvenance::ClosedSolid
    } else {
        SolidProvenance::OpenSheet
    };
    Ok(Mesh::new(verts, indices)?
        .with_split_normals(sharp_deg)?
        .with_provenance(prov))
}

pub fn circle_profile(radius: f32, n: usize) -> Vec<Vec2> {
    ellipse_profile(radius, radius, n)
}

/// Elliptical cross-section profile with semi-axes `(rx, ry)` for profiled/ribbon tubes.
pub fn ellipse_profile(rx: f32, ry: f32, n: usize) -> Vec<Vec2> {
    let n = n.clamp(3, 96);
    (0..n)
        .map(|i| {
            let a = i as f32 * TAU / n as f32;
            Vec2::new(a.cos() * rx, a.sin() * ry)
        })
        .collect()
}

/// Exact hyperbolic-cosine hanging catenary between endpoints `a` and `b` with downward `sag`.
pub fn make_catenary(a: Vec3, b: Vec3, radius: f32, sag: f32, segs: usize, sides: usize) -> Result<Mesh> {
    let segs = segs.clamp(6, 128);
    let mut path = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let base = a.lerp(b, u);
        // Smooth catenary sag profile: 0 at endpoints, -sag at midpoint
        let s = 2.0 * u - 1.0; // [-1, 1]
        let k = 2.2f32;
        let droop = ((k * s).cosh() - k.cosh()) / (1.0 - k.cosh()); // 0 at ends, 1 at center
        path.push(base - Vec3::Y * (sag * droop));
    }
    let prof = circle_profile(radius, sides);
    let scales = vec![1.0; path.len()];
    let twists = vec![0.0; path.len()];
    sweep_profile_along_path(&path, &prof, &scales, &twists, true, 50.0)
}

#[inline]
fn quant_pos(p: [f32; 3]) -> [i64; 3] {
    [
        (p[0] as f64 * 1e5).round() as i64,
        (p[1] as f64 * 1e5).round() as i64,
        (p[2] as f64 * 1e5).round() as i64,
    ]
}

#[inline]
fn pos_edge_key(pa: [f32; 3], pb: [f32; 3]) -> ([i64; 3], [i64; 3]) {
    let ka = quant_pos(pa);
    let kb = quant_pos(pb);
    if ka <= kb { (ka, kb) } else { (kb, ka) }
}

/// Solidify / offset an open or closed mesh along its vertex normals into a thick-walled shell.
pub fn make_shell(mesh: &Mesh, thickness: f32, sharp_deg: f32) -> Result<Mesh> {
    if thickness.abs() < 1e-6 {
        return Ok(mesh.clone());
    }
    let n = mesh.vertices.len();
    let mut verts = Vec::with_capacity(n * 2);
    verts.extend_from_slice(&mesh.vertices);
    for v in &mesh.vertices {
        let p = Vec3::from(v.pos) - Vec3::from(v.normal) * thickness;
        let mut inner = *v;
        inner.pos = p.to_array();
        inner.normal = (-Vec3::from(v.normal)).to_array();
        verts.push(inner);
    }
    let mut indices = Vec::with_capacity(mesh.indices.len() * 2);
    indices.extend_from_slice(&mesh.indices);
    let offset = n as u32;
    for tri in mesh.indices.chunks_exact(3) {
        indices.extend_from_slice(&[tri[0] + offset, tri[2] + offset, tri[1] + offset]);
    }

    // Bridge true geometric boundary edges (keyed by quantized 3D position so split-normal
    // interior edges are never mistaken for boundaries).
    let mut edge_counts: std::collections::HashMap<([i64; 3], [i64; 3]), usize> =
        std::collections::HashMap::new();
    for tri in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let a = tri[k] as usize;
            let b = tri[(k + 1) % 3] as usize;
            let key = pos_edge_key(mesh.vertices[a].pos, mesh.vertices[b].pos);
            if key.0 != key.1 {
                *edge_counts.entry(key).or_default() += 1;
            }
        }
    }
    for tri in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let a = tri[k];
            let b = tri[(k + 1) % 3];
            let key = pos_edge_key(mesh.vertices[a as usize].pos, mesh.vertices[b as usize].pos);
            if key.0 != key.1 && edge_counts.get(&key).copied().unwrap_or(0) == 1 {
                let ia = a + offset;
                let ib = b + offset;
                indices.extend_from_slice(&[a, ib, b, a, ia, ib]);
            }
        }
    }
    Ok(Mesh::new(verts, indices)?
        .with_split_normals(sharp_deg)?
        .with_provenance(SolidProvenance::ThinShell))
}

/// Solidify an open surface into two separate meshes: `(front_plus_rim, underside_back)` so distinct
/// materials can be assigned to the top/rim vs. soffit/underside (`surface ... thickness= back_mat=`).
pub fn make_shell_split(mesh: &Mesh, thickness: f32, sharp_deg: f32) -> Result<(Mesh, Mesh)> {
    let t = if thickness.abs() < 1e-6 { 0.002 } else { thickness };
    let n = mesh.vertices.len();
    let mut back_verts = Vec::with_capacity(n);
    for v in &mesh.vertices {
        let p = Vec3::from(v.pos) - Vec3::from(v.normal) * t;
        let mut inner = *v;
        inner.pos = p.to_array();
        inner.normal = (-Vec3::from(v.normal)).to_array();
        back_verts.push(inner);
    }
    let mut back_indices = Vec::with_capacity(mesh.indices.len());
    for tri in mesh.indices.chunks_exact(3) {
        back_indices.extend_from_slice(&[tri[0], tri[2], tri[1]]);
    }
    let back_mesh = Mesh::new(back_verts.clone(), back_indices)?
        .with_split_normals(sharp_deg)?
        .with_provenance(SolidProvenance::OpenSheet);

    // Front surface + rim walls bridging true geometric boundary edges only
    let mut front_verts = Vec::with_capacity(n * 2);
    front_verts.extend_from_slice(&mesh.vertices);
    front_verts.extend_from_slice(&back_verts);
    let mut front_indices = mesh.indices.clone();
    let offset = n as u32;
    let mut edge_counts: std::collections::HashMap<([i64; 3], [i64; 3]), usize> =
        std::collections::HashMap::new();
    for tri in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let a = tri[k] as usize;
            let b = tri[(k + 1) % 3] as usize;
            let key = pos_edge_key(mesh.vertices[a].pos, mesh.vertices[b].pos);
            if key.0 != key.1 {
                *edge_counts.entry(key).or_default() += 1;
            }
        }
    }
    for tri in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let a = tri[k];
            let b = tri[(k + 1) % 3];
            let key = pos_edge_key(mesh.vertices[a as usize].pos, mesh.vertices[b as usize].pos);
            if key.0 != key.1 && edge_counts.get(&key).copied().unwrap_or(0) == 1 {
                let ia = a + offset;
                let ib = b + offset;
                front_indices.extend_from_slice(&[a, ib, b, a, ia, ib]);
            }
        }
    }
    let front_mesh = Mesh::new(front_verts, front_indices)?
        .with_split_normals(sharp_deg)?
        .with_provenance(SolidProvenance::OpenSheet);
    Ok((front_mesh, back_mesh))
}

/// Solid flat circular disc or flat annulus (washer/dial) centered at origin with planar radial UVs.
pub fn make_disc(
    outer_r: f32,
    inner_r: f32,
    height: f32,
    segs: usize,
    sharp_deg: f32,
) -> Result<Mesh> {
    if outer_r <= 1e-5 || height <= 1e-5 {
        return Err(GeomError::Invalid("disc outer_r and height must be positive".into()));
    }
    let segs = segs.clamp(8, 192);
    let hh = height * 0.5;
    let ir = inner_r.clamp(0.0, outer_r - 1e-4);
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    if ir <= 1e-5 {
        // Solid disc with planar top/bottom radial UVs (0..1) and cylindrical rim
        let top_c = verts.len() as u32;
        verts.push(Vertex::new(Vec3::new(0.0, hh, 0.0), Vec3::Y, Vec2::new(0.5, 0.5)));
        let top_ring = verts.len() as u32;
        for i in 0..segs {
            let a = i as f32 * TAU / segs as f32;
            let (s, c) = a.sin_cos();
            verts.push(Vertex::new(
                Vec3::new(outer_r * c, hh, outer_r * s),
                Vec3::Y,
                Vec2::new(0.5 + 0.5 * c, 0.5 + 0.5 * s),
            ));
        }
        for i in 0..segs as u32 {
            let next = (i + 1) % segs as u32;
            indices.extend_from_slice(&[top_c, top_ring + next, top_ring + i]);
        }

        let bot_c = verts.len() as u32;
        verts.push(Vertex::new(Vec3::new(0.0, -hh, 0.0), -Vec3::Y, Vec2::new(0.5, 0.5)));
        let bot_ring = verts.len() as u32;
        for i in 0..segs {
            let a = i as f32 * TAU / segs as f32;
            let (s, c) = a.sin_cos();
            verts.push(Vertex::new(
                Vec3::new(outer_r * c, -hh, outer_r * s),
                -Vec3::Y,
                Vec2::new(0.5 + 0.5 * c, 0.5 + 0.5 * s),
            ));
        }
        for i in 0..segs as u32 {
            let next = (i + 1) % segs as u32;
            indices.extend_from_slice(&[bot_c, bot_ring + i, bot_ring + next]);
        }

        // Outer rim
        let side_base = verts.len() as u32;
        for i in 0..=segs {
            let u = i as f32 / segs as f32;
            let a = u * TAU;
            let (s, c) = a.sin_cos();
            let n = Vec3::new(c, 0.0, s);
            verts.push(Vertex::new(Vec3::new(outer_r * c, -hh, outer_r * s), n, Vec2::new(u, 0.0)));
            verts.push(Vertex::new(Vec3::new(outer_r * c, hh, outer_r * s), n, Vec2::new(u, 1.0)));
        }
        for i in 0..segs as u32 {
            let a = side_base + i * 2;
            indices.extend_from_slice(&[a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
    } else {
        // Annular disc (top annulus, bottom annulus, outer wall, inner wall)
        let ratio = ir / outer_r;
        // Top annulus
        let top_base = verts.len() as u32;
        for i in 0..=segs {
            let a = i as f32 * TAU / segs as f32;
            let (s, c) = a.sin_cos();
            verts.push(Vertex::new(
                Vec3::new(ir * c, hh, ir * s),
                Vec3::Y,
                Vec2::new(0.5 + 0.5 * ratio * c, 0.5 + 0.5 * ratio * s),
            ));
            verts.push(Vertex::new(
                Vec3::new(outer_r * c, hh, outer_r * s),
                Vec3::Y,
                Vec2::new(0.5 + 0.5 * c, 0.5 + 0.5 * s),
            ));
        }
        for i in 0..segs as u32 {
            let a = top_base + i * 2;
            indices.extend_from_slice(&[a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }

        // Bottom annulus
        let bot_base = verts.len() as u32;
        for i in 0..=segs {
            let a = i as f32 * TAU / segs as f32;
            let (s, c) = a.sin_cos();
            verts.push(Vertex::new(
                Vec3::new(ir * c, -hh, ir * s),
                -Vec3::Y,
                Vec2::new(0.5 + 0.5 * ratio * c, 0.5 + 0.5 * ratio * s),
            ));
            verts.push(Vertex::new(
                Vec3::new(outer_r * c, -hh, outer_r * s),
                -Vec3::Y,
                Vec2::new(0.5 + 0.5 * c, 0.5 + 0.5 * s),
            ));
        }
        for i in 0..segs as u32 {
            let a = bot_base + i * 2;
            indices.extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
        }

        // Outer cylindrical wall
        let out_base = verts.len() as u32;
        for i in 0..=segs {
            let u = i as f32 / segs as f32;
            let a = u * TAU;
            let (s, c) = a.sin_cos();
            let n = Vec3::new(c, 0.0, s);
            verts.push(Vertex::new(Vec3::new(outer_r * c, -hh, outer_r * s), n, Vec2::new(u, 0.0)));
            verts.push(Vertex::new(Vec3::new(outer_r * c, hh, outer_r * s), n, Vec2::new(u, 1.0)));
        }
        for i in 0..segs as u32 {
            let a = out_base + i * 2;
            indices.extend_from_slice(&[a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }

        // Inner cylindrical wall (inward-facing normals)
        let in_base = verts.len() as u32;
        for i in 0..=segs {
            let u = i as f32 / segs as f32;
            let a = u * TAU;
            let (s, c) = a.sin_cos();
            let n = Vec3::new(-c, 0.0, -s);
            verts.push(Vertex::new(Vec3::new(ir * c, -hh, ir * s), n, Vec2::new(u, 0.0)));
            verts.push(Vertex::new(Vec3::new(ir * c, hh, ir * s), n, Vec2::new(u, 1.0)));
        }
        for i in 0..segs as u32 {
            let a = in_base + i * 2;
            indices.extend_from_slice(&[a, a + 2, a + 1, a + 2, a + 3, a + 1]);
        }
    }

    Ok(Mesh::new(verts, indices)?
        .with_split_normals(sharp_deg)?
        .with_provenance(SolidProvenance::ClosedSolid))
}

/// Hollow cylindrical band, collar, or partial arc-wall centered at origin.
pub fn make_band(
    radius: f32,
    height: f32,
    thickness: f32,
    segs: usize,
    start_deg: f32,
    span_deg: f32,
    sharp_deg: f32,
) -> Result<Mesh> {
    if radius <= 1e-5 || height <= 1e-5 {
        return Err(GeomError::Invalid("band radius and height must be positive".into()));
    }
    let thick = thickness.abs().max(1e-4);
    let ro = radius + thick * 0.5;
    let ri = (radius - thick * 0.5).max(1e-4);
    if ro <= ri + 1e-5 {
        return Err(GeomError::Invalid("band thickness produces degenerate inner radius".into()));
    }
    let span = span_deg.clamp(-360.0, 360.0);
    if span.abs() < 1e-3 {
        return Err(GeomError::Invalid("band span must be non-zero".into()));
    }
    let closed = span.abs() >= 359.9;
    let segs = segs.clamp(4, 192);
    let hh = height * 0.5;
    let a0 = start_deg.to_radians();
    let da = if closed {
        TAU * span.signum()
    } else {
        span.to_radians()
    };
    let sign_flip = da < 0.0;

    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let push_quad = |idx: &mut Vec<u32>, a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if flip {
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        } else {
            idx.extend_from_slice(&[a, b, c, b, d, c]);
        }
    };

    // 1. Outer cylindrical surface
    let out_base = verts.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let a = a0 + da * u;
        let (s, c) = a.sin_cos();
        let n = Vec3::new(c, 0.0, s);
        verts.push(Vertex::new(Vec3::new(ro * c, -hh, ro * s), n, Vec2::new(u, 0.0)));
        verts.push(Vertex::new(Vec3::new(ro * c, hh, ro * s), n, Vec2::new(u, 1.0)));
    }
    for i in 0..segs as u32 {
        let a = out_base + i * 2;
        push_quad(&mut indices, a, a + 1, a + 2, a + 3, sign_flip);
    }

    // 2. Inner cylindrical surface
    let in_base = verts.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let a = a0 + da * u;
        let (s, c) = a.sin_cos();
        let n = Vec3::new(-c, 0.0, -s);
        verts.push(Vertex::new(Vec3::new(ri * c, -hh, ri * s), n, Vec2::new(u, 0.0)));
        verts.push(Vertex::new(Vec3::new(ri * c, hh, ri * s), n, Vec2::new(u, 1.0)));
    }
    for i in 0..segs as u32 {
        let a = in_base + i * 2;
        push_quad(&mut indices, a, a + 2, a + 1, a + 3, sign_flip);
    }

    // 3. Top rim
    let top_base = verts.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let a = a0 + da * u;
        let (s, c) = a.sin_cos();
        verts.push(Vertex::new(Vec3::new(ri * c, hh, ri * s), Vec3::Y, Vec2::new(u, 0.0)));
        verts.push(Vertex::new(Vec3::new(ro * c, hh, ro * s), Vec3::Y, Vec2::new(u, 1.0)));
    }
    for i in 0..segs as u32 {
        let a = top_base + i * 2;
        push_quad(&mut indices, a, a + 2, a + 1, a + 3, sign_flip);
    }

    // 4. Bottom rim
    let bot_base = verts.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let a = a0 + da * u;
        let (s, c) = a.sin_cos();
        verts.push(Vertex::new(Vec3::new(ri * c, -hh, ri * s), -Vec3::Y, Vec2::new(u, 0.0)));
        verts.push(Vertex::new(Vec3::new(ro * c, -hh, ro * s), -Vec3::Y, Vec2::new(u, 1.0)));
    }
    for i in 0..segs as u32 {
        let a = bot_base + i * 2;
        push_quad(&mut indices, a, a + 1, a + 2, a + 3, sign_flip);
    }

    // 5. End caps when partial arc
    if !closed {
        let add_cap = |verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, ang: f32, flip: bool| {
            let (s, c) = ang.sin_cos();
            let tangent = Vec3::new(-s, 0.0, c);
            let nrm = if flip { tangent } else { -tangent };
            let base = verts.len() as u32;
            verts.push(Vertex::new(Vec3::new(ri * c, -hh, ri * s), nrm, Vec2::new(0.0, 0.0)));
            verts.push(Vertex::new(Vec3::new(ro * c, -hh, ro * s), nrm, Vec2::new(1.0, 0.0)));
            verts.push(Vertex::new(Vec3::new(ri * c, hh, ri * s), nrm, Vec2::new(0.0, 1.0)));
            verts.push(Vertex::new(Vec3::new(ro * c, hh, ro * s), nrm, Vec2::new(1.0, 1.0)));
            push_quad(indices, base, base + 1, base + 2, base + 3, flip);
        };
        add_cap(&mut verts, &mut indices, a0, sign_flip);
        add_cap(&mut verts, &mut indices, a0 + da, !sign_flip);
    }

    Ok(Mesh::new(verts, indices)?
        .with_split_normals(sharp_deg)?
        .with_provenance(SolidProvenance::ThinShell))
}

/// Deterministic recursive branching tree/vine skeleton (`branch`).
pub fn make_branch_tree(
    height: f32,
    base_radius: f32,
    depth: usize,
    spread_deg: f32,
    seed: u32,
) -> Result<Mesh> {
    let depth = depth.clamp(1, 5);
    let mut parts = Vec::new();
    let mut rng = seed.wrapping_mul(747796405).wrapping_add(2891336453);
    let mut next_f32 = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32) / ((1u32 << 24) as f32)
    };

    fn grow(
        origin: Vec3,
        dir: Vec3,
        len: f32,
        r0: f32,
        level: usize,
        spread_rad: f32,
        next_f32: &mut impl FnMut() -> f32,
        out: &mut Vec<Mesh>,
    ) -> Result<()> {
        let r1 = (r0 * 0.62).max(0.004);
        let mid = origin + dir * (len * 0.52)
            + Vec3::new((next_f32() - 0.5) * len * 0.14, 0.0, (next_f32() - 0.5) * len * 0.14);
        let tip = origin + dir * len
            + Vec3::new((next_f32() - 0.5) * len * 0.18, 0.0, (next_f32() - 0.5) * len * 0.18);
        let path = catmull_rom_path(&[origin, mid, tip], 4)?;
        let m = path.len();
        let scales: Vec<f32> = (0..m)
            .map(|i| {
                let t = i as f32 / (m - 1) as f32;
                r0 * (1.0 - t) + r1 * t
            })
            .collect();
        let prof = circle_profile(1.0, if level > 2 { 8 } else { 6 });
        let twists = vec![0.0; m];
        out.push(sweep_profile_along_path(&path, &prof, &scales, &twists, true, 55.0)?);

        if level > 1 {
            let children = if level >= 3 { 3 } else { 2 };
            let up = if dir.y.abs() < 0.95 { Vec3::Y } else { Vec3::X };
            let t1 = up.cross(dir).normalize();
            let t2 = dir.cross(t1).normalize();
            let base_az = next_f32() * TAU;
            for c in 0..children {
                let az = base_az + (c as f32 / children as f32) * TAU + (next_f32() - 0.5) * 0.6;
                let tilt = spread_rad * (0.7 + 0.5 * next_f32());
                let radial = t1 * az.cos() + t2 * az.sin();
                let child_dir = (dir * tilt.cos() + radial * tilt.sin() + Vec3::Y * 0.18).normalize();
                let start_frac = 0.68 + 0.32 * next_f32();
                let child_origin = origin.lerp(tip, start_frac);
                grow(
                    child_origin,
                    child_dir,
                    len * (0.64 + 0.14 * next_f32()),
                    r1 * 0.92,
                    level - 1,
                    spread_rad,
                    next_f32,
                    out,
                )?;
            }
        }
        Ok(())
    }

    grow(
        Vec3::ZERO,
        Vec3::Y,
        height * 0.42,
        base_radius,
        depth,
        spread_deg.to_radians(),
        &mut next_f32,
        &mut parts,
    )?;
    Mesh::merge(&parts)
}

/// Rod or beam transform placing a Y-aligned primitive between endpoints `a` and `b`.
pub fn endpoint_frame(a: Vec3, b: Vec3) -> Result<(Mat4, f32)> {
    let delta = b - a;
    let len = delta.length();
    if len < 1e-6 {
        return Err(GeomError::Invalid("rod/beam endpoints must be distinct".into()));
    }
    let y = delta / len;
    let ref_v = if y.z.abs() < 0.99 { Vec3::Z } else { Vec3::Y };
    let x = y.cross(ref_v).normalize();
    let z = x.cross(y).normalize();
    let mid = (a + b) * 0.5;
    let mat = Mat4::from_cols(
        x.extend(0.0),
        y.extend(0.0),
        z.extend(0.0),
        mid.extend(1.0),
    );
    Ok((mat, len))
}

/// 3D convex hull via deterministic gift-wrapping / incremental hull on point cloud.
pub fn make_convex_hull(points: &[Vec3]) -> Result<Mesh> {
    if points.len() < 4 {
        return Err(GeomError::Invalid("hull needs at least 4 non-coplanar points".into()));
    }
    // Deduplicate quantized points
    let mut pts = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for &p in points {
        let key = [
            (p.x * 10_000.0).round() as i64,
            (p.y * 10_000.0).round() as i64,
            (p.z * 10_000.0).round() as i64,
        ];
        if seen.insert(key) {
            pts.push(p);
        }
    }
    if pts.len() < 4 {
        return Err(GeomError::Invalid("hull points are degenerate".into()));
    }
    // Downsample gracefully if huge (hull of extreme directions + subsample)
    if pts.len() > 512 {
        let step = (pts.len() / 512).max(1);
        pts = pts.into_iter().step_by(step).collect();
    }

    // Build initial tetrahedron from extreme points
    let i0 = (0..pts.len()).min_by(|&a, &b| pts[a].x.total_cmp(&pts[b].x)).unwrap();
    let i1 = (0..pts.len()).max_by(|&a, &b| (pts[a] - pts[i0]).length_squared().total_cmp(&(pts[b] - pts[i0]).length_squared())).unwrap();
    let e01 = (pts[i1] - pts[i0]).normalize_or_zero();
    let i2 = (0..pts.len())
        .max_by(|&a, &b| {
            (pts[a] - pts[i0]).cross(e01).length_squared()
                .total_cmp(&(pts[b] - pts[i0]).cross(e01).length_squared())
        })
        .unwrap();
    let n012 = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]).normalize_or_zero();
    let i3 = (0..pts.len())
        .max_by(|&a, &b| (pts[a] - pts[i0]).dot(n012).abs().total_cmp(&(pts[b] - pts[i0]).dot(n012).abs()))
        .unwrap();
    if (pts[i3] - pts[i0]).dot(n012).abs() < 1e-6 {
        return Err(GeomError::Invalid("hull points are coplanar".into()));
    }

    let center = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;
    let orient = |a: usize, b: usize, c: usize| -> [usize; 3] {
        let n = (pts[b] - pts[a]).cross(pts[c] - pts[a]);
        if n.dot(pts[a] - center) < 0.0 {
            [a, c, b]
        } else {
            [a, b, c]
        }
    };
    let mut faces: Vec<[usize; 3]> = vec![
        orient(i0, i1, i2),
        orient(i0, i1, i3),
        orient(i0, i2, i3),
        orient(i1, i2, i3),
    ];

    // Incremental insertion
    for pi in 0..pts.len() {
        if pi == i0 || pi == i1 || pi == i2 || pi == i3 {
            continue;
        }
        let p = pts[pi];
        let mut visible = vec![false; faces.len()];
        let mut any_vis = false;
        for (fi, &[a, b, c]) in faces.iter().enumerate() {
            let n = (pts[b] - pts[a]).cross(pts[c] - pts[a]);
            if n.dot(p - pts[a]) > 1e-6 {
                visible[fi] = true;
                any_vis = true;
            }
        }
        if !any_vis {
            continue;
        }
        // Horizon edges: directed edges (u,v) of visible faces whose twin (v,u) is NOT visible
        let mut vis_edges = std::collections::HashSet::new();
        for (fi, &[a, b, c]) in faces.iter().enumerate() {
            if visible[fi] {
                vis_edges.insert((a, b));
                vis_edges.insert((b, c));
                vis_edges.insert((c, a));
            }
        }
        let mut new_faces = Vec::with_capacity(faces.len());
        for (fi, &f) in faces.iter().enumerate() {
            if !visible[fi] {
                new_faces.push(f);
            }
        }
        for &(u, v) in &vis_edges {
            if !vis_edges.contains(&(v, u)) {
                new_faces.push([u, v, pi]);
            }
        }
        faces = new_faces;
    }

    let mut verts = Vec::with_capacity(faces.len() * 3);
    let mut indices = Vec::with_capacity(faces.len() * 3);
    for [a, b, c] in faces {
        let pa = pts[a];
        let pb = pts[b];
        let pc = pts[c];
        let n = (pb - pa).cross(pc - pa).normalize_or_zero();
        let base = verts.len() as u32;
        verts.push(Vertex::new(pa, n, Vec2::new(pa.x, pa.z)));
        verts.push(Vertex::new(pb, n, Vec2::new(pb.x, pb.z)));
        verts.push(Vertex::new(pc, n, Vec2::new(pc.x, pc.z)));
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    Ok(Mesh::new(verts, indices)?.with_provenance(SolidProvenance::ClosedSolid))
}

/// Image-driven 3D bas-relief mesh displaced along `+Z` from grayscale luminance of an RGBA8 buffer.
///
/// - When `circle_mask` is true, maps a uniform `(res+1)x(res+1)` square grid onto the unit disk via
///   elliptical grid mapping (`dx = s*sqrt(1 - t^2/2), dy = t*sqrt(1 - s^2/2)`), yielding a razor-smooth
///   circular medallion rim with zero polar pinching and extruded cylindrical side wall + flat back cap.
/// - When `circle_mask` is false, builds a rectangular plaque with side skirts and flat back cap.
/// - UVs follow standard image layout: `u in [0, 1]` left->right, `v in [0, 1]` top->bottom (`+Y` -> `-Y`).
pub fn make_relief_mesh(
    rgba: &[u8],
    img_w: u32,
    img_h: u32,
    width: f32,
    height: f32,
    depth: f32,
    res: usize,
    circle_mask: bool,
    base_thickness: f32,
    smooth_passes: usize,
) -> Result<Mesh> {
    if width <= 0.0 || height <= 0.0 || img_w == 0 || img_h == 0 || rgba.len() < (img_w * img_h * 4) as usize {
        return Err(GeomError::Invalid("invalid relief_mesh dimensions or image buffer".into()));
    }
    let n = res.clamp(16, 384);
    let side = n + 1;
    let base_z = base_thickness.max(0.0);

    let sample_luma = |u: f32, v: f32| -> f32 {
        let fx = (u.clamp(0.0, 1.0) * (img_w - 1) as f32).clamp(0.0, (img_w - 1) as f32);
        let fy = (v.clamp(0.0, 1.0) * (img_h - 1) as f32).clamp(0.0, (img_h - 1) as f32);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(img_w - 1);
        let y1 = (y0 + 1).min(img_h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let px_luma = |x: u32, y: u32| -> f32 {
            let idx = ((y * img_w + x) * 4) as usize;
            let r = rgba[idx] as f32 / 255.0;
            let g = rgba[idx + 1] as f32 / 255.0;
            let b = rgba[idx + 2] as f32 / 255.0;
            0.2126 * r + 0.7152 * g + 0.0722 * b
        };
        let l00 = px_luma(x0, y0);
        let l10 = px_luma(x1, y0);
        let l01 = px_luma(x0, y1);
        let l11 = px_luma(x1, y1);
        let top = l00 + (l10 - l00) * tx;
        let bot = l01 + (l11 - l01) * tx;
        top + (bot - top) * ty
    };

    let mut pos_xy = Vec::with_capacity(side * side);
    let mut uvs = Vec::with_capacity(side * side);
    let mut heights = vec![0.0f32; side * side];

    for iy in 0..side {
        let fy = iy as f32 / n as f32; // 0 = top (+Y), 1 = bottom (-Y)
        let t = 1.0 - 2.0 * fy;        // +1 at top, -1 at bottom
        for ix in 0..side {
            let fx = ix as f32 / n as f32; // 0 = left (-X), 1 = right (+X)
            let s = 2.0 * fx - 1.0;        // -1 at left, +1 at right
            let (dx, dy, u, v) = if circle_mask {
                let d_x = s * (1.0 - 0.5 * t * t).max(0.0).sqrt();
                let d_y = t * (1.0 - 0.5 * s * s).max(0.0).sqrt();
                (d_x, d_y, 0.5 + 0.5 * d_x, 0.5 - 0.5 * d_y)
            } else {
                (s, t, fx, fy)
            };
            let idx = iy * side + ix;
            pos_xy.push(Vec2::new(dx * width * 0.5, dy * height * 0.5));
            uvs.push(Vec2::new(u, v));
            heights[idx] = sample_luma(u, v);
        }
    }

    // Optional light 3x3 Gaussian smoothing to suppress 8-bit heightmap staircase stepping
    for _ in 0..smooth_passes.min(6) {
        let prev = heights.clone();
        for iy in 1..n {
            for ix in 1..n {
                let c = iy * side + ix;
                heights[c] = (prev[c - side - 1]
                    + 2.0 * prev[c - side]
                    + prev[c - side + 1]
                    + 2.0 * prev[c - 1]
                    + 4.0 * prev[c]
                    + 2.0 * prev[c + 1]
                    + prev[c + side - 1]
                    + 2.0 * prev[c + side]
                    + prev[c + side + 1])
                    / 16.0;
            }
        }
    }

    let front_pos: Vec<Vec3> = pos_xy
        .iter()
        .zip(heights.iter())
        .map(|(xy, &h)| Vec3::new(xy.x, xy.y, base_z + h * depth))
        .collect();

    // Compute smooth area-weighted vertex normals for the front relief surface
    let mut front_normals = vec![Vec3::ZERO; side * side];
    let mut front_indices: Vec<u32> = Vec::with_capacity(n * n * 6);
    for iy in 0..n {
        for ix in 0..n {
            let tl = (iy * side + ix) as u32;
            let tr = tl + 1;
            let bl = ((iy + 1) * side + ix) as u32;
            let br = bl + 1;
            // Counter-clockwise winding facing +Z: (tl, bl, br) and (tl, br, tr)
            let p_tl = front_pos[tl as usize];
            let p_tr = front_pos[tr as usize];
            let p_bl = front_pos[bl as usize];
            let p_br = front_pos[br as usize];
            let n1 = (p_bl - p_tl).cross(p_br - p_tl);
            let n2 = (p_br - p_tl).cross(p_tr - p_tl);
            front_normals[tl as usize] += n1 + n2;
            front_normals[bl as usize] += n1;
            front_normals[br as usize] += n1 + n2;
            front_normals[tr as usize] += n2;
            front_indices.extend_from_slice(&[tl, bl, br, tl, br, tr]);
        }
    }

    let mut verts: Vec<Vertex> = Vec::with_capacity(side * side + 16 * n + 8);
    let mut indices: Vec<u32> = Vec::with_capacity(front_indices.len() + 24 * n + 12);

    for i in 0..(side * side) {
        let nrm = if front_normals[i].length_squared() > 1e-12 {
            front_normals[i].normalize()
        } else {
            Vec3::Z
        };
        verts.push(Vertex::new(front_pos[i], nrm, uvs[i]));
    }
    indices.extend_from_slice(&front_indices);

    // Build perimeter loop in CCW order when viewed from +Z:
    // Top edge: (0, n..0) left-going, Left edge: (0..n, 0) down-going, Bottom edge: (n, 0..n) right-going, Right edge: (n..0, n) up-going
    let mut ring: Vec<usize> = Vec::with_capacity(4 * n);
    for ix in (1..=n).rev() {
        ring.push(ix); // top row (iy=0), right -> left
    }
    for iy in 0..n {
        ring.push(iy * side); // left col (ix=0), top -> bottom
    }
    for ix in 0..n {
        ring.push(n * side + ix); // bottom row (iy=n), left -> right
    }
    for iy in (1..=n).rev() {
        ring.push(iy * side + n); // right col (ix=n), bottom -> top
    }

    // Extrude crisp side wall skirt from front perimeter back to z = 0
    let ring_len = ring.len();
    for k in 0..ring_len {
        let i0 = ring[k];
        let i1 = ring[(k + 1) % ring_len];
        let f0 = front_pos[i0];
        let f1 = front_pos[i1];
        let b0 = Vec3::new(f0.x, f0.y, 0.0);
        let b1 = Vec3::new(f1.x, f1.y, 0.0);
        // Outward side normal: edge along CCW perimeter is (f1 - f0), back is -Z -> outward = (f1 - f0) x (-Z)
        let edge = f1 - f0;
        let out_n = Vec3::new(edge.y, -edge.x, 0.0).normalize_or_zero();
        let nrm = if out_n.length_squared() > 1e-8 { out_n } else { Vec3::X };
        let base = verts.len() as u32;
        verts.push(Vertex::new(f0, nrm, uvs[i0]));
        verts.push(Vertex::new(b0, nrm, uvs[i0]));
        verts.push(Vertex::new(b1, nrm, uvs[i1]));
        verts.push(Vertex::new(f1, nrm, uvs[i1]));
        // Winding so outward normal matches cross(b0-f0, b1-f0): (f0, b0, b1) -> (-Z) x (edge) = +out_n?
        // Verify: edge = (+1, 0, 0) on bottom edge, out_n = (0, -1, 0).
        // (f1 - f0) = (+1, 0, 0), (b0 - f0) = (0, 0, -h).
        // cross(f1 - f0, b0 - f0) = (1,0,0) x (0,0,-h) = (0, +h, 0) = -out_n.
        // So cross(b0 - f0, f1 - f0) = (0, -h, 0) = +out_n -> CCW = (f0, b0, b1) and (f0, b1, f1)?
        // Wait: (b0 - f0) x (b1 - f0) = (0,0,-h) x (1,0,-h) = (0, -h, 0) = +out_n! Exact!
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    // Flat back cap at z = 0 facing -Z (triangle fan from center)
    let back_center = verts.len() as u32;
    verts.push(Vertex::new(Vec3::ZERO, -Vec3::Z, Vec2::new(0.5, 0.5)));
    let back_ring_start = verts.len() as u32;
    for &ri in &ring {
        let p = front_pos[ri];
        verts.push(Vertex::new(Vec3::new(p.x, p.y, 0.0), -Vec3::Z, uvs[ri]));
    }
    for k in 0..ring_len as u32 {
        let a = back_ring_start + k;
        let b = back_ring_start + ((k + 1) % ring_len as u32);
        // Ring is CCW around +Z, so CW around -Z -> flip (center, b, a) for outward -Z normal
        indices.extend_from_slice(&[back_center, b, a]);
    }

    let prov = if base_z > 1e-5 {
        SolidProvenance::ClosedSolid
    } else {
        SolidProvenance::ThinShell
    };
    Ok(Mesh::new(verts, indices)?.with_provenance(prov))
}

/// Exact 1D squared Euclidean distance transform via Felzenszwalb & Huttenlocher (2012)
/// lower envelope of parabolas in O(n).
fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    const INF_THRESH: f32 = 1e11;
    const INF_VAL: f32 = 1e12;
    let mut k: usize = 0;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        if fq >= INF_THRESH {
            continue;
        }
        loop {
            let r = v[k];
            let fr = f[r];
            let s = if fr >= INF_THRESH {
                f32::NEG_INFINITY
            } else {
                ((fq + (q * q) as f32) - (fr + (r * r) as f32)) / (2.0 * (q as f32 - r as f32))
            };
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    if f[v[0]] >= INF_THRESH {
        for slot in d.iter_mut() {
            *slot = INF_VAL;
        }
        return;
    }
    let mut k: usize = 0;
    for p in 0..n {
        let pf = p as f32;
        while z[k + 1] < pf {
            k += 1;
        }
        let dp = pf - v[k] as f32;
        d[p] = dp * dp + f[v[k]];
    }
}

/// Exact 2D Euclidean distance transform (in grid cells) from outside (`!inside[i]`) pixels.
fn edt_2d(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF_VAL: f32 = 1e12;
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];
    let max_dim = w.max(h);
    let mut f = vec![0.0f32; max_dim];
    let mut d = vec![0.0f32; max_dim];
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0f32; max_dim + 1];

    // Pass 1: along columns
    for ix in 0..w {
        for iy in 0..h {
            f[iy] = if inside[iy * w + ix] { INF_VAL } else { 0.0 };
        }
        edt_1d(&f[..h], &mut d[..h], &mut v[..h], &mut z[..=h]);
        for iy in 0..h {
            tmp[iy * w + ix] = d[iy];
        }
    }
    // Pass 2: along rows
    for iy in 0..h {
        let row_off = iy * w;
        f[..w].copy_from_slice(&tmp[row_off..row_off + w]);
        edt_1d(&f[..w], &mut d[..w], &mut v[..w], &mut z[..=w]);
        for ix in 0..w {
            out[row_off + ix] = d[ix].max(0.0).sqrt();
        }
    }
    out
}

#[inline]
fn point_segment_dist_sq(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 < 1e-12 {
        return (p - a).length_squared();
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (p - proj).length_squared()
}

/// Thick beveled 3D cutout mesh extruded from an RGBA image alpha mask.
///
/// Uses Felzenszwalb & Huttenlocher exact 2D Euclidean distance transform, shared-vertex
/// Marching Squares with Taubin-smoothed 2D contour loops and winding-guarded interior
/// cap relaxation, exact point-to-segment bevel distances, and a unified 5-ring rounded
/// extruded edge profile so curved forged stems shade smoothly without diagonal staircase
/// or zipper artifacts.
pub fn make_cutout_mesh(
    rgba: &[u8],
    img_w: u32,
    img_h: u32,
    width: f32,
    height: f32,
    thickness: f32,
    res: usize,
    bevel: f32,
    sculpt: f32,
    alpha_cut: f32,
) -> Result<Mesh> {
    if width <= 0.0
        || height <= 0.0
        || thickness <= 0.0
        || img_w == 0
        || img_h == 0
        || rgba.len() < (img_w * img_h * 4) as usize
    {
        return Err(GeomError::Invalid(
            "invalid cutout_mesh dimensions or image buffer".into(),
        ));
    }
    let n = res.clamp(24, 320);
    let side = n + 1;
    let acut = alpha_cut.clamp(0.05, 0.95);
    let half_t = 0.5 * thickness;
    let bev = bevel.clamp(0.0, 1.0);
    let scl = sculpt.clamp(0.0, 1.0);
    let edge_flat = (1.0 - 0.65 * bev).clamp(0.25, 1.0);
    let z_rim = half_t * edge_flat;
    let cell_w = width / n as f32;
    let cell_h = height / n as f32;
    let cell_size = 0.5 * (cell_w + cell_h);

    let sample_al = |u: f32, v: f32| -> (f32, f32) {
        let fx = (u.clamp(0.0, 1.0) * (img_w - 1) as f32).clamp(0.0, (img_w - 1) as f32);
        let fy = (v.clamp(0.0, 1.0) * (img_h - 1) as f32).clamp(0.0, (img_h - 1) as f32);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(img_w - 1);
        let y1 = (y0 + 1).min(img_h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let px = |x: u32, y: u32| -> (f32, f32) {
            let idx = ((y * img_w + x) * 4) as usize;
            let r = rgba[idx] as f32 / 255.0;
            let g = rgba[idx + 1] as f32 / 255.0;
            let b = rgba[idx + 2] as f32 / 255.0;
            let a = rgba[idx + 3] as f32 / 255.0;
            (a, 0.2126 * r + 0.7152 * g + 0.0722 * b)
        };
        let (a00, l00) = px(x0, y0);
        let (a10, l10) = px(x1, y0);
        let (a01, l01) = px(x0, y1);
        let (a11, l11) = px(x1, y1);
        let a = (a00 + (a10 - a00) * tx) * (1.0 - ty) + (a01 + (a11 - a01) * tx) * ty;
        let l = (l00 + (l10 - l00) * tx) * (1.0 - ty) + (l01 + (l11 - l01) * tx) * ty;
        (a, l)
    };

    let mut alpha = vec![0.0f32; side * side];
    let mut luma = vec![0.0f32; side * side];
    let mut gx_pos = vec![0.0f32; side * side];
    let mut gy_pos = vec![0.0f32; side * side];

    for iy in 0..side {
        let v = iy as f32 / n as f32;
        let y = (0.5 - v) * height;
        for ix in 0..side {
            let u = ix as f32 / n as f32;
            let x = (u - 0.5) * width;
            let idx = iy * side + ix;
            let (a, l) = sample_al(u, v);
            alpha[idx] = a;
            luma[idx] = l;
            gx_pos[idx] = x;
            gy_pos[idx] = y;
        }
    }

    // Gentle sub-grid anti-aliasing on alpha (preserves thin stems while reducing pixel aliasing)
    let mut alpha_s = alpha.clone();
    for iy in 1..n {
        for ix in 1..n {
            let c = iy * side + ix;
            let g = (alpha[c - side - 1]
                + 2.0 * alpha[c - side]
                + alpha[c - side + 1]
                + 2.0 * alpha[c - 1]
                + 4.0 * alpha[c]
                + 2.0 * alpha[c + 1]
                + alpha[c + side - 1]
                + 2.0 * alpha[c + side]
                + alpha[c + side + 1])
                / 16.0;
            alpha_s[c] = 0.45 * alpha[c] + 0.55 * g;
        }
    }
    let alpha = alpha_s;

    // Smooth luma slightly for clean forged relief modulation
    let mut luma_s = luma.clone();
    for iy in 1..n {
        for ix in 1..n {
            let c = iy * side + ix;
            luma_s[c] = (luma[c - side - 1]
                + 2.0 * luma[c - side]
                + luma[c - side + 1]
                + 2.0 * luma[c - 1]
                + 4.0 * luma[c]
                + 2.0 * luma[c + 1]
                + luma[c + side - 1]
                + 2.0 * luma[c + side]
                + luma[c + side + 1])
                / 16.0;
        }
    }

    // Exact 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher) in grid cells
    let inside_mask: Vec<bool> = alpha.iter().map(|&a| a >= acut).collect();
    let d_grid = edt_2d(&inside_mask, side, side);

    // ---- Shared 2D Cap Mesh Extraction (exact Marching Squares with welded crossing vertices) ----
    let mut cap_pts: Vec<Vec2> = Vec::with_capacity(side * side / 2);
    let mut is_boundary: Vec<bool> = Vec::with_capacity(side * side / 2);
    let mut is_pinned: Vec<bool> = Vec::with_capacity(side * side / 2);
    let mut grid_vid = vec![u32::MAX; side * side];
    // Horizontal edges: (ix, iy) -- (ix + 1, iy), size side * n
    let mut h_cross = vec![u32::MAX; side * n];
    // Vertical edges: (ix, iy) -- (ix, iy + 1), size n * side
    let mut v_cross = vec![u32::MAX; n * side];

    let mut cap_tris: Vec<[usize; 3]> = Vec::with_capacity(n * n);
    let mut boundary_edges: Vec<(usize, usize)> = Vec::with_capacity(n * 16);

    let ensure_grid_vid = |idx: usize,
                           grid_vid: &mut [u32],
                           cap_pts: &mut Vec<Vec2>,
                           is_boundary: &mut Vec<bool>,
                           is_pinned: &mut Vec<bool>|
     -> usize {
        if grid_vid[idx] == u32::MAX {
            let ix = idx % side;
            let iy = idx / side;
            let vid = cap_pts.len();
            cap_pts.push(Vec2::new(gx_pos[idx], gy_pos[idx]));
            let on_frame = ix == 0 || ix == n || iy == 0 || iy == n;
            is_boundary.push(on_frame);
            is_pinned.push(on_frame);
            grid_vid[idx] = vid as u32;
        }
        grid_vid[idx] as usize
    };

    let ensure_cross_vid = |i0: usize,
                            i1: usize,
                            h_cross: &mut [u32],
                            v_cross: &mut [u32],
                            cap_pts: &mut Vec<Vec2>,
                            is_boundary: &mut Vec<bool>,
                            is_pinned: &mut Vec<bool>|
     -> usize {
        let (a, b) = if i0 < i1 { (i0, i1) } else { (i1, i0) };
        let ax = a % side;
        let ay = a / side;
        let bx = b % side;
        let is_horiz = ay == b / side;
        let slot = if is_horiz {
            &mut h_cross[ay * n + ax]
        } else {
            &mut v_cross[ay * side + ax]
        };
        if *slot == u32::MAX {
            let aa = alpha[a];
            let ab = alpha[b];
            let denom = ab - aa;
            let t = if denom.abs() > 1e-6 {
                ((acut - aa) / denom).clamp(0.05, 0.95)
            } else {
                0.5
            };
            let pos = Vec2::new(
                gx_pos[a] + (gx_pos[b] - gx_pos[a]) * t,
                gy_pos[a] + (gy_pos[b] - gy_pos[a]) * t,
            );
            let on_frame = if is_horiz {
                ay == 0 || ay == n
            } else {
                ax == 0 || ax == n || bx == 0 || bx == n
            };
            let vid = cap_pts.len();
            cap_pts.push(pos);
            is_boundary.push(true);
            is_pinned.push(on_frame);
            *slot = vid as u32;
        }
        *slot as usize
    };

    let emit_cap_poly = |poly: &[usize], cap_tris: &mut Vec<[usize; 3]>| {
        if poly.len() < 3 {
            return;
        }
        let v0 = poly[0];
        for k in 1..(poly.len() - 1) {
            cap_tris.push([v0, poly[k], poly[k + 1]]);
        }
    };

    for iy in 0..n {
        for ix in 0..n {
            // CCW order around +Z: tl(0), bl(1), br(2), tr(3)
            let c = [
                iy * side + ix,
                (iy + 1) * side + ix,
                (iy + 1) * side + ix + 1,
                iy * side + ix + 1,
            ];
            let ins = [
                inside_mask[c[0]],
                inside_mask[c[1]],
                inside_mask[c[2]],
                inside_mask[c[3]],
            ];
            let mask = (ins[0] as u8)
                | ((ins[1] as u8) << 1)
                | ((ins[2] as u8) << 2)
                | ((ins[3] as u8) << 3);

            if mask == 0 {
                continue;
            }
            if mask == 15 {
                let v0 = ensure_grid_vid(c[0], &mut grid_vid, &mut cap_pts, &mut is_boundary, &mut is_pinned);
                let v1 = ensure_grid_vid(c[1], &mut grid_vid, &mut cap_pts, &mut is_boundary, &mut is_pinned);
                let v2 = ensure_grid_vid(c[2], &mut grid_vid, &mut cap_pts, &mut is_boundary, &mut is_pinned);
                let v3 = ensure_grid_vid(c[3], &mut grid_vid, &mut cap_pts, &mut is_boundary, &mut is_pinned);
                cap_tris.push([v0, v1, v2]);
                cap_tris.push([v0, v2, v3]);
            } else if mask == 5 || mask == 10 {
                let a_mid = 0.25 * (alpha[c[0]] + alpha[c[1]] + alpha[c[2]] + alpha[c[3]]);
                let corners = if mask == 5 { [0usize, 2] } else { [1usize, 3] };
                if a_mid < acut {
                    for &k in &corners {
                        let prev = (k + 3) % 4;
                        let next = (k + 1) % 4;
                        let vk = ensure_grid_vid(c[k], &mut grid_vid, &mut cap_pts, &mut is_boundary, &mut is_pinned);
                        let v_exit = ensure_cross_vid(
                            c[k],
                            c[next],
                            &mut h_cross,
                            &mut v_cross,
                            &mut cap_pts,
                            &mut is_boundary,
                            &mut is_pinned,
                        );
                        let v_entry = ensure_cross_vid(
                            c[prev],
                            c[k],
                            &mut h_cross,
                            &mut v_cross,
                            &mut cap_pts,
                            &mut is_boundary,
                            &mut is_pinned,
                        );
                        emit_cap_poly(&[vk, v_exit, v_entry], &mut cap_tris);
                        boundary_edges.push((v_exit, v_entry));
                    }
                } else {
                    let mut poly = Vec::with_capacity(6);
                    let mut exits = Vec::with_capacity(2);
                    let mut entries = Vec::with_capacity(2);
                    for e in 0..4 {
                        let e_next = (e + 1) % 4;
                        if ins[e] {
                            let ve = ensure_grid_vid(
                                c[e],
                                &mut grid_vid,
                                &mut cap_pts,
                                &mut is_boundary,
                                &mut is_pinned,
                            );
                            poly.push(ve);
                            if !ins[e_next] {
                                let vx = ensure_cross_vid(
                                    c[e],
                                    c[e_next],
                                    &mut h_cross,
                                    &mut v_cross,
                                    &mut cap_pts,
                                    &mut is_boundary,
                                    &mut is_pinned,
                                );
                                poly.push(vx);
                                exits.push(vx);
                            }
                        } else if ins[e_next] {
                            let vn = ensure_cross_vid(
                                c[e],
                                c[e_next],
                                &mut h_cross,
                                &mut v_cross,
                                &mut cap_pts,
                                &mut is_boundary,
                                &mut is_pinned,
                            );
                            poly.push(vn);
                            entries.push(vn);
                        }
                    }
                    emit_cap_poly(&poly, &mut cap_tris);
                    if exits.len() == 2 && entries.len() == 2 {
                        if mask == 5 {
                            boundary_edges.push((exits[0], entries[0]));
                            boundary_edges.push((exits[1], entries[1]));
                        } else {
                            boundary_edges.push((exits[0], entries[1]));
                            boundary_edges.push((exits[1], entries[0]));
                        }
                    }
                }
            } else {
                let mut poly = Vec::with_capacity(5);
                let mut v_exit: Option<usize> = None;
                let mut v_entry: Option<usize> = None;
                for e in 0..4 {
                    let e_next = (e + 1) % 4;
                    if ins[e] {
                        let ve = ensure_grid_vid(
                            c[e],
                            &mut grid_vid,
                            &mut cap_pts,
                            &mut is_boundary,
                            &mut is_pinned,
                        );
                        poly.push(ve);
                        if !ins[e_next] {
                            let vx = ensure_cross_vid(
                                c[e],
                                c[e_next],
                                &mut h_cross,
                                &mut v_cross,
                                &mut cap_pts,
                                &mut is_boundary,
                                &mut is_pinned,
                            );
                            poly.push(vx);
                            v_exit = Some(vx);
                        }
                    } else if ins[e_next] {
                        let vn = ensure_cross_vid(
                            c[e],
                            c[e_next],
                            &mut h_cross,
                            &mut v_cross,
                            &mut cap_pts,
                            &mut is_boundary,
                            &mut is_pinned,
                        );
                        poly.push(vn);
                        v_entry = Some(vn);
                    }
                }
                emit_cap_poly(&poly, &mut cap_tris);
                if let (Some(vx), Some(vn)) = (v_exit, v_entry) {
                    boundary_edges.push((vx, vn));
                }
            }

            // Cap any solid edge touching the outer image frame using the exact same shared vertices
            let mut cap_border = |i0: usize, i1: usize| {
                let in0 = inside_mask[i0];
                let in1 = inside_mask[i1];
                if in0 && in1 {
                    let v0 = ensure_grid_vid(i0, &mut grid_vid, &mut cap_pts, &mut is_boundary, &mut is_pinned);
                    let v1 = ensure_grid_vid(i1, &mut grid_vid, &mut cap_pts, &mut is_boundary, &mut is_pinned);
                    is_boundary[v0] = true;
                    is_boundary[v1] = true;
                    is_pinned[v0] = true;
                    is_pinned[v1] = true;
                    boundary_edges.push((v0, v1));
                } else if in0 != in1 {
                    let vm = ensure_cross_vid(
                        i0,
                        i1,
                        &mut h_cross,
                        &mut v_cross,
                        &mut cap_pts,
                        &mut is_boundary,
                        &mut is_pinned,
                    );
                    is_boundary[vm] = true;
                    is_pinned[vm] = true;
                    if in0 {
                        let v0 = ensure_grid_vid(i0, &mut grid_vid, &mut cap_pts, &mut is_boundary, &mut is_pinned);
                        is_boundary[v0] = true;
                        is_pinned[v0] = true;
                        boundary_edges.push((v0, vm));
                    } else {
                        let v1 = ensure_grid_vid(i1, &mut grid_vid, &mut cap_pts, &mut is_boundary, &mut is_pinned);
                        is_boundary[v1] = true;
                        is_pinned[v1] = true;
                        boundary_edges.push((vm, v1));
                    }
                }
            };
            if ix == 0 {
                cap_border(c[0], c[1]);
            }
            if iy == n - 1 {
                cap_border(c[1], c[2]);
            }
            if ix == n - 1 {
                cap_border(c[2], c[3]);
            }
            if iy == 0 {
                cap_border(c[3], c[0]);
            }
        }
    }

    if cap_tris.is_empty() {
        return Err(GeomError::Invalid(
            "cutout_mesh: no opaque pixels above alpha_cut".into(),
        ));
    }

    let n_cap = cap_pts.len();

    // ---- Contour Chaining & Mesh Adjacency for Taubin Smoothing + Interior Cap Relaxation ----
    let mut b_in: Vec<Vec<usize>> = vec![Vec::new(); n_cap];
    let mut b_out: Vec<Vec<usize>> = vec![Vec::new(); n_cap];
    for &(u, v) in &boundary_edges {
        b_out[u].push(v);
        b_in[v].push(u);
    }

    let mut v_tris: Vec<Vec<[usize; 3]>> = vec![Vec::new(); n_cap];
    let mut v_neighbors: Vec<Vec<usize>> = vec![Vec::new(); n_cap];
    for &tri in &cap_tris {
        for &vid in &tri {
            v_tris[vid].push(tri);
        }
        v_neighbors[tri[0]].push(tri[1]);
        v_neighbors[tri[0]].push(tri[2]);
        v_neighbors[tri[1]].push(tri[2]);
        v_neighbors[tri[1]].push(tri[0]);
        v_neighbors[tri[2]].push(tri[0]);
        v_neighbors[tri[2]].push(tri[1]);
    }
    for nbs in &mut v_neighbors {
        nbs.sort_unstable();
        nbs.dedup();
    }

    // BFS ring distance from boundary contour (0 = boundary, 1..3 = interior relaxation rings)
    let mut ring_dist = vec![u8::MAX; n_cap];
    let mut bfs = std::collections::VecDeque::new();
    for vid in 0..n_cap {
        if is_boundary[vid] {
            ring_dist[vid] = 0;
            bfs.push_back(vid);
        }
    }
    while let Some(u) = bfs.pop_front() {
        let d_next = ring_dist[u].saturating_add(1);
        if d_next > 3 {
            continue;
        }
        for &nb in &v_neighbors[u] {
            if ring_dist[nb] > d_next {
                ring_dist[nb] = d_next;
                bfs.push_back(nb);
            }
        }
    }

    // Identify smoothable closed-contour vertices (unpinned, exact manifold degree 1-in/1-out)
    let smooth_contour_verts: Vec<(usize, usize, usize)> = (0..n_cap)
        .filter_map(|vid| {
            if is_boundary[vid]
                && !is_pinned[vid]
                && b_in[vid].len() == 1
                && b_out[vid].len() == 1
            {
                Some((vid, b_in[vid][0], b_out[vid][0]))
            } else {
                None
            }
        })
        .collect();
    let relax_interior_verts: Vec<(usize, f32)> = (0..n_cap)
        .filter_map(|vid| {
            if !is_boundary[vid] && !is_pinned[vid] {
                match ring_dist[vid] {
                    1 => Some((vid, 0.45f32)),
                    2 => Some((vid, 0.28f32)),
                    3 => Some((vid, 0.14f32)),
                    _ => None,
                }
            } else {
                None
            }
        })
        .collect();

    let orig_pts = cap_pts.clone();
    let min_tri_area = 1e-10 * cell_w * cell_h;
    let max_disp = 1.25 * cell_size;

    let move_keeps_winding = |vid: usize, cand: Vec2, pts: &[Vec2]| -> bool {
        for &[a, b, c] in &v_tris[vid] {
            let p0 = if a == vid { cand } else { pts[a] };
            let p1 = if b == vid { cand } else { pts[b] };
            let p2 = if c == vid { cand } else { pts[c] };
            if (p1 - p0).perp_dot(p2 - p0) <= min_tri_area {
                return false;
            }
        }
        true
    };

    let apply_guarded = |vid: usize, target: Vec2, pts: &mut [Vec2]| {
        let cur = pts[vid];
        let mut tgt = target;
        let disp = tgt - orig_pts[vid];
        let dlen = disp.length();
        if dlen > max_disp {
            tgt = orig_pts[vid] + disp * (max_disp / dlen);
        }
        for &frac in &[1.0f32, 0.5, 0.25] {
            let cand = cur.lerp(tgt, frac);
            if move_keeps_winding(vid, cand, pts) {
                pts[vid] = cand;
                return;
            }
        }
    };

    // 10 iterations of volume-preserving Taubin contour smoothing (lambda=0.50, mu=-0.53)
    // interleaved with winding-guarded 1..3-ring interior Laplacian relaxation.
    let mut targets: Vec<(usize, Vec2)> = Vec::with_capacity(smooth_contour_verts.len());
    let mut int_targets: Vec<(usize, Vec2)> = Vec::with_capacity(relax_interior_verts.len());
    for _ in 0..10 {
        // Taubin pass 1: shrink (lambda = 0.50)
        targets.clear();
        for &(vid, prev, next) in &smooth_contour_verts {
            let avg = 0.5 * (cap_pts[prev] + cap_pts[next]);
            targets.push((vid, cap_pts[vid] + 0.50 * (avg - cap_pts[vid])));
        }
        for &(vid, tgt) in &targets {
            apply_guarded(vid, tgt, &mut cap_pts);
        }

        // Interior 1..3-ring relaxation so cap mesh conforms cleanly to smoothed contour
        int_targets.clear();
        for &(vid, weight) in &relax_interior_verts {
            let nbs = &v_neighbors[vid];
            if nbs.is_empty() {
                continue;
            }
            let mut sum = Vec2::ZERO;
            for &nb in nbs {
                sum += cap_pts[nb];
            }
            let avg = sum / nbs.len() as f32;
            int_targets.push((vid, cap_pts[vid].lerp(avg, weight)));
        }
        for &(vid, tgt) in &int_targets {
            apply_guarded(vid, tgt, &mut cap_pts);
        }

        // Taubin pass 2: inflate (mu = -0.53) to preserve exact forged bar width
        targets.clear();
        for &(vid, prev, next) in &smooth_contour_verts {
            let avg = 0.5 * (cap_pts[prev] + cap_pts[next]);
            targets.push((vid, cap_pts[vid] - 0.53 * (avg - cap_pts[vid])));
        }
        for &(vid, tgt) in &targets {
            apply_guarded(vid, tgt, &mut cap_pts);
        }

        // Final interior settle for this iteration
        int_targets.clear();
        for &(vid, weight) in &relax_interior_verts {
            let nbs = &v_neighbors[vid];
            if nbs.is_empty() {
                continue;
            }
            let mut sum = Vec2::ZERO;
            for &nb in nbs {
                sum += cap_pts[nb];
            }
            let avg = sum / nbs.len() as f32;
            int_targets.push((vid, cap_pts[vid].lerp(avg, weight * 0.6)));
        }
        for &(vid, tgt) in &int_targets {
            apply_guarded(vid, tgt, &mut cap_pts);
        }
    }

    // ---- Exact Point-to-Smoothed-Contour Euclidean Distance in Bevel Band ----
    let bevel_cells = (1.8 + bev * 5.2).max(1.2);
    let b_grid = (n / 4).max(8);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); b_grid * b_grid];
    let pt_to_bucket = |p: Vec2| -> (usize, usize) {
        let u = (p.x / width + 0.5).clamp(0.0, 0.99999);
        let v = (0.5 - p.y / height).clamp(0.0, 0.99999);
        ((u * b_grid as f32) as usize, (v * b_grid as f32) as usize)
    };
    for (ei, &(u, v)) in boundary_edges.iter().enumerate() {
        let (bx0, by0) = pt_to_bucket(cap_pts[u]);
        let (bx1, by1) = pt_to_bucket(cap_pts[v]);
        let min_x = bx0.min(bx1);
        let max_x = bx0.max(bx1);
        let min_y = by0.min(by1);
        let max_y = by0.max(by1);
        for by in min_y..=max_y {
            for bx in min_x..=max_x {
                buckets[by * b_grid + bx].push(ei);
            }
        }
    }

    let sample_grid_field = |field: &[f32], p: Vec2| -> f32 {
        let u = (p.x / width + 0.5).clamp(0.0, 1.0);
        let v = (0.5 - p.y / height).clamp(0.0, 1.0);
        let fx = (u * n as f32).clamp(0.0, n as f32);
        let fy = (v * n as f32).clamp(0.0, n as f32);
        let x0 = (fx.floor() as usize).min(n - 1);
        let y0 = (fy.floor() as usize).min(n - 1);
        let x1 = x0 + 1;
        let y1 = y0 + 1;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let f00 = field[y0 * side + x0];
        let f10 = field[y0 * side + x1];
        let f01 = field[y1 * side + x0];
        let f11 = field[y1 * side + x1];
        (f00 + (f10 - f00) * tx) * (1.0 - ty) + (f01 + (f11 - f01) * tx) * ty
    };

    let bucket_span_cells = n as f32 / b_grid as f32;
    let search_r_buckets = ((bevel_cells + 2.5) / bucket_span_cells).ceil() as isize;
    let search_r_buckets = search_r_buckets.clamp(1, 6);

    let mut hz_cap = vec![z_rim; n_cap];
    for vid in 0..n_cap {
        if is_boundary[vid] {
            hz_cap[vid] = z_rim;
            continue;
        }
        let p = cap_pts[vid];
        let d_est = sample_grid_field(&d_grid, p);
        let d_exact_cells = if d_est < bevel_cells + 3.0 {
            let (bx, by) = pt_to_bucket(p);
            let min_x = (bx as isize - search_r_buckets).max(0) as usize;
            let max_x = (bx as isize + search_r_buckets).min(b_grid as isize - 1) as usize;
            let min_y = (by as isize - search_r_buckets).max(0) as usize;
            let max_y = (by as isize + search_r_buckets).min(b_grid as isize - 1) as usize;
            let mut best_sq = f32::INFINITY;
            for cy in min_y..=max_y {
                for cx in min_x..=max_x {
                    for &ei in &buckets[cy * b_grid + cx] {
                        let (eu, ev) = boundary_edges[ei];
                        let dsq = point_segment_dist_sq(p, cap_pts[eu], cap_pts[ev]);
                        if dsq < best_sq {
                            best_sq = dsq;
                        }
                    }
                }
            }
            if best_sq.is_finite() {
                best_sq.sqrt() / cell_size
            } else {
                d_est
            }
        } else {
            d_est
        };

        let u_b = (d_exact_cells / bevel_cells).clamp(0.0, 1.0);
        // Smooth C1/C2 finite-slope forged dome (no infinite-slope rim cliff)
        let quad_dome = u_b * (2.0 - u_b);
        let hermite = u_b * u_b * (3.0 - 2.0 * u_b);
        let round_prof = 0.65 * quad_dome + 0.35 * hermite;
        let prof = edge_flat + (1.0 - edge_flat) * round_prof;
        // Taper luminance relief smoothly to zero at the contour rim for a crisp bevel lip
        let l_val = sample_grid_field(&luma_s, p);
        let scl_eff = scl * hermite;
        let l_mod = (1.0 - scl_eff) + scl_eff * (0.65 + 0.70 * l_val);
        hz_cap[vid] = (half_t * prof * l_mod).max(z_rim);
    }

    // 3 passes of masked Laplacian smoothing on interior cap heights for C2-smooth diagonal stems
    for _ in 0..3 {
        let prev = hz_cap.clone();
        for vid in 0..n_cap {
            if is_boundary[vid] {
                continue;
            }
            let nbs = &v_neighbors[vid];
            if nbs.is_empty() {
                continue;
            }
            let mut sum = 0.0f32;
            for &nb in nbs {
                sum += prev[nb];
            }
            let avg = sum / nbs.len() as f32;
            hz_cap[vid] = (0.55 * prev[vid] + 0.45 * avg).max(z_rim);
        }
    }

    // ---- Smooth 2D Outward Normals & Local Curvature-Safe Rounded Edge Lip ----
    let mut out_n2 = vec![Vec2::ZERO; n_cap];
    for &(u, v) in &boundary_edges {
        let e = cap_pts[v] - cap_pts[u];
        let len = e.length();
        if len < 1e-7 {
            continue;
        }
        let n_seg = Vec2::new(e.y, -e.x); // already weighted by segment length
        out_n2[u] += n_seg;
        out_n2[v] += n_seg;
    }
    for vid in 0..n_cap {
        if out_n2[vid].length_squared() > 1e-12 {
            out_n2[vid] = out_n2[vid].normalize();
        }
    }

    let mut lip_r = vec![0.0f32; n_cap];
    let max_lip = (0.20 * half_t * bev).min(0.45 * cell_size);
    for &(vid, prev, next) in &smooth_contour_verts {
        let e0 = (cap_pts[vid] - cap_pts[prev]).normalize_or_zero();
        let e1 = (cap_pts[next] - cap_pts[vid]).normalize_or_zero();
        let n0 = Vec2::new(e0.y, -e0.x);
        let n1 = Vec2::new(e1.y, -e1.x);
        let cos_turn = n0.dot(n1);
        let t = ((cos_turn + 0.15) / 0.95).clamp(0.0, 1.0);
        let smooth_t = t * t * (3.0 - 2.0 * t);
        lip_r[vid] = max_lip * smooth_t;
    }

    // ---- Assemble Unified Watertight 3D Mesh (Front Cap + 5-Ring Rounded Wall + Back Cap) ----
    let pt_to_uv = |p: Vec2| -> Vec2 {
        Vec2::new(
            (p.x / width + 0.5).clamp(0.0, 1.0),
            (0.5 - p.y / height).clamp(0.0, 1.0),
        )
    };

    let mut verts: Vec<Vertex> = Vec::with_capacity(n_cap * 2 + boundary_edges.len() * 3);
    let mut front_vid = vec![0u32; n_cap];
    let mut back_vid = vec![0u32; n_cap];

    for vid in 0..n_cap {
        let p = cap_pts[vid];
        let uv_p = if is_boundary[vid] && !is_pinned[vid] {
            // Nudge rim UV slightly inward to avoid sampling transparent halo fringe
            pt_to_uv(p - out_n2[vid] * (0.28 * cell_size))
        } else {
            pt_to_uv(p)
        };
        let z = hz_cap[vid];
        let fid = verts.len() as u32;
        verts.push(Vertex::new(Vec3::new(p.x, p.y, z), Vec3::ZERO, uv_p));
        let bid = verts.len() as u32;
        verts.push(Vertex::new(Vec3::new(p.x, p.y, -z), Vec3::ZERO, uv_p));
        front_vid[vid] = fid;
        back_vid[vid] = bid;
    }

    // Intermediate extruded side-wall rings (Rings 1, 2, 3 between Ring 0 = front_vid & Ring 4 = back_vid)
    let mut ring1_vid = vec![u32::MAX; n_cap];
    let mut ring2_vid = vec![u32::MAX; n_cap];
    let mut ring3_vid = vec![u32::MAX; n_cap];

    for vid in 0..n_cap {
        if !is_boundary[vid] {
            continue;
        }
        let p = cap_pts[vid];
        let n2 = out_n2[vid];
        let rl = lip_r[vid];
        let uv_side = if !is_pinned[vid] {
            pt_to_uv(p - n2 * (0.32 * cell_size))
        } else {
            pt_to_uv(p)
        };
        let p1 = p + n2 * (0.70 * rl);
        let p2 = p + n2 * rl;
        let z1 = 0.72 * z_rim;

        ring1_vid[vid] = verts.len() as u32;
        verts.push(Vertex::new(Vec3::new(p1.x, p1.y, z1), Vec3::ZERO, uv_side));
        ring2_vid[vid] = verts.len() as u32;
        verts.push(Vertex::new(Vec3::new(p2.x, p2.y, 0.0), Vec3::ZERO, uv_side));
        ring3_vid[vid] = verts.len() as u32;
        verts.push(Vertex::new(Vec3::new(p1.x, p1.y, -z1), Vec3::ZERO, uv_side));
    }

    let mut indices: Vec<u32> =
        Vec::with_capacity(cap_tris.len() * 6 + boundary_edges.len() * 24);

    // Front (+Z CCW) and Back (-Z CCW) cap triangles
    for &[a, b, c] in &cap_tris {
        indices.extend_from_slice(&[front_vid[a], front_vid[b], front_vid[c]]);
        indices.extend_from_slice(&[back_vid[a], back_vid[c], back_vid[b]]);
    }

    // 4 smooth vertical quad strips (5 shared rings) around every contour & frame boundary
    for &(u, v) in &boundary_edges {
        let ru = [
            front_vid[u],
            ring1_vid[u],
            ring2_vid[u],
            ring3_vid[u],
            back_vid[u],
        ];
        let rv = [
            front_vid[v],
            ring1_vid[v],
            ring2_vid[v],
            ring3_vid[v],
            back_vid[v],
        ];
        for s in 0..4 {
            let a = ru[s];
            let b = ru[s + 1];
            let c = rv[s + 1];
            let d = rv[s];
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    // Unified area-weighted smooth vertex normals across caps and rounded beveled walls
    let mut acc_nrm = vec![Vec3::ZERO; verts.len()];
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let p0 = Vec3::from_array(verts[i0].pos);
        let p1 = Vec3::from_array(verts[i1].pos);
        let p2 = Vec3::from_array(verts[i2].pos);
        let fnrm = (p1 - p0).cross(p2 - p0);
        acc_nrm[i0] += fnrm;
        acc_nrm[i1] += fnrm;
        acc_nrm[i2] += fnrm;
    }
    for (v, nacc) in verts.iter_mut().zip(acc_nrm.into_iter()) {
        let nrm = if nacc.length_squared() > 1e-12 {
            nacc.normalize()
        } else if v.pos[2] > 0.0 {
            Vec3::Z
        } else if v.pos[2] < 0.0 {
            -Vec3::Z
        } else {
            Vec3::X
        };
        v.normal = nrm.to_array();
    }

    Ok(Mesh::new(verts, indices)?.with_provenance(SolidProvenance::ThinShell))
}

#[cfg(test)]
mod cutout_tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn cutout_mesh_diagonal_ring_is_watertight_and_smooth() {
        // Synthesize a 128x128 RGBA diagonal curved ring (exercises diagonal contours + interior void)
        let w = 128u32;
        let h = 128u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let fx = (x as f32 + 0.5) / w as f32 - 0.5;
                let fy = (y as f32 + 0.5) / h as f32 - 0.5;
                let r = (fx * fx + fy * fy).sqrt();
                // Smooth ring + diagonal bar crossing the interior
                let in_ring = r >= 0.22 && r <= 0.40;
                let in_diag = (fx - fy).abs() <= 0.055 && r <= 0.36;
                let a = if in_ring || in_diag { 255u8 } else { 0u8 };
                let idx = ((y * w + x) * 4) as usize;
                rgba[idx] = 180;
                rgba[idx + 1] = 150;
                rgba[idx + 2] = 110;
                rgba[idx + 3] = a;
            }
        }
        let mesh = make_cutout_mesh(&rgba, w, h, 1.0, 1.0, 0.06, 80, 0.68, 0.45, 0.48)
            .expect("cutout_mesh should succeed");
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());

        // Verify all normals are finite unit vectors
        for v in &mesh.vertices {
            let n = Vec3::from_array(v.normal);
            assert!(n.is_finite(), "non-finite normal");
            assert!((n.length() - 1.0).abs() < 1e-3, "non-unit normal: {}", n.length());
        }

        // Verify watertight closed 2-manifold: every directed half-edge (a, b) has an exact twin (b, a)
        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        for tri in mesh.indices.chunks_exact(3) {
            for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *directed.entry((a, b)).or_insert(0) += 1;
            }
        }
        for (&(a, b), &cnt) in &directed {
            assert_eq!(cnt, 1, "duplicate directed edge ({a}, {b})");
            assert_eq!(
                directed.get(&(b, a)).copied().unwrap_or(0),
                1,
                "open or non-manifold edge ({a}, {b})"
            );
        }
    }
}


