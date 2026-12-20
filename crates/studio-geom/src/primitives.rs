use glam::{Mat4, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

use crate::mesh::{Mesh, Vertex};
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
        return Mesh::new(verts, idx);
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
                    (p.dot(u_ax) + u_ax.abs().dot(Vec3::new(hw, hh, hd))),
                    (p.dot(v_ax) + v_ax.abs().dot(Vec3::new(hw, hh, hd))),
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
    Mesh::new(verts, indices)?.with_split_normals(sharp_deg)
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
    Mesh::new(verts, indices)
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
    Mesh::new(verts, indices)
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
            verts.push(Vertex::new(p, Vec3::Y, Vec2::new(u, v_coords[ip] / total_v)));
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
    Mesh::new(verts, indices)?.with_split_normals(sharp_deg)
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
    Mesh::new(verts, indices)?.with_split_normals(sharp_deg)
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
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    if cap_ends {
        let (_, cap_tris) = triangulate_2d(profile)?;
        // Start cap
        let s_base = verts.len() as u32;
        let t0 = -tangents[0];
        for j in 0..n {
            let mut v = verts[j];
            v.normal = t0.to_array();
            verts.push(v);
        }
        for [a, b, c] in &cap_tris {
            indices.extend_from_slice(&[s_base + *a as u32, s_base + *b as u32, s_base + *c as u32]);
        }
        // End cap
        let e_base = verts.len() as u32;
        let last_row = (m - 1) * (n + 1);
        let tn = tangents[m - 1];
        for j in 0..n {
            let mut v = verts[last_row + j];
            v.normal = tn.to_array();
            verts.push(v);
        }
        for [a, b, c] in &cap_tris {
            indices.extend_from_slice(&[e_base + *a as u32, e_base + *c as u32, e_base + *b as u32]);
        }
    }
    Mesh::new(verts, indices)?.with_split_normals(sharp_deg)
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
    Mesh::new(verts, indices)?.with_split_normals(sharp_deg)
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
    let back_mesh = Mesh::new(back_verts.clone(), back_indices)?.with_split_normals(sharp_deg)?;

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
    let front_mesh = Mesh::new(front_verts, front_indices)?.with_split_normals(sharp_deg)?;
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

    Mesh::new(verts, indices)?.with_split_normals(sharp_deg)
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

    Mesh::new(verts, indices)?.with_split_normals(sharp_deg)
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
    Mesh::new(verts, indices)
}
