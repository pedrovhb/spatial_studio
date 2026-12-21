//! BVH-backed Poisson-disk surface scattering and deterministic XPBD cloth drape solver.

use glam::{Mat4, Quat, Vec2, Vec3};

use crate::bvh::Bvh;
use crate::mesh::{Mesh, Vertex};
use crate::{GeomError, Result};

#[derive(Debug, Clone, Copy)]
pub struct ScatterSample {
    pub pos: Vec3,
    pub normal: Vec3,
    pub yaw_rad: f32,
    pub scale_jitter: f32,
    pub index: usize,
}

impl ScatterSample {
    pub fn matrix(&self, align_normal: bool) -> Mat4 {
        let rot_align = if align_normal {
            Quat::from_rotation_arc(Vec3::Y, self.normal.normalize_or_zero())
        } else {
            Quat::IDENTITY
        };
        let yaw = Quat::from_rotation_y(self.yaw_rad);
        Mat4::from_scale_rotation_translation(
            Vec3::splat(self.scale_jitter),
            rot_align * yaw,
            self.pos,
        )
    }
}

/// Area-weighted Poisson-disk sampling on a triangle mesh with slope filtering and deterministic seed.
pub fn scatter_on_mesh(
    mesh: &Mesh,
    mesh_world: Mat4,
    count: usize,
    min_dist: f32,
    slope_max_deg: f32,
    scale_min: f32,
    scale_max: f32,
    seed: u64,
) -> Vec<ScatterSample> {
    if count == 0 || mesh.indices.is_empty() {
        return Vec::new();
    }
    let normal_mat = mesh_world.inverse().transpose();
    let cos_min_slope = slope_max_deg.clamp(0.0, 180.0).to_radians().cos();

    let mut tris = Vec::new();
    let mut cdf = Vec::new();
    let mut total_area = 0.0f32;
    for tri in mesh.indices.chunks_exact(3) {
        let a = mesh_world.transform_point3(Vec3::from(mesh.vertices[tri[0] as usize].pos));
        let b = mesh_world.transform_point3(Vec3::from(mesh.vertices[tri[1] as usize].pos));
        let c = mesh_world.transform_point3(Vec3::from(mesh.vertices[tri[2] as usize].pos));
        let cross = (b - a).cross(c - a);
        let area = cross.length() * 0.5;
        if area < 1e-8 {
            continue;
        }
        let n = cross.normalize();
        if n.y < cos_min_slope {
            continue;
        }
        let na = normal_mat
            .transform_vector3(Vec3::from(mesh.vertices[tri[0] as usize].normal))
            .normalize_or_zero();
        let nb = normal_mat
            .transform_vector3(Vec3::from(mesh.vertices[tri[1] as usize].normal))
            .normalize_or_zero();
        let nc = normal_mat
            .transform_vector3(Vec3::from(mesh.vertices[tri[2] as usize].normal))
            .normalize_or_zero();
        total_area += area;
        cdf.push(total_area);
        tris.push((a, b, c, na, nb, nc, n));
    }
    if tris.is_empty() || total_area <= 0.0 {
        return Vec::new();
    }

    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next_f32 = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f32) / ((1u32 << 24) as f32)
    };

    let min_d2 = min_dist * min_dist;
    let mut out: Vec<ScatterSample> = Vec::with_capacity(count);
    let max_attempts = (count * 16).min(100_000);

    for _ in 0..max_attempts {
        if out.len() >= count {
            break;
        }
        let r = next_f32() * total_area;
        let ti = cdf.partition_point(|&x| x < r).min(tris.len() - 1);
        let (a, b, c, na, nb, nc, face_n) = tris[ti];
        let mut u = next_f32().sqrt();
        let v = next_f32();
        let w0 = 1.0 - u;
        let w1 = u * (1.0 - v);
        let w2 = u * v;
        u = w1;
        let pos = a * w0 + b * u + c * w2;
        if min_d2 > 0.0 && out.iter().any(|s| (s.pos - pos).length_squared() < min_d2) {
            continue;
        }
        let normal = (na * w0 + nb * u + nc * w2).normalize_or_zero();
        let normal = if normal.length_squared() > 0.5 { normal } else { face_n };
        let yaw_rad = next_f32() * std::f32::consts::TAU;
        let scale_jitter = scale_min + (scale_max - scale_min) * next_f32();
        let index = out.len();
        out.push(ScatterSample {
            pos,
            normal,
            yaw_rad,
            scale_jitter,
            index,
        });
    }
    out
}

/// Deterministic XPBD cloth grid draped under gravity over scene BVH colliders
/// (tablecloths, awnings, flags, curtains).
pub fn drape_cloth(
    width: f32,
    depth: f32,
    origin: Vec3,
    nx: usize,
    nz: usize,
    pin_mode: &str, // "none" | "top" | "corners" | "edges"
    steps: usize,
    collider: Option<&Bvh>,
) -> Result<Mesh> {
    if width <= 0.0 || depth <= 0.0 {
        return Err(GeomError::Invalid("drape dimensions must be positive".into()));
    }
    let nx = nx.clamp(4, 48);
    let nz = nz.clamp(4, 48);
    let steps = steps.clamp(1, 120);
    let cols = nx + 1;
    let rows = nz + 1;
    let total = cols * rows;
    let dx = width / nx as f32;
    let dz = depth / nz as f32;

    let mut pos = Vec::with_capacity(total);
    let mut prev = Vec::with_capacity(total);
    let mut pinned = vec![false; total];
    for iz in 0..rows {
        let v = iz as f32 / nz as f32;
        for ix in 0..cols {
            let u = ix as f32 / nx as f32;
            let p = origin + Vec3::new((u - 0.5) * width, 0.0, (v - 0.5) * depth);
            pos.push(p);
            prev.push(p);
            let idx = iz * cols + ix;
            pinned[idx] = match pin_mode {
                "top" => iz == 0,
                "corners" => (iz == 0 || iz == nz) && (ix == 0 || ix == nx),
                "edges" => iz == 0 || iz == nz || ix == 0 || ix == nx,
                _ => false,
            };
        }
    }

    // Build structural + shear distance constraints
    let mut constraints: Vec<(usize, usize, f32)> = Vec::new();
    let diag = (dx * dx + dz * dz).sqrt();
    for iz in 0..rows {
        for ix in 0..cols {
            let i = iz * cols + ix;
            if ix + 1 < cols {
                constraints.push((i, i + 1, dx));
            }
            if iz + 1 < rows {
                constraints.push((i, i + cols, dz));
            }
            if ix + 1 < cols && iz + 1 < rows {
                constraints.push((i, i + cols + 1, diag));
                constraints.push((i + 1, i + cols, diag));
            }
        }
    }

    let dt = 1.0 / 60.0_f32;
    let gravity = Vec3::new(0.0, -9.81, 0.0);
    let thickness = 0.006_f32;

    for _ in 0..steps {
        for i in 0..total {
            if pinned[i] {
                continue;
            }
            let vel = (pos[i] - prev[i]) * 0.94;
            prev[i] = pos[i];
            pos[i] += vel + gravity * (dt * dt);
        }
        // 4 Gauss-Seidel distance projection sweeps
        for _ in 0..4 {
            for &(a, b, rest) in &constraints {
                let delta = pos[b] - pos[a];
                let dist = delta.length();
                if dist < 1e-7 {
                    continue;
                }
                let diff = (dist - rest) / dist;
                match (pinned[a], pinned[b]) {
                    (true, true) => {}
                    (true, false) => pos[b] -= delta * diff,
                    (false, true) => pos[a] += delta * diff,
                    (false, false) => {
                        let corr = delta * (diff * 0.5);
                        pos[a] += corr;
                        pos[b] -= corr;
                    }
                }
            }
        }
        // Collider resolution against scene BVH (vertical downward ray from previous safe height)
        if let Some(bvh) = collider {
            for i in 0..total {
                if pinned[i] {
                    continue;
                }
                let p_old = prev[i];
                let p_new = pos[i];
                let ray_origin = Vec3::new(p_new.x, p_old.y.max(p_new.y) + 0.15, p_new.z);
                if let Some(hit) = bvh.intersect_ray(ray_origin, -Vec3::Y, 0.5) {
                    let floor_y = hit.point.y + thickness;
                    if pos[i].y < floor_y {
                        pos[i].y = floor_y;
                        // Friction against resting surface
                        pos[i].x = p_old.x + (pos[i].x - p_old.x) * 0.5;
                        pos[i].z = p_old.z + (pos[i].z - p_old.z) * 0.5;
                    }
                }
            }
        }
    }

    let mut verts = Vec::with_capacity(total);
    for iz in 0..rows {
        let v = iz as f32 / nz as f32;
        for ix in 0..cols {
            let u = ix as f32 / nx as f32;
            verts.push(Vertex::new(pos[iz * cols + ix], Vec3::Y, Vec2::new(u, v)));
        }
    }
    let mut indices = Vec::with_capacity(nx * nz * 6);
    for iz in 0..nz as u32 {
        for ix in 0..nx as u32 {
            let a = iz * cols as u32 + ix;
            let b = a + 1;
            let c = a + cols as u32;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    Ok(Mesh::new(verts, indices)?
        .with_split_normals(85.0)?
        .with_provenance(crate::mesh::SolidProvenance::OpenSheet))
}
