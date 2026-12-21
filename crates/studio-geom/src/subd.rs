//! Catmull-Clark Subdivision Surfaces with semi-sharp edge crease weights.

use glam::{Vec2, Vec3};
use std::collections::BTreeMap;

use crate::mesh::{Mesh, Vertex};
use crate::{GeomError, Result};

#[derive(Debug, Clone)]
pub struct ControlCage {
    pub positions: Vec<Vec3>,
    pub faces: Vec<Vec<usize>>,
    /// Edge crease sharpness: `(min(a,b), max(a,b)) -> sharpness` (0 = smooth, >= levels = sharp).
    pub creases: BTreeMap<(usize, usize), f32>,
}

fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Apply `levels` iterations of Catmull-Clark subdivision with crease decay (`max(0, s - 1)` per level)
/// and triangulate the resulting smooth quad mesh.
pub fn subdivide_catmull_clark(cage: &ControlCage, levels: usize, sharp_deg: f32) -> Result<Mesh> {
    if cage.positions.len() < 3 || cage.faces.is_empty() {
        return Err(GeomError::Invalid("subd requires at least 3 vertices and 1 face".into()));
    }
    let levels = levels.min(4);
    let mut positions = cage.positions.clone();
    let mut faces = cage.faces.clone();
    let mut creases = cage.creases.clone();

    for _ in 0..levels {
        let n_verts = positions.len();
        let n_faces = faces.len();

        // 1. Face points = average of face vertices
        let mut face_pts = Vec::with_capacity(n_faces);
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
        let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (fi, face) in faces.iter().enumerate() {
            if face.len() < 3 {
                return Err(GeomError::Invalid("subd face must have >= 3 vertices".into()));
            }
            let mut sum = Vec3::ZERO;
            for (k, &vi) in face.iter().enumerate() {
                if vi >= n_verts {
                    return Err(GeomError::Invalid(format!("subd vertex index {vi} out of bounds")));
                }
                sum += positions[vi];
                vert_faces[vi].push(fi);
                let vj = face[(k + 1) % face.len()];
                edge_faces.entry(edge_key(vi, vj)).or_default().push(fi);
            }
            face_pts.push(sum / face.len() as f32);
        }

        // 2. Edge points (respecting crease sharpness & boundary edges)
        let mut edge_pt_idx: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut new_positions = Vec::new();
        // Reserve space for updated original vertices first
        new_positions.resize(n_verts, Vec3::ZERO);

        let face_pt_base = new_positions.len();
        new_positions.extend_from_slice(&face_pts);

        let mut vert_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_verts];
        for (&ek, adj) in &edge_faces {
            vert_edges[ek.0].push(ek);
            vert_edges[ek.1].push(ek);
            let mid = (positions[ek.0] + positions[ek.1]) * 0.5;
            let sharpness = creases.get(&ek).copied().unwrap_or(0.0);
            let pt = if adj.len() != 2 || sharpness >= 1.0 {
                mid
            } else {
                let smooth = (positions[ek.0] + positions[ek.1] + face_pts[adj[0]] + face_pts[adj[1]]) * 0.25;
                if sharpness > 0.0 {
                    smooth.lerp(mid, sharpness.clamp(0.0, 1.0))
                } else {
                    smooth
                }
            };
            let idx = new_positions.len();
            new_positions.push(pt);
            edge_pt_idx.insert(ek, idx);
        }

        // 3. Update original vertices (smooth vs crease/boundary rules)
        for vi in 0..n_verts {
            let p = positions[vi];
            let adj_edges = &vert_edges[vi];
            let mut sharp_nbrs = Vec::new();
            let mut is_boundary = false;
            for &ek in adj_edges {
                let other = if ek.0 == vi { ek.1 } else { ek.0 };
                let adj = &edge_faces[&ek];
                let sh = creases.get(&ek).copied().unwrap_or(0.0);
                if adj.len() < 2 {
                    is_boundary = true;
                    sharp_nbrs.push(other);
                } else if sh > 0.0 {
                    sharp_nbrs.push(other);
                }
            }
            if is_boundary || sharp_nbrs.len() >= 3 {
                if sharp_nbrs.len() == 2 {
                    new_positions[vi] =
                        p * 0.75 + (positions[sharp_nbrs[0]] + positions[sharp_nbrs[1]]) * 0.125;
                } else {
                    new_positions[vi] = p; // corner stays fixed
                }
            } else if sharp_nbrs.len() == 2 {
                // Crease rule blended by average sharpness
                let s0 = creases.get(&edge_key(vi, sharp_nbrs[0])).copied().unwrap_or(0.0);
                let s1 = creases.get(&edge_key(vi, sharp_nbrs[1])).copied().unwrap_or(0.0);
                let blend = ((s0 + s1) * 0.5).clamp(0.0, 1.0);
                let crease_p =
                    p * 0.75 + (positions[sharp_nbrs[0]] + positions[sharp_nbrs[1]]) * 0.125;
                let smooth_p = smooth_vertex(vi, p, &vert_faces[vi], adj_edges, &face_pts, &positions);
                new_positions[vi] = smooth_p.lerp(crease_p, blend);
            } else {
                new_positions[vi] =
                    smooth_vertex(vi, p, &vert_faces[vi], adj_edges, &face_pts, &positions);
            }
        }

        // 4. Build subdivided quad faces & propagate decayed creases
        let mut new_faces = Vec::with_capacity(faces.len() * 4);
        let mut new_creases: BTreeMap<(usize, usize), f32> = BTreeMap::new();
        for (&ek, &sh) in &creases {
            if sh > 1.0 {
                let ep = edge_pt_idx[&ek];
                new_creases.insert(edge_key(ek.0, ep), sh - 1.0);
                new_creases.insert(edge_key(ek.1, ep), sh - 1.0);
            }
        }
        for (fi, face) in faces.iter().enumerate() {
            let fp = face_pt_base + fi;
            let m = face.len();
            for k in 0..m {
                let v_prev = face[(k + m - 1) % m];
                let v_curr = face[k];
                let v_next = face[(k + 1) % m];
                let e_prev = edge_pt_idx[&edge_key(v_prev, v_curr)];
                let e_next = edge_pt_idx[&edge_key(v_curr, v_next)];
                new_faces.push(vec![v_curr, e_next, fp, e_prev]);
            }
        }

        positions = new_positions;
        faces = new_faces;
        creases = new_creases;
    }

    // Triangulate output faces with box-projected UVs
    let mut vertices = Vec::with_capacity(positions.len());
    for &p in &positions {
        vertices.push(Vertex::new(p, Vec3::Y, Vec2::new(p.x, p.z)));
    }
    let mut indices = Vec::with_capacity(faces.len() * 6);
    for face in &faces {
        for k in 1..(face.len() - 1) {
            indices.extend_from_slice(&[face[0] as u32, face[k] as u32, face[k + 1] as u32]);
        }
    }
    let mut mesh = Mesh::new(vertices, indices)?.with_split_normals(sharp_deg)?;
    // Assign clean box-projected UVs from computed normals
    for v in &mut mesh.vertices {
        let n = Vec3::from(v.normal).abs();
        let p = Vec3::from(v.pos);
        v.uv = if n.y >= n.x && n.y >= n.z {
            [p.x, p.z]
        } else if n.x >= n.z {
            [p.z, p.y]
        } else {
            [p.x, p.y]
        };
    }
    mesh.recompute_content_hash();
    mesh.provenance = if mesh.audit_welded_closed_solid() {
        crate::mesh::SolidProvenance::ClosedSolid
    } else {
        crate::mesh::SolidProvenance::OpenSheet
    };
    Ok(mesh)
}

fn smooth_vertex(
    vi: usize,
    p: Vec3,
    adj_faces: &[usize],
    adj_edges: &[(usize, usize)],
    face_pts: &[Vec3],
    positions: &[Vec3],
) -> Vec3 {
    let n = adj_faces.len().max(1) as f32;
    let f = adj_faces.iter().fold(Vec3::ZERO, |acc, &fi| acc + face_pts[fi]) / n;
    let r = adj_edges.iter().fold(Vec3::ZERO, |acc, &ek| {
        acc + (positions[ek.0] + positions[ek.1]) * 0.5
    }) / adj_edges.len().max(1) as f32;
    if n < 3.0 {
        let _ = vi;
        p
    } else {
        (f + 2.0 * r + (n - 3.0) * p) / n
    }
}

/// Mirror a subdivision control cage across plane `p[axis] == 0` (0=X, 1=Y, 2=Z),
/// welding vertices within `weld_eps` of the symmetry plane and reversing face winding.
pub fn mirror_cage(cage: &ControlCage, axis: usize, weld_eps: f32) -> ControlCage {
    let mut positions = cage.positions.clone();
    let mut mirror_map: Vec<usize> = Vec::with_capacity(cage.positions.len());

    for (i, p) in positions.iter_mut().enumerate() {
        let coord = match axis {
            0 => p.x,
            1 => p.y,
            _ => p.z,
        };
        if coord.abs() <= weld_eps {
            match axis {
                0 => p.x = 0.0,
                1 => p.y = 0.0,
                _ => p.z = 0.0,
            }
            mirror_map.push(i);
        } else {
            let mut mp = *p;
            match axis {
                0 => mp.x = -mp.x,
                1 => mp.y = -mp.y,
                _ => mp.z = -mp.z,
            }
            mirror_map.push(usize::MAX); // assigned below
            let _ = mp;
        }
    }
    let orig_len = positions.len();
    for i in 0..orig_len {
        if mirror_map[i] == usize::MAX {
            let mut mp = positions[i];
            match axis {
                0 => mp.x = -mp.x,
                1 => mp.y = -mp.y,
                _ => mp.z = -mp.z,
            }
            let idx = positions.len();
            positions.push(mp);
            mirror_map[i] = idx;
        }
    }

    let mut faces = Vec::with_capacity(cage.faces.len() * 2);
    for face in &cage.faces {
        // Drop internal faces lying entirely on the symmetry plane
        let all_on_plane = face.iter().all(|&vi| mirror_map[vi] == vi);
        if all_on_plane {
            continue;
        }
        faces.push(face.clone());
        let mut mf: Vec<usize> = face.iter().rev().map(|&vi| mirror_map[vi]).collect();
        // Remove consecutive duplicate vertices if any
        mf.dedup();
        if mf.len() >= 3 {
            faces.push(mf);
        }
    }

    let mut creases = cage.creases.clone();
    for (&(a, b), &sh) in &cage.creases {
        let ma = mirror_map[a];
        let mb = mirror_map[b];
        if ma != mb {
            creases.insert(edge_key(ma, mb), sh);
        }
    }

    ControlCage {
        positions,
        faces,
        creases,
    }
}

/// Build a Catmull-Clark control cage by lofting ordered cross-section rings (`rings.len() >= 2`),
/// with optional per-ring crease sharpness, longitudinal column creases, end caps, longitudinal closure,
/// and symmetry mirroring.
pub fn build_subd_loft_cage(
    rings: &[Vec<Vec3>],
    ring_creases: &[f32],
    col_creases: &[(usize, f32)],
    cap: bool,
    closed_v: bool,
    mirror_axis: Option<usize>,
) -> Result<ControlCage> {
    if rings.len() < 2 {
        return Err(GeomError::Invalid("subd_loft requires at least 2 rings".into()));
    }
    let k = rings[0].len();
    if k < 2 {
        return Err(GeomError::Invalid("subd_loft rings require at least 2 points".into()));
    }
    for (ri, r) in rings.iter().enumerate() {
        if r.len() != k {
            return Err(GeomError::Invalid(format!(
                "subd_loft ring {ri} has {} points, expected {k}",
                r.len()
            )));
        }
    }

    // If mirroring across an axis, expand each open half-ring into a full closed ring cleanly
    // (welding endpoints that lie within eps of the symmetry plane so there is zero seam).
    // Also record input-column -> full-ring index mapping so `crease_cols` mirrors symmetrically.
    let weld_eps = 1e-4_f32;
    let mut col_map: Vec<Vec<usize>> = vec![Vec::new(); k];
    let full_rings: Vec<Vec<Vec3>> = if let Some(ax) = mirror_axis {
        let coord = |p: Vec3| match ax {
            0 => p.x,
            1 => p.y,
            _ => p.z,
        };
        let snap = |mut p: Vec3| {
            if coord(p).abs() <= weld_eps {
                match ax {
                    0 => p.x = 0.0,
                    1 => p.y = 0.0,
                    _ => p.z = 0.0,
                }
            }
            p
        };
        let reflect = |mut p: Vec3| {
            match ax {
                0 => p.x = -p.x,
                1 => p.y = -p.y,
                _ => p.z = -p.z,
            }
            p
        };
        let mut out = Vec::with_capacity(rings.len());
        for (ri, r) in rings.iter().enumerate() {
            let mut full = Vec::with_capacity(k * 2);
            for (ci, &p) in r.iter().enumerate() {
                if ri == 0 {
                    col_map[ci].push(full.len());
                }
                full.push(snap(p));
            }
            // Append reflected points in reverse order, skipping endpoints on the symmetry plane
            for (ci, &p) in r.iter().enumerate().rev() {
                if coord(p).abs() <= weld_eps {
                    continue;
                }
                if ri == 0 {
                    col_map[ci].push(full.len());
                }
                full.push(reflect(p));
            }
            if full.len() < 3 {
                return Err(GeomError::Invalid(
                    "subd_loft mirrored ring produced fewer than 3 vertices".into(),
                ));
            }
            out.push(full);
        }
        out
    } else {
        if k < 3 {
            return Err(GeomError::Invalid(
                "subd_loft without mirror requires at least 3 points per ring".into(),
            ));
        }
        for ci in 0..k {
            col_map[ci].push(ci);
        }
        rings.to_vec()
    };

    let m = full_rings.len();
    let ring_n = full_rings[0].len();
    for (ri, r) in full_rings.iter().enumerate() {
        if r.len() != ring_n {
            return Err(GeomError::Invalid(format!(
                "subd_loft mirrored ring {ri} vertex count mismatch ({} vs {ring_n}); keep symmetry-plane endpoints consistent across rings",
                r.len()
            )));
        }
    }

    // Ensure consistent outward winding by checking signed volume / radial normal on ring 0 -> 1
    let mut positions = Vec::with_capacity(m * ring_n);
    for r in &full_rings {
        positions.extend_from_slice(r);
    }

    let mut faces: Vec<Vec<usize>> = Vec::new();
    let mut creases: BTreeMap<(usize, usize), f32> = BTreeMap::new();

    let n_strips = if closed_v { m } else { m - 1 };
    for ri in 0..n_strips {
        let r0 = ri * ring_n;
        let r1 = ((ri + 1) % m) * ring_n;
        for j in 0..ring_n {
            let jn = (j + 1) % ring_n;
            faces.push(vec![r0 + j, r0 + jn, r1 + jn, r1 + j]);
        }
    }

    // Apply per-ring creases
    for (ri, &sh) in ring_creases.iter().enumerate().take(m) {
        if sh > 0.0 {
            let base = ri * ring_n;
            for j in 0..ring_n {
                let jn = (j + 1) % ring_n;
                creases.insert(edge_key(base + j, base + jn), sh);
            }
        }
    }

    // Apply longitudinal column creases (symmetrically mirrored when mirror= is active)
    for &(col_idx, sh) in col_creases {
        if sh <= 0.0 {
            continue;
        }
        let targets: Vec<usize> = if col_idx < col_map.len() {
            col_map[col_idx].clone()
        } else if col_idx < ring_n {
            vec![col_idx]
        } else {
            return Err(GeomError::Invalid(format!(
                "subd_loft crease_cols index {col_idx} out of bounds (ring has {k} input / {ring_n} full points)"
            )));
        };
        for j in targets {
            for ri in 0..n_strips {
                let r0 = ri * ring_n;
                let r1 = ((ri + 1) % m) * ring_n;
                let ek = edge_key(r0 + j, r1 + j);
                let prev = creases.get(&ek).copied().unwrap_or(0.0);
                creases.insert(ek, prev.max(sh));
            }
        }
    }

    if cap && !closed_v {
        // Start cap (reversed ring 0) and end cap (forward last ring)
        let start_cap: Vec<usize> = (0..ring_n).rev().collect();
        let last_base = (m - 1) * ring_n;
        let end_cap: Vec<usize> = (0..ring_n).map(|j| last_base + j).collect();
        faces.push(start_cap);
        faces.push(end_cap);
    }

    // Check signed volume of the closed cage; if inverted, flip every face winding so normals face outward!
    let mut vol6 = 0.0_f32;
    for f in &faces {
        if f.len() >= 3 {
            let p0 = positions[f[0]];
            for i in 1..(f.len() - 1) {
                let p1 = positions[f[i]];
                let p2 = positions[f[i + 1]];
                vol6 += p0.dot(p1.cross(p2));
            }
        }
    }
    if vol6 < 0.0 {
        for f in &mut faces {
            f.reverse();
        }
    }

    Ok(ControlCage {
        positions,
        faces,
        creases,
    })
}

