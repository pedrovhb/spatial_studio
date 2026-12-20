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
