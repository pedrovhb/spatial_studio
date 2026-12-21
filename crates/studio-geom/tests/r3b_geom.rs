use glam::{Mat4, Vec2, Vec3};
use studio_geom::mesh::{bake_ao_and_curvature, SolidProvenance};
use studio_geom::primitives::{circle_profile, make_box, make_cyl, make_lathe, sweep_profile_along_path};
use studio_geom::verify::{
    bvh_find_crossings, check_mesh_containment_gwn, effective_provenance, PairBudget, SceneBudget,
};
use studio_geom::Bvh;

/// B9: Verify that increasing UV `u` runs left-to-right when viewed from outside along `-N`
/// (i.e., `dot(Y.cross(N), dP/du) > 0`), matching `box` front face on both `cyl` and `lathe`.
fn assert_outward_u_left_to_right(mesh: &studio_geom::Mesh, label: &str) {
    let mut checked = 0usize;
    let mut right_count = 0usize;
    for tri in mesh.indices.chunks_exact(3) {
        let v0 = &mesh.vertices[tri[0] as usize];
        let v1 = &mesh.vertices[tri[1] as usize];
        let v2 = &mesh.vertices[tri[2] as usize];
        let p0 = Vec3::from(v0.pos);
        let p1 = Vec3::from(v1.pos);
        let p2 = Vec3::from(v2.pos);
        let n_avg = (Vec3::from(v0.normal) + Vec3::from(v1.normal) + Vec3::from(v2.normal)).normalize_or_zero();
        // Focus on lateral/side walls (skip flat top/bottom caps where N is nearly vertical)
        if n_avg.y.abs() > 0.5 || n_avg.length_squared() < 0.5 {
            continue;
        }
        // Skip UV seam triangles where u wraps across 0/1
        let du1 = v1.uv[0] - v0.uv[0];
        let du2 = v2.uv[0] - v0.uv[0];
        let dv1 = v1.uv[1] - v0.uv[1];
        let dv2 = v2.uv[1] - v0.uv[1];
        if du1.abs() > 0.5 || du2.abs() > 0.5 {
            continue;
        }
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() < 1e-7 {
            continue;
        }
        let dp1 = p1 - p0;
        let dp2 = p2 - p0;
        let dp_du = (dp1 * dv2 - dp2 * dv1) / det;
        // Looking at surface from outside along -N with +Y up: viewer's right is Y x N.
        let viewer_right = Vec3::Y.cross(n_avg).normalize_or_zero();
        checked += 1;
        if dp_du.dot(viewer_right) > 0.0 {
            right_count += 1;
        }
    }
    assert!(checked > 10, "{label}: expected >10 lateral triangles, got {checked}");
    assert_eq!(
        right_count, checked,
        "{label}: expected all {checked} lateral triangles to have u increasing left-to-right from outside, only {right_count}/{checked} matched"
    );
}

#[test]
fn test_r3b_b9_cyl_and_lathe_uvs_left_to_right_outward() {
    let b = make_box(1.0, 1.0, 1.0, 0.0, 1, 45.0).expect("make_box");
    let mut front_checked = 0usize;
    for tri in b.indices.chunks_exact(3) {
        let v0 = &b.vertices[tri[0] as usize];
        let v1 = &b.vertices[tri[1] as usize];
        let v2 = &b.vertices[tri[2] as usize];
        let n = Vec3::from(v0.normal);
        if n.z < 0.9 {
            continue;
        }
        let du1 = v1.uv[0] - v0.uv[0];
        let du2 = v2.uv[0] - v0.uv[0];
        let dv1 = v1.uv[1] - v0.uv[1];
        let dv2 = v2.uv[1] - v0.uv[1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() < 1e-7 {
            continue;
        }
        let dp_du = ((Vec3::from(v1.pos) - Vec3::from(v0.pos)) * dv2
            - (Vec3::from(v2.pos) - Vec3::from(v0.pos)) * dv1)
            / det;
        let viewer_right = Vec3::Y.cross(n);
        assert!(dp_du.dot(viewer_right) > 0.0, "box front face reference failed");
        front_checked += 1;
    }
    assert!(front_checked >= 2);

    let cyl = make_cyl(0.4, 1.2, 0.4, 0.02, 24, 45.0).expect("make_cyl");
    assert_outward_u_left_to_right(&cyl, "cyl");

    let vase_profile = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(0.25, 0.0),
        Vec2::new(0.35, 0.3),
        Vec2::new(0.20, 0.7),
        Vec2::new(0.28, 1.0),
        Vec2::new(0.0, 1.0),
    ];
    let vase = make_lathe(&vase_profile, 24, 45.0).expect("make_lathe");
    assert_outward_u_left_to_right(&vase, "lathe");
}

/// B10: Verify `tube` (`sweep_profile_along_path`) has outward face winding and vertex normals
/// matching `rod` (`make_cyl`), and comparable baked AO & cavity (not dark/inverted!).
#[test]
fn test_r3b_b10_tube_vs_rod_normals_winding_and_ao_parity() {
    let path = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ];
    let profile = circle_profile(0.15, 20);
    let scales = vec![1.0, 1.0, 1.0];
    let twists = vec![0.0, 0.0, 0.0];
    let mut tube = sweep_profile_along_path(&path, &profile, &scales, &twists, true, 45.0)
        .expect("sweep tube");
    let mut rod = make_cyl(0.15, 1.0, 0.15, 0.0, 20, 45.0).expect("make rod");
    for v in &mut tube.vertices {
        v.pos[1] -= 0.5;
    }
    bake_ao_and_curvature(&mut tube, 24);
    bake_ao_and_curvature(&mut rod, 24);

    let mut side_verts = 0usize;
    for v in &tube.vertices {
        let p = Vec3::from(v.pos);
        let n = Vec3::from(v.normal);
        if n.y.abs() < 0.5 {
            let radial = Vec3::new(p.x, 0.0, p.z).normalize_or_zero();
            assert!(
                n.dot(radial) > 0.95,
                "tube side vertex normal points inward! pos={p:?}, n={n:?}, radial={radial:?}"
            );
            side_verts += 1;
        }
    }
    assert!(side_verts >= 40);

    for tri in tube.indices.chunks_exact(3) {
        let v0 = &tube.vertices[tri[0] as usize];
        let v1 = &tube.vertices[tri[1] as usize];
        let v2 = &tube.vertices[tri[2] as usize];
        let fnrm = (Vec3::from(v1.pos) - Vec3::from(v0.pos))
            .cross(Vec3::from(v2.pos) - Vec3::from(v0.pos))
            .normalize_or_zero();
        let vnrm = (Vec3::from(v0.normal) + Vec3::from(v1.normal) + Vec3::from(v2.normal))
            .normalize_or_zero();
        assert!(
            fnrm.dot(vnrm) > 0.95,
            "tube triangle winding inverted relative to vertex normal: fnrm={fnrm:?}, vnrm={vnrm:?}"
        );
    }

    let mean_side_ao_cav = |m: &studio_geom::Mesh| -> (f32, f32) {
        let mut ao = 0.0f32;
        let mut cav = 0.0f32;
        let mut n = 0usize;
        for v in &m.vertices {
            if v.normal[1].abs() < 0.5 {
                ao += v.ao;
                cav += m.surface_stats.normalized_cavity(v.ao, v.curv);
                n += 1;
            }
        }
        (ao / n.max(1) as f32, cav / n.max(1) as f32)
    };
    let (tube_ao, tube_cav) = mean_side_ao_cav(&tube);
    let (rod_ao, rod_cav) = mean_side_ao_cav(&rod);
    assert!(
        tube_ao > 0.85,
        "tube AO too dark (inverted normals?): tube_ao={tube_ao:.3}, rod_ao={rod_ao:.3}"
    );
    assert!(
        (tube_ao - rod_ao).abs() < 0.12,
        "tube AO ({tube_ao:.3}) diverges from rod AO ({rod_ao:.3})"
    );
    assert!(
        (tube_cav - rod_cav).abs() < 0.25,
        "tube cavity ({tube_cav:.3}) diverges from rod cavity ({rod_cav:.3})"
    );
}

/// B8: Hollow open-profile and folded-rim `lathe` vessels/shades must classify as `OpenSheet`
/// (not `ClosedSolid`) so objects sitting inside the cavity do not trigger false interior containment.
#[test]
fn test_r3b_b8_hollow_lathe_open_sheet_and_no_false_containment() {
    let shade_open = make_lathe(
        &[
            Vec2::new(0.25, 0.0),
            Vec2::new(0.20, 0.15),
            Vec2::new(0.08, 0.30),
        ],
        24,
        45.0,
    )
    .expect("open shade");
    assert_eq!(shade_open.provenance, SolidProvenance::OpenSheet);
    assert_eq!(effective_provenance(&shade_open), SolidProvenance::OpenSheet);

    let vessel_folded = make_lathe(
        &[
            Vec2::new(0.0, 0.0),
            Vec2::new(0.22, 0.0),
            Vec2::new(0.28, 0.20),
            Vec2::new(0.18, 0.40),
            Vec2::new(0.15, 0.40),
            Vec2::new(0.24, 0.20),
            Vec2::new(0.18, 0.03),
            Vec2::new(0.0, 0.03),
        ],
        24,
        45.0,
    )
    .expect("folded hollow vessel");
    assert_eq!(
        vessel_folded.provenance,
        SolidProvenance::OpenSheet,
        "folded hollow lathe vessel should not be marked ClosedSolid"
    );

    let socket = make_cyl(0.05, 0.25, 0.05, 0.0, 16, 45.0)
        .expect("socket")
        .transform(Mat4::from_translation(Vec3::new(0.0, 0.20, 0.0)));
    let bvh_vessel = Bvh::build_from_mesh(&vessel_folded);
    let bvh_socket = Bvh::build_from_mesh(&socket);

    let mut sb = SceneBudget::default();
    let cross = bvh_find_crossings(&bvh_vessel, &bvh_socket, 1e-5, PairBudget::default(), &mut sb);
    assert!(
        cross.crossings.is_empty(),
        "socket inside hollow lathe cavity should have 0 triangle crossings, got {}",
        cross.crossings.len()
    );

    let (contained, _capped) = check_mesh_containment_gwn(
        &bvh_vessel,
        effective_provenance(&vessel_folded),
        &bvh_socket,
        effective_provenance(&socket),
        50_000,
    );
    assert!(
        contained.is_none(),
        "socket inside hollow lathe cavity reported false interior containment: {contained:?}"
    );
}
