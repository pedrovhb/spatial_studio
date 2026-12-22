//! Deterministic, pure-Rust compile-time spatial verifier for `CompiledWorld`.
//!
//! Performs:
//! 1. World-space AABB broad-phase sweep-and-prune (`bounds=0` parts excluded from defect reporting)
//! 2. Deterministic dual-BVH narrow-phase triangle-triangle crossing + containment + penetration
//!    depth estimation with strict per-pair and scene-wide visit/test budgets (no wall-clock cutoffs)
//! 3. Connected-component contact-graph grounding check to detect floating and near-miss parts
//! 4. Structured machine-readable JSON diagnostics with ready-to-use `view(cuts=...)` specs.

use glam::{Mat3, Mat4, Vec3};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;
use studio_geom::bvh::{Aabb, Bvh, BvhTri};
use studio_geom::mesh::SolidProvenance;
use studio_geom::verify::{
    aabb_distance_sq, aabb_overlap_extent, bvh_contains_point_gwn, bvh_find_crossings,
    bvh_has_any_crossing, bvh_min_distance, check_mesh_containment_gwn, effective_provenance,
    estimate_penetration_depth, PairBudget, SceneBudget,
};

use crate::{CompiledWorld, InstanceIr};

/// Declarative pairwise overlap allowance rule (`allow <globA> <-> <globB> [max_mm=N]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllowRule {
    pub glob_a: String,
    pub glob_b: String,
    #[serde(default)]
    pub max_mm: Option<f32>,
}

/// Configuration for deterministic spatial verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyConfig {
    /// Penetration & flush-contact tolerance in mm (default: 1.0 mm).
    /// Overlaps <= `tol_mm` are treated as intentional flush contact.
    pub tol_mm: f32,
    /// Floating gap threshold in mm (default: 5.0 mm).
    /// Gaps in `(tol_mm, gap_mm]` are reported as `near_miss_gap`; gaps `> gap_mm` as `floating`.
    pub gap_mm: f32,
    /// Anti-z-fighting surface hover tolerance for 2D `decal` primitives in mm (default: 5.5 mm).
    /// Decals offset within this distance of a host surface are bonded in the contact graph;
    /// genuinely detached decals (e.g. > 5.5 mm) are still flagged as `floating`.
    pub decal_hover_tol_mm: f32,
    /// When true (default), skip overlap checks between parts sharing the same enclosing `def`
    /// invocation or direct siblings inside the same non-root `group`.
    pub ignore_same_parent: bool,
    /// When true (default), skip overlap error reporting for procedural `scatter` placements
    /// (pebbles, foliage, terrain debris intentionally embedded into host surfaces), while
    /// keeping them active in the contact/support graph.
    pub ignore_scatter_overlaps: bool,
    /// Declarative pairwise overlap allowances (`allow <globA> <-> <globB> [max_mm=N]`).
    #[serde(default)]
    pub allow_rules: Vec<AllowRule>,
    /// Path globs completely skipped by defect reporting (`ignore <glob>`).
    #[serde(default)]
    pub ignore_globs: Vec<String>,
    /// Path globs where overlaps between two parts both matching the glob are skipped (`ignore_within <glob>` / `overlap=ok`).
    #[serde(default)]
    pub ignore_within_globs: Vec<String>,
    /// Deterministic per-pair dual-BVH node-visit cap.
    pub max_pair_node_visits: usize,
    /// Deterministic per-pair triangle-triangle test cap.
    pub max_pair_tri_tests: usize,
    /// Deterministic scene-wide dual-BVH node-visit cap.
    pub max_total_node_visits: usize,
    /// Deterministic scene-wide triangle-triangle test cap.
    pub max_total_tri_tests: usize,
    /// Maximum number of findings kept in the output report (with balanced per-kind quotas).
    pub max_findings: usize,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            tol_mm: 1.0,
            gap_mm: 5.0,
            decal_hover_tol_mm: 5.5,
            ignore_same_parent: true,
            ignore_scatter_overlaps: true,
            allow_rules: Vec::new(),
            ignore_globs: Vec::new(),
            ignore_within_globs: Vec::new(),
            max_pair_node_visits: 4_096,
            max_pair_tri_tests: 16_384,
            max_total_node_visits: 2_000_000,
            max_total_tri_tests: 4_000_000,
            max_findings: 200,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingKind {
    Overlap,
    Floating,
    NearMissGap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingSeverity {
    Error,
    Warning,
    Info,
}

/// A single spatial verification diagnostic finding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialFinding {
    pub kind: FindingKind,
    pub severity: FindingSeverity,
    pub part_a: String,
    pub part_b: String,
    pub metric_mm: f32,
    pub point: [f32; 3],
    pub suggested_cut: String,
    #[serde(default)]
    pub budget_capped: bool,
}

/// Machine-readable spatial verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub parts_checked: usize,
    pub parts_excluded_bounds0: usize,
    pub pairs_broadphase: usize,
    pub pairs_narrowphase: usize,
    #[serde(default)]
    pub unique_pairs_tested: usize,
    pub budget_capped_pairs: usize,
    pub budget_capped: bool,
    pub verify_ms: f64,
    pub overlaps: usize,
    pub floating: usize,
    pub near_miss_gaps: usize,
    pub tol_mm: f32,
    pub gap_mm: f32,
    pub findings: Vec<SpatialFinding>,
}

/// Deterministic canonical cache key for deduplicating identical mesh-pair narrow-phase checks
/// (e.g. repeated assemblies in `grid` or `radial`) before parallel Rayon evaluation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct PairCacheKey {
    hash_a: [u8; 32],
    hash_b: [u8; 32],
    scale_a_q: [i64; 3],
    rel_q: [i64; 12],
}

#[derive(Debug, Clone)]
struct UniquePairOutcome {
    intersects_or_contained: bool,
    depth_mm: f32,
    local_pt: Vec3,
    local_normal: Vec3,
    budget_capped: bool,
    node_visits_used: usize,
    tri_tests_used: usize,
}

fn make_pair_cache_key(a: &InstanceIr, b: &InstanceIr) -> Option<PairCacheKey> {
    let ma = Mat3::from_mat4(a.matrix);
    if ma.determinant().abs() < 1e-12 {
        return None;
    }
    let rel = a.matrix.inverse() * b.matrix;
    let cols = rel.to_cols_array();
    // Columns 0..3 x/y/z components (indices 0,1,2, 4,5,6, 8,9,10, 12,13,14)
    let idxs = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14];
    let mut rel_q = [0i64; 12];
    for (k, &ci) in idxs.iter().enumerate() {
        let v = cols[ci];
        if !v.is_finite() {
            return None;
        }
        rel_q[k] = (v as f64 * 10_000.0).round() as i64;
    }
    let sa = [
        ma.x_axis.length(),
        ma.y_axis.length(),
        ma.z_axis.length(),
    ];
    if !sa.iter().all(|v| v.is_finite()) {
        return None;
    }
    let scale_a_q = [
        (sa[0] as f64 * 10_000.0).round() as i64,
        (sa[1] as f64 * 10_000.0).round() as i64,
        (sa[2] as f64 * 10_000.0).round() as i64,
    ];
    Some(PairCacheKey {
        hash_a: a.mesh.content_hash,
        hash_b: b.mesh.content_hash,
        scale_a_q,
        rel_q,
    })
}

fn evaluate_overlap_pair_deterministic(
    ia: usize,
    ib: usize,
    world: &CompiledWorld,
    bvh_a: &Bvh,
    bvh_b: &Bvh,
    prov_a: SolidProvenance,
    prov_b: SolidProvenance,
    tol_m: f32,
    geom_eps: f32,
    pair_budget: PairBudget,
) -> UniquePairOutcome {
    let mut local_scene = SceneBudget {
        remaining_node_visits: pair_budget.max_node_visits,
        remaining_tri_tests: pair_budget.max_tri_tests,
    };
    let res = bvh_find_crossings(bvh_a, bvh_b, geom_eps, pair_budget, &mut local_scene);
    let node_visits_used = pair_budget
        .max_node_visits
        .saturating_sub(local_scene.remaining_node_visits);
    let tri_tests_used = pair_budget
        .max_tri_tests
        .saturating_sub(local_scene.remaining_tri_tests);

    let inv_a = if Mat3::from_mat4(world.instances[ia].matrix)
        .determinant()
        .abs()
        > 1e-12
    {
        world.instances[ia].matrix.inverse()
    } else {
        Mat4::IDENTITY
    };
    let mat_a_t = Mat3::from_mat4(world.instances[ia].matrix).transpose();

    if !res.crossings.is_empty() {
        let (depth_m, pt, normal) = estimate_penetration_depth(
            &bvh_a.tris,
            &bvh_b.tris,
            &world.instances[ia].world_bounds,
            &world.instances[ib].world_bounds,
            &res.crossings,
        );
        let local_pt = inv_a.transform_point3(pt);
        let local_normal = (mat_a_t * normal).normalize_or_zero();
        return UniquePairOutcome {
            intersects_or_contained: true,
            depth_mm: depth_m * 1000.0,
            local_pt,
            local_normal,
            budget_capped: res.budget_capped,
            node_visits_used,
            tri_tests_used,
        };
    }

    if !res.budget_capped {
        // Zero-crossing solid containment check via provenance-gated, thickness-aware GWN:
        // handles equal-height coplanar-face overlaps, UV-seam cylinders, and thin shells
        // without false positives on OpenSheet decals/drapes.
        let ba = world.instances[ia].world_bounds;
        let bb = world.instances[ib].world_bounds;
        let ov_min = ba.min.max(bb.min);
        let ov_max = ba.max.min(bb.max);
        let ov_ext = ov_max - ov_min;
        let ov_center = (ov_min + ov_max) * 0.5;
        let gwn_cap = 16_384_u32;

        let mut contained_overlap: Option<(f32, Vec3, Vec3, bool)> = None;

        let both_solid = matches!(
            prov_a,
            SolidProvenance::ClosedSolid | SolidProvenance::ThinShell
        ) && matches!(
            prov_b,
            SolidProvenance::ClosedSolid | SolidProvenance::ThinShell
        );

        if both_solid && ov_ext.x > tol_m && ov_ext.y > tol_m && ov_ext.z > tol_m {
            let (in_a, cap_a) = bvh_contains_point_gwn(bvh_a, ov_center, prov_a, gwn_cap);
            let (in_b, cap_b) = if in_a {
                bvh_contains_point_gwn(bvh_b, ov_center, prov_b, gwn_cap)
            } else {
                (false, false)
            };
            if in_a && in_b {
                let (depth_m, norm) = if ov_ext.x <= ov_ext.y && ov_ext.x <= ov_ext.z {
                    (ov_ext.x, Vec3::X)
                } else if ov_ext.y <= ov_ext.z {
                    (ov_ext.y, Vec3::Y)
                } else {
                    (ov_ext.z, Vec3::Z)
                };
                contained_overlap = Some((depth_m * 1000.0, ov_center, norm, cap_a || cap_b));
            }
        }

        if contained_overlap.is_none() {
            let a_in_b = aabb_contains_with_margin(&bb, &ba, tol_m);
            let b_in_a = aabb_contains_with_margin(&ba, &bb, tol_m);
            if a_in_b {
                let (witness, capped) =
                    check_mesh_containment_gwn(bvh_a, prov_a, bvh_b, prov_b, gwn_cap);
                if let Some(pt) = witness {
                    let ext = ba.extent();
                    let depth_mm = ext.x.min(ext.y).min(ext.z) * 1000.0;
                    contained_overlap = Some((depth_mm, pt, Vec3::Y, capped));
                }
            } else if b_in_a {
                let (witness, capped) =
                    check_mesh_containment_gwn(bvh_b, prov_b, bvh_a, prov_a, gwn_cap);
                if let Some(pt) = witness {
                    let ext = bb.extent();
                    let depth_mm = ext.x.min(ext.y).min(ext.z) * 1000.0;
                    contained_overlap = Some((depth_mm, pt, Vec3::Y, capped));
                }
            }
        }

        if let Some((depth_mm, pt, norm, capped)) = contained_overlap {
            let local_pt = inv_a.transform_point3(pt);
            let local_normal = (mat_a_t * norm).normalize_or_zero();
            return UniquePairOutcome {
                intersects_or_contained: true,
                depth_mm,
                local_pt,
                local_normal,
                budget_capped: capped,
                node_visits_used,
                tri_tests_used,
            };
        }
    }

    UniquePairOutcome {
        intersects_or_contained: false,
        depth_mm: 0.0,
        local_pt: Vec3::ZERO,
        local_normal: Vec3::Y,
        budget_capped: res.budget_capped,
        node_visits_used,
        tri_tests_used,
    }
}

/// Run the deterministic pure-Rust spatial verifier on a compiled scene.
pub fn verify_world(world: &CompiledWorld, config: &VerifyConfig) -> VerifyReport {
    let t0 = Instant::now();
    let tol_m = (config.tol_mm.max(0.0)) * 1e-3;
    let gap_m = (config.gap_mm.max(config.tol_mm)).max(0.0) * 1e-3;
    let decal_tol_m = (config.decal_hover_tol_mm.max(config.tol_mm)).max(0.0) * 1e-3;
    let contact_link_tol_mm = (config.tol_mm * 2.0).max(5.0);
    let contact_link_tol_m = contact_link_tol_mm * 1e-3;
    let broad_pad_m = gap_m.max(decal_tol_m).max(contact_link_tol_m);
    let geom_eps = 1e-5_f32;

    let n = world.instances.len();
    let mut checked_indices: Vec<usize> = Vec::with_capacity(n);
    let mut excluded_indices: Vec<usize> = Vec::new();
    for i in 0..n {
        let inst = &world.instances[i];
        if inst.include_in_verify && !is_ignored_path(&inst.path, config) {
            checked_indices.push(i);
        } else {
            excluded_indices.push(i);
        }
    }

    if checked_indices.is_empty() {
        return VerifyReport {
            parts_checked: 0,
            parts_excluded_bounds0: excluded_indices.len(),
            pairs_broadphase: 0,
            pairs_narrowphase: 0,
            unique_pairs_tested: 0,
            budget_capped_pairs: 0,
            budget_capped: false,
            verify_ms: t0.elapsed().as_secs_f64() * 1000.0,
            overlaps: 0,
            floating: 0,
            near_miss_gaps: 0,
            tol_mm: config.tol_mm,
            gap_mm: config.gap_mm,
            findings: Vec::new(),
        };
    }

    // Build canonical lookup of declared `attach`/`seat`/`span` ContactLink pairs.
    let mut linked_pairs: HashSet<(usize, usize)> = HashSet::with_capacity(world.contact_links.len());
    let mut span_linked_pairs: HashSet<(usize, usize)> = HashSet::new();
    for link in &world.contact_links {
        if link.inst_a < n && link.inst_b < n && link.inst_a != link.inst_b {
            let (u, v) = if link.inst_a < link.inst_b {
                (link.inst_a, link.inst_b)
            } else {
                (link.inst_b, link.inst_a)
            };
            linked_pairs.insert((u, v));
            if link.kind == crate::ContactKind::Span {
                span_linked_pairs.insert((u, v));
            }
        }
    }

    // Resolve effective SolidProvenance per unique mesh once (deterministically).
    let provenances: Vec<SolidProvenance> = (0..n)
        .map(|i| effective_provenance(&world.instances[i].mesh))
        .collect();

    // 1. Direct parent path (no scene-wide common-prefix stripping!) for context-invariant sibling checks.
    let direct_parents: Vec<&str> = (0..n)
        .map(|i| direct_parent(&world.instances[i].path))
        .collect();
    let is_decal: Vec<bool> = (0..n)
        .map(|i| is_decal_path(&world.instances[i].path))
        .collect();
    let is_scatter: Vec<bool> = (0..n)
        .map(|i| is_scatter_path(&world.instances[i].path))
        .collect();

    // 2. World-space broad-phase sweep-and-prune along X over all verified instances.
    let mut sorted_x = checked_indices.clone();
    sorted_x.sort_by(|&a, &b| {
        world.instances[a]
            .world_bounds
            .min
            .x
            .total_cmp(&world.instances[b].world_bounds.min.x)
            .then_with(|| a.cmp(&b))
    });

    let mut pairs_broadphase = 0usize;
    let mut overlap_candidates: Vec<(usize, usize)> = Vec::new();
    let mut contact_candidates: Vec<(usize, usize, f32)> = Vec::new();

    for pos_a in 0..sorted_x.len() {
        let ia = sorted_x[pos_a];
        let ba = world.instances[ia].world_bounds;
        let max_x_reach = ba.max.x + broad_pad_m;
        for &ib in &sorted_x[(pos_a + 1)..] {
            let bb = world.instances[ib].world_bounds;
            if bb.min.x > max_x_reach {
                break;
            }
            if !ba.overlaps(&bb, broad_pad_m) {
                continue;
            }
            let (u, v) = if ia < ib { (ia, ib) } else { (ib, ia) };
            let is_linked = linked_pairs.contains(&(u, v));
            pairs_broadphase += 1;

            // Contact graph candidate (within flush tolerance `tol_m`, `decal_tol_m` for 2D decals,
            // or `contact_link_tol_m` for declared `attach`/`seat`/`span` links)
            let pair_contact_tol = if is_linked {
                contact_link_tol_m
            } else if is_decal[u] || is_decal[v] {
                decal_tol_m
            } else {
                tol_m
            };
            if ba.overlaps(&bb, pair_contact_tol + 1e-4) {
                contact_candidates.push((u, v, pair_contact_tol));
            }

            // Overlap candidate: AABB must overlap by strictly more than `tol_m` on all 3 axes
            let ov = aabb_overlap_extent(&ba, &bb);
            if ov.x > tol_m && ov.y > tol_m && ov.z > tol_m {
                if !should_skip_overlap_pair(
                    &world.instances[u],
                    &world.instances[v],
                    direct_parents[u],
                    direct_parents[v],
                    is_scatter[u] || is_scatter[v],
                    config,
                ) {
                    overlap_candidates.push((u, v));
                }
            }
        }
    }

    // Deterministic canonical ordering of candidate pairs
    overlap_candidates.sort_unstable();
    contact_candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // Pre-identify excluded (`bounds=0` / `verify=0` / `ignore`) AABB contact candidates for Step 5a
    let mut bounds0_contacts: Vec<(usize, usize)> = Vec::new();
    for &i in &checked_indices {
        let bi = world.instances[i].world_bounds;
        for &b0 in &excluded_indices {
            if bi.overlaps(&world.instances[b0].world_bounds, tol_m + 1e-4) {
                bounds0_contacts.push((i, b0));
            }
        }
    }

    // Pre-batch quantized pair-cache deduplication before Rayon parallel narrow-phase:
    let mut unique_key_to_job: HashMap<PairCacheKey, usize> = HashMap::new();
    let mut unique_jobs: Vec<(usize, usize)> = Vec::new();
    let mut cand_to_job: Vec<usize> = Vec::with_capacity(overlap_candidates.len());

    for &(ia, ib) in &overlap_candidates {
        if let Some(key) = make_pair_cache_key(&world.instances[ia], &world.instances[ib]) {
            if let Some(&job_idx) = unique_key_to_job.get(&key) {
                cand_to_job.push(job_idx);
            } else {
                let job_idx = unique_jobs.len();
                unique_key_to_job.insert(key, job_idx);
                unique_jobs.push((ia, ib));
                cand_to_job.push(job_idx);
            }
        } else {
            let job_idx = unique_jobs.len();
            unique_jobs.push((ia, ib));
            cand_to_job.push(job_idx);
        }
    }

    // Deterministic parallel BVH build for all instances entering narrow-phase/contact checks.
    let mut bvh_needed: BTreeSet<usize> = BTreeSet::new();
    for &(ia, ib) in &unique_jobs {
        bvh_needed.insert(ia);
        bvh_needed.insert(ib);
    }
    for &(ia, ib, _) in &contact_candidates {
        bvh_needed.insert(ia);
        bvh_needed.insert(ib);
    }
    for &(i, b0) in &bounds0_contacts {
        bvh_needed.insert(i);
        bvh_needed.insert(b0);
    }
    let needed_vec: Vec<usize> = bvh_needed.into_iter().collect();
    #[cfg(feature = "parallel")]
    let built_bvhs: Vec<(usize, Bvh)> = needed_vec
        .par_iter()
        .map(|&idx| (idx, build_instance_bvh(idx, &world.instances[idx])))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let built_bvhs: Vec<(usize, Bvh)> = needed_vec
        .iter()
        .map(|&idx| (idx, build_instance_bvh(idx, &world.instances[idx])))
        .collect();
    let mut bvh_cache: Vec<Option<Bvh>> = vec![None; n];
    for (idx, bvh) in built_bvhs {
        bvh_cache[idx] = Some(bvh);
    }

    let pair_budget = PairBudget {
        max_node_visits: config.max_pair_node_visits,
        max_tri_tests: config.max_pair_tri_tests,
    };

    // 3. Evaluate deduplicated narrow-phase jobs in parallel via Rayon (or sequentially on wasm32)
    let eval_job = |&(ia, ib): &(usize, usize)| {
        let bvh_a = bvh_cache[ia].as_ref().unwrap();
        let bvh_b = bvh_cache[ib].as_ref().unwrap();
        evaluate_overlap_pair_deterministic(
            ia,
            ib,
            world,
            bvh_a,
            bvh_b,
            provenances[ia],
            provenances[ib],
            tol_m,
            geom_eps,
            pair_budget,
        )
    };
    #[cfg(feature = "parallel")]
    let unique_outcomes: Vec<UniquePairOutcome> = unique_jobs.par_iter().map(eval_job).collect();
    #[cfg(not(feature = "parallel"))]
    let unique_outcomes: Vec<UniquePairOutcome> = unique_jobs.iter().map(eval_job).collect();

    // Disjoint-set union over all `n` instances for connected-component grounding
    let mut dsu = Dsu::new(n);

    let mut findings: Vec<SpatialFinding> = Vec::new();
    let pairs_narrowphase = overlap_candidates.len();
    let unique_pairs_tested = unique_jobs.len();
    let mut budget_capped_pairs = 0usize;
    let mut total_overlaps = 0usize;
    let mut rem_scene_nodes = config.max_total_node_visits;
    let mut rem_scene_tris = config.max_total_tri_tests;
    let mut job_charged = vec![false; unique_jobs.len()];

    for (cand_idx, &(ia, ib)) in overlap_candidates.iter().enumerate() {
        let job_idx = cand_to_job[cand_idx];
        let outcome = &unique_outcomes[job_idx];
        let mut capped = outcome.budget_capped;
        if !job_charged[job_idx] {
            job_charged[job_idx] = true;
            if rem_scene_nodes == 0 || rem_scene_tris == 0 {
                capped = true;
            } else {
                rem_scene_nodes = rem_scene_nodes.saturating_sub(outcome.node_visits_used);
                rem_scene_tris = rem_scene_tris.saturating_sub(outcome.tri_tests_used);
            }
        }
        if capped {
            budget_capped_pairs += 1;
        }

        if outcome.intersects_or_contained {
            // Physically intersecting parts are also connected in the support graph
            dsu.union(ia, ib);

            // Declared `attach`/`seat`/`span` contacts allow flush/socketed engagement up to
            // `contact_link_tol_mm`, `span` endpoints seated into ports are exempt from overlap
            // errors while remaining bonded in DSU, and `allow A <-> B max_mm=N` raises the pair tolerance.
            let mut pair_tol_mm = if span_linked_pairs.contains(&(ia, ib)) {
                f32::INFINITY
            } else if linked_pairs.contains(&(ia, ib)) {
                contact_link_tol_mm
            } else {
                config.tol_mm
            };
            if let Some(allow_max) = allow_rule_max_mm(
                &world.instances[ia].path,
                &world.instances[ib].path,
                config,
            ) {
                pair_tol_mm = pair_tol_mm.max(allow_max);
            }

            if outcome.depth_mm > pair_tol_mm {
                let mat_a = world.instances[ia].matrix;
                let world_pt = mat_a.transform_point3(outcome.local_pt);
                let ma3 = Mat3::from_mat4(mat_a);
                let world_normal = if ma3.determinant().abs() > 1e-12 {
                    (ma3.inverse().transpose() * outcome.local_normal).normalize_or_zero()
                } else {
                    (ma3 * outcome.local_normal).normalize_or_zero()
                };
                total_overlaps += 1;
                findings.push(SpatialFinding {
                    kind: FindingKind::Overlap,
                    severity: FindingSeverity::Error,
                    part_a: world.instances[ia].path.clone(),
                    part_b: world.instances[ib].path.clone(),
                    metric_mm: round_3(outcome.depth_mm),
                    point: round_pt(world_pt),
                    suggested_cut: suggest_cut(world_pt, world_normal),
                    budget_capped: capped,
                });
            }
        }
    }

    // 4. Build contact graph over verified parts, skipping pairs already connected.
    // Give the contact stage a generous 4x budget AND track per-instance capping so budget
    // exhaustion is ALWAYS surfaced in `budget_capped_pairs` and NEVER turns into false `Floating`.
    let contact_pair_budget = PairBudget {
        max_node_visits: config.max_pair_node_visits.saturating_mul(2),
        max_tri_tests: config.max_pair_tri_tests.saturating_mul(2),
    };
    let mut contact_scene_budget = SceneBudget {
        remaining_node_visits: config.max_total_node_visits.saturating_mul(4),
        remaining_tri_tests: config.max_total_tri_tests.saturating_mul(4),
    };
    let mut contact_capped_insts = vec![false; n];

    for &(ia, ib, pair_tol) in &contact_candidates {
        if dsu.find(ia) == dsu.find(ib) {
            continue;
        }
        if contact_scene_budget.remaining_node_visits == 0
            || contact_scene_budget.remaining_tri_tests == 0
        {
            contact_capped_insts[ia] = true;
            contact_capped_insts[ib] = true;
            budget_capped_pairs += 1;
            continue;
        }
        ensure_instance_bvh(&mut bvh_cache, ia, &world.instances[ia]);
        ensure_instance_bvh(&mut bvh_cache, ib, &world.instances[ib]);
        let bvh_a = bvh_cache[ia].as_ref().unwrap();
        let bvh_b = bvh_cache[ib].as_ref().unwrap();

        let ba = world.instances[ia].world_bounds;
        let bb = world.instances[ib].world_bounds;
        let mut pair_capped = false;
        if ba.overlaps(&bb, geom_eps) {
            let n_before = contact_scene_budget.remaining_node_visits;
            let t_before = contact_scene_budget.remaining_tri_tests;
            if bvh_has_any_crossing(
                bvh_a,
                bvh_b,
                geom_eps,
                contact_pair_budget,
                &mut contact_scene_budget,
            ) {
                dsu.union(ia, ib);
                continue;
            }
            let used_n = n_before.saturating_sub(contact_scene_budget.remaining_node_visits);
            let used_t = t_before.saturating_sub(contact_scene_budget.remaining_tri_tests);
            if used_n >= contact_pair_budget.max_node_visits
                || used_t >= contact_pair_budget.max_tri_tests
                || contact_scene_budget.remaining_node_visits == 0
                || contact_scene_budget.remaining_tri_tests == 0
            {
                pair_capped = true;
            }
        }

        let mut connected = false;
        if contact_scene_budget.remaining_node_visits == 0
            || contact_scene_budget.remaining_tri_tests == 0
        {
            pair_capped = true;
        } else if let Some(dist_res) = bvh_min_distance(
            bvh_a,
            bvh_b,
            pair_tol + 1e-4,
            pair_tol,
            contact_pair_budget,
            &mut contact_scene_budget,
        ) {
            if dist_res.dist <= pair_tol + 1e-5 {
                dsu.union(ia, ib);
                connected = true;
            }
            if dist_res.budget_capped {
                pair_capped = true;
            }
        } else if contact_scene_budget.remaining_node_visits == 0
            || contact_scene_budget.remaining_tri_tests == 0
        {
            pair_capped = true;
        }

        if !connected && pair_capped {
            contact_capped_insts[ia] = true;
            contact_capped_insts[ib] = true;
            budget_capped_pairs += 1;
        }
    }

    // 5. Identify ground-anchored instances & components
    let mut scene_min_y = f32::INFINITY;
    for &i in &checked_indices {
        scene_min_y = scene_min_y.min(world.instances[i].world_bounds.min.y);
    }

    let mut anchored_roots = vec![false; n];

    // 5a. Parts touching or intersecting any `bounds=0` / `verify=0` ground/floor surface are anchored
    for &(i, b0) in &bounds0_contacts {
        let r = dsu.find(i);
        if anchored_roots[r] {
            continue;
        }
        if contact_scene_budget.remaining_node_visits == 0
            || contact_scene_budget.remaining_tri_tests == 0
        {
            contact_capped_insts[i] = true;
            budget_capped_pairs += 1;
            continue;
        }
        ensure_instance_bvh(&mut bvh_cache, i, &world.instances[i]);
        ensure_instance_bvh(&mut bvh_cache, b0, &world.instances[b0]);
        let bvh_i = bvh_cache[i].as_ref().unwrap();
        let bvh_0 = bvh_cache[b0].as_ref().unwrap();
        let mut pair_capped = false;
        if world.instances[i]
            .world_bounds
            .overlaps(&world.instances[b0].world_bounds, geom_eps)
        {
            let n_before = contact_scene_budget.remaining_node_visits;
            let t_before = contact_scene_budget.remaining_tri_tests;
            if bvh_has_any_crossing(
                bvh_i,
                bvh_0,
                geom_eps,
                contact_pair_budget,
                &mut contact_scene_budget,
            ) {
                anchored_roots[r] = true;
                continue;
            }
            let used_n = n_before.saturating_sub(contact_scene_budget.remaining_node_visits);
            let used_t = t_before.saturating_sub(contact_scene_budget.remaining_tri_tests);
            if used_n >= contact_pair_budget.max_node_visits
                || used_t >= contact_pair_budget.max_tri_tests
                || contact_scene_budget.remaining_node_visits == 0
                || contact_scene_budget.remaining_tri_tests == 0
            {
                pair_capped = true;
            }
        }
        let mut anchored = false;
        if contact_scene_budget.remaining_node_visits == 0
            || contact_scene_budget.remaining_tri_tests == 0
        {
            pair_capped = true;
        } else if let Some(d) = bvh_min_distance(
            bvh_i,
            bvh_0,
            tol_m + 1e-4,
            tol_m,
            contact_pair_budget,
            &mut contact_scene_budget,
        ) {
            if d.dist <= tol_m + 1e-5 {
                anchored_roots[r] = true;
                anchored = true;
            }
            if d.budget_capped {
                pair_capped = true;
            }
        } else if contact_scene_budget.remaining_node_visits == 0
            || contact_scene_budget.remaining_tri_tests == 0
        {
            pair_capped = true;
        }
        if !anchored && pair_capped {
            contact_capped_insts[i] = true;
            budget_capped_pairs += 1;
        }
    }

    // 5b & 5c. Ground anchoring for verified parts
    for &i in &checked_indices {
        let bi = world.instances[i].world_bounds;
        let at_scene_min = bi.min.y <= scene_min_y + tol_m + 1e-5;
        let on_canonical_ground = bi.min.y <= tol_m + 1e-5 && bi.max.y >= -tol_m - 1e-5;
        if at_scene_min || on_canonical_ground {
            let has_bounds0_floor_below = excluded_indices.iter().any(|&b0| {
                let bb0 = world.instances[b0].world_bounds;
                let xz_overlap = bi.max.x >= bb0.min.x
                    && bi.min.x <= bb0.max.x
                    && bi.max.z >= bb0.min.z
                    && bi.min.z <= bb0.max.z;
                xz_overlap && bb0.max.y < bi.min.y - tol_m
            });
            if !has_bounds0_floor_below {
                let r = dsu.find(i);
                anchored_roots[r] = true;
            }
        }
    }

    // Group `checked_indices` by DSU root (BTreeMap for deterministic iteration)
    let mut components: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &i in &checked_indices {
        components.entry(dsu.find(i)).or_default().push(i);
    }

    // 6. Report genuine ungrounded components as `floating` or `near_miss_gap`
    let mut total_floating = 0usize;
    let mut total_near_miss = 0usize;

    let nearest_pair_budget = PairBudget {
        max_node_visits: 8_192,
        max_tri_tests: 32_768,
    };

    for (root, members) in &components {
        if anchored_roots[*root] {
            continue;
        }
        // B7: NEVER emit Floating/NearMissGap if any member's contact query hit a budget cap,
        // or if the author explicitly marked any member `floating=ok`.
        if members.iter().any(|&m| contact_capped_insts[m]) {
            continue;
        }
        if members.iter().any(|&m| world.instances[m].allow_floating) {
            continue;
        }

        // Compute component union AABB for exact lower-bound pruning across ALL other instances
        // (including `bounds=0`/`verify=0` floors/walls and anchored components).
        let mut comp_bounds = Aabb::empty();
        for &m in members {
            comp_bounds.expand_aabb(world.instances[m].world_bounds);
        }

        let mut other_cands: Vec<(f32, usize)> = Vec::new();
        for g in 0..n {
            if dsu.find(g) == *root {
                continue;
            }
            let d2 = aabb_distance_sq(&comp_bounds, &world.instances[g].world_bounds);
            other_cands.push((d2, g));
        }
        other_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut best_dist = f32::INFINITY;
        let mut best_support: Option<(usize, usize, Vec3)> = None;
        let mut nearest_scene_budget = SceneBudget {
            remaining_node_visits: 256_000,
            remaining_tri_tests: 1_000_000,
        };

        for &(d2_comp, g) in &other_cands {
            if best_dist.is_finite() && d2_comp >= best_dist * best_dist {
                break;
            }
            if nearest_scene_budget.remaining_node_visits == 0
                || nearest_scene_budget.remaining_tri_tests == 0
            {
                break;
            }
            let bg = world.instances[g].world_bounds;
            let mut ranked_members: Vec<(f32, usize)> = members
                .iter()
                .map(|&m| (aabb_distance_sq(&world.instances[m].world_bounds, &bg), m))
                .collect();
            ranked_members.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            ensure_instance_bvh(&mut bvh_cache, g, &world.instances[g]);
            for &(d2_mg, m) in &ranked_members {
                if best_dist.is_finite() && d2_mg >= best_dist * best_dist {
                    break;
                }
                ensure_instance_bvh(&mut bvh_cache, m, &world.instances[m]);
                let bvh_m = bvh_cache[m].as_ref().unwrap();
                let bvh_g = bvh_cache[g].as_ref().unwrap();
                let cap = if best_dist.is_finite() {
                    best_dist
                } else {
                    1.0e4
                };
                if let Some(d) = bvh_min_distance(
                    bvh_m,
                    bvh_g,
                    cap,
                    1e-5,
                    nearest_pair_budget,
                    &mut nearest_scene_budget,
                ) {
                    if d.dist < best_dist {
                        best_dist = d.dist;
                        best_support = Some((m, g, d.point_a));
                    }
                }
            }
        }

        if let Some((best_m, best_g, pt)) = best_support {
            let dist_mm = best_dist * 1000.0;
            let eff_tol = if is_decal[best_m] {
                config.decal_hover_tol_mm.max(config.tol_mm)
            } else {
                config.tol_mm
            };
            if dist_mm <= eff_tol {
                continue;
            }
            let support_path = world.instances[best_g].path.clone();
            if dist_mm <= config.gap_mm {
                total_near_miss += 1;
                findings.push(SpatialFinding {
                    kind: FindingKind::NearMissGap,
                    severity: FindingSeverity::Info,
                    part_a: world.instances[best_m].path.clone(),
                    part_b: support_path,
                    metric_mm: round_3(dist_mm),
                    point: round_pt(pt),
                    suggested_cut: suggest_cut(pt, Vec3::Y),
                    budget_capped: false,
                });
            } else {
                total_floating += 1;
                findings.push(SpatialFinding {
                    kind: FindingKind::Floating,
                    severity: FindingSeverity::Warning,
                    part_a: world.instances[best_m].path.clone(),
                    part_b: support_path,
                    metric_mm: round_3(dist_mm),
                    point: round_pt(pt),
                    suggested_cut: suggest_cut(pt, Vec3::Y),
                    budget_capped: false,
                });
            }
        } else {
            // Only fallback to `<ground>` if there are literally no other instances in the scene
            let rep = *members
                .iter()
                .min_by(|&&a, &&b| {
                    world.instances[a]
                        .world_bounds
                        .min
                        .y
                        .total_cmp(&world.instances[b].world_bounds.min.y)
                        .then_with(|| a.cmp(&b))
                })
                .unwrap();
            let rep_bounds = world.instances[rep].world_bounds;
            let dist_mm = ((rep_bounds.min.y - scene_min_y).max(0.0)) * 1000.0;
            if dist_mm > config.tol_mm {
                let pt = Vec3::new(
                    rep_bounds.center().x,
                    rep_bounds.min.y,
                    rep_bounds.center().z,
                );
                let (kind, severity) = if dist_mm <= config.gap_mm {
                    total_near_miss += 1;
                    (FindingKind::NearMissGap, FindingSeverity::Info)
                } else {
                    total_floating += 1;
                    (FindingKind::Floating, FindingSeverity::Warning)
                };
                findings.push(SpatialFinding {
                    kind,
                    severity,
                    part_a: world.instances[rep].path.clone(),
                    part_b: "<ground>".to_string(),
                    metric_mm: round_3(dist_mm),
                    point: round_pt(pt),
                    suggested_cut: suggest_cut(pt, Vec3::Y),
                    budget_capped: false,
                });
            }
        }
    }

    // 7. Sort deterministically and apply balanced per-kind quotas so high overlap counts never
    // starve `floating` or `near_miss_gap` findings in truncated reports.
    sort_findings(&mut findings);
    if findings.len() > config.max_findings {
        findings = truncate_findings_balanced(findings, config.max_findings);
    }

    VerifyReport {
        parts_checked: checked_indices.len(),
        parts_excluded_bounds0: excluded_indices.len(),
        pairs_broadphase,
        pairs_narrowphase,
        unique_pairs_tested,
        budget_capped_pairs,
        budget_capped: budget_capped_pairs > 0,
        verify_ms: t0.elapsed().as_secs_f64() * 1000.0,
        overlaps: total_overlaps,
        floating: total_floating,
        near_miss_gaps: total_near_miss,
        tol_mm: config.tol_mm,
        gap_mm: config.gap_mm,
        findings,
    }
}

fn sort_findings(findings: &mut [SpatialFinding]) {
    findings.sort_by(|a, b| {
        a.severity
            .cmp(&b.severity)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| b.metric_mm.total_cmp(&a.metric_mm))
            .then_with(|| a.part_a.cmp(&b.part_a))
            .then_with(|| a.part_b.cmp(&b.part_b))
    });
}

fn truncate_findings_balanced(
    findings: Vec<SpatialFinding>,
    max_findings: usize,
) -> Vec<SpatialFinding> {
    if max_findings == 0 {
        return Vec::new();
    }
    let mut ov = Vec::new();
    let mut fl = Vec::new();
    let mut nm = Vec::new();
    for f in findings {
        match f.kind {
            FindingKind::Overlap => ov.push(f),
            FindingKind::Floating => fl.push(f),
            FindingKind::NearMissGap => nm.push(f),
        }
    }
    // Guarantee up to 1/3 floating and 1/4 near-miss slots before giving the rest to overlaps,
    // and redistribute any unused quota smoothly across remaining buckets.
    let fl_reserved = fl.len().min((max_findings / 3).max(1));
    let nm_reserved = nm.len().min((max_findings / 4).max(1));
    let ov_cap = max_findings.saturating_sub(fl_reserved + nm_reserved);
    let ov_take = ov.len().min(ov_cap);
    let mut rem = max_findings.saturating_sub(ov_take + fl_reserved + nm_reserved);
    let fl_extra = (fl.len() - fl_reserved).min(rem);
    rem -= fl_extra;
    let nm_extra = (nm.len() - nm_reserved).min(rem);
    rem -= nm_extra;
    let ov_extra = (ov.len() - ov_take).min(rem);

    let mut out = Vec::with_capacity(max_findings);
    out.extend(ov.into_iter().take(ov_take + ov_extra));
    out.extend(fl.into_iter().take(fl_reserved + fl_extra));
    out.extend(nm.into_iter().take(nm_reserved + nm_extra));
    sort_findings(&mut out);
    out
}

fn build_instance_bvh(idx: usize, inst: &InstanceIr) -> Bvh {
    let nmat = inst.matrix.inverse().transpose();
    let mut tris = Vec::with_capacity(inst.mesh.tri_count());
    for (ti, tri) in inst.mesh.indices.chunks_exact(3).enumerate() {
        let va = inst.mesh.vertices[tri[0] as usize];
        let vb = inst.mesh.vertices[tri[1] as usize];
        let vc = inst.mesh.vertices[tri[2] as usize];
        tris.push(BvhTri {
            v0: inst.matrix.transform_point3(Vec3::from(va.pos)),
            v1: inst.matrix.transform_point3(Vec3::from(vb.pos)),
            v2: inst.matrix.transform_point3(Vec3::from(vc.pos)),
            n0: nmat
                .transform_vector3(Vec3::from(va.normal))
                .normalize_or_zero(),
            n1: nmat
                .transform_vector3(Vec3::from(vb.normal))
                .normalize_or_zero(),
            n2: nmat
                .transform_vector3(Vec3::from(vc.normal))
                .normalize_or_zero(),
            uv0: glam::Vec2::from(va.uv),
            uv1: glam::Vec2::from(vb.uv),
            uv2: glam::Vec2::from(vc.uv),
            item_index: idx as u32,
            tri_index: ti as u32,
        });
    }
    Bvh::build(tris)
}

fn ensure_instance_bvh(cache: &mut [Option<Bvh>], idx: usize, inst: &InstanceIr) {
    if cache[idx].is_some() {
        return;
    }
    cache[idx] = Some(build_instance_bvh(idx, inst));
}

fn is_decal_path(path: &str) -> bool {
    let leaf = path.rsplit('/').next().unwrap_or(path);
    leaf.starts_with("decal:")
}

fn is_scatter_path(path: &str) -> bool {
    path.split('/').any(|seg| seg.starts_with("scatter:"))
}

fn direct_parent(path: &str) -> &str {
    match path.rfind('/') {
        Some(pos) => &path[..pos],
        None => "",
    }
}

fn wildcard_match_seg(pat: &str, text: &str) -> bool {
    let pb = pat.as_bytes();
    let tb = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < tb.len() {
        if pi < pb.len() && (pb[pi] == b'?' || pb[pi] == tb[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pb.len() && pb[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < pb.len() && pb[pi] == b'*' {
        pi += 1;
    }
    pi == pb.len()
}

fn seg_matches(pat_seg: &str, path_seg: &str) -> bool {
    let target = if pat_seg.contains(':') {
        path_seg
    } else {
        path_seg.split(':').next().unwrap_or(path_seg)
    };
    wildcard_match_seg(pat_seg, target)
}

fn glob_segs_match(pat: &[&str], path: &[&str], allow_trailing_subtree: bool) -> bool {
    if pat.is_empty() {
        return allow_trailing_subtree || path.is_empty();
    }
    if pat[0] == "**" {
        if glob_segs_match(&pat[1..], path, allow_trailing_subtree) {
            return true;
        }
        return !path.is_empty() && glob_segs_match(pat, &path[1..], allow_trailing_subtree);
    }
    if path.is_empty() {
        return false;
    }
    if seg_matches(pat[0], path[0]) {
        glob_segs_match(&pat[1..], &path[1..], allow_trailing_subtree)
    } else {
        false
    }
}

/// Match a declarative verifier path glob against an instance path.
/// - Strips `:N` indices on segments unless the pattern segment explicitly contains `:`.
/// - Supports `*` (single-segment wildcard) and `**` (zero-or-more segments).
/// - Patterns without a leading `/` match either from root or at any suffix start segment
///   (e.g. `insula/box` matches `city:1/insula:2/box:3` without matching `city:1/insula:2/window:1/box:1`).
pub fn verify_glob_matches(pattern: &str, path: &str, allow_subtree: bool) -> bool {
    let trimmed = pattern.trim();
    if trimmed.is_empty() {
        return false;
    }
    let anchored_root = trimmed.starts_with('/');
    let pat_segs: Vec<&str> = trimmed
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    if pat_segs.is_empty() {
        return false;
    }
    let path_segs: Vec<&str> = path
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    if anchored_root {
        return glob_segs_match(&pat_segs, &path_segs, allow_subtree);
    }
    for start in 0..=path_segs.len() {
        if glob_segs_match(&pat_segs, &path_segs[start..], allow_subtree) {
            return true;
        }
    }
    false
}

fn is_ignored_path(path: &str, config: &VerifyConfig) -> bool {
    config
        .ignore_globs
        .iter()
        .any(|g| verify_glob_matches(g, path, true))
}

fn matches_ignore_within(path_a: &str, path_b: &str, config: &VerifyConfig) -> bool {
    config.ignore_within_globs.iter().any(|g| {
        verify_glob_matches(g, path_a, true) && verify_glob_matches(g, path_b, true)
    })
}

fn allow_rule_matches_pair(rule: &AllowRule, path_a: &str, path_b: &str) -> bool {
    (verify_glob_matches(&rule.glob_a, path_a, true)
        && verify_glob_matches(&rule.glob_b, path_b, true))
        || (verify_glob_matches(&rule.glob_a, path_b, true)
            && verify_glob_matches(&rule.glob_b, path_a, true))
}

fn has_unlimited_allow_rule(path_a: &str, path_b: &str, config: &VerifyConfig) -> bool {
    config
        .allow_rules
        .iter()
        .any(|r| r.max_mm.is_none() && allow_rule_matches_pair(r, path_a, path_b))
}

fn allow_rule_max_mm(path_a: &str, path_b: &str, config: &VerifyConfig) -> Option<f32> {
    let mut best: Option<f32> = None;
    for r in &config.allow_rules {
        if let Some(m) = r.max_mm {
            if allow_rule_matches_pair(r, path_a, path_b) {
                best = Some(best.map_or(m, |cur| cur.max(m)));
            }
        }
    }
    best
}

fn should_skip_overlap_pair(
    a: &InstanceIr,
    b: &InstanceIr,
    parent_a: &str,
    parent_b: &str,
    involves_scatter: bool,
    config: &VerifyConfig,
) -> bool {
    // Always skip front/back shell pair emitted by a single `surface`/`subd_loft` with `back_mat=`
    if a.path.strip_suffix("_back") == Some(b.path.as_str())
        || b.path.strip_suffix("_back") == Some(a.path.as_str())
    {
        return true;
    }
    if config.ignore_scatter_overlaps && involves_scatter {
        return true;
    }
    if config.ignore_same_parent {
        if a.def_instance.is_some() && a.def_instance == b.def_instance {
            return true;
        }
        if !parent_a.is_empty() && parent_a == parent_b {
            return true;
        }
    }
    if matches_ignore_within(&a.path, &b.path, config) {
        return true;
    }
    if has_unlimited_allow_rule(&a.path, &b.path, config) {
        return true;
    }
    false
}

fn aabb_contains_with_margin(outer: &Aabb, inner: &Aabb, margin: f32) -> bool {
    inner.min.x >= outer.min.x + margin
        && inner.max.x <= outer.max.x - margin
        && inner.min.y >= outer.min.y + margin
        && inner.max.y <= outer.max.y - margin
        && inner.min.z >= outer.min.z + margin
        && inner.max.z <= outer.max.z - margin
}

fn suggest_cut(point: Vec3, normal: Vec3) -> String {
    // Choose a section cut plane perpendicular to the dominant contact normal so the cut slices
    // cleanly across the seam/gap and exposes both parts in cross-section.
    if normal.z.abs() > 0.7 {
        format!("view(cuts=[\"+x={:.3}\"])", point.x)
    } else {
        format!("view(cuts=[\"+z={:.3}\"])", point.z)
    }
}

#[inline]
fn round_3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn round_pt(p: Vec3) -> [f32; 3] {
    [round_3(p.x), round_3(p.y), round_3(p.z)]
}

struct Dsu {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
    }
}
