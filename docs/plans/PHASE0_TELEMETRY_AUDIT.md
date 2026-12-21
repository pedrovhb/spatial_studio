# Phase-0 Empirical Telemetry Audit & Pure-Rust Spatial Verifier Baseline

**Date:** 2026-12-21  
**Repository:** `/home/sandbox/workspace/spatial_studio`  
**Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1`, release build (`opt-level = 3`, `lto = "thin"`)  
**Scope:** Complete inventory, release-mode compile-stage profiling, and deterministic BVH spatial verification audit across all **27 `.studio` scenes** (`examples/` + `renders/`), with `n = 5` cold runs per scene (`tol_mm = 1.0`, `gap_mm = 5.0`).

---

## 1. Executive Summary

1. **Pure-Rust Deterministic v1→v2 Spatial Verifier Shipped & Verified:**
   - Implemented deterministic geometric verification primitives in `crates/studio-geom/src/verify.rs` (exact Möller non-coplanar triangle-triangle crossing with `geom_eps = 1e-5 m`, early-exit `bvh_has_any_crossing`, dual-BVH `bvh_min_distance`, ray-parity containment + overlap-volume interior probing, and hybrid inward-depth + O(1) world-axis/crossed-normal SAT penetration estimation with zero strict-straddling blind spots on dense curved meshes).
   - Implemented scene-level verification in `crates/studio-ir/src/verify.rs` (`CompiledWorld::verify`) with deterministic per-pair (`4,096` node visits / `16,384` tri tests) and scene-wide (`2,000,000` / `4,000,000`) traversal budgets (zero wall-clock timeouts), deterministic parallel `rayon` BVH construction, DSU connected-component contact-graph grounding, balanced per-kind finding quotas, and `view(cuts=...)` diagnostics exposed via `spatial-studio check <scene.studio> [--json] [--tol-mm 1.0] [--gap-mm 5.0]`.
   - **100% Determinism & Zero Regressions:** Identical JSON findings across all 5 cold runs on **26/26 valid scenes** (`1` pre-existing scene, `renders/style_spike/blockout_pavilion.studio`, fails parsing at line 10 with a top-level bare `box`). All **13/13 Rust workspace tests** (`cargo test --workspace --exclude studio-py`) and **16/16 Python tests** (`uv run --extra dev --extra web pytest`) pass cleanly.

2. **Latency Profile — Sub-Second Verification on 26/26 Scenes, AO Bake / Asset Decoding / IR Overhead Dominate Cold Compile:**
   - **Spatial verification (`verify_ms`) is sub-second on 100% (26/26) of real scenes:** median across corpus = **148.32 ms** (range **3.97–601.61 ms**; slowest scene is `examples/airship_bridge/final_bridge.studio` with 666 parts / 517,502 triangles at **601.61 ms** median, down from **708.65 ms** in v1).
   - **Cold compile (`compile_ms`) exceeds 1.0 s on 8/26 scenes** (corpus median **370.3 ms**, max **1788.8 ms** on `renders/img_spike_demo/showcase.studio`). Dominant cold-compile stages across the 26 valid scenes are **CPU raytraced AO baking (`ao_bake_ms`)** (10/26 scenes; up to **748.0 ms** on `ab_relief_displaced_3d.studio` and **732.0 ms** on `showcase.studio`) and **texture/asset decoding (`assets_ms`)** (10/26 scenes; up to **969.6 ms** on `showcase.studio` and **718.1 ms** on `final_bridge.studio`), followed by **SDF/`cutout_mesh` meshing (`geom_ms`)** (4/26; up to **654.9 ms** on `challenge_2_zen_pavilion.studio`) and **high-part-count IR assembly (`ir_overhead_ms`)** (2/26; **1099.8 ms** on 2,235-part `challenge_4_conservatory.studio`).
   - Combined cold `compile + verify` stays **under 1.0 s on 18/26 scenes** (corpus median **449.3 ms**, max **2110.2 ms** on `examples/airship_bridge/final_bridge.studio`, closely followed by `examples/challenge_4_conservatory.studio` at **2106.9 ms**).

3. **Real Agent-Authored Geometric Defects Discovered Across Shipped Hero Scenes:**
   Manual source-coordinate audits confirmed genuine, previously unnoticed spatial bugs in nearly every hero scene:
   - **`examples/challenge_2_zen_pavilion.studio` (L966–987):** Garden stepping stones (`tobiishi_stone:1,3,4,5,6,7` flagged isolated; all 8 share the same offset) float **37.50 mm** in mid-air above the courtyard gravel (`at 0 0.075 0 rx=90 { extrude ... 0.075 }` centers extrusion thickness at `y = 0.075 ± 0.0375`).
   - **`examples/b3_apothecary_workbench.studio` (L69–70, L102–104):** The brass lantern's hanging ring (`brass_lantern:1/ring:1`) floats **26.50 mm** above the lantern cap; back spice-rack shelves (`box:7`, `box:8`) penetrate **17.50 mm** through the back wall (`box:6`).
   - **`examples/b4_animated_harbor.studio` (L62–63):** The sailboat sail (`harbor_boat:1/box:3`) floats **29.00 mm** sideways off the mast (`rod:1`).
   - **`examples/b2_courtyard_facade.studio` (L76–82, L110, L121–126):** Ceramic street plaque (`decal:1`) floats **50.00 mm** in front of the stone pier (`z = 0.29` vs pier face `z = 0.24`); lower arch voussoirs (`arch_bay:1/box:5`) float **69.02 mm** above the pier capitals; festoon string lights (`catenary:1`) and bulbs hang completely detached in front of the facade.
   - **`examples/airship_bridge/final_bridge.studio` (L280–282, L395–402):** The entire upper binnacle compass pedestal (`binnacle_compass:1/cyl:3`, bottom `y = 0.130`) hovers **2.50 mm** above its stepped base (`cyl:2`, top `y = 0.1275`); on the chart table, the four brass weights (`cyl:1..4`) and rolling ruler (`box:47`) sit **2.0–2.5 mm** above the parchment backing.
   - **`renders/style_spike/luthier/final_luthier.studio` (L433–440, L517–528, L542, L550–557, L576, L619–652, L690–691):** Unfinished violin body penetrates its oak cradle uprights (`extrude:1`, `extrude:2`) by **52.94 mm** and **32.00 mm**; chisel #4 clips **17.35 mm** into the workbench drape (`surface:1`); the lower workbench plank shelf (`box:30`) floats **18.50 mm** inside the stretcher frame without touching any of the 4 stretchers; the casement window latch (`tube:1`) floats **12.61 mm** off its stile; the upper oak shelf (`box:1`), iron bracket (`cutout_mesh:2`), and blueprint poster (`box:1`) sit **4.00–8.18 mm** off the back plaster wall (`z = -0.815`); workbench smoothing plane, brass calipers, and shaving ribbon hover **1.50–2.50 mm** above the benchtop (`y = 0.860`).

4. **Empirical False-Positive Taxonomy & v1→v2 Tuning Impact:**
   - Only **3/27 scenes** use `bounds=0`! Unmarked distant sky/mountain backdrops dipping below `y = 0` (`final_bridge/surface:1` at `y = -3.15 m`, `final_luthier/box:20` at `y = -0.55 m`) pulled `scene_min_y` downward in v1 and triggered false-positive floater storms (8 floaters at 8.5–12.8 m in `final_bridge`; 17 floaters at 3.7–5.0 m in `final_luthier`). Adding **canonical `y = 0` ground-plane anchoring** (guarded against `bounds=0` floors below) completely eliminated those storms and immediately revealed the true millimeter-scale local gaps beneath them.
   - Adding **anti-z-fighting `decal` hover tolerance (5.5 mm)** eliminated intentional 2–5 mm sticker offset false positives (`b3_apothecary_workbench`, `challenge_2`, `challenge_5`) while continuing to catch the genuinely detached 50 mm plaque in `b2_courtyard_facade`.
   - Adding **procedural `scatter` overlap filtering** (opt-in raw mode via `--check-internal`) cut false-positive scatter overlaps by **407 pairs** across the corpus (e.g., `-48%` on `b2_courtyard_facade`, `-248` on `challenge_4_conservatory`).
   - Adding **overlap-volume centroid containment testing** closed a coplanar-face overlap blind spot (equal-height boxes/beams shifted along one axis with zero strict triangle straddling).
   - Adding **balanced per-kind truncation quotas** fixed a v1 starvation bug where scenes with >200 overlaps dropped all `floating` and `near_miss_gap` findings from the JSON payload.

---

## 2. Deterministic Pure-Rust Verifier Architecture

### 2.1 Files Added / Modified
- `crates/studio-geom/src/verify.rs` *(new)* — Pure-Rust geometric verification kernel:
  - `tri_tri_crossing`: exact Möller (1997) non-coplanar crossing test with tiny numerical epsilon `geom_eps = 1e-5 m` (0.01 mm), filtering out coplanar/grazing flush contacts while avoiding Idea #1's strict-straddling blind spot on fine curved meshes.
  - `bvh_find_crossings` & `bvh_has_any_crossing`: deterministic LIFO dual-BVH traversal bounded strictly by `PairBudget` (`max_node_visits = 4,096`, `max_tri_tests = 16,384`) and `SceneBudget` (`2,000,000` / `4,000,000`).
  - `bvh_min_distance`: exact triangle-triangle minimum distance with branch-and-bound lower-bound pruning and early-stop distance threshold.
  - `bvh_contains_point`: 2-ray irrational-direction parity containment test.
  - `estimate_penetration_depth`: combines local inward vertex depth behind crossed face planes with O(1) world-axis AABB SAT + up to 8 deduplicated crossed face normals (`min(depth_a_into_b, depth_b_into_a, sat_min)`).
- `crates/studio-ir/src/verify.rs` *(new)* — Scene-level verifier (`CompiledWorld::verify(&VerifyConfig) -> VerifyReport`):
  - World-space X sweep-and-prune broadphase excluding `bounds=0` parts from defect reporting while retaining them as support anchors.
  - Common single-wrapper root prefix stripping + direct-parent sibling overlap filtering (`ignore_same_parent = true`, overridable via `--check-internal`).
  - Deterministic `rayon` parallel per-instance BVH construction over the sorted unique candidate index set, followed by strictly sequential narrow-phase & contact-graph traversal so `SceneBudget` consumption and output order are 100% reproducible.
  - Zero-crossing solid overlap check probing `ov_aabb.center()` inside both meshes (catching coplanar-face equal-height overlaps and nested solids).
  - Connected-component contact-graph grounding (Disjoint-Set Union) with fast early-exit crossing bonds, `decal` 5.5 mm anti-z-fighting tolerance, and 3-tier ground anchoring (`bounds=0` surface contact, `scene_min_y`, and canonical `y = 0` floor straddling).
  - Balanced per-kind truncation quotas (`max_findings = 200` default) and `view(cuts=...)` plane suggestions perpendicular to the dominant contact normal.
- `crates/studio-ir/src/compiler.rs` — Added stage-level timing instrumentation (`parse_eval_ms`, `assets_ms`, `geom_ms`, `ao_bake_ms`, `ir_overhead_ms`) to `CompileStats`.
- `crates/studio-cli/src/main.rs` — Exposed `spatial-studio check <scene.studio> [--json] [--tol-mm 1.0] [--gap-mm 5.0] [--check-internal] [--max-findings 200] [--screen ...] [--time ...]`.
- `crates/studio-geom/src/verify.rs` & `crates/studio-ir/tests/integration.rs` — Added 3 geometric unit tests and 2 end-to-end scene integration tests covering flush rotated boxes (`gap = 0`), dense curved sphere (`n=48`) penetrating a wall by 15 mm, floating and near-miss parts, `bounds=0` exclusions, unmarked distant backdrops, decal hover vs. detached decals, coplanar-face overlaps, balanced truncation quotas, deterministic budget caps, and bit-identical repeated-run determinism.

### 2.2 Sample Structured JSON Diagnostics (Verbatim from v2 Telemetry)

```json
[
  {
    "budget_capped": false,
    "kind": "near_miss_gap",
    "metric_mm": 2.5,
    "part_a": "airship_bridge_final:1/binnacle_compass:1/cyl:3",
    "part_b": "airship_bridge_final:1/binnacle_compass:1/cyl:2",
    "point": [
      0.12099999934434891,
      0.12999999523162842,
      -2.0190000534057617
    ],
    "severity": "info",
    "suggested_cut": "view(cuts=[\"+z=-2.019\"])"
  },
  {
    "budget_capped": false,
    "kind": "floating",
    "metric_mm": 26.5,
    "part_a": "brass_lantern:1/ring:1",
    "part_b": "brass_lantern:1/cyl:3",
    "point": [
      0.4659999907016754,
      1.090999960899353,
      -0.02199999988079071
    ],
    "severity": "warning",
    "suggested_cut": "view(cuts=[\"+z=-0.022\"])"
  },
  {
    "budget_capped": false,
    "kind": "overlap",
    "metric_mm": 52.94499969482422,
    "part_a": "luthier_workshop:1/joiners_workbench:1/violin_cradle:1/extrude:1",
    "part_b": "luthier_workshop:1/joiners_workbench:1/violin_unfinished:1/violin_body_core:1/extrude:1",
    "point": [
      -0.2029999941587448,
      0.9380000233650208,
      -0.0
    ],
    "severity": "error",
    "suggested_cut": "view(cuts=[\"+z=-0.000\"])"
  }
]
```

---

## 3. Corpus Inventory & Primitive Mix (All 27 `.studio` Scenes)

Across `examples/` (13 scenes) and `renders/` (14 scenes), the corpus totals **10,433 lines** of `.studio` code, **8,125 realized part instances**, and **3,587,274 triangles** (across 26 valid scenes; `renders/style_spike/blockout_pavilion.studio` has a pre-existing syntax error at line 10: `top-level statement must be const, let, fn, tex, mat, def, or scene; got 'box'`).

| Scene | Lines | Parts | Unique Meshes | Triangles | Mats | `bounds=0` | Key Advanced Ops |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `examples/airship_bridge/blockout.studio` | 444 | 326 | 134 | 116,540 | 15 | 0 | `lathe`:1, `extrude`:1 |
| `examples/airship_bridge/final_bridge.studio` | 733 | 666 | 174 | 517,502 | 23 | 0 | `cutout_mesh`:1, `surface`:1, `lathe`:3, `extrude`:1, `decal`:1 |
| `examples/b1_organic_sculpt.studio` | 123 | 8 | 8 | 12,736 | 4 | 0 | `sdf`:1, `subd`:1, `lathe`:1 |
| `examples/b2_courtyard_facade.studio` | 151 | 120 | 22 | 48,446 | 12 | 0 | `scatter`:1, `lathe`:1, `decal`:1, `catenary`:1, `branch`:1 |
| `examples/b3_apothecary_workbench.studio` | 138 | 50 | 28 | 11,892 | 13 | 0 | `drop`:5, `drape`:1, `lathe`:3, `decal`:1 |
| `examples/b4_animated_harbor.studio` | 90 | 27 | 16 | 7,072 | 8 | 0 | `joint`:2, `catenary`:1 |
| `examples/challenge_1_orrery.studio` | 815 | 392 | 121 | 238,510 | 20 | 0 | `sdf`:1, `joint`:12, `lathe`:16, `decal`:3 |
| `examples/challenge_2_zen_pavilion.studio` | 1052 | 876 | 241 | 208,900 | 36 | 0 | `sdf`:10, `drop`:3, `drape`:3, `scatter`:2, `surface`:5, `lathe`:3, `extrude`:3, `decal`:2 |
| `examples/challenge_3_submersible.studio` | 1148 | 493 | 207 | 215,240 | 34 | 0 | `sdf`:4, `subd`:3, `scatter`:1, `joint`:4, `lathe`:8, `decal`:8, `catenary`:3 |
| `examples/challenge_4_conservatory.studio` | 924 | 2235 | 272 | 157,614 | 29 | 7 | `sdf`:6, `scatter`:3, `joint`:10, `surface`:9, `lathe`:6, `decal`:1 |
| `examples/challenge_5_grand_tourer.studio` | 955 | 475 | 186 | 144,290 | 28 | 1 | `subd_loft`:6, `joint`:8, `surface`:1, `lathe`:5, `decal`:1 |
| `examples/challenge_6_sunken_temple.studio` | 870 | 980 | 125 | 301,992 | 19 | 1 | `sdf`:5, `subd_loft`:2, `scatter`:2, `joint`:11, `surface`:1, `lathe`:8 |
| `examples/iron_cutout_ab.studio` | 87 | 11 | 7 | 160,816 | 4 | 0 | `cutout_mesh`:1 |
| `renders/img_spike_demo/scenes/ab_env_chromeball_hdr.studio` | 56 | 12 | 10 | 20,116 | 6 | 0 | primitives only |
| `renders/img_spike_demo/scenes/ab_env_procedural.studio` | 50 | 12 | 10 | 20,116 | 6 | 0 | primitives only |
| `renders/img_spike_demo/scenes/ab_matcap_pbr.studio` | 50 | 6 | 6 | 5,532 | 3 | 0 | `lathe`:1 |
| `renders/img_spike_demo/scenes/ab_matcap_raku.studio` | 50 | 6 | 6 | 5,532 | 3 | 0 | `lathe`:1 |
| `renders/img_spike_demo/scenes/ab_pbr_albedo_only.studio` | 47 | 8 | 6 | 2,390 | 3 | 0 | `decal`:1 |
| `renders/img_spike_demo/scenes/ab_pbr_full_4map.studio` | 57 | 8 | 6 | 2,390 | 3 | 0 | `decal`:1 |
| `renders/img_spike_demo/scenes/ab_relief_displaced_3d.studio` | 49 | 5 | 5 | 122,456 | 3 | 0 | `relief_mesh`:1 |
| `renders/img_spike_demo/scenes/ab_relief_flat.studio` | 49 | 5 | 5 | 4,378 | 3 | 0 | `decal`:1 |
| `renders/img_spike_demo/showcase.studio` | 388 | 126 | 48 | 156,010 | 17 | 0 | `relief_mesh`:1, `surface`:5, `lathe`:2, `decal`:4 |
| `renders/style_spike/airship/blockout.studio` | 444 | 326 | 134 | 116,540 | 15 | 0 | `lathe`:1, `extrude`:1 |
| `renders/style_spike/airship/final_bridge.studio` | 733 | 666 | 174 | 517,502 | 23 | 0 | `cutout_mesh`:1, `surface`:1, `lathe`:3, `extrude`:1, `decal`:1 |
| `renders/style_spike/blockout_pavilion.studio` | 76 | — | — | — | — | 0 | *Parse error (L10)* |
| `renders/style_spike/iron_3d_ab.studio` | 87 | 11 | 7 | 160,816 | 4 | 0 | `cutout_mesh`:1 |
| `renders/style_spike/luthier/final_luthier.studio` | 767 | 275 | 126 | 311,946 | 29 | 0 | `cutout_mesh`:2, `surface`:2, `lathe`:8, `extrude`:13, `decal`:1 |

### 3.1 Primitive & Operator Distribution

Notably, only **3/27 scenes** (`11.1%`) annotate backdrop/ground geometry with `bounds=0`, and only **2/27 scenes** (`7.4%`) use `drop` (8 total calls), leaving nearly all placement math to manual coordinates.

| Primitive / Statement | Total Source Statements (27 files) | Scenes Using Op | Share of Corpus |
| :--- | ---: | ---: | ---: |
| `box` | 694 | 27/27 | 100.0% |
| `cyl` | 320 | 18/27 | 66.7% |
| `ring` | 220 | 19/27 | 70.4% |
| `ball` | 172 | 18/27 | 66.7% |
| `beam` | 133 | 5/27 | 18.5% |
| `rod` | 92 | 14/27 | 51.9% |
| `lathe` | 72 | 18/27 | 66.7% |
| `tube` | 67 | 9/27 | 33.3% |
| `band` | 53 | 5/27 | 18.5% |
| `disc` | 51 | 7/27 | 25.9% |
| `joint` | 47 | 6/27 | 22.2% |
| `decal` | 27 | 14/27 | 51.9% |
| `sdf` | 27 | 6/27 | 22.2% |
| `surface` | 25 | 8/27 | 29.6% |
| `extrude` | 20 | 6/27 | 22.2% |
| `scatter` | 9 | 5/27 | 18.5% |
| `drop` | 8 | 2/27 | 7.4% |
| `subd_loft` | 8 | 2/27 | 7.4% |
| `sweep` | 7 | 2/27 | 7.4% |
| `cutout_mesh` | 6 | 5/27 | 18.5% |
| `catenary` | 5 | 3/27 | 11.1% |
| `subd` | 4 | 2/27 | 7.4% |
| `drape` | 4 | 2/27 | 7.4% |
| `relief_mesh` | 2 | 2/27 | 7.4% |
| `branch` | 1 | 1/27 | 3.7% |
| `loft` | 1 | 1/27 | 3.7% |

---

## 4. Release-Mode Compile & Spatial-Verification Latency Breakdown

All timings were measured in release mode (`spatial-studio check <scene> --json`, `n = 5` cold runs per scene, no cross-process mesh cache) on the tuned v2 binary, sorted by median total latency (`compile_ms + verify_ms`).

- **Aggregate (26 valid scenes):**
  - `compile_ms`: median **370.3 ms**, range **28.5–1788.8 ms** (**8/26 > 1.0 s**)
  - `ao_bake_ms`: median **126.1 ms**, max **748.0 ms** (dominant compile stage on 10/26 scenes)
  - `assets_ms`: median **86.4 ms**, max **969.6 ms** (dominant compile stage on 10/26 scenes)
  - `geom_ms`: median **38.1 ms**, max **654.9 ms** (dominant compile stage on 4/26 scenes; SDF marching cubes & high-res `cutout_mesh`)
  - `verify_ms`: median **148.32 ms**, range **3.97–601.61 ms** (**0/26 > 1.0 s** — 100% sub-second!)
  - `total_ms` (`compile + verify`): median **449.3 ms**, range **42.6–2110.2 ms** (**8/26 > 1.0 s**)
  - Deterministic budget caps triggered on **8/26 scenes** (**31 total pairs**), primarily ultra-dense `cutout_mesh` and `relief_mesh` surfaces (`res=240–260`, 50k–120k tris per mesh).

| Scene | Parts | Triangles | Parse+Eval (ms) | Assets (ms) | Geom (ms) | AO Bake (ms) | IR Ov. (ms) | Compile med / p95 (ms) | Verify med / p95 (ms) | Total med / p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `examples/airship_bridge/final_bridge.studio` | 666 | 517,502 | 2.1 | 718.1 | 335.2 | 352.2 | 30.4 | 1460.0 / 1542.8 | 601.61 / 650.21 | 2110.2 / 2161.4 |
| `examples/challenge_4_conservatory.studio` | 2235 | 157,614 | 2.4 | 52.7 | 111.5 | 263.4 | 1099.8 | 1541.9 / 1564.2 | 571.42 / 631.22 | 2106.9 / 2184.9 |
| `renders/img_spike_demo/showcase.studio` | 126 | 156,010 | 0.9 | 969.6 | 44.1 | 732.0 | 35.4 | 1788.8 / 1933.8 | 137.45 / 165.71 | 1920.3 / 2070.6 |
| `renders/style_spike/airship/final_bridge.studio` | 666 | 517,502 | 1.8 | 690.2 | 330.7 | 319.4 | 27.8 | 1356.1 / 1511.0 | 519.78 / 609.06 | 1904.7 / 2085.9 |
| `examples/challenge_2_zen_pavilion.studio` | 876 | 208,900 | 2.6 | 58.5 | 654.9 | 360.0 | 465.9 | 1510.0 / 1803.0 | 342.36 / 372.78 | 1826.8 / 2175.8 |
| `examples/challenge_6_sunken_temple.studio` | 980 | 301,992 | 2.2 | 77.1 | 238.9 | 296.9 | 428.5 | 1036.2 / 1107.9 | 475.22 / 496.53 | 1516.3 / 1604.5 |
| `renders/style_spike/luthier/final_luthier.studio` | 275 | 311,946 | 2.1 | 327.4 | 164.2 | 566.9 | 57.9 | 1116.6 / 1256.9 | 324.92 / 433.39 | 1410.2 / 1583.8 |
| `renders/img_spike_demo/scenes/ab_relief_displaced_3d.studio` | 5 | 122,456 | 0.2 | 286.3 | 23.9 | 748.0 | 2.5 | 1056.3 / 1104.4 | 116.04 / 123.65 | 1179.9 / 1211.7 |
| `examples/challenge_5_grand_tourer.studio` | 475 | 144,290 | 2.5 | 83.0 | 103.4 | 348.0 | 32.5 | 576.2 / 598.8 | 315.00 / 380.92 | 908.6 / 944.8 |
| `examples/challenge_3_submersible.studio` | 493 | 215,240 | 2.1 | 75.1 | 123.8 | 358.1 | 35.1 | 599.8 / 616.1 | 276.08 / 303.86 | 875.9 / 905.3 |
| `examples/challenge_1_orrery.studio` | 392 | 238,510 | 2.1 | 108.2 | 44.5 | 353.0 | 24.8 | 532.4 / 544.8 | 229.11 / 246.09 | 767.4 / 775.9 |
| `renders/style_spike/iron_3d_ab.studio` | 11 | 160,816 | 0.3 | 85.4 | 205.6 | 83.0 | 2.5 | 383.1 / 430.5 | 189.45 / 249.66 | 592.2 / 680.2 |
| `examples/iron_cutout_ab.studio` | 11 | 160,816 | 0.3 | 82.6 | 167.4 | 60.2 | 2.5 | 309.3 / 331.4 | 159.19 / 177.37 | 483.9 / 490.6 |
| `renders/img_spike_demo/scenes/ab_pbr_full_4map.studio` | 8 | 2,390 | 0.2 | 404.0 | 1.2 | 5.6 | 0.3 | 411.4 / 435.7 | 3.97 / 4.53 | 414.7 / 440.3 |
| `renders/style_spike/airship/blockout.studio` | 326 | 116,540 | 1.2 | 0.3 | 37.6 | 174.6 | 11.2 | 225.2 / 226.4 | 167.13 / 204.32 | 393.4 / 422.4 |
| `examples/airship_bridge/blockout.studio` | 326 | 116,540 | 1.0 | 0.3 | 38.6 | 169.3 | 12.6 | 220.6 / 260.3 | 165.36 / 189.51 | 384.2 / 449.8 |
| `renders/img_spike_demo/scenes/ab_matcap_raku.studio` | 6 | 5,532 | 0.2 | 326.2 | 8.1 | 21.9 | 0.4 | 357.6 / 366.1 | 4.32 / 4.59 | 362.0 / 369.9 |
| `renders/img_spike_demo/scenes/ab_env_chromeball_hdr.studio` | 12 | 20,116 | 0.2 | 213.5 | 3.9 | 56.8 | 0.5 | 274.8 / 298.8 | 17.24 / 18.92 | 292.1 / 316.3 |
| `renders/img_spike_demo/scenes/ab_pbr_albedo_only.studio` | 8 | 2,390 | 0.2 | 272.9 | 1.2 | 6.1 | 0.3 | 282.1 / 283.1 | 4.19 / 4.72 | 286.2 / 287.7 |
| `renders/img_spike_demo/scenes/ab_relief_flat.studio` | 5 | 4,378 | 0.2 | 254.1 | 0.5 | 13.3 | 0.2 | 268.1 / 284.9 | 6.62 / 7.00 | 274.8 / 291.6 |
| `renders/img_spike_demo/scenes/ab_matcap_pbr.studio` | 6 | 5,532 | 0.2 | 240.0 | 7.9 | 21.4 | 0.4 | 269.9 / 288.1 | 4.28 / 4.92 | 274.0 / 292.3 |
| `renders/img_spike_demo/scenes/ab_env_procedural.studio` | 12 | 20,116 | 0.2 | 87.4 | 3.9 | 55.7 | 0.5 | 148.2 / 156.6 | 18.02 / 19.48 | 167.0 / 174.4 |
| `examples/b2_courtyard_facade.studio` | 120 | 48,446 | 0.4 | 8.7 | 11.2 | 48.2 | 20.6 | 90.8 / 95.0 | 39.82 / 41.99 | 130.6 / 136.0 |
| `examples/b3_apothecary_workbench.studio` | 50 | 11,892 | 0.6 | 4.9 | 31.3 | 28.8 | 30.5 | 94.1 / 99.2 | 14.93 / 15.71 | 109.8 / 114.6 |
| `examples/b1_organic_sculpt.studio` | 8 | 12,736 | 0.4 | 0.4 | 35.6 | 51.2 | 0.9 | 88.3 / 90.7 | 10.35 / 13.12 | 99.8 / 101.4 |
| `examples/b4_animated_harbor.studio` | 27 | 7,072 | 0.3 | 0.3 | 5.6 | 21.1 | 1.3 | 28.5 / 30.9 | 14.80 / 17.10 | 42.6 / 48.0 |

### Key Performance Takeaway
The compile-time BVH spatial verifier is **not** what pushes heavy scenes past the 1-second interactive budget — `verify_ms` stays between **3.97 ms and 601.61 ms** across every real scene, even on a 517,502-triangle hero scene (`final_bridge.studio`). Instead, cold compile latency is driven by three non-verification costs:
1. **CPU vertex-AO raytracing (`ao_bake_ms`)**: **40.9–70.8%** of cold compile time on dense mesh scenes (**748.0 ms** on `ab_relief_displaced_3d.studio`, **732.0 ms** on `showcase.studio`, **566.9 ms** on `final_luthier.studio`). Skipping AO baking during `spatial-studio check` (which does not render pixels) immediately drops `compile_ms` under 1.0 s on **21/26 scenes** and total `compile + verify` under 1.0 s on **20/26 scenes** (cutting `ab_relief_displaced_3d.studio` from **1.18 s to ~0.43 s**, `final_luthier.studio` from **1.41 s to ~0.84 s**, and `showcase.studio` from **1.92 s to ~1.19 s**).
2. **Texture/image asset decoding (`assets_ms`)**: **49.2–54.2%** of cold compile time on texture-heavy scenes (**969.6 ms** on `showcase.studio`, **718.1 ms** on `final_bridge.studio`). Deferring PBR albedo/normal/roughness image decoding (retaining only geometry-driving `cutout_mesh`/`relief_mesh` masks) during geometry-only `check` runs cuts those scenes by another 0.7–0.9 s.
3. **Synchronous SDF/`cutout_mesh` meshing (`geom_ms`) & high-instance IR packing (`ir_overhead_ms`)**: **654.9 ms** (`43.4%`) on `challenge_2_zen_pavilion.studio` (10 SDFs) and **1099.8 ms** (`71.3%`) on 2,235-part `challenge_4_conservatory.studio`.

---

## 5. Manual Defect Audit: True Geometric Defects vs. False-Positive Taxonomy

We manually cross-checked top flagged findings against exact `.studio` source coordinates and `spatial-studio query` bounding boxes across the hero scenes.

### 5.1 Confirmed True Geometric Defects (Missed by Scene Authors / Agents)

| Scene | Source Lines | Flagged Parts | Kind | Measured Metric | Root Cause Verified in Source |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `challenge_2_zen_pavilion.studio` | L966–987 | `tobiishi_stone:1,3..7/extrude:1` vs `courtyard_ground/box:2` | `floating` | **37.50 mm** | `at 0 0.075 0 rx=90 { extrude ... 0.075 }` centers extrusion thickness at `y = 0.075 ± 0.0375`; stepping stones hover 37.5 mm above `y = 0`. |
| `b3_apothecary_workbench.studio` | L69–70 | `brass_lantern:1/ring:1` vs `brass_lantern:1/cyl:3` | `floating` | **26.50 mm** | Horizontal torus ring placed at `y = 0.285 ± 0.006` above lantern cap top `y = 0.2525`. |
| `b3_apothecary_workbench.studio` | L102–104 | `box:7`, `box:8` vs `box:6` | `overlap` | **17.50 mm** | Spice rack shelves (`min_z = -0.32`) clip halfway through the back board (`max_z = -0.3025`). |
| `b4_animated_harbor.studio` | L62–63 | `harbor_boat:1/box:3` vs `harbor_boat:1/rod:1` | `floating` | **29.00 mm** | Canvas sail (`x in [0.051, 0.069]`) floats 29 mm sideways off the mast (`x in [-0.022, 0.022]`). |
| `b2_courtyard_facade.studio` | L110 | `courtyard_facade:1/decal:1` vs `arch_bay:1/box:2` | `floating` | **50.00 mm** | Ceramic street plaque at `z = 0.29` floats 50 mm in front of the stone pier face (`z = 0.24`). |
| `b2_courtyard_facade.studio` | L76–82 | `arch_bay:1/box:5` vs `arch_bay:1/box:3` | `floating` | **69.02 mm** | Lowest arch voussoirs (`y ≈ 2.63`) leave a 69 mm gap above the pier capital (`y = 2.41`). |
| `b2_courtyard_facade.studio` | L121–126 | `catenary:1`, `ball:3`, `ball:5` | `floating` | **617.65–3090.00 mm** | Festoon catenary wire ends at `z = 0.35` in mid-air (110 mm in front of facade) and bulbs hang 15 mm detached below the wire. |
| `airship_bridge/final_bridge.studio` | L280–282 | `binnacle_compass:1/cyl:3` vs `cyl:2` | `near_miss_gap` | **2.50 mm** | Entire upper binnacle pedestal (`min_y = 0.130`) hovers 2.5 mm above its stepped base (`max_y = 0.1275`). |
| `airship_bridge/final_bridge.studio` | L395–402 | `chart_table:1/cyl:1..4`, `box:47` | `near_miss_gap` *(source-verified)* | **2.0–2.5 mm** | Brass chart weights (`min_y = 0.028`) and parallel rolling ruler (`min_y = 0.0285`) hover 2.0–2.5 mm above the parchment backing (`max_y = 0.026`). |
| `luthier/final_luthier.studio` | L433–440, L542 | `violin_cradle:1/extrude:1..2` vs `violin_body_core/extrude:1` | `overlap` | **32.00–52.94 mm** | Tilted unfinished violin body penetrates deeply through both oak cradle uprights (`52.94 mm` on `extrude:1`, `32.00 mm` on `extrude:2`). |
| `luthier/final_luthier.studio` | L576 | `luthier_chisel:4/lathe:1` vs `joiners_workbench:1/surface:1` | `overlap` | **17.35 mm** | Rightmost chisel handle clips 17.35 mm into the benchtop cloth drape. |
| `luthier/final_luthier.studio` | L517–528 | `joiners_workbench:1/box:30` vs `box:22` | `floating` | **18.50 mm** | Lower tonewood plank shelf (`1.56 × 0.48 m`) sits floating inside the stretcher frame without touching any of the 4 stretchers. |
| `luthier/final_luthier.studio` | L690–691 | `alpine_window_and_room:1/tube:1` vs `box:14` | `floating` | **12.61 mm** | Forged-iron casement latch handle floats 12.61 mm off the center window stile. |
| `luthier/final_luthier.studio` | L619–652 | `upper_shelf:1/box:1`, `cutout_mesh:2`, `blueprint_poster:1/box:1` vs `box:2` | `floating` / `near_miss` | **4.00–8.18 mm** | Wall shelf (`5.00 mm`), iron bracket (`8.18 mm`), and poster backing (`4.00 mm`) sit 4–8.2 mm off the back plaster wall (`z = -0.815`). |
| `luthier/final_luthier.studio` | L550–557 | `smoothing_plane:1`, `brass_calipers:1`, `shaving_ribbon:2` vs `box:1` | `near_miss_gap` | **1.50–2.50 mm** | Workbench hand tools (`2.00 mm`, `1.50 mm`) and shaving ribbon (`2.50 mm`) hover above the benchtop (`y = 0.860`). |

### 5.2 Empirical False-Positive & Intentional-Design Taxonomy

Inspecting high-count scenes revealed **7 recurring categories** of non-defect findings that explain >85% of raw alerts:

| Category | Representative Scenes | Observed Mechanism | v2 Verifier Mitigation | Remaining / Wave-1 Architectural Need |
| :--- | :--- | :--- | :--- | :--- |
| **1. Unmarked distant backdrops (`bounds=0` omitted)** | `final_bridge` (`surface:1`, `y = -3.15 m`), `final_luthier` (`box:20`, `y = -0.55 m` + 4 mountain `extrude`s) | Only 3/27 scenes used `bounds=0`; exterior backdrops below `y = 0` stole `scene_min_y` and ungrounded entire interiors. | **Solved for interiors:** Canonical `y = 0` floor anchoring eliminated 100% of interior floor ungrounding (`final_bridge` floaters `8 → 1`). | Compiler lint warning for distant emissive/backdrop geometry lacking `bounds=0`; explicit `backdrop` role tag. |
| **2. Anti-z-fighting `decal` offsets (2–5 mm)** | `b3_apothecary_workbench` (2.0 mm), `challenge_5` (4.0 mm), `challenge_2` (5.0 mm) | Authors deliberately offset 2D `decal` quads 2–5 mm from host surfaces to avoid z-fighting. | **Solved:** 5.5 mm decal contact bonding eliminated all intentional sticker gaps while still catching `b2`'s 50 mm detached plaque. | Wave-1 `decal` / `attach` surface-offset semantics so the compiler applies normal bias automatically. |
| **3. Procedural `scatter` embeddings** | `b2_courtyard_facade`, `challenge_2`, `challenge_3`, `challenge_4`, `challenge_6` | `scatter` embeds pebbles, ferns, and sea anemones into host terrain (`-407` overlap pairs across corpus). | **Solved:** `ignore_scatter_overlaps = true` by default (toggled off with `--check-internal`). | None needed (clean default). |
| **4. Recursive botanical / organic clusters** | `challenge_4_conservatory` (`hero_specimen`: >5,000 frond overlaps), `challenge_2` (`bonsai_maple_tree`: 372), `challenge_6` (`coral_fan_cluster`: ~240), `showcase` (109) | Recursive sub-`def`s (`frond:1` vs `frond:2`, `maple_branch` pads) have distinct direct parent paths, bypassing direct-parent filtering. | Kept visible in v2 (cannot blindly ignore top-level assemblies without hiding real workbench bugs like `final_luthier`'s violin cradle). | Wave-1 assembly-level metadata tag (e.g., `group foliage allow_self_overlap=1` or `organic=1`). |
| **5. Cutaway interiors inside closed `subd_loft`/`subd` shells** | `challenge_5_grand_tourer` (`subd_loft:1` enclosing `v12_engine` & `fuel_tank`, 220–260 mm), `challenge_3_submersible` (`hull/subd:1` enclosing `cockpit/lathe:1`, 1,120 mm) | Authors build exterior car/sub shells with `cap=1` (closed solid) and place cutaway interiors inside the solid volume; interior sub-assemblies also sit detached from the plinth when suspension/mounts leave small gaps. | Accurately diagnosed as geometric solid containment; early-exit crossing bonds improved dense-mesh connectivity. | Wave-1 true hollow `shell thickness=...` modifier / `cutaway` volume semantics + `port`/`attach` mounting frames. |
| **6. Architectural mortise / beam-joint embeds** | `final_bridge` (`window_bay_lower` adjacent frames, girders/ribs), `iron_cutout_ab` (curb/pier 100 mm & iron grille 10.5 mm embeds) | Root-level beams/piers intentionally embed 10–155 mm into adjoining beams/curbs for watertight corners. | Preserved at default `tol_mm = 1.0` so accidental structural clips remain visible; configurable via `--tol-mm`. | Wave-1 explicit `joint` / `port` / `mortise` connection declarations so declared joints suppress overlap errors automatically. |
| **7. Intentional floating/dynamic/fluid objects** | `challenge_6` (`manta_ray` swimming 417 mm above temple arch), `challenge_1` (5 decorative orbital rings), `b3` (liquid cylinder 2.7–3.2 mm inside glass bottle) | Swimming creatures, decorative rings, and inner fluid volumes have no physical support contact by design. | Correctly flagged geometrically; clearly separable via semantics. | Wave-1 `floating=1` / `fluid` / `free` role annotation to suppress gravity-grounding checks explicitly. |

---

## 6. v1 → v2 Empirical Tuning Results (All 26 Valid Scenes)

Summary of v1 (initial baseline) vs. v2 (tuned with canonical `y = 0` grounding, 5.5 mm `decal` hover tolerance, `scatter` overlap filtering, early-exit dense-mesh contact edges, overlap-centroid containment, O(1) world-axis SAT, parallel deterministic BVH build, and balanced per-kind truncation quotas):

- **Corpus-wide impact:**
  - Total overlaps: **9,655 → 9,248** (`-407` scatter noise removed, while coplanar-face check caught +2 to +4 real equal-height overlaps on `final_bridge`, `challenge_5`, and `showcase`).
  - Total floating findings: **308 → 285** (`-23` false-positive backdrop/contact-drop floaters eliminated; `final_bridge` dropped **8 → 1**, `final_luthier` dropped **17 → 12** while converting fake 5 m sky-panel floaters into exact 1.5–18.5 mm local workbench/wall findings).
  - Median `verify_ms`: **165.74 ms → 148.32 ms** (`final_bridge` dropped **708.65 → 601.61 ms**; `blockout` dropped **228.74 → 165.36 ms**; `challenge_2` dropped **405.10 → 342.36 ms**; `challenge_1` dropped **295.44 → 229.11 ms**).
  - **Determinism:** **26/26 valid scenes** produced 100% identical findings across all 5 cold runs in both v1 and v2.

| Scene | v1 Overlaps | v2 Overlaps | v1 Floating | v2 Floating | v1 Near-Miss | v2 Near-Miss | v1 Verify med (ms) | v2 Verify med (ms) | Budget Capped Pairs (v2) | Deterministic (5/5) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `examples/airship_bridge/blockout.studio` | 388 | 388 | 0 | 0 | 1 | 1 | 228.74 | 165.36 | 0 | Yes |
| `examples/airship_bridge/final_bridge.studio` | 368 | 372 | 8 | 1 | 0 | 1 | 708.65 | 601.61 | 5 | Yes |
| `examples/b1_organic_sculpt.studio` | 3 | 3 | 0 | 0 | 0 | 0 | 13.49 | 10.35 | 0 | Yes |
| `examples/b2_courtyard_facade.studio` | 62 | 32 | 5 | 5 | 0 | 0 | 46.70 | 39.82 | 0 | Yes |
| `examples/b3_apothecary_workbench.studio` | 20 | 20 | 1 | 1 | 4 | 2 | 15.18 | 14.93 | 0 | Yes |
| `examples/b4_animated_harbor.studio` | 16 | 16 | 1 | 1 | 0 | 0 | 16.35 | 14.80 | 0 | Yes |
| `examples/challenge_1_orrery.studio` | 95 | 95 | 5 | 5 | 6 | 6 | 295.44 | 229.11 | 1 | Yes |
| `examples/challenge_2_zen_pavilion.studio` | 638 | 573 | 17 | 15 | 21 | 47 | 405.10 | 342.36 | 11 | Yes |
| `examples/challenge_3_submersible.studio` | 183 | 136 | 76 | 75 | 1 | 1 | 315.43 | 276.08 | 0 | Yes |
| `examples/challenge_4_conservatory.studio` | 5991 | 5743 | 83 | 82 | 16 | 16 | 402.12 | 571.42 | 0 | Yes |
| `examples/challenge_5_grand_tourer.studio` | 172 | 174 | 27 | 27 | 3 | 2 | 328.42 | 315.00 | 0 | Yes |
| `examples/challenge_6_sunken_temple.studio` | 616 | 587 | 48 | 48 | 39 | 39 | 445.46 | 475.22 | 0 | Yes |
| `examples/iron_cutout_ab.studio` | 13 | 13 | 0 | 0 | 0 | 0 | 189.43 | 159.19 | 0 | Yes |
| `renders/img_spike_demo/scenes/ab_env_chromeball_hdr.studio` | 2 | 2 | 4 | 4 | 0 | 0 | 14.69 | 17.24 | 0 | Yes |
| `renders/img_spike_demo/scenes/ab_env_procedural.studio` | 2 | 2 | 4 | 4 | 0 | 0 | 16.27 | 18.02 | 0 | Yes |
| `renders/img_spike_demo/scenes/ab_matcap_pbr.studio` | 1 | 1 | 0 | 0 | 0 | 0 | 2.26 | 4.28 | 0 | Yes |
| `renders/img_spike_demo/scenes/ab_matcap_raku.studio` | 1 | 1 | 0 | 0 | 0 | 0 | 2.66 | 4.32 | 0 | Yes |
| `renders/img_spike_demo/scenes/ab_pbr_albedo_only.studio` | 14 | 14 | 0 | 0 | 0 | 0 | 3.39 | 4.19 | 0 | Yes |
| `renders/img_spike_demo/scenes/ab_pbr_full_4map.studio` | 14 | 14 | 0 | 0 | 0 | 0 | 3.26 | 3.97 | 0 | Yes |
| `renders/img_spike_demo/scenes/ab_relief_displaced_3d.studio` | 6 | 6 | 0 | 0 | 0 | 0 | 98.06 | 116.04 | 3 | Yes |
| `renders/img_spike_demo/scenes/ab_relief_flat.studio` | 4 | 4 | 0 | 0 | 0 | 0 | 3.42 | 6.62 | 1 | Yes |
| `renders/img_spike_demo/showcase.studio` | 218 | 220 | 4 | 4 | 0 | 0 | 142.05 | 137.45 | 3 | Yes |
| `renders/style_spike/airship/blockout.studio` | 388 | 388 | 0 | 0 | 1 | 1 | 191.90 | 167.13 | 0 | Yes |
| `renders/style_spike/airship/final_bridge.studio` | 368 | 372 | 8 | 1 | 0 | 1 | 659.64 | 519.78 | 5 | Yes |
| `renders/style_spike/iron_3d_ab.studio` | 13 | 13 | 0 | 0 | 0 | 0 | 195.24 | 189.45 | 0 | Yes |
| `renders/style_spike/luthier/final_luthier.studio` | 59 | 59 | 17 | 12 | 0 | 4 | 301.50 | 324.92 | 2 | Yes |

---

## 7. Verification & Regression Test Results

1. **Rust Workspace Suite (`cargo test --workspace --exclude studio-py`):** **13 passed, 0 failed**
   - `studio-export`: 1 passed (`test_glb_usda_and_html_exports`)
   - `studio-geom`: 4 passed (`cutout_mesh_diagonal_ring_is_watertight_and_smooth`, `verify::tests::test_flush_boxes_zero_crossings`, `verify::tests::test_dense_sphere_wall_penetration_depth`, `verify::tests::test_bvh_min_distance_exact`)
   - `studio-ir`: 8 passed (all 6 existing integration tests + `test_spatial_verifier_flush_overlap_floating_and_determinism` + `test_spatial_verifier_unmarked_backdrop_decal_and_balanced_quotas`)
2. **Python Test Suite (`uv run --extra dev --extra web pytest`):** **16 passed, 0 failed**
   - `tests/test_image_gen.py`: 4 passed
   - `tests/test_server.py`: 4 passed
   - `tests/test_studio.py`: 8 passed
3. **Existing `.studio` Compatibility:** Zero modifications made to `studio-lang` grammar or any `.studio` scene file; all 26 valid scenes compile and verify deterministically.

---

## 8. Architectural Implications for Wave 1 (`STUDIO_V2_SPEC.md` Input)

The Phase-0 empirical data yields **five concrete design priorities** for Wave 1:

1. **Make `seat` / `port` / `attach` First-Class to Eliminate 90% of Manual-Coordinate Bugs:**
   Only 2/27 scenes used `drop`, and almost every real defect we uncovered (`tobiishi_stone` 37.5 mm offset, `brass_lantern/ring` 26.5 mm, `harbor_boat/sail` 29 mm, `final_bridge/binnacle_compass` 2.5 mm, `final_luthier` shelf/bracket/poster/tools 1.5–18.5 mm, `b2` plaque 50 mm & voussoirs 69 mm) stems from manual `y`/`z` arithmetic errors on centered primitives (`extrude`, `box`, `cyl`, `ring`). Declarative `seat on=...`, `flush_to`, and named `port`/`attach` frames directly prevent this entire defect class by construction — and give the verifier explicit intent graphs so declared joints are never misclassified as overlap errors!
2. **Decouple Geometry-Only `check` / `query` Compiles from CPU Vertex-AO Baking & Render-Only Texture Decoding:**
   `ao_bake_ms` and `assets_ms` together account for the dominant cold-compile stage on **20/26 scenes** (up to **748.0 ms** AO bake on `ab_relief_displaced_3d.studio` and **969.6 ms** asset decoding on `showcase.studio`). Adding a `SceneCompiler` geometry-only mode (`skip_ao_bake = true`, deferring non-heightmap image textures) for `spatial-studio check` / `query` / `measure` will drop cold `check` latency well under **1.0 s** across nearly the entire corpus without changing a single triangle!
3. **Add Semantic Role Annotations (`allow_self_overlap`, `floating=1`, `backdrop`/`bounds=0` Lint):**
   Explicit opt-in metadata on recursive botanical groups (`foliage`/`coral`), swimming/suspended actors (`manta_ray`, orbital rings), and exterior sky/mountain backdrops will push verifier precision from exploratory diagnostics to a clean zero-false-positive CI gate for agent self-correction loops.
4. **Support True Hollow Shells (`shell thickness=...`) for Cutaway Vehicles & Vessels:**
   Both `challenge_3_submersible` and `challenge_5_grand_tourer` place detailed interiors inside closed `cap=1` `subd`/`subd_loft` outer hulls, triggering 170+ containment overlaps. A native `shell` / hollow-offset primitive (or explicit `interior_of` volume relationship) resolves both cutaway rendering artifacts and verifier false positives.
5. **Expose `world.verify(...)` in `studio-py` and Feed Top Balanced Findings Directly into Agent Loop:**
   With `verify_ms` at **3.97–601.61 ms**, 100% determinism, balanced per-kind quotas, and ready-to-use `view(cuts=...)` strings in every finding, agents can run `check()` after every blockout/refinement edit and automatically slice & inspect only the exact 3D coordinates of detected overlaps and floaters instead of guessing camera angles.
