# Implementation Plan: Tier 4 Hardening, High-Ceiling Authoring Upgrades & Round 2 Showcase

## Objective

Execute Tier 4 improvements to `spatial_studio` (`https://github.com/pedrovhb/spatial_studio`) driven directly by the Round 2 sub-agent authoring challenges (Challenges 4–6), while maintaining 100% backwards compatibility with all existing `.studio` benchmarks (`b1..b4`) and Round 1–2 challenge scenes (`challenge_1..6`):

1. **Part A (P0) — Engine, Geometry & Shader Correctness Hardening:** Fix all five real bugs discovered by the Round 2 authors (`make_shell`/`make_shell_split` internal fin extrusion, `make_ball` inward winding/inverted ellipsoid normals, `mat` RGB `emit` WGSL panic & missing line-numbered type errors, WGSL `pow(0.0, y)` NaN full-frame blackout, and `studio-pathtrace` single-submit 60 s watchdog blackout + missing 2D `tex` sampling).
2. **Part B (P1) — High-Ceiling Modeling, Animation & Performance Upgrades:**
   - **Section-Cut Pochè / Interior Shading:** Eliminate hollow-shell radial stippling when slicing solids with `cuts=` by shading cut-exposed interior backfaces with a clean dark architectural/technical pochè tone and crisp edge highlight.
   - **`subd_loft` Open-Shell Thickness & Longitudinal Edge Creases:** Add optional `thickness=`, `back_mat=`, and longitudinal vertex-column `crease_cols=` on `subd_loft` for single-block lined shells and automotive character lines.
   - **GPU Vertex-Shader `deform`:** Allow `mat` blocks to declare lightweight WGSL vertex displacement (`deform = vec3(...)` or `deform_x`/`deform_y`/`deform_z`) driven by local coordinates and `t` so living creatures (manta ray wing-flapping) and kelp/banners animate smoothly at **0 CPU mesh rebuilds** and **0 cache misses**.
   - **Cached Static `scatter` Placements Across `time`:** Memoize deterministic `scatter` transform lists by `(target_hash, params, exclude_hash)` in `SceneCompiler` so warm 4D time steps on heavy scattered scenes drop from `~1.2 s` toward `<100 ms`.
   - **Profiled / Flat Tapered `tube` (`aspect=`/`roll=`):** Add optional elliptical/ribbon cross-section aspect ratio (`aspect=0.25`) to `tube` for botanical kelp blades, fronds, fins, and flat chrome trim strips.
3. **Part C (P2) — Ergonomics, Parser & Diagnostics Polish:**
   - `arc_text ... flip=1` (counter-clockwise upright lower-hemisphere dial text).
   - `surface ... flip=1` (explicit front/`back_mat` normal swap without rewriting `u`/`v` expressions).
   - Multi-line statement & `fn` continuation (`\` line continuation and balanced `(...)` across newlines) in `studio-lang/src/parser.rs`.
   - Arity-specific diagnostics inside `sdf` blocks (e.g., `cyl` 5-arg vs. `cone` 6-arg hint) and line-numbered errors on one-line and block `mat` definitions.
4. **Part D — Re-Verify, Re-Render Showcase Highlights & Push Challenges 4–6 + Tier 4 to GitHub:**
   - Add targeted Rust & Python regression tests for every bug fix and Tier 4 feature.
   - Re-render key views of Challenges 4–6 showing the fixed Barchetta windscreen, conservatory glass vault, path-traced textured plaque, and clean cutaway pochè.
   - Update `docs/LANGUAGE.md`, `README.md`, `python/spatial_studio/tools.py` (`SYSTEM_PROMPT`), rebuild release CLI & PyO3 wheel, run all Rust + Python + server + 6-challenge regressions, and push to `main`.

---

## Approach & Methodology

### Phase 1: P0 Geometry, WGSL & Path-Tracer Bug Fixes

1. **Fix `make_ball` Outward Triangle Winding (`crates/studio-geom/src/primitives.rs`):**
   - In `make_ball`, triangles currently use `[a, d, b]` and `[a, c, d]`, which wind inward for `unit = (sin(phi)*cos(theta), cos(phi), sin(phi)*sin(theta))`. Because `studio.wgsl` flips normals on backfaces (`select(-i.normal, i.normal, front)`), every flattened ellipsoid got inverted normals (`ny ≈ -1`) and inward AO rays.
   - Flip triangle indices to `[a, b, d]` and `[a, d, c]` and add a unit test asserting positive signed volume and `dot(tri_normal, vertex_normal) > 0` for both unit spheres and flattened ellipsoids (`rx=0.25, ry=0.01, rz=0.25`).

2. **Fix `make_shell` & `make_shell_split` Boundary-Edge Detection (`crates/studio-geom/src/primitives.rs`):**
   - Replace raw vertex-index edge counting `(u32, u32)` with **quantized 3D position keys** (`([i64; 3], [i64; 3])` at `1e-5 m` grid precision) so meshes that already passed through `.with_split_normals(...)` (like `surface`) only extrude rim walls along true geometric outer boundaries—eliminating the diagonal interior fin lattice completely.

3. **RGB `emit` Support & Strict Line-Numbered `mat` Type Checking (`crates/studio-lang/src/wgsl.rs`, `crates/studio-ir/src/compiler.rs`, `crates/studio-render/src/studio.wgsl`):**
   - Extend `PbrEval` in `studio.wgsl` with `emit_color: vec3f` and `emit_has_color: f32`:
     - Scalar `emit = <f32>` sets `out.emit = max(0.0, <expr>); out.emit_has_color = 0.0;` (retaining `pbr.color * pbr.emit` for 100% backwards compatibility).
     - Color/vector `emit = <vec3>` (e.g., `emit = #32ecff * pulse` or `emit = sample(dial, u, v) * 0.2`) or explicit `emit_color = <vec3>` sets `out.emit_color = max(vec3f(0.0), <expr>); out.emit_has_color = 1.0;` (adding `pbr.emit_color` directly without mutating albedo).
   - Enforce `WgslType::F32` / `WgslType::Vec3` checks in `studio-ir/src/compiler.rs` on every `mat` channel (including one-line `mat` shorthand) and attach `in mat '<name>' line <N>` to all material compile errors so invalid shaders fail cleanly at CPU compile time rather than panicking `wgpu`/Naga.

4. **WGSL NaN-Safe `pow` & Post-Processing Sanitization (`crates/studio-lang/src/wgsl.rs`, `crates/studio-render/src/studio.wgsl`):**
   - Change `BinOp::Pow` and `pow(a, b)` emission in `wgsl.rs` from `pow(max(0.0, a), b)` to `pow(max(1e-6, a), b)`.
   - Guard all internal `pow(...)` calls in `studio.wgsl` (`fresnel`, `clearcoat`, `sss`, `fGlass`) with `max(1e-6, ...)` and sanitize `fsMain` / `fsFinish` RGB output (`select(vec3f(0.0), c, c == c)`) before bloom and AgX tonemapping so a NaN can never black out a frame.

5. **Progressive Batched Compute Path Tracer + 2D `tex` Sampling (`crates/studio-pathtrace/src/lib.rs`, `crates/studio-pathtrace/src/pathtrace.wgsl`, `crates/studio-geom/src/bvh.rs`, `crates/studio-ir/src/query.rs`):**
   - Store per-vertex UVs (`uv0, uv1, uv2`) on `BvhTri` / `GpuPtTri` and `primary_tex` index (`i32` / `-1` if none) on `GpuPtMat`.
   - Upload the scene's 2D `tex` array (`texture_2d_array<f32>` + `sampler`, or a 1×1 white fallback layer when empty) into `PathTracer`'s bind group so path-traced plaques, gauges, and star charts sample crisp procedural textures using barycentric interpolated UVs.
   - Split path-tracing into **progressive batches** (e.g. `batch_spp = 2` samples per compute submit, passing `sample_offset` and `batch_spp` in `GpuPtParams`, accumulating into `accum_buf` across submits and polling `device.poll(Maintain::Wait)` between batches). This prevents 60 s `llvmpipe` compute watchdog timeouts, eliminates silent black frames, and keeps Vulkan command buffers clean for subsequent raster `view()` calls.

---

### Phase 2: P1 High-Ceiling Modeling, Animation & Caching Upgrades

1. **Clean Section-Cut Pochè Shading (`crates/studio-render/src/studio.wgsl`):**
   - Detect when any section cut plane is active (`any(frame.cutLights.xyz < vec3f(1e5)) || any(frame.cutMin.xyz > vec3f(-1e5))`). When a fragment is `!front` (interior backface exposed by a section cut) on an opaque (`trans <= 0.01`) material, shade it with a clean dark architectural pochè surface (`mix(pbr.color * 0.28, vec3f(0.11, 0.13, 0.17), 0.65)`) plus gentle flat cut-interior lighting instead of inverted glossy reflection/fan stippling.

2. **`subd_loft` Longitudinal Edge Creases & Open-Shell Thickness (`crates/studio-geom/src/subd.rs`, `crates/studio-ir/src/compiler.rs`):**
   - Add optional `crease_cols=i0,i1,...` (and `crease_weight=2.0`) on `subd_loft` to crease longitudinal vertex strips across consecutive rings (enabling sharp automotive beltline/shoulder character lines).
   - Add optional `thickness=<val>` and `back_mat=<mat>` on `subd_loft` (especially useful with `cap=0` open shells), running our fixed `make_shell` / `make_shell_split` on the subdivided mesh.

3. **GPU Vertex-Shader `deform` (`crates/studio-lang/src/wgsl.rs`, `crates/studio-ir/src/compiler.rs`, `crates/studio-ir/src/lib.rs`, `crates/studio-render/src/lib.rs`, `crates/studio-render/src/studio.wgsl`):**
   - Support optional `deform = vec3(...)` or `deform_x = ...` / `deform_y = ...` / `deform_z = ...` inside `mat { ... }` blocks (expressions using local `x, y, z, u, v, t`, `const`, and `fn` helpers).
   - Emit a separate `evalDeform(mat_id, in_local, in_uv) -> vec3f` switch function in `studio.wgsl` called inside `vsMain`, `castSunShadow`, and `castLocalShadow` (shifting `v.pos` in local space before `instWorld`, with finite-difference tangent/normal adjustment or clean local transform) so organic flapping/undulation runs 100% on GPU with **0 CPU mesh rebuilds** and **0 cache misses**.

4. **Memoize Static `scatter` Placements Across `time` (`crates/studio-ir/src/compiler.rs`):**
   - Cache computed `scatter` placement transforms `Vec<(Vec3, Quat, f32)>` in `SceneCompiler` keyed by a `blake3` hash of `(target mesh/instance transforms, scatter kwargs, exclude AABBs, occluder AABBs)`. When `time` changes without moving the scatter target/excluders/occluders, reuse the cached placement list immediately instead of rebuilding the scatter BVH and re-casting occlusion rays.

5. **Elliptical / Ribbon Tapered `tube` (`aspect=`/`roll=`) (`crates/studio-geom/src/primitives.rs`, `crates/studio-ir/src/compiler.rs`):**
   - Add optional `aspect=<val>` (default `1.0`; e.g., `0.25` for flat kelp blades, ribbons, fins, and trim moldings) and `roll=<deg>` (cross-section roll around tangent) on `tube`. Default `aspect=1.0, roll=0.0` preserves existing cache keys identically.

---

### Phase 3: P2 Parser, Canvas & Diagnostic Ergonomics

1. **`arc_text ... flip=1` (`crates/studio-canvas2d/src/lib.rs`):**
   - Add optional `flip=1` kwarg on `arc_text` to orient lower-hemisphere circular dial characters upright (rotating glyphs by `ang_deg - 90` and reversing character sweep order so text reads left-to-right along the bottom arc).
2. **`surface ... flip=1` (`crates/studio-ir/src/compiler.rs`):**
   - Add optional `flip=1` kwarg on `surface` to flip winding and vertex normals before `make_shell` / `make_shell_split`, letting authors swap front/`back_mat` with one flag instead of rewriting `u`/`v` formulas.
3. **Multiline Statement & `fn` Continuation (`crates/studio-lang/src/parser.rs`):**
   - Support trailing `\` line continuation AND automatic continuation when parentheses `(...)` remain unclosed across newlines (including inside `fn name(...) = (...)`, `tube`, `surface`, and `subd_loft ring`).
4. **Arity-Specific `sdf` Diagnostics (`crates/studio-ir/src/compiler.rs`):**
   - Replace fallthrough `unknown sdf op 'cyl'` with clear arity hints (e.g., `sdf 'cyl' expects 5 args (cx cy cz r h); use 'cone cx cy cz r_bot r_top h' for tapered cylinders`).

---

### Phase 4: Verification, Documentation, Showcase Refresh & Git Push

1. **Rust & Python Tests:**
   - Add `test_tier4_fixes_and_upgrades` in `crates/studio-ir/tests/integration.rs` and `crates/studio-geom` unit tests covering:
     - `make_ball` outward winding & positive signed volume on flattened ellipsoids (`0.25, 0.01, 0.25`).
     - `make_shell_split` boundary-only rim count on split-normal surfaces (verifying interior edges generate zero extra fins!).
     - RGB `emit = #32ecff` and scalar `emit = 1.5` WGSL generation + compile-time type error with line number on invalid `mat` assignments.
     - NaN-safe `pow(0.0, 2.4)` in WGSL.
     - `subd_loft` `crease_cols=` & `thickness=`/`back_mat=`, `tube` `aspect=`, `surface flip=1`, `arc_text flip=1`, multiline `fn`/`tube`, and cached static `scatter` warm speedups.
   - Add `test_tier4_rendering_pathtrace_and_deform` in `tests/test_studio.py` verifying:
     - Flattened `ball` normal diagnostic (`ny > 0` on top face, no washout).
     - RGB `emit` material renders cleanly without `wgpu` panic.
     - `pow(0.0, 2.4)` shader renders non-black frame cleanly.
     - GPU vertex `deform_y` animates visibly between `t=0` and `t=1` with `0` mesh cache misses.
     - Progressive batched `pathtrace` with `2D tex` material renders crisp non-uniform textured pixels and allows subsequent raster `view()` calls without crashing!
2. **All 6 Challenge-Scene + 4 Benchmark + Server Regressions:**
   - Re-verify `b1..b4` and `challenge_1..6` compile & render cleanly with `0` warm cache misses, measuring the warm `compile_ms` speedup on Challenge 4 (`scatter` caching).
   - Re-render and visually inspect `challenge_5/closeup.png`, `challenge_5/cutaway.png`, `challenge_4/hero.png`, and `challenge_4/pathtrace.png` to confirm the fixes visually!
3. **Docs & Git Push:**
   - Update `docs/LANGUAGE.md`, `README.md`, and `python/spatial_studio/tools.py` (`SYSTEM_PROMPT`).
   - Rebuild release `studio-cli` and PyO3 wheel (`maturin develop --release`).
   - Commit and push Tier 4 upgrades + Challenges 4–6 (`examples/challenge_{4,5,6}_*.studio`) to `https://github.com/pedrovhb/spatial_studio` (`main`).

---

## Verification & Controls

- **Zero Regressions:** All existing tests (`6` Rust + `11` Python/Server) plus new Tier 4 Rust & Python tests must pass 100%.
- **Visual Controls:** Side-by-side visual confirmation via `view_file` that:
  1. Barchetta windscreen (`challenge_5/closeup.png`) and conservatory glass vault (`challenge_4/hero.png`) show smooth crystal glass with **zero** diagonal fin lattice.
  2. Barchetta cutaway (`challenge_5/cutaway.png`) shows clean pochè interior shading on sliced solids with no radial fan stippling.
  3. Conservatory path trace (`challenge_4/pathtrace.png`) runs cleanly at `spp=12..16` with legible textured brass plaque & hygrometer dial, followed by a clean raster `view()` call in the same session.
- **Performance Control:** Challenge 4 warm `view(time=0.5)` `compile_ms` drops dramatically from `1,239.5 ms` via static `scatter` caching while keeping `0` warm mesh cache misses across all 6 challenge scenes.

---

## Deliverables

- **Rust Engine Fixes & Tier 4 Upgrades:** `crates/studio-geom/src/{primitives.rs, subd.rs, bvh.rs}`, `crates/studio-lang/src/{parser.rs, wgsl.rs}`, `crates/studio-canvas2d/src/lib.rs`, `crates/studio-ir/src/{lib.rs, compiler.rs, query.rs}`, `crates/studio-render/src/{lib.rs, studio.wgsl}`, `crates/studio-pathtrace/src/{lib.rs, pathtrace.wgsl}`.
- **Docs, Prompt & Tests:** Updated `docs/LANGUAGE.md`, `README.md`, `python/spatial_studio/tools.py`, `crates/studio-ir/tests/integration.rs`, `tests/test_studio.py`.
- **Verified Round 2 Showcase Scenes Committed to Repo:** `examples/challenge_4_conservatory.studio`, `examples/challenge_5_grand_tourer.studio`, `examples/challenge_6_sunken_temple.studio` + refreshed renders.
