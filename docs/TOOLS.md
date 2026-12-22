# Spatial Studio tools and rendering

For `.studio` syntax and examples, see the [language reference](LANGUAGE.md).
The commands below use the Rust `spatial-studio` binary.
For the Python package, see [setup and examples](../README.md).

## Command line

Use `--screen NAME` to select a scene and `--time T` to evaluate it at `T` seconds.
Run `spatial-studio <command> --help` for all options.

- `spatial-studio check <file.studio> [--screen NAME] [--time T] [--tol-mm 1.0] [--gap-mm 5.0] [--check-internal] [--max-findings 200] [--raw] [--strict] [--full-compile] [--json]`
  - The default geometry check skips vertex ambient occlusion and material texture compilation. Use `--full-compile` to validate `tex` blocks too.
  - Text output groups findings by path pair and includes compiler and rig warnings. Use `--raw` for individual findings or `--json` for the full report including `budget_capped_pairs`.
  - A successful check exits `0` even with findings. `--strict` returns a failure for overlaps or floating parts.
- `spatial-studio render <file.studio> -o out.png [--screen NAME] [--time T] [--width W --height H] [--mode lit|clay|wire|albedo|rough|normal|ao|curv|depth] [--pass final|albedo|normal|direct|shadow|indirect] [--camera NAME|"ex ey ez tx ty tz [fov]"] [--az DEG --el DEG] [--ortho] [--no-bloom] [--pathtrace --spp 16 --bounces 5 --clamp 12.0 --no-denoise] [--verify] [--verify-json report.json]`
  - `--camera` selects a named camera or accepts six or seven numbers for an ad hoc perspective camera.
    Passing `--az`, `--el`, or `--ortho` frames `world.bounds` from its center at `1.45 ×` its bounding diagonal (`45°` FOV).
- `spatial-studio sheet <file.studio> -o sheet.png [--screen NAME] [--size 1024] [--mode lit] [--focus GROUP_PREFIX] [--no-bloom] [--time T]` — 2×2 turnaround contact sheet framed on `world.bounds` (or tightly on `--focus <group>`).
- `spatial-studio pathtrace <file.studio> -o pt.png [--screen NAME] [--width 512 --height 512] [--spp 16 --bounces 5] [--clamp 12.0] [--no-denoise] [--camera NAME|"ex ey ez tx ty tz [fov]"] [--pass final] [--time T]`
- `spatial-studio query <file.studio> [--screen NAME] [--path PATTERN] [--time T]` — Exact BVH spatial measurement and bounds report.
- `spatial-studio export <file.studio> -o <out.glb|out.usda|out.html> [--screen NAME] [--time T]`

## Python inspection and verification

Use these methods on a `StudioSession`. Set `workdir` to the scene directory for relative asset paths.

- `view(cuts=...)` clips the raster image and `query(pick=...)` raycasts. Exposed interior backfaces have a matte finish.
  - Signed strings: `cuts=["+x=0.0", "-z=-0.5"]` or `cuts=["x>0.0", "z<-0.5"]`.
  - Signed dict: `cuts={"+x": 0.0, "-z": -0.5}` or `cuts={"min": [...], "max": [...]}`.
  - Clear/reset: `cuts=[]` or `cuts="reset"`.
- **Named Cameras & Render Controls (`view`):** Select a scene's named camera via `view(camera="hero")`, disable raster bloom with `no_bloom=True`, and control path-tracer firefly clamping and denoising via `view(mode="pathtrace", clamp=8.0, no_denoise=True, no_bloom=True)`.
- **Path Queries (`query(path=...)` / `view(path=...)`):** Exact prefixes (`"hull/cockpit"`), single-segment globs (`"panel/*"`), recursive globs (`"**/knob"`), and bare segment names (`"cockpit"`).
- `session.query(kind="verify").stats["verify"]` and `session.engine.query_verify()` return counts (`overlaps`, `floating`, `near_miss_gaps`, `parts_checked`, `budget_capped_pairs`), path-pair `grouped` summaries and `findings`.
  `build`, `add` and `edit` include a one-line summary of overlaps, floating parts and near misses.
- Each finding includes `kind` (`overlap | floating | near_miss_gap`), `severity`, `part_a`, `part_b`, `metric_mm`, 3D contact `point`, and a ready-to-use `suggested_cut` spec for `view(cuts=...)`.

## Render passes

Choose a pass with `--pass` on `render` or `pathtrace`, `pass_name=` on `StudioSession.view`, or the `pass` key in a `view` tool call.
Both raster and path-traced renders support these outputs.

- `final` (default): full tonemapped PBR or `response`-styled image (plus ink outlines if configured).
- `albedo`: demodulated base surface reflectance (unlit).
- `normal`: world-space surface normals encoded to RGB.
- `direct`: direct sun + local/`rig` illumination contribution.
- `shadow`: direct shadow visibility factor.
- `indirect`: ambient/IBL + multi-bounce indirect illumination contribution.

## Rendering and compilation notes

### Materials and geometry

- External images resolve against the source file directory or configured `base_dir`. Image caching uses content hashes.
- The compiler emits type-checked WGSL for procedural `mat` expressions in `evalMaterial`, inlines helper functions and guards `pow` against NaNs. Material errors identify the material and source line.
- Material literals can live in `GpuMatParams` uniform buffers so edits can reuse the shader. Parameterized materials share `MaterialIr` and shader code for a given template and evaluated arguments.
- The rasterizer applies `alpha_cut` in the main and shadow passes and flips backface normals for thin cards. Transmission above `0.01` takes the transmissive shading path. The path tracer skips cutout surfaces on primary, bounce and shadow rays, with a limit of 16 skips.
- Raster vertex deformation adjusts normals and shadows without remeshing on the CPU. The path tracer runs a [deformation prepass](../crates/studio-pathtrace/src/deform.wgsl) before tracing against the updated geometry.

### Lighting and response

- Subject-relative rigs use five clearance rays against the environment BVH. After pulling a light inside a wall, the rig adjusts power to preserve subject irradiance. The reference irradiance at `ev=0` is `1.5`.
- For point lights, `r = clamp(distance / range, 0, 1)` and attenuation is `(1 - r²)² / (0.15 + 4r²)`. At the source this is about `6.67`.
- Raster and path-traced images use fixed exposure and AgX-inspired tone mapping. Emissive surfaces contribute indirect lighting in path tracing. In raster renders use an explicit light to illuminate nearby surfaces. `--no-bloom` disables the glow around highlights.
- Stylized responses combine albedo with quantized lighting. Sobel filters detect depth and normal edges for ink. Pattern frequencies in cycles per pixel are `0.045 × hatch_scale` for hatching and `0.055 × hatch_scale` for stippling.

### Scene evaluation

- `let` can bind an unplaced `PartValue` or the `InstValue` returned by placement. A loop can collect instances in a `HandleList`. Port normals use the inverse transpose of the transform. Gram-Schmidt orthogonalization restores a right-handed basis after reflections and nonuniform scaling.
- Joints create pivot nodes in `world.nodes`. Attachment follows the transform hierarchy while paths and material overrides follow lexical scope.
- `seat` and `project` use the target's local BVH. `span` and tangent-aligned `along` use discrete rotation-minimizing frames. `surface` parses its expressions once before sampling the grid. SDFs use Surface Nets, `drape` uses XPBD cloth simulation against scene geometry, and `scatter` caches Poisson-disk placements.
- `world.bounds` controls framing. `world.all_bounds` includes objects excluded from framing so the clip planes can still enclose them. The sun shadow view uses the bounds of the `shadow_focus` path prefix, falling back to `world.bounds`.
- The spatial verifier traverses pairs of mesh BVHs. Check `budget_capped_pairs` for pairs that reached the triangle comparison budget.

## Animated glTF and OpenUSD export

Both `.glb` and `.usda` export geometry evaluated at `--time` and include sampled joint rotations.
Derived joint angles can freeze, lights can lose their moving parent, and general time-dependent placements and procedural materials can lose motion.
See the [animation report](ANIMATION.md#what-survived-export) for examples and file checks.

- **glTF 2.0 (`.glb`):**
  - Preserves the real `TransformNode` parent-child hierarchy via glTF `nodes[].children` and local transforms (with `extras.instance_path` on mesh nodes).
  - Samples animated/articulated `joint` nodes deterministically across the timeline and emits valid glTF 2.0 `animations` (`channels` + `samplers` targeting node `rotation` with quaternion hemisphere continuity).
  - Emits `KHR_lights_punctual` (`directional` sun + `point` local/`rig` lights) and finite PBR materials (including `KHR_materials_emissive_strength` when emissive exceeds `1.0`).
- **OpenUSD (`.usda`):**
  - Emits nested `def Xform` prim hierarchies mirroring `world.nodes` with geometry meshes placed under their parent transform nodes.
  - Emits deterministic `xformOp:rotateXYZ.timeSamples` (cardinal axes) or `xformOp:orient.timeSamples` (arbitrary axes) on articulated joint Xforms.
  - Emits `UsdLux` `DistantLight` and `SphereLight` prims for sun and local/`rig` lights, plus `UsdPreviewSurface` materials.
