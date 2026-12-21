# Round 3 feedback: `tidepool` ("Low Tide")

Scene: `examples/r3_tidepool.studio`.
Images: `renders/r3/tidepool/`:
`hero.png` (path-traced), `hero_raster.png` (same camera, rasterizer), `sheet.png`, `overview_pt.png`,
`closeup_octopus_pt.png`, `closeup_nudibranchs_pt.png`, `closeup_anemones_pt.png`,
`seam_arms_intersecting_clay.png` / `seam_arms_sdf_roots_clay.png` (water removed, before/after the arm-root fix described below),
`field_guide_toon.png` (`response toon`), `hero_clay.png`, `anim/` (6 raster frames over 5 s).
All images are from the final file except the two `seam_*` clay frames, which come from scratch copies with the water sheet removed.

## Scene

A macro view into a rocky tide pool about 55 cm across:
an octopus half out of a crevice with six visible curling arms and two rows of suckers per arm,
four anemones, three purple urchins, two nudibranchs (rhinophores, gill plumes),
a hermit crab in a helical shell, limpets, barnacle clusters, a mussel bed,
coralline and algal crusts in the rock material, floating kelp, and a rippled water sheet.

- 681 lines, 1668 parts, about 400k triangles, 24 materials, 6 scenes (5 cameras plus a toon variant) sharing one `def tidepool`.
- Compile about 2.7 s; raster frame 0.1 to 1.3 s; path trace 1408x992 at 64 spp took 32 to 90 s depending on what else was on the shared GPU.
- Features used:
  SDF smooth CSG (`smin`, `sdiff`, nested `displace fbm`, `mirror`);
  `sweep` driven by top-level `fn` curves; `tube` with per-point radius; `lathe`; `surface` with `thickness`;
  `radial`, `for`, `rand`;
  part templates with `let` + `place`; `project()` + `attach` for every rock-surface placement (barnacles and mussels with a height predicate; anemones, nudibranchs and the crab mated to the surface normal); a custom `port`;
  `scatter` on the SDF rock;
  layered `mat` (`base`, `layer` masks, `grime`), `sss`/`trans`/`coat`, local-space and world-space procedural patterns, mat `deform_*`;
  `rig` (sun key, fill, rim); `verify`; `timeline` with `t` in geometry expressions; one `joint` (the hermit crab's claw); `response toon` in a variant scene; multiple `scene` screens.
- Not used: `span`, `seat`, `subd`/`subd_loft`, `tex`. See "Language design" for why joints did not fit the soft bodies.

## What worked well

- **`fn` + `sweep` is a real creature-rigging tool.**
  A tentacle is one closed-form centreline (straight run, then a tightening spiral) shared by the tube and by the sucker placement loop, so suckers stay glued to the arm as `curl` changes:

  ```studio
  fn rho(u) = (1 - u) ** 1.5
  fn psi(u, c) = c * u ** 2.5
  fn tl_x(u, L, c) = L * (1 - rho(u) * cos(psi(u, c)))
  fn tl_z(u, L, c, s) = s * L * rho(u) * sin(psi(u, c))
  ```

  Because the same functions are callable from `sweep` expressions and from `let` inside `for`, the arm also follows an analytic pool floor (`fn floor_y(x, z)`).
- **`t` works in geometry expressions**, not only in materials and joint angles.
  `let c = curl + 45 * sin(t * 60 + ph)` inside the `def` re-meshes the sweep per frame, and `--time` / `play` just work.
  This is not in `LANGUAGE.md` and is the most useful thing I found.
- **`project()` + `attach` onto an SDF** is exact and fast.
  110 candidate barnacle sites and 46 mussels are raycast onto the displaced rock and normal-aligned, with a plain `if f.p.y > WL + 0.012` keeping only the barnacle sites above the waterline.
- **`attach <def>(args).<port> to <projected frame>` settles creatures on a slope.**
  The nudibranchs and anemones first sat at an analytic floor height and sank into the uphill side; one line each fixed it:

  ```studio
  let n1 = project((-0.030, 0.2, 0.118), on=basin, dir=(0, -1, 0))
  let nb1 = attach nudibranch(len=0.050).bottom to n1 spin=28
  ```

  The call-with-parentheses form of a def (`nudibranch(len=0.050, body=nudi_white)`) is not in `LANGUAGE.md`; I found it by guessing.
- **Def arguments flow everywhere**: material names as def parameters (`tent=anemone_green`, `body=nudi_white`) worked first try.
- **One `def` for the world, several `scene`s for cameras** is a clean way to get close-ups without duplicating content.
- **`check --json`** was good enough to bucket 160 findings by group pair with ten lines of Python and find the three real collisions.
- Iteration speed: raster frames in well under a second meant about thirty look-and-fix cycles in under 20 minutes.
- SDF surface nets at `res=150` with two nested `displace fbm` levels gave a convincing rock with no visible faceting, and smooth-union seams inside one `sdf` block are clean.
- **`for`, `let`, `fn` calls and `t` all work inside `sdf` blocks**, which rescued the octopus.
  The arms started as `sweep` meshes pushed into the head (`seam_arms_intersecting_clay.png`).
  I then added the first 22% of each arm to the body SDF as a chain of capsules sampled from the same centreline `fn`s, and started each sweep where the chain ends:

  ```studio
  for k 6 {
    let ua = ROOT_U * k / 6
    let ub = ROOT_U * (k + 1) / 6
    capsule (arm_wx(ua, ...) - OX) (arm_wy(ua, ...) - BY) (arm_wz(ua, ...) - OZ) \
            (arm_wx(ub, ...) - OX) (arm_wy(ub, ...) - BY) (arm_wz(ub, ...) - OZ) (arm_r(ub, 0.011) * 1.04)
  }
  ```

  `smin 0.016` then produces a webbed skirt between the arm bases (`seam_arms_sdf_roots_clay.png`), and it animates with the arms.
  What remains is a faint ring where each sweep takes over from its capsule chain.

## Friction and issues

Ranked by how much each cost or how badly it affects the picture.

1. **Path tracer: direct light does not pass through a transmissive surface.**
   `evalDirectNEE` shadow rays treat the water sheet as opaque, so everything under `trans=0.96` water gets no sun/rig light; only emissive surfaces and bounce light show.
   First PT render of the pool was near-black under water while the raster was bright.
   Workaround: five `light` point sources placed 8 mm under the sheet. That gives low raking shadows and no caustics, and the "sun" look stops at the waterline.
   Any pond, aquarium, bottle or window scene will hit this. Transparent shadow rays (attenuate by `color`/`trans`, skip Fresnel) would fix most of it.

2. **Raster and path trace disagree strongly on water.**
   Raster: `trans` is alpha blending with a Fresnel opacity boost; no refraction, a milky veil over everything below, and with `coat=1` on a rippled sheet a field of speckle highlights.
   Path trace: real refraction, so the pool floor shifts and objects hidden behind the near rim in raster become visible in PT (compare `hero_raster.png` and `hero.png`: both nudibranchs are behind the lip in raster).
   Camera framing therefore cannot be tuned in raster for a PT final. There is also no depth tint/absorption in either backend; a thin sheet has constant tint regardless of water depth.

3. **Path tracer ignores `deform` / `deform_x|y|z`.**
   The kelp material sways the fronds on the GPU; raster moves them several centimetres, PT renders them at rest. The doc says deformation has "matching deformed sun/local shadows" but not that PT skips it.

4. **Positional arguments split on whitespace, so expressions need parens or no spaces.**
   ```studio
   sdf octo_skin res=64 OX floor_y(OX, OZ) + 0.034 OZ { ... }
   // Compile error: in 'octopus' line 3: expected 0 or 3 position coordinates, got 5
   ```
   `sweep`, `ball`, `at`, `rod`, `ring`, `disc`, `surface` all behave the same; `key=expr` too (`radial n start=k * 7`).
   I had to rewrite about forty statements. The error names a count, not the cause; "argument 2 looks like a split expression; wrap it in (...)" would have saved the diagnosis.
   Also `f.p.x` works as an `at` coordinate but not as a primitive coordinate:
   ```studio
   let f = project((0.2,1,0.2), on=g, dir=(0,-1,0))
   at (f.p.x) (f.p.y) (f.p.z) { ball m 0 0.02 0 0.02 }   // ok
   ball m (f.p.x) (f.p.y) (f.p.z) 0.02                   // Expression error: unsupported field access '.x'
   let q = f.p
   ball m (q.x) (q.y) (q.z) 0.02                         // ok
   ```

5. **No SDF primitive for a tapered or curved limb, and `sweep`/`tube` cannot join an `sdf` block.**
   `sdf m { smin 0.02 { ball ...; tube ... } }` gives `unknown sdf op 'tube'`.
   The workaround above (capsule chains for the roots, sweep for the rest) works, but it means stating every arm's parameters twice: once in the `tentacle` call and once as literals in the body `sdf`, because an `sdf` block cannot call a `def` and there is no list/tuple to hold a parameter table.
   Whole arms in the SDF would need `res` above 300 to resolve 1 mm tips. Suckers are separate balls for the same reason. This is the main limit on organic quality.

6. **`light` radius is an attenuation range, not an emitter size.**
   `light #fff0d8 -0.10 -0.034 0.03 0.02 0.05` lit nothing and reported nothing. I had to read `rig.rs` (`A(r) = max(0, 1 - r^2)^2 / (0.15 + 4 r^2)`, `r = dist / radius`). The doc line gives only the argument order.

7. **`sdf` `box` does not take the documented `[round]`.**
   ```studio
   sdf rock { box 0 -0.12 0 0.86 0.25 0.70 0.05 }
   // Compile error: in 'main' line 9: sdf box expects 6 arguments (x y z sx sy sz), got 7
   ```

8. **Error line numbers are relative to the enclosing `def`/`scene`** for compile errors (`in 'octopus' line 3`) and file-relative for syntax errors (`Syntax error at line 95`). In a 600-line file the block-relative number means counting by hand.

9. **`fbm` range is undocumented.** It is 0..1; I assumed -1..1, wrote `fbm(...) * 0.5 + 0.5` everywhere, and every mask saturated (the whole pool floor turned pink coralline). Same question for `noise`, `ridged`, `voronoi().dist/.edge/.cell`: ranges and feature size per unit frequency are not stated, and `noise(x*260)` gave centimetre blobs where I expected sub-millimetre grain.

10. **`check` with no `--screen` picks a scene other than the first declared.** With `main, overview, octopus_closeup, nudibranch_macro, anemone_garden` it checked `anemone_garden`.

11. **Bump detail is much weaker in PT than raster.** The rock's `bump = fine * 0.6` reads as granular stone in raster and as smooth putty in PT (bump plus the bilateral denoiser). I moved the detail into albedo to compensate. The denoiser also smears thin features (urchin spines, gill filaments) at 32 to 64 spp; a `--no-denoise` flag would help judge this.

12. **Material locals `x, y, z` for scattered/attached instances.** Radial ribs written as `sin(atan2(z, x) * 14)` render as radial on limpets but produced moire at raster resolution; there is no derivative-aware filtering, so any stripe pattern above roughly 20 cycles across a small object aliases.

13. **Rig `ev` and `ambient` defaults wash out a small scene.** `key ev=1.25`, `ambient 0.45`, `sky ... 0.55` produced a near-white frame. I ended at `ev=0.9`, `ambient 0.05`, sky ambient `0.09`. A note on what `ev=0` means in rendered grey would help.

14. **`response toon` ink floods bump-mapped surfaces.**
    Every material with a `bump` pattern (octopus spots, limpets, barnacles, urchin tests) turns into solid ink blobs in `field_guide_toon.png`, because the normal-discontinuity detector sees the bumped normal. Ink should probably use the geometric normal.

15. **Diagnostic modes and the water sheet.** `--mode clay` and `--pass albedo` draw a transmissive surface as opaque, so nothing under the water can be inspected; I made a scratch copy of the file without the sheet to look at the octopus seams. `--mode wire` on the close-up showed a clay-like image with no visible wire lines at this mesh density (I did not investigate further).

16. **`check ... | head` panics** with `failed printing to stdout: Broken pipe (os error 32)` and a Rust backtrace note. Harmless, noisy.

17. **Literal `port` declarations are documented but rejected.**
    ```studio
    def hermit_crab {
      port rest = (0.008, 0, 0) n=(0, -1, 0) t=(1, 0, 0)
    }
    // Compile error: in 'hermit_crab' line 2: port 'rest': expected frame reference or project(...),
    // got '(0.008, 0, 0) n=(0, -1, 0) t=(1, 0, 0)'
    ```
    `LANGUAGE.md` section 4 shows exactly this form (`port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)`).
    Workaround: place a 4 mm "sole" disc under the crab and export `port rest = sole.bottom`.

18. **A composite def's derived `bottom` port is not its resting face.**
    `attach hermit_crab.bottom to cf` laid the crab on its side, floating 7 to 11 mm. For the lathe-based anemone and the SDF nudibranch the derived `bottom` was right. I could not tell from the doc how a def's canonical ports are derived (bounding box of all parts, or the first part?), which is why the crab needed its own port.

19. **Changing one arm means editing two places that must agree.** In the final pass I re-handed and shortened two arms; each change had to be made in the `tentacle` call and in twelve literal capsule arguments inside the body `sdf`. A mismatch would compile and silently detach the root from the arm. This is the practical cost of finding 5.

## Language design feedback

- **Curves should be values.** The tentacle centreline exists only as four `fn`s that I re-evaluate by hand in the sweep and in the sucker loop, including a hand-derived inward normal. What I wanted:

  ```studio
  let spine = curve(u => (tl_x(u, len, c), floor_y(...), tl_z(u, len, c, side)))
  sweep octo_skin 56 along=spine r=arm_r(u, r0)
  for i suckers { attach sucker.bottom to spine.frame((i + 0.6) / suckers) spin=... }
  ```

  A `curve` with `.frame(u)` returning a port frame (tangent, normal, binormal) would make "things along a path" a v2 `attach` problem. `span` already knows how to build a member between two frames; this is the same idea with a parameter.
- **Joints do not fit soft bodies.** A `joint` chain per arm would need 10+ nested blocks per arm and gives segmented bending. Geometry-level `t` did the job better, but it is undocumented, costs a full re-mesh (about 500 mesh-cache misses per frame here), and such animation cannot survive glTF/USD export, which samples joint rotations only. Worth documenting the trade.
- **SDF as a first-class part combiner.** Proposed: allow `sweep`/`tube`/`lathe` inside `sdf` as distance sources (a swept round cone is a cheap SDF), and a `round_cone ax ay az bx by bz r1 r2` primitive. Then `smin` could fuse arms into a mantle and suckers into arms.
- **Scatter needs predicates.** `scatter` has `slope_max` and `exclude`, but no way to say "only above y = WL" or "only where this mask is > 0.5". I replaced scatter with a `for` + `project` + `if` loop for barnacles and mussels. Proposed: `scatter rock count=110 where=(p.y > WL + 0.012 && n.y > 0.4) { ... }`, with `p`, `n` bound per sample, plus per-sample `i` and `rand` inside the body for variation.
- **Clustered scatter.** Mussels and barnacles grow in colonies. I hand-rolled polar jitter around a centre. A `cluster=` option (N children around each Poisson site) would cover it.
- **Verify needs an "intended fusion" annotation.** 149 overlaps remain and nearly all are deliberate (table under "Unfinished / known flaws"). `ignore_same_parent = 1` appears to cover immediate siblings only: parts of two `bc` instances inside the same `group barnacles` (42 findings), or `octopus/sdf` against `octopus/tentacle/sweep` (52), still report. Proposed: `group octopus fuse=1 { ... }` or `verify { allow octopus/** <-> octopus/** ; allow anemones/** <-> rockwork/** max_mm=15 }`.
- **Water deserves a primitive or a material preset.** Proposed `base water` with absorption per metre and a documented statement of what each backend does with it; and for raster, at least a screen-space refraction offset so framing matches PT.
- **Template vs placed is easy to trip on.** `let g = box ...` then `project(..., on=g)` fails with "target 'g' matched no placed geometry", which is correct per the doc but reads as a path problem. The message could say "g is an unplaced template; use `place`".
- **Undocumented but working**: `attach cone(r=0.05).bottom to f` and `let cp = cone r=0.05` (def call with arguments as a template), `at f.p { ... }` with a vector position, material names as def parameters.

## Scaling notes

- Organisation held up: constants and `fn`s, materials, creature `def`s, one world `def`, then scenes. Parametric creature defs (`tentacle`, `anemone n open`, `urchin r spines sl`, `nudibranch len body trim`) made population cheap.
- Compile time grew from 0.5 s (680 parts) to 2.7 s (1668 parts). At 1655 parts `--json` reported `ir_overhead_ms` 1920 of `compile_ms` 2160 against `geom_ms` 238, so the cost is per-instance bookkeeping, not meshing; most of the added parts are barnacle and sucker instances.
- Every animated frame pays the full compile, so `play` for 6 frames is about 15 s before rendering.
- Verify output at this size is only usable through `--json` plus a script. The text form prints the first 25.
- Debugging placement was mostly by rendering; `--mode clay` and `--pass albedo` were the useful views. Albedo pass shows the water sheet as opaque, which hides everything under it.
- Analytic `floor_y` and the real carved floor diverge wherever a second carve overlaps (the front-right lobe), which left the crab floating 10 to 15 mm, and a point height does nothing about slope. Everything else on the floor now uses `project` (with `attach` for normal alignment, or `at f.p` for the urchins, which stay upright); only the octopus still uses the closed form, because a sweep needs a height per `u`. A `project`-style lookup usable inside `sweep` expressions (`height(basin, x, z)`) would remove the last analytic stand-in.

## Unfinished / known flaws

- Octopus: a faint ring shows where each arm's sweep takes over from its SDF root; the skin is a simple mottle; only six arms are modelled (the other two are implied inside the crevice).
- Underwater lighting is a point-light workaround: shadows rake sideways, there are no caustics, and the wet-rock band just above the waterline does not read.
- Kelp is a flat ribbon floating at the surface and sits in different places in raster and PT (finding 3).
- Mussels are a lumpy pile: each is attached to the rock normal independently and they interpenetrate.
- Raster hero has a milky water veil and hides the nudibranchs behind the rim (finding 2).
- Limpet, barnacle and hermit-shell stripe patterns alias in raster.
- Urchin spines and anemone feet penetrate the rock by a few millimetres by design; `check` reports these as errors.
- Water ripples are geometric (90x70 grid) and too gentle to read in the hero.
- `check --screen main`: 149 overlaps, 0 floating, 0 near-miss gaps (one pair hit the narrow-phase budget cap). By group pair on `main`, with the deepest penetration:

  | count | pair | max mm | status |
  |---|---|---|---|
  | 52 | octopus SDF / tentacle sweeps and suckers | 15.4 | intended (arm roots fused into the body) |
  | 42 | barnacle / barnacle | 5.5 | intended (cluster packing, neighbouring clusters) |
  | 34 | urchin spines / rock | 2.2 | intended contact |
  | 4 | tentacle / tentacle | 10.2 | one remaining crossing (arms 1 and 2) plus root contact; the other crossings were removed in a last pass by re-handing two arms, shortening them and lifting their tips |
  | 12 | mussel / rock | 7.5 | bedded by `offset` |
  | 2 | tentacle / urchin spine | 2.2 | spine tips touch an arm |
  | 2 | tentacle / rock | 1.5 | contact |
  | 1 | octopus SDF / rock | 35.9 | intended: the mantle is inside the crevice wall |
  | 1 | barnacle / rock | 5.7 | contact |
  | 1 | crab body / crab claw | 1.9 | joint root |

  Earlier in the session the same bucketing exposed collisions that I fixed: an arm through an anemone, a nudibranch and an urchin, and (after switching to `project` + `attach`) 21 anemone, nudibranch and crab penetrations of the sloping floor.
- The glTF export of `main` succeeds (11 MB); I did not open it or check its animation channels.
