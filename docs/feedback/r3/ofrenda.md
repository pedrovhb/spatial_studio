# Round 3 feedback — `ofrenda` (Día de Muertos altar at night)

Scene: `examples/r3_ofrenda.studio`. Renders: `renders/r3/ofrenda/`.
Written in one session, learning the language from `docs/LANGUAGE.md`, a few greps of the examples, and the compiler/shader source where noted.

## Scene

A three-tier home altar against a blue plaster wall:
embroidered valances on every tier, an XPBD-draped serape runner cascading down the middle,
a marigold arch with leaf sprigs, three swaying strings of papel picado, a punched-tin sunburst on the wall,
31 candles and votives (26 carrying real point lights), nine sugar skulls, pan de muerto, a fruit bowl, a mezcal bottle,
a copal burner with smoke, three framed silhouette portraits, two clay catrinas, four vases of marigolds,
and a petal path with loose flower heads over a tiled floor.

- About 1150 lines, 6350 parts, 469k triangles, 56 materials, 8 canvases, 5 screens (`main`, `detail`, `path`, `cel`, `print`).
- Compile about 1.5 s, raster 0.6–2 s wall time per frame, path trace 30–58 s at 1024x736 / 32 spp (two runs, GPU shared).
- Features used: `tex` canvases, layered materials (`base`, `extends`, `grime`/`wear`/`dust`), `alpha_cut`, `deform_z`, `sss`, `trans`,
  `def` with parameters, `let` part templates + `place`, `port`, `attach` with `offset`, `paint a -> b`, `sdf`, `lathe`, `sweep`,
  `surface` with `thickness`/`back_mat`, `drape`, `drop`, `scatter` x5, `decal`, `cutout_mesh`, `joint` + `timeline`,
  lights inside `def`s, `rig` (world frame), `response toon` and `response posterize`, `verify`, `--pass direct`.
- Not used: `seat`, `span`, `project`, `relief_mesh`, external images.

Which look suits it: the default PBR screen is the one that reads as "night, candlelight" and is the hero.
`response toon` (`cel`) is the better stylized fit: it keeps the saturated flat colour of the papel picado and embroidery, and the ink line gives the skulls and flags a painted-retablo quality.
`response posterize` (`print`) is the most graphic image, a two-ink linocut, but it collapses the palette to red and yellow so the marigolds stop reading as orange.
Both stylized modes drop the emissive flames (issue 9).

## Reports on the four requested areas

**Scatter.** Five uses: 1500 flower heads and 420 leaves on a `sweep` tube (`align=normal slope_max=180`), 2000 petals on a path strip, and two masked scatters over the whole floor.
It is fast (the whole scene compiles in 1.5 s) and deterministic, and the body being an ordinary block (`if i % 4 < 0.5 { A } else { B }`) is the right design.
Limits I hit: `count` is clamped to 2000 silently; there is no include region or density function, so a localized scatter means sampling the whole target and rejecting in the body with the undocumented `sx_pos`/`sz_pos`; children are only yawed, so flat petals look like confetti until tilted by hand with `rand(i)`; no weighted child choice.

**Cloth.** `drape` gave a believable runner over three steps on the first call and `drop` seated a skull on it.
The solver cuts across convex collider edges: `check` reports the cloth 61 mm inside the middle tier's front corner, and wood or anything lying on the edge shows through as triangular shards.
Grid size is clamped to 48 and steps to 120 without a message, and a finer grid (three shorter cloths at 1.8 cm cells) did not remove the shards, so resolution is not the cause.
I hid it with a flat serape underlay whose stripes are keyed on world x so they line up with the simulated cloth.
The valances are `surface` sheets with sine folds, which was more controllable than cloth for a hanging hem.

**2D canvas / decals.** The strongest part of the language for this subject.
The sugar-skull face is one 256 px canvas planar-projected in the material (`sample_clamp(skull_face, x/0.20+0.5, 0.47-y/0.215)` masked by local `z`) and it landed on the SDF skull at the first attempt.
The embroidery band tiles along the valances, the portraits are `decal`s, and the same canvas system feeds alpha-cut and `cutout_mesh`.
Friction: draw commands split on whitespace (issue 6), `poly` wants `x,y` pairs while every other command takes separate numbers, there is no erase op, and `decal` only does flat quads so curved surfaces need the hand-written projection above.

**Cutout workflows.** Both work from a procedural canvas.
Alpha-cut card: draw a mask (white paper, black holes), `alpha = sample(mask, u, v).r`, `alpha_cut = 0.5` on a `surface`; cut-outs cast correct shadows in raster.
True geometry: `clear #000000 alpha=0`, draw opaque shapes, `cutout_mesh mat tex x y z w h thick`; the tin sunburst came out with clean bevelled edges and the canvas colours as lacquer.
The split matters because the path tracer ignores `alpha_cut` (issue 2): the papel picado are solid rectangles in `pathtrace.png` while the `cutout_mesh` sunburst is correct.
`cutout_mesh` is heavy (about 64k triangles for one 66 cm ornament at `res=224`), so it does not replace alpha-cut for 36 flags.

## What worked well

- **Speed.** 6000+ parts compile in about 1.5 s. I rendered roughly 40 frames in the session.
- **`mat ... extends`** for colour variants (9 picado mats, 4 wax mats) overriding `color`/`alpha` only, including redefining a parent `let`.
- **`paint a -> b { ... }`** to recolour a def instance (red/purple/orange candles from one `Candle` def).
- **`attach part.bottom to group.port offset=(...)`** worked across a `group` boundary with no ceremony and reported clean contact in `verify`.
- **`joint ... angle=<expr of t>`** wrapped around a def gave swaying picado strings in three lines each.
- **`rig` in world frame** replaced a hand-placed moon light and stayed aimed at the altar group.
- **Lights inside `def`s**, so a candle owns its light, and a hard error `at most 32 local lights per view` instead of silent truncation.
- **`alpha_cut` and `trans` combine**, which is how the smoke ended up as torn translucent wisps.
- **Verify output** with instance paths was easy to bucket by pair and act on: 239 overlaps / 8 floating / 328 near-miss on the first full run, 8 / 0 / 53 at the end, every remaining overlap being the cloth.

## Friction and issues (most severe first)

1. **`light` "radius" is the cutoff range, not the emitter size.** The reference only says `light #hex x y z radius [power]`. I read it as a bulb radius and wrote `0.03`; every candle then lit nothing beyond 3 cm, and raising power sixfold changed nothing. The answer was in `common.wgsl` (`evalLightAtten`: `r = dist / radius`, zero at `r = 1`). Rename to `range` or document it; consider a warning when a light's range reaches no geometry.

2. **Path tracer ignores `alpha_cut`.** `pathtrace.png` shows every papel picado flag as a solid rectangle; raster shows the cut patterns. The reference says `alpha_cut` is "evaluated in both main PBR and sun/local shadow passes" and is silent on the path tracer. Repro: any `surface` with
   ```studio
   mat m {
     alpha = sample(mask, u, v).r
     alpha_cut = 0.5
     color = #f0227f
   }
   ```
   rendered with and without `--pathtrace`. I did not test a non-sampled `alpha` expression there.

3. **`alpha` without `alpha_cut` does nothing in raster.** A smoke material with `alpha = 0.22 * ...` rendered fully opaque. Per `studio-render/src/lib.rs` only materials with `trans > 0` enter the blended pass, and the shader then overwrites alpha with a glass Fresnel term, so plain soft transparency is not expressible. Either blend on `alpha < 1` or warn on `alpha` without `alpha_cut`.

4. **A night scene gets a 2.8-strength default sun.** With no `sun` statement and `sky #060814 0.10` the first render was daylight. The fix is a dim explicit `sun`. Document the default, and consider `sun off`.

5. **`drape` cuts through convex collider edges and clamps its parameters silently** (`nx`/`nz` to 48, `steps` to 120, `studio-geom/src/scatter.rs:144`). See the cloth report above. Wants: edge-aware collision or a `margin=`, and a diagnostic when a request is clamped. The reference also lists defaults `nx=18 nz=18 steps=50`; the code uses 16/16/45.

6. **`tex` draw commands split arguments on whitespace**, though the reference says "whitespace-tolerant expressions".
   ```studio
   circle #ffffff 0.0833 + i * 0.1667 0.895 0.083
   ```
   `Error: 2D texture error: tex 'picado_mask' line 6: unsupported tex operation 'circle' with 8 args`.
   `let` lines tolerate spaces; draw commands do not. And `poly` points must be `x,y`: `bad poly point '0.5+0.20*cos(a-5)'`.

7. **`check` does not compile textures or shaders.** The file passed `check` while `render` failed on the canvas error above, so a clean `check` does not mean the file renders.

8. **Error line numbers are relative to the enclosing block**, not the file: `in 'Ofrenda' line 217`, `tex 'picado_mask' line 6`.

9. **Emissive flames: starburst bloom in PBR, absent in stylized modes.** With `emit_color` around 7 each flame grew four or five sharp spikes, which I first took for broken geometry (clay mode showed the mesh was fine). Lowering to 2.4 did not remove them: they look like offset ghost copies of the flame from the bloom taps (back-row candles in `detail.png`). In `toon`/`posterize` the flames vanish and candles read as unlit sticks.

10. **The default screen is the last `scene` in the file**, not `main`. My first "hero" render came out as the `print` screen with no notice. I moved `main` to the end. Prefer `main` when present.

11. **`joint ... at (x, y, z)` ignores an enclosing `at`.** With
    ```studio
    at 0 3.02 0.45 {
      joint sway_a at (0, 0, 0) axis=(1, 0, 0) angle=5 * sin(t * 90) { PicadoString ... }
    }
    ```
    the string swung about a pivot far from itself (the flags shifted visibly at a 3–4 degree angle, consistent with a pivot at the def origin). Putting the pivot in def coordinates and the `at` inside the joint fixed it. I inferred this from renders, not from source.

12. **Port tangent frames are undocumented.** `attach ... offset=(dx, dy, dz)` is in the port's `(t, b, n)` basis; on a `top` port that turned out to be `t = +X`, `b = -Z`, so my bottle first landed behind the next tier. A table of `t`/`b` per canonical port, or `offset_world=`, would remove the trial render.

13. **SDF `box` rejects the documented rounding argument.** Reference: `box x y z w h d [round]`. `box 0 -0.052 0.034 0.092 0.060 0.070 0.022` gives `sdf box expects 6 arguments (x y z sx sy sz), got 7`.

14. **No ternary.** `sh=(k==1 ? 1 : 0)` gives `unexpected character '?'`; `choose(k==1,1,0)` works. The error could suggest `choose`.

15. **`place` will not take an inline part expression.** `let t1 = place (box altar_wood 2.6 0.5 1.3) 0 0.25 0` gives `unknown part or def '(box altar_wood ...)'`, so every placed part needs a `let p = ...` line first.

16. **Scatter doc mismatches.** Reference defaults `count=32 min_dist=0.1 smin=0.8 smax=1.2`; code has `24 / 0.0 / 0.85 / 1.15`. The body variables `i`, `sx_pos`, `sy_pos`, `sz_pos` are only discoverable in `compiler.rs`.

17. **`smooth(hi, lo, x)` with reversed edges** works in materials (GPU) but gave an all-zero mask in a scatter body (CPU). I rewrote it as `1 - smooth(lo, hi, x)`. Inferred from the scatter producing nothing in that region; not checked in source.

18. **`deform_*` has no object pivot or per-instance value.** A high spatial frequency shredded a 4 cm flame vertex by vertex (my error), but there is no way to key whole-object flicker or sway on the instance, so I removed flame deform.

19. **`sheet` frames everything not marked `bounds=0`**, so a 9x7 m floor made the altar a postage stamp. I marked the floor group `bounds=0` to get a usable `sheet.png`; a `--path group` framing option would do that without touching the scene.

20. **`rig` exposure (`ev`) and `light` power are unrelated scales.** I found `ev=-4.8` by trial to sit under 26 lights of power ~0.05. One unit system, or a printed table of resolved rig light powers, would help mixed setups.

## Language design feedback

- **Materials cannot take parameters or read a per-instance value.** The papel picado needed 9 near-identical `mat`s and a 9-arm `if/else if` chain to pick one per flag. Either of these removes about 60 lines:
  ```studio
  surface picado(color=PALETTE[k % 6], mask=picado_skull) 8 6 ...      // parametric material
  surface picado 8 6 ... tint=#f0227f   // with `inst_tint` readable in the mat
  ```
  A per-instance scalar (`inst_rand`) alone would also solve flicker phase, per-flower colour (I approximated it with `voronoi_cell` in world space) and sway pivots.
- **Scatter wants** `region=`/`density=<expr>`, `tilt=` jitter, `lift=`, and weighted children (`pick 3:Marigold 1:MarigoldGold`).
- **Canvas wants** an erase/`cut` op and consistent argument syntax. With erase, one canvas could carry colour and cut pattern together.
- **Scene boilerplate.** Five screens repeat sky/sun/place/rig with only camera or response changed. `scene cel extends main { response toon {...} }`, or named cameras inside one scene, would remove it.
- **Lights.** 32 covers "dozens of candles" only by leaving some unlit. An emissive-mesh light flag or a cheap unshadowed glow class with a higher limit fits this kind of scene; a `candle` preset with sane range and power would have avoided issue 1.
- **`surface` expressions** as three positional parenthesised strings are error-prone; `x=... y=... z=...` would read better.
- **UV units differ by primitive** (box UVs in metres, `surface`/`decal` in 0..1) and are not in the reference.
- **`verify` needs a per-group opt-out.** `ignore_same_parent` covers direct siblings only, so a nested def call (`Vase` → `Marigold` → `lathe`) reported 108 overlaps for a packed bouquet until I inlined the lathe; I inlined `Flame` into `Candle` for the same reason. `group bouquet overlap=ok` is the missing tool. `ignore_scatter_overlaps` likewise does not cover scatter gaps.

## Scaling notes

- Organization: consts, canvases, materials, small defs, one large `Ofrenda` def with a `group` per tier, thin scenes. That held to 1150 lines. `for sx -1, 1 { ... }` did symmetric dressing more flexibly than `mirror`, since each side can take its own seed and rotation.
- Compile time went from 0.95 s (5400 parts) to 1.5 s (6350 parts, plus the `cutout_mesh`); `--json` showed `ir_overhead_ms` at about 750 of the first figure against 120 for geometry, so instance count dominates.
- Dressing a crowded surface by coordinates is the slow part. Finding a free spot for a bottle on a tier meant reading back six other placements by hand; `verify` catches the collision afterwards but nothing helps choose the spot. A `scatter`-like "place these N things on this face without overlap" would suit tabletops.
- Verify noise: the text report truncates to about 25 lines, so I bucketed `--json` by path prefix with a script. That script was the single most useful debugging aid; a built-in `--summary` grouped by path pair would replace it.

## Unfinished / known flaws

- `check` is not clean: 8 overlaps, 0 floating, 53 near-miss gaps at `tol_mm=2 gap_mm=6`.
  - All 8 overlaps are `runner/drape` against the three tiers and the serape underlay (issue 5).
  - Near-miss gaps: 48 are petals deliberately tilted off the ground, 4 are valance/underlay seams, 1 is an easel leg.
  - The `picado` group is `bounds=0` because its strings end at hooks outside the modelled room; that also hides those unsupported string ends from verify.
  - `ignore_scatter_overlaps = 1` hides loose flower heads that intersect floor candles or each other; I did not inspect those.
- The cloth still passes through the step corners; the underlay only hides it.
- Path-traced frame has solid papel picado (issue 2) and is noisy at 32 spp. The raster `hero.png` is the reference image.
- Candle flames have starburst artifacts in PBR and are missing in `cel`/`print`.
- Smoke is torn screen-door wisps with glassy edges, not soft volume.
- The embroidery tile repeats visibly and the valance UVs are not continuous across the runner gap.
- Animation: one frame at `--time 1.0` (`anim_t1.png`) shows the strings displaced and renders cleanly; I did not render a sequence or check the loop, and flame flicker is too subtle to confirm from one frame.
- glTF/USD export, `turntable`, `play` and `query` were not run.
