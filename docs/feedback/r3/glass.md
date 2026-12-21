# Round 3 feedback — `glass` (a glassblower's hot shop)

Scene: `examples/r3_glass.studio`. Renders: `renders/r3/glass/`.
Images: `hero.png` (path trace, `glassware`), `raster_glassware.png` (same camera, raster), `pt_glassware_rig.png` (same camera, path trace with analytic lights), `raster_shop.png` and `pt_shop.png` (`main`), `gather.png` (raster, t=1.5 s), `cmp_bounces5.png` / `cmp_bounces12.png`, `sheet.png`.
Written by an agent author for the language designer.
Everything below was observed on the release binary with the RX 5700 XT; repro files are quoted inline.

## Scene

A hot shop: brick furnace with an emissive glory hole and a yoke stand, gaffer's bench with a blowpipe rolling on the rails and a molten gather at the tip, tool bucket (block, shears, rod in water), marver, annealer with a hinged lid, racked pipes, frit jars, an enamel pendant, a north window and a skylight, wall shelves and a display table of blown glass, and a chandelier arm on the wall.

- 616 lines, about 210 parts, about 165k triangles, compile about 1.9 s, raster frame 45 ms, verifier 16 ms.
- Four screens: `main` (whole shop, analytic lights), `glassware` (close-up lit only by emissive geometry, the path-trace target), `glassware_raster` (same camera with stand-in lights and a `rig`), `gather` (bench close-up).
- Glass is one parametric family, `def vessel`, a `surface ... thickness=wall` of revolution with 13 parameters (height, foot/belly/neck/lip radii, belly position and width, lobes, lobe amplitude, twist, wall, tessellation). 22 instances: vases, bottles, bowls, tumblers, goblet cups, a chandelier drip pan and candle cup. `def goblet` composes a lathe foot and stem with a `vessel` cup. `def paperweight` nests opaque `sweep` canes inside a solid glass dome.
- Features used: `const`, `fn` (profile functions shared by `surface` x/y/z expressions), layered `mat` with `base`, `extends`, `layer`, `grime`, `wear`; procedural `mat` with `u`/`v` stripes, `voronoi`, `hsv`, `ramp`, `emit_color`, `t`; `surface thickness=`, `lathe`, `sdf smin/sdiff`, `sweep`, `tube` with per-point radii, `band`, `disc`, `ring`, `rod`, `beam`; `let` part templates with `place`/`attach ... offset=` (marver, yoke, frit jars); `port` re-export; `joint` (v1 form, see bug 2); `paint a -> b`; `rig`; `verify`; `timeline`; AOV `--pass direct`; raster and path trace.
- Not used: `seat`, `project`, `span`, `scatter`, `drape`, `response` stylization, export.

## What worked well

- **`surface` with `fn` profiles and `thickness=`** is a very good way to author blown glass. One expression gives lobes, twist and flare, and the shell is watertight enough for refraction. The whole family is this:

  ```studio
  fn vprof(v, rf, rb, cb, wb, rn, rl) = \
    mix(rf, rn, smooth(0.0, 0.75, v)) + rb * bulge(v, cb, wb) + (rl - rn) * smooth(0.78, 1.0, v) ** 2
  def vessel h=0.30 rf=0.035 rb=0.05 ... twist=0 wall=0.0035 nu=48 nv=30 {
    surface glass_clear nu nv (vprof(...) * lobe(...) * cos(u * 360 + twist * v)) (v * h) (... sin ...) thickness=wall
  }
  ```
- **`paint glass_clear -> glass_cobalt { vessel ... }`** as the way to pass a material into a def worked every time, including through nested defs (`goblet` -> `vessel`).
- **`u`/`v` in materials on `surface` parts** made latticino, filigrana and murrine one-liners (`sin(u * 360 * 14 + v * 300)`, `voronoi(u * 26, v * 9, 0.5)`), and per-fragment `trans` let opaque white canes sit in clear glass. This is the best-looking part of the scene in both renderers.
- **`attach a.bottom to b.top offset=(...)` inside a `for`** worked first try for seven jars and lids. No arithmetic on heights.
- **The verifier is fast and its findings were mostly real**: it caught a hovering paddle, a goblet stem poking 2 mm into its cup, a stretcher bar that touched nothing, and the joint bug below. Paths in findings are readable.
- **Iteration speed**: 2 s per raster look, 0.3 to 2 s for a 4 to 64 spp path-trace preview when the GPU is free.
- `ramp(h, c0, c1, c2)` with world-space `wx` for the hot-to-cold gather gradient was direct to write.

## Friction and issues (most severe first)

### 1. Unary minus binds tighter than `**` (silent wrong geometry)

`-(x) ** 2` evaluates as `(-x) ** 2`. My Gaussian `exp(-((v - c) / w) ** 2)` became `exp(+x²)` and every vessel flared into a disc tens of metres wide. No warning; the first symptom was 147 verifier overlaps between table glassware and the furnace 3 m away.

```studio
mat a #888888 rough=0.5
fn f(x) = 10 + -(x) ** 2
scene main {
  group ff { box a 0 0 0 1 f(2) 1 }                 // query: height 14, expected 6
  group hh { box a 9 0 0 1 (10 + -2 ** 2) 1 }       // query: height 14, expected 6
  group gg { box a 5 0 0 1 (10 - 2 ** 2) 1 }        // query: height 6
}
```

Checked with `spatial-studio query p.studio --path ff`. Workaround: `exp(0 - a * a)`.

### 2. v2 `joint NAME at (x, y, z) axis=...` ignores the enclosing translation

Inside a translated `group`, `at` or def instance, the v2 point form places the pivot in world space. The v1 coordinate form is correct.

```studio
def an {
  box a 0 0.50 0 1.30 1.00 0.80
  joint lid at (0, 1.0, -0.40) axis=(1, 0, 0) angle=(-14) { box b 0 1.03 0.01 1.32 0.06 0.82 }
}
scene main { box a 0 -0.05 0 8 0.1 8 bounds=0
  group g 0.75 0 -1.78 { an } }
// check: Overlap g:1/an:1/box:1 <-> g:1/an:1/lid:1/box:1 | 60.00 mm
// with `joint lid 0 1.0 -0.40 1 0 0 (-14)` instead: clean. With the scene-level instance at the origin: clean.
```

`local=1` made it worse in both forms (lid 1 to 1.9 m away). I could not tell from the docs what `local` is meant to do.
In the scene both joints use the v1 form. My blowpipe joint happened to be immune (x-axis pivot, group translated only in x), which hid the bug until the annealer lid flew off.

### 3. `light ... radius` is a hard cutoff range, not an emitter size

`light #hex x y z radius [power]` documents no meaning for `radius`. `evalLightAtten(dist, radius)` goes to zero at `dist >= radius`. I wrote `light #ff7a22 ... 0.20 60.0` for a 20 cm source and spent several look-dev rounds wondering why the furnace lit nothing; the `direct` AOV finally showed one orange dot on a roller 7 cm away. `examples/challenge_4_conservatory.studio` also uses `0.30` and `0.25`, so the shipped example reads the same way I did. Rename to `range=` or document it; a warning when no geometry lies within range would have saved the time.

### 4. Literal port syntax from LANGUAGE.md §4 does not parse

```studio
port hole = (0, 1.15, 0.72) n=(0, 0, 1) t=(1, 0, 0)
// Compile error: in 'furnace' line 20: port 'hole': expected frame reference or project(...), got '(0, 1.15, 0.72) n=(0, 0, 1) t=(1, 0, 0)'
```

This is the doc's own example shape (`port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)`). I dropped the three literal ports; only ports aliased from a part (`port top = top.top`) work.

### 5. Path tracer: glass transport is not what the scene needed

Read from `pathtrace.wgsl` after the renders looked wrong. The opaque shadows, the bounce limit and the paperweight lensing are confirmed in images; the per-interface tint, the `trans >= 0.85` rule and the lack of emitter sampling are from the source and consistent with what I saw, but I ran no isolating test for them.

- **Shadow rays treat glass as opaque.** `evalDirectNEE` uses `traceRay` any-hit, so every analytic light (`sun`, `light`, `rig`) casts solid grey shadows from clear glass. Coloured light on the table can only arrive by a diffuse bounce that happens to refract through glass and hit emissive geometry. That is why `glassware` has no analytic lights at all and uses an emissive window and skylight. The result is soft, faint tinted pools under the bowl, paperweights and vase, not caustics.
- **Tint is per interface, not per path length**: `throughput *= mix(vec3f(1.0), pbr.color, 0.35)` on each refraction. A thin-walled vessel seen through both walls applies it four times regardless of wall thickness, and a solid paperweight twice. Wall thickness has no effect on colour, and saturated colours go dark quickly (teal `#0f9aa0` to roughly 18 to 35 percent transmission). I lightened the twist vase for this reason.
- **Default `--bounces 5` renders thin-wall glass black.** Two walls is four interfaces before the ray sees anything. Compare `renders/r3/glass/cmp_bounces5.png` and `cmp_bounces12.png`: at 5 the twist vase, ruby vase and shelf pieces are near-black silhouettes. I used 12 everywhere.
- **Surfaces with `trans >= 0.85` receive no direct light** (`if (surf.pbr.trans < 0.85)` around NEE), so clear glass has no highlights from analytic lights; its only speculars are reflections of emissive geometry.
- **Emissive geometry is not sampled as a light**, so an emissive-only scene needs 256+ spp to settle, and small hot emitters (bulb, gather) give speckle on the table.
- **Solid glass with inclusions works**: the paperweights lens and magnify their canes convincingly. Nested refraction was the pleasant surprise.

### 6. Raster vs path trace on the same camera

`raster_glassware.png` vs `hero.png` / `pt_glassware_rig.png`.

| | Raster | Path trace |
|---|---|---|
| Glass body | alpha-blended pastel, no refraction, colour reads lighter than the swatch | refracts, colour reads darker than the swatch (per-interface tint) |
| Glass shadows | none at all | opaque from analytic lights, soft tinted from emissive geometry |
| Paperweight canes | seen at true size through the dome | magnified and distorted by the dome |
| Opaque canes in clear glass (`trans` per fragment) | good | good |
| Emissive geometry | glows but lights nothing; needs a stand-in `light` | lights the scene |
| Emissive silhouette | dark red rim at grazing angles on gather and glory hole | uniform |
| Overall exposure | needs separate tuning | brighter for the same scene |

Emission and the tonemapper: with `emit_color` above roughly 1.5 in red, both renderers turn orange, yellow and white-hot into the same pale peach, and a bright lit base `color` washes it further. The gradient on the gather and the radial falloff in the glory hole only read after I (a) set the base `color` to near-black so analytic lights add nothing, and (b) kept every stop of the `ramp` at or below about 1.25 with the blue channel near zero:

```studio
mat gather_glass {
  let h = smooth(GATHER_X - 0.11, GATHER_X + 0.13, wx)
  color = #1a0603
  emit_color = ramp(h, rgb(0.10, 0.0, 0.0), rgb(0.55, 0.03, 0.0), rgb(0.95, 0.20, 0.0), rgb(1.05, 0.50, 0.05))
}
```

So a "glowing" material is authored as a carefully under-driven one, and it contributes almost no light in the path trace. An emitter needs a display colour that survives tonemapping independently of its radiant power (bloom, or a hue-preserving shoulder for emissive pixels).

Because of the two rows on emissive lighting, a scene cannot be lit once for both backends. I ended up with two screens that duplicate the whole light list.

### 7. Smaller surprises

- **Default screen is not the first declared.** With `main` declared first and `glassware` second, `render` and `check` without `--screen` picked `glassware`. `check` verifies only one screen per run.
- **A scene with no `sun` gets a default sun.** Hard shadows appeared in my emissive-only screen until I wrote `sun #000000 0.0 0 1 0`. Not documented.
- **Local light shadows in the raster are visibly stair-stepped** on the floor (yoke and bench shadows in `raster_shop.png`).
- **Verifier floating reports name a distant partner.** A part that touches nothing is reported against an arbitrary far part (`bucket/cyl:1 <-> bucket/disc:1 | 12.69 mm`, pendant shade `<-> bench_g/roll/rod | 1504 mm`), which reads as if those two were meant to touch. The bucket handle was a real defect: it stood inside the hollow that `sdiff` carved out of the block, so it touched no surface. Reporting "nearest neighbour X at N mm" would make that clearer. Same-parent contact does count as support: once the handle met the block, and the pendant got a cap and socket, the findings cleared.
- **Hanging things need something real to hang from.** `bounds=0` walls do act as support, so joists butted against them cleared the pendant and skylight warnings.
- **`sheet` on an interior.** `bounds=0` walls are still drawn, so the Right view is the outside of the plaster wall and the 3/4 view is half hidden behind it (`renders/r3/glass/sheet.png`). A room needs either automatic back-face/near-wall culling for `bounds=0` shells or a `--cut` option on `sheet`. The sheet background is also a lighter blue than the scene's `sky #0e131c`.
- The `soot` layer on `firebrick extends brick` is barely visible in the final frames. That is my mask and lighting, not the engine: a two-box test confirmed that a child's `layer` composites over the child's `color =` override correctly.
- `ring` has no orientation argument in the docs; I left shear handles horizontal rather than wrap each in an `at ... rx=90`.

## Language design feedback

- **Materials cannot take parameters.** Eleven glass materials differ only in colour or stripe count. `paint a -> b` is a good mechanism but it needs a named material per colour. A parametric material (`mat glass_tint(c) extends glass_clear { color = c }`, used as `glass_tint(#1436c8)`) or an instance-level override (`vessel ... tint=#1436c8` readable in the material as a per-instance variable) would remove most of that block. The same per-instance channel would have let the frit jars take their colour from the loop index; instead `frit_col` derives a jar index from `wx`, which breaks if the shelf moves.
- **Lighting should be shareable between scenes.** Screens are the only way to hold a second camera, and each one repeats sky, sun, lights and the def call. Lights inside a `def`, or `scene b extends a { camera ... }`, would do.
- **Emissive area lights.** For glass work the important light is a soft window. I wanted `light area ... w h` (or "treat this emissive part as a light") that both backends honour, with transmissive shadows in the path tracer.
- **Glass model.** Absorption by distance (`absorb=#color per cm`) instead of a fixed per-interface mix would make wall thickness matter, which is the whole point of thin-walled versus solid pieces. A `thin=1` flag that treats a single-sheet `surface` as a two-sided thin dielectric would halve the bounce budget for vessels.
- **Operator precedence** should follow the usual convention (`**` above unary minus), or the compiler should reject `-x ** n` without parentheses.
- **`surface` end caps.** A surface of revolution is open at `v=0`; I closed each vessel with a separate `cyl`. A `cap0=1`/`cap1=1` option, or a `revolve M r_expr y_expr` primitive with `thickness` and a closed base, would make the vessel a single part.
- **Def parameters are numeric only.** A material-valued or part-valued parameter would be the direct way to write `goblet cup=glass_ruby stem=glass_clear`. With `paint` I cannot give the cup and the stem different glass.
- **Where docs sent me to source**: light radius semantics (`common.wgsl`), everything about glass transport (`pathtrace.wgsl`), the literal-port error (`compiler.rs`). LANGUAGE.md describes the path tracer only as "glass refraction"; the `trans` thresholds 0.2 and 0.85 are behaviour an author needs to know.

## Scaling notes

- At 600 lines and about 200 parts the file is still comfortable: materials, defs per piece of furniture, one `hot_shop` def, thin scenes. Compile stayed at about 1.9 s throughout and does not seem to cache between runs; most of it is presumably the 22 `surface` shells and four SDFs.
- Verify noise stayed low (4 to 8 findings) once real defects were fixed, and a short polish pass brought it to zero overlaps and zero floating. The first run after the precedence bug printed 147 overlaps, none of which pointed at the cause; a "part X has bounds of 80 m" sanity warning would have.
- Debugging tools that paid off: `--pass direct` (found the light-range problem at once), `query --path` (confirmed the precedence bug numerically), tiny scratch files for the joint bug.
- GPU sharing dominated path-trace time. Uncontended, 960x600 on the emissive-only screen at 12 bounces: 4 spp 0.32 s, 16 spp 0.69 s, 64 spp 2.26 s (1.60 s at 5 bounces); the same frame with a rig and two lights 5.6 s at 64 spp. With other agents rendering, identical commands took 25 to 100+ s. Final frames: `hero.png` 1600x1000, 1024 spp, 12 bounces, 67 s on a quiet GPU and 187 s on the re-render under load; `pt_shop.png` 1280x800, 128 spp, five analytic lights, 48 s; `pt_glassware_rig.png` 960x600, 64 spp, 10 s (all with some contention).

## Unfinished / known flaws

- No true caustics and no coloured shadows from the analytic lights; the tinted light on the table is faint (see 5).
- Gather and glory hole now grade red to orange to yellow, but only because their emission is held low; they never reach white-hot (see 6).
- The glory hole is a flat emissive disc inside a collar, not a cavity; the furnace door is a slab beside it.
- Clear glass (chandelier arm, the clear shelf bottle) nearly disappears in the path trace against the grey wall.
- Shear handle rings lie flat; the bucket tools are schematic.
- No ceiling slab: four timber joists span wall to wall and carry the pendant and skylight, which keeps the sheet's top view open.
- `check` on every screen: 0 overlaps, 0 floating, 3 near-miss infos, all intended (furnace door 5.9 mm in front of its rail, annealer lid 2.7 mm at the hinge because it is propped open, one goblet cup shell a few mm above the flared stem top that its base disc sits on).
