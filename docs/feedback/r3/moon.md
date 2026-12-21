# Round 3 feedback — `moon` (large-scale lunar EVA)

Scene: `examples/r3_moon.studio`. Renders: `renders/r3/moon/`.

## Scene

"Mare Station, EVA 2": an original lunar surface expedition.

- A four-legged descent vehicle (foil-wrapped octagonal stage, tank domes, engine bell, ladder, cabin, RCS quads, slewing dish).
- An open-frame rover with alpha-cut wire-mesh wheels, fenders, seats, console, foil battery box, tool rack, umbrella dish and camera mast.
- A science package: foil hub with helical antenna, sun-facing solar array, skirted seismometer, tilted retroreflector, a five-sensor geophone line, and four cables lying on the regolith.
- Three astronauts from one `def Astronaut` (21 parameters, 2 sub-defs `Arm` and `Leg`, 16 joints per figure): one walking with a sample case, one kneeling on one knee driving a probe with both hands, one waving by the ladder (animated).
- An expedition pennant on a pole with a spreader rod.
- Terrain: one polar-grid `surface` 80 m in radius driven by an analytic `hgt(x, z)` (12 craters, swell, flattened work pads, far rim), about 60 rocks, 66 boot-print decals, rover ruts in the regolith material, Earth in a black sky.

Numbers: 772 lines, 651 parts, about 267k triangles, 5 screens (`main`, `crew`, `rover_detail`, `salute`, `sketch`).
Compile is about 13 s at final terrain resolution, about 1 s at preview resolution; raster frame under 1 s; path trace 1280x720 at 48 spp took 60 s while other agents were using the GPU and 1.4 s when it was idle.

Features used: `const`/`fn`, `tex` (alpha, loops, text), layered `mat` (`base`, `layer`, `dust`), `alpha_cut`, `emit_color`, `bump`, parametric `def` with nested defs, v1 `joint ... local=1` chains with time-driven angles, `let` part templates + `place` + `project(...)` + `attach` (geophones on the terrain), `sweep`, `lathe`, `sdf` (`smin`, `sdiff`, `displace`), `radial`, `for`/`if`, `decal`, `verify`, `response toon`, multiple screens, `--pass albedo`, `sheet`, `play`, `pathtrace`.
Not used in the scene: `rig` (a studio rig is the wrong tool for one physical sun), `seat` (tried, failed on terrain; see issue 4), `span`, `scatter`, glTF/USD export.

## What worked well

1. **Jointed parametric figures worked on the first compile.**
   Nested `joint ... local=1` inside a `def`, with sub-defs for limbs, gave a posable astronaut with no surprises about pivot frames.
   Both poses and the waving variant are one call each:

   ```studio
   Astronaut lean=22 lh=88 lk=92 rh=-6 rk=98 ra=40 l_fwd=58 l_bend=48 l_out=-24 r_fwd=74 r_bend=42 r_out=-24
   ```

   Time-driven angles inside the def (`wave * sin(t * 180)`) animate without extra plumbing.

2. **One `fn` shared by geometry, placement and shading.**
   `hgt(x, z)` drives the terrain mesh, the `y` of every object (`at x hgt(x, z) z { ... }`), the cable `sweep`s, and, inlined into WGSL, the dust mask on the suits:

   ```studio
   layer regolith_dust {
     mask clamp((1.0 - smooth(0.05, 0.62, wy - hgt(wx, wz))) * (0.55 + 0.6 * fbm(...)), 0.0, 0.92)
   }
   ```

   Dust height above the *local* ground, on any astronaut anywhere, in one line. This is the single best thing I found in the language.

3. **`project` + `attach` onto a terrain mesh.**
   Binding the terrain as `let ground = place terrain_p bounds=0` and projecting down onto it puts each geophone square on the local slope, including inside a crater wall, with no trigonometry.

4. **`def Site { ... }` reused by five `scene`s** gave cheap alternate cameras, a stylised screen and an animation screen.
5. **`--pass albedo`** immediately showed that my dust layer and regolith variation existed and were only being washed out by exposure. It saved a wrong diagnosis.
6. **Alpha-cut materials cast correct shadows**: the wire-mesh wheels throw mesh shadows.
7. **Raster speed.** Sub-second frames at 267k triangles made visual iteration practical.
8. **`check --json`** was easy to filter with a few lines of Python.

## Friction and issues (most severe first)

### 1. Far plane and sun shadow map are both fitted to `world.bounds` (blocks large scenes)

`View::perspective` sets `far = 1.15 * farthest bounds corner` and the sun shadow uses `View::ortho(world.bounds, ...)` (`crates/studio-ir/src/query.rs`, `crates/studio-render/src/lib.rs:499`).
Consequences I hit in order:

- Terrain and Earth marked `bounds=0` (as the docs recommend for backdrops) were **clipped by the far plane**: the crater rim and Earth vanished with no diagnostic.
- Removing `bounds=0` made the rim visible but stretched the single shadow map over 800 m; **astronaut shadows disappeared**.
- An 80 m world with Earth inside bounds still lost most contact shadows.

Workaround in the scene: Earth is `bounds=0` and parked 85 m away just inside the far plane (radius 2.6 m), a "far marker" rock at x = -76 stretches bounds, and the **sun direction is forced onto the X axis** so that the stretched AABB costs no shadow texels across the light.
That last constraint is an art-direction limit imposed by an implementation detail.

Suggested: derive the far plane from all rendered geometry including `bounds=0`; fit the shadow map to the camera frustum intersected with shadow casters (or cascades); or at least expose `camera ... near= far=` and `sun ... shadow_extent=`/`shadow_focus=<group>`.

### 2. `surface` evaluation is very slow, and nothing is cached across frames or screens

A 168x110 `surface` whose expressions call `hgt` three times per vertex costs about 12.5 s; the other 646 parts cost about 0.1 s.
`fn` calls appear to be re-inlined/re-evaluated per vertex per coordinate.
Because the polar grid needs `x`, `y` and `z` expressions, the radius and angle are recomputed in each:

```studio
let terrain_p = surface regolith TERR_NU TERR_NV (80 * pow(v, 2.0) * cos(u * 360)) (hgt(80 * pow(v, 2.0) * cos(u * 360), 80 * pow(v, 2.0) * sin(u * 360))) (80 * pow(v, 2.0) * sin(u * 360))
```

Knock-on effects:

- `play` recompiles everything per frame: 5 frames = about 70 s, 14.5 s per frame for a static terrain. Only three joints change.
- Every screen render pays the 13 s again.
- A trivial arity error in a later `def` is reported only after the terrain has been built (13 s to learn about a typo).

I worked around it with `const TERR_NU`/`TERR_NV` and a preview copy at 30x20.
Suggested: `let` bindings inside `surface` (`surface M nu nv { let r = ...; x = ...; y = ...; z = ... }`), a compiled expression evaluator, an on-disk mesh cache keyed by expression hash, and reuse of time-independent parts across `play` frames.
A first-class `heightfield M nx nz size fn` primitive (with optional polar/clipmap density) would cover this case directly.

### 3. Doc/implementation mismatches

- SDF rounded box. Docs: `box x y z w h d [round]`. Compiler:

  ```
  sdf beta_cloth { box 0 0.27 0 0.44 0.44 0.30 0.10 }
  Error: Compile error: in 'Astronaut' line 12: sdf box expects 6 arguments (x y z sx sy sz), got 7
  ```

- Literal port frames. Docs: `port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)`. Inside a joint inside a def:

  ```
  port grip = (0, -0.36, 0.02) n=(0, 0, 1) t=(1, 0, 0)
  Error: Compile error: in 'Arm' line 20: port 'grip': expected frame reference or project(...), got '(0, -0.36, 0.02) n=(0, 0, 1) t=(1, 0, 0)'
  ```

  This removed my intended design (export a `grip` port from the hand, attach the sample case and probe to it). The case became an `if carry > 0.5 { ... }` block inside `Arm`, and the kneeler's probe is hand-positioned.

- `lathe` is the one primitive that takes no position: `lathe nozzle (sx * 1.33) 4.15 0 0.03,0.0 ...` gives `expected x,y coordinate pair, got '(sx * 1.33)'`. Needs an `at { }` wrapper.

### 4. `seat` cannot place anything on a terrain

`project(...)` onto the terrain handle works, `seat` onto the same handle never does. Minimal repro (also fails with a plain `box a 10 0.2 10` as the target, with `flip=1`, and with `thickness=0.2`):

```studio
mat a #888888 rough=0.8
mat b #c04020 rough=0.6
fn h(x, z) = 0.4 * sin(x * 40) * cos(z * 30)
scene main {
  let terr_p = surface a 40 40 (u * 10 - 5) (h(u * 10 - 5, v * 10 - 5)) (v * 10 - 5)
  let ground = place terr_p
  let crate_p = box b 0.6 0.4 0.6
  at 2.5 3 1.5 { let c1 = seat crate_p on ground }
}
```

```
Error: Compile error: in 'main' line 7: seat: no support surface found on 'ground' within max_dist=10.000m
```

The same error appears without the `at` wrapper, and with `offset=(-2, 3, 2)` or `x=2 z=2` (both my guesses; the documented form has no position at all).
My reading, not verified in source: the sweep starts from the part at the world origin regardless of the enclosing `at`, so it only works when the target's top is below the origin, as in the surveyor example.
For a terrain scene this is the operator I most wanted: `seat <part> on ground at=(x, z) [align=normal]`.

### 5. Error locations are def-relative

`in 'Astronaut' line 12` is line 12 of the def body, not of the file. In a 570-line file with eight defs I had to count. File line numbers (plus the def-relative one if useful) please.

### 6. Default screen is the last `scene`

With several scenes and no `--screen`, the last one in the file renders. After appending close-up scenes my "hero" command silently produced the rover close-up. I expected the first scene, or one named `main`. `check` prints the screen name; `render` does too, but only at the end of a long line.

### 7. Raster artefacts against a black sky

- A thin `lathe` skin whose profile has a very short rim segment shades that rim bright red in `lit` mode (clean in `--mode wire`, absent in the path trace, present with or without `bump`). Repro profile: `lathe M 0.0,0.0 0.22,0.03 0.42,0.10 0.56,0.20 0.55,0.21 0.41,0.115 0.22,0.045 0.0,0.02`. Replacing the 1.4 cm rim segment with a 3 cm lip (`... 0.56,0.20 0.56,0.23 0.53,0.23 ...`) removed it. It looks like an invalid normal at a near-degenerate crease; not checked in source.
- Dotted streaks of bright pixels appear in empty sky just above some thin upright parts (top of the lander cabin near the whip antennas, the rover tool rack). I first blamed `rod` end caps, but swapping the rods for `cyl` did not remove them, and neither did changing the RCS nozzle lathes. They are absent in the path trace. Still unexplained; visible in `hero.png` above the cabin roof and in `rover_detail.png` above the tool rack.
- Metals with a black `sky` have nothing to reflect in the rasteriser, so foil and visors go near-black except for the sun lobe. I faked it with `emit_color` keyed on the normal:

  ```studio
  emit_color = mix(rgb(0, 0, 0), rgb(0.30, 0.20, 0.07), (1.0 - smooth(-0.35, 0.25, ny))) * ...
  ```

  A ground-colour term in the sky model (`sky #000 ground=#6a6660`, hemispherical IBL) would make airless and night scenes work without this.

### 8. Path tracer differs from raster on this scene

`pathtrace.png` versus `hero.png`: the regolith `bump` is missing (ground is smooth), the low sun produces a staircase shadow terminator on the terrain facets in the foreground crater, and one dark diamond-shaped facet appears left of the seismometer. Boot-print decals (`alpha` + `alpha_cut` from a texture) render as opaque dark rectangles in the path tracer (`pathtrace_crew.png`, lower left), while raster cuts them out. The foil, visors and bounce light do look better path-traced, and `pathtrace_crew.png` is the best close-up of the figures. I kept the raster frame as hero for the wide shot because of the terrain flaws.

### 9. `bump` has no documented unit

Example files use `bump = grain * 0.012`. On the terrain, `0.09` was invisible and `0.7` was right. Since it is a screen-space height derivative, the usable value depends on feature frequency and viewing distance; a sentence in the docs (and `bump_scale` semantics) would save a detour. I wrongly concluded bump was broken before trying a 10x value.

### 10. Verify noise on articulated figures

`check` reports `overlaps=53, floating=0, near_miss_gaps=2`. 49 of the 53 are intended ball-and-socket overlaps inside the astronauts (pelvis ball vs hip ball, torso SDF vs shoulder ball, upper arm vs elbow ball).
`ignore_same_parent = 1` does not cover them because each `joint` and sub-`def` is a new parent.
There is no way to say "this def is internally fine": I would like `verify ignore=Astronaut/**` or a `def Astronaut solid=1` / `group ... verify=0` marker, and an `ignore_joint_neighbours = 1` rule (parts on either side of a joint pivot may overlap near the pivot).

### 11. Stylised response drops the sun's cast shadows

In `--screen sketch` (`response toon`) the long shadows that define the scene are gone, while form shading remains. If intended, it should be an option (`cast_shadows 1`).

### 12. Smaller items

- `decal` alpha: with only `alpha = sample_alpha(...)` the boot-print quads rendered as opaque rectangles; adding `alpha_cut` was required. Soft-alpha decals would be the natural default for a decal.
- `sheet` frames `world.bounds`. With rocks strewn to 34 m the hardware is a small cluster in the top and 3/4 views, and the front/right elevations are filled by the near crater-rim wall, which hides the site entirely (`sheet.png`, made from `--screen crew`; `--screen main` with the far marker is worse). `sheet --focus <group>` and culling `bounds=0` geometry in elevations would help.
- `rand(seed)` exists but is undocumented as to signature and range; I read `crates/studio-lang/src/expr.rs`.
- No `||`/`&&` mention in the docs; they work in `if`.
- `play` takes `--size` (square only) while `render` takes `--width/--height`.
- There is no supersampling flag; thin parts at 20 m shimmer, so I thickened antennas.

## Language design feedback

- **Poses want to be data.** Twenty-one named numbers per figure is workable but opaque, and the def has to forward them by hand to sub-defs (`Arm side=-1 fwd=l_fwd out=l_out bend=l_bend twist=l_twist wave=l_wave carry=l_carry`). Wanted: record/struct values or named pose blocks:

  ```studio
  pose kneel_plant { waist=22; hip.l=88; knee.l=92; knee.r=98; shoulder.l=(58, -24); elbow.l=48 }
  Astronaut pose=kneel_plant
  // or override joints from outside:
  Astronaut { set Leg:1/knee_j = 92 }
  ```

  Joint angles addressable by path from the call site would remove most parameters.

- **No way to solve a pose.** The kneeling height (`+ 0.565`) and the two-handed grip were found by trial renders. Even a one-shot helper would help: `ik Arm.grip -> probe.handle`, or `drop { Astronaut ... }` that respects the lowest joint-posed point. I did not try `drop` on a def instance; the doc does not say whether it handles jointed children.

- **Mirror the limbs.** `Arm` and `Leg` take `side=±1` and I flip abduction by hand. `mirror x { Arm ... }` exists, but then per-side pose parameters cannot differ. A `mirror` that leaves joint parameters independent, or a `side` builtin, would be cleaner.

- **Terrain contact.** `seat` did not work here (issue 4); `project` + `attach` did the job for small single-contact parts. For multi-contact objects (four wheels, four footpads on uneven ground) there is nothing: I flattened the terrain under the lander with a `pad()` term instead. `seat rover on ground at (x, z) contacts=wheels` would be the feature.

- **`at x hgt(x, z) z`** repeats the coordinates. A terrain-aware form (`on ground x z [align=normal] { ... }`) would remove about 40 repetitions in this file.

- **Scenes cannot share lighting.** Five scenes repeat the same `sky`/`sun`/`light` lines. Let a `def` or a named `env` block carry them (`env lunar_day { sky ...; sun ...; light ... }` then `env lunar_day`).

- **Surface expressions need `let`.** See issue 2.

- **Material access to placement data.** The rover ruts are drawn in the regolith material by re-deriving the rover pose from the same consts (`ROVER_X`, `ROVER_RY`). It works because consts are global, but it would not survive moving the rover in a `def` parameter. Being able to pass instance values to materials (`mat regolith(track_frame)`) would generalise it.

- **Exposure is implicit.** `sun ... 3.8` blew out all surface detail under AgX; `2.3` was right. An explicit `exposure`/`ev` on the scene or camera would make extreme-contrast lighting easier to reason about than tuning light strength.

## Scaling notes

- Organisation held up well: consts, terrain fns, textures, materials, figure defs, hardware defs, `Site`, scenes. Defs with parameters are the right unit. The file is 574 lines and I never lost track of where something lived.
- The lexical instance paths in `check` output (`Site:1/kneeler:1/Astronaut:1/waist:1/Arm:2/shoulder:1/abduct:1/ball:1`) are precise and readable.
- The pain at scale was compile time (issue 2) and bounds coupling (issue 1). Both appear only once a scene is bigger than a tabletop, and neither is diagnosable from the docs; I read `query.rs` and `lib.rs` to understand the clipping.
- Verify output stopped being useful as a gate once the figures were in: the 4 hardware overlaps (35-69 mm, all intentional embeds) and 2 near-miss gaps are buried under 49 joint overlaps.
- Extreme-contrast lighting works in raster once exposure is right: one sun, `sky #000000 0.02`, and one shadowless `light` as bounce fill. Shadows are long and coherent within the shadow-mapped region.
- Preview/final split by a pair of consts was essential; it would be nicer as a CLI `--define TERR_NU=30`.

## Unfinished / known flaws

- Unexplained speck streaks in the black sky above the lander roof and rover tool rack in raster frames (issue 7).
- The solar array is seen from behind (sun is at -X, camera at +X), so the cell texture is not visible in the hero frame; the back is foil-wrapped instead.
- Gold foil reads as flat pale-gold patchwork, not crinkled multilayer foil; there is no environment for it to reflect.
- Feet, wheels and footpads are placed from `hgt()` with small fixed sink offsets, not solved contacts; at coarse terrain resolution they can float or sink by a few centimetres. The geophone cable hangs across the foreground crater instead of lying in it.
- Boot prints are flat alpha-cut decals; they read at close range (`crew_closeup.png`) and are sub-pixel dashes in the hero frame.
- Rover ruts are material-only (colour + bump), no geometry.
- Lander has four small intentional part embeds reported by `check` (mast into cabin, cabin into deck, porch into skirt, cable into seismometer skirt).
- The far rim is 60-80 m away and 5-14 m high, not kilometres; scale is a cheat forced by issue 1.
- `rig`, `span`, `scatter` and export were not exercised; `seat` only in the failing repro.
- `check` ends with `overlaps=53, floating=0, near_miss_gaps=2` and exits 0 (the CLI help says overlaps give a non-zero exit; here they did not). All 55 findings are accounted for in issue 10 and the lander item above; the 2 near-miss gaps are a rover fender stay 56 mm from the battery box and a hull decal 36 mm off the curved cabin.
- Path-traced frame has terrain shading flaws (issue 8).
