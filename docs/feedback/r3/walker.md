# R3 feedback: `walker` (linkage-driven walking beast, 4D/kinematics stress test)

## Scene

`examples/r3_walker.studio`, 366 lines, four scenes:

- `flat` (default, last in file): a twelve-legged conduit-tube beast with a six-throw crankshaft, a swaying seven-rib cloth crest, guy lines and a spinning masthead anemometer, walking across a wet tidal flat with pools, ripple-marked sand, dunes, a gradient sky wall, and footprints that appear as each foot lands. 401 parts, ~82k tris, compile ~480 ms, raster ~20 ms on an idle GPU.
- `flat_pt`: the same world with path-tracer exposure (weaker sun and sky fill, a sand material variant swapped in with `paint a -> b`).
- `specimen`: the beast alone on a slab under a `rig`, used for the contact sheet and ortho side view.
- `locus`: onion-skin study with `response hatch`: one leg instantiated at 12 crank phases about a shared pivot, plus 120 beads tracing the foot locus (stance beads coloured by a conditional on foot height).

Each leg is an eleven-bar planar linkage (Jansen proportions as the mechanism; the creature around it is my own).
The loop closures are solved every frame by five chained circle-circle intersections written as top-level `fn`s.
The body advance is not a constant velocity: `body_x(u)` and `body_y(u)` are computed from the stance leg's solved foot position, so the current primary stance foot is stationary in world space.

Features used: `const`, `fn` (nested 4 deep), `def` with params, `for`/`if`, `joint` in both syntaxes (v1 with `local=1` for crank and crest, v2 `joint ... at mast.top axis= angle=` for the anemometer), part templates with `place`/`attach`, exported `port`s, `span catenary` between ports across kinematic nodes, `surface` with time-driven billow, layered `mat` (`base`, `extends`, `grime`), procedural block `mat` (`bump`, `emit_color`, `ramp`), `paint a -> b` remap, `rig`, `response hatch`, `verify`, multiple scenes, `play`, `sheet`, `query --time`, `export`, `--pathtrace`, `--pass`, `--ortho`.
Not used: `seat`, `project`, `scatter`, `drape`, textures.

Kinematics verification, in-engine: `query --path "**/leg:N/ball:5" --time T` swept over t = 0..6 s in 0.1 s steps for one primary and one mirrored foot pad (re-run on the final file at 0.2 s steps with the same result).

| | primary leg | mirrored leg |
|---|---|---|
| world x while planted | -3.123 for every stance sample, then -0.363 | wanders -0.057 .. -0.028 (29 mm) |
| lowest pad-bottom y | 0.000 m | -0.004 m |
| step length | 2.760 m per cycle (three 0.920 m body strides) | same |

An independent Python replica of the math gives the same picture: worst penetration 5.6 mm, cumulative slip while within 1 cm of the ground 3.5 cm per cycle (primary, all of it during touchdown and lift-off) and 8.3 cm (mirrored).

## What worked well

- **`t` is just a number everywhere.** `let u = OMEGA * t` in a scene, passed as a `def` parameter, used in rod endpoints, `if` conditions, joint angles, `surface` expressions and even `camera`. No keyframe ceremony. This is the best property of the language for mechanism work.
- **`fn` + degrees trig + `hypot`/`sqrt`/`max`/`floor`/`mod` were enough to solve a real linkage.** The first version compiled and rendered a correct mechanism on the first try. The crank `joint` (rotating rigid geometry by `-u`) and the leg `fn`s (computing `LM*cos(th)`) agree on rotation sense and stay coincident, so joint rotation and expression trig share conventions.
- **Conditionals on time for event-like behaviour**: `if n <= gait_n(u) { disc ... }` makes footprints appear when the foot lands.
- **Onion-skin by instancing**: `for a 0..330..30 { leg th=a }` is a one-liner because the leg is a pure function of its parameter. With `response hatch` on top it reads like a patent drawing. That combination is a real strength.
- **Ports across kinematic nodes just work.** A `port` exported from inside the swaying `crest` joint, used as a `span catenary` endpoint from outside it, tracks the joint every frame with no extra code.
- **`query --time` with globs** let me verify foot planting inside the tool. It is the feature that turned "looks right" into numbers.
- **`paint a -> b { ... }`** around a `def` instance is a clean way to vary one material per scene.
- **Speed.** ~0.5 s per iteration including compile.
- `band ... start= span=` made a partial sky cyclorama easy; `ramp()` in `emit_color` gives a good dawn gradient. `mod` is floored (`mod(-1,3) = 2`) and `for i -2..2` accepts negative ranges, both of which are what gait bookkeeping wants.
- Verify earned its keep once: it reported bottles overlapping the sail by 92 mm, which is how I found the crest was 0.95 m too low (item 10).

## Friction and issues (ranked)

1. **Far clip plane ignores `bounds=0` geometry (bug, high).** `ViewSpec::perspective` (`crates/studio-ir/src/query.rs:53`) derives `far` from the counted bounds only, so a landscape backdrop is clipped just behind the subject: the ground ended in a false horizon ~13 m out and the dunes and sky wall vanished, with no warning.
   ```studio
   scene s {
     camera 5 1 7 0 1 0 40
     box sand 0 -0.1 0 160 0.2 160 bounds=0     // clipped ~13 m away
     ball dune 0 0 -40 8 1.5 4 bounds=0         // never drawn
     box thing 0 1 0 1 1 1
   }
   ```
   Workaround: a tiny counted pebble at (-20, 0.05, -20) to stretch the bounds. That workaround then causes items 2 and 3.
2. **Raster sun-shadow resolution is tied to the same bounds (high).** With the pebble in place the shadow map covers the stretched bounds and the lattice shadow turns into blocky moire (`renders/r3/walker/pass_shadow.png` shows it plainly). Without the pebble there is no backdrop. I could not have both a horizon and crisp shadows in raster. Wanted: far plane from all drawn geometry; shadow frustum fitted to the camera frustum or cascaded, independent of `bounds`.
3. **Auto-framing (`sheet`, `--az/--el`) is unusable once the scene has a backdrop (medium).** The sheet for `flat` framed the 40 m world with the beast a few pixels tall, and the cyclorama fills the 3/4 view. I authored a separate `specimen` scene to get a contact sheet. Wanted: `sheet --path walker` / `render --focus <group>`.
4. **Documented `port name = (x, y, z) n=(..) t=(..)` is not implemented (doc/impl mismatch, medium).**
   ```studio
   port tip = (0, 1.2, 0) n=(0, 1, 0) t=(1, 0, 0)
   // Compile error: port 'tip': expected frame reference or project(...), got '(0, 1.2, 0) n=(0, 1, 0) t=(1, 0, 0)'
   ```
   `exec_port_stmt` only accepts a single-token frame reference, `project(...)`, or the `port x on target dir ...` form. Workaround: place a small knob and export `knob.center`.
5. **`span ... from/to` rejects 3D points although the doc says "(or 3D points)" (doc/impl mismatch, medium).**
   ```studio
   span catenary m from a.top to (0.76, -0.156, 2.0) r=0.004
   // Compile error: unknown port or frame reference '(0.76, -0.156, 2.0)'
   let p = vec3(0.76, -0.156, 2.0)
   span catenary m from a.top to p r=0.004
   // Compile error: unknown port or frame reference 'p'
   ```
   Workaround: again, place a lug at the point and use its port. Items 4 and 5 together mean computed coordinates cannot enter the relational system without dummy geometry, which is exactly what a solved linkage needs.
6. **`ignore_same_parent` depends on what else is in the scene (medium, surprising).** `effective_parent` strips the scene-wide common path prefix, so a def's direct children count as "root" when that def is the only thing in the scene. The same beast reports 104 overlaps in `flat` (where the tidal flat shortens the common prefix) and 112 in `specimen` (where it is alone and `mast <-> lug`, `catenary <-> catenary` pairs are no longer exempt). At first, with everything under one def, it was 172. Wrapping parts in a `group chassis { }` is the workaround. The doc's "same non-root group/def" does not hint at this.
7. **No way to declare intended contact (medium, design).** A lashed tube structure is intentional interpenetration everywhere: links on pivots, links on crank pins, crank in bearings, ribs on the spine, lines tied to lugs. `check` exits non-zero with ~100 "errors" (table below), all of this kind. `tol_mm` is global, so raising it to 45 mm would hide real defects. Wanted: `verify { allow leg/** <-> chassis/** }`, a per-part `contact=1`, or a `pin a to b` statement that both documents and exempts the pair.
8. **Nested `fn` calls are expensive (medium, performance).** `footx(th)` is 4 levels of `fn` over `ccx`/`ccy`. `locus` adds roughly 500 `footx`/`footy` evaluations and compiles in 2.9 s versus 0.3 s for `specimen`: several ms per call for ~60 flops. It looks like call-by-name expansion without memoisation (each `ccx` references `cc_a`, `cc_h`, `cc_d` several times and every argument is itself a nested solve). Fine here; it would not scale to a grid of solves. Wanted: call-by-value arguments, or `let` inside `fn`.
9. **`fn` is scalar-only and single-expression (medium, ergonomics).** A circle-circle intersection returns a point; I wrote `ccx`/`ccy` as twins with duplicated bodies plus three helpers because a `fn` cannot hold a `let`. Every solved joint costs two near-identical lines, and seven-argument scalar signatures are easy to get wrong.
10. **`joint` v1 `local=0` default (low, doc gap).** `joint crest 0 0.95 0 0 0 1 angle { rod ... 0 0 z ... }` leaves children in parent coordinates, so the crest sat at the crank axis; `local=1` fixed it. The doc lists `[local=0|1]` without saying what it does.
11. **Raster and path tracer disagree on exposure (low-medium).** With `sun 4.0` and sky ambient 0.26 the raster frame is balanced and the path-traced frame is blown out (sand nearly white, `--pass direct` saturated). I needed a second scene with `sun 3.6`, ambient 0.02, and a darker sand albedo swapped in with `paint`. The `indirect` pass also showed a uniform haze over sky pixels, which suggests the sky ambient term is added on top of the emissive backdrop.
12. **`camera` accepts `t` and `fn`s but not scene `let`s (low).** `camera (6.6 + t * 0.2) ...` works; `camera (6.6 + bx) ...` with `let bx = ...` above it fails with `unknown variable 'bx'`. Undocumented either way.
13. **Default scene is the last one in the file (low, undocumented).** Appending the `locus` scene silently changed what `render` without `--screen` produced.
14. **Silent shadowing of `u`/`v` inside `surface` (low).** My def parameter was `u` (crank travel) and `surface` rebinds `u`,`v` without a note. It worked only because the time term was already hoisted into a `let`.
15. **Emissive backdrop casts sun shadows; no per-part shadow flag (low).** A full 360 degree sky wall shadowed the whole flat at dawn sun elevation, so the wall is cut open on the sun side. Wanted: `cast=0`, or a real gradient sky (`sky { horizon: #.. zenith: #.. }`) so nobody needs a cyclorama.
16. **`mirror` default keeps the original (low, doc gap).** `mirror x { box ... }` emits both `box:1` and `box:1_m1`; the doc lists `[keep=1]` as if it were opt-in. I threaded a `sg` sign through the leg instead.
17. `rig` with the doc's example values (`ev=1.15`, `ambient 0.42`) overexposed a pale subject badly; `ev=0`, `ambient 0.22` was right. A sentence on what `ev=0` means would help.
18. `play --size` is square-only, and frame names embed a rounded time (`t_012_3.130s.png`), which is awkward for ffmpeg patterns.
19. Raster does not reflect the environment in smooth surfaces (expected, but the pools only read as water in the path tracer; worth a line in the docs).

Remaining `check` findings in `flat`/`flat_pt` (104 overlaps, 0 floating, 0 near-miss), all intentional lashing:

| pair | count | meaning |
|---|---|---|
| `leg/rod` <-> `chassis/rod` | 36 | three links per leg meet the rail at the fixed pivot |
| `crank/rod` <-> `leg/rod` | 24 | two links per leg ride the crank pin |
| `crank/rod` <-> `chassis/rod`, `chassis/ball` | 14 | crankshaft through frame bearings |
| `chassis/rod` <-> `crest/rod` | 9 | crest ribs lashed to the spine rail |
| `catenary` <-> crest rib, tip ball, knob, rail | 16 | guy lines tied off at both ends |
| `chassis/rod` <-> `mast`, `lug_*` | 5 | mast and lugs on the rail ends |

`specimen` reports 112 (the same plus 8 pairs that item 6 stops exempting).
`locus` reports 422 overlaps, 29 floating, 2 near-miss by construction: twelve ghost legs through one pivot and beads hanging in air.

## Language design feedback

**Loop closure.** The joint system is an open-chain forward-kinematics tree, so it cannot express a four-bar, let alone this linkage. Everything closed had to leave the joint system and become coordinate arithmetic, and because of items 4 and 5 it cannot come back: ports, `attach` and `span` only work on the rigid, non-linkage parts (mast, anemometer, guy lines). The legs are plain `rod`s between computed scalars. Consequences, both verified:

- `export` to glb emits one animation with 3 channels (`crank`, `whirl`, `crest`), one per `joint`. The twelve legs are not animated; they export as a frozen pose under a turning crankshaft.
- Verify, `query` and paths see 10 anonymous `rod:N` per leg instead of named links.

Two proposals, in order of ambition:

```studio
// (a) vector-valued fns with let, and a built-in two-circle solve
fn foot(th) = {
  let c  = vec2(LM*cos(th), LM*sin(th))
  let p1 = circ2(c, LJ, B, LB, side=-1)      // point at LJ from c and LB from B
  let p2 = circ2(B, LD, p1, LE, side=+1)
  ...
  p5
}

// (b) declarative dyads: the compiler does the closure and knows the links are bodies
linkage leg(th) {
  fix   B = (-LA, -LL)
  crank C about (0, 0) r=LM angle=th
  dyad  P1 from C len=LJ, from B len=LB side=up
  dyad  P2 from B len=LD, from P1 len=LE side=left
  ...
  port foot = P5
  link conduit C P1 r=TUBE          // each link is a rigid node -> exportable, attachable
}
```

(b) gives each link a transform node, so export could sample it like a joint, links could carry ports, and intended contact at the pins would be known to verify.

The smallest useful step is much smaller than either: let `port` and `span`/`attach` targets accept a point expression, as the doc already says they do.

**Returning values from a `def`.** I wanted `let s = solve th=...` then `s.foot`. A def has to be placed to have ports, and port positions are not usable as numbers in the same way as `fn` results, so the solve lives in `fn`s and is repeated as `let`s in the leg.

**Sharing a world between scenes.** Scenes can only share content through `def`s, and lights, sky, camera and `let`s cannot be shared at all. `flat` and `flat_pt` differ by two numbers and a `paint` but duplicate eight lines. Wanted: `scene flat_pt extends flat { sun ...; sky ... }`, or `--set SUN=2.4` const overrides on the CLI.

**State and time.** No derivative, integral or state is fine, but anything path-dependent must be closed-form. No-slip walking was possible only because the gait is `floor` plus a periodic function.

**Positional arguments.** Expressions as positional numbers need parentheses (`rod m (sg*cx) cy z1 ...`). A missing pair shifts every following argument, and with seven positional numbers the error would surface far from the cause. Named endpoints (`rod m from=(x,y,z) to=(x,y,z) r=`) would be safer for computed geometry.

## Scaling notes

- 366 lines stayed manageable because the mechanism is a pure function: one `def leg`, instanced 12 times in the beast and 12 times in the study, and one `def tide_flat` shared by two scenes.
- Compile time is dominated by `fn` evaluation, not geometry (0.3 s for 332 parts with 12 leg solves; 2.9 s with 500 extra solves). This is the first thing that would hurt at larger scale.
- Path tracing under GPU contention: 1280x720 at 96 spp took 120 s; the same scene at 960x540, 24 spp took 0.7 s earlier when the GPU was idle and 44 s at 32 spp when it was not. Raster frames went from 20 ms to ~1 s in the same conditions.
- Verify noise is the main scaling problem for truss subjects: the one real defect it found arrived among dozens of expected findings, and I post-processed `--json` to see categories. A built-in grouped summary (count per path-pattern pair) would help immediately.
- Debugging kinematics was done by ortho side view, onion skin and `query --time`. The only real bug of the session was in my external Python checker, not in the `.studio` file.

## Unfinished / known flaws

- Raster hero: sun shadows are blocky (item 2); the wall's own shadow shows as a darker band near the horizon; pools do not reflect.
- Path-traced `hero_pt.png` (64 spp) has the pool reflections and is the prettier frame, but the emissive sky wall dominates the lighting: the beast's sun shadows are faint and footprints read as pale wet marks rather than dark dimples.
- Mirrored legs slip ~3 cm per stance and dip up to 4-6 mm below the plane (one body trajectory serves two leg families).
- Footprints are flat dark discs, not dimples, and exist only for a fixed window of strides (enough for the 12 s timeline). They are faint in the raster hero.
- The sky is a cylinder wall: it ends above ~21 m and has an opening behind the camera, so a camera pointed elsewhere would show it.
- `play` covers t = 0..6 s (exactly one gait cycle, 24 frames, 640 px). I inspected three of the 24 frames, and did not assemble a video.
