# Round 3 feedback — `yatai` (night-market noodle cart)

Author: Claude (agent), written for the language designer.
Scene: `examples/r3_yatai.studio`. Images: `renders/r3/yatai/`.

## Scene

"Moon Rabbit Ramen": a wooden two-wheeled noodle cart on a wet back street at night.
Counter with three ramen bowls (noodle nests, egg, nori, chashu, narutomaki, scallions), chopsticks, bottles,
a steaming stockpot with a projected enamel tag, hanging ladles, noren curtains, three swaying paper lanterns,
three stools, an A-frame chalkboard menu, a cat, crates, bucket, gas bottle with hose, a draped tea towel,
a vending machine, two neon signs, an AC unit, posters, a roller shutter, a lit window, two utility poles,
a street lamp, eight overhead wires and two festoon strings of coloured bulbs.

- 797 lines, 297 parts, 86,038 triangles, 3 screens (`main`, `counter`, `toon`).
- 16 authored `light`s + 3 rig lights (19 of the 32-light cap), 14 emissive materials.
- Compile ≈ 0.15 s, raster frame ≈ 0.1–0.4 s, `check` ≈ 13 ms verify. Path trace 1440×900 @ 220 spp ≈ 104 s with the GPU to itself, 233 s while other agents were rendering.
- `check` is clean on all three screens (0 overlaps, 0 floating, 0 near-miss) at `tol_mm=1.5 gap_mm=6`.

Features used: 10 `tex` canvases (text, loops, `if`, `poly`, `ellipse`), layered `mat` (`base`, `extends`, `grime`, `wear`),
procedural shader mats with `sample`, `brick`, `fbm`, `luma`, time-animated `emit`;
`def` with params, `let` part templates + `place`/`attach` (with `offset`), `span rod`, `project(...)` + `attach` to the hit frame,
`joint ... at` with animated angle (lantern sway), `drape` (XPBD towel), `surface` with `t` (rippling noren), `tube` with per-point radius,
`lathe`, `sdf` smooth-union (cat), `catenary`, `radial`, `decal`, `rig` (world frame), `response toon`, `verify`, `timeline`,
`query --path`, AOV `--pass direct`, and both renderers.

## What worked well

- **Iteration speed.** Sub-second compile+render made it natural to look at an image after every edit. This is the single best property of the tool.
- **`check` output.** Paths, mm metric, contact point and a ready `view(cuts=...)` per finding. I went from 24 findings to 0 in two passes without guessing. The numbers were always right (e.g. "12.50 mm" was exactly my half-height mistake).
- **`query --path "**/p_fl"`** printed world bounds and settled a port-basis question in one call (see friction 9).
- **`tex` typography.** Menu, fascia, vending machine and neon signs took minutes and read cleanly; `max_w` auto-fit and `align` are the right knobs.
- **`project` + `attach`** onto the curved pot placed the part correctly first try (orientation and texture needed fixes, see friction 8), as did `span rod` between two post ports.
- **`decal` works as a `let` template** with ports, so artwork can be `attach`ed like any part. Not documented; found by trying.
- **`response toon`** on this scene is the best-looking raster output of the three screens (`toon.png`): ink outlines make the dark wires and cart frame readable where PBR loses them at night.
- **Lights inherit `at`/`def` transforms**, so a `Lantern` def can carry its own light. Good.
- **Path tracer wet ground.** A single `asphalt` mat with an fbm puddle mask driving `rough`/`coat` gives convincing reflections of stools, signs and bulbs (`hero.png`).

## Friction and issues (ranked)

### 1. `light` "radius" is a hard range cutoff, not an emitter size — lights silently do nothing (doc gap, high impact)

Doc: `light #hex x y z radius [power] [shadow=1]`. I read `radius` as bulb size and wrote

```studio
light #ff6a30 0 -0.3 0 0.25 1.6 shadow=0      // lantern
light #ffa040 3.85 4.55 -1.25 0.12 9.0        // street lamp
```

All 12 lights contributed nothing and the first render was lit only by ambient; no warning.
`common.wgsl::evalLightAtten` shows `radius` is the distance at which the light reaches zero.
I had to read shader source to find this.
Suggest: rename to `range=`, document the falloff law, and warn when `radius` is smaller than the distance to the nearest surface.

### 2. Positional arguments are whitespace-split, so `a + b` is several arguments (confusing error)

```studio
decal poster_mat -1.45 + k * 0.42 1.55 -2.995 0.36 0.54
// Error: Compile error: in 'Street' line 14: invalid arguments for shape 'decal' (got 15 args)
```

Fix is `(-1.45+k*0.42)` or removing spaces. This hit 22 lines of my first draft (I mechanically stripped spaces with a script).
The reference never states the rule; `tex` examples use bare identifiers only. It also applies to `key=4 * sin(k)` option values.
Two further problems with the message: the line number is **relative to the enclosing `def`**, not the file
(doc claims "exact line numbers in diagnostics"), and it does not say which token started the surplus.
Suggest: file line numbers, and either require/hint parentheses ("did you mean `(-1.45 + k * 0.42)`?") or parse greedy infix.

### 3. `alpha` channel is ignored by both renderers; no soft translucency

```studio
mat steam_mat {
  color = #fff4e4
  rough = 1.0
  alpha = 0.10
}
```

Renders as solid white in raster and path trace. `trans=0.93 ior=1.0` also reads as an opaque white solid in raster.
There is no way to make steam, smoke, haze or a soft glow card. I fell back to thin emissive `tube` wisps.
`alpha` is listed as a surface channel without saying it only matters with `alpha_cut`.

### 4. `lathe` and `cyl` side UVs are mirrored: sampled text reads backwards from every viewpoint (bug)

```studio
tex lbl 256x128 {
  clear #e02808
  for i 2 { text #2a0a04 (0.25+i*0.5) 0.50 0.42 "MEN" align=center weight=0.2 max_w=0.36 }
}
mat lm {
  color = sample(lbl, u, v)
  rough = 0.7
}
scene main {
  sky #808890 0.6
  camera 1.2 0.2 1.2 0 0 0 30
  lathe lm 0.055,0.17 0.10,0.16 0.145,0.10 0.165,0 0.145,-0.10 0.10,-0.16 0.055,-0.17 n=28
  at 0.5 0 0 { cyl lm 0 0 0 0.12 0.3 n=28 }
}
```

Both show "ИƎM" at default view and at `--az 200`. `decal` and `box`-front text are correct.
Workaround in the scene: a left-right symmetric lantern crest. `sample(lbl, 1-u, v)` would also do.

### 5. Verifier: a part four contacts away from ground is reported `floating`, even while also reported as overlapping its neighbour (bug)

```studio
mat m #888888 rough=0.5
def C {
  let post_p = box m 0.06 1.12 0.06
  let base = place post_p 0 0.56 0
  let p2 = place post_p 1 0.56 0
  let rail = span rod m from base.right to p2.left r=0.008 segs=8
  for k 2 {
    at (0.3+k*0.3) 0.56 0 {
      ring m 0 -0.012 0 0.012 0.003 n=12
      rod m 0 -0.014 0 0 -0.25 0 0.004
      ball m 0 -0.2735 0 0.024
    }
  }
}
scene main {
  box m 0 -0.05 0 4 0.1 4 bounds=0
  group cart { place C }
}
```

```
[Warning/Floating] cart:1/C:1/ball:1 <-> box:1 | 262.50 mm
```

The ball touches the rod (0.5 mm overlap). Deleting the `ring` (rod hangs straight from the rail) makes the finding disappear.
Moving the ball up to overlap the rod by 4 mm yields **both** `Overlap rod:2 <-> ball:2 | 4.00 mm` and `Floating ball:2`.
I did not read the verifier source; the hop-limit explanation is a guess from these three runs.
The reported partner (`worktop` / `box:1`) is the nearest *other* large part, which sent me looking in the wrong place.
Workaround: removed the hook rings.

### 6. `ambient` is far stronger than its scale suggests and is not tinted by a near-black sky

`sky #05070d 0.05 0.012` plus `rig { ambient 0.05 }` lit the whole street flat mid-grey; puddles and light pools vanished.
`0.008` gives night. Examples use `0.2–0.42` for daylight, so I expected `0.05` to be nearly black.
Related: sky `ambient` and rig `ambient` both exist; the doc does not say which wins or whether they add.

### 7. `port name = (x, y, z) n=(...) t=(...)` is documented but rejected (doc/impl mismatch)

```studio
port roof_front = (0, 2.195, 1.10) n=(0, -1, 0) t=(1, 0, 0)
// Error: Compile error: in 'Cart' line 26: port 'roof_front': expected frame reference or project(...), got '(0, 2.195, 1.10) n=(0, -1, 0) t=(1, 0, 0)'
```

Copied from LANGUAGE.md §4 (`port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)`). I dropped the port.

### 8. `box` faces have no 0..1 UVs, and a `project` frame's tangent is not "up" (doc gaps)

```studio
tex tag_tex 128x96 {
  clear #f2ead6
  rect #b02a20 0.05 0.07 0.90 0.86
  rect #f2ead6 0.09 0.13 0.82 0.74
  text #b02a20 0.50 0.40 0.30 "SOUP" align=center weight=0.18 max_w=0.7
}
mat tag_mat {
  color = sample(tag_tex, u, v)
  rough = 0.6
}
mat steel #b8bcc2 rough=0.4 metal=0.5
scene main {
  sky #808890 0.6
  camera 0.1 0.05 1.0 0 0 0 30
  let pot_p = cyl steel 0.19 0.30 n=36
  let pot = place pot_p 0 0 0
  let tag_p = box tag_mat 0.11 0.08 0.004
  let tag_f = project(pot.front.p + pot.front.n * 0.2, on=pot, dir=-pot.front.n)
  let tag = attach tag_p.back to tag_f
  box tag_mat 0.4 0 0 0.11 0.08 0.004
}
```

Both boxes show a blank cream face with a sliver of red at one edge: a 11 cm box face samples only a corner of the texture
(UVs look metric rather than per-face 0..1). The doc does not describe UVs for any primitive except `disc` and `decal`.
Separately, the attached tag comes out portrait (rotated 90°): the hit frame's `t` is not world-horizontal on a vertical cylinder wall.
Working version in the scene: plain plate with `spin=90`, then a `decal` template attached to `tag.front` with `spin=180 offset=(0,0,0.002)`
(without the offset the decal z-fights the plate; with `spin=0` it is upside down).
Suggest: document per-primitive UVs, add `uv=fit` on `box`, and give `project` an `up=(0,1,0)` hint so the frame is predictable.

### 8b. Raster bloom is a sparse-tap kernel: small bright sources grow "flowers" and dotted streaks

Festoon bulbs (`ball`, r = 3 cm, `emit 2.6`) render as six-petal rosettes; chrome stool legs and steel ladles under point lights
get vertical trails of red/white dots (`raster_main.png` around the stools and the left festoon; worse at `emit 7`).
I lowered every `emit` and raised chrome roughness from 0.08 to 0.5 to contain it, which costs the wet-chrome look.
A separable blur or a way to set `bloom=0` per scene would fix it.

### 9. Canonical port tangent/bitangent are not documented, so `attach ... offset=(dx,dy,dz)` is trial and error

On a `.top` port, `offset=(-0.96, -0.38, 0)` lands at world `z = +0.38` (b = −Z). I named my posts front/back by guess,
then mis-"corrected" them after a misleading floating report, and only `query` settled it.
A table of `(t, b, n)` per canonical port in §4 would remove this. A world-axis offset option (`world_offset=`) would be easier still.

### 10. Primitive positions are centres; the doc never says so

`cyl M x y z r h` and `box` are centred on `y`, while `lathe`/`extrude`/`sdf` are in authored coordinates.
Half of my first-pass overlaps were `h/2` errors (pot sunk 12.5 mm into the worktop). One sentence in §5 would do; a `base=1` flag
(origin at bottom face) would suit props that stand on things.

### 11. `check`/`render` default to the **last** scene

`check` reported on `toon` until I reordered the file. Not documented; I expected the first scene or one named `main`.

### 12. `ignore_same_parent` default

The doc's `verify` example shows `ignore_same_parent = 1`, but with no `verify` block sibling overlaps inside a `group` are reported:

```studio
mat m #888888 rough=0.5
scene main {
  box m 0 -0.05 0 2 0.1 2 bounds=0
  group g {
    box m 0 0.5 0 0.1 1.0 0.1
    ball m 0 1.02 0 0.05
  }
}
// [Error/Overlap] g:1/box:1 <-> g:1/ball:1 | 30.00 mm
```

Fine behaviour, but say what the default is.

### 13. Minor

- Raster local-light shadow maps are coarse: the wheel's shadow on the cart body is visibly stair-stepped in `counter.png`.
- `--az/--el` orbit is the only CLI camera override; for close-ups I copied the file to scratch and `sed`-ed the `camera` line. `--camera "ex ey ez tx ty tz fov"` would help.
- `sheet` frames `bounds=0` geometry (22 m ground) so the subject is small, and the rig's lights show up as stray pools on the ground in the top view.
- `drape` over a 2 cm bar produces a crumpled rag rather than a hanging towel; fine here, but I could not tell from the doc which of `w`/`d` is X or Z or what the rest pose is.

## Raster vs. path tracer on the same frame

Compare `raster_main.png` with `hero.png`, and `counter.png` with `pt_counter.png`, `raster_direct.png` with `pt_direct.png`.

| Aspect | Rasterizer | Path tracer |
|---|---|---|
| Wet asphalt | Matte dark ground with light pools; puddle mask only changes darkness. No reflections of geometry or emitters. | Mirror-like puddles reflecting stools, bucket, signs. This is the look the scene was designed for. |
| Emissive geometry | Glows (bloom) but lights nothing; every glow needs a hand-placed `light`. | Emitters also illuminate, on top of the paired `light`s, so signs/lanterns count twice: whole frame is brighter and hazier, wall is lifted. |
| Bloom | Present, with artefacts (issue 8b). | None; neon reads flat and bulbs are plain dots. |
| `shadow=0` lights | No shadow: lantern light passes through the counter and lights the cart front. | Appear to cast shadows anyway: cart front is much darker. I inferred this from the images, not from source. |
| Noren (`base cloth`, `trans=0.06`, `emit=0.05`) | Pale periwinkle, looks back-lit. | Deep navy, opaque. |
| Glass bottles | Flat tinted translucency, background visible undistorted. | Tinted, milky, little visible refraction at 64 spp. |
| Noise / cost | Clean, 0.1–0.4 s. | Fireflies remain at 220 spp (≈ 104 s at 1440×900); 32–96 spp is visibly speckled in dark regions. No denoiser or radiance clamp that I could find. |
| Exposure | Darker, higher contrast. | Roughly a stop brighter in mid-tones. I tuned light powers as a compromise; neither is ideal. |

The practical consequence: a night scene cannot be tuned once for both back ends.
The biggest single lever would be raster screen-space or planar reflections for low-roughness surfaces,
then making emissive contribution consistent (either raster gets emissive-as-light for small emitters, or the path tracer can exclude emitters from NEE when a paired `light` exists).

## Polish-pass experiments on path-trace noise

Two A/B runs at 640×400, 32 spp, same frame, compared by eye:

- Setting `emit = 0` on all small emissive geometry (festoon bulbs, lamp bulbs, neon tubes) left the speckle essentially unchanged, so small emitters are not the main firefly source here.
- Cutting dry-asphalt `coat` 0.55 → 0.12, `coat_rough` 0.22 → 0.45 and sign/vending `emit` by about a third also changed noise and overall brightness only slightly. The second variant is what shipped.

The speckle is concentrated on the glossy/bumped ground and persists at 300 spp, so I suspect specular sampling of the point lights on low-roughness bumped surfaces, but I did not confirm this.
Emissive area also contributes little to overall brightness compared with the `light`s, which weakens my earlier "double counting makes the frame brighter" explanation: the brightness gap to raster is more likely indirect bounce.
A radiance clamp (`--clamp`) or a denoise option would be the practical fix for night scenes.

## Language design feedback

- **Emitters and lights should be one statement.** Every lantern, bulb, sign and window is authored twice (emissive mat + `light`), with independent colours and powers that drift apart. Proposed:
  ```studio
  ball bulb_warm 0 0 0 0.03 glow=1.2 range=4     // emits a light at the part centre, colour from the mat's emit
  ```
  or `light from <part> power= range=`. Festoons would also need this to be affordable: 20 bulbs is 20 of 32 lights, so I lit two strings with four stand-in lights.
- **`light` needs keyword options**: `range=`, `power=`, `size=` (soft shadows), and a spot/cone form for the street lamp and vending machine. Six positional numbers is where issue 1 came from.
- **Materials cannot take per-instance parameters.** Five noren panels wanted five different glyphs from one banner texture (`u` offset by panel index); two bowl colours needed an `if` duplicating a whole `lathe` profile; three bottle kinds triplicate profiles. Proposed: `paint` with uniforms (`paint noren_cloth(panel=k) { ... }`) or `mat` parameters, and letting a `let` profile (point list) be reused across `lathe` calls.
- **No named point lists / profiles.** The bowl profile appears three times verbatim. `let bowl_prof = profile 0.045,0 0.05,0.012 ...` would remove that.
- **Mixed placement vocabularies.** Inside one `def` I used `place x y z`, `attach ... offset=`, bare positional primitives, and `at {}`. Bare primitives and `at` are fastest for dressing; `attach` was worth it only for the centred stack (body → worktop → posts). The moment a relation was off-centre I needed the undocumented port basis (issue 9) and went back to coordinates. Handles from bare primitives (`let pot = cyl ...` both placing and naming) would let `project`/`span` be used without restructuring into template + place.
- **A `hang` relation** (inverse of `seat`: sweep upward to contact, or attach `.top` to a point on a rod/catenary at parameter `u`) would have covered lanterns, ladles, the work lamp, festoon bulbs and the noren, all of which I positioned by arithmetic. `span catenary` returning a handle with `.at(u)` frames would give festoons for free.
- **`bounds=0` doubles as "verification exempt"**, which I used for free-floating steam and festoon bulbs. That works but conflates framing with physical intent; `verify=0` (or `floating=ok`) would say what is meant.
- **Night exposure has no control.** There is no `exposure`/EV on `scene` or `camera`; the only levers are every light's power and `ambient`. A scene-level `exposure ev=` (applied identically in both back ends) would have saved most of my lighting iterations.
- **`rig` at night.** The rig is designed around a key on the subject; here the "key" is a dozen practicals and the rig is only a faint moon/rim wash (`ev=-6`). It worked, but `ev` has no documented reference point, so `-2.6 → -5 → -6` was guesswork. Also the rig's rim/fill lights cast visible coloured pools on the ground away from the subject (see `sheet.png` top view).
- **Diagnostics** should use file line numbers everywhere (issue 2).

## Scaling notes

- Organisation by `def` (Lantern, Stool, Wheel, Bowl, Bottle, Cart, Cat, MenuBoard, Vending, Street, Festoon, World) held up well to ~800 lines. Sharing one `World` def across three `scene`s kept screens in sync; only `sky`/`camera`/`response` differ.
- Compile + raster stayed under half a second throughout, so scene size never changed how I worked.
- Verify noise was low and every finding but one (issue 5) was a real mistake. Auto-generated instance names (`cart:1/Cart:1/kitchen:1/lathe:4`) became hard to map back to source as the kitchen filled up; I had to count `lathe` statements. Printing the source line of each part in findings would fix that.
- The 32-light cap is the real scaling limit for this kind of scene.
- The longest time sink was lighting, not modelling: issue 1 (dead lights), issue 6 (ambient), then balancing raster against path trace.
- I read source twice: `compiler.rs` for `light` argument handling and the 32-light cap, and `common.wgsl`/`studio.wgsl` for attenuation and bloom.

## Unfinished / known flaws

- All images in `renders/r3/yatai/` were re-rendered from the final file (hero: path trace 1440×900, 300 spp, 198 s).
- Raster hero frame has no puddle reflections and shows bloom rosettes on the festoon bulbs and dotted streaks near the stool legs (issue 8b).
- Path-traced hero still has fireflies in dark regions and reads brighter/hazier than intended for night.
- Steam is five thin emissive tubes and reads more like wire than vapour (issue 3).
- Lantern crest is a symmetric rabbit mark because text is mirrored on `lathe` (issue 4).
- The towel is a crumpled lump; the crates use a slotted colour pattern rather than modelled slats; bottles have no labels.
- Overhead wires are nearly invisible against the dark wall in PBR (they read well in `toon`).
- Lantern lights are attached inside the sway joint; I did not verify that the light position animates with the joint, only that the lantern geometry and noren move between `t=0` and `t=1.5` (`raster_main.png` vs `raster_t1p5.png`).
- Not exercised: `seat`, `scatter`, `drop`, HDRI, glTF/USD export, `turntable`/`play`.
