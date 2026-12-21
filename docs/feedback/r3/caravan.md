# r3 caravan — "Salt Caravan at Dusk" (NPR stress test)

Author: Claude (agent `caravan`), round 3.
Scene: `examples/r3_caravan.studio`. Images: `renders/r3/caravan/`.

## Scene

A salt caravan arriving at a Sudano-Sahelian mudbrick caravanserai at dusk:
walled courtyard with a pointed-arch gate (one concave `extrude`), four tapered corner towers with projecting toron beams, pinnacled parapet, dome and lookout, hinged doors, a well with posts, beam, pulley, bucket and trough, five palms, salt-slab stacks and sack piles, five laden camels in a tied string plus one couched and one drinking, three robed handlers, near dunes, three hand-painted far ridges, a gradient sky wall, 70 stars and a crescent moon.

- 677 lines; about 1880 parts, about 424k triangles; compile about 0.5 s, raster frame 0.1–0.3 s at 1280×720.
- One `def World`, eleven `scene` screens: `hero` (tuned toon), `closeup` (toon under a `rig`), `turnaround` (for `sheet`), and the comparison set `lit`, `toon`, `cel`, `hatch`, `stipple`, `posterize`, `ink`, `outlines`.
- `def camel phase= kneel= neck= load=` is posable: 2-bone IK legs with a pacing gait driven by `phase`, a couched pose, neck pitch from raised to drinking, three load variants, and exported `muzzle` / `tail` ports.
- Features used: `const`, `fn`, `tex`, layered `mat` (`base`, `dust`), procedural `mat` blocks, `alpha_cut`, `def` with parameters, `let` part templates, `place` with handles, `attach ... offset=`, `span beam`, `span catenary` between ports of different instances, `port`, `joint` (v1 form, animated), `paint a -> b`, `mirror`, `radial`, `for`, `if`, `scatter`, `surface`, `extrude`, `lathe`, `tube`, `rod`, `band`, `disc`, `decal`, `rig`, `response` (all seven modes), `timeline`, `t`-driven def parameters, `verify`, `--pass` AOVs, `sheet`, `pathtrace`.
- Not used: `seat`, `project`, `sdf`, `subd`, `drape`, images/HDRI.

`grid_modes.png` tile order, row by row: lit, hero, toon / cel, ink, outlines / hatch, stipple, posterize.

Final `check` on `hero`: `overlaps=22, floating=0, near_miss_gaps=4`.
Eighteen are the lead ropes: each `span catenary` end is embedded in the thing it is tied to (5–37 mm into a camel's tail or halter ring, the port marker balls, the handler's hand). They are intended contacts; see "verify" below for why they cannot be silenced.
The other four overlaps and the four near-miss gaps are the `tail` port marker balls sitting in or just off the SDF camel skin (the marker workaround from issue 2; a marker on a curved SDF surface cannot be both touching and non-penetrating at a 2 mm tolerance without `project`).

## What worked well

- **First full compile succeeded.** A 400-line file written blind against the docs compiled and rendered on the first try after one doc mismatch was worked around. Error messages carry the def name and line.
- **Iteration speed.** Sub-second renders made this feel like sketching. I did a couple of dozen look iterations.
- **Toon + ink is a good-looking default.** With nothing tuned, the first frame already read as an illustration. Demodulated albedo means the palette is exactly the material colours, which is what an illustrator wants.
- **`shadow_tint` + `gi_weight`** are the two knobs that matter most. Dropping `gi_weight` to 0.45 pushed cast shadows into the bottom band so they took the violet tint; that single change made the dusk read.
- **Ports across instances.** `span catenary rope from c1.tail to c2.muzzle` with ports declared inside nested, rotated `at` scopes of a parametric def just worked, including when the neck pitch changes. This is the nicest thing in the language.
- **`t` in def parameters.** `place camel ... phase=(20 + t * 150)` re-solves the IK per frame; the ropes follow the bobbing heads. No special animation construct needed.
- **Concave `extrude`** handled the wall-with-arch outline with no boolean.
- **`paint a -> b`** for per-instance colour variants (robes, blankets) is concise and worked around `let x = place ...` too.
- **`check --json`** was easy to aggregate (I grouped findings by path with indices stripped; 247 findings collapsed to about 40 classes, most with one cause each).
- **`rig ... kind=sun`** on a group subject gave a usable close-up light in one go.

## Friction and issues (most severe first)

### 1. Far plane ignores `bounds=0` geometry, so backdrops are clipped

The camera far plane is `1.15 ×` the distance to the farthest corner of `world.bounds` (`crates/studio-ir/src/query.rs:57`), and `bounds=0` parts are excluded from those bounds. A sky wall, stars and far ridges marked `bounds=0` (as the docs recommend for backdrops) simply vanish with no diagnostic.

```studio
scene s {
  camera 0 2 20 0 2 0 40
  box mud 0 1 0 2 2 2
  group sky bounds=0 { surface sky_grad 24 8 (170*sin(u*240-120)) (v*120-10) (-170*cos(u*240-120)) flip=1 }
}
// sky wall is not drawn
```

Workaround: one bounded 1 m box at z=-420 resting on a `bounds=0` plane, which in turn wrecks `sheet` auto-framing, so `World` grew a `backdrop=0` switch and a separate `turnaround` scene.
Suggestion: compute near/far from all drawn geometry, and keep `bounds=0` meaning "ignore for framing and verify" only. Or allow `camera ... near= far=`.

### 2. `port name = (x, y, z) n=(...) t=(...)` is documented but not implemented

LANGUAGE.md §4 shows `port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)`.

```
Error: Compile error: in 'thing' line 4: port 'tip': expected frame reference or project(...), got '(2, 0, 0) n=(1,0,0) t=(0,1,0)'
```

`compiler.rs` (~2140) only accepts a frame reference or `project(...)`. Workaround used six times: place a 2–3 cm marker ball and export its `.center`. The markers are real geometry: they show up in verify (`muz_mk <-> catenary` overlaps) and in ink lines. Related: `place (ball red 0.03) 2 0 0` fails with `unknown part or def '(ball red 0.03)'`, so each marker needs a named template first.

### 3. Posterize drops dim emissive surfaces to black

With `response posterize { bands 4 }` (and still at `bands 6`) the whole emissive sky renders pure black while the brighter stars and moon survive; lit surfaces shift hue strongly (sand goes yellow/red, lilac ridges go magenta/grey). See `mode_posterize.png`. It looks like per-channel floor quantization of the final colour, so anything under the first step is zero and channels quantize independently. Quantizing luma and keeping chroma, or rounding instead of flooring, would make the mode usable.

### 3b. Path tracer ignores `alpha_cut`

The crescent moon is a `decal` with `alpha = sample(moon_t, u, v).r; alpha_cut = 0.5`. The rasterizer cuts it to a crescent; the path tracer draws the full 13 m quad as a white square in both `pbr` and `toon` (`pt_hero.png`, `pt_lit.png` versus `hero.png`). LANGUAGE.md lists `alpha_cut` as evaluated in the main PBR and shadow passes and promises dual-backend parity.

```studio
tex moon_t 128 { clear #000000; circle #ffffff 0.5 0.5 0.44; circle #000000 0.64 0.44 0.42 }
mat moon_m { color = #000000; metal = 1.0; emit_color = #fff2c8 * 3.0; alpha = sample(moon_t, u, v).r; alpha_cut = 0.5 }
// decal moon_m 62 74 -238 13 13   -> crescent in `render`, square in `pathtrace`
```

(The `tex` body above is condensed onto one line for the note; I did not test `;` separators inside `tex`.)

### 4. No unlit / shadeless material

Backdrops want "emit this colour, ignore lights". `color = #000000` plus `emit_color` still picks up a specular term and shadow-map visibility: my sky wall showed a hard diagonal band where the sun shadow frustum ended (visible in `aov_direct.png` and `aov_shadow.png`, which still treat the wall as a lit receiver). Workaround that hides it in the beauty pass: `color = #000000; metal = 1.0` (no diffuse, F0 = 0).
Suggestion: `base unlit` or `shade = 0`, also excluded from shadow casting/receiving and from ink if asked.

### 5. Verify: "same parent" suppression forces defs to be flattened

`ignore_same_parent = 1` only suppresses overlaps between direct siblings. As soon as a part of a body is factored into its own def, every intentional embedding is an error:

- `def camel_leg` thigh rods into the torso ellipsoid: 8 errors per camel, 56 total.
- `def tower` cylinders into the walls they are built into, `def pinnacle` cones into parapets, toron beams into masonry: about 60.

First check: `overlaps=163, floating=65, near_miss_gaps=19`. I got to 18/0/0, but only by deleting three defs and inlining them (`for li 4 { ...IK... }`, `for ti 4 { ...tower... }`). That is the wrong pressure: verification should not punish abstraction. Organic and masonry modelling is mostly deliberate interpenetration.
Suggestions: a `solid name { ... }` / `fused { ... }` scope whose contents (at any def depth) are one body for verify; or `verify { ignore_within = camel, caravanserai }` by path glob; or a per-statement `fuse=1`.

The real defects verify did catch were worth having: toron beams 27 mm off a tapered tower, the whole front course of beams floating because the wall was 0.45 m behind where I thought (see 7), a bucket hanging in mid-air, 5 mm gaps in the salt stacks.

A tied rope cannot pass: `span catenary` ends at the port position, which is inside or on the target, so every rope end is an overlap > tol. A `span ... embed=` allowance or "span ends are contacts" rule would fix it.

### 6. `hatch_scale` units, default, and resolution dependence

- Docs: "`hatch_scale` (1..128): screen-space density". The shader (`common.wgsl` ~351–386) clamps to a minimum of 2 and uses `px * hatch_scale * 0.045` (hatch) or `* 0.055` (stipple) as frequency in cycles per pixel.
- The value used in `v2_surveyor_lookdev.studio` (14) is 0.63 cycles/px: beyond Nyquist. On large flat areas it aliases. My first stipple at `hatch_scale 18` produced 60-pixel moiré rosettes across the ground; hatch at 14 was a faint texture, not strokes. Usable values at 1280 px wide are about 2–4, i.e. the bottom of the range.
- Because the pattern (and `ink_width`) is in pixels, the same file looks different at different output sizes: I had to set `ink_width 2.4` for the 1920 hero versus 1.6 at 1280. Both dependences are read from the shader and the option's pixel unit; I did not render one fixed setting at two sizes to compare.
- Suggestion: express both relative to image height (e.g. `ink_width 0.15%`, `hatch_period 1.2%`), and clamp frequency below Nyquist.

### 7. `extrude` depth is centred on Z, not stated

`extrude M depth ...` is centred on the local XY plane (±depth/2). I assumed 0..depth; 20 beams floated 4 m "above ground" in verify until I worked it out from the findings. One sentence in the docs would do. Same for `cyl` (centred on its position, as it turned out) and `band thickness=` (inward or outward?).

### 8. `joint` children are in the enclosing frame, not pivot-relative

With `joint door_l -1.40 0 -0.95 0 1 0 angle { box timber 0.66 1.6 0 ... }` I expected the box at 0.66 m from the hinge. It is at x=0.66 in the def frame and rotates about the pivot, so both door leaves ended up together in the middle of the gate. Docs do not say either way. Verify did flag it (`door_l/box <-> door_r/box 90 mm`), which is how I noticed.

### 9. Default screen is the last `scene` in the file

`render file.studio` without `--screen` rendered `outlines`, the last scene, not the first. I would expect the first, or `main`, or an error listing the screens.

### 10. `scatter` target is a group prefix, and the "ground" group contained more than ground

`scatter ground count=46` spread 46 tufts over the near surface, three ridge sheets and a 1100×500 m far plane, i.e. nowhere visible. I had to wrap the one surface in `group forecourt { ... }`. Fine once known; a path form like `scatter ground/surface:1` or a `within=(x0,z0,x1,z1)` region would help. Scattered instances also count toward world bounds, so they dominate `sheet` framing.

### 11. Emissive glow dither in PBR

In `response pbr`, bright emissive parts (stars, moon, `emit × 2.4–3`) get a dotted halo that looks like dithered bloom (`mode_lit.png`, `mode_outlines.png` top-left). It is absent in the stylized modes. There is no documented switch for it.

### 12. Smaller things

- `sky #hex ambient fog`: the flat sky colour cannot be a gradient, hence the sky wall. `sky { top: horizon: }` would remove my largest workaround.
- No way to share a scene body: eleven scenes repeat the same `sky/sun/light/camera/place` lines. `scene toon extends base { response ... }` would cut 60 lines.
- `response` blocks accept `;`-separated options on one line (undocumented; I guessed and it worked).
- `response pbr { ink_width 1.8 }` works as an "outlines only" look. Worth documenting, since the brief I was given listed "outlines" as a mode.
- Def parameters are numeric only; a material parameter (`def camel blanket=blanket_red`) would replace `paint` wrappers.
- `rand(i)` is the only seeded randomness I found in def scope; it worked as `rand(seed)`.
- `mirror z` keeps the original (good) but the docs only show `[keep=1]` without saying it is the default.

## NPR controllability report

**Global vs per-material.** Everything in `response` is per scene. There is no per-material or per-group override. Things I wanted and could not do:

- exclude the sky and far ridges from ink (they get a silhouette line whether wanted or not; here I liked it);
- heavier line on the camels than on the architecture;
- no shading bands on the ground but bands on figures;
- hatch only in shadow on the walls, flat colour on figures.

What you can do per material is the palette (albedo passes through) and "unlit by hack" (issue 4).

**Line weight.** One global `ink_width` in pixels, one `ink_color`. No distinction between silhouette, crease and material-boundary lines, no depth-scaled weight, no taper. `ink_depth_tol` and `ink_normal_tol` are global thresholds. Thick lines (cel at 2.2 px, hero at 2.4) hold up well on big forms.

**Hatch direction/density.** Fixed in the shader: three screen-space directions (+45°, −45°, horizontal) switched on at tone thresholds 0.72 / 0.45 / 0.22. `hatch_scale` is the only control. No direction control, no surface-following strokes, no per-material angle. Being screen-space, it would swim under camera motion (I did not render a moving-camera sequence, so that is an expectation from the code, not an observation). At a sane scale the hatch reads as a tone screen laid over full colour rather than as drawing; it still multiplies the albedo, so there is no paper-and-ink look available.

**Palette control.** Good on the surface side, weak on the light side. `bands`, `softness`, `shadow_tint`, `gi_weight`. There is no explicit ramp (colour per band), no per-band threshold, no highlight tint, and the tone mapping still desaturates: saturated material colours come out pastel. I darkened and saturated every albedo to compensate.

**Where it breaks.**

- *Thin and distant parts:* stars (2–5 px) are swallowed by their own outline: in `hero` they turn dim plum-red, in `cel` (2.2 px navy ink) they become dark dots. Palm fronds turn into solid ink scribble at distance (cel especially). Lead ropes and beams survive as lines, which is right.
- *Interpenetrating primitives:* every ellipsoid-ellipsoid intersection inside a camel gets a crease or material line (blanket through torso, load against flank), which reads as a see-through body on the nearest camel.
- *Low sun:* quantization is on irradiance, so a ground plane at 13° sun elevation sits in one band whether lit or shadowed unless `gi_weight` is lowered. In `cel` with 2 bands and default gi the entire forecourt fell into the dark band; with `gi_weight 1.6` it flipped to the light band and the camel shadows are the only dark shapes.
- *Band boundaries on gently curved terrain* wander as long soft streaks (right-hand dune in `cel`).
- *Procedural albedo:* fbm mottling in the mud material is not quantized, so it shows as soft airbrushed blotches inside otherwise flat cel fills. Posterize is the only mode that quantizes it, and it does so harshly.
- *Shadows:* cast shadows are soft-edged from the shadow map and stay soft inside hard bands (`softness` does not sharpen them). Long shadows at low sun show stair-stepped, smeared edges (`aov_shadow.png`).
- *Emissive:* passes through unstyled in all modes except posterize (issue 3).

**Mode-by-mode, as an illustrator.**

| mode | verdict |
| --- | --- |
| toon | Best. Three bands + tinted shadow + coloured ink is a finished look. |
| cel | Usable with 2 bands and a heavy line; very sensitive to `gi_weight`. |
| ink | A lighter, high-key toon. Pleasant, close to `toon`; not a black-and-white ink drawing as the name suggests. |
| outlines (`pbr` + ink) | Works; good for technical views. |
| hatch | Subtle tone screen at usable scales; aliasing at documented scales. |
| stipple | Halftone dots read well at `hatch_scale 4`; moiré above about 8. |
| posterize | Broken for this scene (black sky, hue shifts). |

**Raster vs path tracer.** One frame each of `hero` (toon) and `lit` at 960×540 (`pt_hero.png`, `pt_lit.png`). Bands, shadow tint and ink match the raster look closely; the path-traced toon has slightly softer, grainier band edges at 32 spp and its ink reads heavier because `ink_width` is in pixels. One real mismatch: see issue 3b.

## AOV passes (hero camera)

Files: `aov_albedo.png`, `aov_normal.png`, `aov_direct.png`, `aov_shadow.png`, `aov_indirect.png`, and `grid_aov.png`.

Usable as look-dev diagnostics, and for rough relighting or masks. Not sufficient for real compositing:

- **No emission pass.** Emissive-only surfaces are black in albedo and absent elsewhere, so the sky, stars, moon, lantern and windows cannot be rebuilt from the passes. `albedo × (direct + indirect)` reconstructs only the lit surfaces.
- **No alpha, depth, object/material ID, or ink pass.** The outline is baked into `final` only. An illustrator would want the line layer separately above all else. (`--mode depth` exists as a debug view, but it is display-normalized.)
- **8-bit tonemapped PNG.** `direct` and `indirect` are not linear radiance, so multiplying them back does not reproduce `final`. No EXR or 16-bit output.
- **Passes ignore `response`.** They are the PBR intrinsics; there is no "banded lighting without albedo" pass, which is the one a toon compositor would grade.
- **Unlit-by-hack surfaces still show in `direct` and `shadow`** as lit receivers with the shadow-frustum edge across the sky.
- `shadow` is clean on near geometry and would work as a matte for tinting shadows in post. `normal` is clean and antialiased. `indirect` is nearly flat (ambient with mild AO) under a plain `sky`.

## Language design feedback

- **Poses want named presets.** `kneel=1` as a float flag plus `if kneel < 0.5 { ... } else { ... }` works but is clumsy. Enum-like parameters (`pose=walk|kneel|drink`) or boolean literals would read better.
- **IK is expressible but verbose.** Twelve `let` lines of trigonometry per leg. A `span limb mat from A to B l1= l2= bend=(dir)` (two-bone span with a pole vector) would cover legs, arms, lamp arms and cranes.
- **A def cannot return values other than ports.** I recomputed hand positions in two places. `port` of a literal frame (issue 2) is most of the fix.
- **Blobby bodies.** Characters built from overlapping ellipsoids need a cheap "union these into one skin" that also removes internal ink lines. `sdf` would do it but changes the authoring style and cost; a `fused { ball ...; ball ... }` scope that both verify and ink treat as one object would be enough.
- **Per-object response overrides**, e.g. `group heavens ink=0 bands=0 { ... }` or `mat x { ink_width = 0; response = flat }`.
- **Explicit ramps:** `response toon { ramp #3a2c66 #b8704a #f2c690 at 0.25 0.6 }`.
- **Line classes:** `ink_silhouette 2.4; ink_crease 1.0; ink_material 0.8`, with optional `ink_scale distance`.
- **Sky gradient and a horizon haze colour** as first-class sky options; aerial perspective by distance in stylized modes (a `fog` that tints toward a chosen colour per depth band rather than physically).
- **Scene inheritance** for look variants.

## Scaling notes

- Organisation by `def` + one `World` + thin scenes held up at 677 lines. The pressure against defs from verify (issue 5) is the main structural problem; the file is flatter than I would like.
- Compile stayed at 0.3–0.5 s to 1900 parts; verify at about 90 ms. No slowdowns.
- Verify noise was high at first (247 findings) but tractable once aggregated by path class. The CLI prints 25 lines and "+175 more"; a built-in grouped summary would save everyone the script.
- Debugging placement is done by render. I lost the most time (four iterations) on a "ghost quad" in the sky that turned out to be my own far ridge poking through my own sky wall; `--mode normal` plus deleting one statement at a time found it. A `query` that answers "what is at pixel x,y" would have found it in one step (I did not try `query pick`; it may already do this).
- Path tracing at this scale is far slower than raster: 960×540 took 71 s at 48 spp in `pbr` and 223 s at 32 spp in `toon` (the GPU was shared with another agent's job at the time, so treat these as upper bounds).

## Polish pass (after the first report)

Changes, all in the final file and the re-rendered `hero.png`, `mode_*.png`, `grid_modes.png`, `grid_aov.png`, `aov_*.png`, `closeup.png`, `walk_strip.png`, `sheet.png`:

- **Camel skin is one `sdf` smooth union** (torso, hump, chest, neck, head) instead of overlapping ellipsoids and a tube. This removed the internal ink lines and the "see-through" look, and the form reads far less like primitives. It confirms the earlier point: ink treats every primitive as an object, and `sdf` is currently the only way to say "one skin". Costs: `sdf` has spheres and capsules only (no ellipsoid, so the torso is a capsule), and no transforms inside the block, so the pitched neck is twelve `let` lines of hand rotation. Raster time for the 1600×900 close-up went from about 0.1 s to 1.3 s on first render (seven res-40 SDF meshes, rebuilt per animation frame because the pose depends on `t`).
- **Stars are painted in the sky material** with `voronoi(...).dist` / `.cell` instead of 70 emissive balls, so there is no geometry to outline. They are now clean in every stylized mode. This is a workaround for the missing per-object `ink=0`.
- **Camels and handlers advance** with `place camel (x + vx * t) 0 (z + vz * t) ...`; `t` works in `place` positions as well as def parameters, and the catenary ropes follow. Speed is matched to stride by hand (0.57 m/s); there is no foot-planting, so feet slip slightly within a stance.
- **Handlers** gained shoulders, a sash, feet, a turban tail, wider sleeves and a second hand.
- **Courtyard** now has a shade arcade with awning, a date palm (visible over the wall in the hero), stores, lanterns and a couched camel.

New friction from this pass:

- `sdf` needs an ellipsoid primitive and a way to use `at`/rotation inside the block (or to pass a frame), otherwise posable limbs mean manual trigonometry.
- An SDF part has no useful surface ports for small attachments: I re-tuned the tail marker position three times by reading verify distances. `project(...)` onto the skin is the intended route; I did not have time to switch to it.

## Unfinished / known flaws

- Camel legs are still straight tapered rods with ball joints; the load and blanket still intersect the skin with visible lines on the nearest camel.
- Handlers glide rather than walk (no legs under the robe), and the lead handler faces backwards toward his camel while moving.
- Feet slip slightly during the walk cycle.
- `pt_hero.png` and `pt_lit.png` predate the polish pass (old camels, ball stars, square moon); they were not re-rendered.
- Grass tufts and stones from `scatter` are barely visible at hero distance.
- A dark dune-crest band crosses the bottom edge of the hero frame; it is terrain, but reads as a vignette.
- The mud fbm mottling is blotchy inside flat toon fills.
- 22 verify overlaps and 4 near-miss gaps remain (rope tie-ins and tail port markers, explained above).
- The moon is a white square in the two path-traced frames (issue 3b); I left them in as evidence.
- Only one path-traced frame per backend mode pair was rendered (toon and pbr); the other five modes and the AOV passes were checked on the rasterizer only.
