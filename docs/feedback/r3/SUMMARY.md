# Round 3 feedback — consolidated

Sources: thirteen field reports in this directory.
Nine long sessions: `rome`, `moon`, `yatai`, `loom`, `ofrenda`, `glass`, `walker`, `tidepool`, `caravan`.
Four 15-minute sessions whose authors were given a one-page pitfalls sheet first: `portus`, `dig`, `synth`, `ice` (section 8).
Scenes ranged from 201 to 6350 parts and 265 to 1150 lines.

Evidence labels:

- **re-run**: reproduced for this summary with `target/release/spatial-studio` on a minimal file; the output shown is the actual output.
- **source read**: the cited line was opened for this summary and says what is claimed.
- **reporter, source**: the reporter says they read the source; not re-checked here.
- **reporter, inferred**: deduced by the reporter from renders or output only.

"n/13" is the number of reports that hit or raised the item.
The four short sessions avoided several known problems on purpose, so for those items "hit" counts are a floor.

## 1. Confirmed bugs, by severity

### B1. `-x ** n` parses as `(-x) ** n` — silent wrong geometry (1/13 hit: glass; dig, ice and portus wrote `(0 - x)` throughout to avoid it)

```studio
mat a #888888 rough=0.5
scene main {
  group hh { box a 9 0 0 1 (10+-2**2) 1 }
  group gg { box a 5 0 0 1 (10-2**2) 1 }
}
```

**Re-run**: `query --path hh` gives `size 1.000,14.000,1.000`; `gg` gives `size 1.000,6.000,1.000`.
In glass, `exp(-((v - c) / w) ** 2)` became `exp(+x²)` and every vessel became a disc tens of metres wide; the only symptom was 147 unrelated verifier overlaps.
Fix: precedence change, or a compile error for unparenthesised `-x ** n`.

### B2. Camera far plane, sun shadow map and auto-framing are all derived from the in-bounds box (8/13: moon, walker, caravan, rome, loom, portus, dig; ice kept its backdrop in bounds to avoid it)

What the code does (**source read**, plus one **re-run** below):

- `world.bounds` is the union of instances with `include_in_bounds` (`bounds=0` clears it); if no instance is in bounds it falls back to all instances (`crates/studio-ir/src/compiler.rs:492-506`).
- Authored camera: `View::perspective` sets `far = 1.15 × |max(|bounds.min − eye|, |bounds.max − eye|)|`, the distance from the eye to the farthest corner of the in-bounds box, and `near = far / 2000` clamped to 5–250 mm (`crates/studio-ir/src/query.rs:52-66`). Nothing else limits depth.
- Sun shadows: `View::ortho(world.bounds, sun_dir, 1.08)` (`crates/studio-render/src/lib.rs:499`). The map is a square centred on the in-bounds box, side = 1.08 × its larger projected extent seen from the sun; depth runs from 1.75 box-diagonals toward the sun to 2.5 beyond the centre (`query.rs:34-50`). Lookups outside the map return fully lit (`studio.wgsl:313`). `studio-render` has no reference to `include_in_bounds`, so every instance is drawn into the shadow map and into every view.
- `sheet`, `turntable`, `--az/--el` and `--ortho`: all four views are `View::ortho(world.bounds, …)` or a perspective orbit at `1.45 ×` the in-bounds diagonal from its centre (`lib.rs:890-893`, `:931`; `studio-cli/src/main.rs:209-232`). The authored `camera` is used only when none of `--az`, `--el`, `--ortho` is given.

So `bounds=0` never removes a part from drawing or from shadow casting. It only shrinks the box that the far plane, the shadow map and the auto-framed views are fitted to. The reports' observations all follow from that:

| Observation | Holds when |
|---|---|
| `bounds=0` backdrop vanishes in raster (walker, caravan, moon, portus; rome's emissive sky walls) | its view depth exceeds 1.15 × the eye-to-farthest-in-bounds-corner distance. Small subject, near camera, far backdrop. Walker: ground cut at ~13 m. Portus: 45 m scene, headland at 80 m. |
| `bounds=0` buttes at 20–35 m and ground to 140 m "not clipped" (dig) | the in-bounds box is large relative to backdrop distance. Dig's in-bounds apron is 28 × 24 m; from its camera I estimate `far` ≈ 31 m from the scene file (not measured). Near faces of the buttes are inside that; the ground beyond it is cut, hidden behind the buttes or read as a horizon. |
| `bounds=0` occluders do not cast sun shadows (loom's attic roof and walls) | the occluder, seen from the sun, lies outside the square fitted to the in-bounds box. Loom's sunlight cut-off "at about the loom's bounding-box top" is the edge of that square. |
| `bounds=0` buttes do cast shadows (dig) | they fall inside that square and depth range, which is likely with a 28 m in-bounds apron and a low sun. |
| Marking far geometry `bounds=0` makes shadows crisp (dig); adding a far in-bounds marker makes them blocky or absent (walker, moon, portus at 45 m) | the map's texels are spread over the in-bounds box only. |
| `sheet`/orbit "frame `bounds=0` geometry" (dig, yatai) | they frame the in-bounds box; `bounds=0` parts are still drawn at full size, so a large in-bounds apron plus tall buttes makes the subject small. Portus item 8 describes it correctly. |
| Path tracer shows the backdrop that raster clips (rome, portus) | reported from images; path-tracer ray limits not checked here. |

**Re-run** (`camera 0 1.5 7 0 1 0 50`, one in-bounds 1 m box at the origin, everything else `bounds=0`): computed `far` is 8.7 m. A red box 7.5 m from the eye is drawn; a blue box 11 m away and a yellow tower 27 m away are absent; the 160 m ground ends in a false horizon. The red box and a pole standing beside the in-bounds box cast no shadow; the in-bounds box does. `sheet` of the same file frames the 1 m box and draws the red box cropped at the panel edge.

Workarounds in use all damage something else: far in-bounds markers (walker, caravan, moon) stretch the shadow map and auto-framing; moon forced the sun onto the X axis; loom put its room in bounds, which broke `sheet` and put the room into `verify`; dig split its ground into an in-bounds apron and four `bounds=0` slabs, leaving a seam.

Proposed: far plane from all drawn geometry; shadow frustum from camera frustum ∩ casters, or cascades; `camera ... near= far=`; `sun ... shadow_extent=` / `shadow_focus <group>` (moon, dig); a diagnostic when drawn geometry lies beyond `far`.

### B3. v2 `joint NAME at (x, y, z)` ignores the enclosing translation (2/13: glass, ofrenda; portus avoided joints because of it)

```studio
mat a #888888 rough=0.5
mat b #c04020 rough=0.5
def an {
  box a 0 0.50 0 1.30 1.00 0.80
  joint lid at (0, 1.0, -0.40) axis=(1, 0, 0) angle=(-14) { box b 0 1.03 0.01 1.32 0.06 0.82 }
}
scene main {
  box a 0 -0.05 0 8 0.1 8 bounds=0
  group g 0.75 0 -1.78 { an }
}
```

**Re-run**: `[Error/Overlap] g:1/an:1/box:1 <-> g:1/an:1/lid:1/box:1 | 60.00 mm`.
With the v1 form `joint lid 0 1.0 -0.40 1 0 0 (-14)`: `overlaps=0`.
Ofrenda hit it with `at 0 3.02 0.45 { joint sway_a at (0, 0, 0) ... }` (inferred from renders).
Cause not located in source. Glass also reports `local=1` making it worse in both forms.

### B4. Path tracer ignores `alpha_cut` (5/13: rome, moon, ofrenda, caravan, ice)

Raster cuts the texture out; `--pathtrace` draws the full quad.

```studio
tex moon_t 128 {
  clear #000000
  circle #ffffff 0.5 0.5 0.44
  circle #000000 0.64 0.44 0.42
}
mat moon_m {
  color = #000000
  metal = 1.0
  emit_color = #fff2c8 * 3.0
  alpha = sample(moon_t, u, v).r
  alpha_cut = 0.5
}
// decal moon_m 62 74 -238 13 13   -> crescent in `render`, square in `pathtrace`
```

Seen on `decal`, on `surface` (ofrenda's flags, ice's aurora with a procedural `alpha`), and with sampled and unsampled alpha.
Cause not located in source; not re-run here.
`cutout_mesh` path-traces correctly (ofrenda) at about 64k triangles per ornament.

### B5. Path tracer shadow rays treat transmissive surfaces as opaque (2/13: glass, tidepool)

Everything under `trans=0.96` water gets no sun/rig light (tidepool); clear glass casts solid grey shadows (glass).
Both read `evalDirectNEE` in `pathtrace.wgsl` (**reporter, source**; images agree). Related, from glass:

- Surfaces with `trans >= 0.85` receive no direct light. **Source read**: `pathtrace.wgsl:379` and `:660`.
- Tint is per interface, not per path length. **Source read**: `pathtrace.wgsl:477`, `throughput *= mix(vec3f(1.0), pbr.color, 0.35);`.
- Default `--bounces 5` renders thin-wall vessels near-black; glass used 12 (`cmp_bounces5.png` vs `cmp_bounces12.png`).
- Emissive geometry is not importance-sampled (reporter, source; no isolating test).

Workarounds: point lights 8 mm under the water sheet (tidepool); an emissive-only hero screen (glass).

### B6. `seat` finds no support on ordinary targets (1/13: moon; dig steered away from it)

```studio
mat a #888888 rough=0.8
mat b #c04020 rough=0.6
scene main {
  let g_p = box a 10 0.2 10
  let ground = place g_p 0 1 0
  let crate_p = box b 0.6 0.4 0.6
  at 2.5 3 1.5 { let c1 = seat crate_p on ground }
}
```

**Re-run**: `Compile error: in 'main' line 5: seat: no support surface found on 'ground' within max_dist=10.000m`, and the same with the box at `0 -1 0`.
Moon's guess that it works only when the target is below the origin is therefore not supported.
`compiler.rs:1954` starts the sweep from the target centre; the failure was not traced further.
Moon's original target was a `surface` terrain. `seat` does work in `examples/v2_surveyor_lookdev.studio`.

### B7. Verifier `floating` findings: wrong partner and distance, and some false positives (7/13)

**Misleading partner and distance** (yatai, glass, portus, ice). A part that touches nothing is reported against some distant part, and the millimetre figure is the distance to that part, not the gap to fix:

- portus: a head 40 mm above its torso → `Crane:1/ball:1 <-> Crane:1/Wheel:1/band:1 | 1349 mm`.
- ice: a box 40 mm above a `bounds=0` ice disc → `Floating ... 574.78 mm`.
- glass: a pendant shade → `<-> bench_g/roll/rod | 1504 mm`.

Wanted: "nearest neighbour X at N mm".

**False positives** (causes reporter-inferred):

- Contact chain depth (yatai): ball on rod on ring on rail is `Floating ... 262.50 mm`; without the ring it is clean; pushed 4 mm into the rod it is both `Overlap` and `Floating`. Repro in `yatai.md` item 5.
- Budget exhaustion (loom): 1120 long diagonal rods took `floating` from 19 to 1814 with `capped=0`. Reporter read `crates/studio-ir/src/verify.rs` and believes the contact-graph stage has its own unreported budget. Not confirmed; 10 000 pegs did not trigger it.
- Single instances: 1 antefix of 78 identical (rome); 19 of 80 `ball`s embedded in a 1.8 mm card while `cyl`s pass (loom); one `span catenary` of 34, which cleared when its enclosing `group` was removed (synth).

Same-parent sibling contact does count as support, and `bounds=0` walls act as support (glass, after fixing a handle that really touched nothing).

### B8. Verifier treats a hollow `lathe` as solid (1/13: synth)

A lamp socket inside a hollow lathe shade is `overlap ... cyl:2 <-> lathe:1 | 57.5 mm` though they touch only at the neck. Reporter-inferred: the closed profile or hull is treated as filled.

### B9. Mirrored UVs on `lathe` and `cyl` sides (1/13: yatai)

Sampled text reads "ИƎM" from every viewpoint; `decal` and `box` front are correct. Repro in `yatai.md` item 4. Not re-run. Workaround `sample(t, 1-u, v)`.

### B10. `tube` shades much darker than `rod` with the same material (1/13: dig)

`tube bone 0.035 x,0.2,z:0.045 ...` renders dark grey beside cream `rod bone ...` under the same sun; the material has `grime 0.5` and `dust`. Not isolated: flipped normals, or baked cavity on tubes feeding `grime`. Suggested repro: one `tube` and one `rod` side by side, with a `grime` material and a plain one.

### B11. Path tracer ignores `deform` / `deform_x|y|z` (1/13: tidepool)

Kelp sways several centimetres in raster and is at rest in the path tracer.

### B12. Stylized response defects

- `posterize` drops dim emissive surfaces to black and shifts hue (caravan; reporter infers per-channel floor quantization).
- `toon`/`posterize` drop emissive flames (ofrenda); caravan and ice say emissive passes through `toon` unstyled. Unresolved.
- `toon` drops the sun's cast shadows (moon).
- `toon` ink floods bump-mapped surfaces (tidepool; inferred: edge detector sees the bumped normal).
- Ink treats every primitive as an object, so overlapping primitives of one body show internal lines; one `sdf` smooth union is the only way to say "one skin" (caravan, confirmed by rebuilding its camels).

### B13. Raster bloom artefacts on bright emitters (5/13: yatai, ofrenda, caravan, ice, synth)

Rosettes and dotted streaks on 3 cm bulbs (yatai), spikes on flames (ofrenda), dotted halo on stars (caravan), coarse plus-shaped blocks of about 8 px around windows at `emit_color × 3.2`, unaffected by removing the paired lights and gone at × 1.3 (ice), a blocky patch on a VU window (synth).
Yatai read the shader and describes a sparse-tap kernel; ice describes an unfiltered low-resolution buffer.
Absent in `toon`. No `bloom=0` switch.
Ice's repro: a 3 cm `box` 1.5 cm proud of a dark wall with `emit_color` above about 3.

Separately, moon sees dotted streaks of bright pixels in black sky above thin upright parts in raster only; swapping `rod` for `cyl` did not remove them. Unexplained.

### B14. Smaller confirmed defects

| Defect | Reports | Evidence |
|---|---|---|
| `check file \| head` panics: `failed printing to stdout: Broken pipe (os error 32)` | rome, loom, tidepool | reporter output |
| `f.p.x` works as an `at` coordinate, fails as a primitive coordinate (`unsupported field access '.x'`); `let q = f.p` then `q.x` works | tidepool | reporter output |
| `smooth(hi, lo, x)` with reversed edges works on GPU, zero in a CPU scatter body | ofrenda | inferred |
| `drape` cuts through convex collider edges (61 mm into a step corner); finer grids do not help | ofrenda | check output |
| `camera` accepts `t` and `fn`s but not scene `let`s (`unknown variable 'bx'`) | walker | reporter output |
| Composite def's derived `bottom` port is not its resting face | tidepool | render |
| A def containing only lights cannot be placed: `part 'Lights' produced no geometry` | synth | reporter output |
| Fog skipped one material (a `sweep` with a one-line `fbm`/`bump` mat stayed at full contrast) | portus | render, no repro |
| Path-traced look changes with output resolution (paler and hazier at 1600×1000 than at 1280×800, same spp) | rome | by eye; cause not found |
| `sun` strength 2.2→6.0 and sky ambient 0.10→0.30 barely change the image in either renderer | rome | by eye |
| `wear`/`grime` on large flat boxes gives marbled blotches (per-vertex baked edge/cavity on coarse meshes, inferred) | synth | render |
| `alpha_cut` shells show near-black interior faces through the holes | ice | render |
| High-frequency `bump` aliases into sparkle at distance; stripe patterns above ~20 cycles alias | dig, tidepool | render |
| Raster local-light shadow maps are visibly stair-stepped | yatai, glass, synth | render |
| Red/orange fringes on silhouette of bump-mapped thin `lathe` | moon | render |
| Two-colour shorthand `mat x #a #b fbm(...)` renders far lighter than the hex values | rome | not investigated |
| One path-traced frame showed a `decal` texture cropped; the final trace of the same decal was correct | loom | not reproduced, possibly a stale cache |

## 2. Doc / implementation mismatches and undocumented behaviour

| Topic | `LANGUAGE.md` says | Implementation does | Reports | Checked here |
|---|---|---|---|---|
| Literal port | §4 line 192: `port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)` | `port 'tip': expected frame reference or project(...), got '(0, 1.2, 0) n=(0, 1, 0) t=(1, 0, 0)'` (`compiler.rs:2152`). `port lug_end at x y z n 0 1 0 t 1 0 0` works per loom. | 8/13 hit (all nine long sessions but ofrenda) | re-run; doc and source read |
| `span` endpoints | line 219: "two 6-DOF port frames (or 3D points)" | `unknown port or frame reference '(2, 1, 0)'`; also for `let p = vec3(...)` | rome, loom, walker | re-run; doc read |
| SDF rounded box | line 288: `box x y z w h d [round]` | `sdf box expects 6 arguments (x y z sx sy sz), got 7` (`compiler.rs:5169`) | moon, loom, ofrenda, tidepool | re-run; doc and source read |
| `light` radius | line 377: `light #hex x y z radius [power] [shadow=1]`, no meaning given | Hard cutoff range: `r = clamp(dist / radius, 0, 1)`, `w = 1 − r²`, `w² / (K + 4r²)` (`common.wgsl:59-64`). Bulb-sized radii light nothing, silently. `examples/challenge_4_conservatory.studio` uses 0.30 and 0.25. | yatai, ofrenda, glass, tidepool | source read |
| Default screen | not stated | Last `scene` in the file | 9/13 hit | re-run: `main` then `second` checks `'second'` |
| Diagnostic line numbers | line 6: "preserving exact line numbers in diagnostics" | Compile errors give the line within the enclosing `def`/`scene`/`mat`/`tex`; syntax errors are file-relative; name collisions have no location | rome, moon, yatai, loom, ofrenda, tidepool, dig | re-run: `in 'th' line 3` for file line 4 |
| Whitespace in positional args | line 87: "whitespace-tolerant expressions" (control-flow bullet) | Positional arguments and `key=value` values split on whitespace: `box a q - 0.1 0.5 0 0.2 0.2 0.2` → `invalid arguments for shape 'box' (got 8 args)`. Same in `tex` draw commands. | 5 hit (yatai, loom, ofrenda, tidepool, walker); portus, dig, ice call the required parentheses a third to a half of their punctuation | re-run; doc read |
| `check` exit status | reports cite CLI help saying overlaps give non-zero | Exits 0 with `[Error/Overlap]` findings. Statements in loom, walker and dig that it exits non-zero are wrong for this binary. | moon | re-run: exit 0 with one Error/Overlap; also measured as 0 on all thirteen scenes |
| `ignore_same_parent` | line 390: "skip sibling overlaps inside the same non-root group/def" | On by default, but the scene-wide common path prefix is stripped first, so a group that is the only thing in the scene counts as root. Same model: 104 overlaps in one scene, 112 alone, 172 under one def. | walker (source: `effective_parent`), yatai | re-run: `group g { box; ball }` alone reports the sibling overlap |
| `check` coverage | — | Default `check` is geometry-only; a `tex` error passes `check` and fails `render`. `check --full-compile` catches it. | ofrenda | re-run, both ways |
| `check --time` | — | Exists (`--time <TIME> [default: 0]`); loom reported it missing | loom | `--help` read |
| `check` findings cap | — | Text prints 25 then "+N more"; `--json` caps at 200 (`--max-findings`) | rome, ofrenda, caravan, tidepool, synth, dig | `--help` read |
| `bounds=0` | recommended for backdrops | See B2: affects far plane, shadow-map fit, auto-framing, verification and grounding, not drawing or casting | 8/13 | source read, re-run |
| `--az/--el`, `--ortho` | not stated | Discard the authored `camera` and orbit the in-bounds box centre at 1.45 × its diagonal, 45° fov | portus, dig, ice, yatai, loom, walker | source read: `studio-cli/src/main.rs:209-232` |
| Default sun | not stated | A scene with no `sun` gets a 2.8-strength sun | ofrenda, glass | not checked |
| `alpha` | listed as a surface channel | Ignored without `alpha_cut`; only `trans > 0` enters the blended pass (ofrenda read `studio-render/src/lib.rs`). No soft translucency. | yatai, ofrenda, moon, ice | not checked |
| `alpha_cut` | "evaluated in both main PBR and sun/local shadow passes" | True for raster; path tracer ignores it (B4) | 5/13 | not checked |
| Block `mat` on one line | `layer` grammar is written with `;` separators | `mat m { color = #ff3020  emit = 4.0 }` → `unexpected character '=' in expression '#ff3020 emit = 4.0'`. `response` blocks do accept `;` (caravan). | rome, synth, ice | reporter output |
| `place` argument | — | Needs a named template: `place (box a 0.1 1 0.1) 0 0.5 0` → `unknown part or def '(box ...)'` | loom, ofrenda, caravan, synth | reporter output |
| `sdf sdiff` | structure not stated | First child is the base, the rest are subtracted; a lone child gives `sdf sdiff needs >= 2 children` | dig | reporter output |
| `for i a..b` | not stated | Inclusive: `0..7` is 8 iterations | portus | reporter output |
| `cyl M x y z r h top_r` | — | Optional positional `top_r` silently accepted; a bevel attempt gave flared bollards | portus | reporter output |
| `catenary` `sag` | no semantics | Units and reference undocumented; always world −Y, so cables on a tilted panel sag into it | synth | — |
| `drape` defaults | line 305: `nx=18 nz=18 steps=50` | 16/16/45; `nx`/`nz` clamped to 48 and `steps` to 120 silently | ofrenda | source read: `scatter.rs:144-145` clamp to `(4, 48)`; defaults not checked |
| `scatter` defaults | line 306: `count=32 min_dist=0.1 smin=0.8 smax=1.2` | 24 / 0.0 / 0.85 / 1.15; `count` clamped to 2000 silently; body variables `i`, `sx_pos`, `sy_pos`, `sz_pos` undocumented | ofrenda | doc read; code not checked |
| `mirror` | line 299: `[keep=1]` as if opt-in | Keeps the original by default | walker, caravan, ice | doc read |
| `joint ... [local=0\|1]` | lines 234-236, no semantics | `local=0` leaves children in parent coordinates; children are not pivot-relative | walker, glass, caravan | doc read |
| `hatch_scale` | "(1..128): screen-space density" | Clamped to ≥ 2; `px * hatch_scale * 0.045` cycles/px, so the example value 14 is past Nyquist. Usable at 1280 px: about 2–4. | caravan (source: `common.wgsl` ~351–386) | not checked |
| Port tangent basis | not stated | `offset=(dx,dy,dz)` is in the port's `(t, b, n)`; on `top`, `t=+X`, `n=+Y`, `b=−Z` | rome, yatai, ofrenda | not checked |
| Primitive origins | not stated | `box`, `cyl` centred; `extrude` centred on depth; `lathe`/`sdf` in authored coords; `lathe` takes no position | yatai, rome, caravan, moon | not checked |
| UV conventions | only `disc` and `decal` described | `box` UVs are metric; `surface`/`decal` are 0..1 | yatai, loom, ofrenda, synth | not checked |
| `beam` / `span beam` `w`/`h` | no orientation rule | On an X-running beam `w` is vertical, `h` horizontal | rome | `query` output in report |
| `rand` | listed, no signature | `rand(seed)` works; three authors hand-rolled `sin`/`fract` hashes because they could not trust it | moon, caravan, portus, dig, ice | — |
| Def call syntax | `def <name> [param=default ...]`, no call-site example beside `place` | — | dig | — |
| Rotation order of `rx/ry/rz`, `rz` sign, `sun dx dy dz` sense | not stated | — | loom, rome, portus | — |

**Magnitudes.** No reference value is documented for any lighting quantity, and each cost renders (9/13):

| Quantity | What authors found |
|---|---|
| `light` power | `900` for a fill 20 m away whites out the frame; `2.5` still too strong (portus). Candle-scale lights sit near `0.05` (ofrenda). |
| Sky `ambient` | `0.05` is flat mid-grey at night and `0.008` is night (yatai); `0.30` washes near-black materials to grey, `0.05` needed (ice); examples use 0.2–0.42 for daylight. |
| `sun` strength | `0.55` washes a blue-hour scene, `0.12` needed (ice); `3.8` blows out under AgX, `2.3` right (moon); 2.2→6.0 barely changes rome's image. |
| Fog | `0.012` whites out at 30 m and `0.0012` is still heavy (portus); `0.006` erases everything past 20 m, `0.0004` suits 60 m (rome). |
| `emit_color` | Above about 1.5 in red, hue is lost to pale peach in both renderers; a glowing gather had to be authored under-driven with a near-black base colour (glass). Above about 3, raster bloom blocks (ice). Relation to light power unstated (ice). |
| Rig `ev`, rig `ambient` | Doc example values overexpose; values found by trial range from −6 to 0.9 (yatai, ofrenda, walker, tidepool). Whether sky and rig `ambient` add is unstated (yatai, loom). |
| `bump` | 0.012 in examples, 0.7 needed on terrain (moon). |
| Noise | `fbm` is 0..1 (tidepool assumed −1..1); ranges of `noise`, `ridged`, `voronoi().*` unknown. |

Ice's request: a table of sensible daylight / dusk / night values, and a statement of whether exposure is automatic.

Undocumented features that work (keep and document):

- Material names as `def` parameters (`def arch_bay m=ashlar_aged`, `tent=anemone_green`) — rome, tidepool. Glass, caravan and ice asked for exactly this, believing parameters are numeric only.
- Def call with parentheses as a template: `attach nudibranch(len=0.050).bottom to n1` — tidepool.
- `t` in geometry expressions, def parameters, `place` positions and `camera` — loom, walker, tidepool, caravan, portus, synth.
- `for`, `let`, `fn` and `t` inside `sdf` blocks — tidepool.
- `decal` as a `let` template with ports — yatai.
- `&&` / `||` in `if` — moon.
- `;`-separated options in `response` blocks; `response pbr { ink_width 1.8 }` as outlines-only — caravan.
- Lights inside `def`s inherit transforms — yatai, ofrenda, rome, ice.
- `at f.p { ... }` with a vector position — tidepool.
- An implicit `bottom` port on defs — rome, tidepool (derivation rule unknown).
- `hull { box ...; box ...; box ... }` for faceted bodywork — ice.

## 3. Raster vs path tracer divergences

| Aspect | Raster | Path tracer | Reports |
|---|---|---|---|
| `alpha_cut` | honoured, including shadows | ignored: full quad or sheet | rome, moon, ofrenda, caravan, ice |
| Far `bounds=0` backdrop | clipped beyond the in-bounds far plane (B2) | visible | rome, portus |
| Transmissive shadows | glass casts none | glass/water fully opaque to `sun`/`light`/`rig` | glass, tidepool |
| `trans` body | alpha blend with Fresnel boost, no refraction, milky | refraction; framing shifts | glass, tidepool, yatai |
| Glass colour | lighter than swatch | darker than swatch (per-interface tint) | glass |
| Emissive geometry | glows, lights nothing; needs a paired `light` | lights the scene | yatai, glass, walker, rome, ice, synth |
| `shadow=0` lights | no shadow | appear to cast shadows anyway (inferred from images) | yatai |
| Exposure | reference | about a stop brighter; walker needed a second scene with weaker sun, ambient 0.02 and darker albedo. Yatai's A/B runs point to indirect bounce, not emitters counted twice, as the cause. | yatai, glass, walker |
| Reflections on smooth surfaces | none | present | yatai, walker, moon, portus |
| Bounce light | none; interiors read grey | present | loom, rome |
| Sun shadows at low elevation | faint or blocky at 45 m scene size | clean | portus, walker, caravan |
| Local-light shadows | stair-stepped | clean | yatai, glass, synth |
| Bloom | present, with artefacts (B13) | none | yatai, ice |
| `bump` | visible | missing (moon) or much weaker and smeared by the denoiser (tidepool) | moon, tidepool |
| `deform_*` | applied | ignored | tidepool |
| Low-sun terrain | smooth | staircase terminator on facets | moon |
| Thin parts | alias into moiré | 2 mm threads nearly vanish | loom |
| `ink_width` | pixels | pixels, reads heavier at lower resolution | caravan |
| Noise | none | fireflies persist at 220–300 spp on glossy bumped ground under point lights; setting small emitters to 0 did not change it; no radiance clamp, no `--no-denoise` | yatai, tidepool |

Agreement was close for an all-diffuse outdoor scene with no emitters or glass (dig).
Yatai, glass, walker and tidepool each conclude that a scene cannot be lit or framed once for both backends; three keep duplicate screens.

Both backends: no depth-based absorption for water or glass (glass, tidepool); bright emitters lose hue (see Magnitudes).

## 4. Verifier (`check`)

All thirteen reports say the verifier found real modelling errors and should stay. The problems are noise and expressiveness.

### 4.1 No way to declare intent (13/13)

Remaining findings in every non-clean scene are intentional: pins and axles (loom, walker, portus), ball-and-socket joints (moon: 49 of 53), masonry embeds (rome, caravan), fused organic bodies (tidepool: 165), rope ends tied into targets (caravan, rome, walker, portus), plugs seated in sockets (synth: 136 of 143), bones and pegs buried in ground (dig: 307), props resting in snow (ice: 116), stacked sacks and butted blocks (portus: 75), cloth on a beam (loom, ofrenda).
`tol_mm` is global, so raising it hides real defects (walker).
`bounds=0` is used as the opt-out (yatai, loom, ofrenda, ice), which also changes framing, grounding and the shadow fit (B2).

Proposals:

```studio
verify { allow "drive/rod" in "drive/lever/*" }                 // loom
verify { allow leg/** <-> chassis/** }                          // walker
verify { allow anemones/** <-> rockwork/** max_mm=15 }          // tidepool
verify { allow_overlap skeleton quarry }                        // dig
verify { ignore "**/Cables/p*" }                                // synth
verify { ignore_within = camel, caravanserai }                  // caravan
group bouquet overlap=ok { ... }   group sacks overlap=ok       // ofrenda, portus
group skeleton embed_in=quarry { ... }   embed a in b           // dig, portus
group octopus fuse=1 { ... }      solid name { ... }   fused { ... }   // tidepool, caravan
rod iron ... fit=through   embed=1   contact=1   contact=ok     // loom, rome, walker, ice
pin a to b      mate pa with jack      socket/plug port kinds   // walker, loom, synth
verify=0 / floating=ok   separate from bounds=0                 // yatai, loom, glass, ice
ignore_joint_neighbours = 1                                     // moon
```

Three shapes recur: path globs in the `verify` block (loom, walker, tidepool, caravan, moon, dig, synth), a scope or group attribute (caravan, tidepool, ofrenda, portus, dig), a per-part flag (loom, rome, walker, ice). A relational statement that both creates and exempts the contact (`pin`, `mate`, port kinds) is the fourth.
`span` ends should count as contacts with their port targets (caravan, loom, walker, rome); portus would exempt rope-like primitives under a radius.

### 4.2 `ignore_same_parent` is too shallow and context-dependent (8/13)

Direct siblings only. Factoring a limb, window, flower or rib into its own `def` turns every embed into an error: rome 1013 first-run overlaps, ofrenda 108 for one bouquet, caravan about 116, dig 79 inside its skeleton. Caravan and ofrenda inlined defs to pass; rome moved geometry so nothing is embedded.
The prefix-stripping makes results depend on what else is in the scene (walker).
Wanted: "same enclosing def instance, any depth".

### 4.3 `floating` quality

See B7 and B8. Budget exhaustion must not become `floating`; contact-stage exhaustion must show in `capped=`; report the nearest neighbour and the real gap.

### 4.4 Output at scale (9/13: rome, loom, ofrenda, walker, caravan, tidepool, portus, dig, synth)

The default text lists the 25 largest findings, which in these scenes are all intended; real `floating` items were found by `grep` (dig, synth, portus). Each of the nine wrote the same script: bucket `--json` findings by path pair with indices stripped. Wanted as the default:

```
126 × insula/box ↔ insula/window/box, worst 35 mm
```

Also: sort `floating` first (portus); source line, part names or loop index in paths, since `box:7` or `rod:856` cannot be mapped back (yatai, loom, ice); a per-top-level-group part count, to notice a group lost in a refactor (synth); a sanity warning for a part with bounds of 80 m (glass); avoid doubled paths like `skeleton:1/skeleton:1` (dig).

### 4.5 Other

- `check` verifies one screen per run and defaults to the last one.
- Exit status is 0 regardless of findings (section 2), so `check` cannot gate a build today. If it becomes non-zero, 4.1 has to land first.
- Loom asks for `check --sweep N` over the timeline; `--time` exists.
- Verify cost was never a problem: 55 ms at 1501 parts, 19 ms at 40 000 rods, except loom's 560 ms case tied to B7.

## 5. Language design feedback

### 5.1 Expressions and `fn`

- **Positional expressions need parentheses** (8/13). Proposals: greedy infix parsing; comma-separated positionals as an alternative form (portus, dig, ice); unary minus on an identifier as one token (dig); an error that names the token ("argument 2 `q` is followed by `-`; wrap it in (...)"); named endpoints `rod m from=(x,y,z) to=(x,y,z) r=` (walker); `surface ... x=... y=... z=...` (ofrenda); named optional arguments such as `top_r=` (portus).
- **`fn` is scalar and single-expression** (4/13: loom, walker, tidepool, moon). Every 2D/3D result is twin functions with duplicated bodies.

  ```studio
  fn foot(th) = {
    let c  = vec2(LM*cos(th), LM*sin(th))
    let p1 = circ2(c, LJ, B, LB, side=-1)
    p1
  }
  let (y, z, phi) = chain_at(s)
  ```
- **`fn` evaluation is slow** (2/13). Walker: 500 four-deep calls add 2.6 s (looks like call-by-name expansion; inferred). Moon: a 168×110 `surface` calling `hgt` three times per vertex costs 12.5 s of 13 s, repaid on every screen and `play` frame. Wanted: call-by-value, `let` inside `surface`, mesh cache across frames, `heightfield M nx nz size fn`.
- **Precedence** of unary minus vs `**` (B1).
- **Missing small things**: ternary (ofrenda; the error could suggest `choose`), `pi` outside `mat`, `%` and `//` (loom), half-open ranges `0..<7` (portus), booleans/enums for parameters (rome, caravan), records or pose blocks (moon), named point lists for `lathe` profiles (yatai), documented `rand`/`hash` (5/13), CLI `--define NAME=value` (moon, walker).
- **`surface` silently rebinds `u`, `v`**, shadowing def parameters (walker).

### 5.2 Ports, `attach`, `span`

Praised wherever used (section 6). The gaps:

- **Ports do not scale past hand-named handles** (rome, synth — the two scenes that tried ports on repeated structure). A handle bound in a `for` cannot leave the loop, and there is no array of handles, indexed handle or indexed port name. Synth's 24 modules export `out0`/`out3` that nothing can consume; its 34 loop-generated cables re-derive jack positions from shared `fn`s and place a plug part there to get a frame — "coordinate placement with a port-shaped veneer", with nothing checking that the `fn`s and the def agree. Rome's balcony is fixed at four posts written out by hand.

  ```studio
  let mods = for id 24 { place Module ... }                          // synth
  span catenary red from mods[ia].jack[ka] to mods[ib].jack[kb]
  port jack[k] = j.front                                             // inside a for, in the def
  port("Cabinet/Module:11/j2").front                                 // path lookup; check already prints these
  let posts = for i n { attach post_p.bottom to deck.top offset=(x0 + i * dx, -z0, 0) }   // rome
  ```
- **Computed points cannot enter the relational system** (8/13 via the literal-port mismatch). Every author placed dummy geometry (marker balls, knobs, sole discs, plugs) that then appears in verify and ink. Portus, working in coordinates, hoisted both rope ends into top-level constants and subtracted group offsets by hand, and proposes named points: `point jib_head = (x,y,z)` readable as `crane.jib_head` in any coordinate slot.
- **`offset=` basis** (3/13): publish a `(t, b, n)` table per canonical port; add `offset_local=` / `world_offset=` / `offset_world=`.
- **Ports from bounds** for `diff`/`lathe`/`surface` defs: `port top = bounds.top` (rome). SDF parts have no useful surface ports for small attachments (caravan). Document how a def's implicit ports are derived (rome, tidepool).
- **`place` needs a named template** (4/13); yatai wants `let pot = cyl ...` to both place and name. `project(..., on=<template>)` should say "unplaced template; use `place`" (tidepool).
- **`span`**: `lead=0.03` to leave each port along its normal before curving, `cap_a=plug_p` end parts, `sag_dir=` (synth). `attach plug_p.bottom to s2.out3` then spanning plug tops is the working idiom for cables on tilted panels.
- **`project`**: `up=` for a predictable tangent (yatai); a height lookup usable in `sweep` expressions (tidepool).
- **`seat`**: `seat <part> on ground at=(x, z) [align=normal]`, `contacts=wheels` (moon); `on ground x z { ... }` (moon); the inverse, `hang` (yatai).
- **Things along a curve** (5/13): curves as values with `.frame(u)` (tidepool), `path` + `along` (loom), `along NV x=spx(u) z=spz(u) align=tangent { ... }` (dig), `span catenary` handle with `.at(u)` (yatai), two-bone `span limb ... l1= l2= bend=` (caravan).
- Def return values other than ports (walker, caravan).

### 5.3 Joints and animation

- **`t` as an ordinary variable** is the most praised animation property (7/13). Undocumented for geometry. Portus animated a whole crane with `at ... ry=(t * 60)` and no joints.
- **Joints are rotation-only open chains.** Wanted: prismatic `joint ... slide=<expr>` (loom); loop closure (`linkage`/`dyad`) or `circ2` (walker); a constant-length cord constraint (loom); IK (moon, caravan); rotation about an arbitrary axis, `at ... axis=(1,0,0) angle=`, and `axis=x|y|z` on `ring`/`band`/`cyl` (portus, glass).
- **Export only samples joints.** Walker verified: the `.glb` has 3 channels; twelve legs export frozen. Loom and tidepool expect the same. Loom proposes that `at` blocks depending on `t` become transform nodes.
- **Poses as data** (moon: 21 parameters forwarded by hand; caravan: `kneel=1`): `pose` blocks, joint overrides by path, enum parameters.
- **v1 vs v2 forms**: B3; `local` semantics; children in enclosing frame (caravan).
- Joints do not fit soft bodies; document the trade against geometry-level `t` (tidepool). SDF blocks have no transforms inside, so a posed SDF limb is manual trigonometry, and need an ellipsoid primitive (caravan).
- World-space procedural textures swim through animated parts; an object-space coordinate is needed (portus).
- `mirror` cannot give independent per-side joint parameters (moon).
- `play`: square `--size` only, no `--pass`, no strip/GIF, awkward frame names (moon, loom, walker); full recompile per frame (moon, tidepool, caravan).

### 5.4 Materials and lighting

- **Material is not a value** (7/13: yatai, ofrenda, glass, moon, ice, synth, caravan). Three related gaps:
  - no parameters: nine near-identical picado mats, eleven glass mats, six paints;
  - not selectable: choosing one of six cable colours is a six-branch `if/else if` repeating the whole `span` line, because the material is the statement's own argument and `paint` cannot reach it (synth);
  - no per-instance input.

  ```studio
  mat glass_tint(c) extends glass_clear { color = c }             // glass
  mat paint_of(c0, c1) ...                                         // ice
  let m = pick(i, cab_red, cab_yel, cab_blu)                       // synth
  surface picado(color=PALETTE[k % 6], mask=picado_skull) ...      // ofrenda
  paint noren_cloth(panel=k) { ... }                               // yatai
  vessel ... tint=#1436c8      // read as inst_tint; or inst_rand  // glass, ofrenda
  place shanty colour=p_teal   // def shanty colour=mat(p_red)     // ice
  ```
  `paint a -> b { ... }` is liked as the current mechanism (7/13) but needs a named material per variant and a wrapper block per instance.
- **Soft alpha** (4/13): blend on `alpha < 1`, `blend add` for emissive cards (ice), or at least a warning on `alpha` without `alpha_cut`. Steam, smoke and aurora all ended as tubes, opaque balls or cut-outs.
- **Unlit material** (caravan): `base unlit` / `shade = 0`, with `cast=0` (walker).
- **Glass and water** (glass, tidepool): absorption by distance, `thin=1`, `base water`, transparent shadow rays, document `trans` thresholds 0.2 and 0.85.
- **Emitters and lights as one statement** (yatai, ofrenda, glass): `ball bulb 0 0 0 0.03 glow=1.2 range=4`, `light from <part>`, `light area ... w h`. The 32-light cap is the scaling limit for night scenes; the hard error beats silent truncation (ofrenda).
- **`light` keyword options**: `range=`, `power=`, `size=`, spot/cone (yatai); `sun off` (ofrenda); placeable lights-only defs (synth).
- **Exposure** on scene or camera, same in both backends (rome, moon, yatai, ice); a hue-preserving shoulder or bloom for emitters (glass).
- **Sky** (6/13): gradient `sky { horizon: zenith: }` or `sky #zenith #horizon` (rome, walker, caravan, portus, dig — three built emissive sky walls instead); ground term for black skies (moon); an infinite ground/sea plane (portus).
- Single-line `mat` bodies (3/13); `uv=fit` on `box` (yatai, synth); `subdivide=` on `box` for weathering (synth); built-in brick/ashlar pattern and object-space height (portus); derivative-aware filtering or bump distance fade (tidepool, dig); a mask idiom for "vertical faces only" (dig); `deform_*` object pivot (ofrenda); `surface` end caps or `revolve` (glass); `sweep`/`tube`/`round_cone`/ellipsoid inside `sdf` (tidepool, caravan); openings in walls (rome).

### 5.5 Scatter and cloth

- Scatter praised for speed, determinism and block bodies (ofrenda). Dig did not trust it blind and hand-rolled rubble with `sin` hashes.
- Wanted: predicates `where=(p.y > WL && n.y > 0.4)` (tidepool) / `region=`, `density=<expr>` (ofrenda) / `within=(x0,z0,x1,z1)` (caravan); `tilt=`, `lift=`, weighted children `pick 3:A 1:B` (ofrenda); `cluster=` (tidepool); non-overlapping tabletop placement (ofrenda).
- Target is a group prefix; `scatter ground` also hit ridges and a far plane (caravan). Scattered instances count toward bounds.
- Silent clamps (`count` 2000, `drape` 48/120) need diagnostics (ofrenda).
- `drape`: edge-aware collision or `margin=` (ofrenda); document `w`/`d` axes and rest pose (yatai).

### 5.6 Stylized response

Caravan tested all modes; other reports used one each.

- `toon` looks finished with no tuning (caravan, yatai, ofrenda, ice); `hatch` reads as an architectural sketch or patent drawing (rome, walker); `ink` gives technical illustration (loom).
- All controls are per scene. Wanted: per-group/material overrides (`group heavens ink=0 bands=0`), line classes (`ink_silhouette`, `ink_crease`, `ink_material`), explicit ramps (`ramp #3a2c66 #b8704a #f2c690 at 0.25 0.6`), resolution-independent `ink_width` and hatch period, hatch direction control.
- Lacking `ink=0`, caravan moved its stars from geometry into the sky material; lacking a "one skin" scope, it rebuilt bodies as `sdf`.
- Defects: B12, un-quantized procedural albedo inside cel fills, soft shadow edges inside hard bands.
- AOVs: no emission, alpha, depth, ID or ink pass; 8-bit tonemapped only; passes ignore `response`. `--pass albedo`/`direct` and `--mode albedo` were decisive diagnostics for moon, glass, yatai and ice.

### 5.7 Scenes, modules, organisation

- **Scene inheritance or shared environment** (9/13). Up to eleven scenes repeat sky/sun/light/camera/place; wrapping content in a `def` shares geometry but not `sky`/`sun`, and adds a path prefix (dig).

  ```studio
  scene close extends via { camera ... }          // rome, ofrenda, glass, walker, caravan
  env lunar_day { sky ...; sun ...; light ... }   // moon
  ```
- **Named cameras in one scene, selectable with `--camera`** (rome, ofrenda, portus, dig, ice). Five authors added a `scene` only to get a second camera.
- **Default screen**: first, or `main`, or an error listing screens (9/13).
- **Imports** (rome): `import "kits/roman_orders.studio" as orders`; namespacing would also remove cross-kind name collisions.
- **`bounds=0` carries four meanings** (loom, dig, ice): framing, verification, grounding, far-plane and shadow fit. Split into `frame=0`, `verify=0`, `ground=1`.
- Def parameters: document material parameters and the call syntax; add part/def-valued parameters (rome, glass).

### 5.8 Tooling and CLI

- **File line numbers in all diagnostics** (7/13).
- **Subject framing** (11/13 found `sheet` or `--az/--el` unusable with a floor, room or backdrop): `sheet --focus <group>` / `--path` / `--subject` / `--target`, honour the scene `camera` for one sheet cell (ice), do not draw `bounds=0` parts in elevations, `--cut` for interiors (glass). Six authors added a scene just for the sheet.
- `--camera "ex ey ez tx ty tz fov"` (yatai, ice); `query` for "what is at pixel x,y" (caravan); per-group axis gizmo (rome); supersampling (moon); `--no-denoise`, `--clamp` (tidepool, yatai); `bloom=0` (yatai); 16-bit/EXR (caravan).
- Compile errors should not wait for expensive geometry (moon: 13 s to learn of an arity typo).
- Clay/albedo modes draw transmissive sheets as opaque (tidepool).
- Instance count, not meshing, dominates compile at scale: `ir_overhead_ms` 1920 of 2160 at 1655 parts (tidepool), 750 vs 120 (ofrenda).

## 6. What worked well (keep)

| Feature | Reports |
|---|---|
| Sub-second compile + raster; iteration by looking | 13/13 |
| `def` with parameters as the modular unit; one world `def` shared by several `scene`s | 13/13 |
| The verifier finds real errors; paths, mm metrics and cut strings are actionable; `check --json` is easy to script | 13/13 |
| A first draft of 200–900 lines, written from the reference alone, compiles after zero to three trivial fixes | rome, loom, caravan, moon, portus, dig, synth, ice |
| One `fn` shared by geometry, placement, WGSL materials and `tex`; `fn`-driven profiles and addressing | moon, loom, tidepool, glass, rome, portus, dig, synth |
| `t` is just a number, everywhere | loom, walker, tidepool, caravan, moon, portus, synth |
| Ports + `span`/`attach` across instances, joints, rotated placements and nested scopes, exact every frame | loom, walker, caravan, yatai, glass, ofrenda, synth |
| `project` + `attach` onto curved, SDF or terrain surfaces | moon, tidepool, yatai |
| `paint a -> b { ... }` | rome, ofrenda, glass, walker, caravan, synth, ice |
| Layered world-space materials, `extends`, `grime`/`wear`/`dust`, masks on `ny`/`wy` | rome, moon, ofrenda, yatai, portus, dig |
| One-line `mat name #a #b fbm(...)`; `voronoi` cells and edges | portus, rome, ice |
| `tex` canvases and typography | rome, yatai, ofrenda |
| `surface` with `fn` profiles, `thickness=`, `back_mat=`; `sweep` with expression radius | glass, rome, tidepool, portus, ice |
| `query --path` / `--time` to settle questions numerically | rome, yatai, glass, walker |
| AOV passes and `--mode albedo` as diagnostics | moon, glass, yatai, ice |
| `response toon` / `hatch` / `ink` on unchanged geometry | caravan, yatai, ofrenda, rome, walker, loom, ice |
| Lights inside `def`s; hard error at 32 lights | yatai, ofrenda, rome, ice |
| Mesh cache on repeated parts | rome, loom |
| `rig` in world frame / `kind=sun` | ofrenda, caravan |
| SDF smooth CSG; `hull { }`; nested refraction of inclusions in solid glass | tidepool, dig, caravan, ice, glass |
| Short, well-aimed error messages (apart from line numbers) | synth, ice, dig, caravan |
| Concave `extrude`; `band start= span=`; floored `mod`; negative `for` ranges | caravan, walker, portus |

## 7. Suggested priority order

1. **Make the docs match the parser for ports and spans** (literal `port`, 3D-point `span` ends). 8/13 hit it, each adding dummy geometry; it also deterred a newcomer from trying ports at all (portus). Loud failure, small fix either way: implement the documented form or document `port name at x y z n ... t ...`.
2. **Unary minus vs `**`.** Silent wrong numbers. Parser-level fix or a compile error.
3. **Decouple far plane, sun shadow fit and auto-framing from the in-bounds box** (B2). 8/13; silent; every scene with a backdrop hit one face of it, and no author formed a correct model of `bounds=0` from the docs. Far plane from drawn geometry is small; shadow fitting is larger. Splitting `bounds=0` into `frame=0`/`verify=0` belongs here.
4. **Lighting magnitudes**: document `light` radius as range (add `range=`, warn when nothing is in range), and publish reference values for light power, ambient, sun, fog, emission and rig `ev`. 9/13 lost renders; the sheet's range warning alone removed that failure for the four who had it. Mostly documentation.
5. **Default screen = first or `main`.** 9/13; silent wrong output; trivial.
6. **File line numbers in diagnostics, and a positional-argument error that names the split expression** (or comma-separated positionals). 7/13 and 8/13; small.
7. **Verifier intent, depth and output**: a path-based `allow`, `ignore_same_parent` across nested defs without prefix-stripping, span ends as contacts, a grouped summary with `floating` first, nearest-neighbour distance for `floating`, budget exhaustion never reported as `floating`. 13/13; it is why `check` stops working as a gate above a few hundred parts and why authors flatten defs. The grouped summary alone is small. Decide the exit status together with this.
8. **Path tracer `alpha_cut`.** 5/13; silent mismatch in the renderer most authors use for the hero frame.
9. **Handles out of loops** (lists of instances, indexed ports). 2/13, but both scenes that tried ports on repeated structure, and it decides whether the v2 relational model applies beyond one-off assemblies.
10. **v2 `joint at` under an enclosing transform.** 2/13 hit, one avoided joints; small once located.
11. **Path tracer transmissive shadow rays** (with the `--bounces` default for thin shells). 2/13, but blocks any water, bottle or window scene.
12. **Remaining doc corrections** from section 2 in one pass: `sdf box [round]`, `sdiff` structure, inclusive `for`, one-line `mat`, drape/scatter defaults and clamps, `mirror keep`, `local`, port `(t, b, n)` table, primitive origins and UVs, default sun, `alpha`, `rand`, `sag`, the undocumented-but-working list. No code.
13. **Subject framing and named cameras** (11/13 and 5/13), then **scene inheritance** (9/13), **material as a value** (7/13), **`fn` with `let` and vector returns** (4/13).
14. Raster bloom (B13, 5/13), `floating` false positives (B7), hollow `lathe` (B8), `tube` shading (B10), `seat` (B6), mirrored `lathe`/`cyl` UVs (B9), `posterize` (B12).

## 8. Effect of a one-page pitfalls sheet

`portus`, `dig`, `synth` and `ice` were written in 15 minutes each by authors who had `LANGUAGE.md` plus a 20-line list of the problems in sections 1 and 2. All four say the sheet is why a 200–290 line first draft compiled on the first or second attempt. This is a measure of how much of the first-contact cost is avoidable by documentation alone.

Entries the authors credit, with how many of the four cited each:

| Entry | Cited by | Effect |
|---|---|---|
| Parenthesise positional arithmetic; write `(0 - x)` | 4 | zero expression errors in all four files |
| Always pass `--screen` | 4 | no wrong-screen renders |
| `light` radius is a range in metres | 2 (synth, ice) | no dead lights |
| Expect intentional overlaps from `check` | 3 | nobody chased zero |
| `bounds=0` and far plane / shadow map | 3 | recognised a missing headland and vanished shadows at once (portus, dig); ice kept its backdrop in bounds |
| Emissive does not light the raster; pair with `light` | 2 | correct from the start |
| `alpha` alone does nothing | 1 (ice) | went straight to `alpha_cut` |
| Literal ports and raw `span` points unsupported | 1 (synth) | used plug parts immediately |
| Box UVs are metric | 1 (synth) | explained a blank screen on sight |
| Materials into defs via `paint a -> b` | 2 | used directly |
| v2 `joint at` ignores translation | 1 (portus) | skipped joints for `at ... ry=(t*k)` |
| `seat` / `drape` limits | 1 (dig) | used a `surface` tarp |
| Block-relative line numbers | 1 (dig) | decoded an error at once |

Where the sheet was wrong or too vague:

- "Far backdrops marked `bounds=0` get clipped": gave no threshold. Dig's buttes at 20–35 m were not clipped; portus's headland at 80 m was. The rule is the far-plane formula in B2.
- "World bounds exclude `bounds=0` parts ... `bounds=0` geometry does not cast sun shadows": the second half is false as a general statement (B2). It describes the effect on shadow sharpness but not the mechanism, and the workaround it suggests (split the ground) led dig to cover its own pit with a slab.
- "Very many thin rods can produce false `floating`": synth saw it on a single catenary among 34.
- "Raster and path tracer need different exposure": does not say how exposure is set at all.
- The `light` entry warned about range but not power, which is where portus lost its time.
- The "literal ports are unimplemented" entry discouraged portus from trying ports at all.

What still tripped them, and so belongs in the reference (all appear in sections 1 and 2):

- lighting magnitudes: light power, fog, ambient, sun, emission (portus, ice);
- one-line block `mat` (synth, ice);
- `sheet` and `--az/--el` framing and discarding the camera (portus, dig, ice);
- `floating` naming a distant partner (portus, ice);
- `place` needs a named template; lights-only def cannot be placed; def ports unreachable from loop-created instances; `sag` semantics (synth);
- `sdiff` needs a base child; `tube` shading (dig);
- inclusive `for` ranges; positional `top_r`; world-space textures swimming on animated parts (portus);
- raster bloom blocks (ice).

Not exercised by any of the four, so neither confirmed nor refuted by them: literal ports, `sdf box [round]`, unary minus with `**` (all avoided), `seat`, `drape`, `surface` compile time, UV mirroring, `posterize`, glass in the path tracer.
