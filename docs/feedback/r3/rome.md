# Round 3 feedback — `rome` (large-scale scene)

Scene file: `examples/r3_rome.studio`.
Renders in `renders/r3/rome/`: `hero.png` (path trace, 1280×800, 192 spp), `forum.png` and `thermopolium_close.png` (path trace, 64 and 96 spp), `sheet.png`, `overview.png`, `overview_clay.png`, `sketch.png` (`response hatch`), `via_raster.png` (hero camera, rasterizer), `via_shadow_pass.png` (AOV), `pt_1600x1000_exposure_shift.png` (evidence for issue 2).

## Scene

"Via ad Templum": a slice of a Roman town at golden hour, c. 100 AD.
A basalt street with kerbs, stepping stones and wheel ruts runs between a four-bay insula (plus a lower two-bay neighbour from the same def) (thermopolium with dolia counter and painted lararium, wine shop with awning, timber balconies, shuttered windows, pitched tile roof) and a stuccoed precinct wall (arched gate, election notice, bench, market stall, public fountain with a lion-mask relief), toward a prostyle tetrastyle Ionic temple on a podium, with a two-tier aqueduct arcade across the background.

| | |
|---|---|
| Lines | 1083 |
| Top-level entries | 9 `tex`, 43 `mat`, 21 `def`, 5 `scene`, 2 `fn`, 7 `const` |
| Parts / triangles | 1710 parts, 361 184 tris |
| Compile | 1.34 s (geometry 1.05 s, IR 0.29 s, parse 1 ms); 1512 mesh-cache hits |
| Verify | 61 ms over 1702 parts, 5115 broad-phase pairs |
| Raster frame | 0.6–1.7 s wall at 1280×800 (GPU time includes first-frame pipeline setup) |
| Path trace | 17 s for 1280×800 at 32 spp and about 37 s at 128 spp with the GPU idle; several times slower while other agents were rendering |

The kit of parts, all parametric `def`s: `column_ionic`, `column_tuscan`, `arch_bay`, `roof_run`, `window`, `amphora`, `dolium`, `balcony`, `awning`, `insula`, `thermopolium`, `fountain`, `handcart`, `temple`, `aqueduct`, `basket`, `market_stall`, `cloth_piece`, `cypress`, `city`, `sky_walls`.

Features exercised:

- `def` with numeric and material parameters (`arch_bay m=marble_aged …`), nested four deep (`city` → `insula` → `balcony`/`window`/`roof_run`); `paint old -> new` to re-skin a def instance (`paint fruit -> olives { basket }`).
- Custom `port` exports (`column_ionic.top`, `arch_bay.top`) with `place` + `attach` for the entablature stack and for stacking aqueduct tiers; `span beam` for balcony rails, saltire braces and cart rails.
- Layered materials with `extends`: `stucco_weathered` (dado, dado line, rain streaks, fallen render exposing brick, `grime`, `dust`), `marble_aged`, `ashlar_aged`, `terracotta_mossy`, `bronze_patina`, `shutter_paint`.
- `tex` canvases for signs, a lararium painting, counter fresco, frieze inscription, graffiti, and a lion mask used as a `relief_mesh` height field.
- `surface` with `fn` helpers for fluted column shafts with entasis and for cloth; `diff` for arches; `lathe`, `extrude`, `tube`, `catenary`, `ring`, `band`, `radial`.
- An animated `joint` (swinging shop sign), per-scene `response hatch`, multiple `scene` screens sharing one `def city`, AOV pass, `check --json`, `query --path`.

Not used: `rig` (subject-relative studio lighting does not map onto an exterior street), `seat`, `project`, `scatter`, `drape`.

## What worked well

1. **It scaled.** 1710 parts compile in 1.3 s and verify in 61 ms. Adding a second building was one line (`insula bays=2 floors=1 depth=9 balc=0 seed=2`) and 200 parts. Iteration stayed at "edit, render, look" speed the whole way, which is what made a scene of this size feasible in one sitting. The mesh cache (1512 hits) clearly earns its keep on repeated kit parts.
2. **`def` + nested `at` is a good modular unit.** The whole first draft (≈900 lines, written blind) compiled after three trivial syntax fixes and was recognisably the intended street on the first render. Building each kit part in its own local frame with the facade on `z=0` and then rotating whole buildings with `at … ry=90 { insula … }` worked without surprises.
3. **Material as a `def` parameter works** (`def arch_bay m=ashlar_aged … { box m … }`, `arch_bay m=marble_aged`), although nothing documents it. I discovered it late, by probing, and it is the right tool: the same arch module serves the aqueduct and the precinct gate.
4. **World-space layered materials are a great fit for architecture.** One material gives every wall a dado at a constant height, rain streaks, and patches of exposed brick, with no UV work:
   ```studio
   mat stucco_weathered extends stucco_fresh {
     layer dado { mask (1 - smooth(1.55, 1.60, wy)) * 0.94  … }
     layer fallen_render {
       mask smooth(0.60, 0.66, fbm(wx * 0.7, wy * 0.7, wz * 0.7) + 0.10 * fbm(wx * 6.0, wy * 6.0, wz * 6.0))
       color = mix(#6d6253, mix(#a8623f, #c07a4c, noise(…)), brick((wx + wz) * 3.4, wy * 12.0, 0.12))
     }
     grime 0.45 color=#3a2c1e
     dust 0.25 color=#c9b08a
   }
   ```
   `voronoi(...).edge`/`.cell` gave polygonal basalt pavers with joints and per-stone tone in six lines.
5. **`surface` with `fn`** expresses a fluted shaft with entasis in one statement, far cheaper than the SDF `sdiff` approach in `challenge_6`:
   ```studio
   fn entasis(v) = 1 - 0.13 * v * v
   fn flute(u, n) = 1 - 0.045 * abs(sin(u * 180 * n))
   surface marble_aged (flutes * 8) 10 (r * entasis(v) * flute(u, flutes) * cos(u * 360)) (v * sh) (r * entasis(v) * flute(u, flutes) * sin(u * 360)) flip=1
   ```
6. **The verifier found real modelling errors I had not seen in the renders:**
   - every window shutter was swung *into* the wall (wrong `ry` sign) — 126 overlaps pointed straight at `window/box`;
   - the fourth balcony post landed inside the neighbouring balcony (my own post-spacing arithmetic);
   - the fountain pillar was buried 30 cm in the precinct wall;
   - the shop sign floated 15 cm in front of its lintel; shutters hovered 10 mm above their sills.
7. **Multiple `scene` blocks over one `def city`** give named cameras and a stylised variant for free. `response hatch` on the same geometry produced a convincing architectural sketch at the first attempt (`sketch.png`).
8. **`tex` text** made signage, an inscription and a painted election notice cheap; `max_w` auto-fit is exactly right for signs.
9. `query --path` printing exact bounds is a fast way to settle "which way round is this parameter" questions.

## Friction and issues

Ranked by how much they cost or would mislead.

### 1. Bug: `alpha_cut` materials render as opaque dark quads in the path tracer

Raster honours the cut-out; `--pathtrace` draws the whole decal rectangle, with the transparent area dark.

```studio
tex graffiti 512x256 {
  clear #d9bf93 alpha=0
  text #6e1d15 0.48 0.22 0.20 "CAVE CANEM" align=center
}
mat graffiti_mat {
  color = sample(graffiti, u, v)
  alpha = sample_alpha(graffiti, u, v)
  alpha_cut = 0.5
}
scene s { box wall 0 1 0 4 2 0.2   decal graffiti_mat 0 1 0.104 2 1 }
```

Workaround used: opaque textures with a whitewash background (historically apt for a painted notice, but it removes scratched-in graffiti as an option).
I did not bisect whether `alpha` alone, `alpha_cut` alone, or `decal` specifically is at fault.

### 2. Path-traced look changes with output resolution; light strengths barely change the image

The same file, same 128 spp, gives a saturated, contrasty frame at 800×500 and 1280×800 and a visibly paler, hazier one at 1600×1000 (`pt_1600x1000_exposure_shift.png` against `hero.png`). I compared by eye only and did not find the cause; `studio-pathtrace/src/lib.rs` has two denoise paths (`bilateral_denoise` near line 630, `guided_bilateral_denoise` near line 751), which may be related. The hero is 1280×800 for this reason.

Separately, changing `sun` strength across 2.2 → 3.0 → 4.6 → 6.0 and sky ambient 0.10 → 0.30 produced almost no visible difference in either renderer, which suggests exposure normalisation or a clamp. If that is intended it should be documented, because "turn the sun down" is the first thing an author tries on an over-bright frame, and there is no exposure control to reach for instead.

### 3. Docs/implementation mismatch: literal ports and literal span endpoints do not exist

LANGUAGE.md §4 documents `port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)` and says `span` runs "between two 6-DOF port frames (or 3D points)". Neither parses:

```studio
def arch { …  port top = (0, 5, 0) n=(0,1,0) t=(1,0,0) }
// Compile error: in 'arch' line 7: port 'top': expected frame reference or project(...), got '(0, 5, 0) n=(0,1,0) t=(1,0,0)'

let s = span beam st from (0, 1, 0) to (2, 1, 0) w=0.1 h=0.5
// Compile error: in 'main' line 3: unknown port or frame reference '(0, 1, 0)'
// same with `let pa = (0, 1, 0)` … `from pa to pb`: unknown port or frame reference 'pa'
```

I had to read `crates/studio-ir/src/compiler.rs` (around line 2137) to confirm that `port name = …` accepts only a single frame reference or `project(...)`.
Consequence: every exported port needs a real placed part behind it. `arch_bay` and both column defs each carry a `let cap = place cap_p …` purely so that `port top = cap.top` has something to name. A def made of `diff`, `lathe` or `surface` geometry cannot export a port at all without adding a box.

### 4. `attach offset=` basis is undocumented, and `b` on a `top` port points to −Z

`offset=(dx,dy,dz)` is in the target port's `(t, b, n)` basis, but no table gives `t`/`b` for the canonical ports. On `top`, `t=+X`, `n=+Y`, so `b = n × t = −Z`. I guessed `+Z` twice: balcony posts ended up against the wall, and the temple entablature was launched 14 m out over the stairs.

```studio
let p0 = attach post_p.bottom to deck.top offset=(-len * 0.5 + 0.06, -(proj * 0.5 - 0.06), 0)   // minus = toward +Z
```

Wanted: a per-port table of `t`/`b` in the reference, and ideally `offset_local=(x,y,z)` in the parent's own axes, which is what an author is thinking in.

### 5. Handles bound inside `for` cannot escape the loop

```studio
for i 3 { let q = place post (i) 0 0 }
let r = span rod st from q.top to q.top r=0.02
// Compile error: in 'main' line 6: unknown port or frame reference 'q.top'
```

There are no arrays or indexed names, so anything that relates neighbours (rail between post *i* and post *i+1*) must be unrolled by hand. The balcony is therefore fixed at four posts with `p0…p3`, `r01…r23`, `x01…y23` written out, and is not parametric in post count. This was the single biggest limit on using ports/`span` at scale; everything repetitive fell back to coordinate arithmetic inside `for`.

### 6. `ignore_same_parent` does not reach across nested defs, and there is no "intentionally embedded" annotation

First full check: `overlaps=1013, floating=113`. After fixing the real errors the remainder was dominated by parts of a child def touching their host: window surrounds on the insula wall, roof imbrices against the gable, joists on a string course. All are siblings conceptually, but `window` is a nested def inside `insula`, so they are not "same parent".
I got to 21 findings by moving geometry so nothing is embedded (windows sit entirely proud of the wall plane, joists rest on the string course). That is good discipline but it is also modelling to satisfy the checker: real joists are built into the wall.
Wanted: a per-part or per-block marker such as `embed=1` / `verify off { … }`, or `ignore_same_parent` generalised to "same enclosing def instance, any depth".

### 7. `check` output hides most findings by default

The text report prints about 25 findings; `--json` silently caps at 200 (`--max-findings`), while the summary line said 928. I only understood the distribution after writing a script to bucket JSON findings by path with instance indices stripped. A built-in grouped summary (`126 × insula/box ↔ insula/window/box, worst 35 mm`) would have saved that step and is the natural view for any scene with repeated kit parts.
Also `budget_capped: true, budget_capped_pairs: 10` appears from the first run onward, so the report is never formally complete at this size.

### 8. `beam` / `span beam` cross-section naming

`query` on a beam running along X:

```studio
group a { beam st 0 3 0 2 3 0 0.1 0.5 }                               // size 2.000, 0.100, 0.500
group b { let s = span beam st from p0.right to p1.left w=0.1 h=0.5 }  // size 1.900, 0.100, 0.500
```

So `w` is the vertical dimension and `d`/`h` the horizontal one; `h=0.5` produces a member 0.5 m deep and 0.1 m tall. A lintel I wrote as "0.30 deep, 0.50 tall" came out the other way and hid the shop sign, and the temple's raking cornices produced 20 overlaps with the roof until I measured them with `query`. The reference gives no orientation rule, and for a raking beam it is not obvious what the rule is.

### 9. Raster and path tracer disagree about far emissive geometry

An emissive backdrop marked `bounds=0` 160–250 m away (my `sky_walls`, there because `sky` has no gradient) is visible in `--pathtrace` and absent in raster, so the two renderers show different skies for the same file. Likely a far clip derived from scene bounds. A `band` version behaved the same.

### 10. Single-line block bodies

```studio
mat sign_thermo_mat { color = sample(sign_thermo, u, v)  rough = 0.8 }
// Compile error: in 'mat sign_thermo_mat' line 1: Expression error: unexpected character '=' in expression 'sample(sign_thermo, u, v) rough = 0.8'
```

The reference writes layer bodies with `;` separators (`layer <name> { mask <expr>; [blend …]; … }`), which suggests a one-line form exists. A scene with 38 materials wants one.

### 11. Error locations are relative, or missing

- `in 'mat sign_thermo_mat' line 1` and `in 'arch' line 7` are line numbers inside the entry, not the file. In a 1000-line file with 19 defs that means counting by hand.
- `Project edit error: name collision: 'cypress' is already defined as 'mat'; cannot redefine as 'def'` has no location at all.
- The shared namespace across kinds is itself a nuisance at scale: `cypress` the tree and `cypress` its foliage material is a natural pair.

### 12. Default screen is the last `scene`, not the first

Undocumented. After adding an `overview` scene at the end of the file, a bare `check`/`render` silently switched to it.

### 13. Smaller items

- Fog has no documented unit. `sky #… 0.42 0.006` erased everything beyond 20 m; `0.0004` is right for a 60 m scene.
- `extrude` is centred on its depth axis; I inferred that from a verify overlap on a small pediment.
- Two-colour shorthand materials came out much lighter than their hex values suggest (`mat cypress_leaf #0e2413 #1c3a1f fbm(…)` renders olive, not near-black green). Not investigated.
- One antefix out of 78 identical ones is reported `floating` (`insula/roof_run:1/cyl:1`); it intersects its imbrex exactly like the others. Possibly a first-instance artefact of the support test.
- `sheet` auto-frames well, but `bounds=0` terrain and hills still dominate the front and top panels.
- `spatial-studio check file | head` panics: `failed printing to stdout: Broken pipe (os error 32)` (stdio.rs:1168). Harmless, but it is the obvious way to skim a long report.

## Language design feedback

**Modules.** At 1076 lines, one file is still navigable with section banners, but the kit (`column_*`, `arch_bay`, `roof_run`, `window`, `amphora`) is exactly what a second Roman scene would want, and there is no way to share it short of copy-paste. Suggested:

```studio
import "kits/roman_orders.studio" as orders     // orders.column_ionic, orders.marble_aged
import "kits/roman_orders.studio" { column_ionic, marble_aged }
```

Namespacing would also dissolve the cross-kind name collisions.

**Collections of handles.** The feature that would most improve port-based modelling at scale:

```studio
let posts = for i n { attach post_p.bottom to deck.top offset=(x0 + i * dx, -z0, 0) }
for i n - 1 { span beam timber from posts[i].top to posts[i + 1].top w=0.10 h=0.06 }
```

Even `let post_{i} = …` with computed names would do.

**Synthetic ports.** Implement the documented literal form, plus ports derived from the def's own bounds (`port top = bounds.top`) so that `diff`/`lathe`/`surface` defs can be stacked without a sacrificial box. A def currently gets an implicit `bottom` (my `attach arch_bay.bottom to lower.top` worked) but I could not find what else is implicit.

**Openings.** Architecture is mostly walls with holes. There is no cheap way to cut a window or door: `diff` on a 16 m wall with thirty cutters is the honest route, and the alternative is what I did — paint a dark box on the surface and frame it. A `wall … { opening x y w h }` helper, or a `cut` statement that subtracts a child def's declared void from its host, would remove the largest source of both fakery and verify noise in this scene.

**Scene inheritance.** Five scenes repeat `sky`/`sun`/`timeline`/`sky_walls`. Lighting statements cannot live in a `def` (I did not test `sun` inside a def; `light` inside `def thermopolium` did work). `scene close extends via { camera … }` or named `camera` entries selectable from the CLI would remove the duplication.

**Sky.** A flat colour is the weakest part of an exterior at golden hour. `sky { horizon: #ffcf94  zenith: #6f8fb8  sun_disc: 1 }` would replace my four emissive walls, and would behave identically in both renderers.

**Parameter types.** Def parameters accept numbers and (undocumented) materials. Booleans/enums would read better than `balc=1`; a part or def as a parameter (`insula shopfit=thermopolium`) would let a building accept its fit-outs rather than having them positioned from outside with duplicated bay arithmetic:

```studio
at (-BAY * 1.5) 0 0 { thermopolium }    // the scene has to know the insula's bay layout
```

Exporting indexed ports from `insula` (`port bay[i] = …`) would be the port-based answer to the same problem.

**Rotation composition.** `at x y z rx= ry= rz=` does not state its order; I avoided combining axes and nested `at` blocks instead.

## Scaling notes

- **Authoring.** The def library made the scene: the insula is 40 lines that instantiate 16 windows, 3 balconies and 2 roof runs, and the aqueduct is 10 lines. What did not scale was anything relational (item 5): ports and `span` are pleasant for one-off assemblies and awkward for repeated ones, so the larger the structure, the more it reverted to v1-style coordinates.
- **Mental load.** The hard part at this size is frames, not syntax. Facade-local `+X` becomes world `−Z` under `ry=90`, so "which bay is nearest the camera" needed working out each time, and several fit-outs were first placed in the wrong bay. A `query` that prints a named group's world frame, or a debug axis gizmo per group in `--mode wire`, would help.
- **Compile and render time.** Never a constraint in raster. The path tracer is where scale shows: tens of seconds per preview frame, and it is the renderer that makes this scene look right (bounce light in the shaded street, lit interiors), so look-dev decisions were made in a renderer I could only afford to run a handful of times.
- **Verify noise.** See items 6 and 7. The verifier was the most valuable tool in the session *and* the noisiest; both are true. The useful workflow was: bucket by path, fix the biggest bucket, repeat. Five passes took the count 1013 → 928 → 391 → 95 → 42 → 21.
- **Debugging.** Per-entry line numbers and the lack of locations on some errors cost little here because the errors were few, but they would dominate with a multi-file kit.
- **File organisation.** Order is forced bottom-up (tex → mat → kit → assemblies → city → scenes) and the default-scene rule pushes the hero scene to the very end of the file.

## Unfinished / known flaws

Remaining `check` findings (`overlaps=18, floating=2, near_miss_gaps=2` at `tol_mm=2`, `gap_mm=8`), all understood:

| Count | Pair | Why |
|---|---|---|
| 4 | `temple/roof_run/box` ↔ ridge `rod`, apex acroterion `lathe` | Ridge tile and acroterion are bedded into the roof on purpose. |
| 3 | `roof_run/box` ↔ `roof_run/box` (temple, both insulae) | The two roof slopes meet at the ridge. |
| 5 + 2 | `laundry/catenary` ↔ cloths, insula wall, pole | Cloth hangs over the line; the line ends are tied into the wall and the pole. |
| 3 | `insula/box` ↔ thermopolium `run`, `leg`, one amphora | The counter stands on the stone threshold; an amphora leans on the pier. |
| 1 | cart amphora ↔ sack | Soft cargo contact. |
| 2 floating | the first antefix of each insula roof | Suspected false positive (item 13). |
| 2 near-miss | lararium shelf ↔ wall lining (5 mm); awning post ↔ kerb (4 mm) | Small gaps I did not chase. |

Visual flaws in the final frames:

- The sky is a flat blue-grey above the horizon band; in raster the band is missing entirely (item 9).
- The precinct wall on the right takes up a lot of the hero frame for what it contributes.
- Windows are surface-applied dark panels, not openings; the insula has no rear or side windows, and the ground-floor shops other than the thermopolium are nearly empty.
- The thermopolium's dolia read as rims with lids rather than deep jars.
- Ionic capitals are cylinders-as-volutes; fine at street distance, crude in `forum.png`.
- Cypress foliage is a smooth lathe and too light in colour.
- No figures, so scale relies on doors, amphorae and the cart.
- The swinging sign is small in the hero view. The joint is confirmed to move (`query --path "**/hanging_sign"` gives a 0.070 m deep bound at `t=0` and 0.123 m at `t=0.5`), but I did not render a frame sequence.
- Path-traced frames keep some grain in the shaded street at 192 spp.
