# r3 feedback: ice-fishing village (`examples/r3_ice.studio`)

Written under a 15-minute budget, so this is a short-session report: about a dozen raster renders and one small path trace (800x450, 24 spp, 20 s).

## Scene

Blue-hour frozen lake: nine shanties from one `def shanty w d h chimney lit lean` (colour passed with `paint sh_paint -> p_teal`), seven tip-ups over drilled holes, a hand auger (helical `sweep`), a gear sled with `catenary` tow rope, a snowmobile (sdf cowl + boxes), a pressure ridge and drifts from `for` loops with a hash `fn`, a 90-tree `cyl` cone treeline, and an emissive `surface` aurora curtain. Procedural `mat ice` uses two `voronoi_edge` scales for cracks plus `fbm` snow patches.

about 265 lines, 506 parts, 102k tris, compile about 0.11 s, raster 0.3 to 1 s. Screens: `main` (pbr), `close` (gear close-up) and `toon`.

Features used: `fn`, `def` with params, `paint a -> b`, `group`/`at`, `for`, `if`, `sdf smin`, `sweep`, `surface`, `catenary`, block materials with `emit_color` and `alpha_cut`, `light` inside defs, `response toon`, `bounds=0`, `check`, `sheet`, `--mode albedo`.
Not used (time): ports/`attach`, `rig`, joints/animation, layered `grime/wear/dust`.

## What worked well

- Whole scene compiled on the second try; the only error was mine and the message pointed at it exactly.
- `def` + `paint a -> b` + `for` + a one-line hash `fn` gave a believable village in about 20 lines.
- `voronoi_edge` with an fbm-warped coordinate makes convincing ice cracks at once. The albedo view of the ice is the best-looking thing in the scene.
- `light` inside a `def` travels with the instance; "window light per shanty" is one line.
- `--mode albedo` was the tool that diagnosed my lighting problem (see below).
- `response toon` worked first time and looks coherent with the emissive aurora and windows.
- Sub-second renders make blind parameter guessing viable.

## Friction and issues (most severe first)

1. **Raster bloom around bright emitters is blocky.** With `emit_color = ... * 3.2` every lit window on a dark wall was surrounded by a coarse, pixelated plus-shaped red blotch about one window-width wide (blocks of roughly 8 px at 1600 wide). Removing all window `light`s did not change it, so it comes from the emissive surface itself; dropping the multiplier to `1.3` removed it, and `response toon` never showed it. It looks like an unfiltered low-resolution bloom/glow buffer. Repro: a `box glow` 3 cm thick, 1.5 cm proud of a dark painted wall, `emit_color` above about 3.
2. **Default light levels wash a night scene to grey, and nothing tells you why.** With `sky #0a1430 0.30 0.012` and `sun ... 0.55` the near-black ice (`#061520`) and near-black pines rendered mid-grey and the red shanty rendered pink. Albedo was correct. I had to drop to `sky ... 0.05 0.0` and `sun 0.12` before dark materials read dark. The docs give no scale for `ambient`, `sun strength` or light `power` (what is 1.0?), and do not say whether exposure is automatic. A table of sensible values for daylight / dusk / night would have saved two iterations.
3. **`alpha` is binary, so an aurora is a cut-out.** As the pitfalls sheet says, only `alpha_cut` works. The curtain therefore has a hard ragged silhouette and a hard bottom edge instead of a soft fade. An additive/unlit blend mode (`blend add`) for emissive cards is the single feature this scene most wanted.
4. **One-line block materials do not parse.** `mat ember { color = #ff5010  emit_color = #ff6018 * 3.0 }` gives `in 'mat headlamp' line 1: Expression error: unexpected character '=' in expression '#fff0c0 emit_color = #fff0c0 * 4.0'`. Statements need newlines; `;` separators (the docs use `;` in the `layer { mask ...; ... }` summary) would be natural.
5. **`check` cannot express "resting in snow".** Anything embedded in the ground on purpose (drifts, ridge slabs, tip-up cross on the slush ring, runners sunk in a drift) is an `Error/Overlap`. First run: 116 findings, nearly all intended. I silenced them with `bounds=0` on the ice disc and on the `drifts` and `ridge` groups, which also removes them from framing and sun shadows. Wanted: `embed=1` / `contact=ok` on a part or group, independent of `bounds`.
   The useful findings were buried in that noise: the ridge really did run through shanty `s3`, and the handlebar really was 10 mm off its stem. Both fixed.
6. **Instance paths in findings are index-based** (`village:1/ridge:1/box:7`, `shanty:1/box:7`). Inside a loop or a def with many boxes I cannot tell which box is `box:7` without counting. Optional part names, or the def-relative source line in the finding, would help.
7. **`sheet` is unusable for a landscape scene.** It frames world bounds, which here are the 120 m treeline and the aurora, so the village is a speck. A `--path`/subject option, or honouring the scene `camera` for the hero cell, would fix it.
8. `render --az 20 --el 12` discards the authored `camera` and frames the whole world bounds (the village became a 30 px speck under a 220 m aurora). For a close-up I had to add a third `scene close` that repeats `sky`/`sun`/`place`. A `--camera "ex ey ez tx ty tz fov"` override, or named `camera` entries inside one scene, would avoid duplicating scenes.
9. **Raster and path tracer disagree on the aurora.** The path tracer ignores `alpha_cut` (as the pitfalls sheet says), so `pathtrace.png` shows the curtain as a full soft-edged sheet with the violet top, while the raster shows a ragged cut-out. Here the path-traced version is the better one (and it tints the ice green), but the two backends give different silhouettes from one material.

10. **`alpha_cut` shells show dark, unlit-looking insides.** A smoke puff as `ball` with `alpha = fbm(wx*5, wy*5, wz*5)` and `alpha_cut = 0.47` renders as a hollow shell with near-black interior faces visible through the holes, so it reads as broken crockery, not wisps. Volumetric-looking effects need real translucency.
11. **`check` reports `floating` with a large distance for a part that visibly rests on the ground.** `box rubber 0 0.17 -0.45 0.40 0.26 1.30 bevel=0.12` (bottom face at y=0.04 above an ice disc with top at y=0, itself `bounds=0`) was reported as `Floating ... 574.78 mm` against the disc. A 40 mm gap is a fair finding; the 575 mm metric is not the gap. Not investigated further.

Positive addition from the polish pass: `hull { box ...; box ...; box ... }` is an excellent way to get faceted vehicle bodywork in three lines, and `surface` with `thickness` made a correct auger helicoid first try:

```studio
surface steel 96 3 ((0.008+v*0.075)*cos(u*1440)) (0.04+u*0.5-v*0.02) ((0.008+v*0.075)*sin(u*1440)) thickness=0.004
```

## Language design feedback

- **Materials as def parameters.** `paint sh_paint -> p_teal { place shanty ... }` works but needs a dummy material and a wrapper block per instance. `place shanty colour=p_teal` with `def shanty colour=mat(p_red)` would read better and allow two material parameters without nested remaps.
- **Parametric materials.** Six `p_*` paints differ only in two hex colours. `mat paint_of(c0, c1) ...` or `mat p_teal extends board_paint { c0 = ... }` in the one-line form would remove the repetition.
- **Whitespace-split positionals** force parentheses everywhere (`(0.18+h*0.5)`), and a negated expression needs `(0-d*0.2)` to be safe. Roughly a third of the shanty def is parenthesis noise. Comma-separated positionals as an alternative form would help.
- **Random numbers.** I wrote `fn h1(k) = fract(sin(k*91.7+13.0)*437.5)`. `rand` is listed among the built-ins but its signature and seeding are not documented, so I did not trust it. Document it, or add `hash(k)` / `rand(seed, lo, hi)`.
- **`for` with two variables** (`for sx -1, 1 { for sz -1, 1 { ... } }`) is fine; a `mirror x { }` would have been neater for runners and skis, but I was not sure it duplicates rather than moves (`keep=1` is undocumented beyond its name).
- **Emission units.** `emit_color = c * 3.2` was a guess. It would help to state how emission relates to light `power` and to exposure.

## Scaling notes

At 442 parts compile and render time are negligible. The limiting factor was `check` noise (item 5) and index-based paths (item 6). Keeping everything in one `def village` and two thin `scene` blocks made the stylized variant free. The index-based paths would get worse as defs grow.

## Unfinished / known flaws

- Aurora is a hard-edged cut-out in raster and does not light the ice there; the path trace does both better but is noisy at 24 spp.
- Window emission was turned down to avoid the bloom artifact (item 1), so windows glow less than intended.
- The auger flight is now a helicoid `surface` with `thickness`, attached to the shaft; it is small in the hero frame.
- Bright specular streaks on the foreground ice are highlights of the nearest window/headlamp point lights on the low-roughness ice (one disappears when the window lights are removed); they read as stray lamps.
- Snowmobile cowl is now a faceted `hull { box; box; box }` wedge, which reads far better than the earlier sdf blob; the windshield still barely reads. Red shanty wall is still lifted toward pink by nearby point lights.
- Stovepipe smoke is a chain of nine growing opaque `ball`s: it reads as a cartoon plume (best in `toon`), not as smoke. A noise `alpha_cut` version looked worse (see below).
- Remaining `check` findings, all understood: tip-up cross-arms rest in the slush ring (20 mm overlap, intended); auger shaft enters the hole water disc (intended); aurora `surface` is `floating` (it is sky); one sled rope `near_miss_gap` of 3 mm.
- `pathtrace.png` predates the polish pass (old sdf cowl, tube auger, no smoke); it was not re-run to respect the one-path-trace limit.
- `sheet.png` shows mostly empty lake for the reason in item 7.

## Did the pitfalls sheet help?

Yes, materially; it is why a first compile inside five minutes was possible.

- Saved time: parenthesise positional expressions (I would have hit this dozens of times); `radius` is a range in metres; always pass `--screen`; `alpha` alone does nothing (went straight to `alpha_cut`); pair emitters with `light`s for raster; materials into defs via `paint a -> b`; `bounds=0` far-plane/shadow caveat (I kept trees and aurora in bounds deliberately); "expect intentional overlaps".
- Unclear: "Raster and path tracer need different exposure" does not say how exposure is set at all, and nothing warned that ordinary-looking `sky`/`sun` values wash out a dark scene (item 2). An entry like "night scenes: ambient about 0.05, sun about 0.1, light power about 1" would be the most valuable addition.
- Not tested, so neither confirmed nor refuted: port, joint, `seat`, `drape`, `surface` compile time, UV mirroring, posterize.
- Still tripped on: one-line block `mat` (item 4), emissive bloom blocks (item 1), `sheet` and `--az/--el` framing (items 7, 8).
