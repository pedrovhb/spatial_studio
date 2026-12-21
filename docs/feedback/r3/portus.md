# r3 `portus` — Roman harbour quay with treadwheel crane

Written under a 15-minute budget, so this is a short field note from a fast first contact with the language.

## Scene

`examples/r3_portus.studio`, 288 lines, 255 parts, about 62k triangles, compile 70–80 ms, raster frame about 0.5 s.
A corbita moored at a stone quay (hull and deck from `surface` driven by three `fn` profiles, furled sail from `sweep` with a lumpy radius, swan-neck sternpost from `tube`), a treadwheel crane with a worker, an animated hoist carrying a rope net of amphorae, `lathe` amphorae, grain sacks, a seven-bay warehouse arcade (`band ... start= span=` arches), bollards, mooring rings, `catenary` mooring lines, a block breakwater and a hazy headland.
Animation: wheel spins (`ry=(t * 60)`), the worker's legs step, the hoist rope pays out via `fn hoist(tt)`, the load sways and the ship bobs.
Two scenes (`quay`, `crane_close`) share one `def Harbour`.

Features used: `const`, `fn`, one-line `mat` with `fbm`, `def`, `group`, `at`, `for` (list and range), `radial`, `grid`, `surface` with `thickness`/`back_mat`, `sweep`, `tube`, `lathe`, `band`, `ring`, `rod`, `beam`, `catenary`, `timeline`, `bounds=0`, multiple screens, `check`, `sheet`, `pathtrace`.
Also used in a second pass: layered `mat` blocks (`base`, `layer` with `mask`, `grime`, `wear`, `dust`) for the quay stone (paving joints, tide stain) and the hull (strake lines, pitch below the waterline).
Not used, for lack of time: ports/`attach`/`span`, `rig`, `response`, `joint`, AOV passes.

## What worked well

- The first 250-line draft compiled on the first `check` and the first render was already recognisable. For a language read for three minutes, that is the headline result.
- `fn` + `surface` is an excellent way to build a hull: three one-line profile functions (half-breadth, depth, sheer) gave a plausible round ship, and tuning the look meant editing exponents. `thickness=` with `back_mat=` gives a planked inside for free.
- `sweep` with an expression radius (`0.20 + 0.05 * sin(u * 180 * 11)`) made a convincing furled sail in one line.
- `t` as an ordinary variable: `at 0 0 0 ry=(t * 60) { Wheel }` and `group load CX (TIPY - hoist(t)) TIPZ` were all the animation needed. No joints required.
- Sub-second raster iteration. Six look-and-fix cycles fit in a few minutes.
- `check --json` is easy to post-process; grouping overlaps by path with indices stripped gave a usable summary in one line of Python.
- Path tracing the same file gave water reflections and softer light with no scene changes (960x600, 32 spp, 22 s).

## Friction and issues (most severe first)

1. **Raster clips `bounds=0` backdrops that the path tracer shows.** `ball haze 80 -1 -14 30 3.6 12 bounds=0` (a headland about 80 m away) is absent in `hero.png` and present in `pt.png`. The two backends disagree about the same scene, and the raster one drops geometry silently. The far plane should include `bounds=0` geometry even if framing ignores it, or at least warn.
2. **`check` has no notion of intended contact, so the signal is buried.** 75 "Error/Overlap" findings, nearly all deliberate: stacked sacks (25), quay blocks and breakwater blocks butted together (13), mooring rings set into the quay face (10), axle through trestle beams (6), jib feet on the quay (6), ropes into bollards. The two real mistakes I had (a rope ring at the wrong radius, sacks hovering) were among the 6 `floating` entries and easy to miss under the overlap list. Suggestions: sort `floating` first; let a group opt in to self-overlap (`group sacks ... overlap=ok`) or declare `embed a in b`; treat rope-like primitives (`rod`, `catenary`, `ring` under some radius) as allowed to penetrate.
3. **`floating` reports a misleading partner and distance.** The worker's head sat 40 mm above the torso in the same `at` block, and was reported as `Crane:1/ball:1 <-> Crane:1/Wheel:1/band:1 | 1349 mm`. The metric appears to be measured to some part in a different group, skipping the nearest sibling, so the number does not tell you how far to move the part.
4. **`--az/--el` orbit ignores the scene camera distance** and frames from far outside (my arcade's blind back wall filled the frame and the finite water slab was exposed). I ended up adding a second `scene` to get a second camera, which required moving all content into a `def`. A `camera NAME ...` list inside one scene, selectable with `--camera`, would avoid that.
5. **Inclusive `for` ranges are easy to get wrong**: `for i 0..7` yields 8 iterations. I wanted that for piers and then needed `0..6` for the arches between them. Fine once known, but it differs from most languages; a half-open form (`0..<7`) would help.
6. **`cyl M x y z r h top_r`**: the optional `top_r` is positional and silently accepted. I meant a bevel and got flared bollards. Named `top_r=` would be safer.
7. **Finite ground plane as "sea".** There is no infinite plane or horizon; a 220 m `box ... bounds=0` works for the hero camera, but any other view shows the edge.
8. `sheet` draws `bounds=0` parts although it ignores them for framing, so the headland ellipsoid cuts across the side view at full size.
9. Flat sky: `sky #hex` gives a single flat colour in both backends. A two-colour gradient (`sky #zenith #horizon`) would do a lot for exterior scenes; this one reads overcast although it is meant to be early morning.

10. **`light` power and `sky` fog have no stated units or sensible scale, and a wrong guess whites out the frame.** `light #9db8e0 -6 9 14 60 900 shadow=0` (meant as a soft sky fill 20 m away) turned the whole image white; `2.5` was still too strong and removed all visible sun shadow, so I deleted the light. `sky #e6c3a0 0.26 0.012` (third positional = fog) produced near-total whiteout at 30 m; `0.0012` was still a heavy veil. The reference gives neither units nor example magnitudes for either. An example line with typical outdoor values would have saved three renders.
11. **Fog skipped one material.** In the fogged render the furled sail (`sweep linen ...`, a one-line `mat` with `fbm` and `bump`) stayed at full contrast while everything around it at the same depth was veiled. I removed fog rather than investigate, so no minimal repro; the file state was the current scene plus `sky #e6c3a0 0.26 0.012`.
12. **Sun shadows are faint and soft at this scene size** (45 m of in-bounds geometry): long raking shadows from a sun at 11 degrees elevation barely register on the quay in raster, while the path trace shows them. A shadow-map resolution or cascade control would help low-sun exteriors.

## Language design feedback

- **Rotation about an arbitrary axis.** To spin a wheel whose axle is along x, I built it around y and nested `at ... rz=90 { at 0 0 0 ry=(t*60) { Wheel } }`. It works, but the Euler order of `rx/ry/rz` in one `at` is not stated in the reference near `at`, so nesting was the safe choice. `at ... axis=(1,0,0) angle=...` would be clearer. `ring`, `band` and `cyl` would also benefit from an `axis=x|y|z` option; half of my `at ... rx=90 { }` wrappers exist only to reorient a single ring or arch.
- **World-space connections across groups.** The hoist rope runs from the jib head (inside `group crane`) to the load (inside `group load`). With coordinate primitives I had to hoist both end points into top-level constants (`TIPY`, `TIPZ`, `CX`) and subtract the crane's group offset by hand inside `Crane` (`TIPZ + 6.0`). This is exactly what ports are for; I did not have time to learn them, and the pitfalls sheet says literal ports are unimplemented, which discouraged trying. A cheap intermediate would be named points: `point jib_head = (x,y,z)` inside a def, readable from outside as `crane.jib_head` in any coordinate slot.
- **Positional numeric soup.** `box M x y z w h d`, `ball M x y z rx ry rz`, `cyl M x y z r h top_r` are fast to type and hard to review. Parenthesising every expression argument (required because of whitespace splitting) adds noise: most of my lines look like `box tufa (20 + 0.5 * sin(i * 50)) (0.3 + ...) ...`. Comma-separated arguments would remove the need for parentheses.
- **Layered materials were quick to get right.** `layer joints { mask ... * step(0.9, ny) }` gave paving joints only on upward faces, and `mask clamp((1.0 - wy) * 2.2, 0, 1)` gave a tide stain, both on the first compile. Being able to use `ny` and `wy` in masks is the important part. Two wishes: a built-in brick/ashlar pattern function (I hand-rolled one from `fract`/`floor`/`step`), and an object-space height so the hull's pitch line does not move when the ship bobs.
- **No random function noticed in the quick read**, so I used `sin(i * 77)` hashes for block jitter. A documented `rand(i, seed)` in the primitives section would help.
- **Materials**: one-line `mat name #a #b fbm(...) rough= bump=` is a very good ratio of effort to result. World-space `wx/wy/wz` means the wood grain on the rotating wheel and the bobbing ship swims through the object during animation; an object-space coordinate option is needed for animated parts.

## Scaling notes

At 250 lines and 255 parts everything stayed instant (compile under 100 ms, check 145 ms).
Organisation by `def` per object plus one `def Harbour` for the layout worked.
The weak point when growing is coordinate bookkeeping between defs and the overlap noise in `check`, which grows with every stacked or embedded prop.

## Unfinished / known flaws

- Light is now a low warm sun raking along the quay with a peach sky, and the path trace reads as early morning. The raster hero is still flatter than the path trace: weak shadows, flat single-colour sky, no fill light (see issues 10 and 12), no `rig`.
- The ship has no rigging blocks and no anchor; the hull meets the water with no waterline detail. Mooring lines are thick and end in mid-bollard.
- The hoist rope does not wind on the drum: the rope from drum to jib head is static while the load rope changes length. There are no pulleys in the block, only boxes.
- The worker is a box, a ball and two rods.
- The headland is missing from raster frames (issue 1).
- Remaining `check` findings: 77 overlaps, 0 floating, 0 near-miss. The overlaps are intended contact or embedding as listed in issue 2 (the worker's feet now sink slightly into the tread, which added two).

## Did the pitfalls sheet help?

Yes; it is the reason the first draft compiled.

- Saved time: parenthesise every expression argument (used on almost every line); always pass `--screen`; `bounds=0` backdrop clipping (I recognised the missing headland immediately instead of debugging); joints ignore group translation (I skipped joints and used `at ... ry=(t*k)`, which worked first time); expect intentional overlaps from `check`; `fn` + `surface`/`sweep` listed as a strength pointed me straight at the hull approach.
- Not exercised, so unverified: light radius, unary minus with `**` (I avoided the form), literal ports, sdf box round, emissive and glass notes, `drape`, `seat`, `response`.
- Unclear: "error line numbers are relative to the enclosing def" — I never saw an error, so cannot say. "Keep backdrops moderately close" has no number; 80 m was already clipped with a scene about 45 m across.
- The sheet's `light ... radius` entry warned about range but not about `power` scale, which is where I lost time.
- Still tripped on, not on the sheet: `light` power and fog magnitudes; inclusive `for` ranges; positional `top_r` on `cyl`; `--az/--el` reframing from far away; `floating` reporting a distant partner; world-space procedural textures swimming on animated parts; path tracer showing `bounds=0` geometry that raster clips.
