# Round 3 field notes: `synth` (modular synthesizer wall)

Written by a Claude agent under a 15-minute budget, so this is a short-session report: about four minutes of reading, six of building, the rest on renders and these notes.

## Scene

`examples/r3_synth.studio`, 297 lines, 960 parts, 147k tris, compile ~135 ms, raster ~0.5 s at 1600x900.

A walnut cabinet with three rows of eight invented modules (24 instances of one `def Module seed kc scr`), each with a faceplate, hash-driven knobs with pointer lines, a toggle switch, three LEDs, four hex-nut jack sockets and optionally a scope screen (canvas `tex`).
34 of the 37 patch cables are `span catenary` runs between plug parts placed at jack positions picked by a deterministic permutation `fn`.
In front: a desk lamp, a 29-key keyboard, a two-module desktop skiff patched through real `def` ports, and a reel-to-reel deck whose reels spin with `t`.

Features used: `const`, `fn` (hash and jack addressing), `tex`, one-line and block `mat`, parametric `def`, `let` part templates, `place` with handles, `port` exports on three defs, `attach` of plugs onto those ports, `span catenary` (37 of them), layered `mat` (`base`, `grime`, `wear`, `dust`) on the walnut and faceplates, `paint a -> b`, `for`/`if`, `t` animation, `light`, `check`, `sheet`, `--pass normal`, `pathtrace`.
Not used: `rig`, joints, `response`, `seat`/`project`.

## What worked well

- First compiling frame of the whole scene took about two minutes and three trivial error fixes. Sub-second render and 15 ms `check` made visual iteration free.
- `def` ports through placed handles work exactly as hoped, including through a rotated placement:
  ```studio
  let s1 = place Module 0.32 0.825 0.62 rx=-65 seed=71 kc=3
  let deckh = place TapeDeck 0.82 0.75 0.14 ry=-14
  span catenary cab_red from s2.out3 to deckh.line_in r=0.0028 sag=0.008 segs=28
  ```
  The cable lands on the socket of a tilted skiff and of a yawed tape deck with no arithmetic on my side.
- `span catenary` from canonical ports of a rotated part (`pa.top` of a `cyl` placed `rx=90`) is exact; the verifier confirmed it indirectly by reporting every plug as a 3.2 mm overlap with precisely the jack nut it was aimed at.
- `fn` as a scene-level addressing scheme (`jx(id)`, `jy(id)`, `jrow(id)`) plus `mod` permutations gave collision-free "random" patching in four lines.
- `paint face_a -> face_b { place Module ... }` is a workable way to vary a def's material.
- Error messages were short and pointed at the right construct every time.

## Friction and issues (most severe first)

1. **Ports do not scale past hand-named handles.** This is the main finding for a "ports at scale" test. Modules instantiated in a `for` loop cannot be addressed afterwards: there is no array of handles, no indexed handle (`mod[i].out0`), and no indexed port name (`port out[k] = ...`). So the 24 cabinet modules export `out0`/`out3`, and nothing can consume them. The 34 loop-generated cables instead re-derive jack positions from shared `fn`s and place a plug part there to get a frame for `span`:
   ```studio
   let pa = place plug_p (jx(ia)) (jy(ia)) (FZ + 0.011) rx=90
   let pb = place plug_p (jx(ib)) (jy(ib)) (FZ + 0.011) rx=90
   span catenary cab_red from pa.top to pb.top r=0.0028 sag=sg segs=28
   ```
   That is coordinate placement with a port-shaped veneer; if the `Module` layout changes, the `fn`s must be changed in step and nothing checks they agree. Only the three hand-written skiff/deck/aux cables use true def ports.
2. **No way to declare intended contact, so a correct patch bay is 136 "errors".** Every plug seated in a socket reports `[Error/Overlap] ... j2:1/cyl:2 <-> .../Cables:1/pa:4 | 3.20 mm`. The real findings (cables through the desk, a knob clipping a screen bezel) were only visible after `grep -v`. The text output also truncates at 25 with "+126 more", so the interesting ones were hidden by default.
3. **Material is not a value.** Choosing one of six cable colours needs a six-branch `if/else if` repeating the entire `span` line. `paint` cannot help because the material is the span's own argument. Same for LED colour.
4. **`place` rejects an inline part expression.**
   ```studio
   let face = place (box face_a 0.157 0.1335 0.003) 0 0 -0.0015
   ```
   `unknown part or def '(box face_a (MW - 0.003) 0.1335 0.003)'`. A separate `let face_p = box ...` is required. Fine, but the message could say "place takes a named template".
5. **A def containing only lights cannot be placed.** `def Lights { light ... }` then `place Lights` gives `part 'Lights' produced no geometry`. I wanted to share a light set between two scenes; the workaround was to move the lights into the geometry def.
6. **Block `mat` statements must be one per line.** `mat led_r { color = #ff3020  emit = 4.0 }` fails with `unexpected character '=' in expression '#ff3020 emit = 4.0'`. A `;` separator or a clearer message would help; the docs' `layer` grammar shows `;` separators, which suggests they work.
7. **One false `floating` on a cable**, which appeared after a sag tweak and disappeared again after I replaced the enclosing `group rack` with plain `place` calls: `floating Studio:1/rack:1/Cables:1/catenary:10 <-> Studio:1/box:3 | 33.4 mm`. The cable's ends were on plug ports like all the others. Not reproduced in isolation (no time).
8. **Catenary `sag` semantics are undocumented** (below the chord? below the lower end? metres or fraction?). I tuned by eye. Sag is always world -Y, so cables between jacks on an upward-tilted panel sag into the panel; a `sag_dir=` or "sag away from port normals" option would fix that.
9. Box UVs in metres (from the pitfalls sheet) means every screen decal needs `sample(scope, u / 0.092, v / 0.038)` with the box size duplicated in the material.

## Language design feedback

- Give loops a way to yield handles. Any of these would have made the scene honest about ports:
  ```studio
  let mods = for id 24 { place Module ... }        // list of instances
  span catenary red from mods[ia].jack[ka] to mods[ib].jack[kb]
  ```
  and inside the def, `port jack[k] = j.front` in a `for`. Path-based lookup would also do: `port("Cabinet/Module:11/j2").front`, since `check` already prints exactly those paths.
- Let materials be `let`-bindable and selectable: `let m = pick(i, cab_red, cab_yel, cab_blu)`.
- Contact declarations: `mate pa with jack` or a `socket`/`plug` port kind whose overlap is expected, and a `verify { ignore "**/Cables/p*" }` path filter.
- A `plug`-style end cap option on `span` (`cap_a=plug_p`) would remove the marker-part idiom.
- Lights should be placeable on their own (a def of lights is a natural rig).

## Scaling notes

950 parts and 145k tris cost nothing: 135 ms compile, 15–20 ms verify.
What does not scale is verifier output (hundreds of intentional overlaps) and anything needing per-instance identity from a loop.
`at ... { place Def args }` plus hash `fn`s was a comfortable way to get variety from one def.

## Second pass (look and skiff cables)

A later ten-minute pass added a practical desk lamp, darker room, paired LED lights, layered wood and faceplate materials, and fixed the skiff cables. New findings from it:

- **`attach` onto a def port is the right idiom for plugs**, and fixed the cables that cut through the skiff. A chord from a jack on an upward-tilted panel to a distant target necessarily passes through the panel; standing a plug on the port first moves the cable's start along the port normal:
  ```studio
  let q5 = attach plug_p.bottom to s2.out3
  let q6 = attach plug_p.bottom to deckh.line_in
  span catenary cab_red from q5.top to q6.top r=0.0028 sag=0.004 segs=28
  ```
  A `span ... lead=0.03` option (leave each port along its normal for a short distance before curving) would give this directly and would also make wall cables bow outward instead of lying in one plane.
- **`wear`/`grime` on large flat plates produces marbled streaks**, visible in `closeup.png` on the light faceplates. My guess, not confirmed in source: `edge`/`cavity` are baked per vertex (the docs call them "baked mesh attributes") and a faceplate is a coarse box, so interpolation across large triangles shows as blotches. It reads as patina from a distance and as an artifact up close. Some documented guidance ("layered weathering needs tessellated or bevelled meshes") or a `subdivide=` flag on `box` would help.
- **A lamp shade made with `lathe` is reported as a solid.** The lamp socket sitting inside the hollow shade is `overlap ... cyl:2 <-> lathe:1 | 57.5 mm`, although the two only touch at the shade's neck. The verifier seems to treat the lathe's hull or closed profile as filled.
- **Local-light shadow maps are coarse**: the lamp shade's shadow on the wall and desk has stair-stepped edges in the raster (`hero.png`); the path trace is clean.
- **A refactor silently deleted the keyboard** and nothing warned me: I only noticed because the render looked empty. Not a language problem, but a `check` line listing top-level groups with part counts would make such losses obvious.
- Path-trace time for the same 960x540, 48 spp frame was 33 s in the first pass and 4.7 s in the second, presumably GPU contention from the other agents; treat timings in these notes as noisy.

## Unfinished / known flaws

- Faceplates have no printed legends, and their wear pattern is blotchy up close (see above).
- The raster glow from LEDs and the VU window is faked with small `light`s; the VU window blooms as a blocky patch, and the lamp bulb's light passes through the shade in the raster because the light sits inside it with only a coarse shadow map.
- Remaining `check` findings (143 overlaps, 0 floating, 0 near-miss on both screens), all understood: 136 plug-in-socket overlaps (intended), tape path touching the reels (intended), reel hubs 1 mm into the deck body, and the lamp bulb/socket/shade contacts (intended; the 57.5 mm shade figure is the lathe issue above).
- Several long cables hang below the cabinet's bottom rail in front of the desk edge, and cables pass in front of knobs without avoiding them.
- Animation (spinning reels) was written but no frame other than `t=0` was rendered.
- No `rig`, joints or `response` modes were exercised.

## Did the pitfalls sheet help?

Yes; it is the reason a first frame existed after two minutes.

- Saved time directly: light `radius` is a range in metres (I would have written centimetre radii for LEDs); parenthesise arithmetic arguments (I wrapped every one, and had zero expression errors); literal ports and raw points in `span` are unsupported (I went straight to plug marker parts); always pass `--screen`; emissive does not light the raster (I paired emitters with lights from the start); box UVs are in metres (explained the blank scope screen on first sight); materials take no parameters, use `paint a -> b`.
- Not exercised, so unverified: joints, `alpha`, `surface`, `drape`, `seat`, stylized responses, far-plane clipping.
- Slightly off: "very many thin rods can produce false `floating`" matched what I saw once, but it was a single cable among 34, so "can happen sporadically to a single thin span" is closer.
- Still tripped on, and worth adding: `place` needs a named template (no inline part); a lights-only def cannot be placed; block `mat` needs one statement per line; def ports are reachable only through a `let` handle, never from loop-created instances; catenary sag is world-down and its units are undocumented.
