# r3 loom — Jacquard hand loom, field notes

Scene: `examples/r3_loom.studio`. Renders: `renders/r3/loom/`.

## Scene

A 19th-century Jacquard hand loom in a weaver's attic, animated through the weaving cycle.

- 566 lines, 5 screens (`main` attic, `detail` head and cards, `shed` close-up, `exploded` ink view, `studio` bare loom for the contact sheet).
- `main`: 3593 parts, 255k tris, 23 materials, 1 texture. Compile 260–330 ms, raster 30–90 ms when the GPU is idle.
- 160 warp threads, each with its own heddle eye, heddle cord, neck cord, lingo cord, lead lingo and hook (7 rods + 1 ball per thread, 1120 thin rods plus 320 hook wires, 160 needles, 81 reed wires).
- 20 laced cards looping over a square card cylinder, about 1600 individually punched holes.
- One function drives three things, so they always agree:

  ```studio
  fn lifted(i, k) = step(mod(abs(mod(i, 20) - 10) + abs(mod(k, 20) - 10), 10), 4.5)
  ```

  It decides which threads rise on pick `k` (CPU, per thread), which holes are punched in card `k` (CPU, per hole), the brocade pattern in the cloth (`mat`, WGSL) and the point-paper draft on the wall (`tex`).
- Animation (5 s loop = 2 picks): treadle joint presses, lever joint rocks, griffe rises, the selected hooks and their threads lift, the shuttle crosses trailing a weft thread, the batten joint beats, the cylinder joint turns 90 degrees and the chain advances one card along a stadium-shaped path.
- Features used: `const`, `fn` (shared across scene, `mat` and `tex`), `tex` with nested `for`/`if`, layered `mat` (`base`, `extends`, `grime`, `wear`, `dust`), `def` with a parameter (`Loom ex=1` for the exploded view), part templates + `place`/`attach`, custom `port` in joints, `span rod` between joint ports, four `joint`s, `radial`, `sdf` (shuttle), `decal`, `rig`, `response ink`, `verify`, `--pass direct`, `--mode clay`, `sheet`, `play`, `pathtrace`, `export` (glb, not opened).

## What worked well

- **It compiled and looked like a loom on the first run.** The first full draft (480 lines) had one error (the `sdf box` arity below). Positional primitives plus `for` are a very direct way to write a machine.
- **Thin-part performance is a non-issue.** The loom never got above 0.35 s compile. A synthetic test of animated rods:

  | rods | tris | compile | whole `render` process | `check` verify |
  |---|---|---|---|---|
  | 10 000 | 0.64 M | 64 ms | 0.15 s | 5 ms |
  | 20 000 | 1.28 M | 136 ms | 0.23 s | 10 ms |
  | 40 000 | 2.56 M | 236 ms | 0.33 s | 19 ms |

  The mesh cache helps: 3533 instances collapsed to 160 unique meshes.
- **Time is just a variable.** `t` is visible in `def` bodies, so per-thread motion is ordinary arithmetic, and recompiling per frame is cheap enough that it does not matter that 1100 rods are rebuilt each frame (`play`, 21 frames at 640 px: about 5 s).

  ```studio
  let pk = floor(t / CYCLE)
  let u = fract(t / CYCLE)
  let gl = 0.38 * sin(13 * shed_of(u))     // griffe lift from the lever angle
  for i NT {
    let up = lifted(i, pk) * gl
    rod silk_warp x YW ZB x YW+up ze 0.0011
    ...
  }
  ```

- **`span` between joint ports tracks the joints at every `t`.** The treadle cord is one line and stays attached through the whole cycle:

  ```studio
  let cord = span rod linen_cord from lever.front to treadle.tip r=0.004
  ```

  I only found this late. My first version duplicated both joints' trigonometry by hand to get the rod endpoints.
- **`fn` shared between CPU geometry, WGSL materials and `tex`.** This is the best thing in the language for a subject like this. The cloth pattern, the cards and the shed cannot drift apart.
- **`def` parameter for an exploded view.** Because cord endpoints are computed, raising the head by `0.45 * ex` stretches the 160 neck cords automatically.
- **`check --json`** was easy to summarise with a ten-line script, and the suggested cut strings are a good idea.
- `response ink` gave a usable technical-illustration look with four lines.
- `sheet` on a bare-loom screen is a useful orthographic sanity check: it showed immediately that the lever tilts the right way.

## Friction and issues

Ranked by how much they cost or how misleading they are.

### 1. `bounds=0` geometry does not reliably cast sun shadows (engine)

I marked the attic `group room bounds=0 { ... }` as the docs suggest for backdrops. The sun then lit the walls *above the loom's height* as if the roof and left wall were absent, with a hard horizontal cut-off at about the loom's bounding-box top. Removing `bounds=0` from the room fixed it at once. It looks like the sun shadow map is fitted to `world.bounds`, so occluders outside it are dropped. (`moon.md` reports the same cause from the other side.)

Repro: a closed room marked `bounds=0` with one window, a small object inside, low sun through the window. Walls far from the object are sunlit.

Consequences: an interior has to be in-bounds, which then breaks `sheet` and `--az/--el` (item 6) and puts the room into `verify`.

### 2. Verifier reports about 1600 false `floating` parts once thin rods are present, with `capped=0`

With the 1120 warp/harness rods in the checked set:

```
parts_checked=3632 ... capped=0, verify=557.25ms
Summary: overlaps=33 (> 1.5mm), floating=1814 (> 6.0mm), near_miss_gaps=0
```

The "floating" parts were the card holes and cards, which sit flush on their cards and on the cylinder and have nothing to do with the warp. Deleting only the `group warp { ... }` block gave `floating=19`. Verify time was 57 ms before the rods' ends were made flush (when they overlapped the comber board, giving cheap unions) and 560 ms after.

My reading of `crates/studio-ir/src/verify.rs` (not confirmed with a debugger): the contact-graph stage has its own `SceneBudget` taken from `max_total_node_visits` / `max_total_tri_tests`; long diagonal rods have large AABBs and produce many contact candidates, the budget runs out, the remaining pairs are never unioned and their parts fall out as ungrounded. That stage's exhaustion is not reflected in `capped=`.

A simpler test (10 000 pegs flush on a board) did not trigger it, so it needs many long, thin, diagonal parts.

Workaround in the scene: `group warp bounds=0 { ... }`, with a comment. That is a misuse of `bounds=0` (it also makes the warp count as a grounding surface), so the remaining report is weaker than it looks.

Wanted: report contact-stage budget exhaustion; never turn "ran out of budget" into "floating"; and a `verify=0` attribute on a group that is separate from `bounds=0`.

### 3. No way to declare an intended interpenetration

After cleanup, the remaining loom overlaps are all intentional:

```
drive/rod:1  <-> drive/lever/lv      19.61 mm   axle through the lever
batten/rod:1 <-> batten/swing/box    19.00 mm   rocking shaft through the swords
head/box:19  <-> drive/link          10.63 mm   link pinned into the griffe lug
lever/lv     <-> drive/cord|link      6-9 mm    span ends at a face-centre port, lever is rotated
frame/cyl:5  <-> cloth/beam           3.00 mm   cloth wrapped over the breast beam
```

`check` exits non-zero on these. A mechanical model is mostly shafts in holes. Proposed:

```studio
verify { allow "drive/rod" in "drive/lever/*" }      // by path
rod iron ... fit=through                              // or per part
```

Also `span` to a rotated part's face port always overlaps that part slightly at an angle; spans created from ports get `contact_link_tol_mm` in the source, but that was not enough here.

### 4. `check` cannot verify a time other than 0

`check` has no `--time`. At `t=0` no hook is lifted and the batten is at rest, so the interesting poses are unverified. `render --verify --time` exists and works, but renders a frame to do it. Wanted: `check --time T`, or `check --sweep N` that samples the timeline and reports the worst finding per pair.

### 5. Doc / implementation mismatches

- `sdf` box: LANGUAGE.md section 5 says `box x y z w h d [round]`.

  ```
  Error: Compile error: in 'Loom' line 183: sdf box expects 6 arguments (x y z sx sy sz), got 7
  ```
- Literal port frame: LANGUAGE.md section 4 shows `port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)`.

  ```
  Error: Compile error: in 'Loom' line 149: port 'front': expected frame reference or project(...), got '(0.70, 2.62, 0.65) n=(0, -1, 0) t=(1, 0, 0)'
  ```
  The form from STUDIO_V2_SPEC works: `port lug_end at 0.70 2.335+hy+gl ZH n 0 1 0 t 1 0 0`.
- `span ... to <3D point>`: docs say "two 6-DOF port frames (or 3D points)".

  ```
  Error: Compile error: in 'Loom' line 162: unknown port or frame reference '(0.70, 2.335+hy+gl, ZH)'
  ```
  I had to declare a throwaway `port` to span to a computed point.
- "Exact line numbers in diagnostics": line numbers are relative to the enclosing `def`/`scene`, not the file. `in 'Loom' line 183` was file line 313.
- "Whitespace-tolerant expressions": not in positional arguments.

  ```studio
  box a q - 0.1 0.5 0 0.2 0.2 0.2
  ```
  ```
  Error: Compile error: in 'main' line 6: invalid arguments for shape 'box' (got 8 args)
  ```
  I wrote every positional expression without spaces and used `0-ta` for negation to be safe (I did not test whether a leading unary minus on an expression is accepted). The error would be better as "argument 2 `q` is followed by `-`; expressions with spaces need parentheses".
- `place (box a 0.1 1 0.1) 0 0.5 0` gives `unknown part or def '(box a 0.1 1 0.1)'`. A template must be bound with `let` first. Fine, but the message could say so.

### 6. Orbit views and `sheet` are useless for an interior

With the room in-bounds (forced by item 1), `sheet` and `render --az/--el` frame the whole room from outside and show four views of a plaster box. I added a `studio` screen with only the loom to get a sheet. Wanted: `--subject <path>` for `sheet`/`render` (frame that group and hide the rest), matching `rig subject`.

### 7. `box` UVs are in metres, not 0..1 per face

A `tex` sampled with `u, v` on `box draft_mat ... 0.62 0.62 0.006` showed a 62 % crop of the texture. On a 1 m box it shows all of it. Not documented. `decal` maps 0..1 and was the fix. The docs should state each primitive's UV convention.

### 8. One path-traced frame showed the `decal` texture cropped (not reproduced)

The wall draft is `decal draft_mat -1.5 1.75 -2.136 0.62 0.62` with `color = sample(draft, u, v)`. One 96 spp path trace, started after the scene had been switched from a `box` to this `decal`, showed the same crop the 0.62 m `box` gave in item 7, while the rasterizer showed the whole draft. The final path trace of the same decal (`hero.png`) shows the whole draft. I changed nothing related in between and have no explanation; treat it as an unconfirmed observation, possibly a stale cache. Separately, the sun patch and glazing-bar shadows are much softer in the path-traced frame than in raster.

### 9. Joints are rotation-only

The griffe, the shuttle, the 160 hooks and the chain all translate. They are animated with `at x y+expr z` or by recomputing endpoints, which renders correctly but is outside the kinematic tree. By the docs' description glTF/USD export only samples `joint` rotations, so I expect the exported clip to contain the treadle, lever, batten and cylinder but not the shed, shuttle or chain advance. I exported a `.glb` (3.2 MB, 0.3 s) and did not open it, so this is unverified.

Wanted: `joint name at P axis=(...) slide=<expr>` (prismatic), and ideally animated `at` blocks becoming transform nodes when their arguments depend on `t`.

### 10. Smaller things

- With several scenes and no `--screen`, `check` and `render` pick the last scene. I expected the first, or `main`.
- `check ... | head` panics: `failed printing to stdout: Broken pipe (os error 32)`.
- `play` writes square frames only (`--size`), has no `--pass`, and produces no strip, GIF or video. A `--strip` option that tiles N frames into one PNG would make animation reviewable in one look.
- Finding paths like `loom:1/Loom:1/warp:1/rod:856` are hard to map back to a loop iteration. Loop indices in the path (`rod[i=122]`) or the source line would help.
- Lowering `sky` ambient from 0.16 to 0.10 and rig `ambient` from 0.16 to 0.09 made no visible difference in the raster image. I do not know which of the two is in effect when both are set.
- The raster image has no bounce light, so the room reads grey; the path tracer gives a warm room from the same file. The two are different pictures, not a preview and a final.
- In the path tracer the 2 mm threads nearly vanish at 1280 px; in raster they alias into moiré at distance.
- 19 of 80 `ball`s (r = 3 mm) embedded in a 1.8 mm card were reported `floating`, while `cyl`s in the same position were not. I replaced them and did not investigate.

## Language design feedback

- **`t` inside `mat` made the take-up trivial.** The woven web advancing one pick per cycle is two lines in the cloth material (`let adv = floor(t / 2.5) + smooth(...)`), with no geometry change. `const` values are visible in `mat`, but I wrote `2.5` and `1.28` as literals there out of caution and did not test `CYCLE` in a `mat`.

- **Loops are good, but there is no way to return more than one number.** The card chain path needs position and tangent angle; I wrote two piecewise functions with the same four-way `choose` ladder:

  ```studio
  fn ch_phi(s) = choose(s < CA, s / CR * 57.29578, choose(s < CA + CL, 180, choose(...)))
  fn ch_cy(s)  = choose(s < CA, 0, choose(s < CA + CL, CA - s, choose(...)))
  ```

  Wanted: tuple/vector-valued `fn` and destructuring `let (y, z, phi) = chain_at(s)`, and a multi-line `fn` body with `let` and `if`. Also `pi` as a constant outside `mat` (I typed `57.29578` and `0.15707963`).
- **A path primitive would have replaced most of my code.** "Place N things along this closed path at arc length `s`, oriented to the tangent" is the card chain, any belt, chain or track.

  ```studio
  path chain closed { arc 0 CYC CZC r=CR 0..180; line ...; arc ...; line ... }
  along chain count=NC offset=prog*CPITCH { box card_paper 0 0 0 0.42 0.0018 0.069 }
  ```
- **A thread primitive.** A warp thread is a polyline through beam, eye and fell. I emit one `rod` per segment and one statement per cord. `polyline M r x0,y0,z0 x1,y1,z1 ...` with expressions per point (today `tube` exists but smooths the corners), plus a minimum on-screen width so sub-pixel threads do not alias or vanish.
- **Integer arithmetic.** `mod(i, 8)` and `floor(i / 8)` everywhere. `i % 8`, `i // 8`, or a two-variable grid loop that also binds the flat index, would read better. `grid` does bind `ix`, `iz`, `i`, but spaces parts itself, which is wrong when each cell computes its own position.
- **Conditionals on numbers.** `if lifted(i, j) > 0.5 { ... }` is fine. Nested `if u > 0.22 { if u < 0.5 { ... } }` was me avoiding `&&`, which I did not find in the docs.
- **Joint children are written in world coordinates at rest pose** in the v1 style I used. It works, but nothing checks that the pivot I typed matches the parts. The port-anchored form is better; I should have built the batten that way.
- **Ports on joints are the right abstraction for linkages.** Once I used `lv.front` / `eye.top` plus `span`, the drive train became declarative. A `link`/`pin` statement that also registers the two parts as intentionally connected (item 3) would complete it. A closed-loop constraint ("solve treadle angle so the cord has constant length") would remove the last hand-tuned relation: I first chose `treadle = 9 - 5*shed` degrees by estimating the cord travel, then replaced it with a hand-derived `asin` relation; a solver would make that one line instead of a derivation.
- **`rz` and the sun vector**: I lost several iterations to my own sign confusion about which end `rz=28` raises and whether `sun dx dy dz` points to the sun. One sentence each in the docs ("positive `rz` raises +x"; "`sun` direction is toward the sun") would have saved them.
- **`bounds=0` carries four meanings**: excluded from framing, excluded from verification, treated as ground, and (accidentally) excluded from shadow fitting. Separate attributes (`frame=0`, `verify=0`, `ground=1`) would let an interior be written honestly.

## Scaling notes

- Organisation: one `def Loom` of about 250 lines with a `group` per subsystem was manageable. Shared dimensions as top-level `const` were essential, since the warp, harness, head and cards all index the same 8 x 20 hook grid.
- Compile/render time never limited iteration. The loop was edit, render at 1280 px, look. Each cycle was under a second of machine time.
- Path tracing: 960x720 at 32 spp took 29 s, 1280x960 at 96 spp took 117–133 s (GPU shared with other jobs); the final `hero.png` is 64 spp.
- Verify noise is what scaled badly. The first check had 371 overlaps and 22 floating. About 250 were real modelling slips that it found correctly (cords passing through a bearer, reed wires 0.1 mm from threads, hangers 6 mm from the posts they hang on); those were worth having. Then came the false-floating flood (item 2) and the intentional pins (item 3). The default 25-line listing is dominated by whichever category has the most instances, so I summarised `--json` by path pattern myself. Grouping findings by `(kind, path-without-indices)` with a count would be a better default.
- Debugging lighting in a closed room was the slowest part: three or four renders to learn that the sun leak was `bounds=0`, because orbit views cannot see inside the room.

## Unfinished / known flaws

- Final `check` on `main`: `overlaps=15, floating=5`. Loom: the six intentional pin/axle/cord overlaps of item 3, the cloth on the breast beam, one ratchet tooth and one lacing rod reported floating. Props: stool legs sunk 2 mm into the floor, and the bobbins jumbled in the basket overlap each other (5 overlaps, 3 floating); I left the basket as a heap. `exploded` additionally reports the batten as floating, which is the point of that view.
- The warp group is `bounds=0` (workaround for item 2), so nothing involving the threads and cords is actually verified. Before that workaround the thread-related findings had been fixed.
- Verified at `t=0` only by `check`. The poses in the renders (shed open, batten forward) were inspected by eye.
- The card chain's hanging runs are pushed outward by the cylinder corners with an analytic bulge (`bul * exp(depth / 0.12)`), not a solved chain: cards shift but do not tilt, so it is approximate. Checked in one frame (t=2.25).
- The cloth pattern now creeps forward one pick per cycle (take-up done in the `brocade` material with `t`), but the cloth geometry and the cloth beam roll do not change, and the 5 s loop is not seamless for the cloth (it ends two picks further on). The weft thread is drawn only while the shuttle is in flight.
- The shuttle is a simple `sdf` blob and the reed wires are sparse (81 for 160 threads).
- The treadle angle is now solved in closed form from the lever angle (`asin(sin(9) - 0.45 * sin(lever_a) / 1.09)`), assuming a near-vertical cord. I did not measure the residual length change.
- Timber materials read as flat brown at this distance; the layered `wear`/`dust` is barely visible on bevelled boxes. The Jacquard head sits above the window beam and is lit only by the rig.
- Raster hero and path-traced hero differ in mood (no bounce light in raster). `hero.png` is the path-traced one and still has some noise at 64 spp; the threads are faint and the extra warm fill light makes the room paler than the raster frame. `hero_raster.png` shows the threads more clearly.
- The glTF export was written but not inspected.
