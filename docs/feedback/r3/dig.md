# r3 `dig` — palaeontology dig in red badlands

Written under a 15-minute budget, so this is a short-session report: what a newcomer can get done fast, and what got in the way.

## Scene

`examples/r3_dig.studio`, 284 lines, 482 parts, 147k tris, compile ~135 ms, raster ~30 ms warm.
A stepped quarry pit (three nested box rings) holding a sauropod skeleton: 26 instances of one `def vertebra` placed and scaled along `fn spx/spz/vsc`, 10 ribs each built as a seven-segment arc of tapered rods, an SDF skull (`smin` body with `sdiff` orbit, naris and antorbital opening, plus a rod jaw and peg teeth), a hind limb, a 1 m string survey grid on pegs, three plaster jackets, buckets, brushes, chisels, a ladder, a shovel, rubble, a sagging `surface` tarp on poles with guy lines, a folding table with notebook and specimen trays, and five `lathe` buttes on the horizon.
Pit walls and buttes share one procedural `strata` material (world-Y bands warped by `fbm`, switched to a plain dirt colour on up-facing surfaces via `ny`).

Features used: `const`, `fn`, block `mat` with `base`/`grime`/`dust`/`bump`, one-line `mat`, `def` + `place` with `s=`/`ry=`, `for`/`if`, `sdf` CSG, `surface`, `lathe`, `rod`/`box`/`ball`/`cyl`/`ring`, `group`, `at`, `bounds=0`, `sun`/`sky`/`camera`, `check`, `sheet`, `--pass direct`, `pathtrace`.
Not used (ran out of time, not a judgement on them): ports/`attach`/`span`/`seat`/`project`, `rig`, joints/animation, `response`.

## What worked well

- First draft (200 lines) compiled and rendered on the first try after one read of `docs/LANGUAGE.md`. The primitive vocabulary is guessable.
- `fn`-driven placement is the right tool for a spine:
  ```studio
  fn spx(u) = -3.9 + 7.4 * u
  fn spz(u) = 0.9 * sin(u * 210 - 20) - 0.35 * u
  fn vsc(u) = 0.45 + 1.1 * sin(clamp(u, 0, 1) * 180) ** 0.8
  for i NV {
    let u = i / (NV - 1)
    let ang = atan2(spz(u + 0.01) - spz(u), spx(u + 0.01) - spx(u))
    place vertebra spx(u) (0 - 0.06 * vsc(u)) spz(u) ry=(0 - ang) s=vsc(u)
  }
  ```
- Sub-second edit/render loop. Six visual iterations fit in about four minutes.
- `check --json` is easy to post-process; grouping findings by top-level group took one line of Python and immediately separated real slop from intended burial.
- `floating` findings were all real (6–10 mm authoring slop) and each was a one-number fix. After fixing: `floating=0`.
- World-space procedural materials: one `strata` mat gives continuous bands across separate wall boxes and buttes with no UV work.
- Raster and path trace agreed closely in framing and colour for this all-diffuse outdoor scene; the 800x500, 32 spp path trace took 4.6 s.

## Friction and issues (most severe first)

1. **`tube` shades much darker than `rod` with the same material.**
   Ribs made with
   ```studio
   tube bone 0.035 x,0.2,z:0.045 x,y1,z1:0.035 x2,y2,z2:0.028 x3,0.02,z3:0.018
   ```
   rendered dark grey next to cream-coloured `rod bone ...` vertebrae under the same sun (the `bone` mat has `grime 0.5` and `dust`). I did not have time to isolate whether this is flipped normals, baked `cavity`/AO on tubes feeding `grime`, or something else; replacing the tube with a loop of seven short tapered `rod`s plus `ball` knuckles per rib fixed the colour and still reads as a curve, at the cost of 14 parts per rib and long argument lists. Worth a repro: one `tube` and one `rod` side by side with a `grime` material and with a plain one.

2. **World bounds drive sun-shadow quality, and the only control is `bounds=0`.**
   With a 100 m ground slab and distant buttes in bounds, the skeleton and ribs cast no visible shadows at all — the scene read as flat and washed out. Marking the buttes and far ground `bounds=0` made shadows crisp. That forced me to split the ground into an in-bounds apron and four `bounds=0` slabs around it, which leaves a faint tonal seam where they meet.
   Wanted: a scene-level `shadow_focus <group>` / `shadow_extent 20m`, or cascades, so that backdrop geometry does not need to be lied about.

3. **`sheet` and `render --az/--el` frame `bounds=0` geometry, and `bounds=0` geometry does cast sun shadows there.**
   In `sheet.png` and `high_angle.png` the view is fitted to the full extent including the `bounds=0` buttes and far ground slabs (the pit is a small detail in every panel), and the buttes cast long, clean shadows. So in this build `bounds=0` is not excluded from orbit-view framing, and it is not excluded from the shadow pass either. Yet marking those parts `bounds=0` is what turned the hero camera's shadows from invisible to crisp (issue 2). I could not reconcile these in the time available; the shadow fit may depend on the camera as well as on bounds. Net effect: the contact sheet and orbit views are not useful for a scene with a backdrop, and I do not have a correct mental model of what `bounds=0` does. The sheet's front/right panels also sit at ground level and show the underside of the ground slabs.

4. **`sdf sdiff` structure is not documented.**
   My first attempt put a lone primitive in `sdiff`:
   ```studio
   sdf bone { smin 0.08 { ... }  sdiff 0.03 { ball -4.42 0.34 0.52 0.1 } }
   ```
   Error: `Compile error: in 'skeleton' line 29: sdf sdiff needs >= 2 children`. The message is good, but the doc should state that the first child is the base and the rest are subtracted (and that the base can be a nested `smin { ... }`).

5. **Error line numbers are def-relative** (`in 'skeleton' line 29`), confirmed. File-relative, or both, would save a count.

6. **`check` has no notion of "buried in" / intended contact.**
   Final summary: `overlaps=307, floating=0`. Every overlap I inspected is intended: bones half-sunk in the pit floor (28), vertebra/rib/limb joints inside the skeleton (79), pegs driven into the floor (30), rubble sunk into the ground (36), jackets/ladder/shovel resting into surfaces. Exit status is non-zero regardless, so `check` cannot gate this scene.
   Wanted: `embed` / `contact` declarations, e.g. `group skeleton embed_in=quarry { ... }`, or `verify { allow_overlap skeleton quarry }`, plus a way to mark a `def` as internally fused (`ignore_same_parent` did not cover vertebra-vs-rib because ribs live in the parent def).

7. **High-frequency `bump` aliases into sparkle at distance.**
   `bump = fbm(wx*30, wy*30, wz*30)` with `bump_scale = 0.015` produced salt-and-pepper speckle on the far ground; dropping to frequency 12 and scale 0.008 fixed it. A distance fade or a note in the docs would help.

8. **`dust` on a banded material surprised me.**
   `dust 0.25` on `strata` drew pale contour-like blotches on horizontal surfaces (the band function crossing a threshold where `wy` is constant, combined with dust). Not a bug, but there is no built-in way to say "this pattern is for vertical faces"; I ended up writing `mix(banded, top, smooth(0.5, 0.9, ny))` by hand.

9. **Sky is a single flat colour.** A late-afternoon scene wants a horizon-to-zenith gradient and a visible warm sun side; without an HDRI the sky reads as a paper backdrop. A two- or three-stop procedural gradient (`sky { horizon: zenith: }`) would be a large gain for outdoor scenes.

## Language design feedback

- **Defs taking materials and vectors.** I avoided def parameters entirely because I was not sure of call syntax under time pressure (`place vertebra k=..`?); the docs show `def <name> [param=default ...]` but no call-site example next to `place`. One example line would remove the doubt.
- **Placing along a curve is a pattern worth a combinator.** I hand-computed the tangent by finite difference. Something like
  ```studio
  along NV x=spx(u) y=0 z=spz(u) align=tangent { place vertebra s=vsc(u) }
  ```
  binding `u`, `i` and orienting to the curve would cover spines, fences, chains, rails.
- **No `rand`-with-seed idiom shown for scattering in `for`.** I faked rubble positions with `sin(j * 137.5)`. `scatter` exists but needs a target prefix and I did not trust it blind; a documented `rand(seed)` / `hash(i)` example would do.
- **Parenthesising every computed positional argument** (`(FLOOR + 1.7 * f)`, `(0 - rz0)`) is noisy; half of my scene's punctuation is this. Comma-separated positionals, or treating unary minus on an identifier as one token, would clean up most of it.
- **Multiple cameras per scene.** I wanted a hero camera and a skull close-up without duplicating the scene body; `--az/--el` re-frames on world bounds, which here is the whole apron. Named `camera closeup ...` entries selectable by `--camera` would help, as would `--target <group>`.
- **Sharing a scene body between screens works by wrapping it in a def** (`def site { ... }` then `place site 0 0 0` in both `scene main` and `scene closeup`); this took one edit and is how the close-up was made. `sky`/`sun` still have to be repeated per scene, and instance paths gain a `site:1/` prefix. A documented `include`/shared-environment idiom would make this discoverable.

## Scaling notes

At 385 parts everything stayed instant; compile time is not a factor.
Organisation by one `def` per object and one `group` per area in the scene worked, and instance paths in `check` output (`skeleton:1/skeleton:1/vertebra:14/rod:1`) were readable, though the doubled `skeleton:1/skeleton:1` from `group skeleton { place skeleton }` is noise.
Verify output is the thing that does not scale: 287 intended overlaps bury anything real, and the default text output lists the 25 largest, which are all intended. I only found the 11 real `floating` items by grepping.

## Unfinished / known flaws

- Ribs are faceted arcs of rods rather than one smooth swept bone (see issue 1); they are round in section where real ribs are flat.
- The skull now reads as a skull in `closeup.png` (orbit, naris, jaw, teeth) but is small and in the wall's shadow in `hero.png`. The `sdiff` cut edges are slightly ragged at `res=64`.
- Vertebra processes are plain tapered rods; the neural spines are bevelled boxes.
- Faint seam between the in-bounds apron and the `bounds=0` far ground.
- No sky gradient; lighting is one sun plus flat ambient.
- No people, no vehicle, no scale figure.
- `sheet.png` is dominated by the backdrop (issue 3).
- `high_angle.png` (`--az 35 --el 55`) is a diagnostic of issue 3, not a composed frame. `closeup.png` covers the skull and neck; there is no table close-up.
- v2 relational features (ports, `attach`, `span`, `rig`, joints) are not exercised.

## Did the pitfalls sheet help?

Yes, substantially — it is the reason a 250-line scene compiled first time.

Saved time:
- **Parenthesise positional arithmetic** and **unary minus** — I wrote `(0 - x)` everywhere from the start and had zero parse errors.
- **Always pass `--screen`.**
- **`bounds=0` vs shadow map / far plane** — I did not apply it up front, but when shadows vanished I knew the cause immediately and fixed it in one edit. Without the entry I would have chased sun direction and strength.
- **Error line numbers are def-relative** — decoded `in 'skeleton' line 29` at once.
- **Expect intended overlaps from `check`** — I did not waste time trying to reach zero.
- **`seat` fails on terrain / `drape` cuts corners** — steered me to a `surface` tarp and plain coordinates.

Wrong or unclear for my case:
- "far backdrops marked `bounds=0` get clipped": my buttes at 20–35 m and ground slabs out to 140 m were **not** clipped in `render` with in-bounds extent of about ±14 m. The clipping threshold must be further out than the entry implies; it would help to state a ratio.
- "world bounds ... exclude `bounds=0` parts" and "`bounds=0` geometry does not cast sun shadows": in `sheet` and `render --az/--el` my `bounds=0` buttes were framed and did cast shadows (issue 3). The entry describes the effect on shadow sharpness correctly but not the mechanism.

Still tripped on:
- `sdiff` needing a base child (not on the sheet, not in the docs).
- `tube` shading dark (not on the sheet).
- Covering my own pit with a "far ground" slab — my mistake, but a direct consequence of the split-ground workaround the bounds entry pushes you toward.
