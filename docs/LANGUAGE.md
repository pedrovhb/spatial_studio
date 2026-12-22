# `.studio` language reference (v2.1)

```studio
mat stone #bda884 rough=0.8
mat slate #354960 rough=0.5
scene main {
  cyl stone 0 1 0 0.8 2 n=24
  cyl slate 0 2.5 0 0.95 1 0 n=24
  sun #fff2de 2.4 -0.4 0.85 0.4
  camera 4 3 5 0 1.5 0 40
}
```

In signatures, `M` is a material, `[...]` marks optional arguments and `|` separates alternatives.
Write one statement per line inside a scene.
Examples without an enclosing block show fragments for the indicated scope.

## Conventions and expressions

- Coordinates are right-handed, Y up. Distances are in meters, time in seconds and angles in degrees.
  Suffixes are `mm`, `cm`, `m`, `km`, `ms`, `s`, `deg`, `rad` (`1rad` is `180/pi` degrees).
- `at`, `group` and `place` apply scale, then Z, X and Y rotations, then translation. The transform is `T * Ry * Rx * Rz * S`.
- Whitespace separates positional arguments and `key=value` options, including in `tex`. Parenthesize expressions containing spaces, e.g. `box brass (q - 0.1) (h * 0.5) 0 0.2 0.2 0.2 ry=(t * 60)`.
- Continue a line with a trailing `\` or split an expression across lines inside parentheses. `//` starts a comment.
- `**` associates right to left. `-x ** 2` means `-(x ** 2)` and `2 ** -2` gives `0.25`. Use `%` for remainder, `&&` and `||` in conditions, and `pi` and `tau` for constants.
- `sin`, `cos`, `tan` take degrees, as do `sind`, `cosd`, `tand`. Use `sinr`, `cosr`, `tanr` for radians. In geometry expressions `asin`, `acos`, `atan` return degrees.
- `t` is time in seconds (default `0`). Use it in constants, parameters, geometry, transforms, cameras, joints and materials.

### Top-level declarations

Use distinct names across declaration kinds. Redefining a name of the same kind updates it.
The default scene is `main` if present, otherwise the first declared scene.
Without a scene, the last `tex`, `image`, `mat` or `def` supplies the preview.

- `const name = expr` or `let name = expr` — Global number, vector or `#hex` color.
- `fn name(p1, p2, ...) = expr` or `fn name(...) = { ... }` — Expression or block returning a scalar, `vec2` or `vec3`.
- `tex name [size | WxH | W H | width=W height=H] { ... }` — Procedural texture in normalized UV coordinates, 16–1024 pixels per dimension.
- `image name "path" [crop=(u0,v0,u1,v1)] [linear=true|false] [max_size=N]` or `tex name image("path") ...` — Image texture.
- `mat name[(p1, p2=default, ...)] [extends parent] ...` — Shorthand, layered or procedural material.
- `def name [param=default ...] { ... }` — Reusable assembly with numeric or material parameters, geometry, lights, joints and ports. Recursion depth is limited to 16.
- `rig name { ... }` — Subject-relative lighting with `key`, `fill`, `rim` and `ambient`.
- `response mode [opts...] [{ ... }]` — Shading style, outlines and bloom, globally or inside a scene.
- `verify { ... }` — Contact tolerances and exceptions, globally or inside a scene.
- `scene name [extends parent] { ... }` — Geometry, lighting, sky, cameras, animation and scene-specific settings.

## 1. Constants, functions and assemblies (`const`, `fn`, `def`)

```studio
const GOLD = #d8ae52
const TOWER_H = 2.4
fn pulse(time, hz) = 0.5 + 0.5 * sin(time * hz * 360)
fn ease_out(u) = 1 - (1 - clamp(u, 0, 1)) ** 3
fn gauss(v, c, w) = exp(-((v - c) / w) ** 2)   // -x**2 parses as -(x**2)

// Multi-statement call-by-value fn with local `let` bindings & vec2/vec3 return:
fn foot_pos(th) = {
  let c = cos(th)
  let s = sin(th)
  vec2(0.42 * c, 0.28 * s)
}

mat ashlar_aged #bda884 rough=0.8
def arch_bay m=ashlar_aged w=2.0 h=3.2 {
  let (fx, fy) = foot_pos(45)                  // tuple/vector destructuring (2D or 3D)
  box m fx (h * 0.5) fy w h 0.40
  port top_mount = bounds.top
}
```
- `fn` evaluates each argument once. In a block, local `let` bindings precede the result expression.
  Unpack vector returns with `let (x, y) = f(t)` or `let (x, y, z) = g(t)` in `def`, `scene`, `for`, `along` and `surface`.
- **Material-Name `def` Parameters:** `def` parameters may default to material names (e.g., `def arch_bay m=ashlar_aged`), and callers can override them at the call site:
  - Statement call: `arch_bay m=marble w=2.4`
  - Parenthesized template call (usable in `place`, `attach`, `seat`): `place arch_bay(m=marble, w=2.4) 0 0 0` or `attach nudibranch(len=0.050).bottom to n1`.
- **Lights inside `def`s:** `light` statements inside a `def` inherit the enclosing `at`/`group`/`place` transform. A `def` containing only lights (and/or ports) with zero meshes is valid and placeable.
- **Selection, Deterministic Random & Shaping Functions:**
  - `pick(idx, v0, v1, ...)` selects from materials, colors, scalars or strings. Use it in `let m = pick(i, cab_red, cab_yel, cab_blu)` or directly in a material slot.
  - `rand(seed)` returns a deterministic float in `[0, 1)`.
  - `smooth(edge0, edge1, x)` and `smoother(edge0, edge1, x)` accept ascending or descending edges.
  - Procedural noise functions `noise(x,y,z)`, `fbm(x,y,z)`, `ridged(x,y,z)`, and `voronoi(x,y,z)` (`voronoi_edge`, `voronoi_cell`) return values in **`[0, 1]`** (not `[-1, 1]`).

## 2. Textures and images (`tex`, `image`)

Use one size for a square canvas or two for a rectangle (`512x128`, `512 128` or `width=512 height=128`).
Horizontal coordinates scale with width, vertical coordinates with height, and radii and stroke widths with the smaller dimension.
Text keeps its aspect ratio.

```studio
tex dial_face 512 {
  rgrad #1c2a3c #090e16 0.50 0.50 0.55
  clip_circle 0.50 0.50 0.46 {
    ring #d8ae52 0.50 0.50 0.44 0.018
    arc #45d1ff 0.50 0.50 0.36 -135 45 0.024
    for a 0..330..30 {
      let x0 = 0.50 + 0.39 * cos(a)
      let y0 = 0.50 + 0.39 * sin(a)
      let x1 = 0.50 + 0.43 * cos(a)
      let y1 = 0.50 + 0.43 * sin(a)
      line #e8dec8 x0 y0 x1 y1 0.008
    }
    arc_text #f2e8cf 0.50 0.50 0.30 -145 -35 0.055 "CHRONOMETER"
    arc_text #7ad8ff 0.50 0.50 0.30 35 145 0.050 "SWISS MADE" flip=1
    text #45d1ff 0.50 0.68 0.09 "12:00" align=center weight=0.15 max_w=0.50
  }
}
```

### Drawing commands
- `clear #col [alpha=1]`
- `grad #c0 #c1 [x y w h] [dir=v|h|d] [alpha=1]` — Linear gradient across canvas or sub-rectangle.
- `rgrad #c0 #c1 [cx cy r] [alpha=1]` — Radial gradient from center `#c0` to edge `#c1` (defaults: `0.5 0.5 0.5`).
- `checker #a #b cells`
- `stripes #col x y w h count gap [alpha=1]`
- `rect #col x y w h [alpha=1]`
- `circle #col cx cy r [alpha=1]`
- `ellipse #col cx cy rx ry [alpha=1]`
- `ring #col cx cy r width [alpha=1]`
- `arc #col cx cy r start_deg end_deg width [alpha=1]`
- `line #col x0 y0 x1 y1 width [alpha=1]`
- `poly #col x0,y0 x1,y1 ... [alpha=1]`
- `clip_circle cx cy r { ... }` / `clip_rect x y w h { ... }` — Scoped antialiased clip masks (nestable).
- `text #col x y height "STRING" [align=left|center|right] [weight=0.13] [track=0.22] [rot=0] [max_w=0] [alpha=1]` — Built-in geometric vector stroke typography (`A–Z`, `0–9`, punctuation) with optional rotation (degrees) and auto-fit maximum width (`max_w`).
- `arc_text #col cx cy r start_deg end_deg height "STRING" [weight=0.13] [flip=0|1] [alpha=1]` — Places vector glyphs along a circular arc tangent to the radius. Set `flip=1` for upright, left-to-right labels along the bottom half of a circular dial (normalizes both `35 145` and `145 35` sweep order).
- Control flow: `let var = expr`, `for i N { ... }` (`0..N-1`), `for x a, b, c { ... }`, `for a start..end[..step] { ... }` (**inclusive** on `end`, e.g. `0..7` runs 8 iterations), `if cond { ... } else if cond2 { ... } else { ... }` (supports `&&` and `||`).

### External images (`image`)
Resolve PNG and JPEG paths relative to the `.studio` file. Use an RGBA image for an alpha mask.

```studio
image iron_tex     "assets/iron_filigree_rgba.png"
image bronze_alb   "assets/bronze_pbr_2x2.png" crop=(0.0,0.0,0.5,0.5)
image bronze_nrm   "assets/bronze_pbr_2x2.png" crop=(0.5,0.0,1.0,0.5) linear=true
image bronze_rgh   "assets/bronze_pbr_2x2.png" crop=(0.0,0.5,0.5,1.0) linear=true
image raku_matcap  "assets/matcap_raku.png"
```

- `crop=(u0,v0,u1,v1)` slices a normalized sub-rectangle from a sprite atlas or 2×2 PBR sheet.
- `linear=true` reads values without sRGB conversion. Use it for tangent-space normal maps, roughness and height data.
- `max_size=N` optionally caps maximum image resolution (`32..=2048`).

## 3. Materials (`mat`)

### Shorthand and single-line blocks
```studio
mat brass #c99a44 rough=0.28 metal=0.92
mat clear_glass #e8f4f8 rough=0.06 trans=0.88 ior=1.52 coat=0.4
mat oak #6f482b #4e311c fbm(wx*6,wy*18,wz*6) rough=0.58 bump=0.012
// Single-line block mats require ';' between statements:
mat beacon { color = #ff3020; emit = 2.0; rough = 0.25 }
```

### Layers and weathering (`base`, `extends`, `layer`, `grime`, `wear`, `dust`)
Materials can inherit from one parent with `extends` (maximum depth 8, no cycles). Apply layers in order. Weathering uses the surface attributes `edge` and `cavity`.

```studio
mat raw_brass {
  base metal
  let pat = fbm(wx * 14.0, wy * 14.0, wz * 14.0)
  color = mix(#b68732, #e0b75e, pat)
  rough = 0.22
  metal = 0.94
}

mat aged_brass extends raw_brass {
  layer patina_speckle {
    mask clamp(fbm(wx * 22.0, wy * 22.0, wz * 22.0) * 0.55 * cavity, 0.0, 1.0)
    color = #3f4f3c
    rough = 0.72
    metal = 0.25
  }
  grime 0.52 color=#292014
  wear  0.48 color=#ebd089
  dust  0.18 color=#b9b1a3
}
```

- **`base <preset>`:** Initializes physical defaults for `rough`, `metal`, `coat`, `coat_rough`, `trans`, `ior`, and `sss`. Supported presets: `matte`, `painted`, `ceramic`, `metal`, `glass`, `wood`, `stone`, `cloth`, `skin`.
- **`mat <name> extends <parent> { ... }`:** Inherits the parent's base preset, bindings, channel overrides, and layers sequentially; child statements and layers evaluate on top of the parent.
- **`layer <name> { mask <expr>; [blend over|add|mul]; [color=...]; [rough=...]; [metal=...]; [coat=...]; [emit=...]; [trans=...] }`:** Evaluates an explicit masked material layer (`blend` defaults to `over`).
- **Coupled Weathering Operators (`grime`, `wear`, `dust`):**
  - `grime <amount_expr> [color=#hex] [rough=0..1] [metal=0..1] [cavity_bias=...]` — Accumulates dark matte dielectric deposits in crevices (`cavity`, `1 - ao`) and attenuates underlying metallic/coat reflectance.
  - `wear <amount_expr> [color=#hex] [rough=0..1] [metal=0..1] [edge_bias=...]` — Polishes/exposes substrate along convex edges (`edge`).
  - `dust <amount_expr> [color=#hex] [rough=0..1] [metal=0..1] [up_bias=...]` — Settles matte dust on upward-facing surfaces (`max(0, ny)`).

### Material parameters and selection (`pick`)

Declare required parameters first, then defaults. Use material calls in `let`, shape and span material slots, `paint` or `pick`.
This example extends `clear_glass` from the shorthand example.

```studio
mat glass_tint(c, r=0.06) extends clear_glass {
  color = c
  rough = r
}

scene samples {
  let cobalt = glass_tint(#2060c0)
  for i 0..5 {
    let m = pick(i, cobalt, glass_tint(#c04020, 0.12))
    box m (i * 0.4) 0.2 0 0.3 0.3 0.3
  }
}
```

### Procedural material channels
Material expressions can use top-level constants and functions. These examples use the images declared in §2.
```studio
mat carved_bronze_pbr {
  color = sample(bronze_alb, u, v)
  normal_map = sample(bronze_nrm, u, v)
  normal_strength = 1.0
  rough = clamp(sample(bronze_rgh, u, v).r, 0.08, 0.95)
  metal = 0.88
}

mat raku_ceramic {
  color = #000000
  rough = 1.0
  emit_color = matcap(raku_matcap, 0.47)
}
```

- **Surface Channels:**
  - `color`, `rough`, `metal`, `emit` (scalar intensity multiplying `color`, or an explicit RGB/color expression), `emit_color` (explicit vec3/color emission), `coat`, `coat_rough`, `trans`, `ior` (clamped `1.0..=2.6`), `sss`, `bump`, `bump_scale`, `normal_map` (OpenGL `+Y up` tangent-space normal vector sampled from a `linear=true` image), `normal_strength` (`0..=4.0`), `ao_mul`.
  - `alpha` supplies a mask. Pair it with `alpha_cut` (0–1) to discard values below the threshold, e.g. `alpha = sample_alpha(leaves, u, v); alpha_cut = 0.5`. Use `trans` for transmission. `alpha` alone gives no soft blending.
  - `deform = vec3(dx, dy, dz)` or `deform_x`, `deform_y`, `deform_z` displace vertices in world space. `sample()` is unavailable in deformation expressions.
- **Variables** — `x, y, z` (local position), `wx, wy, wz` (world position), `nx, ny, nz` (world normal), `u, v` (UV), `ao` (ambient occlusion), `curv` (curvature), `edge` (convexity, 0–1), `cavity` (concavity and occlusion, 0–1), `t` (seconds), `pi`, `tau`.
- **Field Swizzles:** `.x`, `.y`, `.z`, `.r`, `.g`, `.b`, `.dist`, `.edge`, `.cell` work on any `vec3` expression (e.g. `sample(tex, u, v).r`, `normalize(vec3(nx, ny, nz)).y`, `voronoi(wx, wy, wz).edge`).
- **Built-in Functions:**
  - Procedural / Texture (noise functions return `[0, 1]`): `noise(x,y,z)`, `fbm(x,y,z)`, `ridged(x,y,z)`, `voronoi(x,y,z)`, `voronoi_edge(x,y,z)`, `voronoi_cell(x,y,z)`, `brick(u,v,mortar)`, `weave(u,v)`, `sample(texName, u, v)` (wrapped UV RGB), `sample_alpha(texName, u, v)` (wrapped UV alpha), `sample_clamp(texName, u, v)` (edge-clamped RGB), `sample_alpha_clamp(texName, u, v)` (edge-clamped alpha), `matcap(texName [, radius=0.47])`.
  - Color & Vector: `rgb(r,g,b)`, `vec3(x,y,z)`, `hsv(h,s,v)`, `luma(c)`, `dot(a,b)`, `cross(a,b)`, `normalize(v)`, `length(v)`, `ramp(t, c0, c1, ...)`
  - Math & Shaping: `mix`/`lerp(a,b,t)`, `remap(x,a,b,c,d)`, `step(edge,x)`, `smooth(lo,hi,x)` (handles `lo > hi`), `smoother(lo,hi,x)` (handles `lo > hi`), `clamp(x,lo,hi)`, `saturate(x)`, `choose(cond,a,b)`, `hypot(a,b)`, `hypot3(a,b,c)`, `mod(a,b)`, `sin/cos/tan` (degrees), `sind/cosd/tand` (explicit degrees), `sinr/cosr/tanr` (explicit radians), `atan2/sqrt/abs/pow/min/max/fract/floor/ceil/round/exp/ln/log/sign/rand(seed)`.

## 4. Parts, ports and assembly

### Templates and placed instances

Inside `def` and `scene`, `let` binds the result of its right-hand side.
A primitive or assembly bound as a template emits no geometry. A placement such as `let workbench = place ...` emits geometry and binds the placed instance.
```studio
let workbench_p = box dark_slate 1.60 0.040 1.10 bevel=0.004
let decal_p     = decal sign_mat 0 0 0 0.60 0.25   // decals also work as `let` templates with ports
let barrel_p = sdf aged_brass res=36 {
  smin 0.014 {
    cyl 0 0.060 0 0.056 0.120
    ball 0 0.060 0 0.068
  }
}
// Unplaced template -> emits nothing until placed, attached, or seated:
let workbench = place workbench_p 0 -0.020 0
```
- Templates can use primitives, `decal`, `sdf`, `subd`, `subd_loft`, `lathe`, `extrude`, `tube` and `surface`. Omit the position to center a `box M w h d` or `cyl M r h` at the local origin.
- `place part [x y z] [rx= ry= rz= s= sx= sy= sz= bounds=0]` accepts a named template or `def` call, e.g. `place arch_bay(w=2.4) 0 0 0`. Bind an inline primitive to a template first. Use the placed instance’s world-space ports in `attach`, `span`, `seat` and `project`.

### Ports (`port`)

Templates, definitions and placed instances expose ports at the center and face centers of their local bounding box.
Each port has a position `p` and a right-handed orthonormal basis `t × b = n`.
In `attach`, `offset=(dx, dy, dz)` moves the part by `dx*t + dy*b + dz*n` in the target frame.

| Port | Tangent `t` (`dx`) | Bitangent `b` (`dy`) | Outward Normal `n` (`dz`) |
|---|---|---|---|
| `top` | `(1, 0, 0)` | `(0, 0, -1)` | `(0, 1, 0)` |
| `bottom` | `(-1, 0, 0)` | `(0, 0, -1)` | `(0, -1, 0)` |
| `front` | `(1, 0, 0)` | `(0, 1, 0)` | `(0, 0, 1)` |
| `back` | `(-1, 0, 0)` | `(0, 1, 0)` | `(0, 0, -1)` |
| `right` | `(0, 0, -1)` | `(0, 1, 0)` | `(1, 0, 0)` |
| `left` | `(0, 0, 1)` | `(0, 1, 0)` | `(-1, 0, 0)` |
| `center` | `(1, 0, 0)` | `(0, 0, -1)` | `(0, 1, 0)` |

- **Port Frame Fields & Chained Access in Expressions:** `<inst>.<port>.p` (3D position vector), `.n` (unit outward normal), `.t` (unit tangent), `.b` (unit bitangent), and component access `<frame>.p.x`, `<frame>.n.y`, `<frame>.t.z` work in **all** expression and coordinate slots (primitives, `at`, `light`, `camera`, `sdf`, etc.). `at f.p { ... }` also accepts a 3D vector directly:
  ```studio
  let f = barrel.front
  let probe = f.p + f.n * 0.20
  at f.p { ball brass 0 0 0 0.02 }
  box brass f.p.x (f.p.y + 0.10) f.p.z 0.1 0.2 0.1
  ```
- Port frames remain right-handed and orthonormal after nonuniform scale and reflection.
- Export named or indexed ports from `def`, `group` or `joint`. Use `port name = part.front` to copy a frame, `port name = bounds.top` for the current bounds, or give a point and optional normal and tangent.
- `let list = for ... { ... }` collects a handle per iteration. Use `len(list)` and integer indices `list[k]` wherever a handle or port target is accepted.
  List indices start at zero. Instance paths count from one, so `port("Module:2").front` refers to `mods[1].front` here.

```studio
mat brass #c99a44 metal=0.92
def Module {
  box brass 0.24 0.40 0.16
  let plug = box brass 0.04 0.04 0.04
  for k 0..1 {
    let j = place plug (-0.06 + k * 0.12) 0 0.10
    port jack[k] = j.front
  }
  port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)
  port lug_end at 0 0.12 0 n 0 1 0 t 1 0 0
}
```

```studio
scene main {
  let mods = for i 0..3 { place Module (i * 0.35) 0 0 }
  let f = port("Module:2").front
  let cap_p = box brass 0.08 0.04 0.08
  attach cap_p.bottom to mods[2].top
  span catenary brass from mods[0].jack[0] to mods[len(mods) - 1].jack[1] r=0.008 sag=0.12
}
```

### Placement (`attach`, `seat`, `span`, `project`, `along`)
1. **`attach <part>.<port> to <target>.<port_or_frame> [align=oppose|coalign] [spin=deg] [offset=(dx,dy,dz)] [inherit_scale=0|1]`**
   - Mate the child port to a target port or projected frame.
     - `align=oppose` (default): child outward normal opposes target outward normal (`R * n_c = -n_p`), producing flush face-to-face contact.
     - `align=coalign`: child outward normal matches target outward normal (`R * n_c = +n_p`).
     - `spin=<deg>`: rotates the child around the target normal `n_p`.
     - `offset=(dx, dy, dz)`: local shift in the target port's `(t, b, n)` basis (`dx*t + dy*b + dz*n`; see basis table above).
     - `inherit_scale=0|1`: optionally inherits non-uniform scale from the target node (default `0`, rigid).
   ```studio
   let vernier = attach vernier_p.bottom to base.top
   let std_l   = attach std_p.bottom to yoke.top offset=(-0.082, 0.0, 0.0)
   ```

2. **`seat <part> on <target> [at=(x, z) | at=(x, y, z)] [dir=(dx,dy,dz)] [align=none|normal] [max_tilt=deg] [recess=m] [rx= ry= rz=]`**
   - Move the part along `dir` (default `(0, -1, 0)`) until it contacts the target surface.
     - Enclosing `at x y z { seat ... }` or explicit `at=(x, z)` / `at=(x, y, z)` sets the lateral placement perpendicular to `dir` (defaulting to the target's center only when both enclosing transform and `at=` are absent).
     - `align=normal`: aligns the part's bottom normal to the target surface normal (clamped by `max_tilt` in degrees).
     - `recess=<m>`: optional intentional embedding depth in meters (default `0`).
   ```studio
   let board = seat board_p on workbench rx=25
   let base  = seat base_disc_p on board align=normal max_tilt=40
   at 2.5 0 1.5 { let c1 = seat crate_p on ground }
   let c2 = seat crate_p on ground at=(-2.0, -1.5)
   ```

3. **`span <rod|beam|catenary|tube> <mat> from <frame_or_point_A> to <frame_or_point_B> [r=...] [r2=...] [w=...] [h=...] [segs=...] [sag=...]`**
   - Generates a connecting member spanning directly between two 6-DOF port frames **or raw 3D points** (literal `(x, y, z)` tuples or `vec3(...)` `let` bindings).
   - Bind a span with `let rope = span ...` to sample its curve.
     - `rope.at(u)` returns the 3D point `vec3` at parameter `u ∈ [0, 1]`.
     - `rope.frame(u)` returns a right-handed frame tangent to the curve, usable in `attach`, `at`, `span` and `port`.
   ```studio
   let brace = span rod aged_brass from std_l.right to std_r.left r=0.008 segs=24
   let p0 = vec3(-1.5, 1.2, 0.0)
   let cable = span catenary cable_m from p0 to (1.5, 1.2, -0.5) r=0.015 sag=0.15 segs=16
   attach tag_p.top to cable.frame(0.5)
   ```

4. **`project(<origin_expr>, on=<target>, dir=<dir_expr>)`**
   - Follow the ray from `origin_expr` along `dir_expr` to the target surface. The returned frame has outward normal `n` and can anchor a plaque, gauge or bracket.
   ```studio
   let plaque_frame = project(barrel.front.p + barrel.front.n * 0.20, on=barrel, dir=-barrel.front.n)
   let plaque = attach plaque_p.back to plaque_frame
   ```

5. **`along N x=<expr> y=<expr> z=<expr> [align=tangent] { ... }` (or `along N <span_handle> [align=tangent] { ... }`)**
   - Sample `i = 0..N-1`, `u = i / max(N - 1, 1)`. Each iteration translates the block to `(x(u), y(u), z(u))` or `span_handle.at(u)`. `align=tangent` turns it along the curve.
   ```studio
   along 8 x=(-1.0 + u * 2.0) y=(0.5 + 0.35 * sin(u * 180)) z=0 align=tangent {
     box brass 0 0 0 0.08 0.04 0.04
   }
   ```

### Animation and joints

- `timeline duration=6 fps=24 loop=1` sets the duration in seconds (minimum 0.1), sampling rate (1–60) and looping (`0` or `1`). Declare it before animated joints.
- `joint name at port_or_point axis=(ax, ay, az) angle=expr [local=0|1] { ... }`
- `joint name px py pz ax ay az angle_expr [local=0|1] { ... }`
- A point pivot uses parent coordinates. A port pivot follows the port’s world position. Angles are in degrees. Bound the motion with `angle=clamp(t*60,0,90)`.
- **`local=0` (default):** Children inside the `joint` block remain authored in the **enclosing parent coordinate frame** and rotate around the pivot (`T(pivot) * R(axis, angle) * T(-pivot)`).
- **`local=1`:** Children inside the `joint` block are authored in the **pivot-local coordinate frame** (the joint pivot is `(0, 0, 0)` inside the block).

Attachments to a joint’s exported ports follow its motion, even across groups.
The enclosing `group` and `paint` at the attachment site determine the instance path and material override.
```studio
group elevation_mech {
  paint dark_steel {
    joint scope_elev at trunnion.top axis=(1, 0, 0) angle=(-22 + 12 * sin(t * 90)) {
      let cradle     = attach cradle_p.left to trunnion.top
      let scope_rear = attach scope_rear_p.bottom to cradle.back
      port eyepiece_mount = scope_rear.top
    }
  }
}
group optics_eyepiece {
  paint copper_eyepiece {
    // Inherits scope_elev kinematic motion while taking copper_eyepiece material and optics_eyepiece path
    let eye_collar = attach eye_collar_p.bottom to scope_elev.eyepiece_mount
    let eye_cup    = attach eye_cup_p.bottom to eye_collar.top
  }
}
```

## 5. Geometry, repetition and simulation

### Origins and UV coordinates
- **Origins:** `box`, `ball`, `cyl`, `ring`, `disc`, `band`, and `decal` are centered at `(x, y, z)` (or `(0, 0, 0)` when coordinates are omitted in `let` templates). `extrude` is centered on `depth` along Z. `lathe` and `sdf` use their authored coordinates (`lathe` takes no position argument—wrap in `at` or `place`).
- **UVs:** `box` UVs are **metric in meters** (`[0, su] × [0, sv]`, tileable without stretching across sizes). `surface`, `disc`, `decal`, `cyl`, `lathe`, and `ball` use normalized `[0, 1]` UVs (`decal` has `v=0` at top, `v=1` at bottom).

### Primitives and surfaces
`M` can be a material name or a material expression. Geometry and `at`, `group`, `place` accept the object flags in §7.
- `box M [x y z] w h d [bevel=0 bevel_segs=3 rx= ry= rz= s=]` or `box M w=... h=... d=...` — Full dimensions along local X, Y and Z.
- `cyl M [x y z] r h [top_r] [bevel=0 n=24]` or `cyl M r=... h=... [top=...]` — Bottom radius, full height and optional top radius. Use `0` for a pointed cone.
- `disc M [x y z] r [inner_r=0] [h=0.004] [n=48]` — Solid circular disc or flat annulus (washer/dial face) with radial `[0,1]` planar UVs.
- `band M [x y z] r h [thickness=0.01] [n=48] [start=0] [span=360]` — Hollow cylindrical collar, rim, or partial arc wall.
- `ball M [x y z] r` or `ball M [x y z] rx ry rz [n=24]`
- `ring M [x y z] major minor [n=36]`
- `rod M ax ay az bx by bz r [r2]` / `beam M ax ay az bx by bz w [h]` — On `beam` / `span beam`, local `Y` runs from `a` to `b`, `w` is along local `X`, and `h` (or `d`) is along local `Z` (for a horizontal X-running beam, `w` is vertical and `h` is horizontal).
- `lathe M r0,y0 r1,y1 ... [n=36 sharp=50]` — Axis of revolution is local Y; takes no position argument.
- `extrude M depth x0,y0 x1,y1 ... [bevel=0 twist=0 top=1]` — Centered on `depth` along local Z.
- `tube M r x0,y0,z0[:r0] x1,y1,z1[:r1] ... [aspect=1.0] [roll=0] [n=12]` — Smooth Catmull-Rom tubular spline with optional per-point radius taper (`:r_i`), elliptical cross-section (`aspect`), and twist (`roll`).
- `sweep M count r_expr x_expr y_expr z_expr [n=12]` (parameter `u` in `0..1`)
- `loft M px0,py0 ... : x0,y0,z0 ... [twist=0 top=1]`
- `surface M nu nv x_expr y_expr z_expr [thickness=0] [back_mat=M2] [flip=0|1]` or block form `surface M nu nv [opts...] { let ...; vec3(x, y, z) }` (parameters `u, v` in `0..1`, where `u` and `v` shadow enclosing variables of the same name)
- `catenary M r ax ay az bx by bz sag [segs=20]` — `sag` is the midpoint drop in meters along **world `-Y`**.
- `branch M height base_r [x y z] [depth=4 spread=36 seed=1]`
- `decal M x y z w h [rx= ry= rz=]` — Usable directly or as a `let` template with ports (`v=0` top, `v=1` bottom).
- `relief_mesh M tex [x y z] w h depth [res=144] [circle=0|1] [base=0.018] [smooth=1]`
- `cutout_mesh M tex [x y z] w h thick [res=224] [bevel=0.55] [sculpt=0.35] [alpha_cut=0.5]`

### Distance fields, subdivision and booleans
- `sdf M [res=40] [tx ty tz] { ... }` accepts `let`, `for`, `if`/`else if`/`else`, function calls and `t`. Specify the material once on the enclosing field.
  - `ball x y z r`, `box x y z sx sy sz [round]` (also `round=`), `cyl x y z r h`, `cone x y z r_bot r_top h`, `capsule ax ay az bx by bz r`, `torus x y z R r` (alias `ring`).
  - Combine children with `union`, `diff`, `intersect` or their smooth forms `smin k`, `sdiff k`, `sinter k`. In `diff` and `sdiff`, subtract every later child from the first. Supply at least two children.
  - Wrap children in `mirror x { ... }`, `round radius { ... }`, `onion thickness { ... }` or `displace fbm|ridged|voronoi|noise frequency amplitude [seed=0] { ... }`.
- `subd M [levels=2 sharp=70 mirror=x|y|z] { ... }` — Define a Catmull-Clark cage with `v x y z`, `f i0 i1 i2 i3` and optional creases such as `crease a b 2.5`.
- `subd_loft M [levels=2 sharp=70 closed=0 cap=1 mirror=x|y|z crease_cols=i0,i1 crease_weight=2.0 thickness=0 back_mat=M2] { ... }` — Define each cross section with `ring [z=...] [y=...] [x=...] [crease=...] x0,y0 x1,y1 ...`.
- **Mesh Operators:**
  `shell thickness { ... }`, `warp X Y Z [n=3] { ... }`, `union { ... }`, `diff { ... }`, `intersect { ... }`, `hull { ... }` (convex hull of child meshes, ideal for faceted bodywork).

### Transforms, control flow and physics
- `at x y z [rx= ry= rz= s= sx= sy= sz= frame= verify= overlap= floating= ink= bounds=0] { ... }` or `at vec_expr [...] { ... }` — Local transform scope.
- `group name [x y z] [rx= ry= rz= s= sx= sy= sz= frame= verify= overlap= floating= ink= bounds=0] { ... }` — Names a path segment for light rig subjects, scattering, port lookup and verification rules.
- `paint M { ... }` or `paint old -> new [old2 -> new2 ...] { ... }` — Blanket material override or targeted per-material remapping (supports parameterized material calls).
- `mirror [x|y|z|xy|xz|yz] [keep=1|0] { ... }` — Keeps the original by default. Use `keep=0` for just the reflection.
- `radial N [r=0 start=0 span=360 axis=y face=1] { ... }` — Binds `i`, `a`, `u`.
- `grid nx nz [dx=1 dz=1 centered=1] { ... }` or `grid nx ny nz [dx=1 dy=1 dz=1 centered=1] { ... }` — Binds `ix`, `iy`, `iz`, `i`.
- `for i N { ... }` (`0..N-1`), `for x a, b, c { ... }`, or `for x start..end[..step] { ... }` (**inclusive** on `end`: `0..7` runs 8 iterations). Use `let list = for ... { ... }` to collect handles emitted by each iteration.
- `along N x=<expr> y=<expr> z=<expr> [align=tangent] { ... }` (or `along N <span_handle> [align=tangent] { ... }`) — Curve-sampled placement binding `u` (`0..1`) and `i` (`0..N-1`), optionally oriented along the tangent (`align=tangent`).
- `if cond { ... } else if cond2 { ... } else { ... }` (supports `&&` and `||`).
- `drop [max_dist=5] { ... }` — Drop the group onto geometry below it.
- `drape M x y z w d [nx=16 nz=16 pin=none|top|corners|edges steps=45]` — Drape a horizontal sheet of cloth over scene geometry. The sheet starts centered at `(x, y, z)` with width `w` along X and depth `d` along Z. Use 4–48 samples per axis and 1–120 steps.
- `scatter target_prefix [count=24 min_dist=0.0 slope_max=45 align=normal|up smin=0.85 smax=1.15 seed=1 exclude=p1,p2 exclude_pad=0.05 avoid_occluded=1] { ... }` — Distribute up to `count` copies (1–2000) on previously declared surfaces matching `target_prefix`. The body binds `i` and world position `sx_pos`, `sy_pos`, `sz_pos`.

## 6. Lighting, shading and cameras

### Subject-relative lighting (`rig`)
Place `key`, `fill` and `rim` lights relative to a subject in the `camera` or `world` frame. `auto_clear` pulls lights inside nearby walls while maintaining exposure.

```studio
rig transit_studio {
  subject transit_assembly
  frame camera                 // camera | world
  auto_clear 1 margin=0.05
  key  az=38  elev=44 dist=3.0 ev=0.5     color=#fff5e4 shadow=1 kind=point
  fill az=-58 elev=26 dist=3.4 ratio=0.38 color=#d4e4ff
  rim  az=148 elev=32 dist=3.0 ratio=0.65 color=#ffe4be
  ambient 0.25
}

mat stone #bda884 rough=0.8
scene main {
  group transit_assembly { box stone 1 1 1 }
  rig transit_studio           // optionally override: rig transit_studio subject=other_group frame=world
}
```
- Light distances (`dist`) default to multiples of the subject bounding radius `R_s`; append meter units (`dist=2.5m` or `dist_m=2.5`) for absolute meters.
- Set `key` exposure in stops with `ev`. Set `fill` and `rim` with `ev` or `ratio` relative to the key. Use `kind=point|sun` and `shadow=0|1` per light.
- `rig` `ambient` **replaces** `sky` `ambient` (they do not add).

### Shading and outlines (`response`)
Write options as `key=value` after the mode, or one per line in a block. Separate multiple options on one line with `;`. For example, `response pbr { ink_width 1.8 }` adds outlines to standard PBR.

```studio
response toon {
  bands 3
  softness 0.04
  shadow_tint #364564
  spec_band 0.62
  ink_width 1.4
  ink_color #14171f
  ink_depth_tol 0.028
  ink_normal_tol 32
  gi_weight 0.85
}
```
- **Modes:** `pbr` (default physically based), `toon`, `cel`, `hatch`, `stipple`, `posterize`, `ink`.
- **Options (inline `key=val` or block statements):**
  - `bands` (`1..16`): number of diffuse quantization bands.
  - `softness` (`0..0.5`): transition softness between bands.
  - `shadow_tint` (`#hex`): chromatic tint applied to shadowed regions.
  - `spec_band` (`0..1`): specular highlight band threshold.
  - `ink_width` (`0..8` px): outline thickness (`0` disables outlines; `ink` mode defaults to `1.5`).
  - `ink_color` (`#hex`): outline color.
  - `ink_depth_tol` (`0.001..1.0`): relative depth discontinuity threshold for silhouette ink.
  - `ink_normal_tol` (`1..180` deg): normal angle discontinuity threshold for crease ink.
  - `hatch_scale` (1–128): pattern density. Start at 2–4 for a 1280 px image. Values above 10 can cause aliasing.
  - `gi_weight` (`0..2.0`): indirect/ambient illumination weight in stylized response.
  - `bloom` (0–4, default 1): highlight glow. Use `bloom 0` in a response block or `bloom=0` in a scene to disable it.

### Sky, environment maps, lights and cameras
- **Sky Shorthand:** `sky #hex [ambient] [fog] [studio=1] [hdri="env.hdr" | envmap="env.hdr"] [env_exposure=1.0] [env_rot=0] [env_bg=1]` (default `ambient = 0.55`).
- **Sky Block Form:**
  ```studio
  sky {
    color: #cfe0f2
    ambient: 0.35
    fog: 0.0015
    hdri: "assets/courtyard.hdr"   // alias: envmap
    env_exposure: 1.0
    env_rot: 35.0
    env_bg: 1
  }
  ```
- `sun #hex strength dx dy dz [shadow_extent=meters] [shadow_focus=group]` — Supply a nonzero direction **toward the sun** (positive `dy` above the horizon). Focus shadows on a group path and set their coverage in meters.
  The default sun has strength `2.8` and direction `(-0.45, 0.78, 0.43)`. Use `sun #000000 0 0 1 0` to turn it off.
- `light #hex x y z range [power] [shadow=1]` or `light #hex x y z range=... [power=3] [shadow=1]` — Up to 32 point lights. `radius=` aliases `range=`.
  Range is the cutoff distance in meters. Light falls to zero at that distance. A bulb-sized value such as `0.03` lights almost nothing.
- `camera [name] ex ey ez tx ty tz [fov] [near=M] [far=M]` — Eye position, target and field of view (default 42°, range 5–150°). Omit the name for the default view. Use named cameras for alternate views of the same scene.
  Coordinates accept `let` bindings, functions, `t` and port components such as `f.p.x`. Override automatic clip distances with `near` and `far` in meters.
### Scene inheritance (`scene child extends parent`)

The child inherits geometry, lights, environment, named cameras and settings from its ancestors.
It can override `camera`, `sky`, `sun`, `fog`, `rig`, `response`, `bloom=` and `verify`. Its geometry and lights append to the inherited scene.
Inheritance cycles are invalid.

  ```studio
  mat stone #bda884 rough=0.8
  scene hero_base {
    sky #202a38 0.35 0
    sun #fff2de 2.4 -0.4 0.85 0.4 shadow_extent=8.0 shadow_focus=hero
    camera 6 3 7 0 1 0 42 near=0.1 far=120
    camera close 1.8 1.2 2.2 0 0.9 0 36
    group hero { box stone 0 1 0 1 2 1 }
  }
  scene hero_night extends hero_base {
    sky #080c16 0.03 0.004
    sun #000000 0 0 1 0
    bloom=0
    light #ffbb66 1.2 1.8 0.5 6.0 1.4 shadow=1
  }
  ```

### Starting values for lighting and atmosphere
Exposure is fixed. Choose `sky` ambient and `sun` strength together. Pair a glowing fixture with a `light` to control how far its illumination reaches.

| Parameter | Bright Daylight | Golden / Dusk / Studio | Night / Candlelit Interior | Notes |
|---|---|---|---|---|
| `sun` strength | `2.0 – 3.0` | `0.8 – 1.8` (dusk `0.12 – 0.5`) | `0.0` (off) or `0.08 – 0.20` (moonlight) | Default when omitted is `2.8`. Above `3.5` highlights compress. |
| `sky` `ambient` | `0.20 – 0.42` | `0.08 – 0.22` | `0.008 – 0.05` | Default is `0.55`. `>= 0.30` lifts dark materials to grey at night. |
| `light` `range` (`m`) | `4 – 25` | `3 – 15` | `1.5 – 10` (table/room) | **Cutoff radius in meters** (zero at `dist >= range`); never use bulb size (`0.03`). |
| `light` `power` | `1.5 – 6.0` | `0.5 – 3.0` | `0.05 – 0.4` (candle), `0.5 – 2.5` (lamp) | Start low for exposed bulbs near a wall. |
| `sky` `fog` density | `0.0002 – 0.0015` (50–100 m) | `0.001 – 0.004` (20–50 m) | `0.002 – 0.008` (short interior/mist) | Exponential depth fog; `>= 0.01` whites out by ~30 m. |
| `emit_color` multiplier | `1.0 – 2.5` | `0.8 – 2.0` | `0.6 – 1.8` (saturated glow) | Strong emission washes out saturated colors. |
| `rig` `key` `ev` | `0.0 – 0.8` | `-0.5 – 0.5` | `-3.0 – -0.5` | `rig ambient` replaces `sky ambient`. |
| `bump` amplitude | `0.008 – 0.04` (props) | `0.02 – 0.10` (stone/wood) | `0.20 – 0.70` (large-scale terrain) | High-frequency bump aliases at distance; keep spatial frequencies moderate. |

## 7. Spatial verification and object flags

Declare `verify` globally or inside a scene.
Set tolerances in millimeters for intersections (`overlap`), small contact gaps (`near_miss_gap`) and disconnected parts (`floating`).
Match paths with `*` for one segment or `**` for zero or more.
Start with `/` to anchor at the root. Omit `:N` to match every instance of a name.

```studio
verify {
  tol_mm = 1.0                       // flush contact tolerance (overlaps <= tol_mm are allowed)
  gap_mm = 5.0                       // gaps in (tol_mm, gap_mm] -> near_miss_gap; > gap_mm -> floating
  decal_hover_tol_mm = 5.5           // anti-z-fighting hover allowance for 2D decals
  ignore_same_parent = 1             // skip sibling overlaps inside the same non-root group/def (0 = check internal)
  ignore_scatter_overlaps = 1        // skip overlap reporting for procedural scatter placements
  allow Fasteners/* <-> Frame/* max_mm=8   // permit intentional overlap between matching globs (optional max_mm)
  ignore Foliage/*                   // exclude matching parts from all verification checks
  ignore_within CableHarness/*       // ignore internal overlaps among descendants matching the glob
}
```

`ignore_same_parent` defaults to `1`. A prefix shared by all parts counts as the root, so a lone top-level group still gets internal overlap checks.

### Flags on geometry and enclosing scopes

- `frame=0|1` excludes or includes the object in automatic framing. It still contributes to clip distances and verification.
- `verify=0|1`: excludes (`0`) geometry from spatial-verification defect reporting (while still acting as a support surface).
- `overlap=ok`: suppresses overlap findings involving this object/scope (useful for intentional embedding such as foundation footings or water surfaces).
- `floating=ok`: suppresses floating/near-miss findings for intentionally suspended parts (particles, birds, orbital rings, signage).
- `ink=0|1`: disables (`0`) ink outlines on this object/scope in `response` modes (ideal for ground planes, sky backdrops, or glass).
- `bounds=0`: shorthand setting both `frame=0` and `verify=0`.
