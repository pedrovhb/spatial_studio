# Spatial Studio `.studio` Language Specification (v2.1)

## Conventions & Units
- **Coordinate System:** Right-handed, **Y-up**, base unit **meters (`m`)**, angles in **degrees** (`sin`/`cos`/`tan` take degrees; explicit `sind`/`cosd`/`tand` and `sinr`/`cosr`/`tanr` are also available on both CPU and GPU).
- **Rotation Order & Transform Composition:** `at`, `group`, and `place` compose transforms as `T(x, y, z) * Ry(ry) * Rx(rx) * Rz(rz) * S(sx, sy, sz)` (yaw `ry` outermost, then pitch `rx`, then roll `rz`, all right-handed degrees).
- **Unit Suffixes:** Numeric literals accept `mm` (`0.001`), `cm` (`0.01`), `m` (`1.0`), `km` (`1000.0`), `ms` (`0.001`), `s` (`1.0`), `deg` (`1.0`), `rad` (`180/pi`).
- **Positional Arguments & Whitespace Splitting:** Positional arguments and `key=value` values split on whitespace. Wrap any arithmetic expression containing spaces/operators in parentheses when passing it as a positional argument or keyword value—both in 3D statements and `tex` draw commands:
  ```studio
  box brass (q - 0.1) (h * 0.5) 0 0.2 0.2 0.2 ry=(t * 60)
  ```
- **Operator Precedence & Constants:** Standard Python/math precedence applies: `**` is right-associative and binds tighter than unary `-` on the base (`-x ** 2` parses as `-(x ** 2)`, while `2 ** -2` parses as `2 ** (-2) = 0.25`). Modulo `%`, logical `&&` / `||` (in `if`), and constants `pi` / `tau` work everywhere (CPU geometry/expressions and GPU `mat` shaders).
- **Syntax Ergonomics & File-Relative Diagnostics:** Long statements can span multiple lines using trailing `\` line continuations or multiline parenthesized expressions `(...)`. Inline `//` comments are stripped while preserving **1-based file-relative line numbers** across syntax, compile, material, and name-collision diagnostics.
- **Default Screen Selection:** When `--screen <name>` is omitted, Spatial Studio selects **`scene main`** if declared, otherwise the **first `scene`** declared in the file (falling back to the last renderable `tex`, `image`, `mat`, or `def` only when no `scene` exists).
- **Time Variable (`t`):** `t` (seconds, default `0.0`) is available everywhere as a normal numeric variable: top-level `const`/`let`, `def` parameters, geometry expressions, `place`/`at`/`group` transforms, `sdf` blocks, `camera`, `joint` angles, and GPU `mat` shaders.
- **Top-Level Declarations:** Every file or `build(code)` payload consists of uniquely named top-level entries (redefining an existing entry of the same kind updates it; reusing a name across different kinds such as `def` and `scene` is rejected with file line numbers):
  - `const <name> = <expr>` (or top-level `let <name> = <expr>`) — Shared global numeric, vector, or `#hex` color constant visible inside `tex`, `mat`, `def`, `rig`, `response`, `verify`, and `scene`.
  - `fn <name>(p1, p2, ...) = <expr>` or `fn <name>(p1, ...) = { let ...; <expr> }` — Pure call-by-value reusable helper function (single-expression or multi-statement block returning scalars, `vec2`, or `vec3`), evaluated in `def`/`scene`/`sdf`/`tex`/`surface` and inlined into WGSL inside `mat`.
  - `tex <name> [size | WxH | W H | width=W height=H] { ... }` — 2D vector/procedural canvas texture rasterized deterministically in `[0, 1]` UV space (dimensions `16..=1024`).
  - `image <name> "path" [crop=(u0,v0,u1,v1)] [linear=true|false] [max_size=N]` (or `tex <name> image("path") ...`) — External PNG/JPEG/RGBA image texture with optional normalized sub-rectangle crop, linear data flag (for normal/roughness/height maps bypassing sRGB decode), and content-addressed caching.
  - `mat <name>[(p1, p2=default, ...)] [extends <parent>] ...` — 1-line scalar PBR, declarative layered material (`base`, `extends`, `layer`, `grime`, `wear`, `dust`), parameterized memoized material template, or multi-channel WGSL procedural shader block (single-line `;`-separated or multi-line).
  - `def <name> [param=default ...] { ... }` — Reusable parametric 3D assembly accepting numeric **and material-name** parameters, `let` templates, 6-DOF named and indexed `port` exports, `place`/`attach`/`span`/`seat`/`project`/`along`, lights (inheriting enclosing transforms; lights-only `def`s are valid), articulated `joint`s, and controlled recursion up to depth 16.
  - `rig <name> { ... }` — Reusable subject-relative studio light rig with 5-ray conservative wall clearance (`auto_clear`) and distance-compensated exposure calibration (`key`/`fill`/`rim`/`ambient`).
  - `response <mode> [opts...] [{ ... }]` — Top-level or per-scene dual-backend look-dev shading response (`pbr`, `toon`, `cel`, `hatch`, `stipple`, `posterize`, `ink`) with Sobel depth/normal ink outlines and `bloom` control (accepts `;`-separated options).
  - `verify { ... }` — Compile-time Verifier 2.0 thresholds and semantic suppression rules (`tol_mm`, `gap_mm`, `decal_hover_tol_mm`, `ignore_same_parent`, `ignore_scatter_overlaps`, `allow`, `ignore`, `ignore_within`).
  - `scene <name> [extends <parent>] { ... }` — Full scene with lighting, `rig`, `response`, sky/HDRI IBL, default and named cameras, timeline, and assemblies, optionally inheriting from a parent scene. Multiple `scene` blocks act as selectable screens (`--screen <name>`).

---

## 1. Global Constants, Helper Functions & Parametric `def`s (`const`, `fn`, `def`)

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

def arch_bay m=ashlar_aged w=2.0 h=3.2 {
  let (fx, fy) = foot_pos(45)                  // tuple/vector destructuring (2D or 3D)
  box m fx (h * 0.5) fy w h 0.40
  port top_mount = bounds.top
}
```
- **Call-by-Value Multi-Statement `fn` & Tuple Destructuring:** Arguments to `fn` are evaluated once per call (call-by-value) against pre-parsed ASTs. Function bodies may be a single expression or a `{ let a = ...; let b = ...; <return_expr> }` block returning a scalar, `vec2(x, y)`, or `vec3(x, y, z)`. Unpack vector/tuple returns with `let (x, y) = f(t)` or `let (x, y, z) = g(t)` inside `def`, `scene`, `for`, `along`, and `surface` blocks.
- **Material-Name `def` Parameters:** `def` parameters may default to material names (e.g., `def arch_bay m=ashlar_aged`), and callers can override them at the call site:
  - Statement call: `arch_bay m=marble w=2.4`
  - Parenthesized template call (usable in `place`, `attach`, `seat`): `place arch_bay(m=marble, w=2.4) 0 0 0` or `attach nudibranch(len=0.050).bottom to n1`.
- **Lights inside `def`s:** `light` statements inside a `def` inherit the enclosing `at`/`group`/`place` transform. A `def` containing only lights (and/or ports) with zero meshes is valid and placeable.
- **Selection, Deterministic Random & Shaping Functions:**
  - `pick(idx, v0, v1, ...)` selects an element by integer index (clamped/modulo safely), working with materials, colors, scalars, or strings—usable in `let m = pick(i, cab_red, cab_yel, cab_blu)` and directly in material slots.
  - `rand(seed)` returns a deterministic float in `[0, 1)`.
  - `smooth(edge0, edge1, x)` and `smoother(edge0, edge1, x)` support both ascending (`edge0 < edge1`) and descending/reversed (`edge0 > edge1`) edges identically on CPU and GPU.
  - Procedural noise functions `noise(x,y,z)`, `fbm(x,y,z)`, `ridged(x,y,z)`, and `voronoi(x,y,z)` (`voronoi_edge`, `voronoi_cell`) return values in **`[0, 1]`** (not `[-1, 1]`).

---

## 2. 2D Procedural Texture Canvas (`tex`) & External Images (`image`)

Textures may be square (`tex dial_face 512 { ... }`) or rectangular (`tex banner 512x128 { ... }`, `tex banner 512 128 { ... }`, or `tex banner width=512 height=128 { ... }`). Horizontal coordinates scale with `width`, vertical coordinates scale with `height`, isotropic radii/stroke widths scale with `min(width, height)`, and vector typography preserves unstretched aspect ratio. As in 3D statements, wrap arithmetic expressions in positional slots in parentheses (e.g., `line #fff (x0 + 0.05) y0 x1 y1 0.01`).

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

### External Image Textures (`image`)
Load external PNG/JPEG/RGBA assets relative to the `.studio` file (or configured `base_dir`):

```studio
image iron_tex     "assets/iron_filigree_rgba.png"
image bronze_alb   "assets/bronze_pbr_2x2.png" crop=(0.0,0.0,0.5,0.5)
image bronze_nrm   "assets/bronze_pbr_2x2.png" crop=(0.5,0.0,1.0,0.5) linear=true
image bronze_rgh   "assets/bronze_pbr_2x2.png" crop=(0.0,0.5,0.5,1.0) linear=true
image raku_matcap  "assets/matcap_raku.png"
```

- `crop=(u0,v0,u1,v1)` slices a normalized sub-rectangle from a sprite atlas or 2×2 PBR sheet.
- `linear=true` marks non-color data maps (OpenGL tangent normal maps, roughness, height/depth) so the GPU shader skips sRGB-to-linear decoding.
- `max_size=N` optionally caps maximum image resolution (`32..=2048`).

Supported `tex` commands:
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

---

## 3. Declarative Layered & Multi-Channel PBR Materials (`mat`)

### One-Line Shorthand & Single-Line Blocks
```studio
mat brass #c99a44 rough=0.28 metal=0.92
mat clear_glass #e8f4f8 rough=0.06 trans=0.88 ior=1.52 coat=0.4
mat oak #6f482b #4e311c fbm(wx*6,wy*18,wz*6) rough=0.58 bump=0.012
// Single-line block mats require ';' between statements:
mat beacon { color = #ff3020; emit = 2.0; rough = 0.25 }
```

### Layered Declarative Materials (`base`, `extends`, `layer`, `grime`, `wear`, `dust`)
`.studio` v2 adds composable, physically plausible material authoring with single inheritance (`extends`, max depth 8, cycle-checked), physical `base` presets, explicit `layer` blocks, and coupled weathering operators driven by baked mesh `edge` and `cavity` attributes. Constant material literals are hoisted into uniform parameter buffers (`GpuMatParams`) so material tweaks avoid WGSL recompilation.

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

### Parameterized & Selectable Materials (`mat name(params)`, `pick`)
Materials can declare positional/default parameters and optionally extend a base material. Instantiations are **memoized deterministically** by `(template_name, evaluated_args)`, so identical calls reuse the exact same `MaterialIr` and WGSL shader without inflating shader count:
```studio
mat glass_tint(c, r=0.06) extends clear_glass {
  color = c
  rough = r
}

// Call in `let`, inline shape/span material slots, `paint`, or `pick(...)`:
let cobalt = glass_tint(#2060c0)
box glass_tint(#c04020, 0.12) 0 0.2 0 0.3 0.3 0.3
paint clear_glass -> glass_tint(#2060c0) { ... }
for i 0..5 {
  let m = pick(i, cab_red, cab_yel, cab_blu)   // safe modulo/clamped index selection
  box m (i * 0.4) 0.2 0 0.3 0.3 0.3
}
```

### Multi-Channel Procedural Shader Block
Compiles directly to strictly type-checked WGSL inside `evalMaterial(...)` (with exact material name + file-relative line-number diagnostics and NaN-safe `pow()` clamping) and inherits top-level `const` values and `fn` functions:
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
  - **`alpha` vs `alpha_cut`:** Setting `alpha` alone does **not** trigger soft alpha blending (surfaces stay opaque unless `trans > 0.01`). To cut out shapes from a texture or procedural mask, pair `alpha` with `alpha_cut` (threshold `0..1`, e.g. `alpha = sample_alpha(t, u, v); alpha_cut = 0.5`), which discards fragments below `alpha_cut` in both main PBR and sun/local shadow passes in the rasterizer (with automatic backface normal flip for thin cards) **and** skips cutout holes identically in the WGSL compute path tracer (`--pathtrace`).
- **GPU Vertex Deformation Channels:** `deform = vec3(dx, dy, dz)` and/or scalar components `deform_x`, `deform_y`, `deform_z` displace vertices in world space on the rasterizer GPU with zero CPU remeshing, automatic tangent-plane normal recomputation, and matching deformed sun/local shadows (`sample()` is disallowed inside vertex `deform`; note the path tracer uses static BVH geometry and does not evaluate vertex `deform`).
- **Built-in Variables:** `x, y, z` (local), `wx, wy, wz` (world), `nx, ny, nz` (world normal), `u, v` (UV), `ao` (baked vertex AO), `curv` (baked vertex curvature), `edge` (convex edge factor `0..1` derived from positive curvature), `cavity` (concave crevice factor `0..1` derived from negative curvature & occlusion), `t` (animation time in seconds), `pi`, `tau`.
- **Field Swizzles:** `.x`, `.y`, `.z`, `.r`, `.g`, `.b`, `.dist`, `.edge`, `.cell` work on any `vec3` expression (e.g. `sample(tex, u, v).r`, `normalize(vec3(nx, ny, nz)).y`, `voronoi(wx, wy, wz).edge`).
- **Built-in Functions:**
  - Procedural / Texture (noise functions return `[0, 1]`): `noise(x,y,z)`, `fbm(x,y,z)`, `ridged(x,y,z)`, `voronoi(x,y,z)`, `voronoi_edge(x,y,z)`, `voronoi_cell(x,y,z)`, `brick(u,v,mortar)`, `weave(u,v)`, `sample(texName, u, v)` (wrapped UV RGB), `sample_alpha(texName, u, v)` (wrapped UV alpha), `sample_clamp(texName, u, v)` (edge-clamped RGB), `sample_alpha_clamp(texName, u, v)` (edge-clamped alpha), `matcap(texName [, radius=0.47])`.
  - Color & Vector: `rgb(r,g,b)`, `vec3(x,y,z)`, `hsv(h,s,v)`, `luma(c)`, `dot(a,b)`, `cross(a,b)`, `normalize(v)`, `length(v)`, `ramp(t, c0, c1, ...)`
  - Math & Shaping: `mix`/`lerp(a,b,t)`, `remap(x,a,b,c,d)`, `step(edge,x)`, `smooth(lo,hi,x)` (handles `lo > hi`), `smoother(lo,hi,x)` (handles `lo > hi`), `clamp(x,lo,hi)`, `saturate(x)`, `choose(cond,a,b)`, `hypot(a,b)`, `hypot3(a,b,c)`, `mod(a,b)`, `sin/cos/tan` (degrees), `sind/cosd/tand` (explicit degrees), `sinr/cosr/tanr` (explicit radians), `atan2/sqrt/abs/pow/min/max/fract/floor/ceil/round/exp/ln/log/sign/rand(seed)` (plus `asin/acos/atan` on CPU).

---

## 4. Relational Spatial Assembly (v2): Parts, 6-DOF Ports, Placement, Projection & Articulation

`.studio` v2 separates **pure value templates** (`let`) from **explicit world placement** (`place`, `attach`, `span`, `seat`), enabling zero-guesswork flush assembly, exact surface projection, and hierarchical kinematics with zero overlaps or floating defects.

### Pure Value Templates vs. Placed Instances (`let` vs. `place`)
Inside `def` and `scene`, `let` binds a **pure value** (number, vector, port frame, or unplaced part template) without emitting geometry into the scene:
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
- When `box`, `cyl`, `disc`, `band`, `ball`, `ring`, `decal`, `sdf`, `subd`, `subd_loft`, `lathe`, `extrude`, `tube`, `surface`, etc. appear on the right-hand side of `let p = ...`, they produce a reusable **part template** (`PartValue`) carrying local geometry and canonical 6-DOF ports (centered on local origin when position is omitted, e.g. `box mat w h d` or `cyl mat r h`).
- Calling `place <part_or_def> [x y z] [rx= ry= rz= s= sx= sy= sz= bounds=0]` emits an instance into the scene and returns a **placed instance handle** (`InstValue`) whose world-space ports can be referenced by subsequent `attach`, `span`, `seat`, and `project` statements. `place` takes a named template variable or `def` name (optionally with arguments, e.g. `place arch_bay(w=2.4) 0 0 0`), not an inline primitive expression.

### 6-DOF Right-Handed Ports (`port`)
Every part template, `def` (derived from its combined local AABB unless overridden), and placed instance exposes canonical right-handed orthonormal 6-DOF port frames `(p, t, b, n)` satisfying `t × b = n` and `det([t, b, n]) = +1`.

**Canonical Port `(t, b, n)` Basis Table** (used by `attach ... offset=(dx, dy, dz)` where shift is `dx*t + dy*b + dz*n`):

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
- **Custom & Indexed Port Declarations (`port`) and Path Lookup (`port("path")`):** Export named or indexed ports from a `def`, `group`, or `joint` scope (all transformed cleanly by enclosing transforms into world space), or look up an already-emitted instance's ports by path:
  ```studio
  port eyepiece_mount = scope_rear.top                               // copy an existing port frame
  port jack[k]        = j.front                                      // indexed port (m.jack[k], mods[i].jack[k])
  port origin_mount   = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)         // literal point + optional n=, t=
  port top_face       = bounds.top                                   // derived from current scope AABB (top|bottom|front|back|left|right|center)
  port lug_end at 0 0.12 0 n 0 1 0 t 1 0 0                           // positional coordinate form
  let f = port("Cabinet/Module:2/j0").front                          // path-based lookup on emitted instance
  ```
- **Handles Out of `for` Loops (`let list = for ...`):** Assigning a `for` loop collects the handle emitted/returned by each iteration into a `HandleList` value (`len(list)` returns its count) that supports integer-expression indexing `list[k]` anywhere a handle or port target is accepted:
  ```studio
  let mods = for i 0..3 { place Module (i * 0.35) 0 0 }
  attach cap_p.bottom to mods[2].top
  span catenary cable from mods[0].jack[0] to mods[len(mods) - 1].jack[1] r=0.008 sag=0.12
  ```
- **Affine & Mirror Transport:** Port frames transport through arbitrary affine matrices (including non-uniform scale and odd-parity `mirror`) via inverse-transpose normal transport and Gram-Schmidt re-orthogonalization so `det([t, b, n]) = +1` always holds.

### Relational Placement Operators (`attach`, `seat`, `span`, `project`, `along`)
1. **`attach <part>.<port> to <target>.<port_or_frame> [align=oppose|coalign] [spin=deg] [offset=(dx,dy,dz)] [inherit_scale=0|1]`**
   - Solves the exact rigid SE(3) transform mating the child part's port to the target port or projected frame:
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
   - Sweeps `<part>` along `dir` (default `(0, -1, 0)`) against `<target>`'s exact local BVH until flush contact, lifting automatically above the target's projected half-extent along `-dir` so large slabs/terrains always seat reliably:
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
   - **Curve Queries on `span` Handles:** Every `let rope = span ...` handle stores its sampled 3D curve and discrete Rotation Minimizing Frame (RMF):
     - `rope.at(u)` returns the 3D point `vec3` at parameter `u ∈ [0, 1]`.
     - `rope.frame(u)` returns a right-handed 6-DOF `PortFrame` (tangent along curve, up-aligned RMF normal) usable directly in `attach`, `at`, `span`, and `port`:
   ```studio
   let brace = span rod aged_brass from std_l.right to std_r.left r=0.008 segs=24
   let p0 = vec3(-1.5, 1.2, 0.0)
   let cable = span catenary cable_m from p0 to (1.5, 1.2, -0.5) r=0.015 sag=0.15 segs=16
   attach tag_p.top to cable.frame(0.5)
   ```

4. **`project(<origin_expr>, on=<target>, dir=<dir_expr>)`**
   - Raycasts from `<origin_expr>` along `<dir_expr>` against `<target>`'s local BVH and returns a hit `PortFrame` positioned exactly on the surface with outward normal `n` — ideal for mounting plaques, gauges, rivets, or brackets onto curved SDF/SubD surfaces:
   ```studio
   let plaque_frame = project(barrel.front.p + barrel.front.n * 0.20, on=barrel, dir=-barrel.front.n)
   let plaque = attach plaque_p.back to plaque_frame
   ```

5. **`along N x=<expr> y=<expr> z=<expr> [align=tangent] { ... }` (or `along N <span_handle> [align=tangent] { ... }`)**
   - Evaluates `N` samples at `i = 0..N-1` and `u = i / max(N - 1, 1)`, exposing `u` and `i` inside the body, translating each child block to `(x(u), y(u), z(u))` (or `span_handle.at(u)`). When `align=tangent` is set, orients each child block along the curve's discrete Rotation Minimizing Frame (RMF):
   ```studio
   along 8 x=(-1.0 + u * 2.0) y=(0.5 + 0.35 * sin(u * 180)) z=0 align=tangent {
     box brass 0 0 0 0.08 0.04 0.04
   }
   ```

### Hierarchical Kinematics & Dual-Tree Lexical Scoping (`joint`)
`joint` supports both v2 port/point-anchored syntax and v1 coordinate syntax:
- **v2 Syntax:**
  `joint <name> at <port_or_point> axis=(ax, ay, az) angle=<expr> [limit=(min_deg, max_deg)] [local=0|1] { ... }`
- **v1 Syntax:**
  `joint <name> px py pz ax ay az angle_expr [local=0|1] { ... }`

**Pivot & `local` Frame Semantics:**
- A literal vector pivot `at (px, py, pz)` (or v1 `px py pz`) is interpreted in **enclosing parent-local coordinates** (so `group g 0.75 0 -1.78 { an }` translates the joint pivot cleanly with `g`). A port target `at trunnion.top` is automatically converted from world space into parent-local space.
- **`local=0` (default):** Children inside the `joint` block remain authored in the **enclosing parent coordinate frame** and rotate around the pivot (`T(pivot) * R(axis, angle) * T(-pivot)`).
- **`local=1`:** Children inside the `joint` block are authored in the **pivot-local coordinate frame** (the joint pivot is `(0, 0, 0)` inside the block).

**Dual-Tree Semantics:**
- **Kinematic Tree (`world.nodes`):** Every `joint` creates a `TransformNode` pivot. Attachments made to ports exported by a `joint` (e.g. `attach eye_collar_p.bottom to scope_elev.eyepiece_mount`) automatically inherit the joint's kinematic parent node even when authored inside a *different* lexical `group` or `paint` block.
- **Lexical Styling & Hierarchy (`group` / `paint`):** Instance paths and `paint` material overrides follow the lexical `group`/`paint` scope independently of the kinematic parent:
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

---

## 5. Geometry Primitives, Organic Modeling & Simulation

### Primitive Origins & UV Conventions
- **Origins:** `box`, `ball`, `cyl`, `ring`, `disc`, `band`, and `decal` are centered at `(x, y, z)` (or `(0, 0, 0)` when coordinates are omitted in `let` templates). `extrude` is centered on `depth` along Z. `lathe` and `sdf` use their authored coordinates (`lathe` takes no position argument—wrap in `at` or `place`).
- **UVs:** `box` UVs are **metric in meters** (`[0, su] × [0, sv]`, tileable without stretching across sizes). `surface`, `disc`, `decal`, `cyl`, `lathe`, and `ball` use normalized `[0, 1]` UVs (`decal` has `v=0` at top, `v=1` at bottom).

### Hard-Surface, Parametric & Image-Driven Primitives
All geometry statements (and `at`/`group`/`place` scopes) accept orthogonal per-object flags: `frame=0|1`, `verify=0|1`, `overlap=ok`, `floating=ok`, `ink=0|1`, and backward-compatible `bounds=0` (sets both `frame=0` and `verify=0`; see §7).
- `box M [x y z] w h d [bevel=0.01 bevel_segs=3 rx= ry= rz= s= bounds=0]`
- `cyl M [x y z] r h [top_r] [bevel=0.005 n=24]` — Optional positional `top_r` creates a frustum/tapered cylinder (use keyword `bevel=...` for chamfered ends).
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
- `surface M nu nv x_expr y_expr z_expr [thickness=0] [back_mat=M2] [flip=0|1]` or block form `surface M nu nv [opts...] { let ...; vec3(x, y, z) }` (parameters `u, v` in `0..1`, pre-parsed once before grid evaluation; `u` and `v` shadow enclosing variables of the same name)
- `catenary M r ax ay az bx by bz sag [segs=20]` — `sag` is the midpoint drop in meters along **world `-Y`**.
- `branch M height base_r [x y z] [depth=4 spread=36 seed=1]`
- `decal M x y z w h [rx= ry= rz=]` — Usable directly or as a `let` template with ports (`v=0` top, `v=1` bottom).
- `relief_mesh M tex [x y z] w h depth [res=144] [circle=0|1] [base=0.018] [smooth=1]`
- `cutout_mesh M tex [x y z] w h thick [res=224] [bevel=0.55] [sculpt=0.35] [alpha_cut=0.5]`

### Organic Sculpting, Subdivision & Booleans
- **SDF Smooth CSG + Surface Nets (supports `let`, `for`, `if`/`else if`/`else`, `fn`, and `t` inside blocks):**
  `sdf M [res=44] [tx ty tz] { smin 0.08 { ball ...; capsule ... }; sdiff 0.02 { base_prim; sub_prim; ... }; mirror x { ... }; displace fbm 4 0.02 [seed=7] { ... }; round 0.02 { ... }; onion 0.01 { ... } }`
  - Primitives: `ball x y z r`, `box x y z sx sy sz [round]` (7th positional arg or `round=` option for exact rounded box), `cyl x y z r h`, `cone x y z r_bot r_top h`, `capsule ax ay az bx by bz r`, `torus`/`ring x y z R r`.
  - `sdiff k { base; sub1; sub2; ... }`: **first child is the base**, and all subsequent children are subtracted (requires `>= 2` children).
- **Catmull-Clark Subdivision Surfaces & Lofted Cages:**
  - `subd M [levels=2 sharp=70 mirror=x|y|z] { v x y z; ...; f i0 i1 i2 i3; ...; crease a b 2.5 }`
  - `subd_loft M [levels=2 sharp=70 closed=0 cap=1 mirror=x|y|z crease_cols=i0,i1 crease_weight=2.0 thickness=0 back_mat=M2] { ring [z=...] [y=...] [x=...] [crease=...] x0,y0 x1,y1 ...; ... }`
- **Mesh Operators:**
  `shell thickness { ... }`, `warp X Y Z [n=3] { ... }`, `union { ... }`, `diff { ... }`, `intersect { ... }`, `hull { ... }` (convex hull of child meshes, ideal for faceted bodywork).

### Spatial Combinators, Control Flow & Physics
- `at x y z [rx= ry= rz= s= sx= sy= sz= frame= verify= overlap= floating= ink= bounds=0] { ... }` or `at vec_expr [...] { ... }` — Local transform scope.
- `group name [x y z] [rx= ry= rz= s= sx= sy= sz= frame= verify= overlap= floating= ink= bounds=0] { ... }` — Named instance path segment (for `query`, `view(path=...)`, `sheet --focus`, `rig subject`, and `scatter`).
- `paint M { ... }` or `paint old -> new [old2 -> new2 ...] { ... }` — Blanket material override or targeted per-material remapping (supports parameterized material calls).
- `mirror [x|y|z|xy|xz|yz] [keep=1|0] { ... }` — Winding-preserving reflection with right-handed port recovery. **Keeps the original by default (`keep=1`)**; pass `keep=0` to emit only the mirrored copy.
- `radial N [r=0 start=0 span=360 axis=y face=1] { ... }` — Binds `i`, `a`, `u`.
- `grid nx nz [dx=1 dz=1 centered=1] { ... }` or `grid nx ny nz [dx=1 dy=1 dz=1 centered=1] { ... }` — Binds `ix`, `iy`, `iz`, `i`.
- `for i N { ... }` (`0..N-1`), `for x a, b, c { ... }`, or `for x start..end[..step] { ... }` (**inclusive** on `end`: `0..7` runs 8 iterations). Use `let list = for ... { ... }` to collect handles emitted by each iteration.
- `along N x=<expr> y=<expr> z=<expr> [align=tangent] { ... }` (or `along N <span_handle> [align=tangent] { ... }`) — Curve-sampled placement binding `u` (`0..1`) and `i` (`0..N-1`), optionally oriented via discrete RMF (`align=tangent`).
- `if cond { ... } else if cond2 { ... } else { ... }` (supports `&&` and `||`).
- `drop [max_dist=5] { ... }` — Raycasts child group onto underlying scene geometry.
- `drape M x y z w d [nx=16 nz=16 pin=none|top|corners|edges steps=45]` — Deterministic XPBD cloth simulation colliding against scene BVH. Rest sheet spans `w` along X and `d` along Z centered at `(x, y, z)`. Defaults: `nx=16`, `nz=16`, `steps=45` (clamped to `nx, nz in [4, 48]` and `steps in [1, 120]`).
- `scatter target_prefix [count=24 min_dist=0.0 slope_max=45 align=normal|up smin=0.85 smax=1.15 seed=1 exclude=p1,p2 exclude_pad=0.05 avoid_occluded=1] { ... }` — Cached Poisson-disk scattering on prior surfaces matching `target_prefix`. Defaults: `count=24` (clamped `1..=2000`), `min_dist=0.0`, `slope_max=45`, `smin=0.85`, `smax=1.15`, `seed=1`. Body binds `i` (index) and `sx_pos`, `sy_pos`, `sz_pos` (hit world position).
- `timeline duration=6 fps=24 loop=1`

---

## 6. Lighting Rigs (`rig`), Shading Response (`response`), Sky/IBL & Reference Magnitudes

### Subject-Relative Lighting Rigs (`rig`)
`rig` compiles subject-relative studio lights (`key`, `fill`, `rim`) in either `camera` or `world` frame, performs 5-ray conservative BVH wall clearance (`auto_clear`) to pull lights cleanly inside enclosing rooms without clipping walls, and calibrates light `power` post-pull-in against Spatial Studio's unified attenuation law so subject irradiance remains stable regardless of wall distance:

```studio
rig transit_studio {
  subject transit_assembly
  frame camera                 // camera | world
  auto_clear 1 margin=0.05     // 5-ray BVH wall clearance
  key  az=38  elev=44 dist=3.0 ev=0.5    color=#fff5e4 [shadow=1 kind=point|sun]
  fill az=-58 elev=26 dist=3.4 ratio=0.38 color=#d4e4ff
  rim  az=148 elev=32 dist=3.0 ratio=0.65 color=#ffe4be
  ambient 0.25
}

scene main {
  ...
  rig transit_studio           // optionally override: rig transit_studio subject=other_group frame=world
}
```
- Light distances (`dist`) default to multiples of the subject bounding radius `R_s`; append meter units (`dist=2.5m` or `dist_m=2.5`) for absolute meters.
- `key` specifies target exposure via `ev=<stops>` (relative to AgX reference irradiance `RIG_E_REF = 1.5` at `ev = 0.0`); `fill` and `rim` specify either `ratio=<fraction of key>` or `ev=`.
- `rig` `ambient` **replaces** `sky` `ambient` (they do not add).

### Dual-Backend Shading Response & Technical Ink (`response`)
`response` configures unified shading across both the `wgpu` rasterizer and the WGSL compute path tracer (demodulated albedo × quantized/stylized lighting + Sobel depth/normal ink outlines). Supports both multi-line and single-line `;`-separated options (e.g., `response pbr { ink_width 1.8 }` adds outlines to standard PBR):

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
  - `ink_width` (`0..8` px): Sobel edge outline thickness (`0` disables outlines; `ink` mode defaults to `1.5`).
  - `ink_color` (`#hex`): outline color.
  - `ink_depth_tol` (`0.001..1.0`): relative depth discontinuity threshold for silhouette ink.
  - `ink_normal_tol` (`1..180` deg): normal angle discontinuity threshold for crease ink.
  - `hatch_scale` (clamped `>= 2.0`): screen-space pattern density (`freq = hatch_scale * 0.045` cycles/px for `hatch`, `0.055` for `stipple`). **Usable range at 1280 px is `2–4`** (values above ~10 exceed Nyquist and alias).
  - `gi_weight` (`0..2.0`): indirect/ambient illumination weight in stylized response.
  - `bloom` (`0..4.0`, default `1.0`): raster post-process HDR bloom multiplier (`0` disables bloom; also settable at scene level as `bloom=0` or via `--no-bloom` / `no_bloom=True`).

### Sky, HDRI IBL, Direct Lights, Cameras & `scene extends`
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
- **Sun:** `sun #hex strength dx dy dz [shadow_extent=M] [shadow_focus=(x, y, z)]` — `(dx, dy, dz)` points **toward the sun** (positive `dy` = above horizon). Optional `shadow_extent` (half-extent in meters) and `shadow_focus` center the orthographic sun shadow frustum tightly on hero geometry inside large environments. If omitted, scenes receive a default directional sun (`strength = 2.8`, `dir = normalize(-0.45, 0.78, 0.43)`). Set `sun #000000 0 0 1 0` to disable the sun in night/interior scenes.
- **Local Point Light:** `light #hex x y z range [power] [range=...] [power=...] [shadow=1]` (max 32 per scene; hard error if exceeded):
  - `range` (4th positional argument, or `range=`/`radius=` keyword) is a **hard cutoff distance in meters** — illumination follows `r = clamp(dist / range, 0, 1)`, `w = max(0, 1 - r^2)`, `A(r) = w^2 / (0.15 + 4 r^2)`, and is **strictly zero** for `dist >= range`. Passing a physical bulb radius (`<= 0.05 m`) lights almost nothing and triggers a compile warning.
- **Default & Named Cameras:**
  - Default camera: `camera ex ey ez tx ty tz [fov] [near=M] [far=M]` — Evaluates in scene scope (`let`, `fn`, `t`, and port fields `f.p.x` all work); optional explicit `near=` and `far=` override auto-computed clip planes.
  - Named camera: `camera <name> ex ey ez tx ty tz [fov] [near=M] [far=M]` — Stored on the compiled world (`cameras`) and selectable via CLI `--camera <name>` or Python `view(camera="<name>")` without duplicating the scene.
- **Scene Inheritance (`scene <child> extends <parent>`):**
  - Transitively inherits geometry, lights, environment, named cameras, and settings from `<parent>` (with cycle detection). Child `camera`, `sky`, `sun`, `fog`, `rig`, `response`, `bloom=`, and `verify` statements override parent settings cleanly while child geometry and lights append to the inherited scene:
  ```studio
  scene hero_base {
    sky #202a38 0.35 0
    sun #fff2de 2.4 -0.4 0.85 0.4 shadow_extent=8.0 shadow_focus=(0, 1.0, 0)
    camera 6 3 7 0 1 0 42 near=0.1 far=120
    camera close 1.8 1.2 2.2 0 0.9 0 36
    ...
  }
  scene hero_night extends hero_base {
    sky #080c16 0.03 0.004
    sun #000000 0 0 1 0
    bloom=0
    light #ffbb66 1.2 1.8 0.5 6.0 1.4 shadow=1
  }
  ```

### Lighting & Atmosphere Reference Magnitudes
Both the rasterizer and path tracer use **AgX-inspired filmic tonemapping** (`gamma 2.2` sRGB) with **fixed exposure (no auto-exposure)**; the rasterizer applies bloom above linear radiance `1.35` (disable via `bloom=0` or `--no-bloom`). Emissive materials light the scene in `--pathtrace` (GI) but do **not** emit direct lighting in raster—pair emissive bulbs/fixtures with a `light` for raster illumination.

| Parameter | Bright Daylight | Golden / Dusk / Studio | Night / Candlelit Interior | Notes |
|---|---|---|---|---|
| `sun` strength | `2.0 – 3.0` | `0.8 – 1.8` (dusk `0.12 – 0.5`) | `0.0` (off) or `0.08 – 0.20` (moonlight) | Default when omitted is `2.8`. Above `3.5` highlights compress under AgX. |
| `sky` `ambient` | `0.20 – 0.42` | `0.08 – 0.22` | `0.008 – 0.05` | Default is `0.55`. `>= 0.30` lifts dark materials to grey at night. |
| `light` `range` (`m`) | `4 – 25` | `3 – 15` | `1.5 – 10` (table/room) | **Cutoff radius in meters** (zero at `dist >= range`); never use bulb size (`0.03`). |
| `light` `power` | `1.5 – 6.0` | `0.5 – 3.0` | `0.05 – 0.4` (candle), `0.5 – 2.5` (lamp) | `A(0) = 1/0.15 = 6.67`, so `power=1.0` already gives strong local radiance. |
| `sky` `fog` density | `0.0002 – 0.0015` (50–100 m) | `0.001 – 0.004` (20–50 m) | `0.002 – 0.008` (short interior/mist) | Exponential depth fog; `>= 0.01` whites out by ~30 m. |
| `emit_color` multiplier | `1.0 – 2.5` | `0.8 – 2.0` | `0.6 – 1.8` (saturated glow) | Above `~1.5–2.0` saturated hues desaturate toward peach/white under AgX; above `~3.0` triggers strong raster bloom. |
| `rig` `key` `ev` | `0.0 – 0.8` | `-0.5 – 0.5` | `-3.0 – -0.5` | Relative to `RIG_E_REF = 1.5` (`ev = 0`). `rig ambient` replaces `sky ambient`. |
| `bump` amplitude | `0.008 – 0.04` (props) | `0.02 – 0.10` (stone/wood) | `0.20 – 0.70` (large-scale terrain) | High-frequency bump aliases at distance; keep spatial frequencies moderate. |
| Noise (`fbm`/`noise`/`ridged`/`voronoi`) | `[0, 1]` | `[0, 1]` | `[0, 1]` | All procedural noise functions output `[0, 1]`, not `[-1, 1]`. |

---

## 7. Compile-Time Spatial Verification (Verifier 2.0 `verify`) & Orthogonal Object Flags

Every `.studio` v2.1 compilation can run a deterministic, pure-Rust dual-BVH spatial verifier checking for interpenetrating parts (`overlap`), disconnected floating geometry (`floating`, reporting exact nearest-neighbor part and gap distance), and near-miss contact gaps (`near_miss_gap`). Reports group findings by normalized path pattern and record `budget_capped_pairs` if any dense mesh pair hit the triangle-pair cap. Thresholds and semantic suppression rules can be declared at top level or inside a `scene`:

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
- **Orthogonal Per-Object & Scope Flags (`frame`, `verify`, `overlap`, `floating`, `ink`, `bounds`):**
  - `frame=0|1`: excludes (`0`) or includes (`1`) geometry in `world.bounds` (auto-framing and `sheet` camera framing) without disabling verification or clip-plane expansion (`world.all_bounds` still prevents backdrop far-plane clipping).
  - `verify=0|1`: excludes (`0`) geometry from spatial-verification defect reporting (while still acting as a support surface).
  - `overlap=ok`: suppresses overlap findings involving this object/scope (useful for intentional embedding such as foundation footings or water surfaces).
  - `floating=ok`: suppresses floating/near-miss findings for intentionally suspended parts (particles, birds, orbital rings, signage).
  - `ink=0|1`: disables (`0`) Sobel ink outlines on this object/scope in `response` modes (ideal for ground planes, sky backdrops, or glass).
  - `bounds=0`: backward-compatible shorthand setting both `frame=0` and `verify=0`.
- **`ignore_same_parent`:** Active by default (`1`), comparing parent paths after stripping any scene-wide common path prefix (so a lone top-level `group` is treated as root).
- Each finding includes `kind` (`overlap | floating | near_miss_gap`), `severity`, `part_a`, `part_b`, `metric_mm`, 3D contact `point`, and a ready-to-use `suggested_cut` spec for `view(cuts=...)`.

---

## 8. Intrinsic AOV Passes, Inspection, CLI & Hierarchical Export

### Intrinsic AOV Passes (`view(pass=...)` / `--pass`)
Both the `wgpu` PBR rasterizer and the WGSL compute path tracer support 6 intrinsic AOV passes for deterministic look-dev and automated diagnosis:
- `final` (default): full tonemapped PBR or `response`-styled image (plus ink outlines if configured).
- `albedo`: demodulated base surface reflectance (unlit).
- `normal`: world-space surface normals encoded to RGB.
- `direct`: direct sun + local/`rig` illumination contribution.
- `shadow`: direct shadow visibility factor.
- `indirect`: ambient/IBL + multi-bounce indirect illumination contribution.

### Bidirectional Section Cuts, Cameras & Path Queries (`view`, `query`)
- **Section Cuts (`view(cuts=...)`):** Clips both raster rendering and `query(pick=...)` raycasts, applying matte pochè shading to exposed interior backfaces:
  - Signed strings: `cuts=["+x=0.0", "-z=-0.5"]` or `cuts=["x>0.0", "z<-0.5"]`.
  - Signed dict: `cuts={"+x": 0.0, "-z": -0.5}` or `cuts={"min": [...], "max": [...]}`.
  - Clear/reset: `cuts=[]` or `cuts="reset"`.
- **Named Cameras & Render Controls (`view`):** Select a scene's named camera via `view(camera="hero")`, disable raster bloom with `no_bloom=True`, and control path-tracer firefly clamping and denoising via `view(mode="pathtrace", clamp=8.0, no_denoise=True, no_bloom=True)`.
- **Path Queries (`query(path=...)` / `view(path=...)`):** Exact prefixes (`"hull/cockpit"`), single-segment globs (`"panel/*"`), recursive globs (`"**/knob"`), and bare segment names (`"cockpit"`).
- **Python Verification (`query(kind="verify")` / `query_verify()`):** Returns structured counts (`overlaps`, `floating`, `near_miss_gaps`, `parts_checked`, `budget_capped_pairs`), path-pair `grouped` summaries, and `findings`; `build`, `add`, and `edit` automatically include a compact one-line verification summary (`| verify: N overlaps, M floating, K near_miss_gaps`).

### CLI Commands (`spatial-studio`)
- `spatial-studio check <file.studio> [--screen NAME] [--time T] [--tol-mm 1.0] [--gap-mm 5.0] [--check-internal] [--max-findings 200] [--raw] [--strict] [--full-compile] [--json]`
  - Fast **geometry-only** spatial verification by default (skips CPU vertex-AO bake and PBR `tex` compilation); pass `--full-compile` to validate `tex` blocks and full render compilation.
  - Text output prints a path-pair **grouped** summary by default (pass `--raw` for individual ungrouped findings) plus compile/rig warnings; `--json` emits the full Verifier 2.0 report including `budget_capped_pairs`.
  - Exits `0` on spatial verification findings unless `--strict` is passed (which exits non-zero when `overlaps > 0` or `floating > 0`), and handles broken pipes cleanly (`check file | head`).
- `spatial-studio render <file.studio> -o out.png [--screen NAME] [--time T] [--width W --height H] [--mode lit|clay|wire|albedo|rough|normal|ao|curv|depth] [--pass final|albedo|normal|direct|shadow|indirect] [--camera NAME|"ex ey ez tx ty tz [fov]"] [--az DEG --el DEG] [--ortho] [--no-bloom] [--pathtrace --spp 32 --bounces 5 --clamp 12.0 --no-denoise] [--verify] [--verify-json report.json]`
  - **Camera Override:** `--camera <SPEC>` selects a named `camera <SPEC>` from the scene if present, or parses 6–7 numbers `"ex ey ez tx ty tz [fov]"` as an ad-hoc perspective camera. Passing `--az`, `--el`, or `--ortho` frames `world.bounds` from its center at `1.45 ×` its bounding diagonal (`45°` FOV).
- `spatial-studio sheet <file.studio> -o sheet.png [--screen NAME] [--size 1024] [--mode lit] [--focus GROUP_PREFIX] [--no-bloom] [--time T]` — 2×2 turnaround contact sheet framed on `world.bounds` (or tightly on `--focus <group>`).
- `spatial-studio pathtrace <file.studio> -o pt.png [--screen NAME] [--width 512 --height 512] [--spp 16 --bounces 5] [--clamp 12.0] [--no-denoise] [--camera NAME|"ex ey ez tx ty tz [fov]"] [--pass final] [--time T]`
- `spatial-studio query <file.studio> [--screen NAME] [--path PATTERN] [--time T]` — Exact BVH spatial measurement and bounds report.
- `spatial-studio export <file.studio> -o <out.glb|out.usda|out.html> [--screen NAME] [--time T]`

### Hierarchical Animated glTF 2.0 & OpenUSD Export
Both `.glb` and `.usda` exports are **byte-for-byte deterministic** and preserve the full `.studio` v2.1 scene graph:
- **glTF 2.0 (`.glb`):**
  - Preserves the real `TransformNode` parent-child hierarchy via glTF `nodes[].children` and local transforms (with `extras.instance_path` on mesh nodes).
  - Samples animated/articulated `joint` nodes deterministically across the timeline and emits valid glTF 2.0 `animations` (`channels` + `samplers` targeting node `rotation` with quaternion hemisphere continuity).
  - Emits `KHR_lights_punctual` (`directional` sun + `point` local/`rig` lights) and finite PBR materials (including `KHR_materials_emissive_strength` when emissive exceeds `1.0`).
- **OpenUSD (`.usda`):**
  - Emits nested `def Xform` prim hierarchies mirroring `world.nodes` with geometry meshes placed under their parent transform nodes.
  - Emits deterministic `xformOp:rotateXYZ.timeSamples` (cardinal axes) or `xformOp:orient.timeSamples` (arbitrary axes) on articulated joint Xforms.
  - Emits `UsdLux` `DistantLight` and `SphereLight` prims for sun and local/`rig` lights, plus `UsdPreviewSurface` materials.
