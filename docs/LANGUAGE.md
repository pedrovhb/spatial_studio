# Spatial Studio `.studio` Language Specification (v2)

## Conventions & Units
- **Coordinate System:** Right-handed, **Y-up**, base unit **meters (`m`)**, angles in **degrees** (`sin`/`cos`/`tan` take degrees; explicit `sind`/`cosd`/`tand` and `sinr`/`cosr`/`tanr` are also available on both CPU and GPU).
- **Unit Suffixes:** Numeric literals accept `mm` (`0.001`), `cm` (`0.01`), `m` (`1.0`), `km` (`1000.0`), `ms` (`0.001`), `s` (`1.0`), `deg` (`1.0`), `rad` (`180/pi`).
- **Syntax Ergonomics:** Long statements can span multiple lines using trailing `\` line continuations or multiline parenthesized expressions `(...)` (inline `//` comments are stripped cleanly while preserving exact line numbers in diagnostics).
- **Top-Level Declarations:** Every file or `build(code)` payload consists of uniquely named top-level entries (redefining an existing entry of the same kind updates it; reusing a name across different kinds such as `def` and `scene` is rejected):
  - `const <name> = <expr>` (or top-level `let <name> = <expr>`) — Shared global numeric, vector, or `#hex` color constant visible inside `tex`, `mat`, `def`, `rig`, `response`, `verify`, and `scene`.
  - `fn <name>(p1, p2, ...) = <expr>` — Pure reusable helper function evaluated in `def`/`scene`/`tex` and inlined into WGSL inside `mat`.
  - `tex <name> [size | WxH | W H | width=W height=H] { ... }` — 2D vector/procedural canvas texture rasterized deterministically in `[0, 1]` UV space (dimensions `16..=1024`).
  - `image <name> "path" [crop=(u0,v0,u1,v1)] [linear=true|false] [max_size=N]` (or `tex <name> image("path") ...`) — External PNG/JPEG/RGBA image texture with optional normalized sub-rectangle crop, linear data flag (for normal/roughness/height maps bypassing sRGB decode), and content-addressed caching.
  - `mat <name> [extends <parent>] ...` — 1-line scalar PBR, declarative layered material (`base`, `extends`, `layer`, `grime`, `wear`, `dust`), or multi-channel WGSL procedural shader block (with optional tangent-space `normal_map`, `matcap(...)`, `alpha_cut`, and GPU vertex deformation).
  - `def <name> [param=default ...] { ... }` — Reusable parametric 3D assembly (supports `let` pure part templates, 6-DOF `port` exports, `place`/`attach`/`span`/`seat`/`project`, articulated `joint`, and controlled recursion up to depth 16).
  - `rig <name> { ... }` — Reusable subject-relative studio light rig with 5-ray conservative wall clearance (`auto_clear`) and distance-compensated exposure calibration (`key`/`fill`/`rim`/`ambient`).
  - `response <mode> [opts...] [{ ... }]` — Top-level or per-scene dual-backend look-dev shading response (`pbr`, `toon`, `cel`, `hatch`, `stipple`, `posterize`, `ink`) with Sobel depth/normal ink outlines.
  - `verify { ... }` — Compile-time spatial verification thresholds (`tol_mm`, `gap_mm`, `decal_hover_tol_mm`, `ignore_same_parent`, `ignore_scatter_overlaps`).
  - `scene <name> { ... }` — Full scene with lighting, `rig`, `response`, sky/HDRI IBL, camera, timeline, and assemblies. Multiple `scene` blocks act as selectable screens (`--screen <name>`).

---

## 1. Global Constants & Helper Functions (`const`, `fn`)

```studio
const GOLD = #d8ae52
const TOWER_H = 2.4
fn pulse(time, hz) = 0.5 + 0.5 * sin(time * hz * 360)
fn ease_out(u) = 1 - (1 - clamp(u, 0, 1)) ** 3
```

---

## 2. 2D Procedural Texture Canvas (`tex`) & External Images (`image`)

Textures may be square (`tex dial_face 512 { ... }`) or rectangular (`tex banner 512x128 { ... }`, `tex banner 512 128 { ... }`, or `tex banner width=512 height=128 { ... }`). Horizontal coordinates scale with `width`, vertical coordinates scale with `height`, isotropic radii/stroke widths scale with `min(width, height)`, and vector typography preserves unstretched aspect ratio.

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
- Control flow: `let var = expr`, `for i N { ... }` / `for x a, b, c { ... }` / `for a start..end[..step] { ... }`, `if cond { ... } else if cond2 { ... } else { ... }` (whitespace-tolerant expressions and comma lists).

---

## 3. Declarative Layered & Multi-Channel PBR Materials (`mat`)

### One-Line Shorthand
```studio
mat brass #c99a44 rough=0.28 metal=0.92
mat clear_glass #e8f4f8 rough=0.06 trans=0.88 ior=1.52 coat=0.4
mat oak #6f482b #4e311c fbm(wx*6,wy*18,wz*6) rough=0.58 bump=0.012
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

### Multi-Channel Procedural Shader Block
Compiles directly to strictly type-checked WGSL inside `evalMaterial(...)` (with exact material name + line-number diagnostics and NaN-safe `pow()` clamping) and inherits top-level `const` values and `fn` functions:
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

- **Surface Channels:** `color`, `rough`, `metal`, `emit` (accepts scalar intensity multiplying `color`, or an explicit RGB/color expression), `emit_color` (explicit vec3/color emission), `alpha`, `alpha_cut` (alpha-test discard threshold `0..1`, evaluated in both main PBR and sun/local shadow passes with automatic backface normal flip for thin cards), `coat`, `coat_rough`, `trans`, `ior` (clamped `1.0..=2.6`), `sss`, `bump`, `bump_scale`, `normal_map` (OpenGL `+Y up` tangent-space normal vector sampled from a `linear=true` image), `normal_strength` (`0..=4.0`), `ao_mul`.
- **GPU Vertex Deformation Channels:** `deform = vec3(dx, dy, dz)` and/or scalar components `deform_x`, `deform_y`, `deform_z` displace vertices in world space on the GPU with zero CPU remeshing, automatic tangent-plane normal recomputation, and matching deformed sun/local shadows (`sample()` is disallowed inside vertex `deform`).
- **Built-in Variables:** `x, y, z` (local), `wx, wy, wz` (world), `nx, ny, nz` (world normal), `u, v` (UV), `ao` (baked vertex AO), `curv` (baked vertex curvature), `edge` (convex edge factor `0..1` derived from positive curvature), `cavity` (concave crevice factor `0..1` derived from negative curvature & occlusion), `t` (animation time in seconds), `pi`, `tau`.
- **Field Swizzles:** `.x`, `.y`, `.z`, `.r`, `.g`, `.b`, `.dist`, `.edge`, `.cell` work on any `vec3` expression (e.g. `sample(tex, u, v).r`, `normalize(vec3(nx, ny, nz)).y`, `voronoi(wx, wy, wz).edge`).
- **Built-in Functions:**
  - Procedural / Texture: `noise(x,y,z)`, `fbm(x,y,z)`, `ridged(x,y,z)`, `voronoi(x,y,z)`, `voronoi_edge(x,y,z)`, `voronoi_cell(x,y,z)`, `brick(u,v,mortar)`, `weave(u,v)`, `sample(texName, u, v)` (wrapped UV RGB), `sample_alpha(texName, u, v)` (wrapped UV alpha), `sample_clamp(texName, u, v)` (edge-clamped RGB), `sample_alpha_clamp(texName, u, v)` (edge-clamped alpha), `matcap(texName [, radius=0.47])`.
  - Color & Vector: `rgb(r,g,b)`, `vec3(x,y,z)`, `hsv(h,s,v)`, `luma(c)`, `dot(a,b)`, `cross(a,b)`, `normalize(v)`, `length(v)`, `ramp(t, c0, c1, ...)`
  - Math & Shaping: `mix`/`lerp(a,b,t)`, `remap(x,a,b,c,d)`, `step(edge,x)`, `smooth(lo,hi,x)`, `smoother(lo,hi,x)`, `clamp(x,lo,hi)`, `saturate(x)`, `choose(cond,a,b)`, `hypot(a,b)`, `hypot3(a,b,c)`, `mod(a,b)`, `sin/cos/tan` (degrees), `sind/cosd/tand` (explicit degrees), `sinr/cosr/tanr` (explicit radians), `atan2/sqrt/abs/pow/min/max/fract/floor/ceil/round/exp/ln/log/sign/rand` (plus `asin/acos/atan` on CPU).

---

## 4. Relational Spatial Assembly (v2): Parts, 6-DOF Ports, Placement, Projection & Articulation

`.studio` v2 separates **pure value templates** (`let`) from **explicit world placement** (`place`, `attach`, `span`, `seat`), enabling zero-guesswork flush assembly, exact surface projection, and hierarchical kinematics with zero overlaps or floating defects.

### Pure Value Templates vs. Placed Instances (`let` vs. `place`)
Inside `def` and `scene`, `let` binds a **pure value** (number, vector, port frame, or unplaced part template) without emitting geometry into the scene:
```studio
let workbench_p = box dark_slate 1.60 0.040 1.10 bevel=0.004
let barrel_p = sdf aged_brass res=36 {
  smin 0.014 {
    cyl 0 0.060 0 0.056 0.120
    ball 0 0.060 0 0.068
  }
}
// Unplaced template -> emits nothing until placed, attached, or seated:
let workbench = place workbench_p 0 -0.020 0
```
- When `box`, `cyl`, `disc`, `band`, `ball`, `ring`, `sdf`, `subd`, `subd_loft`, `lathe`, `extrude`, `tube`, `surface`, etc. appear on the right-hand side of `let p = ...`, they produce a reusable **part template** (`PartValue`) carrying local geometry and canonical 6-DOF ports (centered on local origin when position is omitted, e.g. `box mat w h d` or `cyl mat r h`).
- Calling `place <part_or_def> [x y z] [rx= ry= rz= s= sx= sy= sz= bounds=0]` emits an instance into the scene and returns a **placed instance handle** (`InstValue`) whose world-space ports can be referenced by subsequent `attach`, `span`, `seat`, and `project` statements.

### 6-DOF Right-Handed Ports (`port`)
Every part template and placed instance exposes canonical right-handed orthonormal 6-DOF port frames `(p, t, b, n)` satisfying `t × b = n` and `det([t, b, n]) = +1`:
- **Canonical Ports:** `top` (`+Y`), `bottom` (`-Y`), `right` (`+X`), `left` (`-X`), `front` (`+Z`), `back` (`-Z`), `center`, and `axis` (where applicable).
- **Port Frame Fields in Expressions:** `<inst>.<port>.p` (3D position vector), `.n` (unit outward normal), `.t` (unit tangent), `.b` (unit bitangent). Vector arithmetic (`+`, `-`, `*`, unary `-`) works directly on frame fields, e.g.:
  ```studio
  let probe = barrel.front.p + barrel.front.n * 0.20
  ```
- **Custom Port Declarations (`port`):** Export named ports from a `def` or `joint` scope so external callers can attach directly to internal sub-components:
  ```studio
  port eyepiece_mount = scope_rear.top
  port origin_mount = (0, 0.12, 0) n=(0, 1, 0) t=(1, 0, 0)
  ```
- **Affine & Mirror Transport:** Port frames transport through arbitrary affine matrices (including non-uniform scale and odd-parity `mirror`) via inverse-transpose normal transport and Gram-Schmidt re-orthogonalization so `det([t, b, n]) = +1` always holds.

### Relational Placement Operators (`attach`, `seat`, `span`, `project`)
1. **`attach <part>.<port> to <target>.<port_or_frame> [align=oppose|coalign] [spin=deg] [offset=(dx,dy,dz)] [inherit_scale=0|1]`**
   - Solves the exact rigid SE(3) transform mating the child part's port to the target port or projected frame:
     - `align=oppose` (default): child outward normal opposes target outward normal (`R * n_c = -n_p`), producing flush face-to-face contact.
     - `align=coalign`: child outward normal matches target outward normal (`R * n_c = +n_p`).
     - `spin=<deg>`: rotates the child around the target normal `n_p`.
     - `offset=(dx, dy, dz)`: local shift in the target port's `(t, b, n)` basis (`dx*t + dy*b + dz*n`).
     - `inherit_scale=0|1`: optionally inherits non-uniform scale from the target node (default `0`, rigid).
   ```studio
   let vernier = attach vernier_p.bottom to base.top
   let std_l   = attach std_p.bottom to yoke.top offset=(-0.082, 0.0, 0.0)
   ```

2. **`seat <part> on <target> [dir=(dx,dy,dz)] [align=none|normal] [max_tilt=deg] [recess=m] [rx= ry= rz=]`**
   - Sweeps `<part>` along `dir` (default `(0, -1, 0)`) against `<target>`'s exact local BVH until flush contact, avoiding both gaps and penetration:
     - `align=normal`: aligns the part's bottom normal to the target surface normal (clamped by `max_tilt` in degrees).
     - `recess=<m>`: optional intentional embedding depth in meters (default `0`).
   ```studio
   let board = seat board_p on workbench rx=25
   let base  = seat base_disc_p on board align=normal max_tilt=40
   ```

3. **`span <rod|beam|catenary|tube> <mat> from <frameA> to <frameB> [r=...] [r2=...] [w=...] [h=...] [segs=...] [sag=...]`**
   - Generates a connecting member spanning directly between two 6-DOF port frames (or 3D points):
   ```studio
   let brace = span rod aged_brass from std_l.right to std_r.left r=0.008 segs=24
   ```

4. **`project(<origin_expr>, on=<target>, dir=<dir_expr>)`**
   - Raycasts from `<origin_expr>` along `<dir_expr>` against `<target>`'s local BVH and returns a hit `PortFrame` positioned exactly on the surface with outward normal `n` — ideal for mounting plaques, gauges, rivets, or brackets onto curved SDF/SubD surfaces:
   ```studio
   let plaque_frame = project(barrel.front.p + barrel.front.n * 0.20, on=barrel, dir=-barrel.front.n)
   let plaque = attach plaque_p.back to plaque_frame
   ```

### Hierarchical Kinematics & Dual-Tree Lexical Scoping (`joint`)
`joint` supports both v2 port-anchored syntax and v1 coordinate syntax:
- **v2 Port-Anchored Syntax:**
  `joint <name> at <port_or_point> axis=(ax, ay, az) angle=<expr> [limit=(min_deg, max_deg)] [local=0|1] { ... }`
- **v1 Coordinate Syntax:**
  `joint <name> px py pz ax ay az angle_expr [local=0|1] { ... }`

**Dual-Tree Semantics:**
- **Kinematic Tree (`world.nodes`):** Every `joint` creates a `TransformNode` pivot. Attachments made to ports exported by a `joint` (e.g. `attach eye_collar_p.bottom to scope_elev.eyepiece_mount`) automatically inherit the joint's kinematic parent node even when authored inside a *different* lexical `group` or `paint` block!
- **Lexical Styling & Hierarchy (`group` / `paint`):** Instance paths (`transit_assembly/optics_eyepiece/...`) and `paint` material overrides follow the lexical `group`/`paint` scope independently of the kinematic parent:
  ```studio
  group elevation_mech {
    paint dark_steel {
      joint scope_elev at trunnion.top axis=(1, 0, 0) angle=-22 + 12 * sin(t * 90) {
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

### Hard-Surface, Parametric & Image-Driven Primitives
All geometry statements accept an optional `bounds=0` flag to exclude backdrop/sky/ocean geometry from auto-framing, `world.bounds`, and spatial verification.
- `box M [x y z] w h d [bevel=0.01 bevel_segs=3 rx= ry= rz= s= bounds=0]`
- `cyl M [x y z] r h [top_r] [bevel=0.005 n=24]`
- `disc M [x y z] r [inner_r=0] [h=0.004] [n=48]` — Solid circular disc or flat annulus (washer/dial face) with radial `[0,1]` planar UVs.
- `band M [x y z] r h [thickness=0.01] [n=48] [start=0] [span=360]` — Hollow cylindrical collar, rim, or partial arc wall.
- `ball M [x y z] r` or `ball M [x y z] rx ry rz [n=24]`
- `ring M [x y z] major minor [n=36]`
- `rod M ax ay az bx by bz r [r2]` / `beam M ax ay az bx by bz w [d]`
- `lathe M r0,y0 r1,y1 ... [n=36 sharp=50]`
- `extrude M depth x0,y0 x1,y1 ... [bevel=0 twist=0 top=1]`
- `tube M r x0,y0,z0[:r0] x1,y1,z1[:r1] ... [aspect=1.0] [roll=0] [n=12]` — Smooth Catmull-Rom tubular spline with optional per-point radius taper (`:r_i`), elliptical cross-section (`aspect`), and twist (`roll`).
- `sweep M count r_expr x_expr y_expr z_expr [n=12]` (parameter `u` in `0..1`)
- `loft M px0,py0 ... : x0,y0,z0 ... [twist=0 top=1]`
- `surface M nu nv x_expr y_expr z_expr [thickness=0] [back_mat=M2] [flip=0|1]` (parameters `u, v` in `0..1`)
- `catenary M r ax ay az bx by bz sag [segs=20]`
- `branch M height base_r [x y z] [depth=4 spread=36 seed=1]`
- `decal M x y z w h [rx= ry= rz=]`
- `relief_mesh M tex [x y z] w h depth [res=144] [circle=0|1] [base=0.018] [smooth=1]`
- `cutout_mesh M tex [x y z] w h thick [res=224] [bevel=0.55] [sculpt=0.35] [alpha_cut=0.5]`

### Organic Sculpting, Subdivision & Booleans
- **SDF Smooth CSG + Surface Nets (supports `let`, `for`, `if`/`else if`/`else` inside blocks):**
  `sdf M [res=44] [tx ty tz] { smin 0.08 { ball ...; capsule ... }; sdiff 0.02 { cyl ...; for a 0..330..30 { ... } }; mirror x { ... }; displace fbm 4 0.02 [seed=7] { ... }; round 0.02 { ... }; onion 0.01 { ... } }`
  Primitives: `ball x y z r`, `box x y z w h d [round]`, `cyl x y z r h`, `cone x y z r_bot r_top h`, `capsule ax ay az bx by bz r`, `torus`/`ring x y z R r`.
- **Catmull-Clark Subdivision Surfaces & Lofted Cages:**
  - `subd M [levels=2 sharp=70 mirror=x|y|z] { v x y z; ...; f i0 i1 i2 i3; ...; crease a b 2.5 }`
  - `subd_loft M [levels=2 sharp=70 closed=0 cap=1 mirror=x|y|z crease_cols=i0,i1 crease_weight=2.0 thickness=0 back_mat=M2] { ring [z=...] [y=...] [x=...] [crease=...] x0,y0 x1,y1 ...; ... }`
- **Mesh Operators:**
  `shell thickness { ... }`, `warp X Y Z [n=3] { ... }`, `union { ... }`, `diff { ... }`, `intersect { ... }`, `hull { ... }`.

### Spatial Combinators, Control Flow & Physics
- `at x y z [rx= ry= rz= s= sx= sy= sz= bounds=0] { ... }` — Local transform scope.
- `group name [x y z] [rx= ry= rz= s= sx= sy= sz= bounds=0] { ... }` — Named instance path segment (for `query`, `view(path=...)`, `rig subject`, and `scatter`).
- `paint M { ... }` or `paint old -> new [old2 -> new2 ...] { ... }` — Blanket material override or targeted per-material remapping.
- `mirror [x|y|z|xy|xz|yz] [keep=1] { ... }` — Winding-preserving reflection with right-handed port recovery.
- `radial N [r=0 start=0 span=360 axis=y face=1] { ... }` — Binds `i`, `a`, `u`.
- `grid nx nz [dx=1 dz=1 centered=1] { ... }` or `grid nx ny nz [dx=1 dy=1 dz=1 centered=1] { ... }` — Binds `ix`, `iy`, `iz`, `i`.
- `for i N { ... }`, `for x a, b, c { ... }`, or `for x start..end[..step] { ... }` (inclusive range).
- `if cond { ... } else if cond2 { ... } else { ... }`
- `drop [max_dist=5] { ... }` — Raycasts child group onto underlying scene geometry.
- `drape M x y z w d [nx=18 nz=18 pin=none|top|corners|edges steps=50]` — Deterministic XPBD cloth simulation colliding against scene BVH.
- `scatter target_prefix [count=32 min_dist=0.1 slope_max=45 align=normal|up smin=0.8 smax=1.2 seed=1 exclude=p1,p2 exclude_pad=0.05 avoid_occluded=1] { ... }` — Cached Poisson-disk scattering on prior surfaces.
- `timeline duration=6 fps=24 loop=1`

---

## 6. Lighting Rigs (`rig`), Shading Response (`response`) & Sky/IBL

### Subject-Relative Lighting Rigs (`rig`)
`rig` compiles subject-relative studio lights (`key`, `fill`, `rim`) in either `camera` or `world` frame, performs 5-ray conservative BVH wall clearance (`auto_clear`) to pull lights cleanly inside enclosing rooms without clipping walls, and calibrates light `power` post-pull-in against Spatial Studio's unified attenuation law so subject irradiance remains stable regardless of wall distance:

```studio
rig transit_studio {
  subject transit_assembly
  frame camera                 // camera | world
  auto_clear 1 margin=0.05     // 5-ray BVH wall clearance
  key  az=38  elev=44 dist=3.0 ev=1.15   color=#fff5e4 [shadow=1 kind=point|sun]
  fill az=-58 elev=26 dist=3.4 ratio=0.38 color=#d4e4ff
  rim  az=148 elev=32 dist=3.0 ratio=0.65 color=#ffe4be
  ambient 0.42
}

scene main {
  ...
  rig transit_studio           // optionally override: rig transit_studio subject=other_group frame=world
}
```
- Light distances (`dist`) default to multiples of the subject bounding radius `R_s`; append meter units (`dist=2.5m` or `dist_m=2.5`) for absolute meters.
- `key` specifies target exposure via `ev=<stops>` (relative to AgX reference irradiance); `fill` and `rim` specify either `ratio=<fraction of key>` or `ev=`.

### Dual-Backend Shading Response & Technical Ink (`response`)
`response` configures unified shading across both the `wgpu` rasterizer and the WGSL compute path tracer (demodulated albedo × quantized/stylized lighting + Sobel depth/normal ink outlines):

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
  - `hatch_scale` (`1..128`): screen-space density for `hatch` / `stipple` patterns.
  - `gi_weight` (`0..2.0`): indirect/ambient illumination weight in stylized response.

### Sky, HDRI IBL & Direct Lights
- Shorthand: `sky #hex [ambient] [fog] [studio=1] [hdri="env.hdr" | envmap="env.hdr"] [env_exposure=1.0] [env_rot=0] [env_bg=1]`
- Block form:
  ```studio
  sky {
    color: #cfe0f2
    ambient: 0.35
    hdri: "assets/courtyard.hdr"   // alias: envmap
    env_exposure: 1.0
    env_rot: 35.0
    env_bg: 1
  }
  ```
- Direct lights & camera: `sun #hex strength dx dy dz`, `light #hex x y z radius [power] [shadow=1]`, `camera ex ey ez tx ty tz [fov]`.

---

## 7. Compile-Time Spatial Verification (`verify`)

Every `.studio` v2 compilation can run a deterministic, pure-Rust dual-BVH spatial verifier checking for interpenetrating parts (`overlap`), disconnected floating geometry (`floating`), and near-miss contact gaps (`near_miss_gap`). Thresholds can be declared in the file or passed via CLI/Python:

```studio
verify {
  tol_mm = 1.0                 // flush contact tolerance (overlaps <= tol_mm are allowed)
  gap_mm = 5.0                 // gaps in (tol_mm, gap_mm] -> near_miss_gap; > gap_mm -> floating
  decal_hover_tol_mm = 5.5     // anti-z-fighting hover allowance for 2D decals
  ignore_same_parent = 1       // skip sibling overlaps inside the same non-root group/def (0 = check internal)
  ignore_scatter_overlaps = 1  // skip overlap reporting for procedural scatter placements
}
```
- Parts marked `bounds=0` (backdrops/ground planes) are excluded from defect reporting while participating as support surfaces.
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

### Bidirectional Section Cuts & Path Queries (`view`, `query`)
- **Section Cuts (`view(cuts=...)`):** Clips both raster rendering and `query(pick=...)` raycasts, applying matte pochè shading to exposed interior backfaces:
  - Signed strings: `cuts=["+x=0.0", "-z=-0.5"]` or `cuts=["x>0.0", "z<-0.5"]`.
  - Signed dict: `cuts={"+x": 0.0, "-z": -0.5}` or `cuts={"min": [...], "max": [...]}`.
  - Clear/reset: `cuts=[]` or `cuts="reset"`.
- **Path Queries (`query(path=...)` / `view(path=...)`):** Exact prefixes (`"hull/cockpit"`), single-segment globs (`"panel/*"`), recursive globs (`"**/knob"`), and bare segment names (`"cockpit"`).
- **Python Verification (`query(kind="verify")` / `query_verify()`):** Returns structured counts (`overlaps`, `floating`, `near_miss_gaps`, `parts_checked`) and `findings`; `build`, `add`, and `edit` automatically include a compact one-line verification summary (`| verify: N overlaps, M floating, K near_miss_gaps`).

### CLI Commands (`spatial-studio`)
- `spatial-studio check <file.studio> [--screen NAME] [--tol-mm 1.0] [--gap-mm 5.0] [--check-internal] [--json]` — Fast geometry-only spatial verification (exits non-zero when overlaps or floating parts are detected).
- `spatial-studio render <file.studio> -o out.png [--screen NAME] [--mode lit|clay|wire|albedo|rough|normal|ao|curv|depth] [--pass final|albedo|normal|direct|shadow|indirect] [--pathtrace --spp 32] [--verify] [--verify-json report.json]`
- `spatial-studio export <file.studio> -o <out.glb|out.usda|out.html> [--screen NAME] [--time T]`

### Hierarchical Animated glTF 2.0 & OpenUSD Export
Both `.glb` and `.usda` exports are **byte-for-byte deterministic** and preserve the full `.studio` v2 scene graph:
- **glTF 2.0 (`.glb`):**
  - Preserves the real `TransformNode` parent-child hierarchy via glTF `nodes[].children` and local transforms (with `extras.instance_path` on mesh nodes).
  - Samples animated/articulated `joint` nodes deterministically across the timeline and emits valid glTF 2.0 `animations` (`channels` + `samplers` targeting node `rotation` with quaternion hemisphere continuity).
  - Emits `KHR_lights_punctual` (`directional` sun + `point` local/`rig` lights) and finite PBR materials (including `KHR_materials_emissive_strength` when emissive exceeds `1.0`).
- **OpenUSD (`.usda`):**
  - Emits nested `def Xform` prim hierarchies mirroring `world.nodes` with geometry meshes placed under their parent transform nodes.
  - Emits deterministic `xformOp:rotateXYZ.timeSamples` (cardinal axes) or `xformOp:orient.timeSamples` (arbitrary axes) on articulated joint Xforms.
  - Emits `UsdLux` `DistantLight` and `SphereLight` prims for sun and local/`rig` lights, plus `UsdPreviewSurface` materials.
