# Spatial Studio `.studio` Language Specification

## Conventions & Units
- **Coordinate System:** Right-handed, **Y-up**, base unit **meters (`m`)**, angles in **degrees**.
- **Unit Suffixes:** Numeric literals accept `mm` (`0.001`), `cm` (`0.01`), `m` (`1.0`), `km` (`1000.0`), `ms` (`0.001`), `s` (`1.0`), `deg` (`1.0`), `rad` (`180/pi`).
- **Top-Level Declarations:** Every file or `build(code)` payload consists of named top-level entries:
  - `const <name> = <expr>` (or top-level `let <name> = <expr>`) — Shared global numeric or `#hex` color constant visible inside `tex`, `mat`, `def`, and `scene`.
  - `fn <name>(p1, p2, ...) = <expr>` — Pure reusable helper function evaluated in `def`/`scene`/`tex` and inlined into WGSL inside `mat`.
  - `tex <name> [size] { ... }` — 2D vector/procedural canvas texture rasterized deterministically in `[0, 1]` UV space.
  - `mat <name> ...` — 1-line scalar PBR or multi-channel WGSL procedural shader block.
  - `def <name> [param=default ...] { ... }` — Reusable parametric 3D assembly (supports controlled recursion up to depth 16 for L-systems, fractals, and organic branching).
  - `scene <name> { ... }` — Full scene with lighting, sky, camera, timeline, and assemblies.

---

## 1. Global Constants & Helper Functions (`const`, `fn`)

```studio
const GOLD = #d8ae52
const TOWER_H = 2.4
fn pulse(time, hz) = 0.5 + 0.5 * sin(time * hz * 360)
fn ease_out(u) = 1 - (1 - clamp(u, 0, 1)) ** 3
```

---

## 2. 2D Procedural Texture Canvas (`tex`)

```studio
tex dial_face 512 {
  grad #141c28 #090e16 dir=v
  ring #d8ae52 0.50 0.50 0.44 0.018
  arc #45d1ff 0.50 0.50 0.36 -135 45 0.024
  for a 0..330..30 {
    let x0 = 0.50 + 0.39 * cos(a)
    let y0 = 0.50 + 0.39 * sin(a)
    let x1 = 0.50 + 0.43 * cos(a)
    let y1 = 0.50 + 0.43 * sin(a)
    line #e8dec8 x0 y0 x1 y1 0.008
  }
  text #f2e8cf 0.50 0.24 0.075 "CHRONO" align=center
  text #45d1ff 0.50 0.68 0.09 "12:00" align=center weight=0.15
}
```

Supported commands:
- `clear #col [alpha=1]`
- `grad #c0 #c1 [x y w h] [dir=v|h|d] [alpha=1]` — Linear gradient across canvas or sub-rectangle.
- `checker #a #b cells`
- `stripes #col x y w h count gap [alpha=1]`
- `rect #col x y w h [alpha=1]`
- `circle #col cx cy r [alpha=1]`
- `ellipse #col cx cy rx ry [alpha=1]`
- `ring #col cx cy r width [alpha=1]`
- `arc #col cx cy r start_deg end_deg width [alpha=1]`
- `line #col x0 y0 x1 y1 width [alpha=1]`
- `poly #col x0,y0 x1,y1 ... [alpha=1]`
- `text #col x y height "STRING" [align=left|center|right] [weight=0.13] [track=0.22] [alpha=1]` — Built-in geometric vector stroke typography (`A–Z`, `0–9`, punctuation).
- Control flow: `let var = expr`, `for i N { ... }` / `for x a,b,c { ... }` / `for a start..end[..step] { ... }`, `if cond { ... } else { ... }`.

---

## 3. Multi-Channel PBR Materials (`mat`)

### One-Line Shorthand
```studio
mat brass #c99a44 rough=0.28 metal=0.92
mat clear_glass #e8f4f8 rough=0.06 trans=0.88 ior=1.52 coat=0.4
mat oak #6f482b #4e311c fbm(wx*6,wy*18,wz*6) rough=0.58 bump=0.012
```

### Multi-Channel Procedural Shader Block
Compiles directly to checked WGSL inside `evalMaterial(...)` and inherits top-level `const` values and `fn` functions:
```studio
mat weathered_bronze {
  let pat = smooth(0.42, 0.78, fbm(wx*7, wy*7, wz*7) * 0.5 + 0.5)
  let edge = smooth(0.15, 0.65, curv)
  let grime = 1 - ao
  color = mix(mix(#5a432b, #3a6e63, pat * grime), #d2aa58, edge * 0.7)
  rough = clamp(0.28 + pat * 0.45 - edge * 0.15, 0.15, 0.92)
  metal = clamp(0.88 - pat * grime * 0.55, 0.1, 0.95)
  bump = fbm(wx*18, wy*18, wz*18) * 0.4
}
```

- **Channels:** `color`, `rough`, `metal`, `emit`, `alpha`, `coat`, `coat_rough`, `trans`, `ior`, `sss`, `bump`, `bump_scale`, `ao_mul`, `alpha_cut`.
- **Built-in Variables:** `x, y, z` (local), `wx, wy, wz` (world), `nx, ny, nz` (world normal), `u, v` (UV), `ao` (baked vertex AO), `curv` (baked vertex curvature), `t` (animation time in seconds), `pi`, `tau`.
- **Built-in Functions:** `noise(x,y,z)`, `fbm(x,y,z)`, `ridged(x,y,z)`, `voronoi(x,y,z)` (`.dist`, `.edge`, `.cell`), `voronoi_edge(x,y,z)`, `voronoi_cell(x,y,z)`, `brick(u,v,mortar)`, `weave(u,v)`, `sample(texName, u, v)`, `sample_alpha(texName, u, v)`, `mix`/`lerp(a,b,t)`, `remap(x,a,b,c,d)`, `step(edge,x)`, `ramp(t, c0, c1, ...)`, `smooth(lo,hi,x)`, `smoother(lo,hi,x)`, `clamp(x,lo,hi)`, `rgb(r,g,b)`, `choose(cond,a,b)`, `hypot(a,b)`, `hypot3(a,b,c)`, `mod(a,b)`, `sin/cos/tan/atan2/sqrt/abs/pow/min/max/fract/floor/ceil/round/exp/ln/log/sign/rand` (plus `asin/acos/atan` on CPU).

---

## 4. Geometry Primitives, Organic Modeling & Simulation

### Hard-Surface & Parametric Primitives
- `box M x y z w h d [bevel=0.01 bevel_segs=3 rx= ry= rz= s=]`
- `cyl M x y z r h [top_r] [bevel=0.005 n=24]`
- `ball M x y z r` or `ball M x y z rx ry rz [n=24]`
- `ring M x y z major minor [n=36]`
- `rod M ax ay az bx by bz r [r2]` / `beam M ax ay az bx by bz w [d]`
- `lathe M r0,y0 r1,y1 ... [n=36 sharp=50]`
- `extrude M depth x0,y0 x1,y1 ... [bevel=0 twist=0 top=1]`
- `tube M r x0,y0,z0 x1,y1,z1 ... [n=12]`
- `sweep M count r_expr x_expr y_expr z_expr [n=12]` (parameter `u` in `0..1`)
- `loft M px0,py0 ... : x0,y0,z0 ... [twist=0 top=1]`
- `surface M nu nv x_expr y_expr z_expr` (parameters `u, v` in `0..1`)
- `catenary M r ax ay az bx by bz sag [segs=20]`
- `branch M height base_r [x y z] [depth=4 spread=36 seed=1]`
- `decal M x y z w h [rx= ry= rz=]`

### Organic Sculpting, Subdivision & Booleans
- **SDF Smooth CSG + Surface Nets (supports `let`, `for`, `if`/`else` inside blocks):**
  `sdf M [res=44] [tx ty tz] { smin 0.08 { ball ...; capsule ... }; sdiff 0.02 { cyl ...; for a 0..330..30 { ... } }; mirror x { ... }; displace fbm 4 0.02 { ... }; round 0.02 { ... }; onion 0.01 { ... } }`
- **Catmull-Clark Subdivision Surfaces:**
  `subd M [levels=2 sharp=70] { v x y z; ...; f i0 i1 i2 i3; ...; crease a b 2.5 }`
- **Mesh Operators:**
  `shell thickness { ... }`, `warp X Y Z [n=3] { ... }`, `union { ... }`, `diff { ... }`, `intersect { ... }`, `hull { ... }`.

### Spatial Combinators, Control Flow, Physics & 4D Kinematics
- `at x y z [rx= ry= rz= s= sx= sy= sz=] { ... }` — Local transform scope.
- `group name [x y z] [rx= ry= rz= s= sx= sy= sz=] { ... }` — Named instance path segment (for `query`, `view(path=...)`, and `scatter`).
- `paint M { ... }` — Override material on all child geometry in the block.
- `mirror [x|y|z|xy|xz|yz] [keep=1] { ... }` — Exact winding-preserving reflection across axis plane(s) with cached reflected meshes.
- `radial N [r=0 start=0 span=360 axis=y face=1] { ... }` — Places `N` copies radially; binds `i` (`0..N-1`), `a` (angle deg), `u` (`0..1`).
- `grid nx nz [dx=1 dz=1 centered=1] { ... }` or `grid nx ny nz [dx=1 dy=1 dz=1 centered=1] { ... }` — Regular 2D/3D array; binds `ix`, `iy`, `iz`, `i`.
- `for i N { ... }`, `for x a,b,c { ... }`, or `for x start..end[..step] { ... }` (inclusive range; e.g. `for x -2..2` or `for a 0..330..30`).
- `if cond { ... } else if cond2 { ... } else { ... }`
- `let var = expr`
- **Recursive `def`:** A `def` may invoke itself (with a termination `if depth > 0 { ... }`) up to depth 16 for branching trees, spirals, and fractals.
- `drop [max_dist=5] { ... }` — Raycasts child group onto underlying scene geometry so objects rest without floating.
- `drape M x y z w d [nx=18 nz=18 pin=none|top|corners|edges steps=50]` — Deterministic XPBD cloth simulation colliding against scene BVH.
- `scatter target_prefix [count=32 min_dist=0.1 slope_max=45 align=normal|up smin=0.8 smax=1.2 seed=1] { ... }` — Poisson-disk scattering on prior surfaces.
- `joint name px py pz ax ay az angle_expr { ... }` — Hierarchical kinematic pivot driven by time `t`.
- `timeline duration=6 fps=24 loop=1`
- `sky #hex [ambient] [fog] [studio=1]`, `sun #hex strength dx dy dz`, `light #hex x y z radius [power] [shadow=1]`, `camera ex ey ez tx ty tz [fov]`.
