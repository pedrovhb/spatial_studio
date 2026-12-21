# Spatial Studio `.studio` Language Specification

## Conventions & Units
- **Coordinate System:** Right-handed, **Y-up**, base unit **meters (`m`)**, angles in **degrees** (`sin`/`cos`/`tan` take degrees; explicit `sind`/`cosd`/`tand` and `sinr`/`cosr`/`tanr` are also available on both CPU and GPU).
- **Unit Suffixes:** Numeric literals accept `mm` (`0.001`), `cm` (`0.01`), `m` (`1.0`), `km` (`1000.0`), `ms` (`0.001`), `s` (`1.0`), `deg` (`1.0`), `rad` (`180/pi`).
- **Syntax Ergonomics:** Long statements can span multiple lines using trailing `\` line continuations or multiline parenthesized expressions `(...)` (inline `//` comments are stripped cleanly while preserving exact line numbers in diagnostics).
- **Top-Level Declarations:** Every file or `build(code)` payload consists of uniquely named top-level entries (redefining an existing entry of the same kind updates it; reusing a name across different kinds such as `def` and `scene` is rejected):
  - `const <name> = <expr>` (or top-level `let <name> = <expr>`) — Shared global numeric or `#hex` color constant visible inside `tex`, `mat`, `def`, and `scene`.
  - `fn <name>(p1, p2, ...) = <expr>` — Pure reusable helper function evaluated in `def`/`scene`/`tex` and inlined into WGSL inside `mat`.
  - `tex <name> [size | WxH | W H | width=W height=H] { ... }` — 2D vector/procedural canvas texture rasterized deterministically in `[0, 1]` UV space (dimensions `16..=1024`).
  - `image <name> "path" [crop=(u0,v0,u1,v1)] [linear=true|false] [max_size=N]` (or `tex <name> image("path") ...`) — External PNG/JPEG/RGBA image texture with optional normalized sub-rectangle crop, linear data flag (for normal/roughness/height maps bypassing sRGB decode), and content-addressed caching.
  - `mat <name> ...` — 1-line scalar PBR or multi-channel WGSL procedural shader block (with optional tangent-space `normal_map`, `matcap(...)`, `alpha_cut`, and GPU vertex deformation).
  - `def <name> [param=default ...] { ... }` — Reusable parametric 3D assembly (supports controlled recursion up to depth 16 for L-systems, fractals, and organic branching).
  - `scene <name> { ... }` — Full scene with lighting, sky/HDRI IBL, camera, timeline, and assemblies.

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

## 3. Multi-Channel PBR Materials (`mat`)

### One-Line Shorthand
```studio
mat brass #c99a44 rough=0.28 metal=0.92
mat clear_glass #e8f4f8 rough=0.06 trans=0.88 ior=1.52 coat=0.4
mat oak #6f482b #4e311c fbm(wx*6,wy*18,wz*6) rough=0.58 bump=0.012
```

### Multi-Channel Procedural Shader Block
Compiles directly to strictly type-checked WGSL inside `evalMaterial(...)` (with exact material name + line-number diagnostics and NaN-safe `pow()` clamping) and inherits top-level `const` values and `fn` functions:
```studio
mat weathered_bronze {
  let pat = smooth(0.42, 0.78, fbm(wx*7, wy*7, wz*7) * 0.5 + 0.5)
  let edge = smooth(0.15, 0.65, curv)
  let grime = 1 - ao
  let base = mix(mix(#5a432b, #3a6e63, pat * grime), #d2aa58, edge * 0.7)
  color = mix(base, hsv(0.52, 0.45, luma(base)), pat * 0.25)
  rough = saturate(0.28 + pat * 0.45 - edge * 0.15)
  metal = clamp(0.88 - pat * grime * 0.55, 0.1, 0.95)
  bump = fbm(wx*18, wy*18, wz*18) * 0.4
}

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

- **Surface Channels:** `color`, `rough`, `metal`, `emit` (accepts either scalar intensity multiplying `color`, or an explicit RGB/color expression such as `emit = #38d6ff * (0.5 + 0.5 * sin(t * 180))`), `emit_color` (explicit vec3/color emission), `alpha`, `alpha_cut` (alpha-test discard threshold `0..1`, evaluated in both main PBR and sun/local shadow passes with automatic backface normal flip for thin cards), `coat`, `coat_rough`, `trans`, `ior` (clamped `1.0..=2.6`), `sss`, `bump`, `bump_scale`, `normal_map` (OpenGL `+Y up` tangent-space normal vector sampled from a `linear=true` image), `normal_strength` (`0..=4.0`), `ao_mul`.
- **GPU Vertex Deformation Channels:** `deform = vec3(dx, dy, dz)` and/or scalar components `deform_x`, `deform_y`, `deform_z` displace vertices in world space on the GPU with zero CPU remeshing, automatic tangent-plane normal recomputation, and matching deformed sun/local shadows (great for waving flags, breathing gills, swaying kelp, or water waves; texture `sample()` is disallowed inside vertex `deform`).
- **Built-in Variables:** `x, y, z` (local), `wx, wy, wz` (world), `nx, ny, nz` (world normal), `u, v` (UV), `ao` (baked vertex AO), `curv` (baked vertex curvature), `t` (animation time in seconds), `pi`, `tau`.
- **Field Swizzles:** `.x`, `.y`, `.z`, `.r`, `.g`, `.b`, `.dist`, `.edge`, `.cell` work on any `vec3` expression (e.g. `sample(tex, u, v).r`, `normalize(vec3(nx, ny, nz)).y`, `voronoi(wx, wy, wz).edge`).
- **Built-in Functions:**
  - Procedural / Texture: `noise(x,y,z)`, `fbm(x,y,z)`, `ridged(x,y,z)`, `voronoi(x,y,z)`, `voronoi_edge(x,y,z)`, `voronoi_cell(x,y,z)`, `brick(u,v,mortar)`, `weave(u,v)`, `sample(texName, u, v)` (wrapped UV RGB), `sample_alpha(texName, u, v)` (wrapped UV alpha), `sample_clamp(texName, u, v)` (edge-clamped RGB for decals/charts/cutouts without edge bleed), `sample_alpha_clamp(texName, u, v)` (edge-clamped alpha), `matcap(texName [, radius=0.47])` (camera view-space normal MatCap sphere lookup).
  - Color & Vector: `rgb(r,g,b)`, `vec3(x,y,z)`, `hsv(h,s,v)`, `luma(c)`, `dot(a,b)`, `cross(a,b)`, `normalize(v)`, `length(v)`, `ramp(t, c0, c1, ...)`
  - Math & Shaping: `mix`/`lerp(a,b,t)`, `remap(x,a,b,c,d)`, `step(edge,x)`, `smooth(lo,hi,x)`, `smoother(lo,hi,x)`, `clamp(x,lo,hi)`, `saturate(x)`, `choose(cond,a,b)`, `hypot(a,b)`, `hypot3(a,b,c)`, `mod(a,b)`, `sin/cos/tan` (degrees), `sind/cosd/tand` (explicit degrees), `sinr/cosr/tanr` (explicit radians), `atan2/sqrt/abs/pow/min/max/fract/floor/ceil/round/exp/ln/log/sign/rand` (plus `asin/acos/atan` on CPU).

---

## 4. Geometry Primitives, Organic Modeling & Simulation

### Hard-Surface, Parametric & Image-Driven Primitives
All geometry statements accept an optional `bounds=0` flag to exclude backdrop/sky/ocean geometry from auto-framing and `world.bounds`.
- `box M x y z w h d [bevel=0.01 bevel_segs=3 rx= ry= rz= s= bounds=0]`
- `cyl M x y z r h [top_r] [bevel=0.005 n=24]`
- `disc M x y z r [inner_r=0] [h=0.004] [n=48]` — Solid circular disc or flat annulus (washer/dial face) with clean radial `[0,1]` planar UVs for circular `tex` decals.
- `band M x y z r h [thickness=0.01] [n=48] [start=0] [span=360]` — Hollow cylindrical collar, rim, or partial arc wall (`start`/`span` in degrees).
- `ball M x y z r` or `ball M x y z rx ry rz [n=24]`
- `ring M x y z major minor [n=36]`
- `rod M ax ay az bx by bz r [r2]` / `beam M ax ay az bx by bz w [d]`
- `lathe M r0,y0 r1,y1 ... [n=36 sharp=50]`
- `extrude M depth x0,y0 x1,y1 ... [bevel=0 twist=0 top=1]`
- `tube M r x0,y0,z0[:r0] x1,y1,z1[:r1] ... [aspect=1.0] [roll=0] [n=12]` — Smooth Catmull-Rom tubular spline; optional per-point `:r_i` suffix smoothly tapers radius, `aspect` flattens the cross-section into an ellipse (ideal for leaf blades, ribbons, straps, kelp), and `roll` twists the cross-section in degrees.
- `sweep M count r_expr x_expr y_expr z_expr [n=12]` (parameter `u` in `0..1`)
- `loft M px0,py0 ... : x0,y0,z0 ... [twist=0 top=1]`
- `surface M nu nv x_expr y_expr z_expr [thickness=0] [back_mat=M2] [flip=0|1]` (parameters `u, v` in `0..1`; `flip=1` reverses triangle winding and normals; `thickness > 0` creates a watertight solid shell with true outer-perimeter rims only, and optional `back_mat` assigns a second material to the offset underside surface)
- `catenary M r ax ay az bx by bz sag [segs=20]`
- `branch M height base_r [x y z] [depth=4 spread=36 seed=1]`
- `decal M x y z w h [rx= ry= rz=]`
- `relief_mesh M tex [x y z] w h depth [res=144] [circle=0|1] [base=0.018] [smooth=1]` — Watertight 3D bas-relief heightfield mesh displaced directly from grayscale texture luminance, with optional Shirley-Chiu circular medallion mapping (`circle=1`), backing plinth (`base`), and Laplacian smoothing passes (`smooth`).
- `cutout_mesh M tex [x y z] w h thick [res=224] [bevel=0.55] [sculpt=0.35] [alpha_cut=0.5]` — Converts an RGBA silhouette/openwork texture (e.g. wrought-iron grilles, fretwork, carved brackets) into a true thick, watertight, smoothly contoured 3D mesh with real perpendicular side walls, rounded SDF edge bevels (`bevel`), and optional luminance relief sculpting (`sculpt`).

### Organic Sculpting, Subdivision & Booleans
- **SDF Smooth CSG + Surface Nets (supports `let`, `for`, `if`/`else if`/`else` inside blocks):**
  `sdf M [res=44] [tx ty tz] { smin 0.08 { ball ...; capsule ... }; sdiff 0.02 { cyl ...; for a 0..330..30 { ... } }; mirror x { ... }; displace fbm 4 0.02 [seed=7] { ... }; round 0.02 { ... }; onion 0.01 { ... } }`
  Primitives: `ball x y z r`, `box x y z w h d [round]`, `cyl x y z r h`, `cone x y z r_bot r_top h`, `capsule ax ay az bx by bz r`, `torus`/`ring x y z R r`.
- **Catmull-Clark Subdivision Surfaces & Lofted Cages:**
  - `subd M [levels=2 sharp=70 mirror=x|y|z] { v x y z; ...; f i0 i1 i2 i3; ...; crease a b 2.5 }` — Optional `mirror=x|y|z` mirrors a half-cage and welds symmetry-plane vertices cleanly before subdivision.
  - `subd_loft M [levels=2 sharp=70 closed=0 cap=1 mirror=x|y|z crease_cols=i0,i1 crease_weight=2.0 thickness=0 back_mat=M2] { ring [z=...] [y=...] [x=...] [crease=...] x0,y0 x1,y1 ...; ... }` — Connects consecutive cross-section rings (2D plane coordinates with `z=`/`y=`/`x=` or full 3D `x,y,z` tuples; supports `let`/`for`/`if` inside the block) into a quad cage with optional end caps, cross-sectional ring creases (`crease=`), mirror-aware longitudinal column creases (`crease_cols=` + `crease_weight=`), seam-free `mirror=x|y|z` symmetry, and optional thickened dual-material shells (`thickness=` + `back_mat=`).
- **Mesh Operators:**
  `shell thickness { ... }`, `warp X Y Z [n=3] { ... }`, `union { ... }`, `diff { ... }`, `intersect { ... }`, `hull { ... }`.

### Spatial Combinators, Control Flow, Physics & 4D Kinematics
- `at x y z [rx= ry= rz= s= sx= sy= sz= bounds=0] { ... }` — Local transform scope.
- `group name [x y z] [rx= ry= rz= s= sx= sy= sz= bounds=0] { ... }` — Named instance path segment (for `query`, `view(path=...)`, and `scatter`).
- `paint M { ... }` or `paint old -> new [old2 -> new2 ...] { ... }` — Blanket material override or targeted per-material remapping (preserving all unmapped materials).
- `mirror [x|y|z|xy|xz|yz] [keep=1] { ... }` — Exact winding-preserving reflection across axis plane(s) with cached reflected meshes.
- `radial N [r=0 start=0 span=360 axis=y face=1] { ... }` — Places `N` copies radially; binds `i` (`0..N-1`), `a` (angle deg), `u` (`0..1`).
- `grid nx nz [dx=1 dz=1 centered=1] { ... }` or `grid nx ny nz [dx=1 dy=1 dz=1 centered=1] { ... }` — Regular 2D/3D array; binds `ix`, `iy`, `iz`, `i`.
- `for i N { ... }`, `for x a, b, c { ... }`, or `for x start..end[..step] { ... }` (inclusive range; e.g. `for x -2..2` or `for a 0..330..30`, whitespace-tolerant).
- `if cond { ... } else if cond2 { ... } else { ... }` (whitespace-tolerant expressions).
- `let var = expr`
- **Recursive `def`:** A `def` may invoke itself (with a termination `if depth > 0 { ... }`) up to depth 16 for branching trees, spirals, and fractals.
- `drop [max_dist=5] { ... }` — Raycasts child group onto underlying scene geometry so objects rest without floating.
- `drape M x y z w d [nx=18 nz=18 pin=none|top|corners|edges steps=50]` — Deterministic XPBD cloth simulation colliding against scene BVH.
- `scatter target_prefix [count=32 min_dist=0.1 slope_max=45 align=normal|up smin=0.8 smax=1.2 seed=1 exclude=p1,p2 exclude_pad=0.05 avoid_occluded=1] { ... }` — Poisson-disk scattering on prior surfaces with optional path/glob AABB exclusion (`exclude=` + `exclude_pad=`), upward sky-visibility occlusion rejection (`avoid_occluded=1`), and automatic content-addressed caching across animated `time` frames.
- `joint name px py pz ax ay az angle_expr [local=1] { ... }` — Hierarchical kinematic pivot driven by time `t`. Default (`local=0`) rotates world-authored children around `(px, py, pz)` (`T(p) * R * T(-p)`); `local=1` places local-origin children directly at `(px, py, pz)` and rotates them there (`T(p) * R`).
- `timeline duration=6 fps=24 loop=1`
- **Sky, HDRI IBL & Lighting:**
  - Shorthand: `sky #hex [ambient] [fog] [studio=1] [hdri="env.hdr" | envmap="env.hdr"] [env_exposure=1.0] [env_rot=0] [env_bg=1]`
  - Block form (supports Radiance `.hdr` and LDR equirectangular environment maps with 7-mip CPU-prefiltered diffuse/specular IBL + optional skybox):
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
  - `sun #hex strength dx dy dz`, `light #hex x y z radius [power] [shadow=1]`, `camera ex ey ez tx ty tz [fov]`.

---

## 5. Inspection, Section Cuts & Path Queries (`view`, `query`)

- **Bidirectional Section Cuts (`view(cuts=...)`):** Clips both raster rendering and `query(pick=...)` raycasts, applying clean matte architectural pochè shading to exposed interior backfaces so sliced solids remain readable. Supports:
  - Signed strings: `cuts=["+x=0.0", "-z=-0.5"]` or `cuts=["x>0.0", "z<-0.5"]` (`+axis`/`>` clips above the plane; `-axis`/`<` clips below the plane).
  - Signed dict: `cuts={"+x": 0.0, "-z": -0.5}` or `cuts={"min": [-1e6, -1e6, -0.5], "max": [0.0, 1e6, 1e6]}`.
  - Clear/reset: `cuts=[]` or `cuts="reset"`.
  - Legacy upper-bound triple: `cuts=[x_max, y_max, z_max]`.
- **Path Queries (`query(path=...)` / `view(path=...)`):** Supports exact prefixes (`"hull/cockpit"`), single-segment globs (`"panel/*"`), recursive globs (`"**/knob"`), and bare segment names (`"cockpit"`). Compile errors include enclosing definition name and 1-based line numbers.
