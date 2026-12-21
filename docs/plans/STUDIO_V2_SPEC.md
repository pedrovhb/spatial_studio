# Spatial Studio v2 DSL & Compiler Specification

**Status:** Engineering Specification (Clean-Sheet v2)  
**Target Codebase:** `spatial_studio` (Rust workspace: `studio-lang`, `studio-geom`, `studio-ir`, `studio-render`, `studio-pathtrace`, `studio-export`, `studio-canvas2d`, `studio-cli`, `studio-py`, plus `python/spatial_studio/`)  
**Synthesis Inputs:** Real crate architecture audit + Co-Scientist `run-5` formal synthesis (`cosci/run-5/summary.md`, Ideas #1, #2, #3, #26, #27)  

---

## 0. Executive Invariants & Architectural Constraints

Every feature in `.studio` v2 must uphold six non-negotiable engineering invariants verified against the current Rust workspace (`Cargo.toml`: `glam 0.29`, `wgpu 24.0`, `blake3 1.5`, `rayon 1.10`, `bytemuck 1.21`, `serde 1.0`):

1. **Pure-Rust, Zero Native C/C++ Dependencies:** All geometry, BVH queries, compile-time spatial verification, material layering, and shader lowering execute in pure Rust.
2. **Bit-Deterministic & Content-Addressed:** Every cache key (`mesh_cache`, `scatter_cache`, `ast_cache`, `bvh_cache`, `verify_cache`) uses deterministic content hashes (`blake3`) over canonicalized values—explicitly removing existing non-deterministic `Arc::as_ptr(&inst.mesh) as usize` keys in `crates/studio-ir/src/compiler.rs:1149` (`mirror`) and `compiler.rs:1987` (`scatter`), and replacing wall-clock budgets with deterministic visit-count caps.
3. **Sub-Second Incremental Compilation:** Editing a literal material parameter or light rig must not re-polygonize meshes or recompile WGSL pipelines (`CompiledWorld::shader_hash()` separates shader topology from uniform parameter buffers).
4. **NaN-Safe WGSL Everywhere:** `studio-lang/src/wgsl.rs` must guard division (`BinOp::Div`), modulo (`BinOp::Rem`), `normalize`, `pow`, `sqrt`, and `log` against zero/negative/NaN inputs at expression emission—rather than relying on `studio.wgsl`'s `c == c` check which compilers may elide under fast-math.
5. **True Dual-Backend Parity (`studio-render` + `studio-pathtrace`):** Both WebGPU raster PBR and compute path tracing must execute identical material graphs, vertex attributes (`ao`, `curv`, `local_pos`), HDRI environment maps, section `cuts`, attenuation constants, intrinsic AOVs, and stylized `response` modes.
6. **Standalone Procedural Value + Clean Export Parity:** Zero mandatory image generation; clean glTF 2.0 (`.glb`) and OpenUSD (`.usda`) export preserving rigid hierarchy, joints, PBR layers, and rig lights.

---

## 1. Design Philosophy & Clean-Sheet Breaking Changes (v1 -> v2)

### Why Clean-Sheet v2?
Spatial Studio v1 (`docs/LANGUAGE.md`) is an imperative emit-on-call scene language: every primitive or `def` call immediately mutates the flat world instance list using global coordinates (`box mat x y z w h d`), with ad-hoc post-hoc fixes (`drop`, `scatter`, `query measure`). For multimodal agents and procedural engineers, this creates three systemic failure modes:
- **Coordinate Drift & Hallucinated Contact:** Agents must mentally integrate cumulative bounding boxes across nested transforms; a 15 mm height tweak cascades into floating or interpenetrating descendants.
- **Opaque Assembly & Shading Failures:** `CompiledWorld` flattens all geometry into `Vec<InstanceIr>` with no compile-time contact verification, no material inheritance/layering, and a `studio-pathtrace` backend that ignores procedural `evalMaterial` WGSL entirely.
- **Edit-Loop Friction:** Tweaking a single material constant hashes into `MaterialIr::wgsl_body` and triggers full WebGPU pipeline recompilation; tweaking lighting requires manual coordinate + power guesses calibrated to an undocumented windowed attenuation curve.

### v1 -> v2 Breaking Changes Summary

| Area | v1 Behavior (Actual Codebase) | v2 Clean-Sheet Design | Engineering Rationale |
| :--- | :--- | :--- | :--- |
| **Binding vs. Emission** | `def`/primitives emit immediately on call; `let` only binds scalar/string `Value` (`studio-lang/src/expr.rs:6`). | `let x = ...` is a **pure value binding** (scalars, vectors, ports, **un-emitted `Part`/`Assembly` values**). Scene emission is explicit via `place`, `attach`, `span`, `seat` (or bare `emit` shorthand inside `def` blocks). | Eliminates double-emission bugs, enables inspecting a part's `port`s/bounds before placing it, and makes reuse side-effect-free. |
| **Spatial Composition** | Absolute `x y z` coordinates + `at x y z { ... }` + single-ray `drop`. | Canonical 6-DOF `port` frames + proper-rotation opposing-normal `attach`, two-port `span`, local-BVH `project`, and directional mesh-to-mesh `seat` sweep. | Replaces brittle global arithmetic with local rigid-frame invariants; prevents gaps, inversions, and cascading edits. |
| **Coordinate & Scale Semantics** | `parent * local` propagates non-uniform `sx/sy/sz` into all children (`compiler.rs:1062`), shearing rotated descendants. | `attach` isolates rigid SE(3) frames by default (`inherit_scale=0`), transporting port normals via `normalize(A^{-T} n_l)`. | Eliminates unintended skew/shear on attached accessories, hardware, and limbs. |
| **Kinematics (`joint`)** | `joint` bakes `parent * rot` at compile time (`compiler.rs:1346`) and discards kinematic parentage. | First-class `TransformNode` DAG in `CompiledWorld`; **lexical attributes (`paint`, `group`, `bounds=0`) are decoupled from kinematic parentage**. | Fixes Idea #1's distal-port `joint` lexical-reparenting bug and enables true glTF/USD hierarchy + keyframe export. |
| **Compile-Time Verification** | None at compile time; `SpaceIndex::measure` does 5-ray support + naive center-ray overlap (`query.rs:120-210`). | Deterministic pure-Rust BVH verifier (`studio-ir::verify`) run automatically on `build`/`add`/`edit`, emitting structured JSON + auto-suggested `view(cuts=...)`. | Catches interpenetrations, inside-solid entrapments, and floating parts before the agent even inspects pixels. |
| **Material Authoring** | Flat `mat name { ... }` blocks; no inheritance or layers; literal edits invalidate `shader_hash()`. | Composable `mat` with `base`, `extends`, ordered `layer` stack, coupled `grime`/`wear`/`dust` shorthands, per-mesh area-weighted `edge`/`cavity` quantiles, and split uniform buffer (`GpuMatParams`). | Prevents shader-recompilation stalls, eliminates per-mesh curvature/AO hand-tuning, and enforces physical layer coupling. |
| **Lighting Authoring** | Raw world-space `sun` + `light #hex x y z r power` with mismatched attenuation (`0.15` raster vs `0.18` pathtrace). | Declarative subject-relative `rig` (`subject`, `frame=camera|world`, spherical `azimuth`/`elev`/`dist`, distance-compensated `ev` + `ratio`, sphere-swept `auto_clear`), unified attenuation `0.15`. | Guarantees consistent exposure and framing across arbitrary object scales and prevents lights clipping into walls or subjects. |
| **Inspection & Stylization** | `RenderMode` 0..8 (`Lit`, `Clay`, `Wire`, `Gbuf*`), no lighting-decomposition AOVs, no stylized shading. | Unified `view(pass=albedo|normal|direct|shadow|indirect|final)` + demodulated primary-hit `response` (`pbr`, `toon`, `cel`, `hatch`, `stipple`, `posterize`, `ink`) across both raster and pathtrace. | Enables surgical agent debugging (albedo vs. direct vs. shadow vs. GI) and non-photorealistic looks without breaking PBR energy conservation. |
| **Pointer-Based Caches** | `mirror` and `scatter` hash `Arc::as_ptr(&inst.mesh)` (`compiler.rs:1149, 1987`). | Every `Mesh` carries an immutable `content_hash: [u8; 32]` (`blake3`), used for all cache keys. | Guarantees cross-run, cross-thread determinism. |

---

## 2. Wave 1 — Spatial Composition & Compile-Time Verification

Wave 1 sits cleanly in the front-end ahead of `studio-render` / `studio-pathtrace`, extending `studio-lang`, `studio-geom`, and `studio-ir`.

### 2.1 `.studio` v2 Grammar (Wave 1 Core)

Retaining Spatial Studio's clean, low-token indentation/brace syntax (`crates/studio-lang/src/parser.rs`), Wave 1 introduces typed value bindings, port declarations, and explicit spatial emission operators:

```ebnf
program       ::= top_stmt*
top_stmt      ::= let_decl | fn_decl | mat_decl | tex_decl | image_decl
                | def_decl | scene_decl | rig_decl | response_decl

def_decl      ::= "def" IDENT param_list? "{" body_stmt* "}"
scene_decl    ::= "scene" IDENT "{" body_stmt* "}"

body_stmt     ::= let_bind
                | emit_stmt
                | port_decl
                | group_stmt
                | joint_stmt
                | paint_stmt
                | mirror_stmt
                | radial_stmt | grid_stmt | for_stmt | if_stmt
                | scatter_stmt | drape_stmt
                | camera_stmt | sky_stmt | sun_stmt | light_stmt | rig_use | timeline_stmt
                | verify_stmt

(* Pure value binding — NEVER emits into the scene *)
let_bind      ::= "let" IDENT "=" value_expr

value_expr    ::= expr                           (* scalar / color / vec3 *)
                | shape_expr                     (* un-emitted Part value *)
                | def_call                       (* un-emitted Assembly value *)
                | port_ref                       (* 6-DOF Frame value *)
                | project_expr                   (* Frame projected onto target BVH *)

(* Explicit scene emission — returns a PlacedHandle usable as a port/target base *)
emit_stmt     ::= ("let" IDENT "=")? place_stmt
                | ("let" IDENT "=")? attach_stmt
                | ("let" IDENT "=")? span_stmt
                | ("let" IDENT "=")? seat_stmt

place_stmt    ::= "place" part_ref pos_rot_scale? emit_opts?
attach_stmt   ::= "attach" part_ref ("." IDENT)? "to" port_ref attach_opts?
span_stmt     ::= "span" part_ref "from" port_ref "to" port_ref span_opts?
seat_stmt     ::= "seat" part_ref "on" target_sel seat_opts?

(* Custom 6-DOF port declaration inside `def` or `group` *)
port_decl     ::= "port" IDENT "=" port_ref
                | "port" IDENT "at" vec3 "n" vec3 ("t" vec3)?
                | "port" IDENT "on" IDENT "dir" vec3   (* BVH surface-projected port *)

project_expr  ::= "project" "(" vec3 "," "on=" target_sel ("," "dir=" vec3)? ("," "max=" expr)? ")"

port_ref      ::= IDENT ("/" IDENT)* "." IDENT   (* e.g., table.top, arm/elbow/hand.tip *)
target_sel    ::= IDENT ("/" IDENT)* | "scene"   (* placed handle, group path, or prior scene *)

attach_opts   ::= ( "gap=" expr | "offset=" vec3 | "twist=" expr
                  | "align=" ("oppose"|"coalign")
                  | "inherit_scale=" ("0"|"1")
                  | "overlap=" ("disallow"|"ok") | "bounds=" ("0"|"1") )*

span_opts     ::= ( "axis=" ("y"|"z"|"x") | "scale=" ("axial"|"uniform"|"none")
                  | "pad_a=" expr | "pad_b=" expr | "roll=" expr | "overlap=" ("disallow"|"ok") )*

seat_opts     ::= ( "dir=" vec3 | "align=" ("none"|"normal") | "max_tilt=" expr
                  | "clear=" expr | "sink=" expr | "max_dist=" expr
                  | "overlap=" ("disallow"|"ok") | "bounds=" ("0"|"1") )*

verify_stmt   ::= "verify" ( "tol=" expr | "float_tol=" expr | "mode=" ("strict"|"warn"|"off") )*
```

**Expression & Value Extensions (`studio-lang/src/expr.rs`):**
Extend `Value` from `{ Num(f64), Str(String) }` to:
```rust
pub enum Value {
    Num(f64),
    Str(String),
    Vec3(glam::Vec3),
    Frame(PortFrame),       // { origin: Vec3, tangent: Vec3, bitangent: Vec3, normal: Vec3, source_node: Option<NodeId> }
    Part(PartValue),        // un-emitted geometry + local ports + local bounds + solid provenance
    Placed(PlacedHandle),   // emitted scene handle: { path: String, node_id: NodeId, world_xform: Mat4, ports: BTreeMap<String, PortFrame> }
}
```
Allow reading `.min_x`, `.max_x`, `.min_y`, `.max_y`, `.min_z`, `.max_z`, `.size_x`, `.size_y`, `.size_z`, `.center` on any `Part` or `Placed` value, and `.p`, `.n`, `.t`, `.b` on any `Frame` value.

---

### 2.2 `let` vs. Scene Emission Semantics

- **`let a = cyl brass r=0.05 h=0.4`** constructs a `PartValue` in local space (mesh cached via `blake3`, ports computed lazily or analytically), **without adding any `InstanceIr` to `CompiledWorld`**.
- **`let h = place a 0 0 0`** (or bare `place a ...`) instantiates `a` into the scene under the current lexical scope (`group` prefix, `paint` remap stack, `bounds` flag) and current kinematic transform node, returning a `PlacedHandle` `h` whose `.ports` are resolved into world/parent coordinates and linked to `h.node_id`.
- **Un-emitted `def` return semantics:** Calling `let leg = ChairLeg(h=0.45)` runs `ChairLeg`'s body in an isolated `PartBuilder` collector (accumulating local sub-instances, local `joint` nodes, and declared `port`s) and returns an immutable `PartValue`—zero scene side effects until `place`/`attach`/`span`/`seat` emits it.
- **Shorthand ergonomics inside `def` / `scene`:** Inside `def` or `scene`, `place` may be omitted only for explicit spatial verbs (`attach`, `span`, `seat`), whereas bare shape expressions without `let` or `place` are a compile error in v2 (`"unplaced geometry expression; use 'place', 'attach', 'seat', 'span', or bind with 'let'"`). This single rule eliminates the #1 agent bug observed in v1 (accidentally emitting template geometry at the world origin while trying to define a reusable component).

---

### 2.3 Canonical 6-DOF `port` Frames

Every `PartValue` and `PlacedHandle` exposes a map of right-handed orthonormal 6-DOF frames:
$$F = (\mathbf{p}, \mathbf{t}, \mathbf{b}, \mathbf{n}), \qquad \|\mathbf{t}\| = \|\mathbf{b}\| = \|\mathbf{n}\| = 1, \quad \mathbf{t} \times \mathbf{b} = \mathbf{n}, \quad \det([\mathbf{t}\ \mathbf{b}\ \mathbf{n}]) = +1$$
where $\mathbf{p} \in \mathbb{R}^3$ is the anchor origin, $\mathbf{n}$ is the **outward contact normal** pointing away from the solid, $\mathbf{t}$ is the primary tangent (roll reference), and $\mathbf{b} = \mathbf{n} \times \mathbf{t}$? Careful! Check handedness:
$$\mathbf{t} \times \mathbf{b} = \mathbf{n} \iff \mathbf{b} = \mathbf{n} \times \mathbf{t}$$
Verify with standard basis $(\mathbf{t}, \mathbf{b}, \mathbf{n}) = (\mathbf{e}_x, \mathbf{e}_y, \mathbf{e}_z)$: $\mathbf{e}_x \times \mathbf{e}_y = \mathbf{e}_z$ and $\mathbf{e}_z \times \mathbf{e}_x = \mathbf{e}_y$. Exact right-handed basis!

#### Canonical 7-Port Table (Local Right-Handed Frame)
Every shape/assembly automatically provides the 7 canonical ports (with origin $\mathbf{p}$ on the surface/extremum unless overridden):

| Port | Outward Normal $\mathbf{n}$ | Tangent $\mathbf{t}$ | Bitangent $\mathbf{b} = \mathbf{n} \times \mathbf{t}$ | $\det([\mathbf{t}\ \mathbf{b}\ \mathbf{n}])$ |
| :--- | :---: | :---: | :---: | :---: |
| `top` | $(0, +1, 0)$ | $(+1, 0, 0)$ | $(0, 0, -1)$ | $+1$ |
| `bottom` | $(0, -1, 0)$ | $(+1, 0, 0)$ | $(0, 0, +1)$ | $+1$ |
| `front` | $(0, 0, +1)$ | $(+1, 0, 0)$ | $(0, +1, 0)$ | $+1$ |
| `back` | $(0, 0, -1)$ | $(-1, 0, 0)$ | $(0, +1, 0)$ | $+1$ |
| `right` | $(+1, 0, 0)$ | $(0, 0, -1)$ | $(0, +1, 0)$ | $+1$ |
| `left` | $(-1, 0, 0)$ | $(0, 0, +1)$ | $(0, +1, 0)$ | $+1$ |
| `center` | $(0, +1, 0)$ | $(+1, 0, 0)$ | $(0, 0, -1)$ | $+1$ |

*(Verify every row: `top`: $(1,0,0)\times(0,0,-1) = (0,+1,0)$; `bottom`: $(1,0,0)\times(0,0,1)=(0,-1,0)$; `front`: $(1,0,0)\times(0,1,0)=(0,0,1)$; `back`: $(-1,0,0)\times(0,1,0)=(0,0,-1)$; `right`: $(0,0,-1)\times(0,1,0)=(1,0,0)$; `left`: $(0,0,1)\times(0,1,0)=(-1,0,0)$. All $\det = +1$.)*

#### Analytic vs. Realized-Mesh/BVH Port Extraction
1. **Analytic Primitives (`box`, `ball`, `cyl`, `ring`, `disc`, `band`, `rod`, `beam`, `decal`, `extrude`):**
   - Computed in $O(1)$ without BVH traversal.
   - `box(w, h, d)`: 7 canonical ports at exact face centers $(\pm w/2, 0, 0)$, $(0, \pm h/2, 0)$, $(0, 0, \pm d/2)$.
   - `cyl(r, h, top_r)` / `rod` / `beam`: `top` at $(0, +h/2, 0)$, `bottom` at $(0, -h/2, 0)$, `side_0..3` / `front/back/left/right` at mid-height radial surface $(\frac{r + r_{top}}{2})$ with exact sloped cone normal when $r_{top} \ne r$.
   - `ring(R, r)`: `top/bottom` at $(0, \pm r, 0)$ (bounding plane) plus `rim_outer` at $(R+r, 0, 0)$, `rim_inner` at $(R-r, 0, 0, \mathbf{n}=(-1,0,0))$, `center` at $(0,0,0)$.
   - `tube` / `sweep` / `loft` / `catenary`: additional analytic `start` ($\mathbf{p}_0, \mathbf{n} = -\hat{\mathbf{T}}_0$) and `end` ($\mathbf{p}_1, \mathbf{n} = +\hat{\mathbf{T}}_1$) ports from curve endpoint tangents and RMF frames.
   - `branch`: `root` at $(0,0,0, \mathbf{n}=(0,-1,0))$ and `crown` at top AABB apex.
2. **Realized-Mesh / BVH Primitives (`sdf`, `subd`, `subd_loft`, `relief_mesh`, `cutout_mesh`, `lathe`, `surface`, `union`/`diff`/`intersect`/`hull`, `warp`, `shell`):**
   - For the 6 directional ports (`top`, `bottom`, `front`, `back`, `left`, `right`) with canonical direction $\mathbf{d}$:
     - First cast an inward ray against the mesh's local `Bvh` from $\mathbf{p}_{ext} = \mathbf{c}_{aabb} + (h_{\mathbf{d}} + 0.05\,\text{diag})\,\mathbf{d}$ along $-\mathbf{d}$, where $h_{\mathbf{d}}$ is the AABB half-extent along $\mathbf{d}$.
     - If the centerline ray hits the mesh (e.g., convex/solid `sdf`, `subd_loft`, `relief_mesh`, `lathe`), set $\mathbf{p} = \text{hit.point}$ and $\mathbf{n} = \text{face\_normal\_aligned}(\text{hit.normal}, \mathbf{d})$ (optional `port ... snap=axis` keeps canonical $\mathbf{n} = \mathbf{d}$ while snapping $\mathbf{p}$ to the surface; default canonical ports keep exact surface $\mathbf{p}$ and canonical $\mathbf{d}$ so `attach cup.bottom to table.top` stays level unless `surface_port` / `project` is requested!).
     - If the centerline ray misses (e.g., hollow arch, donut `cutout_mesh`, C-shaped `sdf`), fall back to the exact extremal vertex support point $\arg\max_{v \in V} (v \cdot \mathbf{d})$ (mean of vertices within $10^{-4}\text{diag}$ of max) with canonical $\mathbf{n} = \mathbf{d}$, and mark `port.snap_kind = ExtremalVertex`.
   - `relief_mesh`: adds `face` (front embossed surface at centerline ray hit) and `back` (flat backing plane at $z = -\text{base}$).
   - `cutout_mesh`: adds `front`/`back` (at $\pm \text{thick}/2$ projected onto the opaque alpha silhouette centroid so hollow silhouettes never anchor in empty air!) and `bottom` (lowest opaque silhouette contact foot).
3. **Custom Ports on `def`:**
   - Explicit frame: `port grip at 0 0.12 0.04 n 0 0 1 t 1 0 0` (compiler orthonormalizes $\mathbf{t}$ via Gram–Schmidt against $\mathbf{n}$ and sets $\mathbf{b} = \mathbf{n} \times \mathbf{t}$; rejects $\|\mathbf{n}\| < 10^{-6}$).
   - Alias to internal part port: `port tip = blade.top` (automatically composes `blade`'s local transform and preserves `blade`'s kinematic `joint` chain if `blade` lives inside a `joint`!).
   - Surface-projected port inside `def`: `port socket on hull dir 1 0 0` (casts inward ray onto `hull`'s local BVH and adopts the true surface normal $\mathbf{n}_{surf}$).

---

### 2.4 Rigid `attach` Algebra, Scale Isolation, Affine Normal Transport & Odd-Parity `mirror`

#### Opposing-Normal Proper-Rotation `attach`
Given parent port $F_p = (\mathbf{p}_p, \mathbf{t}_p, \mathbf{b}_p, \mathbf{n}_p)$ in world space and child port $F_c = (\mathbf{p}_c, \mathbf{t}_c, \mathbf{b}_c, \mathbf{n}_c)$ in child local space:

1. **Target Basis Construction (`align=oppose`, default):**
   We want the child's outward port normal $\mathbf{n}_c$ to oppose the parent's outward normal $\mathbf{n}_p$ ($\mathbf{R}\mathbf{n}_c = -\mathbf{n}_p$), while remaining a **proper rotation** ($\det(\mathbf{R}) = +1$, zero reflection/winding flip!). Negating **two** parent axes preserves right-handedness:
   $$Q_{target} = \begin{bmatrix} -\mathbf{t}_p & +\mathbf{b}_p & -\mathbf{n}_p \end{bmatrix}, \qquad \det(Q_{target}) = (-1)(+1)(-1)\det([\mathbf{t}_p\ \mathbf{b}_p\ \mathbf{n}_p]) = +1$$
   *(For `align=coalign`, e.g. nesting or coaxial stacking with identical outward direction: $Q_{target} = [\mathbf{t}_p\ \mathbf{b}_p\ \mathbf{n}_p]$, $\det = +1$.)*
2. **Twist & Rigid Rotation:**
   With optional `twist = θ` (degrees, right-handed around $\mathbf{n}_p$):
   $$Q_c = \begin{bmatrix} \mathbf{t}_c & \mathbf{b}_c & \mathbf{n}_c \end{bmatrix}, \qquad \mathbf{R} = \mathbf{R}_{\text{axis}}(\mathbf{n}_p, \theta)\cdot Q_{target} \cdot Q_c^\top \in SO(3)$$
   Since $Q_{target}, Q_c \in SO(3)$ and $\mathbf{R}_{\text{axis}} \in SO(3)$, $\det(\mathbf{R}) = +1$ identically.
3. **Translation with `gap` and Local-Frame `offset = (ox, oy, oz)`:**
   $$\mathbf{t}_{world} = \mathbf{p}_p + \text{gap}\,\mathbf{n}_p + o_x \mathbf{t}_p + o_y \mathbf{b}_p + o_z \mathbf{n}_p - \mathbf{R}\mathbf{p}_c$$
   The resulting child placement transform is the pure rigid SE(3) matrix:
   $$M_{child} = \begin{bmatrix} \mathbf{R} & \mathbf{t}_{world} \\ \mathbf{0}^\top & 1 \end{bmatrix}$$
   *(If `attach` specifies explicit `s=`/`sx=`/`sy=`/`sz=` on the child itself, child local scaling $S_c$ is applied before port extraction so $F_c$ is already transported through $S_c$, preserving exact contact at $\mathbf{p}_p$.)*

#### Scale Isolation & Affine-Invariant Normal Transport
When a parent part or `group` carries a general invertible affine matrix $M_p = \begin{bmatrix} A & \mathbf{d} \\ \mathbf{0}^\top & 1 \end{bmatrix}$ (possibly with non-uniform scale `sx != sy != sz` or shear):
- **Port Transport:** A local port $(\mathbf{p}_l, \mathbf{t}_l, \mathbf{b}_l, \mathbf{n}_l)$ is transported into world space using the inverse-transpose normal matrix $N = (A^{-1})^\top$:
  $$\mathbf{p}_w = M_p \mathbf{p}_l, \qquad \mathbf{n}_w = \operatorname{normalize}\!\left(\operatorname{sign}(\det A)\, (A^{-1})^\top \mathbf{n}_l\right)$$
  $$\tilde{\mathbf{t}} = A \mathbf{t}_l, \qquad \mathbf{t}_w = \operatorname{normalize}\!\left(\tilde{\mathbf{t}} - (\tilde{\mathbf{t}} \cdot \mathbf{n}_w)\mathbf{n}_w\right), \qquad \mathbf{b}_w = \mathbf{n}_w \times \mathbf{t}_w$$
  *(If $\|\tilde{\mathbf{t}} - (\tilde{\mathbf{t}}\cdot\mathbf{n}_w)\mathbf{n}_w\| < 10^{-6}$, fall back deterministically to the smallest-magnitude world basis axis orthogonalized against $\mathbf{n}_w$.)*
- **Scale Isolation (`inherit_scale=0`, default):** Because $F_p = (\mathbf{p}_w, \mathbf{t}_w, \mathbf{b}_w, \mathbf{n}_w)$ is strictly orthonormal, attaching a child to `parent.port` inherits ONLY the rigid SE(3) pose of the port—never the parent's non-uniform scale! Opt-in `inherit_scale=1` extracts the parent's uniform RMS scale $s_{iso} = (|\det A|)^{1/3}$ (never anisotropic shear) unless `inherit_scale=full` is explicitly requested.

#### Odd-Parity `mirror` Winding & Port Handling
`crates/studio-ir/src/compiler.rs:1143-1166` already uses conjugate reflection $P \cdot (R M R) \cdot (R \cdot \text{mesh})$ so every emitted instance matrix has $\det > 0$ and `Mesh::transform(r_mat)` (`crates/studio-geom/src/mesh.rs:124`) reverses triangle winding when $\det(r\_mat) < 0$. Studio v2 upgrades `mirror` in two critical ways:
1. **Deterministic Content-Hashed Cache Key:** Replace `Arc::as_ptr(&inst.mesh) as usize` at `compiler.rs:1149` with `inst.mesh.content_hash` (a 32-byte `blake3` digest computed once in `Mesh::new`).
2. **Right-Handed Mirrored Ports:** When mirroring a placed handle or `def` across reflection matrix $R$ ($\det R = -1$), transform each port as:
   $$\mathbf{p}' = R\mathbf{p}, \qquad \mathbf{n}' = \operatorname{normalize}(R\mathbf{n}), \qquad \mathbf{t}' = \operatorname{normalize}(R\mathbf{t}), \qquad \mathbf{b}' = \mathbf{n}' \times \mathbf{t}'$$
   Note that flipping $\mathbf{b}' = \mathbf{n}' \times \mathbf{t}'$ (rather than $R\mathbf{b} = -\mathbf{n}' \times \mathbf{t}'$) restores $\det([\mathbf{t}'\ \mathbf{b}'\ \mathbf{n}']) = +1$, ensuring subsequent `attach` calls onto mirrored limbs/wings never invert child geometry or normals.

#### Two-Port `span`
`span part from portA to portB [axis=y] [scale=axial|uniform|none] [pad_a=0] [pad_b=0] [roll=0]` aligns a strut/cable/bridge cleanly between $\mathbf{a} = \mathbf{p}_A + \text{pad}_a\,\mathbf{n}_A$ and $\mathbf{b} = \mathbf{p}_B + \text{pad}_b\,\mathbf{n}_B$:
- Computes span vector $\mathbf{v} = \mathbf{b} - \mathbf{a}$, length $L = \|\mathbf{v}\|$ (compile error if $L < 10^{-5}$), axis $\hat{\mathbf{u}} = \mathbf{v}/L$.
- Constructs a deterministic right-handed basis using $\mathbf{t}_A$ projected orthogonal to $\hat{\mathbf{u}}$ (fallback: world $+Y$ / $+X$), rotated by `roll`.
- Scales `part`'s span axis (`axis=y` by default, matching `cyl`/`rod`/`beam`) by $L / L_{part}$ (`scale=axial`), uniformly by $L / L_{part}$ (`scale=uniform`), or centers without scaling (`scale=none`), mapping `part`'s center to $\frac{\mathbf{a}+\mathbf{b}}{2}$.

---

### 2.5 Fixing Idea #1's Distal-Port `joint` Lexical-Reparenting Bug

**The Bug Identified in `cosci/run-5` (Idea #1 Review):**  
If `joint elbow ... { let hand = place Hand(); }` lives inside a `paint steel { ... }` or `group robot { ... }` or `bounds=0` block, and later in a *different* lexical block the user writes:
```studio
paint neon_green {
    attach sword.hilt to robot/elbow/hand.grip
}
```
a naive implementation that reparents `sword` into the AST/subtree of `joint elbow` so that `sword` moves when `elbow` animates at time `t` would **corrupt lexical scoping**: `sword` would either lose `paint neon_green`, inherit `robot/elbow`'s `group` path instead of its own lexical path, or inherit `bounds=0` from `robot`!

**The v2 Architectural Fix — Dual-Tree IR (`LexicalScope` vs. `KinematicNode`):**
Decouple **lexical attribute resolution** from **kinematic transform parentage** in `studio-ir`:

1. **First-Class `TransformNode` Table in `CompiledWorld` (`crates/studio-ir/src/lib.rs`):**
   ```rust
   pub type NodeId = u32;

   #[derive(Debug, Clone, Serialize, Deserialize)]
   pub struct TransformNode {
       pub id: NodeId,
       pub name: String,
       pub parent: Option<NodeId>,     // kinematic parent ONLY
       pub local_static: Mat4,         // static offset / attach rigid transform relative to parent
       pub joint: Option<JointSpec>,   // pivot, axis, local_frame, evaluated angle_rad at `t`
       pub world_matrix: Mat4,         // cached composed transform at current `t`
   }
   ```
   Every `InstanceIr` gains `pub node_id: NodeId` (its kinematic transform node), while keeping its **lexically resolved** fields:
   - `material_id: u32` — resolved immediately via the **lexical** `paint` remap stack active at the `attach`/`place` statement (never deferred to `instances[start_idx..]` post-mutation across kinematic parents!).
   - `path: String` — resolved from the **lexical** `group` prefix active at the `attach`/`place` statement (e.g., `weapons/sword`, NOT `robot/elbow/sword`).
   - `include_in_bounds: bool` — resolved from the **lexical** `bounds=0|1` scope active at the `attach`/`place` statement.
2. **Distal Port Attachment Resolution:**
   When `attach sword.hilt to robot/elbow/hand.grip` executes:
   - `hand.grip` carries `source_node = Some(elbow_node_id)` and its port frame expressed **in `elbow_node_id`'s local coordinates** $F_{p,\text{local}}$.
   - The compiler computes the rigid attachment matrix $M_{\text{attach,local}}$ from `sword.hilt` to $F_{p,\text{local}}$, creates a new `TransformNode` whose `parent = Some(elbow_node_id)` and `local_static = M_{\text{attach,local}}`, and emits `sword`'s instances pointing to that new `NodeId` while stamped with the **current lexical** `paint` stack, `group` path, and `bounds` flag!
   - When `compile_at(time)` evaluates a new timestamp `t` for `play`/animation (or exports glTF/USD animations), updating `TransformNode.world_matrix` top-down automatically articulates `sword` rigidly with `elbow`—with zero lexical attribute leakage!

---

### 2.6 Local-BVH `project` & Directional Mesh-to-Mesh `seat` Sweep

`crates/studio-ir/src/compiler.rs:1842-1870`'s v1 `drop` fires a single ray from `(aabb.center.x, aabb.min.y + 0.05, aabb.center.z)` straight down `-Y` and rebuilds a full-scene `Bvh` on every call. Studio v2 replaces `drop` with two precise, cached BVH primitives:

#### `project(point, on=target, [dir=0,-1,0], [max=10]) -> Frame`
- Builds (or reuses from per-compile `target_bvh_cache` keyed by `(target_selector, instance_count_watermark)`) a `Bvh` containing **only** instances matching `target` (`path_matches_tag` or `"scene"` for all prior instances).
- **Directed mode (`dir=` supplied):** casts a ray from `point` along `normalize(dir)` up to `max`. Returns a `PortFrame` at `hit.point` with $\mathbf{n} = \text{outward\_oriented}(\text{hit.normal}, -\mathbf{d})$ and right-handed tangent $\mathbf{t}$. Compile error if no hit within `max`.
- **Closest-point mode (`dir` omitted):** runs exact BVH nearest-point-on-triangle query (`Bvh::closest_point` in `studio-geom/src/bvh.rs`), returning the closest surface point and its outward triangle normal.

#### Directional Mesh-to-Mesh `seat` Sweep
```studio
seat lamp on table_top [dir=0,-1,0] [align=none|normal] [max_tilt=45] [clear=0] [sink=0] [max_dist=10]
```
**Algorithm (Deterministic Multi-Contact Conservative Sweep):**
1. **Target BVH:** Build/fetch local `Bvh` over `target` instances only (never including the seated child itself).
2. **Child Footprint Sample Extraction:** Let $\hat{\mathbf{d}} = \operatorname{normalize}(\text{dir})$ (default $(0,-1,0)$). Compute the child's extremal contact band along $+\hat{\mathbf{d}}$:
   - Project all child vertices $v_i$ onto $\hat{\mathbf{d}}$: $s_i = v_i \cdot \hat{\mathbf{d}}$, $s_{\max} = \max_i s_i$.
   - Collect the lower-hull/contact-band sample set $S_c$ consisting of: (a) up to 64 deterministically stratified extremal vertices within $\Delta s \le 0.05\,\text{extent}_{\mathbf{d}}$ of $s_{\max}$, plus (b) the 2D convex-hull vertices of the projected footprint + footprint centroid (pushed to the child's bottommost surface along $+\hat{\mathbf{d}}$ via the child's own local BVH).
3. **Swept Raycast & Exact Stopping Distance:**
   - For every sample point $\mathbf{q}_k \in S_c$, cast a ray from $\mathbf{q}_k - \epsilon_{\text{back}}\hat{\mathbf{d}}$ (with $\epsilon_{\text{back}} = \min(0.05\,\text{extent}_{\mathbf{d}}, 0.05\text{ m})$ so slightly-penetrating initial poses still resolve cleanly!) in direction $+\hat{\mathbf{d}}$ up to `max_dist + ε_back`.
   - Each hit yields a travel distance $\delta_k = t_k - \epsilon_{\text{back}}$ and hit normal $\mathbf{n}_k$.
   - Select the **first contact** (minimum $\delta^* = \min_k \delta_k$); if zero rays hit, emit a deterministic compile error (`seat: no support surface found on '<target>' within max_dist=<m>`).
4. **Explicit Sign & Normal Convention for `align=normal` (Zero Sloped-Support Inversion):**
   - A critical bug in naive `seat` designs is aligning child `-Y` to `+n_hit` or trusting raw triangle winding on two-sided/open terrain meshes, which flips objects upside down!
   - **Rule:** First orient the support normal consistently **against the sweep direction**:
     $$\mathbf{n}_{\text{sup}} = \begin{cases} +\mathbf{n}_{\text{hit}} & \text{if } \mathbf{n}_{\text{hit}} \cdot (-\hat{\mathbf{d}}) \ge 0 \\ -\mathbf{n}_{\text{hit}} & \text{otherwise} \end{cases}$$
     Thus $\mathbf{n}_{\text{sup}}$ ALWAYS points into the half-space the object is approaching from ($\mathbf{n}_{\text{sup}} \cdot (-\hat{\mathbf{d}}) > 0$).
   - Define the child's "up" vector as $\mathbf{u}_c = -\hat{\mathbf{d}}$ (so for `dir=0,-1,0`, $\mathbf{u}_c = +Y$). Compute the shortest-arc rotation $\mathbf{R}_{\text{tilt}} = \text{Quat::from\_rotation\_arc}(\mathbf{u}_c, \mathbf{n}_{\text{sup}})$ with tilt angle $\phi = \arccos(\operatorname{clamp}(\mathbf{u}_c \cdot \mathbf{n}_{\text{sup}}, -1, 1))$.
   - Clamp $\phi \le \text{max\_tilt}$ (default `45 deg`, hard ceiling `85 deg`) by slerping $\mathbf{R}_{\text{tilt}}$ toward identity when $\phi > \text{max\_tilt}$.
   - Pivot the tilt around the contact centroid $\mathbf{p}^*$, then run a second 1-step translational re-seat pass ($\delta_2^*$) over the tilted footprint so no corner of the tilted base dips below the sloped support!
   - Finally apply translational shift $\Delta \mathbf{p} = (\delta^* + \delta_2^* - \text{clear} + \text{sink})\,\hat{\mathbf{d}}$ and register the contact pair `(child, target)` in `CompiledWorld::contact_pairs` as an intentional contact for the verifier.

---

### 2.7 Deterministic Pure-Rust Compile-Time BVH Spatial Verifier

Implemented in `crates/studio-geom/src/verify.rs` (geometric kernels) and `crates/studio-ir/src/verify.rs` (scene-level orchestration), executed automatically at the end of `SceneCompiler::compile_at()` (unless `verify mode=off`).

#### 1. Closed-Solid Provenance (`SolidProvenance`) — Fixing UV-Seam False Negatives
A raw mesh half-edge boundary check fails on Spatial Studio meshes because `Mesh::with_split_normals` (`crates/studio-geom/src/mesh.rs:146-188`) and UV seams intentionally duplicate vertices along sharp creases and cylindrical seams!

Studio v2 tracks solid topology via **two-layer provenance** on `Mesh`:
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolidProvenance {
    ClosedSolid,     // Watertight orientable solid: valid for GWN inside/outside containment
    ThinShell,       // Closed solid with thin wall (e.g. `shell`, `band`, `cutout_mesh`): GWN valid with thickness-capped nudge
    OpenSheet,       // Zero-thickness open surface (`decal`, bare `surface`, `subd_loft cap=0`, `drape`): tri-tri intersection only, NEVER GWN containment
    UnverifiedMesh,  // Arbitrary `subd` / `warp` mesh checked via position-welded boundary audit
}
```
- **Primitive Tagging Table:**
  - `ClosedSolid`: `box`, `ball`, `cyl`, `ring`, `disc`, `rod`, `beam`, `extrude`, `tube`/`sweep`/`loft`/`catenary` (capped), `sdf`, `union`/`diff`/`intersect`/`hull`, `subd_loft` (`cap=1` or `closed=1`), `relief_mesh` (`base > 0`).
  - `ThinShell`: `band`, `cutout_mesh`, `shell`, `surface`/`subd_loft` with `thickness > 0`.
  - `OpenSheet`: `decal`, `drape`, `surface` (`thickness == 0`), `subd_loft` (`cap=0 && closed=0 && thickness == 0`), `relief_mesh` (`base == 0`), `branch` (if open tips).
  - `UnverifiedMesh`: raw `subd` cage or `warp` -> automatically promoted to `ClosedSolid` iff **position-welded** undirected edge counts (quantizing positions at $1/50\,000$ matching `mesh.rs:212`, ignoring split normals/UVs) satisfy `every non-degenerate welded edge has incidence == 2` and signed volume $V = \frac{1}{6}\sum v_0 \cdot (v_1 \times v_2) > 10^{-9}$.

#### 2. Narrow-Phase Interpenetration — Fixing Idea #1's Strict-Straddling False Negatives
**Why Idea #1's strict-straddling filter failed:** Idea #1 rejected any intersecting triangle pair unless both triangles had vertices strictly beyond $\pm\tau_{\text{pen}}$ of the other triangle's plane. On dense `cutout_mesh` (`res=224`, triangle edges $\approx 1\text{–}3\text{ mm}$) and `relief_mesh` (`res=144`), penetrating triangles are smaller than $\tau_{\text{pen}}$, causing real deep collisions to be silently missed!

**Studio v2 Exact Narrow-Phase Pipeline (per candidate pair `(A, B)`):**
1. **Broad Phase & Deduplication:**
   - Build a scene-level instance AABB BVH. Enumerate overlapping pairs `(i, j)` with `i < j`, skipping:
     - Same-assembly sub-parts explicitly marked `overlap=ok` or sharing an explicit `attach`/`seat`/`span` contact link *within* the declared contact tolerance band (note: even linked pairs ARE checked for deep interpenetration beyond $\tau_{\text{contact}} = \max(2\tau_{\text{pen}}, 0.005\text{ m})$!).
     - Instances with `bounds=0` marked `verify=off` (e.g., studio backdrop cyclorama).
   - **Pre-Batch Pair-Cache Deduplication (Rayon-Safe Determinism):** Canonicalize every pair by `(mesh_a.content_hash, mesh_b.content_hash, quantized_rel_xform_1e4)` into a sorted `Vec<UniquePairJob>`, evaluate unique jobs in parallel via `rayon::par_iter()`, then scatter results back in deterministic `(i, j)` order. Identical repeated assemblies (e.g., 50 identical chairs in a `grid`) pay the narrow-phase cost **once**, with zero thread-scheduling non-determinism.
2. **Exact BVH-vs-BVH Dual-Tree Traversal (with Deterministic Visit Cap):**
   - Transform `B`'s local BVH AABBs into `A`'s local space (or test world-space cached triangle BVHs) using a deterministic stack traversal capped at `C_pair = 4_096` node-pair visits (and `C_scene = 250_000` global visits across the scene).
   - At leaf triangle pairs `(T_a, T_b)`:
     - Run exact **Guigue–Devillers / Möller triangle–triangle intersection** (pure Rust `f64` cross products for robustness), returning the exact intersection segment $[\mathbf{p}_0, \mathbf{p}_1]$ when intersecting.
     - **Coplanar / Flush-Contact Filter (No Size-Dependent Straddling Trap!):** Ignore a pair ONLY when:
       - Triangles are nearly anti-parallel ($\mathbf{n}_a \cdot \mathbf{n}_b < -0.995$) AND the maximum signed vertex distance across the shared plane is $\le \tau_{\text{flush}}$ (`0.001 m`), OR
       - The pair belongs to a declared `attach`/`seat`/`span` contact and the intersection segment lies within $\tau_{\text{contact}}$ of the declared contact plane/point.
     - **True Penetration Depth Estimation (Dense-Mesh Safe):** Never discard small triangles! Instead, when any non-flush triangle intersection segment $[\mathbf{p}_0, \mathbf{p}_1]$ is found, record the witness intersection points and compute the lower-bound penetration depth $d_{\text{pen}}$ as:
       - For `ClosedSolid`/`ThinShell` pairs: evaluate signed distance from colliding-component vertices of `A` (and intersection midpoints nudged inward along $-\mathbf{n}_b$) into `B`'s local BVH (and vice versa), taking the maximum interior depth $d_{\text{pen}}$ over up to 32 sampled cluster vertices.
       - Report `INTERPENETRATION` whenever $d_{\text{pen}} > \tau_{\text{pen}}$ (default `tol = 0.002 m` = 2 mm) OR non-flush pierce area / segment count exceeds threshold on `OpenSheet` pairs.
3. **Complete Containment Check (GWN with Thickness-Aware Nudge):**
   - When `A` and `B` have overlapping world AABBs with **zero** triangle intersections (one solid completely inside another), test containment ONLY when the outer candidate has `SolidProvenance::ClosedSolid | ThinShell`:
   - Pick up to 8 deterministic sample vertices on `A` (centroid-closest + extremal vertices). For `ThinShell` targets, compute the local shell thickness $h_{\text{loc}}$ by firing a short inward ray from the sample point along $-\mathbf{n}_A$ against `A`'s own BVH and cap any inward nudge to $\epsilon_{\text{nudge}} = \min(0.25\,h_{\text{loc}}, 10^{-3}\text{ m})$ so thin sheets never tunnel through their own back wall.
   - Evaluate exact **Generalized Winding Number** $w_B(\mathbf{p}) = \frac{1}{4\pi}\sum_{T \in B} \Omega(T, \mathbf{p})$ via Van Oosterom–Strackee solid-angle formula accelerated by a dipole-approximated BVH (`C_gwn = 16_384` node visits cap; exact leaf summation within distance $2 r_{\text{node}}$). If $w_B(\mathbf{p}) \ge 0.5$, emit `CONTAINED_INSIDE`.
4. **Support / Floating Check:**
   - For every placed top-level object/group (skipping `bounds=0`, `OpenSheet` decals, lights, and items connected via an `attach`/`span`/`joint` chain to a grounded ancestor):
   - Sample its bottom footprint (same deterministic contact-band sampler as `seat`, up to 16 points) and cast downward rays (`-Y`) against the world BVH (excluding self).
   - If the minimum support gap $g_{\min} > \tau_{\text{float}}$ (default `float_tol = 0.005 m` = 5 mm) and the item is not above the world floor plane $y = 0 \pm \tau_{\text{float}}$, emit `FLOATING` with exact gap `g_min` and nearest underlying path.

#### 3. Deterministic Budgets, JSON Diagnostic Schema & Auto-Suggested `view(cuts=...)`
- **No Wall-Clock Budgets:** Every verifier stage uses fixed deterministic operation caps (`C_pair = 4_096`, `C_scene = 250_000`, `C_gwn = 16_384`). If any cap is reached, `VerifyReport.status` is set to `"truncated_budget"` and `truncated_pairs` lists the skipped pairs deterministically—never silently reporting `"ok"`.
- **JSON Schema (`VerifyReport`, returned in `build`/`add`/`edit` stats and `query(verify=True)`):**
```json
{
  "schema_version": 2,
  "status": "issues_found",
  "counts": {
    "instances_checked": 42,
    "unique_pairs_tested": 19,
    "interpenetrations": 1,
    "containments": 0,
    "floating": 1,
    "truncated_pairs": 0
  },
  "issues": [
    {
      "id": "V001",
      "kind": "interpenetration",
      "severity": "error",
      "path_a": "lamp/shade",
      "path_b": "desk/monitor",
      "penetration_m": 0.0184,
      "witness_world": [0.412, 0.925, -0.180],
      "suggested_view": {
        "path": "lamp/shade",
        "cuts": ["+x=0.43", "-x=0.39"],
        "az": 35.0,
        "el": 20.0
      }
    },
    {
      "id": "V002",
      "kind": "floating",
      "severity": "warning",
      "path_a": "desk/mug",
      "path_b": "desk/top",
      "gap_m": 0.0210,
      "witness_world": [-0.250, 0.771, 0.140],
      "suggested_view": {
        "path": "desk/mug",
        "cuts": ["+z=0.16"],
        "az": 0.0,
        "el": 10.0
      }
    }
  ],
  "verify_ms": 4.2
}
```
- **Auto-Suggested `view(cuts=...)`:** For each `interpenetration` or `containment` issue, pick the principal axis (`x`, `y`, or `z`) most perpendicular to the dominant colliding face normal (breaking ties toward `z`, then `x`) and emit a signed cut plane offset by `+0.005 m` past `witness_world` (using Spatial Studio's existing signed-cut syntax `"+z=0.16"` supported by `python/spatial_studio/tools.py:_parse_cuts`) so the agent can immediately inspect the exact internal cross-section in one `view(...)` call.

---

### 2.8 Concrete Before/After `.studio` v2 Examples (Real Spatial Studio Primitives)

#### Example A: Articulated Desk Lamp with `subd_loft` Shade, `sdf` Base, `cutout_mesh` Badge & Distal `joint`

**Before (v1 — fragile global math, single-ray `drop`, lexical/kinematic conflation):**
```studio
def Lamp {
    // Manual coordinate arithmetic everywhere: changing base_h breaks arm, joint, shade, and badge!
    sdf ceramic res=44 0 0.06 0 {
        smin 0.02 { cyl 0 0 0 0.11 0.12; ball 0 0.07 0 0.07 }
    }
    // Single-ray drop only checks (center.x, min.y, center.z) straight down
    rod brass 0 0.12 0  0 0.42 0  0.012
    joint elbow 0 0.42 0  0 0 1  -35 + 10*sin(t*2) {
        rod brass 0 0.42 0  0.22 0.56 0  0.010
        // Shade manually positioned & rotated by hand to approximate rod tip:
        at 0.22 0.56 0 rz=-55 {
            subd_loft enamel levels=2 cap=0 thickness=0.006 {
                ring y=0    0.03,0  0,0.03  -0.03,0  0,-0.03
                ring y=-0.12 0.10,0 0,0.10  -0.10,0  0,-0.10
            }
        }
    }
    // Badge floats or clips into curved SDF base if radius changes:
    cutout_mesh brass logo_tex 0 0.06 0.108 0.05 0.05 0.006
}
```

**After (v2 — pure `let`, 6-DOF ports, `attach`, `project`, `seat`, lexical-safe distal `joint`):**
```studio
def Lamp(arm_len=0.26) {
    let base_mesh = sdf ceramic res=44 {
        smin 0.02 { cyl 0 0 0 0.11 0.12; ball 0 0.07 0 0.07 }
    }
    let lower_rod = cyl brass r=0.012 h=0.30
    let upper_rod = cyl brass r=0.010 h=arm_len
    let shade = subd_loft enamel levels=2 cap=0 thickness=0.006 {
        ring y=0     0.03,0  0,0.03  -0.03,0  0,-0.03
        ring y=-0.12 0.10,0  0,0.10  -0.10,0  0,-0.10
    }
    let badge = cutout_mesh brass logo_tex 0.05 0.05 0.006

    let base  = place base_mesh 0 0 0
    let post  = attach lower_rod.bottom to base.top
    // Project badge onto the true curved SDF surface with outward surface normal:
    let badge_anchor = project((0, 0.06, 0.25), on=base, dir=(0, 0, -1))
    attach badge.back to badge_anchor align=coalign

    joint elbow at post.top axis=(0, 0, 1) angle=-35 + 10*sin(t*2) {
        let arm = attach upper_rod.bottom to post.top
        port tip = arm.top
    }

    // Lexical paint/group stay decoupled from `elbow`'s kinematic parent!
    paint shade_accent {
        attach shade.top to elbow.tip align=oppose
    }

    port foot = base.bottom
}

scene desk_study {
    let desk = place Desk() 0 0 0
    // Multi-contact directional sweep seats Lamp cleanly even on a tilted drafting table:
    let lamp = seat Lamp() on desk/top dir=(0,-1,0) align=normal max_tilt=30
}
```
Notice how:
- Zero hardcoded `0.42`, `0.22`, `0.56`, or `0.108` offsets remain.
- `shade` inherits `elbow`'s live kinematic animation at every `t`, while keeping its lexical `paint shade_accent` material override cleanly isolated from `elbow`.
- `badge` is guaranteed flush against the SDF hull via `project(...)` even if `smin` or `cyl` radius changes.
- `seat` handles sloped surfaces without inverting the lamp and registers `(lamp, desk/top)` as an intentional contact for the BVH verifier.

---

## 3. Wave 2 — Unified Declarative Look-Dev, Rigs, Intrinsic AOVs & Stylized Response

Wave 2 upgrades `studio-lang`, `studio-geom`, `studio-ir`, `studio-render`, and `studio-pathtrace` together so look-development, lighting, and rendering diagnostics reach parity across both GPU backends.

### 3.1 Layered `mat` Grammar, Perceptual Controls & Coupled Weathering

#### Calibration Finding from Actual `studio.wgsl`
Inspection of `crates/studio-render/src/studio.wgsl:154-175` confirms that Spatial Studio's `evalGGX` ALREADY uses perceptual roughness (`let a = rough * rough; let a2 = max(0.0005, a * a);`). Therefore, Studio v2 **rejects** Idea #27's redundant roughness remapping (which double-squared roughness and created a dead zone above `0.8`), keeping `rough` directly in perceptual `[0.0, 1.0]` while adding composable layering and coupled physical weathering.

#### `.studio` v2 `mat` Grammar
```ebnf
mat_decl   ::= "mat" IDENT ("extends" IDENT)? "{" mat_stmt* "}"
mat_stmt   ::= "base" IDENT                      (* preset: matte|painted|ceramic|metal|glass|wood|stone|cloth|skin *)
             | prop_assign                       (* color, rough, metal, coat, coat_rough, sss, trans, ior, emit, bump, alpha_cut, ... *)
             | layer_block
             | weather_stmt                      (* grime | wear | dust *)

layer_block  ::= "layer" IDENT "{" layer_stmt* "}"
layer_stmt   ::= "mask" expr                     (* [0,1] scalar WGSL expression, may use `edge`, `cavity`, `ny`, `fbm`, etc. *)
               | "blend" ("over"|"add"|"mul")    (* default: over *)
               | prop_assign

weather_stmt ::= "grime" expr ( "color=" expr | "rough=" expr | "cavity_bias=" expr )*
               | "wear"  expr ( "color=" expr | "rough=" expr | "metal=" expr | "edge_bias=" expr )*
               | "dust"  expr ( "color=" expr | "rough=" expr | "up_bias=" expr )*
```

#### Compile-Time Lowering & Physical Layer Coupling (Fixing Idea #27's Leakage Flaw)
1. **`extends` Inheritance:** Resolved statically in `studio-ir/src/compiler.rs` (cycle-checked, max depth 8). Child properties override parent base properties; child `layer` blocks append after parent layers (or replace a parent layer with the same `IDENT`).
2. **Sequential Layer Composition (Zero Coat/Emit/Trans Leakage):**
   Every `layer` with clamped mask $m = \operatorname{clamp}(\text{mask\_expr}, 0, 1)$ composites sequentially over the running `MatEval` struct in WGSL:
   - `albedo = mix(albedo, layer.color, m)` (or `add`/`mul` if specified)
   - `rough = mix(rough, layer.rough, m)`
   - `metal = mix(metal, layer.metal, m)`
   - **Coupled Dielectric Attenuation (explicit fix):** When an opaque top layer (`layer.trans == 0`, default) covers a coated, emissive, or transmissive substrate, it physically attenuates those channels unless the layer explicitly overrides them:
     - `coat = mix(coat, layer.coat_or_zero, m)`
     - `emit = mix(emit, layer.emit_or_zero, m)`
     - `trans = mix(trans, layer.trans_or_zero, m)`
3. **Coupled Weathering Shorthands (`grime`, `wear`, `dust`):** Lower cleanly at compile time into standard `layer` blocks driven by the new normalized `edge` and `cavity` builtins:
   - `grime g`: `mask = clamp(g * cavity * (0.65 + 0.35 * fbm(wx*7, wy*7, wz*7)), 0, 1)`, defaults `color=#241e18`, `rough=0.92`, `metal=0.0`, `coat=0.0`, `emit=0.0` (dirt dulls clearcoat, kills metallic gleam, and occludes emission).
   - `wear w`: `mask = clamp(w * edge * (0.6 + 0.4 * fbm(wx*11, wy*11, wz*11)), 0, 1)`, defaults `color=mix(base_color, #b8bec4, 0.75)`, `rough=0.28`, `metal=0.85`, `coat=0.0` (exposes bare brushed metal on convex edges while stripping paint/clearcoat).
   - `dust d`: `mask = clamp(d * smoothstep(0.35, 0.85, ny) * (0.5 + 0.5 * (0.5*cavity + 0.5*fbm(wx*5, wy*5, wz*5))), 0, 1)`, defaults `color=#aba59a`, `rough=0.95`, `metal=0.0`, `coat=0.0`, `trans=0.0`.

#### Split Shader Topology vs. Uniform Material Parameters (Incremental Speedup)
Currently `CompiledWorld::shader_hash()` (`crates/studio-ir/src/lib.rs:212`) hashes raw `m.wgsl_body`, so changing `rough 0.35` to `rough 0.40` triggers a full `wgpu::Device::create_shader_module` + 6 render-pipeline rebuilds!
- **v2 Fix:** Constant scalar/color leaf parameters of `mat` and `layer` blocks are packed into a `GpuMatParams` storage buffer (`array<vec4f>` indexed by `mat_id` + parameter offset), while `wgsl_body` only encodes the **expression graph topology** referencing `mat_params[base + k]`. Editing numeric/color literals updates the GPU storage buffer in `< 0.2 ms` with **zero** WGSL recompilation!

#### NaN-Safe WGSL Emission (`crates/studio-lang/src/wgsl.rs`)
Audit of `studio-lang/src/wgsl.rs` revealed `pow`, `sqrt`, and `log` have guards, but `BinOp::Div`, `BinOp::Rem`, and `normalize` do **not**. Studio v2 adds helper functions in both `studio.wgsl` and `pathtrace.wgsl`:
```wgsl
fn safeDiv(a: f32, b: f32) -> f32 {
    let denom = select(b, select(-1e-6, 1e-6, b >= 0.0), abs(b) < 1e-6);
    return a / denom;
}
fn safeNorm3(v: vec3f) -> vec3f {
    let l2 = dot(v, v);
    return select(vec3f(0.0, 1.0, 0.0), v * inverseSqrt(l2), l2 > 1e-12);
}
```
`wgsl.rs` emits `safeDiv(l, r)` for all runtime divisions and `safeNorm3(...)` for all `normalize(...)` calls, plus clamps final `MatEval` outputs (`rough in [0.04, 1.0]`, `metal in [0, 1]`, `ior in [1.0, 2.6]`, finite `albedo`/`emit`).

---

### 3.2 Per-Mesh Area-Weighted 5th/95th Percentile `edge` / `cavity` Quantiles

Inspection of `crates/studio-geom/src/mesh.rs:192-310` shows `bake_ao_and_curvature(mesh, ao_rays)` already computes per-vertex dimensionless `curv in [-1, 1]` and per-mesh self-AO `ao in [0, 1]` (skipped only above `120_000` tris).

**Fixing Idea #27's Quantile Collapse & Unoccluded-Mesh False Grime:**  
A naive per-mesh `[p05, p95]` stretch turns numerical float noise (`curv in [1e-6, 2e-6]`) on a flat box or smooth sphere into full `[0, 1]` streaks, and turns a convex cube (`ao in [0.95, 1.0]`) into a fully grimy block.

**Studio v2 Algorithm in `crates/studio-geom/src/mesh.rs`:**
1. After `bake_ao_and_curvature`, compute per-vertex dual-area weights $w_i = \frac{1}{3}\sum_{T \ni i} \operatorname{Area}(T)$ (so densely tessellated bevels don't bias quantiles over large flat panels).
2. Compute **area-weighted 5th and 95th percentiles** of:
   - `curv_pos = max(v.curv, 0.0)` -> `(curv_p05, curv_p95)`
   - `cav_raw = clamp(1.0 - v.ao, 0.0, 1.0)` -> `(cav_p05, cav_p95)`
3. Apply **minimum span floors & absolute presence gates** (stored on `Mesh` as `pub surface_stats: MeshSurfaceStats`):
   ```rust
   #[repr(C)]
   #[derive(Debug, Clone, Copy, Pod, Zeroable, Serialize, Deserialize)]
   pub struct MeshSurfaceStats {
       pub curv_p05: f32,
       pub curv_inv_span: f32, // 0.0 if degenerate/flat; else presence / max(p95 - p05, 0.08)
       pub cav_p05: f32,
       pub cav_inv_span: f32,  // 0.0 if unoccluded; else presence / max(p95 - p05, 0.15)
   }
   ```
   Where:
   - `curv_presence = smoothstep(0.03, 0.10, curv_p95)` and `curv_span = max(curv_p95 - curv_p05, 0.08)`.
     - On a smooth sphere or flat plane (`curv_p95 < 0.03`), `curv_inv_span == 0.0`, so `edge == 0.0` cleanly everywhere!
     - On a beveled/creased mesh (`curv_p95 >= 0.10`), `edge = clamp((max(curv, 0.0) - curv_p05) * curv_inv_span, 0.0, 1.0)`.
   - `cav_presence = smoothstep(0.06, 0.18, cav_p95)` and `cav_span = max(cav_p95 - cav_p05, 0.15)`.
     - On an unoccluded convex primitive (`ao >= 0.94 => cav_p95 <= 0.06`), `cav_inv_span == 0.0`, so `cavity == 0.0` cleanly!
     - On a mesh with real recesses (`cav_p95 >= 0.18`), `cavity = clamp(((1.0 - ao) - cav_p05) * cav_inv_span, 0.0, 1.0)`.
   - For high-poly meshes where `bake_ao_and_curvature` skips raytraced AO (`tri_count > 120_000`), bake `curv` still (it is $O(|V|)$ with no raycasts!) and set `cav_inv_span = 0.0`, falling back in WGSL to concave curvature `clamp(-curv * 2.0, 0.0, 1.0) * 0.5` when `cav_inv_span < 0.0` (encoded via sentinel `-1.0`).
4. **Zero-Overhead GPU Binding (`crates/studio-render/src/lib.rs:1439`):**
   `GpuInstance` currently packs `mat_meta: [u32; 4] = [mat_id, inst_id, 0, 0]`. Studio v2 writes `mat_meta[2] = inst.mesh_id` (zero stride change to the 64-byte `GpuInstance`!) and binds `mesh_stats: array<MeshSurfaceStats>` as a read-only storage buffer in both `studio.wgsl` and `pathtrace.wgsl`. `edge` and `cavity` become first-class WGSL builtins in `studio-lang/src/wgsl.rs`.

---

### 3.3 Subject-Relative `rig` Lighting (Calibrated & Wall-Safe)

#### Attenuating Divergence Fixed First
Audit of the actual shaders revealed a silent parity bug:
- `crates/studio-render/src/studio.wgsl:342`: `atten = w * w / (0.15 + 4.0 * r * r)`
- `crates/studio-pathtrace/src/pathtrace.wgsl:166`: `atten = w * w / (0.18 + 4.0 * r * r)`

Studio v2 **unifies both shaders** on a single shared constant `STUDIO_LIGHT_ATTEN_K = 0.15` (and exposes `eval_light_atten(dist, radius)` in `studio-ir` so `rig` calibration uses the exact shader equation!).

#### `.studio` v2 `rig` Grammar
```ebnf
rig_decl  ::= "rig" IDENT "{" rig_stmt* "}"
rig_use   ::= "rig" IDENT ( "subject=" target_sel | "frame=" ("camera"|"world") )*
            | "rig" "{" rig_stmt* "}"

rig_stmt  ::= "subject" target_sel
            | "frame" ("camera"|"world")
            | "auto_clear" ("0"|"1") ( "margin=" expr )?
            | "key"  rig_light_opts
            | "fill" rig_light_opts
            | "rim"  rig_light_opts
            | "ambient" expr ( "color=" expr )?

rig_light_opts ::= ( "az=" expr | "elev=" expr | "dist=" expr
                   | "ev=" expr | "ratio=" expr | "color=" expr
                   | "radius=" expr | "shadow=" ("0"|"1") | "kind=" ("point"|"sun") )*
```
- `dist` is expressed in **subject bounding-sphere radii** (e.g., `dist=2.8` places the light at $2.8\,R_{\text{subj}}$ from `subject` center $\mathbf{c}_{\text{subj}}$; explicit meter units like `dist=2.5m` use absolute distance).
- `frame=camera` interprets `az=0` as the horizontal camera-to-subject vector (with `+az` right of camera, `+elev` above horizon); `frame=world` interprets `az=0` as `+Z` world.

#### Exact Compilation & Fixes for Idea #26's `rig` Review Flaws
1. **Subject Bounds & Spherical Placement:** Compute subject AABB + bounding sphere $(\mathbf{c}_s, R_s)$ from `target_sel` (default: all `include_in_bounds` instances). Compute initial direction $\hat{\mathbf{u}}(\text{az}, \text{elev})$ in the selected frame and nominal position $\mathbf{p}_0 = \mathbf{c}_s + d_0 \hat{\mathbf{u}}$.
2. **Subject-Excluded, Conservative Wall Clearance (`auto_clear=1`):**
   - *Fix for subject self-intersection:* Build/reuse an environment BVH containing **only non-subject instances** (all instances NOT matching `target_sel`).
   - *Fix for oblique grazing walls:* Instead of a zero-radius raycast from $\mathbf{c}_s$ to $\mathbf{p}_0$, cast a **5-ray conservative bundle** (center ray + 4 rays offset orthogonally by clearance radius $r_{\text{clear}} = \max(\text{margin}, 0.15\,R_s)$ along the tangent frame of $\hat{\mathbf{u}}$) from $\mathbf{c}_s + R_s \hat{\mathbf{u}}$ to $\mathbf{p}_0$. Take the minimum hit distance $d_{\text{hit}}$, and pull the light in to:
     $$d_{\text{eff}} = \operatorname{clamp}\!\left(d_{\text{hit}} - r_{\text{clear}},\ 1.15\,R_s,\ d_0\right)$$
     *(Never pulls inside the subject sphere $1.15\,R_s$; logs a warning in `VerifyReport` if room geometry is tighter than $1.15\,R_s$.)*
3. **Post-Pull-In Distance-Compensated Exposure (`ev` and `ratio`):**
   - *Fix for post-pull-in overexposure drift:* Compute effective light-to-subject-surface distance $d_{\text{surf}} = \max(d_{\text{eff}} - 0.65\,R_s,\ 0.1\,R_s)$ **after** `auto_clear` pull-in!
   - Set light cutoff radius $R_{\text{light}} = \max(3.5\,d_{\text{eff}},\ \text{explicit\_radius})$ so $r_{\text{surf}} = d_{\text{surf}} / R_{\text{light}} \le 0.29$ stays well inside the smooth attenuation core.
   - Invert Spatial Studio's exact attenuation law at $r_{\text{surf}}$:
     $$A(r) = \frac{(1 - r^2)^2}{0.15 + 4 r^2}, \qquad E_{\text{target}} = 2^{\text{ev}} \cdot E_{\text{ref}}\ (E_{\text{ref}} = 1.5)$$
     $$\text{power}_{\text{key}} = \frac{E_{\text{target}}}{A(r_{\text{surf}})}$$
   - For `fill` / `rim` specified with `ratio=k` (e.g., `ratio=0.25` for 4:1 key-to-fill contrast), compute $E_{\text{fill}} = k \cdot E_{\text{key}}$ and solve $\text{power}_{\text{fill}} = E_{\text{fill}} / A(r_{\text{surf,fill}})$ using the fill light's own post-pull-in distance!
   - If `kind=sun` is specified on `key`, lower directly to `SkyIr.sun_dir = u`, `sun_strength = E_target`, `sun_color = color` (no distance falloff needed).

---

### 3.4 Prerequisite: Closing the `studio-pathtrace` Feature Parity Gap

**Critical Codebase Surprise Discovered During Inspection:**  
Inspecting `crates/studio-pathtrace/src/lib.rs` and `pathtrace.wgsl` revealed that `studio-pathtrace` is currently far behind `studio-render`:
- `pathtrace.wgsl` does **NOT** inject `// MATERIAL_CASES` or `// DEFORM_CASES` (ignores all procedural `mat` expressions, layers, `bump`, `normal_map`, `alpha_cut`, and `deform`!).
- `PtTri` (`studio-pathtrace/src/lib.rs:58-72`) stores `v0..2`, `n0..2`, `uv0..2`, `mat_id`, `inst_id` — it is **missing** per-vertex `ao`, `curv`, `local_pos`, and `mesh_id`!
- `pathtrace.wgsl` has **no** HDRI `envmap` sampling (`sky_env`), **no** section `cuts`, max **16** lights (vs **32** in raster), and uses `0.18` attenuation (vs `0.15` in raster).

**Wave 2 Prerequisite PR (Before AOVs & Stylized `response`):**
1. Extract shared WGSL modules into `crates/studio-render/shaders/` (or a tiny shared `studio-shader-common` module / `include_str!`): `noise.wgsl`, `safe_math.wgsl`, `pbr_eval.wgsl` (including unified `0.15` attenuation + AgX tonemap), and `response_eval.wgsl`.
2. Upgrade `studio-pathtrace`:
   - Add dynamic shader compilation with `// MATERIAL_CASES` (and `evalMaterial` + `GpuMatParams` + `MeshSurfaceStats` + `tex_array` + `envmap` bindings) cached by `CompiledWorld::shader_hash()`.
   - Extend `PtTri` (or parallel compact `PtTriAttr` storage buffer: 3×`vec4f` local pos + 3×`vec2f` `(ao, curv)` + `mesh_id`) so `evalMaterial` sees exact `x,y,z,wx,wy,wz,nx,ny,nz,u,v,ao,curv,edge,cavity`.
   - Add `cuts_min`/`cuts_max` clipping inside `traceRay` (skipping triangles clipped at the intersection point, matching `studio.wgsl` and `studio-geom/src/bvh.rs:intersect_ray_filtered`), raise `MAX_PT_LIGHTS` from 16 to 32, and unify attenuation to `0.15`.

---

### 3.5 Intrinsic AOV Inspection & Demodulated Stylized `response`

#### 1. Intrinsic AOV Passes (`view(pass=...)`)
Extend `view(...)` (CLI, `studio-py`, `python/spatial_studio/tools.py`) with `pass="albedo" | "normal" | "direct" | "shadow" | "indirect" | "final"` (orthogonal to `mode="lit"|"pathtrace"`):

| `pass` | Mathematical Definition | `studio-render` Mapping | `studio-pathtrace` Mapping |
| :--- | :--- | :--- | :--- |
| `albedo` | Linear base surface reflectance `m.albedo` (sRGB encoded on output) | Existing `RenderMode::GbufAlbedo = 3` (alias) | Primary-hit `m.albedo` (bounce 0) |
| `normal` | World-space perturbed shading normal `0.5 * N + 0.5` | Existing `RenderMode::GbufNormal = 5` (alias) | Primary-hit `0.5 * N + 0.5` (bounce 0) |
| `direct` | Un-albedo'd direct diffuse irradiance $E_{\text{direct}}$ + direct specular (AgX tonemapped) | New `RenderMode::AovDirect = 9` in `fsMain` | Bounce-0 NEE sun + local lights irradiance |
| `shadow` | Scalar direct-light visibility ratio $\bar{V} \in [0, 1]$ (grayscale, linear) | New `RenderMode::AovShadow = 10` (energy-weighted `sunVis` & local `shadowFactor`) | Bounce-0 NEE visibility average (`unoccluded_weight / total_weight`) |
| `indirect` | Diffuse IBL / multi-bounce GI irradiance $E_{\text{indirect}}$ + indirect specular (AgX) | New `RenderMode::AovIndirect = 11` (IBL + ambient term before albedo multiply) | Multi-bounce ($b \ge 1$) accumulated irradiance at bounce-0 hit |
| `final` | Complete shaded output with active `response` transfer + post-process | `RenderMode::Lit = 0` | Full path-traced render + active `response` |

**WebGPU Color Attachment Budget Compliance (`<= 32 B/sample`):**
- `studio-render` (`crates/studio-render/src/lib.rs:1500-1533`) renders 4× MSAA into a **single** `Rgba16Float` attachment (`8 bytes/sample`, well below WebGPU's default `maxColorAttachmentBytesPerSample = 32`).
- Because all 6 AOVs select their output via `u.mode` inside `fsMain`, intrinsic AOV inspection requires **0 additional color attachments** and **0 extra VRAM** in both `studio-render` and `studio-pathtrace`!

#### 2. Demodulated Primary-Hit `response` Stylization
```ebnf
response_decl ::= "response" ( "pbr" | "toon" | "cel" | "hatch" | "stipple" | "posterize" | "ink" )
                  ( "{" response_opt* "}" )?
response_opt  ::= "bands" expr                 (* quantization steps, default 3 *)
                | "softness" expr              (* band transition width [0, 0.5], default 0.04 *)
                | "shadow_tint" expr           (* hex color tint in deep shadow *)
                | "spec_band" expr             (* specular highlight threshold [0,1] *)
                | "ink_width" expr             (* screen-space edge width in px, default 1.5 *)
                | "ink_color" expr             (* outline color, default #181412 *)
                | "ink_depth_tol" expr         (* depth-jump outline threshold *)
                | "ink_normal_tol" expr        (* normal-angle outline threshold deg *)
                | "hatch_scale" expr           (* procedural cross-hatch screen/triplanar freq *)
                | "gi_weight" expr             (* indirect bounce contribution [0,1], default 0.7 *)
```

#### Exact Mathematical Model — Fixing All Three Flaws of Idea #26

1. **Zero Dark-Albedo Demodulation Bias (Analytic Separation Instead of Division!):**
   - Idea #26 proposed dividing shaded radiance $L_{\text{diff}}$ by $\max(\text{albedo}, \epsilon)$ to recover irradiance, which catastrophically biases dark surfaces (soot, obsidian, black rubber) and explodes noise.
   - **Studio v2 Solution:** Both `studio-render` (`fsMain`) and `studio-pathtrace` (`pathtrace.wgsl` at `bounce == 0`) **never divide by `albedo`**. Instead, they compute exact pre-albedo diffuse irradiance channels directly:
     - $E_{\text{direct}} \in \mathbb{R}_{\ge 0}^3$: sum of shadowed direct diffuse irradiance from sun + local lights ($\sum_l \frac{1}{\pi} V_l \cdot \text{atten}_l \cdot L_l \cdot \max(\mathbf{N}\cdot\mathbf{L}_l, 0)$).
     - $E_{\text{indirect}} \in \mathbb{R}_{\ge 0}^3$: in `studio-render`, diffuse IBL + ambient irradiance; in `studio-pathtrace`, path-traced bounces $b \ge 1$ accumulated with **initial diffuse throughput set to `vec3f(1.0)`** (leaving primary `albedo * (1 - metal)` factored outside the integral!).
     - $L_{\text{spec}} \in \mathbb{R}_{\ge 0}^3$: metallic + dielectric Fresnel + clearcoat specular radiance (never stripped or divided by diffuse albedo!).
     - $L_{\text{emit}}, L_{\text{trans}}$: primary emission and glass/transmission terms preserved intact.
   - Define scalar luminance drive $Y = \operatorname{luma}(E_{\text{direct}} + w_{\text{gi}}\,E_{\text{indirect}})$ and chromatic light tint $\mathbf{C}_E = \frac{E_{\text{direct}} + w_{\text{gi}}\,E_{\text{indirect}}}{\max(Y, 10^{-5})}$.
   - Apply the stylized response operator $\mathcal{R}(Y, \mathbf{N}, \text{px})$ (e.g., smooth-quantized `toon`/`cel` bands, triplanar/screen-space `hatch`/`stipple`, or `posterize`):
     $$E_{\text{stylized}} = \operatorname{mix}\!\left(\text{shadow\_tint} \cdot Y_{\text{floor}},\ \mathbf{C}_E \cdot \mathcal{R}(Y),\ \operatorname{clamp}(\mathcal{R}(Y), 0, 1)\right)$$
     $$L_{\text{out}} = \text{albedo} \cdot (1 - \text{metal}) \cdot E_{\text{stylized}} + \mathcal{R}_{\text{spec}}(L_{\text{spec}}) + L_{\text{emit}} + L_{\text{trans}}$$
   - For `response pbr`, $\mathcal{R}(Y) = Y$ and $\mathcal{R}_{\text{spec}}(L) = L$, reducing identically to the existing unbiased PBR shader!

2. **Zero Shadow Double-Application:**
   - Visibility $V_l$ is evaluated once inside $E_{\text{direct}}$; the `shadow` AOV records unweighted $\bar{V}$ for diagnostic display only and is NEVER multiplied back onto $E_{\text{direct}}$.

3. **Fixing Sub-Pixel AA Edge Covariance & Monte Carlo Cel-Band Blur:**
   - **In `studio-render`:** `fsMain` evaluates $L_{\text{out}}$ directly per MSAA sub-sample (`4x MSAA`, 1 `Rgba16Float` target = `8 B/sample`), so foreground and background `albedo`/`E` are NEVER cross-mixed before stylization. When `ink_width > 0` (active in `ink` or opt-in on `toon`/`hatch`), a second lightweight `Rgba8Unorm` attachment (`4 B/sample` -> `12 B/sample` total, <= 32 B/sample limit!) writes `(oct_normal_x, oct_normal_y, mat_id/255, inst_hash/255)` during the opaque pass, and `fsFinish` runs a clean Sobel depth + normal + instance-ID outline composite after resolve.
   - **In `studio-pathtrace`:**
     - When `response == pbr`: full jittered sub-pixel anti-aliasing accumulates `L_total` directly into `accum` (`16 B/px`) — 100% unbiased Monte Carlo path tracing.
     - When `response != pbr`: averaging nonlinear `step(Y)` over noisy 1-spp samples blurs sharp cel bands into gray gradients, while mixing sub-pixel silhouettes creates halo covariance. Therefore, stylized path tracing runs a **2-pass compute resolve** over 2×2 stratified sub-pixels (at 4 sub-pixels/px, locking each sub-pixel's primary hit `(albedo, N, metal, inst_id, depth)` at its deterministic sub-pixel ray while averaging `E_direct`, `E_indirect`, and `L_spec` across all `spp/4` paths from that hit), applies `bilateral_denoise` to `E_indirect` in irradiance space, evaluates $\mathcal{R}(Y)$ once per converged sub-pixel (crisp noise-free cel bands with true GI color bleed!), applies optional screen-space `ink` outlines from the sub-pixel depth/normal/ID buffer, and box-averages the 4 sub-pixels into the final antialiased pixel!

---

### 3.6 Export Parity (`studio-export`: glTF 2.0 & OpenUSD)

| Studio v2 Feature | glTF 2.0 (`.glb`, `crates/studio-export/src/gltf.rs`) | OpenUSD (`.usda`, `crates/studio-export/src/usd.rs`) |
| :--- | :--- | :--- |
| **`TransformNode` Hierarchy** | Real parent-child `"children": [...]` node tree preserving `group` and `joint` pivots (replacing flat node array). | Nested `def Xform "<name>"` hierarchy with `xformOp:transform`. |
| **Animated `joint`s** | Sampled `ROTATION` quaternion animation channels over `[0, timeline.duration]` at `timeline.fps`. | Time-sampled `xformOp:rotateXYZ.timeSamples` on each joint `Xform`. |
| **Layered `mat` & Weathering** | Bake static base + constant layers to `pbrMetallicRoughness` + `KHR_materials_clearcoat`/`transmission`/`ior`; optionally bake procedural `edge`/`cavity` layers into 512² UV atlas when `export(bake_textures=True)` is requested (default: factor approximation + `extras.studio_v2_material` JSON). | `UsdPreviewSurface` with baked or static channels + `custom string studio:materialSpec`. |
| **`rig` Lighting** | Lowered lights exported via `KHR_lights_punctual` (`directional` for sun, `point` with calibrated `intensity` + `range`). | `DistantLight "Sun"` + `SphereLight "Rig_Key/Fill/Rim"` with unified luminance mapping. |
| **Stylized `response`** | Recorded in asset `extras.studio_v2_response` (standard glTF PBR viewers render the underlying physical PBR materials gracefully). | Recorded as root layer `customLayerData` metadata. |

---

## 4. Wave 3 (Deferred / Telemetry-Gated Roadmap)

Wave 3 features are **explicitly excluded from Wave 1 and Wave 2** to keep `.studio` v2 lean, deterministic, and low-token for multimodal agents. Each feature is promoted ONLY when quantitative telemetry from Phase-0 / Wave 1–2 agent benchmarks clears its explicit gate:

| Deferred Feature | Source Idea | Concrete Promotion Telemetry Gate | Why Deferred Now |
| :--- | :--- | :--- | :--- |
| **Volumetric `split` & Scope-Local `layout` QP Solver** | Idea #2 | Promote ONLY if, across `>= 30` multi-object architectural/interior benchmarks using Wave 1 (`attach`/`span`/`seat`/`grid`), **> 25%** of remaining `VerifyReport` failures are sibling-packing overlaps or repeated manual proportion-splitting arithmetic across `>= 4` co-constrained siblings. | Adds a constrained solver layer and debug surface; `attach` + `span` + `grid` + `for` already cover 80%+ of structured compositions with zero solver opacity. |
| **First-Class RMF `curve` / `loft` / `along`** | Idea #2 / #3 | Promote ONLY if **> 20%** of benchmark scenes require 2+ distinct objects placed or swept along the *same* 3D spline with continuous twist continuity (where existing `tube`/`loft`/`catenary` + `start`/`end` ports fail). | Spatial Studio already has `tube`, `sweep`, `loft`, `catenary`, and `subd_loft`; adding first-class `curve` values adds syntax surface before proving recurring need. |
| **Sparse `over` Semantic Path Overlays** | Idea #3 | Promote ONLY if agent edit traces show **> 15%** of `edit` tool calls fail due to substring non-uniqueness or exceed 3 retries when targeting deeply nested generated instances inside `for`/`radial`/`grid` loops. | `paint old -> new` + `edit(name, find, replace)` + lexical `group` handles already handle most targeted edits cleanly without introducing late-binding order-of-override subtleties. |

---

## 5. Crate-by-Crate Implementation Roadmap

Ordered into **10 clean, independently testable PRs** across all 9 crates + Python package. Every PR preserves `cargo test --workspace` green.

### PR Sequence & Exact File-by-File Change Map

#### PR-1: Deterministic Mesh Identity, Solid Provenance & Quantile Surface Stats (`studio-geom`)
- **`crates/studio-geom/src/mesh.rs`**:
  - Add `pub content_hash: [u8; 32]` (computed via `blake3` over vertex positions/normals/UVs and indices in `Mesh::new` & `Mesh::transform`), `pub provenance: SolidProvenance`, and `pub surface_stats: MeshSurfaceStats` to `Mesh`.
  - Upgrade `bake_ao_and_curvature` to compute area-weighted 5th/95th percentiles with minimum span floors (`0.08` curv, `0.15` cavity) and presence smoothsteps; add position-welded watertightness audit (`audit_welded_closed_solid`).
- **`crates/studio-geom/src/primitives.rs`**, **`sdf.rs`**, **`subd.rs`**:
  - Tag every generator (`make_box`, `make_ball`, `make_cyl`, `make_ring`, `make_disc`, `make_band`, `make_lathe`, `make_extrude`, `sweep_profile_along_path`, `make_catenary`, `make_branch_tree`, `make_relief_mesh`, `make_cutout_mesh`, `make_shell`, `make_shell_split`, `polygonize_sdf`, `subdivide_catmull_clark`) with exact `SolidProvenance`.
- **`crates/studio-geom/src/bvh.rs`**:
  - Add `Bvh::closest_point(&self, p: Vec3, max_dist: f32) -> Option<BvhHit>` and `Bvh::winding_number(&self, p: Vec3, visit_cap: u32) -> (f32, bool)` (dipole-accelerated Van Oosterom–Strackee GWN with deterministic cap).
- **Test Gate:** `cargo test -p studio-geom` — unit tests for flat plane/sphere `edge==0, cavity==0`, beveled box `edge in [0,1]`, UV-split cylinder passes `audit_welded_closed_solid`, GWN inside/outside exactness on torus & thin shell, deterministic `content_hash` across identical builds.

#### PR-2: Exact Narrow-Phase Geometry & Spatial Verification Kernels (`studio-geom`)
- **`crates/studio-geom/src/verify.rs`** *(new module, exported in `lib.rs`)*:
  - Implement exact `f64` Guigue–Devillers triangle–triangle intersection returning segment `Option<(Vec3, Vec3)>`.
  - Implement anti-parallel coplanar flush filter (`n_a · n_b < -0.995` and plane distance `<= τ_flush`).
  - Implement dual-BVH traversal (`check_mesh_pair_overlap`) with deterministic `C_pair` visit cap, dense-mesh-safe interior penetration depth estimator, and thickness-aware GWN containment check (`ε_nudge <= 0.25 * local_thickness`).
- **Test Gate:** `cargo test -p studio-geom` — regression tests explicitly covering: (a) dense `cutout_mesh` / `relief_mesh` (`res=224`, tri edge `1.5 mm`) colliding by `8 mm` MUST be detected (no strict-straddling false negative!); (b) flush stacked boxes (`gap = 0.0`) MUST pass with 0 false positives; (c) UV-seam split cylinder enclosing a sphere MUST trigger `CONTAINED_INSIDE`; (d) thin `band` (`thickness=4 mm`) beside another solid MUST NOT produce false containment; (e) budget truncation returns `truncated=true` deterministically.

#### PR-3: `.studio` v2 AST, Typed Values, NaN-Safe WGSL & Material Param Split (`studio-lang`)
- **`crates/studio-lang/src/parser.rs`**:
  - Add top-level `rig`, `response`, and `mat ... extends ...` parsing; support `let x = ...` binding to shape/def/project blocks; parse `place`, `attach`, `span`, `seat`, `port`, `verify`, `layer`, `grime`, `wear`, `dust`.
- **`crates/studio-lang/src/expr.rs`**:
  - Extend `Value` with `Vec3`, `Frame(PortFrame)`, `Part(PartValueHandle)`, `Placed(PlacedHandle)`; support field access (`.min_y`, `.size_x`, `.p`, `.n`, `.t`, `.b`) and tuple vector literals `(x, y, z)`.
- **`crates/studio-lang/src/wgsl.rs`**:
  - Add `edge`, `cavity` builtins; emit `safeDiv(l, r)` and `safeNorm3(...)` for all runtime divisions/normalizations; support parameter-slot emission (`mat_params[slot]`) for constant leaf scalars/colors so WGSL topology hashes independently of literal values.
- **`crates/studio-lang/src/project.rs`**:
  - Recognize `rig` and `response` definitions in `Project` indexing and incremental `add`/`edit`.
- **Test Gate:** `cargo test -p studio-lang` — parser round-trip tests for all v2 grammar constructs; WGSL fuzz test asserting zero `NaN`/`Inf` for `0/0`, `normalize(0,0,0)`, `pow(-1, 0.5)`, `log(0)`.

#### PR-4: Wave 1 Front-End Composition, Dual-Tree Kinematics & `seat`/`project` (`studio-ir`)
- **`crates/studio-ir/src/lib.rs`**:
  - Add `TransformNode`, `JointSpec`, `PortFrame`, `ContactLink`, `VerifyConfig`, `VerifyReport`, `VerifyIssue` to `CompiledWorld`; add `node_id: NodeId` to `InstanceIr`.
- **`crates/studio-ir/src/ports.rs`** *(new module)*:
  - Implement canonical 7-port extraction (analytic for primitives, local-BVH ray + extremal-vertex fallback for `sdf`/`subd`/`subd_loft`/`relief_mesh`/`cutout_mesh`/`lathe`), custom `port` declarations, affine normal transport (`normalize(A^{-T} n_l)`), proper-rotation `attach` algebra (`det = +1`), scale isolation, and right-handed `mirror` port reflection.
- **`crates/studio-ir/src/compiler.rs`**:
  - Enforce pure `let` vs. explicit emission (`place`, `attach`, `span`, `seat`).
  - Replace pointer-identity cache keys (`Arc::as_ptr`) in `mirror` (line 1149) and `scatter` (line 1987) with `mesh.content_hash`.
  - Implement lexical `paint`/`group`/`bounds` stack decoupled from `TransformNode` kinematic parentage (fixing Idea #1's distal-port `joint` bug).
  - Replace `drop` with local-BVH `project` and directional mesh-to-mesh `seat` sweep (with outward-normal sign convention & `max_tilt` clamp + 2nd-pass translational re-seat).
- **Test Gate:** `cargo test -p studio-ir` — unit tests for: (a) distal `joint` attachment moving at `t=0.5` while preserving lexical `paint` and `group` path; (b) non-uniform parent scale (`sx=3, sy=1, sz=1`) NOT shearing attached child; (c) odd-parity `mirror` preserving `det=+1` and outward normals; (d) `seat` on 30° sloped plane aligning upright without inversion; (e) `let` without `place` producing 0 instances.

#### PR-5: Scene-Level Compile-Time Spatial Verifier (`studio-ir`)
- **`crates/studio-ir/src/verify.rs`** *(new module)*:
  - Broad-phase AABB BVH overlap + pre-batch quantized pair-cache deduplication + deterministic Rayon execution + `contact_pairs` contact-band filtering + footprint floating check + auto-suggested signed `view(cuts=...)` generation.
- **`crates/studio-ir/src/compiler.rs`** & **`query.rs`**:
  - Invoke `verify_world(&world, &verify_cfg)` at end of `compile_at()` and store `world.verify: VerifyReport`; expose `SpaceIndex::verify_json()`.
- **Test Gate:** `cargo test -p studio-ir` — deterministic repeatability test (run 10× with Rayon, byte-identical JSON output); test grid of 64 chairs deduplicates narrow-phase to 1 unique pair; verify `< 20 ms` on 50k-tri scene.

#### PR-6: Wave 2 Layered `mat`, `GpuMatParams` & Subject-Relative `rig` (`studio-ir`)
- **`crates/studio-ir/src/material.rs`** *(extracted/new module)*:
  - Resolve `mat extends`, `base` presets, sequential `layer` composition (with coupled `coat`/`emit`/`trans` attenuation), and `grime`/`wear`/`dust` lowering into `MaterialIr { wgsl_body, param_slots: Vec<[f32; 4]>, ... }`.
  - Update `CompiledWorld::shader_hash()` to hash topology (`wgsl_body`, `deform_wgsl_body`, `response_mode`) without raw `param_slots`.
- **`crates/studio-ir/src/rig.rs`** *(new module)*:
  - Implement `rig` compilation: subject sphere extraction, subject-excluded 5-ray conservative `auto_clear`, and post-pull-in `ev`/`ratio` calibration against unified `A(r) = (1-r^2)^2 / (0.15 + 4 r^2)`.
- **Test Gate:** `cargo test -p studio-ir` — editing `rough`/`color` literal keeps `shader_hash()` identical; `grime 1.0` over coated emissive metal sets effective `coat=0, emit=0`; `rig` placed inside a small room pulls clear of walls without hitting the subject and preserves constant irradiance at subject surface.

#### PR-7: Shared WGSL Core & `studio-pathtrace` Feature Parity (`studio-render`, `studio-pathtrace`)
- **`crates/studio-render/src/common.wgsl`** *(new shared include)*:
  - Consolidate `safeDiv`, `safeNorm3`, noise functions, unified light attenuation (`0.15`), `evalGGX`, `agxTonemap`, and `evalResponse`.
- **`crates/studio-pathtrace/src/lib.rs`** & **`pathtrace.wgsl`**:
  - Inject `// MATERIAL_CASES` + `GpuMatParams` + `MeshSurfaceStats` + `tex_array` + `envmap` bindings (pipeline cached by `world.shader_hash()`).
  - Add `PtTriAttr` buffer carrying `local_pos`, `ao`, `curv`, `mesh_id`.
  - Add `cuts_min`/`cuts_max` clipping in `traceRay`, raise light cap to 32, unify attenuation to `0.15`.
- **Test Gate:** `cargo test -p studio-pathtrace` — parity test rendering a procedural layered material + HDRI + section cut + point light in both `studio-render` and `studio-pathtrace` (verifying non-NaN output and mean luminance agreement within tolerance).

#### PR-8: Intrinsic AOVs & Demodulated Stylized `response` (`studio-render`, `studio-pathtrace`)
- **`crates/studio-render/src/lib.rs`** & **`studio.wgsl`**:
  - Add `RenderMode::{AovDirect=9, AovShadow=10, AovIndirect=11}` and `ResponseUniforms`.
  - Wire `GpuInstance.mat_meta[2] = inst.mesh_id` and bind `mesh_stats` + `mat_params` storage buffers in `bgl_scene`.
  - Refactor `fsMain` to compute pre-albedo `E_direct`, `E_indirect`, `L_spec`, `vis_ratio` cleanly; apply `evalResponse` inline per MSAA sub-sample; add optional `Rgba8Unorm` normal+ID attachment (`12 B/sample` total <= 32 B/sample WebGPU limit) for `fsFinish` `ink` outlines when `ink_width > 0`.
- **`crates/studio-pathtrace/src/lib.rs`** & **`pathtrace.wgsl`**:
  - Add `pass_mode` (`albedo|normal|direct|shadow|indirect|final`) and `ResponseUniforms` to `PtUniforms`.
  - Implement bounce-0 pre-albedo separation (`E_direct`, `E_indirect` with unit diffuse throughput, `L_spec`, `L_emit`) and 2×2 stratified sub-pixel locked-primary resolve for `response != pbr` (keeping `response == pbr` 100% unbiased jittered).
- **Test Gate:** `cargo test -p studio-render -p studio-pathtrace` — verify black `#000000` matte cube under `response toon` produces zero NaN / zero halo bias; verify `pass=albedo|normal|direct|shadow|indirect` output valid non-NaN buffers on both backends; verify `maxColorAttachmentBytesPerSample <= 12` under default WebGPU limits.

#### PR-9: Hierarchy, Joint Animation & Rig Export Parity (`studio-export`)
- **`crates/studio-export/src/gltf.rs`**:
  - Export `CompiledWorld::nodes` as parent-child glTF node hierarchy; emit joint rotation animation tracks when `timeline.duration > 0` and animated joints exist; add `KHR_lights_punctual` extension for sun + rig/local lights; preserve `extras.studio_v2_*` metadata.
- **`crates/studio-export/src/usd.rs`**:
  - Export nested `Xform` hierarchy and `xformOp:rotateXYZ.timeSamples` for animated joints; align `SphereLight` intensity scaling with unified `0.15` calibration.
- **Test Gate:** `cargo test -p studio-export` — validate generated `.glb` binary JSON structure (valid parent-child node indices, `KHR_lights_punctual`, animation samplers) and `.usda` syntax.

#### PR-10: CLI, PyO3 Bindings & Python Agent Tool Surface (`studio-cli`, `studio-py`, `python/spatial_studio`)
- **`crates/studio-cli/src/main.rs`**:
  - Add `--pass albedo|normal|direct|shadow|indirect|final` and `--verify` / `--verify-json <path>` flags to `render`/`build` subcommands.
- **`crates/studio-py/src/lib.rs`**:
  - Include compact `verify` summary + top issues (with `suggested_view.cuts`) in `stats_dict` returned by `build`/`add`/`edit`; add `pass_name` parameter to `set_view` and `pathtrace_png`; add `query_verify()` returning full `VerifyReport` JSON.
- **`python/spatial_studio/tools.py`** & **`docs/LANGUAGE.md`**:
  - Add `pass_name: str | None = None` (`pass` in tool schema) to `StudioToolkit.view(...)` and `verify: bool = False` to `StudioToolkit.query(...)`; surface `VerifyReport` error/warning summary directly in `_format_summary` so agents immediately see collisions/floating parts and suggested cut planes after every `build`/`add`/`edit`.
  - Update `docs/LANGUAGE.md` to `.studio` v2 reference syntax.
- **Test Gate:** `pytest python/tests` — end-to-end tests running Example A (`Lamp` on sloped `Desk`), verifying `build()` returns `verify.status == "ok"`, introducing an intentional 15 mm overlap returns `V001` with valid `suggested_view.cuts`, rendering all 6 `pass=` AOVs in both raster and pathtrace, and exporting valid `.glb`/`.usda`.

---

## 6. Verification & Performance Targets

| Metric | Target Budget (Desktop / Headless CPU+GPU) | Verification Method |
| :--- | :--- | :--- |
| Incremental `edit` (material literal / rig EV tweak) | `< 15 ms` compile, **0** WGSL pipeline rebuilds | Assert `shader_hash` unchanged + `compile_ms` in Rust bench |
| Compile-time BVH Verifier (`studio-ir::verify`) | `< 25 ms` on 50k-tri / 100-part scene (Rayon) | Benchmark with deterministic pair-dedup + `C_scene = 250_000` |
| Determinism across threads & runs | 100% bit-identical `VerifyReport` JSON & `content_hash` | 10× repeated compile test under `rayon` |
| Raster `view(pass=...)` + `response toon/ink` | `<= 12 B/sample` color attachments (WebGPU baseline `32`) | Explicit wgpu default-limits device test (no optional features) |
| Dual-Backend Parity (`studio-render` vs `studio-pathtrace`) | Same `evalMaterial`, `edge`/`cavity`, `cuts`, `0.15` atten, 32 lights, 6 AOVs, `response` | Automated parity test suite in PR-7 & PR-8 |
