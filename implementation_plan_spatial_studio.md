# Implementation Plan: Standalone High-Ceiling 3D & 4D Agent Studio

## 1. Objective

Design and build a standalone, cleanly architected 3D/4D authoring, rendering, and perception studio in its own repository—decoupled from `pedrovhb/skydive`—engineered to give frontier multimodal models a dramatically higher geometric, material, lighting, and temporal ceiling without sacrificing the sub-second feedback loop and token efficiency that made the `wgpu` prototype effective.

### Locked-in Design Decisions
1. **Hybrid Core Architecture:** A fast custom `wgpu` native engine as the primary interactive runtime, paired with **first-class glTF 2.0 & OpenUSD export** and **on-demand path-traced look-dev** (built-in WGSL compute path tracer plus an optional persistent headless Blender Cycles bridge).
2. **Layered Authoring Interface:** A compact, surgical-edit-friendly **declarative scene DSL** for hierarchy, instancing, and composition, layered over rich **procedural expressions (SDFs, SubD, bevels, profile sweeps, surface scattering, physics settling, multi-channel PBR shaders)** and an integrated **2D procedural texture & decal canvas**.
3. **Full 3D + 4D Studio (Transport-Agnostic):** High-realism static assets, explorable worlds, and time-parameterized (`t`) animation/kinematics—exploiting **Skydive's native WebRTC motion perception (`STIME`)** via parallax turntables and live motion clips while also exposing a clean **turn-based multimodal / MCP adapter** for any frontier model.

---

## 2. Core Architectural Lessons Carried Forward (and Broken Cleanly)

Analysis of the prototype (`examples/canvas/solid/` and `QUESTIONS.md`) surfaced four structural limits that a clean-slate repo should solve at the foundation:

| Prototype Bottleneck | Observed Impact | Clean-Slate Architectural Solution |
| :--- | :--- | :--- |
| **Whole-library recompilation** (`Compiler.build` re-expands all definitions on every edit) | 29.4 s of 36.5 s local tool time (>80%) spent on CPU geometry rebuilds vs. 0.75 s GPU render | **Content-addressed incremental DAG compiler** (keyed by AST hash + param tuple) with persistent GPU arena buffers |
| **Monolithic shader recompile** (`// PATTERNS` injected into `studio.wgsl` per unique mask set) | Pipeline stalls on material edits; constant scalar `rough`/`metal` limits realism | **Parametric multi-channel PBR uber-pipeline + modular WGSL material slots** + bindless/arrayed 2D textures & uniform updates (<1 ms edits) |
| **CPU AABB contact & brute-force raycasting** (`view.py`) | False-positive contact reports on rotated/hollow meshes; no surface-aware placement | **Shared BVH acceleration structure** powering exact ray picking, `drop`/contact queries, Poisson surface `scatter`, and GPU compute path tracing |
| **Static single-frame feedback** | Single viewpoint hides back faces; leaves Skydive's temporal motion perception unused | **First-class `t` evaluation + fast multi-frame bursts** (parallax/turntable orbits and `play` animation clips over `FrameTrack`) |

---

## 3. System Architecture & Module Layout

### 3.1 Layered Pipeline

```mermaid
flowchart TB
    subgraph Authoring["1. Layered Authoring Surface"]
        DSL["Declarative Scene DSL (.studio)\nHierarchy · Params · Time (t) · Joints"]
        GEO["Geometry Kernels\nCAD/CSG · SDF · SubD · Sweeps · Scatter · Settling"]
        MAT["Material & 2D Canvas\nMulti-channel PBR · Noise/Voronoi · 2D SVG/Procedural Textures"]
    end

    subgraph Core["2. Content-Addressed Engine Core (Rust + PyO3 / CLI)"]
        DAG["Incremental DAG Compiler & Validator\nAST Hash · Static vs. Dynamic (t) Split"]
        IR["Canonical Scene IR\nMeshes · Baked AO/Curvature · BVH · Rig Tracks · PBR Materials"]
    end

    subgraph Backends["3. Execution & Export Backends"]
        WGPU["Interactive wgpu Rasterizer (<20 ms)\nIBL · CSM + Local Shadows · GTAO · Refraction · AgX"]
        PT["On-Demand Path Tracer (0.5–2 s)\nWGSL Compute BVH Path Tracer (primary) / Optional Cycles Daemon"]
        EXP["Standard Exports\nglTF 2.0 · OpenUSD (.usda/.usdc) · Standalone WebGPU HTML · MP4"]
    end

    subgraph Agents["4. Agent Perception & Control Harnesses"]
        TOOLS["Compact Tool Surface\nbuild · edit · add · view · query · render_hq"]
        SD["Skydive WebRTC Adapter\nLive Parallax Turntables · STIME 4D Play Clips"]
        TB["Turn-Based / MCP Adapter\nStandard Multimodal LLMs · Deterministic Replay Log"]
    end

    DSL & GEO & MAT --> DAG --> IR
    IR --> WGPU & PT & EXP
    WGPU & PT --> TOOLS
    TOOLS --> SD & TB
```

### 3.2 Implementation Stack Recommendation

* **Core Engine in Rust** (`crates/` workspace) with **thin Python bindings (`pyo3` / `maturin`)** and a standalone CLI:
  * **Why Rust for the core:** Native `wgpu` without Python wrapper overhead; blazing-fast SDF evaluation + Dual Contouring/Marching Cubes; Catmull-Clark SubD; BVH construction (`bvh` / custom SAH BVH shared directly with WGSL storage buffers); parallel mesh AO/curvature baking (`rayon`); zero-copy GPU buffer management; and clean **WASM/WebGPU compilation** so the exact same renderer compiles for self-contained browser viewers!
  * **Why Python at the outer layer:** Effortless integration with `skydive` WebRTC sessions, MCP servers, OpenAI/Anthropic SDKs, evaluation harnesses, and optional headless Blender Cycles orchestration.
  * **CSG Kernel:** Wrap `manifold` (C++ `manifold3d` via Rust FFI or existing C API) for guaranteed watertight exact booleans, `CrossSection.offset` (2D bevels/fillets), and hull operations.
  * **Coordinate & Unit Standard:** **Right-handed, Y-up, meters** (matching glTF 2.0, OpenUSD `metersPerUnit = 1.0`, physical PBR light falloff, and gravity $9.81\text{ m/s}^2$), with **optional unit suffixes in the DSL** (`12cm`, `5mm`, `2.5m`, `45deg`) compiled directly to meters/radians so agents can think naturally at any scale (miniature vial to city harbor) without arithmetic unit bugs.

### 3.3 Proposed Repository Structure

```text
<repo-name>/
├── Cargo.toml                  # Rust workspace root
├── pyproject.toml              # Python package (maturin/pyo3) + agent harnesses
├── crates/
│   ├── studio-lang/            # Lexer, lossless parser (exact spans for surgical edit), AST, expression compiler
│   ├── studio-geom/            # Primitives, bevels, profile sweeps, Manifold CSG, SDF + Dual Contouring, SubD, scatter, catenary/drop, AO/curvature baker
│   ├── studio-canvas2d/        # Deterministic 2D procedural/vector texture & decal rasterizer (resvg/tiny-skia) -> GPU texture atlas
│   ├── studio-ir/              # Canonical Scene IR, content-addressed DAG cache, static vs. time-varying (t) evaluator, BVH spatial index
│   ├── studio-render/          # Native wgpu PBR rasterizer (IBL, CSM, local shadow atlas, OIT/transmission, GTAO, AgX) + diagnostic passes
│   ├── studio-pathtrace/       # WGSL compute BVH path tracer (GGX, NEE, MIS, progressive accumulation, edge-stopping denoiser)
│   ├── studio-export/          # glTF 2.0 (with KHR_materials_*, animations), OpenUSD (.usda), standalone WebGPU HTML gallery, MP4 encoding
│   └── studio-py/              # PyO3 module exposing Engine, Session, Frame/Clip rendering, Spatial Queries, Replay
├── python/
│   └── studio/
│       ├── tools.py            # Canonical agent tool schemas & validation (build, add, edit, view, inspect, render_hq)
│       ├── replay.py           # Deterministic event log, byte-exact source & perceptual/exact pixel verification
│       ├── adapters/
│       │   ├── skydive.py      # Skydive WebRTC FrameTrack adapter (parallax turntables, STIME 4D clip streaming, capture_ntp_ms binding)
│       │   ├── mcp.py          # MCP server / turn-based multimodal agent adapter
│       │   └── cycles.py       # Optional persistent headless Blender 5.x GPU Cycles look-dev bridge (via USD/glTF)
│       └── benchmarks/         # Standardized eval suites (hero organic, hard-surface, architectural interior, 4D animation)
├── docs/
│   ├── LANGUAGE.md             # Concise DSL spec + agent prompt card
│   ├── ARCHITECTURE.md         # IR, DAG caching, rendering & path-tracing pipeline
│   └── BENCHMARKS.md           # Latency, token, and visual-fidelity measurements
└── tests/                      # Rust unit/golden tests + Python replay & export round-trip tests
```

---

## 4. Detailed Subsystem Design

### 4.1 Layered Authoring Language (`.studio` DSL)

Preserve everything that made `.scene` extraordinarily token-efficient (concise whitespace-delimited statements, `mat`/`def`/`scene` top-level blocks, forward references, `for`/`if`/`let`, lossless source spans for `edit`), while adding the six high-ceiling layers:

1. **Hard-Surface Precision:**
   * `bevel=` on `box`, `cyl`, and `extrude` (including 2D corner rounding via `CrossSection.offset` and chamfered end caps).
   * `loft` / `sweep_profile`: sweep an arbitrary 2D cross-section polygon along a 3D Catmull-Rom or parametric curve with twist and scale expressions of `u`.
   * `shell thickness { ... }`: hollow out any solid into a thin-walled vessel or room shell.
2. **Organic Geometry (SDF + SubD):**
   * `sdf M res=... { ... }`: implicit surface block supporting `ball`, `box`, `capsule`, `torus`, `cone`, `smin(k)` (smooth union), `sdiff(k)` (smooth subtract), `sinter(k)` (smooth intersect), `round(r)` (universal fillet), `onion(t)`, `mirror(x|y|z)`, and `displace(expr)` using 3D `fbm`/`voronoi`. Polygonized via Dual Contouring (preserving sharp features where needed) into a watertight `Manifold` mesh.
   * `subd M levels=2 { verts ...; quads ...; crease ... }`: Catmull-Clark subdivision surfaces with per-edge crease weights for hero furniture, vessels, vehicles, and organic shells.
3. **Procedural Composition, Growth & Settling:**
   * `scatter target count=N [min_dist=...] [slope_max=...] [align=normal|up] [mask=expr] [seed=S] { ... }`: Poisson-disk sampling directly on any named solid/terrain surface via the BVH.
   * `drop [max_dist=...] { ... }`: raycasts placement(s) along `-Y` onto existing support geometry so props sit flush with zero floating or manual height math.
   * `catenary M r ax ay az bx by bz sag`: exact hyperbolic-cosine hanging ropes, chains, cables, and lantern lines.
   * `branch` (procedural branching skeleton + tapered bark mesh) & `foliage` (alpha-tested instanced leaf cards) for realistic trees, vines, and shrubs.
   * `drape` (fast deterministic XPBD cloth relaxation over underlying colliders) for tablecloths, banners, awnings, and curtains.
4. **Multi-Channel Programmable PBR Materials:**
   * Block-form `mat` (keeping 1-line shorthand for simple materials) with full channel expressions compiled to WGSL:
     * `color` (with `ramp(t, c0, c1, ...)`), `rough`, `metal`, `bump`, `emit`, `coat`, `coat_rough`, `trans` (transmission), `ior`, `absorb`, `sss` (subsurface weight/tint), `alpha_cut`.
     * Rich shader inputs: local `(x, y, z)`, world `(wx, wy, wz)`, world normal `(nx, ny, nz)`, `uv (u, v)`, **baked vertex `ao` & `curv`**, time `t`, and procedural primitives: `noise`, `fbm`, `ridged`, `voronoi` (`dist`, `edge`, `cell`), `brick`, `weave`.
5. **Integrated 2D Procedural Texture & Decal Layer (`tex`):**
   * `tex name 512 { ... }`: deterministic 2D vector/procedural canvas (reusing clean SVG-like drawing ops: `path`, `rect`, `circle`, `linear`/`radial` gradients, `text`, procedural patterns) compiled once into a GPU RGBA texture array.
   * Sampled in any `mat` via `sample(name, u, v)` or projected onto any solid via `decal tex_name ...`—solving signage, book covers, stained glass, frescoes, tile mosaics, and leaf alpha cards cleanly.
6. **First-Class 4D Time (`t`) & Articulated Kinematics:**
   * `t` (seconds) is a built-in scalar available in transforms, `light` intensity/color, `camera` paths, material expressions, and `joint` rotations.
   * `joint name pivot=(x,y,z) axis=(ax,ay,az) angle=expr(t) { ... }`: hierarchical kinematic chains evaluated per-frame on the lightweight scene graph *without* re-meshing static geometry.
   * `timeline duration=12 loop=true`: scene-level animation metadata for playback, MP4 export, and glTF/USD animation tracks.

### 4.2 Dual-Mode Rendering Engine (`wgpu` Raster + Path-Traced Look-Dev)

* **Primary Interactive Rasterizer (`studio-render`, target <20 ms at 768×768):**
  * **Physical Sky & IBL:** Procedural Nishita atmospheric sky (or studio softbox dome for isolated `def` previews) pre-convolved into a PMREM environment cubemap + BRDF LUT for physically accurate specular/diffuse IBL.
  * **Shadows:** 3-cascade Cascaded Shadow Maps (CSM) for directional `sun` + shadow atlas for the top 8 shadow-casting local `light`s (point/spot/area approximations), eliminating light bleed through walls.
  * **Material & Optical Effects:** Multi-channel PBR (metallic-roughness + clearcoat + sheen/SSS approximation), screen-space refraction / weighted blended OIT for transparent/transmissive glass & water, Ground-Truth Ambient Occlusion (GTAO), ACES / AgX tone mapping, and subtle bloom.
  * **Baked Geometry Attributes:** Every compiled `Mesh` automatically computes **vertex ambient occlusion** (short-range BVH hemisphere rays) and **discrete mean curvature** once on build (cached by content hash), feeding `ao` and `curv` straight into vertex attributes.
  * **Diagnostic Render Modes (`view`):**
    * `lit` (default PBR raster), `clay` (neutral matte clay + AO + subtle edge creases for pure silhouette/form critique), `wire` (clay + wireframe overlay), `sheet` (2×2 orthographic front/right/top + 3/4 turnaround grid in one frame), `gbuf albedo|rough|normal|ao|depth`.
* **On-Demand Path-Traced Look-Dev (`studio-pathtrace`, target 0.5–2.0 s):**
  * **Primary:** Native **WGSL Compute Path Tracer** operating directly on the exact same GPU vertex/index/material buffers + flattened SAH BVH (GGX importance sampling, Next-Event Estimation, Multiple Importance Sampling, true glass refraction/caustic approximation, multi-bounce GI, progressive accumulation + à-trous edge-stopping denoiser). Runs zero-dependency on the same Vulkan/Metal/DX12 device!
  * **Optional Ceiling Escape Hatch:** Persistent headless Blender 5.x GPU Cycles worker (`adapters/cycles.py`) fed by our OpenUSD/glTF exporter for extreme offline film renders (volumetrics, displacement, arbitrary Cycles nodes).

### 4.3 Agent Interface & Skydive Temporal Superpowers

Keep the agent tool surface compact, orthogonal, and low-overhead (building on why 4 tools outperformed verbose APIs in `QUESTIONS.md`):

| Tool | Role | Key Enhancements Over Prototype |
| :--- | :--- | :--- |
| `build(code)` | Define/replace one or more `tex`, `mat`, `def`, `scene` blocks | Incremental DAG rebuild; automatic hero framing; optional **auto-turntable micro-burst** in Skydive mode |
| `add(name, code)` | Append statements to a `def` or `scene` block | Zero full-scene rebuild for unaffected assets |
| `edit(name, find, replace)` | Surgical substring patch with exact span validation | Instant (<1 ms) GPU update when only uniform/transform/material scalars change |
| `view(name, code)` | Inspect asset or scene (`camera`, `orbit`, `focus`, `plan`, `cut`, `clay`, `sheet`, `gbuf`, `turntable`, `play t0 t1 fps`, `pathtrace spp`, `source`, `list`) | Combines diagnostic modes, **live streamed motion (`turntable`/`play`)**, and on-demand path tracing |
| `query(code)` | Exact geometric & spatial queries (`measure`, `contacts`, `clearance`, `pick x y`, `raycast`, `stats`) | Exact BVH mesh-level contact & clearance (fixing AABB false positives) + structured numeric returns |

* **Skydive Motion-Perception Integration (`adapters/skydive.py`):**
  * **Parallax / Turntable Bursts:** On `view(def, "turntable")` (or configurable auto-orbit on new hero assets), render 8–12 frames smoothly across 360° (taking ~150 ms total on GPU) and submit them via `FrameTrack` with calibrated `STIME` increments so Skydive perceives genuine 3D parallax and sees all sides before moving on.
  * **Live 4D Animation Critique:** `view("scene", "play 0 4 fps=12")` evaluates dynamic transforms/joints/materials across $t \in [0, 4]$ without re-meshing static geometry and streams the clip over WebRTC so the model can judge motion, easing, collisions, and camera choreography directly.
* **Turn-Based / MCP Adapter (`adapters/mcp.py`):**
  * Exposes the identical tool suite over MCP / standard JSON tool calling; `turntable` and `play` automatically degrade gracefully into a 2×2 or 3×3 contact-sheet strip (or keyframe grid) for stateless image-only VLMs.

---

## 5. Verification, Controls & Benchmarks

Every milestone is gated by deterministic, automated verification:

1. **Determinism & Replay Invariants:**
   * Byte-exact `.studio` source reconstruction and canonical Scene IR hashing across repeated builds.
   * Exact-pixel replay on identical GPU adapter + bounded perceptual tolerance (SSIM / PSNR) across hardware vs. software Vulkan (`lavapipe`) and across native `wgpu` vs. browser WebGPU viewer.
   * Deterministic seeded RNG for `scatter`, `rand`, `drape`, and path-tracer Sobol/PCG sequences.
2. **Performance Budgets (768×768 on desktop Vulkan GPU, e.g., RX 5700 XT class):**
   * Camera / `view` / `t`-scrub frame: **< 15 ms** (enabling 12–15 fps Skydive turntable & `play` bursts).
   * Single-material or single-def incremental edit on a 5,000-part / 1M-triangle scene: **< 50 ms** (vs. ~1.8 s full rebuild in prototype).
   * On-demand WGSL path trace (64 spp + denoise): **< 2.0 s**.
3. **Export Round-Trip Verification:**
   * Automated `gltf-validator` pass on exported `.glb` (meshes, PBR materials, clearcoat/transmission extensions, textures, skeletal/transform animations).
   * OpenUSD (`usdchecker` / `pxr` or structural validator) pass on exported `.usda` scenes.
4. **Canonical Visual & Agent Benchmark Suite (`benchmarks/`):**
   * **B1 — Hero Organic Sculpt:** Detailed creature / botanical bust (tests SDF smooth-blending, SubD, multi-channel PBR, turntable 360° consistency).
   * **B2 — Hard-Surface Mechanical / Architectural Detail:** Clockwork or timber-and-stone facade with signage (tests bevels, profile sweeps, `tex` decals, Voronoi masonry, cavity AO).
   * **B3 — Explorable Interior + Exterior World (Apothecary / Harbor benchmark):** Direct apples-to-apples comparison against `QUESTIONS.md` baselines on wall time, call tokens, local tool latency, triangle efficiency, and path-traced visual realism.
   * **B4 — 4D Animated Scene:** Looping dynamic scene (e.g., wind-swept lantern harbor or articulated mechanical automaton) evaluated via Skydive `play` motion stream + exported MP4 & interactive WebGPU viewer.

---

## 6. Phased Implementation Roadmap & Deliverables

Each milestone yields a working, testable vertical slice:

* **Milestone 0 — Repo Scaffold, Language Core & Incremental DAG IR**
  * Initialize standalone Rust + Python (`maturin`/`pyo3`) repo, Nix flake/shell, CI checks.
  * Implement `studio-lang` (lossless parser, unit-aware expressions, `mat`/`def`/`tex`/`scene`, surgical `edit`) and `studio-ir` (content-addressed DAG cache + BVH).
  * *Deliverable:* CLI compiling `.studio` files to verified IR + benchmark proving incremental edit speedup.
* **Milestone 1 — Upgraded Geometry & PBR Raster Engine (`wgpu`)**
  * Implement `studio-geom` (primitives + `bevel`, Manifold CSG, `loft`/`sweep_profile`, `shell`, baked vertex `ao`/`curv`) and `studio-render` (multi-channel PBR, `voronoi`, procedural sky/studio IBL cubemap, CSM sun + local shadow atlas, GTAO, AgX, `clay`/`sheet`/`gbuf` diagnostic modes).
  * *Deliverable:* Native offscreen renderer producing markedly higher-fidelity renders than the prototype on ported `bench.scene` + new realism stress tests.
* **Milestone 2 — Organic Modeling, 2D Textures & Environment Composition**
  * Add `sdf` (smooth booleans, rounding, displacement, Dual Contouring), `subd` (Catmull-Clark with creases), `studio-canvas2d` (`tex` + `decal`), and BVH-backed `scatter`, `drop`, `catenary`, `branch`, and `drape`.
  * *Deliverable:* End-to-end hero organic + cluttered architectural scenes verified with exact BVH `query` contacts/picking.
* **Milestone 3 — On-Demand Path Tracer + glTF 2.0 / OpenUSD / WebGPU Export**
  * Implement `studio-pathtrace` (WGSL compute BVH path tracer + denoiser) and `studio-export` (`.glb`, `.usda`, standalone WebGPU HTML gallery, optional Cycles daemon adapter).
  * *Deliverable:* Single-command switch from 15 ms raster preview to 64-spp path-traced look-dev + validated glTF/USD outputs.
* **Milestone 4 — 4D Time (`t`), Kinematics & Agent Harnesses (Skydive + MCP)**
  * Implement static-vs-dynamic IR split for zero-remesh `t` evaluation, `joint` hierarchies, `turntable` and `play` burst rendering, `adapters/skydive.py` (with `STIME` motion streaming), `adapters/mcp.py`, and deterministic `replay.py`.
  * *Deliverable:* Live Skydive + turn-based benchmark runs across B1–B4 with full timing, token, and visual comparison reports.
