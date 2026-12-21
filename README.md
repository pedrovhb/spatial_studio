# Spatial Studio

**High-ceiling 3D & 4D procedural modeling, WebGPU PBR + path-traced look-dev, and multimodal agent perception studio.**

Spatial Studio is a standalone, deliberately engineered Rust + Python studio built for frontier multimodal and streaming agents (including OpenAI Skydive WebRTC + `STIME` temporal loops and turn-based MCP agents). It pairs a layered declarative `.studio` language, content-addressed incremental DAG compilation, pure-Rust organic & hard-surface geometry kernels, a native `wgpu` PBR + compute path-tracing engine, exact BVH spatial queries, and glTF 2.0 / OpenUSD / WebGL2 export—plus a **strictly opt-in** image-generation & look-dev workflow when you want concept paintover, diegetic 2D art, thick 3D sculpted cutouts, or HDRI lighting.

## Visual Highlights

| Oblique A/B: Alpha Card vs Thick 3D `cutout_mesh` | Blockout → Paintover → Final 3D Airship Bridge | Concept Pre-Vis → Final 3D Luthier Workshop |
| :---: | :---: | :---: |
| ![Iron Cutout A/B](docs/images/iron_3d_ab.png) | ![Airship Bridge Final](docs/images/airship_final.png) | ![Luthier Workshop Final](docs/images/luthier_final.png) |

## Architecture

```
.studio source (const, fn, tex, image, mat, def, scene)
   │
   ▼
studio-lang       Unified parser (with `\` & multiline `(...)`), unit-aware evaluator,
                  incremental editor, strict-typed NaN-safe WGSL emitter
studio-canvas2d   Deterministic 2D vector/procedural decal rasterizer (tiny-skia) +
                  external PNG/JPEG/RGBA `image` loader (crop, linear data maps)
studio-geom       Beveled primitives, Catmull-Clark SubD & creased lofts, SDF smooth CSG +
                  Surface Nets, elliptical tapered tubes, cloth drape (XPBD), Poisson scatter,
                  image-driven 3D `relief_mesh` & watertight beveled `cutout_mesh`,
                  parallel vertex AO/curvature baking, 32-byte GPU SAH BVH with UVs
   │
   ▼
studio-ir         Content-addressed blake3 incremental DAG + texture/HDRI/scatter cache,
                  4D time (t) evaluator, and exact BVH SpaceIndex (measure, overlap, ray pick)
   │
   ├──▶ studio-render      Native wgpu PBR rasterizer (clearcoat, Fresnel glass, SSS, bump,
   │                       tangent-space `normal_map`, `matcap`, `alpha_cut` shadows, colored
   │                       emission, equirectangular HDRI IBL + skybox, GPU vertex deformation,
   │                       section-cut pochè shading, sun PCF + local shadows, GTAO, bloom,
   │                       AgX, diagnostic views, 2x2 sheets, turntables)
   ├──▶ studio-pathtrace   Progressive WGSL compute BVH path tracer (textured UV sampling,
   │                       colored emission, bilateral denoiser + AgX)
   ├──▶ studio-export      glTF 2.0 (.glb), OpenUSD (.usda), standalone offline HTML viewer
   ├──▶ studio-cli         `spatial-studio` CLI (`render`, `sheet`, `pathtrace`, `turntable`,
   │                       `play`, `export`, `query`, `bench`)
   └──▶ studio-py          PyO3 native module (`spatial_studio._core`) + Python package:
                           pure-procedural 5-tool agent surface (`build`, `add`, `edit`, `view`,
                           `query`), strictly opt-in 6th `imagine` look-dev tool, JSONL replay,
                           Skydive adapter, MCP server, FastAPI + WebSocket hybrid WebGPU/WebGL2
                           web IDE (`spatial-studio serve`), and optional Blender Cycles bridge
```

## Quick Start

### 1. Build Rust CLI & Run Tests

```bash
cargo test --workspace --exclude studio-py
cargo build --release -p studio-cli
```

### 2. Install Python Extension & Web IDE Dependencies

```bash
pip install -e ".[web,dev]"
maturin develop --release
pytest tests/
```

### 3. Launch the Hybrid Web Studio IDE & Live Agent Watch Server

```bash
# Default pure-procedural 5-tool server on http://127.0.0.1:8765 (no API keys needed)
spatial-studio serve --port 8765 --scene examples/challenge_1_orrery.studio

# Optional: pre-load a recorded .jsonl agent replay to step/play live in the browser
spatial-studio serve --port 8765 --watch-replay session_replay.jsonl

# Strictly opt-in: enable the 6th `imagine` look-dev / paintover tool (requires OPENAI_API_KEY)
spatial-studio serve --port 8765 --enable-image-gen
```

Features included with zero frontend build step or external CDN dependencies:
- **Hybrid 3D Viewport:** Switch seamlessly between server-rendered WebGPU PBR (`Lit`, `Clay`, `Normal`, `Wire`, `AO`, `Curv`, `Depth`, `Sheet`, `Path Trace`) and a local **60 FPS WebGL2 `.glb` orbit viewer** with bidirectional camera pose & section-cut sync.
- **Live `.studio` IDE & 4D Timeline:** Edit `.studio` code with `Ctrl/Cmd+Enter` incremental rebuilds, scrub/play 4D `timeline` animations, slice interiors with bidirectional `±X/±Y/±Z` section cuts, click objects for exact BVH ray-pick, browse/focus the scene hierarchy, and export `.glb`, `.usda`, `.html`, `.png`, `.studio`, or `.jsonl`.
- **Live Agent Watch Mode (HTTP MCP):** External MCP or REST agents posting JSON-RPC 2.0 requests to `http://127.0.0.1:8765/mcp` (or `/api/sessions/<sid>/mcp`) stream every `build`, `add`, `edit`, `view`, and `query` live into all connected browser viewers.

### 4. Rust CLI Usage

```bash
# Single PBR or diagnostic render (lit, clay, wire, albedo, rough, normal, ao, curv, depth)
spatial-studio render examples/b3_apothecary_workbench.studio -o out.png --mode lit

# Thick 3D beveled cutout_mesh A/B & stylized Ligne Claire Airship Bridge examples
spatial-studio render examples/iron_cutout_ab.studio -o iron_cutout_ab.png
spatial-studio render examples/airship_bridge/final_bridge.studio -o airship_bridge.png

# 2x2 turnaround contact sheet (Front / Right / Top / 3/4 Hero)
spatial-studio sheet examples/b1_organic_sculpt.studio -o sheet.png

# Native WGSL compute path-traced look-dev
spatial-studio pathtrace examples/b3_apothecary_workbench.studio -o pt.png --spp 32 --bounces 5

# 360-degree parallax turntable & 4D animation sequence
spatial-studio turntable examples/b2_courtyard_facade.studio -o frames_tt/ --frames 12
spatial-studio play examples/b4_animated_harbor.studio -o frames_4d/ --t0 0 --t1 6 --frames 16

# Export glTF 2.0 (.glb), OpenUSD (.usda), or standalone offline HTML viewer
spatial-studio export examples/b3_apothecary_workbench.studio -o scene.glb
spatial-studio export examples/b3_apothecary_workbench.studio -o scene.usda
spatial-studio export examples/b3_apothecary_workbench.studio -o viewer.html

# Exact BVH spatial query & incremental DAG benchmark
spatial-studio query examples/b3_apothecary_workbench.studio --path ""
spatial-studio bench examples/b3_apothecary_workbench.studio
```

### 5. Python Agent API (Pure 5-Tool Default + Opt-In Look-Dev)

```python
from spatial_studio import StudioSession, SkydiveStudioAdapter, McpStudioServer

# Default: pure-procedural 5-tool surface (`build`, `add`, `edit`, `view`, `query`), zero API keys
session = StudioSession(width=768, height=768)
res = session.build(open("examples/b3_apothecary_workbench.studio").read())
print(res.text)

# Inspect silhouettes, contact geometry, and GPU path-traced look-dev
sheet = session.view(mode="sheet")
info = session.query(path="")
pt = session.view(mode="pathtrace", spp=16)

# Export deterministic action replay log & glTF/USD assets
session.replay.save("session_replay.jsonl")
session.query(export_path="apothecary.glb")
```

To opt into the 6th `imagine` tool (concept pre-vis, viewport blockout paintover, 2×2 PBR splitting, 3-EV chrome-ball HDRI unwrapping, and RGBA atlas slicing):

```python
from spatial_studio import ImageGenConfig, StudioSession

session = StudioSession(image_gen=ImageGenConfig(enabled=True))
```

## Documentation
- **[docs/LANGUAGE.md](docs/LANGUAGE.md)** — Complete `.studio` DSL specification (including `image`, `normal_map`, `matcap`, `relief_mesh`, `cutout_mesh`, `alpha_cut`, and `sky { hdri: ... }`).
- **[docs/IMAGE_WORKFLOW.md](docs/IMAGE_WORKFLOW.md)** — Strictly opt-in image generation, Blockout→Paintover, Concept-First, and 3D `cutout_mesh` look-dev guide.
- **[docs/IMAGE_GEN_SPIKE.md](docs/IMAGE_GEN_SPIKE.md)** — Quantitative empirical benchmarks across 18 image-generation and `/v1/images/edits` probes.
