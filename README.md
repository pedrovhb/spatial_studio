# Spatial Studio

**High-ceiling 3D & 4D procedural modeling, WebGPU PBR + path-traced look-dev, and multimodal agent perception studio.**

Spatial Studio is a standalone, deliberately engineered Rust + Python studio built for frontier multimodal and streaming agents (including OpenAI Skydive WebRTC + `STIME` temporal loops and turn-based MCP agents) and browser-based interactive 3D look-dev. It pairs a layered declarative `.studio` language, content-addressed incremental DAG compilation, pure-Rust organic & hard-surface geometry kernels, a `wgpu` PBR + compute path-tracing engine (compiled both natively for CLI/Python agents and to **client-side WebGPU WASM** for the browser), exact BVH spatial queries, and glTF 2.0 / OpenUSD export—plus a **strictly opt-in** image-generation & look-dev workflow when you want concept paintover, diegetic 2D art, thick 3D sculpted cutouts, or HDRI lighting.

## Visual Highlights

| Oblique A/B: Alpha Card vs Thick 3D `cutout_mesh` | Blockout → Paintover → Final 3D Airship Bridge | Concept Pre-Vis → Final 3D Luthier Workshop |
| :---: | :---: | :---: |
| ![Iron Cutout A/B](docs/images/iron_3d_ab.png) | ![Airship Bridge Final](docs/images/airship_final.png) | ![Luthier Workshop Final](docs/images/luthier_final.png) |

## Architecture

```
.studio v2 source (const, fn, tex, image, mat/extends, def/ports/joints, rig, response, verify, scene)
   │
   ▼
studio-lang       Unified parser (with `\` & multiline `(...)`), unit-aware evaluator,
                  incremental editor, strict-typed NaN-safe WGSL emitter + parameter hoisting
studio-canvas2d   Deterministic 2D vector/procedural decal rasterizer (tiny-skia) +
                  external PNG/JPEG/RGBA `image` loader (crop, linear data maps)
studio-geom       Beveled primitives, Catmull-Clark SubD & creased lofts, SDF smooth CSG +
                  Surface Nets, elliptical tapered tubes, cloth drape (XPBD), Poisson scatter,
                  image-driven 3D `relief_mesh` & watertight beveled `cutout_mesh`,
                  parallel vertex AO/curvature/edge/cavity baking, 32-byte GPU SAH BVH with UVs
   │
   ▼
studio-ir         Content-addressed blake3 incremental DAG + texture/HDRI/scatter cache,
                  6-DOF port algebra (`place`/`attach`/`span`/`seat`/`project`), dual-tree
                  kinematic `joint` evaluator, compile-time dual-BVH `verify`, layered `mat`
                  weathering, calibrated `rig` lighting, and exact BVH SpaceIndex
   │
   ├──▶ studio-render      wgpu PBR + stylized `response` rasterizer (`toon`/`cel`/`hatch`/
   │                       `stipple`/`posterize`/`ink` + Sobel outlines, 6 intrinsic AOV passes:
   │                       `final`/`albedo`/`normal`/`direct`/`shadow`/`indirect`, clearcoat,
   │                       Fresnel glass, SSS, bump, `normal_map`, `matcap`, `alpha_cut` shadows,
   │                       HDRI IBL, GPU vertex deformation, section-cut pochè, GTAO, bloom, AgX)
   ├──▶ studio-pathtrace   Progressive WGSL compute BVH path tracer (matching `response` modes,
   │                       6 intrinsic AOV passes, textured UVs, colored emission, denoiser + AgX)
   ├──▶ studio-export      Deterministic hierarchical & animated glTF 2.0 (.glb with `children`,
   │                       joint `animations`, `KHR_lights_punctual`), OpenUSD (.usda with nested
   │                       `Xform`, `.timeSamples`, `UsdLux`), standalone offline HTML viewer
   ├──▶ studio-wasm        wasm-bindgen + WebGPU browser engine (`StudioEngine`, `extract_assets`)
   │                       bundled into `python/spatial_studio/web/wasm/` for direct-to-canvas
   │                       client-side WebGPU raster PBR, progressive compute path tracing,
   │                       BVH picking, Verifier 2.0, and in-browser `.glb` / `.usda` export
   ├──▶ studio-cli         `spatial-studio` CLI (`check`, `render --pass --verify`, `sheet`,
   │                       `pathtrace`, `turntable`, `play`, `export`, `query`, `bench`)
   └──▶ studio-py          PyO3 native module (`spatial_studio._core`) + Python package:
                           pure-procedural 5-tool agent surface (`build`, `add`, `edit`, `view`,
                           `query` with `pass` AOVs & structured `verify`), strictly opt-in 6th
                           `imagine` look-dev tool, JSONL replay, Skydive adapter, MCP server,
                           and zero-GPU FastAPI resource server (`spatial-studio serve`)
```

## Quick Start

### 1. Build Rust CLI & Run Tests

```bash
cargo test --workspace --exclude studio-py
cargo build --release -p studio-cli
```

### 2. Install Python Extension & Web Browser Server Dependencies

Use a virtual environment with Python 3.11 or newer.
The editable install builds the Rust extension with Maturin and packages the prebuilt client-WebGPU WASM bundle (`python/spatial_studio/web/wasm/`).
On NixOS, include the `lib` directory of `vulkan-loader` in `LD_LIBRARY_PATH` when running the native renderer or its tests.

```bash
python -m pip install -e ".[web,dev]"
python -m pytest tests/
```

To rebuild the browser bundle, use `wasm-bindgen-cli` matching the `wasm-bindgen` version in `Cargo.lock`.
Keep the generated `snippets/` directory alongside `studio_wasm.js`.

```bash
./scripts/build_wasm.sh
```

### 3. Launch the Client-Side WebGPU 3D Browser & Live `.studio` IDE

```bash
# Zero-GPU resource discovery & static asset server on http://127.0.0.1:8765
# Automatically scans examples/ recursively for .studio scenes, companion assets, and custom pages
spatial-studio serve --port 8765 --scene examples/v2_surveyor_lookdev.studio

# Scan multiple example / asset roots (repeatable --examples-dir or SPATIAL_STUDIO_EXAMPLES_DIRS)
spatial-studio serve --port 8765 --examples-dir examples --examples-dir /path/to/more_scenes
```

Open Studio on localhost or over HTTPS in a browser with WebGPU and `GPUCanvasContext.getConfiguration()`.
When connecting from a phone, use HTTPS because a plain HTTP address on the local network does not provide a secure context.

- **Single-Engine Client-Side WebGPU (`studio-wasm`):** Compiles `.studio` scenes, preloads companion textures/HDRIs via `extract_assets()`, renders direct-to-canvas WebGPU PBR / stylized / AOV passes (`lit`, `clay`, `wire`, `albedo`, `normal`, `rough`, `ao`, `curv`, `depth`, `direct`, `shadow`, `indirect`), and runs progressive client GPU compute **Path Tracing** (automatically dropping to fast raster while orbiting and resuming path-trace accumulation on release).
- **Auto-Discovered 3D Resource Browser & Visual Gallery (`G`):** Recursively discovers `.studio` scenes (including nested folders like `examples/airship_bridge/`), companion images, and 3D meshes across one or more roots with live refresh, client-captured scene previews, category filtering, keyboard stepping (`[`/`]` or `J`/`K`), and an image lightbox.
- **Live `.studio` IDE, 4D Timeline & Direct Browser Export:** Edit `.studio` code with `Ctrl/Cmd+Enter` live client recompilation, switch v2/v2.1 screens & named cameras, toggle Bloom & background modes, slice interiors with bidirectional `±X/±Y/±Z` section cuts, scrub/play 4D `timeline` animations, click **Verifier 2.0** findings to focus the camera directly onto problem coordinates, and export `.glb`, `.usda`, `.png`, or `.studio` directly from the browser.
- **Mobile controls** — Drag with one finger to orbit, move two fingers together to pan, and pinch to zoom around the point between them.
  Tap a part to inspect it.
  **Controls** opens the renderer, pass and camera settings.
  **Expand** hides the surrounding workspace, and **Reset view** returns to the scene camera.

#### Per-Example Custom Pages (Auto-Discovered)

Any `.studio` scene or subfolder can define an interactive companion HTML page that the browser auto-discovers and embeds alongside the 3D viewport (with a **Custom Page** toggle and **Open in new tab** link). Discovery resolves in strict priority order inside configured roots:
1. **Header directive** in the `.studio` file: `# page: relative/path.html` or `// page: relative/path.html`
2. **Same-stem companion HTML**: `<stem>.html` beside `<stem>.studio` (see `examples/v2_surveyor_lookdev.html`)
3. **Subfolder `index.html`**: `folder/index.html` for scenes inside a dedicated subfolder

Custom pages are served at `/pages/<path>` (with strict root-containment validation) and may import `/static/studio_page_sdk.js` (`createStudioPage`, `getContext`, `fetchSceneSource`, `preloadSceneAssets`, `requestParentAction`) to mount their own live client-WebGPU `StudioEngine` viewport using the active `?resource=...` query parameter.

### 4. Rust CLI Usage

```bash
# Fast geometry-only spatial verification (overlaps, floating parts, near-miss gaps)
spatial-studio check examples/v2_surveyor_transit.studio --json

# Single PBR, stylized look-dev screen, or intrinsic AOV pass render with verification
spatial-studio render examples/v2_surveyor_lookdev.studio --screen main -o lookdev.png --verify
spatial-studio render examples/v2_surveyor_lookdev.studio --screen toon_ink -o toon.png
spatial-studio render examples/v2_surveyor_transit.studio --pass albedo -o albedo.png

# 2x2 turnaround contact sheet (Front / Right / Top / 3/4 Hero)
spatial-studio sheet examples/b1_organic_sculpt.studio -o sheet.png

# Native WGSL compute path-traced look-dev (supports --pass and response modes)
spatial-studio pathtrace examples/v2_surveyor_lookdev.studio -o pt.png --spp 32 --bounces 5

# 360-degree parallax turntable & 4D animation sequence
spatial-studio turntable examples/b2_courtyard_facade.studio -o frames_tt/ --frames 12
spatial-studio play examples/b4_animated_harbor.studio -o frames_4d/ --t0 0 --t1 6 --frames 16

# Deterministic hierarchical & animated glTF 2.0 (.glb), OpenUSD (.usda), or offline HTML viewer
spatial-studio export examples/v2_surveyor_transit.studio -o transit.glb
spatial-studio export examples/v2_surveyor_transit.studio -o transit.usda
spatial-studio export examples/v2_surveyor_transit.studio -o viewer.html

# Exact BVH spatial query & incremental DAG benchmark
spatial-studio query examples/v2_surveyor_transit.studio --path ""
spatial-studio bench examples/b3_apothecary_workbench.studio
```

Open `viewer.html` directly in a WebGL2 browser.
The file includes the scene and the same orbit, pan and zoom controls as Studio.
Touch devices start with a stationary view.
**Spin** toggles automatic rotation, **Clay** toggles shading and **Reset view** restores the starting camera.

To check both viewers with Chrome and emulated touch, start the server, export a visible static scene, then run the following command.
Use `--chrome` to override the executable and repeat `--flag=...` for browser-specific launch options.

```bash
uv run scripts/check_viewers.py 'http://127.0.0.1:8765/?resource=v2_surveyor_transit.studio' viewer.html
```

### 5. Python Agent API (Pure 5-Tool Default + Opt-In Look-Dev)

```python
from spatial_studio import StudioSession, SkydiveStudioAdapter, McpStudioServer

# Default: pure-procedural 5-tool surface (`build`, `add`, `edit`, `view`, `query`), zero API keys
session = StudioSession(width=768, height=768)
res = session.build(open("examples/v2_surveyor_lookdev.studio").read())
print(res.text)  # includes compact one-line `| verify: 0 overlaps, 0 floating, 0 near_miss_gaps`

# Inspect intrinsic AOV passes, structured verification, and GPU path-traced look-dev
albedo = session.view(pass_name="albedo")
report = session.query(kind="verify")
pt = session.view(mode="pathtrace", spp=16)

# Export deterministic action replay log & hierarchical/animated glTF/USD assets
session.replay.save("session_replay.jsonl")
session.query(export_path="transit.glb")
session.query(export_path="transit.usda")
```

To opt into the 6th `imagine` tool (concept pre-vis, viewport blockout paintover, 2×2 PBR splitting, 3-EV chrome-ball HDRI unwrapping, and RGBA atlas slicing):

```python
from spatial_studio import ImageGenConfig, StudioSession

session = StudioSession(image_gen=ImageGenConfig(enabled=True))
```

## Documentation
- [Language reference](docs/LANGUAGE.md) — Write `.studio` scenes with procedural materials, geometry, ports, joints, lighting, cameras and verification rules.
- [Tools and rendering](docs/TOOLS.md) — Run the CLI, inspect scenes from Python, interpret verification results and render passes, and export animated glTF or OpenUSD scenes.
- [Web rendering, animation and interchange](docs/ANIMATION.md) — Explore playback timing with an interactive windmill, compare measured scene update rates and check which motion survives export.
- **[docs/IMAGE_WORKFLOW.md](docs/IMAGE_WORKFLOW.md)** — Strictly opt-in image generation, Blockout→Paintover, Concept-First, and 3D `cutout_mesh` look-dev guide.
- **[docs/IMAGE_GEN_SPIKE.md](docs/IMAGE_GEN_SPIKE.md)** — Quantitative empirical benchmarks across 18 image-generation and `/v1/images/edits` probes.
