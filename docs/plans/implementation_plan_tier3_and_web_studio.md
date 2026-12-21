# Implementation Plan: Tier 3 Geometry Upgrades & Hybrid Web Studio Server/Client

## Objective

Execute two cohesive upgrades to `spatial_studio` (`https://github.com/pedrovhb/spatial_studio`) while maintaining 100% backwards compatibility with all existing `.studio` benchmarks and challenge scenes:

1. **Part A — Tier 3 Geometry Engine Upgrades:** Raise the organic, architectural, and hard-surface geometric ceiling across `studio-geom` and `studio-ir` by adding per-point tapered `tube` splines, seeded `sdf` `displace`, solid `surface` shells (`thickness=` + `back_mat=`), native `band` and `disc` primitives, exclusion-aware `scatter` (`exclude=` + `avoid_occluded=1`), and high-level `subd_loft` cross-section cages with optional `mirror=x|y|z` symmetry.
2. **Part B — Hybrid Web Studio Server & Interactive Client (`spatial-studio serve`):** Build a FastAPI + WebSocket server and zero-build-step modern web client (`python/spatial_studio/server/` + `python/spatial_studio/web/`) providing:
   - **Hybrid 3D Viewport:** Live server-rendered WebGPU PBR / Clay / Normal / Wire / AO / Curvature / Section-Cut / Path-Trace streaming over WebSocket (drag to orbit, scroll to zoom, shift-drag to pan, click for exact BVH `pick`) paired with a **zero-dependency client-side WebGL2 `.glb` orbit viewer** for smooth 60 FPS local inspection with bidirectional camera pose sync.
   - **Live `.studio` IDE & 4D Controls:** Multi-file/example browser, syntax-highlighted code editor with live compile & error gutter, 4D timeline scrubber & play/pause, bidirectional section-cut sliders (`±X/Y/Z`), clickable scene hierarchy tree with focus-frame + BVH measurement readout, and one-click `.glb` / `.usda` / `.html` / `.png` export.
   - **Live Agent & Replay Watch Mode:** Thread-safe session broker exposing live HTTP/JSON-RPC MCP (`/mcp`) and tool endpoints (`/api/sessions/{id}/tool`) plus JSONL replay playback (`/api/sessions/{id}/replay`) so external LLM/MCP/Skydive agents stream every `build`, `add`, `edit`, `view`, and `query` into connected browser tabs in real time.

---

## Approach & Methodology

### Phase 1: Tier 3 Geometry Upgrades (Rust: `studio-geom`, `studio-ir`, `docs/LANGUAGE.md`)

1. **Per-point tapered `tube` splines (`studio-geom/src/primitives.rs`, `studio-ir/src/compiler.rs`):**
   - Extend `tube` point parsing so each control point accepts either `x,y,z` (using the default radius `r`) or `x,y,z:r_i` (explicit per-point radius).
   - Add `catmull_rom_path_with_radii` (smoothly interpolating radii along the Catmull-Rom spline with clamped positive values) and pass per-sample radii into `sweep_profile_along_path`.
   - Backwards-compatible with existing `tube M r x0,y0,z0 x1,y1,z1 ...`.

2. **Seeded `sdf` `displace` (`studio-geom/src/sdf.rs`, `studio-ir/src/compiler.rs`):**
   - Add `seed: Vec3` offset field to `SdfNode::Displace` (derived deterministically from `seed=<num>` via hash into a large prime spatial offset, defaulting to `Vec3::ZERO` when omitted so existing scenes remain bit-identical).
   - Include `seed` in the SDF mesh cache key so distinct seeds produce distinct cached meshes while identical seeds hit cache.

3. **Solid `surface` shells (`thickness=` + `back_mat=`) (`studio-ir/src/compiler.rs`, `studio-geom/src/primitives.rs`):**
   - Support optional `thickness=<val>` and `back_mat=<mat>` kwargs on `surface M nu nv x_expr y_expr z_expr`.
   - When `thickness > 0` and no `back_mat` is given: thicken the open parametric grid with `make_shell` (watertight solid with rim walls).
   - When `thickness > 0` and `back_mat` is given: emit the front surface + extruded rim with `M` and the offset reversed-normal underside mesh with `back_mat` (e.g., clay roof tiles on top + cedar soffit underneath).

4. **Native `disc` & `band` primitives (`studio-geom/src/primitives.rs`, `studio-ir/src/compiler.rs`):**
   - `disc M x y z r [inner_r=0] [h=0.004] [n=48]`: Solid flat circular disc or flat annulus (washer/dial face) with clean planar top/bottom UVs (`0..1` radial mapping for circular `tex` dials) and bevel-ready rim.
   - `band M x y z r h [thickness=0.01] [n=48] [start=0] [span=360]`: Cylindrical band / collar / partial arc-wall (hollow cylindrical shell of height `h` and wall `thickness`, supporting partial angular arcs via `start`/`span` degrees).

5. **Exclusion-aware `scatter` (`studio-ir/src/compiler.rs`, `studio-ir/src/query.rs`):**
   - Add `exclude=prefix1,prefix2,...` (skip candidate points whose 2D/3D clearance intersects any excluded instance's AABB/BVH, using `SpaceIndex::locate` glob/segment matching) and `avoid_occluded=1` (reject sample points hit by an upward occlusion ray from `p + n * 0.01`, preventing leaves/stones from spawning underneath roofs/interiors).

6. **High-level `subd_loft` rings + cage symmetry (`studio-geom/src/subd.rs`, `studio-ir/src/compiler.rs`):**
   - Add `subd_loft M [levels=2 sharp=70 closed=0 cap=1 mirror=x|y|z] { ring [z=...] [crease=...] x0,y0 x1,y1 ...; ... }` (or 3D `x,y,z` ring vertices).
   - Automatically connects consecutive equal-count rings into quad strips, caps ends when `cap=1` (fan/quad cap), applies per-ring or longitudinal crease sharpness, and optionally mirrors half-rings cleanly across the symmetry plane (`mirror=x|y|z`, welding center-plane vertices before Catmull-Clark subdivision so there is never a seam!).

---

### Phase 2: PyO3 Engine Hooks for Interactive Web Studio (`crates/studio-py/src/lib.rs`)

Expose lightweight inspection/export methods on `StudioEngine` (without changing any existing method signatures):
- `camera_state() -> dict`: Returns current `{eye, target, fov, ortho, span, mode, time, duration, fps, cuts_min, cuts_max, width, height}` for exact viewport synchronization.
- `scene_tree() -> list[dict]`: Returns instance records `{path, material, bounds_min, bounds_max, triangles, include_in_bounds}` and `definitions` list for the web hierarchy panel.
- `export_bytes(format: str) -> bytes`: Generates `.glb`, `.usda`, or `.html` bytes in memory (or via temp buffer) for direct HTTP download and instant client-side WebGL2 `.glb` loading.
- `render_frame(format="jpeg", quality=85) -> (bytes, dict)`: Supports fast JPEG encoding during interactive WebSocket camera dragging alongside lossless PNG for crisp static/path-traced frames.

---

### Phase 3: Server Architecture (`python/spatial_studio/server/`)

1. **Dependencies (`pyproject.toml`):**
   - Add optional `[project.optional-dependencies]` group `web = ["fastapi>=0.115", "uvicorn[standard]>=0.32", "websockets>=13.0"]` (and install into `/venv` during execution).
   - Register console script entrypoint `spatial-studio = "spatial_studio.cli:main"` supporting `spatial-studio serve [--host 127.0.0.1] [--port 8765] [--scene examples/challenge_1_orrery.studio] [--watch-replay path.jsonl]`.

2. **Thread-Safe Session Broker (`python/spatial_studio/server/manager.py`):**
   - Because `StudioEngine` (`wgpu`) is thread-affine (`unsendable`), each session owns a dedicated single-thread executor (`ThreadPoolExecutor(max_workers=1)`) wrapping a `StudioSession` + `McpStudioServer` + subscriber set of connected WebSockets.
   - Any mutation (`build`, `add`, `edit`, `view`, `query`, MCP `tools/call`, or replay step) runs serialized on the session's engine thread, updates latest rendered frame + stats + event log, and broadcasts structured delta events (`state`, `frame`, `tool_event`, `error`) to all watching browser clients.
   - Frame-coalescing guard for interactive orbiting: if multiple camera-drag events arrive while a WebGPU frame is rendering, coalesce to the latest camera pose so interactive dragging never builds a latency backlog.

3. **REST, WebSocket & MCP Endpoints (`python/spatial_studio/server/app.py`):**
   - `GET /` and `/static/*`: Serves the web client SPA (`python/spatial_studio/web/`).
   - `GET /api/examples` & `GET /api/examples/{name}`: Lists and loads `.studio` examples from `examples/`.
   - `POST /api/sessions` / `GET /api/sessions` / `GET /api/sessions/{sid}/state`: Create, list, and inspect live sessions (default session `"default"` pre-loaded with an example or requested scene).
   - `POST /api/sessions/{sid}/build|edit|add|view|query`: Execute studio actions and broadcast live updates to all connected viewers.
   - `POST /api/sessions/{sid}/mcp`: Streamable HTTP JSON-RPC 2.0 MCP endpoint backed by the live watched session (so external MCP agents edit the live scene visible in the browser).
   - `POST /api/sessions/{sid}/replay`: Load and step/play a `.jsonl` `ReplayLog` into the live session with configurable pacing.
   - `GET /api/sessions/{sid}/export/{fmt}` (`glb`, `usda`, `html`, `png`, `studio`, `replay`): Direct downloads & GLB payload for the WebGL2 orbit viewer.
   - `WS /ws/{sid}`: Bidirectional real-time channel for camera orbit/pan/zoom, mode/cut/time scrubbing, BVH click-to-pick, code execution, and live agent-activity streaming.

---

### Phase 4: Hybrid Web Client (`python/spatial_studio/web/`)

Zero external build step or CDN dependency—clean, responsive dark studio layout (`index.html`, `styles.css`, `app.js`, `gl_viewer.js`):
- **Left Pane — Code & Examples Studio:** Example selector dropdown, live `.studio` editor (line numbers, Tab indent, `Ctrl/Cmd+Enter` to compile, inline error diagnostics banner, format/save/download `.studio`), and **Agent Activity / Replay Feed** showing incoming MCP/tool calls in real time with replay step controls.
- **Center Pane — Hybrid 3D Viewport:**
  - Mode switcher: **WebGPU Lit** | **Clay** | **Normal** | **Wire** | **AO** | **Curv** | **Sheet** | **Path Trace** (with SPP/bounces) | **WebGL2 Orbit (60 FPS)**.
  - **Server-Rendered Canvas:** Drag to orbit, right/shift-drag to pan, wheel to zoom (streaming fast JPEG during drag and crisp PNG on settle), single-click for exact BVH `query(pick)` with 3D world coordinate/normal/part-path overlay HUD.
  - **WebGL2 `.glb` Viewer (`gl_viewer.js`):** Self-contained binary glTF 2.0 loader + WebGL2 metallic-roughness PBR shader with embedded PNG canvas textures, smooth 60 FPS trackball orbit, and automatic camera synchronization when toggling to/from WebGPU PBR or Path Trace.
  - **Bottom 4D Timeline Bar:** Play/Pause, scrub slider (`0 .. duration`), FPS display, loop toggle, and turntable capture.
- **Right Pane — Inspector, Section Cuts & Exports:**
  - **Scene Hierarchy Tree:** Searchable/filterable tree of compiled paths; click to run `query(path=...)` (exact bounds, support gap, overlaps) and double-click to frame camera (`view(path=...)`).
  - **Bidirectional Section Cuts:** Interactive `+X / -X / +Y / -Y / +Z / -Z` enable toggles and range sliders mapped to signed cuts, plus one-click Reset.
  - **Metrics & Export Bar:** Live parts, triangles, textures, compile/GPU ms, cache hit/miss badges, and buttons to download `.glb`, `.usda`, `.html`, `.png`, and `.jsonl` replay log.

---

## Verification & Controls

1. **Rust Unit & Integration Tests (`cargo test --workspace`):**
   - Add `test_tier3_geometry_upgrades` in `crates/studio-ir/tests/integration.rs` verifying:
     - Tapered `tube` spline (`x,y,z:r_i`) produces expected varying radial bounds and watertight mesh.
     - Seeded `sdf` `displace` with `seed=1` vs `seed=2` produces distinct vertex positions while `seed=1` repeated hits mesh cache (`0` misses).
     - `surface ... thickness=0.04` produces thickened solid; `surface ... thickness=0.04 back_mat=cedar` produces two instances (front + back material).
     - `disc` (full & annular) and `band` (full & partial arc) compile cleanly with exact radial/height bounds.
     - `scatter` with `exclude=` and `avoid_occluded=1` places zero instances inside excluded bounds or beneath an overhead roof slab.
     - `subd_loft` with `mirror=x` produces a symmetric, seam-free subdivided mesh with outward normals and positive volume.
2. **Existing Benchmarks & Challenge Regressions:**
   - Re-verify all 4 benchmarks (`b1..b4`) and all 3 challenge scenes (`challenge_1_orrery`, `challenge_2_zen_pavilion`, `challenge_3_submersible`) compile and render with identical part/triangle counts and `0` warm cache misses.
3. **Server & Web Client Automated Verification (`pytest -v tests/test_studio.py tests/test_server.py`):**
   - FastAPI `TestClient` tests covering REST endpoints (`/api/examples`, `/api/sessions`, `build`, `edit`, `view`, `query`, `export/glb|usda|html|png`), live HTTP MCP JSON-RPC (`initialize`, `tools/list`, `tools/call`), replay playback, and WebSocket bidirectional protocol (connect -> initial frame -> orbit -> cut -> pick -> live broadcast when an external MCP call edits the scene).
   - Live headless server smoke check + Playwright/HTTP check verifying static assets serve cleanly (`200 OK`) and GLB payload parses cleanly with valid `glTF` magic header and JSON/BIN chunks.
4. **Git & Docs:**
   - Update `docs/LANGUAGE.md` and `README.md` with Tier 3 syntax and `spatial-studio serve` usage, then commit and push to `https://github.com/pedrovhb/spatial_studio` (`main`).

---

## Deliverables

- **Tier 3 Engine Code:** Updated `crates/studio-geom/src/{primitives.rs, sdf.rs, subd.rs}`, `crates/studio-ir/src/compiler.rs`, `crates/studio-py/src/lib.rs`.
- **Server & CLI:** `python/spatial_studio/server/{__init__.py, manager.py, app.py}` and `python/spatial_studio/cli.py` (`spatial-studio serve`).
- **Hybrid Web Client:** `python/spatial_studio/web/{index.html, styles.css, app.js, gl_viewer.js}`.
- **Docs & Tests:** Updated `docs/LANGUAGE.md`, `README.md`, `pyproject.toml`, `crates/studio-ir/tests/integration.rs`, `tests/test_studio.py`, and new `tests/test_server.py`.
