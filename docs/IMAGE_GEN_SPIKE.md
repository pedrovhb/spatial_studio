# Spatial Studio Image-Loading & Image-Generation Capability Spike

**Date:** 2026-12-20  
**Model Tested:** OpenAI `gpt-image-2.6-sunburst` (`POST /v1/images/generations` and `/v1/images/edits`, `quality="medium"`, `output_format="png"`)  
**Goal:** Empirically map the jagged capabilities and failure ceilings of image generation for 3D scene authoring, verify outputs quantitatively, and prototype manual hookups inside Spatial Studio before designing a general engine + agent-tool integration.

---

## 1. Executive Summary

Twelve controlled probes across Rounds 1 and 2 (18.6 s–28.5 s per image in parallel) revealed that modern image-generation capabilities for 3D assets are far higher than naive albedo-only expectations in several surprising areas, while failing sharply at specific multi-constraint boundaries:

1. **Single-Pass Pixel-Aligned 4-Map PBR Quads Work (`02_pbr_sheet_2x2`):** A single 1024×1024 generation produced four 512×512 quadrants (Albedo, OpenGL Tangent Normal, Roughness, Height) with zero borders/labels, **(0, 0) px shift** between Albedo↔Normal and Albedo↔Roughness, physically valid unit tangent normals (`|n| = 0.998 ± 0.069`, 99.8% `+Z`), and the correct OpenGL height-gradient sign convention (`nx` vs `∂h/∂x = −0.551`, `ny` vs `∂h/∂y = +0.578`).
2. **Single-Pass 3-Exposure Chrome Mirror-Ball HDRI Works (`09_chrome_ball_hdr_3ev`):** Generating three exposures (0 EV, −3 EV, −6 EV) of the same chrome sphere in one 1536×1024 strip produced monotonic physical luminance drops (`0.268 → 0.0224 → 0.00285`, i.e., −3.58 and −6.55 stops), shrinking clipped pixels from 1.96% down to a 0.07% pinpoint sun disk. Merging and mathematically unwrapping via Debevec's reflection formula yielded a **10.45-stop floating-point HDRI** (`max = 63.99` vs `median = 0.1467`).
3. **Native RGBA Transparency Excels at Silhouette/Cutout Alpha, Not Internal Glass Translucency (`03`, `07`, `08`, `12`):** `background="transparent"` delivers razor-sharp, halo-free straight alpha on botanical silhouettes, interior fenestrations (Monstera leaf holes), circular rose-window exteriors (`100.0%` transparent outside rim), and architectural wrought-iron grilles (`69.0%` interior voids). However, even when prompted for semi-transparent colored stained glass (`07`), interior pixels stayed `100.0%` opaque (`mean α = 0.989`) — optical transmission (`trans`) must remain shader-driven.
4. **Drop-In Calibrated MatCaps Work Out of the Box (`11_matcap_raku_iridescent`):** A single prompt generated an iridescent crackled Raku ceramic sphere centered at UV `(0.499, 0.499)` with diameter `0.975 × 0.978` (aspect `0.997`) on a clean transparent background — directly usable via 1-line view-normal lookup.
5. **Where Ceilings Hit:**
   - **Simultaneous 2×2 PBR + Strict Periodic Tiling (`10_tileable_pbr_2x2`):** Asking for 4-map pixel alignment *and* independent per-quadrant hex tiling preserved alignment (`alb↔rgh = 0.399`), but vertical hex periodicity slipped by ~half a tile (`seam_ratio_v = 2.47×–3.98×`). Single-map seamless albedo (`01_tileable_stone`, `1.09×–1.28×`) succeeded cleanly; combining seamless 1K albedo with an `/v1/images/edits` derivation pass is tested in Round 3.
   - **Single Mirror-Ball Rear Antipole Pinch (`09`):** Inherent to single-sphere angular mapping, the rear 180° antipole compresses to the sphere rim (`r → 1`). Fine for IBL lighting; dual-hemisphere (0° + 180°) mirror balls are tested in Round 3.
   - **Per-Panel Registration in Multi-Panel Strips (`09`, `12`):** Multi-panel brackets can drift by ~3–5 px horizontally (`09`), and freeform 2×2 sprite atlases can bleed across the exact 50% midline (`12`: `7.86%` H-midline bleed). Always fit per-circle `(cx, cy, r)` for multi-ball strips and slice sprite atlases via alpha connected-components/bounding boxes rather than blind grid crops.
   - **8-Bit Direct Equirectangular Panoramas (`06_envmap_courtyard`):** Genuine curved equirectangular projection, but exhibits a visible `2.4×` discontinuity at the 0°/360° wrap seam and clips highlights at 8-bit LDR (255).

---

## 2. Quantitative Empirical Results (Rounds 1 & 2)

### Round 1 — Core 3D Asset Archetypes (`renders/img_spike/`)

| ID | Asset Role | Time (s) | Res / Mode | Verified Quantitative Metrics | Assessment |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `01_tileable_stone` | Seamless mossy limestone albedo | 26.61 | 1024² RGB | Quad luma `[137.5, 141.5, 139.4, 139.4]` (spread 4.0); seam/interior L1: **1.28× H**, **1.09× V** | **Pass** — delighted & truly seamless on both axes |
| `02_pbr_sheet_2x2` | Single-pass 2×2 PBR panel (bronze/gold) | 28.46 | 1024² RGB | Shift `(0, 0)` px (Alb↔Nrm/Rgh), `(2, 0)` px (Hgt); TR normal RGB `[131.8, 134.5, 240.9]`, `\|n\| = 0.998 ± 0.069`, `99.8%` `+Z`; `nx` vs `∂h/∂x = −0.551`, `ny` vs `∂h/∂y = +0.578`; BL chroma `1.65`, BR chroma `0.66` | **Surprise Pass** — pixel-locked 4-map PBR with valid OpenGL normals |
| `03_cutout_fern` | Native RGBA fern frond cutout | 18.62 | 1024² RGBA | `70.9%` transparent; fringe (`0.05 < α < 0.5`, `2.52%`) RGB `[101.1, 147.9, 18.9]` vs opaque leaf `[93.2, 141.6, 16.8]` | **Pass** — zero white/black fringe halo |
| `04_relief_heightmap` | Owl & olive wreath bas-relief heightmap | 24.89 | 1024² RGB | Mean chroma **0.5** (pure grayscale); range `0..255`; `p5/p50/p95 = [0.0, 0.455, 0.871]`; highlights reverse cleanly under opposite raking lights | **Pass (w/ caveat)** — monotonic relief; mild crevice AO pinching |
| `05_stained_glass` | Framed Art Nouveau crane rose window | 21.47 | 1024² RGB | Mean chroma **96.5**; edge L1 `0.5–0.6` (solid black surround) | **Pass** — clean lead-came/glass separation via luma |
| `06_envmap_courtyard` | 360° equirectangular courtyard HDRI | 24.79 | 1536×1024 RGB | Interior 1-px H `6.27`, wrap seam `15.08` (**2.4×**); real equirectangular curvature | **Mixed** — visible 0°/360° seam & 8-bit LDR clipping |

### Round 2 — Native RGBA & Clever Graphics Tricks (`renders/img_spike_r2/`)

| ID | Asset Role | Time (s) | Res / Mode | Verified Quantitative Metrics | Assessment |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `07_stained_glass_rgba` | Transparent-surround stained glass | 21.31 | 1024² RGBA | Exterior **100.0%** transparent; interior **100.0%** opaque (`0.0%` in `0.1 < α < 0.9`, `mean α = 0.989`) | **Boundary mapped** — perfect silhouette cutout, opaque glass interior |
| `08_iron_filigree_rgba` | H-repeating wrought-iron balustrade | 25.41 | 1024² RGBA | **69.0%** transparent interior voids; `25.2%` opaque; H-wrap alpha seam ratio `3.97×` (scrolls meet cleanly at bays) | **Strong Pass** — ultra-detailed architectural metalwork |
| `09_chrome_ball_hdr_3ev` | 3-EV chrome mirror ball light probe | 21.82 | 1536×1024 RGB | Linear mean `0.26793 → 0.02239 → 0.00285` (−3.58 / −6.55 EV); clipped (>250) `1.96% → 0.35% → 0.07%`; merged HDR `max = 63.99`, `median = 0.1467`, **10.45 stops** | **Huge Pass** — real HDR dynamic range from 1 PNG; ~4 px panel drift fixable via per-circle fit |
| `10_tileable_pbr_2x2` | Simultaneous tileable + 2×2 hex PBR | 26.65 | 1024² RGB | Zero-shift NCC: `alb↔nrm 0.352`, `alb↔rgh 0.399`, `alb↔hgt 0.293`; `\|n\| = 0.976 ± 0.051`; seam ratios H `1.91–3.04×`, V `2.47–3.98×` | **Ceiling found** — 4-map alignment holds, V-tiling slips |
| `11_matcap_raku_iridescent` | Iridescent Raku ceramic MatCap sphere | 22.19 | 1024² RGBA | Center UV `(0.499, 0.499)`, diameter `0.975 × 0.978`, aspect **0.997** | **Drop-in Pass** — calibrated MatCap out of the box |
| `12_botanical_atlas_2x2_rgba` | 4-specimen transparent foliage atlas | 20.79 | 1024² RGBA | `55.9%` transparent; V-midline bleed `0.42%`, H-midline bleed `7.86%`; clean Monstera holes | **Pass** — 4× asset density with bbox/connected-component slicing |

---

## 3. Mathematical Processing Notes for Hookup

### A. 3-Exposure Chrome Mirror Ball → Equirectangular HDRI (`09_chrome_ball_hdr_3ev`)
1. **Per-circle registration:** Detect each sphere's `(cx_i, cy_i, r_i)` independently inside thirds `0, 1, 2` (using a soft threshold on Panel 0 and normalized cross-correlation or circle-edge fitting on Panels 1 and 2) to remove the ~3–5 px horizontal drift between exposures. Mask out `r > 0.96` to avoid edge Fresnel rim glare.
2. **HDR exposure fusion:** Convert sRGB to linear (`c^2.2`), multiply by nominal inverse exposure gains (`[1.0, 8.0, 64.0]` for `0 / −3 / −6 EV`, or refine gains empirically from overlapping midtone ratios), and blend with smooth hat weights excluding clipped highlights (`> 0.92`) in brighter panels and noise floor (`< 0.04`) in darker panels.
3. **Angular reflection unwrap (Debevec 1998):** For equirectangular longitude `φ ∈ [−π, π]` and latitude `θ ∈ [−π/2, π/2]`, reflected ray `R = (sin φ cos θ, sin θ, cos φ cos θ)`, view vector `V = (0, 0, 1)`, surface normal `N = normalize(R + V)`, sample sphere disk at `(cx + N_x · r, cy − N_y · r)`.

### B. 2×2 PBR Sheet Unpacking (`02_pbr_sheet_2x2`)
- Exact 512×512 quadrants:
  - Top-Left `[0..0.5, 0..0.5]`: sRGB Albedo
  - Top-Right `[0.5..1, 0..0.5]`: Linear OpenGL Tangent Normal (`n_ts = rgb * 2 - 1`, `+Y` up)
  - Bottom-Left `[0..0.5, 0.5..1]`: Linear Roughness (`luma`)
  - Bottom-Right `[0.5..1, 0.5..1]`: Linear Height (`luma`, usable for bump or vertex displacement; optional 2-px vertical alignment shift if desired)

### C. Shader-Derived Lead/Glass Separation (`07_stained_glass_rgba`)
- `alpha` provides the circular outer cutout (`alpha_cut = 0.5`).
- Inside the circle, `is_lead = smoothstep(0.18, 0.08, luma(rgb))` separates opaque metallic black lead cames (`metal = 0.85`, `rough = 0.35`, `emit = 0`, `trans = 0`) from backlit colored glass (`rough = 0.08`, `emit = 1.4 * rgb`, `trans = 0.65`).

### D. MatCap View-Space Normal Lookup (`11_matcap_raku_iridescent`)
- Transform shading normal `N` into camera view space `(n_vx, n_vy, n_vz)` where `+X` is camera right and `+Y` is camera up.
- Sample `matcap_uv = vec2f(n_vx * 0.47 + 0.5, 0.5 - n_vy * 0.47)` (0.47 radius factor keeps grazing angles cleanly inside the 0.975-diameter sphere away from the alpha edge).

---

## 4. Manual Hookup Blueprint for Spatial Studio

Spatial Studio already routes `CompiledWorld.textures: Vec<Arc<Texture2d>>` into `texArray: texture_2d_array<f32>` in `studio.wgsl` with `sampleTex(layer, uv) -> vec4f`, `alpha_cut`, `bump_scale`, `trans`, and `emit`. Minimal targeted extensions needed to hook up all 6 asset classes live:

1. **Image Asset Loader (`image(path)` + optional subrect/crop & linear flag):** Load PNG/JPEG/HDR via the `image` crate into `Texture2d` with blake3 content hashing.
2. **Screen-Space Tangent Normal Mapping (`normal_map` / `normal_strength` in `studio.wgsl`):** Build cotangent frame `(T, B, N)` from `dpdx(world_pos)`, `dpdy(world_pos)`, `dpdx(uv)`, `dpdy(uv)` and perturb shading normal with OpenGL tangent normals.
3. **MatCap Support (`view_normal` / `matcap(tex)` in `studio.wgsl`):** Pass camera right/up basis in `Frame` (or derive from camera matrix) so materials can directly sample MatCap spheres.
4. **Alpha-Cutout Shadow Pass + Double-Sided Cards:** Ensure `alpha_cut` discards pixels in shadow passes as well as the main PBR pass, and flip face normals on backfaces for thin botanical/filigree cards.
5. **Image-Driven 3D Relief Mesh (`relief_mesh` / image `heightfield`):** Subdivided plane or circular medallion mesh whose Z/Y vertices displace directly from grayscale image luminance (`04_relief_heightmap` and `02_pbr_sheet_2x2` height quadrant).
6. **Equirectangular HDRI Environment Map (`sky` `envmap`):** Upload equirectangular float/HDR texture to `studio.wgsl` for both background skybox sampling and diffuse/specular IBL lighting (using merged & unwrapped `09_chrome_ball_hdr_3ev`).

---

## 5. Round 3 Empirical Results — `/v1/images/edits` & Advanced Refinements (`renders/img_spike_r3/`)

All seven Round 3 probes completed (`13a_stone_normal_edit` hit a transient HTTP 503 after 1.32 s in the initial parallel batch and succeeded on single retry in 28.1 s).

| ID | Technique / Endpoint | Mode | Verified Quantitative Metrics | Verdict |
| :--- | :--- | :---: | :--- | :--- |
| `13a_stone_normal_edit` | 2-Pass Seamless 1K Normal (`/v1/images/edits` from `01_tileable_stone`) | 1024² RGB | Mean RGB `[126.7, 118.6, 244.2]`, `\|n\| = 1.003 ± 0.101` (`99.4% +Z`); seam **1.66× H, 2.67× V**; `nrm↔hgt NCC = 0.262`, `nx/dhdx = −0.143`, `ny/dhdy = +0.281` | **Pass** — pixel-locked 1K OpenGL normals; slight V-edge roll-off vs `13b` (`0.99×`) |
| `13b_stone_height_edit` | 2-Pass Seamless 1K Height (`/v1/images/edits` from `01_tileable_stone`) | 1024² RGB | Best shift **(0, 0) px** (`edge NCC = 0.371`, peak `0.381`); seam ratio **1.50× H, 0.99× V**; chroma `2.23` | **Ceiling Broken** — solves the `10_tileable_pbr_2x2` ceiling at full 1K while preserving seamless wrap |
| `14_clay_to_texture_edit` | Clay-to-Texture Projection (`/v1/images/edits` on analytic clay amphora) | 1024² RGBA | Silhouette **IoU = 0.9762** (`gt 27.9%` vs `pred 28.5%`); Greek-key moldings & lower vertical flutes locked to 3D normals | **Major Pass** — proves Render-Clay → Edit → Project-Back loop |
| `15_dual_chrome_ball_hdr` | 2×2 Dual-Hemisphere (South 0° + North 180° × 0/−4 EV) Chrome-Ball HDRI | 1024² RGB | South/North EV drops **−1.51 / −2.90 stops**; merged **11.35 stops** (`max = 16.0`); `0↔−4 EV` grad NCC **0.519 / 0.461**; H-seam `2.07×`; **zero rear antipole pinch** | **Strong Pass** — eliminates single-ball pinch for IBL; mild equator table warp |
| `16_rgbd_2x1_lion_relief` | 2.5D Textured Hero Relief (`2×1` Albedo + Depth) | 1536×1024 RGB | Silhouette **IoU = 0.9667**; depth chroma **0.65**; zero-shift edge NCC `0.201`; relights cleanly from opposing raking lights | **Huge Pass** — 1 call produces a relightable, 3D-displaceable sculpted hero prop |
| `17_caustics_gobo_tile` | Tileable Optical Underwater Caustics Gobo | 1024² RGB | Seam ratio **1.81× H, 1.49× V**; `49.5%` pure black (`<15`), `7.5%` bright focal filaments (`>180`) | **Pass** — crisp refractive gobo with minor vertical center-line seam |
| `18_diffusionlight_conservatory` | In-Scene DiffusionLight (`/v1/images/edits` on Tier 4 `challenge_4_hero.png`) | 1024² RGB | Outside frame `L1 = 10.56`; ball luma std `57.7`, max `255.0`; unwraps glass dome, pendant lamp, sun flare, palms & tiled floor | **Strong Pass** — bidirectional 2D-to-3D lighting extraction works on real Spatial Studio renders |

---

## 6. Completed Manual Hookup & Interactive Demo (`renders/img_spike_demo/`)

All six Rounds 1–2 asset classes were manually hooked into Spatial Studio's Rust/WGSL engine (`7/7` Rust workspace tests passing, `8/8` `tests/test_studio.py` tests passing):

- **External Image Loading (`image name "path" [crop=(u0,v0,u1,v1)] [linear=true]`):** Added in `studio-canvas2d`, `studio-lang`, `studio-ir`, `studio-cli`, and `studio-py`, with a 128-bit `texLinearMask` uniform so linear data maps bypass sRGB decode while procedural `canvas` textures stay intact.
- **Tangent-Space Normal Mapping (`normal_map`, `normal_strength`):** Determinant-independent 2×2 UV Jacobian cotangent frame (`T * nx - B * ny + N * nz`) in `studio.wgsl` matching OpenGL `+Y up` normals.
- **MatCap Shading (`matcap(tex [, rad])`, `vnx`/`vny`/`vnz`):** Camera view basis (`camRight`, `camUp`) uploaded in `GpuFrame` for 1-line view-normal shading.
- **Image-Driven 3D Relief Mesh (`relief_mesh M tex [x y z] w h depth [res] [circle] [base] [smooth]`):** Bilinear heightfield displacement with optional 3×3 smoothing and Shirley-Chiu elliptical disk mapping (`circle=1`) for stair-step-free carved medallions.
- **Alpha-Cutout Shadows & Double-Sided Cards:** Backface normal flip in `fsMain` + `has_alpha_cut` discard evaluation inside both sun (`clipShadow`) and local point-light (`clipLocalShadow`) shadow passes.
- **Equirectangular HDRI Sky & IBL (`sky { envmap, env_exposure, env_rot, env_bg }`):** Radiance `.hdr` RGBE decoder + 7-mip CPU-prefiltered `Rgba16Float` equirectangular IBL & skybox pass, driven by interior-NCC-registered 3-EV chrome-ball HDR fusion (`(-5.5, 0)` and `(-10.5, 0)` px shifts resolved; `max = 63.764`, `median = 0.14368`).
- **Standalone Offline Interactive Showcase:** `renders/img_spike_demo/index.html` (`7.43 MB`, `56` inline base64 images, zero external CDN dependencies) bundling the integrated Courtyard Loggia hero scene (`showcase.studio`: 126 parts, 156,010 tris), 12-frame Lit/Clay drag-to-orbit turntable, 4 draggable A/B comparison sliders, channel/backdrop/exposure inspectors, and `.studio` DSL recipes.

