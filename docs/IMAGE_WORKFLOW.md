# Opt-In Image Generation, 3D Cutout & Look-Dev Workflow

Spatial Studio's core engine and agent interface (`build`, `add`, `edit`, `view`, `query`) are **100% pure-procedural by default** and require **no `OPENAI_API_KEY` or external image APIs**.

When you want artistic look-dev, concept pre-vis, diegetic 2D artwork (charts, dials, frescoes, tapestries), thick 3D sculpted openwork (`cutout_mesh`), multi-map PBR materials, or chrome-ball HDRIs, Spatial Studio provides a **strictly opt-in** `imagine` tool and `ImageGenClient` workflow.

---

## 1. Opting In (Disabled by Default)

By default, `ImageGenConfig().enabled` is `False`:
- `StudioSession()`, `McpStudioServer()`, `SkydiveStudioAdapter()`, and `spatial-studio serve` expose **only the original 5 tools** (`build`, `add`, `edit`, `view`, `query`).
- Calling `session.imagine(...)` while disabled raises a clear `RuntimeError` explaining how to opt in.

Enable image generation explicitly via any of three entry points:

### Python API
```python
from spatial_studio import ImageGenConfig, McpStudioServer, StudioSession

cfg = ImageGenConfig(
    enabled=True,
    model="gpt-image-2.6-sunburst",
    quality="medium",
    asset_dir="my_scene/assets",
)
# Or read from environment (requires SPATIAL_STUDIO_IMAGE_GEN=1|true):
# cfg = ImageGenConfig.from_env()

session = StudioSession(width=768, height=768, image_gen=cfg)
mcp = McpStudioServer(session)  # now exposes 6 tools including `imagine`
```

### CLI (`serve` or `mcp`)
```bash
export OPENAI_API_KEY=...

# Hybrid Web Studio + Live HTTP MCP with opt-in `imagine` tool
spatial-studio serve --port 8765 --enable-image-gen \
  --image-gen-model gpt-image-2.6-sunburst --image-gen-quality medium

# Stdio MCP server with opt-in `imagine` tool
spatial-studio mcp --enable-image-gen
```

### Environment Variables (`ImageGenConfig.from_env()`)
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SPATIAL_STUDIO_IMAGE_GEN` | unset (`False`) | Set `1` or `true` to opt in when using `ImageGenConfig.from_env()` |
| `SPATIAL_STUDIO_IMAGE_GEN_MODEL` | `gpt-image-2.6-sunburst` | OpenAI image model |
| `SPATIAL_STUDIO_IMAGE_GEN_QUALITY` | `medium` | `"low"`, `"medium"`, or `"high"` |
| `OPENAI_API_KEY` | — | API key read at request time (never logged or written to disk) |

---

## 2. Three High-Leverage Look-Dev Loops

### Loop A: Blockout → Paintover → 3D Refinement
Instead of guessing colors and ornament in code, build clean 3D architecture first, capture the exact camera framing, and run `imagine(mode="edit", source_view="current", ...)` to paint over your live viewport while preserving 3D layout and perspective:

```python
session.build(open("examples/airship_bridge/blockout.studio").read())
paintover = session.imagine(
    mode="edit",
    source_view="current",
    name="airship_paintover",
    size="1536x1024",
    prompt=(
        "Ligne Claire / Art Deco gouache paintover locked strictly to this exact 3D camera and layout: "
        "slate-teal riveted bulkheads with cream-gold pinstripes, varnished mahogany chart table, "
        "burnished brass helm & telegraphs, cerulean cumulus sky outside."
    ),
)
```

| Stage 1: Raw 3D Blockout | Stage 2: Viewport Paintover (`mode="edit"`) | Stage 3: Final 3D `.studio` Scene |
| :---: | :---: | :---: |
| ![Airship Blockout](images/airship_blockout.png) | ![Airship Paintover](images/airship_paintover.png) | ![Airship Final](images/airship_final.png) |

Run the included scene directly:
```bash
spatial-studio render examples/airship_bridge/blockout.studio -o blockout.png
spatial-studio render examples/airship_bridge/final_bridge.studio -o final_bridge.png
```

---

### Loop B: Concept Pre-Vis First
For original stylized environments where silhouette, lighting mood, and palette should be locked before modeling, start with `imagine(mode="generate", ...)` to create a single authoritative target image, then build the 3D scene and targeted 2D diegetic assets to match:

| Concept Pre-Vis (`mode="generate"`) | Final 3D `.studio` Scene |
| :---: | :---: |
| ![Luthier Concept](images/luthier_concept.png) | ![Luthier Final](images/luthier_final.png) |

---

### Loop C: Thick Watertight 3D Openwork (`cutout_mesh`)
Alpha-cutout cards look paper-thin at oblique grazing angles. Generating an orthographic transparent RGBA silhouette (`transparent=True`) and passing it to `cutout_mesh` produces a **real thick, beveled, watertight 3D mesh** with perpendicular side walls, specular rim highlights, and sculpted relief depth:

```studio
image iron_tex "assets/iron_filigree_rgba.png"

mat iron_3d_mat {
  let c = sample_clamp(iron_tex, u, v)
  let lum = luma(c)
  color = mix(c * 1.12, mix(#2c251e, #987346, smooth(0.06, 0.40, lum)), 0.24) * (0.78 + ao * 0.22)
  rough = clamp(0.40 - lum * 0.26, 0.20, 0.54)
  metal = 0.86
}

cutout_mesh iron_3d_mat iron_tex 0.76 0.605 0 1.34 1.34 0.062 res=260 bevel=0.68 sculpt=0.45 alpha_cut=0.48
```

| Oblique A/B: Thin Alpha Card (Left) vs Thick 3D `cutout_mesh` (Right) | Grazing Edge Closeup (`cutout_mesh` Side Walls & Bevels) |
| :---: | :---: |
| ![Iron Cutout A/B](images/iron_3d_ab.png) | ![Iron Cutout Edge Closeup](images/iron_3d_edge_closeup.png) |

Run the included A/B comparison scene directly:
```bash
spatial-studio render examples/iron_cutout_ab.studio -o iron_cutout_ab.png
```

---

## 3. Built-In Deterministic Post-Processors

`imagine(..., postprocess=...)` ships four zero-bloat (Pillow + NumPy) post-processors:

| `postprocess` | Input Expectation | Outputs Generated | DSL Hookup |
| :--- | :--- | :--- | :--- |
| `"none"` | Any PNG | `<name>.png` | `image tex "<name>.png"` |
| `"pbr_2x2"` | 2×2 quad (TL Albedo, TR OpenGL Normal, BL Roughness, BR Height) | `<name>_{albedo,normal,rough,height}.png` | `normal_map = sample(nrm, u, v)` (`linear=true`) |
| `"chrome_hdri"` | 3-panel 3-EV chrome-ball strip (e.g. `[-3, 0, +3]` or `[0, -3, -6]` EV) | Equirectangular Radiance `<name>.hdr` | `sky { hdri: "<name>.hdr"; env_bg: 1 }` |
| `"alpha_atlas"` | Transparent RGBA sheet with multiple isolated sprites/specimens | Connected-component `<name>_01.png`, `<name>_02.png`, ... | Individual `image` / `cutout_mesh` / `decal` assets |

---

## 4. Style-Frequency Matching (Avoiding the "Minecraft Texture Pack" Trap)

Simply pasting noisy photorealistic image textures onto blocky procedural geometry causes jarring visual dissonance. Follow three rules to keep procedural and image-driven elements unified:

1. **Match Spatial Frequency & Roughness:** Keep procedural materials and image textures in the same visual register (e.g., matte gouache + AO ink crevices on Ligne Claire scenes, or calibrated roughness + normal/relief depth on PBR scenes).
2. **Reserve Images for High-Information Surfaces:** Use `imagine` where 2D art or intricate silhouettes beat pure math—celestial charts, instrument dial atlases, murals/tapestries, `cutout_mesh` grilles, `relief_mesh` carvings, MatCaps, and HDRIs—while keeping clean bevels, moldings, and structural framing in crisp parametric 3D geometry.
3. **Use `sample_clamp` on Bounded Art:** Always use `sample_clamp` / `sample_alpha_clamp` on decals, dials, charts, and `cutout_mesh` textures to eliminate edge wrap bleed; reserve wrapping `sample` for tileable materials.

For full quantitative benchmarks across 18 empirical image-generation and `/v1/images/edits` probes (2×2 PBR registration, 10.45-stop chrome-ball HDRI fusion, Clay-to-Texture projection IoU = 0.976, and known failure boundaries), see [IMAGE_GEN_SPIKE.md](IMAGE_GEN_SPIKE.md).
