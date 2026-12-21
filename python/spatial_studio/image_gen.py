"""Strictly opt-in image generation, look-dev paintover, and 3D asset post-processing.

Disabled by default (`ImageGenConfig(enabled=False)`). Pure-procedural Spatial Studio
sessions keep their clean 5-tool surface (`build`, `add`, `edit`, `view`, `query`)
with zero dependency on `OPENAI_API_KEY` unless explicitly opted in.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import uuid

import numpy as np
from PIL import Image

DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = "gpt-image-2.6-sunburst"
DEFAULT_QUALITY = "medium"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT_S = 120.0

VALID_POSTPROCESSORS = ("none", "pbr_2x2", "chrome_hdri", "alpha_atlas")

IMAGE_GEN_WORKFLOW_GUIDE = """\
Optional Image-Gen & Look-Dev Workflow (`imagine` tool enabled):
- **Blockout -> Paintover:** Build a clean 3D architectural/prop blockout first, frame the hero camera with `view`, then run `imagine(mode="edit", source_view="current", prompt=...)` to generate a cohesive artistic paintover locked to your exact 3D silhouette. Read its palette, contrast, and ornament, then refine materials, lighting, and props in `.studio`.
- **Concept Pre-Vis First:** For original stylized worlds, call `imagine(mode="generate", prompt=...)` to establish a single authoritative visual target before modeling geometry and materials to match.
- **Thick 3D Openwork (`cutout_mesh`):** For wrought iron, grilles, fretwork, and carved screens, generate an orthographic transparent RGBA asset (`transparent=True`) and extrude it into a real beveled, watertight 3D mesh with `cutout_mesh mat tex x y z w h thick res=240 bevel=0.6 sculpt=0.4 alpha_cut=0.48` instead of paper-thin alpha cards.
- **Diegetic 2D Art & Micro-Textures:** Use `imagine` for charts, tapestries, frescoes, instrument dial atlases, MatCaps (`matcap(tex)`), heightfield carvings (`relief_mesh`), 2x2 PBR quads (`postprocess="pbr_2x2"` + `normal_map`), and 3-EV chrome-ball HDRIs (`postprocess="chrome_hdri"` + `sky { hdri: "..." }`). Use `sample_clamp` / `sample_alpha_clamp` on bounded decals and sprites.
- **Style-Frequency Matching:** Avoid the "Minecraft texture pack" trap of pasting noisy photoreal textures onto boxy geometry. Match visual frequency, gouache/PBR roughness, crevice AO ink, and lighting contrast across procedural materials and image assets so they belong to one unified world.
"""

IMAGINE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "name": "imagine",
    "description": (
        "Opt-in image generation and look-dev paintover tool (`/v1/images/generations` and `/v1/images/edits`). "
        "Supports concept pre-vis, blockout-to-paintover edits from the live 3D viewport (`source_view='current'|'clay'|'lit'`), "
        "transparent RGBA cutouts for 3D `cutout_mesh`, 2x2 PBR sheet splitting, 3-EV chrome-ball HDRI unwrapping, "
        "and connected-component alpha sprite atlas slicing."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "mode": {
                "type": "string",
                "enum": ["generate", "edit"],
                "description": "'generate' for text-to-image or 'edit' for image-to-image paintover/texture derivation.",
            },
            "prompt": {
                "type": "string",
                "description": "Detailed art-direction or material generation prompt.",
            },
            "name": {
                "type": "string",
                "description": "Short filesystem-safe asset stem (e.g. 'bridge_paintover', 'iron_grille', 'oak_pbr').",
            },
            "size": {
                "type": "string",
                "description": "Output dimensions (e.g. '1024x1024', '1536x1024', '1024x1536').",
            },
            "transparent": {
                "type": "boolean",
                "description": "Request native RGBA transparent background (for `cutout_mesh`, foliage, dials, MatCaps).",
            },
            "source_view": {
                "type": "string",
                "description": (
                    "Required when mode='edit': 'current', 'clay', or 'lit' to capture from the active 3D scene, "
                    "or an existing local image file path."
                ),
            },
            "postprocess": {
                "type": "string",
                "enum": list(VALID_POSTPROCESSORS),
                "description": (
                    "Optional deterministic post-processor: 'none', 'pbr_2x2' (split 2x2 quad into albedo/normal/rough/height), "
                    "'chrome_hdri' (unwrap 3-EV chrome-ball strip into equirectangular Radiance .hdr), "
                    "or 'alpha_atlas' (split RGBA islands into individual PNGs)."
                ),
            },
        },
        "required": ["mode", "prompt", "name"],
    },
}


def _parse_bool_env(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    if not cleaned:
        raise ValueError("Asset name must contain at least one alphanumeric character.")
    return cleaned


def _safe_dsl_ident(name: str) -> str:
    ident = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip())
    if not ident or ident[0].isdigit():
        ident = f"img_{ident}"
    return ident


@dataclass
class ImageGenConfig:
    """Configuration for strictly opt-in image generation and look-dev workflows."""

    enabled: bool = False
    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    quality: str = DEFAULT_QUALITY
    api_key_env: str = DEFAULT_API_KEY_ENV
    base_url: str = DEFAULT_BASE_URL
    asset_dir: str | None = None
    timeout_s: float = DEFAULT_TIMEOUT_S

    @classmethod
    def from_env(
        cls,
        *,
        enabled: bool | None = None,
        provider: str | None = None,
        model: str | None = None,
        quality: str | None = None,
        api_key_env: str | None = None,
        base_url: str | None = None,
        asset_dir: str | None = None,
        timeout_s: float | None = None,
    ) -> ImageGenConfig:
        """Build configuration from environment variables (disabled unless opted in)."""
        env_enabled = _parse_bool_env(os.environ.get("SPATIAL_STUDIO_IMAGE_GEN"))
        return cls(
            enabled=env_enabled if enabled is None else bool(enabled),
            provider=provider or os.environ.get("SPATIAL_STUDIO_IMAGE_GEN_PROVIDER") or DEFAULT_PROVIDER,
            model=model or os.environ.get("SPATIAL_STUDIO_IMAGE_GEN_MODEL") or DEFAULT_MODEL,
            quality=quality or os.environ.get("SPATIAL_STUDIO_IMAGE_GEN_QUALITY") or DEFAULT_QUALITY,
            api_key_env=api_key_env or os.environ.get("SPATIAL_STUDIO_IMAGE_GEN_API_KEY_ENV") or DEFAULT_API_KEY_ENV,
            base_url=base_url or os.environ.get("SPATIAL_STUDIO_IMAGE_GEN_BASE_URL") or DEFAULT_BASE_URL,
            asset_dir=asset_dir if asset_dir is not None else os.environ.get("SPATIAL_STUDIO_IMAGE_GEN_ASSET_DIR"),
            timeout_s=float(timeout_s if timeout_s is not None else DEFAULT_TIMEOUT_S),
        )


def coerce_image_gen_config(config: ImageGenConfig | bool | None) -> ImageGenConfig:
    """Normalize `None | bool | ImageGenConfig` while preserving strict opt-in default."""
    if config is None:
        return ImageGenConfig(enabled=False)
    if isinstance(config, bool):
        return ImageGenConfig(enabled=config)
    if isinstance(config, ImageGenConfig):
        return config
    raise TypeError(f"image_gen must be ImageGenConfig, bool, or None; got {type(config).__name__}")


@dataclass
class ImageAssetResult:
    """Result returned by `ImageGenClient.generate` or `ImageGenClient.edit`."""

    name: str
    mode: str
    path: str
    files: dict[str, str]
    width: int
    height: int
    postprocess: str
    model: str
    elapsed_s: float
    png: bytes | None = None
    dsl_snippet: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---- Deterministic Pillow + NumPy Post-Processors ----


def postprocess_pbr_2x2(png_bytes: bytes, asset_dir: Path, stem: str) -> tuple[dict[str, str], str, dict[str, Any]]:
    """Split a 2x2 PBR quad image into albedo, normal, roughness, and height PNGs."""
    img = Image.open(io.BytesIO(png_bytes))
    img.load()
    w, h = img.size
    hw, hh = w // 2, h // 2
    if hw < 1 or hh < 1:
        raise ValueError(f"pbr_2x2 requires at least a 2x2 image, got {w}x{h}")

    raw_path = asset_dir / f"{stem}.png"
    raw_path.write_bytes(png_bytes)

    albedo_path = asset_dir / f"{stem}_albedo.png"
    normal_path = asset_dir / f"{stem}_normal.png"
    rough_path = asset_dir / f"{stem}_rough.png"
    height_path = asset_dir / f"{stem}_height.png"

    img.crop((0, 0, hw, hh)).convert("RGB").save(albedo_path, format="PNG")
    img.crop((hw, 0, hw * 2, hh)).convert("RGB").save(normal_path, format="PNG")
    img.crop((0, hh, hw, hh * 2)).convert("L").save(rough_path, format="PNG")
    img.crop((hw, hh, hw * 2, hh * 2)).convert("L").save(height_path, format="PNG")

    files = {
        "raw": str(raw_path),
        "albedo": str(albedo_path),
        "normal": str(normal_path),
        "rough": str(rough_path),
        "height": str(height_path),
    }
    ident = _safe_dsl_ident(stem)
    snippet = (
        f'image {ident}_albedo "{albedo_path.name}"\n'
        f'image {ident}_normal "{normal_path.name}" linear=true\n'
        f'image {ident}_rough  "{rough_path.name}" linear=true\n'
        f'image {ident}_height "{height_path.name}" linear=true'
    )
    meta = {"quadrant_size": [hw, hh]}
    return files, snippet, meta


def _srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _detect_panel_circle(panel_lin: np.ndarray) -> tuple[float, float, float]:
    """Estimate chrome-ball `(cx, cy, r)` inside a single strip panel."""
    ph, pw = panel_lin.shape[:2]
    luma = 0.2126 * panel_lin[..., 0] + 0.7152 * panel_lin[..., 1] + 0.0722 * panel_lin[..., 2]
    # Use a conservative threshold relative to panel peak to locate the sphere silhouette
    peak = float(np.percentile(luma, 99.5))
    thresh = max(0.015, peak * 0.08)
    mask = luma > thresh
    ys, xs = np.nonzero(mask)
    if xs.size < 32:
        return pw * 0.5, ph * 0.5, min(pw, ph) * 0.44
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    r = 0.25 * ((x1 - x0) + (y1 - y0))
    # Clamp radius to sensible bounds inside panel
    min_r = min(pw, ph) * 0.22
    max_r = min(pw, ph) * 0.49
    if not (min_r <= r <= max_r):
        return pw * 0.5, ph * 0.5, min(pw, ph) * 0.44
    return cx, cy, r


def _bilinear_sample_rgb(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    xf = np.clip(x, 0.0, w - 1.001)
    yf = np.clip(y, 0.0, h - 1.001)
    x0 = np.floor(xf).astype(np.int32)
    y0 = np.floor(yf).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xf - x0)[..., None]
    fy = (yf - y0)[..., None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    top = c00 * (1.0 - fx) + c10 * fx
    bot = c01 * (1.0 - fx) + c11 * fx
    return (top * (1.0 - fy) + bot * fy).astype(np.float32)


def encode_radiance_hdr(rgb: np.ndarray) -> bytes:
    """Encode a linear float32 `(H, W, 3)` array into uncompressed Radiance RGBE `.hdr` bytes."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) float array, got {rgb.shape}")
    h, w, _ = rgb.shape
    data = np.maximum(np.nan_to_num(rgb.astype(np.float32), nan=0.0, posinf=65504.0, neginf=0.0), 0.0)
    max_c = np.max(data, axis=2)
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    nz = max_c >= 1.0e-32
    if np.any(nz):
        mant, exp = np.frexp(max_c[nz])
        scale = (mant * 256.0 / max_c[nz])[..., None]
        scaled = np.clip(np.floor(data[nz] * scale), 0.0, 255.0).astype(np.uint8)
        rgbe[nz, :3] = scaled
        rgbe[nz, 3] = np.clip(exp + 128, 1, 255).astype(np.uint8)
    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii")
    return header + rgbe.tobytes()


def postprocess_chrome_hdri(
    png_bytes: bytes,
    asset_dir: Path,
    stem: str,
    *,
    out_width: int = 1024,
    out_height: int = 512,
    ev_step: float = 3.0,
) -> tuple[dict[str, str], str, dict[str, Any]]:
    """Merge a 3-EV chrome-ball strip (e.g. [-3, 0, +3] EV or [0, -3, -6] EV) into an equirectangular `.hdr`."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    if w < 12 or h < 4:
        raise ValueError(f"chrome_hdri requires a 3-panel strip image, got {w}x{h}")

    raw_path = asset_dir / f"{stem}.png"
    raw_path.write_bytes(png_bytes)

    pw = w // 3
    panels = [arr[:, i * pw : (i + 1) * pw, :] for i in range(3)]
    panels_lin = [_srgb_to_linear(p) for p in panels]

    # Sort panels brightest -> darkest so both [-3, 0, +3] EV and [0, -3, -6] EV orderings work identically
    means = [float(p.mean()) for p in panels_lin]
    order = sorted(range(3), key=lambda i: means[i], reverse=True)
    # Assign relative inverse-exposure gains spaced by `ev_step` stops from brightest (1.0)
    gains = [1.0, 2.0**ev_step, 2.0 ** (2.0 * ev_step)]

    # Build equirectangular reflection direction grid -> Debevec mirror-ball normal (Nx, Ny)
    u = (np.arange(out_width, dtype=np.float32) + 0.5) / float(out_width)
    v = (np.arange(out_height, dtype=np.float32) + 0.5) / float(out_height)
    uu, vv = np.meshgrid(u, v)
    phi = (uu - 0.5) * (2.0 * math.pi)
    theta = (0.5 - vv) * math.pi

    rx = np.sin(phi) * np.cos(theta)
    ry = np.sin(theta)
    rz = np.cos(phi) * np.cos(theta)

    # Half-vector between reflected ray R and camera view V=(0, 0, 1)
    hx = rx
    hy = ry
    hz = rz + 1.0
    hlen = np.sqrt(hx * hx + hy * hy + hz * hz)
    # Avoid division by zero directly behind sphere (rear antipole)
    safe_len = np.where(hlen > 1e-4, hlen, 1.0)
    nx = np.where(hlen > 1e-4, hx / safe_len, 0.0)
    ny = np.where(hlen > 1e-4, hy / safe_len, 0.0)
    # Clamp radial sampling inside 0.95*r to stay cleanly away from grazing rim glare
    rad = np.sqrt(nx * nx + ny * ny)
    rad_scale = np.where(rad > 0.95, 0.95 / np.maximum(rad, 1e-5), 1.0)
    nx *= rad_scale
    ny *= rad_scale

    accum = np.zeros((out_height, out_width, 3), dtype=np.float32)
    w_sum = np.zeros((out_height, out_width, 1), dtype=np.float32)

    circles: list[list[float]] = []
    for rank, pidx in enumerate(order):
        p_srgb = panels[pidx]
        p_lin = panels_lin[pidx]
        cx, cy, r = _detect_panel_circle(p_lin)
        circles.append([round(cx, 2), round(cy, 2), round(r, 2)])
        sx = cx + nx * r
        sy = cy - ny * r
        s_srgb = _bilinear_sample_rgb(p_srgb, sx, sy)
        s_lin = _bilinear_sample_rgb(p_lin, sx, sy)
        # Hat weight in sRGB domain: downweight clipped highlights on brighter panels and dark floor on darker panels
        lum_s = 0.2126 * s_srgb[..., 0] + 0.7152 * s_srgb[..., 1] + 0.0722 * s_srgb[..., 2]
        if rank == 0:
            # Brightest panel: reliable shadows, exclude clipped highs
            wt = np.clip((0.94 - lum_s) / 0.14, 0.0, 1.0)
        elif rank == 2:
            # Darkest panel: reliable sun/highlights, exclude deep dark noise
            wt = np.clip((lum_s - 0.03) / 0.12, 0.0, 1.0)
        else:
            # Mid exposure: smooth tent peaking in midtones
            wt = np.minimum(
                np.clip((lum_s - 0.03) / 0.12, 0.0, 1.0),
                np.clip((0.94 - lum_s) / 0.14, 0.0, 1.0),
            )
        wt = np.maximum(wt, 1e-4)[..., None]
        accum += (s_lin * gains[rank]) * wt
        w_sum += wt

    hdr_rgb = accum / np.maximum(w_sum, 1e-5)
    hdr_path = asset_dir / f"{stem}.hdr"
    hdr_path.write_bytes(encode_radiance_hdr(hdr_rgb))

    files = {"raw": str(raw_path), "hdri": str(hdr_path)}
    snippet = f'sky {{\n  hdri: "{hdr_path.name}"\n  env_exposure: 1.0\n  env_bg: 1\n}}'
    med = float(np.median(hdr_rgb))
    mx = float(np.max(hdr_rgb))
    stops = math.log2(max(mx, 1e-4) / max(med, 1e-4)) if mx > 0 else 0.0
    meta = {
        "hdri_size": [out_width, out_height],
        "panel_order_bright_to_dark": order,
        "circles": circles,
        "hdr_max": round(mx, 4),
        "hdr_median": round(med, 5),
        "dynamic_range_stops": round(stops, 2),
    }
    return files, snippet, meta


def postprocess_alpha_atlas(
    png_bytes: bytes,
    asset_dir: Path,
    stem: str,
    *,
    alpha_threshold: int = 20,
    min_area_frac: float = 0.002,
    pad_px: int = 4,
) -> tuple[dict[str, str], str, dict[str, Any]]:
    """Split connected-component RGBA islands into `<name>_01.png`, `<name>_02.png`, ..."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    arr = np.asarray(img, dtype=np.uint8)
    h, w, _ = arr.shape

    raw_path = asset_dir / f"{stem}.png"
    raw_path.write_bytes(png_bytes)

    mask = arr[..., 3] > alpha_threshold
    visited = np.zeros((h, w), dtype=np.bool_)
    min_pixels = max(16, int(w * h * min_area_frac))

    # Downsample mask if large so connected-component labeling stays sub-50ms in pure Python/NumPy
    scale = 1
    if max(w, h) > 256:
        scale = max(1, max(w, h) // 256)
        small = mask[::scale, ::scale]
    else:
        small = mask

    sh, sw = small.shape
    s_visited = np.zeros((sh, sw), dtype=np.bool_)
    min_small = max(4, min_pixels // (scale * scale))
    boxes: list[tuple[int, int, int, int, int]] = []  # (x0, y0, x1, y1, area)

    for sy in range(sh):
        row = small[sy]
        if not np.any(row):
            continue
        for sx in range(sw):
            if not row[sx] or s_visited[sy, sx]:
                continue
            q: deque[tuple[int, int]] = deque([(sy, sx)])
            s_visited[sy, sx] = True
            min_x = max_x = sx
            min_y = max_y = sy
            count = 0
            while q:
                cy, cx = q.popleft()
                count += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if ny < 0 or ny >= sh:
                        continue
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        nx = cx + dx
                        if 0 <= nx < sw and small[ny, nx] and not s_visited[ny, nx]:
                            s_visited[ny, nx] = True
                            q.append((ny, nx))
            if count >= min_small:
                # Map bounding box back to full resolution and refine tightly on full alpha mask
                x0 = max(0, min_x * scale - scale)
                y0 = max(0, min_y * scale - scale)
                x1 = min(w, (max_x + 1) * scale + scale)
                y1 = min(h, (max_y + 1) * scale + scale)
                sub = mask[y0:y1, x0:x1]
                ys, xs = np.nonzero(sub)
                if xs.size >= min_pixels:
                    fx0 = max(0, x0 + int(xs.min()) - pad_px)
                    fy0 = max(0, y0 + int(ys.min()) - pad_px)
                    fx1 = min(w, x0 + int(xs.max()) + 1 + pad_px)
                    fy1 = min(h, y0 + int(ys.max()) + 1 + pad_px)
                    boxes.append((fx0, fy0, fx1, fy1, int(xs.size)))

    # Sort deterministically top-to-bottom (row-bucketed), then left-to-right
    row_band = max(1, h // 6)
    boxes.sort(key=lambda b: (b[1] // row_band, b[0]))

    files: dict[str, str] = {"raw": str(raw_path)}
    snippet_lines: list[str] = []
    ident = _safe_dsl_ident(stem)
    island_meta: list[dict[str, Any]] = []

    for idx, (x0, y0, x1, y1, area) in enumerate(boxes, start=1):
        tag = f"{idx:02d}"
        out_path = asset_dir / f"{stem}_{tag}.png"
        img.crop((x0, y0, x1, y1)).save(out_path, format="PNG")
        files[f"island_{tag}"] = str(out_path)
        snippet_lines.append(f'image {ident}_{tag} "{out_path.name}"')
        island_meta.append({"index": idx, "bbox": [x0, y0, x1, y1], "pixels": area})

    # Clean up unused full-res visited reference
    del visited

    meta = {"island_count": len(boxes), "islands": island_meta}
    snippet = "\n".join(snippet_lines) if snippet_lines else f'image {ident} "{raw_path.name}"'
    return files, snippet, meta


# ---- Multipart & HTTP Helpers ----


def _encode_multipart_form(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str,
) -> tuple[bytes, str]:
    boundary = f"----SpatialStudioBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    chunks.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class ImageGenClient:
    """HTTP client for opt-in image generation (`/v1/images/generations`) and edits (`/v1/images/edits`)."""

    def __init__(
        self,
        config: ImageGenConfig,
        *,
        workdir: str | Path | None = None,
        urlopen: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._workdir = Path(workdir) if workdir is not None else None
        self._managed_dir: Path | None = None
        self._urlopen = urlopen or urllib.request.urlopen

    @property
    def asset_dir(self) -> Path:
        if self.config.asset_dir:
            p = Path(self.config.asset_dir)
        elif self._workdir is not None:
            p = self._workdir / "assets"
        else:
            if self._managed_dir is None:
                self._managed_dir = Path(tempfile.mkdtemp(prefix="spatial_studio_assets_"))
            p = self._managed_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _require_enabled_and_key(self) -> str:
        if not self.config.enabled:
            raise RuntimeError(
                "Image generation is disabled by default. Opt in via "
                "ImageGenConfig(enabled=True), SPATIAL_STUDIO_IMAGE_GEN=1, or `--enable-image-gen`."
            )
        if self.config.provider.lower() != "openai":
            raise ValueError(f"Unsupported image_gen provider '{self.config.provider}' (supported: 'openai').")
        api_key = os.environ.get(self.config.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"Image generation is enabled, but environment variable '{self.config.api_key_env}' is not set."
            )
        return api_key

    def _decode_image_response(self, payload: dict[str, Any]) -> bytes:
        data_list = payload.get("data")
        if not isinstance(data_list, list) or not data_list:
            raise RuntimeError("Image API response did not contain a non-empty 'data' list.")
        first = data_list[0]
        if isinstance(first, dict) and first.get("b64_json"):
            return base64.b64decode(first["b64_json"])
        if isinstance(first, dict) and first.get("url"):
            req = urllib.request.Request(str(first["url"]), method="GET")
            with self._urlopen(req, timeout=self.config.timeout_s) as resp:
                return resp.read()
        raise RuntimeError("Image API response entry contained neither 'b64_json' nor 'url'.")

    def _post_request(self, req: urllib.request.Request) -> dict[str, Any]:
        try:
            with self._urlopen(req, timeout=self.config.timeout_s) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            body_preview = ""
            try:
                body_preview = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise RuntimeError(f"Image API HTTP {exc.code}: {body_preview or exc.reason}") from None
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Image API network error: {exc.reason}") from None
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Invalid JSON returned by Image API: {exc}") from None

    def _finalize_asset(
        self,
        *,
        mode: str,
        stem: str,
        png_bytes: bytes,
        postprocess: str,
        elapsed_s: float,
    ) -> ImageAssetResult:
        if postprocess not in VALID_POSTPROCESSORS:
            raise ValueError(
                f"Unknown postprocess '{postprocess}'. Choose one of: {', '.join(VALID_POSTPROCESSORS)}"
            )
        img = Image.open(io.BytesIO(png_bytes))
        img.load()
        width, height = img.size
        out_dir = self.asset_dir

        if postprocess == "none":
            out_path = out_dir / f"{stem}.png"
            out_path.write_bytes(png_bytes)
            files = {"image": str(out_path)}
            primary_path = str(out_path)
            ident = _safe_dsl_ident(stem)
            snippet = f'image {ident} "{out_path.name}"'
            meta: dict[str, Any] = {}
        elif postprocess == "pbr_2x2":
            files, snippet, meta = postprocess_pbr_2x2(png_bytes, out_dir, stem)
            primary_path = files["albedo"]
        elif postprocess == "chrome_hdri":
            files, snippet, meta = postprocess_chrome_hdri(png_bytes, out_dir, stem)
            primary_path = files["hdri"]
        elif postprocess == "alpha_atlas":
            files, snippet, meta = postprocess_alpha_atlas(png_bytes, out_dir, stem)
            primary_path = files.get("island_01", files["raw"])
        else:
            raise ValueError(f"Unsupported postprocess '{postprocess}'")

        return ImageAssetResult(
            name=stem,
            mode=mode,
            path=primary_path,
            files=files,
            width=width,
            height=height,
            postprocess=postprocess,
            model=self.config.model,
            elapsed_s=elapsed_s,
            png=png_bytes,
            dsl_snippet=snippet,
            metadata=meta,
        )

    def generate(
        self,
        prompt: str,
        name: str,
        *,
        size: str = "1024x1024",
        transparent: bool = False,
        postprocess: str = "none",
    ) -> ImageAssetResult:
        """Generate a new image asset via `POST /v1/images/generations`."""
        api_key = self._require_enabled_and_key()
        stem = _sanitize_name(name)
        if postprocess not in VALID_POSTPROCESSORS:
            raise ValueError(
                f"Unknown postprocess '{postprocess}'. Choose one of: {', '.join(VALID_POSTPROCESSORS)}"
            )

        body: dict[str, Any] = {
            "model": self.config.model,
            "prompt": prompt,
            "size": size,
            "quality": self.config.quality,
            "output_format": "png",
        }
        if transparent:
            body["background"] = "transparent"

        url = f"{self.config.base_url.rstrip('/')}/images/generations"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        t0 = time.monotonic()
        payload = self._post_request(req)
        png_bytes = self._decode_image_response(payload)
        return self._finalize_asset(
            mode="generate",
            stem=stem,
            png_bytes=png_bytes,
            postprocess=postprocess,
            elapsed_s=time.monotonic() - t0,
        )

    def edit(
        self,
        prompt: str,
        name: str,
        source_image_path: str | Path,
        *,
        size: str = "1536x1024",
        transparent: bool = False,
        postprocess: str = "none",
    ) -> ImageAssetResult:
        """Edit an existing render/image via `POST /v1/images/edits` (paintover, clay-to-texture, 2-pass PBR)."""
        api_key = self._require_enabled_and_key()
        stem = _sanitize_name(name)
        if postprocess not in VALID_POSTPROCESSORS:
            raise ValueError(
                f"Unknown postprocess '{postprocess}'. Choose one of: {', '.join(VALID_POSTPROCESSORS)}"
            )

        src_path = Path(source_image_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image for edit not found: {src_path}")
        src_bytes = src_path.read_bytes()
        mime_type = mimetypes.guess_type(src_path.name)[0] or "image/png"

        fields: dict[str, str] = {
            "model": self.config.model,
            "prompt": prompt,
            "size": size,
            "quality": self.config.quality,
            "output_format": "png",
        }
        if transparent:
            fields["background"] = "transparent"

        body, content_type = _encode_multipart_form(
            fields=fields,
            file_field="image",
            filename=src_path.name,
            file_bytes=src_bytes,
            content_type=mime_type,
        )
        url = f"{self.config.base_url.rstrip('/')}/images/edits"
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": content_type,
            },
        )
        t0 = time.monotonic()
        payload = self._post_request(req)
        png_bytes = self._decode_image_response(payload)
        return self._finalize_asset(
            mode="edit",
            stem=stem,
            png_bytes=png_bytes,
            postprocess=postprocess,
            elapsed_s=time.monotonic() - t0,
        )
