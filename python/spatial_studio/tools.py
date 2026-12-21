"""Unified 5-tool agent surface (`build`, `add`, `edit`, `view`, `query`) + replay-logged StudioSession."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spatial_studio._core import StudioEngine
from spatial_studio.image_gen import (
    IMAGE_GEN_WORKFLOW_GUIDE,
    IMAGINE_TOOL_SCHEMA,
    ImageAssetResult,
    ImageGenClient,
    ImageGenConfig,
    _sanitize_name,
    coerce_image_gen_config,
)
from spatial_studio.replay import ReplayLog, ToolCallRecord

SYSTEM_PROMPT = """\
You are modeling in Spatial Studio (right-handed, Y-up, meters; unit suffixes mm/cm/m/km/ms/s/deg/rad).
Work declaratively with `.studio` v2 blocks (supports trailing `\\` line continuations and multiline `(...)` expressions):
- `const NAME = expr` and `fn name(a, b) = expr` for shared parameters, palettes, and math/easing helpers (usable in `tex`, `mat`, `def`, `scene`). Trig: `sin`/`cos`/`tan` (and `sind`/`cosd`/`tand`) take degrees; `sinr`/`cosr`/`tanr` take radians.
- `tex <name> W [H] | WxH { clear/grad/rgrad/rect/circle/ellipse/line/arc/poly/ring/text/arc_text/clip_circle/clip_rect/checker/stripes/for/if/else/let ... }` for crisp rectangular (16..1024) 2D decals, gauges, dials, and vector typography (`text #col x y h "STR" align=center rot=deg max_w=..`, `arc_text #col cx cy r start end h "STR" [flip=1]`) in [0,1] UV space.
- `mat <name> #hex [rough=.. metal=.. coat=.. trans=.. ior=.. sss=.. emit=..]`, layered `mat <name> [extends <parent>] { base ...; layer ...; grime ...; wear ...; dust ...; }`, or procedural multi-channel block:
  `mat <name> { let ...; color = ...; rough = ...; metal = ...; bump = ...; coat = ...; trans = ...; ior = ...; sss = ...; emit = scalar_or_color; deform = vec3(...) | deform_x/deform_y/deform_z = ...; }`
  Shader builtins: `x,y,z` (local pos), `wx,wy,wz` (world pos), `nx,ny,nz` (normal), `u,v` (UV), `ao`, `curv`, `t`, `fbm`, `voronoi` (`.dist/.edge/.cell`), `ridged`, `brick`, `weave`, `noise`, `sample(tex_name, u, v)`, `mix`/`lerp`, `remap`, `step`, `ramp`, `smooth`, `smoother`, `clamp`, `saturate`, `hypot`, `rgb`/`vec3`, `hsv`, `luma`, `dot`, `cross`, `normalize`, `length`, `sind`/`sinr`.
- `def <name> [param=default ...] { ... }` reusable parametric assemblies (supports recursion up to depth 16) with named 6-DOF `port <name> at x y z dir nx ny nz [up ux uy uz]`, `scene <name> { sky/sun/rig/response/verify/camera/light/timeline ... }`.
- `.studio` v2 composition & assembly: pure non-emitting `let var = part(...)` values vs. explicit placement `place`, 6-DOF port mating `attach A.port to B.port [roll=.. offset=..]`, two-point `span` bridges, gravity-resting `seat A on B`, surface `project`, `rig` 3-point/studio lighting, `response` look-dev (`pbr`/`toon`/`gouache`/`ink`), and `verify` thresholds.
- Spatial combinators & control flow: `at`, `group <name>`, `paint <mat>` or `paint old -> new ...`, `mirror x|y|z|xz [keep=1]`, `radial N [r=0 start=0 span=360 axis=y face=1]` (binds `i,a,u`), `grid nx [ny] nz [dx= dy= dz= centered=1]` (binds `ix,iy,iz,i`), `for var N | a,b,c | start..end[..step]`, `if/else if/else`, `let`, `joint name px py pz ax ay az angle [local=1] { ... }`. Add `bounds=0` on decorative backdrop groups/parts to exclude them from auto-framing bounds.
- Geometry: `box` (`bevel=`), `cyl` (`bevel=`, `r0`/`r1`), `disc` (`inner_r=`, `h=`, `n=`), `band` (`thickness=`, `start=`, `span=`, `n=`), `ball`, `ring`, `rod`, `beam`, `lathe`, `extrude`, `tube` (tapered `x,y,z:r_i`, elliptical `aspect=`, `roll=`), `sweep`, `loft`, `surface` (`thickness=`, `back_mat=`, `flip=1`), `shell`, `warp`, `catenary`, `branch`, `hull`, `union`/`diff`/`intersect`, `sdf M [res=40] { ... }` (`ball`, `box`, `cyl`, `cone`, `capsule`, `torus`, `smin`, `sdiff`, `sinter`, `round`, `onion`, `displace [seed=...]`, `mirror`, `for`, `if/else`, `let`), `subd M [levels=2 mirror=x|y|z] { v/f/crease }`, `subd_loft M [levels=2 sharp=70 closed=0 cap=1 mirror=x|y|z crease_cols=i0,i1 crease_weight=2.0 thickness=0 back_mat=M2] { ring [z=...] [crease=...] ... }`, `scatter` (`exclude=`, `exclude_pad=`, `avoid_occluded=1`, cached across `time`), `drop`, `drape`, `decal`.
Workflow:
1. Author named `const`, `fn`, `tex`, `mat`, `def`, and `scene` blocks with `build` (each `build`/`add`/`edit` reports compact spatial verification counts: overlaps, floating, near_miss_gaps).
2. Inspect silhouettes with `view(mode="sheet")` or `view(mode="clay")`, inspect intrinsic AOV passes with `view(pass="albedo"|"normal"|"direct"|"shadow"|"indirect"|"final")`, slice interiors with signed `cuts` (e.g. `["+x=0.0", "-z=-0.8"]` with matte pochè cut faces), verify contacts/overlaps with `query(kind="verify")` or `query(path=...)` (supports bare names & globs like `**/saturn`), then refine surgically with `edit` or `add`.
3. For look-dev realism, inspect with `view(mode="pathtrace", spp=16)` (supports `pass`) and for 4D motion use `view(mode="play", t0=0, t1=6)`.
"""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "build",
        "description": (
            "Define or replace one or more top-level `.studio` blocks (`const`, `fn`, `tex`, `mat`, `def`, `scene`). "
            "Compiles incrementally, runs spatial verification, and renders the last supplied entry."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Valid `.studio` source containing one or more top-level definitions.",
                }
            },
            "required": ["code"],
        },
    },
    {
        "type": "function",
        "name": "add",
        "description": "Append one or more `.studio` statements inside an existing block definition.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Target top-level definition name."},
                "code": {"type": "string", "description": "Statements to append inside the block."},
            },
            "required": ["name", "code"],
        },
    },
    {
        "type": "function",
        "name": "edit",
        "description": "Surgically replace a unique exact literal substring inside a named definition.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Target top-level definition name."},
                "find": {"type": "string", "description": "Exact unique substring to locate."},
                "replace": {"type": "string", "description": "Replacement text."},
            },
            "required": ["name", "find", "replace"],
        },
    },
    {
        "type": "function",
        "name": "view",
        "description": (
            "Inspect the active or named screen: change camera/orbit/focus/bidirectional section cuts/time `t`, "
            "switch diagnostic modes (`lit`, `clay`, `wire`, `albedo`, `rough`, `normal`, `ao`, `curv`, `depth`), "
            "inspect intrinsic AOV passes (`final`, `albedo`, `normal`, `direct`, `shadow`, `indirect`), "
            "request a 2x2 turnaround `sheet`, a 360-deg `turntable` burst, a 4D `play` animation clip, "
            "or a GPU `pathtrace` look-dev frame."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "screen": {"type": "string", "description": "Optional top-level definition to switch to."},
                "camera": {"type": "string", "description": "Optional named camera defined in the scene (e.g. 'hero', 'detail')."},
                "mode": {
                    "type": "string",
                    "enum": [
                        "lit",
                        "clay",
                        "wire",
                        "albedo",
                        "rough",
                        "normal",
                        "ao",
                        "curv",
                        "depth",
                        "sheet",
                        "turntable",
                        "play",
                        "pathtrace",
                    ],
                },
                "pass": {
                    "type": "string",
                    "enum": ["final", "albedo", "normal", "direct", "shadow", "indirect"],
                    "description": "Intrinsic AOV render pass (supported by both raster and pathtrace modes).",
                },
                "az": {"type": "number", "description": "Camera azimuth angle in degrees."},
                "el": {"type": "number", "description": "Camera elevation angle in degrees."},
                "eye": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "target": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "fov": {"type": "number", "description": "Vertical field of view in degrees."},
                "ortho": {"type": "boolean", "description": "Use orthographic framing."},
                "path": {"type": "string", "description": "Focus camera closely on an instance path (supports bare names and `*`/`**` globs)."},
                "cuts": {
                    "description": (
                        "World-space section-plane cuts: legacy max-only `[x, y, z]`, signed strings "
                        "`[\"+x=0.0\", \"-z=-0.5\"]` (or `[\"x>0\", \"z<-0.5\"]`; `[]` clears), or dict "
                        "`{\"+x\": 0.0, \"-z\": -0.5}` / `{\"min\": [...], \"max\": [...]}`."
                    ),
                },
                "cuts_min": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Optional lower-bound world-space cut planes [x, y, z] (clips world < cuts_min).",
                },
                "time": {"type": "number", "description": "Evaluate 4D scene at time t (seconds)."},
                "frames": {"type": "integer", "description": "Frame count for `turntable` or `play`."},
                "t0": {"type": "number", "description": "Clip start time (seconds) for `play`."},
                "t1": {"type": "number", "description": "Clip end time (seconds) for `play`."},
                "spp": {"type": "integer", "description": "Samples per pixel for `pathtrace`."},
                "bounces": {"type": "integer", "description": "Max light bounces for `pathtrace`."},
                "no_bloom": {"type": "boolean", "description": "Disable post-process bloom for this render."},
                "clamp": {"type": "number", "description": "Optional firefly radiance clamp threshold for `pathtrace`."},
                "no_denoise": {"type": "boolean", "description": "Disable edge-preserving denoiser for `pathtrace`."},
            },
        },
    },
    {
        "type": "function",
        "name": "query",
        "description": (
            "Query exact world-space geometry via the BVH spatial index: measure bounds/children/support/overlap "
            "at `path` (supports bare names and `*`/`**` globs), run deterministic spatial verification "
            "(`kind=\"verify\"` or `verify=true`) for overlaps/floaters/gaps, ray-pick at image pixel `[px, py]`, "
            "read `.studio` source, or export `.glb`/`.usda`/`.html`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["measure", "verify"],
                    "description": "Query kind: 'measure' (default) or 'verify' for structured overlap/floating/gap diagnostics.",
                },
                "verify": {
                    "type": "boolean",
                    "description": "Shorthand flag to run deterministic BVH spatial verification (same as kind='verify').",
                },
                "tol_mm": {"type": "number", "description": "Optional overlap/contact tolerance override in mm for verify."},
                "gap_mm": {"type": "number", "description": "Optional floating gap threshold override in mm for verify."},
                "check_internal": {"type": "boolean", "description": "Also check sibling overlaps inside the same parent group/def."},
                "path": {"type": "string", "description": "Instance path or glob pattern to measure (empty string for root)."},
                "pick": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Pixel coordinates [px, py] for exact BVH ray pick.",
                },
                "read_source": {"type": "string", "description": "Definition name to inspect source (`*` for all)."},
                "export_path": {"type": "string", "description": "Optional output file path (.glb, .usda, .html)."},
            },
        },
    },
]

_CUT_INF = 1.0e6
_AXIS_MAP = {"x": 0, "y": 1, "z": 2}


def _apply_cut_rule(spec: str, cmin: list[float], cmax: list[float]) -> None:
    s = spec.strip().lower().replace(" ", "")
    if not s or s in ("none", "clear", "reset"):
        return
    # Forms: "+x=0.5", "-z=-0.2", "x>0.5", "x>=0.5", "z<-0.2", "z<=-0.2"
    if len(s) >= 4 and s[0] in ("+", "-") and s[1] in _AXIS_MAP and s[2] == "=":
        ax = _AXIS_MAP[s[1]]
        val = float(s[3:])
        if s[0] == "+":
            cmax[ax] = val
        else:
            cmin[ax] = val
        return
    if len(s) >= 3 and s[0] in _AXIS_MAP:
        ax = _AXIS_MAP[s[0]]
        rest = s[1:]
        if rest.startswith(">="):
            cmax[ax] = float(rest[2:])
            return
        if rest.startswith(">"):
            cmax[ax] = float(rest[1:])
            return
        if rest.startswith("<="):
            cmin[ax] = float(rest[2:])
            return
        if rest.startswith("<"):
            cmin[ax] = float(rest[1:])
            return
        if rest.startswith("="):
            cmax[ax] = float(rest[1:])
            return
    raise ValueError(
        f"Invalid cut plane '{spec}'; use e.g. '+x=0.0', '-z=-0.5', 'x>0', or 'z<-0.5'"
    )


def _parse_cuts(
    cuts: list[float] | list[str] | dict[str, Any] | str | None,
    cuts_min: list[float] | None = None,
) -> tuple[list[float] | None, list[float] | None]:
    if cuts is None and cuts_min is None:
        return None, None
    cmin = [-_CUT_INF, -_CUT_INF, -_CUT_INF]
    cmax = [_CUT_INF, _CUT_INF, _CUT_INF]
    if cuts is not None:
        if isinstance(cuts, str):
            for part in cuts.split(","):
                if part.strip():
                    _apply_cut_rule(part, cmin, cmax)
        elif isinstance(cuts, dict):
            if "min" in cuts:
                cmin = [float(v) for v in cuts["min"]]
            if "max" in cuts:
                cmax = [float(v) for v in cuts["max"]]
            for k, v in cuts.items():
                if k in ("min", "max"):
                    continue
                ks = str(k).strip().lower().replace(" ", "")
                if ks in ("+x", "+y", "+z", "x", "y", "z", "x>", "y>", "z>"):
                    ax = _AXIS_MAP[ks.lstrip("+").rstrip(">")]
                    cmax[ax] = float(v)
                elif ks in ("-x", "-y", "-z", "x<", "y<", "z<"):
                    ax = _AXIS_MAP[ks.lstrip("-").rstrip("<")]
                    cmin[ax] = float(v)
                else:
                    raise ValueError(f"Unknown cut key '{k}'")
        elif isinstance(cuts, (list, tuple)):
            if len(cuts) == 0:
                pass  # reset cuts
            elif len(cuts) == 3 and all(isinstance(x, (int, float)) for x in cuts):
                cmax = [float(x) for x in cuts]
            elif all(isinstance(x, str) for x in cuts):
                for item in cuts:
                    _apply_cut_rule(item, cmin, cmax)
            else:
                raise ValueError(
                    "cuts must be [x, y, z], a list of signed strings like ['+x=0', '-z=-0.5'], or a dict"
                )
        else:
            raise ValueError(f"Unsupported cuts specification: {type(cuts).__name__}")
    if cuts_min is not None:
        cmin = [float(v) for v in cuts_min]
    return cmin, cmax


@dataclass
class ToolResult:
    ok: bool
    text: str
    stats: dict[str, Any] = field(default_factory=dict)
    png: bytes | None = None
    frames_rgb: list[tuple[float, bytes]] | None = None
    frame_size: tuple[int, int] | None = None

    def png_base64(self) -> str | None:
        if self.png is None:
            return None
        return base64.b64encode(self.png).decode("ascii")


class StudioSession:
    """High-level stateful session implementing the 5-tool agent surface (+ strictly opt-in `imagine`)."""

    def __init__(
        self,
        width: int = 768,
        height: int = 768,
        bake_ao_rays: int = 12,
        image_gen: ImageGenConfig | bool | None = None,
        workdir: str | Path | None = None,
    ) -> None:
        self.engine = StudioEngine(width=width, height=height, bake_ao_rays=bake_ao_rays)
        self.width = width
        self.height = height
        self.replay = ReplayLog()
        self.image_gen: ImageGenConfig = coerce_image_gen_config(image_gen)
        self.workdir: Path | None = Path(workdir) if workdir is not None else None
        self._image_client: ImageGenClient | None = None
        if self.workdir is not None:
            self.engine.set_base_dir(str(self.workdir))

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        if self.image_gen.enabled:
            return [*TOOL_SCHEMAS, IMAGINE_TOOL_SCHEMA]
        return list(TOOL_SCHEMAS)

    @property
    def system_prompt(self) -> str:
        if self.image_gen.enabled:
            return f"{SYSTEM_PROMPT}\n{IMAGE_GEN_WORKFLOW_GUIDE}"
        return SYSTEM_PROMPT

    @property
    def image_client(self) -> ImageGenClient:
        if self._image_client is None:
            self._image_client = ImageGenClient(self.image_gen, workdir=self.workdir)
        return self._image_client

    def dispatch(self, tool_name: str, args: dict[str, Any]) -> ToolResult:
        if tool_name == "build":
            return self.build(**args)
        if tool_name == "add":
            return self.add(**args)
        if tool_name == "edit":
            return self.edit(**args)
        if tool_name == "view":
            vargs = dict(args)
            if "pass" in vargs and "pass_name" not in vargs:
                vargs["pass_name"] = vargs.pop("pass")
            return self.view(**vargs)
        if tool_name == "query":
            return self.query(**args)
        if tool_name == "imagine":
            if not self.image_gen.enabled:
                return ToolResult(
                    ok=False,
                    text=(
                        "Tool 'imagine' is disabled by default. Opt in via "
                        "ImageGenConfig(enabled=True), SPATIAL_STUDIO_IMAGE_GEN=1, or `--enable-image-gen`."
                    ),
                )
            return self.imagine(**args)
        return ToolResult(ok=False, text=f"Unknown tool '{tool_name}'.")

    def imagine(
        self,
        mode: str = "generate",
        prompt: str = "",
        name: str = "",
        size: str | None = None,
        transparent: bool = False,
        source_view: str | None = None,
        postprocess: str = "none",
    ) -> ToolResult:
        """Strictly opt-in image generation / blockout-paintover tool."""
        if not self.image_gen.enabled:
            raise RuntimeError(
                "Image generation is disabled by default. Opt in via "
                "ImageGenConfig(enabled=True), SPATIAL_STUDIO_IMAGE_GEN=1, or `--enable-image-gen`."
            )

        mode_l = mode.strip().lower()
        if mode_l not in ("generate", "edit"):
            return ToolResult(ok=False, text=f"imagine error: mode must be 'generate' or 'edit', got '{mode}'")
        if not prompt.strip():
            return ToolResult(ok=False, text="imagine error: prompt cannot be empty")
        if not name.strip():
            return ToolResult(ok=False, text="imagine error: name cannot be empty")

        try:
            client = self.image_client
            if self.workdir is None:
                self.engine.set_base_dir(str(client.asset_dir))

            asset: ImageAssetResult
            if mode_l == "generate":
                eff_size = size or "1024x1024"
                asset = client.generate(
                    prompt=prompt,
                    name=name,
                    size=eff_size,
                    transparent=transparent,
                    postprocess=postprocess,
                )
            else:
                eff_size = size or "1536x1024"
                src_spec = source_view or "current"
                if src_spec in ("current", "clay", "lit"):
                    prev_mode: str | None = None
                    if src_spec in ("clay", "lit"):
                        cam = self.engine.camera_state()
                        prev_mode = str(cam.get("mode", "lit"))
                        if prev_mode != src_spec:
                            self.engine.set_view(mode=src_spec)
                    try:
                        raw_png, _ = self.engine.render_png()
                    finally:
                        if prev_mode is not None and prev_mode != src_spec:
                            self.engine.set_view(mode=prev_mode)
                    safe = _sanitize_name(name)
                    src_path = client.asset_dir / f"_source_{safe}.png"
                    src_path.write_bytes(bytes(raw_png))
                else:
                    cand = Path(src_spec)
                    if not cand.is_file() and self.workdir is not None and (self.workdir / src_spec).is_file():
                        cand = self.workdir / src_spec
                    elif not cand.is_file() and (client.asset_dir / src_spec).is_file():
                        cand = client.asset_dir / src_spec
                    src_path = cand

                asset = client.edit(
                    prompt=prompt,
                    name=name,
                    source_image_path=src_path,
                    size=eff_size,
                    transparent=transparent,
                    postprocess=postprocess,
                )

            call_args = {
                k: v
                for k, v in {
                    "mode": mode_l,
                    "prompt": prompt,
                    "name": name,
                    "size": size,
                    "transparent": transparent if transparent else None,
                    "source_view": source_view,
                    "postprocess": postprocess if postprocess != "none" else None,
                }.items()
                if v is not None
            }
            self.replay.record(ToolCallRecord(tool="imagine", args=call_args))

            file_lines = "\n".join(f"  - {k}: {v}" for k, v in asset.files.items())
            text = (
                f"Imagined ({asset.mode}, {asset.width}x{asset.height}, {asset.postprocess}) "
                f"with {asset.model} in {asset.elapsed_s:.2f}s:\n"
                f"{file_lines}\n"
                f"DSL:\n{asset.dsl_snippet}"
            )
            stats: dict[str, Any] = {
                "name": asset.name,
                "mode": asset.mode,
                "path": asset.path,
                "files": dict(asset.files),
                "width": asset.width,
                "height": asset.height,
                "postprocess": asset.postprocess,
                "model": asset.model,
                "elapsed_s": asset.elapsed_s,
                "dsl_snippet": asset.dsl_snippet,
                **asset.metadata,
            }
            return ToolResult(ok=True, text=text, stats=stats, png=asset.png)
        except Exception as exc:
            return ToolResult(ok=False, text=f"imagine error: {exc}")

    def build(self, code: str, render: bool = True) -> ToolResult:
        try:
            stats = self.engine.build(code)
            png = None
            if render:
                png, stats = self.engine.render_png()
            self.replay.record(ToolCallRecord(tool="build", args={"code": code}))
            return ToolResult(ok=True, text=self._format_summary("Built", stats), stats=stats, png=png)
        except Exception as exc:
            return ToolResult(ok=False, text=f"build error: {exc}")

    def add(self, name: str, code: str, render: bool = True) -> ToolResult:
        try:
            stats = self.engine.add(name, code)
            png = None
            if render:
                png, stats = self.engine.render_png()
            self.replay.record(ToolCallRecord(tool="add", args={"name": name, "code": code}))
            return ToolResult(ok=True, text=self._format_summary(f"Added to {name}", stats), stats=stats, png=png)
        except Exception as exc:
            return ToolResult(ok=False, text=f"add error: {exc}")

    def edit(self, name: str, find: str, replace: str, render: bool = True) -> ToolResult:
        try:
            stats = self.engine.edit(name, find, replace)
            png = None
            if render:
                png, stats = self.engine.render_png()
            self.replay.record(
                ToolCallRecord(tool="edit", args={"name": name, "find": find, "replace": replace})
            )
            return ToolResult(ok=True, text=self._format_summary(f"Edited {name}", stats), stats=stats, png=png)
        except Exception as exc:
            return ToolResult(ok=False, text=f"edit error: {exc}")

    def view(
        self,
        screen: str | None = None,
        mode: str | None = None,
        pass_name: str | None = None,
        az: float | None = None,
        el: float | None = None,
        eye: list[float] | None = None,
        target: list[float] | None = None,
        fov: float | None = None,
        ortho: bool = False,
        path: str | None = None,
        camera: str | None = None,
        cuts: list[float] | list[str] | dict[str, Any] | str | None = None,
        cuts_min: list[float] | None = None,
        time: float | None = None,
        frames: int = 12,
        t0: float = 0.0,
        t1: float | None = None,
        spp: int = 16,
        bounces: int = 5,
        no_bloom: bool = False,
        clamp: float | None = None,
        no_denoise: bool = False,
    ) -> ToolResult:
        call_args = {
            k: v
            for k, v in {
                "screen": screen,
                "mode": mode,
                "pass": pass_name,
                "az": az,
                "el": el,
                "eye": eye,
                "target": target,
                "fov": fov,
                "ortho": ortho if ortho else None,
                "path": path,
                "camera": camera,
                "cuts": cuts,
                "cuts_min": cuts_min,
                "time": time,
                "frames": frames if mode in ("turntable", "play") else None,
                "t0": t0 if mode == "play" else None,
                "t1": t1 if mode == "play" else None,
                "spp": spp if mode == "pathtrace" else None,
                "bounces": bounces if mode == "pathtrace" else None,
                "no_bloom": no_bloom if no_bloom else None,
                "clamp": clamp,
                "no_denoise": no_denoise if no_denoise else None,
            }.items()
            if v is not None
        }
        try:
            if screen:
                self.engine.set_screen(screen)

            parsed_min, parsed_max = _parse_cuts(cuts, cuts_min)
            raster_mode = mode if mode not in (None, "sheet", "turntable", "play", "pathtrace") else None
            view_stats = self.engine.set_view(
                az=az,
                el=el,
                eye=eye,
                target=target,
                fov=fov,
                ortho=ortho,
                path=path,
                mode=raster_mode,
                cuts=parsed_max,
                cuts_min=parsed_min,
                time=time,
                pass_name=pass_name,
                camera_name=camera,
            )

            self.replay.record(ToolCallRecord(tool="view", args=call_args))

            if mode == "sheet":
                png, stats = self.engine.render_sheet_png("lit", no_bloom=no_bloom)
                return ToolResult(
                    ok=True,
                    text=self._format_summary("2x2 turnaround sheet", stats),
                    stats=stats,
                    png=png,
                )

            if mode == "turntable":
                rgb_list, w, h, stats = self.engine.render_turntable_rgb(
                    frames=frames, elevation_deg=el if el is not None else 22.0
                )
                stamped = [(i * 0.125, bytes(b)) for i, b in enumerate(rgb_list)]
                return ToolResult(
                    ok=True,
                    text=f"Rendered {len(stamped)}-frame 360-deg parallax turntable ({w}x{h}) in {stats.get('gpu_ms', 0.0):.1f} ms.",
                    stats=stats,
                    frames_rgb=stamped,
                    frame_size=(w, h),
                )

            if mode == "play":
                pairs, w, h, stats = self.engine.render_play_rgb(t0=t0, t1=t1, frames=frames)
                stamped = [(float(ts), bytes(b)) for ts, b in pairs]
                return ToolResult(
                    ok=True,
                    text=f"Rendered {len(stamped)}-frame 4D clip ({w}x{h}) in {stats.get('gpu_ms', 0.0):.1f} ms.",
                    stats=stats,
                    frames_rgb=stamped,
                    frame_size=(w, h),
                )

            if mode == "pathtrace":
                pt_w = min(self.width, 512)
                pt_h = min(self.height, 512)
                png, stats = self.engine.pathtrace_png(
                    width=pt_w,
                    height=pt_h,
                    spp=spp,
                    bounces=bounces,
                    pass_name=pass_name,
                    clamp=clamp,
                    no_denoise=no_denoise,
                    no_bloom=no_bloom,
                )
                p_label = stats.get("pass", pass_name or "final")
                return ToolResult(
                    ok=True,
                    text=f"Path-traced {stats.get('screen')} ({pt_w}x{pt_h}, pass={p_label}, {spp} spp, {bounces} bounces) in {stats.get('gpu_ms', 0.0):.1f} ms.",
                    stats=stats,
                    png=png,
                )

            png, stats = self.engine.render_png(pass_name=pass_name, no_bloom=no_bloom)
            extra = f"\n{view_stats['focus_info']}" if "focus_info" in view_stats else ""
            label = f"pass={pass_name}" if pass_name and mode is None else (mode or stats.get("mode", "lit"))
            return ToolResult(
                ok=True,
                text=self._format_summary(f"View ({label})", stats) + extra,
                stats=stats,
                png=png,
            )
        except Exception as exc:
            return ToolResult(ok=False, text=f"view error: {exc}")

    def query(
        self,
        path: str = "",
        pick: list[float] | None = None,
        read_source: str | None = None,
        export_path: str | None = None,
        kind: str | None = None,
        verify: bool = False,
        tol_mm: float | None = None,
        gap_mm: float | None = None,
        check_internal: bool = False,
        max_findings: int = 200,
        geometry_only: bool = False,
    ) -> ToolResult:
        try:
            lines: list[str] = []
            stats: dict[str, Any] = {}
            do_verify = verify or (kind is not None and kind.strip().lower() == "verify")
            if do_verify:
                rep = self.engine.query_verify(
                    tol_mm=tol_mm,
                    gap_mm=gap_mm,
                    check_internal=check_internal,
                    max_findings=max_findings,
                    geometry_only=geometry_only,
                )
                stats["verify"] = rep
                lines.append(
                    f"Verify '{rep['screen']}': {rep['overlaps']} overlaps (> {rep['tol_mm']:.1f}mm), "
                    f"{rep['floating']} floating (> {rep['gap_mm']:.1f}mm), "
                    f"{rep['near_miss_gaps']} near_miss_gaps "
                    f"(parts_checked={rep['parts_checked']}, verify={rep['verify_ms']:.2f}ms)"
                )
                for idx, f in enumerate(rep.get("findings", [])[:25], 1):
                    pt = f.get("point", [0.0, 0.0, 0.0])
                    lines.append(
                        f"  {idx:2d}. [{f['severity']}/{f['kind']}] {f['part_a']} <-> {f['part_b']} | "
                        f"{f['metric_mm']:.2f} mm @ [{pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f}] | {f['suggested_cut']}"
                    )
            if read_source is not None:
                src = self.engine.source(None if read_source == "*" else read_source)
                lines.append(src)
            if pick is not None:
                lines.append(self.engine.query_pick(float(pick[0]), float(pick[1])))
            if export_path is not None:
                Path(export_path).parent.mkdir(parents=True, exist_ok=True)
                exp = self.engine.export(export_path)
                stats["export"] = exp
                lines.append(
                    f"Exported {exp['format']} -> {exp['path']} ({exp['bytes']} bytes, {exp['triangles']} tris)."
                )
            if not do_verify and read_source is None and pick is None and export_path is None:
                lines.append(self.engine.query_measure(path))
            return ToolResult(ok=True, text="\n".join(lines), stats=stats)
        except Exception as exc:
            return ToolResult(ok=False, text=f"query error: {exc}")

    def query_verify(
        self,
        tol_mm: float | None = None,
        gap_mm: float | None = None,
        check_internal: bool = False,
        max_findings: int = 200,
        geometry_only: bool = False,
    ) -> ToolResult:
        """Convenience wrapper for structured spatial verification (`query(kind='verify')`)."""
        return self.query(
            kind="verify",
            tol_mm=tol_mm,
            gap_mm=gap_mm,
            check_internal=check_internal,
            max_findings=max_findings,
            geometry_only=geometry_only,
        )

    def save_source(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.engine.source(), encoding="utf-8")
        return p

    @staticmethod
    def _format_summary(prefix: str, stats: dict[str, Any]) -> str:
        verify_str = ""
        if "verify_overlaps" in stats:
            verify_str = (
                f" | verify: {stats.get('verify_overlaps', 0)} overlaps, "
                f"{stats.get('verify_floating', 0)} floating, "
                f"{stats.get('verify_near_miss_gaps', 0)} near_miss_gaps"
            )
        return (
            f"{prefix}: {stats.get('screen', '?')} | "
            f"{stats.get('parts', 0)} parts ({stats.get('unique_meshes', 0)} unique), "
            f"{stats.get('triangles', 0):,} tris, {stats.get('materials', 0)} mats | "
            f"compile {stats.get('compile_ms', 0.0):.1f} ms "
            f"(mesh hits {stats.get('mesh_cache_hits', 0)}/{stats.get('mesh_cache_hits', 0) + stats.get('mesh_cache_misses', 0)})"
            + (f", gpu {stats['gpu_ms']:.1f} ms" if "gpu_ms" in stats else "")
            + verify_str
        )
