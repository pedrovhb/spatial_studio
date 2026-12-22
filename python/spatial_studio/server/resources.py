"""Recursive multi-directory resource auto-discovery, custom-page resolution, and thumbnail caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import re
import threading
from typing import Any, Sequence

from spatial_studio.tools import StudioSession

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".cache",
        "node_modules",
        "target",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
    }
)

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
MESH_EXTS: frozenset[str] = frozenset({".glb", ".gltf", ".usda"})
SCENE_EXTS: frozenset[str] = frozenset({".studio"})
HTML_EXTS: frozenset[str] = frozenset({".html", ".htm"})

_SCENE_RE = re.compile(r"(?m)^\s*scene\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_CAMERA_RE = re.compile(
    r"(?m)^\s*camera\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?![{\n])"
)
_ANIM_RE = re.compile(r"\b(?:timeline|joint)\b")
_PAGE_DIRECTIVE_RE = re.compile(
    r"^\s*(?:#|//)\s*page\s*:\s*([^\s#;]+)", re.IGNORECASE
)
_IMAGE_REF_RE = re.compile(
    r'(?m)^\s*image\s+[A-Za-z_][A-Za-z0-9_]*\s+"([^"]+)"'
)

EMPTY_PROJECT_JSON = (
    '{"sources":{},"order":[],"screen":"","inspection":"","start_lines":{}}'
)


class PathTraversalError(ValueError):
    """Raised when a requested resource or page ID attempts to escape configured roots."""


@dataclass(frozen=True)
class RootDir:
    label: str
    path: Path


def discover_examples_dirs(
    *,
    examples_dir: str | Path | None = None,
    examples_dirs: Sequence[str | Path] | None = None,
) -> list[RootDir]:
    """Resolve and deduplicate configured or auto-discovered example root directories."""
    raw_paths: list[Path] = []

    if examples_dirs:
        for item in examples_dirs:
            if item is not None and str(item).strip():
                raw_paths.append(Path(item))
    if examples_dir is not None and str(examples_dir).strip():
        raw_paths.append(Path(examples_dir))

    if not raw_paths:
        env_val = os.environ.get("SPATIAL_STUDIO_EXAMPLES_DIRS", "").strip()
        if env_val:
            for part in env_val.split(os.pathsep):
                if part.strip():
                    raw_paths.append(Path(part.strip()))

    if not raw_paths:
        repo_root = Path(__file__).resolve().parents[3]
        repo_examples = repo_root / "examples"
        candidates: list[Path] = []
        if repo_examples.is_dir():
            candidates.append(repo_examples)
        cwd_examples = Path.cwd() / "examples"
        if cwd_examples.is_dir():
            candidates.append(cwd_examples)
        # Auto-discover immediate examples_* sibling directories
        for parent in (repo_root, Path.cwd()):
            if parent.is_dir():
                for sib in sorted(parent.glob("examples_*")):
                    if sib.is_dir() and not sib.name.startswith("."):
                        candidates.append(sib)
        if not candidates:
            candidates.append(repo_examples)
        raw_paths = candidates

    # Deduplicate by resolved path while preserving order
    seen: set[Path] = set()
    unique_paths: list[Path] = []
    for p in raw_paths:
        try:
            rp = p.expanduser().resolve()
        except Exception:
            rp = p
        if rp not in seen:
            seen.add(rp)
            unique_paths.append(rp)

    # Assign unique human-friendly labels to each root
    labels_used: dict[str, int] = {}
    roots: list[RootDir] = []
    for rp in unique_paths:
        base_label = rp.name or "examples"
        if base_label in labels_used:
            # Disambiguate using parent directory name if helpful
            parent_tag = rp.parent.name
            cand_label = (
                f"{parent_tag}_{base_label}"
                if parent_tag and f"{parent_tag}_{base_label}" not in labels_used
                else f"{base_label}_{labels_used[base_label] + 1}"
            )
            labels_used[base_label] += 1
            labels_used[cand_label] = 1
            label = cand_label
        else:
            labels_used[base_label] = 1
            label = base_label
        roots.append(RootDir(label=label, path=rp))
    return roots


def _human_title(stem: str) -> str:
    cleaned = stem
    for prefix in ("r3_", "v2_"):
        if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    else:
        m = re.match(r"^(?:challenge_\d+_|b\d+_)(.+)$", cleaned)
        if m:
            cleaned = m.group(1)
    words = [w for w in re.split(r"[_\-\s]+", cleaned) if w]
    if not words:
        return stem
    acronyms = {"ab": "A/B", "pbr": "PBR", "sdf": "SDF", "ao": "AO", "uv": "UV", "3d": "3D", "4d": "4D"}
    out = [acronyms.get(w.lower(), w.capitalize()) for w in words]
    return " ".join(out)


def _categorize(stem: str, folder: str, kind: str) -> str:
    if kind == "image":
        return "Assets"
    if folder == "assets" or folder.endswith("/assets"):
        return "Assets"
    if stem.startswith("r3_"):
        return "Round 3"
    if stem.startswith("v2_"):
        return "v2 Showcase"
    if stem.startswith("challenge_"):
        return "Challenges"
    if re.match(r"^b\d+_", stem):
        return "Benchmarks"
    if folder:
        top = folder.split("/", 1)[0]
        return top.replace("_", " ").replace("-", " ").title()
    if kind == "scene":
        return "Showcase"
    return "Other"


_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{3,8}\b")


def _strip_comments(text: str) -> str:
    out_lines: list[str] = []
    for line in text.splitlines():
        # Strip // and # comments outside double quotes (preserving #RRGGBB hex colors)
        in_str = False
        cut = len(line)
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == '"' and (i == 0 or line[i - 1] != "\\"):
                in_str = not in_str
            elif not in_str:
                if ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                    cut = i
                    break
                if ch == "#" and not _HEX_COLOR_RE.match(line[i:]):
                    cut = i
                    break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _extract_scene_metadata(text: str) -> tuple[str, list[str], str, list[str], bool, str | None]:
    """Parse description, screens, default_screen, cameras, has_animation, and page directive."""
    lines = text.splitlines()
    description = ""
    page_directive: str | None = None

    for line in lines[:24]:
        s = line.strip()
        if not s:
            continue
        m_page = _PAGE_DIRECTIVE_RE.match(s)
        if m_page and page_directive is None:
            page_directive = m_page.group(1).strip()
            continue
        if s.startswith("//"):
            if not description:
                description = s[2:].strip()
        elif s.startswith("#"):
            if not description:
                description = s.lstrip("#").strip()
        else:
            break

    stripped = _strip_comments(text)

    screens: list[str] = []
    seen_screens: set[str] = set()
    for m in _SCENE_RE.finditer(stripped):
        name = m.group(1)
        if name not in seen_screens:
            seen_screens.add(name)
            screens.append(name)

    default_screen = "main" if "main" in seen_screens else (screens[0] if screens else "")

    cameras: list[str] = []
    seen_cams: set[str] = set()
    for m in _CAMERA_RE.finditer(stripped):
        cname = m.group(1)
        if cname not in seen_cams:
            seen_cams.add(cname)
            cameras.append(cname)

    has_animation = bool(_ANIM_RE.search(stripped))
    return description, screens, default_screen, cameras, has_animation, page_directive


def parse_studio_screens(code: str) -> list[str]:
    """Extract ordered `scene <name>` declarations from `.studio` source text."""
    stripped = _strip_comments(code)
    screens: list[str] = []
    seen: set[str] = set()
    for m in _SCENE_RE.finditer(stripped):
        name = m.group(1)
        if name not in seen:
            seen.add(name)
            screens.append(name)
    return screens


def choose_asset_base_dir(scene_path: Path, code: str, root_path: Path | None = None) -> Path:
    """Choose the best base directory for resolving relative `image` asset references in `.studio`."""
    parent = scene_path.parent
    refs = _IMAGE_REF_RE.findall(code)
    if not refs:
        return parent
    if all((parent / r).exists() for r in refs):
        return parent
    for cand_base in (root_path, root_path.parent if root_path else None):
        if cand_base is not None and cand_base.is_dir():
            if all((cand_base / r).exists() for r in refs):
                return cand_base
    return parent


def _validate_rel_parts(raw_id: str) -> list[str]:
    if not raw_id or "\x00" in raw_id or "\\" in raw_id:
        raise PathTraversalError(f"Invalid resource path '{raw_id}'")
    if raw_id.startswith("/") or raw_id.startswith("~"):
        raise PathTraversalError(f"Absolute paths are forbidden: '{raw_id}'")
    parts = [p for p in raw_id.split("/") if p != ""]
    if not parts:
        raise PathTraversalError(f"Empty resource path '{raw_id}'")
    for part in parts:
        if part in (".", ".."):
            raise PathTraversalError(f"Path traversal forbidden: '{raw_id}'")
    return parts


class ResourceCatalog:
    """Live recursive multi-directory catalog for Spatial Studio scenes, assets, and custom pages."""

    CATEGORY_ORDER: tuple[str, ...] = (
        "Round 3",
        "v2 Showcase",
        "Challenges",
        "Benchmarks",
        "Showcase",
    )

    def __init__(self, roots: Sequence[RootDir]) -> None:
        self.roots: list[RootDir] = list(roots)
        self._root_by_label: dict[str, RootDir] = {r.label: r for r in self.roots}

    @property
    def multi_root(self) -> bool:
        return len(self.roots) > 1

    @property
    def primary_root(self) -> Path:
        return self.roots[0].path

    def _make_id(self, root: RootDir, rel_posix: str) -> str:
        if self.multi_root:
            return f"{root.label}/{rel_posix}"
        return rel_posix

    def _resolve_candidate_in_root(self, root: RootDir, cand: Path) -> Path | None:
        try:
            root_res = root.path.resolve()
            cand_res = cand.resolve()
        except Exception:
            return None
        if not cand_res.is_relative_to(root_res):
            return None
        if not cand_res.is_file():
            return None
        return cand_res

    def _discover_custom_page(
        self,
        root: RootDir,
        scene_path: Path,
        folder: str,
        page_directive: str | None,
    ) -> dict[str, str] | None:
        """Auto-discover optional companion HTML page in priority order:
        1. Explicit `# page: relative/path.html` or `// page: ...` directive
        2. Same-stem `<stem>.html` next to `<stem>.studio`
        3. Subfolder `index.html` when `.studio` is inside a dedicated subfolder
        """
        candidates: list[Path] = []
        if page_directive:
            try:
                _validate_rel_parts(page_directive)
                cand = scene_path.parent / page_directive
                if cand.suffix.lower() in HTML_EXTS:
                    candidates.append(cand)
            except PathTraversalError:
                pass
        candidates.append(scene_path.with_suffix(".html"))
        if folder:
            candidates.append(scene_path.parent / "index.html")

        root_res = root.path.resolve()
        for cand in candidates:
            resolved = self._resolve_candidate_in_root(root, cand)
            if resolved is not None and resolved.suffix.lower() in HTML_EXTS:
                rel_posix = resolved.relative_to(root_res).as_posix()
                page_id = self._make_id(root, rel_posix)
                return {
                    "url": f"/pages/{page_id}",
                    "path": page_id,
                }
        return None

    def scan(
        self,
        *,
        q: str | None = None,
        category: str | None = None,
        kind: str | None = None,
    ) -> dict[str, Any]:
        """Recursively scan all configured roots and return structured catalog metadata."""
        all_items: list[dict[str, Any]] = []

        for root in self.roots:
            if not root.path.is_dir():
                continue
            root_res = root.path.resolve()
            for dirpath, dirnames, filenames in os.walk(root_res):
                dirnames[:] = sorted(
                    d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS
                )
                for fname in sorted(filenames):
                    if fname.startswith("."):
                        continue
                    fpath = Path(dirpath) / fname
                    ext = fpath.suffix.lower()
                    if ext in SCENE_EXTS:
                        rkind = "scene"
                    elif ext in IMAGE_EXTS:
                        rkind = "image"
                    elif ext in MESH_EXTS:
                        rkind = "mesh"
                    else:
                        continue

                    try:
                        resolved = fpath.resolve()
                        if not resolved.is_relative_to(root_res) or not resolved.is_file():
                            continue
                        st = resolved.stat()
                    except OSError:
                        continue

                    rel = resolved.relative_to(root_res)
                    rel_posix = rel.as_posix()
                    folder = rel.parent.as_posix() if rel.parent != Path(".") else ""
                    res_id = self._make_id(root, rel_posix)
                    stem = fpath.stem
                    cat = _categorize(stem, folder, rkind)

                    description = ""
                    screens: list[str] = []
                    default_screen = ""
                    cameras: list[str] = []
                    has_animation = False
                    lines_count = 0
                    custom_page: dict[str, str] | None = None

                    if rkind == "scene":
                        try:
                            text = resolved.read_text(encoding="utf-8", errors="replace")
                            lines_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
                            (
                                description,
                                screens,
                                default_screen,
                                cameras,
                                has_animation,
                                page_directive,
                            ) = _extract_scene_metadata(text)
                            custom_page = self._discover_custom_page(
                                root, resolved, folder, page_directive
                            )
                        except OSError:
                            pass
                    elif ext == ".usda":
                        try:
                            text = resolved.read_text(encoding="utf-8", errors="replace")
                            lines_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
                        except OSError:
                            pass

                    all_items.append(
                        {
                            "id": res_id,
                            "name": fname,
                            "stem": stem,
                            "title": _human_title(stem),
                            "folder": folder,
                            "root_label": root.label,
                            "kind": rkind,
                            "category": cat,
                            "description": description,
                            "bytes": int(st.st_size),
                            "lines": lines_count,
                            "mtime": float(st.st_mtime),
                            "screens": screens,
                            "default_screen": default_screen,
                            "cameras": cameras,
                            "has_animation": has_animation,
                            "custom_page": custom_page,
                        }
                    )

        # Build category summary from unfiltered items (stable order)
        cat_counts: dict[str, int] = {}
        for item in all_items:
            c = item["category"]
            cat_counts[c] = cat_counts.get(c, 0) + 1

        def _cat_sort_key(c: str) -> tuple[int, str]:
            if c in self.CATEGORY_ORDER:
                return (self.CATEGORY_ORDER.index(c), c)
            if c == "Assets":
                return (98, c)
            if c == "Other":
                return (99, c)
            return (50, c)

        categories = [
            {"name": c, "count": cat_counts[c]}
            for c in sorted(cat_counts.keys(), key=_cat_sort_key)
        ]

        # Apply optional filters
        filtered = all_items
        if kind:
            k_low = kind.strip().lower()
            filtered = [r for r in filtered if r["kind"] == k_low]
        if category and category.strip().lower() != "all":
            c_low = category.strip().lower()
            filtered = [r for r in filtered if r["category"].lower() == c_low]
        if q and q.strip():
            needle = q.strip().lower()
            filtered = [
                r
                for r in filtered
                if (
                    needle in r["id"].lower()
                    or needle in r["title"].lower()
                    or needle in r["description"].lower()
                    or needle in r["category"].lower()
                    or needle in r["folder"].lower()
                    or any(needle in sc.lower() for sc in r["screens"])
                )
            ]

        # Sort scenes before assets, then by category order and ID
        kind_rank = {"scene": 0, "mesh": 1, "image": 2}
        filtered.sort(
            key=lambda r: (
                kind_rank.get(r["kind"], 9),
                _cat_sort_key(r["category"]),
                r["id"].lower(),
            )
        )

        return {
            "roots": [{"label": r.label, "path": str(r.path)} for r in self.roots],
            "categories": categories,
            "total": len(filtered),
            "resources": filtered,
        }

    def resolve_path(self, resource_id: str) -> tuple[RootDir, Path]:
        """Resolve any resource or companion page ID strictly inside configured roots.

        Raises `PathTraversalError` on traversal/invalid paths and `FileNotFoundError` if absent.
        """
        parts = _validate_rel_parts(resource_id)

        candidates: list[tuple[RootDir, Path]] = []
        if self.multi_root:
            label = parts[0]
            if label in self._root_by_label and len(parts) >= 2:
                root = self._root_by_label[label]
                candidates.append((root, root.path.joinpath(*parts[1:])))
            else:
                # Also allow unprefixed lookup across roots for backward compatibility
                for root in self.roots:
                    candidates.append((root, root.path.joinpath(*parts)))
        else:
            root = self.roots[0]
            # Support optional <root_label>/ prefix if supplied
            if len(parts) >= 2 and parts[0] == root.label:
                candidates.append((root, root.path.joinpath(*parts[1:])))
            candidates.append((root, root.path.joinpath(*parts)))

        for root, cand in candidates:
            root_res = root.path.resolve()
            try:
                cand_res = cand.resolve()
            except Exception as exc:
                raise PathTraversalError(f"Unresolvable path '{resource_id}'") from exc
            if not cand_res.is_relative_to(root_res):
                raise PathTraversalError(f"Path '{resource_id}' escapes configured root")
            if cand_res.is_file():
                return root, cand_res

        raise FileNotFoundError(f"Resource '{resource_id}' not found")

    def resolve_scene(self, name_or_id: str) -> tuple[RootDir, Path, str]:
        """Resolve a `.studio` scene by ID, relative path, or bare stem (backward compatible)."""
        try:
            root, path = self.resolve_path(name_or_id)
            if path.suffix.lower() == ".studio":
                rel_posix = path.relative_to(root.path.resolve()).as_posix()
                return root, path, self._make_id(root, rel_posix)
        except FileNotFoundError:
            pass

        if not name_or_id.endswith(".studio"):
            try:
                root, path = self.resolve_path(f"{name_or_id}.studio")
                rel_posix = path.relative_to(root.path.resolve()).as_posix()
                return root, path, self._make_id(root, rel_posix)
            except FileNotFoundError:
                pass

        raise FileNotFoundError(f"Scene '{name_or_id}' not found")

    def get_resource_meta(self, resource_id: str) -> dict[str, Any] | None:
        """Return the catalog metadata entry for a given resource ID if present."""
        data = self.scan()
        for item in data["resources"]:
            if item["id"] == resource_id:
                return item
        return None


class ThumbnailEngine:
    """Isolated, disk-cached 360x240 thumbnail generator for `.studio` scenes and image assets."""

    def __init__(
        self,
        *,
        cache_dir: str | Path = "/tmp/spatial_studio_thumbs",
        width: int = 360,
        height: int = 240,
        bake_ao_rays: int = 4,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.width = width
        self.height = height
        self.bake_ao_rays = bake_ao_rays
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-thumb")
        self._session: StudioSession | None = None
        self._lock = threading.Lock()
        self._closed = False

    def _cache_file(self, path: Path) -> Path:
        st = path.stat()
        key = hashlib.sha256(
            f"{path.resolve()}|{st.st_mtime_ns}|{st.st_size}|{self.width}x{self.height}".encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{key}.png"

    def _render_image_thumb(self, path: Path) -> bytes:
        try:
            from PIL import Image

            with Image.open(path) as im:
                im = im.convert("RGBA")
                im.thumbnail((self.width, self.height), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="PNG", optimize=True)
                return buf.getvalue()
        except Exception:
            return path.read_bytes()

    def _ensure_session_on_worker(self) -> StudioSession:
        if self._session is None:
            self._session = StudioSession(
                width=self.width,
                height=self.height,
                bake_ao_rays=self.bake_ao_rays,
            )
        return self._session

    def _render_scene_thumb_on_worker(self, path: Path, root_path: Path | None) -> bytes:
        sess = self._ensure_session_on_worker()
        eng = sess.engine
        code = path.read_text(encoding="utf-8")
        base_dir = choose_asset_base_dir(path, code, root_path=root_path)
        eng.load_snapshot_json(EMPTY_PROJECT_JSON)
        eng.set_base_dir(str(base_dir))
        eng.build(code)
        eng.set_view(
            mode="lit",
            pass_name="final",
            cuts=[1.0e6, 1.0e6, 1.0e6],
            cuts_min=[-1.0e6, -1.0e6, -1.0e6],
            time=0.0,
        )
        raw_png, _ = eng.render_png()
        return bytes(raw_png)

    def get_thumbnail_bytes(self, path: Path, *, root_path: Path | None = None) -> tuple[bytes, bool]:
        """Return `(png_bytes, cache_hit)` for a `.studio` scene or image asset."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_file(path)
        if cache_path.is_file():
            try:
                data = cache_path.read_bytes()
                if data[:8] == b"\x89PNG\r\n\x1a\n":
                    return data, True
            except OSError:
                pass

        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            data = self._render_image_thumb(path)
        elif ext in SCENE_EXTS:
            if self._closed:
                raise RuntimeError("ThumbnailEngine is closed")
            data = self._executor.submit(
                self._render_scene_thumb_on_worker, path, root_path
            ).result()
        else:
            raise ValueError(f"Thumbnails are not supported for '{ext}'")

        # Atomic cache write
        tmp_path = cache_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp_path.write_bytes(data)
            os.replace(tmp_path, cache_path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return data, False

    def close(self) -> None:
        self._closed = True
        try:
            def _drop() -> None:
                self._session = None

            self._executor.submit(_drop).result(timeout=5)
        except Exception:
            pass
        self._executor.shutdown(wait=True, cancel_futures=True)
