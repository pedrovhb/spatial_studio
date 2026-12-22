/**
 * Spatial Studio — Client-Side WebGPU 3D Browser & Live .studio IDE
 *
 * Single rendering engine architecture (KISS):
 * - 100% client-side WebGPU via `/static/wasm/studio_wasm.js` (`StudioEngine`, `extract_assets`).
 * - Zero server GPU rendering, zero WebSocket PNG streaming, zero WebGL2 fallback.
 * - Auto-discovers `.studio` scenes, companion assets, and custom pages via the zero-GPU server.
 */

import init, { StudioEngine, extract_assets } from "/static/wasm/studio_wasm.js";

const $ = (id) => document.getElementById(id);

const PREFERRED_SCENES = [
  "v2_surveyor_lookdev.studio",
  "b1_organic_sculpt.studio",
  "b3_apothecary_workbench.studio",
];

const CUT_SPECS = [
  { key: "maxX", label: "+X", axis: 0, side: "max" },
  { key: "minX", label: "-X", axis: 0, side: "min" },
  { key: "maxY", label: "+Y", axis: 1, side: "max" },
  { key: "minY", label: "-Y", axis: 1, side: "min" },
  { key: "maxZ", label: "+Z", axis: 2, side: "max" },
  { key: "minZ", label: "-Z", axis: 2, side: "min" },
];

const state = {
  engine: null,
  gpuReady: false,
  wasmReady: false,

  // Catalog
  roots: [],
  categories: [],
  resources: [],
  activeCategory: "All",
  searchQuery: "",
  previewCache: new Map(), // resourceId -> dataURL captured client-side

  // Active scene
  activeResourceId: null,
  activeResource: null,
  activeSource: "",
  loadedAssetsForId: null,
  loadedAssetPaths: new Set(),
  meta: null,
  parts: [],
  selectedPartPath: null,
  verifyReport: null,

  // View & Renderer state
  renderer: "raster", // "raster" | "pathtrace"
  pass: "lit",
  bgMode: "scene",
  bloom: true,
  ptTargetSpp: 64,
  ptBounces: 6,
  ptDenoise: true,
  ptRafId: 0,
  ptLastStepMs: 0,

  // Camera orbit
  camera: {
    yaw: 35,
    pitch: 22,
    distance: 3.0,
    target: [0, 0, 0],
    fov: 45,
    ortho: false,
    cameraName: null,
  },

  // Bidirectional section cuts
  cuts: {
    maxX: { enabled: false, value: 1.0 },
    minX: { enabled: false, value: -1.0 },
    maxY: { enabled: false, value: 1.0 },
    minY: { enabled: false, value: -1.0 },
    maxZ: { enabled: false, value: 1.0 },
    minZ: { enabled: false, value: -1.0 },
  },

  // 4D Timeline
  time: 0,
  timeMax: 6.0,
  fps: 24,
  playing4d: false,
  play4dRafId: 0,
  play4dLastTs: 0,

  // Interaction & UI state
  isInteracting: false,
  wheelTimer: 0,
  toastTimer: 0,
  customPageOpen: false,
  leftTab: "resources",
  mobileTab: "viewport",
  loadSeq: 0,
};

// ---- Helpers ----

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function encodePath(path) {
  return String(path)
    .split("/")
    .map((s) => encodeURIComponent(s))
    .join("/");
}

function fmtBytes(n) {
  if (!Number.isFinite(n)) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function fmtVec(arr, digits = 3) {
  if (!Array.isArray(arr) || arr.length < 3) return "—";
  return `(${Number(arr[0]).toFixed(digits)}, ${Number(arr[1]).toFixed(digits)}, ${Number(arr[2]).toFixed(digits)})`;
}

function setGpuStatus(kind, text) {
  const pill = $("gpuStatusPill");
  pill.className = `status-pill status-${kind}`;
  $("gpuStatusText").textContent = text;
}

function setLoading(on, text = "Compiling…") {
  $("loadingText").textContent = text;
  $("loadingOverlay").classList.toggle("hidden", !on);
}

function showToast(message, variant = "warn", durationMs = 4500) {
  const el = $("toastBanner");
  el.textContent = message;
  el.className = `toast-banner toast-${variant}`;
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    el.classList.add("hidden");
  }, durationMs);
}

function showWebGpuError(title, detail) {
  $("webgpuErrorTitle").textContent = title;
  $("webgpuErrorMessage").textContent = String(detail || "Unknown WebGPU initialization error.");
  $("webgpuErrorCard").classList.remove("hidden");
  setGpuStatus("err", "WebGPU Unavailable");
}

function setEditorError(msg) {
  const banner = $("errorBanner");
  if (!msg) {
    banner.textContent = "";
    banner.classList.add("hidden");
  } else {
    banner.textContent = msg;
    banner.classList.remove("hidden");
  }
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function activeStem() {
  if (state.activeResource && state.activeResource.stem) {
    return state.activeResource.stem.replace(/[^a-zA-Z0-9._-]/g, "_");
  }
  return "spatial_studio_scene";
}

// ---- Canvas Sizing (Physical Pixels) ----

function syncCanvasSize() {
  const canvas = $("viewport");
  const stage = $("viewportStage");
  if (!canvas || !stage) return false;
  const rect = stage.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return false;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pw = Math.max(1, Math.round(rect.width * dpr));
  const ph = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
    if (state.engine) {
      state.engine.resize(pw, ph);
    }
    return true;
  }
  return false;
}

// ---- Camera & Frame Parameters ----

function sceneRadius() {
  const r = state.meta && state.meta.bounds && Number(state.meta.bounds.radius);
  return Number.isFinite(r) && r > 0.01 ? r : 1.0;
}

function applyOrbitCamera(orb) {
  if (!orb) return;
  state.camera.yaw = Number(orb.yaw ?? 35);
  state.camera.pitch = clamp(Number(orb.pitch ?? 22), -89.0, 89.0);
  state.camera.distance = Math.max(0.05, Number(orb.distance ?? 3.0));
  state.camera.target = Array.isArray(orb.target) ? orb.target.slice(0, 3).map(Number) : [0, 0, 0];
  state.camera.fov = Number(orb.fov ?? 45);
}

function buildCutBounds() {
  const cutMin = [-1e6, -1e6, -1e6];
  const cutMax = [1e6, 1e6, 1e6];
  let anyActive = false;
  for (const spec of CUT_SPECS) {
    const c = state.cuts[spec.key];
    if (c && c.enabled) {
      anyActive = true;
      if (spec.side === "min") cutMin[spec.axis] = c.value;
      else cutMax[spec.axis] = c.value;
    }
  }
  return anyActive ? { cut_min: cutMin, cut_max: cutMax } : {};
}

function buildFrameParams(extra = {}) {
  return {
    yaw: state.camera.yaw,
    pitch: state.camera.pitch,
    distance: state.camera.distance,
    target: state.camera.target,
    fov: state.camera.fov,
    ortho: state.camera.ortho,
    pass: state.pass,
    bloom: state.bloom,
    bg_mode: state.bgMode,
    ...buildCutBounds(),
    ...extra,
  };
}

function buildPathtraceParams(samplesPerStep = 1) {
  return buildFrameParams({
    samples_per_step: samplesPerStep,
    target_spp: state.ptTargetSpp,
    bounces: state.ptBounces,
    denoise: state.ptDenoise,
  });
}

// ---- Rendering & Progressive Path Tracing ----

function capturePreviewThumbnail(resourceId) {
  if (!resourceId || state.isInteracting || state.playing4d || state.customPageOpen) return;
  const canvas = $("viewport");
  if (!canvas || canvas.width < 2 || canvas.height < 2) return;
  try {
    let dataUrl = canvas.toDataURL("image/webp", 0.75);
    if (!dataUrl || !dataUrl.startsWith("data:image/")) {
      dataUrl = canvas.toDataURL("image/png");
    }
    if (dataUrl && dataUrl.length > 256) {
      state.previewCache.set(resourceId, dataUrl);
      updatePreviewImagesInDom(resourceId, dataUrl);
    }
  } catch (_) {
    // Some browsers disallow toDataURL on certain swapchain configs; ignore cleanly
  }
}

function updatePreviewImagesInDom(resourceId, dataUrl) {
  const cards = document.querySelectorAll(".resource-card");
  for (const card of cards) {
    if (card.dataset.resId !== resourceId) continue;
    const img = card.querySelector("img.card-thumb");
    const ph = card.querySelector(".card-thumb-placeholder");
    if (img) {
      img.src = dataUrl;
      img.classList.remove("hidden");
    }
    if (ph) ph.classList.add("hidden");
  }
}

function stopPathtraceLoop() {
  if (state.ptRafId) {
    cancelAnimationFrame(state.ptRafId);
    state.ptRafId = 0;
  }
}

function updateHud(label, timingText, ptText = "") {
  $("hudBackend").textContent = label;
  $("hudTiming").textContent = timingText;
  const ptEl = $("hudPtBadge");
  if (ptText) {
    ptEl.textContent = ptText;
    ptEl.classList.remove("hidden");
  } else {
    ptEl.textContent = "";
    ptEl.classList.add("hidden");
  }
}

function renderRasterFrame({ captureThumb = false } = {}) {
  if (!state.engine || !state.meta || state.customPageOpen) return;
  syncCanvasSize();
  try {
    const t0 = performance.now();
    state.engine.render_frame(JSON.stringify(buildFrameParams()));
    const dt = performance.now() - t0;
    const modeTag = state.meta.response_mode && state.meta.response_mode !== "pbr"
      ? `${state.meta.response_mode}/${state.pass}`
      : state.pass;
    updateHud(
      `WebGPU · Raster (${modeTag})`,
      `${dt.toFixed(1)} ms`,
      state.renderer === "pathtrace" ? "PT paused (orbit)" : "",
    );
    $("mGpu").textContent = `${dt.toFixed(1)} ms`;
    if (captureThumb && state.activeResourceId) {
      capturePreviewThumbnail(state.activeResourceId);
    }
  } catch (err) {
    showToast(`Render error: ${err}`, "err");
  }
}

function pathtraceTick() {
  state.ptRafId = 0;
  if (!state.engine || !state.meta || state.renderer !== "pathtrace") return;
  if (state.isInteracting || state.playing4d || state.customPageOpen) return;

  syncCanvasSize();
  try {
    const samplesPerStep = state.ptLastStepMs > 38 ? 1 : 2;
    const step = state.engine.pathtrace_step(JSON.stringify(buildPathtraceParams(samplesPerStep)));
    state.ptLastStepMs = Number(step.step_ms || 0);
    const ptStatus = step.done
      ? `PT ${step.accumulated_spp}/${step.target_spp} spp ✓`
      : `PT ${step.accumulated_spp}/${step.target_spp} spp`;
    updateHud(`WebGPU · Path Trace (${state.pass})`, `${state.ptLastStepMs.toFixed(1)} ms`, ptStatus);
    $("mGpu").textContent = `${step.accumulated_spp}/${step.target_spp} spp`;

    if (step.done || step.accumulated_spp <= samplesPerStep) {
      if (state.activeResourceId) capturePreviewThumbnail(state.activeResourceId);
    }
    if (!step.done && state.renderer === "pathtrace" && !state.isInteracting && !state.playing4d) {
      state.ptRafId = requestAnimationFrame(pathtraceTick);
    }
  } catch (err) {
    stopPathtraceLoop();
    showToast(`Path trace error: ${err}`, "err");
  }
}

function requestRender({ resetPt = true, captureThumb = false } = {}) {
  if (!state.engine || !state.meta) return;
  if (state.renderer === "pathtrace") {
    if (resetPt) {
      state.engine.reset_pathtrace();
      state.ptLastStepMs = 0;
    }
    if (state.isInteracting || state.playing4d) {
      stopPathtraceLoop();
      renderRasterFrame({ captureThumb: false });
    } else if (!state.customPageOpen) {
      stopPathtraceLoop();
      state.ptRafId = requestAnimationFrame(pathtraceTick);
    }
  } else {
    stopPathtraceLoop();
    renderRasterFrame({ captureThumb });
  }
}

// ---- Asset Preloading & Scene Compilation ----

async function preloadAssetsForSource(resourceId, source, { forceReload = false } = {}) {
  if (!state.engine) return { loaded: 0, missing: [] };
  let assetPaths = [];
  try {
    assetPaths = extract_assets(source) || [];
  } catch (err) {
    console.warn("extract_assets warning:", err);
  }

  const sameRes = !forceReload && state.loadedAssetsForId === resourceId;
  const needed = sameRes
    ? assetPaths.filter((p) => !state.loadedAssetPaths.has(p))
    : assetPaths;

  if (!sameRes) {
    state.engine.clear_assets();
    state.loadedAssetPaths.clear();
    state.loadedAssetsForId = resourceId;
  }
  if (!needed.length || !resourceId) {
    return { loaded: assetPaths.length, missing: [] };
  }

  const missing = [];
  await Promise.all(
    needed.map(async (relPath) => {
      try {
        const url = `/api/resources/asset/${encodePath(resourceId)}?path=${encodeURIComponent(relPath)}`;
        const resp = await fetch(url);
        if (!resp.ok) {
          missing.push(`${relPath} (${resp.status})`);
          return;
        }
        const buf = await resp.arrayBuffer();
        state.engine.set_asset(relPath, new Uint8Array(buf));
        state.loadedAssetPaths.add(relPath);
      } catch (err) {
        missing.push(`${relPath} (${err.message || err})`);
      }
    }),
  );
  return { loaded: assetPaths.length - missing.length, missing };
}

function syncControlsFromMeta(meta) {
  if (!meta) return;

  $("screenNameBadge").textContent = meta.active_screen || "—";
  $("mParts").textContent = Number(meta.parts ?? 0).toLocaleString();
  $("mTris").textContent = Number(meta.triangles ?? 0).toLocaleString();
  $("mCompile").textContent = `${Number(meta.compile_ms ?? 0).toFixed(1)} ms`;

  // Screens dropdown
  const screenSel = $("screenSelect");
  const screens = Array.isArray(meta.screens) ? meta.screens : [];
  screenSel.innerHTML = "";
  for (const sc of screens) {
    const opt = document.createElement("option");
    opt.value = sc;
    opt.textContent = sc;
    if (sc === meta.active_screen) opt.selected = true;
    screenSel.appendChild(opt);
  }
  $("screenCtrlWrap").classList.toggle("hidden", screens.length <= 1);

  // Named cameras dropdown
  const camSel = $("cameraSelect");
  const cams = Array.isArray(meta.cameras) ? meta.cameras : [];
  camSel.innerHTML = "";
  for (const cname of cams) {
    const opt = document.createElement("option");
    opt.value = cname;
    opt.textContent = cname;
    if (cname === meta.active_camera) opt.selected = true;
    camSel.appendChild(opt);
  }
  $("cameraCtrlWrap").classList.toggle("hidden", cams.length <= 1);

  // Timeline bounds
  const tr = Array.isArray(meta.time_range) && meta.time_range.length >= 2 ? meta.time_range : [0, 6];
  state.timeMax = Math.max(0.1, Number(tr[1]) || 6.0);
  state.fps = Number(meta.fps) || 24;
  state.time = Number(meta.time) || 0;
  const slider = $("timeSlider");
  slider.min = String(Number(tr[0]) || 0);
  slider.max = String(state.timeMax);
  slider.value = String(state.time);
  $("loop4dCheck").checked = meta.looping !== false;
  updateTimeReadout();

  // Section cuts bounds
  initSectionCutsFromBounds(meta.bounds);

  // Warnings toast
  if (Array.isArray(meta.warnings) && meta.warnings.length > 0) {
    showToast(`Scene warning: ${meta.warnings[0]}`, "warn", 5000);
  }
}

function compileAndRender({
  source,
  screen = null,
  time = 0,
  resetCamera = true,
  captureThumb = true,
} = {}) {
  if (!state.engine) return false;
  stop4dPlayback();
  stopPathtraceLoop();
  setEditorError("");

  try {
    const meta = state.engine.compile(source, screen, time);
    state.meta = meta;
    state.activeSource = source;
    syncControlsFromMeta(meta);

    if (resetCamera) {
      state.camera.ortho = false;
      state.camera.cameraName = meta.active_camera || null;
      $("orthoBtn").classList.remove("active");
      applyOrbitCamera(state.engine.default_camera(state.camera.cameraName));
    }

    // Hide pick marker on recompile
    $("pickMarker").classList.add("hidden");

    // Populate parts list
    state.parts = state.engine.list_parts() || [];
    renderPartsTree();

    // Render first frame immediately before running background verify
    requestRender({ resetPt: true, captureThumb });

    // Schedule Verifier 2.0 right after first paint so scene feels instant
    const seq = state.loadSeq;
    setTimeout(() => {
      if (seq === state.loadSeq && state.engine && state.meta) {
        runVerifier({ focusInspector: false });
      }
    }, 16);

    return true;
  } catch (err) {
    const msg = String(err);
    setEditorError(msg);
    showToast(`Compile error: ${msg.split("\n")[0]}`, "err", 6000);
    return false;
  }
}

async function loadSceneResource(resourceId, { requestedScreen = null, switchToViewport = true } = {}) {
  const seq = ++state.loadSeq;
  stop4dPlayback();
  stopPathtraceLoop();
  setLoading(true, "Loading scene…");

  try {
    const resp = await fetch(`/api/resources/source/${encodePath(resourceId)}`);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    }
    const doc = await resp.json();
    if (seq !== state.loadSeq) return;

    state.activeResourceId = doc.id;
    state.activeResource = doc;
    state.activeSource = doc.source;

    // Update editor & topbar immediately (works even if WebGPU is unavailable)
    $("codeEditor").value = doc.source;
    updateLineNumbers();
    $("activeSceneLabel").textContent = `${doc.title || doc.name} · ${doc.id}`;
    syncCustomPageUi(doc);
    highlightActiveResourceCard();

    if (switchToViewport && window.innerWidth <= 768) {
      setMobileTab("viewport");
    }

    // Update URL query param cleanly without reload
    const url = new URL(window.location.href);
    url.searchParams.set("resource", doc.id);
    window.history.replaceState({}, "", url.toString());

    if (!state.gpuReady || !state.engine) {
      setLoading(false);
      return;
    }

    setLoading(true, "Preloading assets…");
    const assetResult = await preloadAssetsForSource(doc.id, doc.source, { forceReload: true });
    if (seq !== state.loadSeq) return;
    if (assetResult.missing.length > 0) {
      showToast(`Missing companion asset(s): ${assetResult.missing.join(", ")}`, "warn", 6000);
    }

    setLoading(true, "Compiling WebGPU scene…");
    compileAndRender({
      source: doc.source,
      screen: requestedScreen || doc.default_screen || null,
      time: 0,
      resetCamera: true,
      captureThumb: true,
    });
  } catch (err) {
    showToast(`Failed to load '${resourceId}': ${err.message || err}`, "err", 6000);
  } finally {
    if (seq === state.loadSeq) setLoading(false);
  }
}

// ---- Section Cuts ----

function initSectionCutsFromBounds(bounds) {
  const min = (bounds && bounds.min) || [-1, -1, -1];
  const max = (bounds && bounds.max) || [1, 1, 1];
  const pad = Math.max(0.05, ((bounds && bounds.radius) || 1.0) * 0.12);
  const lo = [min[0] - pad, min[1] - pad, min[2] - pad];
  const hi = [max[0] + pad, max[1] + pad, max[2] + pad];

  const container = $("cutsContainer");
  container.innerHTML = "";
  for (const spec of CUT_SPECS) {
    const a = spec.axis;
    const defaultVal = spec.side === "max" ? hi[a] : lo[a];
    state.cuts[spec.key] = { enabled: false, value: defaultVal, lo: lo[a], hi: hi[a] };

    const row = document.createElement("div");
    row.className = "cut-row";

    const label = document.createElement("label");
    label.className = "cut-toggle";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = false;
    label.appendChild(cb);
    label.appendChild(document.createTextNode(spec.label));

    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "cut-slider";
    slider.min = lo[a].toFixed(3);
    slider.max = hi[a].toFixed(3);
    slider.step = Math.max(0.002, (hi[a] - lo[a]) / 240).toFixed(4);
    slider.value = defaultVal.toFixed(3);

    const valEl = document.createElement("span");
    valEl.className = "cut-val";
    valEl.textContent = "off";

    cb.addEventListener("change", () => {
      state.cuts[spec.key].enabled = cb.checked;
      valEl.textContent = cb.checked ? `${Number(slider.value).toFixed(2)}` : "off";
      requestRender({ resetPt: true });
    });

    slider.addEventListener("input", () => {
      const v = Number(slider.value);
      state.cuts[spec.key].value = v;
      if (!cb.checked) {
        cb.checked = true;
        state.cuts[spec.key].enabled = true;
      }
      valEl.textContent = v.toFixed(2);
      state.isInteracting = true;
      requestRender({ resetPt: true });
    });

    slider.addEventListener("change", () => {
      state.isInteracting = false;
      requestRender({ resetPt: true });
    });

    row.append(label, slider, valEl);
    container.appendChild(row);
  }
}

function resetSectionCuts() {
  if (state.meta && state.meta.bounds) {
    initSectionCutsFromBounds(state.meta.bounds);
    requestRender({ resetPt: true });
  }
}

// ---- Parts List & Verifier 2.0 ----

function renderPartsTree() {
  const query = ($("treeSearch").value || "").trim().toLowerCase();
  const list = $("sceneTree");
  list.innerHTML = "";

  const filtered = state.parts.filter(
    (p) =>
      !query ||
      (p.path && p.path.toLowerCase().includes(query)) ||
      (p.material && p.material.toLowerCase().includes(query)),
  );

  $("treeCount").textContent = String(filtered.length);
  if (!filtered.length) {
    list.innerHTML = '<div class="empty-hint">No matching parts.</div>';
    return;
  }

  const frag = document.createDocumentFragment();
  for (const part of filtered.slice(0, 400)) {
    const row = document.createElement("div");
    row.className = `tree-row${state.selectedPartPath === part.path ? " selected" : ""}`;
    row.dataset.partPath = part.path;

    const pathEl = document.createElement("span");
    pathEl.className = "tree-path";
    pathEl.textContent = part.path;
    pathEl.title = part.path;

    const metaEl = document.createElement("span");
    metaEl.className = "tree-meta mono";
    metaEl.textContent = `${part.material} · ${Number(part.triangles || 0).toLocaleString()}△`;

    row.append(pathEl, metaEl);
    row.addEventListener("click", () => focusPart(part));
    frag.appendChild(row);
  }
  list.appendChild(frag);
}

function focusPart(part) {
  state.selectedPartPath = part.path;
  renderPartsTree();
  if (part.bounds && Array.isArray(part.bounds.center)) {
    const sz = part.bounds.size || [0.4, 0.4, 0.4];
    const diag = Math.hypot(sz[0], sz[1], sz[2]);
    state.camera.target = part.bounds.center.slice(0, 3);
    state.camera.distance = clamp(Math.max(diag * 1.9, 0.22), 0.1, sceneRadius() * 8);
    requestRender({ resetPt: true });
  }
  $("inspectorOutput").textContent = [
    `Part: ${part.path}`,
    `Material: ${part.material}  |  Triangles: ${Number(part.triangles || 0).toLocaleString()}`,
    `Center: ${fmtVec(part.bounds && part.bounds.center)}`,
    `Size:   ${fmtVec(part.bounds && part.bounds.size)}`,
  ].join("\n");
}

function runVerifier({ focusInspector = true } = {}) {
  if (!state.engine || !state.meta) return;
  try {
    const rep = state.engine.verify();
    state.verifyReport = rep;

    const overlaps = Number(rep.overlaps || 0);
    const floating = Number(rep.floating || 0);
    const gaps = Number(rep.near_miss_gaps || 0);
    const badge = $("verifyBadgeBtn");

    if (overlaps === 0 && floating === 0) {
      badge.className = "verify-badge verify-clean";
      badge.textContent = gaps > 0 ? `✓ Clean (${gaps} gaps)` : "✓ Verify Clean";
    } else {
      badge.className = "verify-badge verify-warn";
      badge.textContent = `⚠ ${overlaps} ovl · ${floating} flt`;
    }

    $("verifySummaryBar").textContent =
      `Checked ${rep.parts_checked} parts in ${Number(rep.verify_ms || 0).toFixed(1)} ms · ` +
      `${overlaps} overlaps · ${floating} floating · ${gaps} near-miss gaps` +
      (rep.budget_capped ? " (capped)" : "");

    const groupsEl = $("verifyGroupsList");
    groupsEl.innerHTML = "";
    const groups = Array.isArray(rep.groups) ? rep.groups : [];
    if (groups.length === 0) {
      const okDiv = document.createElement("div");
      okDiv.className = "muted";
      okDiv.textContent = "Zero spatial defects detected.";
      groupsEl.appendChild(okDiv);
    } else {
      const frag = document.createDocumentFragment();
      for (const g of groups.slice(0, 40)) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "finding-btn";
        const kindStr = String(g.kind || "").toLowerCase();
        const kindClass = kindStr.includes("overlap")
          ? "kind-overlap"
          : kindStr.includes("float")
            ? "kind-floating"
            : "kind-gap";

        const top = document.createElement("div");
        top.className = "finding-top";
        const tag = document.createElement("span");
        tag.className = `finding-kind ${kindClass}`;
        tag.textContent = g.kind;
        const metric = document.createElement("span");
        metric.textContent = `${Number(g.worst_mm || 0).toFixed(1)} mm ×${g.count}`;
        top.append(tag, metric);

        const partsLine = document.createElement("div");
        partsLine.className = "finding-parts";
        partsLine.textContent = g.part_b ? `${g.part_a} ↔ ${g.part_b}` : g.part_a;
        partsLine.title = partsLine.textContent;

        btn.append(top, partsLine);
        btn.addEventListener("click", () => focusVerifyFinding(g));
        frag.appendChild(btn);
      }
      groupsEl.appendChild(frag);
    }

    if (focusInspector) {
      $("inspectorOutput").textContent =
        groups.length === 0
          ? `Verifier 2.0 clean on '${rep.screen}' (${rep.parts_checked} parts, ${Number(rep.verify_ms || 0).toFixed(1)} ms).`
          : groups
              .slice(0, 8)
              .map(
                (g) =>
                  `[${g.kind}] ${g.part_a}${g.part_b ? ` <-> ${g.part_b}` : ""} · ${Number(g.worst_mm).toFixed(1)} mm (×${g.count})`,
              )
              .join("\n");
      if (window.innerWidth <= 768) {
        setMobileTab("inspector");
      }
    }
  } catch (err) {
    showToast(`Verifier error: ${err}`, "err");
  }
}

function focusVerifyFinding(g) {
  if (Array.isArray(g.point) && g.point.length >= 3) {
    state.camera.target = g.point.slice(0, 3).map(Number);
    state.camera.distance = clamp(sceneRadius() * 0.65, 0.22, sceneRadius() * 1.8);
    if (window.innerWidth <= 768) {
      setMobileTab("viewport");
    }
    requestRender({ resetPt: true });
  }
  $("inspectorOutput").textContent = [
    `Finding: ${g.kind} (${g.severity}) · worst ${Number(g.worst_mm || 0).toFixed(2)} mm (×${g.count})`,
    `Part A:  ${g.part_a}`,
    g.part_b ? `Part B:  ${g.part_b}` : null,
    `Point:   ${fmtVec(g.point)}`,
    g.suggested_cut ? `Cut:     ${g.suggested_cut}` : null,
  ]
    .filter(Boolean)
    .join("\n");
}

// ---- 4D Timeline ----

function updateTimeReadout() {
  $("timeReadout").textContent = `t = ${state.time.toFixed(2)}s / ${state.timeMax.toFixed(2)}s`;
}

function setAnimationTime(t) {
  state.time = clamp(Number(t) || 0, 0, state.timeMax);
  $("timeSlider").value = String(state.time);
  updateTimeReadout();
  if (!state.engine || !state.meta) return;
  try {
    const tmeta = state.engine.set_time(state.time);
    $("mParts").textContent = Number(tmeta.parts ?? state.meta.parts).toLocaleString();
    $("mTris").textContent = Number(tmeta.triangles ?? state.meta.triangles).toLocaleString();
    requestRender({ resetPt: true });
  } catch (err) {
    stop4dPlayback();
    showToast(`Animation frame error: ${err}`, "err");
  }
}

function stop4dPlayback() {
  state.playing4d = false;
  if (state.play4dRafId) {
    cancelAnimationFrame(state.play4dRafId);
    state.play4dRafId = 0;
  }
  $("play4dBtn").textContent = "▶ 4D";
  $("play4dBtn").classList.remove("active");
}

function start4dPlayback() {
  if (!state.engine || !state.meta) return;
  state.playing4d = true;
  state.play4dLastTs = performance.now();
  $("play4dBtn").textContent = "❚❚ 4D";
  $("play4dBtn").classList.add("active");
  stopPathtraceLoop();

  const tick = (now) => {
    if (!state.playing4d) return;
    const dt = Math.min(0.1, (now - state.play4dLastTs) / 1000);
    state.play4dLastTs = now;
    let nextT = state.time + dt;
    if (nextT >= state.timeMax) {
      if ($("loop4dCheck").checked) {
        nextT = nextT % state.timeMax;
      } else {
        setAnimationTime(state.timeMax);
        stop4dPlayback();
        requestRender({ resetPt: true });
        return;
      }
    }
    setAnimationTime(nextT);
    state.play4dRafId = requestAnimationFrame(tick);
  };
  state.play4dRafId = requestAnimationFrame(tick);
}

// ---- Resource Catalog, Sidebar & Full-Screen Gallery ----

async function fetchCatalog({ rescanToast = false } = {}) {
  try {
    const resp = await fetch("/api/resources");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.roots = data.roots || [];
    state.categories = data.categories || [];
    state.resources = data.resources || [];

    const total = state.resources.length;
    $("resourceCountBadge").textContent = String(total);
    $("rootsBadge").textContent = `${state.roots.length} ${state.roots.length === 1 ? "dir" : "dirs"}`;
    $("rootsBadge").title = state.roots.map((r) => `${r.label}: ${r.path}`).join("\n");

    renderCategoryPills($("categoryPills"));
    renderCategoryPills($("galleryCategoryPills"));
    renderResourceViews();
    if (rescanToast) {
      showToast(`Catalog refreshed: ${total} resources across ${state.roots.length} root(s).`, "ok", 2500);
    }
  } catch (err) {
    showToast(`Failed to scan resources: ${err.message || err}`, "err");
  }
}

function getFilteredResources() {
  const needle = (state.searchQuery || "").trim().toLowerCase();
  return state.resources.filter((r) => {
    if (state.activeCategory !== "All" && r.category !== state.activeCategory) return false;
    if (!needle) return true;
    return (
      r.id.toLowerCase().includes(needle) ||
      r.title.toLowerCase().includes(needle) ||
      (r.description && r.description.toLowerCase().includes(needle)) ||
      r.category.toLowerCase().includes(needle) ||
      (r.folder && r.folder.toLowerCase().includes(needle))
    );
  });
}

function getSceneResources() {
  return getFilteredResources().filter((r) => r.kind === "scene");
}

function renderCategoryPills(container) {
  container.innerHTML = "";
  const allCount = state.resources.length;
  const items = [{ name: "All", count: allCount }, ...state.categories];
  for (const cat of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `cat-pill${state.activeCategory === cat.name ? " active" : ""}`;
    btn.innerHTML = `<span>${escapeHtml(cat.name)}</span><span class="cat-n">${cat.count}</span>`;
    btn.addEventListener("click", () => {
      state.activeCategory = cat.name;
      renderCategoryPills($("categoryPills"));
      renderCategoryPills($("galleryCategoryPills"));
      renderResourceViews();
    });
    container.appendChild(btn);
  }
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function createResourceCard(item, { closeGalleryOnClick = false } = {}) {
  const card = document.createElement("article");
  card.className = `resource-card${state.activeResourceId === item.id ? " active" : ""}`;
  card.dataset.resId = item.id;

  const thumbWrap = document.createElement("div");
  thumbWrap.className = "card-thumb-wrap";

  const img = document.createElement("img");
  img.className = "card-thumb";
  img.alt = item.title;
  img.loading = "lazy";

  const ph = document.createElement("div");
  ph.className = "card-thumb-placeholder";

  if (item.kind === "image") {
    img.src = `/api/resources/file/${encodePath(item.id)}`;
    ph.classList.add("hidden");
  } else if (state.previewCache.has(item.id)) {
    img.src = state.previewCache.get(item.id);
    ph.classList.add("hidden");
  } else {
    img.classList.add("hidden");
    const glyph = item.kind === "mesh" ? "◇" : "◈";
    const sub = item.kind === "scene"
      ? `${item.screens && item.screens.length ? item.screens.length : 1} screen${item.screens && item.screens.length > 1 ? "s" : ""}`
      : item.kind.toUpperCase();
    ph.innerHTML = `<span class="ph-glyph">${glyph}</span><span>${escapeHtml(sub)}</span>`;
  }

  const badges = document.createElement("div");
  badges.className = "card-overlay-badges";
  const leftB = document.createElement("span");
  leftB.className = "card-cat-badge";
  leftB.textContent = item.category;

  const rightB = document.createElement("div");
  rightB.className = "card-right-badges";
  if (item.custom_page) {
    const pb = document.createElement("span");
    pb.className = "micro-badge badge-page";
    pb.textContent = "Custom Page";
    rightB.appendChild(pb);
  }
  if (item.has_animation) {
    const ab = document.createElement("span");
    ab.className = "micro-badge badge-anim";
    ab.textContent = "4D";
    rightB.appendChild(ab);
  }
  if (item.kind !== "scene") {
    const kb = document.createElement("span");
    kb.className = "micro-badge badge-kind";
    kb.textContent = item.kind.toUpperCase();
    rightB.appendChild(kb);
  }
  badges.append(leftB, rightB);
  thumbWrap.append(img, ph, badges);

  const body = document.createElement("div");
  body.className = "card-body";

  const titleRow = document.createElement("div");
  titleRow.className = "card-title-row";
  const titleEl = document.createElement("div");
  titleEl.className = "card-title";
  titleEl.textContent = item.title;
  titleEl.title = item.title;
  const statsEl = document.createElement("div");
  statsEl.className = "card-stats";
  statsEl.textContent = item.lines ? `${item.lines}L` : fmtBytes(item.bytes);
  titleRow.append(titleEl, statsEl);

  const pathEl = document.createElement("div");
  pathEl.className = "card-path";
  pathEl.textContent = item.id;
  pathEl.title = item.id;

  body.append(titleRow, pathEl);
  if (item.description) {
    const descEl = document.createElement("div");
    descEl.className = "card-desc";
    descEl.textContent = item.description;
    body.appendChild(descEl);
  }

  card.append(thumbWrap, body);
  card.addEventListener("click", () => {
    if (closeGalleryOnClick) closeGallery();
    if (item.kind === "scene") {
      if (state.customPageOpen) closeCustomPage();
      loadSceneResource(item.id);
    } else {
      openAssetLightbox(item);
    }
  });
  return card;
}

function renderResourceViews() {
  const filtered = getFilteredResources();
  $("filteredCountText").textContent = `${filtered.length} item${filtered.length === 1 ? "" : "s"}`;
  $("gallerySummary").textContent = `${filtered.length} of ${state.resources.length} resources`;

  const list = $("resourceList");
  list.innerHTML = "";
  if (!filtered.length) {
    list.innerHTML = '<div class="empty-hint">No matching resources found.</div>';
  } else {
    const frag = document.createDocumentFragment();
    for (const item of filtered) {
      frag.appendChild(createResourceCard(item, { closeGalleryOnClick: false }));
    }
    list.appendChild(frag);
  }

  if (!$("galleryOverlay").classList.contains("hidden")) {
    renderGalleryGrid(filtered);
  }
}

function renderGalleryGrid(filtered = getFilteredResources()) {
  const grid = $("galleryGrid");
  grid.innerHTML = "";
  if (!filtered.length) {
    grid.innerHTML = '<div class="empty-hint">No matching resources in gallery.</div>';
    return;
  }
  const frag = document.createDocumentFragment();
  for (const item of filtered) {
    frag.appendChild(createResourceCard(item, { closeGalleryOnClick: true }));
  }
  grid.appendChild(frag);
}

function highlightActiveResourceCard() {
  document.querySelectorAll(".resource-card").forEach((card) => {
    card.classList.toggle("active", card.dataset.resId === state.activeResourceId);
  });
}

function stepScene(delta) {
  const scenes = getSceneResources();
  if (!scenes.length) return;
  const idx = scenes.findIndex((s) => s.id === state.activeResourceId);
  const nextIdx = idx < 0 ? 0 : (idx + delta + scenes.length) % scenes.length;
  if (state.customPageOpen) closeCustomPage();
  loadSceneResource(scenes[nextIdx].id);
}

// ---- Modals: Gallery & Companion Asset Lightbox ----

function openGallery() {
  $("galleryOverlay").classList.remove("hidden");
  $("gallerySearch").value = state.searchQuery;
  renderGalleryGrid();
  $("gallerySearch").focus();
}

function closeGallery() {
  $("galleryOverlay").classList.add("hidden");
}

function openAssetLightbox(item) {
  const fileUrl = `/api/resources/file/${encodePath(item.id)}`;
  $("lightboxTitle").textContent = item.title;
  $("lightboxSub").textContent = item.id;
  $("lightboxDownload").href = fileUrl;
  $("lightboxDownload").download = item.name;
  $("lightboxMeta").textContent = `${item.kind.toUpperCase()} · ${item.category} · ${fmtBytes(item.bytes)}`;

  const img = $("lightboxImg");
  const fb = $("lightboxFallback");
  if (item.kind === "image") {
    img.src = fileUrl;
    img.classList.remove("hidden");
    fb.classList.add("hidden");
  } else {
    img.classList.add("hidden");
    fb.textContent = `Binary/text ${item.kind} asset (${fmtBytes(item.bytes)}). Click Download to inspect locally.`;
    fb.classList.remove("hidden");
  }
  $("assetLightbox").classList.remove("hidden");
}

function closeAssetLightbox() {
  $("assetLightbox").classList.add("hidden");
}

// ---- Per-Example Custom Pages ----

function syncCustomPageUi(doc) {
  const cp = doc && doc.custom_page;
  const controls = $("customPageControls");
  if (!cp || !cp.url) {
    controls.classList.add("hidden");
    closeCustomPage();
    return;
  }
  controls.classList.remove("hidden");
  const sep = cp.url.includes("?") ? "&" : "?";
  $("openCustomPageLink").href = `${cp.url}${sep}resource=${encodeURIComponent(doc.id)}`;
}

function openCustomPage() {
  const doc = state.activeResource;
  if (!doc || !doc.custom_page) return;
  stop4dPlayback();
  stopPathtraceLoop();
  const sep = doc.custom_page.url.includes("?") ? "&" : "?";
  $("customPageFrame").src = `${doc.custom_page.url}${sep}resource=${encodeURIComponent(doc.id)}&embedded=1`;
  $("customPageFrame").classList.remove("hidden");
  $("toggleCustomPageBtn").classList.add("active");
  $("toggleCustomPageBtn").textContent = "✕ Close Page";
  state.customPageOpen = true;
}

function closeCustomPage() {
  if (!state.customPageOpen) return;
  state.customPageOpen = false;
  $("customPageFrame").classList.add("hidden");
  $("customPageFrame").src = "about:blank";
  $("toggleCustomPageBtn").classList.remove("active");
  $("toggleCustomPageBtn").textContent = "◈ Custom Page";
  requestRender({ resetPt: false });
}

// ---- Tabs & Mobile Navigation ----

function setLeftTab(tab) {
  state.leftTab = tab;
  document.querySelectorAll("[data-left-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.leftTab === tab);
  });
  $("leftTabResources").classList.toggle("active", tab === "resources");
  $("leftTabCode").classList.toggle("active", tab === "code");
  $("compileBtn").classList.toggle("hidden", tab !== "code");
}

function setMobileTab(tab) {
  state.mobileTab = tab;
  document.body.dataset.mobileTab = tab;
  document.querySelectorAll(".mobile-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mobileNav === tab);
  });
  if (tab === "resources") setLeftTab("resources");
  else if (tab === "code") setLeftTab("code");
  else if (tab === "viewport") {
    requestAnimationFrame(() => {
      syncCanvasSize();
      requestRender({ resetPt: false });
    });
  }
}

// ---- Code Editor Helpers ----

function updateLineNumbers() {
  const ed = $("codeEditor");
  const count = Math.max(1, ed.value.split("\n").length);
  const nums = [];
  for (let i = 1; i <= count; i++) nums.push(i);
  $("lineNumbers").textContent = nums.join("\n");
}

function updateEditorCursor() {
  const ed = $("codeEditor");
  const upTo = ed.value.slice(0, ed.selectionStart);
  const lines = upTo.split("\n");
  $("editorCursor").textContent = `Ln ${lines.length}, Col ${lines[lines.length - 1].length + 1}`;
}

async function compileFromEditor() {
  if (!state.gpuReady || !state.engine) {
    showToast("Client WebGPU is not initialized.", "err");
    return;
  }
  const src = $("codeEditor").value;
  setLoading(true, "Compiling edited source…");
  try {
    if (state.activeResourceId) {
      await preloadAssetsForSource(state.activeResourceId, src, { forceReload: false });
    }
    const curScreen = $("screenSelect").value || null;
    const ok = compileAndRender({
      source: src,
      screen: curScreen,
      time: state.time,
      resetCamera: false,
      captureThumb: true,
    });
    if (ok) showToast("Compiled cleanly on client WebGPU.", "ok", 2200);
  } finally {
    setLoading(false);
  }
}

// ---- Mouse & Multi-Touch Viewport Controls ----

function attachViewportGestures() {
  const stage = $("viewportStage");
  const canvas = $("viewport");
  const pointers = new Map();
  let downPos = null;
  let downTime = 0;
  let moved = false;
  let dragButton = 0;
  let pinchDist = 0;
  let pinchMid = null;

  function panByPixels(dx, dy) {
    const rect = canvas.getBoundingClientRect();
    const yr = (state.camera.yaw * Math.PI) / 180;
    const pr = (state.camera.pitch * Math.PI) / 180;
    const fx = -Math.sin(yr) * Math.cos(pr);
    const fy = -Math.sin(pr);
    const fz = -Math.cos(yr) * Math.cos(pr);
    const rx = Math.cos(yr);
    const rz = -Math.sin(yr);
    const ux = -rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy;
    const scale =
      (2 * state.camera.distance * Math.tan((state.camera.fov * Math.PI) / 360)) /
      Math.max(rect.height, 1);
    state.camera.target[0] += (-dx * rx + dy * ux) * scale;
    state.camera.target[1] += dy * uy * scale;
    state.camera.target[2] += (-dx * rz + dy * uz) * scale;
  }

  function doPick(clientX, clientY) {
    if (!state.engine || !state.meta) return;
    const rect = canvas.getBoundingClientRect();
    const nx = (clientX - rect.left) / Math.max(rect.width, 1);
    const ny = (clientY - rect.top) / Math.max(rect.height, 1);
    const hit = state.engine.pick(nx, ny, JSON.stringify(buildFrameParams()));
    const marker = $("pickMarker");
    if (hit && hit.hit) {
      marker.style.left = `${clientX - rect.left}px`;
      marker.style.top = `${clientY - rect.top}px`;
      marker.classList.remove("hidden");
      state.selectedPartPath = hit.part || null;
      renderPartsTree();
      $("inspectorOutput").textContent = [
        `BVH Pick Hit: ${hit.part || "(unnamed)"}`,
        `Material:     ${hit.material || "default"}`,
        `World Pos:    ${fmtVec(hit.world_pos)}`,
        `Normal:       ${fmtVec(hit.normal)}`,
        `Distance:     ${Number(hit.distance || 0).toFixed(3)} m`,
      ].join("\n");
      showToast(`Picked ${hit.part || "part"} (${hit.material || "default"})`, "ok", 2200);
    } else {
      marker.classList.add("hidden");
      $("inspectorOutput").textContent = "BVH Pick: background (no geometry hit).";
    }
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (state.customPageOpen || !state.engine) return;
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 1) {
      downPos = { x: e.clientX, y: e.clientY };
      downTime = performance.now();
      moved = false;
      dragButton = e.button;
      pinchDist = 0;
      pinchMid = null;
    } else if (pointers.size === 2) {
      moved = true;
      const pts = Array.from(pointers.values());
      pinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      pinchMid = { x: (pts[0].x + pts[1].x) * 0.5, y: (pts[0].y + pts[1].y) * 0.5 };
    }
    state.isInteracting = true;
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!pointers.has(e.pointerId) || !state.engine) return;
    const prev = pointers.get(e.pointerId);
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointers.size === 1) {
      if (downPos && Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) {
        moved = true;
      }
      if (dragButton === 2 || dragButton === 1 || e.shiftKey) {
        panByPixels(dx, dy);
      } else {
        state.camera.yaw -= dx * 0.42;
        state.camera.pitch = clamp(state.camera.pitch + dy * 0.38, -89.0, 89.0);
      }
      requestRender({ resetPt: true });
    } else if (pointers.size === 2) {
      const pts = Array.from(pointers.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const mid = { x: (pts[0].x + pts[1].x) * 0.5, y: (pts[0].y + pts[1].y) * 0.5 };
      if (pinchDist > 4 && dist > 4) {
        const r = sceneRadius();
        state.camera.distance = clamp(
          state.camera.distance * (pinchDist / dist),
          Math.max(0.05, r * 0.1),
          Math.max(50, r * 30),
        );
      }
      if (pinchMid) {
        panByPixels(mid.x - pinchMid.x, mid.y - pinchMid.y);
      }
      pinchDist = dist;
      pinchMid = mid;
      requestRender({ resetPt: true });
    }
  });

  const endPointer = (e) => {
    const wasSingle = pointers.size === 1;
    pointers.delete(e.pointerId);
    if (pointers.size < 2) {
      pinchDist = 0;
      pinchMid = null;
    }
    if (pointers.size === 0) {
      const elapsed = performance.now() - downTime;
      state.isInteracting = false;
      if (wasSingle && !moved && elapsed < 360 && dragButton === 0) {
        doPick(e.clientX, e.clientY);
      } else {
        requestRender({ resetPt: true, captureThumb: false });
      }
    }
  };

  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  stage.addEventListener(
    "wheel",
    (e) => {
      if (state.customPageOpen || !state.engine) return;
      e.preventDefault();
      const r = sceneRadius();
      const factor = Math.exp(e.deltaY * 0.0012);
      state.camera.distance = clamp(
        state.camera.distance * factor,
        Math.max(0.05, r * 0.1),
        Math.max(50, r * 30),
      );
      state.isInteracting = true;
      requestRender({ resetPt: true });
      if (state.wheelTimer) clearTimeout(state.wheelTimer);
      state.wheelTimer = setTimeout(() => {
        state.isInteracting = false;
        requestRender({ resetPt: true });
      }, 180);
    },
    { passive: false },
  );
}

// ---- Wire UI Events ----

function wireUiEvents() {
  // Left tabs
  document.querySelectorAll("[data-left-tab]").forEach((btn) => {
    btn.addEventListener("click", () => setLeftTab(btn.dataset.leftTab));
  });

  // Mobile bottom tabs
  document.querySelectorAll(".mobile-tab").forEach((btn) => {
    btn.addEventListener("click", () => setMobileTab(btn.dataset.mobileNav));
  });

  // Topbar scene stepper & gallery
  $("prevSceneBtn").addEventListener("click", () => stepScene(-1));
  $("nextSceneBtn").addEventListener("click", () => stepScene(1));
  $("galleryBtn").addEventListener("click", openGallery);
  $("closeGalleryBtn").addEventListener("click", closeGallery);
  $("galleryOverlay").addEventListener("click", (e) => {
    if (e.target === $("galleryOverlay")) closeGallery();
  });

  // Asset lightbox
  $("closeLightboxBtn").addEventListener("click", closeAssetLightbox);
  $("assetLightbox").addEventListener("click", (e) => {
    if (e.target === $("assetLightbox")) closeAssetLightbox();
  });

  // Search & refresh
  $("resourceSearch").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    $("gallerySearch").value = state.searchQuery;
    renderResourceViews();
  });
  $("gallerySearch").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    $("resourceSearch").value = state.searchQuery;
    renderResourceViews();
  });
  $("refreshResourcesBtn").addEventListener("click", () => fetchCatalog({ rescanToast: true }));
  $("galleryRefreshBtn").addEventListener("click", () => fetchCatalog({ rescanToast: true }));

  // Editor events
  const ed = $("codeEditor");
  ed.addEventListener("input", () => {
    updateLineNumbers();
    updateEditorCursor();
  });
  ed.addEventListener("scroll", () => {
    $("lineNumbers").scrollTop = ed.scrollTop;
  });
  ed.addEventListener("keyup", updateEditorCursor);
  ed.addEventListener("click", updateEditorCursor);
  ed.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      compileFromEditor();
      return;
    }
    if (e.key === "Tab") {
      e.preventDefault();
      const start = ed.selectionStart;
      const end = ed.selectionEnd;
      ed.value = ed.value.slice(0, start) + "  " + ed.value.slice(end);
      ed.selectionStart = ed.selectionEnd = start + 2;
      updateLineNumbers();
      updateEditorCursor();
    }
  });
  $("compileBtn").addEventListener("click", compileFromEditor);

  // Renderer mode switcher (Raster vs Path Trace)
  $("rendererGroup").querySelectorAll("[data-renderer]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.renderer;
      state.renderer = mode;
      $("rendererGroup")
        .querySelectorAll("[data-renderer]")
        .forEach((b) => b.classList.toggle("active", b === btn));
      $("ptControls").classList.toggle("hidden", mode !== "pathtrace");
      requestRender({ resetPt: true });
    });
  });

  // Pass, Screen, Named Camera, BG, Bloom, PT controls
  $("passSelect").addEventListener("change", (e) => {
    state.pass = e.target.value;
    requestRender({ resetPt: true });
  });

  $("screenSelect").addEventListener("change", (e) => {
    const sc = e.target.value;
    compileAndRender({
      source: $("codeEditor").value || state.activeSource,
      screen: sc,
      time: state.time,
      resetCamera: true,
      captureThumb: true,
    });
  });

  $("cameraSelect").addEventListener("change", (e) => {
    if (!state.engine) return;
    const cname = e.target.value;
    state.camera.cameraName = cname;
    state.camera.ortho = false;
    $("orthoBtn").classList.remove("active");
    applyOrbitCamera(state.engine.default_camera(cname));
    requestRender({ resetPt: true });
  });

  $("bgModeSelect").addEventListener("change", (e) => {
    state.bgMode = e.target.value;
    requestRender({ resetPt: true });
  });

  $("bloomBtn").addEventListener("click", () => {
    state.bloom = !state.bloom;
    $("bloomBtn").classList.toggle("active", state.bloom);
    requestRender({ resetPt: true });
  });

  $("ptSppSelect").addEventListener("change", (e) => {
    state.ptTargetSpp = Number(e.target.value) || 64;
    requestRender({ resetPt: true });
  });

  $("ptBouncesSelect").addEventListener("change", (e) => {
    state.ptBounces = Number(e.target.value) || 6;
    requestRender({ resetPt: true });
  });

  $("ptDenoiseCheck").addEventListener("change", (e) => {
    state.ptDenoise = e.target.checked;
    requestRender({ resetPt: true });
  });

  // Camera presets & Reset
  $("presetIsoBtn").addEventListener("click", () => {
    state.camera.yaw = 35;
    state.camera.pitch = 24;
    state.camera.ortho = false;
    $("orthoBtn").classList.remove("active");
    requestRender({ resetPt: true });
  });
  $("presetFrontBtn").addEventListener("click", () => {
    state.camera.yaw = 0;
    state.camera.pitch = 8;
    requestRender({ resetPt: true });
  });
  $("presetTopBtn").addEventListener("click", () => {
    state.camera.yaw = 0;
    state.camera.pitch = 84;
    requestRender({ resetPt: true });
  });
  $("orthoBtn").addEventListener("click", () => {
    state.camera.ortho = !state.camera.ortho;
    $("orthoBtn").classList.toggle("active", state.camera.ortho);
    requestRender({ resetPt: true });
  });
  $("resetCamBtn").addEventListener("click", () => {
    if (!state.engine) return;
    state.camera.ortho = false;
    $("orthoBtn").classList.remove("active");
    applyOrbitCamera(state.engine.default_camera(state.camera.cameraName));
    requestRender({ resetPt: true });
  });

  // Verifier buttons
  $("verifyBadgeBtn").addEventListener("click", () => runVerifier({ focusInspector: true }));
  $("runVerifyBtn").addEventListener("click", () => runVerifier({ focusInspector: true }));

  // Custom page toggle + postMessage bridge
  $("toggleCustomPageBtn").addEventListener("click", () => {
    if (state.customPageOpen) closeCustomPage();
    else openCustomPage();
  });
  window.addEventListener("message", (e) => {
    const d = e.data;
    if (d && d.source === "spatial-studio-page" && d.action === "close_custom_page") {
      closeCustomPage();
    }
  });

  // 4D Timeline
  $("play4dBtn").addEventListener("click", () => {
    if (state.playing4d) {
      stop4dPlayback();
      requestRender({ resetPt: true });
    } else {
      start4dPlayback();
    }
  });
  $("timeSlider").addEventListener("input", (e) => {
    stop4dPlayback();
    state.isInteracting = true;
    setAnimationTime(Number(e.target.value));
  });
  $("timeSlider").addEventListener("change", () => {
    state.isInteracting = false;
    requestRender({ resetPt: true });
  });

  // Section cuts & Parts filter
  $("resetCutsBtn").addEventListener("click", resetSectionCuts);
  $("treeSearch").addEventListener("input", renderPartsTree);

  // Direct browser exports
  $("exportGlbBtn").addEventListener("click", () => {
    if (!state.engine || !state.meta) return;
    try {
      const bytes = state.engine.export_glb();
      triggerDownload(new Blob([bytes], { type: "model/gltf-binary" }), `${activeStem()}.glb`);
      showToast(`Exported ${activeStem()}.glb (${fmtBytes(bytes.byteLength)})`, "ok", 2500);
    } catch (err) {
      showToast(`GLB export failed: ${err}`, "err");
    }
  });

  $("exportUsdaBtn").addEventListener("click", () => {
    if (!state.engine || !state.meta) return;
    try {
      const text = state.engine.export_usda();
      triggerDownload(new Blob([text], { type: "text/plain;charset=utf-8" }), `${activeStem()}.usda`);
      showToast(`Exported ${activeStem()}.usda`, "ok", 2500);
    } catch (err) {
      showToast(`USDA export failed: ${err}`, "err");
    }
  });

  $("exportPngBtn").addEventListener("click", () => {
    const canvas = $("viewport");
    if (!canvas || !state.meta) return;
    if (state.renderer === "raster") renderRasterFrame({ captureThumb: false });
    canvas.toBlob((blob) => {
      if (blob) {
        triggerDownload(blob, `${activeStem()}.png`);
        showToast(`Saved ${activeStem()}.png`, "ok", 2200);
      } else {
        showToast("PNG capture unavailable on this browser swapchain.", "warn");
      }
    }, "image/png");
  });

  $("exportStudioBtn").addEventListener("click", () => {
    const text = $("codeEditor").value || state.activeSource;
    if (!text) return;
    triggerDownload(new Blob([text], { type: "text/plain;charset=utf-8" }), `${activeStem()}.studio`);
  });

  // Global keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    const inInput = tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT";

    if (e.key === "Escape") {
      if (!$("assetLightbox").classList.contains("hidden")) closeAssetLightbox();
      else if (!$("galleryOverlay").classList.contains("hidden")) closeGallery();
      else if (state.customPageOpen) closeCustomPage();
      return;
    }
    if (inInput) return;

    if (e.key === "g" || e.key === "G") {
      e.preventDefault();
      if ($("galleryOverlay").classList.contains("hidden")) openGallery();
      else closeGallery();
    } else if (e.key === "[" || e.key === "k" || e.key === "K") {
      e.preventDefault();
      stepScene(-1);
    } else if (e.key === "]" || e.key === "j" || e.key === "J") {
      e.preventDefault();
      stepScene(1);
    } else if (e.key === "r" || e.key === "R") {
      e.preventDefault();
      $("resetCamBtn").click();
    } else if (e.key === " " && state.meta && state.meta.has_animation) {
      e.preventDefault();
      $("play4dBtn").click();
    }
  });
}

// ---- Boot Sequence ----

async function boot() {
  wireUiEvents();
  attachViewportGestures();

  // Keep canvas physical backing store in sync with stage container
  const ro = new ResizeObserver(() => {
    if (syncCanvasSize() && state.engine && state.meta) {
      requestRender({ resetPt: true });
    }
  });
  ro.observe($("viewportStage"));

  // Fetch health + resource catalog in parallel with WASM/WebGPU init
  const healthPromise = fetch("/api/health")
    .then((r) => (r.ok ? r.json() : null))
    .catch(() => null);
  const catalogPromise = fetchCatalog();

  // Initialize client WebGPU engine
  if (!navigator.gpu) {
    showWebGpuError(
      "Client-Side WebGPU Not Available",
      "navigator.gpu is undefined in this browser context. Use Chrome 113+, Edge 113+, or Safari 18+ (over localhost or HTTPS) with WebGPU enabled.",
    );
  } else {
    try {
      setGpuStatus("connecting", "Loading WASM…");
      await init();
      state.wasmReady = true;

      syncCanvasSize();
      setGpuStatus("connecting", "Acquiring WebGPU…");
      state.engine = await StudioEngine.create($("viewport"));
      state.gpuReady = true;
      setGpuStatus("ok", "WebGPU Ready");
    } catch (err) {
      showWebGpuError("Failed to Initialize Client WebGPU Engine", err && (err.stack || err.message || String(err)));
    }
  }

  const [health] = await Promise.all([healthPromise, catalogPromise]);

  // Determine initial scene to load
  const urlParams = new URLSearchParams(window.location.search);
  const queryRes = urlParams.get("resource") || urlParams.get("scene");
  const allScenes = state.resources.filter((r) => r.kind === "scene");

  let targetId = null;
  if (queryRes && allScenes.some((s) => s.id === queryRes)) {
    targetId = queryRes;
  } else if (health && health.initial_scene && allScenes.some((s) => s.id === health.initial_scene)) {
    targetId = health.initial_scene;
  } else {
    for (const pref of PREFERRED_SCENES) {
      const match = allScenes.find((s) => s.id === pref || s.name === pref);
      if (match) {
        targetId = match.id;
        break;
      }
    }
    if (!targetId && allScenes.length > 0) {
      targetId = allScenes[0].id;
    }
  }

  if (targetId) {
    await loadSceneResource(targetId, { switchToViewport: false });
  }
}

boot();
