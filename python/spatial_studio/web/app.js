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
  aoRays: 0,
  ptTargetSpp: 64,
  ptBounces: 6,
  ptDenoise: true,
  ptAccumDone: false,
  emaGpuMs: 0,
  emaPtMs: 0,

  // Coalesced RAF + GPU backpressure + adaptive interactive resolution
  gpuBusy: false,
  renderDirty: false,
  renderNeedsResetPt: false,
  renderRafId: 0,
  renderScale: 1.0,
  interactiveScale: 1.0,
  pendingTime: null,
  pendingThumbId: null,
  thumbTimer: 0,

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

const yieldPaint = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));

let _thumbCanvas = null;
let _thumbCtx = null;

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

function waitGpuDoneSafe(engine, timeoutMs = 2000) {
  if (!engine || typeof engine.wait_gpu_done !== "function") {
    return Promise.resolve();
  }
  let timer = 0;
  return Promise.race([
    Promise.resolve()
      .then(() => engine.wait_gpu_done())
      .catch(() => undefined),
    new Promise((resolve) => {
      timer = setTimeout(resolve, timeoutMs);
    }),
  ]).finally(() => {
    if (timer) clearTimeout(timer);
  });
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

function syncAoButtonUi() {
  const btn = $("aoToggleBtn");
  if (!btn) return;
  const on = state.aoRays > 0;
  btn.classList.toggle("active", on);
  btn.textContent = on ? `AO ${state.aoRays}×` : "AO";
}

// ---- Canvas Sizing (Physical Pixels with Adaptive Interactive Scaling) ----

function seedInteractiveScaleFromMeta(meta) {
  const tris = Number((meta && meta.triangles) || 0);
  state.interactiveScale = tris > 120000 ? 0.7 : 1.0;
}

function adaptInteractiveScale(gpuMs) {
  state.emaGpuMs = state.emaGpuMs > 0 ? state.emaGpuMs * 0.7 + gpuMs * 0.3 : gpuMs;
  if (state.emaGpuMs > 40) {
    state.interactiveScale = clamp(Math.min(state.interactiveScale - 0.12, 0.55), 0.5, 1.0);
  } else if (state.emaGpuMs > 20) {
    state.interactiveScale = clamp(Math.min(state.interactiveScale, 0.75), 0.5, 1.0);
  } else if (state.emaGpuMs < 10) {
    state.interactiveScale = clamp(state.interactiveScale + 0.08, 0.5, 1.0);
  }
}

function syncCanvasSize(scale = 1.0) {
  const canvas = $("viewport");
  const stage = $("viewportStage");
  if (!canvas || !stage) return false;
  const rect = stage.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return false;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const s = clamp(scale, 0.5, 1.0);
  const pw = Math.max(1, Math.round(rect.width * dpr * s));
  const ph = Math.max(1, Math.round(rect.height * dpr * s));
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
    interactive: Boolean(state.isInteracting || state.playing4d),
    ...buildCutBounds(),
    ...extra,
  };
}

function buildPathtraceParams(samplesPerStep = 1) {
  return buildFrameParams({
    interactive: false,
    samples_per_step: samplesPerStep,
    target_spp: state.ptTargetSpp,
    bounces: state.ptBounces,
    denoise: state.ptDenoise,
  });
}

// ---- Deferred Downscaled Preview Thumbnail Capture ----

function cancelScheduledThumbnail() {
  if (state.thumbTimer) {
    clearTimeout(state.thumbTimer);
    state.thumbTimer = 0;
  }
}

function schedulePreviewThumbnail(resourceId) {
  cancelScheduledThumbnail();
  if (!resourceId || state.isInteracting || state.playing4d || state.customPageOpen) return;
  state.thumbTimer = setTimeout(() => {
    state.thumbTimer = 0;
    if (
      state.activeResourceId !== resourceId ||
      state.isInteracting ||
      state.playing4d ||
      state.gpuBusy ||
      state.customPageOpen
    ) {
      return;
    }
    capturePreviewThumbnailNow(resourceId);
  }, 350);
}

function capturePreviewThumbnailNow(resourceId) {
  const canvas = $("viewport");
  if (!canvas || canvas.width < 2 || canvas.height < 2) return;
  try {
    if (!_thumbCanvas) {
      _thumbCanvas = document.createElement("canvas");
      _thumbCanvas.width = 280;
      _thumbCanvas.height = 186;
      _thumbCtx = _thumbCanvas.getContext("2d");
    }
    if (!_thumbCtx) return;
    _thumbCtx.clearRect(0, 0, 280, 186);
    _thumbCtx.drawImage(canvas, 0, 0, 280, 186);
    let dataUrl = _thumbCanvas.toDataURL("image/webp", 0.72);
    if (!dataUrl || !dataUrl.startsWith("data:image/")) {
      dataUrl = _thumbCanvas.toDataURL("image/png");
    }
    if (dataUrl && dataUrl.length > 256) {
      state.previewCache.set(resourceId, dataUrl);
      updatePreviewImagesInDom(resourceId, dataUrl);
    }
  } catch (_) {
    // Some browsers disallow canvas readback on certain swapchain configs; ignore cleanly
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
  state.ptAccumDone = true;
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

// ---- Single Coalesced RAF + GPU In-Flight Backpressure Scheduler ----

function scheduleRender({ resetPt = false, captureThumb = false } = {}) {
  if (!state.engine || !state.meta) return;
  state.renderDirty = true;
  if (resetPt) {
    state.renderNeedsResetPt = true;
    state.ptAccumDone = false;
  }
  if (captureThumb && state.activeResourceId) {
    state.pendingThumbId = state.activeResourceId;
  }
  if (!state.gpuBusy && !state.renderRafId) {
    state.renderRafId = requestAnimationFrame(flushRenderFrame);
  }
}

function requestRender(opts = { resetPt: true, captureThumb: false }) {
  scheduleRender(opts);
}

async function flushRenderFrame() {
  state.renderRafId = 0;
  if (!state.engine || !state.meta || state.customPageOpen || state.gpuBusy) return;

  const interactive = Boolean(state.isInteracting || state.playing4d);
  const wantPtStep =
    state.renderer === "pathtrace" && !interactive && !state.ptAccumDone;
  if (!state.renderDirty && !wantPtStep) return;

  const doResetPt = state.renderNeedsResetPt;
  const nextTime = state.pendingTime;
  const thumbResId = state.pendingThumbId;

  state.renderDirty = false;
  state.renderNeedsResetPt = false;
  state.pendingTime = null;

  const targetScale = interactive ? state.interactiveScale : 1.0;
  state.renderScale = targetScale;

  state.gpuBusy = true;
  try {
    if (nextTime !== null) {
      const tmeta = state.engine.set_time(nextTime);
      $("mParts").textContent = Number(tmeta.parts ?? state.meta.parts).toLocaleString();
      $("mTris").textContent = Number(tmeta.triangles ?? state.meta.triangles).toLocaleString();
    }

    const resized = syncCanvasSize(targetScale);
    if (doResetPt || resized || nextTime !== null) {
      state.engine.reset_pathtrace();
      state.ptAccumDone = false;
    }

    const scalePct = Math.round(targetScale * 100);

    if (state.renderer === "pathtrace" && !interactive) {
      const samplesPerStep = state.emaPtMs > 28 ? 1 : 2;
      const t0 = performance.now();
      const step = state.engine.pathtrace_step(JSON.stringify(buildPathtraceParams(samplesPerStep)));
      await waitGpuDoneSafe(state.engine);
      const gpuMs = performance.now() - t0;
      state.emaPtMs = state.emaPtMs > 0 ? state.emaPtMs * 0.7 + gpuMs * 0.3 : gpuMs;
      state.ptAccumDone = Boolean(step.done);

      const ptStatus = step.done
        ? `PT ${step.accumulated_spp}/${step.target_spp} spp ✓`
        : `PT ${step.accumulated_spp}/${step.target_spp} spp`;
      updateHud(
        `WebGPU · Path Trace (${state.pass})`,
        `${gpuMs.toFixed(1)} ms · ${scalePct}%`,
        ptStatus,
      );
      $("mGpu").textContent = `${step.accumulated_spp}/${step.target_spp} spp`;

      if ((step.done || step.accumulated_spp <= samplesPerStep) && thumbResId) {
        state.pendingThumbId = null;
        schedulePreviewThumbnail(thumbResId);
      }
    } else {
      const t0 = performance.now();
      state.engine.render_frame(JSON.stringify(buildFrameParams({ interactive })));
      await waitGpuDoneSafe(state.engine);
      const gpuMs = performance.now() - t0;

      if (interactive) {
        adaptInteractiveScale(gpuMs);
      } else {
        state.emaGpuMs = state.emaGpuMs > 0 ? state.emaGpuMs * 0.7 + gpuMs * 0.3 : gpuMs;
      }

      const modeTag =
        state.meta.response_mode && state.meta.response_mode !== "pbr"
          ? `${state.meta.response_mode}/${state.pass}`
          : state.pass;
      const timingStr = `${gpuMs.toFixed(1)} ms · ${scalePct}%`;
      updateHud(
        `WebGPU · Raster (${modeTag})`,
        timingStr,
        state.renderer === "pathtrace" ? "PT paused (orbit)" : "",
      );
      $("mGpu").textContent = timingStr;

      if (!interactive && thumbResId) {
        state.pendingThumbId = null;
        schedulePreviewThumbnail(thumbResId);
      }
    }
  } catch (err) {
    if (state.renderer === "pathtrace" && !interactive) {
      state.ptAccumDone = true;
      showToast(`Path trace error: ${err}`, "err");
    } else {
      stop4dPlayback();
      showToast(`Render error: ${err}`, "err");
    }
  } finally {
    state.gpuBusy = false;
    const stillIdlePt =
      state.renderer === "pathtrace" &&
      !state.isInteracting &&
      !state.playing4d &&
      !state.customPageOpen &&
      !state.ptAccumDone;
    if ((state.renderDirty || stillIdlePt) && !state.renderRafId && state.engine && state.meta) {
      state.renderRafId = requestAnimationFrame(flushRenderFrame);
    }
  }
}

// ---- Asset Preloading & Scene Compilation ----

async function preloadAssetsForSource(
  resourceId,
  source,
  { forceReload = false, onCount = null } = {},
) {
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
  if (typeof onCount === "function") {
    onCount(needed.length);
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

function resetVerifyUi() {
  state.verifyReport = null;
  const badge = $("verifyBadgeBtn");
  badge.className = "verify-badge verify-idle";
  badge.textContent = "Run Verify";
  $("verifySummaryBar").textContent = "Not verified yet (click Run Verify)";
  $("verifyGroupsList").innerHTML = "";
}

function syncControlsFromMeta(meta) {
  if (!meta) return;

  $("screenNameBadge").textContent = meta.active_screen || "—";
  $("mParts").textContent = Number(meta.parts ?? 0).toLocaleString();
  $("mTris").textContent = Number(meta.triangles ?? 0).toLocaleString();

  const compileMs = Number(meta.compile_ms ?? 0);
  const uploadMs = Number(meta.gpu_upload_ms ?? 0);
  const mCompileEl = $("mCompile");
  mCompileEl.textContent = `${compileMs.toFixed(1)} ms`;
  mCompileEl.title = `CPU compile: ${compileMs.toFixed(1)} ms · GPU upload: ${uploadMs.toFixed(1)} ms · AO rays: ${meta.ao_rays ?? state.aoRays}`;

  if (meta.ao_rays !== undefined) {
    state.aoRays = Number(meta.ao_rays) || 0;
    syncAoButtonUi();
  }
  seedInteractiveScaleFromMeta(meta);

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
  seq = null,
} = {}) {
  if (!state.engine) return false;
  stop4dPlayback();
  stopPathtraceLoop();
  cancelScheduledThumbnail();
  setEditorError("");

  try {
    const meta = state.engine.compile(source, screen, time);
    if (seq !== null && seq !== state.loadSeq) {
      return false;
    }

    state.meta = meta;
    state.activeSource = source;
    state.pendingTime = null;
    state.emaGpuMs = 0;
    state.emaPtMs = 0;
    state.ptAccumDone = false;
    syncControlsFromMeta(meta);
    resetVerifyUi();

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

    // Queue first frame via the single coalesced RAF + GPU backpressure scheduler
    scheduleRender({ resetPt: true, captureThumb });
    return true;
  } catch (err) {
    if (seq !== null && seq !== state.loadSeq) return false;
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
  cancelScheduledThumbnail();
  setLoading(true, "Fetching scene…");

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
    const assetResult = await preloadAssetsForSource(doc.id, doc.source, {
      forceReload: true,
      onCount: (n) => {
        if (n > 0 && seq === state.loadSeq) {
          setLoading(true, `Preloading ${n} asset${n === 1 ? "" : "s"}…`);
        }
      },
    });
    if (seq !== state.loadSeq) return;
    if (assetResult.missing.length > 0) {
      showToast(`Missing companion asset(s): ${assetResult.missing.join(", ")}`, "warn", 6000);
    }

    setLoading(true, "Compiling geometry & WebGPU shaders…");
    // Yield so the browser paints the loading overlay before WASM compile runs
    await yieldPaint();
    if (seq !== state.loadSeq) return;

    compileAndRender({
      source: doc.source,
      screen: requestedScreen || doc.default_screen || null,
      time: 0,
      resetCamera: true,
      captureThumb: true,
      seq,
    });
  } catch (err) {
    if (seq === state.loadSeq) {
      showToast(`Failed to load '${resourceId}': ${err.message || err}`, "err", 6000);
    }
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

async function runVerifier({ focusInspector = true } = {}) {
  if (!state.engine || !state.meta) return;
  const seq = state.loadSeq;
  setLoading(true, "Running Verifier 2.0…");
  try {
    await yieldPaint();
    if (seq !== state.loadSeq || !state.engine || !state.meta) return;
    const rep = state.engine.verify();
    if (seq !== state.loadSeq) return;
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
  } finally {
    if (seq === state.loadSeq) setLoading(false);
  }
}

function focusVerifyFinding(g) {
  if (Array.isArray(g.point) && g.point.length >= 3) {
    state.camera.target = g.point.slice(0, 3).map(Number);
    state.camera.distance = clamp(sceneRadius() * 0.65, 0.22, sceneRadius() * 1.8);
    if (window.innerWidth <= 768) {
      setMobileTab("viewport");
    }
    scheduleRender({ resetPt: true });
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

// ---- 4D Timeline (Wall-Clock Coalesced + GPU Backpressure) ----

function updateTimeReadout() {
  $("timeReadout").textContent = `t = ${state.time.toFixed(2)}s / ${state.timeMax.toFixed(2)}s`;
}

function setAnimationTime(t) {
  state.time = clamp(Number(t) || 0, 0, state.timeMax);
  $("timeSlider").value = String(state.time);
  updateTimeReadout();
  if (!state.engine || !state.meta) return;
  // Coalesce time updates into the single RAF/GPU scheduler instead of blocking input events
  state.pendingTime = state.time;
  scheduleRender({ resetPt: true });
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
  cancelScheduledThumbnail();
  state.playing4d = true;
  state.play4dLastTs = performance.now();
  $("play4dBtn").textContent = "❚❚ 4D";
  $("play4dBtn").classList.add("active");
  stopPathtraceLoop();

  const tick = (now) => {
    state.play4dRafId = 0;
    if (!state.playing4d) return;

    // Advance wall-clock time without queuing up behind slow GPU frames
    const dt = Math.max(0, (now - state.play4dLastTs) / 1000);
    state.play4dLastTs = now;
    let nextT = state.time + dt;
    if (nextT >= state.timeMax) {
      if ($("loop4dCheck").checked) {
        nextT = state.timeMax > 0 ? nextT % state.timeMax : 0;
      } else {
        setAnimationTime(state.timeMax);
        stop4dPlayback();
        scheduleRender({ resetPt: true });
        return;
      }
    }
    state.time = clamp(nextT, 0, state.timeMax);
    $("timeSlider").value = String(state.time);
    updateTimeReadout();

    // Never start a new set_time + render_frame while GPU work is already in flight
    if (!state.gpuBusy) {
      state.pendingTime = state.time;
      scheduleRender({ resetPt: true });
    }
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
    scheduleRender({ resetPt: false });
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
  const seq = ++state.loadSeq;
  cancelScheduledThumbnail();
  const src = $("codeEditor").value;
  setLoading(true, "Preparing assets…");
  try {
    if (state.activeResourceId) {
      await preloadAssetsForSource(state.activeResourceId, src, {
        forceReload: false,
        onCount: (n) => {
          if (n > 0 && seq === state.loadSeq) {
            setLoading(true, `Preloading ${n} asset${n === 1 ? "" : "s"}…`);
          }
        },
      });
    }
    if (seq !== state.loadSeq) return;
    setLoading(true, "Compiling geometry & WebGPU shaders…");
    await yieldPaint();
    if (seq !== state.loadSeq) return;
    const curScreen = $("screenSelect").value || null;
    const ok = compileAndRender({
      source: src,
      screen: curScreen,
      time: state.time,
      resetCamera: false,
      captureThumb: true,
      seq,
    });
    if (ok && seq === state.loadSeq) {
      showToast("Compiled cleanly on client WebGPU.", "ok", 2200);
    }
  } finally {
    if (seq === state.loadSeq) setLoading(false);
  }
}

async function toggleBakedAo() {
  if (!state.gpuReady || !state.engine || !state.meta) return;
  const seq = ++state.loadSeq;
  cancelScheduledThumbnail();
  const nextRays = state.aoRays > 0 ? 0 : 8;
  state.aoRays = nextRays;
  syncAoButtonUi();
  state.engine.set_ao_rays(nextRays);

  setLoading(
    true,
    nextRays > 0 ? `Baking vertex AO (${nextRays} rays)…` : "Recompiling fast mode (0 AO rays)…",
  );
  try {
    await yieldPaint();
    if (seq !== state.loadSeq) return;
    const ok = compileAndRender({
      source: $("codeEditor").value || state.activeSource,
      screen: $("screenSelect").value || state.meta.active_screen || null,
      time: state.time,
      resetCamera: false,
      captureThumb: true,
      seq,
    });
    if (ok && seq === state.loadSeq) {
      showToast(
        nextRays > 0
          ? `Baked vertex AO enabled (${nextRays} rays).`
          : "Fast browser AO mode enabled (0 rays).",
        "ok",
        2400,
      );
    }
  } finally {
    if (seq === state.loadSeq) setLoading(false);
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
    const hit = state.engine.pick(nx, ny, JSON.stringify(buildFrameParams({ interactive: false })));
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
    cancelScheduledThumbnail();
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
    if (state.renderer === "pathtrace") {
      stopPathtraceLoop();
    }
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
      scheduleRender({ resetPt: true });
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
      scheduleRender({ resetPt: true });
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
        if (state.renderScale < 0.999 || state.renderer === "pathtrace") {
          scheduleRender({ resetPt: false });
        }
      } else {
        // Restore full native resolution + bloom settle frame
        scheduleRender({ resetPt: true, captureThumb: false });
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
      cancelScheduledThumbnail();
      const r = sceneRadius();
      const factor = Math.exp(e.deltaY * 0.0012);
      state.camera.distance = clamp(
        state.camera.distance * factor,
        Math.max(0.05, r * 0.1),
        Math.max(50, r * 30),
      );
      state.isInteracting = true;
      if (state.renderer === "pathtrace") stopPathtraceLoop();
      scheduleRender({ resetPt: true });
      if (state.wheelTimer) clearTimeout(state.wheelTimer);
      state.wheelTimer = setTimeout(() => {
        state.wheelTimer = 0;
        state.isInteracting = false;
        scheduleRender({ resetPt: true });
      }, 140);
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
      state.emaPtMs = 0;
      $("rendererGroup")
        .querySelectorAll("[data-renderer]")
        .forEach((b) => b.classList.toggle("active", b === btn));
      $("ptControls").classList.toggle("hidden", mode !== "pathtrace");
      scheduleRender({ resetPt: true });
    });
  });

  // Pass, Screen, Named Camera, BG, Bloom, AO, PT controls
  $("passSelect").addEventListener("change", (e) => {
    state.pass = e.target.value;
    scheduleRender({ resetPt: true });
  });

  $("screenSelect").addEventListener("change", async (e) => {
    if (!state.gpuReady || !state.engine) return;
    const seq = ++state.loadSeq;
    const sc = e.target.value;
    cancelScheduledThumbnail();
    setLoading(true, `Compiling screen '${sc}'…`);
    try {
      await yieldPaint();
      if (seq !== state.loadSeq) return;
      compileAndRender({
        source: $("codeEditor").value || state.activeSource,
        screen: sc,
        time: state.time,
        resetCamera: true,
        captureThumb: true,
        seq,
      });
    } finally {
      if (seq === state.loadSeq) setLoading(false);
    }
  });

  $("cameraSelect").addEventListener("change", (e) => {
    if (!state.engine) return;
    const cname = e.target.value;
    state.camera.cameraName = cname;
    state.camera.ortho = false;
    $("orthoBtn").classList.remove("active");
    applyOrbitCamera(state.engine.default_camera(cname));
    scheduleRender({ resetPt: true });
  });

  $("bgModeSelect").addEventListener("change", (e) => {
    state.bgMode = e.target.value;
    scheduleRender({ resetPt: true });
  });

  $("bloomBtn").addEventListener("click", () => {
    state.bloom = !state.bloom;
    $("bloomBtn").classList.toggle("active", state.bloom);
    scheduleRender({ resetPt: true });
  });

  $("aoToggleBtn").addEventListener("click", () => {
    toggleBakedAo();
  });

  $("ptSppSelect").addEventListener("change", (e) => {
    state.ptTargetSpp = Number(e.target.value) || 64;
    scheduleRender({ resetPt: true });
  });

  $("ptBouncesSelect").addEventListener("change", (e) => {
    state.ptBounces = Number(e.target.value) || 6;
    scheduleRender({ resetPt: true });
  });

  $("ptDenoiseCheck").addEventListener("change", (e) => {
    state.ptDenoise = e.target.checked;
    scheduleRender({ resetPt: true });
  });

  // Camera presets & Reset
  $("presetIsoBtn").addEventListener("click", () => {
    state.camera.yaw = 35;
    state.camera.pitch = 24;
    state.camera.ortho = false;
    $("orthoBtn").classList.remove("active");
    scheduleRender({ resetPt: true });
  });
  $("presetFrontBtn").addEventListener("click", () => {
    state.camera.yaw = 0;
    state.camera.pitch = 8;
    scheduleRender({ resetPt: true });
  });
  $("presetTopBtn").addEventListener("click", () => {
    state.camera.yaw = 0;
    state.camera.pitch = 84;
    scheduleRender({ resetPt: true });
  });
  $("orthoBtn").addEventListener("click", () => {
    state.camera.ortho = !state.camera.ortho;
    $("orthoBtn").classList.toggle("active", state.camera.ortho);
    scheduleRender({ resetPt: true });
  });
  $("resetCamBtn").addEventListener("click", () => {
    if (!state.engine) return;
    state.camera.ortho = false;
    $("orthoBtn").classList.remove("active");
    applyOrbitCamera(state.engine.default_camera(state.camera.cameraName));
    scheduleRender({ resetPt: true });
  });

  // Verifier buttons (on-demand)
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
      scheduleRender({ resetPt: true });
    } else {
      start4dPlayback();
    }
  });
  $("timeSlider").addEventListener("input", (e) => {
    stop4dPlayback();
    cancelScheduledThumbnail();
    state.isInteracting = true;
    setAnimationTime(Number(e.target.value));
  });
  $("timeSlider").addEventListener("change", () => {
    state.isInteracting = false;
    scheduleRender({ resetPt: true });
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

  $("exportPngBtn").addEventListener("click", async () => {
    const canvas = $("viewport");
    if (!canvas || !state.meta || !state.engine) return;
    if (state.gpuBusy) {
      await waitGpuDoneSafe(state.engine);
    }
    if (state.renderer === "raster") {
      state.gpuBusy = true;
      try {
        syncCanvasSize(1.0);
        state.engine.render_frame(JSON.stringify(buildFrameParams({ interactive: false })));
        await waitGpuDoneSafe(state.engine);
      } finally {
        state.gpuBusy = false;
      }
    }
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

  // Debounce ResizeObserver cleanly via the coalesced RAF scheduler
  const ro = new ResizeObserver(() => {
    if (state.engine && state.meta) {
      scheduleRender({ resetPt: true });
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

      syncCanvasSize(1.0);
      setGpuStatus("connecting", "Acquiring WebGPU…");
      state.engine = await StudioEngine.create($("viewport"));
      if (typeof state.engine.ao_rays === "function") {
        state.aoRays = Number(state.engine.ao_rays()) || 0;
        syncAoButtonUi();
      }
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
