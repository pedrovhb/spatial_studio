/**
 * Lightweight zero-dependency client-WebGPU ES module SDK for per-example custom HTML pages.
 *
 * Wraps `/static/wasm/studio_wasm.js` (`StudioEngine`, `extract_assets`), preloads `.studio`
 * source + relative companion assets from the zero-GPU Spatial Studio server, wires responsive
 * physical-pixel ResizeObserver + mouse/touch orbit/pan/pinch-zoom/tap-pick controls with
 * coalesced requestAnimationFrame scheduling, GPU in-flight backpressure (`wait_gpu_done`),
 * adaptive interactive resolution scaling, and non-blocking `yieldPaint()` scene compilation.
 */

import init, { StudioEngine, extract_assets } from "/static/wasm/studio_wasm.js";

let _wasmReadyPromise = null;

export const yieldPaint = () =>
  new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));

export function ensureWasmInit() {
  if (!_wasmReadyPromise) {
    _wasmReadyPromise = init();
  }
  return _wasmReadyPromise;
}

export function encodePathSegments(path) {
  return String(path)
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
}

export function getContext() {
  const params = new URLSearchParams(window.location.search);
  return {
    resource: params.get("resource") || "",
    screen: params.get("screen") || null,
    embedded: params.get("embedded") === "1",
  };
}

export function requestParentAction(action, detail = {}) {
  if (window.parent && window.parent !== window) {
    window.parent.postMessage({ source: "spatial-studio-page", action, ...detail }, "*");
  }
}

export async function fetchSceneSource(resourceId) {
  const res = await fetch(`/api/resources/source/${encodePathSegments(resourceId)}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch scene '${resourceId}' (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function preloadSceneAssets(engine, resourceId, source) {
  const paths = extract_assets(source) || [];
  engine.clear_assets();
  const missing = [];
  if (paths.length === 0) return { loaded: 0, missing };

  await Promise.all(
    paths.map(async (relPath) => {
      try {
        const url = `/api/resources/asset/${encodePathSegments(resourceId)}?path=${encodeURIComponent(relPath)}`;
        const resp = await fetch(url);
        if (!resp.ok) {
          missing.push(`${relPath} (${resp.status})`);
          return;
        }
        const buf = await resp.arrayBuffer();
        engine.set_asset(relPath, new Uint8Array(buf));
      } catch (err) {
        missing.push(`${relPath} (${err.message || err})`);
      }
    }),
  );
  return { loaded: paths.length - missing.length, missing };
}

function _clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function _triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function _waitGpuDoneSafe(engine, timeoutMs = 2000) {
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

/**
 * Initialize a client-WebGPU Spatial Studio interactive page bound to `canvas`.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {object} [options]
 * @param {string} [options.resourceId] - `.studio` resource ID (defaults to `?resource=...`)
 * @param {string|null} [options.screen] - initial screen name
 * @param {number} [options.time] - initial animation timestamp in seconds
 * @param {string} [options.pass] - initial pass (`lit`, `clay`, `albedo`, `normal`, etc.)
 * @param {string} [options.bgMode] - initial background mode (`scene`, `dark`, `studio`, `light`, `hdri`)
 * @param {boolean} [options.bloom] - initial bloom toggle (default `true`)
 * @param {function} [options.onFrame] - callback `({ renderMs, renderScale, interactive, camera, state })`
 * @param {function} [options.onPathtrace] - callback `({ accumulated_spp, target_spp, done, step_ms })`
 * @param {function} [options.onPick] - callback `(pickResult)`
 */
export async function createStudioPage(canvas, options = {}) {
  if (!canvas) {
    throw new Error("createStudioPage requires a valid <canvas> element.");
  }
  if (!navigator.gpu) {
    throw new Error(
      "WebGPU is not available in this browser. Enable WebGPU in Chrome 113+, Edge 113+, or Safari 18+.",
    );
  }

  await ensureWasmInit();

  // Ensure valid non-zero initial canvas backing size before WebGPU surface acquisition
  const initRect = canvas.getBoundingClientRect();
  const initDpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round((initRect.width || 640) * initDpr));
  canvas.height = Math.max(1, Math.round((initRect.height || 480) * initDpr));
  canvas.style.touchAction = "none";

  const engine = await StudioEngine.create(canvas);
  const ctx = getContext();
  const resourceId = options.resourceId || ctx.resource;
  if (!resourceId) {
    throw new Error("No resourceId provided and no ?resource= query parameter found.");
  }

  const state = {
    resourceId,
    source: "",
    screen: options.screen ?? ctx.screen ?? null,
    time: Number.isFinite(options.time) ? options.time : 0,
    pass: options.pass || "lit",
    bgMode: options.bgMode || "scene",
    bloom: options.bloom !== undefined ? Boolean(options.bloom) : true,
    pathtracing: false,
    ptTargetSpp: 32,
    ptBounces: 5,
    ptDenoise: true,
    ptAccumDone: false,
    interacting: false,
    wheelTimer: 0,
    disposed: false,

    // Coalesced RAF + GPU backpressure + adaptive resolution
    gpuBusy: false,
    renderDirty: false,
    renderNeedsResetPt: false,
    renderRafId: 0,
    pendingOverrides: null,
    emaGpuMs: 0,
    emaPtMs: 0,
    renderScale: 1.0,
    interactiveScale: 1.0,
    cssWidth: initRect.width || 640,
    cssHeight: initRect.height || 480,
  };

  const camera = {
    yaw: 35,
    pitch: 22,
    distance: 3.0,
    target: [0, 0, 0],
    fov: 45,
    ortho: false,
    cameraName: null,
  };

  let meta = null;

  function applyOrbit(orb) {
    if (!orb) return;
    camera.yaw = Number(orb.yaw ?? 35);
    camera.pitch = _clamp(Number(orb.pitch ?? 22), -89.0, 89.0);
    camera.distance = Math.max(0.05, Number(orb.distance ?? 3.0));
    camera.target = Array.isArray(orb.target) ? orb.target.slice(0, 3) : [0, 0, 0];
    camera.fov = Number(orb.fov ?? 45);
  }

  function seedInteractiveScale(sceneMeta) {
    const tris = Number((sceneMeta && sceneMeta.triangles) || 0);
    state.interactiveScale = tris > 120000 ? 0.7 : 1.0;
  }

  function adaptInteractiveScale(gpuMs) {
    state.emaGpuMs = state.emaGpuMs > 0 ? state.emaGpuMs * 0.7 + gpuMs * 0.3 : gpuMs;
    if (state.emaGpuMs > 40) {
      state.interactiveScale = _clamp(Math.min(state.interactiveScale - 0.12, 0.55), 0.5, 1.0);
    } else if (state.emaGpuMs > 20) {
      state.interactiveScale = _clamp(Math.min(state.interactiveScale, 0.75), 0.5, 1.0);
    } else if (state.emaGpuMs < 10) {
      state.interactiveScale = _clamp(state.interactiveScale + 0.08, 0.5, 1.0);
    }
  }

  function syncCanvasSize(scale = 1.0) {
    const rect = canvas.getBoundingClientRect();
    const w = rect.width >= 2 ? rect.width : state.cssWidth;
    const h = rect.height >= 2 ? rect.height : state.cssHeight;
    if (w < 2 || h < 2) return false;
    state.cssWidth = w;
    state.cssHeight = h;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const s = _clamp(scale, 0.5, 1.0);
    const pw = Math.max(1, Math.round(w * dpr * s));
    const ph = Math.max(1, Math.round(h * dpr * s));
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
      engine.resize(pw, ph);
      return true;
    }
    return false;
  }

  function buildParams(extra = {}) {
    return {
      yaw: camera.yaw,
      pitch: camera.pitch,
      distance: camera.distance,
      target: camera.target,
      fov: camera.fov,
      ortho: camera.ortho,
      pass: state.pass,
      bloom: state.bloom,
      bg_mode: state.bgMode,
      interactive: Boolean(state.interacting),
      ...extra,
    };
  }

  function scheduleRender({ resetPt = false, overrides = null } = {}) {
    if (state.disposed) return;
    state.renderDirty = true;
    if (resetPt) {
      state.renderNeedsResetPt = true;
      state.ptAccumDone = false;
    }
    if (overrides && Object.keys(overrides).length > 0) {
      state.pendingOverrides = { ...(state.pendingOverrides || {}), ...overrides };
    }
    if (!state.gpuBusy && !state.renderRafId) {
      state.renderRafId = requestAnimationFrame(flushRenderFrame);
    }
  }

  async function flushRenderFrame() {
    state.renderRafId = 0;
    if (state.disposed || state.gpuBusy) return;

    const wantPtStep = state.pathtracing && !state.interacting && !state.ptAccumDone;
    if (!state.renderDirty && !wantPtStep) return;

    const overrides = state.pendingOverrides || {};
    state.pendingOverrides = null;
    const doResetPt = state.renderNeedsResetPt;
    state.renderNeedsResetPt = false;
    state.renderDirty = false;

    const interactive = Boolean(state.interacting);
    const targetScale = interactive ? state.interactiveScale : 1.0;
    state.renderScale = targetScale;

    state.gpuBusy = true;
    try {
      const resized = syncCanvasSize(targetScale);
      if (doResetPt || resized) {
        engine.reset_pathtrace();
        state.ptAccumDone = false;
      }

      if (state.pathtracing && !interactive) {
        const samplesPerStep = state.emaPtMs > 28 ? 1 : 2;
        const t0 = performance.now();
        const step = engine.pathtrace_step(
          JSON.stringify(
            buildParams({
              interactive: false,
              samples_per_step: samplesPerStep,
              target_spp: state.ptTargetSpp,
              bounces: state.ptBounces,
              denoise: state.ptDenoise,
              ...overrides,
            }),
          ),
        );
        await _waitGpuDoneSafe(engine);
        if (state.disposed) return;
        const gpuMs = performance.now() - t0;
        state.emaPtMs = state.emaPtMs > 0 ? state.emaPtMs * 0.7 + gpuMs * 0.3 : gpuMs;
        state.ptAccumDone = Boolean(step.done);
        if (typeof options.onPathtrace === "function") {
          options.onPathtrace({ ...step, step_ms: gpuMs });
        }
      } else {
        const t0 = performance.now();
        engine.render_frame(JSON.stringify(buildParams({ interactive, ...overrides })));
        await _waitGpuDoneSafe(engine);
        if (state.disposed) return;
        const gpuMs = performance.now() - t0;
        if (interactive) {
          adaptInteractiveScale(gpuMs);
        } else {
          state.emaGpuMs = state.emaGpuMs > 0 ? state.emaGpuMs * 0.7 + gpuMs * 0.3 : gpuMs;
        }
        if (typeof options.onFrame === "function") {
          options.onFrame({ renderMs: gpuMs, renderScale: targetScale, interactive, camera, state });
        }
      }
    } catch (err) {
      if (state.pathtracing && !interactive) {
        state.pathtracing = false;
        state.ptAccumDone = true;
      }
      console.error("StudioPage render error:", err);
    } finally {
      state.gpuBusy = false;
      if (!state.disposed) {
        const morePt = state.pathtracing && !state.interacting && !state.ptAccumDone;
        if ((state.renderDirty || morePt) && !state.renderRafId) {
          state.renderRafId = requestAnimationFrame(flushRenderFrame);
        }
      }
    }
  }

  function render(overrides = {}) {
    scheduleRender({ resetPt: false, overrides });
  }

  function stopPathtrace() {
    state.pathtracing = false;
    state.ptAccumDone = true;
  }

  function startPathtrace(ptOpts = {}) {
    if (ptOpts.target_spp !== undefined) state.ptTargetSpp = Number(ptOpts.target_spp);
    if (ptOpts.bounces !== undefined) state.ptBounces = Number(ptOpts.bounces);
    if (ptOpts.denoise !== undefined) state.ptDenoise = Boolean(ptOpts.denoise);
    state.pathtracing = true;
    state.ptAccumDone = false;
    state.emaPtMs = 0;
    scheduleRender({ resetPt: true });
  }

  function redraw() {
    scheduleRender({ resetPt: true });
  }

  // Load initial scene source & companion assets with non-blocking paint yield
  const sceneDoc = await fetchSceneSource(resourceId);
  state.source = sceneDoc.source;
  const assetInfo = await preloadSceneAssets(engine, resourceId, state.source);
  await yieldPaint();
  meta = engine.compile(state.source, state.screen, state.time);
  state.screen = meta.active_screen;
  seedInteractiveScale(meta);
  applyOrbit(engine.default_camera(null));
  scheduleRender({ resetPt: true });

  // Debounced ResizeObserver synced via coalesced RAF (never renders synchronously)
  const resizeObserver = new ResizeObserver((entries) => {
    if (state.disposed) return;
    const entry = entries[0];
    if (!entry) return;
    const { width, height } = entry.contentRect;
    if (width < 2 || height < 2) return;
    state.cssWidth = width;
    state.cssHeight = height;
    scheduleRender({ resetPt: true });
  });
  resizeObserver.observe(canvas);

  // Unified pointer + multi-touch orbit, pan, pinch-zoom & tap-pick
  const pointers = new Map();
  let downPos = null;
  let downTime = 0;
  let moved = false;
  let dragButton = 0;
  let pinchDist = 0;
  let pinchMid = null;

  function panByPixels(dx, dy) {
    const rect = canvas.getBoundingClientRect();
    const yr = (camera.yaw * Math.PI) / 180;
    const pr = (camera.pitch * Math.PI) / 180;
    const fx = -Math.sin(yr) * Math.cos(pr);
    const fy = -Math.sin(pr);
    const fz = -Math.cos(yr) * Math.cos(pr);
    const rx = Math.cos(yr);
    const rz = -Math.sin(yr);
    const ux = -rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy;
    const scale =
      (2 * camera.distance * Math.tan((camera.fov * Math.PI) / 360)) / Math.max(rect.height, 1);
    camera.target[0] += (-dx * rx + dy * ux) * scale;
    camera.target[1] += dy * uy * scale;
    camera.target[2] += (-dx * rz + dy * uz) * scale;
  }

  function onPointerDown(e) {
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
    state.interacting = true;
  }

  function onPointerMove(e) {
    if (!pointers.has(e.pointerId)) return;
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
        camera.yaw -= dx * 0.42;
        camera.pitch = _clamp(camera.pitch + dy * 0.38, -89.0, 89.0);
      }
      scheduleRender({ resetPt: true });
    } else if (pointers.size === 2) {
      const pts = Array.from(pointers.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const mid = { x: (pts[0].x + pts[1].x) * 0.5, y: (pts[0].y + pts[1].y) * 0.5 };
      if (pinchDist > 4 && dist > 4) {
        const radius = (meta && meta.bounds && meta.bounds.radius) || 1.0;
        camera.distance = _clamp(
          camera.distance * (pinchDist / dist),
          Math.max(0.05, radius * 0.12),
          Math.max(50, radius * 25),
        );
      }
      if (pinchMid) {
        panByPixels(mid.x - pinchMid.x, mid.y - pinchMid.y);
      }
      pinchDist = dist;
      pinchMid = mid;
      scheduleRender({ resetPt: true });
    }
  }

  function onPointerUp(e) {
    const wasSingle = pointers.size === 1;
    pointers.delete(e.pointerId);
    if (pointers.size < 2) {
      pinchDist = 0;
      pinchMid = null;
    }
    if (pointers.size === 0) {
      const elapsed = performance.now() - downTime;
      state.interacting = false;
      if (wasSingle && !moved && elapsed < 360 && dragButton === 0) {
        const rect = canvas.getBoundingClientRect();
        const nx = (e.clientX - rect.left) / Math.max(rect.width, 1);
        const ny = (e.clientY - rect.top) / Math.max(rect.height, 1);
        const pick = engine.pick(nx, ny, JSON.stringify(buildParams({ interactive: false })));
        if (typeof options.onPick === "function") {
          options.onPick(pick);
        }
        if (state.renderScale < 0.999) {
          scheduleRender({ resetPt: false });
        }
      } else {
        // Restore full native resolution + bloom settle frame (or resume PT)
        scheduleRender({ resetPt: true });
      }
    }
  }

  function onWheel(e) {
    e.preventDefault();
    const radius = (meta && meta.bounds && meta.bounds.radius) || 1.0;
    const factor = Math.exp(e.deltaY * 0.0012);
    camera.distance = _clamp(
      camera.distance * factor,
      Math.max(0.05, radius * 0.12),
      Math.max(50, radius * 25),
    );
    state.interacting = true;
    scheduleRender({ resetPt: true });
    if (state.wheelTimer) clearTimeout(state.wheelTimer);
    state.wheelTimer = setTimeout(() => {
      state.wheelTimer = 0;
      state.interacting = false;
      scheduleRender({ resetPt: true });
    }, 140);
  }

  function onContextMenu(e) {
    e.preventDefault();
  }

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerUp);
  canvas.addEventListener("wheel", onWheel, { passive: false });
  canvas.addEventListener("contextmenu", onContextMenu);

  const handle = {
    engine,
    get meta() {
      return meta;
    },
    camera,
    state,
    assetInfo,
    render,
    startPathtrace,
    stopPathtrace,
    setPass(passName) {
      state.pass = passName || "lit";
      redraw();
    },
    setScreen(screenName) {
      state.screen = screenName;
      meta = engine.compile(state.source, state.screen, state.time);
      state.screen = meta.active_screen;
      seedInteractiveScale(meta);
      redraw();
      return meta;
    },
    setAoRays(rays) {
      if (typeof engine.set_ao_rays === "function") {
        engine.set_ao_rays(Number(rays) || 0);
        meta = engine.compile(state.source, state.screen, state.time);
        state.screen = meta.active_screen;
        redraw();
      }
      return meta;
    },
    setCamera(camOverrides = {}) {
      if (camOverrides.yaw !== undefined) camera.yaw = Number(camOverrides.yaw);
      if (camOverrides.pitch !== undefined) camera.pitch = _clamp(Number(camOverrides.pitch), -89.0, 89.0);
      if (camOverrides.distance !== undefined) camera.distance = Math.max(0.05, Number(camOverrides.distance));
      if (Array.isArray(camOverrides.target)) camera.target = camOverrides.target.slice(0, 3);
      if (camOverrides.fov !== undefined) camera.fov = Number(camOverrides.fov);
      if (camOverrides.ortho !== undefined) camera.ortho = Boolean(camOverrides.ortho);
      redraw();
    },
    resetCamera(cameraName = null) {
      camera.ortho = false;
      camera.cameraName = cameraName;
      applyOrbit(engine.default_camera(cameraName));
      redraw();
    },
    setBloom(enabled) {
      state.bloom = Boolean(enabled);
      redraw();
    },
    setBgMode(mode) {
      state.bgMode = mode || "scene";
      redraw();
    },
    setTime(t) {
      state.time = Number(t) || 0;
      const tmeta = engine.set_time(state.time);
      redraw();
      return tmeta;
    },
    async setSource(newSource, screen = null, time = 0) {
      state.source = String(newSource);
      state.time = Number(time) || 0;
      await preloadSceneAssets(engine, resourceId, state.source);
      await yieldPaint();
      meta = engine.compile(state.source, screen ?? state.screen, state.time);
      state.screen = meta.active_screen;
      seedInteractiveScale(meta);
      redraw();
      return meta;
    },
    verify() {
      return engine.verify();
    },
    listParts() {
      return engine.list_parts();
    },
    exportGlb(filename = null) {
      const bytes = engine.export_glb();
      const stem = (sceneDoc.stem || "scene").replace(/[^a-zA-Z0-9._-]/g, "_");
      _triggerDownload(new Blob([bytes], { type: "model/gltf-binary" }), filename || `${stem}.glb`);
      return bytes;
    },
    exportUsda(filename = null) {
      const text = engine.export_usda();
      const stem = (sceneDoc.stem || "scene").replace(/[^a-zA-Z0-9._-]/g, "_");
      _triggerDownload(new Blob([text], { type: "text/plain;charset=utf-8" }), filename || `${stem}.usda`);
      return text;
    },
    async capturePng(filename = null) {
      const stem = (sceneDoc.stem || "scene").replace(/[^a-zA-Z0-9._-]/g, "_");
      if (!state.pathtracing) {
        syncCanvasSize(1.0);
        engine.render_frame(JSON.stringify(buildParams({ interactive: false })));
        await _waitGpuDoneSafe(engine);
      }
      canvas.toBlob((blob) => {
        if (blob) _triggerDownload(blob, filename || `${stem}.png`);
      }, "image/png");
    },
    dispose() {
      state.disposed = true;
      stopPathtrace();
      if (state.renderRafId) {
        cancelAnimationFrame(state.renderRafId);
        state.renderRafId = 0;
      }
      if (state.wheelTimer) {
        clearTimeout(state.wheelTimer);
        state.wheelTimer = 0;
      }
      resizeObserver.disconnect();
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("contextmenu", onContextMenu);
      try {
        engine.free();
      } catch (_) {
        // ignore double free
      }
    },
  };

  return handle;
}
