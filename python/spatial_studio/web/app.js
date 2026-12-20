import { GlbOrbitViewer } from "/static/gl_viewer.js";

const $ = (id) => document.getElementById(id);

const state = {
  sessionId: "default",
  ws: null,
  reconnectTimer: null,
  mode: "lit",
  camera: {
    eye: [2.5, 1.8, 2.5],
    target: [0, 0.5, 0],
    fov: 45,
    ortho: false,
    span: 2.0,
    time: 0,
    duration: 6,
    fps: 24,
    bounds_min: [-1, -1, -1],
    bounds_max: [1, 1, 1],
    cuts_min: [-1e6, -1e6, -1e6],
    cuts_max: [1e6, 1e6, 1e6],
  },
  cutsUi: {
    "+x": { enabled: false, value: 0 },
    "-x": { enabled: false, value: 0 },
    "+y": { enabled: false, value: 0 },
    "-y": { enabled: false, value: 0 },
    "+z": { enabled: false, value: 0 },
    "-z": { enabled: false, value: 0 },
  },
  tree: [],
  selectedPath: null,
  geometryRevision: -1,
  loadedGlbRevision: -1,
  editorDirty: false,
  playing4d: false,
  play4dRaf: null,
  play4dLastTs: 0,
  glViewer: null,
  drag: {
    active: false,
    mode: "orbit",
    startX: 0,
    startY: 0,
    lastX: 0,
    lastY: 0,
    moved: false,
    pendingSend: false,
  },
};

// ---- Helpers ----

function setLoading(show, text = "Rendering…") {
  const el = $("loadingOverlay");
  $("loadingText").textContent = text;
  el.classList.toggle("hidden", !show);
}

function showError(msg) {
  const b = $("errorBanner");
  if (!msg) {
    b.classList.add("hidden");
    b.textContent = "";
  } else {
    b.textContent = msg;
    b.classList.remove("hidden");
  }
}

function setWsStatus(kind, label) {
  const badge = $("wsBadge");
  badge.className = `status-pill status-${kind}`;
  $("wsBadgeText").textContent = label;
}

function sendWs(payload) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(payload));
    return true;
  }
  return false;
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt}`);
  }
  return res.json();
}

// ---- Editor Line Numbers & Keybindings ----

function syncLineNumbers() {
  const ed = $("codeEditor");
  const lines = ed.value.split("\n").length;
  let out = "";
  for (let i = 1; i <= lines; i++) out += i + "\n";
  $("lineNumbers").textContent = out;
}

function updateCursorReadout() {
  const ed = $("codeEditor");
  const pos = ed.selectionStart || 0;
  const before = ed.value.slice(0, pos);
  const parts = before.split("\n");
  $("editorCursor").textContent = `Ln ${parts.length}, Col ${parts[parts.length - 1].length + 1}`;
}

function initEditor() {
  const ed = $("codeEditor");
  const ln = $("lineNumbers");
  ed.addEventListener("input", () => {
    state.editorDirty = true;
    syncLineNumbers();
    updateCursorReadout();
  });
  ed.addEventListener("scroll", () => {
    ln.scrollTop = ed.scrollTop;
  });
  ed.addEventListener("keyup", updateCursorReadout);
  ed.addEventListener("click", updateCursorReadout);
  ed.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      triggerBuild();
      return;
    }
    if (e.key === "Tab") {
      e.preventDefault();
      const s = ed.selectionStart;
      const end = ed.selectionEnd;
      ed.value = ed.value.slice(0, s) + "  " + ed.value.slice(end);
      ed.selectionStart = ed.selectionEnd = s + 2;
      syncLineNumbers();
    }
  });
  $("buildBtn").addEventListener("click", triggerBuild);
}

function triggerBuild() {
  const code = $("codeEditor").value;
  if (!code.trim()) return;
  showError("");
  setLoading(true, "Compiling & rendering…");
  state.editorDirty = false;
  if (!sendWs({ type: "build", code })) {
    apiJson(`/api/sessions/${encodeURIComponent(state.sessionId)}/build`, {
      method: "POST",
      body: JSON.stringify({ code, render: true }),
    })
      .then((res) => {
        setLoading(false);
        if (!res.ok) showError(res.text);
        else {
          if (res.state) applyState(res.state);
          if (res.frame) applyFrame(res.frame);
        }
      })
      .catch((err) => {
        setLoading(false);
        showError(String(err));
      });
  }
}

// ---- Left Tabs ----

function initLeftTabs() {
  document.querySelectorAll("[data-left-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.leftTab;
      document.querySelectorAll("[data-left-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      $("leftTabCode").classList.toggle("active", target === "code");
      $("leftTabActivity").classList.toggle("active", target === "activity");
    });
  });
}

// ---- Bidirectional Section Cuts ----

const CUT_KEYS = ["+x", "-x", "+y", "-y", "+z", "-z"];

function buildCutsUi() {
  const container = $("cutsContainer");
  container.innerHTML = "";
  for (const key of CUT_KEYS) {
    const row = document.createElement("div");
    row.className = "cut-row";
    row.innerHTML = `
      <label class="cut-toggle">
        <input type="checkbox" data-cut-check="${key}" />
        <span>${key.toUpperCase()}</span>
      </label>
      <input class="cut-slider" type="range" step="0.01" min="-2" max="2" value="0" data-cut-range="${key}" disabled />
      <span class="cut-val" data-cut-val="${key}">off</span>
    `;
    container.appendChild(row);

    const chk = row.querySelector(`[data-cut-check="${key}"]`);
    const rng = row.querySelector(`[data-cut-range="${key}"]`);
    const valEl = row.querySelector(`[data-cut-val="${key}"]`);

    chk.addEventListener("change", () => {
      state.cutsUi[key].enabled = chk.checked;
      rng.disabled = !chk.checked;
      valEl.textContent = chk.checked ? Number(rng.value).toFixed(2) : "off";
      pushCuts(false);
    });
    rng.addEventListener("input", () => {
      state.cutsUi[key].value = parseFloat(rng.value);
      valEl.textContent = state.cutsUi[key].value.toFixed(2);
      pushCuts(true);
    });
    rng.addEventListener("change", () => {
      state.cutsUi[key].value = parseFloat(rng.value);
      pushCuts(false);
    });
  }

  $("resetCutsBtn").addEventListener("click", () => {
    for (const key of CUT_KEYS) {
      state.cutsUi[key].enabled = false;
      const chk = container.querySelector(`[data-cut-check="${key}"]`);
      const rng = container.querySelector(`[data-cut-range="${key}"]`);
      const valEl = container.querySelector(`[data-cut-val="${key}"]`);
      if (chk) chk.checked = false;
      if (rng) rng.disabled = true;
      if (valEl) valEl.textContent = "off";
    }
    pushCuts(false);
  });
}

function updateCutBounds(bmin, bmax) {
  if (!bmin || !bmax) return;
  const container = $("cutsContainer");
  const axes = { x: 0, y: 1, z: 2 };
  for (const key of CUT_KEYS) {
    const ax = axes[key[1]];
    const lo = Number(bmin[ax]);
    const hi = Number(bmax[ax]);
    const pad = Math.max(0.1, (hi - lo) * 0.1);
    const rng = container.querySelector(`[data-cut-range="${key}"]`);
    if (!rng) continue;
    rng.min = (lo - pad).toFixed(3);
    rng.max = (hi + pad).toFixed(3);
    rng.step = Math.max(0.005, (hi - lo) / 160).toFixed(4);
    if (!state.cutsUi[key].enabled) {
      const mid = (lo + hi) * 0.5;
      rng.value = mid.toFixed(3);
      state.cutsUi[key].value = mid;
    }
  }
}

function getCutVectors() {
  const cmin = [-1e6, -1e6, -1e6];
  const cmax = [1e6, 1e6, 1e6];
  const map = { x: 0, y: 1, z: 2 };
  for (const key of CUT_KEYS) {
    const cfg = state.cutsUi[key];
    if (!cfg.enabled) continue;
    const ax = map[key[1]];
    if (key[0] === "+") cmax[ax] = cfg.value;
    else cmin[ax] = cfg.value;
  }
  return { cmin, cmax };
}

function pushCuts(interactive) {
  const { cmin, cmax } = getCutVectors();
  if (state.glViewer) state.glViewer.setCuts(cmin, cmax);
  if (state.mode !== "webgl") {
    sendWs({
      type: "cuts",
      cuts: cmax,
      cuts_min: cmin,
      interactive,
    });
  }
}

// ---- Hybrid Viewport (WebGPU Server + WebGL2 Client) ----

async function ensureGlbLoaded() {
  if (!state.glViewer) {
    state.glViewer = new GlbOrbitViewer($("glCanvas"), {
      onCameraChange: (cam) => {
        state.camera.eye = cam.eye;
        state.camera.target = cam.target;
        state.camera.fov = cam.fov;
        state.camera.ortho = cam.ortho;
        state.camera.span = cam.span;
      },
      onFps: (fps) => {
        if (state.mode === "webgl") {
          $("hudTiming").textContent = `${fps} FPS (local WebGL2)`;
        }
      },
    });
  }
  if (state.loadedGlbRevision !== state.geometryRevision) {
    setLoading(true, "Loading .glb into WebGL2…");
    try {
      const res = await fetch(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/export/glb?rev=${state.geometryRevision}`
      );
      if (!res.ok) throw new Error(`GLB fetch failed (${res.status})`);
      const buf = await res.arrayBuffer();
      await state.glViewer.loadGlb(buf);
      state.loadedGlbRevision = state.geometryRevision;
    } finally {
      setLoading(false);
    }
  }
  const { cmin, cmax } = getCutVectors();
  state.glViewer.setCamera(state.camera);
  state.glViewer.setCuts(cmin, cmax);
}

async function setViewportMode(nextMode) {
  const prevMode = state.mode;
  state.mode = nextMode;

  document.querySelectorAll("#modeButtons .mode-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === nextMode);
  });
  $("ptControls").classList.toggle("hidden", nextMode !== "pathtrace");

  if (nextMode === "webgl") {
    $("serverFrame").classList.add("hidden");
    $("glCanvas").classList.remove("hidden");
    $("pickMarker").classList.add("hidden");
    $("hudBackend").textContent = "WebGL2 · 60 FPS Orbit";
    try {
      await ensureGlbLoaded();
      state.glViewer.start();
    } catch (err) {
      showError(`WebGL2 load error: ${err}`);
      await setViewportMode("lit");
    }
    return;
  }

  // Switching back from WebGL2 to WebGPU: sync camera pose first!
  if (prevMode === "webgl" && state.glViewer) {
    state.glViewer.stop();
    const cam = state.glViewer.getCamera();
    state.camera.eye = cam.eye;
    state.camera.target = cam.target;
    state.camera.fov = cam.fov;
    state.camera.ortho = cam.ortho;
    sendWs({
      type: "camera",
      eye: cam.eye,
      target: cam.target,
      fov: cam.fov,
      ortho: cam.ortho,
      interactive: false,
    });
  }

  $("glCanvas").classList.add("hidden");
  $("serverFrame").classList.remove("hidden");

  if (nextMode === "pathtrace") {
    const spp = parseInt($("sppSelect").value, 10) || 16;
    setLoading(true, `Path tracing (${spp} spp)…`);
    sendWs({ type: "mode", mode: "pathtrace", spp, bounces: 5, width: 512, height: 512 });
  } else {
    setLoading(true, `Switching to ${nextMode}…`);
    sendWs({ type: "mode", mode: nextMode });
  }
}

// ---- Server-Rendered Interactive Orbit / Pan / Zoom / Pick ----

function orbitServerCamera(dx, dy) {
  const eye = state.camera.eye || [2, 1.5, 2];
  const tgt = state.camera.target || [0, 0.5, 0];
  const off = [eye[0] - tgt[0], eye[1] - tgt[1], eye[2] - tgt[2]];
  const r = Math.hypot(off[0], off[1], off[2]) || 1;
  const theta = Math.atan2(off[0], off[2]) - dx * 0.008;
  const phi = Math.max(-1.48, Math.min(1.48, Math.asin(Math.max(-0.999, Math.min(0.999, off[1] / r))) + dy * 0.008));
  state.camera.eye = [
    tgt[0] + r * Math.cos(phi) * Math.sin(theta),
    tgt[1] + r * Math.sin(phi),
    tgt[2] + r * Math.cos(phi) * Math.cos(theta),
  ];
}

function panServerCamera(dx, dy) {
  const eye = state.camera.eye || [2, 1.5, 2];
  const tgt = state.camera.target || [0, 0.5, 0];
  const off = [eye[0] - tgt[0], eye[1] - tgt[1], eye[2] - tgt[2]];
  const dist = Math.hypot(off[0], off[1], off[2]) || 1;
  const z = [off[0] / dist, off[1] / dist, off[2] / dist];
  const rx = z[2], ry = 0, rz = -z[0];
  const rl = Math.hypot(rx, ry, rz) || 1;
  const right = [rx / rl, ry / rl, rz / rl];
  const camUp = [
    z[1] * right[2] - z[2] * right[1],
    z[2] * right[0] - z[0] * right[2],
    z[0] * right[1] - z[1] * right[0],
  ];
  const speed = dist * 0.002;
  for (let i = 0; i < 3; i++) {
    const d = (-dx * right[i] + dy * camUp[i]) * speed;
    state.camera.eye[i] += d;
    state.camera.target[i] += d;
  }
}

function scheduleServerCameraPush(interactive) {
  if (interactive) {
    if (state.drag.pendingSend) return;
    state.drag.pendingSend = true;
    requestAnimationFrame(() => {
      state.drag.pendingSend = false;
      sendWs({
        type: "camera",
        eye: state.camera.eye,
        target: state.camera.target,
        fov: state.camera.fov || 45,
        ortho: Boolean(state.camera.ortho),
        interactive: true,
        quality: 80,
      });
    });
  } else {
    sendWs({
      type: "camera",
      eye: state.camera.eye,
      target: state.camera.target,
      fov: state.camera.fov || 45,
      ortho: Boolean(state.camera.ortho),
      interactive: false,
    });
  }
}

function initServerViewportInteraction() {
  const img = $("serverFrame");
  const stage = $("viewportStage");

  stage.addEventListener("contextmenu", (e) => e.preventDefault());

  img.addEventListener("pointerdown", (e) => {
    if (state.mode === "webgl") return;
    img.setPointerCapture(e.pointerId);
    state.drag.active = true;
    state.drag.mode = e.button === 2 || e.shiftKey ? "pan" : "orbit";
    state.drag.startX = state.drag.lastX = e.clientX;
    state.drag.startY = state.drag.lastY = e.clientY;
    state.drag.moved = false;
  });

  img.addEventListener("pointermove", (e) => {
    if (!state.drag.active || state.mode === "webgl") return;
    const dx = e.clientX - state.drag.lastX;
    const dy = e.clientY - state.drag.lastY;
    state.drag.lastX = e.clientX;
    state.drag.lastY = e.clientY;
    if (Math.hypot(e.clientX - state.drag.startX, e.clientY - state.drag.startY) > 4) {
      state.drag.moved = true;
    }
    if (!state.drag.moved) return;
    if (state.drag.mode === "orbit") orbitServerCamera(dx, dy);
    else panServerCamera(dx, dy);
    scheduleServerCameraPush(true);
  });

  const endDrag = (e) => {
    if (!state.drag.active || state.mode === "webgl") return;
    state.drag.active = false;
    if (state.drag.moved) {
      scheduleServerCameraPush(false);
    } else if (e) {
      // Single click -> exact BVH pixel ray pick!
      const rect = img.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const u = (e.clientX - rect.left) / rect.width;
        const v = (e.clientY - rect.top) / rect.height;
        const px = u * (state.camera.width || img.naturalWidth || 768);
        const py = v * (state.camera.height || img.naturalHeight || 768);
        const stageRect = stage.getBoundingClientRect();
        const marker = $("pickMarker");
        marker.style.left = `${e.clientX - stageRect.left}px`;
        marker.style.top = `${e.clientY - stageRect.top}px`;
        marker.classList.remove("hidden");
        sendWs({ type: "pick", px, py });
      }
    }
  };
  img.addEventListener("pointerup", endDrag);
  img.addEventListener("pointercancel", () => {
    state.drag.active = false;
  });

  stage.addEventListener(
    "wheel",
    (e) => {
      if (state.mode === "webgl") return;
      e.preventDefault();
      const eye = state.camera.eye || [2, 1.5, 2];
      const tgt = state.camera.target || [0, 0.5, 0];
      const off = [eye[0] - tgt[0], eye[1] - tgt[1], eye[2] - tgt[2]];
      const dist = Math.hypot(off[0], off[1], off[2]) || 1;
      const factor = Math.exp(e.deltaY * 0.0012);
      const nextDist = Math.max(0.05, Math.min(250, dist * factor));
      const scale = nextDist / dist;
      state.camera.eye = [tgt[0] + off[0] * scale, tgt[1] + off[1] * scale, tgt[2] + off[2] * scale];
      scheduleServerCameraPush(false);
    },
    { passive: false }
  );
}

// ---- Applying Server State & Frames ----

function applyFrame(msg) {
  setLoading(false);
  if (msg.geometry_revision !== undefined) {
    state.geometryRevision = msg.geometry_revision;
  }
  if (msg.camera) {
    Object.assign(state.camera, msg.camera);
    $("orthoBtn").classList.toggle("active", Boolean(state.camera.ortho));
    updateTimelineFromCamera();
  }
  if (msg.stats) {
    updateMetrics(msg.stats);
  }
  if (msg.data) {
    const mime = msg.format === "jpeg" || msg.format === "jpg" ? "image/jpeg" : "image/png";
    $("serverFrame").src = `data:${mime};base64,${msg.data}`;
  }
  if (state.mode !== "webgl") {
    $("hudBackend").textContent = `WebGPU · ${msg.mode || state.mode} (${msg.format || "png"})`;
    const gpuMs = msg.stats && msg.stats.gpu_ms !== undefined ? `${Number(msg.stats.gpu_ms).toFixed(1)} ms` : "—";
    $("hudTiming").textContent = gpuMs;
  } else if (state.loadedGlbRevision !== state.geometryRevision) {
    // Live agent edited the scene while user was in WebGL2 mode -> refresh GLB seamlessly
    ensureGlbLoaded().catch(() => {});
  }
}

function updateMetrics(stats) {
  if (!stats) return;
  if (stats.screen) $("screenNameBadge").textContent = stats.screen;
  if (stats.parts !== undefined) $("mParts").textContent = Number(stats.parts).toLocaleString();
  if (stats.triangles !== undefined) $("mTris").textContent = Number(stats.triangles).toLocaleString();
  if (stats.compile_ms !== undefined) $("mCompile").textContent = `${Number(stats.compile_ms).toFixed(1)} ms`;
  if (stats.gpu_ms !== undefined || stats.mesh_cache_hits !== undefined) {
    const gpu = stats.gpu_ms !== undefined ? `${Number(stats.gpu_ms).toFixed(1)}ms` : "—";
    const hits = stats.mesh_cache_hits ?? 0;
    const total = hits + (stats.mesh_cache_misses ?? 0);
    $("mGpu").textContent = `${gpu} · ${hits}/${total}`;
  }
}

function applyState(snap) {
  if (!snap) return;
  state.geometryRevision = snap.geometry_revision ?? state.geometryRevision;
  if (snap.camera) {
    Object.assign(state.camera, snap.camera);
    updateCutBounds(snap.camera.bounds_min, snap.camera.bounds_max);
    updateTimelineFromCamera();
  }
  if (snap.stats) updateMetrics(snap.stats);
  if (snap.screen) $("screenNameBadge").textContent = snap.screen;

  // Update code editor unless user is actively typing unsaved edits
  if (snap.source !== undefined && !state.editorDirty) {
    const ed = $("codeEditor");
    if (ed.value !== snap.source) {
      ed.value = snap.source;
      syncLineNumbers();
    }
  }

  state.tree = snap.tree || [];
  renderSceneTree();

  if (snap.events) renderActivityFeed(snap.events);
  if (snap.replay) updateReplayUi(snap.replay);
}

// ---- Scene Hierarchy Tree ----

function renderSceneTree() {
  const q = ($("treeSearch").value || "").trim().toLowerCase();
  const container = $("sceneTree");
  const rows = state.tree.filter((item) => {
    if (!q) return true;
    return item.path.toLowerCase().includes(q) || (item.material || "").toLowerCase().includes(q);
  });
  $("treeCount").textContent = `${rows.length}/${state.tree.length}`;

  const frag = document.createDocumentFragment();
  const cap = Math.min(rows.length, 400);
  for (let i = 0; i < cap; i++) {
    const item = rows[i];
    const div = document.createElement("div");
    div.className = "tree-row" + (item.path === state.selectedPath ? " selected" : "");
    div.title = `${item.path}\nClick: measure · Double-click: focus camera`;
    div.innerHTML = `
      <span class="tree-path">${escapeHtml(item.path)}</span>
      <span class="tree-meta">${escapeHtml(item.material)} · ${item.triangles}t</span>
    `;
    div.addEventListener("click", () => {
      state.selectedPath = item.path;
      renderSceneTree();
      sendWs({ type: "measure", path: item.path });
    });
    div.addEventListener("dblclick", () => {
      state.selectedPath = item.path;
      sendWs({ type: "focus", path: item.path });
    });
    frag.appendChild(div);
  }
  container.innerHTML = "";
  container.appendChild(frag);
}

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// ---- Activity Feed & Replay Controls ----

function renderActivityFeed(events) {
  $("eventCountBadge").textContent = String(events.length);
  const feed = $("activityFeed");
  if (!events.length) return;
  feed.innerHTML = "";
  for (let i = events.length - 1; i >= 0; i--) {
    feed.appendChild(makeEventCard(events[i]));
  }
}

function prependEvent(evt) {
  const feed = $("activityFeed");
  const hint = feed.querySelector(".empty-hint");
  if (hint) hint.remove();
  feed.prepend(makeEventCard(evt));
  const cur = parseInt($("eventCountBadge").textContent || "0", 10);
  $("eventCountBadge").textContent = String(cur + 1);
}

function makeEventCard(evt) {
  const card = document.createElement("div");
  card.className = "event-card" + (evt.ok ? "" : " event-err");
  const ts = new Date((evt.timestamp || Date.now() / 1000) * 1000).toLocaleTimeString();
  card.innerHTML = `
    <div class="event-top">
      <span class="origin-tag origin-${escapeHtml(evt.origin || "ui")}">${escapeHtml(evt.origin || "ui")}</span>
      <span class="event-tool">${escapeHtml(evt.tool)}</span>
      <span class="event-time">${ts}</span>
    </div>
    <div class="event-args">${escapeHtml(evt.args_summary || "")}</div>
    <div class="event-text">${escapeHtml((evt.text || "").slice(0, 220))}</div>
  `;
  return card;
}

function updateReplayUi(replay) {
  if (!replay) return;
  const txt = replay.total
    ? `${replay.source || "replay"} · ${replay.cursor}/${replay.total}`
    : "No replay loaded";
  $("replayStatusText").textContent = txt;
  $("replayPlayBtn").textContent = replay.playing ? "⏸ Pause" : "▶ Play";
  $("replayPlayBtn").dataset.playing = replay.playing ? "1" : "0";
}

function initReplayControls() {
  $("replayFileInput").addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const text = await file.text();
    const res = await apiJson(`/api/sessions/${encodeURIComponent(state.sessionId)}/replay/load`, {
      method: "POST",
      body: JSON.stringify({ jsonl: text, name: file.name }),
    });
    updateReplayUi(res.replay);
  });

  $("replayStepBtn").addEventListener("click", async () => {
    const res = await apiJson(`/api/sessions/${encodeURIComponent(state.sessionId)}/replay/step`, {
      method: "POST",
      body: JSON.stringify({ count: 1 }),
    });
    updateReplayUi(res.replay);
  });

  $("replayPlayBtn").addEventListener("click", async () => {
    const playing = $("replayPlayBtn").dataset.playing === "1";
    const endpoint = playing ? "stop" : "play";
    const delay_ms = parseInt($("replayDelayInput").value, 10) || 400;
    const res = await apiJson(`/api/sessions/${encodeURIComponent(state.sessionId)}/replay/${endpoint}`, {
      method: "POST",
      body: playing ? undefined : JSON.stringify({ delay_ms }),
    });
    updateReplayUi(res.replay);
  });

  $("replayResetBtn").addEventListener("click", async () => {
    const res = await apiJson(`/api/sessions/${encodeURIComponent(state.sessionId)}/replay/reset`, {
      method: "POST",
    });
    updateReplayUi(res.replay);
  });
}

// ---- 4D Timeline ----

function updateTimelineFromCamera() {
  const dur = Math.max(0.1, Number(state.camera.duration || 6.0));
  const t = Number(state.camera.time || 0.0);
  const slider = $("timeSlider");
  slider.max = dur.toFixed(2);
  slider.value = t.toFixed(2);
  $("timeReadout").textContent = `t = ${t.toFixed(2)}s / ${dur.toFixed(2)}s`;
}

function initTimeline() {
  const slider = $("timeSlider");
  slider.addEventListener("input", () => {
    const t = parseFloat(slider.value);
    state.camera.time = t;
    $("timeReadout").textContent = `t = ${t.toFixed(2)}s / ${Number(state.camera.duration || 6).toFixed(2)}s`;
    sendWs({ type: "time", time: t, interactive: true });
  });
  slider.addEventListener("change", () => {
    sendWs({ type: "time", time: parseFloat(slider.value), interactive: false });
  });

  $("play4dBtn").addEventListener("click", () => {
    state.playing4d = !state.playing4d;
    $("play4dBtn").textContent = state.playing4d ? "⏸ 4D" : "▶ 4D";
    if (state.playing4d) {
      state.play4dLastTs = performance.now();
      let accum = 0;
      const step = (now) => {
        if (!state.playing4d) return;
        const dt = (now - state.play4dLastTs) / 1000;
        state.play4dLastTs = now;
        accum += dt;
        // Stream at ~8 Hz over WS to keep server CPU/GPU responsive
        if (accum >= 0.125) {
          const dur = Math.max(0.1, Number(state.camera.duration || 6));
          let nextT = Number(state.camera.time || 0) + accum;
          accum = 0;
          if (nextT > dur) {
            if ($("loop4dCheck").checked) nextT = nextT % dur;
            else {
              nextT = dur;
              state.playing4d = false;
              $("play4dBtn").textContent = "▶ 4D";
            }
          }
          state.camera.time = nextT;
          updateTimelineFromCamera();
          sendWs({ type: "time", time: nextT, interactive: state.playing4d });
        }
        state.play4dRaf = requestAnimationFrame(step);
      };
      state.play4dRaf = requestAnimationFrame(step);
    } else if (state.play4dRaf) {
      cancelAnimationFrame(state.play4dRaf);
      sendWs({ type: "time", time: Number(state.camera.time || 0), interactive: false });
    }
  });
}

// ---- WebSocket Connection ----

function connectWs(sid) {
  if (state.ws) {
    state.ws.onclose = null;
    state.ws.close();
  }
  clearTimeout(state.reconnectTimer);
  state.sessionId = sid;
  state.loadedGlbRevision = -1;
  state.editorDirty = false;
  setWsStatus("connecting", "Connecting");

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/${encodeURIComponent(sid)}`);
  state.ws = ws;

  ws.onopen = () => {
    setWsStatus("ok", `Live · ${sid}`);
  };
  ws.onclose = () => {
    setWsStatus("err", "Disconnected");
    state.reconnectTimer = setTimeout(() => connectWs(state.sessionId), 1500);
  };
  ws.onerror = () => {
    setWsStatus("err", "WS Error");
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "state") {
      applyState(msg.state);
    } else if (msg.type === "frame") {
      applyFrame(msg);
    } else if (msg.type === "tool_event") {
      prependEvent(msg.event);
    } else if (msg.type === "pick") {
      $("inspectorOutput").textContent = msg.text;
    } else if (msg.type === "measure") {
      $("inspectorOutput").textContent = msg.text;
    } else if (msg.type === "replay_status") {
      updateReplayUi(msg.replay);
    } else if (msg.type === "error") {
      setLoading(false);
      showError(`[${msg.context || "error"}] ${msg.message}`);
    }
  };
}

// ---- Topbar, Modes, Presets, Exports ----

async function refreshLists() {
  const [exData, sessData] = await Promise.all([apiJson("/api/examples"), apiJson("/api/sessions")]);

  const exSel = $("exampleSelect");
  exSel.innerHTML = "";
  for (const ex of exData.examples || []) {
    const opt = document.createElement("option");
    opt.value = ex.name;
    opt.textContent = ex.stem;
    opt.title = ex.description || ex.name;
    exSel.appendChild(opt);
  }

  const sessSel = $("sessionSelect");
  sessSel.innerHTML = "";
  const sessions = sessData.sessions || [];
  if (!sessions.some((s) => s.session_id === state.sessionId)) {
    sessions.unshift({ session_id: state.sessionId });
  }
  for (const s of sessions) {
    const opt = document.createElement("option");
    opt.value = s.session_id;
    opt.textContent = s.session_id;
    if (s.session_id === state.sessionId) opt.selected = true;
    sessSel.appendChild(opt);
  }
}

function initToolbarAndControls() {
  document.querySelectorAll("#modeButtons .mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setViewportMode(btn.dataset.mode));
  });
  $("sppSelect").addEventListener("change", () => {
    if (state.mode === "pathtrace") setViewportMode("pathtrace");
  });

  $("presetIsoBtn").addEventListener("click", () => {
    if (state.mode === "webgl") setViewportMode("lit");
    sendWs({ type: "camera", az: 35, el: 22, ortho: false, interactive: false });
  });
  $("presetFrontBtn").addEventListener("click", () => {
    if (state.mode === "webgl") setViewportMode("lit");
    sendWs({ type: "camera", az: 0, el: 8, ortho: false, interactive: false });
  });
  $("presetTopBtn").addEventListener("click", () => {
    if (state.mode === "webgl") setViewportMode("lit");
    sendWs({ type: "camera", az: 0, el: 85, ortho: true, interactive: false });
  });
  $("orthoBtn").addEventListener("click", () => {
    const next = !state.camera.ortho;
    state.camera.ortho = next;
    $("orthoBtn").classList.toggle("active", next);
    if (state.mode === "webgl" && state.glViewer) {
      state.glViewer.setCamera(state.camera);
    } else {
      sendWs({
        type: "camera",
        eye: state.camera.eye,
        target: state.camera.target,
        fov: state.camera.fov || 45,
        ortho: next,
        interactive: false,
      });
    }
  });

  $("loadExampleBtn").addEventListener("click", async () => {
    const name = $("exampleSelect").value;
    if (!name) return;
    showError("");
    state.editorDirty = false;
    setLoading(true, `Loading ${name}…`);
    try {
      const res = await apiJson(`/api/sessions/${encodeURIComponent(state.sessionId)}/load_example`, {
        method: "POST",
        body: JSON.stringify({ name }),
      });
      if (!res.ok) showError(res.text);
    } catch (err) {
      setLoading(false);
      showError(String(err));
    }
  });

  $("sessionSelect").addEventListener("change", () => {
    connectWs($("sessionSelect").value);
  });

  $("newSessionBtn").addEventListener("click", async () => {
    const name = prompt("New session ID (e.g. agent-2):", `s${Date.now().toString().slice(-4)}`);
    if (!name) return;
    await apiJson("/api/sessions", {
      method: "POST",
      body: JSON.stringify({ session_id: name.trim() }),
    });
    await refreshLists();
    $("sessionSelect").value = name.trim();
    connectWs(name.trim());
  });

  $("copyMcpBtn").addEventListener("click", async () => {
    const url = `${location.origin}/api/sessions/${encodeURIComponent(state.sessionId)}/mcp`;
    try {
      await navigator.clipboard.writeText(url);
      $("copyMcpBtn").textContent = "Copied MCP URL ✓";
      setTimeout(() => ($("copyMcpBtn").textContent = "MCP Endpoint"), 1600);
    } catch {
      prompt("Live HTTP JSON-RPC MCP endpoint:", url);
    }
  });

  $("treeSearch").addEventListener("input", renderSceneTree);
  $("measureRootBtn").addEventListener("click", () => sendWs({ type: "measure", path: "" }));

  document.querySelectorAll("[data-export]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const fmt = btn.dataset.export;
      const url = `/api/sessions/${encodeURIComponent(state.sessionId)}/export/${encodeURIComponent(fmt)}`;
      const a = document.createElement("a");
      a.href = url;
      a.download = `${state.sessionId}.${fmt === "replay" ? "replay.jsonl" : fmt}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
    });
  });
}

// ---- Boot ----

async function main() {
  initEditor();
  initLeftTabs();
  buildCutsUi();
  initServerViewportInteraction();
  initReplayControls();
  initTimeline();
  initToolbarAndControls();

  await refreshLists();
  const params = new URLSearchParams(location.search);
  const initialSid = params.get("session") || "default";
  connectWs(initialSid);
}

main().catch((err) => showError(String(err)));
