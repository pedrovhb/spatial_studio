/**
 * Lightweight zero-dependency ES module SDK for per-example custom HTML pages.
 *
 * Reads `?session=default&resource=...` from the page URL and provides clean helpers
 * to load resources, switch look-dev screens/passes/cameras, fetch renders/exports,
 * and query Verifier 2.0 reports from the local Spatial Studio server.
 */

export function getContext() {
  const params = new URLSearchParams(window.location.search);
  return {
    session: params.get("session") || "default",
    resource: params.get("resource") || "",
    embedded: params.get("embedded") === "1",
  };
}

async function _postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt}`);
  }
  return res.json();
}

export async function getState({ session } = {}) {
  const sid = session || getContext().session;
  const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/state`);
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return res.json();
}

export async function loadResource(id, { screen = null, session } = {}) {
  const sid = session || getContext().session;
  const payload = { id };
  if (screen) payload.screen = screen;
  return _postJson(`/api/sessions/${encodeURIComponent(sid)}/load_resource`, payload);
}

export async function setView(params = {}, { session } = {}) {
  const sid = session || getContext().session;
  return _postJson(`/api/sessions/${encodeURIComponent(sid)}/view`, params);
}

export async function queryVerify({ tol_mm = null, gap_mm = null, check_internal = false, session } = {}) {
  const sid = session || getContext().session;
  const payload = { verify: true, kind: "verify", check_internal };
  if (tol_mm !== null) payload.tol_mm = tol_mm;
  if (gap_mm !== null) payload.gap_mm = gap_mm;
  return _postJson(`/api/sessions/${encodeURIComponent(sid)}/query`, payload);
}

export function renderUrl({ session, rev } = {}) {
  const sid = session || getContext().session;
  const q = rev !== undefined ? `?rev=${encodeURIComponent(rev)}` : `?t=${Date.now()}`;
  return `/api/sessions/${encodeURIComponent(sid)}/export/png${q}`;
}

export function exportGlbUrl({ session, rev } = {}) {
  const sid = session || getContext().session;
  const q = rev !== undefined ? `?rev=${encodeURIComponent(rev)}` : "";
  return `/api/sessions/${encodeURIComponent(sid)}/export/glb${q}`;
}

export function requestParentAction(action, detail = {}) {
  if (window.parent && window.parent !== window) {
    window.parent.postMessage({ source: "spatial-studio-page", action, ...detail }, "*");
  }
}
