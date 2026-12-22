// Shared by the studio, custom pages and the inline module in standalone exports.
// Keep the camera angle on the shorter axis so rotation preserves the composition.
export function framedFov(camera, canvas) {
  const aspect = canvas.width / Math.max(1, canvas.height);
  if (aspect >= 1) return camera.fov;
  const half = Math.atan(Math.tan(camera.fov * Math.PI / 360) / aspect);
  return Math.min(150, half * 360 / Math.PI);
}

export function attachOrbit(canvas, camera, {
  radius, enabled = () => true, start, change, end, pick,
}) {
  const controller = new AbortController();
  const { signal } = controller;
  const pointers = new Map();
  let tap = null;
  let panButton = false;
  let wheelTimer = 0;

  function pan(dx, dy, height) {
    const yaw = camera.yaw * Math.PI / 180;
    const pitch = camera.pitch * Math.PI / 180;
    const scale = 2 * camera.distance * Math.tan(framedFov(camera, canvas) * Math.PI / 360) / height;
    camera.target[0] -= (dx * Math.cos(yaw) + dy * Math.sin(pitch) * Math.sin(yaw)) * scale;
    camera.target[1] += dy * Math.cos(pitch) * scale;
    camera.target[2] += (dx * Math.sin(yaw) - dy * Math.sin(pitch) * Math.cos(yaw)) * scale;
  }

  // Keep the point on the camera's target plane under the moving pinch center.
  function zoom(factor, x, y, dx = 0, dy = 0) {
    const rect = canvas.getBoundingClientRect();
    const r = radius();
    const old = camera.distance;
    camera.distance = Math.max(r * 0.02, Math.min(Math.max(50, r * 30), old * factor));
    const correction = old / camera.distance - 1;
    pan(dx - (x - rect.left - rect.width / 2) * correction,
        dy - (y - rect.top - rect.height / 2) * correction, rect.height);
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (!enabled()) return;
    canvas.setPointerCapture(e.pointerId);
    if (!pointers.size) {
      clearTimeout(wheelTimer);
      start?.();
      panButton = e.button === 1 || e.button === 2;
      tap = e.button === 0 ? e : null;
    } else {
      tap = null;
    }
    pointers.set(e.pointerId, e);
  }, { signal });

  canvas.addEventListener("pointermove", (e) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const dx = e.clientX - prev.clientX;
    const dy = e.clientY - prev.clientY;
    if (tap && Math.hypot(dx, dy) <= 5) return;
    tap = null;
    pointers.set(e.pointerId, e);
    if (pointers.size === 1) {
      if (panButton || e.shiftKey) {
        pan(dx, dy, canvas.getBoundingClientRect().height);
      } else {
        camera.yaw -= dx * 0.42;
        camera.pitch = Math.max(-89, Math.min(89, camera.pitch + dy * 0.38));
      }
    } else if (pointers.size === 2) {
      const [a, b] = pointers.values();
      const other = a === e ? b : a;
      const separation = (p) => Math.hypot(p.clientX - other.clientX, p.clientY - other.clientY);
      const before = separation(prev);
      const after = separation(e);
      zoom(before > 4 && after > 4 ? before / after : 1,
           (prev.clientX + other.clientX) / 2, (prev.clientY + other.clientY) / 2, dx / 2, dy / 2);
    } else {
      return;
    }
    change();
  }, { signal });

  function release(e) {
    if (!pointers.delete(e.pointerId) || pointers.size) return;
    const isTap = tap && e.type === "pointerup" && e.timeStamp - tap.timeStamp < 360 &&
      Math.hypot(e.clientX - tap.clientX, e.clientY - tap.clientY) <= 5;
    tap = null;
    end?.();
    if (isTap) pick?.(e.clientX, e.clientY);
  }
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(type, release, { signal });
  }
  canvas.addEventListener("contextmenu", (e) => e.preventDefault(), { signal });
  canvas.addEventListener("wheel", (e) => {
    if (!enabled()) return;
    e.preventDefault();
    if (pointers.size) return;
    start?.();
    zoom(Math.exp(e.deltaY * 0.0012), e.clientX, e.clientY);
    change();
    clearTimeout(wheelTimer);
    wheelTimer = setTimeout(() => end?.(), 140);
  }, { signal, passive: false });

  return () => {
    clearTimeout(wheelTimer);
    controller.abort();
  };
}
