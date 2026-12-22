use crate::Result;
use serde_json::json;
use studio_ir::CompiledWorld;

/// Build a self-contained offline HTML WebGL2 interactive 3D orbit gallery with zero external dependencies.
pub fn build_standalone_html(world: &CompiledWorld, title: &str) -> Result<String> {
    // Pack flattened world-space triangles with per-vertex color/normal/AO for instant browser playback.
    let mut positions: Vec<f32> = Vec::new();
    let mut normals: Vec<f32> = Vec::new();
    let mut colors: Vec<f32> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let center = world.bounds.center();
    let mut radius_sq = 0.0f32;

    for inst in &world.instances {
        let mat = &world.materials[inst.material_id as usize];
        let base_v = (positions.len() / 3) as u32;
        let nmat = inst.matrix.inverse().transpose();
        for v in &inst.mesh.vertices {
            let p = inst.matrix.transform_point3(glam::Vec3::from(v.pos));
            if inst.include_in_bounds {
                radius_sq = radius_sq.max(p.distance_squared(center));
            }
            let n = nmat
                .transform_vector3(glam::Vec3::from(v.normal))
                .normalize_or_zero();
            let ao = v.ao.clamp(0.25, 1.0);
            positions.extend_from_slice(&[p.x, p.y, p.z]);
            normals.extend_from_slice(&[n.x, n.y, n.z]);
            colors.extend_from_slice(&[
                mat.base_color[0] * ao,
                mat.base_color[1] * ao,
                mat.base_color[2] * ao,
            ]);
        }
        for &idx in &inst.mesh.indices {
            indices.push(base_v + idx);
        }
    }

    // Fit the actual vertices at every orbit angle, excluding backdrop geometry.
    let radius = if radius_sq > 0.0 {
        radius_sq.sqrt()
    } else {
        (world.bounds.extent().length() * 0.5).max(0.25)
    };
    let payload = json!({
        "positions": positions,
        "normals": normals,
        "colors": colors,
        "indices": indices,
        "center": [center.x, center.y, center.z],
        "radius": radius,
        "sunDir": world.sky.sun_dir,
        "skyColor": world.sky.color,
        "stats": {
            "screen": world.screen,
            "instances": world.instances.len(),
            "triangles": world.triangle_count,
            "materials": world.materials.len(),
            "time": world.time,
        }
    });
    let json_data = serde_json::to_string(&payload)
        .map_err(|e| crate::ExportError::Export(e.to_string()))?
        .replace('<', "\\u003c");
    let title = title
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let controls = include_str!("../../../python/spatial_studio/web/orbit.js");

    let html = format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover" />
<title>{title} — Spatial Studio Interactive Viewer</title>
<style>
  html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #10141c; font-family: system-ui, -apple-system, sans-serif; color: #e8edf5; }}
  body {{ height: 100dvh; display: flex; flex-direction: column; }}
  canvas {{ display: block; width: 100%; flex: 1; min-height: 0; cursor: grab; touch-action: none; user-select: none; }}
  canvas:active {{ cursor: grabbing; }}
  header, footer {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 13px; padding: 8px max(12px,env(safe-area-inset-right)) 8px max(12px,env(safe-area-inset-left)); }}
  header {{ padding-top: max(8px,env(safe-area-inset-top)); }}
  footer {{ padding-bottom: max(8px,env(safe-area-inset-bottom)); }}
  header > * {{ overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }}
  #meta, #hint {{ color: #b6c3d6; font-size: 12px; }}
  #actions {{ display: flex; gap: 6px; }}
  button {{ min-height: 44px; background: #263147; color: #e8edf5; border: 1px solid #43516d; border-radius: 8px; padding: 0 14px; cursor: pointer; white-space: nowrap; }}
  button:hover {{ background: #364769; }}
  button[aria-pressed="true"] {{ background: #4255a8; border-color: #99adff; }}
  @media (max-width: 700px) {{
    header, footer {{ flex-direction: column; gap: 4px; }}
    header > * {{ max-width: 100%; }}
    #actions {{ width: 100%; }}
    button {{ flex: 1; padding: 0 6px; }}
  }}
  @media (max-height: 480px) and (orientation: landscape) {{
    header {{ display: none; }}
    footer {{ flex-direction: row; }}
    #actions {{ width: auto; }}
  }}
</style>
</head>
<body>
<header><strong>{title}</strong><span id="meta"></span></header>
<canvas id="gl"></canvas>
<footer>
  <span id="hint">Drag to orbit · Shift-drag to pan · Scroll to zoom</span>
  <div id="actions">
    <button id="spinBtn">Spin</button>
    <button id="clayBtn" aria-pressed="false">Clay</button>
    <button id="resetBtn">Reset view</button>
  </div>
</footer>
<script id="scene-data" type="application/json">{json_data}</script>
<script type="module">
{controls}
const scene = JSON.parse(document.getElementById('scene-data').textContent);
document.getElementById('meta').textContent =
  `${{scene.stats.screen}} · ${{scene.stats.instances}} parts · ${{scene.stats.triangles.toLocaleString()}} tris · ${{scene.stats.materials}} mats`;

const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2', {{ antialias: true }});
if (!gl) {{ document.body.innerHTML = '<p style="padding:24px">WebGL2 unavailable.</p>'; throw new Error('no webgl2'); }}

const vs = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec3 aCol;
uniform mat4 uMVP;
out vec3 vNorm;
out vec3 vCol;
out vec3 vPos;
void main() {{
  vNorm = aNorm;
  vCol = aCol;
  vPos = aPos;
  gl_Position = uMVP * vec4(aPos, 1.0);
}}`;

const fs = `#version 300 es
precision highp float;
in vec3 vNorm;
in vec3 vCol;
in vec3 vPos;
uniform vec3 uEye;
uniform vec3 uSun;
uniform float uClay;
out vec4 fragColor;
void main() {{
  vec3 N = normalize(vNorm);
  vec3 V = normalize(uEye - vPos);
  vec3 L = normalize(uSun);
  vec3 H = normalize(L + V);
  float ndl = max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, H), 0.0), 42.0) * 0.35;
  vec3 base = mix(vCol, vec3(0.76, 0.75, 0.73), uClay);
  vec3 hemi = mix(vec3(0.18, 0.17, 0.16), vec3(0.45, 0.56, 0.72), N.y * 0.5 + 0.5);
  vec3 col = base * (hemi + vec3(1.15, 1.08, 0.96) * ndl) + vec3(spec);
  col = col / (col + vec3(1.0));
  fragColor = vec4(pow(col, vec3(1.0/2.2)), 1.0);
}}`;

function compile(type, src) {{
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog);
gl.useProgram(prog);

const vao = gl.createVertexArray();
gl.bindVertexArray(vao);
function upload(loc, data, size) {{
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
}}
upload(0, scene.positions, 3);
upload(1, scene.normals, 3);
upload(2, scene.colors, 3);
const ib = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(scene.indices), gl.STATIC_DRAW);

const camera = {{}};
const spin = document.getElementById('spinBtn');
const clay = document.getElementById('clayBtn');
const touch = navigator.maxTouchPoints > 0;
if (touch) document.getElementById('hint').textContent = 'Drag to orbit · Two fingers to pan and pinch';
let pending = 0, lastTime = 0;
function redraw() {{
  if (!pending) pending = requestAnimationFrame(frame);
}}
function reset() {{
  const fov = 43;
  const distance = 1.04 * scene.radius / Math.sin(fov * Math.PI / 360);
  Object.assign(camera, {{ yaw: 37, pitch: 22, distance, fov, target: [...scene.center] }});
  spin.ariaPressed = 'false';
  redraw();
}}
reset();
spin.ariaPressed = String(!touch && !matchMedia('(prefers-reduced-motion: reduce)').matches);
for (const button of [spin, clay]) {{
  button.onclick = () => {{
    button.ariaPressed = String(button.ariaPressed !== 'true');
    redraw();
  }};
}}
document.getElementById('resetBtn').onclick = reset;
attachOrbit(canvas, camera, {{
  radius: () => scene.radius,
  start() {{ spin.ariaPressed = 'false'; }},
  change: redraw,
}});
new ResizeObserver(redraw).observe(canvas);

function mul4(a, b) {{
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++)
      o[c*4+r] = a[0*4+r]*b[c*4+0] + a[1*4+r]*b[c*4+1] + a[2*4+r]*b[c*4+2] + a[3*4+r]*b[c*4+3];
  return o;
}}
function perspective(fov, aspect, n, f) {{
  const t = 1 / Math.tan(fov * 0.5);
  return new Float32Array([t/aspect,0,0,0, 0,t,0,0, 0,0,(f+n)/(n-f),-1, 0,0,(2*f*n)/(n-f),0]);
}}
function lookAt(eye, tgt) {{
  const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const norm = v => {{ const l = Math.hypot(...v)||1; return v.map(x=>x/l); }};
  const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const z = norm(sub(eye, tgt));
  const x = norm(cross([0,1,0], z));
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x,eye), -dot(y,eye), -dot(z,eye), 1
  ]);
}}

const uMVP = gl.getUniformLocation(prog, 'uMVP');
const uEye = gl.getUniformLocation(prog, 'uEye');
const uSun = gl.getUniformLocation(prog, 'uSun');
const uClay = gl.getUniformLocation(prog, 'uClay');

function frame(time) {{
  pending = 0;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
  gl.viewport(0, 0, w, h);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(scene.skyColor[0]*0.8, scene.skyColor[1]*0.8, scene.skyColor[2]*0.8, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (spin.ariaPressed === 'true') {{
    camera.yaw += Math.min(100, time - lastTime) * 0.014;
    redraw();
  }}
  lastTime = time;
  const [cx, cy, cz] = camera.target;
  const yaw = camera.yaw * Math.PI / 180, pitch = camera.pitch * Math.PI / 180, dist = camera.distance;
  const eye = [
    cx + dist * Math.cos(pitch) * Math.sin(yaw),
    cy + dist * Math.sin(pitch),
    cz + dist * Math.cos(pitch) * Math.cos(yaw)
  ];
  const fov = framedFov(camera, canvas) * Math.PI / 180;
  const mvp = mul4(perspective(fov, w / Math.max(h,1), scene.radius * 0.002, dist + scene.radius * 30), lookAt(eye, camera.target));
  gl.uniformMatrix4fv(uMVP, false, mvp);
  gl.uniform3fv(uEye, eye);
  gl.uniform3fv(uSun, scene.sunDir);
  gl.uniform1f(uClay, clay.ariaPressed === 'true' ? 1 : 0);
  gl.drawElements(gl.TRIANGLES, scene.indices.length, gl.UNSIGNED_INT, 0);
}}
</script>
</body>
</html>
"#
    );
    Ok(html)
}
