/**
 * Zero-dependency WebGL2 binary glTF 2.0 (.glb) PBR orbit viewer for Spatial Studio.
 *
 * Matches Spatial Studio's right-handed Y-up coordinate frame, recursively composes
 * nested glTF 2.0 TransformNode / joint parent-child matrices & TRS transforms,
 * evaluates KHR_lights_punctual (directional sun + point lights), supports
 * KHR_materials_clearcoat, KHR_materials_emissive_strength, KHR_materials_transmission,
 * embedded PNG canvas textures, alpha blending/masking, bidirectional world-space
 * section cuts, desktop mouse/wheel orbit/pan/zoom, and smooth multi-touch gestures
 * (1-finger orbit, 2-finger pinch-to-zoom + 2-finger pan).
 */

const VS_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec2 aUV;

uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat3 uNormalMat;

out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec2 vUV;

void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vWorldNorm = normalize(uNormalMat * aNorm);
  vUV = aUV;
  gl_Position = uViewProj * wp;
}
`;

const FS_SRC = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vWorldNorm;
in vec2 vUV;

uniform vec3 uEye;
uniform vec4 uBaseColor;
uniform vec3 uEmissive;
uniform float uMetal;
uniform float uRough;
uniform float uCoat;
uniform float uTrans;
uniform float uHasTex;
uniform float uAlphaCutoff;
uniform sampler2D uBaseTex;
uniform vec3 uCutMin;
uniform vec3 uCutMax;

// Up to 4 scene lights from KHR_lights_punctual (w = 0 directional, w = 1 point)
uniform int uLightCount;
uniform vec4 uLightPosDir[4];
uniform vec4 uLightColorInt[4]; // rgb = color * intensity, a = range (point)

out vec4 fragColor;

const float PI = 3.14159265359;

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float distributionGGX(vec3 N, vec3 H, float rough) {
  float a = rough * rough;
  float a2 = a * a;
  float ndh = max(dot(N, H), 0.0);
  float denom = (ndh * ndh * (a2 - 1.0) + 1.0);
  return a2 / max(PI * denom * denom, 1e-5);
}

float geomSmith(vec3 N, vec3 V, vec3 L, float rough) {
  float k = (rough + 1.0);
  k = (k * k) / 8.0;
  float ndv = max(dot(N, V), 0.0);
  float ndl = max(dot(N, L), 0.0);
  float g1 = ndv / (ndv * (1.0 - k) + k);
  float g2 = ndl / (ndl * (1.0 - k) + k);
  return g1 * g2;
}

vec3 evalLight(vec3 N, vec3 V, vec3 L, vec3 lightCol, vec3 albedo, float metal, float rough, vec3 F0) {
  vec3 H = normalize(V + L);
  float ndl = max(dot(N, L), 0.0);
  if (ndl <= 0.0) return vec3(0.0);
  float D = distributionGGX(N, H, rough);
  float G = geomSmith(N, V, L, rough);
  vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
  vec3 spec = (D * G * F) / max(4.0 * max(dot(N, V), 0.001) * ndl, 1e-4);
  vec3 kD = (vec3(1.0) - F) * (1.0 - metal);
  return (kD * albedo / PI + spec) * lightCol * ndl;
}

void main() {
  if (any(lessThan(vWorldPos, uCutMin)) || any(greaterThan(vWorldPos, uCutMax))) {
    discard;
  }

  vec4 texCol = (uHasTex > 0.5) ? texture(uBaseTex, vUV) : vec4(1.0);
  vec3 albedo = uBaseColor.rgb * pow(texCol.rgb, vec3(2.2));
  float alpha = uBaseColor.a * texCol.a;
  if (uAlphaCutoff > 0.0 && alpha < uAlphaCutoff) {
    discard;
  }

  vec3 N = normalize(vWorldNorm);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uEye - vWorldPos);
  float rough = clamp(uRough, 0.05, 1.0);
  float metal = clamp(uMetal, 0.0, 1.0);
  vec3 F0 = mix(vec3(0.04), albedo, metal);

  vec3 Lo = vec3(0.0);
  vec3 keyDir = normalize(vec3(0.55, 0.85, 0.45));

  if (uLightCount > 0) {
    for (int i = 0; i < 4; i++) {
      if (i >= uLightCount) break;
      vec4 pd = uLightPosDir[i];
      vec4 ci = uLightColorInt[i];
      if (pd.w < 0.5) {
        vec3 L = normalize(pd.xyz);
        if (i == 0) keyDir = L;
        Lo += evalLight(N, V, L, ci.rgb, albedo, metal, rough, F0);
      } else {
        vec3 diff = pd.xyz - vWorldPos;
        float dist = max(length(diff), 0.05);
        vec3 L = diff / dist;
        float range = max(ci.a, 0.1);
        float atten = 1.0 / (1.0 + (dist * dist) / (range * range + 0.25));
        Lo += evalLight(N, V, L, ci.rgb * atten * 0.25, albedo, metal, rough, F0);
      }
    }
    // Gentle cool studio fill so shadow faces remain legible
    Lo += evalLight(N, V, normalize(vec3(-0.65, 0.45, -0.55)), vec3(0.45, 0.54, 0.68), albedo, metal, rough, F0);
  } else {
    // Balanced 3-point studio fallback when GLB carries no KHR_lights_punctual
    Lo += evalLight(N, V, keyDir, vec3(2.6, 2.45, 2.25), albedo, metal, rough, F0);
    Lo += evalLight(N, V, normalize(vec3(-0.7, 0.45, -0.55)), vec3(0.75, 0.92, 1.2), albedo, metal, rough, F0);
    Lo += evalLight(N, V, normalize(vec3(0.15, -0.4, -0.9)), vec3(0.42, 0.36, 0.32), albedo, metal, rough, F0);
  }

  // Clearcoat sheen
  if (uCoat > 0.01) {
    vec3 Hc = normalize(V + keyDir);
    float coatSpec = distributionGGX(N, Hc, 0.14) * 0.25 * uCoat;
    Lo += vec3(coatSpec);
  }

  // Hemisphere studio IBL approximation
  vec3 R = reflect(-V, N);
  vec3 skyCol = mix(vec3(0.16, 0.17, 0.20), vec3(0.45, 0.58, 0.78), clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  vec3 envRefl = mix(vec3(0.18, 0.19, 0.22), vec3(0.72, 0.84, 1.0), clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
  vec3 Fenv = fresnelSchlick(max(dot(N, V), 0.0), F0);
  vec3 ambient = ((1.0 - metal) * albedo * skyCol * 0.65) + (Fenv * envRefl * (1.0 - rough * 0.72) * 0.65);

  if (uTrans > 0.02) {
    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    alpha = clamp(alpha * mix(1.0 - uTrans * 0.72, 0.92, fres), 0.14, 1.0);
  }

  vec3 col = ambient + Lo + uEmissive;
  // ACES filmic tone map
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  fragColor = vec4(col, alpha);
}
`;

// ---- Matrix Helpers (Column-Major Float32Array) ----

function identity4() {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
}

function mul4(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

function transformDir4(m, v) {
  const x = m[0] * v[0] + m[4] * v[1] + m[8] * v[2];
  const y = m[1] * v[0] + m[5] * v[1] + m[9] * v[2];
  const z = m[2] * v[0] + m[6] * v[1] + m[10] * v[2];
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

function perspective(fovDeg, aspect, near, far) {
  const f = 1.0 / Math.tan((fovDeg * Math.PI) / 360.0);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function orthoMatrix(halfSpan, aspect, near, far) {
  const r = halfSpan * aspect;
  const l = -r;
  const t = halfSpan;
  const b = -t;
  return new Float32Array([
    2 / (r - l), 0, 0, 0,
    0, 2 / (t - b), 0, 0,
    0, 0, -2 / (far - near), 0,
    -(r + l) / (r - l), -(t + b) / (t - b), -(far + near) / (far - near), 1,
  ]);
}

function lookAt(eye, target) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const norm = (v) => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  const z = norm(sub(eye, target));
  const up = Math.abs(z[1]) > 0.995 ? [0, 0, 1] : [0, 1, 0];
  const x = norm(cross(up, z));
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}

function normalMat3FromMat4(m) {
  // Inverse transpose of upper-left 3x3 (column-major)
  const a00 = m[0], a01 = m[1], a02 = m[2];
  const a10 = m[4], a11 = m[5], a12 = m[6];
  const a20 = m[8], a21 = m[9], a22 = m[10];
  const b01 = a22 * a11 - a12 * a21;
  const b11 = -a22 * a10 + a12 * a20;
  const b21 = a21 * a10 - a11 * a20;
  let det = a00 * b01 + a01 * b11 + a02 * b21;
  if (Math.abs(det) < 1e-8) {
    return new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  }
  det = 1.0 / det;
  return new Float32Array([
    b01 * det,
    b11 * det,
    b21 * det,
    (-a22 * a01 + a02 * a21) * det,
    (a22 * a00 - a02 * a20) * det,
    (-a21 * a00 + a01 * a20) * det,
    (a12 * a01 - a02 * a11) * det,
    (-a12 * a00 + a02 * a10) * det,
    (a11 * a00 - a01 * a10) * det,
  ]);
}

export function trsToMat4(node) {
  if (!node) return identity4();
  if (node.matrix && node.matrix.length === 16) {
    return new Float32Array(node.matrix);
  }
  const t = node.translation || [0, 0, 0];
  const rq = node.rotation || [0, 0, 0, 1];
  const s = node.scale || [1, 1, 1];
  const qLen = Math.hypot(rq[0], rq[1], rq[2], rq[3]) || 1;
  const x = rq[0] / qLen;
  const y = rq[1] / qLen;
  const z = rq[2] / qLen;
  const w = rq[3] / qLen;
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  return new Float32Array([
    (1 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0,
    (xy - wz) * s[1], (1 - (xx + zz)) * s[1], (yz + wx) * s[1], 0,
    (xz + wy) * s[2], (yz - wx) * s[2], (1 - (xx + yy)) * s[2], 0,
    t[0], t[1], t[2], 1,
  ]);
}

export function parseGlb(arrayBuffer) {
  const dv = new DataView(arrayBuffer);
  if (arrayBuffer.byteLength < 20) throw new Error("GLB too short");
  const magic = dv.getUint32(0, true);
  if (magic !== 0x46546c67) throw new Error("Invalid GLB magic header");
  const totalLen = dv.getUint32(8, true);

  let offset = 12;
  let json = null;
  let bin = null;
  while (offset + 8 <= totalLen && offset + 8 <= arrayBuffer.byteLength) {
    const chunkLen = dv.getUint32(offset, true);
    const chunkType = dv.getUint32(offset + 4, true);
    offset += 8;
    if (chunkType === 0x4e4f534a) {
      const txt = new TextDecoder("utf-8").decode(new Uint8Array(arrayBuffer, offset, chunkLen));
      json = JSON.parse(txt);
    } else if (chunkType === 0x004e4942) {
      bin = new Uint8Array(arrayBuffer, offset, chunkLen);
    }
    offset += chunkLen;
  }
  if (!json) throw new Error("GLB missing JSON chunk");
  return { json, bin: bin || new Uint8Array(0) };
}

export class GlbOrbitViewer {
  constructor(canvas, { onCameraChange = null, onFps = null } = {}) {
    this.canvas = canvas;
    this.onCameraChange = onCameraChange;
    this.onFps = onFps;

    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: false });
    if (!this.gl) {
      throw new Error("WebGL2 is unavailable in this browser");
    }

    this.active = false;
    this.rafId = null;
    this.drawCalls = [];
    this.sceneLights = [];
    this.sceneMeta = { nodeCount: 0, meshCount: 0, lightCount: 0, animationCount: 0 };
    this.textures = [];
    this.buffers = [];
    this.vaos = [];

    this.eye = [2.5, 1.8, 2.5];
    this.target = [0, 0.5, 0];
    this.fov = 45;
    this.ortho = false;
    this.span = 2.0;
    this.cutMin = [-1e6, -1e6, -1e6];
    this.cutMax = [1e6, 1e6, 1e6];

    // Unified single-pointer + multi-touch gesture tracker
    this._pointers = new Map();
    this._dragMode = null;
    this._lastX = 0;
    this._lastY = 0;
    this._lastPinchDist = 0;
    this._lastMidX = 0;
    this._lastMidY = 0;

    this._frameCount = 0;
    this._fpsTimer = performance.now();

    this._initProgram();
    this._bindEvents();
  }

  _initProgram() {
    const gl = this.gl;
    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(s) || "Shader compile error");
      }
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS_SRC));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS_SRC));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) || "Program link error");
    }
    this.prog = prog;
    this.u = {
      model: gl.getUniformLocation(prog, "uModel"),
      viewProj: gl.getUniformLocation(prog, "uViewProj"),
      normalMat: gl.getUniformLocation(prog, "uNormalMat"),
      eye: gl.getUniformLocation(prog, "uEye"),
      baseColor: gl.getUniformLocation(prog, "uBaseColor"),
      emissive: gl.getUniformLocation(prog, "uEmissive"),
      metal: gl.getUniformLocation(prog, "uMetal"),
      rough: gl.getUniformLocation(prog, "uRough"),
      coat: gl.getUniformLocation(prog, "uCoat"),
      trans: gl.getUniformLocation(prog, "uTrans"),
      hasTex: gl.getUniformLocation(prog, "uHasTex"),
      alphaCutoff: gl.getUniformLocation(prog, "uAlphaCutoff"),
      baseTex: gl.getUniformLocation(prog, "uBaseTex"),
      cutMin: gl.getUniformLocation(prog, "uCutMin"),
      cutMax: gl.getUniformLocation(prog, "uCutMax"),
      lightCount: gl.getUniformLocation(prog, "uLightCount"),
      lightPosDir: gl.getUniformLocation(prog, "uLightPosDir"),
      lightColorInt: gl.getUniformLocation(prog, "uLightColorInt"),
    };
  }

  _clearResources() {
    const gl = this.gl;
    for (const v of this.vaos) gl.deleteVertexArray(v);
    for (const b of this.buffers) gl.deleteBuffer(b);
    for (const t of this.textures) gl.deleteTexture(t);
    this.vaos = [];
    this.buffers = [];
    this.textures = [];
    this.drawCalls = [];
    this.sceneLights = [];
  }

  async loadGlb(arrayBuffer) {
    this._clearResources();
    const gl = this.gl;
    const { json, bin } = parseGlb(arrayBuffer);

    const bufferViews = json.bufferViews || [];
    const accessors = json.accessors || [];

    const readAccessor = (accIdx) => {
      const acc = accessors[accIdx];
      const bv = bufferViews[acc.bufferView];
      const byteOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const compSize = acc.componentType === 5126 || acc.componentType === 5125 ? 4 : acc.componentType === 5123 || acc.componentType === 5122 ? 2 : 1;
      const numComp = acc.type === "VEC3" ? 3 : acc.type === "VEC2" ? 2 : acc.type === "VEC4" ? 4 : 1;
      const stride = bv.byteStride || 0;
      const elemBytes = numComp * compSize;
      const spanBytes = stride > elemBytes ? stride * (acc.count - 1) + elemBytes : acc.count * elemBytes;
      return {
        acc,
        stride,
        bytes: bin.subarray(byteOffset, byteOffset + spanBytes),
      };
    };

    // 1. Decode embedded PNG/JPEG textures
    const images = json.images || [];
    const glTextures = [];
    for (const img of images) {
      const bv = bufferViews[img.bufferView];
      const slice = bin.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
      const blob = new Blob([slice], { type: img.mimeType || "image/png" });
      const bmp = await createImageBitmap(blob);
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      bmp.close();
      glTextures.push(tex);
      this.textures.push(tex);
    }

    // 2. Parse materials (including KHR_materials_clearcoat, emissive_strength, transmission)
    const materials = (json.materials || []).map((m) => {
      const pbr = m.pbrMetallicRoughness || {};
      const texIdx = pbr.baseColorTexture ? pbr.baseColorTexture.index : -1;
      const srcIdx = texIdx >= 0 && json.textures && json.textures[texIdx] ? json.textures[texIdx].source : -1;
      const exts = m.extensions || {};
      const coatExt = exts.KHR_materials_clearcoat || {};
      const emitExt = exts.KHR_materials_emissive_strength || {};
      const transExt = exts.KHR_materials_transmission || {};
      const emitStrength = emitExt.emissiveStrength !== undefined ? Number(emitExt.emissiveStrength) : 1.0;
      const rawEmit = m.emissiveFactor || [0, 0, 0];
      const trans = Number(transExt.transmissionFactor || 0.0);
      const baseAlphaMode = m.alphaMode || (trans > 0.05 ? "BLEND" : "OPAQUE");
      return {
        name: m.name || "",
        baseColor: pbr.baseColorFactor || [0.75, 0.75, 0.75, 1.0],
        metal: pbr.metallicFactor ?? 0.0,
        rough: pbr.roughnessFactor ?? 0.5,
        emissive: [rawEmit[0] * emitStrength, rawEmit[1] * emitStrength, rawEmit[2] * emitStrength],
        coat: Number(coatExt.clearcoatFactor || 0.0),
        trans,
        alphaMode: baseAlphaMode,
        alphaCutoff: baseAlphaMode === "MASK" ? (m.alphaCutoff ?? 0.5) : 0.0,
        tex: srcIdx >= 0 ? glTextures[srcIdx] : null,
      };
    });

    // 3. Build VAOs per mesh primitive
    const meshPrimitives = (json.meshes || []).map((mesh) => {
      return (mesh.primitives || []).map((prim) => {
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        this.vaos.push(vao);

        let vertCount = 0;
        const uploadAttr = (attrName, loc, size) => {
          const accIdx = prim.attributes ? prim.attributes[attrName] : undefined;
          if (accIdx === undefined) return false;
          const { acc, stride, bytes } = readAccessor(accIdx);
          if (attrName === "POSITION") vertCount = acc.count;
          const buf = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, buf);
          gl.bufferData(gl.ARRAY_BUFFER, bytes, gl.STATIC_DRAW);
          gl.enableVertexAttribArray(loc);
          gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, 0);
          this.buffers.push(buf);
          return true;
        };

        uploadAttr("POSITION", 0, 3);
        const hasNorm = uploadAttr("NORMAL", 1, 3);
        if (!hasNorm) gl.vertexAttrib3f(1, 0, 1, 0);
        const hasUv = uploadAttr("TEXCOORD_0", 2, 2);
        if (!hasUv) gl.vertexAttrib2f(2, 0, 0);

        let indexed = false;
        let drawCount = vertCount;
        let indexType = gl.UNSIGNED_INT;
        if (prim.indices !== undefined) {
          const idxInfo = readAccessor(prim.indices);
          const ib = gl.createBuffer();
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxInfo.bytes, gl.STATIC_DRAW);
          this.buffers.push(ib);
          indexed = true;
          drawCount = idxInfo.acc.count;
          indexType = idxInfo.acc.componentType === 5123 ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT;
        }

        gl.bindVertexArray(null);
        return {
          vao,
          indexed,
          count: drawCount,
          indexType,
          material: materials[prim.material] || {
            name: "default",
            baseColor: [0.75, 0.75, 0.75, 1.0],
            metal: 0,
            rough: 0.5,
            emissive: [0, 0, 0],
            coat: 0,
            trans: 0,
            alphaMode: "OPAQUE",
            alphaCutoff: 0,
            tex: null,
          },
        };
      });
    });

    // 4. Recursively compose parent-child glTF 2.0 node hierarchy (TransformNode + joint + lights)
    const nodes = json.nodes || [];
    const punctualDefs = (json.extensions && json.extensions.KHR_lights_punctual && json.extensions.KHR_lights_punctual.lights) || [];
    const sceneIdx = json.scene || 0;
    let roots = (json.scenes && json.scenes[sceneIdx] && json.scenes[sceneIdx].nodes) || [];
    if (!roots.length && nodes.length) {
      const childSet = new Set();
      for (const n of nodes) {
        if (n && Array.isArray(n.children)) {
          for (const ch of n.children) childSet.add(ch);
        }
      }
      roots = nodes.map((_, i) => i).filter((i) => !childSet.has(i));
    }

    const opaque = [];
    const blended = [];
    const lights = [];

    const visit = (nodeIdx, parentMat, ancestors) => {
      if (ancestors.has(nodeIdx)) return;
      const node = nodes[nodeIdx];
      if (!node) return;
      const local = trsToMat4(node);
      const world = parentMat ? mul4(parentMat, local) : local;

      // Extract KHR_lights_punctual transformed into world space
      const lpExt = node.extensions && node.extensions.KHR_lights_punctual;
      if (lpExt !== undefined && lpExt.light !== undefined && punctualDefs[lpExt.light]) {
        const ldef = punctualDefs[lpExt.light];
        const col = ldef.color || [1, 1, 1];
        const inten = Number(ldef.intensity ?? 1.0);
        if (ldef.type === "directional") {
          // glTF directional light emits along node's local -Z; surface-to-light L is +Z in node space
          const toLight = transformDir4(world, [0, 0, 1]);
          lights.push({
            posDir: [toLight[0], toLight[1], toLight[2], 0.0],
            colorInt: [col[0] * inten, col[1] * inten, col[2] * inten, 0.0],
          });
        } else if (ldef.type === "point" || ldef.type === "spot") {
          lights.push({
            posDir: [world[12], world[13], world[14], 1.0],
            colorInt: [col[0] * inten, col[1] * inten, col[2] * inten, Number(ldef.range || 3.0)],
          });
        }
      }

      if (node.mesh !== undefined && meshPrimitives[node.mesh]) {
        const nmat = normalMat3FromMat4(world);
        const instPath = (node.extras && node.extras.instance_path) || node.name || "";
        for (const p of meshPrimitives[node.mesh]) {
          const item = { prim: p, model: world, normalMat: nmat, name: instPath };
          if (p.material.alphaMode === "BLEND") blended.push(item);
          else opaque.push(item);
        }
      }

      if (Array.isArray(node.children) && node.children.length) {
        const nextAnc = new Set(ancestors);
        nextAnc.add(nodeIdx);
        for (const ch of node.children) {
          visit(ch, world, nextAnc);
        }
      }
    };

    for (const r of roots) visit(r, null, new Set());
    this.drawCalls = [...opaque, ...blended];
    // Prioritize directional lights first, then strongest point lights (max 4)
    lights.sort((a, b) => a.posDir[3] - b.posDir[3]);
    this.sceneLights = lights.slice(0, 4);
    this.sceneMeta = {
      nodeCount: nodes.length,
      meshCount: this.drawCalls.length,
      lightCount: this.sceneLights.length,
      animationCount: (json.animations || []).length,
    };
  }

  setCamera(cam) {
    if (!cam) return;
    if (cam.eye) this.eye = [...cam.eye];
    if (cam.target) this.target = [...cam.target];
    if (cam.fov) this.fov = Number(cam.fov);
    if (cam.ortho !== undefined) this.ortho = Boolean(cam.ortho);
    if (cam.span) this.span = Number(cam.span);
    if (cam.cuts_min) this.cutMin = [...cam.cuts_min];
    if (cam.cuts_max) this.cutMax = [...cam.cuts_max];
  }

  getCamera() {
    return {
      eye: [...this.eye],
      target: [...this.target],
      fov: this.fov,
      ortho: this.ortho,
      span: this.span,
    };
  }

  setCuts(cutMin, cutMax) {
    this.cutMin = [...cutMin];
    this.cutMax = [...cutMax];
  }

  start() {
    if (this.active) return;
    this.active = true;
    this._frameCount = 0;
    this._fpsTimer = performance.now();
    const tick = () => {
      if (!this.active) return;
      this.render();
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop() {
    this.active = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  _zoomByFactor(factor) {
    const off = [
      this.eye[0] - this.target[0],
      this.eye[1] - this.target[1],
      this.eye[2] - this.target[2],
    ];
    const dist = Math.hypot(off[0], off[1], off[2]) || 1;
    const nextDist = Math.max(0.05, Math.min(250, dist * factor));
    const scale = nextDist / dist;
    this.eye = [
      this.target[0] + off[0] * scale,
      this.target[1] + off[1] * scale,
      this.target[2] + off[2] * scale,
    ];
    this.span = Math.max(0.05, this.span * factor);
  }

  _bindEvents() {
    this.canvas.style.touchAction = "none";
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    this.canvas.addEventListener("pointerdown", (e) => {
      if (!this.active) return;
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch {}
      this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (this._pointers.size === 1) {
        this._dragMode = e.button === 2 || e.shiftKey ? "pan" : "orbit";
        this._lastX = e.clientX;
        this._lastY = e.clientY;
      } else if (this._pointers.size === 2) {
        this._dragMode = "pinch";
        const pts = Array.from(this._pointers.values());
        this._lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
        this._lastMidX = (pts[0].x + pts[1].x) * 0.5;
        this._lastMidY = (pts[0].y + pts[1].y) * 0.5;
      }
    });

    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.active || !this._pointers.has(e.pointerId)) return;
      this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (this._pointers.size >= 2) {
        const pts = Array.from(this._pointers.values());
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
        const midX = (pts[0].x + pts[1].x) * 0.5;
        const midY = (pts[0].y + pts[1].y) * 0.5;
        if (this._lastPinchDist > 0) {
          const factor = Math.max(0.5, Math.min(2.0, this._lastPinchDist / dist));
          this._zoomByFactor(factor);
        }
        this._pan(midX - this._lastMidX, midY - this._lastMidY);
        this._lastPinchDist = dist;
        this._lastMidX = midX;
        this._lastMidY = midY;
        return;
      }

      if (!this._dragMode) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      if (this._dragMode === "orbit") {
        this._orbit(dx, dy);
      } else if (this._dragMode === "pan") {
        this._pan(dx, dy);
      }
    });

    const finishPointer = (e) => {
      if (!this._pointers.has(e.pointerId)) return;
      this._pointers.delete(e.pointerId);
      if (this._pointers.size === 1) {
        // Seamlessly transition from 2-finger pinch back to 1-finger orbit without jump
        const [remaining] = this._pointers.values();
        this._dragMode = "orbit";
        this._lastX = remaining.x;
        this._lastY = remaining.y;
      } else if (this._pointers.size === 0) {
        if (this._dragMode && this.onCameraChange) {
          this.onCameraChange(this.getCamera());
        }
        this._dragMode = null;
        this._lastPinchDist = 0;
      }
    };
    this.canvas.addEventListener("pointerup", finishPointer);
    this.canvas.addEventListener("pointercancel", finishPointer);

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (!this.active) return;
        e.preventDefault();
        this._zoomByFactor(Math.exp(e.deltaY * 0.0012));
        if (this.onCameraChange) this.onCameraChange(this.getCamera());
      },
      { passive: false }
    );
  }

  _orbit(dx, dy) {
    const off = [
      this.eye[0] - this.target[0],
      this.eye[1] - this.target[1],
      this.eye[2] - this.target[2],
    ];
    const r = Math.hypot(off[0], off[1], off[2]) || 1;
    let theta = Math.atan2(off[0], off[2]) - dx * 0.0075;
    let phi = Math.asin(Math.max(-0.999, Math.min(0.999, off[1] / r))) + dy * 0.0075;
    phi = Math.max(-1.48, Math.min(1.48, phi));
    this.eye = [
      this.target[0] + r * Math.cos(phi) * Math.sin(theta),
      this.target[1] + r * Math.sin(phi),
      this.target[2] + r * Math.cos(phi) * Math.cos(theta),
    ];
  }

  _pan(dx, dy) {
    const off = [
      this.eye[0] - this.target[0],
      this.eye[1] - this.target[1],
      this.eye[2] - this.target[2],
    ];
    const dist = Math.hypot(off[0], off[1], off[2]) || 1;
    const z = [off[0] / dist, off[1] / dist, off[2] / dist];
    const up = [0, 1, 0];
    const rx = up[1] * z[2] - up[2] * z[1];
    const ry = up[2] * z[0] - up[0] * z[2];
    const rz = up[0] * z[1] - up[1] * z[0];
    const rl = Math.hypot(rx, ry, rz) || 1;
    const right = [rx / rl, ry / rl, rz / rl];
    const camUp = [
      z[1] * right[2] - z[2] * right[1],
      z[2] * right[0] - z[0] * right[2],
      z[0] * right[1] - z[1] * right[0],
    ];
    const speed = dist * 0.0018;
    const move = [
      (-dx * right[0] + dy * camUp[0]) * speed,
      (-dx * right[1] + dy * camUp[1]) * speed,
      (-dx * right[2] + dy * camUp[2]) * speed,
    ];
    for (let i = 0; i < 3; i++) {
      this.eye[i] += move[i];
      this.target[i] += move[i];
    }
  }

  render() {
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.clearColor(0.07, 0.09, 0.13, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    if (!this.drawCalls.length) return;

    const aspect = w / h;
    const dist = Math.hypot(
      this.eye[0] - this.target[0],
      this.eye[1] - this.target[1],
      this.eye[2] - this.target[2]
    );
    const near = Math.max(0.01, dist * 0.004);
    const far = Math.max(200.0, dist * 25.0);
    const proj = this.ortho
      ? orthoMatrix(this.span * 0.55, aspect, -far, far)
      : perspective(this.fov, aspect, near, far);
    const view = lookAt(this.eye, this.target);
    const vp = mul4(proj, view);

    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.u.viewProj, false, vp);
    gl.uniform3fv(this.u.eye, this.eye);
    gl.uniform3fv(this.u.cutMin, this.cutMin);
    gl.uniform3fv(this.u.cutMax, this.cutMax);
    gl.uniform1i(this.u.baseTex, 0);

    // Upload scene KHR_lights_punctual uniforms
    const nLights = Math.min(4, this.sceneLights.length);
    gl.uniform1i(this.u.lightCount, nLights);
    if (nLights > 0) {
      const posArr = new Float32Array(16);
      const colArr = new Float32Array(16);
      for (let i = 0; i < nLights; i++) {
        posArr.set(this.sceneLights[i].posDir, i * 4);
        colArr.set(this.sceneLights[i].colorInt, i * 4);
      }
      gl.uniform4fv(this.u.lightPosDir, posArr);
      gl.uniform4fv(this.u.lightColorInt, colArr);
    }

    let blendOn = false;
    for (const dc of this.drawCalls) {
      const m = dc.prim.material;
      const wantBlend = m.alphaMode === "BLEND";
      if (wantBlend !== blendOn) {
        if (wantBlend) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          gl.depthMask(false);
        } else {
          gl.disable(gl.BLEND);
          gl.depthMask(true);
        }
        blendOn = wantBlend;
      }

      gl.uniformMatrix4fv(this.u.model, false, dc.model);
      gl.uniformMatrix3fv(this.u.normalMat, false, dc.normalMat);
      gl.uniform4fv(this.u.baseColor, m.baseColor);
      gl.uniform3fv(this.u.emissive, m.emissive);
      gl.uniform1f(this.u.metal, m.metal);
      gl.uniform1f(this.u.rough, m.rough);
      gl.uniform1f(this.u.coat, m.coat);
      gl.uniform1f(this.u.trans, m.trans || 0.0);
      gl.uniform1f(this.u.alphaCutoff, m.alphaCutoff);
      if (m.tex) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, m.tex);
        gl.uniform1f(this.u.hasTex, 1.0);
      } else {
        gl.uniform1f(this.u.hasTex, 0.0);
      }

      gl.bindVertexArray(dc.prim.vao);
      if (dc.prim.indexed) {
        gl.drawElements(gl.TRIANGLES, dc.prim.count, dc.prim.indexType, 0);
      } else {
        gl.drawArrays(gl.TRIANGLES, 0, dc.prim.count);
      }
    }
    if (blendOn) {
      gl.disable(gl.BLEND);
      gl.depthMask(true);
    }
    gl.bindVertexArray(null);

    this._frameCount += 1;
    const now = performance.now();
    if (now - this._fpsTimer >= 500) {
      const fps = Math.round((this._frameCount * 1000) / (now - this._fpsTimer));
      this._frameCount = 0;
      this._fpsTimer = now;
      if (this.onFps) this.onFps(fps);
    }
  }
}
