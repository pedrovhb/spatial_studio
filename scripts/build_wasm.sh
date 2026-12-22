#!/usr/bin/env bash
# Rebuild the Spatial Studio client-side WebGPU WASM bundle (`crates/studio-wasm`)
# into `python/spatial_studio/web/wasm/`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/python/spatial_studio/web/wasm"
TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"

if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo not found on PATH" >&2
  exit 1
fi

if ! rustup target list --installed 2>/dev/null | grep -q "^wasm32-unknown-unknown$"; then
  echo "Installing Rust target wasm32-unknown-unknown..."
  rustup target add wasm32-unknown-unknown
fi

if ! command -v wasm-bindgen >/dev/null 2>&1; then
  WB_VER="$(awk '/^name = "wasm-bindgen"/{f=1} f && /^version = /{gsub(/"/, "", $3); print $3; exit}' "${REPO_ROOT}/Cargo.lock" 2>/dev/null || true)"
  echo "error: wasm-bindgen CLI not found on PATH." >&2
  if [ -n "${WB_VER}" ]; then
    echo "Install matching version with: cargo install wasm-bindgen-cli --version ${WB_VER}" >&2
  else
    echo "Install with: cargo install wasm-bindgen-cli" >&2
  fi
  exit 1
fi

echo "==> Building crates/studio-wasm (wasm32-unknown-unknown, release)..."
cargo build \
  --manifest-path "${REPO_ROOT}/Cargo.toml" \
  -p studio-wasm \
  --target wasm32-unknown-unknown \
  --release

WASM_IN="${TARGET_DIR}/wasm32-unknown-unknown/release/studio_wasm.wasm"
if [ ! -f "${WASM_IN}" ]; then
  echo "error: expected built wasm artifact at ${WASM_IN}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
echo "==> Running wasm-bindgen (--target web) -> ${OUT_DIR}"
wasm-bindgen \
  --target web \
  --out-dir "${OUT_DIR}" \
  --out-name studio_wasm \
  "${WASM_IN}"

# Ensure git tracks the prebuilt WASM bundle cleanly
rm -f "${OUT_DIR}/.gitignore"

if command -v wasm-opt >/dev/null 2>&1; then
  echo "==> Optimizing studio_wasm_bg.wasm with wasm-opt -Oz..."
  wasm-opt -Oz -o "${OUT_DIR}/studio_wasm_bg.wasm" "${OUT_DIR}/studio_wasm_bg.wasm"
fi

echo "==> Done. Generated files:"
ls -lh "${OUT_DIR}"
