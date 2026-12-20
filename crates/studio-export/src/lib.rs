//! Exporters for Spatial Studio canonical Scene IR:
//! - Binary glTF 2.0 (`.glb`) with PBR metallic-roughness + KHR clearcoat/transmission/IOR + embedded 2D canvas PNGs
//! - OpenUSD ASCII (`.usda`) with UsdPreviewSurface materials, metersPerUnit=1, Y-up, lights, and camera
//! - Standalone offline interactive HTML 3D viewer gallery (zero external CDN dependencies)

pub mod gltf;
pub mod html;
pub mod usd;

use std::path::Path;
use studio_ir::CompiledWorld;

#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    #[error("Export error: {0}")]
    Export(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, ExportError>;

pub fn export_glb(world: &CompiledWorld, path: impl AsRef<Path>) -> Result<usize> {
    let bytes = gltf::build_glb(world)?;
    std::fs::write(path, &bytes)?;
    Ok(bytes.len())
}

pub fn export_usda(world: &CompiledWorld, path: impl AsRef<Path>) -> Result<usize> {
    let text = usd::build_usda(world);
    std::fs::write(path, text.as_bytes())?;
    Ok(text.len())
}

pub fn export_html(world: &CompiledWorld, title: &str, path: impl AsRef<Path>) -> Result<usize> {
    let doc = html::build_standalone_html(world, title)?;
    std::fs::write(path, doc.as_bytes())?;
    Ok(doc.len())
}
