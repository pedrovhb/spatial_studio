//! High-ceiling 3D geometry kernel: beveled hard-surface primitives, profile sweeps,
//! SDF smooth-boolean sculpting + Surface Nets polygonization, Catmull-Clark SubD with creases,
//! SAH BVH acceleration, Poisson surface scattering, catenary/branch/XPBD cloth settling,
//! and parallel vertex AO & discrete mean curvature baking.

pub mod bvh;
pub mod mesh;
pub mod primitives;
pub mod scatter;
pub mod sdf;
pub mod subd;
pub mod verify;

pub use bvh::{Aabb, Bvh, BvhHit, BvhNode, RayHit};
pub use mesh::{bake_ao_and_curvature, Mesh, MeshSurfaceStats, SolidProvenance, Vertex};

#[derive(Debug, thiserror::Error)]
pub enum GeomError {
    #[error("Geometry error: {0}")]
    Invalid(String),
    #[error(transparent)]
    Lang(#[from] studio_lang::LangError),
}

pub type Result<T> = std::result::Result<T, GeomError>;
