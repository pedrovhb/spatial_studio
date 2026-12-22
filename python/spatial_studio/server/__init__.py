"""Zero-GPU FastAPI static + resource discovery server for client-WebGPU Spatial Studio."""

from spatial_studio.server.app import create_app
from spatial_studio.server.resources import (
    PathTraversalError,
    ResourceCatalog,
    RootDir,
    discover_examples_dirs,
)

__all__ = [
    "create_app",
    "ResourceCatalog",
    "RootDir",
    "PathTraversalError",
    "discover_examples_dirs",
]
