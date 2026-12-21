"""Spatial Studio: high-ceiling 3D/4D procedural modeling, WebGPU PBR + path-traced look-dev, and agent studio."""

from spatial_studio._core import StudioEngine
from spatial_studio.image_gen import (
    IMAGE_GEN_WORKFLOW_GUIDE,
    IMAGINE_TOOL_SCHEMA,
    ImageAssetResult,
    ImageGenClient,
    ImageGenConfig,
)
from spatial_studio.replay import ReplayLog, ToolCallRecord
from spatial_studio.tools import SYSTEM_PROMPT, TOOL_SCHEMAS, StudioSession, ToolResult
from spatial_studio.adapters.skydive import SkydiveStudioAdapter
from spatial_studio.adapters.mcp import McpStudioServer
from spatial_studio.adapters.cycles import CyclesBridge

__all__ = [
    "StudioEngine",
    "StudioSession",
    "ToolResult",
    "ToolCallRecord",
    "ReplayLog",
    "TOOL_SCHEMAS",
    "SYSTEM_PROMPT",
    "SkydiveStudioAdapter",
    "McpStudioServer",
    "CyclesBridge",
    "ImageGenConfig",
    "ImageAssetResult",
    "ImageGenClient",
    "IMAGE_GEN_WORKFLOW_GUIDE",
    "IMAGINE_TOOL_SCHEMA",
]
