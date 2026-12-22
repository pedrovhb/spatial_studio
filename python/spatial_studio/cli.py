"""Command-line interface for Spatial Studio (`spatial-studio serve` and `spatial-studio mcp`)."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="spatial-studio",
        description="Spatial Studio 3D/4D procedural modeling server and MCP runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser(
        "serve",
        help="Launch the zero-GPU Spatial Studio client-WebGPU 3D Browser & Resource Server.",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_serve.add_argument("--scene", default=None, help="Initial .studio scene path or resource ID")
    p_serve.add_argument(
        "--examples-dir",
        action="append",
        default=None,
        help="Directory of .studio examples & companion assets (repeatable; also reads SPATIAL_STUDIO_EXAMPLES_DIRS)",
    )
    # Kept harmlessly for backward CLI compatibility (rendering runs 100% on client WebGPU)
    p_serve.add_argument("--width", type=int, default=None, help=argparse.SUPPRESS)
    p_serve.add_argument("--height", type=int, default=None, help=argparse.SUPPRESS)

    p_mcp = sub.add_parser("mcp", help="Run the stdio JSON-RPC 2.0 MCP server.")
    p_mcp.add_argument(
        "--enable-image-gen",
        action="store_true",
        default=False,
        help="Opt-in: enable the 6th `imagine` tool for image generation & look-dev paintover (default: disabled).",
    )
    p_mcp.add_argument(
        "--image-gen-model",
        default=None,
        help="Optional image generation model override when --enable-image-gen is set.",
    )
    p_mcp.add_argument(
        "--image-gen-quality",
        default=None,
        help="Optional image generation quality override ('low', 'medium', 'high') when --enable-image-gen is set.",
    )

    args = parser.parse_args(argv)

    if args.command == "mcp":
        from spatial_studio.adapters.mcp import McpStudioServer
        from spatial_studio.image_gen import ImageGenConfig

        if args.enable_image_gen:
            image_gen_cfg = ImageGenConfig.from_env(
                enabled=True,
                model=args.image_gen_model,
                quality=args.image_gen_quality,
            )
        else:
            image_gen_cfg = ImageGenConfig(enabled=False)

        McpStudioServer(image_gen=image_gen_cfg).serve_stdio()
        return 0

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            sys.stderr.write(
                "Error: web server dependencies are not installed. "
                "Install with: pip install 'spatial-studio[web]'\n"
            )
            return 1

        from spatial_studio.server.app import create_app

        app = create_app(
            examples_dirs=args.examples_dir,
            initial_scene=args.scene,
        )
        scan = app.state.catalog.scan()
        roots_str = ", ".join(r["path"] for r in scan["roots"])
        print(f"Spatial Studio (client-WebGPU, zero-GPU server) listening on http://{args.host}:{args.port}")
        print(f"Auto-discovered resources: {scan['total']} item(s) across {len(scan['roots'])} root(s): {roots_str}")
        if app.state.initial_scene:
            print(f"Initial scene: {app.state.initial_scene}")
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
