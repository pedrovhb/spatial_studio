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

    def _add_image_gen_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--enable-image-gen",
            action="store_true",
            default=False,
            help="Opt-in: enable the 6th `imagine` tool for image generation & look-dev paintover (default: disabled).",
        )
        p.add_argument(
            "--image-gen-model",
            default=None,
            help="Optional image generation model override when --enable-image-gen is set.",
        )
        p.add_argument(
            "--image-gen-quality",
            default=None,
            help="Optional image generation quality override ('low', 'medium', 'high') when --enable-image-gen is set.",
        )

    p_serve = sub.add_parser("serve", help="Launch the hybrid WebGPU + WebGL2 Spatial Studio 3D Resource Browser & IDE.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_serve.add_argument("--scene", default=None, help="Initial .studio scene path or resource ID")
    p_serve.add_argument("--watch-replay", default=None, help="Optional .jsonl replay log to pre-load")
    p_serve.add_argument(
        "--examples-dir",
        action="append",
        default=None,
        help="Directory of .studio examples & companion assets (repeatable; also reads SPATIAL_STUDIO_EXAMPLES_DIRS)",
    )
    p_serve.add_argument("--width", type=int, default=768, help="Server WebGPU viewport width (default: 768)")
    p_serve.add_argument("--height", type=int, default=768, help="Server WebGPU viewport height (default: 768)")
    p_serve.add_argument("--ao-rays", type=int, default=12, help="Vertex AO ray count (default: 12)")
    _add_image_gen_flags(p_serve)

    p_mcp = sub.add_parser("mcp", help="Run the stdio JSON-RPC 2.0 MCP server.")
    _add_image_gen_flags(p_mcp)

    args = parser.parse_args(argv)

    from spatial_studio.image_gen import ImageGenConfig

    if args.enable_image_gen:
        image_gen_cfg = ImageGenConfig.from_env(
            enabled=True,
            model=args.image_gen_model,
            quality=args.image_gen_quality,
        )
    else:
        image_gen_cfg = ImageGenConfig(enabled=False)

    if args.command == "mcp":
        from spatial_studio.adapters.mcp import McpStudioServer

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
            initial_replay=args.watch_replay,
            width=args.width,
            height=args.height,
            bake_ao_rays=args.ao_rays,
            image_gen=image_gen_cfg,
        )
        scan = app.state.catalog.scan()
        roots_str = ", ".join(r["path"] for r in scan["roots"])
        print(f"Spatial Studio 3D Browser listening on http://{args.host}:{args.port}")
        print(f"Live HTTP MCP endpoint:               http://{args.host}:{args.port}/mcp")
        print(f"Auto-discovered resources:            {scan['total']} item(s) across {len(scan['roots'])} root(s): {roots_str}")
        if image_gen_cfg.enabled:
            print(f"Opt-in image-gen (`imagine`):         enabled ({image_gen_cfg.model}, quality={image_gen_cfg.quality})")
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
