"""Command-line interface for Iceberg Detector.

Provides CLI commands for config validation and dashboard launching.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def validate_config(config_path: str) -> int:
    """Validate configuration file.
    
    Args:
        config_path: Path to YAML configuration file.
        
    Returns:
        Exit code (0=success, 1=failure).
    """
    from iceberg_detector.config import load_config
    
    path = Path(config_path)
    if not path.exists():
        print(f"Error: Config file not found: {config_path}", file=sys.stderr)
        return 1
    
    try:
        config = load_config(path)
        print(f"✓ Configuration valid: {config_path}")
        print(f"  Exchanges: {len(config.exchanges)}")
        print(f"  Detection threshold: {config.detection.confidence_threshold}")
        return 0
    except Exception as e:
        print(f"✗ Configuration invalid: {e}", file=sys.stderr)
        return 1


def run_dashboard(host: str, port: int) -> int:
    """Run the visualization dashboard.
    
    Args:
        host: Host to bind to.
        port: Port to listen on.
        
    Returns:
        Exit code.
    """
    try:
        from dash import Dash, html
    except ImportError as exc:
        print(f"Dashboard requires dash: {exc}", file=sys.stderr)
        print("Install with: pip install dash", file=sys.stderr)
        return 1

    app = Dash(__name__)
    app.layout = html.Div(
        [
            html.H1("Iceberg Detector Dashboard"),
            html.P(
                "This dashboard provides a basic entry point. For full "
                "visualizations, run the examples in the examples/ directory."
            ),
            html.P(
                "Example: python examples/visualization_dashboard_example.py"
            ),
        ],
        style={"fontFamily": "Arial", "margin": "2rem"},
    )

    app.run_server(host=host, port=port, debug=False)
    return 0


def main() -> int:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="iceberg-detector",
        description="Iceberg Detector - Detect hidden iceberg orders in order books",
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # validate-config command
    validate_parser = subparsers.add_parser(
        "validate-config",
        help="Validate a configuration file",
    )
    validate_parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to YAML configuration file",
    )
    
    # dashboard command
    dashboard_parser = subparsers.add_parser(
        "dashboard",
        help="Run the visualization dashboard (not yet implemented)",
    )
    dashboard_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1)",
    )
    dashboard_parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Port to listen on (default: 8050)",
    )
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return 0
    
    if args.command == "validate-config":
        return validate_config(args.config)
    elif args.command == "dashboard":
        return run_dashboard(args.host, args.port)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
