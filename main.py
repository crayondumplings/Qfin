"""
main.py — Weekly entry point for the Regime Dashboard.

Runs the full pipeline (fetch → score → dashboard) and can optionally
launch the Dash web server.

Usage
-----
  python main.py                   # score BTC + Equities, print to terminal
  python main.py --refresh         # force re-fetch all data from APIs
  python main.py --serve           # score then launch dashboard
  python main.py --serve --debug   # dashboard with hot-reload
  python main.py --serve --port 8080
"""

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _run_scoring(force_refresh: bool = False) -> None:
    """Run the full scoring pipeline and print results to the terminal.

    Parameters
    ----------
    force_refresh : bool
        If True, bypass all local caches and re-fetch from APIs.
    """
    from scoring.composite_score import run_scoring, _print_score_table

    for asset in ("BTC", "EQUITIES"):
        print(f"\nRunning {asset} scoring pipeline ...")
        df = run_scoring(asset=asset, force_refresh=force_refresh)
        _print_score_table(df, last_n=4, asset=asset)


def _serve_dashboard(port: int = 8050, debug: bool = False) -> None:
    """Launch the Plotly Dash web dashboard.

    Parameters
    ----------
    port : int
        HTTP port to listen on.
    debug : bool
        Enable Dash hot-reload and debug mode.
    """
    from dashboard.app import app
    print(f"\nStarting Regime Dashboard on http://127.0.0.1:{port}")
    app.run(debug=debug, port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Regime Dashboard — weekly scoring pipeline and web server."
    )
    parser.add_argument(
        "--refresh", action="store_true",
        help="Force re-fetch all data from APIs, bypassing caches.",
    )
    parser.add_argument(
        "--serve", action="store_true",
        help="Launch the Plotly Dash web dashboard after scoring.",
    )
    parser.add_argument(
        "--port", type=int, default=8050,
        help="Dashboard port (default: 8050). Only used with --serve.",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable Dash debug/hot-reload mode. Only used with --serve.",
    )
    args = parser.parse_args()

    _run_scoring(force_refresh=args.refresh)

    if args.serve:
        _serve_dashboard(port=args.port, debug=args.debug)
