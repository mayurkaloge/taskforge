from __future__ import annotations

import argparse
import os
import webbrowser

import uvicorn

import agents.__main__
from agents.__main__ import build_toolsets, parse_tools
from agents.runtime import install_redaction
from agents.runtime.logs import configure_logging
from agents.ui import durable
from agents.ui.server import Studio, create_app
from agents.ui.users import Auth


def main() -> None:
    from agents.preflight import secrets

    parser = argparse.ArgumentParser(prog="python -m agents.ui", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tools", default="live", help="live, and the packs' settings as <setting>:<value>, comma-separated")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1", help="the address to listen on (default: this machine only); another needs sign-in")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=3, help="runs at the same time; more wait in a queue (default 3)")
    parser.add_argument("--daily-budget", type=float, default=5.0, help="USD per day across all UI runs; a run that could pass it is refused (default 5)")
    args = parser.parse_args()
    live, settings = parse_tools(args.tools)
    try:
        build_toolsets(frozenset(), ",".join(f"{k}:{v}" for k, v in settings.items()), {}, None)
    except (RuntimeError, ValueError) as e:
        parser.error(str(e))
    try:
        configure_logging()
    except ValueError as e:
        parser.error(str(e))
    try:
        durable.mode()
    except ValueError as e:
        parser.error(str(e))
    install_redaction(secrets())
    auth = Auth()
    if args.host not in ("127.0.0.1", "localhost", "::1") and auth.mode != "oidc":
        parser.error(f"--host {args.host} lets other machines in, and dev mode has no sign-in: set mode: oidc in "
                     "agents/config/users.yaml (or STUDIO_AUTH=oidc) first")
    if auth.mode == "oidc" and (missing := auth.oidc.missing()):
        parser.error(f"sign-in is on (mode: oidc) but not set up: set {missing} in .env")
    app = create_app(Studio(args.tools, secrets=secrets(), max_parallel=args.max_parallel, daily_budget=args.daily_budget,
                            db=os.environ.get("STUDIO_DB_URL", "").strip() or None, auth=auth))
    url = f"http://{'127.0.0.1' if args.host in ('127.0.0.1', 'localhost') else args.host}:{args.port}"
    print(f"Assistant Studio on {url} (sources: {'on' if live else 'off'}, settings: {settings or 'none'}, {args.max_parallel} runs at a time, "
          f"${args.daily_budget:.2f} a day, users: {auth.mode}). Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
