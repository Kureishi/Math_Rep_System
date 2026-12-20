"""The `math-rep` command, installed by `pip install math-rep` (also `python -m math_rep`).

    math-rep                      open the web app (Streamlit), with the project's theme and upload limit applied
    math-rep --server.port 8600   anything else is passed to `streamlit run` (these override the project's own settings)
    math-rep solve|montecarlo|replay ...   the command-line tools in cli.py (batch runs and scripts, no browser)
    math-rep api [--host H] [--port P]     the REST server (needs: pip install "math-rep[api]")
    math-rep --version | --help

The project's Streamlit settings live in ui/streamlit_config.toml (a copy of .streamlit/config.toml, kept equal by a test): Streamlit reads a
config file only from the folder it is started in, which for an installed copy is wherever the person happens to be, so the settings are
passed as `--section.key value` flags instead.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent          # the math_rep package folder
APP = HERE / "app.py"
CONFIG = HERE / "ui" / "streamlit_config.toml"
CLI_COMMANDS = ("solve", "montecarlo", "replay")
USAGE = __doc__.split("\n\n")[0] + "\n"


def version() -> str:
    try:
        return metadata.version("math-rep")
    except metadata.PackageNotFoundError:
        return "unknown (running from a source checkout)"


def _flatten(table: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for key, value in table.items():
        name = f"{prefix}{key}"
        out += _flatten(value, f"{name}.") if isinstance(value, dict) else [(name, value)]
    return out


def config_flags(path: Path = CONFIG) -> list[str]:
    """The packaged Streamlit config as `--theme.light.primaryColor #2E5EAA`-style flags."""
    flags: list[str] = []
    for key, value in _flatten(tomllib.loads(path.read_text(encoding="utf-8"))):
        flags += [f"--{key}", str(value).lower() if isinstance(value, bool) else str(value)]
    return flags


def streamlit_command(extra: list[str] | None = None) -> list[str]:
    """`streamlit run app.py` with the project's settings first, so a flag the person passes later wins."""
    return [sys.executable, "-m", "streamlit", "run", str(APP), *config_flags(), *(extra or [])]


def run_app(extra: list[str]) -> int:
    try:
        return subprocess.call(streamlit_command(extra))
    except KeyboardInterrupt:
        return 130


def run_api(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="math-rep api", description="Serve the REST API (math_rep/api_server.py).")
    parser.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1: reachable from this computer only")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        import fastapi  # noqa: F401
        import uvicorn
    except ImportError:
        print('The REST API needs two more packages: pip install "math-rep[api]"', file=sys.stderr)
        return 2
    uvicorn.run("math_rep.api_server:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    if argv and argv[0] in ("-V", "--version"):
        print(f"math-rep {version()}")
        return 0
    if argv and argv[0] in CLI_COMMANDS:
        from math_rep.cli import main as cli_main
        return cli_main(argv)
    if argv and argv[0] == "api":
        return run_api(argv[1:])
    return run_app(argv[1:] if argv and argv[0] == "app" else argv)


if __name__ == "__main__":
    raise SystemExit(main())
