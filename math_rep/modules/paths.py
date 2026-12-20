"""Where the app keeps what it writes (the databases, the log) and where it looks for your own plugin modes.

  source checkout, or `pip install -e .`   the project folder itself: data/ and plugins/ beside the code (unchanged from running it with `streamlit run app.py`)
  installed from PyPI                      a per-user folder, because the code then lives in site-packages, which is often read-only and is wiped by an upgrade:
                                             Windows  %LOCALAPPDATA%\\math-rep       macOS  ~/Library/Application Support/math-rep
                                             Linux    $XDG_DATA_HOME/math-rep  (default ~/.local/share/math-rep)
  either way                               set MATH_REP_HOME to use a folder of your choosing (it then holds data/ and plugins/)

Streamlit-free; nothing is created here (the modules that write create their own folders).
"""
import os
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent       # .../math_rep
ROOT = PACKAGE_DIR.parent                                   # the project folder, when this is a source checkout
APP_DIR_NAME = "math-rep"


def is_source_checkout(root: Path = ROOT) -> bool:
    """True when the code sits in a project folder (a git clone or an editable install), False when it is installed into site-packages."""
    return (root / "pyproject.toml").is_file() and (root / "math_rep" / "modules" / "modes").is_dir()


def user_data_dir(platform: str | None = None, env: dict[str, str] | None = None, home: Path | None = None) -> Path:
    """The per-user folder for an installed copy (arguments exist so every platform can be tested on any machine)."""
    platform = platform or sys.platform
    env = dict(os.environ) if env is None else env
    home = home or Path.home()
    if platform.startswith("win"):
        return Path(env.get("LOCALAPPDATA") or home / "AppData" / "Local") / APP_DIR_NAME
    if platform == "darwin":
        return home / "Library" / "Application Support" / APP_DIR_NAME
    return Path(env.get("XDG_DATA_HOME") or home / ".local" / "share") / APP_DIR_NAME


def app_home() -> Path:
    override = os.environ.get("MATH_REP_HOME")
    if override:
        return Path(override).expanduser()
    return ROOT if is_source_checkout() else user_data_dir()


def data_dir() -> Path:
    return app_home() / "data"


def plugin_dir() -> Path:
    return app_home() / "plugins"
