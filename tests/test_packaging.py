"""What `pip install math-rep` depends on: the dependency ranges, the packaged Streamlit config, the folders the app writes to, and the launcher."""
import re
import tomllib
from pathlib import Path

import pytest

from math_rep import launcher
from math_rep.modules import paths

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _pins(name: str) -> dict[str, str]:
    out = {}
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)", line.split("#")[0].strip())
        if m:
            out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return out


def _lower_bounds(requirements: list[str]) -> dict[str, str]:
    out = {}
    for spec in requirements:
        m = re.match(r"^([A-Za-z0-9_.\-]+)>=([^,]+),<", spec)
        assert m, f"{spec!r} needs the form name>=tested,<next-release"
        out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return out


def test_every_dependency_starts_at_the_version_requirements_txt_pins_and_none_is_missing():
    assert _lower_bounds(PYPROJECT["project"]["dependencies"]) == _pins("requirements.txt")


def test_the_api_extra_matches_requirements_api_txt():
    assert _lower_bounds(PYPROJECT["project"]["optional-dependencies"]["api"]) == {k: v for k, v in _pins("requirements-api.txt").items()}


def test_the_packaged_streamlit_config_is_the_one_streamlit_uses_from_a_checkout():
    assert (ROOT / "math_rep" / "ui" / "streamlit_config.toml").read_bytes() == (ROOT / ".streamlit" / "config.toml").read_bytes()


def test_the_wheel_installs_one_top_level_name_and_every_folder_of_it_is_a_package():
    """pip puts each top-level name in site-packages; `modules`, `ui` or `config` there would clash with other projects."""
    patterns = PYPROJECT["tool"]["setuptools"]["packages"]["find"]["include"]
    assert patterns == ["math_rep*"] and "py-modules" not in PYPROJECT["tool"]["setuptools"]
    shipped = {".".join(p.parent.relative_to(ROOT).parts) for p in (ROOT / "math_rep").rglob("__init__.py")}      # what setuptools' find would pick up
    assert {p.split(".")[0] for p in shipped} == {"math_rep"}
    folders_with_code = {".".join(f.parent.relative_to(ROOT).parts) for f in (ROOT / "math_rep").rglob("*.py") if "__pycache__" not in f.parts}
    assert folders_with_code == shipped, f"folders holding code but not packages (no __init__.py): {sorted(folders_with_code - shipped)}"
    assert PYPROJECT["project"]["scripts"]["math-rep"] == "math_rep.launcher:main"
    assert PYPROJECT["tool"]["setuptools"]["package-data"] == {"math_rep.ui": ["streamlit_config.toml"]}


def test_nothing_from_the_old_top_level_layout_is_left_beside_the_package():
    """Before 0.1 the code sat in top-level modules/, ui/, app.py, cli.py, config.py and api_server.py. Applying the new layout over an old clone adds math_rep/ but
    does not remove those, and a stale copy next to the package is imported by mistake and installed into site-packages next to math_rep."""
    old_files = {"api_server.py", "cli.py", "config.py", "math_rep_launcher.py"}
    old_folders = {"modules", "ui"}
    stale = sorted([f for f in old_files if (ROOT / f).exists()] + [d + "/" for d in old_folders if (ROOT / d).exists()])
    assert not stale, ("left over from the old layout, now inside math_rep/ -- delete them (git rm -r " + " ".join(stale) + "): " + ", ".join(stale))
    shim = (ROOT / "app.py").read_text(encoding="utf-8")                      # the one file that stays at the top, as a two-line launcher
    assert 'runpy.run_module("math_rep.app"' in shim


def test_streamlit_run_app_py_from_a_clone_renders_the_default_page():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    direct = AppTest.from_file(str(ROOT / "math_rep" / "app.py"), default_timeout=120)
    direct.run()
    assert any(h.value == "History" for h in at.header) and len(at.main) == len(direct.main) and len(at.sidebar) == len(direct.sidebar)   # the shim IS the app


def test_nothing_writes_beside_the_code_any_more():
    """A path built from __file__ + 'data' would land in site-packages once installed; math_rep/modules/paths.py is the one place that decides."""
    offenders = [str(p.relative_to(ROOT)) for p in (ROOT / "math_rep").rglob("*.py")
                 if re.search(r"parent(\.parent)+\s*/\s*[\"']data[\"']", p.read_text(encoding="utf-8"))]
    assert offenders == []


# ---------------------------------------------------------------------------------------------------- where the app keeps its files

def test_an_installed_copy_uses_a_per_user_folder_on_every_platform(tmp_path):
    home = tmp_path / "home"
    assert paths.user_data_dir("linux", {}, home) == home / ".local" / "share" / "math-rep"
    assert paths.user_data_dir("linux", {"XDG_DATA_HOME": "/x/data"}, home) == Path("/x/data") / "math-rep"
    assert paths.user_data_dir("darwin", {}, home) == home / "Library" / "Application Support" / "math-rep"
    assert paths.user_data_dir("win32", {"LOCALAPPDATA": "C:/Users/me/AppData/Local"}, home) == Path("C:/Users/me/AppData/Local") / "math-rep"
    assert paths.user_data_dir("win32", {}, home) == home / "AppData" / "Local" / "math-rep"


def test_a_source_checkout_keeps_its_data_and_plugins_beside_the_code(monkeypatch):
    monkeypatch.delenv("MATH_REP_HOME", raising=False)
    assert paths.is_source_checkout()
    assert paths.data_dir() == ROOT / "data" and paths.plugin_dir() == ROOT / "plugins"


def test_a_folder_without_the_project_files_is_not_a_checkout(tmp_path):
    assert not paths.is_source_checkout(tmp_path)


def test_math_rep_home_overrides_both(monkeypatch, tmp_path):
    monkeypatch.setenv("MATH_REP_HOME", str(tmp_path / "mine"))
    assert paths.data_dir() == tmp_path / "mine" / "data" and paths.plugin_dir() == tmp_path / "mine" / "plugins"


# ---------------------------------------------------------------------------------------------------- the math-rep command

def test_the_project_settings_become_streamlit_flags_and_the_persons_own_flags_come_last():
    flags = launcher.config_flags()
    assert flags[flags.index("--client.toolbarMode") + 1] == "viewer"
    assert flags[flags.index("--theme.light.primaryColor") + 1] == "#2E5EAA"
    assert flags[flags.index("--server.maxUploadSize") + 1] == "500"
    cmd = launcher.streamlit_command(["--server.port", "8600"])
    assert cmd[1:5] == ["-m", "streamlit", "run", str(launcher.APP)] and cmd[-2:] == ["--server.port", "8600"]
    assert launcher.APP.name == "app.py" and launcher.APP.is_file()


def test_booleans_are_written_the_way_streamlit_reads_them(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('[server]\nrunOnSave = true\n[theme]\nbase = "dark"\n', encoding="utf-8")
    assert launcher.config_flags(cfg) == ["--server.runOnSave", "true", "--theme.base", "dark"]


def test_the_command_line_tools_and_the_app_are_reached_through_one_command(monkeypatch, capsys):
    from math_rep import cli
    seen = {}
    monkeypatch.setattr(cli, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    assert launcher.main(["solve", "--text", "x"]) == 0 and seen["argv"] == ["solve", "--text", "x"]
    started = []
    monkeypatch.setattr(launcher, "run_app", lambda extra: started.append(extra) or 0)
    assert launcher.main([]) == 0 and launcher.main(["app", "--server.port", "1"]) == 0 and launcher.main(["--server.port", "2"]) == 0
    assert started == [[], ["--server.port", "1"], ["--server.port", "2"]]
    assert launcher.main(["--version"]) == 0 and "math-rep" in capsys.readouterr().out
    assert launcher.main(["--help"]) == 0 and "math-rep" in capsys.readouterr().out


def test_the_api_command_says_what_to_install_when_the_extra_is_missing(monkeypatch, capsys):
    import builtins
    real_import = builtins.__import__

    def no_uvicorn(name, *args, **kwargs):
        if name in ("uvicorn", "fastapi"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_uvicorn)
    assert launcher.main(["api"]) == 2 and "math-rep[api]" in capsys.readouterr().err
