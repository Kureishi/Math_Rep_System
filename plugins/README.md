# Plugins: your own modes, without touching the project

Any `*.py` file in this folder whose name does not start with `_` is loaded at startup and may add one or more modes. The built-in
modes work the same way (they are the files in `math_rep/modules/modes/`); a plugin is simply a mode that lives outside the repository's
tracked files (`plugins/*.py` is git-ignored, except the `_example*.py` files).

**To add one:** copy `_example_mode.py` to `my_mode.py`, edit it, restart the app. Fix `module="plugins.my_mode"` to match the file name.

A plugin file starts with `from math_rep.modules.mode_spec import ModeSpec` (before version 0.1 the import was `from modules.mode_spec import ModeSpec`: change that one line in a plugin you wrote earlier) and defines `MODE = ModeSpec(...)` (or `MODES = [...]` for several) and the page function it names (`function=...`). The
fields are documented in `math_rep/modules/mode_spec.py`. The page runs inside Streamlit like any other; it receives the LM Studio client if
`needs_client=True`.

**If a plugin is broken** the app still starts: that file is skipped and the reason is shown on the Health check page. A plugin cannot
reuse a built-in mode's label (the built-in wins).

**Order:** `order` sets the position within the sidebar section (built-ins are 10, 20, ... 240; plugins default to 5000, after them).

**Group:** `group` is the sidebar section: "Solve", "Science", "Simulation labs" or "Tools" (the default); any other name gets a section of its own after those.

**Installed with `pip install math-rep`?** The plugin folder is then `plugins/` inside the app's per-user folder, next to `data/` (see `modules/paths.py`; `MATH_REP_HOME` moves it), not this one.
