"""
Matrix workbench UI, part 1: GETTING MATRICES IN.

THE STATE. One dict, `mx_matrices`, maps a name (A, B, b, ...) to the grid of cell TEXTS (so a cell can hold `1/3`, `sqrt(2)`, `a+1`);
`mx_dims` holds the size currently shown. The store keeps entries that are outside the shown size, so shrinking a matrix and growing
it again brings the old entries back. Every cell widget carries a per-matrix VERSION in its key: anything that changes the content
from outside the grid (the library, a paste, an upload, "use result as matrix", an incoming hand-off) bumps the version, which
creates fresh widgets that read the new content -- Streamlit does not allow setting a widget's value after it has been drawn, and
this is the standard way round it. Changes made by the user typing go straight into the store as the page runs.

THE LOOK. The cell grid is drawn inside a keyed container (`st.container(key=...)` gives the element a CSS class) and two bracket
shapes are drawn with borders in `currentColor`, so the SQUARE BRACKETS follow the text colour in light and dark themes and need no
colour of their own. Larger matrices use the spreadsheet editor (st.data_editor), which also accepts a pasted block from Excel.

DEFERRED UPDATES. A button callback runs BEFORE the page is redrawn, so it may set widget values freely; the upload (which arrives
mid-run, after the size widgets exist) is therefore handed over through `mx_incoming` and a rerun, applied at the top of the next run.
"""
import re
from typing import Any

import pandas as pd
import streamlit as st
import sympy as sp

from math_rep.modules import matrix_core as mc
from math_rep.modules import matrix_links as ml
from math_rep.modules.matrix_framework import OPERATIONS

RESERVED_NAMES = frozenset({"Id", "T", "H", "inv", "det", "tr", "rank", "exp", "kron", "had", "norm", "sin", "cos", "tan", "log", "sqrt", "abs", "I", "E", "pi", "e"})
MATRIX_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,5}")
MAX_MATRICES = 8
MAX_BRACKET_GRID = 8
DEFAULTS: dict[str, list[list[str]]] = {"A": [["2", "1"], ["1", "3"]], "B": [["0", "1"], ["1", "0"]], "b": [["1"], ["2"]]}

BRACKET_CSS = """
<style>
/* Matrix workbench: square brackets drawn round the cell grid. currentColor follows the text colour in both themes. */
[class*="st-key-mx_bracket_"] { position: relative; padding: 0.5rem 1.3rem; margin: 0.4rem 0.8rem 0.8rem 0.8rem; }
[class*="st-key-mx_bracket_"]::before, [class*="st-key-mx_bracket_"]::after {
    content: ""; position: absolute; top: 0; bottom: 0; width: 0.75rem; border: 3px solid currentColor; pointer-events: none; }
[class*="st-key-mx_bracket_"]::before { left: 0; border-right: none; }
[class*="st-key-mx_bracket_"]::after { right: 0; border-left: none; }
[class*="st-key-mx_bracket_"] input { text-align: center; min-width: 2.2rem; }
</style>
"""


# ------------------------------------------------------------------------------------------ state

def init_state() -> None:
    ss = st.session_state
    if "mx_matrices" not in ss:
        ss["mx_matrices"] = {k: [row[:] for row in v] for k, v in DEFAULTS.items()}
        ss["mx_dims"] = {k: (len(v), len(v[0])) for k, v in DEFAULTS.items()}
    ss.setdefault("mx_params", "")
    ss.setdefault("mx_ver", {})
    ss.setdefault("mx_flash", [])
    ss.setdefault("mx_select", next(iter(ss["mx_matrices"])))


def flash(kind: str, message: str) -> None:
    """A message to show at the top of the next run (callbacks cannot draw)."""
    st.session_state.setdefault("mx_flash", []).append((kind, message))


def show_flash() -> None:
    for kind, msg in st.session_state.pop("mx_flash", []):
        {"error": st.error, "warning": st.warning, "success": st.success}.get(kind, st.info)(msg)


def ensure_size(name: str, rows: int, cols: int) -> list[list[str]]:
    """The stored cells for `name`, extended with zeros to at least rows × cols (never truncated)."""
    cells = st.session_state["mx_matrices"][name]
    for row in cells:
        row.extend("0" for _ in range(cols - len(row)))
    while len(cells) < rows:
        cells.append(["0"] * max(cols, len(cells[0]) if cells else cols))
    return cells


def set_matrix(name: str, cells: list[list[str]]) -> None:
    """Replace a matrix wholesale (library, paste, upload, result, hand-off): new content, new size, fresh widgets."""
    ss = st.session_state
    rows, cols = len(cells), len(cells[0])
    ss["mx_matrices"][name] = [[str(c) for c in r] for r in cells]
    ss["mx_dims"][name] = (rows, cols)
    ss[f"mx_rows_{name}"], ss[f"mx_cols_{name}"] = rows, cols
    ss["mx_ver"][name] = ss["mx_ver"].get(name, 0) + 1


def next_free_name() -> str:
    used = set(st.session_state["mx_matrices"])
    for cand in "ABCDEFGH":
        if cand not in used:
            return cand
    return ""


def valid_name(name: str, taken: set[str], params: list[str]) -> str | None:
    """An error message, or None when `name` can be used for a new matrix."""
    if not MATRIX_NAME.fullmatch(name or ""):
        return "A name is a letter followed by up to five letters, digits or underscores."
    if name in RESERVED_NAMES:
        return f"'{name}' is reserved (a function or constant in expressions)."
    if name in taken:
        return f"There is already a matrix called {name}."
    if name in params:
        return f"'{name}' is also a declared parameter."
    return None


def apply_incoming() -> None:
    """Apply a hand-off or upload (see matrix_links.payload) before any widget of this page exists."""
    ss = st.session_state
    inc = ss.pop(ml.INCOMING_KEY, None)
    if not inc:
        return
    try:
        for name, cells in inc.get("matrices", {}).items():
            if name not in ss["mx_matrices"] and len(ss["mx_matrices"]) >= MAX_MATRICES:
                continue
            ss["mx_matrices"].setdefault(name, [["0"]])
            set_matrix(name, cells)
        if "params" in inc and inc["params"] is not None:
            ss["mx_params"] = ", ".join(inc["params"]) if isinstance(inc["params"], list) else str(inc["params"])
        if inc.get("select") in ss["mx_matrices"]:
            ss["mx_select"] = inc["select"]
        op = inc.get("operation")
        if op in OPERATIONS:
            ss["mx_cat"] = OPERATIONS[op].category
            ss["mx_op"] = op
            for slot, key in (("pick_a", f"mx_pick_a_{op}"), ("pick_b", f"mx_pick_b_{op}")):
                if inc.get(slot) in ss["mx_matrices"]:
                    ss[key] = inc[slot]
        if inc.get("message"):
            flash("success", inc["message"])
    except (KeyError, ValueError, TypeError, IndexError):
        flash("warning", "Part of the incoming matrix could not be applied.")


def declared_params() -> list[str]:
    try:
        return mc.parse_symbol_names(st.session_state.get("mx_params", ""))
    except mc.MatrixInputError:
        return []


def value_substitution() -> dict[str, float]:
    """Parameter values to substitute, if the person asked for it (the checkbox in the parameter panel)."""
    ss = st.session_state
    if not ss.get("mx_subst"):
        return {}
    return {p: float(ss.get(f"mx_pv_{p}", 1.0)) for p in declared_params()}


def parse_matrix(name: str, substitute: bool = True) -> sp.Matrix:
    """The named matrix as SymPy (shown size only). Raises MatrixInputError with the cell that cannot be read."""
    ss = st.session_state
    if name not in ss["mx_matrices"]:
        raise mc.MatrixInputError(f"There is no matrix called {name}.")
    rows, cols = ss["mx_dims"][name]
    cells = ensure_size(name, rows, cols)
    m = mc.grid_to_matrix([row[:cols] for row in cells[:rows]], declared_params())
    vals = value_substitution() if substitute else {}
    return mc.substitute(m, vals) if vals else m


def all_matrices(substitute: bool = True) -> tuple[dict[str, sp.Matrix], dict[str, str]]:
    """(the matrices that read cleanly, {name: error} for those that do not)."""
    ok: dict[str, sp.Matrix] = {}
    bad: dict[str, str] = {}
    for name in st.session_state["mx_matrices"]:
        try:
            ok[name] = parse_matrix(name, substitute)
        except mc.MatrixInputError as exc:
            bad[name] = str(exc)
    return ok, bad


# ------------------------------------------------------------------------------------------ callbacks (run before the redraw)

def _cb_add() -> None:
    ss = st.session_state
    name = (ss.get("mx_new_name") or next_free_name()).strip()
    err = valid_name(name, set(ss["mx_matrices"]), declared_params())
    if err:
        flash("error", err)
        return
    if len(ss["mx_matrices"]) >= MAX_MATRICES:
        flash("error", f"At most {MAX_MATRICES} matrices.")
        return
    ss["mx_matrices"][name] = [["0", "0"], ["0", "0"]]
    set_matrix(name, [["0", "0"], ["0", "0"]])
    ss["mx_select"] = name
    ss["mx_new_name"] = ""


def _cb_delete(name: str) -> None:
    ss = st.session_state
    if len(ss["mx_matrices"]) <= 1:
        flash("warning", "Keep at least one matrix.")
        return
    ss["mx_matrices"].pop(name, None)
    ss["mx_dims"].pop(name, None)
    ss["mx_select"] = next(iter(ss["mx_matrices"]))


def _cb_library(name: str) -> None:
    ss = st.session_state
    key: str = ss["mx_lib_key"]
    entry = mc.LIBRARY[key]
    values = {p.name: ss.get(f"mx_lib_{key}_{p.name}", p.default) for p in entry.params}
    try:
        m = mc.build_library(key, **values)
    except mc.MatrixInputError as exc:
        flash("error", str(exc))
        return
    set_matrix(name, mc.matrix_to_cells(m))
    flash("success", f"{name} is now {entry.label.lower()} ({m.rows} × {m.cols}).")


def _cb_paste(name: str) -> None:
    ss = st.session_state
    try:
        cells = mc.parse_matrix_text(ss.get(f"mx_paste_{name}", ""))
    except mc.MatrixInputError as exc:
        flash("error", str(exc))
        return
    set_matrix(name, cells)
    flash("success", f"{name} is now {len(cells)} × {len(cells[0])}.")


def _cb_transpose(name: str) -> None:
    try:
        m = parse_matrix(name, substitute=False)
    except mc.MatrixInputError as exc:
        flash("error", str(exc))
        return
    set_matrix(name, mc.matrix_to_cells(m.T))


def _cb_clear(name: str) -> None:
    rows, cols = st.session_state["mx_dims"][name]
    set_matrix(name, mc.blank_cells(rows, cols))


# ------------------------------------------------------------------------------------------ the editor

def _grid_editor(name: str, rows: int, cols: int) -> None:
    ss = st.session_state
    ver = ss["mx_ver"].get(name, 0)
    cells = ensure_size(name, rows, cols)
    style = ss.get("mx_style", "Cell grid [ ]")
    if style == "Cell grid [ ]" and rows <= MAX_BRACKET_GRID and cols <= MAX_BRACKET_GRID:
        with st.container(key=f"mx_bracket_{name}"):
            for i in range(rows):
                columns = st.columns(cols, gap="small")
                for j in range(cols):
                    key = f"mx_cell_{name}_{ver}_{i}_{j}"
                    ss.setdefault(key, cells[i][j])
                    cells[i][j] = columns[j].text_input(f"{name}[{i + 1},{j + 1}]", key=key, label_visibility="collapsed", persist_state="session")
        return
    if style == "Cell grid [ ]":
        st.caption(f"A {rows} × {cols} matrix is too large for the bracket grid ({MAX_BRACKET_GRID} × {MAX_BRACKET_GRID} at most); the spreadsheet editor is used instead.")
    frame = pd.DataFrame([[cells[i][j] for j in range(cols)] for i in range(rows)], columns=[str(j + 1) for j in range(cols)], index=[str(i + 1) for i in range(rows)])
    edited = st.data_editor(frame, key=f"mx_ed_{name}_{ver}_{rows}x{cols}", num_rows="fixed", width="stretch", height=min(560, 36 * rows + 60),
                            )
    for i in range(rows):
        for j in range(cols):
            v = edited.iat[i, j]
            cells[i][j] = "0" if v is None or (isinstance(v, float) and v != v) else str(v)


def _library_panel(name: str) -> None:
    ss = st.session_state
    keys = list(mc.LIBRARY)
    ss.setdefault("mx_lib_key", keys[0])
    key = st.selectbox("Named matrix", keys, key="mx_lib_key", format_func=lambda k: mc.LIBRARY[k].label)
    entry = mc.LIBRARY[key]
    st.caption(entry.description)
    cols = st.columns(max(1, min(3, len(entry.params))))
    for idx, p in enumerate(entry.params):
        host = cols[idx % len(cols)]
        wkey = f"mx_lib_{key}_{p.name}"
        if p.kind == "int":
            host.number_input(p.label, min_value=int(p.minimum or 1), max_value=int(p.maximum or 60), value=int(p.default), step=1, key=wkey)
        elif p.kind == "choice":
            host.selectbox(p.label, list(p.choices), index=list(p.choices).index(p.default), key=wkey)
        else:
            host.text_input(p.label, value=str(p.default), key=wkey)
    st.button(f"Fill {name} with this", key="mx_lib_go", on_click=_cb_library, args=(name,), type="primary")


def _paste_panel(name: str) -> None:
    st.text_area("Paste a matrix", key=f"mx_paste_{name}", persist_state="session", height=110, placeholder="[[1, 2], [3, 4]]   or   [1 2; 3 4]   or   1 & 2 \\\\ 3 & 4   or rows of numbers",
                 help="Python/NumPy lists, MATLAB, LaTeX bmatrix bodies, or rows separated by commas, tabs or spaces (copy a block from a spreadsheet).")
    st.button(f"Read into {name}", key=f"mx_paste_go_{name}", on_click=_cb_paste, args=(name,))
    from math_rep.ui.common import check_upload_size
    up = st.file_uploader("…or upload a CSV / TXT file", type=["csv", "txt", "tsv"], key=f"mx_upload_{name}")
    if up is not None and check_upload_size(up):
        token = f"{up.name}:{up.size}"
        if st.session_state.get(f"mx_upload_seen_{name}") != token:
            try:
                cells = mc.parse_csv_bytes(up.getvalue())
            except mc.MatrixInputError as exc:
                st.error(str(exc))
                return
            st.session_state[f"mx_upload_seen_{name}"] = token
            st.session_state[ml.INCOMING_KEY] = {"matrices": {name: cells}, "message": f"{name} read from {up.name}: {len(cells)} × {len(cells[0])}."}
            st.rerun()


def parameter_panel() -> list[str]:
    """Declare parameter / variable names; optionally give them values. Returns the declared names."""
    ss = st.session_state
    st.text_input("Parameters / variables (names used in cells, e.g.  a, t  or  x, y)", key="mx_params",
                  help="Cells may then contain these names: a+1, t**2, x*y. Calculus operations differentiate or integrate with respect to them; numeric operations need values.")
    try:
        names = mc.parse_symbol_names(ss.get("mx_params", ""))
    except mc.MatrixInputError as exc:
        st.error(str(exc))
        return []
    clash = [n for n in names if n in ss["mx_matrices"]]
    if clash:
        st.error(f"{', '.join(clash)} is also the name of a matrix; rename one of them.")
    if names:
        with st.expander("Give the parameters values (for numeric operations)", expanded=bool(ss.get("mx_subst"))):
            st.checkbox("Substitute these values into the matrices before running an operation", key="mx_subst",
                        help="Leave this off to keep the parameters symbolic (determinants, inverses, eigenvalues, Jacobians and integrals then come out as formulas).")
            cols = st.columns(min(4, len(names)))
            for idx, p in enumerate(names):
                cols[idx % len(cols)].number_input(p, value=1.0, key=f"mx_pv_{p}", format="%.6g")
    return names


def matrix_editor() -> list[str]:
    """The whole input section. Returns the declared parameter names."""
    ss = st.session_state
    st.markdown(BRACKET_CSS, unsafe_allow_html=True)
    names_list = list(ss["mx_matrices"])
    if ss.get("mx_select") not in ss["mx_matrices"]:
        ss["mx_select"] = names_list[0]
    params = parameter_panel()
    top = st.columns([3, 1, 1])
    name = top[0].radio("Matrix to edit", names_list, horizontal=True, key="mx_select")
    top[1].text_input("New matrix name", key="mx_new_name", placeholder=next_free_name() or "-", label_visibility="visible", max_chars=6)
    top[2].button("➕ Add matrix", key="mx_add", on_click=_cb_add, help="Adds a 2 × 2 zero matrix with the name on the left (or the next free letter).", disabled=len(names_list) >= MAX_MATRICES)
    rows0, cols0 = ss["mx_dims"][name]
    ss.setdefault(f"mx_rows_{name}", rows0)
    ss.setdefault(f"mx_cols_{name}", cols0)
    size = st.columns([1, 1, 2])
    # persist_state="session": these widgets exist once per matrix, so choosing another matrix stops drawing them and Streamlit would
    # drop their values; seeding them again from session_state is not enough, because the browser then draws the re-created widget at
    # its default (Rows 1, Columns 1, blank cells) and the next run saves THAT over the real matrix. persist_state keeps the value
    # while the widget is not drawn and tells the browser to show it again on return.
    rows = int(size[0].number_input("Rows", 1, mc.MAX_DIM, step=1, key=f"mx_rows_{name}", persist_state="session"))
    cols = int(size[1].number_input("Columns", 1, mc.MAX_DIM, step=1, key=f"mx_cols_{name}", persist_state="session"))
    size[2].radio("Entry style", ["Cell grid [ ]", "Spreadsheet"], horizontal=True, key="mx_style", help="The bracket grid is for small matrices; the spreadsheet handles up to 60 × 60 and pastes from Excel.")
    ss["mx_dims"][name] = (rows, cols)
    _grid_editor(name, rows, cols)
    tools = st.columns(4)
    tools[0].button("Transpose", key=f"mx_tr_{name}", on_click=_cb_transpose, args=(name,), help=f"Replace {name} by its transpose.")
    tools[1].button("Clear to zeros", key=f"mx_clr_{name}", on_click=_cb_clear, args=(name,))
    tools[2].button(f"Delete {name}", key=f"mx_del_{name}", on_click=_cb_delete, args=(name,), disabled=len(names_list) <= 1)
    try:
        m = parse_matrix(name, substitute=False)
        status = "exact" if mc.is_exact(m) else "contains decimals computed numerically"
        free = mc.free_parameters(m)
        st.latex(rf"{name} = {mc.latex_matrix(m) if m.rows * m.cols <= 100 else r'\text{(too large to typeset; see the picture below)}'}")
        st.caption(f"{name} is {m.rows} × {m.cols}, {status}" + (f"; parameters: {', '.join(map(str, free))}" if free else "") + ".")
    except mc.MatrixInputError as exc:
        st.error(f"{name}: {exc}")
    with st.expander("Fill from a named matrix, or paste / upload"):
        t1, t2 = st.tabs(["Named matrices", "Paste or upload"])
        with t1:
            _library_panel(name)
        with t2:
            _paste_panel(name)
    return params


def cells_json(names: list[str]) -> dict[str, Any]:
    """The cells of the named matrices (shown size only), for fingerprints and templates."""
    ss = st.session_state
    out: dict[str, Any] = {}
    for n in names:
        if n in ss["mx_matrices"]:
            r, c = ss["mx_dims"][n]
            out[n] = [row[:c] for row in ensure_size(n, r, c)[:r]]
    return out
