"""
Matrix workbench UI, part 3: THE 3-WAY ARRAY ("3D matrix") SECTION.

The array is edited as DEPTH SLICES: a tab per slice, each an ordinary cell grid, so entering a 3 × 4 × 2 array is entering two 3 × 4
matrices. The section says plainly that a 3-way array is a tensor, not a matrix (no determinant or eigenvalues), shows it as coloured
cubes and as a slider through the slices, and offers the operations that exist for it (modules/matrix_arrays.py).

State follows the same rules as the matrix editor (ui/matrix_inputs.py): cell texts in a store that keeps entries outside the shown
size; a version in every cell's key to create fresh widgets when the content is replaced from outside the grid.
"""
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp

from math_rep.modules import matrix_core as mc
from math_rep.modules import matrix_plots as mp
from math_rep.modules.matrix_arrays import ARRAY_LIBRARY, ARRAY_OPERATIONS, MAX_ARRAY_ENTRIES, build_array, run_array_operation, to_array
from math_rep.modules.matrix_framework import MatrixOpError, OpResult
from math_rep.ui import matrix_inputs as mi
from math_rep.ui.a11y import show_figure
from math_rep.ui.lab_common import render_checks, render_notes

MAX_BRACKET_ARRAY = 6
DEFAULT_ARRAY = [[["1", "2", "0"], ["0", "1", "3"]], [["4", "0", "1"], ["2", "5", "0"]]]       # 2 slices of 2 × 3


def init() -> None:
    ss = st.session_state
    if "mx_array" not in ss:
        ss["mx_array"] = [[row[:] for row in sl] for sl in DEFAULT_ARRAY]
        ss["mx_adims"] = (2, 3, 2)
    ss.setdefault("mx_aver", 0)


def set_array(slices: list[list[list[str]]]) -> None:
    ss = st.session_state
    r, c, d = len(slices[0]), len(slices[0][0]), len(slices)
    ss["mx_array"] = [[[str(x) for x in row] for row in sl] for sl in slices]
    ss["mx_adims"] = (r, c, d)
    ss["mx_arows"], ss["mx_acols"], ss["mx_adepth"] = r, c, d
    ss["mx_aver"] = ss.get("mx_aver", 0) + 1


def _ensure(r: int, c: int, d: int) -> list[list[list[str]]]:
    store = st.session_state["mx_array"]
    for sl in store:
        for row in sl:
            row.extend("0" for _ in range(c - len(row)))
        while len(sl) < r:
            sl.append(["0"] * max(c, len(sl[0]) if sl else c))
    while len(store) < d:
        store.append([["0"] * c for _ in range(r)])
    return store


def _cb_library() -> None:
    ss = st.session_state
    kind = ss.get("mx_alib_kind", "zeros")
    try:
        slices = build_array(kind, int(ss.get("mx_alib_r", 3)), int(ss.get("mx_alib_c", 3)), int(ss.get("mx_alib_d", 3)), low=int(ss.get("mx_alib_low", -5)),
                             high=int(ss.get("mx_alib_high", 5)), seed=int(ss.get("mx_alib_seed", 1)), a=str(ss.get("mx_alib_a", "1, 2, 3")),
                             b=str(ss.get("mx_alib_b", "1, 0, -1")), c=str(ss.get("mx_alib_vc", "1, 2")))
    except mc.MatrixInputError as exc:
        mi.flash("error", str(exc))
        return
    set_array([mc.matrix_to_cells(m) for m in slices])
    mi.flash("success", f"The array is now {ARRAY_LIBRARY[kind][0].lower()} of size {slices[0].rows} × {slices[0].cols} × {len(slices)}.")


def _cb_paste() -> None:
    from math_rep.modules.matrix_core import parse_array_text
    try:
        slices = parse_array_text(st.session_state.get("mx_apaste", ""))
        mc.stack_to_matrices(slices, mi.declared_params())
    except mc.MatrixInputError as exc:
        mi.flash("error", str(exc))
        return
    set_array(slices)
    mi.flash("success", f"Read {len(slices)} slice(s) of {len(slices[0])} × {len(slices[0][0])}.")


def _cb_use_array(slices: list[list[list[str]]]) -> None:
    set_array(slices)
    mi.flash("success", "The result array is now the working array.")


def _cb_use_matrix(target: str, cells: list[list[str]]) -> None:
    ss = st.session_state
    if target == "(new matrix)":
        target = mi.next_free_name()
        if not target:
            mi.flash("error", f"At most {mi.MAX_MATRICES} matrices: delete one first.")
            return
        ss["mx_matrices"][target] = [["0"]]
    mi.set_matrix(target, cells)
    mi.flash("success", f"{target} is now {len(cells)} × {len(cells[0])}: choose it in the matrix editor above.")


def _slice_grid(k: int, r: int, c: int, ver: int, store: list[list[list[str]]]) -> None:
    ss = st.session_state
    cells = store[k]
    if r <= MAX_BRACKET_ARRAY and c <= MAX_BRACKET_ARRAY and ss.get("mx_style", "Cell grid [ ]") == "Cell grid [ ]":
        with st.container(key=f"mx_bracket_arr{k}"):
            for i in range(r):
                columns = st.columns(c, gap="small")
                for j in range(c):
                    key = f"mx_acell_{ver}_{k}_{i}_{j}"
                    ss.setdefault(key, cells[i][j])
                    cells[i][j] = columns[j].text_input(f"T[{i + 1},{j + 1},{k + 1}]", key=key, label_visibility="collapsed")
        return
    frame = pd.DataFrame([[cells[i][j] for j in range(c)] for i in range(r)], columns=[str(j + 1) for j in range(c)], index=[str(i + 1) for i in range(r)])
    edited = st.data_editor(frame, key=f"mx_aed_{ver}_{k}_{r}x{c}", num_rows="fixed", width="stretch", height=min(480, 36 * r + 60))
    for i in range(r):
        for j in range(c):
            v = edited.iat[i, j]
            cells[i][j] = "0" if v is None or (isinstance(v, float) and v != v) else str(v)


def _editor() -> list[sp.Matrix] | None:
    ss = st.session_state
    r0, c0, d0 = ss["mx_adims"]
    ss.setdefault("mx_arows", r0)
    ss.setdefault("mx_acols", c0)
    ss.setdefault("mx_adepth", d0)
    cols = st.columns(3)
    r = int(cols[0].number_input("Rows", 1, mc.MAX_DIM, step=1, key="mx_arows"))
    c = int(cols[1].number_input("Columns", 1, mc.MAX_DIM, step=1, key="mx_acols"))
    d = int(cols[2].number_input("Depth (slices)", 1, mc.MAX_DEPTH, step=1, key="mx_adepth"))
    if r * c * d > MAX_ARRAY_ENTRIES:
        st.error(f"{r} × {c} × {d} = {r * c * d} entries; the limit is {MAX_ARRAY_ENTRIES}.")
        return None
    ss["mx_adims"] = (r, c, d)
    store = _ensure(r, c, d)
    ver = ss["mx_aver"]
    st.markdown(mi.BRACKET_CSS, unsafe_allow_html=True)
    tabs = st.tabs([f"slice k = {k + 1}" for k in range(d)])
    for k, tab in enumerate(tabs):
        with tab:
            _slice_grid(k, r, c, ver, store)
    shown = [[row[:c] for row in store[k][:r]] for k in range(d)]
    try:
        return mc.stack_to_matrices(shown, mi.declared_params())
    except mc.MatrixInputError as exc:
        st.error(str(exc))
        return None


def _fill_panel() -> None:
    t1, t2 = st.tabs(["Named arrays", "Paste"])
    with t1:
        kind = st.selectbox("Array", list(ARRAY_LIBRARY), key="mx_alib_kind", format_func=lambda k: ARRAY_LIBRARY[k][0])
        st.caption(ARRAY_LIBRARY[kind][1])
        c = st.columns(3)
        c[0].number_input("Rows", 1, 20, 3, key="mx_alib_r")
        c[1].number_input("Columns", 1, 20, 3, key="mx_alib_c")
        c[2].number_input("Depth", 1, mc.MAX_DEPTH, 3, key="mx_alib_d")
        if kind == "random_int":
            e = st.columns(3)
            e[0].number_input("Lowest", -1000, 1000, -5, key="mx_alib_low")
            e[1].number_input("Highest", -1000, 1000, 5, key="mx_alib_high")
            e[2].number_input("Seed", 0, 10 ** 6, 1, key="mx_alib_seed")
        if kind == "rank1":
            v = st.columns(3)
            v[0].text_input("a (length = rows)", "1, 2, 3", key="mx_alib_a")
            v[1].text_input("b (length = columns)", "1, 0, -1", key="mx_alib_b")
            v[2].text_input("c (length = depth)", "1, 2, 3", key="mx_alib_vc")
        st.button("Fill the array", key="mx_alib_go", on_click=_cb_library, type="primary")
    with t2:
        st.text_area("Slices separated by a blank line (or a line of ---)", key="mx_apaste", height=130,
                     placeholder="1 2 3\n4 5 6\n\n7 8 9\n0 1 2        or a nested list  [[[1,2],[3,4]],[[5,6],[7,8]]]  (depth first)")
        st.button("Read the slices", key="mx_apaste_go", on_click=_cb_paste)


def _array_pictures(slices: list[sp.Matrix], key: str) -> None:
    try:
        arr = to_array(slices)
    except (MatrixOpError, mc.MatrixInputError) as exc:
        st.caption(f"Pictures need numbers: {exc}")
        return
    if np.iscomplexobj(arr):
        st.caption("Pictures are drawn for real arrays.")
        return
    t1, t2 = st.tabs(["🧊 Cubes", "🎞️ Slice by slice"])
    with t1:
        hide = st.checkbox("Hide cells equal to 0", value=True, key=f"{key}_hide") if arr.size <= 1000 else False
        show_figure(mp.array_cubes_figure(arr, hide_zeros=hide), width="stretch", key=f"{key}_cubes")
    with t2:
        show_figure(mp.slices_figure(arr), width="stretch", key=f"{key}_slices")


def _result_view(stored: dict[str, Any]) -> None:
    res: OpResult = stored["res"]
    st.markdown(f"### {res.title}")
    st.caption("Exact arithmetic." if res.exact else "Numeric (floating-point) result.")
    for eq in res.equations:
        st.latex(eq)
    render_checks(res.checks)
    render_notes(res.notes)
    arr_out = res.outputs.get("array")
    if arr_out:
        st.markdown("**Result array**")
        _array_pictures(arr_out, "mx_ares")
        st.button("Use the result as the working array", key="mx_ause", on_click=_cb_use_array, args=([mc.matrix_to_cells(m) for m in arr_out],))
    if res.primary is not None and isinstance(res.primary, sp.MatrixBase):
        names = list(st.session_state["mx_matrices"])
        c1, c2 = st.columns([3, 1])
        target = c1.selectbox("Keep the result matrix as", ["(new matrix)", *names], key="mx_ause_target")
        c2.button("Use", key="mx_ause_m", on_click=_cb_use_matrix, args=(target, mc.matrix_to_cells(res.primary)), width="stretch")
    if res.steps:
        with st.expander(f"Show the working ({len(res.steps)} step{'s' if len(res.steps) != 1 else ''})"):
            for desc, latex in res.steps:
                st.markdown(desc)
                if latex:
                    st.latex(latex)


def render_arrays_tab(params: list[str]) -> None:
    ss = st.session_state
    init()
    st.info("A 3D 'matrix' is really a **3-way array** (a rank-3 tensor): it has rows, columns and depth. It has no determinant, inverse or eigenvalues, so none are offered. "
            "What it does have: operations on every depth slice, unfoldings that turn it into an ordinary matrix, mode products, and the Tucker and CP decompositions.")
    slices = _editor()
    with st.expander("Fill the array from a named array, or paste"):
        _fill_panel()
    if slices is None:
        return
    r, c, d = slices[0].rows, slices[0].cols, len(slices)
    st.caption(f"{r} × {c} × {d} array ({r * c * d} entries); entry T[i, j, k] is row i, column j of slice k.")
    _array_pictures(slices, "mx_acur")

    st.markdown("#### Operations")
    keys = list(ARRAY_OPERATIONS)
    op_key = st.selectbox("Operation", keys, key="mx_aop", format_func=lambda k: ARRAY_OPERATIONS[k].label)
    op = ARRAY_OPERATIONS[op_key]
    st.caption(op.description)
    pvals: dict[str, Any] = {}
    if op.params:
        pcols = st.columns(min(3, len(op.params)))
        for idx, p in enumerate(op.params):
            host = pcols[idx % len(pcols)]
            wkey = f"mx_ap_{op_key}_{p.name}"
            if p.kind == "choice":
                pvals[p.name] = host.selectbox(p.label, list(p.choices), index=list(p.choices).index(p.default), key=wkey)
            elif p.kind == "int":
                pvals[p.name] = host.number_input(p.label, min_value=int(p.minimum if p.minimum is not None else 0), max_value=int(p.maximum if p.maximum is not None else 100), value=int(p.default), step=1, key=wkey)
            elif p.kind == "float":
                pvals[p.name] = host.number_input(p.label, value=float(p.default), key=wkey)
            elif p.kind == "bool":
                pvals[p.name] = host.checkbox(p.label, value=bool(p.default), key=wkey)
            else:
                pvals[p.name] = host.text_input(p.label, value=str(p.default), key=wkey)
    mat_name = None
    if op.needs_matrix:
        names = list(ss["mx_matrices"])
        mat_name = st.selectbox(f"{op.matrix_label} =", names, key=f"mx_amat_{op_key}", help="One of the matrices defined above.")
    if st.button("Run", key="mx_arun", type="primary"):
        try:
            umat = mi.parse_matrix(mat_name) if mat_name else None
            res = run_array_operation(op_key, slices, umat, pvals)
            ss["mx_aresult"] = {"res": res, "op": op_key}
        except (MatrixOpError, mc.MatrixInputError) as exc:
            ss["mx_aresult"] = {"error": str(exc), "op": op_key}
    stored = ss.get("mx_aresult")
    if stored:
        if stored.get("error"):
            st.error(stored["error"])
        else:
            _result_view(stored)
