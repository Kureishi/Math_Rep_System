"""
🔢 Matrix workbench -- the page.

Sections, top to bottom: the matrices (cell grid with square brackets, spreadsheet, paste, upload, named matrices, parameters), then
four tabs: Operations (everything in modules/matrix_*: arithmetic, linear systems, eigen-decomposition and factorisations, matrix
functions and applications, calculus, linear ODEs), Expression (type `A*B - 2*C^T`), 3-way arrays (the "3D matrix"), and a Guide.

The page is a thin layer: the mathematics lives in Streamlit-free modules (matrix_core, matrix_framework, matrix_ops, matrix_decomp,
matrix_apps, matrix_calc, matrix_ode, matrix_arrays, matrix_expr, matrix_plots, matrix_links), each tested without a browser. What
the page adds is input handling, remembering the last result, and saying when it is out of date.
"""
import json
import secrets
from typing import Any

import streamlit as st

from math_rep.modules import matrix_core as mc
from math_rep.modules.matrix_catalog import OPERATIONS, by_category, run_operation
from math_rep.modules.matrix_expr import evaluate_expression, names_used
from math_rep.modules.matrix_framework import MatrixOpError, OpParam
from math_rep.ui import matrix_inputs as mi
from math_rep.ui.common import render_template_bar
from math_rep.ui.matrix_arrays_page import render_arrays_tab
from math_rep.ui.matrix_results import render_result


# ------------------------------------------------------------------------------------------ templates

def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    names = list(ss["mx_matrices"])
    payload: dict[str, Any] = {"mx_matrices": {n: mi.cells_json([n])[n] for n in names}, "mx_dims": {n: list(ss["mx_dims"][n]) for n in names},
                               "mx_params": ss.get("mx_params", ""), "mx_select": names[0], "mx_ver": {n: secrets.randbelow(10 ** 9) for n in names}}
    for n in names:
        payload[f"mx_rows_{n}"], payload[f"mx_cols_{n}"] = ss["mx_dims"][n]
    return payload


# ------------------------------------------------------------------------------------------ operations tab

def _param_widgets(op_key: str, params: tuple[OpParam, ...]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if not params:
        return values
    cols = st.columns(min(3, len(params)))
    for idx, p in enumerate(params):
        host = cols[idx % len(cols)]
        key = f"mx_p_{op_key}_{p.name}"
        if p.kind == "choice":
            values[p.name] = host.selectbox(p.label, list(p.choices), index=list(p.choices).index(p.default), key=key, help=p.help or None)
        elif p.kind == "int":
            values[p.name] = host.number_input(p.label, min_value=int(p.minimum) if p.minimum is not None else None, max_value=int(p.maximum) if p.maximum is not None else None,
                                               value=int(p.default), step=1, key=key, help=p.help or None)
        elif p.kind == "float":
            values[p.name] = host.number_input(p.label, min_value=p.minimum, max_value=p.maximum, value=float(p.default), key=key, format="%.6g", help=p.help or None)
        elif p.kind == "bool":
            values[p.name] = host.checkbox(p.label, value=bool(p.default), key=key, help=p.help or None)
        else:
            values[p.name] = host.text_input(p.label, value=str(p.default), key=key, help=p.help or None)
    return values


def _default_index(options: list[str], preferred: tuple[str, ...]) -> int:
    for want in preferred:
        if want in options:
            return options.index(want)
    return 0


def _fingerprint(op_key: str, a_name: str | None, b_name: str | None, pvals: dict[str, Any]) -> str:
    used = [n for n in (a_name, b_name) if n and n != "(none)"]
    return json.dumps({"op": op_key, "m": mi.cells_json(used), "p": pvals, "decl": st.session_state.get("mx_params", ""), "sub": mi.value_substitution()}, sort_keys=True, default=str)


def _operations_tab(params: list[str]) -> None:
    ss = st.session_state
    groups = by_category()
    cat_names = [c for c, _ in groups]
    if ss.get("mx_cat") not in cat_names:
        ss["mx_cat"] = cat_names[0]
    cat = st.selectbox("What do you want to do?", cat_names, key="mx_cat")
    ops = dict(groups)[cat]
    keys = [o.key for o in ops]
    if ss.get("mx_op") not in keys:
        ss["mx_op"] = keys[0]
    op_key = st.selectbox("Operation", keys, key="mx_op", format_func=lambda k: OPERATIONS[k].label)
    op = OPERATIONS[op_key]
    st.caption(op.description)
    names = list(ss["mx_matrices"])
    a_name = b_name = None
    cols = st.columns(2)
    if op.arity >= 1:
        a_name = cols[0].selectbox("A =", names, index=_default_index(names, ("A",)), key=f"mx_pick_a_{op_key}")
    if op.arity == 2:
        options = (["(none)"] if op.optional_b else []) + names
        pref = ("b", "x0") if op.second_label.lower().startswith(("b (", "x(0)", "b ")) or op.second_label.startswith("b") else ("B",)
        b_name = cols[1].selectbox(f"{op.second_label} =", options, index=_default_index(options, pref + ("B",)), key=f"mx_pick_b_{op_key}")
    pvals = _param_widgets(op_key, op.params)
    if st.button("Run", key="mx_run", type="primary"):
        with st.spinner("Working…"):
            try:
                a = mi.parse_matrix(a_name) if a_name else None
                b = mi.parse_matrix(b_name) if b_name and b_name != "(none)" else None
                res = run_operation(op_key, a, b, pvals, symbols=params)
                ss["mx_result"] = {"res": res, "op": op_key, "a": a, "b": b, "params": pvals, "symbols": params, "fp": _fingerprint(op_key, a_name, b_name, pvals)}
            except (MatrixOpError, mc.MatrixInputError) as exc:
                ss["mx_result"] = {"error": str(exc), "op": op_key, "fp": _fingerprint(op_key, a_name, b_name, pvals)}
    stored = ss.get("mx_result")
    if not stored:
        st.caption("Choose an operation and press Run. Every result comes with the working and with checks that are actually computed.")
        return
    if stored["fp"] != _fingerprint(op_key, a_name, b_name, pvals):
        st.warning("The matrices or settings have changed since this result was computed. Press Run to update it.")
    if stored.get("error"):
        st.error(stored["error"])
        if "needs numbers" in stored["error"]:
            st.caption("Tick 'Substitute these values into the matrices before running' in the parameter panel above, then run again.")
        return
    render_result(stored, "mxr")


# ------------------------------------------------------------------------------------------ expression tab

def _expression_tab(params: list[str]) -> None:
    ss = st.session_state
    ss.setdefault("mx_expr", "A*B - 2*B^T")
    env, bad = mi.all_matrices()
    st.text_input("Expression", key="mx_expr",
                  help="Names are your matrices (and parameters). + − * / ^ , A^T transpose, A^H conjugate transpose, A^-1 inverse, Id identity (sized automatically); "
                       "functions: inv, det, tr, rank, exp, kron, had, norm.")
    st.caption("Matrices: " + ", ".join(f"`{n}` ({m.rows}×{m.cols})" for n, m in env.items()) + (f" — parameters: {', '.join(params)}" if params else "") +
               ".  Examples: `A*B - 2*B^T`, `A^-1*b`, `A^3 + 2*Id`, `det(A*B)`, `kron(A, B)`, `exp(A)`.")
    for n, msg in bad.items():
        st.warning(f"{n} cannot be read: {msg}")
    if st.button("Evaluate", key="mx_expr_go", type="primary"):
        text = ss.get("mx_expr", "")
        try:
            res = evaluate_expression(text, env, params)
            ss["mx_expr_result"] = {"res": res, "op": "expression", "a": None, "params": {}, "symbols": params, "text": text}
        except MatrixOpError as exc:
            ss["mx_expr_result"] = {"error": str(exc), "text": text}
    stored = ss.get("mx_expr_result")
    if not stored:
        return
    if stored["text"] != ss.get("mx_expr", ""):
        st.warning("The expression has changed since this result was computed. Press Evaluate to update it.")
    if stored.get("error"):
        st.error(stored["error"])
        return
    unknown = [n for n in names_used(stored["text"]) if n not in env and n not in params]
    if unknown:
        st.warning(f"{', '.join(unknown)} is no longer defined.")
    render_result(stored, "mxe")


# ------------------------------------------------------------------------------------------ guide

def _guide() -> None:
    st.markdown("""
**Entering a matrix.** Pick a matrix (A, B, b, … — add your own), set rows × columns, and type into the cells. A cell may hold a number (`3`, `0.25`), a fraction (`1/3`),
a constant or function (`pi`, `sqrt(2)`, `exp(1)`, `I` for the imaginary unit) or, once declared under *Parameters*, a name (`a+1`, `t**2`). Decimals are read as the exact fractions
they were typed as (0.1 is 1/10), so the matrix stays exact. Larger matrices use the **Spreadsheet** style (also accepts a block pasted from Excel); the **Paste** box reads
`[[1,2],[3,4]]`, MATLAB `[1 2; 3 4]`, LaTeX `bmatrix` bodies and plain rows of numbers; **Named matrices** fills identity, rotations, Hilbert, Vandermonde, graph Laplacians,
a Markov chain, Pauli, DFT, a companion matrix and seeded random integers.

**Exact or numeric.** Small matrices with exact entries are computed exactly (fractions, radicals, parameters). Matrices above 6 × 6, or with computed decimals, use NumPy/SciPy,
and the result says so. Every result lists the checks that were run — recombining factors, substituting a solution back, comparing with an independent NumPy evaluation, testing
identities — with the numbers behind each verdict.

**Parameters.** Declare names (e.g. `a, t`) to keep a matrix symbolic: determinants, inverses and eigenvalues then come out as formulas. Calculus operations differentiate or integrate
with respect to them; for operations that need numbers, tick *Substitute these values* and give each a value.

**3-way arrays (the "3D matrix").** An array with rows, columns and depth is a rank-3 *tensor*, not a matrix: determinants and eigenvalues do not exist for it. The 3-way tab offers what does:
operations on every depth slice, unfoldings (turn it into a matrix, then use any matrix operation), mode products, and the Tucker (HOSVD) and CP decompositions, with cube and slice pictures.

**Honest limits.** Closed-form eigenvalues are only written out when they are short (an irreducible cubic or higher gets numeric values next to its exact polynomial). Only constant-coefficient
linear ODEs have a general closed form; for A(t) the closed form is used only after checking that A(t) commutes with itself at different times. A CP decomposition's rank is your choice,
not something the data decides.

**What each operation does:**
""")
    for cat, ops in by_category():
        st.markdown(f"*{cat}*")
        for o in ops:
            st.markdown(f"- **{o.label}** — {o.description}")


# ------------------------------------------------------------------------------------------ the page

def render_matrix_workbench_tab() -> None:
    st.subheader("🔢 Matrix workbench")
    st.caption("Enter matrices cell by cell, then solve, decompose, differentiate, integrate, visualise — with the working shown and every result checked. "
               "Includes 3-way arrays (a depth dimension).")
    mi.init_state()
    mi.apply_incoming()
    render_template_bar("matrix_workbench", _template_payload)
    mi.show_flash()
    params = mi.matrix_editor()
    tabs = st.tabs(["⚙️ Operations", "🧮 Expression", "🧊 3-way arrays", "📖 Guide"])
    with tabs[0]:
        _operations_tab(params)
    with tabs[1]:
        _expression_tab(params)
    with tabs[2]:
        render_arrays_tab(params)
    with tabs[3]:
        _guide()
