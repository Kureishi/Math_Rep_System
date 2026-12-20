"""
Matrix workbench UI, part 2: SHOWING A RESULT.

Every operation returns the same `OpResult`, so one renderer draws them all, in this order: the operation written out with its
matrices (`[A][B] = [C]`), the verdict of the checks (with the numbers behind it), notes, the pictures that fit this result, the
working step by step, buttons to keep a result as a new matrix, exports, and the hand-offs to other modes.

The PICTURES are chosen by the result's `figures` hints and built lazily inside try/except: a picture that cannot be drawn for these
inputs (a parameter still symbolic, a matrix of the wrong size) says so in one line and never hides the result itself.
"""
from typing import Any

import numpy as np
import streamlit as st
import sympy as sp

from math_rep.modules import matrix_core as mc
from math_rep.modules import matrix_links as ml
from math_rep.modules import matrix_plots as mp
from math_rep.modules.matrix_framework import OpResult
from math_rep.ui import matrix_inputs as mi
from math_rep.ui.a11y import show_figure
from math_rep.ui.lab_common import render_checks, render_notes
from math_rep.ui.next_steps import render_next_steps


def _matrix_outputs(res: OpResult) -> dict[str, sp.Matrix]:
    """Matrix-valued results worth keeping separately (P, D, Q, L, U, ...), plus the main result."""
    out: dict[str, sp.Matrix] = {}
    if res.primary is not None:
        out["main result"] = res.primary
    for k, v in res.outputs.items():
        if isinstance(v, sp.MatrixBase) and v is not res.primary and v.rows * v.cols <= 400:
            out.setdefault(k, sp.Matrix(v))
    return out


def _cb_use(target: str, cells: list[list[str]]) -> None:
    ss = st.session_state
    if target == "(new matrix)":
        target = mi.next_free_name()
        if not target:
            mi.flash("error", f"At most {mi.MAX_MATRICES} matrices: delete one first.")
            return
        ss["mx_matrices"][target] = [["0"]]
    set_name = target
    mi.set_matrix(set_name, cells)
    ss["mx_select"] = set_name
    mi.flash("success", f"{set_name} is now {len(cells)} × {len(cells[0])}.")


def _figures(stored: dict[str, Any], res: OpResult) -> list[tuple[str, Any]]:
    """[(tab label, zero-argument builder)] for the pictures that fit this result."""
    a: sp.Matrix | None = stored.get("a")
    out: list[tuple[str, Any]] = []
    hints = list(res.figures)
    if "reduction" in hints and res.trace is not None:
        out.append(("🎞️ Row reduction animated", lambda: mp.reduction_figure(res.trace)))
    if "transform" in hints and a is not None and a.shape in ((2, 2), (3, 3)):
        out.append(("🔄 What the matrix does", lambda: mp.transform_2d_figure(a) if a.shape == (2, 2) else mp.transform_3d_figure(a)))
    if "phase" in hints and a is not None and a.shape == (2, 2):
        out.append(("🧭 Phase portrait", lambda: mp.phase_portrait_figure(a)))
    if "series" in hints and "t_values" in res.outputs:
        out.append(("📈 Solution over time", lambda: mp.series_figure(res.outputs["t_values"], res.outputs["X"], res.outputs.get("names"))))
        if "history" in res.outputs:
            n = res.outputs["history"].shape[1]
            out[-1] = ("📈 Distribution over time", lambda: mp.series_figure(np.arange(res.outputs["history"].shape[0]), res.outputs["history"], [f"state {i + 1}" for i in range(n)], "Probability of each state against the step number"))
    elif "series" in hints and "history" in res.outputs:
        n = res.outputs["history"].shape[1]
        out.append(("📈 Distribution over time", lambda: mp.series_figure(np.arange(res.outputs["history"].shape[0]), res.outputs["history"], [f"state {i + 1}" for i in range(n)], "Probability of each state against the step number")))
    if "eigenplane" in hints and "eigenvalues_numeric" in res.outputs:
        out.append(("🔵 Eigenvalues in the plane", lambda: mp.eigenplane_figure(res.outputs["eigenvalues_numeric"], res.outputs.get("gershgorin"))))
    if "singular" in hints and "singular_values" in res.outputs:
        out.append(("📊 Singular values", lambda: mp.singular_figure(res.outputs["singular_values"])))
    if "quadform" in hints and "symmetric_part" in res.outputs:
        out.append(("🗺️ Level curves", lambda: mp.quadform_figure(res.outputs["symmetric_part"])))
    if "surface" in hints and res.outputs.get("critical_points") is not None and a is not None:
        vars_ = [sp.Symbol(v.strip()) for v in str(stored["params"].get("variables", "")).split(",") if v.strip()]
        out.append(("⛰️ Surface and critical points", lambda: mp.surface_figure(a[0, 0], vars_, res.outputs["critical_points"])))
    if "sweep" in hints and "values" in res.outputs:
        out.append(("〰️ Eigenvalues vs parameter", lambda: mp.sweep_figure(res.outputs["values"], res.outputs["eigenvalues"], res.outputs["parameter"], res.outputs["crossings"])))
    if "modes" in hints and "modes" in res.outputs:
        out.append(("🎼 Mode shapes", lambda: mp.modes_figure(res.outputs["modes"], res.outputs["omega"])))
    if "scree" in hints and "ratio" in res.outputs:
        out.append(("📉 Variance explained", lambda: mp.scree_figure(res.outputs["ratio"])))
    if "scores" in hints and "scores" in res.outputs:
        out.append(("🔹 Scores", lambda: mp.scores_figure(res.outputs["scores"], res.outputs["loadings"], res.outputs["ratio"])))
    if "sparsity" in hints and a is not None:
        out.append(("▫️ Nonzero pattern", lambda: mp.sparsity_figure(a)))
    if res.primary is not None and res.primary.rows * res.primary.cols > 1 and not mc.free_parameters(res.primary):
        out.append(("🌡️ Result as a heat map", lambda: mp.heatmap_figure(res.primary, res.title)))
    return out


def _draw_pictures(stored: dict[str, Any], res: OpResult, prefix: str) -> None:
    figs = _figures(stored, res)
    if not figs:
        return
    tabs = st.tabs([label for label, _ in figs]) if len(figs) > 1 else [st.container()]
    for idx, (tab, (label, build)) in enumerate(zip(tabs, figs)):
        with tab:
            try:
                fig = build()
            except (mc.MatrixInputError, ValueError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                st.caption(f"This picture cannot be drawn for these inputs: {exc}")
                continue
            show_figure(fig, width="stretch", key=f"{prefix}_fig_{idx}")


def _exports(res: OpResult, prefix: str) -> None:
    m = res.primary
    if m is None:
        return
    with st.expander("Copy or download the result matrix"):
        t1, t2, t3 = st.tabs(["LaTeX", "NumPy / Python", "CSV"])
        with t1:
            st.code(mc.latex_matrix(m, digits=10), language="latex")
        with t2:
            if mc.free_parameters(m):
                st.code("import sympy as sp\nM = sp.Matrix(" + repr(m.tolist()).replace("'", "") + ")", language="python")
            else:
                try:
                    arr = mc.to_numpy(m)
                    st.code("import numpy as np\nM = np.array(" + np.array2string(arr, separator=", ", precision=12, max_line_width=100, threshold=10 ** 6) + ")", language="python")
                except mc.MatrixInputError as exc:
                    st.caption(str(exc))
        with t3:
            if mc.free_parameters(m):
                st.caption("A matrix with parameters has no CSV form: give the parameters values first.")
            else:
                try:
                    arr = mc.to_numpy(m)
                    text = "\n".join(",".join(f"{v.real:.12g}" if not np.iscomplexobj(arr) else f"{v}" for v in row) for row in arr)
                    st.download_button("⬇ Download CSV", text, file_name="matrix.csv", mime="text/csv", key=f"{prefix}_csv")
                except mc.MatrixInputError as exc:
                    st.caption(str(exc))


def render_result(stored: dict[str, Any], prefix: str = "mxr") -> None:
    res: OpResult = stored["res"]
    st.markdown(f"### {res.title}")
    st.caption("Exact arithmetic (fractions, radicals, parameters)." if res.exact else "Numeric (floating-point) result: values are rounded for display.")
    for eq in res.equations:
        st.latex(eq)
    render_checks(res.checks)
    render_notes(res.notes)
    _draw_pictures(stored, res, prefix)
    if res.steps:
        with st.expander(f"Show the working ({len(res.steps)} step{'s' if len(res.steps) != 1 else ''})"):
            for desc, latex in res.steps:
                st.markdown(desc)
                if latex:
                    st.latex(latex)
    keep = _matrix_outputs(res)
    if keep:
        c1, c2, c3 = st.columns([2, 2, 1])
        which = c1.selectbox("Keep as a matrix", list(keep), key=f"{prefix}_keep")
        names = list(st.session_state["mx_matrices"])
        target = c2.selectbox("…named", ["(new matrix)", *names], key=f"{prefix}_target", help="An existing name is overwritten.")
        chosen = keep[which]
        if chosen.rows <= mc.MAX_DIM and chosen.cols <= mc.MAX_DIM:
            c3.button("Use", key=f"{prefix}_use", on_click=_cb_use, args=(target, mc.matrix_to_cells(chosen)), width="stretch")
    _exports(res, prefix)
    steps = ml.for_result(stored.get("op", ""), stored.get("a"), stored.get("symbols", []), res.outputs)
    if steps:
        render_next_steps(steps, prefix)
