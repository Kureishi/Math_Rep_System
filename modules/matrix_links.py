"""
Matrix workbench, part 12: LINKS TO THE OTHER MODES -- Streamlit-free.

A matrix is rarely the end of a problem. This module decides, from what is on the workbench, which other modes can take it further,
and builds the inputs to prefill there (the same NextStep mechanism the rest of the app uses: a button navigates to the mode with its
widgets already filled in). Only hand-offs that are REAL are offered -- the destination has an input that accepts the data:

  Tensor calculus            a symmetric matrix as a METRIC g_ij (entries may use the declared coordinates): Christoffel symbols,
                             Riemann and Ricci curvature;
  Circuits & control lab     a state matrix A: its characteristic polynomial det(sI − A) is the denominator of any single-input,
                             single-output system built on it, so it can be opened as a "custom transfer function" plant (step
                             response, Bode, margins, PID tuning);
  Curve fitting              a two-column data matrix as (x, y) data to fit;
  Discover equations         a simulated trajectory x(t) of x' = A x, so that sparse regression can try to recover A from data;
  (the other direction)      a solved linear system in the word-problem solver opens here as A x = b (`for_linear_system`).

The destinations are found through the mode registry by their page module, so a renamed or missing mode simply drops its button.
The workbench side of an incoming hand-off is one dict, `payload`, applied by ui/matrix.py before its widgets exist.
"""
from typing import Any

import numpy as np
import sympy as sp

from modules import next_steps as ns
from modules.matrix_core import MAX_DIM, free_parameters, is_exact, matrix_to_cells, to_numpy

PAGE_MATRIX = "ui.matrix"
PAGE_TENSOR = "ui.tensor"
PAGE_CIRCUITS = "ui.circuits"
PAGE_FIT = "ui.curve_fitting"
INCOMING_KEY = "mx_incoming"
MAX_METRIC_DIM = 4


def payload(matrices: dict[str, sp.Matrix], params: list[str], *, select: str = "A", operation: str | None = None, pick: tuple[str, str | None] | None = None) -> dict[str, Any]:
    """What the workbench receives: named matrices as cell text, the declared parameter names, which matrix to show first, and
    (optionally) the operation to preselect and which matrices it takes as A and B. JSON-friendly on purpose."""
    out: dict[str, Any] = {"matrices": {name: matrix_to_cells(m) for name, m in matrices.items()}, "params": list(params), "select": select, "operation": operation}
    if pick is not None:
        out["pick_a"], out["pick_b"] = pick
    return out


def _step(key: str, label: str, reason: str, page: str, prefill: dict[str, Any]) -> ns.NextStep | None:
    try:
        return ns.NextStep(key, label, reason, ns.mode_for(page), prefill)
    except KeyError:                       # the destination mode is not installed: do not offer it
        return None


def for_linear_system(a: sp.Matrix, b: sp.Matrix, symbols: list[str] | None = None) -> list[ns.NextStep]:
    """Under the word-problem solver's A x = b view: open the system here (steps, rank, Cramer's rule, row-reduction animation)."""
    if a.rows > MAX_DIM or a.cols > MAX_DIM:
        return []
    params = sorted({str(s) for e in list(a) + list(b) for s in e.free_symbols})
    step = _step("workbench", "🔢 Open in the Matrix workbench",
                 "the same system as A x = b, with the row reduction shown step by step, the rank test, Cramer's rule and a picture of what A does",
                 PAGE_MATRIX, {INCOMING_KEY: payload({"A": a, "B": b}, params, select="A", operation="solve", pick=("A", "B"))})
    return [step] if step else []


def _is_symmetric(a: sp.Matrix) -> bool:
    return a.rows == a.cols and (a - a.T).applyfunc(sp.simplify).is_zero_matrix


def metric_step(a: sp.Matrix, params: list[str]) -> ns.NextStep | None:
    """A symmetric matrix as a metric: constant entries get coordinates x1, x2, …; entries in declared symbols use those as coordinates."""
    n = a.rows
    if a.rows != a.cols or not 2 <= n <= MAX_METRIC_DIM or not is_exact(a) or not _is_symmetric(a):
        return None
    free = [str(s) for s in free_parameters(a)]
    if free:
        coords = [p for p in params if p in free]
        if len(coords) != n or set(free) - set(coords):
            return None
        coords = [p for p in params if p in coords]
    else:
        coords = [f"x{i + 1}" for i in range(n)]
    prefill: dict[str, Any] = {"tensor_coords": ", ".join(coords)}
    for i in range(n):
        for j in range(n):
            prefill[f"metric_{i}_{j}"] = sp.sstr(a[i, j])
    return _step("metric", "🧮 Use as a metric in Tensor calculus",
                 "a symmetric matrix defines a metric g_ij: the Christoffel symbols and curvature follow (a constant metric is flat)", PAGE_TENSOR, prefill)


def plant_step(a: sp.Matrix) -> ns.NextStep | None:
    """det(sI − A) as the denominator of a custom transfer function."""
    n = a.rows
    if a.rows != a.cols or not 1 <= n <= 8 or free_parameters(a):
        return None
    try:
        coeffs = np.array(sp.Poly(a.charpoly(sp.Symbol("s")).as_expr(), sp.Symbol("s")).all_coeffs(), dtype=complex)
    except (TypeError, ValueError):
        return None
    if np.max(np.abs(coeffs.imag)) > 1e-9:
        return None
    den = " ".join(f"{c:.10g}" for c in coeffs.real)
    return _step("plant", "🔌 Open its characteristic polynomial as a plant (Circuits & control)",
                 "det(sI − A) is the denominator of any single-input, single-output system with state matrix A: step response, Bode plot, margins and PID tuning follow",
                 PAGE_CIRCUITS, {"ck_plant_kind": "Custom transfer function", "ck_p_num": "1", "ck_p_den": den})


def fit_step(a: sp.Matrix) -> ns.NextStep | None:
    """A two-column numeric matrix as (x, y) data."""
    if a.cols != 2 or not 4 <= a.rows <= ns.MAX_CSV_ROWS or free_parameters(a):
        return None
    try:
        arr = to_numpy(a)
    except ValueError:
        return None
    if np.iscomplexobj(arr):
        return None
    return _step("fit", "📈 Fit a curve to these two columns (Curve fitting)", "treat column 1 as x and column 2 as y: choose a model family and get fit quality and uncertainties",
                 PAGE_FIT, {"fit_csv_paste": ns.csv_for(arr[:, 0], arr[:, 1])})


def trajectory_steps(t: Any, x: Any, names: list[str] | None = None) -> list[ns.NextStep]:
    """A simulated trajectory handed to equation discovery (can the matrix A be recovered from the data?)."""
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        return []
    n = arr.shape[1] if arr.ndim == 2 else 0
    if not 1 <= n <= 6:
        return []
    return ns.for_trajectory(t, arr, names or [f"x{i + 1}" for i in range(n)], "🧭 Can the matrix be recovered from this trajectory? (Discover equations)")


def for_result(op_key: str, a: sp.Matrix | None, params: list[str], outputs: dict[str, Any]) -> list[ns.NextStep]:
    """The hand-offs worth offering under a result. Never raises: a missing suggestion must not hide the result."""
    steps: list[ns.NextStep | None] = []
    try:
        if a is not None:
            steps.append(metric_step(a, params))
            if op_key in ("eigen", "linear_ode", "jordan", "function", "properties", "determinant", "inverse"):
                steps.append(plant_step(a))
            if op_key in ("pca", "lstsq", "properties", "rank", "svd"):
                steps.append(fit_step(a))
        if "t_values" in outputs and "X" in outputs and op_key in ("linear_ode", "companion_ode", "time_varying_ode"):
            steps.extend(trajectory_steps(outputs["t_values"], outputs["X"]))
    except (ValueError, TypeError, KeyError, sp.SympifyError, sp.matrices.exceptions.MatrixError):
        return [s for s in steps if s is not None]
    return [s for s in steps if s is not None][:4]
