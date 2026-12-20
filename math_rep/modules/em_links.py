"""
Electromagnetism hand-offs to the rest of the app -- Streamlit-free.

Every link opens another mode with its inputs already filled in (the same NextStep mechanism as the Matrix workbench's links), and is simply not offered if
the destination mode is not installed:
  * the Matrix workbench takes the 3 x 3 quadrupole tensor (principal axes), the Maxwell stress tensor (principal stresses), the capacitance matrix (normal modes of the
    charge distribution) and a small discrete Laplacian (its eigenvalues are known in closed form);
  * Optics: thin films gets the two refractive indices of an interface experiment, so the transfer-matrix reflectance can be set beside the simulated one;
  * Tensor calculus gets the metric of a curvilinear coordinate system, whose Christoffel symbols are the reason the divergence has the form it has.
"""
from typing import Any

import numpy as np

from math_rep.modules import em_maxwell as emx
from math_rep.modules import matrix_links as ml
from math_rep.modules import next_steps as ns

PAGE_OPTICS = "ui.optics"


def _step(key: str, label: str, reason: str, page: str, prefill: dict[str, Any]) -> ns.NextStep | None:
    try:
        return ns.NextStep(key, label, reason, ns.mode_for(page), prefill)
    except KeyError:
        return None


def quadrupole_step(q: np.ndarray) -> ns.NextStep | None:
    return ml.open_in_workbench("🔢 Open the quadrupole tensor in the Matrix workbench", "its eigenvectors are the principal axes of the charge distribution and its eigenvalues the principal quadrupole moments (they sum to 0)",
                                {"Q": q}, operation="eigen", key="em_quadrupole")


def stress_step(t: np.ndarray) -> ns.NextStep | None:
    return ml.open_in_workbench("🔢 Open the Maxwell stress tensor in the Matrix workbench", "eigenvalues are the principal stresses: tension along the field, pressure across it",
                                {"T": t}, operation="eigen", key="em_stress")


def capacitance_step(c: np.ndarray) -> ns.NextStep | None:
    return ml.open_in_workbench("🔢 Open the capacitance matrix in the Matrix workbench", "its eigenvectors are the independent charging patterns; inverting it gives the coefficients of potential",
                                {"C": c}, operation="eigen", key="em_capacitance")


def laplacian_step(a: np.ndarray) -> ns.NextStep | None:
    return ml.open_in_workbench("🔢 Open the discrete Laplacian in the Matrix workbench", "the 5-point operator for a small grid: its eigenvalues are 4 − 2cos − 2cos, its inverse is the discrete Green's function",
                                {"L": a}, operation="eigen", key="em_laplacian")


def optics_step(n1: float, n2: float) -> ns.NextStep | None:
    return _step("em_optics", "🔭 Compare with the transfer-matrix reflectance (Optics)", "the same two indices, a bare interface: R from the Fresnel / characteristic-matrix method", PAGE_OPTICS,
                 {"opt_film_stack": "", "opt_film_n0": float(n1), "opt_film_ns": float(n2)})


def tensor_step(system: str) -> ns.NextStep | None:
    coords, rows = emx.metric_rows(system)
    prefill: dict[str, Any] = {"tensor_coords": ", ".join(coords)}
    for i in range(3):
        for j in range(3):
            prefill[f"metric_{i}_{j}"] = rows[i][j]
    return _step("em_tensor", "🧮 Open this coordinate system's metric in Tensor calculus", "the Christoffel symbols of diag(h²) are what turn ∂_i F^i into (1/h1h2h3) ∂_i(h1h2h3 F_i/h_i)", ml.PAGE_TENSOR, prefill)


def present(*steps: ns.NextStep | None) -> list[ns.NextStep]:
    return [s for s in steps if s is not None]
