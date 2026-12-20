"""Analytical-mechanics hand-offs -- Streamlit-free: the inertia tensor and the (M, K) matrices of a normal-mode problem open in the Matrix workbench (principal axes; the generalised eigenproblem as the eigenvalues of M⁻¹K)."""
import numpy as np

from math_rep.modules import matrix_links as ml
from math_rep.modules import next_steps as ns


def inertia_step(i: np.ndarray) -> ns.NextStep | None:
    return ml.open_in_workbench("🔢 Open the inertia tensor in the Matrix workbench", "its eigenvectors are the principal axes of the body and its eigenvalues the principal moments", {"I": i}, operation="eigen", key="mech_inertia")


def modes_step(m: np.ndarray, k: np.ndarray) -> ns.NextStep | None:
    a = np.linalg.solve(m, k)
    return ml.open_in_workbench("🔢 Open M⁻¹K in the Matrix workbench", "the eigenvalues of M⁻¹K are the squared normal-mode frequencies ω²; the eigenvectors are the mode shapes", {"A": a, "M": m, "K": k}, operation="eigen", key="mech_modes")
