"""Relativity hand-off -- Streamlit-free: the Lorentz boost matrix opens in the Matrix workbench (its eigenvalues are e^{±η}, 1, 1)."""
import numpy as np

from math_rep.modules import matrix_links as ml
from math_rep.modules import next_steps as ns


def boost_step(lam: np.ndarray) -> ns.NextStep | None:
    return ml.open_in_workbench("🔢 Open the boost matrix in the Matrix workbench", "its eigenvalues are e^{±η}, 1, 1 with η the rapidity; ΛᵀηΛ = η can be verified with the matrix calculator", {"L": lam}, operation="eigen", key="rel_boost")
