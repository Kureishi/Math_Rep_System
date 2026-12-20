"""Fluids hand-offs -- Streamlit-free. The velocity-gradient tensor of a flow opens in the Matrix workbench, where its symmetric part (the rate of strain) and antisymmetric part (the rotation) can be separated and its eigenvalues read; the dimension matrix of a π-group problem opens there too (its null space is the set of groups)."""
import sympy as sp

from math_rep.modules import matrix_links as ml
from math_rep.modules import next_steps as ns

PAGE_DIMENSIONAL = "ui.dimensional"


def gradient_step(grad: sp.Matrix, label: str = "the velocity gradient ∇u") -> ns.NextStep | None:
    try:
        num = grad.applyfunc(lambda e: sp.nsimplify(sp.N(e, 15), rational=True, tolerance=1e-12))
    except (ValueError, TypeError):
        return None
    return ml.open_in_workbench(f"🔢 Open {label} in the Matrix workbench", "the symmetric part is the rate of strain, the antisymmetric part half the vorticity; a pure shear has a defective (non-diagonalisable) gradient", {"L": num}, operation="eigen", key="fl_grad")


def dimension_matrix_step(d: sp.Matrix) -> ns.NextStep | None:
    return ml.open_in_workbench("🔢 Open the dimension matrix in the Matrix workbench", "rows are the SI base dimensions, columns the variables; the null space is the set of dimensionless groups (Buckingham π)", {"D": d}, operation="subspaces", key="fl_dim")


def dimensional_step() -> ns.NextStep | None:
    return ns._step("fl_dim_mode", "📐 Open Dimensional analysis", "propose the formula y = C·a^p·b^q… for a target quantity from the dimensions alone", PAGE_DIMENSIONAL)
