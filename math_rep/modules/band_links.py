"""Band-structure hand-offs -- Streamlit-free. The symbolic Bloch Hamiltonian H(k) opens in the Matrix workbench, whose eigenvalue sweep (`eig_sweep`) draws the bands and shows exactly where they touch."""
import math

import numpy as np
import sympy as sp

from math_rep.modules import matrix_links as ml
from math_rep.modules import next_steps as ns
from math_rep.modules.band_tb import TBModel


def symbolic_bloch(model: TBModel, ky: float = 0.0) -> sp.Matrix:
    """H(k) in the periodic gauge as an exact SymPy matrix in the symbol `k` (the phase along the first reciprocal direction: exp(i k R1)); for a 2-D model the second momentum is fixed at 2π·ky."""
    k = sp.Symbol("k", real=True)
    h = sp.zeros(model.m, model.m)
    for i in range(model.m):
        h[i, i] += sp.nsimplify(float(model.onsite[i]), rational=True, tolerance=1e-12)
    for b in model.all_bonds():
        phase = k * b.R[0] + (2 * math.pi * ky * b.R[1] if model.dim == 2 else 0)
        amp = sp.nsimplify(float(b.t.real), rational=True, tolerance=1e-12) + sp.I * sp.nsimplify(float(b.t.imag), rational=True, tolerance=1e-12)
        h[b.i, b.j] += amp * sp.exp(sp.I * phase)
    return h.applyfunc(lambda e: sp.simplify(sp.expand(e)))


def bloch_step(model: TBModel, ky: float = 0.0) -> ns.NextStep | None:
    h = symbolic_bloch(model, ky)
    return ml.open_in_workbench("🔢 Open H(k) in the Matrix workbench (eigenvalue sweep)", "set the sweep parameter to k and the range to −π … π: the workbench draws the bands and marks where eigenvalues touch",
                                {"Hk": h}, operation="eig_sweep", key="band_hk")
