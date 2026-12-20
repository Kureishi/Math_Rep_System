"""Thermodynamics hand-offs and the bridge to statistical mechanics -- Streamlit-free.

THE BRIDGE: a typed or computed partition function Z(T, V, N) gives the free energy F = −T ln Z (modules/thermo_potentials.from_partition_function), and the derived P, S, U, C_V must then be the ones the equation-of-state tools use. `ideal_gas_bridge` builds the free energy of
N free particles from Z = (V/λ³)^N / N! (ln N! by Stirling's formula, the thermodynamic limit) and compares every derived quantity with the ideal-gas preset and with P V = N T, U = 3NT/2, C_V = 3N/2. The free energy's Hessian (in T and V) opens in the Matrix workbench: its signs are the stability conditions.
"""
import sympy as sp

from math_rep.modules import matrix_links as ml
from math_rep.modules import next_steps as ns
from math_rep.modules import thermo_potentials as tp
from math_rep.modules.quantum_common import CheckList

PAGE_STATMECH = "ui.statmech"


def ideal_gas_bridge(m: float = 1.0, hbar: float = 1.0) -> CheckList:
    """F = −T ln Z for Z = (V/λ³)^N / N! against the ideal-gas preset and the textbook relations."""
    ck = CheckList()
    lam3 = f"(2*pi*{hbar!r}^2/({m!r}*T))^(3/2)"
    fluid = tp.from_partition_function(f"N*log(V/{lam3}) - N*log(N) + N", {}, {"T": 1.3, "V": 700.0, "N": 100.0})
    d, ref = tp.derive(fluid), tp.derive(tp.ideal_gas(m, hbar))
    pt = {tp.T: sp.Rational(13, 10), tp.V: 700, tp.N: 100}
    assert d.mu is not None and ref.mu is not None
    for name, a, b in (("P", d.P, ref.P), ("S", d.S, ref.S), ("U", d.U, ref.U), ("C_V", d.Cv, ref.Cv), ("μ", d.mu, ref.mu)):
        diff = sp.simplify(a - b)
        ok = diff == 0 or abs(float(diff.subs(pt))) < 1e-9 * max(1.0, abs(float(b.subs(pt))))
        ck.add(f"{name} from F = −T ln Z equals the ideal-gas value", ok, f"difference at (T, V, N) = (1.3, 700, 100): {float(diff.subs(pt)):.2e}")
    ck.add("P V = N T", sp.simplify(d.P * tp.V - tp.N * tp.T) == 0, "from P = −∂F/∂V of the partition-function free energy")
    ck.add("U = (3/2) N T and C_V = (3/2) N", sp.simplify(d.U - sp.Rational(3, 2) * tp.N * tp.T) == 0 and sp.simplify(d.Cv - sp.Rational(3, 2) * tp.N) == 0, "equipartition from Z alone")
    return ck


def hessian_step(fluid: tp.Fluid) -> ns.NextStep | None:
    h = sp.Matrix([[sp.diff(fluid.F, tp.T, 2), sp.diff(fluid.F, tp.T, tp.V)], [sp.diff(fluid.F, tp.T, tp.V), sp.diff(fluid.F, tp.V, 2)]])
    subs = {tp.T: fluid.state["T"], tp.V: fluid.state["V"], tp.N: fluid.state["N"], **{sp.Symbol(k, positive=True): v for k, v in fluid.params.items()}}
    try:
        num = h.subs(subs).applyfunc(lambda e: sp.nsimplify(sp.N(e, 15), rational=True, tolerance=1e-12))
    except (ValueError, TypeError):
        return None
    return ml.open_in_workbench("🔢 Open the Hessian of F(T, V) in the Matrix workbench", "F is concave in T and convex in V; the matrix of second derivatives at the chosen state is what the stability analysis (C_V > 0, κ_T > 0) reads signs from",
                                {"H": num}, operation="eigen", key="thermo_hessian")


def statmech_step() -> ns.NextStep | None:
    return ns._step("thermo_sm", "🔥 Open Statistical mechanics", "partition functions, free energy and the thermodynamic checks for model systems: the other direction of the bridge", PAGE_STATMECH)
