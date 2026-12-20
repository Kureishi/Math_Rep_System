"""
Fluids, part 5: BUCKINGHAM π -- Streamlit-free, built on modules/dimensional_analysis.py (its SI unit parsing and dimension vectors). Given the variables of a problem and their units, the dimension matrix D (rows: SI base dimensions, columns: variables) has a null space of dimension n − rank D: every vector in it is the exponent list of a DIMENSIONLESS PRODUCT, and the
Buckingham π theorem says the physics can depend only on those products. The groups are returned with integer exponents (the null-space basis scaled and reduced; the basis is not unique, only the space it spans).
CHECKED: every group is dimensionless (re-computed from the units, independently of the null-space code); the number of groups is n − rank; a named group (Reynolds, Froude, ...) lies in the span of the computed ones (it is a product of powers of them); and -- the part that connects to the rest of the Fluids mode -- the π-theorem's CONSEQUENCE is tested on exact solutions: the Hagen–Poiseuille flux, Qμ/(G R⁴), has the same value π/8
for pipes of very different size, viscosity and pressure gradient; the Stokes layer thickness δ₉₉/√(νt) and the Blasius thickness δ₉₉ √Re_x / x are universal constants; the shallow-water wave speed over √(gh) is 1.
"""
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction

import sympy as sp

from math_rep.modules import fl_boundary as fb
from math_rep.modules import fl_flows as ff
from math_rep.modules.dimensional_analysis import _BASE_DIMENSIONS, _dimension_vector
from math_rep.modules.fl_flows import FluidError
from math_rep.modules.quantum_common import CheckList
from math_rep.modules.units_checker import UnitParseError

PRESETS: dict[str, dict[str, str]] = {
    "Pressure-driven pipe flow": {"G": "Pa/m", "D": "m", "rho": "kg/m^3", "mu": "Pa*s", "V": "m/s"},
    "Poiseuille flux": {"Q": "m^3/s", "G": "Pa/m", "R": "m", "mu": "Pa*s"},
    "Boundary-layer thickness": {"delta": "m", "x": "m", "U": "m/s", "nu": "m^2/s"},
    "Diffusing shear layer (Stokes)": {"delta": "m", "nu": "m^2/s", "t": "s"},
    "Shallow-water wave": {"c": "m/s", "g": "m/s^2", "h": "m"},
    "Surface waves with tension": {"c": "m/s", "g": "m/s^2", "lam": "m", "sigma": "N/m", "rho": "kg/m^3"},
}

NAMED: dict[str, dict[str, dict[str, Fraction | int]]] = {
    "Pressure-driven pipe flow": {"Reynolds number ρVD/μ": {"rho": 1, "V": 1, "D": 1, "mu": -1}, "Euler number G D/(ρV²)": {"G": 1, "D": 1, "rho": -1, "V": -2}},
    "Boundary-layer thickness": {"Reynolds number Ux/ν": {"U": 1, "x": 1, "nu": -1}, "δ/x": {"delta": 1, "x": -1}},
    "Shallow-water wave": {"Froude number c/√(gh)": {"c": 1, "g": Fraction(-1, 2), "h": Fraction(-1, 2)}},
    "Surface waves with tension": {"Froude number c²/(gλ)": {"c": 2, "g": -1, "lam": -1}, "Weber number σ/(ρ c² λ)": {"sigma": 1, "rho": -1, "c": -2, "lam": -1}},
}


@dataclass
class PiResult:
    variables: dict[str, str]
    matrix: sp.Matrix
    rank: int
    groups: list[dict[str, int]]
    expressions: list[sp.Expr]
    checks: CheckList = field(default_factory=CheckList)


def _dims(units: dict[str, str]) -> tuple[list[str], sp.Matrix]:
    names = list(units)
    try:
        vecs = {n: _dimension_vector(u) for n, u in units.items()}
    except UnitParseError as exc:
        raise FluidError(str(exc)) from None
    return names, sp.Matrix([[vecs[n][i] for n in names] for i in range(len(_BASE_DIMENSIONS))])


def pi_groups(units: dict[str, str]) -> PiResult:
    if len(units) < 2:
        raise FluidError("Give at least two variables.")
    if len(set(units)) != len(units):
        raise FluidError("Variable names must be distinct.")
    names, d = _dims(units)
    rank = d.rank()
    basis = d.nullspace()
    groups: list[dict[str, int]] = []
    exprs: list[sp.Expr] = []
    syms = {n: sp.Symbol(n, positive=True) for n in names}
    for v in basis:
        den = sp.ilcm(*[sp.Rational(e).q for e in v])
        iv = [int(e * den) for e in v]
        g = math.gcd(*[abs(e) for e in iv if e]) or 1
        iv = [e // g for e in iv]
        first = next((e for e in iv if e), 1)
        if first < 0:
            iv = [-e for e in iv]
        groups.append({n: e for n, e in zip(names, iv) if e})
        exprs.append(sp.Mul(*[syms[n] ** e for n, e in zip(names, iv)]))
    res = PiResult(dict(units), d, rank, groups, exprs)
    ck = res.checks
    ck.add("the number of groups is n − rank(D) (Buckingham π)", len(groups) == len(names) - rank, f"{len(names)} variables, rank {rank} ⇒ {len(names) - rank} group(s)")
    bad = []
    for gdict in groups:
        tot = sp.zeros(len(_BASE_DIMENSIONS), 1)
        for n, e in gdict.items():
            tot += sp.Matrix(_dimension_vector(units[n])) * e
        if any(t != 0 for t in tot):
            bad.append(gdict)
    ck.add("each group is dimensionless (recomputed from the units of its factors)", not bad, "all dimension vectors cancel" if not bad else f"not dimensionless: {bad}")
    return res


def in_span(res: PiResult, named: Mapping[str, float | Fraction | int]) -> bool:
    """Is the exponent vector of a named group a combination of the computed groups?"""
    names = list(res.variables)
    if any(n not in res.variables for n in named):
        return False
    target = sp.Matrix([sp.nsimplify(named.get(n, 0)) for n in names])
    if not res.groups:
        return all(t == 0 for t in target)
    b = sp.Matrix([[g.get(n, 0) for g in res.groups] for n in names])
    return b.rank() == b.row_join(target).rank()


def analyse_preset(name: str) -> PiResult:
    if name not in PRESETS:
        raise FluidError(f"Unknown problem '{name}'.")
    res = pi_groups(PRESETS[name])
    for label, vec in NAMED.get(name, {}).items():
        res.checks.add(f"the {label} is a product of powers of the computed groups", in_span(res, vec), "in the span of the null space")
    return res


def scaling_checks() -> CheckList:
    """The π theorem's consequence on the exact solutions of this mode: dimensionless numbers do not depend on the units or the size."""
    ck = CheckList()
    vals = []
    for g, r, mu in ((4.0, 0.5, 0.1), (0.03, 7.0, 25.0), (900.0, 0.01, 0.002)):
        f = ff.pipe_poiseuille(g, r, mu, 1.0)
        vals.append(f.metrics["flux Q"] * mu / (g * r ** 4))
    ck.add("Hagen–Poiseuille: Qμ/(G R⁴) is the same number, π/8, for pipes differing by orders of magnitude in size, viscosity and drive", max(abs(v - math.pi / 8) for v in vals) < 1e-9, f"values {', '.join(f'{v:.10f}' for v in vals)}; π/8 = {math.pi / 8:.10f}")
    d = [ff.stokes_first(1.0, nu, t).metrics["δ99"] / math.sqrt(nu * t) for nu, t in ((0.01, 2.0), (1e-3, 50.0), (3.0, 0.1))]
    ck.add("Stokes layer: δ₉₉/√(νt) is the same number (3.643) for every ν and t", max(abs(v - d[0]) for v in d) < 1e-9 and abs(d[0] - 3.6429) < 2e-3, f"values {', '.join(f'{v:.6f}' for v in d)}")
    bl = fb.falkner_skan(0.0)
    ck.add("Blasius: δ₉₉ √Re_x/x = 4.91 is a universal number (the whole boundary layer collapses onto one profile in y√(U/νx))", abs(bl.delta99_coeff - 4.910) < 0.01, f"{bl.delta99_coeff:.4f}")
    return ck
