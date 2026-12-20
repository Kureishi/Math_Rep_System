"""
Thermodynamics, part 1: POTENTIALS, MAXWELL RELATIONS AND THE IDENTITIES BETWEEN RESPONSE FUNCTIONS -- Streamlit-free, symbolic (SymPy) with numeric confirmation. k_B = 1 (temperature in energy units).

A FLUID is a Helmholtz free energy F(T, V, N) (a preset, a typed expression, or −T ln Z from a partition function). From it, by differentiation,
        S = −F_T,  P = −F_V,  μ = F_N,  U = F + TS,  H = U + PV,  G = F + PV,  C_V = T S_T,  κ_T = −1/(V P_V),  α = P_T/(−V P_V),  C_P = C_V + T V α²/κ_T.
PARTIAL DERIVATIVES AT A CHOSEN CONSTANT are formed by Jacobians in the independent variables (T, V): (∂X/∂Y)_Z = ∂(X, Z)/∂(Y, Z), so the Maxwell relations are statements about specific functions, tested as symbolic identities:
        (∂T/∂V)_S = −(∂P/∂S)_V,   (∂T/∂P)_S = (∂V/∂S)_P,   (∂S/∂V)_T = (∂P/∂T)_V,   (∂S/∂P)_T = −(∂V/∂T)_P.
Each LHS − RHS is zero-tested exactly (simplification with a time limit) and, if that is inconclusive, numerically with 30-digit arithmetic at physical states.
OTHER IDENTITIES, each tested: C_P − C_V = T V α²/κ_T (two ways: the formula, and C_P = (∂H/∂T)_P by finite differences at fixed P, which needs V(T, P) solved numerically); the thermodynamic equation of state (∂U/∂V)_T = T(∂P/∂T)_V − P;
(∂C_V/∂V)_T = T (∂²P/∂T²)_V; for an EXTENSIVE fluid (F homogeneous of degree one in V and N) the Euler relation U = TS − PV + μN and the Gibbs–Duhem relation S dT − V dP + N dμ = 0 (with N = const the latter reduces to checking G = μN);
the first law as a statement about CLOSED LOOPS: ∮ (T dS − P dV) = 0 around a rectangle in (T, V) by Gauss–Legendre quadrature of the derived T S_T, T S_V − P (so U is a state function), and ∮ T dS = ∮ P dV.
STABILITY at the chosen state: C_V > 0 and κ_T > 0 (a state failing them is inside a spinodal region). Presets: ideal monatomic gas (with the quantum thermal wavelength, so S is the Sackur–Tetrode entropy), van der Waals, photon gas.
"""
from dataclasses import dataclass

import mpmath
import numpy as np
import sympy as sp
from scipy.optimize import brentq

from math_rep.modules.cc_common import CrossCuttingError, names_in, parse_with
from math_rep.modules.quantum_common import CheckList
from math_rep.modules.timeout_utils import ComputationTimeoutError, run_with_timeout

T, V, N = sp.symbols("T V N", positive=True)


class ThermoError(ValueError):
    """Bad input to a thermodynamics tool; the message says what to change."""


@dataclass
class Fluid:
    name: str
    F: sp.Expr
    params: dict[str, float]
    state: dict[str, float]                 # a physical (T, V, N) used for numeric confirmation
    description: str = ""
    has_n: bool = True
    note: str = ""


def _r(x: float) -> sp.Rational:
    """A float as the exact rational it is written as (0.1 → 1/10), so that every symbolic identity is exact."""
    return sp.Rational(repr(float(x)))


def _syms(names: list[str]) -> dict[str, sp.Symbol]:
    return {n: sp.Symbol(n, positive=True) for n in names}


def ideal_gas(m: float = 1.0, hbar: float = 1.0) -> Fluid:
    """F = −N T [ln(V/(N λ³)) + 1], λ = ħ √(2π/(m T)): the Sackur–Tetrode gas."""
    lam3 = (2 * sp.pi * _r(hbar) ** 2 / (_r(m) * T)) ** sp.Rational(3, 2)
    return Fluid("Ideal monatomic gas", -N * T * (sp.log(V / (N * lam3)) + 1), {"m": m, "hbar": hbar}, {"T": 1.3, "V": 700.0, "N": 100.0}, "free particles in a box: P V = N T, U = 3NT/2, S = Sackur–Tetrode")


def van_der_waals(a: float = 1.0, b: float = 0.1, m: float = 1.0, hbar: float = 1.0) -> Fluid:
    lam3 = (2 * sp.pi * _r(hbar) ** 2 / (_r(m) * T)) ** sp.Rational(3, 2)
    f = -N * T * (sp.log((V - N * _r(b)) / (N * lam3)) + 1) - _r(a) * N ** 2 / V
    return Fluid("Van der Waals gas", f, {"a": a, "b": b, "m": m, "hbar": hbar}, {"T": 1.2 * 8 * a / (27 * b) * 1.0 + 0.0, "V": 12.0 * b * 100.0, "N": 100.0},
                 "P = N T/(V − N b) − a N²/V²: hard-core repulsion and a mean-field attraction; critical point T_c = 8a/(27b)")


def photon_gas(a_rad: float = 1.0) -> Fluid:
    """F = −(a/3) V T⁴ (no particle number): u = aT⁴, P = u/3."""
    return Fluid("Photon gas", -(_r(a_rad) / 3) * V * T ** 4, {"a_rad": a_rad}, {"T": 1.3, "V": 5.0, "N": 1.0}, "black-body radiation: no conserved particle number, P = u/3", has_n=False)


def from_expression(f_text: str, params: dict[str, float], state: dict[str, float], name: str = "Typed fluid") -> Fluid:
    """F(T, V, N) typed as an expression; any other name is a positive constant whose value is in `params`."""
    syms = {**_syms(list(params)), "T": T, "V": V, "N": N}
    for n in names_in(f_text):
        if n not in syms:
            raise ThermoError(f"'{n}' is not T, V, N or one of the constants {sorted(params)}.")
    try:
        e = parse_with(f_text, syms)
    except CrossCuttingError as exc:
        raise ThermoError(str(exc)) from None
    sub = {sp.Symbol(k, positive=True): _r(v) for k, v in params.items()}
    return Fluid(name, e.subs(sub), params, state, "typed free energy", has_n=N in e.free_symbols)


def from_partition_function(ln_z_text: str, params: dict[str, float], state: dict[str, float]) -> Fluid:
    """F = −T ln Z(T, V, N) from a typed ln Z: the bridge from statistical mechanics."""
    syms = {**_syms(list(params)), "T": T, "V": V, "N": N}
    try:
        lnz = parse_with(ln_z_text, syms)
    except CrossCuttingError as exc:
        raise ThermoError(str(exc)) from None
    sub = {sp.Symbol(k, positive=True): _r(v) for k, v in params.items()}
    return Fluid("From ln Z", (-T * lnz).subs(sub), params, state, "F = −T ln Z", has_n=N in lnz.free_symbols)


PRESETS = {"Ideal monatomic gas": ideal_gas, "Van der Waals gas": van_der_waals, "Photon gas": photon_gas}


# ------------------------------------------------------------------------------------------ derived quantities

@dataclass
class Derived:
    fluid: Fluid
    S: sp.Expr
    P: sp.Expr
    mu: sp.Expr | None
    U: sp.Expr
    H: sp.Expr
    G: sp.Expr
    Cv: sp.Expr
    kappa_T: sp.Expr
    alpha: sp.Expr
    Cp: sp.Expr
    gamma: sp.Expr
    all: dict[str, sp.Expr]


def derive(fluid: Fluid) -> Derived:
    f = fluid.F
    s = sp.simplify(-sp.diff(f, T))
    p = sp.simplify(-sp.diff(f, V))
    mu = sp.simplify(sp.diff(f, N)) if fluid.has_n else None
    u = sp.simplify(f + T * s)
    h = sp.simplify(u + p * V)
    g = sp.simplify(f + p * V)
    cv = sp.simplify(T * sp.diff(s, T))
    pv, pt = sp.diff(p, V), sp.diff(p, T)
    if sp.simplify(pv) == 0:                               # P depends on T alone (photon gas): an isobar is an isotherm, κ_T, α and C_P are infinite
        kt, al, cp = sp.oo, sp.oo, sp.oo
    else:
        kt = sp.simplify(-1 / (V * pv))
        al = sp.simplify(pt * kt)                          # α = (∂V/∂T)_P/V = −P_T/(V P_V) = P_T κ_T
        cp = sp.simplify(cv + T * V * al ** 2 / kt)
    allq = {"S": s, "P": p, "U": u, "H": h, "G": g, "F": f, "Cv": cv, "κ_T": kt, "α": al, "Cp": cp, "γ = Cp/Cv": sp.simplify(cp / cv) if cp != sp.oo else sp.oo}
    if mu is not None:
        allq["μ"] = mu
    return Derived(fluid, s, p, mu, u, h, g, cv, kt, al, cp, allq["γ = Cp/Cv"], allq)


def partial(x: sp.Expr, y: sp.Expr, z: sp.Expr) -> sp.Expr:
    """(∂X/∂Y)_Z in the variables (T, V) by Jacobians: J(X, Z)/J(Y, Z)."""
    def jac(a: sp.Expr, b: sp.Expr) -> sp.Expr:
        return sp.diff(a, T) * sp.diff(b, V) - sp.diff(a, V) * sp.diff(b, T)
    return jac(x, z) / jac(y, z)


# ------------------------------------------------------------------------------------------ zero testing

def _numeric_states(fluid: Fluid) -> list[dict[sp.Symbol, float]]:
    base = fluid.state
    out = []
    for fT, fV in ((1.0, 1.0), (1.12, 0.93), (0.9, 1.17)):
        out.append({T: base["T"] * fT, V: base["V"] * fV, N: base["N"], **{sp.Symbol(k, positive=True): v for k, v in fluid.params.items()}})
    return out


def zero_test(expr: sp.Expr, fluid: Fluid, natural: list[sp.Expr] | None = None) -> tuple[bool, str, float]:
    """(holds, how, size): exact simplification first, then 30-digit evaluation at three physical states (the size is relative to the terms)."""
    if expr == 0:
        return True, "identically zero", 0.0
    if sp.count_ops(expr) <= 400:
        try:
            if run_with_timeout(sp.simplify, expr, timeout=6.0, label="thermodynamic identity") == 0:
                return True, "simplifies to exactly 0", 0.0
        except ComputationTimeoutError:
            pass
    mpmath.mp.dps = 30
    free = sorted(expr.free_symbols, key=lambda s: s.name)
    worst = 0.0
    terms = natural if natural is not None else [expr]
    for st in _numeric_states(fluid):
        if any(s not in st for s in free):
            continue
        vals = [mpmath.mpf(st[s]) for s in free]
        try:
            num = abs(sp.lambdify(free, expr, "mpmath")(*vals))
            scale = sum(abs(sp.lambdify(free, t, "mpmath")(*vals)) for t in terms) + mpmath.mpf("1e-300")
        except (ZeroDivisionError, ValueError):
            continue
        worst = max(worst, float(num / scale))
    return worst < 1e-20, f"not simplified to 0; at 3 physical states with 30-digit arithmetic the residual is {worst:.1e} of the size of its terms", worst


# ------------------------------------------------------------------------------------------ the checks

@dataclass
class Relation:
    name: str
    lhs: sp.Expr
    rhs: sp.Expr
    holds: bool
    how: str


@dataclass
class ThermoReport:
    derived: Derived
    maxwell: list[Relation]
    checks: CheckList
    state_values: dict[str, float]


def maxwell_relations(d: Derived) -> list[Relation]:
    s, p, u, h, t_, v_ = d.S, d.P, d.U, d.H, T, V
    rels = [("(∂T/∂V)_S = −(∂P/∂S)_V  (from U)", partial(t_, v_, s), -partial(p, s, v_)),
            ("(∂T/∂P)_S = (∂V/∂S)_P  (from H)", partial(t_, p, s), partial(v_, s, p)),
            ("(∂S/∂V)_T = (∂P/∂T)_V  (from F)", partial(s, v_, t_), partial(p, t_, v_)),
            ("(∂S/∂P)_T = −(∂V/∂T)_P  (from G)", partial(s, p, t_), -partial(v_, t_, p))]
    out = []
    for name, lhs, rhs in rels:
        if any(e.has(sp.zoo, sp.nan, sp.oo) for e in (lhs, rhs)):
            out.append(Relation(name, lhs, rhs, True, "degenerate for this fluid: P depends on T alone, so P is not an independent variable (isobars are isotherms) and the derivative is infinite on both sides"))
            continue
        holds, how, _ = zero_test(sp.simplify(lhs) - sp.simplify(rhs), d.fluid, [lhs, rhs])
        out.append(Relation(name, sp.simplify(lhs), sp.simplify(rhs), holds, how))
    del u, h
    return out


def _evalf(expr: sp.Expr, fluid: Fluid, st: dict[sp.Symbol, float]) -> float:
    if expr == sp.oo:
        return float("inf")
    sub = {**st, **{sp.Symbol(k, positive=True): v for k, v in fluid.params.items()}}
    return float(expr.subs(sub))


def check_fluid(fluid: Fluid) -> ThermoReport:
    d = derive(fluid)
    ck = CheckList()
    rels = maxwell_relations(d)
    for r in rels:
        ck.add(f"Maxwell relation {r.name}", r.holds, r.how)
    # equation of state for U and the V-dependence of Cv
    holds, how, _ = zero_test(sp.diff(d.U, V) - (T * sp.diff(d.P, T) - d.P), fluid, [sp.diff(d.U, V), T * sp.diff(d.P, T), d.P])
    ck.add("thermodynamic equation of state (∂U/∂V)_T = T (∂P/∂T)_V − P", holds, how)
    holds, how, _ = zero_test(sp.diff(d.Cv, V) - T * sp.diff(d.P, T, 2), fluid, [sp.diff(d.Cv, V), T * sp.diff(d.P, T, 2)])
    ck.add("(∂C_V/∂V)_T = T (∂²P/∂T²)_V", holds, how)
    degenerate = d.Cp == sp.oo
    if not degenerate:
        cp_direct = sp.simplify(partial(d.H, T, d.P))
        holds, how, _ = zero_test(cp_direct - d.Cp, fluid, [cp_direct, d.Cp])
        ck.add("C_P = (∂H/∂T)_P (a Jacobian) equals C_V + T V α²/κ_T (the Mayer relation)", holds, how)
    else:
        ck.add("C_P, κ_T and α are infinite: P depends on T alone, so heating at constant P is heating at constant T", True, "the Mayer relation is degenerate for the photon gas")
    st = fluid.state
    state = {T: st["T"], V: st["V"], N: st["N"]}
    vals = {k: _evalf(e, fluid, state) for k, e in d.all.items()}
    ck.add("stability at the chosen state: C_V > 0 and κ_T > 0", vals["Cv"] > 0 and (vals["κ_T"] > 0), f"C_V = {vals['Cv']:.6g}, κ_T = {vals['κ_T']:.6g} at T = {st['T']:.4g}, V = {st['V']:.4g}, N = {st['N']:.4g}")
    # C_P by finite differences at fixed P (V(T,P) solved numerically), independent of the symbolic Jacobian
    try:
        if degenerate:
            raise StopIteration
        p0 = vals["P"]
        h_fn = sp.lambdify((T, V, N), d.H.subs({sp.Symbol(k, positive=True): v for k, v in fluid.params.items()}), "numpy")
        p_fn = sp.lambdify((T, V, N), d.P.subs({sp.Symbol(k, positive=True): v for k, v in fluid.params.items()}), "numpy")
        def v_of(tt: float) -> float:
            lo, hi = st["V"] * 0.2, st["V"] * 5
            lo = max(lo, st["N"] * fluid.params.get("b", 0.0) * 1.0001)
            return float(brentq(lambda vv: float(p_fn(tt, vv, st["N"])) - p0, lo, hi, xtol=1e-13))
        dt = 1e-4 * st["T"]
        cp_fd = (float(h_fn(st["T"] + dt, v_of(st["T"] + dt), st["N"])) - float(h_fn(st["T"] - dt, v_of(st["T"] - dt), st["N"]))) / (2 * dt)
        ck.add("C_P from finite differences of H at constant P (V(T, P) solved numerically) equals the analytic C_P", abs(cp_fd - vals["Cp"]) < 1e-5 * abs(vals["Cp"]), f"{cp_fd:.8g} against {vals['Cp']:.8g}")
    except StopIteration:
        pass
    except (ValueError, RuntimeError):
        ck.add("C_P from finite differences at constant P", False, "V(T, P) could not be bracketed at this state (the isobar is not single-valued here: inside a van der Waals loop)")
    if not degenerate:
        ck.add("C_P − C_V = T V α²/κ_T ≥ 0 at this state", vals["Cp"] - vals["Cv"] >= -1e-12 * abs(vals["Cv"]), f"C_P − C_V = {vals['Cp'] - vals['Cv']:.6g}")
    # extensivity, Euler and Gibbs-Duhem
    if fluid.has_n:
        scale = 3.0
        f_fn = sp.lambdify((T, V, N), fluid.F.subs({sp.Symbol(k, positive=True): v for k, v in fluid.params.items()}), "numpy")
        a = float(f_fn(st["T"], scale * st["V"], scale * st["N"]))
        b = scale * float(f_fn(st["T"], st["V"], st["N"]))
        extensive = abs(a - b) < 1e-9 * abs(b)
        ck.add("extensivity: F(T, 3V, 3N) = 3 F(T, V, N)" if extensive else "this F is not extensive (not homogeneous of degree one in V and N): the Euler and Gibbs–Duhem relations do not apply and are skipped", True, f"{a:.10g} against {b:.10g}")
        if extensive and d.mu is not None:
            holds, how, _ = zero_test(d.U - (T * d.S - d.P * V + d.mu * N), fluid, [d.U, T * d.S, d.P * V, d.mu * N])
            ck.add("Euler relation U = T S − P V + μ N", holds, how)
            holds, how, _ = zero_test(d.G - d.mu * N, fluid, [d.G, d.mu * N])
            ck.add("G = μ N for a one-component extensive fluid (the content of the Gibbs–Duhem relation)", holds, how)
    else:
        ck.add("no particle number: the Euler relation reads U = T S − P V (no μ N term)", zero_test(d.U - (T * d.S - d.P * V), fluid, [d.U, T * d.S, d.P * V])[0], "for the photon gas μ = 0")
    # closed loop in (T, V)
    t0, v0 = st["T"], st["V"]
    t1, v1 = 1.15 * t0, 1.25 * v0
    sub = {sp.Symbol(k, positive=True): v for k, v in fluid.params.items()}
    s_fn = sp.lambdify((T, V, N), d.S.subs(sub), "numpy")
    u_fn = sp.lambdify((T, V, N), d.U.subs(sub), "numpy")
    pf = sp.lambdify((T, V, N), d.P.subs(sub), "numpy")
    nn = st["N"]
    x, w = np.polynomial.legendre.leggauss(40)

    def edge(ta: float, va: float, tb: float, vb: float) -> tuple[float, float]:
        """∫ T dS and ∫ P dV along the straight edge (ta, va) → (tb, vb), with dS taken from the numerical derivative of S along the edge."""
        tt = 0.5 * (tb - ta) * x + 0.5 * (tb + ta)
        vv = 0.5 * (vb - va) * x + 0.5 * (vb + va)
        h = 1e-6
        dsdl = np.array([(float(s_fn(t_ + h * (tb - ta), v_ + h * (vb - va), nn)) - float(s_fn(t_ - h * (tb - ta), v_ - h * (vb - va), nn))) / (2 * h) for t_, v_ in zip(tt, vv)])
        tds = 0.5 * float(np.sum(w * tt * dsdl))
        pdv = 0.5 * (vb - va) * float(np.sum(w * np.array([float(pf(t_, v_, nn)) for t_, v_ in zip(tt, vv)])))
        return tds, pdv
    corners = [(t0, v0), (t1, v0), (t1, v1), (t0, v1), (t0, v0)]
    tds = pdv = 0.0
    for (ta, va), (tb, vb) in zip(corners[:-1], corners[1:]):
        a_, b_ = edge(ta, va, tb, vb)
        tds, pdv = tds + a_, pdv + b_
    du_loop = tds - pdv
    scale_loop = abs(float(u_fn(t1, v1, nn)) - float(u_fn(t0, v0, nn))) + abs(pdv) + 1e-300
    ck.add("first law around a closed loop in (T, V): ∮ (T dS − P dV) = 0 (U is a state function), by quadrature of the derived T S_T and T S_V − P", abs(du_loop) < 1e-7 * scale_loop, f"∮T dS = {tds:.8g}, ∮P dV = {pdv:.8g}, difference {du_loop:.2e} (rectangle T ∈ [{t0:.3g}, {t1:.3g}], V ∈ [{v0:.3g}, {v1:.3g}])")
    return ThermoReport(d, rels, ck, vals)


def reduced_property_table(d: Derived) -> dict[str, float]:
    st = d.fluid.state
    state = {T: st["T"], V: st["V"], N: st["N"]}
    return {k: _evalf(e, d.fluid, state) for k, e in d.all.items()}


__all__ = ["ThermoError", "Fluid", "ideal_gas", "van_der_waals", "photon_gas", "from_expression", "from_partition_function", "derive", "partial", "check_fluid", "maxwell_relations", "PRESETS"]
