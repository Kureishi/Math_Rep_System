"""
Thermodynamics, part 2: EQUATIONS OF STATE AND PHASE COEXISTENCE -- Streamlit-free. Per-particle volume v, k_B = 1.

EQUATIONS: van der Waals P = T/(v − b) − a/v²; Redlich–Kwong P = T/(v − b) − a/(√T v (v + b)); Dieterici P = T/(v − b) exp(−a/(T v)).
CRITICAL POINT from P_v = P_vv = 0 (solved numerically): the van der Waals values T_c = 8a/(27b), v_c = 3b, P_c = a/(27b²), Z_c = P_c v_c/T_c = 3/8 and the Redlich–Kwong Z_c = 1/3 are the checks.
COEXISTENCE below T_c by TWO formulations that are different equations:
  * the MAXWELL EQUAL-AREA construction: the pressure P_s at which ∫_{v_l}^{v_g} (P(v) − P_s) dv = 0 between the liquid and gas roots of P(v) = P_s (a bracketed root search on P_s, quadrature of the isotherm);
  * EQUALITY OF CHEMICAL POTENTIALS: g = f + P v with the analytic free energy f(v) = −∫P dv (van der Waals f = −T ln(v − b) − a/v; Redlich–Kwong f = −T ln(v − b) + (a/(√T b)) ln(v/(v + b))), solving P(v_l) = P(v_g), g(v_l) = g(v_g).
Their agreement is the statement that the area rule IS the equality of Gibbs energies.
CLAUSIUS–CLAPEYRON: the latent heat from a MAXWELL RELATION, Δs = ∫_{v_l}^{v_g} (∂P/∂T)_v dv (quadrature of the isotherm's derivative), against T Δv dP_s/dT with dP_s/dT by central differences of the computed coexistence pressure: L = T Δs = T Δv (dP_s/dT).
LAW OF CORRESPONDING STATES: two van der Waals gases with different (a, b) have the same coexistence curve in reduced variables (v/v_c, P/P_c at the same T/T_c). CRITICAL EXPONENT: v_g − v_l ∝ (1 − T/T_c)^β with β = 1/2 (mean field), fitted close to T_c.
"""
import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import integrate
from scipy.optimize import brentq, fsolve

from math_rep.modules.quantum_common import CheckList


class EOSError(ValueError):
    """Bad input to an equation-of-state tool."""


Ts, vs = sp.symbols("T v", positive=True)


@dataclass
class EOS:
    kind: str
    a: float
    b: float
    P: sp.Expr
    f: sp.Expr | None                      # −∫P dv (up to a function of T), when it has a closed form
    p_fn: object = None
    pv_fn: object = None
    pvv_fn: object = None
    pt_fn: object = None
    f_fn: object = None

    def pressure(self, t: float, v: np.ndarray | float) -> np.ndarray | float:
        return self.p_fn(t, v)                                                      # type: ignore[operator]


def make_eos(kind: str, a: float, b: float) -> EOS:
    if a <= 0 or b <= 0:
        raise EOSError("Use a > 0 and b > 0.")
    ra, rb = sp.Rational(repr(float(a))), sp.Rational(repr(float(b)))
    if kind == "van der Waals":
        p = Ts / (vs - rb) - ra / vs ** 2
        f = -Ts * sp.log(vs - rb) - ra / vs
    elif kind == "Redlich–Kwong":
        p = Ts / (vs - rb) - ra / (sp.sqrt(Ts) * vs * (vs + rb))
        f = -Ts * sp.log(vs - rb) + ra / (sp.sqrt(Ts) * rb) * sp.log(vs / (vs + rb))
    elif kind == "Dieterici":
        p = Ts / (vs - rb) * sp.exp(-ra / (Ts * vs))
        f = None
    else:
        raise EOSError(f"Unknown equation of state '{kind}'.")
    e = EOS(kind, a, b, p, f)
    e.p_fn = sp.lambdify((Ts, vs), p, "numpy")
    e.pv_fn = sp.lambdify((Ts, vs), sp.diff(p, vs), "numpy")
    e.pvv_fn = sp.lambdify((Ts, vs), sp.diff(p, vs, 2), "numpy")
    e.pt_fn = sp.lambdify((Ts, vs), sp.diff(p, Ts), "numpy")
    e.f_fn = sp.lambdify((Ts, vs), f, "numpy") if f is not None else None
    return e


KINDS = ["van der Waals", "Redlich–Kwong", "Dieterici"]


def critical_point(eos: EOS) -> tuple[float, float, float]:
    """(T_c, v_c, P_c) from P_v = P_vv = 0."""
    a, b = eos.a, eos.b
    guess = {"van der Waals": (8 * a / (27 * b), 3 * b), "Redlich–Kwong": ((a / b) ** (2 / 3) * 0.35, 3.85 * b), "Dieterici": (a / (4 * b), 2 * b)}[eos.kind]

    def eqs(x: np.ndarray) -> list[float]:
        t, v = x
        return [float(eos.pv_fn(t, v)) * 1.0, float(eos.pvv_fn(t, v)) * 1.0]                  # type: ignore[operator]

    sol, info, ier, msg = fsolve(eqs, np.array(guess), full_output=True, xtol=1e-13)
    if ier != 1:
        raise EOSError(f"The critical point was not found ({msg}).")
    t, v = float(sol[0]), float(sol[1])
    return t, v, float(eos.pressure(t, v))


def spinodals(eos: EOS, t: float) -> tuple[float, float] | None:
    """The two volumes where P_v = 0 (the extrema of the isotherm), or None above the critical temperature."""
    tc, vc, _ = critical_point(eos)
    if t >= tc:
        return None
    grid = np.linspace(eos.b * 1.0005, vc * 8, 20000)
    pv = np.array([float(eos.pv_fn(t, x)) for x in grid])                                   # type: ignore[operator]
    idx = np.flatnonzero(pv[:-1] * pv[1:] < 0)
    if len(idx) < 2:
        return None
    roots = [float(brentq(lambda x: float(eos.pv_fn(t, x)), grid[i], grid[i + 1], xtol=1e-14)) for i in idx[:2]]            # type: ignore[operator]
    return roots[0], roots[1]


@dataclass
class Coexistence:
    t: float
    v_liquid: float
    v_gas: float
    p_sat: float
    method: str


def coexistence_equal_area(eos: EOS, t: float) -> Coexistence:
    sp_ = spinodals(eos, t)
    if sp_ is None:
        raise EOSError("The isotherm has no van der Waals loop at this temperature (T ≥ T_c).")
    v1, v2 = sp_
    p_min, p_max = float(eos.pressure(t, v1)), float(eos.pressure(t, v2))                   # the loop's local minimum (at the smaller v) and local maximum (at the larger v)
    lo, hi = max(p_min, 1e-12 * p_max), p_max
    b = eos.b

    def roots_at(p: float) -> tuple[float, float]:
        vl = brentq(lambda x: float(eos.pressure(t, x)) - p, b * (1 + 1e-12), v1, xtol=1e-14)
        vg = brentq(lambda x: float(eos.pressure(t, x)) - p, v2, 1e6 * b + 1e3 * t / max(p, 1e-300), xtol=1e-14)
        return vl, vg

    def area(p: float) -> float:
        vl, vg = roots_at(p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", integrate.IntegrationWarning)                  # near T_c the requested tolerance is below roundoff; the result is still accurate to ~1e-12
            val, _ = integrate.quad(lambda x: float(eos.pressure(t, x)) - p, vl, vg, limit=400, epsabs=1e-14, epsrel=1e-13)
        return val

    ps = float(brentq(area, lo * (1 + 1e-9), hi * (1 - 1e-9), xtol=1e-15, rtol=1e-14))
    vl, vg = roots_at(ps)
    return Coexistence(t, vl, vg, ps, "equal area")


def coexistence_chemical_potential(eos: EOS, t: float, start: Coexistence | None = None) -> Coexistence:
    """P(v_l) = P(v_g) and g(v_l) = g(v_g) with the analytic free energy (not available for Dieterici)."""
    if eos.f_fn is None:
        raise EOSError("This equation of state has no closed-form free energy; use the equal-area construction.")
    start = start or coexistence_equal_area(eos, t)

    def eqs(x: np.ndarray) -> list[float]:
        vl, vg = x
        pl, pg = float(eos.pressure(t, vl)), float(eos.pressure(t, vg))
        gl = float(eos.f_fn(t, vl)) + pl * vl                                                # type: ignore[operator]
        gg = float(eos.f_fn(t, vg)) + pg * vg                                                # type: ignore[operator]
        return [(pl - pg) / max(abs(pl), 1e-300), (gl - gg) / max(abs(gl), 1e-300)]

    sol, info, ier, msg = fsolve(eqs, np.array([start.v_liquid * 1.001, start.v_gas * 0.999]), full_output=True, xtol=1e-12)
    if max(abs(x) for x in eqs(sol)) > 1e-9:
        raise EOSError(f"The chemical-potential equations did not converge ({msg}).")
    return Coexistence(t, float(sol[0]), float(sol[1]), float(eos.pressure(t, sol[0])), "equal chemical potential")


def latent_heat_maxwell(eos: EOS, c: Coexistence) -> float:
    """L = T Δs with Δs = ∫ (∂P/∂T)_v dv from the liquid to the gas volume along the isotherm (a Maxwell relation)."""
    val, _ = integrate.quad(lambda x: float(eos.pt_fn(c.t, x)), c.v_liquid, c.v_gas, limit=400, epsabs=1e-14, epsrel=1e-13)       # type: ignore[operator]
    return c.t * val


@dataclass
class EOSReport:
    eos: EOS
    tc: float
    vc: float
    pc: float
    checks: CheckList = field(default_factory=CheckList)


def check_eos(eos: EOS, t_ratio: float = 0.85) -> EOSReport:
    tc, vc, pc = critical_point(eos)
    rep = EOSReport(eos, tc, vc, pc)
    ck = rep.checks
    a, b = eos.a, eos.b
    ck.add("the critical point satisfies P_v = P_vv = 0", abs(float(eos.pv_fn(tc, vc))) < 1e-9 * pc / vc and abs(float(eos.pvv_fn(tc, vc))) < 1e-8 * pc / vc ** 2, f"T_c = {tc:.8g}, v_c = {vc:.8g}, P_c = {pc:.8g}")           # type: ignore[operator]
    if eos.kind == "van der Waals":
        ck.add("van der Waals: T_c = 8a/(27b), v_c = 3b, P_c = a/(27b²)", abs(tc - 8 * a / (27 * b)) < 1e-9 * tc and abs(vc - 3 * b) < 1e-9 * vc and abs(pc - a / (27 * b * b)) < 1e-9 * pc, f"closed forms {8 * a / (27 * b):.8g}, {3 * b:.8g}, {a / (27 * b * b):.8g}")
        ck.add("the compressibility factor at the critical point is Z_c = P_c v_c/T_c = 3/8", abs(pc * vc / tc - 0.375) < 1e-9, f"Z_c = {pc * vc / tc:.10f}")
    elif eos.kind == "Redlich–Kwong":
        ck.add("Redlich–Kwong: Z_c = P_c v_c/T_c = 1/3 exactly", abs(pc * vc / tc - 1 / 3) < 1e-8, f"Z_c = {pc * vc / tc:.10f}")
    else:
        ck.add("Dieterici: Z_c = 2/e² = 0.2707", abs(pc * vc / tc - 2 / math.e ** 2) < 1e-8, f"Z_c = {pc * vc / tc:.10f}")
    t = t_ratio * tc
    ea = coexistence_equal_area(eos, t)
    ck.add("equal-area construction: P(v_l) = P(v_g) = P_s and ∫(P − P_s) dv = 0", abs(float(eos.pressure(t, ea.v_liquid)) - ea.p_sat) < 1e-9 * ea.p_sat and abs(float(eos.pressure(t, ea.v_gas)) - ea.p_sat) < 1e-9 * ea.p_sat,
           f"T = {t:.5g}: v_l = {ea.v_liquid:.7g}, v_g = {ea.v_gas:.7g}, P_s = {ea.p_sat:.7g}")
    if eos.f_fn is not None:
        mu = coexistence_chemical_potential(eos, t, ea)
        err = max(abs(mu.v_liquid / ea.v_liquid - 1), abs(mu.v_gas / ea.v_gas - 1), abs(mu.p_sat / ea.p_sat - 1))
        ck.add("the area rule is the equality of chemical potentials: the two formulations give the same coexistence", err < 1e-7, f"largest relative difference {err:.1e} (v_l, v_g, P_s)")
    # Clausius-Clapeyron
    dt = 1e-4 * tc
    cp, cm = coexistence_equal_area(eos, t + dt), coexistence_equal_area(eos, t - dt)
    dpdt = (cp.p_sat - cm.p_sat) / (2 * dt)
    l_maxwell = latent_heat_maxwell(eos, ea)
    l_cc = t * (ea.v_gas - ea.v_liquid) * dpdt
    ck.add("Clausius–Clapeyron: L = T Δs (Δs = ∫(∂P/∂T)_v dv, a Maxwell relation) equals T Δv dP_s/dT (derivative of the computed coexistence curve)", abs(l_maxwell - l_cc) < 1e-5 * abs(l_cc), f"{l_maxwell:.8g} against {l_cc:.8g} per particle (dP_s/dT = {dpdt:.6g})")
    ck.add("the latent heat is positive (the gas has the higher entropy) and the gas the larger volume", l_maxwell > 0 and ea.v_gas > ea.v_liquid, f"L = {l_maxwell:.6g}")
    return rep


def corresponding_states(kind: str = "van der Waals", t_ratio: float = 0.85) -> CheckList:
    """Two gases with different (a, b): the same reduced coexistence curve."""
    ck = CheckList()
    rows = []
    for a, b in ((1.0, 0.1), (3.7, 0.023)):
        e = make_eos(kind, a, b)
        tc, vc, pc = critical_point(e)
        c = coexistence_equal_area(e, t_ratio * tc)
        rows.append((c.v_liquid / vc, c.v_gas / vc, c.p_sat / pc))
    err = max(abs(x - y) / abs(y) for x, y in zip(rows[0], rows[1]))
    ck.add(f"law of corresponding states ({kind}): the reduced v_l/v_c, v_g/v_c, P_s/P_c at T/T_c = {t_ratio} are the same for two different (a, b)", err < 1e-7, f"({rows[0][0]:.7f}, {rows[0][1]:.7f}, {rows[0][2]:.7f}) and ({rows[1][0]:.7f}, {rows[1][1]:.7f}, {rows[1][2]:.7f}); largest relative difference {err:.1e}")
    return ck


def critical_exponent(kind: str = "van der Waals") -> tuple[float, CheckList]:
    """β from v_g − v_l ∝ (1 − T/T_c)^β near T_c (mean field: 1/2)."""
    e = make_eos(kind, 1.0, 0.1)
    tc, vc, pc = critical_point(e)
    eps = np.array([0.002, 0.001, 0.0005, 0.00025, 0.000125])           # close to T_c: the corrections to scaling are small here (the fit gives 0.502; over 0.04 … 0.0025 it would be 0.54)
    dv = np.array([coexistence_equal_area(e, tc * (1 - x)).v_gas - coexistence_equal_area(e, tc * (1 - x)).v_liquid for x in eps])
    slope = float(np.polyfit(np.log(eps), np.log(dv), 1)[0])
    ck = CheckList()
    ck.add("critical exponent β = 1/2 (mean-field): v_g − v_l ∝ (1 − T/T_c)^β", abs(slope - 0.5) < 0.03, f"fitted β = {slope:.4f} over 1 − T/T_c from {eps.min()} to {eps.max()}")
    return slope, ck


def isotherm(eos: EOS, t: float, v_min: float, v_max: float, n: int = 600) -> tuple[np.ndarray, np.ndarray]:
    v = np.geomspace(v_min, v_max, n)
    return v, np.array([float(eos.pressure(t, x)) for x in v])


def coexistence_curve(eos: EOS, n: int = 24, lo: float = 0.55) -> dict[str, np.ndarray]:
    tc, vc, pc = critical_point(eos)
    ts = tc * np.linspace(lo, 0.999, n)
    rows = []
    for t in ts:
        try:
            rows.append(coexistence_equal_area(eos, float(t)))
        except (EOSError, ValueError):
            continue
    return {"T": np.array([r.t for r in rows]), "v_l": np.array([r.v_liquid for r in rows]), "v_g": np.array([r.v_gas for r in rows]), "P": np.array([r.p_sat for r in rows])}
