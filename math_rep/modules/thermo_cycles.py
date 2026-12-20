"""
Thermodynamics, part 3: HEAT-ENGINE CYCLES AND ENTROPY PRODUCTION -- Streamlit-free. k_B = 1, N particles of an ideal gas with f quadratic degrees of freedom (f = 3 monatomic, 5 diatomic):
        P V = N T,   U = (f/2) N T,   C_V = (f/2) N,   γ = (f + 2)/f.

CYCLES ARE BUILT LEG BY LEG from the path, not from the textbook results. Each leg is a quasi-static path (isothermal, adiabatic, isochoric or isobaric) sampled densely in (T, V); the work W = ∫P dV, the internal-energy change ΔU = C_V ΔT and so the heat
Q = ΔU + W (first law) are obtained by QUADRATURE along the path, and the entropy change by ∫ δQ/T = ∫ (C_V dT + P dV)/T along the same path. Cycles: Carnot, Otto, Diesel, Brayton (Joule), and Stirling (isotherms joined by isochores, with and without an ideal regenerator).
THE CHECKS are the laws, applied to the numbers that came out: an adiabatic leg exchanges NO heat (the first law with Poisson's P V^γ = const reproduces Q = 0); an isothermal leg has ΔU = 0; the first law on the whole loop ΣQ = ΣW (U is a state function);
the work is the AREA enclosed in the P–V diagram (shoelace formula); ∮ δQ/T = 0 (S is a state function; each leg's ∫δQ/T equals the difference of the entropy S = N[(f/2) ln T + ln V] + const, which for f = 3 is also compared with the Sackur–Tetrode entropy
derived from the free energy of modules/thermo_potentials.py); the efficiency η = W/Q_in against its closed form (Carnot 1 − T_c/T_h, Otto 1 − r^{1−γ}, Diesel, Brayton 1 − r_p^{(1−γ)/γ}); and η ≤ 1 − T_min/T_max (Carnot's theorem), with equality only for the Carnot cycle (and the regenerative Stirling cycle).
THE SECOND LAW IN TWO RESERVOIRS: if the engine takes Q_in from a hot reservoir at T_H ≥ T_max and rejects Q_out to a cold one at T_C ≤ T_min, the entropy of the universe changes by ΔS = Q_out/T_C − Q_in/T_H ≥ 0 per cycle, zero only for a reversible engine (the Carnot cycle run between the reservoirs).

ENTROPY PRODUCTION in irreversible processes, each with its closed form and the inequality ΔS_universe ≥ 0: JOULE (free) EXPANSION ΔS = N ln(V₂/V₁) (also from the Sackur–Tetrode entropy of thermo_potentials); HEAT CONDUCTION between two bodies of heat capacity C₁, C₂ (the final temperature, the total ΔS, and the Fourier-law
ODE integrated numerically with the entropy-production rate σ = K (T₁ − T₂)²/(T₁ T₂) ≥ 0 integrated over time against the closed form); MIXING of ideal gases at equal temperature and pressure (ΔS = −N₁ ln x₁ − N₂ ln x₂ for DIFFERENT gases, and exactly 0 for the SAME gas -- the Gibbs paradox -- from the
Sackur–Tetrode entropy, which carries the 1/N!); the ENDOREVERSIBLE (Curzon–Ahlborn) engine: heat flows through finite conductances, the cycle itself is reversible, the power is maximised numerically and the efficiency at maximum power compared with 1 − √(T_c/T_h), which is below Carnot.
"""
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import sympy as sp
from scipy import integrate, optimize

from math_rep.modules.quantum_common import CheckList


class CycleError(ValueError):
    """Bad input to a cycle or entropy-production tool; the message says what to change."""


KINDS = ["Carnot", "Otto", "Diesel", "Brayton", "Stirling"]
N_PATH = 801


@dataclass
class Leg:
    name: str
    kind: str                   # isothermal | adiabatic | isochoric | isobaric
    t: np.ndarray               # T along the path
    v: np.ndarray               # V along the path
    work: float                 # ∫ P dV
    d_u: float                  # C_V ΔT
    heat: float                 # ΔU + W
    d_s: float                  # ∫ δQ/T along the path

    @property
    def p(self) -> np.ndarray:
        return self.n * self.t / self.v

    n: float = 1.0


@dataclass
class Cycle:
    kind: str
    n: float
    f: float
    gamma: float
    legs: list[Leg]
    states: list[tuple[str, float, float, float]]          # (label, T, V, P)
    params: dict[str, float]
    efficiency_closed: float
    note: str = ""
    checks: CheckList = field(default_factory=CheckList)

    @property
    def work(self) -> float:
        return sum(leg.work for leg in self.legs)

    @property
    def q_in(self) -> float:
        """Heat absorbed on the legs that exchange heat (an adiabat exchanges none, whatever rounding says)."""
        return sum(leg.heat for leg in self.legs if leg.kind != "adiabatic" and leg.heat > 0)

    @property
    def q_out(self) -> float:
        return -sum(leg.heat for leg in self.legs if leg.kind != "adiabatic" and leg.heat < 0)

    @property
    def q_hot_isotherm(self) -> float:
        """Heat absorbed on the hot isotherm: the whole input of a regenerative (Stirling) engine."""
        return next((leg.heat for leg in self.legs if leg.kind == "isothermal" and leg.heat > 0), float("nan"))

    @property
    def efficiency(self) -> float:
        return self.work / self.q_in if self.q_in > 0 else float("nan")

    @property
    def t_max(self) -> float:
        return max(float(leg.t.max()) for leg in self.legs)

    @property
    def t_min(self) -> float:
        return min(float(leg.t.min()) for leg in self.legs)

    @property
    def carnot_limit(self) -> float:
        return 1.0 - self.t_min / self.t_max


def _entropy(t: float | np.ndarray, v: float | np.ndarray, n: float, f: float) -> float | np.ndarray:
    """S = N [(f/2) ln T + ln V] + const -- the entropy of the ideal gas, derived from the free energy elsewhere (checked against thermo_potentials for f = 3)."""
    return n * (0.5 * f * np.log(t) + np.log(v))


def _leg(name: str, kind: str, t: np.ndarray, v: np.ndarray, dt: np.ndarray, dv: np.ndarray, n: float, f: float) -> Leg:
    """`dt`, `dv` are dT/ds and dV/ds along the path parameter s ∈ [0, 1] (analytic, so the quadrature error is the quadrature's alone)."""
    s = np.linspace(0.0, 1.0, len(t))
    p = n * t / v
    work = float(integrate.simpson(p * dv, x=s))
    d_u = 0.5 * f * n * float(t[-1] - t[0])
    ds = float(integrate.simpson((0.5 * f * n * dt + p * dv) / t, x=s))
    return Leg(name, kind, t, v, work, d_u, d_u + work, ds, n)


def _path(kind: str, a: tuple[float, float], b: tuple[float, float], n: float, f: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(T, V, dT/ds, dV/ds) along the leg, s ∈ [0, 1]."""
    (ta, va), (tb, vb) = a, b
    s = np.linspace(0.0, 1.0, N_PATH)
    gamma = (f + 2) / f
    if kind == "isothermal":
        v = va * (vb / va) ** s
        t = np.full_like(s, ta)
        dv, dt = v * math.log(vb / va), np.zeros_like(s)
    elif kind == "adiabatic":
        v = va * (vb / va) ** s
        t = ta * (va / v) ** (gamma - 1)
        dv, dt = v * math.log(vb / va), -(gamma - 1) * t * math.log(vb / va)
    elif kind == "isochoric":
        v = np.full_like(s, va)
        t = ta + (tb - ta) * s
        dv, dt = np.zeros_like(s), np.full_like(s, tb - ta)
    elif kind == "isobaric":
        pa = n * ta / va
        v = va + (vb - va) * s
        t = pa * v / n
        dv, dt = np.full_like(s, vb - va), np.full_like(s, pa * (vb - va) / n)
    else:
        raise CycleError(f"Unknown process '{kind}'.")
    return t, v, dt, dv


def _build(kind: str, f: float, n: float, corners: list[tuple[str, float, float]], legs: list[tuple[str, str]], params: dict[str, float], eta: float, note: str = "") -> Cycle:
    gamma = (f + 2) / f
    out = []
    for i, (lname, proc) in enumerate(legs):
        a, b = corners[i], corners[(i + 1) % len(corners)]
        t, v, dt, dv = _path(proc, (a[1], a[2]), (b[1], b[2]), n, f)
        out.append(_leg(lname, proc, t, v, dt, dv, n, f))
    states = [(lab, t, v, n * t / v) for lab, t, v in corners]
    cyc = Cycle(kind, n, f, gamma, out, states, params, eta, note)
    check_cycle(cyc)
    return cyc


def make_cycle(kind: str, f: float = 3.0, n: float = 1.0, **p: float) -> Cycle:
    """The named cycle. Parameters by kind: Carnot (t_hot, t_cold, v1, expansion_ratio); Otto (t1, v_min, compression_ratio, t3); Diesel (t1, v_min, compression_ratio, cutoff_ratio); Brayton (t1, v1, pressure_ratio, t3); Stirling (t_hot, t_cold, v_min, v_max)."""
    if f not in (3.0, 5.0, 6.0) and not 1.0 <= f <= 12.0:
        raise CycleError("f (quadratic degrees of freedom per particle) must lie between 1 and 12.")
    if n <= 0:
        raise CycleError("N must be positive.")
    g = (f + 2) / f
    if kind == "Carnot":
        th, tc, v1, r = p["t_hot"], p["t_cold"], p["v1"], p["expansion_ratio"]
        if not (th > tc > 0 and r > 1 and v1 > 0):
            raise CycleError("Carnot: need T_hot > T_cold > 0, V₁ > 0 and an expansion ratio V₂/V₁ > 1.")
        k = (th / tc) ** (f / 2)
        v2 = v1 * r
        v3, v4 = v2 * k, v1 * k
        eta = 1 - tc / th
        return _build(kind, f, n, [("1", th, v1), ("2", th, v2), ("3", tc, v3), ("4", tc, v4)], [("1→2 isothermal expansion", "isothermal"), ("2→3 adiabatic expansion", "adiabatic"), ("3→4 isothermal compression", "isothermal"), ("4→1 adiabatic compression", "adiabatic")], p, eta)
    if kind == "Otto":
        t1, vmin, r, t3 = p["t1"], p["v_min"], p["compression_ratio"], p["t3"]
        t2 = t1 * r ** (g - 1)
        if not (r > 1 and t1 > 0 and vmin > 0 and t3 > t2):
            raise CycleError(f"Otto: need r > 1 and a peak temperature T₃ above the end-of-compression temperature T₂ = {t2:.5g}.")
        t4 = t3 * r ** (1 - g)
        return _build(kind, f, n, [("1", t1, vmin * r), ("2", t2, vmin), ("3", t3, vmin), ("4", t4, vmin * r)], [("1→2 adiabatic compression", "adiabatic"), ("2→3 isochoric heating", "isochoric"), ("3→4 adiabatic expansion", "adiabatic"), ("4→1 isochoric cooling", "isochoric")], p, 1 - r ** (1 - g))
    if kind == "Diesel":
        t1, vmin, r, rho = p["t1"], p["v_min"], p["compression_ratio"], p["cutoff_ratio"]
        if not (r > 1 and rho > 1 and t1 > 0 and vmin > 0):
            raise CycleError("Diesel: need compression ratio r > 1 and cutoff ratio ρ > 1.")
        t2 = t1 * r ** (g - 1)
        t3 = t2 * rho
        v3 = vmin * rho
        t4 = t3 * (v3 / (vmin * r)) ** (g - 1)
        eta = 1 - r ** (1 - g) * (rho ** g - 1) / (g * (rho - 1))
        return _build(kind, f, n, [("1", t1, vmin * r), ("2", t2, vmin), ("3", t3, v3), ("4", t4, vmin * r)], [("1→2 adiabatic compression", "adiabatic"), ("2→3 isobaric heating", "isobaric"), ("3→4 adiabatic expansion", "adiabatic"), ("4→1 isochoric cooling", "isochoric")], p, eta)
    if kind == "Brayton":
        t1, v1, rp, t3 = p["t1"], p["v1"], p["pressure_ratio"], p["t3"]
        t2 = t1 * rp ** ((g - 1) / g)
        if not (rp > 1 and t1 > 0 and v1 > 0 and t3 > t2):
            raise CycleError(f"Brayton: need a pressure ratio > 1 and a turbine-inlet temperature T₃ above T₂ = {t2:.5g}.")
        p1 = n * t1 / v1
        v2 = v1 * rp ** (-1 / g)
        v3 = n * t3 / (rp * p1)
        t4 = t3 * rp ** ((1 - g) / g)
        v4 = n * t4 / p1
        return _build(kind, f, n, [("1", t1, v1), ("2", t2, v2), ("3", t3, v3), ("4", t4, v4)], [("1→2 adiabatic compression", "adiabatic"), ("2→3 isobaric heating", "isobaric"), ("3→4 adiabatic expansion", "adiabatic"), ("4→1 isobaric cooling", "isobaric")], p, 1 - rp ** ((1 - g) / g))
    if kind == "Stirling":
        th, tc, vmin, vmax = p["t_hot"], p["t_cold"], p["v_min"], p["v_max"]
        if not (th > tc > 0 and vmax > vmin > 0):
            raise CycleError("Stirling: need T_hot > T_cold > 0 and V_max > V_min > 0.")
        return _build(kind, f, n, [("1", th, vmin), ("2", th, vmax), ("3", tc, vmax), ("4", tc, vmin)], [("1→2 isothermal expansion (hot)", "isothermal"), ("2→3 isochoric cooling (regenerator)", "isochoric"), ("3→4 isothermal compression (cold)", "isothermal"), ("4→1 isochoric heating (regenerator)", "isochoric")], p, 1 - tc / th,
                      "closed-form efficiency is for an IDEAL REGENERATOR (the isochoric heat is recycled, so only the hot isotherm counts as heat input)")
    raise CycleError(f"Unknown cycle '{kind}'.")


DEFAULTS: dict[str, dict[str, float]] = {
    "Carnot": {"t_hot": 600.0, "t_cold": 300.0, "v1": 1.0, "expansion_ratio": 2.0},
    "Otto": {"t1": 300.0, "v_min": 1.0, "compression_ratio": 8.0, "t3": 1800.0},
    "Diesel": {"t1": 300.0, "v_min": 1.0, "compression_ratio": 18.0, "cutoff_ratio": 2.0},
    "Brayton": {"t1": 300.0, "v1": 1.0, "pressure_ratio": 8.0, "t3": 1300.0},
    "Stirling": {"t_hot": 600.0, "t_cold": 300.0, "v_min": 1.0, "v_max": 3.0},
}


def _shoelace(cyc: Cycle) -> float:
    v = np.concatenate([leg.v[:-1] for leg in cyc.legs])
    p = np.concatenate([leg.p[:-1] for leg in cyc.legs])
    return -0.5 * float(np.sum(v * np.roll(p, -1) - np.roll(v, -1) * p))          # positive for a loop run clockwise in (V, P): a heat engine


def check_cycle(cyc: Cycle) -> CheckList:
    ck = cyc.checks
    n, f, g = cyc.n, cyc.f, cyc.gamma
    scale = max(abs(leg.work) for leg in cyc.legs) + max(abs(leg.heat) for leg in cyc.legs)
    adiab = [leg for leg in cyc.legs if leg.kind == "adiabatic"]
    iso = [leg for leg in cyc.legs if leg.kind == "isothermal"]
    if adiab:
        worst = max(abs(leg.heat) for leg in adiab)
        pv = max(float(np.ptp(leg.p * leg.v ** g) / np.mean(leg.p * leg.v ** g)) for leg in adiab)
        ck.add("an adiabatic leg exchanges no heat: W + ΔU = 0 along P V^γ = const", worst < 1e-6 * scale and pv < 1e-9, f"largest |Q| on an adiabat {worst:.2e}; P V^γ varies by {pv:.1e}")
    if iso:
        worst = max(abs(leg.d_u) for leg in iso)
        ck.add("an isothermal leg has ΔU = 0, so Q = W (and P V = N T = const)", worst < 1e-9 * scale, f"largest |ΔU| on an isotherm {worst:.2e}")
    sum_du = sum(leg.d_u for leg in cyc.legs)
    ck.add("internal energy is a state function: ΣΔU over the closed loop is 0", abs(sum_du) < 1e-9 * scale, f"ΣΔU = {sum_du:.2e}")
    q_sum = sum(leg.heat for leg in cyc.legs)
    ck.add("first law on the loop: ΣQ = ΣW", abs(q_sum - cyc.work) < 1e-6 * scale, f"ΣQ = {q_sum:.8g}, ΣW = {cyc.work:.8g}")
    area = _shoelace(cyc)
    ck.add("the net work is the area enclosed by the loop in the P–V diagram", abs(area - cyc.work) < 2e-4 * max(abs(cyc.work), 1e-12), f"shoelace area {area:.8g}, ∮P dV {cyc.work:.8g}")
    ds_err = max(abs(leg.d_s - (float(_entropy(leg.t[-1], leg.v[-1], n, f)) - float(_entropy(leg.t[0], leg.v[0], n, f)))) for leg in cyc.legs)
    ck.add("entropy is a state function: each leg's ∫δQ/T equals S(end) − S(start), so ∮δQ/T = 0", ds_err < 1e-6 * n * max(1.0, f) and abs(sum(leg.d_s for leg in cyc.legs)) < 1e-6 * n * max(1.0, f), f"largest leg mismatch {ds_err:.1e}, ∮δQ/T = {sum(leg.d_s for leg in cyc.legs):.2e}")
    eta = cyc.efficiency
    top = cyc.work / cyc.q_hot_isotherm if cyc.kind == "Stirling" else eta          # an ideal regenerator recycles the isochoric heat
    ck.add(f"η = W/Q_in agrees with the closed form ({cyc.kind})", abs(top - cyc.efficiency_closed) < 1e-4 * max(cyc.efficiency_closed, 1e-12),
           f"computed {top:.8g}" + (f" with an ideal regenerator ({eta:.6g} without)" if cyc.kind == "Stirling" else "") + f", closed form {cyc.efficiency_closed:.8g}")
    lim = cyc.carnot_limit
    ck.add("Carnot's theorem: η ≤ 1 − T_min/T_max (equality only for the Carnot cycle and the regenerative Stirling cycle)", top <= lim + 1e-9 and (cyc.kind in ("Carnot", "Stirling") or top < lim), f"η = {top:.6g}, Carnot limit {lim:.6g}")
    return ck


# ------------------------------------------------------------------------------------------ second law with two reservoirs

@dataclass
class ReservoirResult:
    t_hot: float
    t_cold: float
    q_in: float
    q_out: float
    d_s_hot: float
    d_s_cold: float
    d_s_universe: float
    lost_work: float
    checks: CheckList = field(default_factory=CheckList)


def two_reservoirs(cyc: Cycle, t_hot: float, t_cold: float) -> ReservoirResult:
    """The engine takes Q_in from a reservoir at t_hot (≥ T_max) and gives Q_out to one at t_cold (≤ T_min); the working gas returns to its state, so the entropy change of the universe is that of the reservoirs."""
    if t_hot < cyc.t_max * (1 - 1e-12) or t_cold > cyc.t_min * (1 + 1e-12) or t_cold <= 0:
        raise CycleError(f"The hot reservoir must be at least T_max = {cyc.t_max:.5g} and the cold one at most T_min = {cyc.t_min:.5g} (heat must flow from hot to cold).")
    qin = cyc.q_hot_isotherm if cyc.kind == "Stirling" else cyc.q_in
    qout = qin - cyc.work
    ds_h, ds_c = -qin / t_hot, qout / t_cold
    total = ds_h + ds_c
    # the work that a Carnot engine between the same reservoirs would have delivered from the same heat, less the work obtained
    lost = qin * (1 - t_cold / t_hot) - cyc.work
    res = ReservoirResult(t_hot, t_cold, qin, qout, ds_h, ds_c, total, lost)
    ck = res.checks
    ck.add("second law: ΔS_universe = Q_out/T_C − Q_in/T_H ≥ 0", total >= -1e-9 * qin / t_cold, f"ΔS_universe = {total:.6g}")
    ck.add("the lost work equals T_C ΔS_universe (Gouy–Stodola)", abs(lost - t_cold * total) < 1e-7 * max(abs(qin), 1e-12), f"W_lost = {lost:.8g}, T_C ΔS = {t_cold * total:.8g}")
    rev = abs(t_hot - cyc.t_max) < 1e-9 * t_hot and abs(t_cold - cyc.t_min) < 1e-9 * t_cold and cyc.kind in ("Carnot", "Stirling")
    if rev:
        ck.add("reservoirs at the cycle's extreme temperatures with an isothermal exchange: reversible, ΔS_universe = 0", abs(total) < 1e-7 * qin / t_cold, f"ΔS_universe = {total:.2e}")
    return res


# ------------------------------------------------------------------------------------------ irreversible processes

@dataclass
class Production:
    name: str
    rows: dict[str, float]
    checks: CheckList = field(default_factory=CheckList)
    series: dict[str, np.ndarray] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _st_expr() -> tuple[sp.Expr, tuple[sp.Symbol, sp.Symbol, sp.Symbol]]:
    from math_rep.modules import thermo_potentials as tp
    return tp.derive(tp.ideal_gas()).S, (tp.T, tp.V, tp.N)


def _st_entropy(t: float, v: float, n: float) -> float:
    """The Sackur–Tetrode entropy from the free energy of thermo_potentials (ħ = m = 1): the same S as modules/thermo_potentials.ideal_gas derives."""
    expr, (st, sv, sn) = _st_expr()
    return float(expr.subs({st: sp.Float(t, 30), sv: sp.Float(v, 30), sn: sp.Float(n, 30)}).evalf(30))


def joule_expansion(n: float = 100.0, v1: float = 1.0, v2: float = 3.0, t: float = 1.3) -> Production:
    if not (n > 0 and v1 > 0 and v2 > v1 and t > 0):
        raise CycleError("Joule expansion: need N > 0, T > 0 and V₂ > V₁ > 0.")
    ds = n * math.log(v2 / v1)
    ds_st = _st_entropy(t, v2, n) - _st_entropy(t, v1, n)
    p = Production("Free (Joule) expansion into a vacuum", {"ΔS_gas": ds, "ΔS_surroundings": 0.0, "ΔS_universe": ds, "ΔT": 0.0})
    p.checks.add("ΔS = N ln(V₂/V₁) for an ideal gas (T unchanged: no work, no heat)", abs(ds - ds_st) < 1e-9 * abs(ds), f"formula {ds:.10g}, from the Sackur–Tetrode entropy {ds_st:.10g}")
    p.checks.add("second law: the entropy of the universe increases (the process cannot be undone without work)", ds > 0, f"ΔS_universe = {ds:.6g}")
    return p


def heat_conduction(c1: float = 2.0, t1: float = 400.0, c2: float = 3.0, t2: float = 300.0, k: float = 0.5) -> Production:
    """Two bodies (heat capacities c1, c2) exchanging heat through a conductance k (Fourier's law), integrated numerically."""
    if min(c1, c2, t1, t2, k) <= 0:
        raise CycleError("Heat conduction: capacities, temperatures and the conductance must be positive.")
    tf = (c1 * t1 + c2 * t2) / (c1 + c2)
    ds_closed = c1 * math.log(tf / t1) + c2 * math.log(tf / t2)

    def rhs(_t, y):
        a, b, s = y
        q = k * (a - b)
        return [-q / c1, q / c2, k * (a - b) ** 2 / (a * b)]

    tau = (1 / c1 + 1 / c2) * k
    t_end = 40.0 / tau
    sol = integrate.solve_ivp(rhs, (0.0, t_end), [t1, t2, 0.0], method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True)
    ts = np.linspace(0.0, t_end, 200)
    y = sol.sol(ts)
    sigma = k * (y[0] - y[1]) ** 2 / (y[0] * y[1])
    s_dyn = float(sol.y[2, -1])
    p = Production("Heat conduction between two bodies", {"final temperature": tf, "ΔS_hot body": c1 * math.log(tf / t1), "ΔS_cold body": c2 * math.log(tf / t2), "ΔS_universe": ds_closed, "∫σ dt (integrated)": s_dyn},
                   series={"t": ts, "T_1": y[0], "T_2": y[1], "σ": sigma, "S_produced": y[2]})
    ck = p.checks
    ck.add("the bodies reach T_f = (C₁T₁ + C₂T₂)/(C₁ + C₂) (energy conservation)", abs(float(sol.y[0, -1]) - tf) < 1e-8 * tf and abs(float(sol.y[1, -1]) - tf) < 1e-8 * tf, f"integrated {float(sol.y[0, -1]):.8g}, {float(sol.y[1, -1]):.8g}; formula {tf:.8g}")
    ck.add("energy is conserved at every time: C₁T₁ + C₂T₂ is constant", float(np.ptp(c1 * y[0] + c2 * y[1])) < 1e-8 * (c1 * t1 + c2 * t2), f"variation {float(np.ptp(c1 * y[0] + c2 * y[1])):.1e}")
    ck.add("the entropy produced, ∫σ dt with σ = K(T₁ − T₂)²/(T₁T₂), equals C₁ ln(T_f/T₁) + C₂ ln(T_f/T₂)", abs(s_dyn - ds_closed) < 1e-6 * abs(ds_closed) + 1e-12, f"integrated {s_dyn:.10g}, closed form {ds_closed:.10g}")
    ck.add("the production rate is never negative", bool(np.all(sigma >= -1e-15)), f"minimum σ = {float(sigma.min()):.2e}")
    ck.add("second law: ΔS_universe ≥ 0 (zero only if T₁ = T₂)", ds_closed >= -1e-12, f"ΔS_universe = {ds_closed:.6g}")
    return p


def mixing(n1: float = 100.0, n2: float = 100.0, t: float = 1.3, same_gas: bool = False) -> Production:
    """Two ideal gases at the same T and P (so V_i ∝ N_i) are allowed to mix."""
    if min(n1, n2, t) <= 0:
        raise CycleError("Mixing: N₁, N₂ and T must be positive.")
    v1, v2 = n1 / 10.0, n2 / 10.0                      # equal pressure P = 10 T... (density 10 per unit volume)
    x1, x2 = n1 / (n1 + n2), n2 / (n1 + n2)
    closed = 0.0 if same_gas else -(n1 * math.log(x1) + n2 * math.log(x2))
    if same_gas:
        s_mix = _st_entropy(t, v1 + v2, n1 + n2) - _st_entropy(t, v1, n1) - _st_entropy(t, v2, n2)
    else:
        s_mix = (_st_entropy(t, v1 + v2, n1) - _st_entropy(t, v1, n1)) + (_st_entropy(t, v1 + v2, n2) - _st_entropy(t, v2, n2))      # each gas expands freely into the whole volume
    p = Production("Mixing of the same gas (Gibbs paradox)" if same_gas else "Mixing of two different ideal gases", {"ΔS_mix": s_mix, "closed form": closed})
    ck = p.checks
    ck.add("ΔS_mix = " + ("0: removing a partition from identical gases at equal T and P changes nothing (the 1/N! in the entropy)" if same_gas else "−N₁ ln x₁ − N₂ ln x₂ (each gas expands into the whole volume)"),
           abs(s_mix - closed) < 1e-7 * max(abs(closed), 1.0), f"from the Sackur–Tetrode entropy {s_mix:.10g}, closed form {closed:.10g}")
    ck.add("second law: ΔS ≥ 0", s_mix >= -1e-7, f"ΔS_mix = {s_mix:.6g}")
    return p


@dataclass
class Endoreversible:
    t_hot: float
    t_cold: float
    t_hot_work: float
    t_cold_work: float
    power: float
    efficiency: float
    eta_ca: float
    eta_carnot: float
    sigma: float
    scan: dict[str, np.ndarray]
    checks: CheckList = field(default_factory=CheckList)


def curzon_ahlborn(t_hot: float = 600.0, t_cold: float = 300.0, conductance: float = 1.0) -> Endoreversible:
    """A reversible engine between working temperatures T_h' < T_H and T_c' > T_C, coupled to the reservoirs by equal conductances K. Heat per cycle Q_h = K (T_H − T_h') t_h, Q_c = K (T_c' − T_C) t_c;
    reversibility of the engine, Q_h/T_h' = Q_c/T_c', fixes t_h/t_c. The power W/(t_h + t_c) is maximised over (T_h', T_c') numerically."""
    if not (t_hot > t_cold > 0 and conductance > 0):
        raise CycleError("Curzon–Ahlborn: need T_hot > T_cold > 0 and a positive conductance.")

    def parts(x):
        a, b = x
        if not (t_cold < b < a < t_hot):
            return None
        rho = (b - t_cold) * a / ((t_hot - a) * b)                  # t_h/t_c from Q_h/T_h' = Q_c/T_c'
        q_h = conductance * (t_hot - a) * rho / (1 + rho)           # per unit cycle time
        q_c = conductance * (b - t_cold) / (1 + rho)
        return q_h - q_c, q_h, q_c

    def neg_power(x):
        r = parts(x)
        return 0.0 if r is None else -r[0]

    best = optimize.minimize(neg_power, [0.7 * t_hot + 0.3 * t_cold, 0.3 * t_hot + 0.7 * t_cold], method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-16, "maxiter": 4000})
    a, b = (float(v) for v in best.x)
    pw, qh, qc = parts((a, b))
    eta = pw / qh
    eta_ca = 1 - math.sqrt(t_cold / t_hot)
    sigma = qc / t_cold - qh / t_hot                                  # entropy production per unit time in the two thermal resistances
    grid = np.linspace(t_cold * 1.001, t_hot * 0.999, 200)
    scan_eta = []
    scan_p = []
    for x in grid:                                                    # efficiency against power along the optimum for each T_h' (T_c' optimised)
        r = optimize.minimize_scalar(lambda y: 0.0 if parts((x, y)) is None else -parts((x, y))[0], bounds=(t_cold * 1.0001, x * 0.9999), method="bounded", options={"xatol": 1e-10})
        rr = parts((x, float(r.x)))
        if rr is not None and rr[1] > 0:
            scan_eta.append(rr[0] / rr[1])
            scan_p.append(rr[0])
    res = Endoreversible(t_hot, t_cold, a, b, pw, eta, eta_ca, 1 - t_cold / t_hot, sigma, {"efficiency": np.array(scan_eta), "power": np.array(scan_p)})
    ck = res.checks
    ck.add("efficiency at maximum power is the Curzon–Ahlborn value 1 − √(T_c/T_h)", abs(eta - eta_ca) < 1e-6, f"numerical optimum {eta:.8f}, closed form {eta_ca:.8f}")
    ck.add("the working temperatures at maximum power are T_h' = (T_H + √(T_H T_C))/2 and T_c' = (T_C + √(T_H T_C))/2", abs(a - 0.5 * (t_hot + math.sqrt(t_hot * t_cold))) < 1e-4 * t_hot and abs(b - 0.5 * (t_cold + math.sqrt(t_hot * t_cold))) < 1e-4 * t_hot, f"T_h' = {a:.6g}, T_c' = {b:.6g}")
    ck.add("below Carnot's efficiency, with strictly positive entropy production in the thermal resistances", eta < res.eta_carnot and sigma > 0, f"η_CA = {eta:.5f} < η_Carnot = {res.eta_carnot:.5f}; σ = {sigma:.5g} per unit time")
    ck.add("the power is maximal: the numerical maximum is not exceeded anywhere on a scan of the working temperatures", all(p_ <= pw * (1 + 1e-9) for p_ in scan_p), f"largest scanned power / optimum = {max(scan_p) / pw:.8f}")
    return res


def sackur_tetrode_agreement(f: float = 3.0, n: float = 100.0) -> CheckList:
    """The ideal-gas entropy used for the cycles against the Sackur–Tetrode entropy of the free energy in thermo_potentials, between two states (the additive constant cancels)."""
    ck = CheckList()
    t1, v1, t2, v2 = 1.3, 700.0, 2.9, 250.0
    mine = float(_entropy(t2, v2, n, f) - _entropy(t1, v1, n, f))
    ref = _st_entropy(t2, v2, n) - _st_entropy(t1, v1, n)
    ck.add("S = N[(f/2) ln T + ln V] + const has the same differences as the Sackur–Tetrode entropy (f = 3)", f != 3.0 or abs(mine - ref) < 1e-9 * abs(ref), f"{mine:.10g} against {ref:.10g}" if f == 3.0 else "the Sackur–Tetrode comparison is for the monatomic gas (f = 3)")
    return ck


def entropy_symbolic() -> sp.Expr:
    """S(T, V) of the f-dof ideal gas as an expression, for display."""
    t, v, n, f = sp.symbols("T V N f", positive=True)
    return n * (f / 2 * sp.log(t) + sp.log(v))
