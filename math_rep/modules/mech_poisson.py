"""
Analytical mechanics, part 1: POISSON BRACKETS, CANONICAL TRANSFORMATIONS AND ROUTH REDUCTION -- Streamlit-free, symbolic (SymPy) with numeric confirmation.

The Lagrangian -> Hamiltonian machinery, the Euler-Lagrange equations and the automatic search for Noether charges already live in modules/cc_hamiltonian.py (the numerics-and-verification lab); this module
adds what that front end does not have and builds on it:

  * THE POISSON ALGEBRA {f, g} = Σ (∂f/∂q_i ∂g/∂p_i − ∂f/∂p_i ∂g/∂q_i). Fundamental brackets, antisymmetry, the Leibniz rule and the JACOBI IDENTITY for functions you type; the equation of motion
    df/dt = {f, H} checked against the chain rule with Hamilton's equations; POISSON'S THEOREM (the bracket of two constants of motion is a constant of motion) tested on the angular momentum
    components {L_i, L_j} = ε_ijk L_k and {L², L_i} = 0 of a particle in 3-D.
  * CANONICAL TRANSFORMATIONS. A transformation (q, p) → (Q, P) typed as expressions is canonical iff {Q_i, Q_j} = 0, {P_i, P_j} = 0, {Q_i, P_j} = δ_ij. Tested two ways that share no code: the symbolic brackets
    (zero-tested exactly, with a 40-digit numeric fallback) and the symplectic condition JᵀΩJ = Ω on the numeric Jacobian (central differences) at random points. With the inverse transformation and H typed,
    the new Hamiltonian K(Q, P) = H(q(Q, P), p(Q, P)) is formed and the DYNAMICS is compared: the trajectory of H, transformed, must equal the trajectory of K.
    Examples: the exchange (Q, P) = (p, −q), a point transformation, the action–angle variables of the oscillator (K = ωP), and two NON-canonical maps that must be rejected.
  * ROUTH REDUCTION. For a Lagrangian with a cyclic coordinate c (∂L/∂c = 0) the momentum p_c is constant; the Routhian R = L − p_c ċ is a Lagrangian for the remaining coordinates with p_c a parameter
    (the effective potential). The reduced system is integrated and compared with the full system's remaining coordinates from the same initial data.
"""
from dataclasses import dataclass, field
from typing import Any

import mpmath
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from math_rep.modules import cc_hamiltonian as ch
from math_rep.modules.cc_common import CrossCuttingError, names_in, parse_with
from math_rep.modules.mech_common import MechError
from math_rep.modules.quantum_common import CheckList
from math_rep.modules.timeout_utils import ComputationTimeoutError, run_with_timeout


MAX_DOF = 4


def phase_symbols(coords: list[str], text_list: list[str]) -> dict[str, sp.Symbol]:
    if not coords or len(set(coords)) != len(coords) or not all(c.isidentifier() for c in coords):
        raise MechError("Give distinct coordinate names, e.g. 'x, y'.")
    if len(coords) > MAX_DOF:
        raise MechError(f"At most {MAX_DOF} degrees of freedom.")
    syms: dict[str, sp.Symbol] = {}
    for c in coords:
        syms[c] = sp.Symbol(c, real=True)
        syms[f"p_{c}"] = sp.Symbol(f"p_{c}", real=True)
    for tx in text_list:
        for n in names_in(tx):
            if n not in syms:
                syms[n] = sp.Symbol(n, positive=True)
    return syms


def parse_phase(texts: list[str], coords: list[str], what: str = "Function") -> tuple[list[sp.Expr], dict[str, sp.Symbol]]:
    syms = phase_symbols(coords, texts)
    out = []
    for k, tx in enumerate(texts):
        try:
            out.append(parse_with(tx, syms))
        except CrossCuttingError as exc:
            raise MechError(f"{what} {k + 1}: {exc}") from None
    return out, syms


def bracket(f: sp.Expr, g: sp.Expr, q: list[sp.Symbol], p: list[sp.Symbol]) -> sp.Expr:
    return sum(sp.diff(f, qi) * sp.diff(g, pi) - sp.diff(f, pi) * sp.diff(g, qi) for qi, pi in zip(q, p))


# ------------------------------------------------------------------------------------------ the zero test

def is_zero(expr: sp.Expr, seed: int = 0) -> tuple[bool, str]:
    """(holds, how): exact simplification first (time-limited), then random points with 40-digit arithmetic."""
    if expr == 0:
        return True, "identically zero"
    if sp.count_ops(expr) <= 250:
        try:
            if run_with_timeout(sp.simplify, expr, timeout=5.0, label="bracket") == 0:
                return True, "simplifies to exactly 0"
        except ComputationTimeoutError:
            pass
    free = sorted(expr.free_symbols, key=lambda s: s.name)
    rng = np.random.default_rng(seed)
    mpmath.mp.dps = 40
    fn = sp.lambdify(free, expr, "mpmath")
    worst = 0.0
    for _ in range(6):
        vals = [mpmath.mpf(float(rng.uniform(0.4, 1.6))) for _ in free]
        try:
            worst = max(worst, abs(float(fn(*vals))))
        except (ZeroDivisionError, ValueError):
            continue
    return worst < 1e-25, f"not simplified to 0; at 6 random points with 40-digit arithmetic the largest value is {worst:.1e}"


# ------------------------------------------------------------------------------------------ the algebra

@dataclass
class AlgebraReport:
    brackets: dict[str, sp.Expr]
    checks: CheckList
    q: list[sp.Symbol]
    p: list[sp.Symbol]


def poisson_algebra(coords: list[str], f_text: str, g_text: str, h_text: str, hamiltonian_text: str | None = None) -> AlgebraReport:
    """{f, g}, {g, h}, ... for functions of (q, p) and the identities they must obey."""
    exprs, syms = parse_phase([f_text, g_text, h_text] + ([hamiltonian_text] if hamiltonian_text else []), coords)
    f, g, h = exprs[:3]
    q, p = [syms[c] for c in coords], [syms[f"p_{c}"] for c in coords]
    ck = CheckList()
    n = len(q)
    ok = all(is_zero(bracket(q[i], q[j], q, p))[0] and is_zero(bracket(p[i], p[j], q, p))[0] and is_zero(bracket(q[i], p[j], q, p) - (1 if i == j else 0))[0] for i in range(n) for j in range(n))
    ck.add("fundamental brackets {q_i, q_j} = 0, {p_i, p_j} = 0, {q_i, p_j} = δ_ij", ok, f"checked for all {n * n} pairs")
    fg, gf = bracket(f, g, q, p), bracket(g, f, q, p)
    holds, how = is_zero(fg + gf)
    ck.add("antisymmetry {f, g} = −{g, f}", holds, how)
    holds, how = is_zero(bracket(f * g, h, q, p) - f * bracket(g, h, q, p) - bracket(f, h, q, p) * g)
    ck.add("Leibniz rule {f g, h} = f {g, h} + {f, h} g", holds, how)
    jac = bracket(f, bracket(g, h, q, p), q, p) + bracket(g, bracket(h, f, q, p), q, p) + bracket(h, bracket(f, g, q, p), q, p)
    holds, how = is_zero(jac)
    ck.add("Jacobi identity {f, {g, h}} + {g, {h, f}} + {h, {f, g}} = 0", holds, how)
    brs = {"{f, g}": sp.simplify(fg), "{g, h}": sp.simplify(bracket(g, h, q, p)), "{h, f}": sp.simplify(bracket(h, f, q, p))}
    if hamiltonian_text:
        hh = exprs[3]
        dq = [sp.diff(hh, pi) for pi in p]
        dp = [-sp.diff(hh, qi) for qi in q]
        chain = sum(sp.diff(f, qi) * dqi + sp.diff(f, pi) * dpi for qi, pi, dqi, dpi in zip(q, p, dq, dp))
        holds, how = is_zero(chain - bracket(f, hh, q, p))
        ck.add("df/dt = {f, H}: the chain rule with Hamilton's equations equals the bracket", holds, how)
        brs["{f, H}"] = sp.simplify(bracket(f, hh, q, p))
    return AlgebraReport(brs, ck, q, p)


def angular_momentum_algebra() -> AlgebraReport:
    """{L_i, L_j} = ε_ijk L_k, {L², L_i} = 0 and {L_i, p_j} = ε_ijk p_k for a particle in 3-D, and Poisson's theorem for a central Hamiltonian."""
    coords = ["x", "y", "z"]
    syms = phase_symbols(coords, [])
    q, p = [syms[c] for c in coords], [syms[f"p_{c}"] for c in coords]
    r, mom = sp.Matrix(q), sp.Matrix(p)
    lvec = r.cross(mom)
    ck = CheckList()
    eps = sp.LeviCivita
    bad = []
    for i in range(3):
        for j in range(3):
            want = sum(eps(i, j, k) * lvec[k] for k in range(3))
            if sp.simplify(bracket(lvec[i], lvec[j], q, p) - want) != 0:
                bad.append((i, j))
    ck.add("{L_i, L_j} = ε_ijk L_k (the Lie algebra of rotations)", not bad, "all nine brackets agree" if not bad else f"fails for {bad}")
    l2 = sum(c ** 2 for c in lvec)
    ck.add("{L², L_i} = 0 for every component", all(sp.simplify(bracket(l2, lvec[i], q, p)) == 0 for i in range(3)), "L² commutes with L_x, L_y, L_z")
    bad = [(i, j) for i in range(3) for j in range(3) if sp.simplify(bracket(lvec[i], p[j], q, p) - sum(eps(i, j, k) * p[k] for k in range(3))) != 0]
    ck.add("{L_i, p_j} = ε_ijk p_k (momentum transforms as a vector under rotations)", not bad, "all nine brackets agree" if not bad else f"fails for {bad}")
    kk = sp.Symbol("k", positive=True)
    h = (p[0] ** 2 + p[1] ** 2 + p[2] ** 2) / 2 - kk / sp.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
    conserved = [sp.simplify(bracket(lvec[i], h, q, p)) == 0 for i in range(3)]
    ck.add("all three components of L are constants of motion for a central Hamiltonian ({L_i, H} = 0)", all(conserved), "Kepler Hamiltonian p²/2 − k/r")
    thm = sp.simplify(bracket(bracket(lvec[0], lvec[1], q, p), h, q, p))
    ck.add("Poisson's theorem: {L_x, L_y} = L_z is itself a constant of motion", thm == 0, "{{L_x, L_y}, H} = 0")
    a_vec = mom.cross(lvec) - kk * r / sp.sqrt(sum(c ** 2 for c in q))
    conserved_a = [sp.simplify(bracket(a_vec[i], h, q, p)) == 0 for i in range(3)]
    ck.add("the Laplace–Runge–Lenz vector p × L − k r̂ is a constant of the Kepler problem (a hidden symmetry)", all(conserved_a), "{A_i, H} = 0 for all three components")
    ck.add("…and {A_x, L_y} = A_z-type closure: {L_i, A_j} = ε_ijk A_k", all(sp.simplify(bracket(lvec[i], a_vec[j], q, p) - sum(eps(i, j, k) * a_vec[k] for k in range(3))) == 0 for i in range(3) for j in range(3)), "A transforms as a vector")
    return AlgebraReport({"{L_x, L_y}": sp.simplify(bracket(lvec[0], lvec[1], q, p))}, ck, q, p)


# ------------------------------------------------------------------------------------------ canonical transformations

@dataclass
class CanonicalReport:
    Q: list[sp.Expr]
    P: list[sp.Expr]
    brackets: dict[str, sp.Expr]
    canonical: bool
    checks: CheckList
    K: sp.Expr | None = None
    max_dynamics_error: float | None = None


def _symplectic_numeric(fns: Any, n: int, pts: np.ndarray, h: float = 1e-6) -> float:
    """Largest |JᵀΩJ − Ω| of the map z = (q, p) → (Q, P) by central differences at the given points."""
    omega = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
    worst = 0.0
    for z in pts:
        jac = np.zeros((2 * n, 2 * n))
        for j in range(2 * n):
            d = np.zeros(2 * n)
            d[j] = h
            jac[:, j] = (np.array(fns(*(z + d)), float) - np.array(fns(*(z - d)), float)) / (2 * h)
        worst = max(worst, float(np.max(np.abs(jac.T @ omega @ jac - omega))))
    return worst


def check_canonical(coords: list[str], Q_texts: list[str], P_texts: list[str], H_text: str | None = None, inverse_q: list[str] | None = None, inverse_p: list[str] | None = None,
                    z0: list[float] | None = None, t_end: float = 5.0) -> CanonicalReport:
    n = len(coords)
    if len(Q_texts) != n or len(P_texts) != n:
        raise MechError(f"Give {n} expression(s) for Q and {n} for P.")
    exprs, syms = parse_phase(Q_texts + P_texts, coords)
    Q, P = exprs[:n], exprs[n:]
    q, p = [syms[c] for c in coords], [syms[f"p_{c}"] for c in coords]
    ck = CheckList()
    br = {}
    all_ok = True
    for i in range(n):
        for j in range(n):
            for name, a, b, want in ((f"{{Q{i + 1}, Q{j + 1}}}", Q[i], Q[j], 0), (f"{{P{i + 1}, P{j + 1}}}", P[i], P[j], 0), (f"{{Q{i + 1}, P{j + 1}}}", Q[i], P[j], 1 if i == j else 0)):
                val = sp.simplify(bracket(a, b, q, p))
                br[name] = val
                holds, _ = is_zero(val - want)
                all_ok = all_ok and holds
    ck.add("the fundamental brackets {Q_i, Q_j} = 0, {P_i, P_j} = 0, {Q_i, P_j} = δ_ij hold", all_ok, "; ".join(f"{k} = {v}" for k, v in list(br.items())[:6]) + (" …" if len(br) > 6 else ""))
    rng = np.random.default_rng(2)
    pvals = {sym: 1.0 for e in Q + P for sym in e.free_symbols if sym not in q + p}                      # constants such as m, ω take the value 1 in the numeric tests
    fn = sp.lambdify(q + p, [e.subs(pvals) for e in Q + P], "numpy")
    pts = rng.uniform(0.4, 1.6, size=(6, 2 * n))
    with np.errstate(all="ignore"):
        defect = _symplectic_numeric(fn, n, pts)
    agree = (defect < 1e-6) == all_ok
    ck.add("the numeric Jacobian test (JᵀΩJ = Ω, central differences at random points) agrees with the symbolic brackets", agree, f"largest |JᵀΩJ − Ω| = {defect:.2e}: the map is {'symplectic' if defect < 1e-6 else 'not symplectic'} numerically, {'canonical' if all_ok else 'not canonical'} symbolically")
    rep = CanonicalReport(Q, P, br, all_ok, ck)
    if H_text and inverse_q and inverse_p and all_ok:
        _dynamics_check(rep, coords, H_text, inverse_q, inverse_p, z0, t_end, syms, q, p, n)
    return rep


def _dynamics_check(rep: CanonicalReport, coords: list[str], H_text: str, inv_q: list[str], inv_p: list[str], z0: list[float] | None, t_end: float, syms: dict[str, sp.Symbol],
                    q: list[sp.Symbol], p: list[sp.Symbol], n: int) -> None:
    ex_h, s2 = parse_phase([H_text], coords, "H")
    H = ex_h[0]
    Qs = [sp.Symbol(f"Q{i + 1}", real=True) for i in range(n)]
    Ps = [sp.Symbol(f"P{i + 1}", real=True) for i in range(n)]
    sub_syms = {**s2, **{f"Q{i + 1}": Qs[i] for i in range(n)}, **{f"P{i + 1}": Ps[i] for i in range(n)}}
    try:
        iq = [parse_with(t, sub_syms) for t in inv_q]
        ip = [parse_with(t, sub_syms) for t in inv_p]
    except CrossCuttingError as exc:
        raise MechError(f"Inverse transformation: {exc}") from None
    sub = {**dict(zip(q, iq)), **dict(zip(p, ip))}
    K = sp.simplify(H.subs(sub, simultaneous=True))
    rep.K = K
    params = {s.name: 1.0 for s in (H.free_symbols | K.free_symbols) if s not in q + p + Qs + Ps}
    psub = {s: params[s.name] for s in (H.free_symbols | K.free_symbols) if s.name in params}
    z0 = z0 or [0.7 + 0.2 * i for i in range(n)] + [0.4 - 0.1 * i for i in range(n)]
    fH = sp.lambdify(q + p, [sp.diff(H, pi).subs(psub) for pi in p] + [-sp.diff(H, qi).subs(psub) for qi in q], "numpy")
    fK = sp.lambdify(Qs + Ps, [sp.diff(K, pi).subs(psub) for pi in Ps] + [-sp.diff(K, qi).subs(psub) for qi in Qs], "numpy")
    fmap = sp.lambdify(q + p, [e.subs(psub) for e in rep.Q + rep.P], "numpy")
    ts = np.linspace(0, t_end, 60)
    sol = solve_ivp(lambda t, z: fH(*z), (0, t_end), z0, t_eval=ts, method="DOP853", rtol=1e-11, atol=1e-13)
    w0 = np.array(fmap(*z0), float)
    solk = solve_ivp(lambda t, w: fK(*w), (0, t_end), w0, t_eval=ts, method="DOP853", rtol=1e-11, atol=1e-13)
    if sol.status != 0 or solk.status != 0 or solk.y.shape[1] != len(ts) or sol.y.shape[1] != len(ts):
        raise MechError("The integration left the region where the transformation is defined (a branch point or a singularity); choose other initial values.")
    # angles may wrap: compare through the inverse map, which is single-valued on phase space
    back = sp.lambdify(Qs + Ps, [e.subs(psub) for e in iq + ip], "numpy")
    lifted = np.array([np.array(back(*solk.y[:, k]), float) for k in range(len(ts))]).T
    err = float(np.max(np.abs(lifted - sol.y)))
    rep.max_dynamics_error = err
    rep.checks.add("dynamics: the trajectory of H, mapped to (Q, P), equals the trajectory of K(Q, P) (compared through the inverse map)", err < 1e-6, f"K = {K}; largest phase-space difference over t ∈ [0, {t_end:g}]: {err:.2e}")


CANONICAL_EXAMPLES: dict[str, dict] = {
    "Exchange of coordinate and momentum, (Q, P) = (p, −q)": dict(coords=["x"], Q=["p_x"], P=["-x"], H="p_x^2/2 + x^2/2", inv_q=["-P1"], inv_p=["Q1"]),
    "Point transformation, Q = e^x": dict(coords=["x"], Q=["exp(x)"], P=["p_x*exp(-x)"], H="p_x^2/2 + x^2/2", inv_q=["log(Q1)"], inv_p=["P1*Q1"]),
    "Action–angle variables of the oscillator": dict(coords=["x"], Q=["atan(m*w*x/p_x)"], P=["(p_x^2 + m^2*w^2*x^2)/(2*m*w)"], H="p_x^2/(2*m) + m*w^2*x^2/2", inv_q=["sqrt(2*P1/(m*w))*sin(Q1)"],
                                                    inv_p=["sqrt(2*m*w*P1)*cos(Q1)"]),
    "Not canonical: Q = x p, P = x": dict(coords=["x"], Q=["x*p_x"], P=["x"], H=None, inv_q=None, inv_p=None),
    "Not canonical: Q = 2x, P = p": dict(coords=["x"], Q=["2*x"], P=["p_x"], H=None, inv_q=None, inv_p=None),
    "Rotation of the coordinates by 45° (two degrees of freedom)": dict(coords=["x", "y"], Q=["(x + y)/sqrt(2)", "(x - y)/sqrt(2)"], P=["(p_x + p_y)/sqrt(2)", "(p_x - p_y)/sqrt(2)"], H="(p_x^2 + p_y^2)/2 + (x^2 + y^2)/2 + x*y",
                                                                       inv_q=["(Q1 + Q2)/sqrt(2)", "(Q1 - Q2)/sqrt(2)"], inv_p=["(P1 + P2)/sqrt(2)", "(P1 - P2)/sqrt(2)"]),
    "Not canonical: mixing a coordinate with the wrong momentum": dict(coords=["x", "y"], Q=["(x + p_y)/sqrt(2)", "(y - p_x)/sqrt(2)"], P=["(p_x + y)/sqrt(2)", "(p_y - x)/sqrt(2)"], H=None, inv_q=None, inv_p=None),
}


# ------------------------------------------------------------------------------------------ Routh reduction

@dataclass
class RouthReport:
    cyclic: str
    momentum: float
    routhian: sp.Expr
    reduced: ch.MechanicalSystem
    error: float
    t: np.ndarray
    full: np.ndarray
    reduced_traj: np.ndarray
    checks: CheckList = field(default_factory=CheckList)


def routh_reduce(sys_: ch.MechanicalSystem, cyclic: str, z0: list[float], t_end: float = 10.0) -> RouthReport:
    """Eliminate a cyclic coordinate: R = L − p_c ċ with ċ solved from p_c = ∂L/∂ċ, then compare the reduced and the full dynamics of the remaining coordinates (z0 = q..., qdot...)."""
    if sys_.L is None or sys_.accelerations is None:
        raise MechError("Routh reduction needs a Lagrangian system.")
    if cyclic not in sys_.coords:
        raise MechError(f"'{cyclic}' is not one of the coordinates {sys_.coords}.")
    c = sys_.coords.index(cyclic)
    if sp.simplify(sp.diff(sys_.L, sys_.q[c])) != 0:
        raise MechError(f"{cyclic} is not cyclic: ∂L/∂{cyclic} ≠ 0.")
    n = sys_.n
    if n < 2:
        raise MechError("Need at least two degrees of freedom.")
    if len(z0) != 2 * n:
        raise MechError(f"Give {2 * n} initial values (positions, then velocities).")
    pc = sp.Symbol("pcyc", positive=True)
    mom = sp.diff(sys_.L, sys_.qd[c])
    sol = sp.solve(sp.Eq(pc, mom), sys_.qd[c], dict=True)
    if len(sol) != 1:
        raise MechError("The cyclic velocity cannot be solved uniquely from its momentum.")
    cd = sol[0][sys_.qd[c]]
    routh = sp.simplify((sys_.L - pc * sys_.qd[c]).subs(sys_.qd[c], cd))
    sub = sys_.param_subs()
    pvals = {k: v for k, v in sys_.params.items()}
    # initial momentum from the full system's initial state
    q0, v0 = np.array(z0[:n], float), np.array(z0[n:], float)
    pc_val = float(mom.subs(sub).subs(dict(zip(sys_.q, q0))).subs(dict(zip(sys_.qd, v0))))
    keep = [i for i in range(n) if i != c]
    names = [sys_.coords[i] for i in keep]
    text = sp.sstr(routh)
    reduced = ch.from_lagrangian(text, names, {**pvals, "pcyc": abs(pc_val)}, f"Routhian of {sys_.name}")
    if pc_val < 0:
        # pcyc is declared positive: for a negative momentum substitute the sign into the Routhian instead
        text = sp.sstr(routh.subs(pc, -pc))
        reduced = ch.from_lagrangian(text, names, {**pvals, "pcyc": abs(pc_val)}, f"Routhian of {sys_.name}")
    full_acc = sp.lambdify(sys_.q + sys_.qd, [a.subs(sub) for a in sys_.accelerations], "numpy")
    red_acc = sp.lambdify(reduced.q + reduced.qd, [a.subs(reduced.param_subs()) for a in reduced.accelerations or []], "numpy")
    ts = np.linspace(0, t_end, 200)
    s1 = solve_ivp(lambda t, y: np.concatenate([y[n:], np.array(full_acc(*y), float)]), (0, t_end), z0, t_eval=ts, method="DOP853", rtol=1e-11, atol=1e-13)
    m = len(keep)
    z_red = [z0[i] for i in keep] + [z0[n + i] for i in keep]
    s2 = solve_ivp(lambda t, y: np.concatenate([y[m:], np.array(red_acc(*y), float)]), (0, t_end), z_red, t_eval=ts, method="DOP853", rtol=1e-11, atol=1e-13)
    full_rest = s1.y[keep, :]
    err = float(np.max(np.abs(full_rest - s2.y[:m, :])))
    ck = CheckList()
    pcs = []
    for k in range(len(ts)):
        yy = s1.y[:, k]
        pcs.append(float(mom.subs(sub).subs(dict(zip(sys_.q, yy[:n]))).subs(dict(zip(sys_.qd, yy[n:])))))
    spread = float(np.ptp(pcs) / (abs(pc_val) + 1e-300))
    ck.add(f"p_{cyclic} is constant along the full trajectory (Noether)", spread < 1e-8, f"p_{cyclic} = {pc_val:.8g}, relative variation {spread:.1e}")
    ck.add("the reduced (Routhian) dynamics equals the full dynamics of the remaining coordinates", err < 1e-7, f"largest difference over t ∈ [0, {t_end:g}]: {err:.2e}; Routhian R = {routh}")
    return RouthReport(cyclic, pc_val, routh, reduced, err, ts, full_rest, s2.y[:m, :], ck)


__all__ = ["MechError", "bracket", "poisson_algebra", "angular_momentum_algebra", "check_canonical", "CANONICAL_EXAMPLES", "routh_reduce", "is_zero", "parse_phase", "phase_symbols"]
