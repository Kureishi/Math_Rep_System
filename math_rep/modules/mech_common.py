"""
Analytical mechanics, shared pieces -- Streamlit-free.

  * simulate(): a trajectory of a Lagrangian system from its Euler-Lagrange accelerations (DOP853, tight tolerances) with dense output;
  * evaluate_along(): any expression of (q, q̇, t) along a trajectory -- how a Noether charge is checked: it is evaluated on the NUMERICAL path and must stay constant;
  * hamilton_simulate(): the same system integrated from Hamilton's equations (the project's Legendre transform), so the two formulations can be compared;
  * action_stationarity(): the PRINCIPLE OF STATIONARY ACTION tested directly: S[q + εη] = ∫ L dt over the true path and over a path with the same end points that is not a solution. The first
    variation (S(ε) − S(−ε))/2ε must vanish for the true path (to O(ε²)) and not for the other; for a short enough interval the second variation is positive (the true path is a minimum).
Everything uses the guarded expression parser of modules/cc_common.py through cc_hamiltonian, never `eval`.
"""
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from math_rep.modules import cc_hamiltonian as ch
from math_rep.modules.cc_common import CrossCuttingError
from math_rep.modules.em_common import gauss_legendre
from math_rep.modules.quantum_common import CheckList


class MechError(ValueError):
    """Bad input to an analytical-mechanics tool; the message says what to change."""


@dataclass
class Trajectory:
    t: np.ndarray
    q: np.ndarray                        # (n, steps)
    qd: np.ndarray                       # (n, steps)
    sol: Any                             # the SciPy solution (dense output)
    system: ch.MechanicalSystem

    @property
    def n(self) -> int:
        return self.q.shape[0]


def build_system(l_text: str, coords: list[str], params: dict[str, float] | None = None, name: str = "Lagrangian system") -> ch.MechanicalSystem:
    try:
        return ch.from_lagrangian(l_text, coords, params, name)
    except CrossCuttingError as exc:
        raise MechError(str(exc)) from None


def simulate(sys_: ch.MechanicalSystem, z0: list[float], t_end: float, n_out: int = 400) -> Trajectory:
    """Integrate q̈ = a(q, q̇) from z0 = (q_1 … q_n, q̇_1 … q̇_n). Time-dependent Lagrangians are not supported here."""
    n = sys_.n
    if sys_.accelerations is None:
        raise MechError("This system has no Euler–Lagrange accelerations (a Hamiltonian-only system).")
    if sys_.time_dependent:
        raise MechError("The Lagrangian depends on t explicitly; this tool handles autonomous systems.")
    if len(z0) != 2 * n:
        raise MechError(f"Give {2 * n} initial values: {n} position(s), then {n} velocity(ies).")
    if not t_end > 0:
        raise MechError("The end time must be positive.")
    sub = sys_.param_subs()
    f = sp.lambdify(sys_.q + sys_.qd, [a.subs(sub) for a in sys_.accelerations], "numpy")

    calls = [0]

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        calls[0] += 1
        if calls[0] > 400_000:
            raise MechError("The integration needs too many steps: the motion is probably singular (e.g. a fall to r = 0) or extremely fast; try other initial values or a shorter time.")
        with np.errstate(all="ignore"):
            return np.concatenate([y[n:], np.array(f(*y), float)])

    def blow_up(t: float, y: np.ndarray) -> float:
        return 1e7 - float(np.max(np.abs(y)))

    blow_up.terminal = True                          # type: ignore[attr-defined]
    ts = np.linspace(0, t_end, n_out)
    sol = solve_ivp(rhs, (0, t_end), np.array(z0, float), t_eval=ts, method="DOP853", rtol=1e-12, atol=1e-13, dense_output=True, events=blow_up)
    if not sol.success or sol.y.shape[1] != len(ts) or not np.all(np.isfinite(sol.y)):
        raise MechError("The integration failed or left the domain of the equations (a singularity, e.g. r → 0); try other initial values or a shorter time.")
    return Trajectory(ts, sol.y[:n], sol.y[n:], sol, sys_)


def hamilton_simulate(sys_: ch.MechanicalSystem, z0: list[float], t_end: float, n_out: int = 400) -> Trajectory:
    """The same initial state integrated from Hamilton's equations; the momenta come from p = ∂L/∂q̇ at the initial state."""
    n = sys_.n
    if sys_.H is None or sys_.L is None:
        raise MechError("No Hamiltonian is available for this system (the Legendre transform failed).")
    sub = sys_.param_subs()
    mom = [sp.diff(sys_.L, v).subs(sub) for v in sys_.qd]
    p0 = [float(m.subs(dict(zip(sys_.q, z0[:n]))).subs(dict(zip(sys_.qd, z0[n:])))) for m in mom]
    dq = sp.lambdify(sys_.q + sys_.p, [e.subs(sub) for e in (sys_.dq or [])], "numpy")
    dp = sp.lambdify(sys_.q + sys_.p, [e.subs(sub) for e in (sys_.dp or [])], "numpy")
    ts = np.linspace(0, t_end, n_out)
    sol = solve_ivp(lambda t, y: np.concatenate([np.array(dq(*y), float), np.array(dp(*y), float)]), (0, t_end), np.array(list(z0[:n]) + p0, float), t_eval=ts, method="DOP853", rtol=1e-12, atol=1e-13)
    if not sol.success or sol.y.shape[1] != len(ts):
        raise MechError("Hamilton's equations could not be integrated over this interval.")
    q = sol.y[:n]
    qd = np.array([np.array(dq(*sol.y[:, k]), float) for k in range(len(ts))]).T
    return Trajectory(ts, q, qd, sol, sys_)


def evaluate_along(sys_: ch.MechanicalSystem, expr: sp.Expr, traj: Trajectory) -> np.ndarray:
    """The expression (in q, q̇, t) at every sample of the trajectory."""
    fn = sp.lambdify(sys_.q + sys_.qd + [ch.T_SYM], expr.subs(sys_.param_subs()), "numpy")
    with np.errstate(all="ignore"):
        return np.array([float(fn(*traj.q[:, k], *traj.qd[:, k], traj.t[k])) for k in range(len(traj.t))])


def constancy(values: np.ndarray, scale: float | None = None) -> float:
    """The variation of a supposedly constant quantity relative to its size (or the given scale)."""
    s = scale if scale is not None else max(float(np.max(np.abs(values))), 1e-300)
    return float(np.ptp(values) / s)


# ------------------------------------------------------------------------------------------ the principle of stationary action

@dataclass
class ActionResult:
    eps: np.ndarray
    s_true: np.ndarray
    s_line: np.ndarray
    first_true: float
    first_line: float
    second_true: float
    checks: CheckList


def _action(sys_: ch.MechanicalSystem, fl, q: np.ndarray, qd: np.ndarray, w: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        vals = np.array(fl(*q, *qd), float)
    return float(np.sum(w * vals))


def action_stationarity(sys_: ch.MechanicalSystem, z0: list[float], t_end: float, nodes: int = 160, eps_values: tuple[float, ...] = (1e-3, 5e-4)) -> ActionResult:
    """S[q + εη] along the true path and along the bumped path with the same end points, for η_i = sin²(π t/T) (η̇ exact)."""
    traj = simulate(sys_, z0, t_end, 20)
    n = sys_.n
    x, wx = gauss_legendre(nodes)
    t = 0.5 * t_end * (x + 1)
    w = 0.5 * t_end * wx
    ys = traj.sol.sol(t)
    q_true, qd_true = ys[:n], ys[n:]
    eta = np.sin(np.pi * t / t_end) ** 2
    etad = (np.pi / t_end) * np.sin(2 * np.pi * t / t_end)
    direction = np.array([1.0 + 0.3 * i for i in range(n)])
    amp = 0.3 * max(1.0, float(np.abs(traj.q).max()))
    q_line = q_true + amp * direction[:, None] * eta[None, :]                  # a different path with the same end points: the true path plus a finite bump (not a solution)
    qd_line = qd_true + amp * direction[:, None] * etad[None, :]
    fl = sp.lambdify(sys_.q + sys_.qd, sys_.L.subs(sys_.param_subs()), "numpy")                     # type: ignore[union-attr]
    eps = np.array([-eps_values[0], -eps_values[1], 0.0, eps_values[1], eps_values[0]])
    s_true = np.array([_action(sys_, fl, q_true + e * direction[:, None] * eta, qd_true + e * direction[:, None] * etad, w) for e in eps])
    s_line = np.array([_action(sys_, fl, q_line + e * direction[:, None] * eta, qd_line + e * direction[:, None] * etad, w) for e in eps])
    h1, h2 = eps_values
    f_true = (s_true[3] - s_true[1]) / (2 * h2)
    f_true_big = (s_true[4] - s_true[0]) / (2 * h1)
    f_line = (s_line[4] - s_line[0]) / (2 * h1)
    second = (s_true[4] + s_true[0] - 2 * s_true[2]) / h1 ** 2
    f0 = (4 * f_true - f_true_big) / 3                       # Richardson: the central difference of S(ε) has error O(ε²), so 4/3 f(ε/2) − 1/3 f(ε) removes it
    ck = CheckList()
    ck.add("the first variation of the action vanishes on the true path (central differences at two ε, extrapolated to ε → 0)", abs(f0) <= 1e-4 * abs(f_line) + 1e-11,
           f"δS/δε = {f_true_big:.2e} (ε = {h1:g}), {f_true:.2e} (ε = {h2:g}); extrapolated {f0:.2e}. The same perturbation of the bumped path with the same end points gives {f_line:.3e}")
    ck.add("…and does not vanish on a path that is not a solution", abs(f_line) > 100 * abs(f0) and abs(f_line) > 1e-9, f"|δS/δε| bumped path {abs(f_line):.2e} against true path {abs(f0):.2e}")
    ratio = f_true_big / f_true if abs(f_true) > 1e-9 * abs(f_line) else float("nan")
    ck.add("the residual first variation scales as ε² (it is the truncation error of the difference, not a real slope)", math.isnan(ratio) or abs(ratio - 4.0) < 0.6, "below the noise floor" if math.isnan(ratio) else f"f(ε)/f(ε/2) = {ratio:.3f} (expected 4)")
    ck.add("the second variation is positive for this interval (the true path minimises the action: no conjugate point)", second > 0, f"S'' = {second:.4g}")
    return ActionResult(eps, s_true, s_line, float(f_true_big), float(f_line), float(second), ck)
