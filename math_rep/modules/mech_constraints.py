"""
Analytical mechanics, part 4: HOLONOMIC CONSTRAINTS AND LAGRANGE MULTIPLIERS -- Streamlit-free.

For a Lagrangian in redundant (Cartesian) coordinates with one constraint g(q) = 0: M q̈ = F + λ ∇g and ġ = 0 ⇒ ∇gᵀ q̈ + q̇ᵀ (∇∇g) q̇ = 0, so
        λ = −(q̇ᵀ H_g q̇ + ∇gᵀ a_free)/(∇gᵀ M⁻¹ ∇g),     q̈ = a_free + M⁻¹ ∇g λ,
where a_free = M⁻¹ F are the unconstrained accelerations from Euler-Lagrange (modules/cc_hamiltonian.py). The CONSTRAINT FORCE is λ ∇g -- the tension of a string, the normal force on a surface.

CHECKS: the constraint is kept (|g| stays at the integration error, not drifting), ġ = 0, the energy is conserved (the constraint force does no work: it is perpendicular to the velocity), the constraint force is perpendicular to the
motion, and against INDEPENDENT reductions:
  * the PENDULUM: the tension from λ equals m(l θ̇² + g cos θ), with θ and θ̇ from the Cartesian state (formula from the generalised-coordinate Lagrangian);
  * the BEAD ON A PARABOLA y = a x²: x(t) of the Cartesian-with-multiplier system equals the 1-DOF Lagrangian ½m(1 + 4a²x²)ẋ² − m g a x² integrated by the same machinery;
  * the SPHERICAL PENDULUM: L_z = m(xẏ − yẋ) and the energy are constant (a Noether charge of the constrained system) and |r| = R.
The initial state must satisfy g = 0 and ∇g·q̇ = 0; if it does not, the tool says so instead of silently projecting it.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from math_rep.modules import cc_hamiltonian as ch
from math_rep.modules import mech_common as mc
from math_rep.modules.cc_common import CrossCuttingError, parse_with
from math_rep.modules.mech_common import MechError
from math_rep.modules.quantum_common import CheckList


@dataclass
class ConstrainedRun:
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    lam: np.ndarray
    force: np.ndarray                      # (n, steps): λ ∇g
    g: np.ndarray
    gdot: np.ndarray
    energy: np.ndarray
    system: ch.MechanicalSystem
    g_expr: sp.Expr
    checks: CheckList = field(default_factory=CheckList)


def constrained_motion(l_text: str, coords: list[str], g_text: str, params: dict[str, float] | None, z0: list[float], t_end: float, n_out: int = 600) -> ConstrainedRun:
    sys_ = mc.build_system(l_text, coords, params, "Constrained system")
    n = sys_.n
    if sys_.time_dependent:
        raise MechError("The Lagrangian must not depend on t.")
    syms = {c: s for c, s in zip(sys_.coords, sys_.q)}
    pvals = dict(params or {})
    syms.update({k: sp.Symbol(k, positive=True) for k in {*sys_.params, *pvals}})
    try:
        g = parse_with(g_text, syms)
    except CrossCuttingError as exc:
        raise MechError(f"Constraint: {exc}") from None
    sub = {**sys_.param_subs(), **{syms[k]: float(v) for k, v in pvals.items() if k in syms}}
    if len(z0) != 2 * n:
        raise MechError(f"Give {2 * n} initial values: {n} position(s), then {n} velocity(ies).")
    gf = sp.lambdify(sys_.q, g.subs(sub), "numpy")
    grad = sp.lambdify(sys_.q, [sp.diff(g, q).subs(sub) for q in sys_.q], "numpy")
    hess = sp.lambdify(sys_.q, [[sp.diff(g, a, b).subs(sub) for b in sys_.q] for a in sys_.q], "numpy")
    mm = sp.lambdify(sys_.q + sys_.qd, sp.Matrix(n, n, lambda i, j: sp.diff(sys_.L, sys_.qd[i], sys_.qd[j])).subs(sub), "numpy")
    afree = sp.lambdify(sys_.q + sys_.qd, [a.subs(sub) for a in sys_.accelerations or []], "numpy")
    q0, v0 = np.array(z0[:n], float), np.array(z0[n:], float)
    g0 = float(gf(*q0))
    gr0 = np.array(grad(*q0), float)
    scale = max(float(np.linalg.norm(gr0)), 1e-12)
    if abs(g0) > 1e-9 * max(1.0, float(np.abs(q0).max()) ** 2):
        raise MechError(f"The initial position does not satisfy the constraint: g = {g0:.4g} ≠ 0.")
    if abs(float(gr0 @ v0)) > 1e-9 * scale * max(1.0, float(np.abs(v0).max())):
        raise MechError(f"The initial velocity is not tangent to the constraint: ∇g·q̇ = {float(gr0 @ v0):.4g} ≠ 0.")

    def lam_of(q: np.ndarray, v: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        m_ = np.array(mm(*q, *v), float)
        gr = np.array(grad(*q), float)
        hg = np.array(hess(*q), float)
        af = np.array(afree(*q, *v), float)
        minv_gr = np.linalg.solve(m_, gr)
        lam = -(v @ hg @ v + gr @ af) / (gr @ minv_gr)
        return float(lam), af + minv_gr * lam, gr

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        _, acc, _ = lam_of(y[:n], y[n:])
        return np.concatenate([y[n:], acc])

    ts = np.linspace(0, t_end, n_out)
    sol = solve_ivp(rhs, (0, t_end), np.array(z0, float), t_eval=ts, method="DOP853", rtol=1e-12, atol=1e-13)
    if not sol.success or sol.y.shape[1] != len(ts):
        raise MechError("The integration failed (the constraint force became singular or the path left the domain).")
    lam = np.zeros(len(ts))
    force = np.zeros((n, len(ts)))
    gv = np.zeros(len(ts))
    gd = np.zeros(len(ts))
    for k in range(len(ts)):
        q, v = sol.y[:n, k], sol.y[n:, k]
        lam[k], _, gr = lam_of(q, v)
        force[:, k] = lam[k] * gr
        gv[k] = float(gf(*q))
        gd[k] = float(gr @ v)
    energy = mc.evaluate_along(sys_, sp.Add(*(v * sp.diff(sys_.L, v) for v in sys_.qd)) - sys_.L, mc.Trajectory(ts, sol.y[:n], sol.y[n:], sol, sys_))
    run = ConstrainedRun(ts, sol.y[:n], sol.y[n:], lam, force, gv, gd, energy, sys_, g)
    ck = run.checks
    ck.add("the constraint is kept: g(q(t)) stays at the integration error", float(np.abs(gv).max()) < 1e-8 * max(1.0, float(np.abs(sol.y[:n]).max()) ** 2), f"largest |g| = {np.abs(gv).max():.1e} over t ∈ [0, {t_end:g}]")
    ck.add("the velocity stays tangent: ∇g·q̇ = 0 (the time derivative of the constraint)", float(np.abs(gd).max()) < 1e-8 * max(1.0, float(np.abs(sol.y[n:]).max())) * scale, f"largest |∇g·q̇| = {np.abs(gd).max():.1e}")
    ck.add("the energy is constant: the constraint force does no work", float(np.ptp(energy) / max(abs(energy).max(), 1e-300)) < 1e-9, f"relative variation {np.ptp(energy) / max(abs(energy).max(), 1e-300):.1e}")
    work = np.abs(np.sum(force * sol.y[n:], axis=0)).max()
    ck.add("the constraint force is perpendicular to the velocity (F·q̇ = 0 at every instant)", work < 1e-8 * max(float(np.abs(force).max() * np.abs(sol.y[n:]).max()), 1e-12), f"largest |F·q̇| = {work:.1e}")
    return run


# ------------------------------------------------------------------------------------------ presets with independent reductions

CONSTRAINT_PRESETS: dict[str, dict] = {
    "Pendulum (Cartesian, string tension)": dict(l="m*(xdot^2 + ydot^2)/2 - m*g*y", coords=["x", "y"], g="x^2 + y^2 - l^2", params={"m": 1.0, "g": 9.81, "l": 1.0}, z0=[0.6, -0.8, 0.8 * 1.2, 0.6 * 1.2], t_end=4.0, kind="pendulum"),
    "Bead on a parabola y = a x²": dict(l="m*(xdot^2 + ydot^2)/2 - m*g*y", coords=["x", "y"], g="y - a*x^2", params={"m": 1.0, "g": 9.81, "a": 0.8}, z0=[0.9, 0.8 * 0.81, 0.0, 0.0], t_end=4.0, kind="parabola"),
    "Spherical pendulum": dict(l="m*(xdot^2 + ydot^2 + zdot^2)/2 - m*g*z", coords=["x", "y", "z"], g="x^2 + y^2 + z^2 - R^2", params={"m": 1.0, "g": 9.81, "R": 1.0}, z0=[0.6, 0.0, -0.8, 0.0, 1.1, 0.0], t_end=4.0, kind="sphere"),
}


def run_preset(name: str, overrides: dict[str, float] | None = None) -> ConstrainedRun:
    if name not in CONSTRAINT_PRESETS:
        raise MechError(f"Unknown example '{name}'.")
    p = CONSTRAINT_PRESETS[name]
    params = {**p["params"], **(overrides or {})}
    run = constrained_motion(p["l"], p["coords"], p["g"], params, p["z0"], p["t_end"])
    add_independent_checks(run, p["kind"], params, p["z0"], p["t_end"])
    return run


def add_independent_checks(run: ConstrainedRun, kind: str, params: dict[str, float], z0: list[float], t_end: float) -> None:
    ck = run.checks
    m, g_ = params["m"], params["g"]
    if kind == "pendulum":
        l = params["l"]
        x, y, vx, vy = run.q[0], run.q[1], run.qd[0], run.qd[1]
        thd = (x * vy - y * vx) / (x * x + y * y)
        tension = np.linalg.norm(run.force, axis=0)
        want = m * (l * thd ** 2 - g_ * y / l)
        err = float(np.abs(tension - want).max() / np.abs(want).max())
        ck.add("the tension |λ ∇g| equals m (l θ̇² + g cos θ) (the formula from the generalised-coordinate Lagrangian)", err < 1e-8, f"largest relative difference {err:.1e}; peak tension {tension.max():.5g}, minimum {tension.min():.5g}")
        sys_red = ch.from_lagrangian("m*l^2*thdot^2/2 + m*g*l*cos(th)", ["th"], {"m": m, "g": g_, "l": l}, "pendulum")
        th0 = math.atan2(z0[0], -z0[1])
        thd0 = (z0[0] * z0[3] - z0[1] * z0[2]) / (z0[0] ** 2 + z0[1] ** 2)
        red = mc.simulate(sys_red, [th0, thd0], t_end, len(run.t))
        th = np.arctan2(x, -y)
        err2 = float(np.abs(np.unwrap(th) - np.unwrap(red.q[0])).max())
        ck.add("the Cartesian motion with a multiplier equals the one-coordinate pendulum Lagrangian (θ(t) compared)", err2 < 1e-6, f"largest |θ − θ_reduced| = {err2:.1e} over t ∈ [0, {t_end:g}]")
    elif kind == "parabola":
        a = params["a"]
        sys_red = ch.from_lagrangian("m*(1 + 4*a^2*x^2)*xdot^2/2 - m*g*a*x^2", ["x"], {"m": m, "g": g_, "a": a}, "bead")
        red = mc.simulate(sys_red, [z0[0], z0[2]], t_end, len(run.t))
        err = float(np.abs(run.q[0] - red.q[0]).max())
        ck.add("x(t) of the Cartesian system with a multiplier equals the one-coordinate Lagrangian ½m(1 + 4a²x²)ẋ² − m g a x²", err < 1e-6, f"largest |x − x_reduced| = {err:.1e} over t ∈ [0, {t_end:g}]")
        ck.add("the bead stays on the parabola (y = a x²)", float(np.abs(run.q[1] - a * run.q[0] ** 2).max()) < 1e-8, f"largest |y − a x²| = {np.abs(run.q[1] - a * run.q[0] ** 2).max():.1e}")
    elif kind == "sphere":
        lz = m * (run.q[0] * run.qd[1] - run.q[1] * run.qd[0])
        ck.add("L_z = m(x ẏ − y ẋ) is constant (rotation about the vertical is a symmetry: Noether, in the constrained system)", float(np.ptp(lz) / max(abs(lz).max(), 1e-300)) < 1e-9, f"relative variation {np.ptp(lz) / max(abs(lz).max(), 1e-300):.1e}")
        r = np.linalg.norm(run.q, axis=0)
        ck.add("|r| = R throughout", float(np.abs(r - params["R"]).max()) < 1e-9, f"largest | |r| − R | = {np.abs(r - params['R']).max():.1e}")
        tension = -np.sum(run.force * run.q, axis=0) / params["R"]                # the force on the bead along −r̂: a string can only pull
        ck.add("the string stays taut for this motion (tension = −F·r̂ ≥ 0)", float(tension.min()) > -1e-9, f"smallest tension {tension.min():.4g}, largest {tension.max():.4g}")
