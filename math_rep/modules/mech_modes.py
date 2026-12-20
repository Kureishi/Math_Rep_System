"""
Analytical mechanics, part 3: SMALL OSCILLATIONS AND NORMAL MODES -- Streamlit-free.

For L = ½ q̇ᵀ M q̇ − V(q) about an equilibrium (∇V = 0): M ẍ = −K x with K = ∇∇V. The generalised eigenproblem K v = ω² M v gives the frequencies and mode shapes; the eigenvectors are
M-orthonormal (vᵢᵀ M vⱼ = δᵢⱼ, vᵢᵀ K vⱼ = ω²ᵢ δᵢⱼ) and the motion is x(t) = Σ vⱼ (aⱼ cos ωⱼ t + bⱼ sin ωⱼ t).

INPUT TWO WAYS: (M, K) matrices directly (typed or taken from the Matrix workbench), or a LAGRANGIAN: the equilibrium is found from ∇V = 0 (V = −L at q̇ = 0), M = ∂²L/∂q̇∂q̇ and K = ∂²V/∂q∂q at it.
A Lagrangian with terms linear in q̇ (gyroscopic, magnetic) is refused: its linearisation is not of the form M ẍ = −K x.

CHECKS: M and K symmetric, M positive definite; the modes are M-orthonormal and diagonalise K; the residual K v − ω² M v; stability (all ω² ≥ 0; a negative ω² is reported as an instability with its growth rate); the ANALYTIC modal solution
against a numerical integration of the LINEAR equations (an independent propagation); the chain of N equal masses with fixed ends against ω_j = 2 √(k/m) sin(jπ/(2(N+1))) and shapes sin(i j π/(N+1)); and for a Lagrangian,
the frequency of a mode measured in the NONLINEAR simulation at small amplitude (zero crossings of the modal coordinate) against ω.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

from math_rep.modules import cc_hamiltonian as ch
from math_rep.modules import mech_common as mc
from math_rep.modules.mech_common import MechError
from math_rep.modules.quantum_common import CheckList


@dataclass
class Modes:
    M: np.ndarray
    K: np.ndarray
    omega2: np.ndarray
    omega: np.ndarray                      # sqrt(|ω²|); the sign is in omega2
    shapes: np.ndarray                     # columns, M-orthonormal
    q0: np.ndarray | None = None
    names: list[str] = field(default_factory=list)
    checks: CheckList = field(default_factory=CheckList)


def normal_modes(m: np.ndarray, k: np.ndarray, names: list[str] | None = None, q0: np.ndarray | None = None) -> Modes:
    m, k = np.asarray(m, float), np.asarray(k, float)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape != k.shape:
        raise MechError("M and K must be square matrices of the same size.")
    n = m.shape[0]
    if n > 60:
        raise MechError("At most 60 degrees of freedom.")
    sym = float(max(np.abs(m - m.T).max(), np.abs(k - k.T).max()))
    ck = CheckList()
    ck.add("M and K are symmetric", sym <= 1e-10 * max(np.abs(m).max(), np.abs(k).max(), 1e-300), f"largest asymmetry {sym:.1e}")
    ev_m = np.linalg.eigvalsh(0.5 * (m + m.T))
    if float(ev_m.min()) <= 0:
        ck.add("M is positive definite (kinetic energy is positive)", False, f"smallest eigenvalue of M: {ev_m.min():.4g}")
        raise MechError("The mass matrix must be positive definite.")
    ck.add("M is positive definite (kinetic energy is positive)", True, f"eigenvalues of M from {ev_m.min():.4g} to {ev_m.max():.4g}")
    w2, v = sla.eigh(0.5 * (k + k.T), 0.5 * (m + m.T))
    res = float(np.abs(k @ v - (m @ v) * w2[None, :]).max() / max(np.abs(k @ v).max(), 1e-300))
    ck.add("the modes satisfy K v = ω² M v", res < 1e-10, f"largest relative residual {res:.1e}")
    ortho = float(np.abs(v.T @ m @ v - np.eye(n)).max())
    ck.add("the mode shapes are M-orthonormal (vᵢᵀ M vⱼ = δᵢⱼ)", ortho < 1e-10, f"largest deviation {ortho:.1e}")
    diag = float(np.abs(v.T @ k @ v - np.diag(w2)).max() / max(np.abs(w2).max(), 1e-300))
    ck.add("the modes diagonalise K (vᵢᵀ K vⱼ = ω²ᵢ δᵢⱼ): the modes do not exchange energy", diag < 1e-10, f"largest off-diagonal element {diag:.1e} of the largest ω²")
    neg = int((w2 < -1e-10 * max(abs(w2).max(), 1e-300)).sum())
    ck.add("stability: every ω² ≥ 0 (a minimum of the potential energy)", neg == 0, "all frequencies are real" if neg == 0 else f"{neg} mode(s) with ω² < 0: the equilibrium is unstable; growth rates {', '.join(f'{math.sqrt(-x):.4g}' for x in w2[w2 < 0])}")
    return Modes(m, k, w2, np.sqrt(np.abs(w2)), v, q0, names or [f"x{i + 1}" for i in range(n)], ck)


def modal_solution(modes: Modes, x0: np.ndarray, v0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """x(t) = Σ vⱼ (aⱼ cos ωⱼt + (bⱼ/ωⱼ) sin ωⱼt) with aⱼ = vⱼᵀ M x0, bⱼ = vⱼᵀ M v0 (zero modes move linearly)."""
    a, b = modes.shapes.T @ modes.M @ x0, modes.shapes.T @ modes.M @ v0
    out = np.zeros((len(t), len(x0)))
    for j in range(len(a)):
        w2 = modes.omega2[j]
        if w2 > 1e-14:
            w = math.sqrt(w2)
            c = a[j] * np.cos(w * t) + b[j] / w * np.sin(w * t)
        elif w2 < -1e-14:
            g = math.sqrt(-w2)
            c = a[j] * np.cosh(g * t) + b[j] / g * np.sinh(g * t)
        else:
            c = a[j] + b[j] * t
        out += c[:, None] * modes.shapes[:, j][None, :]
    return out


def check_modal_solution(modes: Modes, seed: int = 0, t_end: float | None = None) -> CheckList:
    ck = CheckList()
    rng = np.random.default_rng(seed)
    n = modes.M.shape[0]
    x_init, v_init = np.asarray(rng.normal(size=n), float), np.asarray(rng.normal(size=n), float)
    wmax = float(np.sqrt(np.abs(modes.omega2).max()))
    t_end = t_end or min(6 * math.pi / max(float(np.sqrt(max(modes.omega2[modes.omega2 > 1e-12].min(initial=1.0), 1e-12))), 1e-6), 20.0)
    if modes.omega2.min() < -1e-12:
        t_end = min(t_end, 2.0)
    t = np.linspace(0, t_end, 200)
    minv = np.linalg.inv(modes.M)
    sol = solve_ivp(lambda tt, y: np.concatenate([y[n:], -minv @ modes.K @ y[:n]]), (0, t_end), np.concatenate([x_init, v_init]), t_eval=t, method="DOP853", rtol=1e-12, atol=1e-13)
    an = modal_solution(modes, x_init, v_init, t)
    err = float(np.abs(an - sol.y[:n].T).max() / max(np.abs(sol.y[:n]).max(), 1e-300))
    ck.add("the analytic modal solution equals a numerical integration of M ẍ = −K x (random initial state)", err < 1e-7, f"largest relative difference {err:.1e} over t ∈ [0, {t_end:.3g}] (highest ω = {wmax:.4g})")
    e = 0.5 * np.einsum("ni,ij,nj->n", sol.y[n:].T, modes.M, sol.y[n:].T) + 0.5 * np.einsum("ni,ij,nj->n", sol.y[:n].T, modes.K, sol.y[:n].T)
    if modes.omega2.min() >= -1e-12:
        ck.add("the energy ½ẋᵀMẋ + ½xᵀKx is constant", float(np.ptp(e) / e[0]) < 1e-8, f"relative variation {np.ptp(e) / e[0]:.1e}")
    return ck


def chain_matrices(n: int, m: float = 1.0, k: float = 1.0, ends: str = "fixed") -> tuple[np.ndarray, np.ndarray]:
    """N equal masses in a line joined by springs: fixed ends (N + 1 springs) or free ends (N − 1 springs)."""
    if not 1 <= n <= 60 or m <= 0 or k <= 0:
        raise MechError("Use 1 ≤ N ≤ 60 and positive m and k.")
    kk = np.zeros((n, n))
    for i in range(n):
        kk[i, i] = 2 * k if ends == "fixed" else (k * ((i > 0) + (i < n - 1)))
        if i + 1 < n:
            kk[i, i + 1] = kk[i + 1, i] = -k
    if ends == "fixed":
        pass
    elif ends != "free":
        raise MechError("ends must be fixed or free.")
    return m * np.eye(n), kk


def check_chain(n: int, m: float = 1.0, k: float = 1.0) -> CheckList:
    ck = CheckList()
    mm, kk = chain_matrices(n, m, k, "fixed")
    modes = normal_modes(mm, kk)
    j = np.arange(1, n + 1)
    want = 2 * math.sqrt(k / m) * np.sin(j * math.pi / (2 * (n + 1)))
    err = float(np.abs(np.sqrt(modes.omega2) - want).max() / want.max())
    ck.add("the chain's frequencies equal 2 √(k/m) sin(jπ/(2(N+1)))", err < 1e-10, f"largest relative difference {err:.1e} for N = {n}")
    bad = 0.0
    for jj in range(1, n + 1):
        shape = np.sin(np.arange(1, n + 1) * jj * math.pi / (n + 1))
        v = modes.shapes[:, jj - 1]
        cos = abs(float(shape @ v)) / (np.linalg.norm(shape) * np.linalg.norm(v))
        bad = max(bad, float(1 - cos))
    ck.add("the mode shapes are sin(i j π/(N+1)) (up to normalisation)", bad < 1e-10, f"largest deviation of the direction cosine from 1: {bad:.1e}")
    free_m, free_k = chain_matrices(n, m, k, "free")
    if n >= 2:
        fm = normal_modes(free_m, free_k)
        ck.add("free ends: one zero mode (rigid translation) and ω_j = 2√(k/m) sin(jπ/(2N)), j = 0 … N−1", abs(float(fm.omega2[0])) < 1e-9 * k / m and np.allclose(np.sqrt(np.abs(fm.omega2)), 2 * math.sqrt(k / m) * np.sin(np.arange(n) * math.pi / (2 * n)), atol=1e-6), f"lowest ω² = {fm.omega2[0]:.1e}")
    return ck


# ------------------------------------------------------------------------------------------ from a Lagrangian

def from_lagrangian(sys_: ch.MechanicalSystem, guess: list[float]) -> Modes:
    if sys_.L is None:
        raise MechError("Normal modes from a Lagrangian need a Lagrangian system.")
    n = sys_.n
    if len(guess) != n:
        raise MechError(f"Give {n} initial guess(es) for the equilibrium.")
    sub = sys_.param_subs()
    zero = {v: 0 for v in sys_.qd}
    v_pot = (-sys_.L.subs(zero)).subs(sub)
    gyro = sp.Matrix(n, n, lambda i, j: sp.diff(sys_.L, sys_.qd[i], sys_.q[j]).subs(sub))
    if any(sp.simplify(x.subs(zero)) != 0 for x in gyro):
        raise MechError("The Lagrangian has terms linear in the velocities (gyroscopic or magnetic): the linearisation is not of the form M ẍ = −K x.")
    grad = sp.lambdify(sys_.q, [sp.diff(v_pot, q) for q in sys_.q], "numpy")
    q0, info, ier, msg = fsolve(lambda x: np.array(grad(*x), float), np.array(guess, float), full_output=True, xtol=1e-13)
    gnorm = float(np.linalg.norm(grad(*q0)))
    if ier != 1 or gnorm > 1e-8:
        raise MechError(f"No equilibrium was found from this guess (|∇V| = {gnorm:.2e}): {msg}")
    at = dict(zip(sys_.q, q0))
    mm = np.array(sp.Matrix(n, n, lambda i, j: sp.diff(sys_.L, sys_.qd[i], sys_.qd[j]).subs(sub).subs(zero).subs(at)).tolist(), float)
    kk = np.array(sp.Matrix(n, n, lambda i, j: sp.diff(v_pot, sys_.q[i], sys_.q[j]).subs(at)).tolist(), float)
    modes = normal_modes(mm, kk, [f"δ{c}" for c in sys_.coords], q0)
    modes.checks.add("the equilibrium is a stationary point of the potential energy, ∇V = 0", gnorm < 1e-8, f"q₀ = {np.array2string(q0, precision=6)}, |∇V| = {gnorm:.1e}")
    return modes


def nonlinear_frequency(sys_: ch.MechanicalSystem, modes: Modes, j: int, amplitude: float = 1e-3, cycles: float = 6.0) -> tuple[float, float, float]:
    """(measured ω, ω from the linear theory, largest leakage into the other modes) for mode j started at small amplitude in the full nonlinear equations."""
    if modes.q0 is None:
        raise MechError("The nonlinear comparison needs the equilibrium of a Lagrangian system.")
    n = sys_.n
    w2 = modes.omega2[j]
    if w2 <= 1e-12:
        raise MechError("This is a zero or unstable mode: it does not oscillate.")
    w = math.sqrt(w2)
    q_init = modes.q0 + amplitude * modes.shapes[:, j]
    traj = mc.simulate(sys_, list(q_init) + [0.0] * n, cycles * 2 * math.pi / w, 4000)
    y = modes.shapes.T @ modes.M @ (traj.q - modes.q0[:, None])               # modal coordinates
    yj = y[j]
    zc = np.flatnonzero(np.diff(np.sign(yj)) != 0)
    if len(zc) < 3:
        raise MechError("Too few oscillations to measure the frequency.")
    t_cross = traj.t[zc] - yj[zc] * (traj.t[zc + 1] - traj.t[zc]) / (yj[zc + 1] - yj[zc])
    period = 2 * float(np.mean(np.diff(t_cross)))
    others = [k for k in range(n) if k != j]
    leak = float(np.abs(y[others]).max() / np.abs(yj).max()) if others else 0.0
    return 2 * math.pi / period, w, leak


def check_nonlinear(sys_: ch.MechanicalSystem, modes: Modes, amplitude: float = 1e-3) -> CheckList:
    ck = CheckList()
    for j in range(sys_.n):
        if modes.omega2[j] <= 1e-12:
            continue
        meas, w, leak = nonlinear_frequency(sys_, modes, j, amplitude)
        ck.add(f"mode {j + 1}: the NONLINEAR system at amplitude {amplitude:g} oscillates at ω = {w:.6g}", abs(meas / w - 1) < 5e-4 and leak < 20 * amplitude, f"measured {meas:.8g}, linear theory {w:.8g}; leakage into the other modes {leak:.1e} of the amplitude")
    return ck
