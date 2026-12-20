"""
Special relativity, part 1: LORENTZ TRANSFORMATIONS -- Streamlit-free, natural units c = 1 (velocities are β = v/c; energies, momenta and masses share one unit such as GeV; times and lengths one unit such as metres of light-travel).
Metric η = diag(+1, −1, −1, −1); four-vectors are (t, x, y, z) or (E, p_x, p_y, p_z).

THE BOOST for a velocity β (any direction): Λ⁰⁰ = γ, Λ⁰ⁱ = Λⁱ⁰ = −γ β_i, Λⁱʲ = δ_ij + (γ − 1) β_i β_j/β². The matrix is a 4 × 4 object: ΛᵀηΛ = η, det Λ = +1, Λ⁰⁰ ≥ 1, Λ(β)⁻¹ = Λ(−β) are tested, and the matrix opens in the Matrix workbench (its eigenvalues are e^{±η}, 1, 1 with η the rapidity).
COMPOSITION: collinear boosts add RAPIDITIES (artanh β); non-collinear boosts do not commute and their product is a boost TIMES A ROTATION (Thomas–Wigner): the rotation angle is extracted from the product by a polar decomposition and compared with
        cos ε = [(1 + γ + γ₁ + γ₂)² / ((1 + γ)(1 + γ₁)(1 + γ₂))] − 1,   γ = γ₁γ₂(1 + β₁·β₂).
EFFECTS FROM THE MATRIX, each compared with its textbook formula: time dilation, length contraction (the ends of a rod at the same time in the other frame), the relativity of simultaneity, velocity addition
(u' = (u_∥ − v + …)/(1 − u·v), applied to a four-velocity), the relativistic Doppler shift f'/f = γ(1 − β cos θ) and aberration cos θ' = (cos θ − β)/(1 − β cos θ) (from the boost of a photon's four-momentum).
PROPER TIME along a worldline τ = ∫ sqrt(1 − v²) dt by quadrature: the twin paradox against the closed form, and HYPERBOLIC MOTION (constant proper acceleration a): x = (√(1 + a²t²) − 1)/a, τ = asinh(a t)/a, with the four-acceleration
magnitude a constant (the numerical second derivative of the four-velocity is used, not the formula). RINDLER: the metric of the uniformly accelerated frame, ds² = −(1 + a x)² dt² + dx², is analysed by the project's tensor calculus: its Riemann
tensor vanishes (flat space seen from an accelerated frame) while its Christoffel symbol Γᵗ_tx = a/(1 + a x) does not (acceleration is not curvature).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from math_rep.modules import tensor_calculus as tc
from math_rep.modules.quantum_common import CheckList

ETA = np.diag([1.0, -1.0, -1.0, -1.0])


class RelError(ValueError):
    """Bad input to a relativity tool; the message says what to change."""


def mdot(a: np.ndarray, b: np.ndarray) -> float:
    """The Minkowski product a·b = a⁰b⁰ − a⃗·b⃗."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a[0] * b[0] - a[1:] @ b[1:])


def gamma_of(beta: np.ndarray | float) -> float:
    b2 = float(np.dot(np.atleast_1d(beta), np.atleast_1d(beta)))
    if b2 >= 1.0:
        raise RelError(f"The speed must be below the speed of light (|β| = {math.sqrt(b2):.6g}).")
    return 1.0 / math.sqrt(1.0 - b2)


def boost(beta: np.ndarray | list[float]) -> np.ndarray:
    """The Lorentz boost to a frame moving with velocity β (as seen from the original frame): x' = Λ x."""
    b = np.asarray(beta, float).reshape(3)
    b2 = float(b @ b)
    g = gamma_of(b)
    lam = np.eye(4)
    if b2 == 0:
        return lam
    lam[0, 0] = g
    lam[0, 1:] = lam[1:, 0] = -g * b
    lam[1:, 1:] = np.eye(3) + (g - 1.0) * np.outer(b, b) / b2
    return lam


def rapidity(beta: float) -> float:
    if abs(beta) >= 1:
        raise RelError("|β| must be below 1.")
    return math.atanh(beta)


def velocity_from_four(u: np.ndarray) -> np.ndarray:
    return np.asarray(u[1:], float) / float(u[0])


def four_velocity(beta: np.ndarray) -> np.ndarray:
    g = gamma_of(beta)
    return np.concatenate([[g], g * np.asarray(beta, float)])


def add_velocities(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The velocity, in the original frame, of something moving with u in a frame that itself moves with v: the closed form
    w = [v + u_∥ + u_⊥/γ_v]/(1 + u·v), u_∥ the part along v."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    v2 = float(v @ v)
    g = gamma_of(v)
    if v2 == 0:
        return u.copy()
    u_par = (u @ v) / v2 * v
    u_perp = u - u_par
    return (v + u_par + u_perp / g) / (1.0 + float(u @ v))


def thomas_wigner_angle(b1: np.ndarray, b2: np.ndarray) -> float:
    """cos ε = (1 + γ + γ₁ + γ₂)²/((1 + γ)(1 + γ₁)(1 + γ₂)) − 1 with γ = γ₁γ₂(1 + β₁·β₂)."""
    b1, b2 = np.asarray(b1, float), np.asarray(b2, float)
    g1, g2 = gamma_of(b1), gamma_of(b2)
    g = g1 * g2 * (1.0 + float(b1 @ b2))
    c = (1 + g + g1 + g2) ** 2 / ((1 + g) * (1 + g1) * (1 + g2)) - 1.0
    return math.acos(max(-1.0, min(1.0, c)))


def decompose(lam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Λ = B R: a pure boost (symmetric positive definite) times a rotation, by the polar decomposition of the 4 × 4 matrix in the η-adapted form."""
    # Λ = B R with B symmetric positive definite: B = sqrt(Λ Λᵀ) (the Euclidean transpose; for a Lorentz matrix this is the boost part)
    w, v = np.linalg.eigh(lam @ lam.T)
    b = v @ np.diag(np.sqrt(w)) @ v.T
    r = np.linalg.solve(b, lam)
    return b, r


def rotation_angle(r: np.ndarray) -> float:
    return math.acos(max(-1.0, min(1.0, (float(np.trace(r[1:, 1:])) - 1.0) / 2.0)))


@dataclass
class BoostReport:
    beta: np.ndarray
    matrix: np.ndarray
    checks: CheckList = field(default_factory=CheckList)


def check_boost(beta: np.ndarray, seed: int = 0) -> BoostReport:
    lam = boost(beta)
    ck = CheckList()
    err = float(np.abs(lam.T @ ETA @ lam - ETA).max())
    ck.add("ΛᵀηΛ = η (the boost preserves the Minkowski product)", err < 1e-12, f"largest entry of ΛᵀηΛ − η: {err:.1e}")
    ck.add("det Λ = +1 and Λ⁰⁰ ≥ 1 (a proper, orthochronous transformation)", abs(np.linalg.det(lam) - 1) < 1e-12 and lam[0, 0] >= 1, f"det = {np.linalg.det(lam):.12f}, Λ⁰⁰ = γ = {lam[0, 0]:.8g}")
    ck.add("Λ(β)⁻¹ = Λ(−β)", bool(np.allclose(np.linalg.inv(lam), boost(-np.asarray(beta, float)), atol=1e-12)), f"largest difference {np.abs(np.linalg.inv(lam) - boost(-np.asarray(beta, float))).max():.1e}")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(5, 4))
    s0 = np.array([mdot(v, v) for v in x])
    s1 = np.array([mdot(lam @ v, lam @ v) for v in x])
    ck.add("the interval t² − x² is invariant for random events", bool(np.allclose(s0, s1, atol=1e-10 * max(1.0, np.abs(s0).max()))), f"largest change {np.abs(s0 - s1).max():.1e}")
    ev = np.sort(np.linalg.eigvals(lam).real)
    eta_r = abs(rapidity(float(np.linalg.norm(beta))))
    want = np.sort([math.exp(-eta_r), 1.0, 1.0, math.exp(eta_r)])
    ck.add("the eigenvalues of Λ are e^{−η}, 1, 1, e^{η} with η the rapidity", bool(np.allclose(ev, want, atol=1e-8)), f"eigenvalues {np.array2string(ev, precision=6)}, e^{{±η}} = {math.exp(-eta_r):.6g}, {math.exp(eta_r):.6g}")
    return BoostReport(np.asarray(beta, float), lam, ck)


def check_composition(b1: np.ndarray, b2: np.ndarray) -> CheckList:
    """Λ(β₂)Λ(β₁): rapidities add for collinear boosts; otherwise it is a boost times a Thomas-Wigner rotation of the predicted angle."""
    b1, b2 = np.asarray(b1, float), np.asarray(b2, float)
    ck = CheckList()
    prod = boost(b2) @ boost(b1)
    ck.add("the product of two boosts is a Lorentz transformation", float(np.abs(prod.T @ ETA @ prod - ETA).max()) < 1e-10, f"largest entry of ΛᵀηΛ − η: {np.abs(prod.T @ ETA @ prod - ETA).max():.1e}")
    cross = float(np.linalg.norm(np.cross(b1, b2)))
    if cross < 1e-12 and float(np.linalg.norm(b1)) > 0 and float(np.linalg.norm(b2)) > 0:
        s1 = math.copysign(1.0, float(b1 @ b2)) if float(b1 @ b2) != 0 else 1.0
        eta1, eta2 = rapidity(float(np.linalg.norm(b1))), s1 * rapidity(float(np.linalg.norm(b2)))
        total = math.tanh(eta1 + eta2)
        w = add_velocities(b2, b1)
        ck.add("collinear boosts: rapidities add (η = artanh β), so β = tanh(η₁ + η₂)", abs(float(np.linalg.norm(w)) * (1 if (w @ b1) >= 0 else -1) - total) < 1e-12, f"tanh(η₁ + η₂) = {total:.12f}, from the velocity-addition formula {float(np.linalg.norm(w)):.12f}")
    else:
        b, r = decompose(prod)
        ang = rotation_angle(r)
        want = thomas_wigner_angle(b1, b2)
        ck.add("non-collinear boosts: the product contains a rotation by the Thomas–Wigner angle", abs(ang - want) < 1e-8, f"extracted by polar decomposition {ang:.10f} rad, closed form {want:.10f} rad ({math.degrees(want):.4f}°)")
        commutator = float(np.abs(boost(b2) @ boost(b1) - boost(b1) @ boost(b2)).max())
        ck.add("the two boosts do not commute", commutator > 1e-12 or cross < 1e-12, f"largest entry of Λ₂Λ₁ − Λ₁Λ₂: {commutator:.3e}")
    # velocity addition: an object with velocity u in frame S' (which moves with v relative to S) has velocity w in S
    v, uu = b1, b2
    w_mat = velocity_from_four(boost(-v) @ four_velocity(uu))                     # Λ(−v) maps S' components back to S
    w_for = add_velocities(uu, v)
    ck.add("velocity addition: the boost applied to a four-velocity equals the closed-form addition law", float(np.abs(w_mat - w_for).max()) < 1e-12, f"w = {np.array2string(w_for, precision=8)} from the formula, {np.array2string(w_mat, precision=8)} from the matrix; |w| = {np.linalg.norm(w_for):.10f} < 1")
    return ck


# ------------------------------------------------------------------------------------------ the standard effects

@dataclass
class Effects:
    rows: list[tuple[str, float, float]]               # (name, from the matrix, textbook formula)
    checks: CheckList


def standard_effects(beta: float, theta: float = 1.0) -> Effects:
    """Time dilation, length contraction, simultaneity, Doppler and aberration from boost matrices against the textbook formulas (motion along x)."""
    if not 0 <= beta < 1:
        raise RelError("Use 0 ≤ β < 1 for the boost along x.")
    g = gamma_of(np.array([beta]))
    lam = boost([beta, 0, 0])                         # S' moves with +β along x relative to S; coordinates x' = Λ x
    rows: list[tuple[str, float, float]] = []
    ck = CheckList()
    # time dilation: a clock at rest in S' (x' = 0) ticks Δt' = 1; the events in S have Δt = ?
    ev = np.linalg.inv(lam) @ np.array([1.0, 0, 0, 0])
    rows.append(("time dilation Δt (S) for Δt' = 1 at rest in S'", float(ev[0]), g))
    ck.add("time dilation: Δt = γ Δτ", abs(ev[0] - g) < 1e-12 * g, f"{ev[0]:.10f} against γ = {g:.10f}")
    # length contraction: a rod of proper length 1 at rest in S' (from x' = 0 to 1); in S its ends at the same t
    end0 = np.linalg.inv(lam) @ np.array([0.0, 0.0, 0, 0])
    # find the t' of the far end that gives t = 0: x' = 1 at t' with t = γ(t' + β x') = 0
    tp = -beta * 1.0
    end1 = np.linalg.inv(lam) @ np.array([tp, 1.0, 0, 0])
    length = float(end1[1] - end0[1])
    rows.append(("length of a rod of proper length 1, ends at equal t in S", length, 1.0 / g))
    ck.add("length contraction: L = L₀/γ", abs(length - 1 / g) < 1e-12 and abs(end1[0]) < 1e-12, f"{length:.10f} against 1/γ = {1 / g:.10f} (the two ends were taken at t = {end1[0]:.1e})")
    # simultaneity: two events simultaneous in S' separated by Δx' = 1 have Δt = γ β Δx' in S
    sim = np.linalg.inv(lam) @ np.array([0.0, 1.0, 0, 0])
    rows.append(("Δt in S of events simultaneous in S' with Δx' = 1", float(sim[0]), g * beta))
    ck.add("simultaneity: Δt = γ β Δx' for events simultaneous in S'", abs(sim[0] - g * beta) < 1e-12, f"{sim[0]:.10f} against γβ = {g * beta:.10f}")
    # Doppler and aberration: a photon of frequency 1 travelling at angle theta to +x in S
    k = np.array([1.0, math.cos(theta), math.sin(theta), 0.0])
    k_prime = lam @ k
    f_ratio = float(k_prime[0])
    rows.append((f"Doppler f'/f at θ = {theta:.3f}", f_ratio, g * (1 - beta * math.cos(theta))))
    ck.add("relativistic Doppler: f'/f = γ(1 − β cos θ)", abs(f_ratio - g * (1 - beta * math.cos(theta))) < 1e-12 * g, f"{f_ratio:.10f} against {g * (1 - beta * math.cos(theta)):.10f}")
    cos_p = float(k_prime[1] / k_prime[0])
    rows.append(("aberration cos θ'", cos_p, (math.cos(theta) - beta) / (1 - beta * math.cos(theta))))
    ck.add("aberration: cos θ' = (cos θ − β)/(1 − β cos θ)", abs(cos_p - (math.cos(theta) - beta) / (1 - beta * math.cos(theta))) < 1e-12, f"{cos_p:.10f}")
    ck.add("the photon stays massless: k'² = 0", abs(mdot(k_prime, k_prime)) < 1e-12, f"k'² = {mdot(k_prime, k_prime):.1e}")
    return Effects(rows, ck)


# ------------------------------------------------------------------------------------------ proper time

def proper_time(t: np.ndarray, x: np.ndarray) -> float:
    """τ = ∫ sqrt(1 − v²) dt along a one-dimensional worldline x(t) sampled at t (Simpson's rule on a refined cubic-spline path)."""
    from scipy.interpolate import CubicSpline
    from scipy.integrate import quad
    cs = CubicSpline(t, x)
    val, _ = quad(lambda s: math.sqrt(max(1.0 - float(cs(s, 1)) ** 2, 0.0)), float(t[0]), float(t[-1]), limit=400)
    if float(np.max(np.abs(cs(np.linspace(t[0], t[-1], 400), 1)))) >= 1:
        raise RelError("The worldline is not timelike everywhere (|dx/dt| ≥ 1 somewhere).")
    return float(val)


def twin_paradox(beta: float, t_turn: float = 10.0) -> tuple[float, float, CheckList]:
    """A twin travels out at β for t_turn, turns instantly and returns: the proper time against 2 t_turn/γ."""
    if not 0 <= beta < 1:
        raise RelError("Use 0 ≤ β < 1.")
    t = np.linspace(0, 2 * t_turn, 4001)
    x = np.where(t <= t_turn, beta * t, beta * (2 * t_turn - t))
    # the turning point is a kink: split the integral there
    half = proper_time(t[t <= t_turn], x[t <= t_turn]) + proper_time(t[t >= t_turn], x[t >= t_turn])
    g = gamma_of(np.array([beta]))
    ck = CheckList()
    ck.add("twin paradox: the travelling twin's proper time is 2 t/γ (a numerical ∫ sqrt(1 − v²) dt)", abs(half - 2 * t_turn / g) < 1e-9 * 2 * t_turn, f"{half:.10f} against {2 * t_turn / g:.10f} (the stay-at-home twin ages {2 * t_turn:g})")
    ck.add("the travelling twin is younger (the inertial straight line has the MAXIMUM proper time)", half <= 2 * t_turn + 1e-12, f"Δτ_traveller / Δτ_home = {half / (2 * t_turn):.8f}")
    return half, 2 * t_turn / g, ck


def hyperbolic_motion(a: float, t_end: float = 5.0, n: int = 2000) -> tuple[dict[str, np.ndarray], CheckList]:
    """Constant proper acceleration a: x(t), v(t), τ(t); the four-acceleration is differentiated numerically and its magnitude must be a."""
    if a <= 0 or t_end <= 0:
        raise RelError("Use a > 0 and a positive end time.")
    t = np.linspace(0, t_end, n)
    x = (np.sqrt(1 + (a * t) ** 2) - 1) / a
    v = a * t / np.sqrt(1 + (a * t) ** 2)
    tau_cf = np.arcsinh(a * t) / a
    ck = CheckList()
    tau_full = proper_time(t, x)
    ck.add("proper time τ = asinh(a t)/a against a numerical ∫ sqrt(1 − v²) dt", abs(tau_full - tau_cf[-1]) < 1e-8 * tau_cf[-1], f"{tau_full:.10f} against {tau_cf[-1]:.10f}")
    tau = np.linspace(0, tau_cf[-1], 4000)
    ut = np.cosh(a * tau)                                                 # u^t(τ), u^x(τ) from the solution; their numerical derivative gives the four-acceleration
    ux = np.sinh(a * tau)
    acc = np.stack([np.gradient(ut, tau), np.gradient(ux, tau)], axis=1)
    mag = np.sqrt(np.abs(acc[:, 0] ** 2 - acc[:, 1] ** 2))[5:-5]
    ck.add("the four-acceleration has constant magnitude a (numerical d u^μ/dτ)", float(np.abs(mag - a).max()) < 1e-4 * a, f"largest |√(−a·a) − a| = {np.abs(mag - a).max():.1e}")
    ck.add("the four-velocity has unit norm: (u⁰)² − (u¹)² = 1 at every τ", float(np.abs(ut ** 2 - ux ** 2 - 1).max()) < 1e-9 * np.cosh(a * tau[-1]) ** 2, f"largest deviation {np.abs(ut ** 2 - ux ** 2 - 1).max():.1e}")
    ck.add("the velocity stays below 1 and approaches it (an asymptote of the worldline, the Rindler horizon at x = −1/a)", bool(v.max() < 1.0), f"v(t_end) = {v[-1]:.8f}")
    return {"t": t, "x": x, "v": v, "tau": tau_cf}, ck


def rindler_flatness(a: float = 1.0) -> tuple[CheckList, str]:
    """The Rindler metric through the tensor-calculus module: Riemann = 0, Γᵗ_tx ≠ 0."""
    res = tc.analyze_metric([[f"-(1 + {a}*x)**2", "0"], ["0", "1"]], ["t", "x"])
    ck = CheckList()
    if res.error or res.riemann is None:
        ck.add("the tensor-calculus module analysed the Rindler metric", False, str(res.error))
        return ck, ""
    import sympy as sp
    flat = all(sp.simplify(res.riemann[l][i][j][k]) == 0 for l in range(2) for i in range(2) for j in range(2) for k in range(2))
    ck.add("the Riemann tensor of the Rindler metric vanishes: it is flat space seen from an accelerated frame", flat, "all 16 components simplify to 0")
    g_tx = sp.simplify(res.christoffel[0][0][1]) if res.christoffel else None
    ck.add("…while the connection does not: Γᵗ_tx = a/(1 + a x) ≠ 0 (acceleration is not curvature)", g_tx is not None and sp.simplify(g_tx - a / (1 + a * sp.Symbol("x"))) == 0, f"Γᵗ_tx = {g_tx}")
    return ck, str(res.metric)
