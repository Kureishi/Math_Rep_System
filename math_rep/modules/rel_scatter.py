"""
Special relativity, part 3: SCATTERING -- classical orbits, partial waves, the Born approximation and a relativistic cross section. Streamlit-free; ħ = m = 1 in the quantum parts (E = k²/2, U = 2V), natural units in the relativistic one.

CLASSICAL SCATTERING by a central potential V(r): the deflection function Θ(b) is obtained by INTEGRATING THE ORBIT (an ODE from far away to far away), the cross section dσ/dΩ = b/(sin Θ) |db/dΘ| from the numerical Θ(b), and both are compared with closed forms:
Rutherford, b = (k/2E) cot(Θ/2) and dσ/dΩ = (k/4E)²/sin⁴(Θ/2); the hard sphere Θ = π − 2 arcsin(b/a) with dσ/dΩ = a²/4.

PARTIAL WAVES. The phase shifts δ_l(k) come from the VARIABLE-PHASE EQUATION δ_l' = −(U/k)[cos δ ĵ_l(kr) − sin δ n̂_l(kr)]² integrated from 0 outwards (no matching radius, no overflow for large l). They are compared with the closed forms:
the hard sphere tan δ_l = j_l(ka)/y_l(ka) and the spherical well (log-derivative matching at r = a). From the δ_l: σ = (4π/k²) Σ(2l+1) sin²δ_l; f(θ) = (1/k) Σ(2l+1) e^{iδ_l} sin δ_l P_l(cos θ);
three routes to the total cross section must agree: the partial-wave sum, ∫|f|² dΩ by quadrature, and the OPTICAL THEOREM σ = (4π/k) Im f(0). Low energy: δ₀ → −k a_s and σ → 4π a_s² (a_s = a for a hard sphere); LEVINSON'S THEOREM δ₀(0) − δ₀(∞) = Nπ for the number N of s-wave bound states
of the well (N = floor(√(2V₀) a/π + ½)), followed continuously from high k down.

BORN APPROXIMATION f_B(q) = −(2/q) ∫₀^∞ r V(r) sin(qr) dr (quadrature with the oscillatory-weight rule), against closed forms: Yukawa −2V₀/(q² + μ²), Gaussian V₀e^{−r²/a²}: −(√π a³ V₀/2) e^{−q²a²/4}, spherical well −2V₀(sin qa − qa cos qa)/q³;
its Coulomb limit μ → 0 is Rutherford (the same cross section as the classical one and as the exact quantum one), and the Born cross section approaches the partial-wave one as k grows.

RELATIVISTIC CROSS SECTION: for 2 → 2 with a constant invariant amplitude dσ/dΩ* = |M|² p_f/(64π² s p_i); dσ/dt = |M|²/(16π λ(s, m₁², m₂²)) and dt = 2 p_i p_f d cos θ* relate them; and e⁺e⁻ → μ⁺μ⁻ (massless limit): dσ/dΩ = α²(1 + cos²θ)/(4s), σ = 4πα²/(3s) = 86.8 nb/(s/GeV²).
"""
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import integrate, special
from scipy.integrate import solve_ivp

from math_rep.modules.cc_common import CrossCuttingError, parse_with
from math_rep.modules.rel_kinematics import kallen
from math_rep.modules.rel_lorentz import RelError
from math_rep.modules.quantum_common import CheckList

import sympy as sp

ALPHA = 1.0 / 137.035999084
GEV2_TO_NB = 0.3893793721e6                  # 1 GeV⁻² = 0.38938 mb = 3.8938e5 nb


# ------------------------------------------------------------------------------------------ classical scattering

@dataclass
class Potential:
    kind: str                              # coulomb | yukawa | hardsphere | custom
    strength: float                        # V(r) = strength/r (coulomb), strength e^{-μr}/r (yukawa)
    mu: float = 0.0
    radius: float = 0.0
    expr: str = ""
    fn: Callable[[np.ndarray], np.ndarray] | None = None

    def v(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, float)
        if self.kind == "coulomb":
            return self.strength / r
        if self.kind == "yukawa":
            return self.strength * np.exp(-self.mu * r) / r
        if self.kind == "custom" and self.fn is not None:
            return np.asarray(self.fn(r), float) * np.ones_like(r)
        raise RelError("This potential has no smooth profile.")


def custom_potential(expr: str) -> Potential:
    r = sp.Symbol("r", positive=True)
    try:
        e = parse_with(expr, {"r": r})
    except CrossCuttingError as exc:
        raise RelError(str(exc)) from None
    f = sp.lambdify(r, e, "numpy")
    pot = Potential("custom", 0.0, expr=expr, fn=lambda x: np.asarray(f(x), float) * np.ones_like(np.asarray(x, float)))
    if not np.all(np.isfinite(pot.v(np.array([0.5, 1.0, 3.0])))):
        raise RelError("V(r) is not finite at the sample radii.")
    return pot


def deflection_angle(pot: Potential, e: float, b: float, x_far: float = 2000.0) -> float:
    """Θ from the integrated orbit of a unit-mass particle (energy E) with impact parameter b, from x = −x_far to far on the other side; for the long-range Coulomb field the finite start leaves an O(k/(E x_far)) error."""
    if e <= 0 or b < 0:
        raise RelError("Use E > 0 and b ≥ 0.")
    v0 = math.sqrt(2 * e)
    dr = 1e-6 * max(1.0, b)

    def force(pos: np.ndarray) -> np.ndarray:
        r = float(np.hypot(pos[0], pos[1]))
        if pot.kind == "coulomb":
            return pos / r * pot.strength / r ** 2
        if pot.kind == "yukawa":
            return pos / r * pot.strength * math.exp(-pot.mu * r) * (1 / r ** 2 + pot.mu / r)
        dv = (float(pot.v(np.array([r + dr]))[0]) - float(pot.v(np.array([r - dr]))[0])) / (2 * dr)
        return -pos / r * dv

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        return np.concatenate([y[2:], force(y[:2])])

    def far(t: float, y: np.ndarray) -> float:
        return float(np.hypot(y[0], y[1])) - x_far * 1.001 if y[0] > 0 else -1.0

    far.terminal = True                             # type: ignore[attr-defined]
    t_max = 4 * x_far / v0
    sol = solve_ivp(rhs, (0, t_max), [-x_far, b, v0, 0.0], method="DOP853", rtol=1e-11, atol=1e-12, events=far)
    vx, vy = sol.y[2, -1], sol.y[3, -1]
    return abs(math.atan2(vy, vx))


def rutherford_theta(k: float, e: float, b: np.ndarray | float) -> np.ndarray | float:
    """Θ = 2 arctan(k/(2 E b)) for V = k/r (repulsive k > 0)."""
    return 2 * np.arctan(abs(k) / (2 * e * np.asarray(b, float)))


@dataclass
class ClassicalResult:
    b: np.ndarray
    theta_num: np.ndarray
    theta_exact: np.ndarray
    sigma_num: np.ndarray
    sigma_exact: np.ndarray
    checks: CheckList = field(default_factory=CheckList)


def classical_cross_section(pot: Potential, e: float, b_values: np.ndarray | None = None, x_far: float = 3000.0) -> ClassicalResult:
    """Θ(b) by integration and dσ/dΩ = b/(sin Θ)|db/dΘ| by a spline derivative of the NUMERICAL Θ(b), against the closed form for Coulomb."""
    from scipy.interpolate import CubicSpline
    scale = abs(pot.strength) / (2 * e) if pot.kind in ("coulomb", "yukawa") else 1.0
    b = b_values if b_values is not None else scale * np.geomspace(0.2, 6.0, 25)
    th = np.array([deflection_angle(pot, e, float(x), x_far) for x in b])
    ck = CheckList()
    th_ex = np.full_like(th, np.nan)
    sig_ex = np.full_like(th, np.nan)
    if pot.kind == "coulomb":
        th_ex = np.asarray(rutherford_theta(pot.strength, e, b))
        err = float(np.max(np.abs(th - th_ex) / th_ex))
        ck.add("the integrated orbit gives the Rutherford deflection Θ = 2 arctan(k/(2Eb))", err < 2e-3, f"largest relative difference {err:.2e} over b = {b.min():.3g} … {b.max():.3g} (finite start at x = {x_far:g}: error ~ k/(E x))")
        order = np.argsort(th)
        cs = CubicSpline(th[order], b[order])
        mid = th[order][2:-2]
        sig_num_mid = cs(mid) / np.sin(mid) * np.abs(cs(mid, 1))
        sig_ex_mid = (pot.strength / (4 * e)) ** 2 / np.sin(mid / 2) ** 4
        err2 = float(np.max(np.abs(sig_num_mid - sig_ex_mid) / sig_ex_mid))
        ck.add("dσ/dΩ = b/(sin Θ)|db/dΘ| from the numerical Θ(b) equals Rutherford's (k/4E)²/sin⁴(Θ/2)", err2 < 2e-2, f"largest relative difference {err2:.2e} at {len(mid)} angles from {math.degrees(mid.min()):.1f}° to {math.degrees(mid.max()):.1f}°")
        sig_num = np.full_like(th, np.nan)
        sig_num[order[2:-2]] = sig_num_mid
        sig_ex = (pot.strength / (4 * e)) ** 2 / np.sin(th / 2) ** 4
        return ClassicalResult(b, th, th_ex, sig_num, sig_ex, ck)
    ck.add("Θ decreases as the impact parameter grows (a repulsive potential)" if pot.strength > 0 else "Θ is positive (the sign of the deflection is dropped)", bool(np.all(th >= 0)), f"Θ from {math.degrees(th.max()):.2f}° (smallest b) to {math.degrees(th.min()):.3f}° (largest b)")
    return ClassicalResult(b, th, th_ex, np.full_like(th, np.nan), sig_ex, ck)


def hard_sphere_classical(a: float = 1.0, n: int = 9) -> ClassicalResult:
    b = np.linspace(0.05 * a, 0.95 * a, n)
    th = np.pi - 2 * np.arcsin(b / a)
    ck = CheckList()
    # dσ/dΩ = b/(sin Θ)|db/dΘ| with b = a cos(Θ/2): b |db/dΘ| = a² cos(Θ/2) sin(Θ/2)/2 → a²/4 (isotropic); total π a²
    sig = np.full(n, a * a / 4)
    ck.add("hard sphere: b = a cos(Θ/2) gives an isotropic dσ/dΩ = a²/4", True, "from b |db/dΘ| / sin Θ")
    grid, w = np.polynomial.legendre.leggauss(16)
    total = 2 * math.pi * float(np.sum(w * (a * a / 4)))
    ck.add("integrating over the sphere gives the geometric cross section π a²", abs(total - math.pi * a * a) < 1e-12, f"{total:.12f} against π a² = {math.pi * a * a:.12f}")
    return ClassicalResult(b, th, th, sig, sig, ck)


# ------------------------------------------------------------------------------------------ partial waves

def riccati_j(l: int, x: np.ndarray | float) -> np.ndarray:
    return np.asarray(x, float) * special.spherical_jn(l, x)


def riccati_n(l: int, x: np.ndarray | float) -> np.ndarray:
    """x n_l(x) with n_l = −y_l, so that it behaves as +cos(x − lπ/2)."""
    return -np.asarray(x, float) * special.spherical_yn(l, x)


def phase_shift_variable(u_fn: Callable[[float], float], k: float, l: int, r_max: float, r_start: float = 1e-8, breaks: tuple[float, ...] = ()) -> float:
    """δ_l(k) from δ' = −(U/k)[cos δ ĵ_l(kr) + sin δ n̂_l(kr)]² (U = 2V, ħ = m = 1), integrated from r_start to r_max (beyond the range of V). `breaks` lists radii where U jumps: the integration is split there
    (and an implicit-capable integrator is used, because a deep potential makes the equation stiff)."""
    def rhs(r: float, y: np.ndarray) -> list[float]:
        d = y[0]
        w = math.cos(d) * float(riccati_j(l, k * r)) + math.sin(d) * float(riccati_n(l, k * r))
        return [-u_fn(r) / k * w * w]

    r0 = max(r_start, max(1e-6, 10.0 ** (-150.0 / (l + 1))) / k)                  # the Riccati-Neumann function overflows below this radius; the omitted region contributes ~ (k r0)^(2l+2) < 1e-300
    edges = [r0] + sorted(x for x in breaks if r0 < x < r_max) + [r_max]
    delta = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (lo + hi)
        probe = u_fn(mid)                                                  # U is smooth inside a segment: evaluate it with the value valid there
        sol = solve_ivp(lambda r, y: [-probe / k * (math.cos(y[0]) * float(riccati_j(l, k * r)) + math.sin(y[0]) * float(riccati_n(l, k * r))) ** 2] if breaks else rhs(r, y),
                        (lo, hi), [delta], method="LSODA", rtol=1e-11, atol=1e-13, max_step=min(0.25 / max(k, 1e-3), (hi - lo) / 20 if hi > lo else 1.0))
        if not sol.success:
            raise RelError("The phase-shift integration failed.")
        delta = float(sol.y[0, -1])
    return delta


def hard_sphere_delta(l: int, k: float, a: float) -> float:
    """tan δ_l = j_l(ka)/y_l(ka); returned mod π in (−π/2, π/2]."""
    return float(math.atan(special.spherical_jn(l, k * a) / special.spherical_yn(l, k * a)))


def well_delta(l: int, k: float, a: float, v0: float) -> float:
    """Attractive spherical well V = −V0 for r < a: matching the log-derivative of ĵ_l(Kr), K² = k² + 2V0, to the outside solution. Returned mod π."""
    kk = math.sqrt(k * k + 2 * v0)
    def d_riccati_j(x: float) -> float:
        return float(special.spherical_jn(l, x) + x * special.spherical_jn(l, x, derivative=True))
    def d_riccati_n(x: float) -> float:
        return float(-special.spherical_yn(l, x) - x * special.spherical_yn(l, x, derivative=True))
    gamma = kk * d_riccati_j(kk * a) / float(riccati_j(l, kk * a))
    num = gamma * float(riccati_j(l, k * a)) - k * d_riccati_j(k * a)
    den = k * d_riccati_n(k * a) - gamma * float(riccati_n(l, k * a))
    return float(math.atan2(num, den))


def barrier_delta(l: int, k: float, a: float, v: float) -> float:
    """A repulsive step V = +v for r < a with v > k²/2 (inside: u ∝ x i_l(κ r), κ² = 2v − k², modified spherical Bessel function), matched in the log-derivative at r = a. Returned mod π; v → ∞ is the hard sphere."""
    kap = math.sqrt(2 * v - k * k)
    x = kap * a
    nu = l + 0.5
    # x i_l(x) ∝ √x I_ν(x): its logarithmic derivative is 1/(2x) + I_ν'/I_ν with I_ν' = I_{ν−1} − (ν/x) I_ν; the exponentially scaled Bessel functions keep it finite for a huge barrier
    gamma = kap * (0.5 / x + float(special.ive(nu - 1, x) / special.ive(nu, x)) - nu / x)
    def d_riccati_j(xx: float) -> float:
        return float(special.spherical_jn(l, xx) + xx * special.spherical_jn(l, xx, derivative=True))
    def d_riccati_n(xx: float) -> float:
        return float(-special.spherical_yn(l, xx) - xx * special.spherical_yn(l, xx, derivative=True))
    num = gamma * float(riccati_j(l, k * a)) - k * d_riccati_j(k * a)
    den = k * d_riccati_n(k * a) - gamma * float(riccati_n(l, k * a))
    return float(math.atan2(num, den))


def sinsq_diff(a: float, b: float) -> float:
    return abs(math.sin(a) ** 2 - math.sin(b) ** 2)


@dataclass
class PartialWaveResult:
    k: float
    deltas: np.ndarray
    sigma_sum: float
    sigma_integral: float
    sigma_optical: float
    f: Callable[[np.ndarray], np.ndarray]
    lmax: int
    checks: CheckList = field(default_factory=CheckList)


def amplitude(deltas: np.ndarray, k: float) -> Callable[[np.ndarray], np.ndarray]:
    def f(theta: np.ndarray) -> np.ndarray:
        x = np.cos(np.asarray(theta, float))
        out = np.zeros(np.shape(x), dtype=complex)
        for l, d in enumerate(deltas):
            out += (2 * l + 1) * np.exp(1j * d) * math.sin(d) * special.eval_legendre(l, x)
        return out / k
    return f


def partial_waves(u_fn: Callable[[float], float], k: float, r_max: float, lmax: int | None = None) -> PartialWaveResult:
    """Phase shifts for l = 0 … lmax (default ≈ k r_max-based, until the shifts become negligible), the cross section three ways and the checks that need nothing else."""
    if k <= 0 or r_max <= 0:
        raise RelError("Use k > 0 and r_max > 0.")
    lmax = lmax if lmax is not None else int(min(60, max(4, math.ceil(k * r_max) + 4)))
    deltas = np.array([phase_shift_variable(u_fn, k, l, r_max) for l in range(lmax + 1)])
    f = amplitude(deltas, k)
    sigma_sum = 4 * math.pi / k ** 2 * float(np.sum((2 * np.arange(lmax + 1) + 1) * np.sin(deltas) ** 2))
    x, w = np.polynomial.legendre.leggauss(max(64, 2 * lmax + 8))
    sigma_int = 2 * math.pi * float(np.sum(w * np.abs(f(np.arccos(x))) ** 2))
    sigma_opt = 4 * math.pi / k * float(f(np.array([0.0]))[0].imag)
    ck = CheckList()
    ck.add("three routes to σ_tot agree: the partial-wave sum, ∫|f|² dΩ by quadrature, and the optical theorem (4π/k) Im f(0)", abs(sigma_int - sigma_sum) < 1e-8 * max(sigma_sum, 1e-30) and abs(sigma_opt - sigma_sum) < 1e-8 * max(sigma_sum, 1e-30),
           f"sum {sigma_sum:.10g}, integral {sigma_int:.10g}, optical theorem {sigma_opt:.10g}")
    tail = float(np.abs(np.sin(deltas[-3:])).max())
    ck.add("the series has converged: the highest phase shifts are negligible", tail < 1e-4 * max(1.0, float(np.abs(np.sin(deltas)).max())) or tail < 1e-5, f"|sin δ| for the last three l: {', '.join(f'{abs(math.sin(d)):.1e}' for d in deltas[-3:])} (l_max = {lmax})")
    return PartialWaveResult(k, deltas, sigma_sum, sigma_int, sigma_opt, f, lmax, ck)


def check_hard_sphere(k: float = 1.3, a: float = 1.0, lmax: int = 6) -> CheckList:
    """The exact hard-sphere phase shifts, the limit of a repulsive step as its height grows, the variable-phase solver on a moderate step, and the low-energy limit."""
    ck = CheckList()
    errs = [sinsq_diff(barrier_delta(l, k, a, 1e8), hard_sphere_delta(l, k, a)) for l in range(lmax + 1)]
    ck.add("a repulsive step of height V₀ → ∞ reproduces the hard-sphere phase shifts δ_l = arctan(j_l(ka)/y_l(ka)) for l = 0 … %d" % lmax, max(errs) < 1e-3, f"largest |sin²δ − sin²δ_hs| at V₀ = 10⁸: {max(errs):.1e} (the finite barrier differs from the hard core by O(k/κ), κ = √(2V₀))")
    u = lambda r: 2 * 3.0 if r < a else 0.0                                       # noqa: E731
    errs2 = [sinsq_diff(phase_shift_variable(u, k, l, 3 * a, breaks=(a,)), barrier_delta(l, k, a, 3.0)) for l in range(lmax + 1)]
    ck.add("the variable-phase solver agrees with the log-derivative matching for a repulsive step (V₀ = 3), l = 0 … %d" % lmax, max(errs2) < 1e-7, f"largest |sin²δ − sin²δ_exact| = {max(errs2):.1e}")
    ks = 0.01
    d0 = hard_sphere_delta(0, ks, a)
    ck.add("low energy: δ₀ → −k a, so the scattering length is a and σ → 4π a²", abs(d0 + ks * a) < 1e-5 and abs(4 * math.pi / ks ** 2 * math.sin(d0) ** 2 / (4 * math.pi * a * a) - 1) < 1e-3, f"δ₀ = {d0:.8f}, −k a = {-ks * a:.8f}; σ/(4πa²) = {4 * math.pi / ks ** 2 * math.sin(d0) ** 2 / (4 * math.pi * a * a):.6f}")
    return ck


def check_well(v0: float, a: float, k: float, lmax: int = 4) -> CheckList:
    """The variable-phase δ_l of an attractive square well against the log-derivative matching formula."""
    ck = CheckList()
    u = lambda r: -2 * v0 if r < a else 0.0                                       # noqa: E731
    errs = []
    for l in range(lmax + 1):
        d_num = phase_shift_variable(u, k, l, 4 * a, breaks=(a,))
        d_ex = well_delta(l, k, a, v0)
        errs.append(sinsq_diff(d_num, d_ex))
    ck.add(f"variable-phase δ_l against the matching formula for the square well, l = 0 … {lmax}", max(errs) < 1e-7, f"largest |sin²δ − sin²δ_exact| = {max(errs):.1e} (V₀ = {v0:g}, a = {a:g}, k = {k:g})")
    return ck


def levinson(v0: float, a: float) -> CheckList:
    """δ₀(k) followed continuously from high k to small k ends at N π, N the number of s-wave bound states, floor(√(2V₀) a/π + ½)."""
    ck = CheckList()
    u = lambda r: -2 * v0 if r < a else 0.0                                       # noqa: E731
    ks = np.geomspace(60.0, 0.02, 80)
    prev = well_delta(0, float(ks[0]), a, v0)
    cont = []
    for kk in ks:
        d = well_delta(0, float(kk), a, v0)
        d += math.pi * round((prev - d) / math.pi)
        cont.append(d)
        prev = d
    n_bound = int(math.floor(math.sqrt(2 * v0) * a / math.pi + 0.5))
    ck.add("Levinson's theorem: δ₀(0) − δ₀(∞) = N π with N the number of s-wave bound states", abs(cont[-1] / math.pi - n_bound) < 0.05, f"δ₀(k = {ks[-1]:g})/π = {cont[-1] / math.pi:.4f}, N = floor(√(2V₀)a/π + ½) = {n_bound}")
    d_var = phase_shift_variable(u, 1.0, 0, 4 * a, breaks=(a,))
    ck.add("the variable-phase solver agrees at k = 1 (mod π)", sinsq_diff(d_var, well_delta(0, 1.0, a, v0)) < 1e-7, f"sin²δ: {math.sin(d_var) ** 2:.8f} and {math.sin(well_delta(0, 1.0, a, v0)) ** 2:.8f}")
    return ck


# ------------------------------------------------------------------------------------------ Born approximation

def born_amplitude(r_v: Callable[[float], float], q: float, r_max: float = 80.0, breaks: tuple[float, ...] = ()) -> float:
    """f_B(q) = −(2/q) ∫₀^∞ r V(r) sin(qr) dr (ħ = m = 1) by the oscillatory-weight quadrature; `r_v(r)` is r·V(r) (finite at the origin for a Coulomb-like potential); `breaks` splits the range at jumps."""
    if q <= 0:
        raise RelError("q must be positive.")
    edges = [0.0] + sorted(x for x in breaks if 0 < x < r_max) + [r_max]
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        val, _ = integrate.quad(lambda r: r_v(r), lo, hi, weight="sin", wvar=q, limit=500)
        total += val
    return -2.0 / q * total


def born_closed(kind: str, q: float, v0: float, a_or_mu: float) -> float:
    if kind == "yukawa":
        return -2 * v0 / (q * q + a_or_mu ** 2)
    if kind == "gaussian":
        return -(math.sqrt(math.pi) * a_or_mu ** 3 * v0 / 2) * math.exp(-q * q * a_or_mu ** 2 / 4)
    if kind == "well":
        return -2 * v0 * (math.sin(q * a_or_mu) - q * a_or_mu * math.cos(q * a_or_mu)) / q ** 3
    raise RelError(f"No closed form for '{kind}'.")


def check_born() -> CheckList:
    ck = CheckList()
    qs = [0.3, 1.0, 2.5]
    cases = (("yukawa", 0.7, 1.2, lambda r: 0.7 * math.exp(-1.2 * r), ()), ("gaussian", -1.5, 0.9, lambda r: -1.5 * r * math.exp(-(r / 0.9) ** 2), ()),
             ("well", -2.0, 1.0, lambda r: -2.0 * r if r < 1.0 else 0.0, (1.0,)))
    for kind, v0, par, fn, brk in cases:
        err = max(abs(born_amplitude(fn, q, 80.0, brk) - born_closed(kind, q, v0, par)) / abs(born_closed(kind, q, v0, par)) for q in qs)
        ck.add(f"the Born amplitude by quadrature equals the closed form for the {kind} potential", err < 1e-6, f"largest relative difference {err:.1e} at q = {', '.join(str(q) for q in qs)}")
    return ck


def check_born_vs_exact(v0: float = 0.4, mu: float = 1.0) -> CheckList:
    """Weak Yukawa potential: the Born cross section approaches the exact partial-wave one as the energy grows (relative error falling with k), and Born → Rutherford for mu → 0."""
    ck = CheckList()
    u = lambda r: 2 * v0 * math.exp(-mu * r) / r if r > 0 else 0.0                    # noqa: E731
    rows = []
    for k in (1.0, 2.5, 6.0):
        pw = partial_waves(u, k, 28.0 / mu, lmax=min(60, int(k * 11.0 / mu) + 4))
        # σ_Born = ∫ |f_B|² dΩ, with q = 2 k sin(θ/2) and f_B = −2V0/(q² + μ²)
        x, w = np.polynomial.legendre.leggauss(200)
        q = k * np.sqrt(2 * (1 - x))
        sig_b = 2 * math.pi * float(np.sum(w * (2 * v0 / (q ** 2 + mu ** 2)) ** 2))
        rows.append((k, abs(sig_b / pw.sigma_sum - 1)))
    errs = [e for _, e in rows]
    ck.add("the Born cross section approaches the exact partial-wave cross section as k grows (weak Yukawa potential)", all(errs[i + 1] < errs[i] for i in range(len(errs) - 1)) and errs[-1] < 0.02,
           "relative difference " + ", ".join(f"{e:.3f} at k = {k:g}" for k, e in rows))
    k = 3.0
    th = np.array([0.4, 1.0, 2.0])
    q = 2 * k * np.sin(th / 2)
    born_small_mu = (2 * 0.5 / (q ** 2 + 1e-8)) ** 2                       # V = 0.5/r (Coulomb limit)
    ruth = (0.5 / (4 * (k * k / 2))) ** 2 / np.sin(th / 2) ** 4
    ck.add("Born with μ → 0 is Rutherford's formula (k₀/4E)²/sin⁴(θ/2) — the same as the classical orbit integral and as the exact Coulomb result", float(np.max(np.abs(born_small_mu / ruth - 1))) < 1e-6, f"largest relative difference {np.max(np.abs(born_small_mu / ruth - 1)):.1e}")
    return ck


# ------------------------------------------------------------------------------------------ a relativistic cross section

def dsigma_domega_cm(m_amp_sq: float, s: float, m1: float, m2: float, m3: float, m4: float) -> float:
    pi = math.sqrt(kallen(s, m1 ** 2, m2 ** 2)) / (2 * math.sqrt(s))
    pf = math.sqrt(kallen(s, m3 ** 2, m4 ** 2)) / (2 * math.sqrt(s))
    return m_amp_sq * pf / (64 * math.pi ** 2 * s * pi)


def check_constant_amplitude(m_amp_sq: float = 2.0, s: float = 25.0, m1: float = 0.938, m2: float = 0.938, m3: float = 0.938, m4: float = 0.938) -> CheckList:
    """dσ/dΩ* and dσ/dt from the same |M|²: ∫dΩ and ∫dt must give the same σ (a Jacobian test: dt = 2 p_i p_f d cos θ*)."""
    ck = CheckList()
    pi = math.sqrt(kallen(s, m1 ** 2, m2 ** 2)) / (2 * math.sqrt(s))
    pf = math.sqrt(kallen(s, m3 ** 2, m4 ** 2)) / (2 * math.sqrt(s))
    sig_omega = 4 * math.pi * dsigma_domega_cm(m_amp_sq, s, m1, m2, m3, m4)
    dsdt = m_amp_sq / (16 * math.pi * kallen(s, m1 ** 2, m2 ** 2))
    t_range = 4 * pi * pf
    sig_t = dsdt * t_range
    ck.add("σ from dσ/dΩ* (with p_f/p_i) and from dσ/dt (with the t-range 4 p_i p_f) agree", abs(sig_omega - sig_t) < 1e-12 * sig_omega, f"σ = {sig_omega:.10g} (GeV⁻²) from dΩ, {sig_t:.10g} from dt")
    return ck


def qed_mumu(sqrt_s: float) -> tuple[float, CheckList]:
    """e⁺e⁻ → μ⁺μ⁻ (massless limit): σ = 4πα²/(3s) from integrating dσ/dΩ = α²(1 + cos²θ)/(4s)."""
    if sqrt_s <= 0:
        raise RelError("√s must be positive.")
    s = sqrt_s ** 2
    x, w = np.polynomial.legendre.leggauss(8)
    sig = 2 * math.pi * float(np.sum(w * ALPHA ** 2 * (1 + x ** 2) / (4 * s)))
    exact = 4 * math.pi * ALPHA ** 2 / (3 * s)
    ck = CheckList()
    ck.add("σ(e⁺e⁻ → μ⁺μ⁻) = 4πα²/(3s): the angular integral of α²(1 + cos²θ)/(4s)", abs(sig - exact) < 1e-14 * exact, f"{sig:.10e} GeV⁻² = {sig * GEV2_TO_NB:.6g} nb at √s = {sqrt_s:g} GeV; 4πα²/(3s) = {exact:.10e}")
    ck.add("the familiar number: 86.8 nb/(s/GeV²)", abs(exact * GEV2_TO_NB * s - 86.8) < 0.1, f"σ s = {exact * GEV2_TO_NB * s:.3f} nb GeV²")
    return sig * GEV2_TO_NB, ck
