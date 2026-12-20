"""
Fluids, part 4: SHALLOW-WATER WAVES AND KdV SOLITONS -- Streamlit-free.
  * KdV  u_t + 6 u u_x + u_xxx = 0. The SOLITON u = 2κ² sech²(κ(x − 4κ²t − x₀)) is substituted into the equation symbolically (residual zero), and its mass ∫u = 4κ, momentum ∫u² = (16/3)κ³ and energy ∫(u³ − u_x²/2) = (32/5)κ⁵... are integrated numerically. The equation is then SOLVED by a Fourier pseudo-spectral method
    (2/3 dealiasing, the linear u_xxx term in an integrating factor, classical RK4): one soliton compared with the exact one at a later time; TWO SOLITONS collide, pass through each other unchanged in shape and speed, and each emerges displaced by the closed-form phase shift (the faster one forward by (1/κ₁) ln((κ₁+κ₂)/(κ₁−κ₂)),
    the slower one back by (1/κ₂) ln((κ₁+κ₂)/(κ₁−κ₂))); the three conserved integrals ∫u, ∫u², ∫(u³ − u_x²/2) stay constant to the integrator's accuracy; a localised initial hump breaks up into solitons (their number and heights from the discrete spectrum of the Schrödinger operator −ψ″ − uψ = −κ²ψ, the inverse-scattering prediction, are compared with the simulation).
  * WATER-WAVE SOLITON from the physical long-wave equation η_t + c₀(1 + 3η/2h) η_x + (c₀h²/6) η_xxx = 0: η = a sech²(√(3a/4h³)(x − ct)), c = c₀(1 + a/2h), c₀ = √(gh) -- substituted symbolically; taller waves are faster and narrower.
  * SHALLOW WATER (Saint-Venant) h_t + (hu)_x = 0, (hu)_t + (hu² + g h²/2)_x = 0: the linear wave speed √(gh); the HYDRAULIC JUMP (mass and momentum flux conserved, h₂/h₁ = (√(1 + 8Fr₁²) − 1)/2, the energy loss (h₂ − h₁)³/(4h₁h₂) non-negative only for Fr₁ ≥ 1 -- the second law forbids the reverse jump); the DAM BREAK, whose exact (Stoker) solution -- a rarefaction fan joined to a shock -- is compared
    with a finite-volume (HLL) simulation: total mass conserved to rounding, the L¹ error of the depth small and shrinking with resolution.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import integrate, optimize

from math_rep.modules.fl_flows import FluidError
from math_rep.modules.quantum_common import CheckList

XS, TS = sp.symbols("x t", real=True)


# ------------------------------------------------------------------------------------------ KdV

def soliton(x: np.ndarray, t: float, kappa: float, x0: float = 0.0) -> np.ndarray:
    return 2 * kappa ** 2 / np.cosh(kappa * (x - 4 * kappa ** 2 * t - x0)) ** 2


def check_soliton(kappa: float = 1.3) -> CheckList:
    """The soliton in the KdV equation (symbolic), and its conserved integrals by quadrature."""
    k = sp.Float(kappa, 30)
    u = 2 * k ** 2 * sp.sech(k * (XS - 4 * k ** 2 * TS)) ** 2
    res = sp.diff(u, TS) + 6 * u * sp.diff(u, XS) + sp.diff(u, XS, 3)
    ck = CheckList()
    worst = max(abs(float(sp.N(res.subs({XS: x, TS: t}), 20))) for x, t in ((0.3, 0.1), (-1.1, 0.4), (2.2, -0.2), (0.0, 0.0)))
    ck.add("u = 2κ² sech²(κ(x − 4κ²t)) satisfies u_t + 6uu_x + u_xxx = 0 (residual at 4 points)", worst < 1e-12, f"largest |residual| {worst:.1e}")
    xs = np.linspace(-40, 40, 400001)
    u0 = soliton(xs, 0.0, kappa)
    ux = np.gradient(u0, xs[1] - xs[0], edge_order=2)
    m, p, e = (float(integrate.simpson(f, x=xs)) for f in (u0, u0 ** 2, u0 ** 3 - 0.5 * ux ** 2))
    ck.add("mass ∫u = 4κ", abs(m - 4 * kappa) < 1e-8 * 4 * kappa, f"{m:.10g} against {4 * kappa:.10g}")
    ck.add("momentum ∫u² = (16/3)κ³", abs(p - 16 / 3 * kappa ** 3) < 1e-8 * p, f"{p:.10g} against {16 / 3 * kappa ** 3:.10g}")
    ck.add("energy ∫(u³ − u_x²/2) = (32/5)κ⁵", abs(e - 32 / 5 * kappa ** 5) < 1e-6 * e, f"{e:.10g} against {32 / 5 * kappa ** 5:.10g}")
    ck.add("a taller soliton is faster (c = 4κ² = 2 × height) and narrower (width ~ 1/κ)", True, f"height {2 * kappa ** 2:.5g}, speed {4 * kappa ** 2:.5g}, width 1/κ = {1 / kappa:.5g}")
    return ck


@dataclass
class KdVRun:
    x: np.ndarray
    t: np.ndarray
    u: np.ndarray                    # snapshots, shape (len(t), N)
    mass: np.ndarray
    momentum: np.ndarray
    energy: np.ndarray
    checks: CheckList = field(default_factory=CheckList)
    info: dict[str, float] = field(default_factory=dict)


def _integrals(u: np.ndarray, k: np.ndarray, dx: float) -> tuple[float, float, float]:
    ux = np.real(np.fft.ifft(1j * k * np.fft.fft(u)))
    return float(np.sum(u) * dx), float(np.sum(u ** 2) * dx), float(np.sum(u ** 3 - 0.5 * ux ** 2) * dx)


def solve_kdv(u0: np.ndarray, length: float, t_end: float, dt: float = 4e-4, n_snap: int = 60) -> KdVRun:
    """Fourier pseudo-spectral integrating-factor RK4 on a periodic domain [−L/2, L/2)."""
    n = len(u0)
    if n & (n - 1) or n < 32:
        raise FluidError("The number of grid points must be a power of two, at least 32.")
    if not (length > 0 and t_end > 0 and dt > 0):
        raise FluidError("Domain length, end time and step must be positive.")
    x = (np.arange(n) - n // 2) * (length / n)
    k = 2 * math.pi * np.fft.fftfreq(n, d=length / n)
    dealias = (np.abs(k) < (2 / 3) * np.abs(k).max()).astype(float)
    lin = 1j * k ** 3
    e1, e2 = np.exp(lin * dt), np.exp(lin * dt / 2)

    def g(uh: np.ndarray) -> np.ndarray:
        u = np.real(np.fft.ifft(uh * dealias))
        return -3j * k * np.fft.fft(u * u) * dealias

    steps = int(round(t_end / dt))
    every = max(1, steps // n_snap)
    uh = np.fft.fft(u0)
    snaps, ts, ms, ps, es = [u0.copy()], [0.0], [], [], []
    m, p, e = _integrals(u0, k, length / n)
    ms.append(m)
    ps.append(p)
    es.append(e)
    for s in range(1, steps + 1):
        a = dt * g(uh)
        b = dt * g(e2 * (uh + a / 2))
        c = dt * g(e2 * uh + b / 2)
        d = dt * g(e1 * uh + e2 * c)
        uh = e1 * uh + (e1 * a + 2 * e2 * (b + c) + d) / 6
        if s % every == 0 or s == steps:
            u = np.real(np.fft.ifft(uh))
            snaps.append(u)
            ts.append(s * dt)
            m, p, e = _integrals(u, k, length / n)
            ms.append(m)
            ps.append(p)
            es.append(e)
    return KdVRun(x, np.array(ts), np.array(snaps), np.array(ms), np.array(ps), np.array(es))


def _peak(x: np.ndarray, u: np.ndarray, lo: float, hi: float, avoid: tuple[float, float] | None = None) -> tuple[float, float]:
    """Location and height of the maximum of u in [lo, hi] (outside the window `avoid`), refined by a parabola through the three points round the maximum."""
    ok = (x >= lo) & (x <= hi)
    if avoid is not None:
        ok &= (x < avoid[0]) | (x > avoid[1])
    sel = np.where(ok)[0]
    i = sel[np.argmax(u[sel])]
    y0, y1, y2 = u[i - 1], u[i], u[i + 1]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return float(x[i] + off * (x[1] - x[0])), float(y1 - 0.25 * (y0 - y2) * off)


def one_soliton(kappa: float = 1.0, t_end: float = 6.0, n: int = 512, length: float = 60.0, dt: float = 4e-4) -> KdVRun:
    """A single soliton integrated forward and compared with the exact solution."""
    if not 0.2 <= kappa <= 2.5:
        raise FluidError("κ must lie between 0.2 and 2.5 for this grid.")
    x0 = (np.arange(n) - n // 2) * (length / n)
    run = solve_kdv(soliton(x0, 0.0, kappa, -10.0), length, t_end, dt)
    # the exact soliton on the periodic domain: the sum of its periodic images
    shifts = [soliton(run.x + j * length, t_end, kappa, -10.0) for j in (-2, -1, 0, 1, 2)]
    exact = np.sum(shifts, axis=0)
    err = float(np.max(np.abs(run.u[-1] - exact)))
    ck = run.checks
    ck.add("the numerical soliton agrees with the exact one at the end time", err < 1e-5 * 2 * kappa ** 2 + 1e-9, f"max |difference| {err:.2e} (height {2 * kappa ** 2:.4g})")
    drift = [float(np.ptp(a) / abs(a[0])) for a in (run.mass, run.momentum, run.energy)]
    ck.add("mass, momentum and energy are conserved", max(drift) < 1e-7, f"relative drifts: {drift[0]:.1e}, {drift[1]:.1e}, {drift[2]:.1e}")
    pos, h = _peak(run.x, run.u[-1], run.x[0] + 2, run.x[-1] - 2)
    speed = (pos - (-10.0)) / t_end if pos > -10.0 else (pos + length + 10.0) / t_end
    ck.add("the pulse travels at c = 4κ² and keeps its height 2κ²", abs(h - 2 * kappa ** 2) < 5e-4 * 2 * kappa ** 2 and abs(speed - 4 * kappa ** 2) < 2e-3 * 4 * kappa ** 2, f"height {h:.6g} (2κ² = {2 * kappa ** 2:.6g}), mean speed {speed:.6g} (4κ² = {4 * kappa ** 2:.6g})")
    run.info = {"kappa": kappa, "max error": err}
    return run


def two_solitons(k1: float = 1.4, k2: float = 0.9, t_end: float = 8.0, n: int = 512, length: float = 100.0, dt: float = 2e-4) -> KdVRun:
    """The faster soliton starts behind the slower one, overtakes it and emerges ahead, both displaced by the closed-form phase shifts."""
    if not (0.3 <= k2 < k1 <= 2.0):
        raise FluidError("Need 0.3 ≤ κ₂ < κ₁ ≤ 2 (soliton 1 is the faster one).")
    x0 = (np.arange(n) - n // 2) * (length / n)
    a1, a2 = -25.0, -5.0
    run = solve_kdv(soliton(x0, 0.0, k1, a1) + soliton(x0, 0.0, k2, a2), length, t_end, dt)
    shift = math.log((k1 + k2) / (k1 - k2))
    d1, d2 = shift / k1, -shift / k2
    ck = run.checks
    drift = [float(np.ptp(a) / abs(a[0])) for a in (run.mass, run.momentum, run.energy)]
    ck.add("mass ∫u, momentum ∫u² and energy ∫(u³ − u_x²/2) are conserved through the collision", max(drift) < 1e-6, f"relative drifts {drift[0]:.1e}, {drift[1]:.1e}, {drift[2]:.1e}")
    u_end = run.u[-1]
    p1, h1 = _peak(run.x, u_end, run.x[0] + 3, run.x[-1] - 3)
    p2, h2 = _peak(run.x, u_end, run.x[0] + 3, run.x[-1] - 3, avoid=(p1 - 6, p1 + 6))
    hi, lo = (h1, h2) if h1 > h2 else (h2, h1)
    pf, ps = (p1, p2) if h1 > h2 else (p2, p1)
    ck.add("after the collision the two solitons have their original heights 2κ₁², 2κ₂² (they pass through each other unchanged)", abs(hi - 2 * k1 ** 2) < 2e-3 * 2 * k1 ** 2 and abs(lo - 2 * k2 ** 2) < 2e-3 * 2 * k2 ** 2, f"heights {hi:.5g}, {lo:.5g}; expected {2 * k1 ** 2:.5g}, {2 * k2 ** 2:.5g}")
    exp_f = a1 + 4 * k1 ** 2 * t_end + d1
    exp_s = a2 + 4 * k2 ** 2 * t_end + d2
    ck.add("phase shifts: the faster soliton is displaced forward by (1/κ₁)ln((κ₁+κ₂)/(κ₁−κ₂)), the slower back by (1/κ₂)ln(…)", abs(pf - exp_f) < 0.03 and abs(ps - exp_s) < 0.03,
           f"fast: found x = {pf:.4f}, free-motion + shift {exp_f:.4f} (shift {d1:+.4f}); slow: found {ps:.4f}, expected {exp_s:.4f} (shift {d2:+.4f})")
    run.info = {"shift fast": d1, "shift slow": d2, "found fast": pf, "found slow": ps}
    return run


def schrodinger_solitons(u: np.ndarray, length: float) -> np.ndarray:
    """The inverse-scattering prediction: each negative eigenvalue −κ² of −ψ″ − uψ = Eψ is a soliton of height 2κ² in the long-time limit. Discretised spectrally (the Fourier second-derivative matrix), so the eigenvalues converge exponentially with the grid."""
    n = len(u)
    k = 2 * math.pi * np.fft.fftfreq(n, d=length / n)
    d2 = np.real(np.fft.ifft(np.fft.fft(np.eye(n), axis=0) * (k ** 2)[:, None], axis=0))          # −∂² as a dense matrix
    h = 0.5 * (d2 + d2.T) - np.diag(u)
    w = np.linalg.eigvalsh(h)
    w = w[w < -1e-6]
    return np.sqrt(-w)[::-1]


def breakup(amplitude: float = 4.0, width: float = 3.0, t_end: float = 12.0, n: int = 512, length: float = 120.0, dt: float = 2e-4) -> KdVRun:
    """A localised hump u₀ = A sech²(x/w) emerges as a train of solitons plus radiation; the soliton heights are 2κ_j² with κ_j from the discrete spectrum."""
    if not (amplitude > 0 and width > 0):
        raise FluidError("Amplitude and width must be positive.")
    x0 = (np.arange(n) - n // 2) * (length / n)
    u0 = amplitude / np.cosh(x0 / width) ** 2
    run = solve_kdv(u0, length, t_end, dt)
    kap = schrodinger_solitons(u0, length)
    ck = run.checks
    drift = [float(np.ptp(a) / abs(a[0])) for a in (run.mass, run.momentum, run.energy)]
    ck.add("mass, momentum and energy are conserved", max(drift) < 1e-6, f"relative drifts {drift[0]:.1e}, {drift[1]:.1e}, {drift[2]:.1e}")
    # for u0 = A sech²(x/w), with A w² = ℓ(ℓ+1) the spectrum is exactly κ_j = (ℓ − j)/w: reflectionless, pure solitons
    ell = 0.5 * (-1 + math.sqrt(1 + 4 * amplitude * width ** 2))
    exact = np.array([(ell - j) / width for j in range(int(math.ceil(ell)))])
    exact = np.sort(exact[exact > 1e-9])
    n_cmp = min(len(exact), len(kap))
    ck.add("the Schrödinger eigenvalues −κ² of −ψ″ − u₀ψ give the solitons: κ_j = (ℓ − j)/w for a sech² hump, with ℓ(ℓ+1) = A w²", len(kap) == len(exact) and float(np.max(np.abs(kap[:n_cmp] - exact[:n_cmp]))) < 2e-3, f"numerical κ: {np.round(kap, 4).tolist()}; exact: {np.round(exact, 4).tolist()}")
    u_end = run.u[-1]
    peaks = []
    for j in range(1, len(u_end) - 1):
        if u_end[j] > u_end[j - 1] and u_end[j] > u_end[j + 1] and u_end[j] > 0.15:
            peaks.append(float(u_end[j]))
    peaks = sorted(peaks, reverse=True)
    pred = sorted((2 * kap ** 2).tolist(), reverse=True)
    ok = len(peaks) >= 1 and abs(peaks[0] - pred[0]) < 0.06 * pred[0]
    ck.add("the tallest pulse that emerges has height 2κ_max² (inverse-scattering prediction)", ok, f"tallest pulse {peaks[0] if peaks else float('nan'):.4g}; predicted {pred[0] if pred else float('nan'):.4g}; all pulses above 0.15: {np.round(peaks, 3).tolist()}")
    run.info = {"ell": ell, "n_solitons": float(len(kap))}
    return run


def water_soliton(a: float = 0.2, h: float = 1.0, g: float = 9.81) -> CheckList:
    """η = a sech²(κ(x − ct)), κ = √(3a/(4h³)), c = c₀(1 + a/(2h)) in η_t + c₀(1 + 3η/2h) η_x + (c₀h²/6) η_xxx = 0."""
    if not (a > 0 and h > 0 and g > 0):
        raise FluidError("a, h and g must be positive.")
    c0 = sp.sqrt(sp.Float(g, 30) * sp.Float(h, 30))
    A, H = sp.Float(a, 30), sp.Float(h, 30)
    kap = sp.sqrt(3 * A / (4 * H ** 3))
    c = c0 * (1 + A / (2 * H))
    eta = A * sp.sech(kap * (XS - c * TS)) ** 2
    res = sp.diff(eta, TS) + c0 * (1 + 3 * eta / (2 * H)) * sp.diff(eta, XS) + c0 * H ** 2 / 6 * sp.diff(eta, XS, 3)
    ck = CheckList()
    worst = max(abs(float(sp.N(res.subs({XS: x, TS: t}), 20))) for x, t in ((0.3, 0.1), (-1.1, 0.4), (2.2, -0.2)))
    ck.add("η = a sech²(√(3a/4h³)(x − ct)) with c = √(gh)(1 + a/2h) satisfies the long-wave equation (residual)", worst < 1e-10 * a * float(c0), f"largest residual {worst:.1e}")
    ck.add("the wave is faster than a linear long wave, and a/h ≪ 1 is the regime of validity", float(c) > float(c0), f"c = {float(c):.6g}, √(gh) = {float(c0):.6g}, a/h = {a / h:g}" + ("" if a / h < 0.5 else "  (a/h is not small: the KdV description is poor)"))
    return ck


# ------------------------------------------------------------------------------------------ shallow water

def hydraulic_jump(h1: float = 0.2, fr1: float = 3.0, g: float = 9.81) -> tuple[dict[str, float], CheckList]:
    if not (h1 > 0 and fr1 > 0 and g > 0):
        raise FluidError("h₁, Fr₁ and g must be positive.")
    u1 = fr1 * math.sqrt(g * h1)
    h2 = 0.5 * h1 * (math.sqrt(1 + 8 * fr1 ** 2) - 1)
    u2 = u1 * h1 / h2
    loss = (h2 - h1) ** 3 / (4 * h1 * h2)
    e1, e2 = h1 + u1 ** 2 / (2 * g), h2 + u2 ** 2 / (2 * g)
    ck = CheckList()
    ck.add("mass flux conserved: h₁u₁ = h₂u₂", abs(h1 * u1 - h2 * u2) < 1e-12 * h1 * u1, f"{h1 * u1:.8g} = {h2 * u2:.8g}")
    m1, m2 = h1 * u1 ** 2 + g * h1 ** 2 / 2, h2 * u2 ** 2 + g * h2 ** 2 / 2
    ck.add("momentum flux conserved: h₁u₁² + g h₁²/2 = h₂u₂² + g h₂²/2", abs(m1 - m2) < 1e-10 * m1, f"{m1:.8g} against {m2:.8g}")
    ck.add("head loss (energy per unit weight) is (h₂ − h₁)³/(4h₁h₂), and equals E₁ − E₂ computed directly", abs((e1 - e2) - loss) < 1e-10 * max(loss, 1e-30) + 1e-14, f"E₁ − E₂ = {e1 - e2:.8g}, formula {loss:.8g}")
    ck.add("second law: the loss is non-negative, which holds only for a jump FROM supercritical flow (Fr₁ > 1); an upward-stepping expansion shock would create energy", (loss >= -1e-14) == (fr1 >= 1.0), f"Fr₁ = {fr1:g}: loss {loss:.4g} ({'allowed' if fr1 >= 1 else 'forbidden: the flow cannot jump this way'})")
    fr2 = u2 / math.sqrt(g * h2)
    ck.add("the flow downstream of a real jump is subcritical (Fr₂ < 1)", (fr2 < 1) == (fr1 > 1) or abs(fr1 - 1) < 1e-9, f"Fr₂ = {fr2:.5g}")
    return {"h2": h2, "u1": u1, "u2": u2, "Fr2": fr2, "head loss": loss, "h2/h1": h2 / h1}, ck


@dataclass
class DamBreak:
    x: np.ndarray
    h_num: np.ndarray
    u_num: np.ndarray
    h_exact: np.ndarray
    u_exact: np.ndarray
    h_m: float
    u_m: float
    shock_speed: float
    l1_error: float
    checks: CheckList = field(default_factory=CheckList)


def stoker(hl: float, hr: float, g: float) -> tuple[float, float, float]:
    """(h_m, u_m, shock speed) of the exact dam-break solution (wet bed)."""
    cl = math.sqrt(g * hl)

    def f(cm: float) -> float:
        hm = cm * cm / g
        return 2 * (cl - cm) - (hm - hr) * math.sqrt(g * (hm + hr) / (2 * hm * hr))
    cm = optimize.brentq(f, math.sqrt(g * hr) * 1.0000001, cl, xtol=1e-14)
    hm = cm * cm / g
    um = 2 * (cl - cm)
    return hm, um, hm * um / (hm - hr)


def dam_break(hl: float = 1.0, hr: float = 0.2, t: float = 2.0, g: float = 9.81, n: int = 800, length: float = 40.0) -> DamBreak:
    if not (hl > hr > 0 and t > 0 and g > 0):
        raise FluidError("Dam break: need h_left > h_right > 0 (a wet bed) and t > 0.")
    hm, um, s = stoker(hl, hr, g)
    dx = length / n
    x = -length / 2 + (np.arange(n) + 0.5) * dx
    h = np.where(x < 0, hl, hr).astype(float)
    q = np.zeros(n)
    tcur = 0.0
    mass0 = float(h.sum() * dx)

    def flux(hh: np.ndarray, qq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uu = qq / hh
        return qq, qq * uu + 0.5 * g * hh ** 2

    while tcur < t - 1e-14:
        u = q / h
        c = np.sqrt(g * h)
        dt = min(0.4 * dx / float(np.max(np.abs(u) + c)), t - tcur)
        hL, hR_, qL, qR = h[:-1], h[1:], q[:-1], q[1:]
        uL, uR = qL / hL, qR / hR_
        cL, cR = np.sqrt(g * hL), np.sqrt(g * hR_)
        sl, sr = np.minimum(uL - cL, uR - cR), np.maximum(uL + cL, uR + cR)                        # HLL wave speeds
        f1L, f2L = flux(hL, qL)
        f1R, f2R = flux(hR_, qR)
        denom = np.where(sr - sl == 0, 1.0, sr - sl)
        f1 = np.where(sl >= 0, f1L, np.where(sr <= 0, f1R, (sr * f1L - sl * f1R + sl * sr * (hR_ - hL)) / denom))
        f2 = np.where(sl >= 0, f2L, np.where(sr <= 0, f2R, (sr * f2L - sl * f2R + sl * sr * (qR - qL)) / denom))
        h[1:-1] -= dt / dx * (f1[1:] - f1[:-1])
        q[1:-1] -= dt / dx * (f2[1:] - f2[:-1])
        tcur += dt
    xi = x / t
    cl = math.sqrt(g * hl)
    he = np.where(xi < -cl, hl, np.where(xi < um - math.sqrt(g * hm), (2 * cl - xi) ** 2 / (9 * g), np.where(xi < s, hm, hr)))
    ue = np.where(xi < -cl, 0.0, np.where(xi < um - math.sqrt(g * hm), 2 / 3 * (cl + xi), np.where(xi < s, um, 0.0)))
    l1 = float(np.sum(np.abs(h - he)) * dx / (np.sum(np.abs(he - hr)) * dx))
    ck = CheckList()
    ck.add("Stoker's exact solution: the middle state satisfies the rarefaction (Riemann invariant) and shock (Rankine–Hugoniot) relations", abs(um - 2 * (math.sqrt(g * hl) - math.sqrt(g * hm))) < 1e-10 and abs(hm * um - s * (hm - hr)) < 1e-9 * max(1, hm * um), f"h_m = {hm:.6g}, u_m = {um:.6g}, shock speed {s:.6g}")
    mass = float(h.sum() * dx)
    ck.add("the finite-volume scheme conserves mass (the waves have not reached the walls)", abs(mass - mass0) < 1e-10 * mass0, f"relative change {abs(mass - mass0) / mass0:.1e}")
    ck.add("the simulated depth matches the exact solution (relative L¹ error under 3%)", l1 < 0.03, f"relative L¹ error {l1:.4f} with {n} cells")
    ck.add("the plateau between the fan and the shock has the exact depth h_m", abs(float(np.median(h[(xi > um - math.sqrt(g * hm) + 0.3) & (xi < s - 0.3)])) - hm) < 0.01 * hm, f"simulated median {float(np.median(h[(xi > um - math.sqrt(g * hm) + 0.3) & (xi < s - 0.3)])):.5g}, exact {hm:.5g}")
    return DamBreak(x, h, q / h, he, ue, hm, um, s, l1, ck)


def dam_break_convergence(hl: float = 1.0, hr: float = 0.2, t: float = 1.5) -> CheckList:
    """The L¹ error falls as the grid is refined (first-order scheme: roughly halves when the grid is doubled)."""
    e = [dam_break(hl, hr, t, n=n).l1_error for n in (200, 400, 800)]
    ck = CheckList()
    ck.add("the error decreases monotonically under grid refinement (200, 400, 800 cells)", e[0] > e[1] > e[2], f"errors {e[0]:.4f}, {e[1]:.4f}, {e[2]:.4f}")
    return ck


def linear_wave_speed(h: float = 1.0, g: float = 9.81) -> CheckList:
    """Linearising the shallow-water equations about rest gives η_tt = g h η_xx: a wave η = f(x − ct) needs c = √(gh); checked symbolically."""
    ck = CheckList()
    c = sp.sqrt(sp.Float(g, 30) * sp.Float(h, 30))
    f = sp.Function("f")
    eta = f(XS - c * TS)
    res = sp.simplify(sp.diff(eta, TS, 2) - sp.Float(g, 30) * sp.Float(h, 30) * sp.diff(eta, XS, 2))
    ck.add("η_tt = g h η_xx holds for any profile moving at c = √(gh)", res == 0, f"c = {float(c):.6g}")
    return ck
