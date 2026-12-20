"""
Electromagnetism, part 6: RADIATION BY ACCELERATED CHARGES AND MOTION IN FIELDS -- Streamlit-free, SI units.

THE FIELDS. For a point charge on a prescribed path r_q(t) the exact (Lienard-Wiechert) fields at x and time t are evaluated at the RETARDED time t_r, the root of
        t - t_r = |x - r_q(t_r)|/c   (found for every field point at once by bisection on a monotonic function, then polished: the root is unique because |v| < c),
        E = q/(4 pi eps0) [ (n - beta)(1 - beta^2)/(kappa^3 R^2) + n x ((n - beta) x beta_dot)/(c kappa^3 R) ]_ret,    B = n x E/c,    kappa = 1 - n.beta,
with n the unit vector from the retarded position to x and R its length. The first term is the velocity field (falls as 1/R^2), the second the radiation field (1/R).
Paths: an oscillating charge (a Hertzian dipole), a circular orbit (cyclotron / synchrotron radiation), uniform motion, or any x(t), y(t), z(t) you type (derivatives
are exact, from SymPy).

THE POWER, three ways that do not share their intermediate steps:
  * LARMOR / LIENARD: P = q^2 gamma^6 [a^2 - |v x a|^2/c^2]/(6 pi eps0 c^3) (the closed form; q^2 a^2/(6 pi eps0 c^3) for v << c), averaged over a period;
  * the angular distribution dP/dOmega = q^2 a^2 sin^2(theta)/(16 pi^2 eps0 c^3) of a slowly moving charge, integrated over the sphere with the sphere rule;
  * the NUMERICAL POYNTING FLUX: S = E x B/mu0 from the Lienard-Wiechert fields, integrated over a sphere of radius R >> wavelength with the sphere rule and averaged over
    one period of observer time. This is a statement about the actual fields, and it must equal the first two for ANY radius (energy is neither created nor lost in vacuum:
    the flux through R and through 2R is compared).
OTHER CHECKS: a charge in uniform motion must give the field of a charge contracted by Lorentz (Heaviside's formula) with B = v x E/c^2 and no radiation; an oscillating
dipole's mean power is p0^2 omega^4/(12 pi eps0 c^3); the pattern vanishes along the acceleration; for a circular orbit the relativistic power is q^2 gamma^4 a^2/(6 pi eps0 c^3).

MOTION IN FIELDS: the Boris integrator (a half electric kick, a magnetic rotation, a half kick; relativistic with momentum as the variable) checked against the gyroradius
gamma m v/(q B), the gyro-period 2 pi gamma m/(q B), conservation of |p| in a pure magnetic field (exactly, by construction of the rotation -- and verified), and the E x B drift
velocity E x B/B^2 for E perpendicular to B.
"""
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from math_rep.modules.cc_common import CrossCuttingError, parse_with
from math_rep.modules.em_common import C0, EPS0, K_E, MU0, CheckList, EMError, sphere_quadrature, unit_vector

BISECTIONS = 80


# ------------------------------------------------------------------------------------------ prescribed paths

@dataclass
class Trajectory:
    name: str
    q: float
    pos: Callable[[np.ndarray], np.ndarray]            # t (N,) -> (N, 3)
    vel: Callable[[np.ndarray], np.ndarray]
    acc: Callable[[np.ndarray], np.ndarray]
    period: float | None
    extent: float                                      # a bound on |r_q| over the times used
    max_beta: float
    description: str = ""

    def beta_check(self) -> None:
        if self.max_beta >= 1:
            raise EMError(f"The path reaches the speed of light (max v/c = {self.max_beta:.4g}); the fields would be singular.")


def oscillating_charge(q: float, amplitude: float, frequency: float, axis: tuple[float, float, float] = (0, 0, 1)) -> Trajectory:
    """r = A sin(ωt) ẑ: for A ω ≪ c a Hertzian dipole of moment p0 = q A."""
    if amplitude <= 0 or frequency <= 0:
        raise EMError("Use a positive amplitude and frequency.")
    w, ax = 2 * math.pi * frequency, unit_vector(np.asarray(axis, float))
    tr = Trajectory("oscillating charge", q, lambda t: amplitude * np.sin(w * t)[:, None] * ax, lambda t: amplitude * w * np.cos(w * t)[:, None] * ax,
                    lambda t: -amplitude * w * w * np.sin(w * t)[:, None] * ax, 1.0 / frequency, amplitude, amplitude * w / C0,
                    f"q = {q:g} C, amplitude {amplitude:g} m, f = {frequency:.4g} Hz (v_max/c = {amplitude * w / C0:.3g})")
    tr.beta_check()
    return tr


def circular_charge(q: float, radius: float, frequency: float) -> Trajectory:
    if radius <= 0 or frequency <= 0:
        raise EMError("Use a positive radius and frequency.")
    w = 2 * math.pi * frequency

    def pos(t: np.ndarray) -> np.ndarray:
        return radius * np.stack([np.cos(w * t), np.sin(w * t), np.zeros_like(t)], axis=1)

    def vel(t: np.ndarray) -> np.ndarray:
        return radius * w * np.stack([-np.sin(w * t), np.cos(w * t), np.zeros_like(t)], axis=1)

    def acc(t: np.ndarray) -> np.ndarray:
        return -radius * w * w * np.stack([np.cos(w * t), np.sin(w * t), np.zeros_like(t)], axis=1)

    tr = Trajectory("circular orbit", q, pos, vel, acc, 1.0 / frequency, radius, radius * w / C0, f"q = {q:g} C on a circle of radius {radius:g} m at {frequency:.4g} Hz (v/c = {radius * w / C0:.4g})")
    tr.beta_check()
    return tr


def uniform_charge(q: float, velocity: tuple[float, float, float], start: tuple[float, float, float] = (0, 0, 0)) -> Trajectory:
    v, r0 = np.asarray(velocity, float), np.asarray(start, float)
    beta = float(np.linalg.norm(v)) / C0
    tr = Trajectory("uniform motion", q, lambda t: r0[None, :] + t[:, None] * v[None, :], lambda t: np.broadcast_to(v, (len(t), 3)).copy(), lambda t: np.zeros((len(t), 3)), None,
                    float(np.linalg.norm(r0)) + float(np.linalg.norm(v)) * 1e-6, beta, f"q = {q:g} C moving at {beta:.4g} c")
    tr.beta_check()
    return tr


def custom_charge(q: float, x_text: str, y_text: str, z_text: str, params: dict[str, float], period: float | None, t_probe: float = 1e-8) -> Trajectory:
    """A path from three expressions in `t` (seconds) and named constants; velocity and acceleration are the exact derivatives."""
    syms = {n: sp.Symbol(n, real=True) for n in ["t", *params]}
    t = syms["t"]
    try:
        ex = [parse_with(s, syms).subs({syms[k]: v for k, v in params.items()}) for s in (x_text, y_text, z_text)]
    except CrossCuttingError as exc:
        raise EMError(str(exc)) from None
    fns = [sp.lambdify(t, e, "numpy") for e in ex]
    vfn = [sp.lambdify(t, sp.diff(e, t), "numpy") for e in ex]
    afn = [sp.lambdify(t, sp.diff(e, t, 2), "numpy") for e in ex]

    def ev(fs: list, tt: np.ndarray) -> np.ndarray:
        return np.stack([np.asarray(f(tt), float) * np.ones_like(tt) for f in fs], axis=1)

    span = period if period else t_probe
    ts = np.linspace(0, span, 400)
    vmax = float(np.max(np.linalg.norm(ev(vfn, ts), axis=1))) / C0
    extent = float(np.max(np.linalg.norm(ev(fns, ts), axis=1)))
    tr = Trajectory("typed path", q, lambda tt: ev(fns, tt), lambda tt: ev(vfn, tt), lambda tt: ev(afn, tt), period, extent, vmax, f"x = {x_text}, y = {y_text}, z = {z_text}; v_max/c = {vmax:.4g}")
    if not (np.all(np.isfinite(ev(fns, ts))) and np.all(np.isfinite(ev(afn, ts)))):
        raise EMError("The path or its derivatives are not finite over the sampled times.")
    tr.beta_check()
    return tr


# ------------------------------------------------------------------------------------------ Lienard-Wiechert fields

def retarded_time(traj: Trajectory, x: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """t_r for each field point x (N, 3) at observer time t (scalar or (N,)): the root of t − t_r − |x − r(t_r)|/c, by bisection (the function is strictly decreasing)."""
    x = np.atleast_2d(np.asarray(x, float))
    t = np.broadcast_to(np.asarray(t, float), (len(x),)).copy()
    span = (np.linalg.norm(x, axis=1) + traj.extent) / C0 / max(1e-3, 1 - traj.max_beta) + 1e-18
    lo = t - span

    def f(tr: np.ndarray) -> np.ndarray:
        return t - tr - np.linalg.norm(x - traj.pos(tr), axis=1) / C0

    for _ in range(40):
        bad = f(lo) < 0
        if not bad.any():
            break
        lo = np.where(bad, lo - span, lo)
    hi = t.copy()
    for _ in range(BISECTIONS):
        mid = 0.5 * (lo + hi)
        pos = f(mid) > 0
        lo, hi = np.where(pos, mid, lo), np.where(pos, hi, mid)
    return 0.5 * (lo + hi)


def lw_fields(traj: Trajectory, x: np.ndarray, t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(E, B, t_r) at the points x and time t."""
    x = np.atleast_2d(np.asarray(x, float))
    tr = retarded_time(traj, x, t)
    r, v, a = traj.pos(tr), traj.vel(tr), traj.acc(tr)
    d = x - r
    rr = np.linalg.norm(d, axis=1)
    n = d / rr[:, None]
    beta, bdot = v / C0, a / C0
    kappa = 1 - np.sum(n * beta, axis=1)
    nb = n - beta
    vel_term = nb * (1 - np.sum(beta * beta, axis=1))[:, None] / (kappa ** 3 * rr ** 2)[:, None]
    rad_term = np.cross(n, np.cross(nb, bdot)) / (C0 * (kappa ** 3 * rr)[:, None])
    e = traj.q / (4 * math.pi * EPS0) * (vel_term + rad_term)
    b = np.cross(n, e) / C0
    return e, b, tr


def lienard_power(q: float, v: np.ndarray, a: np.ndarray) -> np.ndarray:
    """P = q² γ⁶ [a² − |v × a|²/c²]/(6π ε0 c³), per row (the power emitted, per unit time of the EMITTER)."""
    v, a = np.atleast_2d(v), np.atleast_2d(a)
    b2 = np.sum(v * v, axis=1) / C0 ** 2
    g6 = (1 - b2) ** -3
    return q ** 2 * g6 * (np.sum(a * a, axis=1) - np.sum(np.cross(v, a) ** 2, axis=1) / C0 ** 2) / (6 * math.pi * EPS0 * C0 ** 3)


def larmor_power(q: float, a: float) -> float:
    return q * q * a * a / (6 * math.pi * EPS0 * C0 ** 3)


def mean_lienard_power(traj: Trajectory, samples: int = 400) -> float:
    if traj.period is None:
        raise EMError("A mean over a period needs a periodic path.")
    t = np.arange(samples) * (traj.period / samples)
    return float(np.mean(lienard_power(traj.q, traj.vel(t), traj.acc(t))))


@dataclass
class FluxResult:
    radius: float
    mean_power: float
    pattern: np.ndarray                      # (N,) mean dP/dΩ at the sphere points
    normals: np.ndarray
    weights: np.ndarray
    power_vs_time: np.ndarray
    times: np.ndarray


def mean_flux(traj: Trajectory, radius: float, n_theta: int = 14, n_time: int = 24, centre: np.ndarray | None = None) -> FluxResult:
    """The Poynting flux of the exact fields through a sphere of the given radius, averaged over one period of observer time."""
    if traj.period is None:
        raise EMError("The mean flux needs a periodic path.")
    c0 = np.zeros(3) if centre is None else np.asarray(centre, float)
    normals, w = sphere_quadrature(n_theta)
    pts = c0[None, :] + radius * normals
    times = np.arange(n_time) * (traj.period / n_time) + 3 * radius / C0
    flux_t = np.zeros((n_time, len(pts)))
    for k, tk in enumerate(times):
        e, b, _ = lw_fields(traj, pts, tk)
        flux_t[k] = np.sum(np.cross(e, b) / MU0 * normals, axis=1) * radius ** 2
    power_t = flux_t @ w
    return FluxResult(radius, float(power_t.mean()), flux_t.mean(axis=0), normals, w, power_t, times)


def check_radiation(traj: Trajectory, wavelength_factor: float = 60.0) -> tuple[CheckList, FluxResult, FluxResult]:
    """The mean radiated power: the Poynting flux of the exact fields (two radii) against the Lienard closed form."""
    ck = CheckList()
    if traj.period is None:
        raise EMError("Use a periodic path.")
    lam = C0 * traj.period
    r1 = max(wavelength_factor * lam, 20 * traj.extent)
    f1 = mean_flux(traj, r1)
    f2 = mean_flux(traj, 2 * r1)
    p_ref = mean_lienard_power(traj)
    ck.add("mean Poynting flux through a large sphere equals the Liénard power q²γ⁶[a² − |v×a|²/c²]/(6π ε0 c³)", abs(f1.mean_power - p_ref) <= 5e-3 * abs(p_ref),
           f"flux {f1.mean_power:.6e} W at R = {r1:.4g} m, Liénard {p_ref:.6e} W (difference {abs(f1.mean_power / p_ref - 1):.1e})")
    ck.add("energy conservation in vacuum: the mean flux through R and through 2R is the same", abs(f1.mean_power - f2.mean_power) <= 2e-3 * abs(p_ref), f"{f1.mean_power:.6e} W against {f2.mean_power:.6e} W")
    ck.add("the instantaneous flux is positive almost everywhere (radiation carries energy outward)", float(np.min(f1.power_vs_time)) > -0.02 * float(np.max(np.abs(f1.power_vs_time))), f"smallest instantaneous power {np.min(f1.power_vs_time):.3e} W, mean {f1.mean_power:.3e} W")
    if traj.name == "oscillating charge" and traj.max_beta < 0.01:
        a0 = traj.extent * (2 * math.pi / traj.period) ** 2
        p0 = traj.q * traj.extent
        w = 2 * math.pi / traj.period
        want = p0 ** 2 * w ** 4 / (12 * math.pi * EPS0 * C0 ** 3)
        ck.add("the oscillating dipole radiates ⟨P⟩ = p0² ω⁴/(12π ε0 c³) (Larmor, time-averaged)", abs(f1.mean_power - want) <= 5e-3 * want, f"flux {f1.mean_power:.6e} W, formula {want:.6e} W (a_max = {a0:.4g} m/s²)")
        theta = np.arccos(np.clip(f1.normals[:, 2], -1, 1))
        pat = q_pattern(traj.q, a0, theta)
        err = float(np.max(np.abs(f1.pattern - pat * 0.5)) / np.max(pat * 0.5))
        ck.add("the pattern is dP/dΩ ∝ sin²θ with maximum q²a²/(16π²ε0c³) × ½ (time average of cos²)", err < 5e-3, f"largest deviation {err:.1e} of the maximum")
        zi = int(np.argmax(np.abs(f1.normals[:, 2])))
        ck.add("no power along the axis of oscillation", abs(f1.pattern[zi]) <= 0.05 * float(np.max(f1.pattern)), f"dP/dΩ along the axis is {f1.pattern[zi] / np.max(f1.pattern):.2e} of the maximum (nearest quadrature direction θ = {math.degrees(theta[zi]):.1f}°)")
    if traj.name == "circular orbit":
        g = 1 / math.sqrt(1 - traj.max_beta ** 2)
        a = (traj.max_beta * C0) ** 2 / traj.extent
        want = traj.q ** 2 * g ** 4 * a ** 2 / (6 * math.pi * EPS0 * C0 ** 3)
        ck.add("circular motion: P = q² γ⁴ a²/(6π ε0 c³)", abs(f1.mean_power - want) <= 5e-3 * want, f"flux {f1.mean_power:.6e} W, formula {want:.6e} W (γ = {g:.4g})")
    return ck, f1, f2


def q_pattern(q: float, a: float, theta: np.ndarray) -> np.ndarray:
    """dP/dΩ = q² a² sin²θ/(16π² ε0 c³) for a slowly moving charge with acceleration a (instantaneous, peak)."""
    return q * q * a * a * np.sin(theta) ** 2 / (16 * math.pi ** 2 * EPS0 * C0 ** 3)


def check_larmor_integral(q: float = 1e-9, a: float = 1e12) -> CheckList:
    """∮ dP/dΩ dΩ over the sphere (the sphere rule) equals the Larmor power q²a²/(6π ε0 c³)."""
    ck = CheckList()
    normals, w = sphere_quadrature(24)
    theta = np.arccos(np.clip(normals[:, 2], -1, 1))
    total = float(np.sum(w * q_pattern(q, a, theta)))
    ck.add("the angular integral of q²a² sin²θ/(16π²ε0c³) is the Larmor power q²a²/(6π ε0 c³)", abs(total - larmor_power(q, a)) <= 1e-12 * larmor_power(q, a), f"{total:.8e} W against {larmor_power(q, a):.8e} W")
    return ck


def check_uniform_motion(q: float = 1e-9, beta: float = 0.8, seed: int = 11) -> CheckList:
    """A charge in uniform motion: the Lienard-Wiechert fields against Heaviside's contracted Coulomb field, B = v × E/c², and zero radiation."""
    ck = CheckList()
    v = np.array([beta * C0, 0.0, 0.0])
    traj = uniform_charge(q, tuple(v))
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(12, 3)) * 2.0 + np.array([[0.5, 0, 0]])
    t = 1e-8
    e, b, tr = lw_fields(traj, x, t)
    present = traj.pos(np.array([t]))[0]
    rp = x - present[None, :]
    rmag = np.linalg.norm(rp, axis=1)
    sin2 = 1 - (rp @ (v / np.linalg.norm(v))) ** 2 / rmag ** 2
    e_h = q / (4 * math.pi * EPS0) * (1 - beta ** 2) * rp / (rmag ** 3 * (1 - beta ** 2 * sin2) ** 1.5)[:, None]
    err = float(np.max(np.linalg.norm(e - e_h, axis=1) / np.linalg.norm(e_h, axis=1)))
    ck.add("E equals Heaviside's field (1 − β²) R_present/(R³ (1 − β² sin²ψ)^(3/2)) k q", err < 1e-9, f"largest relative difference {err:.2e} at 12 points (β = {beta:g})")
    errb = float(np.max(np.linalg.norm(b - np.cross(v[None, :], e_h) / C0 ** 2, axis=1) / np.linalg.norm(b, axis=1)))
    ck.add("B = v × E/c²", errb < 1e-9, f"largest relative difference {errb:.2e}")
    ck.add("no radiation field: the acceleration term vanishes (E is along the line to the PRESENT position)", float(np.max(np.linalg.norm(np.cross(e, rp), axis=1) / (np.linalg.norm(e, axis=1) * rmag))) < 1e-9, "E ∥ R_present at every point")
    # β → 0: the Coulomb field of a charge at rest
    slow = uniform_charge(q, (1.0, 0, 0))
    e0, _, _ = lw_fields(slow, x, 0.0)
    from math_rep.modules import em_statics as es
    ref = es.point_field(q, (1.0 * 0.0, 0, 0), x)
    ck.add("for v → 0 the field is Coulomb's", float(np.max(np.linalg.norm(e0 - ref, axis=1) / np.linalg.norm(ref, axis=1))) < 1e-7, "relative difference below 1e-7 at v = 1 m/s")
    return ck


# ------------------------------------------------------------------------------------------ motion in fields: the Boris integrator

@dataclass
class BorisRun:
    t: np.ndarray
    r: np.ndarray
    p: np.ndarray                             # momentum (kg m/s)
    v: np.ndarray
    gamma: np.ndarray
    kinetic: np.ndarray
    checks: CheckList = field(default_factory=CheckList)


def boris(q: float, m: float, e: np.ndarray, b: np.ndarray, v0: np.ndarray, r0: np.ndarray, dt: float, steps: int, relativistic: bool = True) -> BorisRun:
    """Constant uniform E and B. Momentum p = γ m v is advanced by half an electric kick, a magnetic rotation (tan(θ/2) = q B dt/(2 γ m)), half a kick."""
    e, b = np.asarray(e, float), np.asarray(b, float)
    if steps < 2 or steps > 2_000_000 or dt <= 0 or m <= 0:
        raise EMError("Check the time step, the number of steps (≤ 2,000,000) and the mass.")
    v0 = np.asarray(v0, float)
    if np.linalg.norm(v0) >= C0:
        raise EMError("The initial speed must be below c.")
    g0 = 1 / math.sqrt(1 - float(v0 @ v0) / C0 ** 2) if relativistic else 1.0
    p = g0 * m * v0
    r = np.asarray(r0, float).copy()
    ts = np.arange(steps + 1) * dt
    rs, ps = np.zeros((steps + 1, 3)), np.zeros((steps + 1, 3))
    rs[0], ps[0] = r, p
    # velocity is staggered by half a step in leapfrog; start by pushing r with v0 over half a step so that r and p are both at integer times -- here we simply use the standard
    # scheme with p at half steps and r at integer steps, then report p at the half step
    gam0 = g0 if relativistic else 1.0
    t0 = q * (-0.5 * dt) / (2 * gam0 * m) * b                     # p at −dt/2: the magnetic rotation run backwards for half a step (it keeps |p|), minus half an electric kick
    p_half = p + np.cross(p + np.cross(p, t0), 2 * t0 / (1 + float(t0 @ t0))) - 0.5 * dt * q * e
    for k in range(steps):
        pm = p_half + 0.5 * dt * q * e
        gam = math.sqrt(1 + float(pm @ pm) / (m * C0) ** 2) if relativistic else 1.0
        t_vec = q * dt / (2 * gam * m) * b
        s_vec = 2 * t_vec / (1 + float(t_vec @ t_vec))
        pp = pm + np.cross(pm, t_vec)
        pplus = pm + np.cross(pp, s_vec)
        p_half = pplus + 0.5 * dt * q * e
        gam_new = math.sqrt(1 + float(p_half @ p_half) / (m * C0) ** 2) if relativistic else 1.0
        r = r + dt * p_half / (gam_new * m)
        rs[k + 1], ps[k + 1] = r, p_half
    gam_all = np.sqrt(1 + np.sum(ps * ps, axis=1) / (m * C0) ** 2) if relativistic else np.ones(steps + 1)
    vel = ps / (gam_all * m)[:, None]
    kin = (gam_all - 1) * m * C0 ** 2 if relativistic else 0.5 * m * np.sum(vel * vel, axis=1)
    return BorisRun(ts, rs, ps, vel, gam_all, kin)


def check_gyration(q: float = -1.602176634e-19, m: float = 9.1093837e-31, b_t: float = 1e-3, speed_fraction: float = 0.3, relativistic: bool = True, steps_per_orbit: int = 200, orbits: int = 12) -> tuple[BorisRun, CheckList]:
    """A charge in a uniform B: |p| is conserved, the radius is γ m v/(|q| B), the period 2π γ m/(|q| B)."""
    if abs(q) == 0 or b_t <= 0 or not 0 < speed_fraction < 1:
        raise EMError("Use a nonzero charge, B > 0 and a speed between 0 and c.")
    v = speed_fraction * C0
    g = 1 / math.sqrt(1 - speed_fraction ** 2) if relativistic else 1.0
    period = 2 * math.pi * g * m / (abs(q) * b_t)
    radius = g * m * v / (abs(q) * b_t)
    dt = period / steps_per_orbit
    b = np.array([0.0, 0.0, b_t])
    sgn = -1.0 if q > 0 else 1.0                                         # the sense of rotation: a positive charge circulates clockwise seen from +B
    r0 = np.array([0.0, sgn * radius * 0, 0.0])
    run = boris(q, m, np.zeros(3), b, np.array([v, 0.0, 0.0]), r0, dt, steps_per_orbit * orbits, relativistic)
    ck = run.checks
    pn = np.linalg.norm(run.p, axis=1)
    ck.add("|p| is conserved in a pure magnetic field (the rotation preserves it exactly)", float(np.ptp(pn) / pn[0]) < 1e-12, f"relative variation over {orbits} orbits: {np.ptp(pn) / pn[0]:.1e}")
    # radius from the x-y positions: fit a circle
    xy = run.r[:, :2]
    a_mat = np.c_[2 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(a_mat, np.sum(xy * xy, axis=1), rcond=None)[0]
    rad_fit = math.sqrt(float(sol[2] + sol[0] ** 2 + sol[1] ** 2))
    ck.add("the orbit is a circle of radius γ m v/(|q| B)", abs(rad_fit / radius - 1) < 5e-3, f"fitted radius {rad_fit:.6e} m, formula {radius:.6e} m")
    ang = np.unwrap(np.arctan2(xy[:, 1] - sol[1], xy[:, 0] - sol[0]))
    omega = abs(float((ang[-1] - ang[0]) / run.t[-1]))
    ck.add("the angular frequency is |q| B/(γ m) (the cyclotron frequency, reduced by γ)", abs(omega / (2 * math.pi / period) - 1) < 5e-3, f"measured {omega:.6e} rad/s, formula {2 * math.pi / period:.6e} rad/s")
    ck.add("the sense of rotation: a positive charge circulates clockwise about B (right-handed about −B)", float(np.sign(ang[-1] - ang[0])) == (-1.0 if q > 0 else 1.0), f"total angle swept {ang[-1] - ang[0]:+.4f} rad")
    return run, ck


def check_exb_drift(q: float = 1.602176634e-19, m: float = 1.67262192e-27, e_vm: float = 100.0, b_t: float = 0.01, orbits: int = 20) -> tuple[BorisRun, CheckList]:
    """E ⟂ B: the guiding centre drifts at E × B/B² whatever the charge and mass."""
    w = abs(q) * b_t / m
    dt = 2 * math.pi / w / 200
    e, b = np.array([e_vm, 0.0, 0.0]), np.array([0.0, 0.0, b_t])
    run = boris(q, m, e, b, np.array([0.0, 0.0, 0.0]), np.zeros(3), dt, 200 * orbits, relativistic=False)
    ck = run.checks
    drift = np.cross(e, b) / b_t ** 2
    meas = (run.r[-1] - run.r[0]) / run.t[-1]
    ck.add("the guiding centre drifts with the velocity E × B/B² (independent of q and m)", float(np.linalg.norm(meas - drift) / np.linalg.norm(drift)) < 1e-2, f"measured {np.array2string(meas, precision=4)} m/s, E×B/B² = {np.array2string(drift, precision=4)} m/s")
    ck.add("the drift speed is E/B", abs(float(np.linalg.norm(drift)) - e_vm / b_t) < 1e-9 * e_vm / b_t, f"E/B = {e_vm / b_t:.4g} m/s")
    return run, ck


def cyclotron_power(q: float, m: float, b_t: float, speed_fraction: float) -> float:
    """P = q⁴ γ² β² B² c²/(6π ε0 m² c³) ... in SI: q⁴ B² γ² v²/(6π ε0 m² c³)."""
    g = 1 / math.sqrt(1 - speed_fraction ** 2)
    v = speed_fraction * C0
    return q ** 4 * b_t ** 2 * g ** 2 * v ** 2 / (6 * math.pi * EPS0 * m ** 2 * C0 ** 3)


__all__ = ["Trajectory", "oscillating_charge", "circular_charge", "uniform_charge", "custom_charge", "lw_fields", "retarded_time", "mean_flux", "check_radiation", "check_larmor_integral",
           "check_uniform_motion", "boris", "check_gyration", "check_exb_drift", "lienard_power", "larmor_power", "mean_lienard_power", "cyclotron_power", "q_pattern", "K_E"]
