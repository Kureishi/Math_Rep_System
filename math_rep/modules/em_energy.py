"""
Electromagnetism, part 5: ENERGY FLOW -- POYNTING'S THEOREM, FORCES AND MOMENTUM -- Streamlit-free, SI units.

POYNTING'S THEOREM: d/dt (u_field) + div S = - J.E,   u = (eps E^2 + B^2/mu)/2,   S = E x B/mu.
Three kinds of evidence, none of which assumes the theorem it tests.

1. A TIME-DOMAIN SIMULATION (1-D Yee / FDTD, a plane wave E_x(z, t), H_y(z, t)):
        mu dH/dt = -dE/dz,       eps dE/dt = -dH/dz - sigma E - J_s,
   leapfrog in time, with the loss term averaged over the step. For this scheme the energy at the half step
        U_(n+1/2) = sum dz [ eps E_n E_(n+1)/2 + mu H_(n+1/2)^2/2 ]
   obeys the DISCRETE Poynting theorem EXACTLY (derived by summation by parts):  U_(n+1/2) - U_(n-1/2) = - dt sum dz E_n [ sigma (Ebar_(n+1/2) + Ebar_(n-1/2))/2 + (J_(n+1/2) + J_(n-1/2))/2 ]
   for perfectly conducting walls, Ebar_(n+1/2) = (E_n + E_(n+1))/2. The run reports the residual of that identity at every step (it is rounding error, 1e-13), which is a test of the CODE, and then the
   PHYSICS checks that do not come from the scheme: the reflectance and transmittance of an interface measured from energy fluxes (R = ((n1 - n2)/(n1 + n2))^2,
   T = 4 n1 n2/(n1 + n2)^2, R + T = 1), the decay of a wave in a conducting medium against Im k with k^2 = omega^2 mu eps + i omega mu sigma, and the amplitude
   eta0 K/2 radiated by a sheet of current K.

2. STEADY ELECTROMAGNETIC FIELDS, FLUXES INTEGRATED NUMERICALLY (Gauss-Legendre on the surfaces, volumes by quadrature):
   a resistive wire (the flux of S into the wire's surface equals I^2 R, through ANY coaxial cylinder around it), a charging parallel-plate capacitor (the inward flux
   equals d/dt of the stored energy, with B from the Ampere-Maxwell law), a coaxial cable (the flux of S across the annulus is V I).

3. THE MAXWELL STRESS TENSOR T_ij = eps0 (E_i E_j - delta_ij E^2/2) + (B_i B_j - delta_ij B^2/2)/mu0: the force on whatever is inside a closed surface is the surface integral of T.n.
   It is compared with the direct sums: Coulomb forces between charges, and I dl x B between current loops (the self-forces cancel inside the integral, which is why the sphere
   may be drawn through empty space). Its eigenvalues are +-eps0 E^2/2 (tension along the field, pressure across it) and for a plane wave -T_zz = u = S/c is the radiation pressure.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from math_rep.modules import em_statics as es
from math_rep.modules.cc_common import CrossCuttingError, parse_with
from math_rep.modules.em_common import C0, EPS0, MU0, CheckList, EMError, gauss_legendre, gl_interval, sphere_quadrature

ETA0 = math.sqrt(MU0 / EPS0)
MAX_CELLS = 20000
MAX_STEPS = 400000


# ------------------------------------------------------------------------------------------ 1-D FDTD

@dataclass
class FDTDSpec:
    length: float = 24.0                       # m
    cells: int = 1920
    er: str = "1"                              # relative permittivity as a function of z
    mur: str = "1"
    sigma: str = "0"                           # conductivity (S/m) as a function of z
    source_z: float = 6.0
    source: str = "pulse"                      # pulse | cw
    f0: float = 300e6                          # carrier frequency (Hz)
    amplitude: float = 1.0                     # sheet current K0, A/m
    bandwidth: float = 0.3                     # fractional bandwidth of the pulse
    courant: float = 0.5
    t_end: float = 120e-9
    walls: str = "pec"                         # pec: perfectly conducting walls (closed system) | abc: first-order Mur absorbing ends (open system)
    monitors: tuple[float, ...] = ()
    snapshots: int = 120
    dt: float | None = None                    # override the time step (two runs that are to be subtracted must share it)


@dataclass
class FDTDRun:
    z: np.ndarray
    zh: np.ndarray
    t: np.ndarray                              # snapshot times
    E: np.ndarray                              # (snapshots, nz + 1)
    H: np.ndarray                              # (snapshots, nz)
    t_all: np.ndarray                          # every step
    energy: np.ndarray                         # U_n at every step (J/m^2)
    joule: np.ndarray                          # cumulative dissipation (J/m^2)
    work: np.ndarray                           # cumulative work done BY the source on the field (J/m^2)
    residual: np.ndarray                       # discrete Poynting residual per step
    monitor_t: np.ndarray
    monitor_E: np.ndarray                      # (n_monitors, steps)
    monitor_H: np.ndarray
    dz: float
    dt: float
    checks: CheckList = field(default_factory=CheckList)
    spec: FDTDSpec | None = None


def _profile(text: str, z: np.ndarray, what: str, lo: float | None = None) -> np.ndarray:
    s = sp.Symbol("z", real=True)
    try:
        e = parse_with(text, {"z": s})
    except CrossCuttingError as exc:
        raise EMError(f"{what}: {exc}") from None
    if e.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise EMError(f"{what}: '{text}' is not finite (a division by zero?).")
    try:
        f = sp.lambdify(s, e, "numpy")
        with np.errstate(all="ignore"):
            v = np.asarray(f(z), float) * np.ones_like(z)
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        raise EMError(f"{what}: '{text}' cannot be evaluated ({exc}).") from None
    if not np.all(np.isfinite(v)):
        raise EMError(f"{what}: '{text}' is not finite everywhere.")
    if lo is not None and np.any(v < lo):
        raise EMError(f"{what} must be at least {lo:g} everywhere.")
    return v


def _drive(spec: FDTDSpec, t: np.ndarray) -> np.ndarray:
    """The sheet current K(t) in A/m."""
    w0 = 2 * math.pi * spec.f0
    if spec.source == "cw":
        ramp = 1 - np.exp(-((t * spec.f0) / 3.0) ** 2)
        return spec.amplitude * np.sin(w0 * t) * ramp
    tau = 1.0 / (math.pi * spec.f0 * spec.bandwidth)            # Gaussian envelope width
    t0 = 4 * tau
    return spec.amplitude * np.sin(w0 * (t - t0)) * np.exp(-(((t - t0) / tau) ** 2))


def run_fdtd(spec: FDTDSpec, with_checks: bool = True) -> FDTDRun:
    if spec.cells < 20 or spec.cells > MAX_CELLS:
        raise EMError(f"Use between 20 and {MAX_CELLS} cells.")
    if not 0 < spec.courant <= 1:
        raise EMError("The Courant number must be in (0, 1].")
    if spec.walls not in ("pec", "abc"):
        raise EMError("walls must be pec or abc.")
    if spec.source not in ("pulse", "cw") or spec.f0 <= 0 or spec.length <= 0 or spec.t_end <= 0:
        raise EMError("Check the source type, frequency, length and end time.")
    if not 0 < spec.source_z < spec.length:
        raise EMError("The source must lie inside the domain.")
    n = spec.cells
    dz = spec.length / n
    z = np.arange(n + 1) * dz
    zh = (np.arange(n) + 0.5) * dz
    er, sig = _profile(spec.er, z, "Relative permittivity", 1e-3), _profile(spec.sigma, z, "Conductivity", 0.0)
    mu_r = _profile(spec.mur, zh, "Relative permeability", 1e-3)
    eps, mu = EPS0 * er, MU0 * mu_r
    c_max = C0 / math.sqrt(float(min(er.min(), 1e9)) * float(mu_r.min()))
    dt = spec.courant * dz / c_max if spec.dt is None else float(spec.dt)
    if dt > dz / c_max * (1 + 1e-12):
        raise EMError("The time step violates the Courant limit for this grid and these materials.")
    steps = int(math.ceil(spec.t_end / dt))
    if steps > MAX_STEPS:
        raise EMError(f"{steps:,} time steps is too many (limit {MAX_STEPS:,}); shorten the run or use fewer cells.")
    loss = sig * dt / (2 * eps)
    ca, cb = (1 - loss) / (1 + loss), (dt / eps) / (1 + loss)
    ch = dt / (mu * dz)
    i_src = int(round(spec.source_z / dz))
    mon_idx = [int(round(m / dz)) for m in spec.monitors]
    snap_every = max(1, steps // spec.snapshots)
    e = np.zeros(n + 1)
    h = np.zeros(n)
    h_prev = h.copy()
    t_all = np.arange(1, steps + 1) * dt
    k_all = _drive(spec, (np.arange(steps) + 0.5) * dt)                       # K at t_(n+1/2)
    w_e = np.ones(n + 1)
    w_e[0] = w_e[-1] = 0.0                                                     # the wall nodes carry no field
    energy = np.zeros(steps + 1)
    joule = np.zeros(steps)
    work = np.zeros(steps)
    resid = np.zeros(steps)
    snaps_e, snaps_h, snaps_t = [], [], []
    m_e = np.zeros((len(mon_idx), steps))
    m_h = np.zeros((len(mon_idx), steps))

    ebar_prev, jn_prev = np.zeros(n + 1), np.zeros(n + 1)
    abc = spec.walls == "abc"
    mur = [(C0 / math.sqrt(er[i] * mu_r[min(i, n - 1)]) * dt - dz) / (C0 / math.sqrt(er[i] * mu_r[min(i, n - 1)]) * dt + dz) for i in (0, n)]
    energy[0] = 0.0
    for k in range(steps):
        h_prev = h
        h = h_prev - ch * (e[1:] - e[:-1])
        e_old = e
        e = ca * e_old
        e[1:-1] -= cb[1:-1] * (h[1:] - h[:-1]) / dz
        jn = np.zeros(n + 1)
        jn[i_src] = k_all[k] / dz
        e -= cb * jn
        if abc:
            e[0] = e_old[1] + mur[0] * (e[1] - e_old[0])
            e[-1] = e_old[-2] + mur[1] * (e[-2] - e_old[-1])
        else:
            e[0] = e[-1] = 0.0
        ebar = 0.5 * (e + e_old)
        energy[k + 1] = float(dz * (0.5 * np.sum(w_e * eps * e * e_old) + 0.5 * np.sum(mu * h * h)))       # U at the half step n + 1/2
        joule[k] = dt * dz * float(np.sum(w_e * sig * e_old * 0.5 * (ebar + ebar_prev)))
        work[k] = -dt * dz * float(np.sum(w_e * e_old * 0.5 * (jn + jn_prev)))
        resid[k] = energy[k + 1] - energy[k] - work[k] + joule[k]
        ebar_prev, jn_prev = ebar, jn
        for m, idx in enumerate(mon_idx):
            m_e[m, k], m_h[m, k] = e[idx], 0.5 * (h[min(idx, n - 1)] + h[max(idx - 1, 0)])
        if (k + 1) % snap_every == 0:
            snaps_e.append(e.copy())
            snaps_h.append(h.copy())
            snaps_t.append((k + 1) * dt)
    run = FDTDRun(z, zh, np.array(snaps_t), np.array(snaps_e), np.array(snaps_h), t_all, energy[1:], np.cumsum(joule), np.cumsum(work), resid, t_all, m_e, m_h, dz, dt, spec=spec)
    if with_checks and abc:
        run.checks.add("open boundaries: energy leaves through the absorbing ends, so the closed-box identity is not applied", True, "use a perfectly conducting box (walls = pec) to test the discrete Poynting theorem; the Fresnel, attenuation and sheet-current experiments test the physics of an open domain")
    elif with_checks:
        scale = float(np.max(np.abs(energy)) + np.max(np.abs(np.cumsum(work))) + 1e-300)
        worst = float(np.max(np.abs(np.cumsum(resid))) / scale)
        run.checks.add("discrete Poynting theorem: ΔU = work by the source − Joule heating, at every step (perfectly conducting walls)", worst < 1e-10,
                       f"largest accumulated imbalance {worst:.1e} of the energy scale {scale:.3e} J/m² over {steps:,} steps")
        run.checks.add("energy balance at the end: U(T) = (work done by the source) − (heat produced)", abs(energy[-1] - run.work[-1] + run.joule[-1]) <= 1e-9 * scale,
                       f"U = {energy[-1]:.6e}, W_source = {run.work[-1]:.6e}, Q_Joule = {run.joule[-1]:.6e} J/m²")
        if float(np.max(sig)) == 0 and spec.source == "pulse":
            tail = slice(int(0.9 * steps), steps)
            drift = float(np.max(np.abs(energy[1:][tail] - energy[-1])) / (abs(energy[-1]) + 1e-300))
            run.checks.add("after the source has switched off, the energy of the closed lossless box stays constant", drift < 1e-9, f"relative variation over the last 10 % of the run: {drift:.1e}")
    return run


# ------------------------------------------------------------------------------------------ physics experiments with the simulator

def sheet_current_amplitude(f0: float = 300e6, amplitude: float = 1.0) -> tuple[float, float, CheckList]:
    """A current sheet K radiates plane waves of amplitude eta0 K/2 on each side; returns (measured, expected, checks)."""
    ck = CheckList()
    spec = FDTDSpec(length=30.0, cells=2400, source_z=15.0, source="cw", f0=f0, amplitude=amplitude, t_end=40e-9, monitors=(20.0, 10.0))
    run = run_fdtd(spec, with_checks=False)
    tail = run.monitor_t > run.monitor_t[-1] - 2.0 / f0
    measured = float(np.max(np.abs(run.monitor_E[0][tail])))
    left = float(np.max(np.abs(run.monitor_E[1][tail])))
    expected = ETA0 * amplitude / 2
    ck.add("a current sheet K radiates E = η0 K/2 on each side", abs(measured / expected - 1) < 0.02, f"measured {measured:.5f} V/m (right), {left:.5f} V/m (left), η0 K/2 = {expected:.5f} V/m")
    ck.add("the two sides are symmetric", abs(measured - left) < 1e-6 * expected, f"|E_right| − |E_left| = {abs(measured - left):.1e} V/m")
    return measured, expected, ck


@dataclass
class FresnelExperiment:
    n1: float
    n2: float
    r_measured: float
    t_measured: float
    r_exact: float
    t_exact: float
    t: np.ndarray
    e_incident: np.ndarray
    e_reflected: np.ndarray
    e_transmitted: np.ndarray
    checks: CheckList


def fresnel_experiment(n1: float = 1.0, n2: float = 2.0, f0: float = 300e6, cells_per_wavelength: int = 60) -> FresnelExperiment:
    """A pulse meets a dielectric interface at normal incidence. The incident pulse is the field of a reference run with no interface; the reflected one is
    the difference; the transmitted one is read to the right. Energy fluxes ∫E²/η dt give R and T."""
    if n1 < 1 or n2 < 1:
        raise EMError("Use refractive indices of at least 1.")
    lam = C0 / f0
    length = 72 * lam
    cells = int(cells_per_wavelength * 72 * max(n1, n2))
    dz = length / cells
    dt = 0.5 * dz * min(n1, n2) / C0
    src, z_int = 0.40 * length, 0.60 * length
    mon1, mon2 = 0.52 * length, 0.70 * length
    t_end = (z_int - src) * n1 / C0 + (mon2 - z_int) * n2 / C0 + 14 / f0
    common = dict(length=length, cells=cells, source_z=src, source="pulse", f0=f0, bandwidth=0.35, t_end=t_end, dt=dt)
    step = f"{n1 ** 2} + ({n2 ** 2 - n1 ** 2})*(1 + tanh((z-{z_int})/{dz / 2}))/2"
    with_interface = run_fdtd(FDTDSpec(er=step, monitors=(mon1, mon2), **common), with_checks=False)       # type: ignore[arg-type]
    reference = run_fdtd(FDTDSpec(er=str(n1 ** 2), monitors=(mon1, mon2), **common), with_checks=False)    # type: ignore[arg-type]
    t = with_interface.monitor_t
    inc = reference.monitor_E[0]
    refl = with_interface.monitor_E[0] - inc
    trans = with_interface.monitor_E[1]
    e_inc = float(np.sum(inc ** 2))
    r_meas = float(np.sum(refl ** 2) / e_inc)
    t_meas = float(np.sum(trans ** 2) / e_inc * n2 / n1)          # the energy flux of a wave is E²/η and η ∝ 1/n
    r_ex = ((n1 - n2) / (n1 + n2)) ** 2
    t_ex = 4 * n1 * n2 / (n1 + n2) ** 2
    ck = CheckList()
    ck.add("reflectance R = ((n₁ − n₂)/(n₁ + n₂))²", abs(r_meas - r_ex) < 0.01 + 0.03 * r_ex, f"measured {r_meas:.5f}, Fresnel {r_ex:.5f}")
    ck.add("transmittance T = 4 n₁ n₂/(n₁ + n₂)²", abs(t_meas - t_ex) < 0.01 + 0.02 * t_ex, f"measured {t_meas:.5f}, Fresnel {t_ex:.5f}")
    ck.add("energy conservation: R + T = 1 (measured from the Poynting fluxes)", abs(r_meas + t_meas - 1) < 0.015, f"R + T = {r_meas + t_meas:.5f}")
    xc = np.correlate(refl, inc, mode="full")
    peak = float(xc[int(np.argmax(np.abs(xc)))])
    sign_ok = (peak < 0) == (n2 > n1) or n1 == n2
    ck.add("the reflected pulse is inverted for n₂ > n₁ and in phase for n₂ < n₁", bool(sign_ok), f"the cross-correlation of the reflected and incident pulses peaks at {peak:+.3e} (sign {'−' if peak < 0 else '+'})")
    return FresnelExperiment(n1, n2, r_meas, t_meas, r_ex, t_ex, t, inc, refl, trans, ck)


def complex_k(omega: float, er: float, sigma: float) -> complex:
    """k with exp[i(kz − ωt)]: k² = ω² μ0 ε + i ω μ0 σ."""
    return complex(np.sqrt(omega ** 2 * MU0 * EPS0 * er + 1j * omega * MU0 * sigma))


@dataclass
class AttenuationExperiment:
    z: np.ndarray
    envelope: np.ndarray
    alpha_measured: float
    alpha_exact: float
    skin_depth: float
    checks: CheckList


def attenuation_experiment(sigma: float = 0.5, er: float = 1.0, f0: float = 300e6) -> AttenuationExperiment:
    """A continuous wave enters a conducting half-space; the field envelope decays as exp(−α z) with α = Im k."""
    if sigma <= 0:
        raise EMError("Use a positive conductivity.")
    lam = C0 / f0
    omega = 2 * math.pi * f0
    k = complex_k(omega, er, sigma)
    alpha = k.imag
    length = 8 * lam
    z_if = 0.40 * length
    dz_target = min(lam / 60, 2 * math.pi / k.real / 60, 1.0 / alpha / 14)
    cells = int(math.ceil(length / dz_target))
    if cells > 12000:
        raise EMError(f"The skin depth {1 / alpha:.3g} m is only {1 / alpha / lam:.2g} wavelengths: resolving it needs {cells:,} cells (limit 12,000). Lower the conductivity or raise the wavelength.")
    depth = 1.0 / alpha
    t_end = 30 / f0 + 3 * length / C0
    spec = FDTDSpec(length=length, cells=cells, source_z=0.15 * length, source="cw", f0=f0, amplitude=1.0, t_end=t_end,
                    er=f"1 + ({er - 1})*(1 + tanh((z-{z_if})/{length / cells / 2}))/2", sigma=f"{sigma}*(1 + tanh((z-{z_if})/{length / cells / 2}))/2", snapshots=1, walls="abc")
    spec2 = FDTDSpec(**{**spec.__dict__, "monitors": tuple(np.linspace(z_if + 0.2 * depth, min(z_if + 4.5 * depth, length * 0.98), 24)), "snapshots": 1})
    run2 = run_fdtd(spec2, with_checks=False)
    zs = np.array(spec2.monitors)
    tail = max(int(2.0 / f0 / run2.dt), 2)
    env = np.array([float(np.max(np.abs(run2.monitor_E[m][-tail:]))) for m in range(len(zs))])
    good = env > 1e-9 * env.max()
    slope = float(np.polyfit(zs[good] - z_if, np.log(env[good]), 1)[0])
    ck = CheckList()
    ck.add("the field decays as exp(−α z) with α = Im k, k² = ω²μ0 ε + iωμ0σ", abs(-slope / alpha - 1) < 0.04, f"measured α = {-slope:.4f} /m, exact {alpha:.4f} /m (skin depth 1/α = {1 / alpha:.4f} m)")
    if sigma / (omega * EPS0 * er) > 30:
        delta = math.sqrt(2 / (omega * MU0 * sigma))
        ck.add("in a good conductor the skin depth is √(2/(ω μ0 σ))", abs(1 / alpha / delta - 1) < 0.02, f"1/α = {1 / alpha:.5g} m, √(2/ωμσ) = {delta:.5g} m")
    return AttenuationExperiment(zs, env, -slope, alpha, 1 / alpha, ck)


# ------------------------------------------------------------------------------------------ steady fields: fluxes integrated numerically

@dataclass
class FluxExample:
    title: str
    rows: list[tuple[str, float, str]]
    checks: CheckList


def resistive_wire(current: float = 2.0, radius: float = 1e-3, length: float = 1.0, sigma: float = 5.8e7) -> FluxExample:
    """A straight wire with a uniform current density: the Poynting flux through coaxial cylinders of any radius ≥ a equals I²R = V I."""
    area = math.pi * radius ** 2
    e_z = current / (sigma * area)
    ck = CheckList()
    rows: list[tuple[str, float, str]] = []
    r_ohm = length / (sigma * area)
    z, wz = gl_interval(0.0, length, 12)
    phi_n = 24
    phis = (np.arange(phi_n) + 0.5) * (2 * math.pi / phi_n)
    fluxes = []
    for b in (1.0, 2.0, 5.0):
        rb = b * radius
        zz, pp = np.meshgrid(z, phis, indexing="ij")
        n_hat = np.stack([np.cos(pp), np.sin(pp), np.zeros_like(pp)], axis=-1)
        phi_hat = np.stack([-np.sin(pp), np.cos(pp), np.zeros_like(pp)], axis=-1)
        h_field = current / (2 * math.pi * rb) * phi_hat                       # Ampère's law: B = μ0 I/(2π ρ)
        e_field = np.zeros_like(h_field)
        e_field[..., 2] = e_z                                                   # E_z is continuous across the surface (tangential)
        s = np.cross(e_field, h_field)
        side = float(np.sum(np.sum(s * n_hat, axis=-1) * (wz[:, None] * rb * 2 * math.pi / phi_n)))
        # the end caps: S has no z component (E and H are perpendicular to z... S = E_z ẑ × H_φ φ̂ is radial)
        cap = float(np.sum(np.abs(s[..., 2])))
        fluxes.append(-side)
        rows.append((f"inward flux through a cylinder of radius {b:g} a", -side, "W"))
        ck.add(f"the inward Poynting flux through the cylinder of radius {b:g}·a is I²R", abs(-side - current ** 2 * r_ohm) <= 1e-10 * current ** 2 * r_ohm, f"{-side:.8e} W against I²R = {current ** 2 * r_ohm:.8e} W; z-component of S on the end caps {cap:.1e}")
    # the volume integral of J·E over the wire
    rr, wr = gl_interval(0.0, radius, 8)
    joule = float(np.sum(wr * rr * 2 * math.pi) * length * (sigma * e_z ** 2))
    rows.append(("Joule heating ∫J·E dV", joule, "W"))
    ck.add("Poynting's theorem: the inward flux equals the heat ∫J·E dV produced in the wire", abs(fluxes[0] - joule) <= 1e-10 * joule, f"flux {fluxes[0]:.8e} W, ∫J·E dV {joule:.8e} W")
    ck.add("the flux does not depend on the radius of the cylinder (S falls as 1/ρ while the area grows as ρ)", float(np.ptp(fluxes)) <= 1e-12 * fluxes[0], f"fluxes {', '.join(f'{f:.8e}' for f in fluxes)} W")
    rows.append(("V I with V = E_z L", e_z * length * current, "W"))
    return FluxExample("Resistive wire", rows, ck)


def charging_capacitor(plate_radius: float = 0.05, gap: float = 2e-3, voltage: float = 100.0, dv_dt: float = 1e3) -> FluxExample:
    """Circular plates charged at dV/dt: the inward Poynting flux through the edge equals the rate at which the stored energy grows; B comes from the Ampère-Maxwell law."""
    ck = CheckList()
    a, d = plate_radius, gap
    area = math.pi * a * a
    e = voltage / d
    de_dt = dv_dt / d
    phi_n = 32
    phis = (np.arange(phi_n) + 0.5) * (2 * math.pi / phi_n)
    z, wz = gl_interval(0.0, d, 6)
    zz, pp = np.meshgrid(z, phis, indexing="ij")
    n_hat = np.stack([np.cos(pp), np.sin(pp), np.zeros_like(pp)], axis=-1)
    phi_hat = np.stack([-np.sin(pp), np.cos(pp), np.zeros_like(pp)], axis=-1)
    b_phi = MU0 * EPS0 * (a / 2) * de_dt                                       # ∮B·dl = μ0 ε0 dΦ_E/dt
    efield = np.zeros_like(n_hat)
    efield[..., 2] = e
    s = np.cross(efield, b_phi * phi_hat) / MU0
    flux_out = float(np.sum(np.sum(s * n_hat, axis=-1) * (wz[:, None] * a * 2 * math.pi / phi_n)))

    def stored(v: float) -> float:
        return 0.5 * EPS0 * (v / d) ** 2 * area * d

    h = 1e-3 * voltage / max(dv_dt, 1e-30) if dv_dt else 1e-6
    du_dt = (stored(voltage + dv_dt * h) - stored(voltage - dv_dt * h)) / (2 * h)
    c = EPS0 * area / d
    rows = [("energy flows INTO the gap through its edge", -flux_out, "W"), ("d/dt of the stored energy ½ε0E² Vol", du_dt, "W"), ("C V dV/dt", c * voltage * dv_dt, "W")]
    ck.add("Poynting's theorem: the inward flux through the edge equals dU/dt", abs(-flux_out - du_dt) <= 1e-9 * abs(du_dt), f"{-flux_out:.8e} W against {du_dt:.8e} W")
    ck.add("both equal C V dV/dt (the circuit-theory power)", abs(du_dt - c * voltage * dv_dt) <= 1e-8 * abs(du_dt), f"{c * voltage * dv_dt:.8e} W")
    ck.add("B_φ at the edge from ∮B·dl = μ0 ε0 dΦ_E/dt agrees with a displacement current I_d = ε0 A dE/dt", abs(b_phi * 2 * math.pi * a - MU0 * EPS0 * area * de_dt) <= 1e-12 * abs(MU0 * EPS0 * area * de_dt), f"I_d = {EPS0 * area * de_dt:.4e} A")
    return FluxExample("Charging capacitor", rows, ck)


def coax_power(voltage: float = 50.0, current: float = 0.5, a: float = 1e-3, b: float = 4e-3) -> FluxExample:
    """The power carried by a coaxial line is the flux of S across the annulus a < r < b, ∫(V/(r ln(b/a)))(I/(2π r)) 2π r dr = V I."""
    ck = CheckList()
    r, wr = gl_interval(a, b, 24)
    e_r = voltage / (r * math.log(b / a))
    h_phi = current / (2 * math.pi * r)
    power = float(np.sum(wr * e_r * h_phi * 2 * math.pi * r))
    ck.add("the Poynting flux across the cable's cross-section is V I", abs(power - voltage * current) <= 1e-10 * voltage * current, f"{power:.10e} W against V I = {voltage * current:.10e} W")
    r_hi, w_hi = gl_interval(a, b, 12)
    ck.add("the quadrature is converged", abs(float(np.sum(w_hi * voltage / (r_hi * math.log(b / a)) * current / (2 * math.pi * r_hi) * 2 * math.pi * r_hi)) - power) <= 1e-8 * power, "12 nodes against 24 nodes agree to 1e-8")
    return FluxExample("Coaxial cable", [("Poynting flux", power, "W"), ("V I", voltage * current, "W")], ck)


# ------------------------------------------------------------------------------------------ the Maxwell stress tensor

def maxwell_stress(e: np.ndarray, b: np.ndarray) -> np.ndarray:
    """T_ij at each point: eps0 (E_i E_j − δ E²/2) + (B_i B_j − δ B²/2)/μ0, shape (N, 3, 3)."""
    e, b = np.atleast_2d(e), np.atleast_2d(b)
    eye = np.eye(3)[None, :, :]
    return EPS0 * (e[:, :, None] * e[:, None, :] - 0.5 * eye * (e * e).sum(1)[:, None, None]) + (b[:, :, None] * b[:, None, :] - 0.5 * eye * (b * b).sum(1)[:, None, None]) / MU0


def stress_force_torque(fields, center: np.ndarray, radius: float, n_theta: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """F = ∮ T·n dA and τ = ∮ (r − c) × (T·n) dA over a sphere; `fields(points) -> (E, B)`."""
    normals, w = sphere_quadrature(n_theta)
    pts = np.asarray(center, float)[None, :] + radius * normals
    e, b = fields(pts)
    tn = np.einsum("nij,nj->ni", maxwell_stress(e, b), normals)
    f = radius ** 2 * np.sum(w[:, None] * tn, axis=0)
    tau = radius ** 3 * np.sum(w[:, None] * np.cross(normals, tn), axis=0)
    return f, tau


def charges_by_stress(charges: es.ChargeSet, inside: np.ndarray, center: np.ndarray, radius: float, n_theta: int = 40) -> tuple[CheckList, np.ndarray, np.ndarray]:
    """The force and torque on the charges inside a sphere: the stress-tensor integral against the direct sum of Coulomb forces from the charges OUTSIDE."""
    ck = CheckList()
    inside = np.asarray(inside, bool)
    if not inside.any() or inside.all():
        raise EMError("Put some charges inside the sphere and some outside it.")
    d = np.linalg.norm(charges.pos - center, axis=1)
    if np.any(np.abs(d - radius) < 1e-9 * radius):
        raise EMError("A charge lies on the surface of the sphere.")
    got_in = d < radius
    if not np.array_equal(got_in, inside):
        raise EMError("The selection of charges does not match the sphere.")

    def fields(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return es.coulomb(charges, p, 0.0)[0], np.zeros_like(p)

    f_s, tau_s = stress_force_torque(fields, center, radius, n_theta)
    out = es.ChargeSet(charges.pos[~inside], charges.q[~inside])
    ein = es.coulomb(out, charges.pos[inside], 0.0)[0]
    f_i = charges.q[inside][:, None] * ein
    f_direct = f_i.sum(axis=0)
    tau_direct = np.cross(charges.pos[inside] - center, f_i).sum(axis=0)
    scale = float(np.linalg.norm(f_direct)) + 1e-300
    ck.add("force on the enclosed charges: ∮T·n dA equals the Coulomb forces from the charges outside", float(np.linalg.norm(f_s - f_direct)) <= 1e-6 * scale, f"stress tensor {np.array2string(f_s, precision=6)} N, direct sum {np.array2string(f_direct, precision=6)} N")
    ts = float(np.linalg.norm(tau_direct)) + 1e-30 * scale * radius
    ck.add("torque about the centre: ∮ r × (T·n) dA equals Σ r × F", float(np.linalg.norm(tau_s - tau_direct)) <= 1e-6 * max(ts, 1e-30 * scale * radius), f"stress tensor {np.array2string(tau_s, precision=4)} N·m, direct sum {np.array2string(tau_direct, precision=4)} N·m")
    return ck, f_s, f_direct


def loops_by_stress(loop1: es.Wire, loop2: es.Wire, center: np.ndarray, radius: float, n_theta: int = 40) -> tuple[CheckList, np.ndarray, np.ndarray]:
    """The force on loop 1 from loop 2: ∮ T·n dA of the TOTAL field over a sphere around loop 1 against I1 ∮ dl × B2 (loop 2 alone, on loop 1's path)."""
    ck = CheckList()
    if loop1.kind != "curve" or loop1.nodes is None or loop1.dl is None:
        raise EMError("Loop 1 must be a circular loop or a parametric curve.")
    if float(np.max(np.linalg.norm(loop1.vertices - center, axis=1))) >= radius or float(np.min(np.linalg.norm(loop2.vertices - center, axis=1))) <= radius:
        raise EMError("The sphere must enclose loop 1 and leave loop 2 outside.")

    def fields(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros_like(p), es.b_field([loop1, loop2], p)

    f_s, _ = stress_force_torque(fields, center, radius, n_theta)
    b2 = es.b_field([loop2], loop1.nodes)
    f_direct = loop1.current * np.sum(np.cross(loop1.dl, b2), axis=0)
    scale = float(np.linalg.norm(f_direct)) + 1e-300
    ck.add("force on loop 1: the stress-tensor integral equals I ∮ dl × B₂ (the self-field contributes nothing)", float(np.linalg.norm(f_s - f_direct)) <= 1e-5 * scale + 1e-12 * float(np.linalg.norm(f_s)),
           f"stress tensor {np.array2string(f_s, precision=6)} N, direct {np.array2string(f_direct, precision=6)} N")
    return ck, f_s, f_direct


def stress_properties(e: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, CheckList]:
    """T at one point, its eigenvalues, and the identities: trace = −u; for a pure E field the eigenvalues are +ε0E²/2 (along E) and −ε0E²/2 twice."""
    ck = CheckList()
    e, b = np.asarray(e, float).reshape(3), np.asarray(b, float).reshape(3)
    t = maxwell_stress(e.reshape(1, 3), b.reshape(1, 3))[0]
    ev = np.linalg.eigvalsh(t)
    ee_, bb_ = float(e @ e), float(b @ b)
    u = 0.5 * EPS0 * ee_ + 0.5 * bb_ / MU0
    ck.add("the trace of T is −u (the energy density)", abs(np.trace(t) + u) <= 1e-12 * u + 1e-300, f"trace {np.trace(t):.6e}, −u = {-u:.6e} J/m³")
    ck.add("T is symmetric", float(np.abs(t - t.T).max()) <= 1e-12 * float(np.abs(t).max() + 1e-300), "T_ij = T_ji")
    if bb_ == 0 and ee_ > 0:
        p = 0.5 * EPS0 * ee_
        ck.add("pure electric field: eigenvalues −ε0E²/2, −ε0E²/2, +ε0E²/2 (pressure across the field, tension along it)", float(np.abs(ev - np.array([-p, -p, p])).max()) <= 1e-10 * p, f"eigenvalues {np.array2string(ev, precision=5)}, ε0E²/2 = {p:.5e}")
    elif ee_ == 0 and bb_ > 0:
        p = 0.5 * bb_ / MU0
        ck.add("pure magnetic field: eigenvalues −B²/2μ0, −B²/2μ0, +B²/2μ0", float(np.abs(ev - np.array([-p, -p, p])).max()) <= 1e-10 * p, f"eigenvalues {np.array2string(ev, precision=5)}, B²/2μ0 = {p:.5e}")
    return t, ev, ck


def plane_wave_pressure(e0: float = 100.0) -> CheckList:
    """A plane wave E = E0 x̂, B = (E0/c) ŷ moving along +z: −T_zz = u = S/c is the momentum flux (the radiation pressure on an absorber)."""
    ck = CheckList()
    e = np.array([[e0, 0, 0]])
    b = np.array([[0, e0 / C0, 0]])
    t = maxwell_stress(e, b)[0]
    u = EPS0 * e0 ** 2
    s = float(np.cross(e[0], b[0])[2] / MU0)
    ck.add("the momentum flux −T_zz equals the energy density u", abs(-t[2, 2] - u) <= 1e-12 * u, f"−T_zz = {-t[2, 2]:.6e} Pa, u = {u:.6e} J/m³")
    ck.add("and equals S/c (radiation pressure on a perfect absorber)", abs(s / C0 - u) <= 1e-9 * u, f"S/c = {s / C0:.6e} Pa")
    ck.add("for a plane wave in vacuum E = c B and E ⟂ B", abs(e0 - C0 * float(np.linalg.norm(b))) <= 1e-9 * e0 and abs(float(e.ravel() @ b.ravel())) < 1e-30, "E/B = c")
    return ck


__all__ = ["FDTDSpec", "run_fdtd", "fresnel_experiment", "attenuation_experiment", "sheet_current_amplitude", "resistive_wire", "charging_capacitor", "coax_power",
           "maxwell_stress", "stress_force_torque", "charges_by_stress", "loops_by_stress", "stress_properties", "plane_wave_pressure", "complex_k", "ETA0", "gauss_legendre"]
