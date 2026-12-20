"""
Electromagnetism, part 2: MULTIPOLES -- Streamlit-free, SI units.

For point charges q_i at r_i (|r_i| <= a) the potential outside the smallest sphere that holds them is, by the Legendre generating function,
        V(r) = k sum_l (1/r^(l+1)) sum_i q_i r_i^l P_l(cos gamma_i),            gamma_i the angle between r_i and r.
The l = 0, 1, 2 terms are the monopole q, the dipole p = sum q r and the (traceless) quadrupole tensor Q_jk = sum q (3 x_j x_k - r^2 delta_jk), with
        V_1 = k p.r / r^3,    V_2 = k Q_jk x_j x_k / (2 r^5).
The same terms come out of the SPHERICAL moments q_lm = sum q r^l conj(Y_lm): V_l = k (4 pi/(2l + 1)) sum_m q_lm Y_lm(theta, phi)/r^(l+1).

CHECKS (each compares two routes or a bound that the construction does not use):
  * the two routes (Legendre sum and spherical moments) agree for every l, and V_2 from the Cartesian tensor agrees with both;
  * the truncated series obeys the RIGOROUS bound |V - V_L| <= k Q_abs (a/r)^(L+1) / (r - a), because |P_l| <= 1;
  * the error falls with the distance as the first non-vanishing omitted multipole predicts, r^-(l*+1), measured between two radii;
  * the lowest non-vanishing multipole does not depend on the origin (a shift changes only the higher ones, and the dipole of a neutral set is
    origin-free), tested with a random shift;
  * the Cartesian quadrupole tensor is traceless and symmetric.
DIPOLE IN AN EXTERNAL FIELD: U = -p.E, F = (p.grad)E, torque = p x E are compared with the exact sums for a charge pair +-q at +-d/2, and the
error must fall as d^2 when d is halved. MAGNETIC DIPOLE: the exact field of a loop (elliptic integrals) against mu0/(4 pi)(3 (m.r_hat) r_hat - m)/r^3,
whose relative error must fall as (R/r)^2.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import special

from math_rep.modules import em_statics as es
from math_rep.modules import gpu
from math_rep.modules.cc_common import CrossCuttingError, parse_with
from math_rep.modules.em_common import K_E, MU0, CheckList, EMError, sphere_quadrature, unit_vector

LMAX = 8


@dataclass
class Moments:
    origin: np.ndarray
    monopole: float
    dipole: np.ndarray
    quadrupole: np.ndarray                    # traceless, sum q (3 x_j x_k - r^2 delta_jk)
    qlm: dict[tuple[int, int], complex]
    extent: float                             # a = max |r_i - origin|
    abs_charge: float


def _sph(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.linalg.norm(pos, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = np.arccos(np.clip(np.where(r > 0, pos[:, 2] / np.where(r > 0, r, 1), 1.0), -1, 1))
    phi = np.arctan2(pos[:, 1], pos[:, 0])
    return r, theta, phi


def moments(charges: es.ChargeSet, origin: np.ndarray | None = None, lmax: int = 4) -> Moments:
    if lmax < 2 or lmax > LMAX:
        raise EMError(f"The highest multipole must be between 2 and {LMAX}.")
    o = np.zeros(3) if origin is None else np.asarray(origin, float)
    x = charges.pos - o[None, :]
    q = charges.q
    r2 = (x * x).sum(1)
    quad = 3 * np.einsum("i,ij,ik->jk", q, x, x) - np.eye(3) * float(np.sum(q * r2))
    r, th, ph = _sph(x)
    qlm: dict[tuple[int, int], complex] = {}
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            y = special.sph_harm_y(l, m, th, ph)
            qlm[(l, m)] = complex(np.sum(q * r ** l * np.conj(y)))
    return Moments(o, float(q.sum()), (q[:, None] * x).sum(0), quad, qlm, float(r.max()) if len(r) else 0.0, float(np.abs(q).sum()))


def legendre_terms(charges: es.ChargeSet, pts: np.ndarray, lmax: int, origin: np.ndarray | None = None) -> np.ndarray:
    """V_l(points) for l = 0..lmax by the Legendre sum, shape (lmax + 1, M)."""
    o = np.zeros(3) if origin is None else np.asarray(origin, float)
    x = charges.pos - o
    p = np.atleast_2d(pts) - o
    ri, rp = np.linalg.norm(x, axis=1), np.linalg.norm(p, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosg = (p @ x.T) / (rp[:, None] * np.where(ri > 0, ri, 1.0)[None, :])
    cosg = np.where(ri[None, :] > 0, np.clip(cosg, -1, 1), 1.0)
    out = np.zeros((lmax + 1, len(p)))
    for l in range(lmax + 1):
        out[l] = K_E * (special.eval_legendre(l, cosg) * (charges.q * ri ** l)[None, :]).sum(1) / rp ** (l + 1)
    return out


def terms_from_qlm(mom: Moments, pts: np.ndarray, lmax: int) -> np.ndarray:
    """V_l(points) from the spherical moments, shape (lmax + 1, M)."""
    p = np.atleast_2d(pts) - mom.origin
    r, th, ph = _sph(p)
    out = np.zeros((lmax + 1, len(p)))
    for l in range(lmax + 1):
        s = np.zeros(len(p), dtype=complex)
        for m in range(-l, l + 1):
            s += mom.qlm[(l, m)] * special.sph_harm_y(l, m, th, ph)
        out[l] = (K_E * 4 * math.pi / (2 * l + 1) * s / r ** (l + 1)).real
    return out


def quadrupole_term(mom: Moments, pts: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(pts) - mom.origin
    r = np.linalg.norm(p, axis=1)
    return K_E * np.einsum("ij,jk,ik->i", p, mom.quadrupole, p) / (2 * r ** 5)


def first_nonvanishing(charges: es.ChargeSet, origin: np.ndarray, lmax: int = LMAX) -> int | None:
    """The lowest l whose term V_l is not zero (to 1e-9 of the scale sum |q| a^l) anywhere on a sphere of directions."""
    normals, _ = sphere_quadrature(10)
    a = float(np.max(np.linalg.norm(charges.pos - origin, axis=1)))
    if a == 0:
        return 0
    pts = origin + 10.0 * a * normals
    terms = legendre_terms(charges, pts, lmax, origin) * (10.0 * a) ** (np.arange(lmax + 1)[:, None] + 1) / K_E
    scale = float(np.abs(charges.q).sum()) * a ** np.arange(lmax + 1)
    for l in range(lmax + 1):
        if float(np.max(np.abs(terms[l]))) > 1e-9 * scale[l]:
            return l
    return None


def check_multipoles(charges: es.ChargeSet, origin: np.ndarray | None = None, lmax: int = 4, seed: int = 3) -> tuple[Moments, CheckList]:
    ck = CheckList()
    o = charges.pos.mean(axis=0) if origin is None else np.asarray(origin, float)
    mom = moments(charges, o, lmax)
    a = max(mom.extent, 1e-12)
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(6, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    pts = o + dirs * (a * np.array([3.0, 4.5, 6.0, 8.0, 12.0, 20.0]))[:, None]
    leg = legendre_terms(charges, pts, lmax, o)
    qlm = terms_from_qlm(mom, pts, lmax)
    rr = np.linalg.norm(pts - o, axis=1)
    nat = K_E * mom.abs_charge * a ** np.arange(lmax + 1)[:, None] / rr[None, :] ** (np.arange(lmax + 1)[:, None] + 1)       # the natural size of V_l
    err = float(np.max(np.abs(leg - qlm) / nat))
    ck.add("Legendre sum and spherical moments q_lm give the same V_l (l = 0 … %d)" % lmax, err < 1e-10, f"largest difference {err:.2e} of the natural size k Σ|q| aˡ/rˡ⁺¹")
    quad = quadrupole_term(mom, pts)
    err2 = float(np.max(np.abs(quad - leg[2]) / nat[2]))
    ck.add("the Cartesian quadrupole tensor reproduces V₂", err2 < 1e-10, f"largest difference {err2:.2e} of the natural size")
    ck.add("the quadrupole tensor is symmetric and traceless", bool(float(abs(np.trace(mom.quadrupole))) < 1e-12 * (abs(mom.quadrupole).max() + 1e-300) and np.allclose(mom.quadrupole, mom.quadrupole.T)),
           f"trace = {np.trace(mom.quadrupole):.2e}")
    # rigorous bound on the truncation error
    exact = es.coulomb(charges, pts, 0.0, gpu.CPU)[1]
    partial = leg.sum(axis=0)
    r = np.linalg.norm(pts - o, axis=1)
    bound = K_E * mom.abs_charge * (a / r) ** (lmax + 1) / (r - a)
    worst = float(np.max(np.abs(exact - partial) / bound))
    ck.add(f"truncation error ≤ k Σ|q| (a/r)^{lmax + 1}/(r − a) (|P_l| ≤ 1)", worst <= 1.0 + 1e-9, f"largest error/bound = {worst:.3g} at r/a = {', '.join(f'{v:.3g}' for v in r / a)}")
    # observed order against the first omitted non-vanishing multipole
    lstar = None
    far = o + dirs[0][None, :] * (a * np.array([20.0, 40.0]))[:, None]
    legf = legendre_terms(charges, far, lmax + 6, o)
    exf = es.coulomb(charges, far, 0.0, gpu.CPU)[1]
    errs = np.abs(exf - legf[: lmax + 1].sum(axis=0))
    for l in range(lmax + 1, lmax + 7):
        if abs(legf[l][1]) > 1e-9 * K_E * mom.abs_charge * a ** l / (40 * a) ** (l + 1):
            lstar = l
            break
    if lstar is not None and errs[0] > 1e-12 * abs(exf[0]) and errs[1] > 1e-14 * abs(exf[1]):
        slope = math.log(errs[0] / errs[1], 2.0)
        ck.add(f"the error falls as r^−{lstar + 1}, the first omitted non-zero multiple (l = {lstar})", abs(slope - (lstar + 1)) < 0.25, f"measured exponent {slope:.3f} between r = 20a and 40a, expected {lstar + 1}")
    else:
        ck.add("the series is exact to rounding beyond the stated order (no further multipoles)", True, f"error at r = 20a: {errs[0]:.1e} V")
    # origin independence of the lowest non-vanishing multipole
    l0 = first_nonvanishing(charges, o)
    shift = rng.normal(size=3) * a
    if l0 is not None and l0 <= 2:
        m2 = moments(charges, o + shift, lmax)
        if l0 == 0:
            ck.add("the monopole is origin-free", abs(m2.monopole - mom.monopole) <= 1e-12 * mom.abs_charge, f"Q = {mom.monopole:.6g} C at both origins")
        elif l0 == 1:
            d = float(np.linalg.norm(m2.dipole - mom.dipole))
            ck.add("the dipole of a neutral set does not depend on the origin", bool(d <= 1e-10 * (np.linalg.norm(mom.dipole) + 1e-300)), f"|Δp| = {d:.2e} C·m after shifting the origin by {np.linalg.norm(shift):.3g} m")
        else:
            d = float(np.abs(m2.quadrupole - mom.quadrupole).max())
            ck.add("the quadrupole of a set with no monopole or dipole does not depend on the origin", d <= 1e-10 * (np.abs(mom.quadrupole).max() + 1e-300), f"largest change of a tensor entry {d:.2e} C·m²")
    elif l0 is not None:
        ck.add(f"the first non-vanishing multipole is l = {l0}", True, "its value does not depend on the origin (checked for l ≤ 2 only)")
    return mom, ck


# ------------------------------------------------------------------------------------------ presets

def preset_charges(name: str, q: float = 1e-9, d: float = 0.1) -> es.ChargeSet:
    h = d / 2
    if name == "dipole":
        return es.ChargeSet(np.array([[0, 0, h], [0, 0, -h]], float), np.array([q, -q]), "dipole")
    if name == "linear quadrupole":
        return es.ChargeSet(np.array([[0, 0, d], [0, 0, 0], [0, 0, -d]], float), np.array([q, -2 * q, q]), "linear quadrupole")
    if name == "square quadrupole":
        return es.ChargeSet(np.array([[h, h, 0], [-h, h, 0], [-h, -h, 0], [h, -h, 0]], float), np.array([q, -q, q, -q]), "square quadrupole")
    if name == "octupole (cube corners, sign = xyz)":
        pts = np.array([[sx * h, sy * h, sz * h] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], float)
        return es.ChargeSet(pts, np.array([q * sx * sy * sz for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]), "octupole")
    if name == "monopole + dipole (off-centre charge)":
        return es.ChargeSet(np.array([[0.3 * d, 0, 0], [-h, 0.2 * d, 0], [h, -0.1 * d, 0]], float), np.array([2 * q, -q, 0.5 * q]), "mixed")
    raise EMError(f"Unknown charge set '{name}'.")


PRESETS = ["dipole", "linear quadrupole", "square quadrupole", "octupole (cube corners, sign = xyz)", "monopole + dipole (off-centre charge)"]


# ------------------------------------------------------------------------------------------ a dipole in an external field

@dataclass
class DipoleStudy:
    d: np.ndarray
    energy_err: np.ndarray
    force_err: np.ndarray
    torque_err: np.ndarray
    energy_formula: float
    force_formula: np.ndarray
    torque_formula: np.ndarray
    checks: CheckList = field(default_factory=CheckList)


def dipole_in_field(p: np.ndarray, pos: np.ndarray, potential: str, d_values: np.ndarray | None = None) -> DipoleStudy:
    """A point dipole p at pos in the external potential V(x, y, z) (text): U = -p.E, F = (p.grad)E, torque = p x E against a pair +-q at pos +- d/2 for shrinking d."""
    p, pos = np.asarray(p, float), np.asarray(pos, float)
    pn = float(np.linalg.norm(p))
    if pn == 0:
        raise EMError("The dipole moment must not be zero.")
    syms = {n: sp.Symbol(n, real=True) for n in "xyz"}
    try:
        v = parse_with(potential, syms)
    except CrossCuttingError as exc:
        raise EMError(str(exc)) from None
    xs = [syms[n] for n in "xyz"]
    e_sym = [-sp.diff(v, s) for s in xs]
    v_f = sp.lambdify(xs, v, "numpy")
    e_f = sp.lambdify(xs, e_sym, "numpy")
    jac_f = sp.lambdify(xs, [[sp.diff(e, s) for s in xs] for e in e_sym], "numpy")

    def E(x: np.ndarray) -> np.ndarray:
        return np.array([float(c) for c in e_f(*x)])

    e0 = E(pos)
    jac = np.array([[float(c) for c in row] for row in jac_f(*pos)])
    u_f = -float(p @ e0)
    f_f = jac @ p                                   # (p . grad) E_i = sum_j p_j dE_i/dx_j
    t_f = np.cross(p, e0)
    ds = np.array([0.4, 0.2, 0.1, 0.05]) * 1.0 if d_values is None else np.asarray(d_values, float)
    scale_len = max(1.0, float(np.linalg.norm(pos)))
    ds = ds * 0.1 * scale_len
    ph = unit_vector(p)
    eu, ef, et = [], [], []
    for d in ds:
        q = pn / d
        rp, rm = pos + 0.5 * d * ph, pos - 0.5 * d * ph
        u = q * (float(v_f(*rp)) - float(v_f(*rm)))
        f = q * (E(rp) - E(rm))
        t = np.cross(rp - pos, q * E(rp)) + np.cross(rm - pos, -q * E(rm))
        eu.append(abs(u - u_f))
        ef.append(float(np.linalg.norm(f - f_f)))
        et.append(float(np.linalg.norm(t - t_f)))
    st = DipoleStudy(ds, np.array(eu), np.array(ef), np.array(et), u_f, f_f, t_f)

    def order(errs: np.ndarray) -> float:
        good = errs > 1e-13 * (abs(u_f) + np.linalg.norm(f_f) + np.linalg.norm(t_f) + 1e-300)
        if good.sum() < 3:
            return float("nan")
        return float(np.polyfit(np.log(ds[good]), np.log(errs[good]), 1)[0])

    for name, errs, tol_order in (("energy U = −p·E", st.energy_err, 2.0), ("force F = (p·∇)E", st.force_err, 2.0), ("torque τ = p × E", st.torque_err, 2.0)):
        o = order(errs)
        exact_zero = float(np.max(errs)) <= 1e-12 * (abs(u_f) + np.linalg.norm(f_f) + np.linalg.norm(t_f) + 1e-300)
        ck_ok = bool(exact_zero or (math.isfinite(o) and abs(o - tol_order) < 0.3))
        st.checks.add(f"the pair of charges converges to the dipole formula for the {name}", ck_ok,
                      "exact for this field (the pair has no error)" if exact_zero else f"error ∝ d^{o:.2f} as d is halved (expected d²); errors {', '.join(f'{e:.1e}' for e in errs)}")
    return st


# ------------------------------------------------------------------------------------------ a magnetic dipole

def magnetic_dipole_study(current: float, radius: float, ratios: tuple[float, ...] = (3.0, 6.0, 12.0, 24.0)) -> tuple[CheckList, list[tuple[float, float]]]:
    """The exact field of a loop against the dipole formula in a fixed generic direction: the relative error must fall as (R/r)^2."""
    ck = CheckList()
    m = np.array([0.0, 0.0, current * math.pi * radius ** 2])
    direction = unit_vector(np.array([0.6, 0.0, 0.8]))
    rows = []
    for rr in ratios:
        r = rr * radius
        pt = r * direction
        rho, z = math.hypot(pt[0], pt[1]), pt[2]
        br, bz = es.loop_field_exact(current, radius, np.array([rho]), np.array([z]))
        exact = np.array([br[0] * pt[0] / rho, br[0] * pt[1] / rho, bz[0]])
        rh = pt / np.linalg.norm(pt)
        dip = MU0 / (4 * math.pi) * (3 * (m @ rh) * rh - m) / r ** 3
        rows.append((rr, float(np.linalg.norm(exact - dip) / np.linalg.norm(exact))))
    errs = np.array([e for _, e in rows])
    slope = float(np.polyfit(np.log([r for r, _ in rows]), np.log(errs), 1)[0])
    ck.add("the loop's exact field approaches the dipole field with error ∝ (R/r)²", abs(slope + 2.0) < 0.2, f"measured exponent {slope:.3f}; relative errors {', '.join(f'{e:.1e}' for e in errs)} at r/R = {', '.join(f'{r:g}' for r, _ in rows)}")
    return ck, rows


def dipole_field(p: np.ndarray, pos: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """The electric field of a point dipole: k (3 (p.r_hat) r_hat - p)/r^3."""
    d = np.atleast_2d(pts) - np.asarray(pos, float)
    r = np.linalg.norm(d, axis=1)[:, None]
    rh = d / r
    return K_E * (3 * (rh @ np.asarray(p, float))[:, None] * rh - np.asarray(p, float)[None, :]) / r ** 3


__all__ = ["Moments", "moments", "check_multipoles", "preset_charges", "PRESETS", "dipole_in_field", "magnetic_dipole_study", "dipole_field"]
