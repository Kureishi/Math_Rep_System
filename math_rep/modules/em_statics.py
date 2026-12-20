"""
Electromagnetism, part 1: COULOMB AND BIOT-SAVART -- Streamlit-free, no LLM, SI units.

ELECTROSTATICS. E(r) = k sum_i q_i (r - r_i)/|r - r_i|^3 and V(r) = k sum_i q_i/|r - r_i|, a direct sum over point charges typed as rows `q x y z`.
Continuous charge (a segment, a ring, a disk, a shell, a ball) is turned into point charges by a quadrature rule (Gauss-Legendre along a line or a
radius, the trapezoid rule around a circle, the sphere rule of em_common), so one summation serves every geometry. Every distribution comes with its
CLOSED FORM (segment, ring axis, disk axis, shell, ball, infinite line and plane), and the checks compare the two at points that are not within a
few node spacings of the charge, where a quadrature of a singular integrand is not meaningful.

MAGNETOSTATICS. B(r) = (mu0 I / 4 pi) integral dl x (r - r') / |r - r'|^3 over a current path. Two representations, so each can check the other:
  * a POLYLINE is summed with the EXACT field of a straight segment, B = mu0 I/(4 pi d) [(b - p).t/|b - p| - (a - p).t/|a - p|] (t x rho_hat) -- no
    quadrature error, the only approximation is the shape of the path;
  * a CURVE r(t) given by three expressions (x(t), y(t), z(t)) is integrated with composite Gauss-Legendre panels using the exact derivative r'(t)
    (SymPy), which converges spectrally for a smooth path (a helix, a toroidal winding, a circle).
Loops, a stack of rings (an ideal solenoid), a Helmholtz pair, a long straight wire, a polygon and a toroidal winding are provided, each with closed
forms: the circular loop on its axis and EVERYWHERE (complete elliptic integrals K and E), the infinite wire, the finite solenoid on its axis, the
Helmholtz centre, the square loop.

CHECKS, none of which reuses the formula that produced the field:
  * Gauss's law: the flux of E through a closed sphere or box, computed by quadrature (refined until it stops changing), equals Q_enclosed / eps0 --
    and is ZERO for a surface that encloses nothing, however close the charges are;
  * E = -grad V: the field summed from the charges equals the numerical gradient of the summed potential; curl E = 0 and div E = 0 away from charges;
  * div B = 0 by central differences at random points, and zero net flux through closed surfaces that do not touch a wire;
  * curl B = 0 off the wires of a closed circuit, and Ampere's law: the circulation of B around a circle equals mu0 times the net current through it,
    where that current is counted from the GEOMETRY of the wires (signed piercings of the circle's disk), not from the field. An open path has
    nowhere for its current to go, so Ampere's law is skipped for it and the page says so.
The Coulomb and Biot-Savart sums are pure array arithmetic over (point, source) pairs and use the GPU when the job is large (modules/gpu.py).
"""
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import special

from math_rep.modules import gpu
from math_rep.modules.cc_common import CrossCuttingError, parse_with
from math_rep.modules.em_common import (EPS0, Vec, K_E, MU0, CheckList, EMError, central_gradient, curl, divergence, gauss_legendre, gl_interval, orthonormal_frame,
                               parse_table, random_points_away_from, rel_err, sphere_quadrature, unit_vector)

PAIR_BUDGET = 1_500_000        # (point, source) pairs per chunk: bounds the memory of the broadcast arrays


# ------------------------------------------------------------------------------------------ charges and the Coulomb sum

@dataclass
class ChargeSet:
    pos: np.ndarray                       # (N, 3) metres
    q: np.ndarray                         # (N,) coulombs
    label: str = ""
    spacing: float = 0.0                  # the typical distance between neighbouring nodes of a discretised distribution (0 for point charges)

    @property
    def n(self) -> int:
        return int(len(self.q))

    @property
    def total(self) -> float:
        return float(np.sum(self.q))

    def merged(self, other: "ChargeSet") -> "ChargeSet":
        return ChargeSet(np.vstack([self.pos, other.pos]), np.concatenate([self.q, other.q]), self.label or other.label, max(self.spacing, other.spacing))


def parse_charges(text: str) -> ChargeSet:
    """Point charges from lines `q x y z` (coulombs, metres; commas or spaces; a # starts a comment)."""
    rows = parse_table(text, 4, "Charges")
    if len(rows) > 5000:
        raise EMError("At most 5000 point charges.")
    pos = rows[:, 1:4]
    if len(rows) > 1:
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1) + np.eye(len(rows)) * 1e300
        if float(d.min()) < 1e-12 * max(1.0, float(np.abs(pos).max())):
            raise EMError("Two charges sit at the same point; their field is singular there. Move one or merge them into one charge.")
    return ChargeSet(pos.copy(), rows[:, 0].copy(), "typed charges")


def _chunks(m: int, n: int) -> list[tuple[int, int]]:
    step = max(1, PAIR_BUDGET // max(1, n))
    return [(s, min(s + step, m)) for s in range(0, m, step)]


def coulomb(charges: ChargeSet, pts: np.ndarray, soft: float = 0.0, backend: gpu.Backend | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(E, V): the electric field (M, 3) in V/m and the potential (M,) in V at the points, by direct summation.
    `soft` is a softening length added in quadrature to the distance (0 = exact point charges); a field point ON a charge then gives inf/nan."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    if pts.shape[1] != 3:
        raise EMError("Field points need three coordinates.")
    m, n = pts.shape[0], charges.n
    backend = backend or gpu.select(m * n, "field_pairs")
    soft2 = float(soft) ** 2

    def run(xp):
        pos, q = xp.asarray(charges.pos), xp.asarray(charges.q)
        sx, sy, sz = pos[:, 0], pos[:, 1], pos[:, 2]
        e_out, v_out = [], []
        for lo, hi in _chunks(m, n):
            p = xp.asarray(pts[lo:hi])
            dx, dy, dz = p[:, 0:1] - sx[None, :], p[:, 1:2] - sy[None, :], p[:, 2:3] - sz[None, :]      # (chunk, n) each: no (chunk, n, 3) temporaries
            r2 = dx * dx + dy * dy + dz * dz + soft2
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = r2 ** -0.5
                w = q[None, :] * inv * inv * inv
                e_out.append(K_E * xp.stack([(w * dx).sum(1), (w * dy).sum(1), (w * dz).sum(1)], axis=1))
                v_out.append(K_E * (q[None, :] * inv).sum(1))
        return gpu.to_host(xp.concatenate(e_out)), gpu.to_host(xp.concatenate(v_out))

    return gpu.attempt(backend, lambda: run(backend.xp), lambda: run(np))


def electrostatic_energy(charges: ChargeSet) -> float:
    """The interaction energy k sum_{i<j} q_i q_j / r_ij of the point charges, in joules (self-energies are not included)."""
    if charges.n < 2:
        return 0.0
    d = np.linalg.norm(charges.pos[:, None, :] - charges.pos[None, :, :], axis=-1)
    iu = np.triu_indices(charges.n, 1)
    return float(K_E * np.sum(charges.q[iu[0]] * charges.q[iu[1]] / d[iu]))


# ------------------------------------------------------------------------------------------ continuous distributions as point charges

def line_charges(a: Vec, b: Vec, total: float, n: int = 400) -> ChargeSet:
    """A uniformly charged straight segment from a to b: n Gauss-Legendre nodes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    if length <= 0:
        raise EMError("The segment has zero length.")
    x, w = gauss_legendre(n)
    t = 0.5 * (x + 1.0)
    return ChargeSet(a[None, :] + t[:, None] * (b - a)[None, :], total * 0.5 * w, "uniform line charge", length / n)


def ring_charges(center: Vec, radius: float, axis: Vec, total: float, n: int = 720) -> ChargeSet:
    """A uniformly charged ring: n equal charges (the trapezoid rule, exponentially accurate for a smooth integrand)."""
    if radius <= 0:
        raise EMError("The ring radius must be positive.")
    e1, e2, _ = orthonormal_frame(np.asarray(axis, float))
    th = (np.arange(n) + 0.5) * (2 * math.pi / n)
    pos = np.asarray(center, float)[None, :] + radius * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])
    return ChargeSet(pos, np.full(n, total / n), "uniform ring", 2 * math.pi * radius / n)


def disk_charges(center: Vec, radius: float, axis: Vec, total: float, n_r: int = 60, n_phi: int = 180) -> ChargeSet:
    """A uniformly charged disk: Gauss-Legendre in the radius (weight s ds, so the charge density is uniform) times the trapezoid rule in the angle."""
    if radius <= 0:
        raise EMError("The disk radius must be positive.")
    e1, e2, _ = orthonormal_frame(np.asarray(axis, float))
    s, w = gl_interval(0.0, radius, n_r)
    th = (np.arange(n_phi) + 0.5) * (2 * math.pi / n_phi)
    sig = total / (math.pi * radius ** 2)
    ss, tt = np.meshgrid(s, th, indexing="ij")
    pos = np.asarray(center, float)[None, :] + (ss * np.cos(tt)).reshape(-1, 1) * e1[None, :] + (ss * np.sin(tt)).reshape(-1, 1) * e2[None, :]
    q = (sig * (w * s)[:, None] * (2 * math.pi / n_phi) * np.ones_like(tt)).reshape(-1)
    return ChargeSet(pos, q, "uniform disk", radius / n_r)


def shell_charges(center: Vec, radius: float, total: float, n_theta: int = 48) -> ChargeSet:
    """A uniformly charged spherical shell (the sphere rule: exact for the low harmonics that matter)."""
    if radius <= 0:
        raise EMError("The shell radius must be positive.")
    normals, w = sphere_quadrature(n_theta)
    return ChargeSet(np.asarray(center, float)[None, :] + radius * normals, total * w / (4 * math.pi), "uniform spherical shell", radius * math.sqrt(4 * math.pi / len(w)))


def ball_charges(center: Vec, radius: float, total: float, n_r: int = 24, n_theta: int = 24) -> ChargeSet:
    """A uniformly charged solid ball: Gauss-Legendre in the radius with weight r^2, the sphere rule in the angles."""
    if radius <= 0:
        raise EMError("The ball radius must be positive.")
    r, wr = gl_interval(0.0, radius, n_r)
    normals, ws = sphere_quadrature(n_theta)
    vol = 4.0 / 3.0 * math.pi * radius ** 3
    pos = (np.asarray(center, float)[None, None, :] + r[:, None, None] * normals[None, :, :]).reshape(-1, 3)
    q = (total / vol * (wr * r ** 2)[:, None] * ws[None, :]).reshape(-1)
    return ChargeSet(pos, q, "uniform ball", radius / n_r)


# ------------------------------------------------------------------------------------------ closed forms (electrostatics)

def point_field(q: float, pos: Vec, pts: np.ndarray) -> np.ndarray:
    d = np.atleast_2d(pts) - np.asarray(pos, float)[None, :]
    return K_E * q * d / np.linalg.norm(d, axis=1)[:, None] ** 3


def segment_field(lam: float, a: Vec, b: Vec, pts: np.ndarray) -> np.ndarray:
    """The exact field of a uniformly charged segment (charge per length lam) at points not on its line:
    E_rho = k lam/rho [u2/sqrt(rho^2 + u2^2) - u1/sqrt(rho^2 + u1^2)],  E_t = k lam [1/sqrt(rho^2 + u2^2) - 1/sqrt(rho^2 + u1^2)],  u = coordinate along the segment minus the field point's."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    t = (b - a) / length
    p = np.atleast_2d(pts) - a[None, :]
    s = p @ t
    rho_vec = p - s[:, None] * t[None, :]
    rho = np.linalg.norm(rho_vec, axis=1)
    u1, u2 = -s, length - s
    with np.errstate(divide="ignore", invalid="ignore"):
        e_rho = np.where(rho > 1e-14 * length, K_E * lam / rho * (u2 / np.hypot(rho, u2) - u1 / np.hypot(rho, u1)), 0.0)
        rho_hat = np.where(rho[:, None] > 1e-14 * length, rho_vec / rho[:, None], 0.0)
    e_t = K_E * lam * (1.0 / np.hypot(rho, u2) - 1.0 / np.hypot(rho, u1))
    return e_rho[:, None] * rho_hat + e_t[:, None] * t[None, :]


def ring_axis_field(total: float, radius: float, z: np.ndarray | float) -> np.ndarray | float:
    """E_z on the axis of a uniformly charged ring: k Q z / (R^2 + z^2)^(3/2)."""
    z = np.asarray(z, float)
    return K_E * total * z / (radius ** 2 + z ** 2) ** 1.5


def disk_axis_field(total: float, radius: float, z: np.ndarray | float) -> np.ndarray | float:
    """E_z on the axis of a uniformly charged disk: sigma/(2 eps0) (sign(z) - z/sqrt(z^2 + R^2))."""
    z = np.asarray(z, float)
    sig = total / (math.pi * radius ** 2)
    return sig / (2 * EPS0) * (np.sign(z) - z / np.sqrt(z ** 2 + radius ** 2))


def sphere_radial_field(total: float, radius: float, r: np.ndarray | float, kind: str = "ball") -> np.ndarray | float:
    """E_r of a uniformly charged ball (k Q r/R^3 inside) or shell (0 inside); k Q / r^2 outside both."""
    r = np.asarray(r, float)
    inside = K_E * total * r / radius ** 3 if kind == "ball" else np.zeros_like(r)
    return np.where(r < radius, inside, K_E * total / np.maximum(r, 1e-300) ** 2)


def infinite_line_field(lam: float, rho: np.ndarray | float) -> np.ndarray | float:
    return lam / (2 * math.pi * EPS0 * np.asarray(rho, float))


def infinite_plane_field(sigma: float) -> float:
    return sigma / (2 * EPS0)


# ------------------------------------------------------------------------------------------ Gauss's law by numerical flux

def flux_through_sphere(field: Callable[[np.ndarray], np.ndarray], center: Vec, radius: float, n_theta: int = 48) -> float:
    """The flux integral of F . n over a sphere, by the sphere rule."""
    normals, w = sphere_quadrature(n_theta)
    e = np.asarray(field(np.asarray(center, float)[None, :] + radius * normals))
    return float(radius ** 2 * np.sum(w * np.sum(e * normals, axis=1)))


def flux_through_box(field: Callable[[np.ndarray], np.ndarray], lo: Vec, hi: Vec, n: int = 40) -> float:
    """The flux of F out of the axis-aligned box [lo, hi]: Gauss-Legendre on each of the six faces."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    total = 0.0
    for axis in range(3):
        o1, o2 = [k for k in range(3) if k != axis]
        u, wu = gl_interval(lo[o1], hi[o1], n)
        v, wv = gl_interval(lo[o2], hi[o2], n)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        ww = wu[:, None] * wv[None, :]
        for side, sign in ((lo[axis], -1.0), (hi[axis], 1.0)):
            pts = np.zeros((uu.size, 3))
            pts[:, o1], pts[:, o2], pts[:, axis] = uu.ravel(), vv.ravel(), side
            total += sign * float(np.sum(ww.ravel() * np.asarray(field(pts))[:, axis]))
    return total


def converged_flux(measure: Callable[[int], float], sizes: Sequence[int] = (16, 32, 64, 128), rtol: float = 1e-9, scale: float = 1.0,
                   cost: Callable[[int], float] | None = None, budget: float = 6e7) -> tuple[float, bool, float]:
    """Refine a flux quadrature until two successive sizes agree to rtol * scale; returns (value, converged, last change).
    `cost(n)` (pairs evaluated at size n) stops the refinement before it exceeds `budget`: a surface that needs more is reported as not converged."""
    prev = measure(sizes[0])
    change = float("inf")
    for n in sizes[1:]:
        if cost is not None and cost(n) > budget:
            break
        cur = measure(n)
        change = abs(cur - prev)
        prev = cur
        if change <= rtol * scale:
            return cur, True, change
    return prev, False, change


def check_gauss(charges: ChargeSet, check: CheckList | None = None, soft: float = 0.0) -> CheckList:
    """Gauss's law through surfaces of several sizes and shapes: a sphere around every charge's neighbourhood, one around everything, a box, and one that encloses nothing."""
    ck = check if check is not None else CheckList()
    if charges.n == 0:
        return ck
    scale_q = float(np.sum(np.abs(charges.q))) + 1e-300
    centre = charges.pos.mean(axis=0)
    extent = float(np.max(np.linalg.norm(charges.pos - centre, axis=1)))
    ell = max(extent, charges.spacing, 1e-12)

    def efield(p: np.ndarray) -> np.ndarray:
        return coulomb(charges, p, soft, gpu.CPU)[0]

    def run(label: str, measure: Callable[[int], float], q_enc: float, sizes: Sequence[int], points_at: Callable[[int], int] | None = None) -> None:
        want = q_enc / EPS0
        pts_at = points_at or (lambda n: 2 * n * n)
        got, ok, change = converged_flux(measure, sizes, 1e-8, scale_q / EPS0, lambda n: pts_at(n) * charges.n)
        if not ok:
            ck.add(f"Gauss's law, {label}", False, f"the flux quadrature did not converge (last change {change:.2e}): a charge is too close to the surface for this rule")
            return
        err = abs(got - want) / (scale_q / EPS0)
        ck.add(f"Gauss's law, {label}", err < 1e-6, f"flux {got:.6e} V·m, Q_enc/ε0 = {want:.6e} V·m, difference {err:.1e} of the total |charge|/ε0")

    r_all = 2.0 * ell + 3 * charges.spacing
    run(f"sphere of radius {r_all:.3g} m around all the charges (Q = {charges.total:.4g} C)", lambda n: flux_through_sphere(efield, centre, r_all, n), charges.total, (8, 16, 32, 64, 128))
    far = centre + np.array([0.0, 0.0, 1.0]) * (r_all * 3.0)
    run("sphere that encloses no charge (the flux must vanish)", lambda n: flux_through_sphere(efield, far, 0.5 * r_all, n), 0.0, (8, 16, 32, 64, 128))
    lo, hi = centre - 1.5 * r_all, centre + 1.5 * r_all
    run("box around all the charges", lambda n: flux_through_box(efield, lo, hi, n), charges.total, (8, 16, 32, 64, 96), lambda n: 6 * n * n)
    if 1 < charges.n <= 60:
        # a sphere about one charge (radius a fraction of the distance to its nearest neighbour) must see that charge alone
        d = np.linalg.norm(charges.pos[:, None, :] - charges.pos[None, :, :], axis=-1) + np.eye(charges.n) * 1e300
        i = int(np.argmax(np.abs(charges.q)))
        near = float(d[i].min())
        if near > 1e-9:
            run(f"sphere of radius {0.4 * near:.3g} m around the largest charge only", lambda n: flux_through_sphere(efield, charges.pos[i], 0.4 * near, n), float(charges.q[i]), (8, 16, 32, 64, 128))
    return ck


def check_potential_field(charges: ChargeSet, seed: int = 1, soft: float = 0.0) -> CheckList:
    """E = -grad V (numerically), curl E = 0 and div E = 0 away from the charges: the field and the potential were summed separately."""
    ck = CheckList()
    if charges.n == 0:
        return ck
    centre = charges.pos.mean(axis=0)
    extent = max(float(np.max(np.linalg.norm(charges.pos - centre, axis=1))), charges.spacing * 4, 1e-9)
    pts = centre + random_points_away_from(charges.pos - centre, 8, 3.0 * extent, 1.0 * extent / max(1.0, charges.n ** (1 / 3)) + 0.2 * extent, seed)
    h = 1e-4 * extent

    def e_fn(p: np.ndarray) -> np.ndarray:
        return coulomb(charges, p, soft, gpu.CPU)[0]

    def v_fn(p: np.ndarray) -> np.ndarray:
        return coulomb(charges, p, soft, gpu.CPU)[1]

    e = e_fn(pts)
    grad_v = central_gradient(v_fn, pts, h)
    err = float(np.max(np.linalg.norm(e + grad_v, axis=1) / np.linalg.norm(e, axis=1)))
    ck.add("E = −∇V (the field summed from the charges against the numerical gradient of the summed potential)", err < 1e-6, f"largest relative difference over {len(pts)} points: {err:.2e}")
    c, cscale = curl(e_fn, pts, h)
    cerr = float(np.max(np.linalg.norm(c, axis=1) / cscale))
    ck.add("∇×E = 0 (an electrostatic field is conservative)", cerr < 1e-6, f"largest |curl E| / |∂E| = {cerr:.2e}")
    dv, dscale = divergence(e_fn, pts, h)
    derr = float(np.max(np.abs(dv) / dscale))
    ck.add("∇·E = 0 away from the charges", derr < 1e-6, f"largest |div E| / Σ|∂E_i/∂x_i| = {derr:.2e}")
    return ck


# ------------------------------------------------------------------------------------------ electric presets with their closed forms

@dataclass
class ElectricSystem:
    charges: ChargeSet
    title: str
    description: str
    closed_form: CheckList = field(default_factory=CheckList)
    probes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def build_electric_preset(kind: str, **p: float) -> ElectricSystem:
    """The named distribution with its closed-form comparison already evaluated at points where it is meaningful.
    kinds: ring, disk, segment, shell, ball (parameters: Q, R or L, optional counts)."""
    ck = CheckList()
    if kind == "ring":
        total, radius = p.get("Q", 1e-9), p.get("R", 0.1)
        cs = ring_charges((0, 0, 0), radius, (0, 0, 1), total)
        z = np.array([-2.0, -0.7, 0.2, 0.5, 1.0, 3.0]) * radius
        pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
        got = coulomb(cs, pts, 0.0, gpu.CPU)[0][:, 2]
        err = rel_err(got, ring_axis_field(total, radius, z))
        ck.add("on-axis field against k Q z/(R² + z²)^(3/2)", err < 1e-9, f"largest relative difference {err:.2e} at z/R = {', '.join(f'{v:g}' for v in z / radius)}")
        e0 = coulomb(cs, np.array([[0.0, 0.0, 0.0]]), 0.0, gpu.CPU)[0]
        ck.add("the field vanishes at the centre of the ring (symmetry)", float(np.linalg.norm(e0)) < 1e-9 * K_E * abs(total) / radius ** 2, f"|E(0)| = {np.linalg.norm(e0):.2e} V/m")
        return ElectricSystem(cs, "Uniformly charged ring", f"ring of radius {radius:g} m, Q = {total:g} C, axis z", ck, pts)
    if kind == "disk":
        total, radius = p.get("Q", 1e-9), p.get("R", 0.1)
        cs = disk_charges((0, 0, 0), radius, (0, 0, 1), total, 32, 96)
        z = np.array([-1.5, -0.5, 0.25, 0.6, 1.2, 4.0]) * radius
        pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
        got = coulomb(cs, pts, 0.0, gpu.CPU)[0][:, 2]
        err = rel_err(got, disk_axis_field(total, radius, z))
        ck.add("on-axis field against σ/(2ε0) (sign z − z/√(z² + R²))", err < 2e-4, f"largest relative difference {err:.2e} (the sum has {cs.n} nodes)")
        ck.add("close to a large disk the field tends to σ/(2ε0)", abs(float(disk_axis_field(total, radius, 1e-3 * radius)) / infinite_plane_field(total / (math.pi * radius ** 2)) - 1) < 2e-3, f"closed form at z = R/1000: {float(disk_axis_field(total, radius, 1e-3 * radius)):.5e} V/m vs σ/2ε0 = {infinite_plane_field(total / (math.pi * radius ** 2)):.5e} V/m")
        return ElectricSystem(cs, "Uniformly charged disk", f"disk of radius {radius:g} m, Q = {total:g} C, axis z", ck, pts)
    if kind == "segment":
        total, length = p.get("Q", 1e-9), p.get("L", 0.5)
        a, b = np.array([-length / 2, 0.0, 0.0]), np.array([length / 2, 0.0, 0.0])
        cs = line_charges(a, b, total)
        pts = np.array([[0.0, 0.3, 0.0], [0.4, 0.2, 0.1], [-0.7, -0.5, 0.3], [0.1, 0.0, 0.6], [1.2, 0.0, 0.0], [0.0, 2.0, 0.0]]) * max(length, 0.1) / 0.5
        got = coulomb(cs, pts, 0.0, gpu.CPU)[0]
        err = rel_err(got, segment_field(total / length, a, b, pts))
        ck.add("field against the closed form for a finite segment", err < 1e-9, f"largest relative difference {err:.2e} at {len(pts)} points")
        far = np.array([[0.0, 0.01 * length, 0.0]])
        ratio = float(segment_field(total / length, a, b, far)[0, 1] / infinite_line_field(total / length, 0.01 * length))
        ck.add("at a distance ρ ≪ L from the middle the field tends to λ/(2π ε0 ρ) (the infinite line)", abs(ratio - 1) < 1e-3, f"finite/infinite = {ratio:.6f} at ρ = L/100")
        return ElectricSystem(cs, "Uniformly charged segment", f"segment of length {length:g} m along x, Q = {total:g} C", ck, pts)
    if kind in ("shell", "ball"):
        total, radius = p.get("Q", 1e-9), p.get("R", 0.2)
        cs = shell_charges((0, 0, 0), radius, total, 32) if kind == "shell" else ball_charges((0, 0, 0), radius, total, 12, 12)
        rs = np.array([0.3, 0.6, 1.5, 2.0, 3.0] if kind == "shell" else [1.6, 2.0, 3.0]) * radius        # inside a ball the node sum is a model of a smooth density: only the shell's interior (exactly zero) is meaningful
        dirs = unit_vector(np.array([1.0, 2.0, -0.5]))
        pts = rs[:, None] * dirs[None, :]
        got = coulomb(cs, pts, 0.0, gpu.CPU)[0] @ dirs
        want = sphere_radial_field(total, radius, rs, kind)
        err = float(np.max(np.abs(got - want)) / np.max(np.abs(want)))
        ck.add("radial field against the closed form (" + ("outside: k Q/r²" if kind == "ball" else "inside: zero; outside: k Q/r²") + ")", err < 1e-3,
               f"largest difference {err:.2e} of the largest field, at r/R = {', '.join(f'{v:g}' for v in rs / radius)}")
        return ElectricSystem(cs, "Uniformly charged " + ("solid ball" if kind == "ball" else "spherical shell"), f"radius {radius:g} m, Q = {total:g} C", ck, pts)
    raise EMError(f"Unknown charge distribution '{kind}'.")


# ------------------------------------------------------------------------------------------ current paths

@dataclass
class Wire:
    kind: str                              # "polyline" (exact straight-segment sum) or "curve" (Gauss-Legendre quadrature of r(t))
    current: float                         # amperes, positive along the direction of travel
    vertices: np.ndarray                   # the geometry as a polyline (a fine sampling for a curve): used for clearances and Ampere piercings
    nodes: np.ndarray | None = None        # curve: quadrature points r(t_k)
    dl: np.ndarray | None = None           # curve: r'(t_k) w_k
    closed: bool = False
    far_return: bool = False               # an open path whose return lies so far away that Ampere's law holds to the stated accuracy near it
    label: str = ""

    @property
    def n_terms(self) -> int:
        return len(self.vertices) - 1 if self.kind == "polyline" else len(self.nodes if self.nodes is not None else [])


def _is_closed(v: np.ndarray) -> bool:
    scale = max(float(np.max(np.linalg.norm(v - v.mean(axis=0), axis=1))), 1e-300)
    return float(np.linalg.norm(v[0] - v[-1])) < 1e-9 * scale


def polyline_wire(vertices: np.ndarray, current: float, label: str = "polyline", far_return: bool = False) -> Wire:
    v = np.asarray(vertices, float)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 2:
        raise EMError("A path needs at least two vertices with three coordinates each.")
    seg = np.linalg.norm(np.diff(v, axis=0), axis=1)
    if np.any(seg <= 0):
        raise EMError("Two consecutive vertices coincide; remove the repeated vertex.")
    return Wire("polyline", float(current), v, closed=_is_closed(v), far_return=far_return, label=label)


def parse_path(text: str, current: float) -> Wire:
    """A polyline from lines `x y z`."""
    return polyline_wire(parse_table(text, 3, "Path"), current, "typed path")


def straight_wire(p0: Vec, p1: Vec, current: float, far_return: bool = False) -> Wire:
    return polyline_wire(np.array([p0, p1], float), current, "straight wire", far_return)


def loop_wire(center: Vec, radius: float, axis: Vec, current: float, n: int = 360) -> Wire:
    """A circular loop; the current runs counter-clockwise seen from the tip of the axis (B points along +axis inside). The trapezoid rule on a circle converges geometrically."""
    if radius <= 0:
        raise EMError("The loop radius must be positive.")
    e1, e2, _ = orthonormal_frame(np.asarray(axis, float))
    th = (np.arange(n) + 0.5) * (2 * math.pi / n)
    c = np.asarray(center, float)
    nodes = c[None, :] + radius * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])
    dl = radius * (2 * math.pi / n) * (-np.sin(th)[:, None] * e1[None, :] + np.cos(th)[:, None] * e2[None, :])
    t_v = np.linspace(0, 2 * math.pi, 361)
    verts = c[None, :] + radius * (np.cos(t_v)[:, None] * e1[None, :] + np.sin(t_v)[:, None] * e2[None, :])
    verts[-1] = verts[0]
    return Wire("curve", float(current), verts, nodes, dl, True, False, "circular loop")


def polygon_wire(vertices: np.ndarray, current: float, label: str = "polygon") -> Wire:
    v = np.asarray(vertices, float)
    if not np.allclose(v[0], v[-1]):
        v = np.vstack([v, v[0]])
    return polyline_wire(v, current, label)


def rectangle_wire(center: Vec, side_a: float, side_b: float, axis: Vec, current: float) -> Wire:
    e1, e2, _ = orthonormal_frame(np.asarray(axis, float))
    c = np.asarray(center, float)
    corners = [c + sx * side_a / 2 * e1 + sy * side_b / 2 * e2 for sx, sy in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
    return polygon_wire(np.array(corners), current, "rectangular loop")


def solenoid_rings(center: Vec, radius: float, length: float, turns: int, axis: Vec, current: float) -> list[Wire]:
    """An ideal solenoid as a stack of `turns` circular loops spaced uniformly along its length (each ring at the middle of its slice)."""
    if turns < 1 or length <= 0:
        raise EMError("A solenoid needs at least one turn and a positive length.")
    n = unit_vector(np.asarray(axis, float))
    c = np.asarray(center, float)
    zs = (np.arange(turns) + 0.5) * (length / turns) - length / 2
    return [loop_wire(c + z * n, radius, n, current, 120) for z in zs]


def helmholtz_pair(center: Vec, radius: float, separation: float, axis: Vec, current: float) -> list[Wire]:
    n = unit_vector(np.asarray(axis, float))
    c = np.asarray(center, float)
    return [loop_wire(c - 0.5 * separation * n, radius, n, current), loop_wire(c + 0.5 * separation * n, radius, n, current)]


def _symbols_for(names: Sequence[str]) -> dict[str, sp.Symbol]:
    return {n: sp.Symbol(n, real=True) for n in names}


def curve_wire(x_text: str, y_text: str, z_text: str, t0: float, t1: float, current: float, params: dict[str, float] | None = None, panels: int = 96, order: int = 8,
               label: str = "parametric path") -> Wire:
    """A path r(t) = (x(t), y(t), z(t)), t in [t0, t1]; the expressions may use `t` and the named constants in `params`.
    The line element r'(t) dt comes from exact differentiation; the integral from Gauss-Legendre panels."""
    if not t1 > t0:
        raise EMError("The parameter range must have t_end greater than t_start.")
    params = dict(params or {})
    for name in params:
        if not name.isidentifier() or name == "t":
            raise EMError(f"'{name}' cannot be used as a constant name.")
    syms = _symbols_for(["t", *params])
    t = syms["t"]
    try:
        exprs = [parse_with(s, syms) for s in (x_text, y_text, z_text)]
    except CrossCuttingError as exc:
        raise EMError(str(exc)) from None
    sub = {syms[k]: v for k, v in params.items()}
    exprs = [e.subs(sub) for e in exprs]
    fns = [sp.lambdify(t, e, "numpy") for e in exprs]
    dfns = [sp.lambdify(t, sp.diff(e, t), "numpy") for e in exprs]

    def ev(fs: list, tt: np.ndarray) -> np.ndarray:
        return np.stack([np.asarray(f(tt), dtype=float) * np.ones_like(tt) for f in fs], axis=-1)

    x, w = gauss_legendre(order)
    edges = np.linspace(t0, t1, panels + 1)
    tt = (0.5 * (edges[1:] - edges[:-1])[:, None] * x[None, :] + 0.5 * (edges[1:] + edges[:-1])[:, None]).reshape(-1)
    ww = (0.5 * (edges[1:] - edges[:-1])[:, None] * w[None, :]).reshape(-1)
    nodes, dl = ev(fns, tt), ev(dfns, tt) * ww[:, None]
    verts = ev(fns, np.linspace(t0, t1, 2001))
    if not (np.all(np.isfinite(nodes)) and np.all(np.isfinite(dl))):
        raise EMError("The path has a non-finite point or derivative somewhere in the parameter range.")
    return Wire("curve", float(current), verts, nodes, dl, _is_closed(verts), False, label)


def toroid_wire(major: float, minor: float, turns: int, current: float) -> Wire:
    """A toroidal coil: one closed winding of `turns` turns around a torus (major radius R, tube radius a), x = (R + a cos(N u)) cos u, y = (R + a cos(N u)) sin u, z = -a sin(N u), u in [0, 2 pi] (the sense of winding makes B point along +phi inside)."""
    if minor >= major or turns < 1:
        raise EMError("A toroid needs a tube radius smaller than the ring radius and at least one turn.")
    return curve_wire(f"({major} + {minor}*cos({turns}*t))*cos(t)", f"({major} + {minor}*cos({turns}*t))*sin(t)", f"-{minor}*sin({turns}*t)", 0.0, 2 * math.pi, current,
                      panels=max(96, 12 * turns), order=8, label=f"toroidal coil, {turns} turns")


# ------------------------------------------------------------------------------------------ the Biot-Savart sum

def _polyline_b(xp, pts, verts, current: float):
    a, b = verts[:-1], verts[1:]
    seg = b - a
    length = xp.sqrt((seg * seg).sum(-1))
    t = seg / length[:, None]
    out = []
    n = len(a)
    step = max(1, PAIR_BUDGET // max(1, n))
    for lo in range(0, pts.shape[0], step):
        p = pts[lo:lo + step]
        pa = p[:, None, :] - a[None, :, :]
        s = (pa * t[None, :, :]).sum(-1)
        rho = pa - s[..., None] * t[None, :, :]
        d2 = (rho * rho).sum(-1)
        r1 = xp.sqrt((pa * pa).sum(-1))
        pb = p[:, None, :] - b[None, :, :]
        r2 = xp.sqrt((pb * pb).sum(-1))
        with np.errstate(divide="ignore", invalid="ignore"):
            term = (length[None, :] - s) / r2 + s / r1
            cr = xp.cross(xp.broadcast_to(t[None, :, :], rho.shape), rho)
            contrib = xp.where((d2 > (1e-12 * length[None, :]) ** 2)[..., None], term[..., None] * cr / d2[..., None], 0.0)
        out.append(MU0 * current / (4 * math.pi) * contrib.sum(1))
    return xp.concatenate(out)


def _curve_b(xp, pts, nodes, dl, current: float):
    out = []
    n = len(nodes)
    step = max(1, PAIR_BUDGET // max(1, n))
    for lo in range(0, pts.shape[0], step):
        p = pts[lo:lo + step]
        r = p[:, None, :] - nodes[None, :, :]
        r3 = ((r * r).sum(-1)) ** 1.5
        cr = xp.cross(xp.broadcast_to(dl[None, :, :], r.shape), r)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(MU0 * current / (4 * math.pi) * (cr / r3[..., None]).sum(1))
    return xp.concatenate(out)


def b_field(wires: Sequence[Wire], pts: np.ndarray, backend: gpu.Backend | None = None) -> np.ndarray:
    """The magnetic flux density B (M, 3) in tesla at the points, summed over all the wires."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    if pts.shape[1] != 3:
        raise EMError("Field points need three coordinates.")
    pairs = pts.shape[0] * sum(w.n_terms for w in wires)
    backend = backend or gpu.select(pairs, "field_pairs")

    def run(xp):
        total = xp.zeros_like(xp.asarray(pts))
        p = xp.asarray(pts)
        for w in wires:
            if w.kind == "polyline":
                total = total + _polyline_b(xp, p, xp.asarray(w.vertices), w.current)
            else:
                assert w.nodes is not None and w.dl is not None
                total = total + _curve_b(xp, p, xp.asarray(w.nodes), xp.asarray(w.dl), w.current)
        return gpu.to_host(total)

    return gpu.attempt(backend, lambda: run(backend.xp), lambda: run(np))


# ------------------------------------------------------------------------------------------ closed forms (magnetostatics)

def infinite_wire_b(current: float, d: np.ndarray | float) -> np.ndarray | float:
    return MU0 * current / (2 * math.pi * np.asarray(d, float))


def loop_axis_b(current: float, radius: float, z: np.ndarray | float) -> np.ndarray | float:
    """B_z on the axis of a circular loop: mu0 I R^2 / (2 (R^2 + z^2)^(3/2))."""
    z = np.asarray(z, float)
    return MU0 * current * radius ** 2 / (2 * (radius ** 2 + z ** 2) ** 1.5)


def loop_field_exact(current: float, radius: float, rho: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(B_rho, B_z) of a circular loop at (rho, z) in the loop's frame, from the complete elliptic integrals K and E (valid everywhere off the wire)."""
    rho, z = np.asarray(rho, float), np.asarray(z, float)
    a = radius
    q = (a + rho) ** 2 + z ** 2
    m = 4 * a * rho / q
    k_, e_ = special.ellipk(m), special.ellipe(m)
    den = (a - rho) ** 2 + z ** 2
    bz = MU0 * current / (2 * math.pi) / np.sqrt(q) * (k_ + (a ** 2 - rho ** 2 - z ** 2) / den * e_)
    with np.errstate(divide="ignore", invalid="ignore"):
        brho = np.where(rho > 1e-12 * a, MU0 * current / (2 * math.pi) * z / (rho * np.sqrt(q)) * (-k_ + (a ** 2 + rho ** 2 + z ** 2) / den * e_), 0.0)
    return brho, bz


def solenoid_axis_b(current: float, radius: float, length: float, turns: float, z: np.ndarray | float) -> np.ndarray | float:
    """B_z on the axis of a continuously wound finite solenoid (turns per length n = turns/length)."""
    z = np.asarray(z, float)
    n = turns / length
    zp, zm = z + length / 2, z - length / 2
    return MU0 * n * current / 2 * (zp / np.sqrt(radius ** 2 + zp ** 2) - zm / np.sqrt(radius ** 2 + zm ** 2))


def square_loop_center_b(current: float, side: float) -> float:
    return 2 * math.sqrt(2) * MU0 * current / (math.pi * side)


# ------------------------------------------------------------------------------------------ geometry for the checks

def _segment_distance(points: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """The distance from each point to a polyline."""
    a, b = verts[:-1], verts[1:]
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(-1), 1e-300)
    best = np.full(len(points), np.inf)
    step = max(1, PAIR_BUDGET // max(1, len(a)))
    for lo in range(0, len(points), step):
        p = points[lo:lo + step]
        ap = p[:, None, :] - a[None, :, :]
        t = np.clip((ap * ab[None, :, :]).sum(-1) / ab2[None, :], 0.0, 1.0)
        d = np.linalg.norm(ap - t[..., None] * ab[None, :, :], axis=-1)
        best[lo:lo + step] = d.min(axis=1)
    return best


def clearance(wires: Sequence[Wire], points: np.ndarray) -> np.ndarray:
    """The distance from each point to the nearest wire."""
    cap = int(min(2001, max(48, 6000 // max(1, len(wires)))))

    def thin(v: np.ndarray) -> np.ndarray:         # a clearance test needs the shape, not every sample: a few thousand segments in all
        if len(v) <= cap:
            return v
        idx = np.unique(np.append(np.arange(0, len(v), int(math.ceil(len(v) / cap))), len(v) - 1))
        return v[idx]
    return np.min([_segment_distance(points, thin(w.vertices)) for w in wires], axis=0)


def bounding_scale(wires: Sequence[Wire]) -> tuple[np.ndarray, float]:
    v = np.vstack([w.vertices for w in wires])
    centre = 0.5 * (v.max(axis=0) + v.min(axis=0))
    return centre, max(float(np.max(np.linalg.norm(v - centre, axis=1))), 1e-9)


def enclosed_current(wires: Sequence[Wire], center: Vec, radius: float, normal: Vec) -> float:
    """The net current through the flat disk (centre, radius, normal), counted from the geometry: every segment of every wire that crosses the disk's plane
    inside the radius contributes I times the sign of its direction along the normal. Valid for closed paths."""
    n = unit_vector(np.asarray(normal, float))
    c = np.asarray(center, float)
    total = 0.0
    for w in wires:
        v = w.vertices
        d = (v - c) @ n
        a, b = v[:-1], v[1:]
        da, db = d[:-1], d[1:]
        cross = ((da <= 0) & (db > 0)) | ((da > 0) & (db <= 0))
        if not np.any(cross):
            continue
        t = da[cross] / (da[cross] - db[cross])
        pt = a[cross] + t[:, None] * (b[cross] - a[cross])
        inside = np.linalg.norm(pt - c, axis=1) < radius
        total += w.current * float(np.sum(np.sign(db[cross] - da[cross])[inside]))
    return total


def circulation(wires: Sequence[Wire], center: Vec, radius: float, normal: Vec, n: int = 256) -> float:
    """The line integral of B around the circle (centre, radius, normal), counter-clockwise about the normal (trapezoid rule)."""
    e1, e2, nn = orthonormal_frame(np.asarray(normal, float))
    th = np.arange(n) * (2 * math.pi / n)
    c = np.asarray(center, float)
    pts = c[None, :] + radius * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])
    tang = -np.sin(th)[:, None] * e1[None, :] + np.cos(th)[:, None] * e2[None, :]
    b = b_field(wires, pts, gpu.CPU)
    return float(radius * (2 * math.pi / n) * np.sum(np.sum(b * tang, axis=1)))


def _path_point(verts: np.ndarray, frac: float) -> tuple[np.ndarray, np.ndarray]:
    """The point at the given fraction of the arc length of a polyline, and the unit tangent there."""
    seg = np.linalg.norm(np.diff(verts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    target = frac * cum[-1]
    k = int(min(np.searchsorted(cum, target, side="right") - 1, len(seg) - 1))
    u = (target - cum[k]) / seg[k]
    return verts[k] + u * (verts[k + 1] - verts[k]), (verts[k + 1] - verts[k]) / seg[k]


def _circle_points(center: np.ndarray, radius: float, normal: np.ndarray, n: int = 96) -> np.ndarray:
    e1, e2, _ = orthonormal_frame(normal)
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return center[None, :] + radius * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])


def ampere_circles(wires: Sequence[Wire], max_circles: int = 3) -> list[tuple[str, np.ndarray, float, np.ndarray, float]]:
    """Circles on which to test Ampere's law: (label, centre, radius, normal, enclosed current). They are chosen to clear the wires (a circle that
    passes close to a wire samples a field that varies too fast for the quadrature), to LINK current where the geometry allows it (a circle around a wire,
    centred on it and perpendicular to it) and to include one that links none, where the circulation must vanish."""
    centre, ell = bounding_scale(wires)
    cands: list[tuple[str, np.ndarray, float, np.ndarray]] = []
    far = all(w.far_return for w in wires)
    for k, w in enumerate(wires[:3]):
        for frac in (0.5, 0.25, 0.75):
            c, t = _path_point(w.vertices, frac)
            for fr in ((0.01, 0.03) if far else (0.35, 0.18, 0.08)):
                cands.append((f"around wire {k + 1} (at {int(frac * 100)} % of its length)", c, fr * ell, t))
    for rad in (0.35, 0.7, 1.6, 3.0):
        for ax, name in (((0, 0, 1), "z"), ((0, 1, 0), "y"), ((1, 0, 0), "x")):
            cands.append((f"about the {name} axis through the centre", centre, rad * ell if not far else 0.02 * rad * ell, np.array(ax, float)))
    linked: list = []
    empty: list = []
    for label, c, r, nrm in cands:
        if float(np.min(clearance(wires, _circle_points(c, r, nrm, 48)))) < 0.2 * r:
            continue
        i_enc = enclosed_current(wires, c, r, nrm)
        (linked if abs(i_enc) > 1e-12 * max(1.0, sum(abs(w.current) for w in wires)) else empty).append((label, c, r, nrm, i_enc))
        if len(linked) >= max_circles and empty:
            break
    return (linked[: max_circles - 1] + empty[:1] + linked[max_circles - 1:])[:max_circles] if empty else linked[:max_circles]


def check_magnetic(wires: Sequence[Wire], seed: int = 2) -> CheckList:
    """div B = 0, zero flux through a closed sphere, curl B = 0 off a closed circuit, and Ampere's law around circles chosen to clear (and where possible link) the wires."""
    ck = CheckList()
    if not wires:
        return ck
    centre, ell = bounding_scale(wires)
    h = 2e-4 * ell

    def bf(p: np.ndarray) -> np.ndarray:
        return b_field(wires, p, gpu.CPU)

    rng = np.random.default_rng(seed)
    cand = centre + rng.normal(size=(400, 3)) * ell * 1.2
    ok = cand[clearance(wires, cand) > 0.12 * ell][:8]
    if len(ok) < 3:
        ck.add("div B = 0", False, "could not find field points clear of the wires")
        return ck
    dv, sc = divergence(bf, ok, h)
    err = float(np.max(np.abs(dv) / sc))
    ck.add("∇·B = 0 (central differences at random points off the wires)", err < 1e-5, f"largest |div B| / Σ|∂B_i/∂x_i| = {err:.2e} over {len(ok)} points")
    # Gauss's law for magnetism: a sphere that encloses part of a wire still has zero net flux (field lines have no ends)
    r_s = 1.4 * ell
    normals, w = sphere_quadrature(24)
    sphere_pts = centre[None, :] + r_s * normals
    if float(np.min(clearance(wires, sphere_pts))) > 0.05 * ell:
        b_s = bf(sphere_pts)
        flux = float(r_s ** 2 * np.sum(w * np.sum(b_s * normals, axis=1)))
        mag = float(r_s ** 2 * np.sum(w * np.linalg.norm(b_s, axis=1)))
        ck.add("zero net magnetic flux through a closed sphere (there are no magnetic charges)", abs(flux) < 1e-5 * mag + 1e-300, f"net flux {flux:.2e} Wb against ∮|B| dA = {mag:.2e} Wb")
    if all(wi.closed for wi in wires):
        c, cs = curl(bf, ok, h)
        cerr = float(np.max(np.linalg.norm(c, axis=1) / cs))
        ck.add("∇×B = 0 off the wires of a closed circuit", cerr < 1e-5, f"largest |curl B| / |∂B| = {cerr:.2e}")
    if all(wi.closed or wi.far_return for wi in wires):
        circles = ampere_circles(wires)
        scale_i = sum(abs(wi.current) for wi in wires)
        tol = 1e-6 if all(wi.closed for wi in wires) else 5e-4
        for label, c, r, nrm, i_enc in circles:
            circ = circulation(wires, c, r, nrm)
            ck.add(f"Ampère's law, circle of radius {r:.3g} m {label}", abs(circ - MU0 * i_enc) < tol * MU0 * max(scale_i, abs(i_enc)),
                   f"∮B·dl = {circ:.6e} T·m; μ0 I_enc = {MU0 * i_enc:.6e} T·m (I_enc = {i_enc:.6g} A, counted from the geometry of the wires)")
        if not circles:
            ck.add("Ampère's law", False, "no circle could be placed that clears the wires")
    else:
        ck.add("Ampère's law and ∇×B = 0 are skipped: the path is OPEN", True, "current has nowhere to go at the ends (∇·J ≠ 0), so ∇×B = μ0 J does not hold; close the circuit to test it")
    return ck


# ------------------------------------------------------------------------------------------ magnetic presets with closed forms

@dataclass
class MagneticSystem:
    wires: list[Wire]
    title: str
    description: str
    closed_form: CheckList = field(default_factory=CheckList)
    probes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def build_magnetic_preset(kind: str, **p: float) -> MagneticSystem:
    """kinds: loop, wire, helmholtz, solenoid, square, toroid. Parameters I (A), R or a (m), and counts."""
    ck = CheckList()
    cur = p.get("I", 1.0)
    if kind == "loop":
        radius = p.get("R", 0.1)
        w = loop_wire((0, 0, 0), radius, (0, 0, 1), cur)
        z = np.array([-1.5, -0.4, 0.0, 0.3, 1.0, 2.5]) * radius
        axis = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
        err = rel_err(b_field([w], axis, gpu.CPU)[:, 2], loop_axis_b(cur, radius, z))
        ck.add("on-axis field against μ0 I R²/(2 (R² + z²)^(3/2))", err < 1e-12, f"largest relative difference {err:.2e}")
        rho = np.array([0.2, 0.5, 0.8, 1.3, 2.0, 0.6]) * radius
        zz = np.array([0.1, 0.4, -0.3, 0.5, -0.8, 1.5]) * radius
        pts = np.stack([rho, np.zeros_like(rho), zz], axis=1)
        b = b_field([w], pts, gpu.CPU)
        br, bz = loop_field_exact(cur, radius, rho, zz)
        err2 = max(rel_err(b[:, 0], br, 1e-300 + 1e-12 * float(np.max(np.abs(br)))), rel_err(b[:, 2], bz))
        ck.add("off-axis field against the elliptic-integral closed form (B_ρ and B_z)", err2 < 1e-10, f"largest relative difference {err2:.2e} at {len(rho)} points off the axis")
        poly = polyline_wire(np.array([[radius * math.cos(a), radius * math.sin(a), 0.0] for a in np.linspace(0, 2 * math.pi, 181)]), cur)
        poly.vertices[-1] = poly.vertices[0]
        b2 = b_field([poly], pts, gpu.CPU)
        err3 = rel_err(b2, b, 1e-300)
        ck.add("the exact straight-segment sum for a 180-gon agrees with the circle's quadrature", err3 < 1e-3, f"largest relative difference {err3:.2e} (a polygon with 180 sides has O(1/N²) shape error)")
        return MagneticSystem([w], "Circular current loop", f"R = {radius:g} m, I = {cur:g} A, axis z", ck, axis)
    if kind == "wire":
        length = p.get("L", 400.0)
        w = straight_wire((0, 0, -length / 2), (0, 0, length / 2), cur, far_return=True)
        d = np.array([0.05, 0.2, 1.0, 3.0])
        pts = np.stack([d, np.zeros_like(d), np.zeros_like(d)], axis=1)
        b = b_field([w], pts, gpu.CPU)
        err = rel_err(b[:, 1], infinite_wire_b(cur, d))
        ck.add("field against μ0 I/(2π d) at the middle of a very long wire", err < 1e-4, f"largest relative difference {err:.2e} (the wire is {length:g} m long; the finite-length effect is of order (d/L)²)")
        ck.add("the field circles the wire (B has no component along the wire or along the radius)", float(np.max(np.abs(b[:, [0, 2]]))) < 1e-9 * float(np.max(np.abs(b[:, 1]))), f"largest B_x, B_z = {np.max(np.abs(b[:, [0, 2]])):.1e} T")
        return MagneticSystem([w], "Long straight wire", f"I = {cur:g} A along +z (a {length:g} m segment stands in for an infinite wire)", ck, pts)
    if kind == "helmholtz":
        radius = p.get("R", 0.1)
        ws = helmholtz_pair((0, 0, 0), radius, radius, (0, 0, 1), cur)
        z = np.linspace(-0.5, 0.5, 11) * radius
        axis = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
        got = b_field(ws, axis, gpu.CPU)[:, 2]
        want = loop_axis_b(cur, radius, z - radius / 2) + loop_axis_b(cur, radius, z + radius / 2)
        ck.add("on-axis field against the sum of two on-axis loop formulas", rel_err(got, want) < 1e-12, f"largest relative difference {rel_err(got, want):.2e}")
        b0 = float(got[5])
        ck.add("the centre field is (4/5)^(3/2) μ0 I/R", abs(b0 / ((0.8) ** 1.5 * MU0 * cur / radius) - 1) < 1e-12, f"B(0) = {b0:.8e} T, formula {(0.8) ** 1.5 * MU0 * cur / radius:.8e} T")
        hh = 0.02 * radius
        pp = np.array([[0, 0, -hh], [0, 0, 0.0], [0, 0, hh]])
        bb = b_field(ws, pp, gpu.CPU)[:, 2]
        curvature = (bb[0] - 2 * bb[1] + bb[2]) / hh ** 2
        ref_curv = MU0 * cur / radius ** 3
        ck.add("the second derivative of B_z vanishes at the centre (the defining property of a Helmholtz pair)", abs(curvature) < 1e-3 * ref_curv, f"d²B/dz² = {curvature:.2e} T/m², against the scale μ0 I/R³ = {ref_curv:.2e}")
        return MagneticSystem(ws, "Helmholtz pair", f"two loops of radius {radius:g} m a distance R apart, I = {cur:g} A each", ck, axis)
    if kind == "solenoid":
        radius, length, turns = p.get("R", 0.05), p.get("L", 0.4), int(p.get("N", 80))
        ws = solenoid_rings((0, 0, 0), radius, length, turns, (0, 0, 1), cur)
        z = np.array([-0.6, -0.25, 0.0, 0.2, 0.45, 0.8]) * length
        axis = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
        got = b_field(ws, axis, gpu.CPU)[:, 2]
        zs = (np.arange(turns) + 0.5) * (length / turns) - length / 2
        want = sum(loop_axis_b(cur, radius, z - zk) for zk in zs)
        ck.add("on-axis field against the exact sum of the rings' axis formulas", rel_err(got, want) < 1e-11, f"largest relative difference {rel_err(got, want):.2e}")
        cont = solenoid_axis_b(cur, radius, length, turns, z)
        e_c = rel_err(got, cont)
        ck.add("on-axis field against the continuous-winding formula (μ0 n I/2)(cosθ₁ − cosθ₂)", e_c < 3e-3, f"largest relative difference {e_c:.2e} (rings versus a continuous sheet: O(1/N²))")
        ideal = MU0 * turns / length * cur
        mid = float(got[2])
        ck.add("the field at the centre approaches μ0 n I for a long solenoid", abs(mid / ideal - cos_half_angle(radius, length) ) < 3e-3, f"B(0) = {mid:.6e} T, μ0 n I = {ideal:.6e} T, ratio {mid / ideal:.5f} (finite-length factor L/√(L²+4R²) = {cos_half_angle(radius, length):.5f})")
        return MagneticSystem(ws, "Solenoid (a stack of rings)", f"{turns} rings, radius {radius:g} m, length {length:g} m, I = {cur:g} A each", ck, axis)
    if kind == "square":
        side = p.get("a", 0.2)
        w = rectangle_wire((0, 0, 0), side, side, (0, 0, 1), cur)
        pt = np.array([[0.0, 0.0, 0.0]])
        b0 = float(b_field([w], pt, gpu.CPU)[0, 2])
        ck.add("the centre field is 2√2 μ0 I/(π a)", abs(b0 / square_loop_center_b(cur, side) - 1) < 1e-12, f"B(0) = {b0:.8e} T, formula {square_loop_center_b(cur, side):.8e} T")
        return MagneticSystem([w], "Square current loop", f"side {side:g} m, I = {cur:g} A", ck, pt)
    if kind == "toroid":
        major, minor, turns = p.get("R", 0.3), p.get("a", 0.05), int(p.get("N", 40))
        w = toroid_wire(major, minor, turns, cur)
        s = np.array([-0.5, 0.0, 0.5]) * minor + major
        pts = np.stack([s, np.zeros_like(s), np.zeros_like(s)], axis=1)
        b = b_field([w], pts, gpu.CPU)
        want = MU0 * turns * cur / (2 * math.pi * s)
        phi_comp = b[:, 1]
        err = rel_err(phi_comp, want)
        ck.add("inside the tube B = μ0 N I/(2π s) (Ampère's law for an ideal toroid)", err < 0.1, f"relative difference {err:.2e} at s = {', '.join(f'{v:.3g}' for v in s)} m (a coil of {turns} turns has a ripple of this size)")
        outside = b_field([w], np.array([[major + 3 * minor, 0, 0], [0.5 * major - 0.0, 0, 0]]), gpu.CPU)
        inner = float(np.linalg.norm(outside[1]))
        ck.add("the field outside the tube is small compared with the field inside", inner < 0.1 * float(np.abs(phi_comp).max()), f"|B| outside {inner:.2e} T, inside {np.abs(phi_comp).max():.2e} T")
        return MagneticSystem([w], "Toroidal coil", f"R = {major:g} m, tube radius {minor:g} m, {turns} turns, I = {cur:g} A", ck, pts)
    raise EMError(f"Unknown current system '{kind}'.")


def cos_half_angle(radius: float, length: float) -> float:
    """L/sqrt(L^2 + 4 R^2): the centre-field factor of a finite solenoid."""
    return length / math.sqrt(length ** 2 + 4 * radius ** 2)


# ------------------------------------------------------------------------------------------ field lines and slices

def trace_lines(field_fn: Callable[[np.ndarray], np.ndarray], seeds: np.ndarray, step: float, max_steps: int = 600, bound: float = 10.0,
                stop_points: np.ndarray | None = None, stop_radius: float = 0.0, both: bool = False) -> list[np.ndarray]:
    """Field lines by fourth-order Runge-Kutta in arc length (the direction of the field, normalised). A line stops after max_steps, when it leaves the
    ball of radius `bound` about the origin, or when it comes within `stop_radius` of one of `stop_points` (a charge)."""
    lines = []
    for sgn in ((1.0, -1.0) if both else (1.0,)):
        for s in np.atleast_2d(seeds):
            p = np.array(s, float)
            pts = [p.copy()]
            for _ in range(max_steps):
                def f(x: np.ndarray) -> np.ndarray:
                    v = np.asarray(field_fn(x[None, :]))[0]
                    nv = float(np.linalg.norm(v))
                    return sgn * v / nv if nv > 0 and math.isfinite(nv) else np.zeros(3)
                k1 = f(p)
                if not np.any(k1):
                    break
                k2 = f(p + 0.5 * step * k1)
                k3 = f(p + 0.5 * step * k2)
                k4 = f(p + step * k3)
                p = p + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                pts.append(p.copy())
                if np.linalg.norm(p) > bound:
                    break
                if stop_points is not None and stop_radius > 0 and float(np.min(np.linalg.norm(stop_points - p, axis=1))) < stop_radius:
                    break
            lines.append(np.array(pts))
    return lines


def plane_crossings(wires: Sequence[Wire], plane: str, offset: float) -> list[tuple[float, float, float]]:
    """Where the wires cross the plane 'xy', 'xz' or 'yz' at the given offset along the third axis: (u, v, +1 if the current comes OUT of the page, -1 if it goes in),
    with u to the right and v up (so 'out of the page' is u x v: +z for xy, -y for xz, +x for yz)."""
    idx = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
    if plane not in idx:
        raise EMError("The plane must be xy, xz or yz.")
    a, b, c = idx[plane]
    flip = -1.0 if plane == "xz" else 1.0
    out = []
    for w in wires:
        v = w.vertices
        d = v[:, c] - offset
        for k in np.flatnonzero(((d[:-1] <= 0) & (d[1:] > 0)) | ((d[:-1] > 0) & (d[1:] <= 0))):
            t = d[k] / (d[k] - d[k + 1])
            p = v[k] + t * (v[k + 1] - v[k])
            out.append((float(p[a]), float(p[b]), flip * float(np.sign(d[k + 1] - d[k])) * (1.0 if w.current >= 0 else -1.0)))
    return out


def slice_grid(plane: str, offset: float, half_width: float, n: int, centre: Vec = (0, 0, 0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(u, v, points): a regular n x n grid in the plane 'xy', 'xz' or 'yz' at the given offset along the third axis; points has shape (n*n, 3), row-major in (v, u)."""
    u = np.linspace(-half_width, half_width, n)
    uu, vv = np.meshgrid(u, u)
    pts = np.zeros((n * n, 3))
    idx = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
    if plane not in idx:
        raise EMError("The plane must be xy, xz or yz.")
    a, b, c = idx[plane]
    pts[:, a], pts[:, b], pts[:, c] = uu.ravel(), vv.ravel(), offset
    pts += np.asarray(centre, float)[None, :] * np.array([1.0 if k != c else 0.0 for k in range(3)])[None, :]
    return u, u.copy(), pts

