"""
Analytical mechanics, part 2: RIGID BODIES -- Streamlit-free, SI-agnostic (any consistent units).

INERTIA TENSORS. From point masses (`m x y z` lines) or from solid shapes (sphere, shell, cuboid, cylinder, ellipsoid, thin disk, thin rod). Every shape has its CLOSED FORM and an independent QUADRATURE
(Gauss-Legendre in a box, polar and radial rules with the sphere rule, which are exact for the polynomial integrands involved), the two compared. For any tensor the page checks: symmetric and positive
semi-definite; the triangle inequality I1 + I2 >= I3 (equality for a planar body); the eigenvalues unchanged by a random rotation R I R^T (the tensor transforms, the invariants do not); the PARALLEL-AXIS
theorem against a recomputation from the shifted masses; tr I = 2 Σ m r². Principal axes come from the symmetric eigenproblem (the Matrix workbench takes the tensor).

EULER'S EQUATIONS (torque-free): I1 ω1' = (I2 − I3) ω2 ω3 and cyclic, integrated together with the orientation R' = R [ω]× (body frame). Checks that do not use the equations' derivation: the kinetic energy
and |L| are constant; the angular momentum in the SPACE frame, L_space = R I ω, is a constant VECTOR (the real statement of conservation of angular momentum); R stays orthogonal (determinant 1); for a
symmetric body the body-frame components (ω1, ω2) rotate at (I3 − I1) ω3/I1.
STABILITY of steady rotation about a principal axis a with the others b, c: linearising gives ε'' = Ω² (I_a − I_b)(I_c − I_a)/(I_b I_c) ε, which is oscillatory (stable) about the axes of largest and smallest moment and grows
as exp(λt), λ = Ω sqrt((I_b − I_a)(I_a − I_c)/(I_b I_c)), about the INTERMEDIATE axis -- compared with the growth measured in the integration.
THE HEAVY SYMMETRIC TOP (Euler angles θ, φ, ψ; L = I1(θ'² + φ'² sin²θ)/2 + I3(ψ' + φ' cos θ)²/2 − M g l cos θ) goes through the project's Lagrangian machinery (cc_hamiltonian): φ and ψ are cyclic and the Noether
charges p_φ, p_ψ and the energy are evaluated along the numerical trajectory; STEADY PRECESSION: with ω3 = ψ' + φ' cos θ the condition M g l = φ' (I3 ω3 − I1 φ' cos θ) has two roots, and a top started with θ' = 0 and either root keeps its θ.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from math_rep.modules import cc_hamiltonian as ch
from math_rep.modules import mech_common as mc
from math_rep.modules.em_common import gauss_legendre, sphere_quadrature
from math_rep.modules.mech_common import MechError
from math_rep.modules.quantum_common import CheckList

# ------------------------------------------------------------------------------------------ inertia tensors


def inertia_from_points(masses: np.ndarray, pos: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """(total mass, centre of mass, tensor about the centre of mass, tensor about the origin)."""
    m, r = np.asarray(masses, float), np.asarray(pos, float)
    if np.any(m <= 0):
        raise MechError("Every mass must be positive.")
    total = float(m.sum())
    com = (m[:, None] * r).sum(axis=0) / total

    def tensor(x: np.ndarray) -> np.ndarray:
        return sum((mi * (float(xi @ xi) * np.eye(3) - np.outer(xi, xi)) for mi, xi in zip(m, x)), np.zeros((3, 3)))

    return total, com, tensor(r - com), tensor(r)


def parse_points(text: str, parse) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for k, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        tok = line.replace(",", " ").split()
        if len(tok) != 4:
            raise MechError(f"Line {k}: expected `m x y z`, found {len(tok)} numbers in '{raw.strip()}'.")
        rows.append([parse(t, f"line {k}") for t in tok])
    if not 1 <= len(rows) <= 500:
        raise MechError("Give between 1 and 500 point masses.")
    a = np.array(rows, float)
    return a[:, 0], a[:, 1:]


def parallel_axis(i_cm: np.ndarray, mass: float, d: np.ndarray) -> np.ndarray:
    """I about a point displaced by d from the centre of mass: I_cm + M (d² δ − d dᵀ)."""
    d = np.asarray(d, float)
    return np.asarray(i_cm, float) + mass * (float(d @ d) * np.eye(3) - np.outer(d, d))


def principal_axes(i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(moments ascending, axes as columns, right-handed)."""
    w, v = np.linalg.eigh(0.5 * (i + i.T))
    if np.linalg.det(v) < 0:
        v[:, 2] = -v[:, 2]
    return w, v


@dataclass
class Solid:
    kind: str
    mass: float
    dims: dict[str, float]
    closed: np.ndarray                    # diagonal moments about the centre of mass (x, y, z axes)
    quadrature: np.ndarray
    description: str


def _closed(kind: str, m: float, d: dict[str, float]) -> np.ndarray:
    if kind == "sphere":
        return np.full(3, 0.4 * m * d["R"] ** 2)
    if kind == "shell":
        return np.full(3, 2.0 / 3.0 * m * d["R"] ** 2)
    if kind == "cuboid":
        a, b, c = d["a"], d["b"], d["c"]
        return np.array([b * b + c * c, a * a + c * c, a * a + b * b]) * m / 12
    if kind == "cylinder":
        r, h = d["R"], d["h"]
        return np.array([m * (3 * r * r + h * h) / 12, m * (3 * r * r + h * h) / 12, 0.5 * m * r * r])
    if kind == "ellipsoid":
        a, b, c = d["a"], d["b"], d["c"]
        return np.array([b * b + c * c, a * a + c * c, a * a + b * b]) * m / 5
    if kind == "disk":
        return np.array([0.25 * m * d["R"] ** 2, 0.25 * m * d["R"] ** 2, 0.5 * m * d["R"] ** 2])
    if kind == "rod":
        return np.array([m * d["L"] ** 2 / 12, m * d["L"] ** 2 / 12, 0.0])
    raise MechError(f"Unknown shape '{kind}'.")


def _quadrature(kind: str, m: float, d: dict[str, float]) -> np.ndarray:
    """The diagonal moments by integrating m ρ̂ (y² + z²) … with Gauss-Legendre / sphere rules (no formula for the moments is used)."""
    def moments(pts: np.ndarray, w: np.ndarray) -> np.ndarray:
        w = w / w.sum() * m
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        return np.array([np.sum(w * (y * y + z * z)), np.sum(w * (x * x + z * z)), np.sum(w * (x * x + y * y))])

    if kind == "cuboid":
        n = 6
        xs, ws = gauss_legendre(n)
        gx, gy, gz = np.meshgrid(xs * d["a"] / 2, xs * d["b"] / 2, xs * d["c"] / 2, indexing="ij")
        wx = ws[:, None, None] * ws[None, :, None] * ws[None, None, :]
        return moments(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1), wx.ravel())
    if kind in ("sphere", "ellipsoid"):
        a, b, c = (d["R"],) * 3 if kind == "sphere" else (d["a"], d["b"], d["c"])
        xr, wr = gauss_legendre(12)
        r = 0.5 * (xr + 1)
        nrm, ws = sphere_quadrature(10)
        rr, nn = np.meshgrid(r, np.arange(len(ws)), indexing="ij")
        pts = (rr[..., None] * nrm[nn]) * np.array([a, b, c])
        w = ((0.5 * wr * r ** 2)[:, None] * ws[None, :]).ravel()
        return moments(pts.reshape(-1, 3), w)
    if kind == "shell":
        nrm, ws = sphere_quadrature(10)
        return moments(d["R"] * nrm, ws)
    if kind in ("cylinder", "disk"):
        h = d["h"] if kind == "cylinder" else 0.0
        xr, wr = gauss_legendre(8)
        s = 0.5 * d["R"] * (xr + 1)
        nphi = 16
        phi = (np.arange(nphi) + 0.5) * 2 * math.pi / nphi
        zs, wz = (0.5 * h * xr, wr) if kind == "cylinder" else (np.array([0.0]), np.array([2.0]))
        ss, pp, zz = np.meshgrid(s, phi, zs, indexing="ij")
        w = (wr * s)[:, None, None] * np.ones(nphi)[None, :, None] * wz[None, None, :]
        pts = np.stack([(ss * np.cos(pp)).ravel(), (ss * np.sin(pp)).ravel(), zz.ravel()], axis=1)
        return moments(pts, w.ravel())
    if kind == "rod":
        xr, wr = gauss_legendre(6)
        return moments(np.stack([np.zeros(6), np.zeros(6), 0.5 * d["L"] * xr], axis=1), wr)
    raise MechError(f"Unknown shape '{kind}'.")


SOLID_PARAMS = {"sphere": ["R"], "shell": ["R"], "cuboid": ["a", "b", "c"], "cylinder": ["R", "h"], "ellipsoid": ["a", "b", "c"], "disk": ["R"], "rod": ["L"]}


def solid(kind: str, mass: float, **dims: float) -> Solid:
    if kind not in SOLID_PARAMS:
        raise MechError(f"Unknown shape '{kind}'.")
    if mass <= 0 or any(dims.get(k, 0) <= 0 for k in SOLID_PARAMS[kind]):
        raise MechError("The mass and every dimension must be positive.")
    d = {k: float(dims[k]) for k in SOLID_PARAMS[kind]}
    return Solid(kind, float(mass), d, _closed(kind, mass, d), _quadrature(kind, mass, d), f"{kind}, M = {mass:g}, " + ", ".join(f"{k} = {v:g}" for k, v in d.items()))


def check_solid(s: Solid) -> CheckList:
    ck = CheckList()
    err = float(np.max(np.abs(s.closed - s.quadrature)) / max(float(np.max(s.closed)), 1e-300))
    ck.add("the closed-form moments equal an independent quadrature of ∫ρ (y² + z²) dV etc.", err < 1e-12, f"closed form {np.array2string(s.closed, precision=6)}; quadrature {np.array2string(s.quadrature, precision=6)}; difference {err:.1e}")
    return ck


def check_tensor(i_cm: np.ndarray, mass: float | None = None, masses: np.ndarray | None = None, pos: np.ndarray | None = None, seed: int = 0) -> CheckList:
    ck = CheckList()
    i = np.asarray(i_cm, float)
    ck.add("the tensor is symmetric", bool(np.allclose(i, i.T, atol=1e-12 * max(1.0, np.abs(i).max()))), f"largest |I − Iᵀ| = {np.abs(i - i.T).max():.1e}")
    w, v = principal_axes(i)
    ck.add("positive semi-definite (kinetic energy cannot be negative)", bool(w.min() >= -1e-10 * max(1.0, w.max())), f"principal moments {np.array2string(w, precision=6)}")
    ck.add("the triangle inequality I₁ + I₂ ≥ I₃ holds (equality for a planar body)", bool(w[0] + w[1] >= w[2] - 1e-9 * max(1.0, w[2])), f"I₁ + I₂ − I₃ = {w[0] + w[1] - w[2]:.4g}")
    ck.add("the principal axes are orthonormal and diagonalise the tensor", bool(np.allclose(v.T @ v, np.eye(3), atol=1e-12) and np.allclose(v.T @ i @ v, np.diag(w), atol=1e-9 * max(1.0, w.max()))), f"largest off-diagonal element after rotation {np.abs(v.T @ i @ v - np.diag(w)).max():.1e}")
    rng = np.random.default_rng(seed)
    qm, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(qm) < 0:
        qm[:, 0] = -qm[:, 0]
    w2, _ = principal_axes(qm @ i @ qm.T)
    ck.add("the eigenvalues are invariant under a rotation of the axes (I → R I Rᵀ)", bool(np.allclose(w, w2, atol=1e-9 * max(1.0, w.max()))), f"largest change {np.abs(w - w2).max():.1e}")
    if masses is not None and pos is not None:
        total, com, icm, i0 = inertia_from_points(masses, pos)
        d = rng.normal(size=3)
        _, _, icm_shifted, _ = inertia_from_points(masses, pos + d)
        ck.add("the tensor about the centre of mass does not depend on where the origin is (a rigid shift of every mass)", bool(np.allclose(icm, icm_shifted, atol=1e-9 * max(1.0, np.abs(icm).max()))), f"largest change after shifting by {np.linalg.norm(d):.3g}: {np.abs(icm - icm_shifted).max():.1e}")
        ck.add("parallel-axis theorem: I about the origin (summed over the masses) equals I_cm + M (d² δ − d dᵀ) with d the position of the centre of mass", bool(np.allclose(i0, parallel_axis(icm, total, com), atol=1e-9 * max(1.0, np.abs(i0).max()))),
               f"offset of the centre of mass {np.linalg.norm(com):.4g}; largest difference {np.abs(i0 - parallel_axis(icm, total, com)).max():.1e}")
        ck.add("tr I = 2 Σ m r² about the centre of mass", abs(np.trace(icm) - 2 * float(np.sum(masses * np.sum((pos - com) ** 2, axis=1)))) < 1e-9 * max(1.0, np.trace(icm)), f"{np.trace(icm):.6g}")
    del mass
    return ck


# ------------------------------------------------------------------------------------------ Euler's equations

@dataclass
class RotationRun:
    t: np.ndarray
    w: np.ndarray                         # (steps, 3) body frame
    r: np.ndarray                         # (steps, 3, 3) body → space
    inertia: np.ndarray
    energy: np.ndarray
    l_body: np.ndarray
    l_space: np.ndarray
    checks: CheckList = field(default_factory=CheckList)


def free_rotation(inertia_principal: np.ndarray, w0: np.ndarray, t_end: float, n: int = 1500, r0: np.ndarray | None = None) -> RotationRun:
    i = np.asarray(inertia_principal, float)
    if i.shape != (3,) or np.any(i <= 0):
        raise MechError("Give the three principal moments, all positive.")
    w0 = np.asarray(w0, float)
    if w0.shape != (3,) or not np.any(w0):
        raise MechError("Give a non-zero initial angular velocity (three components).")
    if t_end <= 0:
        raise MechError("The end time must be positive.")
    r_init = np.eye(3) if r0 is None else np.asarray(r0, float)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        w, r = y[:3], y[3:].reshape(3, 3)
        dw = np.array([(i[1] - i[2]) * w[1] * w[2] / i[0], (i[2] - i[0]) * w[2] * w[0] / i[1], (i[0] - i[1]) * w[0] * w[1] / i[2]])
        wx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        return np.concatenate([dw, (r @ wx).ravel()])

    ts = np.linspace(0, t_end, n)
    sol = solve_ivp(rhs, (0, t_end), np.concatenate([w0, r_init.ravel()]), t_eval=ts, method="DOP853", rtol=1e-12, atol=1e-14)
    if not sol.success:
        raise MechError("The integration of Euler's equations failed.")
    w = sol.y[:3].T
    r = sol.y[3:].T.reshape(-1, 3, 3)
    lb = w * i[None, :]
    ls = np.einsum("nij,nj->ni", r, lb)
    en = 0.5 * np.sum(w * lb, axis=1)
    run = RotationRun(ts, w, r, i, en, lb, ls)
    ck = run.checks
    ck.add("the kinetic energy is constant", float(np.ptp(en) / en[0]) < 1e-9, f"relative variation {np.ptp(en) / en[0]:.1e}")
    lm = np.linalg.norm(lb, axis=1)
    ck.add("the magnitude of the angular momentum is constant", float(np.ptp(lm) / lm[0]) < 1e-9, f"relative variation {np.ptp(lm) / lm[0]:.1e}")
    dev = float(np.max(np.linalg.norm(ls - ls[0], axis=1)) / lm[0])
    ck.add("the angular momentum in the SPACE frame, R I ω, is a constant vector (conservation of angular momentum, using the orientation)", dev < 1e-9, f"largest deviation {dev:.1e} of |L|")
    orth = float(np.max(np.abs(np.einsum("nji,njk->nik", r, r) - np.eye(3))))
    ck.add("the orientation stays a proper rotation (RᵀR = 1, det R = 1)", orth < 1e-9 and abs(float(np.linalg.det(r[-1])) - 1) < 1e-9, f"largest |RᵀR − 1| = {orth:.1e}")
    if abs(i[0] - i[1]) < 1e-12 * i[0] and abs(i[2] - i[0]) > 1e-9 * i[0]:
        phase = np.unwrap(np.angle(w[:, 0] + 1j * w[:, 1]))
        omega_meas = float((phase[-1] - phase[0]) / (ts[-1] - ts[0]))
        want = (i[2] - i[0]) * w[0, 2] / i[0]
        ck.add("symmetric body: (ω₁, ω₂) rotates in the body frame at (I₃ − I₁) ω₃/I₁", abs(omega_meas - want) < 1e-6 * max(abs(want), 1e-12), f"measured {omega_meas:.8g} rad/time, formula {want:.8g}")
    return run


@dataclass
class StabilityResult:
    axis: int
    omega: float
    predicted: complex                    # growth rate (real) or oscillation frequency (imaginary part)
    measured: float
    kind: str
    run: RotationRun
    checks: CheckList


def axis_stability(inertia: np.ndarray, axis: int, omega: float = 1.0, eps: float = 1e-6, t_end: float | None = None) -> StabilityResult:
    """Spin about principal axis `axis` with a small perturbation; compare the growth (intermediate axis) or oscillation (extreme axes) with the linear theory."""
    i = np.asarray(inertia, float)
    a = axis
    b, c = [k for k in range(3) if k != a]
    lam2 = omega ** 2 * (i[b] - i[a]) * (i[a] - i[c]) / (i[b] * i[c])           # > 0: exponential growth; < 0: oscillation
    pred = complex(math.sqrt(lam2), 0.0) if lam2 > 0 else complex(0.0, math.sqrt(-lam2))
    degenerate = abs(lam2) < 1e-12
    if t_end is None:
        t_end = (math.log(0.05 * omega / eps) / abs(pred.real) if pred.real > 0 else 6 * math.pi / max(abs(pred.imag), 1e-9)) if not degenerate else 10.0
    w0 = np.zeros(3)
    w0[a], w0[b], w0[c] = omega, eps, 0.5 * eps
    run = free_rotation(i, w0, float(t_end), 4000)
    pert = np.sqrt(run.w[:, b] ** 2 + run.w[:, c] ** 2)
    ck = CheckList()
    if degenerate:
        return StabilityResult(a, omega, pred, 0.0, "degenerate", run, ck)
    if pred.real > 0:
        sel = (pert > 20 * eps) & (pert < 0.02 * omega)
        if sel.sum() < 5:
            sel = pert > 20 * eps
        slope = float(np.polyfit(run.t[sel], np.log(pert[sel]), 1)[0])
        ck.add("intermediate axis: the perturbation grows exponentially at Ω √((I_b − I_a)(I_a − I_c)/(I_b I_c))", abs(slope / pred.real - 1) < 0.03, f"measured growth rate {slope:.6g}, linear theory {pred.real:.6g}")
        return StabilityResult(a, omega, pred, slope, "growth", run, ck)
    pw = pert - pert.mean()
    zc = np.flatnonzero(np.diff(np.sign(run.w[:, b])) != 0)
    if len(zc) >= 3:
        period = 2 * float(np.mean(np.diff(run.t[zc])))
        meas = 2 * math.pi / period
    else:
        meas = float("nan")
    ck.add("extreme axis: the perturbation oscillates at Ω √((I_a − I_b)(I_c − I_a)/(I_b I_c)) and stays small", (not math.isnan(meas)) and abs(meas / pred.imag - 1) < 0.03 and float(pert.max()) < 10 * eps * 3, f"measured frequency {meas:.6g}, linear theory {pred.imag:.6g}; the perturbation stays below {pert.max() / eps:.2f} ε")
    del pw
    return StabilityResult(a, omega, pred, meas, "oscillation", run, ck)


# ------------------------------------------------------------------------------------------ the heavy symmetric top

TOP_LAGRANGIAN = "I1*(thdot^2 + phidot^2*sin(th)^2)/2 + I3*(psidot + phidot*cos(th))^2/2 - M*g*l*cos(th)"


def top_system(i1: float = 0.02, i3: float = 0.005, m: float = 0.5, g: float = 9.81, ell: float = 0.1) -> ch.MechanicalSystem:
    if min(i1, i3, m, g, ell) <= 0:
        raise MechError("All the top's parameters must be positive.")
    return ch.from_lagrangian(TOP_LAGRANGIAN, ["th", "phi", "psi"], {"I1": i1, "I3": i3, "M": m, "g": g, "l": ell}, "Heavy symmetric top")


def steady_precession_rates(i1: float, i3: float, m: float, g: float, ell: float, theta: float, omega3: float) -> list[float]:
    """φ' from M g l = φ' (I3 ω3 − I1 φ' cos θ); the roots (empty if the spin is too slow for a steady precession at this θ)."""
    a, b, c = i1 * math.cos(theta), -i3 * omega3, m * g * ell
    if abs(a) < 1e-14:
        return [-c / b] if b else []
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    r = math.sqrt(disc)
    return sorted([(-b - r) / (2 * a), (-b + r) / (2 * a)])


@dataclass
class TopReport:
    traj: mc.Trajectory
    charges: list[ch.NoetherCharge]
    constancy: dict[str, float]
    checks: CheckList


def top_run(sys_: ch.MechanicalSystem, theta0: float, phidot0: float, psidot0: float, thetadot0: float = 0.0, t_end: float = 3.0) -> TopReport:
    z0 = [theta0, 0.0, 0.0, thetadot0, phidot0, psidot0]
    traj = mc.simulate(sys_, z0, t_end, 1200)
    charges = ch.noether_charges(sys_, search=False)
    ck = CheckList()
    cons: dict[str, float] = {}
    for c in charges:
        v = mc.evaluate_along(sys_, c.charge, traj)
        scale = max(float(np.abs(v).max()), 1e-300)
        cons[c.description[:60]] = float(np.ptp(v) / scale)
        ck.add(f"Noether: {c.kind} charge {c.charge} is constant along the numerical trajectory", float(np.ptp(v) / scale) < 1e-8, f"relative variation {np.ptp(v) / scale:.1e}")
    kinds = [c.kind for c in charges]
    ck.add("the automatic analysis finds both cyclic angles (φ and ψ) and the energy", kinds.count("cyclic coordinate") == 2 and "energy" in kinds, f"found: {', '.join(kinds)}")
    return TopReport(traj, charges, cons, ck)


def check_steady_precession(i1: float, i3: float, m: float, g: float, ell: float, theta: float, omega3: float, root: str = "slow") -> tuple[CheckList, mc.Trajectory | None, float | None]:
    ck = CheckList()
    roots = steady_precession_rates(i1, i3, m, g, ell, theta, omega3)
    if not roots:
        ck.add("a steady precession exists at this θ and spin", False, f"I3² ω3² = {i3 ** 2 * omega3 ** 2:.4g} < 4 I1 M g l cos θ = {4 * i1 * m * g * ell * math.cos(theta):.4g}: the spin is too slow (the top falls)")
        return ck, None, None
    rate = roots[0] if root == "slow" else roots[-1]
    if abs(rate) < 1e-14:
        raise MechError("The precession rate is zero.")
    sys_ = top_system(i1, i3, m, g, ell)
    psidot = omega3 - rate * math.cos(theta)
    t_end = min(6 * math.pi / abs(rate), 40.0)
    traj = mc.simulate(sys_, [theta, 0.0, 0.0, 0.0, rate, psidot], t_end, 800)
    dth = float(np.max(np.abs(traj.q[0] - theta)))
    ck.add("started with θ' = 0 and a root of M g l = φ'(I₃ω₃ − I₁ φ' cos θ), the top keeps its inclination", dth < 1e-7, f"largest |θ − θ₀| = {dth:.2e} over {t_end:.3g} time units; φ' = {rate:.6g}")
    phi_end = float(traj.q[1, -1])
    ck.add("the azimuth advances at the predicted rate φ'", abs(phi_end - rate * traj.t[-1]) < 1e-6 * max(1.0, abs(rate * traj.t[-1])), f"φ({traj.t[-1]:.3g}) = {phi_end:.8g}, φ' t = {rate * traj.t[-1]:.8g}")
    if root == "slow" and omega3 * i3 > 0:
        fast = m * g * ell / (i3 * omega3)
        ck.add("for a fast top the slow root approaches M g l/(I₃ ω₃)", abs(rate / fast - 1) < 0.5 if (i3 * omega3) ** 2 > 20 * i1 * m * g * ell else True, f"slow root {rate:.6g}, M g l/(I₃ω₃) = {fast:.6g}")
    return ck, traj, rate
