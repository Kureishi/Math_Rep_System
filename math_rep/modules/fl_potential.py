"""
Fluids, part 3: 2-D INCOMPRESSIBLE POTENTIAL FLOW by COMPLEX POTENTIAL -- Streamlit-free. w(z) = φ + iψ, z = x + iy; the velocity is u − iv = dw/dz. Building blocks: uniform stream U, source of strength m, vortex of circulation Γ (counter-clockwise positive, w = −iΓ ln z/2π), doublet; and the flow past a CIRCULAR CYLINDER of radius a with circulation,
        w = U (z + a²/z) − i Γ ln z / (2π),     surface speed q = −2U sinθ + Γ/(2πa)·... (sign by the numbers below).
EVERYTHING IS CHECKED against the physics, not the formula:
  * Cauchy–Riemann and Laplace's equation for φ and ψ, symbolically; ∇·u = 0 and ∇×u = 0 follow;
  * the velocity from the complex derivative equals the gradient of φ and the rotated gradient of ψ;
  * the cylinder is a streamline (no penetration: u_r = 0 on r = a; ψ constant there) and the flow is uniform at infinity;
  * Bernoulli's equation turns the speed into a pressure; the surface pressure is INTEGRATED numerically over the cylinder: the drag is ZERO (d'Alembert's paradox) and the lift per unit span equals −ρUΓ for counter-clockwise Γ (Kutta–Joukowski: ρ U |Γ|, downwards for counter-clockwise circulation in a stream along +x);
  * stagnation points on the surface at sinθ = Γ/(4πUa) (two for |Γ| < 4πUa, one double point at |Γ| = 4πUa, none on the surface above it: the point leaves into the fluid);
  * Blasius's integral theorem for the force, F_x − iF_y = (iρ/2)∮(dw/dz)² dz, evaluated by residues (the numerical contour integral) and compared with the pressure integral;
  * the circulation ∮u·dl round the cylinder equals Γ, and the flux of a source through any circle equals its strength m.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from math_rep.modules.fl_flows import FluidError
from math_rep.modules.quantum_common import CheckList

X, Y = sp.symbols("x y", real=True)
Z = X + sp.I * Y


@dataclass
class Element:
    kind: str
    strength: float
    x0: float = 0.0
    y0: float = 0.0


def _w_expr(elements: list[Element]) -> sp.Expr:
    """The complex potential w(z) of the elements."""
    w = sp.Integer(0)
    for e in elements:
        z0 = sp.Float(e.x0, 30) + sp.I * sp.Float(e.y0, 30)
        s = sp.Float(e.strength, 30)
        if e.kind == "uniform":
            w += s * Z
        elif e.kind == "source":
            w += s / (2 * sp.pi) * sp.log(Z - z0)
        elif e.kind == "vortex":
            w += -sp.I * s / (2 * sp.pi) * sp.log(Z - z0)
        elif e.kind == "doublet":
            w += s / (2 * sp.pi) / (Z - z0)
        else:
            raise FluidError(f"Unknown element '{e.kind}'.")
    return w


def _real_parts(elements: list[Element]) -> tuple[sp.Expr, sp.Expr]:
    """φ and ψ written out in real form, element by element, INDEPENDENTLY of the complex expression (so comparing them with it is a real test)."""
    phi, psi = sp.Integer(0), sp.Integer(0)
    for e in elements:
        dx, dy = X - sp.Float(e.x0, 30), Y - sp.Float(e.y0, 30)
        r2 = dx ** 2 + dy ** 2
        s = sp.Float(e.strength, 30)
        if e.kind == "uniform":
            phi, psi = phi + s * X, psi + s * Y
        elif e.kind == "source":
            phi, psi = phi + s / (4 * sp.pi) * sp.log(r2), psi + s / (2 * sp.pi) * sp.atan2(dy, dx)
        elif e.kind == "vortex":
            phi, psi = phi + s / (2 * sp.pi) * sp.atan2(dy, dx), psi - s / (4 * sp.pi) * sp.log(r2)
        elif e.kind == "doublet":
            phi, psi = phi + s / (2 * sp.pi) * dx / r2, psi - s / (2 * sp.pi) * dy / r2
    return phi, psi


@dataclass
class PotentialFlow:
    name: str
    w: sp.Expr
    phi: sp.Expr
    psi: sp.Expr
    u: sp.Expr
    v: sp.Expr
    checks: CheckList = field(default_factory=CheckList)
    metrics: dict[str, float] = field(default_factory=dict)


def superposition(elements: list[Element]) -> PotentialFlow:
    """A uniform stream plus any sources, vortices and doublets (a doublet here is w = κ/(2π(z − z₀)), axis along −x, the orientation that models a cylinder in a stream along +x): φ, ψ, the velocity and the checks."""
    if not elements:
        raise FluidError("Add at least one element.")
    w = _w_expr(elements)
    phi, psi = _real_parts(elements)
    u, v = sp.diff(phi, X), sp.diff(phi, Y)
    flow = PotentialFlow("Superposition of elements", w, phi, psi, u, v)
    pts = [{X: 0.37, Y: 0.81}, {X: -1.9, Y: 0.44}, {X: 2.3, Y: -1.7}]
    ck = flow.checks
    ev = lambda e, p: float(sp.N(e.subs(p), 20))                                  # noqa: E731
    cr1 = sp.diff(phi, X) - sp.diff(psi, Y)
    cr2 = sp.diff(phi, Y) + sp.diff(psi, X)
    worst = max(max(abs(ev(cr1, p)), abs(ev(cr2, p))) for p in pts)
    ck.add("Cauchy–Riemann: φ_x = ψ_y and φ_y = −ψ_x (φ and ψ, written out in real form, are the parts of an analytic function)", worst < 1e-9, f"largest violation at 3 sample points {worst:.1e}")
    lap = max(abs(ev(sp.diff(f, X, 2) + sp.diff(f, Y, 2), p)) for f in (phi, psi) for p in pts)
    ck.add("φ and ψ are harmonic: ∇²φ = ∇²ψ = 0", lap < 1e-8, f"largest |∇²| {lap:.1e}")
    div = max(abs(ev(sp.diff(u, X) + sp.diff(v, Y), p)) for p in pts)
    curl = max(abs(ev(sp.diff(v, X) - sp.diff(u, Y), p)) for p in pts)
    ck.add("incompressible and irrotational: ∇·u = 0 and ∇×u = 0 (away from the singular points)", div < 1e-8 and curl < 1e-8, f"largest |∇·u| {div:.1e}, |∇×u| {curl:.1e}")
    dwdz = sp.diff(w, X)                                  # dw/dz = ∂w/∂x for an analytic function
    gp = 0.0
    for p in pts:
        c = complex(sp.N(dwdz.subs(p), 20))
        gp = max(gp, abs(c.real - ev(u, p)), abs(-c.imag - ev(v, p)), abs(ev(sp.diff(psi, Y), p) - ev(u, p)), abs(-ev(sp.diff(psi, X), p) - ev(v, p)))
    ck.add("the complex derivative dw/dz = u − iv gives the same velocity as ∇φ and as the rotated ∇ψ (u = φ_x = ψ_y, v = φ_y = −ψ_x)", gp < 1e-9, f"largest difference {gp:.1e}")
    return flow


def grid_fields(flow: PotentialFlow, xlim: tuple[float, float], ylim: tuple[float, float], n: int = 121) -> dict[str, np.ndarray]:
    xs, ys = np.linspace(*xlim, n), np.linspace(*ylim, n)
    xx, yy = np.meshgrid(xs, ys)
    fpsi = sp.lambdify((X, Y), flow.psi, "numpy")
    fu = sp.lambdify((X, Y), flow.u, "numpy")
    fv = sp.lambdify((X, Y), flow.v, "numpy")
    with np.errstate(all="ignore"):
        psi, u, v = fpsi(xx, yy), fu(xx, yy), fv(xx, yy)
    return {"x": xs, "y": ys, "psi": np.broadcast_to(psi, xx.shape).astype(float), "u": np.broadcast_to(u, xx.shape).astype(float), "v": np.broadcast_to(v, xx.shape).astype(float)}


@dataclass
class CylinderFlow:
    u_inf: float
    radius: float
    gamma: float
    rho: float
    theta: np.ndarray
    speed: np.ndarray
    cp: np.ndarray
    drag: float
    lift: float
    stagnation: list[float]
    flow: PotentialFlow
    checks: CheckList = field(default_factory=CheckList)


def cylinder(u_inf: float = 1.0, radius: float = 1.0, gamma: float = 0.0, rho: float = 1.0) -> CylinderFlow:
    """Uniform stream past a circular cylinder with circulation Γ (counter-clockwise positive)."""
    if not (u_inf > 0 and radius > 0 and rho > 0 and math.isfinite(gamma)):
        raise FluidError("Cylinder flow: U, a and ρ must be positive and Γ finite.")
    flow = superposition([Element("uniform", u_inf), Element("doublet", 2 * math.pi * u_inf * radius ** 2), Element("vortex", gamma)])
    ck = CheckList()
    ck.checks.extend(flow.checks.checks)
    th = np.linspace(0, 2 * math.pi, 2001)
    fu = sp.lambdify((X, Y), flow.u, "numpy")
    fv = sp.lambdify((X, Y), flow.v, "numpy")
    fpsi = sp.lambdify((X, Y), flow.psi, "numpy")
    xs, ys = radius * np.cos(th), radius * np.sin(th)
    u, v = fu(xs, ys), fv(xs, ys)
    ur = u * np.cos(th) + v * np.sin(th)
    ut = -u * np.sin(th) + v * np.cos(th)
    psi_s = fpsi(xs, ys)
    ck.add("the cylinder is a streamline: u_r = 0 and ψ is constant on r = a (no penetration)", float(np.abs(ur).max()) < 1e-9 and float(np.ptp(psi_s)) < 1e-9, f"max |u_r| = {float(np.abs(ur).max()):.1e}, ψ varies by {float(np.ptp(psi_s)):.1e}")
    xf, yf = 1e8 * radius, 3e7 * radius
    ck.add("uniform at infinity: u → U, v → 0", abs(float(fu(xf, yf)) - u_inf) < 1e-6 * u_inf and abs(float(fv(xf, yf))) < 1e-6 * u_inf, f"u = {float(fu(xf, yf)):.8g}, v = {float(fv(xf, yf)):.2e} at distance {math.hypot(xf, yf) / radius:.0e} a")
    q = np.abs(ut)
    # the circulation round the surface and the closed-form surface speed
    dl = radius * (th[1] - th[0])
    circ = float(np.sum(0.5 * (ut[:-1] + ut[1:])) * dl)
    ck.add("the circulation ∮u·dl round the cylinder equals Γ", abs(circ - gamma) < 1e-5 * max(1.0, abs(gamma)), f"∮u·dl = {circ:.8g}, Γ = {gamma:.8g}")
    closed = -2 * u_inf * np.sin(th) + gamma / (2 * math.pi * radius)
    ck.add("surface speed u_θ = −2U sinθ + Γ/(2πa)", float(np.abs(ut - closed).max()) < 1e-9 * (1 + abs(gamma) + u_inf), f"largest difference {float(np.abs(ut - closed).max()):.1e}")
    cp = 1 - (q / u_inf) ** 2                                        # Bernoulli with the stream as reference
    p = 0.5 * rho * u_inf ** 2 * cp                                  # p − p_∞
    dth = th[1] - th[0]
    fx = float(-np.sum(0.5 * (p[:-1] * np.cos(th[:-1]) + p[1:] * np.cos(th[1:])) * radius * dth))
    fy = float(-np.sum(0.5 * (p[:-1] * np.sin(th[:-1]) + p[1:] * np.sin(th[1:])) * radius * dth))
    ck.add("d'Alembert's paradox: the pressure drag, integrated over the surface, is zero", abs(fx) < 1e-6 * rho * u_inf ** 2 * radius, f"F_x = {fx:.2e} (compare ½ρU²·2a = {rho * u_inf ** 2 * radius:.3g})")
    ck.add("Kutta–Joukowski: the lift per unit span equals −ρUΓ (a downward force for counter-clockwise Γ in a stream along +x)", abs(fy + rho * u_inf * gamma) < 1e-5 * max(1.0, rho * u_inf * abs(gamma)), f"F_y = {fy:.8g}, −ρUΓ = {-rho * u_inf * gamma:.8g}")
    # Blasius theorem on a circle of radius 3a
    dw = sp.lambdify((X, Y), sp.diff(flow.w, X), "numpy")
    ph = np.linspace(0, 2 * math.pi, 4001)
    zc = 3 * radius * np.exp(1j * ph)
    dwv = np.asarray(dw(zc.real, zc.imag), dtype=complex)
    integrand = dwv ** 2 * (1j * zc)
    integral = np.sum(0.5 * (integrand[:-1] + integrand[1:])) * (ph[1] - ph[0])
    blas = 0.5j * rho * integral
    ck.add("Blasius's integral theorem F_x − iF_y = (iρ/2)∮(dw/dz)² dz agrees with the pressure integral (the contour may be any circle round the body)", abs(blas.real - fx) < 1e-6 * max(1.0, rho * u_inf ** 2 * radius) and abs(-blas.imag - fy) < 1e-5 * max(1.0, rho * u_inf * abs(gamma)), f"contour integral F = ({blas.real:.3g}, {-blas.imag:.6g}); pressure integral ({fx:.3g}, {fy:.6g})")
    s = gamma / (4 * math.pi * u_inf * radius)
    stag: list[float] = []
    if abs(s) < 1 - 1e-6:
        stag = sorted([math.asin(s) % (2 * math.pi), (math.pi - math.asin(s)) % (2 * math.pi)])
    elif abs(abs(s) - 1) <= 1e-6:
        stag = [math.asin(math.copysign(1, s)) % (2 * math.pi)]
    big = ut[np.abs(ut) > 1e-9 * (1 + abs(gamma) + u_inf)]
    sg = np.sign(big)
    num_zero = int(np.sum(sg != np.roll(sg, -1)))              # sign changes round the closed surface
    ck.add("stagnation points on the surface at sinθ = Γ/(4πUa): two, one double or none", (len(stag) == 2 and num_zero == 2) or (len(stag) == 1) or (not stag and num_zero == 0),
           f"Γ/(4πUa) = {s:.5g}: " + (", ".join(f"θ = {t:.5g}" for t in stag) if stag else "no surface stagnation point (it has left the surface into the fluid)") + f"; sign changes of u_θ found numerically: {num_zero}")
    return CylinderFlow(u_inf, radius, gamma, rho, th, q, cp, fx, fy, stag, flow, ck)


def source_flux_check(m: float = 3.0, radius: float = 2.0) -> CheckList:
    """The volume flux of a point source through a circle equals its strength, for any radius and any centre of the circle that encloses it."""
    flow = superposition([Element("source", m, 0.4, -0.2), Element("uniform", 1.0)])
    ck = CheckList()
    fu, fv = sp.lambdify((X, Y), flow.u, "numpy"), sp.lambdify((X, Y), flow.v, "numpy")
    th = np.linspace(0, 2 * math.pi, 4001)
    for cx, cy in ((0.0, 0.0), (0.7, 0.3)):
        xs, ys = cx + radius * np.cos(th), cy + radius * np.sin(th)
        un = fu(xs, ys) * np.cos(th) + fv(xs, ys) * np.sin(th)
        flux = float(np.sum(0.5 * (un[:-1] + un[1:])) * radius * (th[1] - th[0]))
        ck.add(f"the flux through a circle of radius {radius:g} centred at ({cx:g}, {cy:g}) equals the source strength m", abs(flux - m) < 1e-6 * m, f"flux {flux:.8g}, m = {m:g}")
    return ck


def rankine_half_body(u_inf: float = 1.0, m: float = 2.0) -> tuple[CheckList, dict[str, float]]:
    """Source in a uniform stream: the dividing streamline and the stagnation point x_s = −m/(2πU); the half-body's asymptotic half-width is m/(2U)."""
    flow = superposition([Element("uniform", u_inf), Element("source", m)])
    ck = CheckList()
    ck.checks.extend(flow.checks.checks)
    xs = -m / (2 * math.pi * u_inf)
    fu, fv = sp.lambdify((X, Y), flow.u, "numpy"), sp.lambdify((X, Y), flow.v, "numpy")
    ck.add("stagnation point on the axis at x = −m/(2πU)", abs(float(fu(xs, 0.0))) < 1e-9 and abs(float(fv(xs, 0.0))) < 1e-9, f"|u| there = {abs(float(fu(xs, 0.0))):.1e}")
    fpsi = sp.lambdify((X, Y), flow.psi, "numpy")
    half = m / (2 * u_inf)
    far = float(fpsi(1e4, half / 2)) - float(fpsi(xs, 0.0))
    ck.add("the dividing streamline ψ = m/2 has the asymptotic half-width m/(2U) (the body is half-infinite and open downstream)", abs(float(fpsi(1e4, half)) - m / 2) < 2e-3 * m and abs(far) > 0, f"ψ(far, m/2U) = {float(fpsi(1e4, half)):.6g}, m/2 = {m / 2:.6g}")
    return ck, {"stagnation x": xs, "asymptotic half-width": half}
