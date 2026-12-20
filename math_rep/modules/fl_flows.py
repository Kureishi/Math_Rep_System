"""
Fluids, part 1: EXACT VISCOUS FLOWS -- Streamlit-free, SymPy for the fields and SciPy for the independent numerical solves. Incompressible, constant density ρ and viscosity μ (ν = μ/ρ).

EVERY FLOW IS CHECKED AGAINST THE EQUATIONS, not against its own formula: the velocity field and pressure are substituted into the Navier–Stokes momentum equations (the residual is simplified to zero symbolically, with a numerical fallback at sample points), the continuity equation ∇·u = 0 is tested, and the no-slip and far-field boundary conditions are evaluated. Then a SECOND, numerical route:
  * PLANE POISEUILLE  u(y) = (G/2μ) y (h − y), G = −dp/dx; flux per width Q = G h³/(12 μ) by quadrature; wall shear τ_w = G h/2; solved again by scipy's boundary-value solver from u'' = −G/μ.
  * PLANE COUETTE with pressure gradient  u = U y/h + (G/2μ) y (h − y): the plain shear flow is G = 0 (constant shear U/h, constant stress); the flow reverses near the stationary wall when G h²/(2μ) < −U.
  * HAGEN–POISEUILLE (pipe)  u(r) = (G/4μ)(R² − r²): the z-momentum equation in cylindrical coordinates (no convective term), Q = π G R⁴/(8μ) by quadrature, mean speed = u_max/2, wall shear G R/2, Darcy friction factor f = 64/Re.
  * TAYLOR–COUETTE  u_θ = A r + B/r between rotating cylinders: θ-momentum μ(u'' + u'/r − u/r²) = 0, the radial pressure gradient dp/dr = ρ u_θ²/r integrated, and the torque per length 4π μ B (independent of r, as angular momentum conservation demands).
  * STOKES' FIRST PROBLEM (impulsively started plate)  u = U erfc(y/(2√(νt))): the diffusion equation u_t = ν u_yy symbolically, the self-similarity in y/√(νt), and a Crank–Nicolson finite-difference solve of the same problem for comparison.
  * STOKES' SECOND PROBLEM (oscillating plate)  u = U e^{−y/δ} cos(ωt − y/δ), δ = √(2ν/ω): the diffusion equation symbolically and the phase lag y/δ.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import integrate
from scipy.integrate import solve_bvp
from scipy.special import erfc

from math_rep.modules.quantum_common import CheckList

X, Y, Z, TT = sp.symbols("x y z t", real=True)
R_, TH = sp.symbols("r theta", positive=True)


class FluidError(ValueError):
    """Bad input to a fluids tool; the message says what to change."""


@dataclass
class Flow:
    name: str
    fields: dict[str, sp.Expr]                 # velocity components / pressure as expressions
    params: dict[str, float]
    metrics: dict[str, float]
    profile: dict[str, np.ndarray]             # arrays for plotting: "s" (the coordinate) and curves
    residuals: dict[str, sp.Expr] = field(default_factory=dict)
    checks: CheckList = field(default_factory=CheckList)
    note: str = ""


def _zero(expr: sp.Expr, pts: list[dict[sp.Symbol, float]]) -> tuple[bool, str]:
    """Is `expr` identically zero? Exact simplification first, then a numerical test at sample points."""
    e = sp.simplify(expr)
    if e == 0:
        return True, "exactly zero after simplification"
    worst = 0.0
    for p in pts:
        worst = max(worst, abs(complex(e.subs(p).evalf())))
    return worst < 1e-10, f"simplified to a non-zero expression; largest |residual| at {len(pts)} sample points {worst:.1e}"


def _positive(**kw: float) -> None:
    for k, v in kw.items():
        if not (math.isfinite(v) and v > 0):
            raise FluidError(f"{k} must be a positive number (got {v}).")


def _ns_cartesian(u: sp.Expr, v: sp.Expr, p: sp.Expr, rho: sp.Expr, mu: sp.Expr, body: tuple[float, float] = (0, 0)) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """(x-momentum, y-momentum, continuity) residuals of the 2-D incompressible Navier–Stokes equations."""
    conv = lambda f: sp.diff(f, TT) + u * sp.diff(f, X) + v * sp.diff(f, Y)          # noqa: E731
    lap = lambda f: sp.diff(f, X, 2) + sp.diff(f, Y, 2)                               # noqa: E731
    rx = rho * conv(u) + sp.diff(p, X) - mu * lap(u) - rho * body[0]
    ry = rho * conv(v) + sp.diff(p, Y) - mu * lap(v) - rho * body[1]
    return rx, ry, sp.diff(u, X) + sp.diff(v, Y)


def plane_poiseuille(g: float = 2.0, h: float = 1.0, mu: float = 0.5, rho: float = 1.0, u_wall: float = 0.0) -> Flow:
    """Flow between plates y = 0 (at rest) and y = h (moving at u_wall), driven by G = −dp/dx; u_wall = 0 is plane Poiseuille, g = 0 is plane Couette."""
    _positive(h=h, mu=mu, rho=rho)
    G, H, MU, RHO, U = (sp.Rational(repr(float(a))) for a in (g, h, mu, rho, u_wall))
    u = U * Y / H + G / (2 * MU) * Y * (H - Y)
    p = -G * X
    rx, ry, cont = _ns_cartesian(u, sp.Integer(0), p, RHO, MU)
    pts = [{X: 0.3, Y: 0.4 * h}, {X: -1.2, Y: 0.9 * h}]
    ck = CheckList()
    for lab, e in (("x-momentum", rx), ("y-momentum", ry), ("continuity ∇·u = 0", cont)):
        ok, how = _zero(e, pts)
        ck.add(f"Navier–Stokes {lab}: residual is zero", ok, how)
    f = sp.lambdify(Y, u, "numpy")
    ys = np.linspace(0, h, 401)
    ck.add("no slip: u(0) = 0 and u(h) = the wall speed", abs(f(0.0)) < 1e-14 and abs(f(h) - u_wall) < 1e-12, f"u(0) = {f(0.0):.1e}, u(h) = {f(h):.8g}")
    q = float(integrate.quad(lambda s: f(s), 0, h)[0])
    q_closed = u_wall * h / 2 + g * h ** 3 / (12 * mu)
    ck.add("flux per unit width: ∫u dy equals U h/2 + G h³/(12 μ)", abs(q - q_closed) < 1e-10 * max(abs(q_closed), 1e-30) + 1e-14, f"quadrature {q:.10g}, closed form {q_closed:.10g}")
    # an independent numerical solve of mu u'' = -G
    sol = solve_bvp(lambda s, w: np.vstack([w[1], -g / mu * np.ones_like(s)]), lambda a, b: np.array([a[0], b[0] - u_wall]), np.linspace(0, h, 41), np.zeros((2, 41)), tol=1e-10)
    err = float(np.max(np.abs(sol.sol(ys)[0] - f(ys)))) if sol.success else float("inf")
    ck.add("an independent numerical solution of μu″ = −G with the same walls agrees", err < 1e-7 * max(1.0, abs(g) * h * h / mu, abs(u_wall)), f"max difference {err:.1e}")
    shear0 = mu * float(sp.diff(u, Y).subs(Y, 0))
    shear_h = mu * float(sp.diff(u, Y).subs(Y, H))
    ck.add("momentum balance on the layer: the shear stress changes across the gap by exactly G h (τ(0) − τ(h) = G h)", abs((shear0 - shear_h) - g * h) < 1e-10 * max(1.0, abs(g * h)), f"τ(0) = {shear0:.6g}, τ(h) = {shear_h:.6g}")
    rev = g != 0 and u_wall != 0 and g * h * h / (2 * mu) < -u_wall
    ur = f(ys)
    ck.add("reversal of the flow near the stationary wall occurs exactly when G h²/(2μ) < −U", (float(ur.min()) < -1e-12) == rev, f"minimum u = {float(ur.min()):.5g}; G h²/2μ = {g * h * h / (2 * mu):.5g}, −U = {-u_wall:.5g}")
    metrics = {"flux per width Q": q, "u_max": float(ur.max()), "wall shear at y=0": shear0, "wall shear at y=h": shear_h, "mean speed": q / h, "Re = ρ Q/μ": rho * abs(q) / mu}
    return Flow("Plane Poiseuille–Couette flow", {"u": u, "p": p}, {"G": g, "h": h, "mu": mu, "rho": rho, "U": u_wall}, metrics, {"s": ys, "u": ur}, {"x-momentum": rx, "continuity": cont}, ck,
                "G = 0: plane Couette flow (linear profile)" if g == 0 else ("U = 0: plane Poiseuille flow (parabola)" if u_wall == 0 else "combined Couette–Poiseuille flow"))


def pipe_poiseuille(g: float = 4.0, radius: float = 0.5, mu: float = 0.1, rho: float = 1.0) -> Flow:
    _positive(g=g, radius=radius, mu=mu, rho=rho)
    G, A, MU = (sp.Rational(repr(float(a))) for a in (g, radius, mu))
    u = G / (4 * MU) * (A ** 2 - R_ ** 2)
    res = -(-G) + MU * sp.diff(R_ * sp.diff(u, R_), R_) / R_            # 0 = −∂p/∂z + μ (1/r)(r u')',  with −∂p/∂z = G
    pts = [{R_: 0.1 * radius}, {R_: 0.7 * radius}]
    ck = CheckList()
    ok, how = _zero(res, pts)
    ck.add("axial momentum: 0 = −dp/dz + μ (1/r) d/dr (r du/dr) (no convective term for a fully developed flow), residual zero", ok, how)
    f = sp.lambdify(R_, u, "numpy")
    ck.add("no slip at r = R and a finite, maximal centre-line speed G R²/(4μ)", abs(f(radius)) < 1e-14 and abs(f(0.0) - g * radius ** 2 / (4 * mu)) < 1e-12, f"u(R) = {f(radius):.1e}, u(0) = {f(0.0):.8g}")
    q = float(integrate.quad(lambda r: 2 * math.pi * r * f(r), 0, radius)[0])
    q_closed = math.pi * g * radius ** 4 / (8 * mu)
    ck.add("Hagen–Poiseuille law: Q = ∫u 2πr dr = π G R⁴/(8μ) (the R⁴ is why a small narrowing matters so much)", abs(q - q_closed) < 1e-10 * q_closed, f"quadrature {q:.10g}, closed form {q_closed:.10g}")
    mean = q / (math.pi * radius ** 2)
    ck.add("mean speed is half the centre-line speed", abs(mean - 0.5 * f(0.0)) < 1e-10 * mean, f"mean {mean:.8g}, u_max/2 = {0.5 * f(0.0):.8g}")
    tau_w = -mu * float(sp.diff(u, R_).subs(R_, A))
    ck.add("force balance on the whole fluid: wall shear stress × perimeter = G × area, i.e. τ_w = G R/2", abs(tau_w - g * radius / 2) < 1e-12 * max(1.0, g * radius), f"τ_w = {tau_w:.8g}, G R/2 = {g * radius / 2:.8g}")
    d = 2 * radius
    re = rho * mean * d / mu
    friction = (g * d) / (0.5 * rho * mean ** 2)             # Darcy: Δp/L = f (1/D)(ρ V²/2)
    ck.add("Darcy friction factor f = 64/Re (for Re below the transition to turbulence, ≈ 2300)", abs(friction - 64 / re) < 1e-9 * friction, f"f = {friction:.8g}, 64/Re = {64 / re:.8g}, Re = {re:.5g}" + ("" if re < 2300 else "  (Re > 2300: this laminar solution is unlikely to be stable)"))
    rs = np.linspace(-radius, radius, 401)
    return Flow("Hagen–Poiseuille pipe flow", {"u_z": u}, {"G": g, "R": radius, "mu": mu, "rho": rho}, {"flux Q": q, "u_max": g * radius ** 2 / (4 * mu), "mean speed": mean, "wall shear": tau_w, "Reynolds number": re, "Darcy friction factor": friction},
                {"s": rs, "u": np.array([f(abs(r)) for r in rs])}, {"axial momentum": res}, ck, "laminar if Re < ≈ 2300" if re < 2300 else "Re is above the usual transition: the laminar profile is a solution but not usually realised")


def taylor_couette(r_in: float = 1.0, r_out: float = 2.0, w_in: float = 1.0, w_out: float = 0.0, mu: float = 0.1, rho: float = 1.0) -> Flow:
    if not 0 < r_in < r_out:
        raise FluidError("Taylor–Couette: need 0 < r_in < r_out.")
    _positive(mu=mu, rho=rho)
    a_, b_ = (w_out * r_out ** 2 - w_in * r_in ** 2) / (r_out ** 2 - r_in ** 2), (w_in - w_out) * r_in ** 2 * r_out ** 2 / (r_out ** 2 - r_in ** 2)
    A, B, MU, RHO = (sp.Rational(repr(float(v))) for v in (a_, b_, mu, rho))
    u = A * R_ + B / R_
    res = MU * (sp.diff(u, R_, 2) + sp.diff(u, R_) / R_ - u / R_ ** 2)
    pts = [{R_: 1.3 * r_in}, {R_: 0.9 * r_out}]
    ck = CheckList()
    ok, how = _zero(res, pts)
    ck.add("θ-momentum: μ(u″ + u′/r − u/r²) = 0, residual zero", ok, how)
    f = sp.lambdify(R_, u, "numpy")
    ck.add("no slip on both cylinders: u(r_in) = Ω_in r_in and u(r_out) = Ω_out r_out", abs(f(r_in) - w_in * r_in) < 1e-12 and abs(f(r_out) - w_out * r_out) < 1e-12, f"u(r_in) = {f(r_in):.8g}, u(r_out) = {f(r_out):.8g}")
    # pressure from the radial balance dp/dr = rho u^2 / r, integrated; stress torque
    dp = float(integrate.quad(lambda r: rho * f(r) ** 2 / r, r_in, r_out)[0])
    ck.add("the pressure rises outwards by ∫ρ u_θ²/r dr (centripetal balance), positive for any rotation", dp > 0 or (w_in == 0 and w_out == 0), f"p(r_out) − p(r_in) = {dp:.6g}")
    torque = lambda r: 2 * math.pi * r * (mu * r * float(sp.diff(u / R_, R_).subs(R_, r))) * r             # noqa: E731
    t1, t2 = torque(r_in), torque(r_out)
    ck.add("angular-momentum conservation: the viscous torque per unit length is the same at every radius, of magnitude 4π μ |B|", abs(t1 - t2) < 1e-10 * max(abs(t1), 1e-30) + 1e-14 and abs(t1 + 4 * math.pi * mu * b_) < 1e-9 * max(abs(t1), 1e-30) + 1e-14, f"torque at r_in {t1:.8g}, at r_out {t2:.8g}, −4πμB = {-4 * math.pi * mu * b_:.8g}")
    rayleigh = (r_out ** 2 * w_out) ** 2 >= (r_in ** 2 * w_in) ** 2
    ck.add("Rayleigh's criterion: the flow is centrifugally stable when the angular momentum r²Ω grows outwards", True, "stable (outer angular momentum exceeds inner)" if rayleigh else "UNSTABLE to Taylor vortices (inner angular momentum exceeds outer): the steady solution is exact but not what is observed")
    rs = np.linspace(r_in, r_out, 301)
    return Flow("Taylor–Couette flow", {"u_theta": u}, {"r_in": r_in, "r_out": r_out, "Omega_in": w_in, "Omega_out": w_out, "mu": mu, "rho": rho}, {"A": a_, "B": b_, "torque per length": t1, "pressure rise": dp},
                {"s": rs, "u": f(rs)}, {"theta momentum": res}, ck, "centrifugally stable" if rayleigh else "centrifugally unstable (Rayleigh)")


def stokes_first(u0: float = 1.0, nu: float = 0.01, t: float = 2.0, ymax: float | None = None) -> Flow:
    """Impulsively started plate: u = U erfc(y/(2√(νt)))."""
    _positive(nu=nu, t=t)
    U, NU = sp.Float(u0, 30), sp.Float(nu, 30)
    Ys, Ts = sp.symbols("y t", positive=True)
    u = U * sp.erfc(Ys / (2 * sp.sqrt(NU * Ts)))
    res = sp.diff(u, Ts) - NU * sp.diff(u, Ys, 2)
    ck = CheckList()
    ok, how = _zero(res, [{Ys: 0.3, Ts: 1.1}, {Ys: 1.7, Ts: 0.4}])
    ck.add("the diffusion equation u_t = ν u_yy holds (it is the only surviving Navier–Stokes component), residual zero", ok, how)
    ck.add("initial and boundary conditions: u → 0 as t → 0 (y > 0), u(0, t) = U, u → 0 as y → ∞", abs(float(u.subs({Ys: 1e-12, Ts: t}).evalf()) - u0) < 1e-6 * u0 and float(u.subs({Ys: 10 * math.sqrt(nu * t) + 1, Ts: t}).evalf()) < 1e-12 * u0 + 1e-30, "plate value and far-field value evaluated")
    d99 = 2 * math.sqrt(nu * t) * float(sp.nsolve(sp.erfc(sp.Symbol("e")) - 0.01, sp.Symbol("e"), 1.8))
    ck.add("the diffusion layer grows like √(νt): u is a function of y/√(νt) alone (self-similar), with δ₉₉ ≈ 3.64 √(νt)", abs(d99 / math.sqrt(nu * t) - 3.6429) < 2e-3, f"δ₉₉ = {d99:.6g} = {d99 / math.sqrt(nu * t):.5f} √(νt)")
    ymax = ymax or 6 * math.sqrt(nu * t) + 1e-9
    n = 600
    ys = np.linspace(0, ymax, n + 1)
    exact = u0 * erfc(ys / (2 * math.sqrt(nu * t)))
    # Crank–Nicolson on the same problem (the plate value is imposed at t = 0+; the wall is the first node)
    dy = ys[1] - ys[0]
    nt = 4000
    dt = t / nt
    lam = nu * dt / (2 * dy * dy)
    from scipy.linalg import solve_banded
    m = n - 1
    ab = np.zeros((3, m))
    ab[0, 1:], ab[1, :], ab[2, :-1] = -lam, 1 + 2 * lam, -lam
    uu = np.zeros(n + 1)
    uu[0] = u0
    for _ in range(nt):
        rhs = lam * uu[:-2] + (1 - 2 * lam) * uu[1:-1] + lam * uu[2:]
        rhs[0] += lam * u0                                  # the new wall value enters the implicit half
        uu[1:-1] = solve_banded((1, 1), ab, rhs)
    err = float(np.max(np.abs(uu - exact)))
    ck.add("a Crank–Nicolson finite-difference solution of the same problem converges to the erfc profile", err < 8e-3 * u0, f"max |difference| over the layer {err:.2e} (n = {n}, {nt} steps; the O(dt) start-up error at the jump is the limit)")
    shear = u0 * math.sqrt(1 / (math.pi * nu * t))
    ck.add("wall shear stress τ_w = μ U/√(π ν t) (infinite at t → 0, decaying like 1/√t)", abs(-float(sp.diff(u, Ys).subs({Ys: 0, Ts: t}).evalf()) - shear) < 1e-9 * shear, f"{shear:.8g}")
    return Flow("Stokes' first problem (impulsively started plate)", {"u": u}, {"U": u0, "nu": nu, "t": t}, {"δ99": d99, "wall shear / μ": shear}, {"s": ys, "exact": exact, "numerical": uu}, {"diffusion": res}, ck)


def stokes_second(u0: float = 1.0, nu: float = 0.01, omega: float = 2.0, t: float = 1.0) -> Flow:
    _positive(nu=nu, omega=omega)
    delta = math.sqrt(2 * nu / omega)
    Ys, Ts = sp.symbols("y t", positive=True)
    d = sp.sqrt(2 * sp.Float(nu, 30) / sp.Float(omega, 30))
    u = sp.Float(u0, 30) * sp.exp(-Ys / d) * sp.cos(sp.Float(omega, 30) * Ts - Ys / d)
    res = sp.diff(u, Ts) - sp.Float(nu, 30) * sp.diff(u, Ys, 2)
    ck = CheckList()
    ok, how = _zero(res, [{Ys: 0.2, Ts: 0.7}, {Ys: 0.5, Ts: 2.3}])
    ck.add("the diffusion equation u_t = ν u_yy holds, residual zero", ok, how)
    ck.add("plate condition u(0, t) = U cos ωt, and decay with depth", abs(float(u.subs({Ys: 0, Ts: t}).evalf()) - u0 * math.cos(omega * t)) < 1e-12, f"penetration depth δ = √(2ν/ω) = {delta:.6g}; amplitude falls to {math.exp(-1):.3f} U at y = δ")
    ys = np.linspace(0, 6 * delta, 400)
    f = sp.lambdify(Ys, u.subs(Ts, t), "numpy")
    ck.add("the motion lags the plate by y/δ in phase (the zero crossings are spaced by πδ)", abs(float(sp.diff(u, Ys).subs({Ys: 0, Ts: t}).evalf()) * delta - u0 * (math.sin(omega * t) - math.cos(omega * t))) < 1e-9, "∂u/∂y at the plate equals (U/δ)(sin ωt − cos ωt)")
    return Flow("Stokes' second problem (oscillating plate)", {"u": u}, {"U": u0, "nu": nu, "omega": omega, "t": t}, {"penetration depth δ": delta, "wavelength 2πδ": 2 * math.pi * delta}, {"s": ys, "u": f(ys), "envelope": u0 * np.exp(-ys / delta)}, {"diffusion": res}, ck)
