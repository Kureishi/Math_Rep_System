"""
Fluids, part 2: LAMINAR BOUNDARY LAYERS -- Streamlit-free. The Falkner–Skan family: flow along a wedge with outer speed U_e(x) = C x^m (m = β/(2 − β); β = 0 flat plate -- Blasius; β = 1 the plane stagnation point -- Hiemenz; β < 0 an adverse pressure gradient that ends in separation).
With the stream function ψ = √(2νxU_e/(m+1)) f(η), η = y √((m+1)U_e/(2νx)), the boundary-layer equations reduce to   f‴ + f f″ + β(1 − f′²) = 0,   f(0) = f′(0) = 0,   f′(∞) = 1.
SOLVED by collocation (scipy's solve_bvp, tolerance 1e-10, far boundary at η = 12 and moved out to check), by continuation in β from the Blasius solution. THE CHECKS are not the solver's own residual alone:
  * the KNOWN VALUES of the wall shear f″(0): 0.46960 (β = 0, i.e. 0.33206 in the classical Blasius scaling), 1.23259 (β = 1), 0.92768 (β = 0.5); separation (f″(0) = 0) at β ≈ −0.19884;
  * the far boundary is far enough: moving it from 12 to 16 changes f″(0) by less than 1e-8;
  * the BOUNDARY-LAYER EQUATIONS themselves, on a grid in (x, y): u = ψ_y, v = −ψ_x are formed from f, and u u_x + v u_y − U_e U_e′ − ν u_yy and the continuity equation u_x + v_y are evaluated by finite differences (they must vanish to the finite-difference accuracy);
  * VON KÁRMÁN's momentum-integral equation  τ_w/ρ = d(U_e² θ)/dx + δ* U_e dU_e/dx  with δ*, θ integrated from the profile and the x-derivative taken numerically.
Reported: wall shear coefficient C_f √Re_x, displacement and momentum thicknesses, shape factor H = δ*/θ (2.59 for Blasius), δ₉₉. For β = 0 the classical numbers appear: C_f √Re_x = 0.6641, δ* = 1.7208 √(νx/U), θ = 0.6641 √(νx/U), δ₉₉ = 4.91 √(νx/U).
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import integrate, optimize
from scipy.integrate import solve_bvp

from math_rep.modules.fl_flows import FluidError
from math_rep.modules.quantum_common import CheckList

ETA_MAX = 12.0
KNOWN_FPP0 = {0.0: 0.469600, 0.5: 0.927680, 1.0: 1.232588}
BETA_SEPARATION = -0.198838


@dataclass
class FalknerSkan:
    beta: float
    m: float
    eta: np.ndarray
    f: np.ndarray
    fp: np.ndarray
    fpp: np.ndarray
    wall_shear: float            # f''(0)
    d_star: float                # ∫(1 − f') dη
    theta: float                 # ∫ f'(1 − f') dη
    eta99: float
    sol: object
    checks: CheckList = field(default_factory=CheckList)

    @property
    def shape_factor(self) -> float:
        return self.d_star / self.theta

    @property
    def cf_sqrt_re(self) -> float:
        """C_f √Re_x = 2 f''(0) √((m+1)/2)."""
        return 2 * self.wall_shear * math.sqrt((self.m + 1) / 2)

    @property
    def d_star_coeff(self) -> float:
        """δ* / √(νx/U_e) = √(2/(m+1)) ∫(1 − f′)dη."""
        return math.sqrt(2 / (self.m + 1)) * self.d_star

    @property
    def theta_coeff(self) -> float:
        return math.sqrt(2 / (self.m + 1)) * self.theta

    @property
    def delta99_coeff(self) -> float:
        return math.sqrt(2 / (self.m + 1)) * self.eta99


def _solve(beta: float, eta_max: float = ETA_MAX, guess: object | None = None):
    def rhs(_x, y):
        return np.vstack([y[1], y[2], -y[0] * y[2] - beta * (1 - y[1] ** 2)])

    def bc(a, b):
        return np.array([a[0], a[1], b[1] - 1.0])

    if guess is None:
        x = np.linspace(0, eta_max, 400)
        y0 = np.vstack([x - 1 + np.exp(-x), 1 - np.exp(-x), np.exp(-x)])
    else:
        x = np.linspace(0, eta_max, 400)
        g = guess.sol(np.minimum(x, guess.x[-1]))                        # type: ignore[attr-defined]
        y0 = g
    return solve_bvp(rhs, bc, x, y0, tol=1e-10, max_nodes=200000)


def _beta_to_m(beta: float) -> float:
    return beta / (2 - beta)


def falkner_skan(beta: float = 0.0) -> FalknerSkan:
    """The similarity solution for wedge parameter β in (β_sep, 2)."""
    if not (math.isfinite(beta) and BETA_SEPARATION + 1e-4 < beta < 2.0):
        raise FluidError(f"β must lie between the separation value {BETA_SEPARATION:.5f} and 2 (the attached similarity solution exists only there); got {beta}.")
    steps = np.linspace(0.0, beta, max(2, int(abs(beta) / 0.1) + 2))
    guess = None
    sol = None
    for b in steps:
        sol = _solve(float(b), guess=guess)
        if not sol.success:
            raise FluidError(f"The boundary-value solver did not converge at β = {b:.4f}: {sol.message}")
        guess = sol
    assert sol is not None
    eta = np.linspace(0, ETA_MAX, 4001)
    y = sol.sol(eta)
    fpp0 = float(y[2, 0])
    d_star = float(integrate.simpson(1 - y[1], x=eta))
    theta = float(integrate.simpson(y[1] * (1 - y[1]), x=eta))
    e99 = float(np.interp(0.99, y[1], eta))
    m = _beta_to_m(beta)
    res = FalknerSkan(beta, m, eta, y[0], y[1], y[2], fpp0, d_star, theta, e99, sol)
    check_falkner_skan(res)
    return res


def check_falkner_skan(res: FalknerSkan) -> CheckList:
    ck = res.checks
    beta, m = res.beta, res.m
    ck.add("the collocation solution satisfies the equation, f(0) = f′(0) = 0 and f′(∞) = 1", bool(res.sol.success) and abs(res.f[0]) < 1e-12 and abs(res.fp[0]) < 1e-12 and abs(res.fp[-1] - 1) < 1e-8,                # type: ignore[attr-defined]
           f"solver residual {float(np.max(res.sol.rms_residuals)):.1e}; f′(η_max) − 1 = {res.fp[-1] - 1:.1e}")                                                                                            # type: ignore[attr-defined]
    known = [(b, v) for b, v in KNOWN_FPP0.items() if abs(b - beta) < 1e-9]
    for b, v in known:
        ck.add(f"the known wall shear f″(0) = {v:.5f} at β = {b:g}", abs(res.wall_shear - v) < 2e-5, f"computed {res.wall_shear:.7f}")
    far = _solve(beta, 16.0, res.sol)
    ck.add("the far boundary is far enough: moving it from η = 12 to 16 changes f″(0) by less than 1e-8", bool(far.success) and abs(float(far.sol(0.0)[2]) - res.wall_shear) < 1e-8, f"change {abs(float(far.sol(0.0)[2]) - res.wall_shear):.1e}" if far.success else "re-solve failed")
    # the boundary-layer equations on an (x, y) grid, by finite differences
    nu, c = 1.0, 1.0
    sol = res.sol

    def fields(x: np.ndarray, y_: np.ndarray):
        ue = c * x ** m
        eta = y_ * np.sqrt((m + 1) * ue / (2 * nu * x))
        f0, f1, f2 = sol.sol(eta)[:3]                                                 # type: ignore[attr-defined]
        a = np.sqrt(2 * nu * c * x ** (m + 1) / (m + 1))
        u = ue * f1
        v = -a / (2 * x) * ((m + 1) * f0 + (m - 1) * eta * f1)
        return u, v
    xs = np.linspace(1.0, 1.0 + 0.4 / (1.0 + 4.0 * abs(m)), 41)
    ys = np.linspace(0.0, 4.0, 401)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    u, v = fields(xx, yy)
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    u_x = np.gradient(u, dx, axis=0, edge_order=2)
    u_y = np.gradient(u, dy, axis=1, edge_order=2)
    u_yy = np.gradient(u_y, dy, axis=1, edge_order=2)
    v_y = np.gradient(v, dy, axis=1, edge_order=2)
    sl = (slice(3, -3), slice(3, -3))
    cont = np.abs((u_x + v_y)[sl]).max()
    mom = np.abs((u * u_x + v * u_y - (c * xx ** m) * (m * c * xx ** (m - 1)) - nu * u_yy)[sl]).max()
    s_cont = float(max(np.abs(u_x[sl]).max(), np.abs(v_y[sl]).max(), 1e-12))
    s_mom = float(max(np.abs((u * u_x)[sl]).max(), np.abs((v * u_y)[sl]).max(), np.abs((nu * u_yy)[sl]).max(), 1e-12))
    ck.add("continuity u_x + v_y = 0 for u = ψ_y, v = −ψ_x built from f (finite differences on a grid)", cont < 2e-3 * s_cont, f"largest |u_x + v_y| = {cont:.1e} against terms of size {s_cont:.1e}")
    ck.add("the boundary-layer momentum equation u u_x + v u_y = U_e U_e′ + ν u_yy holds on the grid", mom < 2e-3 * s_mom, f"largest residual {mom:.1e} against terms of size {s_mom:.1e}")
    # von Kármán momentum integral: tau_w/rho = d(Ue^2 theta)/dx + delta* Ue dUe/dx
    def thick(x: float) -> tuple[float, float, float]:
        ue = c * x ** m
        sc = math.sqrt(2 * nu * x / ((m + 1) * ue))
        return sc * res.d_star, sc * res.theta, nu * ue * math.sqrt((m + 1) * ue / (2 * nu * x)) * res.wall_shear
    x0, h = 2.0, 1e-4
    th = lambda x: (c * x ** m) ** 2 * thick(x)[1]                       # noqa: E731
    lhs = thick(x0)[2]
    rhs = (th(x0 + h) - th(x0 - h)) / (2 * h) + thick(x0)[0] * (c * x0 ** m) * (m * c * x0 ** (m - 1))
    ck.add("von Kármán's momentum integral: τ_w/ρ = d(U_e²θ)/dx + δ* U_e dU_e/dx, with δ*, θ integrated from the profile", abs(lhs - rhs) < 1e-6 * max(abs(lhs), 1e-12), f"wall shear {lhs:.8g}, right-hand side {rhs:.8g}")
    if abs(beta) < 1e-9:
        ck.add("Blasius: C_f √Re_x = 0.6641, δ* = 1.7208 √(νx/U), θ = 0.6641 √(νx/U), H = 2.59, δ₉₉ = 4.91 √(νx/U)",
               abs(res.cf_sqrt_re - 0.66411) < 2e-4 and abs(res.d_star_coeff - 1.72078) < 4e-4 and abs(res.theta_coeff - 0.66412) < 2e-4 and abs(res.shape_factor - 2.5911) < 2e-3 and abs(res.delta99_coeff - 4.910) < 0.01,
               f"C_f√Re = {res.cf_sqrt_re:.5f}, δ* = {res.d_star_coeff:.5f}, θ = {res.theta_coeff:.5f}, H = {res.shape_factor:.4f}, δ₉₉ = {res.delta99_coeff:.4f}")
        ck.add("for the flat plate the momentum integral reads θ′ = C_f/2, so θ = (C_f√Re/2)·√(νx/U)·... : θ coefficient equals f″(0)·√2", abs(res.theta_coeff - res.wall_shear * math.sqrt(2)) < 2e-4, f"{res.theta_coeff:.6f} against {res.wall_shear * math.sqrt(2):.6f}")
    if beta < 0:
        ck.add("an adverse pressure gradient (β < 0) thins the wall shear and thickens the layer: H grows above the Blasius 2.59", res.shape_factor > 2.5911, f"H = {res.shape_factor:.4f}")
    if beta > 0:
        ck.add("a favourable pressure gradient (β > 0) steepens the profile: larger wall shear and a thinner, fuller layer (H below 2.59)", res.wall_shear > 0.4696 and res.shape_factor < 2.5911, f"f″(0) = {res.wall_shear:.5f}, H = {res.shape_factor:.4f}")
    return ck


def separation_beta() -> tuple[float, CheckList]:
    """β at which f″(0) = 0: β becomes an unknown parameter of the boundary-value problem with the extra condition f″(0) = 0, started from the attached solution closest to separation."""
    ck = CheckList()
    start = _solve(-0.1985, guess=falkner_skan(-0.1).sol)

    def rhs(_x, y, p):
        return np.vstack([y[1], y[2], -y[0] * y[2] - p[0] * (1 - y[1] ** 2)])

    def bc(a, b, p):
        return np.array([a[0], a[1], a[2], b[1] - 1.0])
    x = np.linspace(0, ETA_MAX, 400)
    sol = solve_bvp(rhs, bc, x, start.sol(x), p=[-0.1985], tol=1e-10, max_nodes=200000)
    root = float(sol.p[0]) if sol.success else float("nan")
    ck.add("Falkner–Skan separation (zero wall shear) at β = −0.19884 (Hartree), with β solved for as an unknown", sol.success and abs(root - BETA_SEPARATION) < 2e-5, f"found β = {root:.6f}")
    return root, ck


def profile_family(betas: tuple[float, ...] = (-0.15, 0.0, 0.5, 1.0)) -> dict[float, FalknerSkan]:
    return {b: falkner_skan(b) for b in betas}


def thickness_growth(res: FalknerSkan, xs: np.ndarray, nu: float = 1e-3, c: float = 1.0) -> dict[str, np.ndarray]:
    """δ₉₉(x), δ*(x), θ(x), C_f(x) for U_e = c x^m."""
    xs = np.asarray(xs, dtype=float)
    ue = c * xs ** res.m
    sc = np.sqrt(2 * nu * xs / ((res.m + 1) * ue))
    re = ue * xs / nu
    return {"x": xs, "delta99": sc * res.eta99, "delta*": sc * res.d_star, "theta": sc * res.theta, "Cf": res.cf_sqrt_re / np.sqrt(re), "Re_x": re}
