"""
Electromagnetism, part 7: A MAXWELL AND VECTOR-CALCULUS CHECKER -- Streamlit-free, symbolic (SymPy) with a high-precision numeric fallback.

GIVEN FIELDS. Type E(x, y, z, t) and B(x, y, z, t) (three expressions each; any other name -- E0, k, w, q, a, ... -- is a constant; `c` and `eps0` are the speed of
light and the permittivity, and mu0 is replaced by 1/(eps0 c^2)). The tool derives
        rho = eps0 div E,     J = curl B/mu0 - eps0 dE/dt,
checks div B = 0 and Faraday's law curl E + dB/dt = 0, and then verifies two consequences that were NOT used to define rho and J: the CONTINUITY equation
d rho/dt + div J = 0 and POYNTING'S THEOREM d u/dt + div S + J.E = 0 with u = eps0 E^2/2 + B^2/(2 mu0), S = E x B/mu0. Each identity is a residual that must vanish; a residual
is first simplified exactly (with a time limit) and, if that is not conclusive, evaluated at random points with 40-digit arithmetic and a relative tolerance of 1e-25
-- and the verdict says which of the two was used. If rho = 0 and J = 0 the fields also satisfy the wave equation, which is checked.

GIVEN POTENTIALS. Type V and A; E = -grad V - dA/dt, B = curl A, and the tool checks the Lorenz condition div A + (1/c^2) dV/dt, the Coulomb condition div A, GAUGE INVARIANCE
(V - dchi/dt, A + grad chi leave E and B unchanged, for a chi you type), and then runs every check above on the fields that follow -- so a retarded-potential solution can be
verified to be source-free away from its source.

VECTOR CALCULUS IN CURVILINEAR COORDINATES (cylindrical, spherical): given orthonormal components, grad, div, curl and the Laplacian by scale factors; each is compared at random
points with the CARTESIAN operator applied to the same field converted to Cartesian components (central differences, a path that shares no formulas with the scale factors), and the
divergence is computed a third way: the trace of the covariant derivative from modules/tensor_calculus.py's Christoffel symbols for the metric diag(h_i^2). The identities curl grad f = 0,
div curl A = 0 and curl curl A = grad div A - lap A are verified symbolically.
"""
from dataclasses import dataclass, field

import mpmath
import numpy as np
import sympy as sp

from math_rep.modules import tensor_calculus as tc
from math_rep.modules.cc_common import CrossCuttingError, names_in, parse_with
from math_rep.modules.em_common import CheckList, EMError
from math_rep.modules.timeout_utils import ComputationTimeoutError, run_with_timeout

X, Y, Z, T = sp.symbols("x y z t", real=True)
EPS0S, CS = sp.symbols("eps0 c", positive=True)
MU0S = 1 / (EPS0S * CS ** 2)
BASE = {"x": X, "y": Y, "z": Z, "t": T, "eps0": EPS0S, "c": CS, "mu0": MU0S}
SIMPLIFY_LIMIT = 220                      # expressions with more operations than this go straight to the numeric test
MAX_FIELD_LENGTH = 400


def parse_exprs(texts: list[str], what: str, extra: dict[str, sp.Symbol] | None = None, allowed: dict[str, sp.Symbol] | None = None) -> list[sp.Expr]:
    """Expressions in x, y, z, t (or the given coordinate symbols) and constants (any other name becomes a positive symbol)."""
    syms = dict(allowed or BASE)
    syms.update(extra or {})
    for tx in texts:
        if len(tx) > MAX_FIELD_LENGTH:
            raise EMError(f"{what}: an expression is longer than {MAX_FIELD_LENGTH} characters.")
        for n in names_in(tx):
            if n not in syms:
                syms[n] = sp.Symbol(n, positive=True)
    out = []
    for k, tx in enumerate(texts):
        try:
            out.append(parse_with(tx, syms))
        except CrossCuttingError as exc:
            raise EMError(f"{what}, component {k + 1}: {exc}") from None
    if extra is not None:
        extra.update({k: v for k, v in syms.items() if k not in (allowed or BASE)})
    return out


# ------------------------------------------------------------------------------------------ the zero test

@dataclass
class Residual:
    name: str
    terms: list[sp.Expr]                    # the identity is: sum of terms = 0
    exact: bool = False
    numeric: bool = False
    value: float = 0.0
    holds: bool = False
    note: str = ""
    natural: list[sp.Expr] | None = None        # the pieces whose sizes set the scale of 'zero' (default: the terms themselves)


def _test_zero(res: Residual, seed: int = 0) -> Residual:
    total = sp.Add(*res.terms)
    if total == 0:
        res.exact, res.holds, res.note = True, True, "identically zero"
        return res
    if sp.count_ops(total) <= SIMPLIFY_LIMIT:
        try:
            s = run_with_timeout(sp.simplify, total, timeout=6.0, label="Maxwell residual")
            if s == 0:
                res.exact, res.holds, res.note = True, True, "simplifies to exactly 0"
                return res
        except ComputationTimeoutError:
            pass
    free = sorted(set().union(*[t.free_symbols for t in (res.natural or []) + res.terms]) | total.free_symbols, key=lambda s: s.name)
    rng = np.random.default_rng(seed)
    mpmath.mp.dps = 40
    f_total = sp.lambdify(free, total, "mpmath")
    f_abs = [sp.lambdify(free, t, "mpmath") for t in (res.natural if res.natural is not None else res.terms)]
    worst = 0.0
    for _ in range(6):
        vals = [mpmath.mpf(float(rng.uniform(0.4, 1.6))) for _ in free]
        try:
            num = abs(f_total(*vals))
            scale = sum(abs(f(*vals)) for f in f_abs) + mpmath.mpf("1e-300")
        except (ZeroDivisionError, ValueError):
            continue
        worst = max(worst, float(num / scale))
    res.numeric, res.value = True, worst
    res.holds = worst < 1e-25
    res.note = f"not simplified to 0; at 6 random points with 40-digit arithmetic the residual is {worst:.1e} of the size of its terms"
    return res


def _grad(f: sp.Expr, v: tuple = (X, Y, Z)) -> list[sp.Expr]:
    return [sp.diff(f, s) for s in v]


def _div(a: list[sp.Expr], v: tuple = (X, Y, Z)) -> sp.Expr:
    return sum(sp.diff(a[i], v[i]) for i in range(3))


def _curl(a: list[sp.Expr], v: tuple = (X, Y, Z)) -> list[sp.Expr]:
    return [sp.diff(a[2], v[1]) - sp.diff(a[1], v[2]), sp.diff(a[0], v[2]) - sp.diff(a[2], v[0]), sp.diff(a[1], v[0]) - sp.diff(a[0], v[1])]


def _lap(f: sp.Expr, v: tuple = (X, Y, Z)) -> sp.Expr:
    return sum(sp.diff(f, s, 2) for s in v)


def _div_parts(a: list[sp.Expr], v: tuple = (X, Y, Z)) -> list[sp.Expr]:
    return [sp.diff(a[i], v[i]) for i in range(3)]


def _curl_parts(a: list[sp.Expr], k: int, v: tuple = (X, Y, Z)) -> list[sp.Expr]:
    i, j = (k + 1) % 3, (k + 2) % 3
    return [sp.diff(a[j], v[i]), -sp.diff(a[i], v[j])]


def _cross(a: list[sp.Expr], b: list[sp.Expr]) -> list[sp.Expr]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


# ------------------------------------------------------------------------------------------ Maxwell's equations for given fields

@dataclass
class MaxwellReport:
    E: list[sp.Expr]
    B: list[sp.Expr]
    rho: sp.Expr
    J: list[sp.Expr]
    u: sp.Expr
    S: list[sp.Expr]
    residuals: list[Residual]
    checks: CheckList
    source_free: bool
    constants: list[str]


def check_maxwell(e_texts: list[str], b_texts: list[str], seed: int = 0) -> MaxwellReport:
    if len(e_texts) != 3 or len(b_texts) != 3:
        raise EMError("Give three components for E and three for B.")
    extra: dict[str, sp.Symbol] = {}
    es = parse_exprs(e_texts + b_texts, "Fields", extra)
    return maxwell_report(es[:3], es[3:], extra, seed)


def maxwell_report(E: list[sp.Expr], B: list[sp.Expr], extra: dict[str, sp.Symbol] | None = None, seed: int = 0) -> MaxwellReport:
    rho = EPS0S * _div(E)
    j = [c / MU0S - EPS0S * sp.diff(e_, T) for c, e_ in zip(_curl(B), E)]
    rho_s = _simplify_try(rho)
    j_s = [_simplify_try(c) for c in j]
    u = EPS0S * sum(e_ ** 2 for e_ in E) / 2 + sum(b_ ** 2 for b_ in B) / (2 * MU0S)
    s = [c / MU0S for c in _cross(E, B)]
    mu = MU0S
    res = [
        Residual("div B = 0 (no magnetic charge)", [_div(B)], natural=_div_parts(B)),
        *[Residual(f"Faraday: curl E + ∂B/∂t = 0 ({n} component)", [_curl(E)[k], sp.diff(B[k], T)], natural=_curl_parts(E, k) + [sp.diff(B[k], T)]) for k, n in enumerate("xyz")],
        Residual("continuity: ∂ρ/∂t + div J = 0 (a consequence of Gauss + Ampère–Maxwell, not used to define them)", [sp.diff(rho, T), _div(j)],
                 natural=[EPS0S * sp.diff(E[i], T, v_) for i, v_ in enumerate((X, Y, Z))] * 2),
        Residual("Poynting's theorem: ∂u/∂t + div S + J·E = 0", [sp.diff(u, T), _div(s), sum(jc * ec for jc, ec in zip(j, E))],
                 natural=[EPS0S * E[i] * sp.diff(E[i], T) for i in range(3)] + [B[i] * sp.diff(B[i], T) / mu for i in range(3)] + [E[i] * sp.diff(E[i], T) * EPS0S for i in range(3)]),
    ]
    ck = CheckList()
    for r in res:
        _test_zero(r, seed)
        ck.add(r.name, r.holds, r.note)
    free = rho_s == 0 and all(c == 0 for c in j_s)
    if free:
        for k, name in enumerate("xyz"):
            r = Residual(f"wave equation in vacuum: ∇²E_{name} − (1/c²) ∂²E_{name}/∂t² = 0", [_lap(E[k]), -sp.diff(E[k], T, 2) / CS ** 2], natural=[sp.diff(E[k], s_, 2) for s_ in (X, Y, Z)] + [sp.diff(E[k], T, 2) / CS ** 2])
            _test_zero(r, seed)
            ck.add(r.name, r.holds, r.note)
    else:
        # sources that are not exactly zero may still vanish numerically (e.g. fields valid only away from a source)
        zr = [Residual("ρ = ε0 div E vanishes", [rho], natural=[EPS0S * p_ for p_ in _div_parts(E)]),
              *[Residual(f"J_{n} vanishes", [c], natural=[q_ / MU0S for q_ in _curl_parts(B, k)] + [EPS0S * sp.diff(E[k], T)]) for k, (n, c) in enumerate(zip("xyz", j))]]
        for r in zr:
            _test_zero(r, seed)
        free = all(r.holds for r in zr)
        if free:
            ck.add("the fields are source-free (ρ = 0, J = 0) at the sampled points", True, "the derived charge and current densities vanish")
            for k, name in enumerate("xyz"):
                r = Residual(f"wave equation in vacuum: ∇²E_{name} − (1/c²) ∂²E_{name}/∂t² = 0", [_lap(E[k]), -sp.diff(E[k], T, 2) / CS ** 2], natural=[sp.diff(E[k], s_, 2) for s_ in (X, Y, Z)] + [sp.diff(E[k], T, 2) / CS ** 2])
                _test_zero(r, seed)
                ck.add(r.name, r.holds, r.note)
    return MaxwellReport(E, B, rho_s, j_s, u, s, res, ck, free, sorted(s_.name for s_ in (extra or {}).values() if s_.name not in ("x", "y", "z", "t")))


def _simplify_try(e: sp.Expr) -> sp.Expr:
    if e == 0:
        return e
    if sp.count_ops(e) > SIMPLIFY_LIMIT:
        return e
    try:
        return run_with_timeout(sp.simplify, e, timeout=4.0, label="source density")
    except ComputationTimeoutError:
        return e


# ------------------------------------------------------------------------------------------ potentials

@dataclass
class PotentialReport:
    V: sp.Expr
    A: list[sp.Expr]
    E: list[sp.Expr]
    B: list[sp.Expr]
    lorenz: Residual
    coulomb: Residual
    gauge_checks: CheckList
    maxwell: MaxwellReport


def check_potentials(v_text: str, a_texts: list[str], chi_text: str = "0", seed: int = 0) -> PotentialReport:
    if len(a_texts) != 3:
        raise EMError("Give three components for A.")
    extra: dict[str, sp.Symbol] = {}
    ex = parse_exprs([v_text] + a_texts + [chi_text], "Potentials", extra)
    V, A, chi = ex[0], ex[1:4], ex[4]
    E = [-g - sp.diff(a, T) for g, a in zip(_grad(V), A)]
    B = _curl(A)
    lorenz = _test_zero(Residual("Lorenz condition: div A + (1/c²) ∂V/∂t = 0", [_div(A), sp.diff(V, T) / CS ** 2], natural=_div_parts(A) + [sp.diff(V, T) / CS ** 2]), seed)
    coulomb = _test_zero(Residual("Coulomb condition: div A = 0", [_div(A)], natural=_div_parts(A)), seed)
    gc = CheckList()
    V2 = V - sp.diff(chi, T)
    A2 = [a + g for a, g in zip(A, _grad(chi))]
    E2 = [-g - sp.diff(a, T) for g, a in zip(_grad(V2), A2)]
    B2 = _curl(A2)
    for k, name in enumerate("xyz"):
        r = _test_zero(Residual(f"gauge invariance of E_{name}", [E2[k], -E[k]]), seed)
        gc.add(r.name, r.holds, r.note)
    for k, name in enumerate("xyz"):
        r = _test_zero(Residual(f"gauge invariance of B_{name}", [B2[k], -B[k]]), seed)
        gc.add(r.name, r.holds, r.note)
    return PotentialReport(V, A, E, B, lorenz, coulomb, gc, maxwell_report(E, B, extra, seed))


# ------------------------------------------------------------------------------------------ presets

FIELD_PRESETS: dict[str, tuple[list[str], list[str]]] = {
    "Plane wave in vacuum": (["E0*cos(k*(z - c*t))", "0", "0"], ["0", "E0/c*cos(k*(z - c*t))", "0"]),
    "Standing wave (two counter-propagating waves)": (["E0*sin(k*z)*cos(k*c*t)", "0", "0"], ["0", "-E0/c*cos(k*z)*sin(k*c*t)", "0"]),
    "Coulomb field of a point charge (away from it)": (["q*x/(4*pi*eps0*(x**2+y**2+z**2)**(3/2))", "q*y/(4*pi*eps0*(x**2+y**2+z**2)**(3/2))", "q*z/(4*pi*eps0*(x**2+y**2+z**2)**(3/2))"], ["0", "0", "0"]),
    "Long straight wire with a steady current (outside the wire)": (["0", "0", "0"], ["-mu0*I*y/(2*pi*(x**2+y**2))", "mu0*I*x/(2*pi*(x**2+y**2))", "0"]),
    "Wave in a conducting medium (a damped wave: sources appear)": (["E0*exp(-a*z)*cos(b*z - w*t)", "0", "0"], ["0", "E0*exp(-a*z)*(b*cos(b*z - w*t) - a*sin(b*z - w*t))/w", "0"]),
    "An inconsistent pair (div B ≠ 0: the checker must object)": (["0", "0", "0"], ["x", "0", "0"]),
}
POTENTIAL_PRESETS: dict[str, tuple[str, list[str], str]] = {
    "Plane wave in the Lorenz gauge": ("0", ["A0*cos(k*(z - c*t))", "0", "0"], "0"),
    "Hertzian dipole from the retarded potentials (away from the origin)": (
        "z/(4*pi*eps0*(x**2+y**2+z**2))*(p0*cos(w*(t - sqrt(x**2+y**2+z**2)/c))/sqrt(x**2+y**2+z**2) - p0*w*sin(w*(t - sqrt(x**2+y**2+z**2)/c))/c)",
        ["0", "0", "-p0*w*sin(w*(t - sqrt(x**2+y**2+z**2)/c))/(4*pi*eps0*c**2*sqrt(x**2+y**2+z**2))"], "x*y*z*cos(w*t)"),
    "Uniform magnetic field B0 ẑ in the symmetric gauge": ("0", ["-B0*y/2", "B0*x/2", "0"], "x**2 + y*z"),
    "Static point charge": ("q/(4*pi*eps0*sqrt(x**2+y**2+z**2))", ["0", "0", "0"], "sin(x)*t"),
}


# ------------------------------------------------------------------------------------------ curvilinear coordinates

@dataclass(frozen=True)
class CoordSystem:
    name: str
    coords: tuple[str, str, str]
    scale: tuple[str, str, str]
    to_cartesian: tuple[str, str, str]
    unit_vectors: tuple[tuple[str, str, str], tuple[str, str, str], tuple[str, str, str]]       # Cartesian components of e_1, e_2, e_3


SYSTEMS: dict[str, CoordSystem] = {
    "cartesian": CoordSystem("cartesian", ("x", "y", "z"), ("1", "1", "1"), ("x", "y", "z"), (("1", "0", "0"), ("0", "1", "0"), ("0", "0", "1"))),
    "cylindrical": CoordSystem("cylindrical", ("rho", "phi", "z"), ("1", "rho", "1"), ("rho*cos(phi)", "rho*sin(phi)", "z"),
                               (("cos(phi)", "sin(phi)", "0"), ("-sin(phi)", "cos(phi)", "0"), ("0", "0", "1"))),
    "spherical": CoordSystem("spherical", ("r", "theta", "phi"), ("1", "r", "r*sin(theta)"), ("r*sin(theta)*cos(phi)", "r*sin(theta)*sin(phi)", "r*cos(theta)"),
                             (("sin(theta)*cos(phi)", "sin(theta)*sin(phi)", "cos(theta)"), ("cos(theta)*cos(phi)", "cos(theta)*sin(phi)", "-sin(theta)"), ("-sin(phi)", "cos(phi)", "0"))),
}


@dataclass
class CurvReport:
    system: CoordSystem
    field_name: str
    grad: list[sp.Expr] | None
    div: sp.Expr | None
    curl: list[sp.Expr] | None
    laplacian: sp.Expr | None
    checks: CheckList
    scale: list[sp.Expr]


def _coord_symbols(sys_: CoordSystem) -> dict[str, sp.Symbol]:
    return {n: sp.Symbol(n, positive=True) if n in ("rho", "r", "theta") else sp.Symbol(n, real=True) for n in sys_.coords}


def curvilinear_report(system: str, kind: str, comps: list[str], seed: int = 0) -> CurvReport:
    """kind: 'scalar' (comps = [f]) or 'vector' (three orthonormal components). Returns grad f / div F, curl F and the Laplacian with their checks."""
    if system not in SYSTEMS:
        raise EMError("The coordinate system must be cartesian, cylindrical or spherical.")
    cs = SYSTEMS[system]
    cs_syms = _coord_symbols(cs)
    q = [cs_syms[n] for n in cs.coords]
    extra: dict[str, sp.Symbol] = {}
    ex = parse_exprs(comps, "Field", extra, allowed=dict(cs_syms))
    h = [parse_with(s, cs_syms) for s in cs.scale]
    h1, h2, h3 = h
    jac = h1 * h2 * h3
    ck = CheckList()
    grad = div = curl = lap = None
    if kind == "scalar":
        if len(ex) != 1:
            raise EMError("A scalar field has one expression.")
        f = ex[0]
        grad = [sp.simplify(sp.diff(f, q[i]) / h[i]) for i in range(3)]
        lap = sp.simplify(sum(sp.diff(jac / h[i] ** 2 * sp.diff(f, q[i]), q[i]) for i in range(3)) / jac)
    elif kind == "vector":
        if len(ex) != 3:
            raise EMError("A vector field has three components.")
        F = ex
        div = sp.simplify(sum(sp.diff(h[(i + 1) % 3] * h[(i + 2) % 3] * F[i], q[i]) for i in range(3)) / jac)
        curl = [sp.simplify((sp.diff(h[k] * F[k], q[j]) - sp.diff(h[j] * F[j], q[k])) / (h[j] * h[k])) for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1)))]
    else:
        raise EMError("kind must be scalar or vector.")
    rng = np.random.default_rng(seed)
    _numeric_cartesian_checks(cs, cs_syms, q, kind, ex, grad, div, curl, lap, ck, rng)
    if kind == "vector" and div is not None:
        td = _tensor_divergence(cs, q, h, ex)
        if td is not None:
            r = _test_zero(Residual("divergence by scale factors equals the trace of the covariant derivative (Christoffel symbols of diag(h²), modules/tensor_calculus.py)", [div, -td]), seed)
            ck.add(r.name, r.holds, r.note)
    _identity_checks(ck, seed)
    return CurvReport(cs, kind, grad, div, curl, lap, ck, h)


def _numeric_cartesian_checks(cs: CoordSystem, syms: dict[str, sp.Symbol], q: list[sp.Symbol], kind: str, ex: list[sp.Expr], grad, div, curl, lap, ck: CheckList, rng: np.random.Generator) -> None:
    free_extra = sorted(set().union(*[e.free_symbols for e in ex]) - set(q), key=lambda s: s.name)
    const = {s: float(rng.uniform(0.5, 1.5)) for s in free_extra}
    uv = [[parse_with(c, syms) for c in row] for row in cs.unit_vectors]
    fq = [sp.lambdify(q, e.subs(const), "numpy") for e in ex]
    to_q = _inverse_map(cs)

    def cart_field(pts: np.ndarray) -> np.ndarray:
        qq = to_q(pts)
        if kind == "scalar":
            return np.asarray(fq[0](*qq), float).reshape(-1, 1) * np.ones((len(pts), 1))
        vals = [np.asarray(f(*qq), float) * np.ones(len(pts)) for f in fq]
        units = [[np.asarray(sp.lambdify(q, c, "numpy")(*qq), float) * np.ones(len(pts)) for c in row] for row in uv]
        return np.stack([sum(vals[i] * units[i][k] for i in range(3)) for k in range(3)], axis=1)

    pts = rng.uniform(0.6, 1.4, size=(5, 3)) * rng.choice([-1, 1], size=(5, 3))
    pts[:, 0] = np.abs(pts[:, 0]) + 0.3                         # keep clear of the axes and the origin
    hstep = 1e-5
    cq = [sp.lambdify(q, g.subs(const), "numpy") for g in (grad or [])] if grad else None
    qq = to_q(pts)

    def conv(vec_q: list) -> np.ndarray:
        vals = [np.asarray(v(*qq), float) * np.ones(len(pts)) for v in vec_q]
        units = [[np.asarray(sp.lambdify(q, c, "numpy")(*qq), float) * np.ones(len(pts)) for c in row] for row in uv]
        return np.stack([sum(vals[i] * units[i][k] for i in range(3)) for k in range(3)], axis=1)

    def jac(fn) -> np.ndarray:
        out = np.zeros((len(pts), fn(pts).shape[1], 3))
        for j in range(3):
            d = np.zeros(3)
            d[j] = hstep
            out[:, :, j] = (fn(pts + d) - fn(pts - d)) / (2 * hstep)
        return out

    if kind == "scalar" and grad is not None and lap is not None:
        g_num = jac(cart_field)[:, 0, :]
        g_form = conv(cq)                                                                           # type: ignore[arg-type]
        err = float(np.max(np.linalg.norm(g_num - g_form, axis=1) / (np.linalg.norm(g_num, axis=1) + 1e-300)))
        ck.add("gradient by scale factors equals the Cartesian gradient of the same field (finite differences)", err < 1e-6, f"largest relative difference {err:.1e} at 5 random points")
        lap_num = np.zeros(len(pts))
        for j in range(3):
            d = np.zeros(3)
            d[j] = 1e-3
            lap_num += (cart_field(pts + d)[:, 0] - 2 * cart_field(pts)[:, 0] + cart_field(pts - d)[:, 0]) / 1e-6
        lap_form = np.asarray(sp.lambdify(q, lap.subs(const), "numpy")(*qq), float) * np.ones(len(pts))
        err2 = float(np.max(np.abs(lap_num - lap_form) / (np.abs(lap_form) + np.abs(lap_num).max() * 1e-3 + 1e-9)))
        ck.add("Laplacian by scale factors equals the Cartesian sum of second differences", err2 < 1e-3, f"largest relative difference {err2:.1e}")
    if kind == "vector" and div is not None and curl is not None:
        jm = jac(cart_field)
        d_num = jm[:, 0, 0] + jm[:, 1, 1] + jm[:, 2, 2]
        d_form = np.asarray(sp.lambdify(q, div.subs(const), "numpy")(*qq), float) * np.ones(len(pts))
        err = float(np.max(np.abs(d_num - d_form) / (np.abs(jm).reshape(len(pts), -1).max(axis=1) + 1e-300)))
        ck.add("divergence by scale factors equals the Cartesian divergence of the same field (finite differences)", err < 1e-6, f"largest |difference| / |∂F| = {err:.1e} at 5 random points")
        c_num = np.stack([jm[:, 2, 1] - jm[:, 1, 2], jm[:, 0, 2] - jm[:, 2, 0], jm[:, 1, 0] - jm[:, 0, 1]], axis=1)
        c_form = conv([sp.lambdify(q, c.subs(const), "numpy") for c in curl])
        err3 = float(np.max(np.linalg.norm(c_num - c_form, axis=1) / (np.abs(jm).reshape(len(pts), -1).max(axis=1) + 1e-300)))
        ck.add("curl by scale factors equals the Cartesian curl of the same field (finite differences)", err3 < 1e-6, f"largest |difference| / |∂F| = {err3:.1e}")


def _inverse_map(cs: CoordSystem):
    if cs.name == "cartesian":
        return lambda p: (p[:, 0], p[:, 1], p[:, 2])
    if cs.name == "cylindrical":
        return lambda p: (np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0]), p[:, 2])
    return lambda p: (np.linalg.norm(p, axis=1), np.arccos(p[:, 2] / np.linalg.norm(p, axis=1)), np.arctan2(p[:, 1], p[:, 0]))


def _tensor_divergence(cs: CoordSystem, q: list[sp.Symbol], h: list[sp.Expr], F: list[sp.Expr]) -> sp.Expr | None:
    """The divergence as the trace of ∇_j V^i with V^i = F_i/h_i, using tensor_calculus's Christoffel symbols for diag(h²)."""
    rows = [["0"] * 3 for _ in range(3)]
    for i in range(3):
        rows[i][i] = sp.sstr(h[i] ** 2)
    res = tc.analyze_metric(rows, [s.name for s in q])
    if res.error or res.christoffel is None:
        return None
    comps = [sp.sstr(F[i] / h[i]) for i in range(3)]
    try:
        nab = tc.covariant_derivative_of_vector(res, comps)
    except Exception:  # noqa: BLE001 -- a field that tensor_calculus's parser rejects simply drops this extra check
        return None
    if nab is None:
        return None
    tr = nab[0, 0] + nab[1, 1] + nab[2, 2]
    back = {sp.Symbol(s.name): s for s in q}
    return tr.subs({k: v for k, v in back.items()})


def _identity_checks(ck: CheckList, seed: int) -> None:
    f = sp.Function("f")(X, Y, Z)
    a = [sp.Function(n)(X, Y, Z) for n in ("A_x", "A_y", "A_z")]
    r1 = _test_zero(Residual("curl grad f = 0 (any smooth f)", [sp.simplify(sum(c ** 2 for c in _curl(_grad(f))))]), seed)
    r2 = _test_zero(Residual("div curl A = 0 (any smooth A)", [sp.simplify(_div(_curl(a)))]), seed)
    cc = _curl(_curl(a))
    gd = _grad(_div(a))
    r3 = _test_zero(Residual("curl curl A = grad div A − ∇²A (any smooth A)", [sp.simplify(sum((cc[i] - gd[i] + _lap(a[i])) ** 2 for i in range(3)))]), seed)
    for r in (r1, r2, r3):
        ck.add(r.name + " [Cartesian, symbolic]", r.holds, r.note)


def metric_rows(system: str) -> tuple[list[str], list[list[str]]]:
    """The coordinate names and metric (rows of strings) of a curvilinear system, for opening it in Tensor calculus."""
    cs = SYSTEMS[system]
    rows = [["0"] * 3 for _ in range(3)]
    for i, s in enumerate(cs.scale):
        rows[i][i] = f"({s})**2"
    return list(cs.coords), rows


__all__ = ["check_maxwell", "check_potentials", "curvilinear_report", "FIELD_PRESETS", "POTENTIAL_PRESETS", "SYSTEMS", "MaxwellReport", "PotentialReport", "metric_rows"]
