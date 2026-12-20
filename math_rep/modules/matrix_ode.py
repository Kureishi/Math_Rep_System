"""
Matrix workbench, part 7: LINEAR DIFFERENTIAL EQUATIONS THROUGH MATRICES -- Streamlit-free.

  linear_ode        x' = A x (+ f): the solution x(t) = e^{tA} x0 in closed form, as a sum of eigenmodes where A is diagonalisable,
                    the equilibrium and its CLASSIFICATION (node, saddle, spiral, centre ...), and the time series / phase portrait;
  companion_ode     a_n y^(n) + ... + a_0 y = 0 turned into x' = C x with the companion matrix C, solved through e^{tC};
  time_varying_ode  x' = A(t) x: a closed form exists when A(t) commutes with itself at different times (then x = e^{∫A} x0);
                    otherwise it is solved numerically with two independent integrators that must agree.

WHAT IS CLAIMED AND WHAT IS NOT. Only CONSTANT-coefficient systems have a general closed form. For A(t) the closed form
x = exp(∫A dt) x0 is valid only when [A(t), A(s)] = 0 for all t, s -- the module tests that commutator symbolically and says
which case applies; it never applies the formula blindly. Nonlinear ODEs are outside this module (see the ODE solver and the
Dynamics lab); a Jacobian from the calculus section linearises one into x' = A x here.

CHECKS. The closed-form solution is substituted back into the equation (x' − A x − f simplifies to zero), the initial condition is
checked, and an independent numerical integration (SciPy DOP853, tight tolerances) is compared with the formula over the whole
time interval.
"""
import numpy as np
import sympy as sp
from scipy import linalg as sla
from scipy.integrate import solve_ivp

from math_rep.modules.matrix_core import MAX_DIM, MatrixInputError, exact_feasible, free_parameters, from_numpy, is_exact, latex_scalar, parse_cell, to_numpy
from math_rep.modules.matrix_framework import L, MatrixOpError, OpParam, OpResult, check_equal, need_numbers, operation, tidy, try_timed

T = sp.Symbol("t", real=True)
MAX_POINTS = 2000


# ------------------------------------------------------------------------------------------ equilibrium classification

def classify_equilibrium(eigs: np.ndarray, matrix: np.ndarray | None = None, tol: float = 1e-9) -> tuple[str, str]:
    """(name, explanation) for the origin of x' = A x with these eigenvalues. For a repeated real eigenvalue the MATRIX decides between
    a star node (A = λI) and a degenerate (improper) node (A defective); without the matrix the two are not told apart."""
    ev = np.asarray(eigs, dtype=complex)
    n = ev.size
    scale = max(1.0, float(np.max(np.abs(ev)))) if n else 1.0
    re = ev.real
    stable = int(np.sum(re < -tol * scale))
    unstable = int(np.sum(re > tol * scale))
    centre = n - stable - unstable
    if n == 2:
        l1, l2 = ev
        if abs(l1.imag) > tol * scale:                        # complex pair
            if l1.real < -tol * scale:
                return "stable spiral (focus)", "trajectories spiral inward: Re λ < 0, Im λ ≠ 0"
            if l1.real > tol * scale:
                return "unstable spiral (focus)", "trajectories spiral outward: Re λ > 0, Im λ ≠ 0"
            return "centre", "closed orbits (neutrally stable): Re λ = 0, Im λ ≠ 0"
        a, b = sorted([l1.real, l2.real])
        if abs(a) <= tol * scale or abs(b) <= tol * scale:
            return "non-isolated equilibria", "a zero eigenvalue: a whole line of equilibria (or a parabolic/degenerate case)"
        if a < 0 < b:
            return "saddle", "one stable and one unstable direction: unstable overall"
        word = "stable" if b < 0 else "unstable"
        verb = "approach" if b < 0 else "leave"
        if abs(a - b) > tol * scale:
            return f"{word} node", f"all trajectories {verb} the origin: Re λ {'<' if b < 0 else '>'} 0 for both"
        if matrix is not None:
            star = bool(np.allclose(matrix, a * np.eye(2), atol=1e-9 * scale))
            return (f"{word} star node", f"A = λI: every direction is an eigendirection, trajectories are straight lines that {verb} the origin") if star else \
                (f"{word} degenerate (improper) node", f"a repeated eigenvalue with only one eigendirection: trajectories {verb} the origin tangent to it")
        return f"{word} star / degenerate node", f"a repeated eigenvalue: trajectories {verb} the origin"
    if unstable:
        return "unstable", f"{unstable} eigenvalue(s) with Re λ > 0 (growing modes)" + (f" and {stable} stable" if stable else "")
    if centre:
        return "marginal (neutral)", f"no growing mode, but {centre} eigenvalue(s) with Re λ = 0: linear analysis does not decide asymptotic stability"
    return "asymptotically stable", "every eigenvalue has Re λ < 0: all solutions decay to 0"


# ------------------------------------------------------------------------------------------ e^{tA} in closed form

def exp_tA(a: sp.Matrix, t: sp.Symbol = T) -> tuple[sp.Matrix | None, str]:
    """(e^{tA} in closed form, how) or (None, reason). Exact matrices up to 4 x 4."""
    n = a.rows
    if not exact_feasible(a) or n > 4 or free_parameters(a):
        return None, "numeric only"
    m = (t * a)
    try:
        pm, dm = m.diagonalize()
    except sp.matrices.exceptions.MatrixError:
        pm = None
    if pm is not None:
        result, ok = try_timed(lambda: tidy(pm * sp.diag(*[sp.exp(dm[i, i]) for i in range(n)]) * pm.inv()), "e^{tA}", 8.0)
        if ok:
            return result, "diagonalisation"
    ex, ok = try_timed(lambda: m.exp(), "e^{tA}", 8.0)
    if ok:
        return tidy(ex), "Jordan form"
    return None, "closed form timed out"


def _numeric_solution(a: np.ndarray, x0: np.ndarray, f: np.ndarray | None, ts: np.ndarray) -> np.ndarray:
    """x(t) at the times `ts` from the matrix exponential (and, for a constant forcing f, the augmented-matrix trick)."""
    n = a.shape[0]
    out = np.zeros((ts.size, n), dtype=complex if np.iscomplexobj(a) or np.iscomplexobj(x0) else float)
    if f is None or not np.any(f):
        for i, tv in enumerate(ts):
            out[i] = sla.expm(a * tv) @ x0
        return out
    aug = np.zeros((n + 1, n + 1), dtype=complex if np.iscomplexobj(a) else float)
    aug[:n, :n] = a
    aug[:n, n] = f
    z0 = np.concatenate([x0, [1.0]])
    for i, tv in enumerate(ts):
        out[i] = (sla.expm(aug * tv) @ z0)[:n]
    return out


def _integrate_reference(rhs, x0: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """An independent numerical solution (DOP853, tight tolerances)."""
    sol = solve_ivp(rhs, (float(ts[0]), float(ts[-1])), x0.astype(complex if np.iscomplexobj(x0) else float), t_eval=ts, method="DOP853", rtol=1e-11, atol=1e-13)
    if not sol.success:
        raise MatrixOpError(f"The numerical integration failed ({sol.message}).")
    return sol.y.T


def _vector_param(text: str, n: int, symbols, what: str) -> sp.Matrix:
    cells = [c for c in text.replace(";", ",").split(",") if c.strip()]
    if not cells:
        return sp.zeros(n, 1)
    if len(cells) != n:
        raise MatrixOpError(f"{what} needs {n} entries (one per equation), but {len(cells)} were given.")
    try:
        return sp.Matrix([parse_cell(c, symbols) for c in cells])
    except MatrixInputError as exc:
        raise MatrixOpError(f"{what}: {exc}") from None


# ------------------------------------------------------------------------------------------ x' = A x (+ f)

@operation("linear_ode", "Linear system x′ = A x (+ f)", "Linear differential equations",
           "Closed-form solution via e^{tA}, eigenmodes, equilibrium classification and the trajectories; B is the initial condition x(0).",
           arity=2, optional_b=True, second_label="x(0) (initial condition, one column)", square_only=True,
           params=(OpParam("forcing", "Constant forcing f (blank = none)", "text", "", help="e.g. 1, 0"),
                   OpParam("t_end", "Plot until t =", "float", 5.0, minimum=0.1, maximum=1000.0),
                   OpParam("points", "Points", "int", 200, minimum=20, maximum=MAX_POINTS)),
           keywords=("linear ode", "system of odes", "differential equations system", "x' = ax", "eigenmodes", "phase portrait", "stability", "equilibrium", "matrix exponential ode"))
def _linear_ode(a, b, p):
    n = a.rows
    need_numbers(a, "A linear ODE system")
    if n > MAX_DIM:
        raise MatrixOpError(f"Systems larger than {MAX_DIM} equations are not supported.")
    x0 = b if b is not None else None
    if x0 is not None and (x0.shape != (n, 1)):
        raise MatrixOpError(f"The initial condition x(0) must be a single column with {n} entries.")
    f = _vector_param(p["forcing"], n, p["_symbols"], "Forcing f")
    need_numbers(f, "The forcing")
    if x0 is not None:
        need_numbers(x0, "The initial condition")
    has_f = f != sp.zeros(n, 1)
    res = OpResult("x′ = A x" + (" + f" if has_f else ""), exact=is_exact(a))
    arr = to_numpy(a)
    eigs = np.linalg.eigvals(arr)
    name, why = classify_equilibrium(eigs, arr)
    res.outputs.update({"eigenvalues_numeric": eigs, "classification": name, "A": a})
    res.eq(rf"\dot x = {L(a)}\,x" + (rf" + {L(f)}" if has_f else "") + (rf",\quad x(0) = {L(x0)}" if x0 is not None else ""))
    res.step("Eigenvalues of A decide the long-time behaviour", rf"\lambda = {', '.join(_fc(x) for x in eigs[:8])}")
    res.step(f"Classification of the equilibrium: {name}", why)
    nz = np.abs(eigs.real)[np.abs(eigs.real) > 1e-12]
    if nz.size >= 2 and float(np.max(nz) / np.min(nz)) > 1e3:
        res.note(f"The system is stiff: the decay/growth rates differ by a factor {float(np.max(nz) / np.min(nz)):.3g}.")
    n_stable = int(np.sum(eigs.real < -1e-9))
    res.note(f"{n_stable} of {n} eigenvalues have negative real part ({'all solutions decay' if n_stable == n else 'some modes do not decay'}).")
    equilibrium = None
    singular = abs(np.linalg.det(arr)) < 1e-12 * max(1.0, float(np.max(np.abs(arr)))) ** n
    if has_f and not singular:
        equilibrium = tidy(-a.inv() * f) if exact_feasible(a) else from_numpy(-np.linalg.solve(arr, to_numpy(f)))
        res.step("Equilibrium x* = −A⁻¹ f (where x′ = 0)", rf"x^* = {L(equilibrium)}")
        res.outputs["equilibrium"] = equilibrium
    t_end, npts = p["t_end"], p["points"]
    ts = np.linspace(0.0, t_end, npts)
    f_np = to_numpy(f).reshape(-1) if has_f else None
    # ---- closed form ------------------------------------------------------------------------------------------
    closed = None
    e_tA, how = exp_tA(a)
    if e_tA is not None:
        res.step(f"e^{{tA}} in closed form (by {how})", rf"e^{{tA}} = {L(e_tA)}")
        res.outputs["exp_tA"] = e_tA
        if x0 is not None:
            if has_f and equilibrium is not None:
                closed = tidy(e_tA * (x0 - equilibrium) + equilibrium)
            elif has_f:
                s = sp.Symbol("s", real=True)
                integral, okI = try_timed(lambda: (e_tA.subs(T, s)).applyfunc(lambda e: sp.integrate(e, (s, 0, T))), "integral of e^{sA}", 8.0)
                if okI:
                    closed = tidy(e_tA * x0 + integral * f)
            else:
                closed = tidy(e_tA * x0)
        if closed is not None:
            res.outputs["solution"] = closed
            res.eq(rf"x(t) = {L(closed)}")
            res.step("Solution x(t)", rf"x(t) = {L(closed)}")
    diag: tuple[sp.Matrix, sp.Matrix] | None = None
    try:
        if exact_feasible(a) and n <= 4:
            diag = a.diagonalize()
    except sp.matrices.exceptions.MatrixError:
        diag = None
    if diag is not None:
        pm, dm = diag
        res.outputs.update({"P": pm, "D": dm})
        if x0 is not None and not has_f:
            c = tidy(pm.inv() * x0)
            modes = " + ".join(rf"({latex_scalar(c[i])})\, e^{{({latex_scalar(dm[i, i])})t}}\, {L(pm[:, i])}" for i in range(n))
            res.step("Eigenmode form x(t) = Σ cᵢ e^{λᵢ t} vᵢ with c = P⁻¹ x(0)", rf"x(t) = {modes}")
        elif x0 is None:
            modes = " + ".join(rf"c_{{{i + 1}}}\, e^{{({latex_scalar(dm[i, i])})t}}\, {L(pm[:, i])}" for i in range(n))
            res.step("General solution (c₁ … cₙ arbitrary constants)", rf"x(t) = {modes}")
        check_equal(res.checks, "A P = P D (the eigenmodes solve the system)", a * pm, pm * dm, tol=1e-9)
    elif exact_feasible(a) and n <= 4:
        res.note("A is defective (not diagonalisable): the solution contains terms like t·e^{λt}.")
    # ---- numeric curves and the independent check --------------------------------------------------------------
    if x0 is not None:
        x0_np = to_numpy(x0).reshape(-1)
        numeric = _numeric_solution(arr, x0_np, f_np, ts)
        res.outputs.update({"t_values": ts, "X": numeric})
        ref = _integrate_reference(lambda _t, x: arr @ x + (f_np if f_np is not None else 0.0), x0_np, ts)
        scale = max(1.0, float(np.max(np.abs(ref))))
        diff = float(np.max(np.abs(ref - numeric)))
        res.checks.add("matches an independent numerical integration (DOP853)", diff <= 1e-6 * scale, f"largest difference over 0 ≤ t ≤ {t_end:g}: {diff:.1e}")
        if closed is not None:
            fn = sp.lambdify(T, closed, "numpy")
            vals = np.array([np.array(fn(tv), dtype=complex).reshape(-1) for tv in ts[:: max(1, npts // 40)]])
            diff2 = float(np.max(np.abs(vals - numeric[:: max(1, npts // 40)])))
            res.checks.add("the closed form agrees with e^{tA}x₀ evaluated numerically", diff2 <= 1e-7 * scale, f"largest difference {diff2:.1e}")
            resid = tidy((closed.diff(T) - a * closed - f))
            check_equal(res.checks, "substituting x(t): x′ − A x − f = 0", resid, sp.zeros(n, 1))
            check_equal(res.checks, "initial condition x(0) = x₀", closed.subs(T, 0), x0)
        if equilibrium is not None:
            check_equal(res.checks, "A x* + f = 0 at the equilibrium", a * equilibrium + f, sp.zeros(n, 1), tol=1e-8)
        res.figures.append("series")
    if n == 2:
        res.figures.append("phase")
    return res


def _fc(x: complex) -> str:
    return f"{x.real:.6g}" if abs(x.imag) < 1e-12 else f"{x.real:.6g}{x.imag:+.6g}i"


# ------------------------------------------------------------------------------------------ higher-order ODE -> companion matrix

@operation("companion_ode", "Higher-order ODE → first-order system", "Linear differential equations",
           "aₙ y⁽ⁿ⁾ + … + a₁ y′ + a₀ y = 0 turned into x′ = C x with the companion matrix, and solved.", arity=0,
           params=(OpParam("coeffs", "Coefficients aₙ, …, a₀ (highest derivative first)", "text", "1, 3, 2"),
                   OpParam("initial", "Initial values y(0), y′(0), …", "text", "1, 0"),
                   OpParam("t_end", "Plot until t =", "float", 6.0, minimum=0.1, maximum=1000.0)),
           keywords=("companion matrix", "higher order ode", "second order ode", "characteristic equation", "reduction of order", "constant coefficient"))
def _companion_ode(a, b, p):
    try:
        cs = [parse_cell(c, ()) for c in p["coeffs"].replace(";", ",").split(",") if c.strip()]
        ics = [parse_cell(c, ()) for c in p["initial"].replace(";", ",").split(",") if c.strip()]
    except MatrixInputError as exc:
        raise MatrixOpError(str(exc)) from None
    n = len(cs) - 1
    if not 1 <= n <= 6:
        raise MatrixOpError("Give 2 to 7 coefficients (an equation of order 1 to 6).")
    if cs[0] == 0:
        raise MatrixOpError("The leading coefficient aₙ must not be zero.")
    if len(ics) != n:
        raise MatrixOpError(f"An equation of order {n} needs {n} initial values y(0), y′(0), …; {len(ics)} were given.")
    lam = sp.Symbol("lambda")
    poly = sum(c * lam ** (n - i) for i, c in enumerate(cs))
    comp = sp.zeros(n, n)
    for i in range(n - 1):
        comp[i, i + 1] = 1
    for j in range(n):
        comp[n - 1, j] = -cs[n - j] / cs[0]
    z0 = sp.Matrix(ics)
    res = OpResult("Companion system", exact=True, primary=comp)
    ode_tex = " + ".join(rf"{latex_scalar(c)}\, y^{{({n - i})}}" for i, c in enumerate(cs[:-1])) + rf" + {latex_scalar(cs[-1])}\, y = 0"
    res.eq(ode_tex)
    res.step("State vector z = (y, y′, …, y⁽ⁿ⁻¹⁾)ᵀ turns the equation into z′ = C z", rf"C = {L(comp)}")
    res.step("Characteristic polynomial", rf"{sp.latex(sp.expand(poly))} = 0")
    roots = sp.roots(sp.Poly(poly, lam)) if sp.Poly(poly, lam).degree() <= 6 else {}
    if roots and sum(roots.values()) == n:
        res.step("Roots (with multiplicity)", ", ".join(rf"{latex_scalar(r)}\ (\times{m})" if m > 1 else latex_scalar(r) for r, m in roots.items()))
    cp_check = comp.charpoly(lam).as_expr()
    check_equal(res.checks, "det(λI − C) equals the characteristic polynomial (monic form)", sp.Matrix([[sp.expand(cp_check)]]), sp.Matrix([[sp.expand(sp.cancel(poly / cs[0]))]]))
    e_tC, how = exp_tA(comp)
    ts = np.linspace(0.0, p["t_end"], 300)
    zt = None
    if e_tC is not None:
        zt = tidy(e_tC * z0)
        y_t = sp.simplify(zt[0])
        res.step(f"Solution y(t) = first component of e^{{tC}} z(0) (by {how})", rf"y(t) = {sp.latex(y_t)}")
        res.eq(rf"y(t) = {sp.latex(y_t)}")
        res.outputs["y"] = y_t
        # substitute back into the original equation
        lhs = sum(cs[i] * sp.diff(y_t, T, n - i) for i in range(n + 1))
        check_equal(res.checks, "y(t) satisfies the differential equation", sp.Matrix([[sp.simplify(lhs)]]), sp.zeros(1, 1))
        check_equal(res.checks, "y(0), y′(0), … match the initial values", sp.Matrix([[sp.diff(y_t, T, k).subs(T, 0) for k in range(n)]]), sp.Matrix([ics]))
    else:
        res.note("No closed form was found; the numeric solution is shown.")
    arr = to_numpy(comp)
    numeric = _numeric_solution(arr, to_numpy(z0).reshape(-1), None, ts)
    ref = _integrate_reference(lambda _t, x: arr @ x, to_numpy(z0).reshape(-1), ts)
    diff = float(np.max(np.abs(ref - numeric)))
    res.checks.add("matches an independent numerical integration (DOP853)", diff <= 1e-6 * max(1.0, float(np.max(np.abs(ref)))), f"largest difference {diff:.1e}")
    eigs = np.linalg.eigvals(arr)
    name, why = classify_equilibrium(eigs, arr)
    res.step(f"Behaviour: {name}", why)
    res.outputs.update({"companion": comp, "t_values": ts, "X": numeric, "eigenvalues_numeric": eigs, "classification": name})
    res.figures.append("series")
    return res


# ------------------------------------------------------------------------------------------ x' = A(t) x

@operation("time_varying_ode", "Time-varying system x′ = A(t) x", "Linear differential equations",
           "Closed form exp(∫A dt)·x₀ when A(t) commutes with itself at different times; otherwise two independent numerical integrators.",
           arity=2, second_label="x(0) (initial condition, one column)", square_only=True,
           params=(OpParam("t_end", "Solve until t =", "float", 5.0, minimum=0.1, maximum=1000.0), OpParam("points", "Points", "int", 200, minimum=20, maximum=MAX_POINTS)),
           keywords=("time varying", "time-varying", "non-autonomous", "variable coefficients", "magnus", "a(t)"))
def _time_varying(a, b, p):
    n = a.rows
    if b.shape != (n, 1):
        raise MatrixOpError(f"The initial condition x(0) must be a single column with {n} entries.")
    need_numbers(b, "The initial condition")
    syms = free_parameters(a)
    tsym = next((s for s in syms if str(s) == "t"), None)
    if tsym is None:
        raise MatrixOpError("A(t) must depend on t: declare t as a parameter of the matrix and use it in some entries (otherwise use the constant-coefficient system).")
    others = [s for s in syms if s != tsym]
    if others:
        raise MatrixOpError(f"Only t may remain symbolic; give {', '.join(map(str, others))} values.")
    t0 = tsym
    res = OpResult("x′ = A(t) x", exact=is_exact(a))
    res.eq(rf"\dot x = {L(a)}\,x,\quad x(0) = {L(b)}")
    s = sp.Symbol("s", positive=True)
    commutes = False
    if n <= 3 and is_exact(a):
        comm, ok = try_timed(lambda: sp.simplify(a * a.subs(t0, s) - a.subs(t0, s) * a), "commutator", 5.0)
        commutes = bool(ok and comm.is_zero_matrix)
    ts = np.linspace(0.0, p["t_end"], p["points"])
    fn = sp.lambdify(t0, a, "numpy")
    x0 = to_numpy(b).reshape(-1)

    def rhs(tv, x):
        return np.array(fn(tv), dtype=complex if np.iscomplexobj(x) else float) @ x

    closed = None
    if commutes:
        res.step("A(t) A(s) = A(s) A(t) for all t, s (checked symbolically): the closed form exp(∫₀ᵗ A) applies", "")
        integ, ok = try_timed(lambda: a.subs(t0, s).applyfunc(lambda e: sp.integrate(e, (s, 0, t0))), "integral of A", 8.0)
        if ok and not any(e.has(sp.Integral) for e in integ):
            integ = tidy(integ)
            res.step("Ω(t) = ∫₀ᵗ A(s) ds", rf"\Omega(t) = {L(integ)}")
            e_om, ok2 = try_timed(lambda: integ.exp(), "exponential of Ω", 10.0)
            if ok2:
                closed = tidy(e_om * b)
                res.outputs["solution"] = closed
                res.eq(rf"x(t) = e^{{\Omega(t)}}\,x(0) = {L(closed)}")
                resid = tidy(closed.diff(t0) - a * closed)
                check_equal(res.checks, "substituting x(t): x′ − A(t) x = 0", resid, sp.zeros(n, 1))
                check_equal(res.checks, "initial condition x(0) = x₀", closed.subs(t0, 0), b)
    else:
        res.note("A(t) does not commute with itself at different times (or could not be tested), so exp(∫A dt) would be WRONG here: there is no general closed form and the solution is numerical.")
    if not any(e.has(t0) for e in a):
        res.note("A does not actually depend on t.")
    sol1 = _integrate_reference(rhs, x0, ts)
    sol2 = solve_ivp(rhs, (0.0, float(ts[-1])), x0.astype(float), t_eval=ts, method="RK45", rtol=1e-9, atol=1e-12)
    res.outputs.update({"t_values": ts, "X": sol1})
    if sol2.success:
        scale = max(1.0, float(np.max(np.abs(sol1))))
        d = float(np.max(np.abs(sol1 - sol2.y.T)))
        res.checks.add("two independent integrators (DOP853, RK45) agree", d <= 1e-5 * scale, f"largest difference {d:.1e}")
    if closed is not None:
        cf = sp.lambdify(t0, closed, "numpy")
        vals = np.array([np.array(cf(tv), dtype=complex).reshape(-1) for tv in ts[:: max(1, len(ts) // 40)]])
        d3 = float(np.max(np.abs(vals - sol1[:: max(1, len(ts) // 40)])))
        res.checks.add("the closed form agrees with the numerical solution", d3 <= 1e-5 * max(1.0, float(np.max(np.abs(sol1)))), f"largest difference {d3:.1e}")
    res.figures.append("series")
    return res
