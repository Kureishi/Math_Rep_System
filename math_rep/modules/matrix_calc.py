"""
Matrix workbench, part 8: CALCULUS WITH MATRICES -- Streamlit-free.

  jacobian          the Jacobian of a vector function, its determinant, and at a point the linearisation f(x) ≈ f(p) + J(p)(x − p)
                    with the classification of an equilibrium from the eigenvalues of J (the bridge to x' = A x);
  hessian           gradient, Hessian, critical points and the second-derivative test through the Hessian's definiteness;
  diff_matrix       dA/dt entry by entry, Jacobi's formula d(det A)/dt = det A · tr(A⁻¹A′), d(A⁻¹)/dt = −A⁻¹A′A⁻¹, the product rule;
  integrate_matrix  ∫A(t)dt entry by entry (indefinite or between limits), checked by differentiating back and, for a definite
                    integral with numeric limits, by numerical quadrature;
  eig_sweep         the eigenvalues of A(μ) as a parameter μ varies, with the parameter values where stability changes.

The matrix cells are expressions: declare the variable names in the "parameters" field of the matrix (x, y, t ...).

CHECKS compare the exact derivative with a central finite difference at a numeric point (and each identity with its two sides
evaluated), because a symbolic derivative that looks plausible can still be wrong, and an independent numerical derivative cannot
share its mistake.
"""
from collections.abc import Callable

import numpy as np
import sympy as sp
from scipy import integrate as sint
from scipy.optimize import linear_sum_assignment

from math_rep.modules.matrix_core import (MAX_DIM, MatrixInputError, exact_feasible, free_parameters, generic_point, latex_scalar, parse_cell, parse_symbol_names, to_numpy)
from math_rep.modules.matrix_framework import L, MatrixOpError, OpParam, OpResult, check_equal, operation, tidy, try_timed
from math_rep.modules.matrix_ode import classify_equilibrium

H_STEP = 1e-6


def _variables(text: str, a: sp.Matrix, declared: list[str]) -> list[sp.Symbol]:
    try:
        names = parse_symbol_names(text)
    except MatrixInputError as exc:
        raise MatrixOpError(f"Variables: {exc}") from None
    if not names:
        raise MatrixOpError("Name the variables (for example: x, y).")
    missing = [v for v in names if v not in declared]
    if missing:
        raise MatrixOpError(f"Declare {', '.join(missing)} in the matrix's 'Parameters' field first, so the cells can use {'it' if len(missing) == 1 else 'them'}.")
    return [sp.Symbol(v) for v in names]


def _point(text: str, variables: list[sp.Symbol], declared: list[str]) -> dict[sp.Symbol, sp.Expr] | None:
    """'x=1, y=2' -> {x: 1, y: 2}. A blank field means no point."""
    if not text.strip():
        return None
    out: dict[sp.Symbol, sp.Expr] = {}
    for part in text.replace(";", ",").split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise MatrixOpError(f"Point: '{part.strip()}' should look like x=1.")
        k, v = part.split("=", 1)
        k = k.strip()
        if sp.Symbol(k) not in variables:
            raise MatrixOpError(f"Point: '{k}' is not one of the variables.")
        try:
            out[sp.Symbol(k)] = parse_cell(v, [])
        except MatrixInputError as exc:
            raise MatrixOpError(f"Point ({k}): {exc}") from None
    missing = [v for v in variables if v not in out]
    if missing:
        raise MatrixOpError(f"Point: give a value for {', '.join(map(str, missing))}.")
    return out


def _fd_jacobian(f: sp.Matrix, variables: list[sp.Symbol], point: dict[sp.Symbol, float]) -> np.ndarray:
    fn = sp.lambdify(variables, f, "numpy")
    x0 = np.array([float(point[v]) for v in variables])
    cols = []
    for j in range(len(variables)):
        h = H_STEP * max(1.0, abs(x0[j]))
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h
        xm[j] -= h
        cols.append((np.array(fn(*xp), dtype=float).reshape(-1) - np.array(fn(*xm), dtype=float).reshape(-1)) / (2 * h))
    return np.array(cols).T


def _generic_numeric_point(variables: list[sp.Symbol]) -> dict[sp.Symbol, sp.Rational]:
    return generic_point(variables)


# ------------------------------------------------------------------------------------------ Jacobian

@operation("jacobian", "Jacobian & linearisation", "Calculus with matrices",
           "Jacobian of a vector function f (enter f as a column), det J, and at a point the linearisation and the equilibrium type.",
           params=(OpParam("variables", "Variables (in order)", "text", "x, y"), OpParam("point", "Evaluate at point (blank = none)", "text", "", help="e.g. x=0, y=0")),
           keywords=("jacobian", "linearization", "linearisation", "fixed point", "equilibrium stability", "partial derivatives matrix"))
def _jacobian(a, b, p):
    declared = p["_symbols"]
    variables = _variables(p["variables"], a, declared)
    if a.cols != 1:
        if a.rows == 1:
            a = a.T
        else:
            raise MatrixOpError("Enter the functions f₁, …, fₘ as a single column (or a single row).")
    f = a
    foreign = [s for s in free_parameters(f) if s not in variables]
    j = f.jacobian(variables).applyfunc(sp.simplify)
    res = OpResult("Jacobian", primary=j)
    res.outputs["jacobian"] = j
    res.eq(rf"J = \frac{{\partial f}}{{\partial x}} = {L(j)}")
    res.step("Entries Jᵢⱼ = ∂fᵢ/∂xⱼ", r"J_{ij} = \dfrac{\partial f_i}{\partial x_j}")
    if j.rows == j.cols:
        det = sp.simplify(j.det())
        res.outputs["determinant"] = det
        res.step("Determinant (the local area/volume scale factor of the map)", rf"\det J = {latex_scalar(det)}")
    point = _point(p["point"], variables, declared)
    # ---- numeric check of the derivative (at the given point or a generic one) -------------------------------------
    chk_point = point if point is not None else _generic_numeric_point(variables)
    if not foreign:
        try:
            fd = _fd_jacobian(f, variables, {k: float(sp.N(v)) for k, v in chk_point.items()})
            ex = to_numpy(j.subs(chk_point))
            err = float(np.max(np.abs(fd - ex))) / max(1.0, float(np.max(np.abs(ex))))
            res.checks.add("exact Jacobian agrees with a central finite difference", err <= 1e-5, f"at {', '.join(f'{k}={sp.sstr(v)}' for k, v in chk_point.items())}: relative difference {err:.1e}")
        except (TypeError, ValueError, MatrixInputError):
            pass
    else:
        res.note(f"The function also contains {', '.join(map(str, foreign))}, which are treated as constants.")
    if point is not None and not foreign:
        jp = tidy(j.subs(point))
        fp = tidy(f.subs(point))
        res.outputs.update({"jacobian_at_point": jp, "f_at_point": fp})
        res.step("Jacobian at the point", rf"J(p) = {L(jp)}")
        res.step("Value of f at the point", rf"f(p) = {L(fp)}")
        if jp.rows == jp.cols:
            eigs = np.linalg.eigvals(to_numpy(jp))
            res.outputs["eigenvalues_numeric"] = eigs
            if fp.is_zero_matrix:
                name, why = classify_equilibrium(eigs, to_numpy(jp) if jp.rows == 2 else None)
                res.outputs["classification"] = name
                res.step(f"f(p) = 0: an EQUILIBRIUM of x′ = f(x). Linearised type: {name}", why)
                res.note("The linearisation x′ ≈ J(p)(x − p) can be solved in the Linear ODE section. If the type is a centre or marginal, linearisation alone does not decide stability for the nonlinear system.")
            else:
                dx = sp.Matrix([sp.Symbol(f"d{v}") for v in variables])
                res.step("Linearisation f(x) ≈ f(p) + J(p)(x − p)", rf"f \approx {L(fp)} + {L(jp)}\,{L(dx)}")
                res.note("p is not an equilibrium (f(p) ≠ 0), so no stability type is assigned.")
            res.figures.append("eigenplane")
    return res


# ------------------------------------------------------------------------------------------ Hessian and critical points

@operation("hessian", "Gradient, Hessian & critical points", "Calculus with matrices",
           "For a scalar f (a 1×1 matrix): ∇f, the Hessian, the critical points and the second-derivative test.",
           params=(OpParam("variables", "Variables (in order)", "text", "x, y"),),
           keywords=("hessian", "gradient", "critical point", "second derivative test", "saddle point", "local minimum", "stationary point"))
def _hessian(a, b, p):
    if a.shape != (1, 1):
        raise MatrixOpError("Enter the scalar function f as a single cell (a 1 × 1 matrix).")
    declared = p["_symbols"]
    variables = _variables(p["variables"], a, declared)
    f = a[0, 0]
    grad = sp.Matrix([sp.diff(f, v) for v in variables])
    hess = sp.hessian(f, variables).applyfunc(sp.simplify)
    res = OpResult("Hessian", primary=hess)
    res.outputs.update({"gradient": grad, "hessian": hess})
    res.eq(rf"\nabla f = {L(grad)},\qquad H = {L(hess)}")
    res.step("Gradient", rf"\nabla f = {L(grad)}")
    res.step("Hessian of second partials", rf"H = {L(hess)}")
    check_equal(res.checks, "H is symmetric (mixed partials agree)", hess, hess.T)
    foreign = [s for s in free_parameters(a) if s not in variables]
    pt = _generic_numeric_point(variables)
    if not foreign:
        gfn = sp.lambdify(variables, grad, "numpy")
        ffn = sp.lambdify(variables, f, "numpy")
        x0 = np.array([float(pt[v]) for v in variables])
        fd = []
        for i in range(len(variables)):
            h = H_STEP * max(1.0, abs(x0[i]))
            xp, xm = x0.copy(), x0.copy()
            xp[i] += h
            xm[i] -= h
            fd.append((float(ffn(*xp)) - float(ffn(*xm))) / (2 * h))
        ex = np.array(gfn(*x0), dtype=float).reshape(-1)
        err = float(np.max(np.abs(np.array(fd) - ex))) / max(1.0, float(np.max(np.abs(ex))))
        res.checks.add("gradient agrees with a central finite difference of f", err <= 1e-5, f"relative difference {err:.1e}")
    else:
        res.note(f"{', '.join(map(str, foreign))} are treated as constants; critical points are not classified numerically.")
    if foreign or len(variables) > 3:
        return res
    sols, ok = try_timed(lambda: sp.solve(list(grad), variables, dict=True), "critical points", 8.0)
    if not ok or sols is None:
        res.note("Solving ∇f = 0 exactly took too long or failed; the gradient and Hessian above are still valid.")
        return res
    crit = []
    for s in sols:
        if len(s) != len(variables) or any(v not in s for v in variables):
            continue
        vals = {v: sp.simplify(s[v]) for v in variables}
        if any(sp.im(sp.N(x)) != 0 and abs(complex(sp.N(x)).imag) > 1e-12 for x in vals.values()):
            continue
        crit.append(vals)
    res.outputs["critical_points"] = []
    if not crit:
        res.step("Critical points (∇f = 0)", r"\text{none (real)}")
    for k, pt_ in enumerate(crit[:12]):
        hp = tidy(hess.subs(pt_))
        evals = np.linalg.eigvalsh(to_numpy(hp)) if not free_parameters(hp) else np.array([])
        tol = 1e-10 * max(1.0, float(np.max(np.abs(evals)))) if evals.size else 0
        if evals.size and np.all(evals > tol):
            kind = "local MINIMUM (H positive definite)"
        elif evals.size and np.all(evals < -tol):
            kind = "local MAXIMUM (H negative definite)"
        elif evals.size and np.any(evals > tol) and np.any(evals < -tol):
            kind = "SADDLE point (H indefinite)"
        else:
            kind = "inconclusive (H is semi-definite: a zero eigenvalue)"
        fv = sp.simplify(f.subs(pt_))
        res.outputs["critical_points"].append({"point": pt_, "hessian": hp, "kind": kind, "value": fv, "eigenvalues": evals})
        coords = ", ".join(rf"{v} = {latex_scalar(pt_[v])}" for v in variables)
        res.step(f"Critical point {k + 1}: ({', '.join(sp.sstr(pt_[v]) for v in variables)}), f = {sp.sstr(fv)}: {kind}", rf"{coords},\quad H = {L(hp)},\quad \lambda(H) = \{{{', '.join(f'{x:.5g}' for x in evals)}\}}")
        check_equal(res.checks, f"∇f = 0 at critical point {k + 1}", grad.subs(pt_), sp.zeros(len(variables), 1))
    if len(crit) > 12:
        res.note(f"{len(crit)} critical points were found; the first 12 are listed.")
    if len(variables) == 2:
        res.figures.append("surface")
    return res


# ------------------------------------------------------------------------------------------ d/dt of a matrix

@operation("diff_matrix", "Derivative dA/dt (and product rule)", "Calculus with matrices",
           "Entry-wise derivative, Jacobi's formula for det, d(A⁻¹)/dt, and d(AB)/dt when B is given.", arity=2, optional_b=True, second_label="B (optional, for the product rule)",
           params=(OpParam("var", "Differentiate with respect to", "text", "t"), OpParam("order", "Order", "int", 1, minimum=1, maximum=4)),
           keywords=("derivative of a matrix", "matrix derivative", "da/dt", "jacobi formula", "derivative of the determinant", "derivative of the inverse", "product rule"))
def _diff_matrix(a, b, p):
    declared = p["_symbols"]
    v = _variables(p["var"], a, declared)
    if len(v) != 1:
        raise MatrixOpError("Give exactly one variable to differentiate by.")
    t = v[0]
    order = p["order"]
    da = a.applyfunc(lambda e: sp.diff(e, t, order)).applyfunc(sp.simplify)
    res = OpResult(f"d{'' if order == 1 else order}A/d{t}{'' if order == 1 else order}", primary=da)
    res.outputs["derivative"] = da
    res.eq(rf"\frac{{d{'' if order == 1 else '^' + str(order)}}}{{d{t}{'' if order == 1 else '^' + str(order)}}}{L(a)} = {L(da)}")
    res.step("Differentiate every entry", rf"(A')_{{ij}} = \dfrac{{d a_{{ij}}}}{{d{t}}}")
    others = [s for s in free_parameters(a) if s != t]
    pt = {t: sp.Rational(37, 100)}
    pt.update({s: v_ for s, v_ in generic_point(others).items()})
    # finite-difference check
    try:
        fn = sp.lambdify(t, a.subs({s: pt[s] for s in others}), "numpy")
        t0 = float(pt[t])
        h = 1e-4
        if order == 1:
            fd = (np.array(fn(t0 + h), dtype=complex) - np.array(fn(t0 - h), dtype=complex)) / (2 * h)
        else:
            fd = (np.array(fn(t0 + h), dtype=complex) - 2 * np.array(fn(t0), dtype=complex) + np.array(fn(t0 - h), dtype=complex)) / h ** 2 if order == 2 else None
        if fd is not None:
            ex = np.array(da.subs(pt).evalf(), dtype=complex)
            err = float(np.max(np.abs(fd - ex))) / max(1.0, float(np.max(np.abs(ex))))
            res.checks.add("exact derivative agrees with a central finite difference", err <= 1e-4 if order == 1 else err <= 1e-3, f"at {t} = {sp.sstr(pt[t])}: relative difference {err:.1e}")
    except (TypeError, ValueError):
        pass
    if order == 1 and a.rows == a.cols and exact_feasible(a) and a.rows <= 4:
        det = sp.simplify(a.det())
        d_det = sp.simplify(sp.diff(det, t))
        a_inv_ok = sp.simplify(det) != 0
        if a_inv_ok:
            ainv = a.inv()
            jac = sp.simplify(det * (ainv * da).trace())
            res.step("Jacobi's formula: d(det A)/dt = det A · tr(A⁻¹ A′)", rf"\dfrac{{d}}{{d{t}}}\det A = {latex_scalar(d_det)}")
            check_equal(res.checks, "d(det A)/dt = det A · tr(A⁻¹ A′)", sp.Matrix([[d_det]]), sp.Matrix([[jac]]))
            d_inv = tidy(sp.Matrix(ainv.applyfunc(lambda e: sp.diff(e, t))))
            res.step("d(A⁻¹)/dt = −A⁻¹ A′ A⁻¹", rf"\dfrac{{d}}{{d{t}}}A^{{-1}} = {L(d_inv)}")
            res.outputs["inverse_derivative"] = d_inv
            check_equal(res.checks, "d(A⁻¹)/dt = −A⁻¹ A′ A⁻¹", d_inv, tidy(-ainv * da * ainv))
    if b is not None and order == 1:
        if a.cols != b.rows:
            raise MatrixOpError("For the product rule, the columns of A must equal the rows of B.")
        db = b.applyfunc(lambda e: sp.diff(e, t)).applyfunc(sp.simplify)
        prod = tidy(a * b)
        d_prod = tidy(prod.applyfunc(lambda e: sp.diff(e, t)))
        rule = tidy(da * b + a * db)
        res.step("Product rule d(AB)/dt = A′B + AB′ (order matters: matrices do not commute)", rf"{L(da)}{L(b)} + {L(a)}{L(db)} = {L(rule)}")
        res.outputs.update({"product_derivative": d_prod})
        check_equal(res.checks, "d(AB)/dt computed directly = A′B + AB′", d_prod, rule)
    return res


# ------------------------------------------------------------------------------------------ ∫ A dt

def _integrator(entry: sp.Expr, t: sp.Symbol, lo: sp.Expr | None, hi: sp.Expr | None, definite: bool) -> Callable[[], sp.Expr]:
    def run() -> sp.Expr:
        return sp.integrate(entry, (t, lo, hi)) if definite else sp.integrate(entry, t)
    return run


@operation("integrate_matrix", "Integral ∫ A(t) dt", "Calculus with matrices",
           "Entry-wise integral, indefinite or between limits; checked by differentiating back and by numerical quadrature.",
           params=(OpParam("var", "Integrate with respect to", "text", "t"), OpParam("lower", "Lower limit (blank = indefinite)", "text", ""), OpParam("upper", "Upper limit", "text", "")),
           keywords=("integral of a matrix", "integrate matrix", "matrix integral", "definite integral matrix"))
def _integrate_matrix(a, b, p):
    declared = p["_symbols"]
    v = _variables(p["var"], a, declared)
    if len(v) != 1:
        raise MatrixOpError("Give exactly one variable to integrate by.")
    t = v[0]
    definite = bool(p["lower"].strip() or p["upper"].strip())
    if definite and not (p["lower"].strip() and p["upper"].strip()):
        raise MatrixOpError("Give both limits for a definite integral, or neither for an indefinite one.")
    lo = hi = None
    if definite:
        try:
            lo, hi = parse_cell(p["lower"], declared), parse_cell(p["upper"], declared)
        except MatrixInputError as exc:
            raise MatrixOpError(f"Limits: {exc}") from None
    if max(a.shape) > 6:
        raise MatrixOpError("Exact entry-wise integration is limited to 6 × 6.")
    out = sp.zeros(a.rows, a.cols)
    unresolved = []
    for i in range(a.rows):
        for j in range(a.cols):
            entry = a[i, j]
            val, ok = try_timed(_integrator(entry, t, lo, hi, definite), "integral", 6.0)
            if not ok or val is None or val.has(sp.Integral):
                unresolved.append((i, j))
                out[i, j] = 0
            else:
                out[i, j] = sp.simplify(val)
    res = OpResult("∫ A dt")
    if unresolved:
        raise MatrixOpError("No closed form was found for entry " + ", ".join(f"({i + 1}, {j + 1})" for i, j in unresolved[:4]) + ". Simplify that entry, or integrate it numerically in the Numerics lab.")
    res.primary = out
    res.outputs["integral"] = out
    if definite:
        res.eq(rf"\int_{{{latex_scalar(lo)}}}^{{{latex_scalar(hi)}}} {L(a)}\,d{t} = {L(out)}")
    else:
        res.eq(rf"\int {L(a)}\,d{t} = {L(out)} + C")
        res.note("C is an arbitrary constant matrix (one constant per entry).")
    res.step("Integrate every entry separately", rf"\left(\int A\,d{t}\right)_{{ij}} = \int a_{{ij}}\,d{t}")
    if not definite:
        check_equal(res.checks, "d/dt of the result gives back A", out.applyfunc(lambda e: sp.diff(e, t)), a)
    else:
        upper_deriv = out.applyfunc(lambda e: sp.diff(e, hi)) if isinstance(hi, sp.Symbol) and hi in out.free_symbols else None
        if upper_deriv is not None:
            check_equal(res.checks, "fundamental theorem: d/d(upper limit) = A(upper limit)", upper_deriv, a.subs(t, hi))
        others = [s for s in free_parameters(a) if s != t] + [s for s in (free_parameters(sp.Matrix([[lo, hi]])))]
        if not others:
            lo_f, hi_f = float(sp.N(lo)), float(sp.N(hi))
            worst = 0.0
            for i in range(a.rows):
                for j in range(a.cols):
                    fn = sp.lambdify(t, a[i, j], "numpy")
                    re_part, _ = sint.quad(lambda x, fn=fn: complex(fn(x)).real, lo_f, hi_f, limit=200)
                    im_part, _ = sint.quad(lambda x, fn=fn: complex(fn(x)).imag, lo_f, hi_f, limit=200)
                    exact_v = complex(sp.N(out[i, j]))
                    worst = max(worst, abs(complex(re_part, im_part) - exact_v))
            res.checks.add("every entry agrees with numerical quadrature (SciPy quad)", worst <= 1e-7 * max(1.0, float(max(abs(complex(sp.N(e))) for e in out))), f"largest difference {worst:.1e}")
    return res


# ------------------------------------------------------------------------------------------ eigenvalues as a parameter varies

@operation("eig_sweep", "Eigenvalues vs a parameter", "Calculus with matrices",
           "Follow the eigenvalues of A(μ) as μ varies and find where stability changes (Re λ crosses 0).",
           square_only=True,
           params=(OpParam("var", "Parameter", "text", "mu"), OpParam("minimum", "From", "float", -2.0), OpParam("maximum", "To", "float", 2.0),
                   OpParam("points", "Samples", "int", 400, minimum=20, maximum=4000)),
           keywords=("eigenvalues versus parameter", "bifurcation", "hopf", "stability boundary", "parameter sweep", "root locus"))
def _eig_sweep(a, b, p):
    declared = p["_symbols"]
    v = _variables(p["var"], a, declared)
    if len(v) != 1:
        raise MatrixOpError("Give exactly one parameter to sweep.")
    mu = v[0]
    others = [s for s in free_parameters(a) if s != mu]
    if others:
        raise MatrixOpError(f"Give {', '.join(map(str, others))} numeric values: only {mu} may stay symbolic.")
    if mu not in free_parameters(a):
        raise MatrixOpError(f"The matrix does not contain {mu}.")
    lo, hi = p["minimum"], p["maximum"]
    if not lo < hi:
        raise MatrixOpError("'From' must be smaller than 'To'.")
    n = a.rows
    if n > MAX_DIM:
        raise MatrixOpError(f"Matrices larger than {MAX_DIM} are not supported.")
    fn = sp.lambdify(mu, a, "numpy")
    values = np.linspace(lo, hi, p["points"])
    stack = np.array([np.array(fn(x), dtype=complex) for x in values])
    raw = np.linalg.eigvals(stack)
    # continuous tracking: match each sample's eigenvalues to the previous ones
    tracked = np.zeros_like(raw)
    order0 = np.lexsort((raw[0].imag, raw[0].real))
    tracked[0] = raw[0][order0]
    for k in range(1, len(values)):
        cost = np.abs(tracked[k - 1][:, None] - raw[k][None, :])
        r, c = linear_sum_assignment(cost)
        tracked[k][r] = raw[k][c]
    max_re = tracked.real.max(axis=1)
    res = OpResult("Eigenvalue sweep", exact=False)
    res.outputs.update({"values": values, "eigenvalues": tracked, "max_real": max_re, "parameter": str(mu)})
    res.eq(rf"\lambda_i({mu}),\ {mu}\in[{lo:g},{hi:g}]")
    crossings = []
    scale = max(1.0, float(np.max(np.abs(tracked))))
    for k in range(len(values) - 1):
        if (max_re[k] < 0 <= max_re[k + 1]) or (max_re[k] > 0 >= max_re[k + 1]) or (max_re[k] <= 0 < max_re[k + 1] and max_re[k] == 0):
            a_, b_ = float(values[k]), float(values[k + 1])
            fa = max_re[k]
            for _ in range(80):
                mid = 0.5 * (a_ + b_)
                fm = float(np.max(np.linalg.eigvals(np.array(fn(mid), dtype=complex)).real))
                if (fm < 0) == (fa < 0):
                    a_, fa = mid, fm
                else:
                    b_ = mid
            root = 0.5 * (a_ + b_)
            ev = np.linalg.eigvals(np.array(fn(root), dtype=complex))
            lead = ev[int(np.argmax(ev.real))]
            crossings.append((root, lead, float(np.max(ev.real))))
    res.outputs["crossings"] = crossings
    if crossings:
        for root, lead, mr in crossings:
            kind = "a complex pair crosses the imaginary axis (a Hopf-type change: oscillation switches on/off)" if abs(lead.imag) > 1e-6 * scale else "a real eigenvalue crosses zero (a saddle-node / transcritical / pitchfork-type change)"
            res.step(f"Stability changes at {mu} ≈ {root:.8g}", f"{kind}; at that value λ = {_fc(lead)}")
        res.checks.add("at every reported crossing the largest Re λ is zero", all(abs(mr) <= 1e-8 * scale for _, _, mr in crossings), "max Re λ at the refined values: " + ", ".join(f"{mr:.1e}" for _, _, mr in crossings))
    else:
        res.step("No change of stability in this range", rf"\max \operatorname{{Re}}\lambda\ \text{{stays {'negative' if max_re[0] < 0 else 'positive' if max_re[0] > 0 else 'zero'}}}")
    tr_err = float(np.max(np.abs(tracked.sum(axis=1) - np.trace(stack, axis1=1, axis2=2)))) / scale
    res.checks.add("Σ λ = tr A at every sample", tr_err <= 1e-9 * n, f"largest relative difference {tr_err:.1e}")
    jumps = np.abs(np.diff(tracked, axis=0)).max()
    typical = float(np.max(np.abs(np.diff(stack, axis=0)))) if len(stack) > 1 else 0.0
    res.checks.add("eigenvalue tracking is continuous (no swaps between curves)", bool(jumps <= 20 * max(typical, 1e-12) * n + 0.2 * scale), f"largest step between samples {float(jumps):.3g}")
    res.figures.append("sweep")
    return res


def _fc(x: complex) -> str:
    return f"{x.real:.6g}" if abs(x.imag) < 1e-12 else f"{x.real:.6g}{x.imag:+.6g}i"
