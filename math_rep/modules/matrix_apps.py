"""
Matrix workbench, part 6: MATRIX FUNCTIONS AND APPLICATIONS -- Streamlit-free.

  function         f(tA) for exp, sin, cos, sinh, cosh, sqrt, log -- exact through the eigen-decomposition P f(D) P^-1 (or the
                   Jordan form for e^A of a defective matrix), numeric through SciPy, and CHECKED by the identities each function
                   obeys (det e^A = e^tr A, sin² + cos² = I, (√A)² = A, e^(log A) = A) and by the spectral-mapping theorem
                   (the eigenvalues of f(A) are f of the eigenvalues of A);
  definiteness     is xᵀAx always positive? Eigenvalues AND Sylvester's leading minors, cross-checked, plus random-vector probes;
  change_basis     P⁻¹ A P: the same linear map in another basis (trace, determinant and spectrum must not change);
  markov           stationary distribution, communicating classes, period, absorbing-chain analysis, distribution after k steps;
  normal_modes     K v = ω² M v: the vibration modes of a mass-spring system, M-orthonormal and verified;
  pca              principal components from the SVD of the centred data matrix.

All of it is the same linear algebra the other operations use, pointed at the problems people actually bring.
"""
import math

import numpy as np
import sympy as sp
from scipy import linalg as sla

from math_rep.modules.matrix_core import (MAX_EXACT_DIM, MatrixInputError, exact_feasible, free_parameters, from_numpy, is_exact, latex_scalar,
                                 parse_cell, to_numpy)
from math_rep.modules.matrix_framework import (L, MatrixOpError, OpParam, OpResult, check_equal, need_numbers, operation, tidy, try_timed)

_FUNCS = {"exp": (sp.exp, sla.expm), "sin": (sp.sin, sla.sinm), "cos": (sp.cos, sla.cosm), "sinh": (sp.sinh, sla.sinhm),
          "cosh": (sp.cosh, sla.coshm), "sqrt": (sp.sqrt, sla.sqrtm), "log": (sp.log, sla.logm)}
LAM = sp.Symbol("lambda")


def _sorted_complex(values) -> np.ndarray:
    return np.sort_complex(np.round(np.asarray(values, dtype=complex), 8))


def _fmt(x: float) -> str:
    return f"{x:.6g}"


# ------------------------------------------------------------------------------------------ f(A)

@operation("function", "Matrix function f(t·A)", "Matrix functions & applications",
           "e^{tA}, sin, cos, sinh, cosh, √ or log of a matrix, exact through P f(D) P⁻¹ where possible, checked by identities.",
           square_only=True, params=(OpParam("f", "Function", "choice", "exp", choices=tuple(_FUNCS)), OpParam("t", "Scalar t (a number, or a declared parameter)", "text", "1")),
           keywords=("matrix exponential", "exp(a)", "e^a", "matrix function", "matrix sine", "matrix cosine", "matrix square root", "matrix logarithm", "expm"))
def _function(a, b, p):
    name = p["f"]
    try:
        t = parse_cell(p["t"], p["_symbols"])
    except MatrixInputError as exc:
        raise MatrixOpError(f"t: {exc}") from None
    sym_f, num_f = _FUNCS[name]
    n = a.rows
    m = a if t == 1 else tidy(t * a)
    has_params = bool(free_parameters(m))
    if has_params and name != "exp":
        raise MatrixOpError("With a symbolic parameter only the exponential e^{tA} has a closed form here; give the parameter(s) values for the other functions.")
    if has_params and (n > 4 or not is_exact(m)):
        raise MatrixOpError("e^{tA} with a symbolic t is supported for exact matrices up to 4 × 4.")
    res = OpResult(f"{name}(t·A)")
    arg = "tA" if t != 1 else "A"
    result = None
    diagonalised = False
    if exact_feasible(m) and n <= 4:
        dg, ok = try_timed(lambda: _diagonalize(m), "diagonalisation", 8.0)
        if ok and dg is not None:
            pm, dm = dg
            fd = sp.diag(*[sym_f(dm[i, i]) for i in range(n)])
            fd = fd.applyfunc(sp.simplify)
            exact_res, ok2 = try_timed(lambda: tidy(pm * fd * pm.inv()), "assembling f(A)", 8.0)
            if ok2:
                result = exact_res
                diagonalised = True
                res.step(f"Diagonalise {arg} = P D P⁻¹", rf"P = {L(pm)},\quad D = {L(dm)}")
                res.step(f"Apply {name} to each eigenvalue: f(A) = P f(D) P⁻¹", rf"f(D) = {L(fd)}")
        elif name == "exp":
            ex, ok3 = try_timed(lambda: m.exp(), "matrix exponential", 8.0)
            if ok3:
                result = tidy(ex)
                res.step(f"{arg} is not diagonalisable: e^{arg} is computed through its Jordan form", "")
    if result is not None and result.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise MatrixOpError(f"{name} of this matrix is not defined: an eigenvalue is outside the domain of {name} (for log, every eigenvalue must be nonzero).")
    if result is None:
        need_numbers(m, f"The numeric {name} of a matrix")
        arr = to_numpy(m)
        try:
            with np.errstate(all="ignore"):
                out = num_f(arr)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise MatrixOpError(f"{name} of this matrix could not be computed ({exc}).") from None
        if name in ("sqrt", "log"):
            out = out[0] if isinstance(out, tuple) else out
        if not np.all(np.isfinite(out)):
            raise MatrixOpError(f"{name} of this matrix is not defined (a non-finite entry appeared): for log and √ the matrix must be invertible.")
        result = from_numpy(np.asarray(out))
        res.exact = False
        res.note("Computed numerically with SciPy (the matrix is large, has decimals, or has no short exact form).")
    res.primary = result
    res.outputs["result"] = result
    res.eq(rf"{name}\!\left({L(m)}\right) = {L(result)}" if t != 1 else rf"{name}\!\left({L(a)}\right) = {L(result)}")
    # --- checks ------------------------------------------------------------------------------------------------
    numbers = not free_parameters(m) and not free_parameters(result)
    if numbers:
        arr = to_numpy(m)
        with np.errstate(all="ignore"):
            ref = num_f(arr)
        ref = ref[0] if isinstance(ref, tuple) else ref
        check_equal(res.checks, f"agrees with SciPy's {name}m", result, from_numpy(np.asarray(ref)), tol=1e-7)
        rn = to_numpy(result)
        w = np.linalg.eigvals(arr)
        with np.errstate(all="ignore"):
            mapped = {"exp": np.exp, "sin": np.sin, "cos": np.cos, "sinh": np.sinh, "cosh": np.cosh, "sqrt": np.sqrt, "log": np.log}[name](w)
        wf = np.linalg.eigvals(rn)
        close = bool(np.allclose(_sorted_complex(mapped), _sorted_complex(wf), atol=1e-5 * max(1.0, float(np.max(np.abs(mapped))))))
        res.checks.add("spectral mapping: eig f(A) = f(eig A)", close, "the eigenvalues of f(A) are f of the eigenvalues of A")
        scale = max(1.0, float(np.max(np.abs(rn))))
        with np.errstate(all="ignore"):
            if name == "exp":
                det_ok = abs(np.linalg.det(rn) - np.exp(np.trace(arr))) <= 1e-7 * max(1.0, abs(np.exp(np.trace(arr))))
                res.checks.add("det(e^M) = e^{tr M}", det_ok, f"{complex(np.linalg.det(rn)):.8g} vs {complex(np.exp(np.trace(arr))):.8g}")
                res.checks.add("e^M · e^{−M} = I", float(np.max(np.abs(rn @ sla.expm(-arr) - np.eye(n)))) <= 1e-7 * scale, "inverse property")
            elif name in ("sin", "cos"):
                other = sla.cosm(arr) if name == "sin" else sla.sinm(arr)
                res.checks.add("sin²M + cos²M = I", float(np.max(np.abs(rn @ rn + other @ other - np.eye(n)))) <= 1e-7 * scale ** 2, "Pythagorean identity")
            elif name in ("sinh", "cosh"):
                other = sla.coshm(arr) if name == "sinh" else sla.sinhm(arr)
                chk = (other @ other - rn @ rn) if name == "sinh" else (rn @ rn - other @ other)
                res.checks.add("cosh²M − sinh²M = I", float(np.max(np.abs(chk - np.eye(n)))) <= 1e-7 * scale ** 2, "hyperbolic identity")
            elif name == "sqrt":
                res.checks.add("(√M)² = M", float(np.max(np.abs(rn @ rn - arr))) <= 1e-7 * max(1.0, float(np.max(np.abs(arr)))), "principal square root squared")
            elif name == "log":
                res.checks.add("e^{log M} = M", float(np.max(np.abs(sla.expm(rn) - arr))) <= 1e-6 * max(1.0, float(np.max(np.abs(arr)))), "exp undoes log")
    elif name == "exp":
        tsym = sorted(free_parameters(m), key=str)
        if len(tsym) == 1:
            x = tsym[0]
            check_equal(res.checks, f"d/d{x} e^{{M}} = (dM/d{x}) e^{{M}}", result.diff(x), m.diff(x) * result)
            check_equal(res.checks, "e^{M} · e^{−M} = I", result * tidy((-m).exp()), sp.eye(n))
    if name == "exp" and diagonalised and not free_parameters(m):
        res.note("For a matrix that is diagonalisable with real eigenvalues, e^{tA} grows or decays along each eigenvector like e^{λt}; this is the engine behind the linear ODE solver.")
    if not is_exact(a):
        res.exact = False
    return res


def _diagonalize(m: sp.Matrix):
    try:
        return m.diagonalize()
    except sp.matrices.exceptions.MatrixError:
        return None


# ------------------------------------------------------------------------------------------ definiteness

@operation("definiteness", "Definiteness & quadratic form", "Matrix functions & applications",
           "Positive/negative definite? Eigenvalues and Sylvester's minors, the quadratic form xᵀAx, and its principal axes.", square_only=True,
           keywords=("positive definite", "negative definite", "indefinite", "quadratic form", "sylvester", "second derivative test", "principal axes"))
def _definiteness(a, b, p):
    need_numbers(a, "Definiteness")
    n = a.rows
    herm_part = tidy((a + a.H) / 2)
    res = OpResult("Definiteness")
    if not tidy(a - a.H).is_zero_matrix:
        res.note("A is not symmetric: the quadratic form xᵀAx only sees its symmetric part (A + Aᵀ)/2, which is what is analysed.")
    s = herm_part
    arr = to_numpy(s)
    if np.iscomplexobj(arr):
        w, v = np.linalg.eigh(arr)
    else:
        w, v = np.linalg.eigh(arr)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(w))))
    pos, neg, zero = int(np.sum(w > tol)), int(np.sum(w < -tol)), int(np.sum(np.abs(w) <= tol))
    if neg == 0 and zero == 0:
        kind = "positive definite"
    elif pos == 0 and zero == 0:
        kind = "negative definite"
    elif neg == 0:
        kind = "positive semi-definite"
    elif pos == 0:
        kind = "negative semi-definite"
    else:
        kind = "indefinite"
    res.outputs.update({"eigenvalues": w, "classification": kind, "symmetric_part": s, "axes": from_numpy(v)})
    xs = sp.Matrix([sp.Symbol(f"x_{i + 1}") for i in range(n)])
    if n <= 6:
        q = sp.expand((xs.H * s * xs)[0, 0]) if not np.iscomplexobj(arr) else sp.expand(sp.re((xs.T * s * xs)[0, 0]))
        res.step("Quadratic form q(x) = xᵀ S x with S the symmetric part", rf"q(x) = {sp.latex(q)}")
        res.outputs["form"] = q
    res.eq(rf"\text{{{kind}}}\quad \lambda = \{{{', '.join(_fmt(x) for x in w[:8])}{', ...' if n > 8 else ''}\}}")
    res.step("Eigenvalues of S (signs decide the class)", rf"\lambda_i = {', '.join(_fmt(x) for x in w[:8])}")
    res.step(f"Signs: {pos} positive, {neg} negative, {zero} zero", "")
    if n <= 6:
        canon = " + ".join(rf"({_fmt(x)})\,y_{{{i + 1}}}^2" for i, x in enumerate(w))
        res.step("Principal axes: in coordinates y = Qᵀx along the orthonormal eigenvectors the form is a sum of squares", rf"q = {canon}")
    # Sylvester
    minors = []
    for k in range(1, n + 1):
        sub = s[:k, :k]
        minors.append(sp.simplify(sub.det()) if exact_feasible(sub) and k <= MAX_EXACT_DIM else sp.Float(float(np.real(np.linalg.det(to_numpy(sub))))))
    res.outputs["minors"] = minors
    res.step("Leading principal minors Δ₁, Δ₂, …", ", ".join(rf"\Delta_{{{k + 1}}} = {latex_scalar(m_)}" for k, m_ in enumerate(minors[:8])))
    minors_pos = all(float(sp.N(m_)) > 1e-12 for m_ in minors)
    alt = all(float(sp.N(m_)) * ((-1) ** (k + 1)) > 1e-12 for k, m_ in enumerate(minors))
    if kind == "positive definite":
        res.checks.add("Sylvester: all leading minors > 0 agrees with all eigenvalues > 0", minors_pos, "both criteria say positive definite")
    elif kind == "negative definite":
        res.checks.add("Sylvester: minors alternate in sign (−, +, −, …) agrees with negative definite", alt, "both criteria say negative definite")
    else:
        res.checks.add("Sylvester's strict criteria correctly do not apply", not minors_pos and not alt, f"the matrix is {kind}, so neither strict sign pattern holds")
    rng = np.random.default_rng(0)
    xv = rng.normal(size=(400, n))
    vals = np.einsum("ki,ij,kj->k", xv, np.real(arr) if not np.iscomplexobj(arr) else arr, xv).real
    sc = max(1.0, float(np.max(np.abs(w))))
    ok_probe = {"positive definite": bool(np.all(vals > 0)), "negative definite": bool(np.all(vals < 0)),
                "positive semi-definite": bool(np.all(vals > -1e-9 * sc)), "negative semi-definite": bool(np.all(vals < 1e-9 * sc)),
                "indefinite": bool(np.any(vals > 0) and np.any(vals < 0))}[kind]
    res.checks.add("400 random vectors x: the sign of xᵀSx matches the class", ok_probe, f"q ranged over [{float(vals.min()):.3g}, {float(vals.max()):.3g}]")
    qv = [float((v[:, i].conj() @ arr @ v[:, i]).real) for i in range(n)]
    res.checks.add("q at each unit eigenvector equals its eigenvalue", bool(np.allclose(qv, w, atol=1e-8 * sc)), "q(vᵢ) = λᵢ")
    if kind == "indefinite":
        res.note("Indefinite: q takes both signs. As a Hessian this is a SADDLE point.")
    elif kind == "positive definite":
        res.note("Positive definite: q(x) > 0 for every x ≠ 0. As a Hessian this is a strict local MINIMUM.")
    elif kind == "negative definite":
        res.note("Negative definite. As a Hessian this is a strict local MAXIMUM.")
    else:
        res.note("Semi-definite: some eigenvalue is zero, so the second-derivative test is inconclusive along that direction.")
    res.exact = is_exact(a) and exact_feasible(a)
    if n == 2:
        res.figures.append("quadform")
    return res


# ------------------------------------------------------------------------------------------ change of basis

@operation("change_basis", "Change of basis  P⁻¹ A P", "Matrix functions & applications",
           "The same linear map written in the basis given by the columns of P.", arity=2, second_label="P (columns = new basis vectors)", square_only=True,
           keywords=("change of basis", "similar matrices", "similarity transformation", "coordinate transformation"))
def _change_basis(a, b, p):
    n = a.rows
    if b.shape != a.shape:
        raise MatrixOpError(f"P must be {n} × {n}, the same size as A.")
    res = OpResult("Change of basis")
    if exact_feasible(a) and exact_feasible(b) and n <= MAX_EXACT_DIM:
        det = b.det()
        if sp.simplify(det) == 0:
            raise MatrixOpError("P is singular: its columns are not a basis (they are linearly dependent).")
        pinv = b.inv()
        ap = tidy(a * b)
        new = tidy(pinv * ap)
        res.step("A P (apply A to each new basis vector)", L(ap))
    else:
        need_numbers(a, "Change of basis")
        need_numbers(b, "Change of basis")
        if np.linalg.matrix_rank(to_numpy(b)) < n:
            raise MatrixOpError("P is singular: its columns are not a basis (they are linearly dependent).")
        pinv = from_numpy(np.linalg.inv(to_numpy(b)))
        new = from_numpy(np.linalg.inv(to_numpy(b)) @ to_numpy(a) @ to_numpy(b))
        res.exact = False
        res.note("Computed numerically.")
    res.primary = new
    res.outputs.update({"A_new": new, "P_inverse": pinv})
    res.eq(rf"{L(b)}^{{-1}}{L(a)}{L(b)} = {L(new)}")
    res.step("The matrix of the same linear map in the new basis: A' = P⁻¹ A P", rf"A' = {L(new)}")
    res.step("Coordinates convert as x = P x'  (x' = P⁻¹ x)", "")
    check_equal(res.checks, "A P = P A'", a * b, b * new, tol=1e-8)
    check_equal(res.checks, "P A' P⁻¹ = A (back-transform)", b * new * pinv, a, tol=1e-8)
    check_equal(res.checks, "tr A' = tr A", sp.Matrix([[new.trace()]]), sp.Matrix([[a.trace()]]), tol=1e-8)
    if n <= MAX_EXACT_DIM:
        check_equal(res.checks, "det A' = det A", sp.Matrix([[new.det()]]), sp.Matrix([[a.det()]]), tol=1e-8)
    if not free_parameters(a) and not free_parameters(new):
        ev1 = _sorted_complex(np.linalg.eigvals(to_numpy(a)))
        ev2 = _sorted_complex(np.linalg.eigvals(to_numpy(new)))
        res.checks.add("similar matrices have the same eigenvalues", bool(np.allclose(ev1, ev2, atol=1e-6 * max(1.0, float(np.max(np.abs(ev1)))))), "the spectrum does not depend on the basis")
    if not free_parameters(b) and bool(np.allclose(to_numpy(b).conj().T @ to_numpy(b), np.eye(n), atol=1e-9)):
        res.note("P is orthogonal/unitary, so this is an orthogonal change of basis (lengths and angles are preserved).")
    return res


# ------------------------------------------------------------------------------------------ Markov chains

def _gcd_all(values: list[int]) -> int:
    g = 0
    for v in values:
        g = math.gcd(g, abs(v))
    return g


@operation("markov", "Markov chain analysis", "Matrix functions & applications",
           "Row-stochastic transition matrix: classes, period, stationary distribution, absorption, and the distribution after k steps.", square_only=True,
           params=(OpParam("steps", "Steps k", "int", 10, minimum=0, maximum=500),
                   OpParam("start", "Start distribution (blank = state 1)", "text", "", help="e.g. 1, 0, 0 or 1/2, 1/2, 0")),
           keywords=("markov chain", "transition matrix", "stationary distribution", "stochastic matrix", "absorbing", "random walk"))
def _markov(a, b, p):
    need_numbers(a, "A Markov chain")
    n = a.rows
    arr = to_numpy(a)
    if np.iscomplexobj(arr):
        raise MatrixOpError("Transition probabilities must be real numbers.")
    if np.any(arr < -1e-12):
        raise MatrixOpError("A transition matrix cannot have negative entries.")
    sums = arr.sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-9):
        hint = " The COLUMNS sum to 1: use the transpose of A (this tool expects each ROW to be the probabilities of leaving a state)." if np.allclose(arr.sum(axis=0), 1.0, atol=1e-9) else ""
        raise MatrixOpError("Each row must sum to 1 (row i = probabilities of moving from state i). The row sums are " + ", ".join(_fmt(x) for x in sums[:10]) + "." + hint)
    exact = exact_feasible(a) and n <= MAX_EXACT_DIM
    res = OpResult("Markov chain", exact=exact)
    # reachability and classes
    reach = (arr > 1e-15) | np.eye(n, dtype=bool)
    for k in range(n):
        reach = reach | (reach[:, [k]] & reach[[k], :])
    classes: list[list[int]] = []
    seen: set[int] = set()
    for i in range(n):
        if i in seen:
            continue
        cls = [j for j in range(n) if reach[i, j] and reach[j, i]]
        classes.append(cls)
        seen.update(cls)
    closed = [c for c in classes if all(not reach[c[0], j] or j in c for j in range(n))]
    transient = sorted(set(range(n)) - {i for c in closed for i in c})
    absorbing = [c[0] for c in closed if len(c) == 1 and arr[c[0], c[0]] > 1 - 1e-12]
    irreducible = len(classes) == 1
    period = None
    if irreducible:
        level = {0: 0}
        queue = [0]
        diffs = []
        while queue:
            u = queue.pop(0)
            for v in range(n):
                if arr[u, v] > 1e-15:
                    if v not in level:
                        level[v] = level[u] + 1
                        queue.append(v)
                    diffs.append(level[u] + 1 - level[v])
        period = _gcd_all(diffs) or 1
    regular = irreducible and period == 1
    res.outputs.update({"classes": classes, "closed_classes": closed, "transient": transient, "absorbing": absorbing, "irreducible": irreducible, "period": period, "regular": regular})
    res.step("Communicating classes (states that can reach each other)", ", ".join("{" + ", ".join(str(i + 1) for i in c) + "}" for c in classes))
    res.step("Closed (recurrent) classes", ", ".join("{" + ", ".join(str(i + 1) for i in c) + "}" for c in closed) or "none")
    if transient:
        res.step("Transient states", ", ".join(str(i + 1) for i in transient))
    if absorbing:
        res.step("Absorbing states (P_ii = 1)", ", ".join(str(i + 1) for i in absorbing))
    if irreducible:
        res.step("Period (gcd of cycle lengths)", str(period))
        res.note("The chain is " + ("REGULAR (irreducible and aperiodic): it converges to its stationary distribution from any start." if regular else f"irreducible but PERIODIC with period {period}: it cycles and does not converge, though a stationary distribution still exists."))
    else:
        res.note("The chain is reducible (more than one communicating class).")
    # stationary distributions, one per closed class
    stationary = []
    for c in closed:
        sub = a.extract(c, c) if exact else from_numpy(arr[np.ix_(c, c)])
        m_sz = len(c)
        if exact:
            null = (sub.T - sp.eye(m_sz)).nullspace()
            if len(null) != 1:
                continue
            v = null[0]
            v = (v / sum(v)).applyfunc(sp.simplify)
        else:
            sub_np = arr[np.ix_(c, c)]
            wv, vv = np.linalg.eig(sub_np.T)
            idx = int(np.argmin(np.abs(wv - 1)))
            vec = np.real(vv[:, idx])
            vec = vec / vec.sum()
            v = from_numpy(vec)
        full = sp.zeros(n, 1)
        for pos, state in enumerate(c):
            full[state] = v[pos]
        stationary.append(full)
    res.outputs["stationary"] = stationary
    for k_, pi in enumerate(stationary):
        label = "Stationary distribution π (solves πP = π, Σπ = 1)" if len(stationary) == 1 else f"Stationary distribution of closed class {k_ + 1}"
        res.step(label, rf"\pi = {L(pi.T)}")
        pi_np = to_numpy(pi).reshape(-1)
        check_equal(res.checks, f"π P = π{'' if len(stationary) == 1 else f' (class {k_ + 1})'}", pi.T * a, pi.T, tol=1e-8)
        res.checks.add("π is a probability vector (entries ≥ 0, sum 1)", bool(np.all(pi_np >= -1e-12)) and abs(pi_np.sum() - 1) < 1e-9, f"sum = {pi_np.sum():.10g}, min = {pi_np.min():.3g}")
    if len(stationary) == 1:
        pi = stationary[0]
        res.eq(rf"\pi = {L(pi.T)}")
        if irreducible:
            pn = to_numpy(pi).reshape(-1)
            res.step("Expected return times 1/πᵢ", ", ".join(rf"E_{{{i + 1}}} = {1 / pn[i]:.6g}" for i in range(min(n, 8)) if pn[i] > 0))
    elif len(stationary) > 1:
        res.eq(rf"\text{{{len(stationary)} stationary distributions (one per closed class)}}")
    # absorbing-chain analysis
    if absorbing and len(absorbing) == len(closed) and transient:
        tr = transient
        q_m = a.extract(tr, tr) if exact else from_numpy(arr[np.ix_(tr, tr)])
        r_m = a.extract(tr, absorbing) if exact else from_numpy(arr[np.ix_(tr, absorbing)])
        n_m = tidy((sp.eye(len(tr)) - q_m).inv()) if exact else from_numpy(np.linalg.inv(np.eye(len(tr)) - to_numpy(q_m)))
        b_m = tidy(n_m * r_m) if exact else from_numpy(to_numpy(n_m) @ to_numpy(r_m))
        t_m = tidy(n_m * sp.ones(len(tr), 1)) if exact else from_numpy(to_numpy(n_m) @ np.ones((len(tr), 1)))
        res.outputs.update({"fundamental": n_m, "absorption_probabilities": b_m, "expected_steps": t_m})
        res.step("Fundamental matrix N = (I − Q)⁻¹ (expected visits to each transient state)", rf"N = {L(n_m)}")
        res.step("Absorption probabilities B = N R (rows: transient states; columns: absorbing states)", rf"B = {L(b_m)}")
        res.step("Expected steps until absorption t = N·1", rf"t = {L(t_m)}")
        check_equal(res.checks, "(I − Q) N = I", (sp.eye(len(tr)) - q_m) * n_m, sp.eye(len(tr)), tol=1e-8)
        res.checks.add("each row of B sums to 1 (absorption is certain)", bool(np.allclose(to_numpy(b_m).sum(axis=1), 1.0, atol=1e-8)), "every start ends in some absorbing state")
    # evolution
    start_txt = p["start"].strip()
    if start_txt:
        try:
            x0 = sp.Matrix([[parse_cell(c, p["_symbols"]) for c in start_txt.replace(";", ",").split(",") if c.strip()]])
        except MatrixInputError as exc:
            raise MatrixOpError(f"Start distribution: {exc}") from None
        if x0.cols != n:
            raise MatrixOpError(f"The start distribution needs {n} entries (one per state), but {x0.cols} were given.")
        if abs(float(sp.N(sum(x0))) - 1) > 1e-9 or any(float(sp.N(v)) < 0 for v in x0):
            raise MatrixOpError("The start distribution must be non-negative and sum to 1.")
    else:
        x0 = sp.zeros(1, n)
        x0[0, 0] = 1
    k = p["steps"]
    history = np.zeros((k + 1, n))
    cur = to_numpy(x0).reshape(-1).astype(float)
    history[0] = cur
    for step in range(1, k + 1):
        cur = cur @ arr
        history[step] = cur
    xk = tidy(x0 * a ** k) if exact and k <= 60 else from_numpy(history[-1])
    res.outputs.update({"history": history, "start": x0, "after_k": xk})
    res.step(f"Distribution after k = {k} steps: x₀ Pᵏ", rf"x_0 = {L(x0)},\quad x_{{{k}}} = {L(xk)}")
    res.checks.add("every step's distribution sums to 1 and stays ≥ 0", bool(np.allclose(history.sum(axis=1), 1.0, atol=1e-9) and np.all(history >= -1e-12)), "probability is conserved")
    ev = np.linalg.eigvals(arr)
    mods = np.sort(np.abs(ev))[::-1]
    res.checks.add("1 is an eigenvalue and no eigenvalue exceeds 1 in modulus", bool(np.any(np.abs(ev - 1) < 1e-8) and mods[0] <= 1 + 1e-9), f"largest modulus {mods[0]:.10g}")
    if regular and n >= 2:
        lam2 = float(mods[1])
        if lam2 > 1e-12:
            res.step("Convergence rate: the second-largest |λ| controls how fast x_k → π", rf"|\lambda_2| = {lam2:.6g}\ \Rightarrow\ \text{{about }}{math.log(0.01) / math.log(lam2):.1f}\text{{ steps to get within 1\% of }}\pi" if lam2 < 1 else rf"|\lambda_2| = {lam2:.6g}")
        if len(stationary) == 1 and lam2 < 0.999:
            big = np.linalg.matrix_power(arr, 4000)
            pi_np = to_numpy(stationary[0]).reshape(-1)
            res.checks.add("Pᵏ → every row equal to π (k = 4000)", bool(np.allclose(big, np.tile(pi_np, (n, 1)), atol=1e-6)), f"largest deviation {float(np.max(np.abs(big - np.tile(pi_np, (n, 1))))):.1e}")
    res.figures.append("series")
    res.primary = a
    return res


# ------------------------------------------------------------------------------------------ normal modes

@operation("normal_modes", "Normal modes (K v = ω² M v)", "Matrix functions & applications",
           "Vibration modes of a mass–spring system from the stiffness matrix K (A) and mass matrix M (B; blank = identity).", arity=2, optional_b=True,
           second_label="M (mass matrix, optional)", square_only=True,
           keywords=("normal modes", "coupled oscillators", "vibration modes", "mass spring", "natural frequencies", "generalized eigenvalue"))
def _normal_modes(a, b, p):
    need_numbers(a, "Normal modes")
    n = a.rows
    m_mat = b if b is not None else sp.eye(n)
    if m_mat.shape != a.shape:
        raise MatrixOpError(f"M must be {n} × {n}, the same size as K.")
    need_numbers(m_mat, "Normal modes")
    k_np, m_np = to_numpy(a), to_numpy(m_mat)
    if np.iscomplexobj(k_np) or np.iscomplexobj(m_np):
        raise MatrixOpError("Normal modes need real K and M.")
    if not np.allclose(k_np, k_np.T, atol=1e-10 * max(1.0, float(np.max(np.abs(k_np))))):
        raise MatrixOpError("The stiffness matrix K must be symmetric (K = Kᵀ).")
    if not np.allclose(m_np, m_np.T, atol=1e-10 * max(1.0, float(np.max(np.abs(m_np))))):
        raise MatrixOpError("The mass matrix M must be symmetric (M = Mᵀ).")
    if np.min(np.linalg.eigvalsh(m_np)) <= 0:
        raise MatrixOpError("The mass matrix M must be positive definite (every mass positive).")
    w2, v = sla.eigh(k_np, m_np)
    res = OpResult("Normal modes", exact=False)
    scale = max(1.0, float(np.max(np.abs(w2))))
    omega = np.sqrt(np.where(w2 > 0, w2, 0.0))
    res.outputs.update({"omega_squared": w2, "omega": omega, "modes": from_numpy(v), "frequency": omega / (2 * math.pi)})
    lam = sp.Symbol("w2")
    if n <= 4 and exact_feasible(a) and exact_feasible(m_mat):
        poly = sp.expand((a - lam * m_mat).det())
        res.step("Characteristic equation det(K − ω² M) = 0", rf"{sp.latex(poly)} = 0")
        roots, ok = try_timed(lambda: sp.roots(sp.Poly(poly, lam)), "roots", 4.0)
        if ok and roots and sum(roots.values()) == n:
            res.step("Exact ω²", ", ".join(rf"\omega^2 = {latex_scalar(sp.simplify(r))}" for r in sorted(roots, key=lambda x: float(sp.N(x)))))
    res.eq(rf"\omega^2 = \{{{', '.join(_fmt(x) for x in w2[:8])}\}},\quad \omega = \{{{', '.join(_fmt(x) for x in omega[:8])}\}}")
    for i in range(min(n, 6)):
        shape = from_numpy(v[:, [i]])
        res.step(f"Mode {i + 1}: ω = {_fmt(omega[i])} rad/s (f = {_fmt(omega[i] / (2 * math.pi))} Hz, period {_fmt(2 * math.pi / omega[i]) if omega[i] > 1e-12 else '∞'} s)", rf"v_{{{i + 1}}} = {L(shape)}")
    res.step("General motion", r"x(t) = \sum_i c_i \cos(\omega_i t + \varphi_i)\, v_i")
    res.checks.add("K v = ω² M v for every mode", float(np.max(np.abs(k_np @ v - m_np @ v * w2))) <= 1e-9 * scale * max(1.0, float(np.max(np.abs(m_np)))), f"largest residual {float(np.max(np.abs(k_np @ v - m_np @ v * w2))):.1e}")
    res.checks.add("modes are M-orthonormal: Vᵀ M V = I", float(np.max(np.abs(v.T @ m_np @ v - np.eye(n)))) < 1e-9, f"deviation {float(np.max(np.abs(v.T @ m_np @ v - np.eye(n)))):.1e}")
    res.checks.add("Vᵀ K V = diag(ω²)", float(np.max(np.abs(v.T @ k_np @ v - np.diag(w2)))) <= 1e-9 * scale, "the modes decouple the equations of motion")
    res.checks.add("Σ ω² = tr(M⁻¹K)", abs(float(np.sum(w2)) - float(np.trace(np.linalg.solve(m_np, k_np)))) <= 1e-9 * scale * n, f"{float(np.sum(w2)):.8g}")
    if np.min(w2) < -1e-9 * scale:
        res.note("A negative ω² means K is not positive semi-definite: that mode grows exponentially (the equilibrium is unstable).")
    if np.min(np.abs(w2)) < 1e-9 * scale:
        res.note("A zero ω² is a rigid-body mode (the whole system can drift or rotate without stretching any spring).")
    res.figures.append("modes")
    res.primary = from_numpy(v)
    return res


# ------------------------------------------------------------------------------------------ PCA

@operation("pca", "Principal component analysis", "Matrix functions & applications",
           "Rows = observations, columns = variables: principal axes, explained variance and scores from the SVD.",
           params=(OpParam("k", "Components to keep", "int", 2, minimum=1, maximum=60), OpParam("standardize", "Standardise columns (z-scores)", "bool", False)),
           keywords=("pca", "principal component", "principal components", "covariance matrix", "explained variance"))
def _pca(a, b, p):
    need_numbers(a, "PCA")
    x = to_numpy(a)
    if np.iscomplexobj(x):
        raise MatrixOpError("PCA needs real data.")
    n_obs, n_var = x.shape
    if n_obs < 3 or n_var < 2:
        raise MatrixOpError("PCA needs at least 3 observations (rows) and 2 variables (columns).")
    k = min(p["k"], n_var)
    mean = x.mean(axis=0)
    xc = x - mean
    if p["standardize"]:
        sd = xc.std(axis=0, ddof=1)
        if np.any(sd < 1e-12):
            raise MatrixOpError("A column is constant, so it cannot be standardised.")
        xc = xc / sd
    cov = xc.T @ xc / (n_obs - 1)
    u, s, vh = np.linalg.svd(xc, full_matrices=False)
    var = s ** 2 / (n_obs - 1)
    ratio = var / var.sum() if var.sum() > 0 else var
    loadings = vh.T
    scores = xc @ loadings
    res = OpResult("PCA", exact=False)
    res.outputs.update({"mean": mean, "centered": xc, "covariance": cov, "eigenvalues": var, "ratio": ratio, "loadings": loadings, "scores": scores, "k": k})
    res.step("Mean of each column" + (" (columns then divided by their standard deviation)" if p["standardize"] else ""), rf"\bar x = {L(from_numpy(mean.reshape(1, -1)))}")
    if n_var <= 6:
        res.step("Covariance matrix C = X_cᵀ X_c / (n − 1)", rf"C = {L(from_numpy(cov))}")
    res.step("Explained variance (eigenvalues of C = σ²/(n − 1)) and ratios", ", ".join(rf"\lambda_{{{i + 1}}} = {var[i]:.5g}\ ({100 * ratio[i]:.1f}\%)" for i in range(min(n_var, 8))))
    res.step(f"Principal axes (loadings) of the first {k} component(s), as columns", L(from_numpy(loadings[:, :k])) if n_var <= 8 else rf"\text{{{n_var} \times {k} matrix}}")
    res.eq(rf"\text{{first {k} component(s) explain }} {100 * float(ratio[:k].sum()):.1f}\%\ \text{{of the variance}}")
    res.primary = from_numpy(scores[:, :k])
    res.checks.add("covariance agrees with NumPy's cov", bool(np.allclose(cov, np.cov(xc, rowvar=False), atol=1e-9 * max(1.0, float(np.max(np.abs(cov)))))), "XᵀX/(n−1)")
    ev = np.linalg.eigvalsh(cov)[::-1]
    res.checks.add("eigenvalues of C equal σ²/(n − 1) from the SVD", bool(np.allclose(ev[:len(var)], var, atol=1e-8 * max(1.0, float(var.max())))), f"largest difference {float(np.max(np.abs(ev[:len(var)] - var))):.1e}")
    res.checks.add("loadings are orthonormal", bool(np.allclose(loadings.T @ loadings, np.eye(n_var), atol=1e-9)), "VᵀV = I")
    res.checks.add("variance of each score column equals its eigenvalue", bool(np.allclose(scores.var(axis=0, ddof=1), var, atol=1e-8 * max(1.0, float(var.max())))), "Var(PCⱼ) = λⱼ")
    res.checks.add("explained-variance ratios sum to 1; total variance = tr C", abs(ratio.sum() - 1) < 1e-9 and abs(var.sum() - np.trace(cov)) < 1e-8 * max(1.0, float(np.trace(cov))), f"Σ = {ratio.sum():.10g}")
    recon = scores[:, :k] @ loadings[:, :k].T
    err = float(np.sum((xc - recon) ** 2))
    res.checks.add("reconstruction error with k components = (n − 1) Σ_{j>k} λⱼ", abs(err - (n_obs - 1) * float(var[k:].sum())) <= 1e-8 * max(1.0, err), f"{err:.6g}")
    res.figures.extend(["scree", "scores"])
    return res
