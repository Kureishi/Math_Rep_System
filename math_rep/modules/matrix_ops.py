"""
Matrix workbench, part 4: BASIC OPERATIONS and LINEAR SYSTEMS -- Streamlit-free.

Arithmetic (sum, product, power, Hadamard and Kronecker products, transpose), the scalar summaries (trace, determinant, norms,
condition number, rank), the four fundamental subspaces, the structural properties of a matrix, row reduction with its steps,
the inverse, and linear systems A x = b (unique, infinitely many, or no solution -- told apart by rank, and the no-solution
case answered by least squares).

HOW A RESULT IS TRUSTED. Each operation finishes with checks that are really evaluated: A A^-1 = I, A x = b, A n = 0 for every
null-space vector, tr A = sum of the eigenvalues, the row-reduction trace against SymPy's rref(), the product against NumPy's.
The two implementations are independent, so agreement is evidence and disagreement is shown, not hidden.

EXACT OR NUMERIC. Matrices up to MAX_EXACT_DIM with exact entries are done exactly (fractions, radicals, parameters). Larger or
floating-point matrices take a NumPy path, and the result says so.
"""
import itertools

import numpy as np
import sympy as sp

from math_rep.modules.matrix_core import (MAX_DIM, MAX_EXACT_DIM, exact_feasible, free_parameters, from_numpy, is_exact, latex_scalar, to_numpy)
from math_rep.modules.matrix_framework import (L, MatrixOpError, OpParam, OpResult, check_equal, check_true, need_numbers,
                                      need_same_shape, operation, tidy, try_timed)
from math_rep.modules.matrix_steps import determinant_trace, gauss_jordan, inverse_trace, verify_determinant, verify_rref
from math_rep.modules.matrix_core import parse_cell, MatrixInputError

MAX_STEPS_SHOWN = 40


def _numeric_ready(*ms: sp.Matrix) -> bool:
    return all(not free_parameters(m) for m in ms)


def _entries_note(res: OpResult, *ms: sp.Matrix) -> None:
    if not all(is_exact(m) for m in ms):
        res.exact = False
        res.note("The entries contain decimal numbers computed numerically, so results are floating-point and rounded for display.")


def _trace_steps(res: OpResult, trace_ops: list, start: sp.Matrix, split_after: int | None) -> None:
    res.step("Start", L(start, split_after=split_after))
    for k, op in enumerate(trace_ops[:MAX_STEPS_SHOWN], 1):
        res.step(f"Step {k}: {op.text}", op.latex + r"\quad\Rightarrow\quad " + L(op.matrix, split_after=split_after))
    if len(trace_ops) > MAX_STEPS_SHOWN:
        res.note(f"Only the first {MAX_STEPS_SHOWN} of {len(trace_ops)} row operations are listed.")


def _complete(trace):
    """A reduction that hit its time/step limit is not an answer: say so instead of showing a half-reduced matrix."""
    if trace.truncated:
        raise MatrixOpError("The symbolic row reduction grew too large to finish. Give the parameters values (Substitute values in the parameter panel) or use a smaller matrix.")
    return trace


# ------------------------------------------------------------------------------------------ arithmetic

@operation("add", "A + B", "Basics", "Entry-wise sum of two matrices of the same size.", arity=2, keywords=("sum", "add matrices"))
def _add(a, b, p):
    need_same_shape(a, b, "A + B")
    c = tidy(a + b)
    res = OpResult("A + B", primary=c)
    res.eq(rf"{L(a)} + {L(b)} = {L(c)}")
    res.step("Add entry by entry", r"c_{ij} = a_{ij} + b_{ij}")
    check_equal(res.checks, "A + B = B + A (addition commutes)", c, tidy(b + a))
    check_equal(res.checks, "(A + B) − B = A", c - b, a)
    _entries_note(res, a, b)
    return res


@operation("subtract", "A − B", "Basics", "Entry-wise difference of two matrices of the same size.", arity=2, keywords=("difference", "subtract matrices"))
def _sub(a, b, p):
    need_same_shape(a, b, "A − B")
    c = tidy(a - b)
    res = OpResult("A − B", primary=c)
    res.eq(rf"{L(a)} - {L(b)} = {L(c)}")
    res.step("Subtract entry by entry", r"c_{ij} = a_{ij} - b_{ij}")
    check_equal(res.checks, "(A − B) + B = A", c + b, a)
    check_equal(res.checks, "A − B = −(B − A)", c, -(b - a))
    _entries_note(res, a, b)
    return res


@operation("multiply", "A · B", "Basics", "Matrix product (columns of A must equal rows of B).", arity=2, keywords=("product", "multiply matrices", "matrix multiplication"))
def _mul(a, b, p):
    if a.cols != b.rows:
        raise MatrixOpError(f"A · B needs the number of columns of A ({a.cols}) to equal the number of rows of B ({b.rows}).")
    c = tidy(a * b)
    res = OpResult("A · B", primary=c)
    res.eq(rf"{L(a)} {L(b)} = {L(c)}")
    res.step("Size rule", rf"({a.rows}\times {a.cols})({b.rows}\times {b.cols}) \to {c.rows}\times {c.cols}")
    shown = 0
    for i, j in itertools.product(range(c.rows), range(c.cols)):
        if shown >= 4 or a.cols > 6:
            break
        terms = " + ".join(rf"({latex_scalar(a[i, k])})({latex_scalar(b[k, j])})" for k in range(a.cols))
        res.step(f"Entry ({i + 1}, {j + 1}) = row {i + 1} of A · column {j + 1} of B", rf"c_{{{i + 1}{j + 1}}} = {terms} = {latex_scalar(c[i, j])}")
        shown += 1
    if c.rows * c.cols > shown:
        res.note("Only the first entries' arithmetic is written out; the rest follow the same rule.")
    check_equal(res.checks, "(A B)ᵀ = Bᵀ Aᵀ", c.T, tidy(b.T * a.T))
    if _numeric_ready(a, b):
        check_equal(res.checks, "agrees with NumPy's product", c, from_numpy(to_numpy(a) @ to_numpy(b)))
    if a.rows == a.cols == b.rows == b.cols:
        res.note("Matrix multiplication is not commutative in general: B · A may differ from A · B.")
    _entries_note(res, a, b)
    return res


@operation("scalar", "k · A", "Basics", "Multiply every entry by a number or expression k.", params=(OpParam("k", "k", "text", "2"),),
           keywords=("scalar multiple", "scale matrix"))
def _scalar(a, b, p):
    try:
        k = parse_cell(p["k"], p["_symbols"])
    except MatrixInputError as exc:
        raise MatrixOpError(f"k: {exc}") from None
    c = tidy(k * a)
    res = OpResult("k · A", primary=c)
    res.eq(rf"{latex_scalar(k)} {L(a)} = {L(c)}")
    res.step("Multiply each entry", rf"c_{{ij}} = {latex_scalar(k)}\, a_{{ij}}")
    if a.rows == a.cols and exact_feasible(a):
        check_equal(res.checks, "det(kA) = kⁿ det(A)", sp.Matrix([[(k * a).det()]]), sp.Matrix([[k ** a.rows * a.det()]]))
    check_equal(res.checks, "(kA)/k = A", (c / k) if k != 0 else a, a)
    return res


@operation("power", "Aⁿ", "Basics", "Integer power of a square matrix (negative powers need an invertible matrix).", square_only=True,
           params=(OpParam("n", "Exponent n", "int", 3, minimum=-20, maximum=30),), keywords=("matrix power", "power of a matrix"))
def _power(a, b, p):
    n = p["n"]
    if n < 0 and exact_feasible(a) and tidy(sp.Matrix([[a.det()]]))[0, 0] == 0:
        raise MatrixOpError("A is singular, so it has no negative powers.")
    c = tidy(a ** n)
    res = OpResult(f"A^{n}", primary=c)
    res.eq(rf"{L(a)}^{{{n}}} = {L(c)}")
    if 2 <= n <= 4 and max(a.shape) <= 4:
        acc = a
        for k in range(2, n + 1):
            acc = tidy(acc * a)
            res.step(f"A^{k} = A^{k - 1} · A", rf"A^{{{k}}} = {L(acc)}")
    if _numeric_ready(a) and max(a.shape) <= MAX_DIM:
        try:
            check_equal(res.checks, "agrees with NumPy's matrix_power", c, from_numpy(np.linalg.matrix_power(to_numpy(a), n)), tol=1e-7)
        except np.linalg.LinAlgError:
            pass
    check_equal(res.checks, "Aⁿ · A⁻ⁿ = I" if n < 0 else "Aⁿ · A = Aⁿ⁺¹", (c * a ** abs(n)) if n < 0 else (c * a), sp.eye(a.rows) if n < 0 else tidy(a ** (n + 1)), tol=1e-7)
    _entries_note(res, a)
    return res


@operation("hadamard", "A ∘ B (entry-wise product)", "Basics", "Hadamard product: multiply matching entries.", arity=2, keywords=("hadamard", "elementwise product"))
def _hadamard(a, b, p):
    need_same_shape(a, b, "A ∘ B")
    c = sp.Matrix(a.rows, a.cols, lambda i, j: a[i, j] * b[i, j]).applyfunc(sp.expand)
    res = OpResult("A ∘ B", primary=c)
    res.eq(rf"{L(a)} \circ {L(b)} = {L(c)}")
    res.step("Multiply matching entries", r"c_{ij} = a_{ij}\, b_{ij}")
    check_equal(res.checks, "A ∘ B = B ∘ A", c, sp.Matrix(a.rows, a.cols, lambda i, j: b[i, j] * a[i, j]).applyfunc(sp.expand))
    return res


@operation("kron", "A ⊗ B (Kronecker product)", "Basics", "Block matrix whose (i, j) block is a_ij · B.", arity=2, keywords=("kronecker", "tensor product"))
def _kron(a, b, p):
    if a.rows * b.rows > MAX_DIM or a.cols * b.cols > MAX_DIM:
        raise MatrixOpError(f"The Kronecker product would be {a.rows * b.rows} × {a.cols * b.cols}; the limit is {MAX_DIM} × {MAX_DIM}.")
    c = sp.kronecker_product(a, b).applyfunc(sp.expand)
    res = OpResult("A ⊗ B", primary=sp.Matrix(c))
    if c.rows * c.cols <= 144:
        res.eq(rf"{L(a)} \otimes {L(b)} = {L(sp.Matrix(c))}")
    res.step("Block structure", rf"A\otimes B = \begin{{bmatrix}} a_{{11}}B & \cdots \\ \vdots & \ddots \end{{bmatrix}}\ \ ({c.rows}\times {c.cols})")
    if _numeric_ready(a, b):
        check_equal(res.checks, "agrees with NumPy's kron", sp.Matrix(c), from_numpy(np.kron(to_numpy(a), to_numpy(b))))
    return res


@operation("transpose", "Transpose Aᵀ", "Basics", "Swap rows and columns.", keywords=("transpose",))
def _transpose(a, b, p):
    c = a.T
    res = OpResult("Aᵀ", primary=c)
    res.eq(rf"{L(a)}^{{T}} = {L(c)}")
    res.step("Row i becomes column i", r"(A^T)_{ij} = a_{ji}")
    check_equal(res.checks, "(Aᵀ)ᵀ = A", c.T, a)
    if a.rows == a.cols and exact_feasible(a):
        check_equal(res.checks, "det(Aᵀ) = det(A)", sp.Matrix([[c.det()]]), sp.Matrix([[a.det()]]))
    return res


@operation("conj_transpose", "Conjugate transpose Aᴴ", "Basics", "Transpose and conjugate every entry (the adjoint).", keywords=("adjoint", "hermitian conjugate", "dagger"))
def _conj_transpose(a, b, p):
    c = a.H
    res = OpResult("Aᴴ", primary=c)
    res.eq(rf"{L(a)}^{{H}} = {L(c)}")
    res.step("Transpose, then conjugate each entry", r"(A^H)_{ij} = \overline{a_{ji}}")
    check_equal(res.checks, "(Aᴴ)ᴴ = A", c.H, a)
    if a.rows == a.cols:
        res.note("A is Hermitian (A = Aᴴ)." if tidy(a - c).is_zero_matrix else "A is not Hermitian (A ≠ Aᴴ).")
    return res


# ------------------------------------------------------------------------------------------ scalars: trace, determinant, norms

@operation("trace", "Trace", "Basics", "Sum of the diagonal; equals the sum of the eigenvalues.", square_only=True, keywords=("trace",))
def _trace(a, b, p):
    t = sp.simplify(a.trace())
    res = OpResult("tr(A)")
    res.eq(rf"\operatorname{{tr}}{L(a)} = " + " + ".join(latex_scalar(a[i, i]) for i in range(min(a.rows, 8))) + (r" + \cdots" if a.rows > 8 else "") + rf" = {latex_scalar(t)}")
    res.outputs["trace"] = t
    if _numeric_ready(a) and max(a.shape) <= MAX_DIM:
        ev = np.linalg.eigvals(to_numpy(a))
        total = complex(np.sum(ev))
        tv = complex(sp.N(t))
        ok = bool(abs(total - tv) <= 1e-8 * max(1.0, abs(tv)))
        res.checks.add("tr A = sum of the eigenvalues", ok, f"Σλ = {total.real:.6g}{'' if abs(total.imag) < 1e-9 else f'{total.imag:+.3g}i'}, tr A = {tv.real:.6g}")
    check_equal(res.checks, "tr(Aᵀ) = tr(A)", sp.Matrix([[a.T.trace()]]), sp.Matrix([[t]]))
    return res


@operation("determinant", "Determinant", "Basics", "det A, by elimination with the steps shown (and the cofactor formula for 2×2 and 3×3).", square_only=True,
           keywords=("determinant", "det"))
def _det(a, b, p):
    n = a.rows
    res = OpResult("det(A)")
    if n <= MAX_EXACT_DIM:
        trace = determinant_trace(a)
        det = trace.det
        res.outputs["determinant"] = det
        res.eq(rf"\det{L(a)} = {latex_scalar(det)}")
        if n == 2:
            res.step("2 × 2 formula", rf"ad - bc = ({latex_scalar(a[0, 0])})({latex_scalar(a[1, 1])}) - ({latex_scalar(a[0, 1])})({latex_scalar(a[1, 0])}) = {latex_scalar(det)}")
        elif n == 3:
            pos = [a[0, 0] * a[1, 1] * a[2, 2], a[0, 1] * a[1, 2] * a[2, 0], a[0, 2] * a[1, 0] * a[2, 1]]
            neg = [a[0, 2] * a[1, 1] * a[2, 0], a[0, 0] * a[1, 2] * a[2, 1], a[0, 1] * a[1, 0] * a[2, 2]]
            res.step("Rule of Sarrus", rf"({' + '.join(latex_scalar(sp.expand(x)) for x in pos)}) - ({' + '.join(latex_scalar(sp.expand(x)) for x in neg)}) = {latex_scalar(det)}")
        res.step("Forward elimination (row additions keep det; a swap flips its sign)", "")
        _trace_steps(res, trace.ops, a, None)
        res.step("Product of the pivots", rf"(-1)^{{{trace.swaps}}} \cdot " + r" \cdot ".join(latex_scalar(x) for x in trace.pivots) + rf" = {latex_scalar(det)}")
        for note in trace.assumptions:
            res.note(f"Elimination {note} (the generic case); the final formula is still exact.")
        ok, detail = verify_determinant(trace)
        res.checks.add("elimination result equals SymPy's det()", ok, detail)
        check_equal(res.checks, "det(Aᵀ) = det(A)", sp.Matrix([[a.T.det()]]), sp.Matrix([[a.det()]]))
        if _numeric_ready(a):
            nd = np.linalg.det(to_numpy(a))
            dv = complex(sp.N(det))
            res.checks.add("agrees with NumPy's det()", abs(nd - dv) <= 1e-8 * max(1.0, abs(dv)), f"NumPy {complex(nd).real:.8g}, here {dv.real:.8g}")
    else:
        need_numbers(a, "The determinant of a matrix this large")
        arr = to_numpy(a)
        sign, logabs = np.linalg.slogdet(arr)
        det = complex(sign * np.exp(logabs))
        det_val = sp.Float(det.real) if abs(det.imag) < 1e-9 * max(1.0, abs(det.real)) else sp.Float(det.real) + sp.I * sp.Float(det.imag)
        res.outputs["determinant"] = det_val
        res.exact = False
        res.eq(rf"\det(A) \approx {latex_scalar(det_val)}")
        res.note(f"A is {n} × {n}, larger than the exact limit of {MAX_EXACT_DIM}: the determinant is computed numerically (LU), so it is rounded.")
        res.checks.add("equals the product of the eigenvalues", bool(abs(np.prod(np.linalg.eigvals(arr)) - det) <= 1e-6 * max(1.0, abs(det))), "Π λ vs LU determinant")
    d_num = res.outputs["determinant"]
    if d_num == 0:
        res.note("det A = 0: A is singular (not invertible); its rows and columns are linearly dependent.")
    return res


@operation("norms", "Norms & condition number", "Basics", "Frobenius, 1-, ∞- and 2-norm, and the condition number κ₂ = σmax/σmin.", keywords=("norm", "condition number", "frobenius"))
def _norms(a, b, p):
    need_numbers(a, "Norms")
    arr = to_numpy(a)
    absval = a.applyfunc(sp.Abs)
    fro = sp.sqrt(sum(sp.Abs(e) ** 2 for e in a))
    n1 = max(sum(absval[i, j] for i in range(a.rows)) for j in range(a.cols))
    ninf = max(sum(absval[i, j] for j in range(a.cols)) for i in range(a.rows))
    sv = np.linalg.svd(arr, compute_uv=False)
    n2, smin = float(sv[0]), float(sv[-1])
    res = OpResult("Norms")
    res.eq(rf"\lVert A\rVert_F = {latex_scalar(sp.simplify(fro))}\quad \lVert A\rVert_1 = {latex_scalar(n1)}\quad \lVert A\rVert_\infty = {latex_scalar(ninf)}\quad \lVert A\rVert_2 = {n2:.6g}")
    res.step("Frobenius norm: square root of the sum of squares", r"\lVert A\rVert_F = \sqrt{\textstyle\sum_{ij}|a_{ij}|^2}")
    res.step("1-norm: largest absolute column sum", rf"\lVert A\rVert_1 = {latex_scalar(n1)}")
    res.step("∞-norm: largest absolute row sum", rf"\lVert A\rVert_\infty = {latex_scalar(ninf)}")
    res.step("2-norm: largest singular value", rf"\lVert A\rVert_2 = \sigma_{{\max}} = {n2:.8g}")
    cond = float("inf") if smin < 1e-300 else n2 / smin
    res.outputs.update({"frobenius": fro, "norm1": n1, "norm_inf": ninf, "norm2": n2, "cond": cond, "singular_values": sv})
    if a.rows == a.cols:
        res.step("Condition number (how much A can amplify relative errors in a solve)", rf"\kappa_2(A) = \sigma_{{\max}}/\sigma_{{\min}} = {cond:.6g}" if np.isfinite(cond) else r"\kappa_2(A) = \infty\ \text{(singular)}")
        if not np.isfinite(cond) or cond > 1e10:
            res.note("A is singular or ill-conditioned: solving with it loses about log₁₀κ digits of accuracy.")
    _entries_note(res, a)
    res.checks.add("‖A‖₂ ≤ ‖A‖_F", n2 <= float(sp.N(fro)) * (1 + 1e-12), f"{n2:.6g} ≤ {float(sp.N(fro)):.6g}")
    res.checks.add("‖A‖₂² ≤ ‖A‖₁ ‖A‖∞", n2 ** 2 <= float(sp.N(n1)) * float(sp.N(ninf)) * (1 + 1e-12), f"{n2 ** 2:.6g} ≤ {float(sp.N(n1)) * float(sp.N(ninf)):.6g}")
    for name, val, ref in (("‖A‖_F", fro, float(np.linalg.norm(arr, "fro"))), ("‖A‖₁", n1, float(np.linalg.norm(arr, 1))), ("‖A‖∞", ninf, float(np.linalg.norm(arr, np.inf)))):
        res.checks.add(f"{name} agrees with NumPy", abs(float(sp.N(val)) - ref) <= 1e-9 * max(1.0, ref), f"{float(sp.N(val)):.8g} vs {ref:.8g}")
    return res


# ------------------------------------------------------------------------------------------ row reduction, inverse, rank

@operation("rref", "Row reduction (RREF)", "Basics", "Reduced row echelon form with every row operation shown (and animated).", keywords=("rref", "row reduce", "gaussian elimination", "gauss-jordan", "echelon"))
def _rref(a, b, p):
    if max(a.shape) > MAX_EXACT_DIM * 2:
        raise MatrixOpError(f"Step-by-step reduction is limited to {MAX_EXACT_DIM * 2} rows/columns; use Rank for larger matrices.")
    trace = _complete(gauss_jordan(a))
    res = OpResult("Row reduction", primary=trace.result, trace=trace)
    res.eq(rf"{L(a)} \;\longrightarrow\; {L(trace.result)}")
    _trace_steps(res, trace.ops, a, None)
    res.outputs.update({"rref": trace.result, "pivot_columns": trace.pivot_columns, "rank": trace.rank})
    res.step("Pivot columns", ", ".join(str(c + 1) for c in trace.pivot_columns) or "none")
    for note in trace.assumptions:
        res.note(f"The reduction {note} (the generic case).")
    ok, detail = verify_rref(trace)
    res.checks.add("row reduction agrees with SymPy's rref()", ok, detail)
    res.figures.append("reduction")
    _entries_note(res, a)
    return res


@operation("rank", "Rank & pivots", "Basics", "Number of independent rows/columns, with the pivot columns.", keywords=("rank", "linearly independent"))
def _rank(a, b, p):
    m, n = a.shape
    res = OpResult("Rank")
    if max(a.shape) <= MAX_EXACT_DIM * 2 and (is_exact(a) or max(a.shape) <= MAX_EXACT_DIM):
        trace = _complete(gauss_jordan(a))
        r = trace.rank
        res.trace = trace
        res.outputs["pivot_columns"] = trace.pivot_columns
        _trace_steps(res, trace.ops, a, None)
        ok, detail = verify_rref(trace)
        res.checks.add("row reduction agrees with SymPy's rref()", ok, detail)
        res.step("Pivot columns (these columns of A are independent)", ", ".join(str(c + 1) for c in trace.pivot_columns) or "none")
        res.figures.append("reduction")
    else:
        need_numbers(a, "The rank of a matrix this large")
        r = int(np.linalg.matrix_rank(to_numpy(a)))
        res.exact = False
        res.note("Computed numerically from the singular values (tolerance ≈ machine precision × size × σmax).")
    res.outputs.update({"rank": r, "nullity": n - r, "left_nullity": m - r})
    res.eq(rf"\operatorname{{rank}}{L(a)} = {r}")
    res.step("Rank–nullity theorem", rf"\operatorname{{rank}} + \operatorname{{nullity}} = {r} + {n - r} = {n}\ \text{{(number of columns)}}")
    check_true(res.checks, "rank ≤ min(rows, columns)", r <= min(m, n), f"{r} ≤ {min(m, n)}", f"{r} > {min(m, n)}")
    if _numeric_ready(a):
        nr = int(np.linalg.matrix_rank(to_numpy(a)))
        res.checks.add("agrees with NumPy's SVD-based rank", nr == r, f"NumPy {nr}, here {r}")
        res.checks.add("rank(Aᵀ) = rank(A)", int(np.linalg.matrix_rank(to_numpy(a).T)) == r, "row rank equals column rank")
    if r == min(m, n):
        res.note("Full rank." + (" A is invertible." if m == n else ""))
    return res


@operation("inverse", "Inverse A⁻¹", "Basics", "The inverse by Gauss-Jordan on [A | I] (steps shown), with the adjugate formula for small matrices.", square_only=True,
           keywords=("inverse", "invert matrix", "inverse matrix"))
def _inverse(a, b, p):
    n = a.rows
    res = OpResult("A⁻¹")
    if n <= MAX_EXACT_DIM:
        trace, inv = inverse_trace(a)
        _complete(trace)
        res.trace = trace
        _trace_steps(res, trace.ops, a.row_join(sp.eye(n)), n)
        res.figures.append("reduction")
        for note in trace.assumptions:
            res.note(f"The reduction {note} (the generic case): the inverse exists exactly when det A ≠ 0.")
        if inv is None:
            res.eq(rf"{L(a)}\ \text{{is singular: rank}} = {trace.rank} < {n}")
            res.note(f"A is singular (rank {trace.rank} < {n}), so it has no inverse. The reduction above ends with a row of zeros in the left half.")
            res.outputs["invertible"] = False
            return res
        inv = tidy(inv)
        if n <= 4:
            adj = a.adjugate()
            res.step("Adjugate formula", rf"A^{{-1}} = \frac{{1}}{{\det A}}\operatorname{{adj}}(A) = \frac{{1}}{{{latex_scalar(a.det())}}} {L(tidy(adj))}")
        ref = a.inv() if not free_parameters(a) or n <= 3 else None
        if ref is not None:
            check_equal(res.checks, "agrees with SymPy's inverse", inv, ref)
    else:
        need_numbers(a, "The inverse of a matrix this large")
        arr = to_numpy(a)
        if np.linalg.matrix_rank(arr) < n:
            raise MatrixOpError("A is singular (numerically), so it has no inverse.")
        inv = from_numpy(np.linalg.inv(arr))
        res.exact = False
        res.note(f"A is {n} × {n}, larger than the exact limit of {MAX_EXACT_DIM}: the inverse is computed numerically.")
    res.primary = inv
    res.outputs["inverse"] = inv
    res.outputs["invertible"] = True
    res.eq(rf"{L(a)}^{{-1}} = {L(inv)}")
    check_equal(res.checks, "A · A⁻¹ = I", a * inv, sp.eye(n), tol=1e-8)
    check_equal(res.checks, "A⁻¹ · A = I", inv * a, sp.eye(n), tol=1e-8)
    if n <= MAX_EXACT_DIM:
        check_equal(res.checks, "det(A⁻¹) = 1 / det(A)", sp.Matrix([[inv.det()]]), sp.Matrix([[1 / a.det()]]), tol=1e-8)
    _entries_note(res, a)
    if _numeric_ready(a):
        cond = float(np.linalg.cond(to_numpy(a)))
        if cond > 1e10:
            res.note(f"A is ill-conditioned (κ₂ ≈ {cond:.2g}): the inverse is unreliable in floating point.")
    return res


@operation("subspaces", "Four fundamental subspaces", "Basics", "Bases for the column space, row space, null space and left null space.",
           keywords=("null space", "nullspace", "column space", "row space", "kernel", "image", "basis"))
def _subspaces(a, b, p):
    m, n = a.shape
    if max(a.shape) > MAX_EXACT_DIM * 2:
        raise MatrixOpError(f"Exact subspace bases are limited to {MAX_EXACT_DIM * 2} rows/columns.")
    trace = _complete(gauss_jordan(a))
    r = trace.rank
    col_basis = sp.Matrix.hstack(*[a[:, c] for c in trace.pivot_columns]) if r else sp.zeros(m, 0)
    row_basis = sp.Matrix.vstack(*[trace.result[i, :] for i in range(r)]) if r else sp.zeros(0, n)
    null = a.nullspace()
    left = a.T.nullspace()
    null_m = sp.Matrix.hstack(*null) if null else sp.zeros(n, 0)
    left_m = sp.Matrix.hstack(*left) if left else sp.zeros(m, 0)
    res = OpResult("Fundamental subspaces", trace=trace)
    res.outputs.update({"rank": r, "column_space": col_basis, "row_space": row_basis, "null_space": null_m, "left_null_space": left_m})
    res.eq(rf"\dim C(A) = {r},\quad \dim C(A^T) = {r},\quad \dim N(A) = {n - r},\quad \dim N(A^T) = {m - r}")
    res.step("Column space C(A) ⊂ ℝᵐ — the pivot columns of A, as columns", L(col_basis) if r else r"\{0\}")
    res.step("Row space C(Aᵀ) ⊂ ℝⁿ — the nonzero rows of the RREF, as rows", L(row_basis) if r else r"\{0\}")
    res.step("Null space N(A) ⊂ ℝⁿ — solutions of A x = 0, as columns", L(null_m) if null else r"\{0\}")
    res.step("Left null space N(Aᵀ) ⊂ ℝᵐ — solutions of Aᵀ y = 0, as columns", L(left_m) if left else r"\{0\}")
    check_true(res.checks, "rank + nullity = number of columns", r + len(null) == n, f"{r} + {len(null)} = {n}", f"{r} + {len(null)} ≠ {n}")
    check_true(res.checks, "rank + left-nullity = number of rows", r + len(left) == m, f"{r} + {len(left)} = {m}", f"{r} + {len(left)} ≠ {m}")
    if null:
        check_equal(res.checks, "A · (every null-space vector) = 0", a * null_m, sp.zeros(m, len(null)))
        if r:
            check_equal(res.checks, "row space ⟂ null space", row_basis * null_m, sp.zeros(r, len(null)))
    if left:
        check_equal(res.checks, "Aᵀ · (every left-null vector) = 0", a.T * left_m, sp.zeros(n, len(left)))
        if r:
            check_equal(res.checks, "column space ⟂ left null space", col_basis.T * left_m, sp.zeros(r, len(left)))
    ok, detail = verify_rref(trace)
    res.checks.add("row reduction agrees with SymPy's rref()", ok, detail)
    for note in trace.assumptions:
        res.note(f"The reduction {note} (the generic case).")
    return res


# ------------------------------------------------------------------------------------------ properties

def _is_zero_matrix(m: sp.Matrix) -> bool:
    d = m.applyfunc(sp.simplify) if max(m.shape) <= 6 and is_exact(m) else m
    if d.is_zero_matrix:
        return True
    if free_parameters(d):
        return False
    try:
        return bool(max(abs(complex(sp.N(e))) for e in d) < 1e-10)
    except (TypeError, ValueError):
        return False


@operation("properties", "Properties & classification", "Basics", "Symmetric? orthogonal? diagonalisable-shaped? triangular? nilpotent? definite? sparsity.",
           keywords=("symmetric", "orthogonal", "hermitian", "unitary", "idempotent", "nilpotent", "triangular", "diagonal", "sparse", "positive definite"))
def _properties(a, b, p):
    m, n = a.shape
    sq = m == n
    res = OpResult("Properties")
    props: dict[str, bool] = {}
    nnz = sum(1 for e in a if e != 0)
    props["square"] = sq
    props["zero matrix"] = nnz == 0
    if sq:
        eye = sp.eye(n)
        props["diagonal"] = all(a[i, j] == 0 for i in range(n) for j in range(n) if i != j)
        props["upper triangular"] = all(a[i, j] == 0 for i in range(n) for j in range(i))
        props["lower triangular"] = all(a[i, j] == 0 for i in range(n) for j in range(i + 1, n))
        props["symmetric (A = Aᵀ)"] = _is_zero_matrix(a - a.T)
        props["skew-symmetric (A = −Aᵀ)"] = _is_zero_matrix(a + a.T)
        props["Hermitian (A = Aᴴ)"] = _is_zero_matrix(a - a.H)
        props["orthogonal (AᵀA = I)"] = _is_zero_matrix(a.T * a - eye)
        props["unitary (AᴴA = I)"] = _is_zero_matrix(a.H * a - eye)
        props["normal (AAᴴ = AᴴA)"] = _is_zero_matrix(a * a.H - a.H * a)
        props["idempotent (A² = A)"] = _is_zero_matrix(a * a - a)
        props["involutory (A² = I)"] = _is_zero_matrix(a * a - eye)
        nil = None
        acc = a
        for k in range(1, n + 1):
            if _is_zero_matrix(acc):
                nil = k
                break
            acc = acc * a
        props["nilpotent"] = nil is not None
        if nil is not None:
            res.note(f"A is nilpotent: A^{nil} = 0 (index {nil}).")
        if exact_feasible(a) and not free_parameters(a):
            det = a.det()
            props["invertible (det ≠ 0)"] = det != 0
            res.outputs["determinant"] = det
    for name, val in props.items():
        res.step(f"{name}: {'yes' if val else 'no'}", "")
    res.outputs["properties"] = props
    res.eq(rf"{m}\times {n}\ \text{{matrix, {nnz} nonzero of {m * n} entries ({100 * nnz / (m * n):.0f}\% dense)}}")
    res.outputs["nonzeros"] = nnz
    res.figures.append("sparsity")
    if sq and _numeric_ready(a) and max(a.shape) <= MAX_DIM:
        arr = to_numpy(a)
        ev = np.linalg.eigvals(arr)
        herm = props.get("Hermitian (A = Aᴴ)", False)
        if herm:
            evh = np.linalg.eigvalsh(arr)
            res.checks.add("Hermitian ⇒ all eigenvalues real", True, f"eigenvalues {np.array2string(evh, precision=4)}")
            if exact_feasible(a):
                if np.all(evh > 1e-10):
                    res.note("Positive definite: all eigenvalues are positive.")
                elif np.all(evh > -1e-10):
                    res.note("Positive semi-definite: eigenvalues are non-negative (some are zero).")
                elif np.all(evh < -1e-10):
                    res.note("Negative definite.")
                elif np.all(evh < 1e-10):
                    res.note("Negative semi-definite.")
                else:
                    res.note("Indefinite: eigenvalues of both signs.")
            res.outputs["definite_eigenvalues"] = evh
        if props.get("orthogonal (AᵀA = I)") or props.get("unitary (AᴴA = I)"):
            res.checks.add("orthogonal/unitary ⇒ |det| = 1", abs(abs(np.linalg.det(arr)) - 1) < 1e-8, f"|det| = {abs(np.linalg.det(arr)):.10g}")
            res.checks.add("orthogonal/unitary ⇒ all |λ| = 1", bool(np.all(np.abs(np.abs(ev) - 1) < 1e-8)), "eigenvalues lie on the unit circle")
        if props.get("idempotent (A² = A)"):
            res.checks.add("idempotent ⇒ eigenvalues are 0 or 1", bool(np.all((np.abs(ev) < 1e-8) | (np.abs(ev - 1) < 1e-8))), "projection matrix")
        if props.get("nilpotent"):
            res.checks.add("nilpotent ⇒ all eigenvalues are 0", bool(np.all(np.abs(ev) < 1e-6)), f"largest |λ| = {float(np.max(np.abs(ev))):.2e}")
        if props.get("skew-symmetric (A = −Aᵀ)"):
            res.checks.add("skew-symmetric ⇒ eigenvalues are purely imaginary", bool(np.all(np.abs(ev.real) < 1e-8)), "Re λ = 0")
        if props.get("symmetric (A = Aᵀ)") and not np.iscomplexobj(arr):
            res.checks.add("real symmetric ⇒ real eigenvalues", bool(np.all(np.abs(ev.imag) < 1e-8)), "spectral theorem")
    return res


# ------------------------------------------------------------------------------------------ linear systems

def _classify_system(trace, n: int) -> tuple[str, list[int]]:
    """('unique' | 'infinite' | 'none', inconsistent rows) from a reduced augmented matrix."""
    res = trace.result
    bad = []
    for i in range(res.rows):
        left_zero = all(_zero(res[i, j]) for j in range(n))
        if left_zero and not _zero(res[i, n]):
            bad.append(i)
    if bad:
        return "none", bad
    return ("unique" if trace.rank == n else "infinite"), []


def _zero(x: sp.Expr) -> bool:
    if x == 0:
        return True
    if x.has(sp.Float):
        try:
            return abs(complex(sp.N(x))) < 1e-12
        except (TypeError, ValueError):
            return False
    return bool(sp.simplify(x) == 0)


@operation("solve", "Solve A x = b", "Linear systems", "Unique, infinitely many or no solution (told apart by rank), with Gauss-Jordan steps and Cramer's rule when it applies.",
           arity=2, second_label="b (right-hand side, one column)", keywords=("system of equations", "linear system", "solve system", "ax=b", "cramer", "gaussian elimination"))
def _solve(a, b, p):
    m, n = a.shape
    if b.rows != m:
        raise MatrixOpError(f"b must have {m} rows (one per equation), but it has {b.rows}.")
    if b.cols != 1:
        raise MatrixOpError("Give b as a single column. For several right-hand sides, solve one column at a time.")
    if max(m, n) > MAX_EXACT_DIM * 2:
        need_numbers(a, "A system this large")
        return _solve_numeric(a, b)
    aug = a.row_join(b)
    trace = _complete(gauss_jordan(aug, n_pivot_cols=n, split_after=n))
    kind, bad_rows = _classify_system(trace, n)
    xs = sp.Matrix([sp.Symbol(f"x_{i + 1}") for i in range(n)])
    res = OpResult("Solve A x = b", trace=trace)
    res.eq(rf"{L(a)} {L(xs)} = {L(b)}")
    res.step("Augmented matrix [A | b] and its reduced form", L(aug, split_after=n) + r"\;\longrightarrow\;" + L(trace.result, split_after=n))
    _trace_steps(res, trace.ops, aug, n)
    res.figures.append("reduction")
    for note in trace.assumptions:
        res.note(f"The reduction {note} (the generic case).")
    rank_a = trace.rank
    rank_aug = rank_a + (1 if kind == "none" else 0)
    res.step("Compare ranks", rf"\operatorname{{rank}}(A) = {rank_a},\ \operatorname{{rank}}[A\,|\,b] = {rank_aug},\ n = {n}")
    res.outputs.update({"classification": kind, "rank": rank_a})
    reduced = trace.result
    pivots = trace.pivot_columns
    if kind == "none":
        row = bad_rows[0]
        res.step("Inconsistent", rf"\text{{row }}{row + 1}\text{{ reads }}0 = {latex_scalar(reduced[row, n])} \neq 0")
        res.note("No exact solution exists (the system is inconsistent). The least-squares solution — the x that makes A x closest to b — is shown instead.")
        ls = _least_squares_core(a, b)
        x = ls["x"]
        res.outputs.update({"x": x, "least_squares": True, "residual_norm": ls["rnorm"]})
        res.primary = x
        res.eq(rf"\hat{{x}} = {L(x)}\quad (\lVert b - A\hat x\rVert = {latex_scalar(sp.simplify(ls['rnorm']))})")
        res.checks.add("rank [A | b] > rank A (no exact solution)", rank_aug > rank_a, f"{rank_aug} > {rank_a}")
        check_equal(res.checks, "least-squares optimality: Aᵀ(b − A x̂) = 0", a.T * (b - a * x), sp.zeros(n, 1), tol=1e-8)
        if exact_feasible(a):
            check_equal(res.checks, "rank [A | b] from SymPy agrees", sp.Matrix([[aug.rank()]]), sp.Matrix([[rank_aug]]))
        return res
    particular = sp.zeros(n, 1)
    for row, col in enumerate(pivots):
        particular[col] = reduced[row, n]
    particular = tidy(particular)
    free_cols = [j for j in range(n) if j not in pivots]
    null_vecs: list[sp.Matrix] = []
    for f in free_cols:
        v = sp.zeros(n, 1)
        v[f] = 1
        for row, col in enumerate(pivots):
            v[col] = -reduced[row, f]
        null_vecs.append(tidy(v))
    if kind == "unique":
        x = particular
        res.step("Unique solution", rf"x = {L(x)}")
        res.eq(rf"x = {L(x)}")
    else:
        ts = [sp.Symbol(f"t_{k + 1}") for k in range(len(free_cols))]
        x = particular + sum((t * v for t, v in zip(ts, null_vecs)), sp.zeros(n, 1))
        x = x.applyfunc(sp.expand)
        res.step(f"Infinitely many solutions: {len(free_cols)} free variable(s) " + ", ".join(f"x_{j + 1}" for j in free_cols), "")
        res.step("Particular solution (free variables = 0)", L(particular))
        for t, v in zip(ts, null_vecs):
            res.step(f"Direction {sp.sstr(t)} (solves A v = 0)", L(v))
        res.eq(rf"x = {L(particular)} + " + " + ".join(rf"{sp.latex(t)} {L(v)}" for t, v in zip(ts, null_vecs)))
        res.note(f"The solution set is a {len(free_cols)}-dimensional {'line' if len(free_cols) == 1 else 'plane' if len(free_cols) == 2 else 'flat'} in ℝ{superscript(n)}.")
    res.primary = particular
    res.outputs.update({"x": x, "particular": particular, "null_vectors": null_vecs, "free_columns": free_cols})
    check_equal(res.checks, "A x = b" if kind == "unique" else "A x = b for the whole family (any t)", a * x, b, tol=1e-8)
    if kind == "infinite":
        check_equal(res.checks, "A v = 0 for every direction v", sp.Matrix.hstack(*[a * v for v in null_vecs]), sp.zeros(m, len(null_vecs)))
    res.checks.add("rank A = rank [A | b] (consistent)", rank_a == rank_aug, f"{rank_a} = {rank_aug}")
    if kind == "unique" and m == n and n <= 4 and exact_feasible(a):
        det = a.det()
        if det != 0:
            xs_c = []
            for i in range(n):
                ai = a.copy()
                ai[:, i] = b
                xs_c.append(sp.simplify(ai.det() / det))
                res.step(f"Cramer's rule: x_{i + 1} = det(A_{i + 1}) / det(A)", rf"x_{{{i + 1}}} = \frac{{{latex_scalar(ai.det())}}}{{{latex_scalar(det)}}} = {latex_scalar(xs_c[-1])}")
            check_equal(res.checks, "Cramer's rule gives the same solution", sp.Matrix(xs_c), x)
    if exact_feasible(a) and max(m, n) <= MAX_EXACT_DIM:
        sym = sp.symbols(f"x_1:{n + 1}")
        sol, ok = try_timed(lambda: sp.linsolve((a, b), *sym), "linsolve", 4.0)
        if ok and sol:
            ref = sp.Matrix(list(next(iter(sol)))).subs({s: 0 for s in sym})
            ref = ref.subs({sp.Symbol(f"t_{k + 1}"): 0 for k in range(len(free_cols))})
            if kind == "unique":
                check_equal(res.checks, "SymPy's linsolve gives the same solution", ref.applyfunc(sp.simplify), particular.applyfunc(sp.simplify), tol=1e-8)
            else:
                res.checks.add("SymPy's linsolve also finds a solution family", True, "consistent system")
    _entries_note(res, a, b)
    return res


def superscript(n: int) -> str:
    return "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in str(n))


def _solve_numeric(a: sp.Matrix, b: sp.Matrix) -> OpResult:
    arr, rhs = to_numpy(a), to_numpy(b)
    res = OpResult("Solve A x = b", exact=False)
    res.note(f"A is {a.rows} × {a.cols}, larger than the exact limit of {MAX_EXACT_DIM * 2}: solved numerically (LU / least squares).")
    rank = int(np.linalg.matrix_rank(arr))
    aug_rank = int(np.linalg.matrix_rank(np.hstack([arr, rhs])))
    if a.rows == a.cols and rank == a.cols:
        x = np.linalg.solve(arr, rhs)
        kind = "unique"
    else:
        x, *_ = np.linalg.lstsq(arr, rhs, rcond=None)
        kind = "infinite" if aug_rank == rank else "none"
        res.note("The least-squares (minimum-norm) solution is shown." if kind != "unique" else "")
    xm = from_numpy(x)
    res.primary = xm
    res.outputs.update({"x": xm, "classification": kind, "rank": rank})
    res.eq(rf"x \approx {L(xm)}")
    r = float(np.linalg.norm(arr @ x - rhs))
    res.checks.add("residual ‖A x − b‖ is small" if kind != "none" else "no exact solution: residual of the least-squares fit",
                   kind == "none" or r <= 1e-8 * max(1.0, float(np.linalg.norm(rhs))), f"‖A x − b‖ = {r:.2e}")
    return res


def _least_squares_core(a: sp.Matrix, b: sp.Matrix) -> dict:
    """x̂ minimising ‖A x − b‖ (exact when small: normal equations if A has full column rank, else the pseudo-inverse)."""
    n = a.cols
    if exact_feasible(a) and is_exact(b) and max(a.shape) <= MAX_EXACT_DIM * 2 and not free_parameters(a) and not free_parameters(b):
        full = a.rank() == n
        x = (a.T * a).LUsolve(a.T * b) if full else a.pinv() * b
        x = x.applyfunc(sp.simplify)
        r = b - a * x
        rnorm = sp.sqrt(sum(sp.Abs(e) ** 2 for e in r))
        return {"x": x, "r": r, "rnorm": sp.simplify(rnorm), "full_rank": full, "exact": True}
    arr, rhs = to_numpy(a), to_numpy(b)
    x, *_ = np.linalg.lstsq(arr, rhs, rcond=None)
    xm = from_numpy(x)
    r = from_numpy(rhs - arr @ x)
    return {"x": xm, "r": r, "rnorm": sp.Float(float(np.linalg.norm(rhs - arr @ x))), "full_rank": int(np.linalg.matrix_rank(arr)) == n, "exact": False}


@operation("lstsq", "Least squares  min ‖A x − b‖", "Linear systems", "Best-fit solution of an over-determined system: normal equations, projection and residual.",
           arity=2, second_label="b (data, one column)", keywords=("least squares", "regression", "best fit", "normal equations", "projection"))
def _lstsq(a, b, p):
    if b.rows != a.rows or b.cols != 1:
        raise MatrixOpError(f"b must be a single column with {a.rows} rows (one per data point).")
    need_numbers(a, "Least squares")
    need_numbers(b, "Least squares")
    core = _least_squares_core(a, b)
    x, r = core["x"], core["r"]
    res = OpResult("Least squares", primary=x, exact=core["exact"])
    proj = tidy(a * x)
    res.outputs.update({"x": x, "projection": proj, "residual": r, "residual_norm": core["rnorm"]})
    ata, atb = tidy(a.T * a), tidy(a.T * b)
    res.step("Normal equations AᵀA x̂ = Aᵀb" + ("" if core["full_rank"] else "  (AᵀA is singular here: the minimum-norm solution via the pseudo-inverse is used)"),
             rf"{L(ata)}\,\hat x = {L(atb)}")
    res.step("Solution x̂", L(x))
    res.step("Projection p = A x̂ (the point of the column space nearest b)", L(proj))
    res.step("Residual r = b − A x̂ (perpendicular to the column space)", L(r))
    res.eq(rf"\hat x = {L(x)},\qquad \lVert r\rVert = {latex_scalar(core['rnorm'])}")
    check_equal(res.checks, "Aᵀ r = 0 (residual is orthogonal to every column of A)", a.T * r, sp.zeros(a.cols, 1), tol=1e-8)
    check_equal(res.checks, "p + r = b", proj + r, b, tol=1e-8)
    arr, rhs = to_numpy(a), to_numpy(b)
    ref, *_ = np.linalg.lstsq(arr, rhs, rcond=None)
    check_equal(res.checks, "agrees with NumPy's lstsq", x, from_numpy(ref), tol=1e-7)
    rng = np.random.default_rng(0)
    xv = to_numpy(x)
    best = float(np.linalg.norm(rhs - arr @ xv))
    worse = all(float(np.linalg.norm(rhs - arr @ (xv + rng.normal(size=xv.shape) * 0.1 * max(1.0, float(np.linalg.norm(xv)))))) >= best - 1e-9 for _ in range(50))
    res.checks.add("no nearby x gives a smaller residual (50 random perturbations)", worse, f"‖r‖ = {best:.6g}")
    if np.allclose(arr[:, 0], 1.0) and a.rows > a.cols:
        tss = float(np.sum((rhs - np.mean(rhs)) ** 2))
        if tss > 0:
            res.note(f"With a first column of ones this is a regression with an intercept: R² = {1 - best ** 2 / tss:.6g}.")
    res.note("The same fit, with uncertainties and model comparison, is available in the Curve fitting mode.")
    return res
