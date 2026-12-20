"""
Matrix workbench, part 5: EIGENVALUES, EIGENVECTORS AND FACTORISATIONS -- Streamlit-free.

  eigen          characteristic polynomial, eigenvalues with algebraic AND geometric multiplicity, eigenvectors, diagonalisation
                 P D P^-1 (or the orthogonal Q Λ Qᴴ for a symmetric/Hermitian matrix, or the Jordan form when A is defective),
                 Gershgorin discs, spectral radius;
  jordan         the Jordan normal form with the block structure;
  lu, qr, cholesky, svd, pinv, gram_schmidt   the factorisations a linear-algebra course asks for.

EXACT FIRST, NUMERIC AS A STATED FALLBACK. Small matrices with exact entries are decomposed exactly (radicals, complex numbers,
parameters up to 3 x 3). Large matrices, decimals, or an exact computation that exceeds its time limit fall back to NumPy/SciPy,
and the result says so. A numeric decomposition is judged by its RESIDUALS (‖A v − λ v‖, ‖A − Q R‖ ...) against a tolerance that
scales with the matrix; an exact one is judged by proving the identity.

EVERY decomposition ends with checks that recombine the factors and compare with the original, so a wrong factor cannot slip by.
"""
from typing import Any

import numpy as np
import sympy as sp

from math_rep.modules.matrix_core import MAX_DIM, MAX_EXACT_DIM, exact_feasible, free_parameters, from_numpy, is_exact, latex_scalar, to_numpy
from math_rep.modules.matrix_framework import (L, MatrixOpError, OpParam, OpResult, check_equal, need_numbers, operation, tidy, try_timed)

LAMBDA = sp.Symbol("lambda")


def _entries_note(res: OpResult, a: sp.Matrix) -> None:
    if not is_exact(a):
        res.exact = False
        res.note("The entries contain decimal numbers computed numerically, so results are floating-point and rounded for display.")


def _poly_at_matrix(coeffs: list[sp.Expr], a: sp.Matrix) -> sp.Matrix:
    """Horner evaluation of a polynomial (highest power first) at a square matrix."""
    acc = sp.zeros(*a.shape)
    for c in coeffs:
        acc = acc * a + c * sp.eye(a.rows)
    return acc


def _gershgorin(a: sp.Matrix) -> list[tuple[complex, float]]:
    arr = to_numpy(a)
    return [(complex(arr[i, i]), float(np.sum(np.abs(arr[i, :])) - abs(arr[i, i]))) for i in range(a.rows)]


# ------------------------------------------------------------------------------------------ eigen

@operation("eigen", "Eigenvalues & eigenvectors", "Eigen & decompositions",
           "Characteristic polynomial, eigenvalues (algebraic and geometric multiplicity), eigenvectors and the diagonalisation, Jordan form or orthogonal diagonalisation.",
           square_only=True, keywords=("eigenvalue", "eigenvector", "eigenvalues", "eigenvectors", "diagonalize", "diagonalise", "characteristic polynomial", "spectrum", "spectral"))
def _eigen(a, b, p):
    n = a.rows
    params = free_parameters(a)
    if params and n > 3:
        raise MatrixOpError(f"Symbolic eigenvalues are supported up to 3 × 3; give {', '.join(map(str, params))} values for a {n} × {n} matrix.")
    if n > MAX_DIM:
        raise MatrixOpError(f"Matrices larger than {MAX_DIM} × {MAX_DIM} are not supported.")
    poly_info: tuple[Any, ...] | None = None
    if is_exact(a) and n <= MAX_EXACT_DIM:
        cp_poly = a.charpoly(LAMBDA)
        cp = cp_poly.as_expr()
        factored = sp.factor(cp)
        poly_info = (cp, factored)
        hard = [f for f, _ in sp.Poly(cp, LAMBDA).factor_list()[1] if f.degree() >= 3] if not params else []
        if not hard:
            res, ok = try_timed(lambda: _eigen_exact(a), "exact eigen-decomposition", 14.0)
            if ok and res is not None:
                return res
        else:
            poly_info = (cp, factored, f"the characteristic polynomial has an irreducible factor of degree {max(f.degree() for f in hard)}, so its roots have no short closed form")
    need_numbers(a, "The numeric eigen-solver")
    return _eigen_numeric(a, poly_info)


def _eigen_exact(a: sp.Matrix) -> OpResult | None:
    n = a.rows
    res = OpResult("Eigen-decomposition")
    cp_poly = a.charpoly(LAMBDA)
    cp = cp_poly.as_expr()
    factored = sp.factor(cp)
    res.outputs["characteristic_polynomial"] = cp
    res.step("Characteristic polynomial det(A − λI)", rf"p(\lambda) = {sp.latex(cp)} = {sp.latex(factored)}")
    found, ok = try_timed(lambda: a.eigenvects(), "eigenvectors", 8.0)
    if not ok:
        res.note("The exact eigen-decomposition did not finish in time; the numeric solver was used instead.")
        return None
    found = sorted(found, key=lambda t: (not t[0].is_real if t[0].is_real is not None else True, _sort_key(t[0])))
    eig_rows = []
    all_vecs: list[sp.Matrix] = []
    all_vals: list[sp.Expr] = []
    for val, alg, vecs in found:
        val_s = sp.simplify(val)
        vecs = [tidy(v) for v in vecs]
        eig_rows.append((val_s, int(alg), len(vecs)))
        for v in vecs:
            all_vecs.append(v)
            all_vals.append(val_s)
        res.step(f"λ = {sp.sstr(val_s)}: solve (A − λI) v = 0   (algebraic multiplicity {alg}, geometric {len(vecs)})",
                 rf"\lambda = {latex_scalar(val_s)},\quad " + r",\ ".join(rf"v = {L(v)}" for v in vecs))
    res.outputs["eigenvalues"] = eig_rows
    res.outputs["eigenvectors"] = [(val, vecs) for val, _, vecs in [(r[0], r[1], [v for v, lam in zip(all_vecs, all_vals) if lam == r[0]]) for r in eig_rows]]
    geo_total = sum(g for _, _, g in eig_rows)
    diagonalizable = geo_total == n
    res.outputs["diagonalizable"] = diagonalizable
    spectrum = ", ".join(rf"{latex_scalar(v)}\ (\times{alg})" if alg > 1 else latex_scalar(v) for v, alg, _ in eig_rows)
    res.eq(rf"\sigma(A) = \{{{spectrum}\}}")
    approx = [complex(sp.N(v)) for v, alg, _ in eig_rows for _ in range(alg)] if not free_parameters(a) else []
    if approx:
        res.outputs["eigenvalues_numeric"] = np.array(approx)
        res.outputs["spectral_radius"] = float(max(abs(x) for x in approx))
        res.step("Spectral radius ρ(A) = max |λ|", rf"\rho(A) = {res.outputs['spectral_radius']:.6g}")
        if any(not _is_plain(v) for v, _, _ in eig_rows):
            res.note("Numerical values: " + ", ".join(_fmt_c(x) for x in approx))
    herm = tidy(a - a.H).is_zero_matrix
    if diagonalizable:
        p_mat = sp.Matrix.hstack(*all_vecs)
        d_mat = sp.diag(*all_vals)
        res.outputs.update({"P": p_mat, "D": d_mat})
        if herm and not free_parameters(a):
            q_cols = []
            for val, _, vecs in [(r[0], r[1], [v for v, lam in zip(all_vecs, all_vals) if lam == r[0]]) for r in eig_rows]:
                q_cols += _orthonormalise(vecs)
            q = tidy(sp.Matrix.hstack(*q_cols))
            res.outputs["Q"] = q
            res.eq(rf"{L(a)} = {L(q)}\,{L(d_mat)}\,{L(q)}^{{H}}")
            res.step("A is Hermitian (symmetric if real): the spectral theorem gives an ORTHOGONAL diagonalisation A = Q Λ Qᴴ with orthonormal eigenvectors", rf"Q = {L(q)},\quad \Lambda = {L(d_mat)}")
            check_equal(res.checks, "Qᴴ Q = I (orthonormal eigenvectors)", q.H * q, sp.eye(n))
            check_equal(res.checks, "A = Q Λ Qᴴ", q * d_mat * q.H, a)
            res.checks.add("Hermitian ⇒ all eigenvalues real", all(sp.im(sp.N(v)) == 0 or abs(complex(sp.N(v)).imag) < 1e-12 for v in all_vals) if approx else True,
                           "spectral theorem")
        else:
            res.eq(rf"{L(a)} = {L(p_mat)}\,{L(d_mat)}\,{L(p_mat)}^{{-1}}")
            res.step("A is diagonalisable: A = P D P⁻¹ (P holds the eigenvectors as columns)", rf"P = {L(p_mat)},\quad D = {L(d_mat)}")
        check_equal(res.checks, "A P = P D (each column of P is an eigenvector)", a * p_mat, p_mat * d_mat)
        check_equal(res.checks, "P D P⁻¹ = A", p_mat * d_mat * (p_mat.inv() if max(n, 1) <= 4 or not free_parameters(a) else p_mat.inv()), a)
    else:
        res.note("A is DEFECTIVE: for some eigenvalue the geometric multiplicity is smaller than the algebraic one, so there are too few independent eigenvectors and A is not diagonalisable.")
        if not free_parameters(a) and n <= 5:
            jf, ok2 = try_timed(lambda: a.jordan_form(), "Jordan form", 8.0)
            if ok2:
                pj, jm = jf
                res.outputs.update({"P": pj, "J": jm})
                res.eq(rf"{L(a)} = {L(pj)}\,{L(jm)}\,{L(pj)}^{{-1}}")
                res.step("Jordan normal form A = P J P⁻¹ (generalised eigenvectors in P)", rf"J = {L(jm)}")
                check_equal(res.checks, "P J P⁻¹ = A", pj * jm * pj.inv(), a)
    # checks common to every case
    worst = 0.0
    vecs_by = [(r[0], [v for v, lam in zip(all_vecs, all_vals) if lam == r[0]]) for r in eig_rows]
    for val, vs in vecs_by:
        for v in vs:
            resid = (a * v - val * v)
            res_n = _max_abs(resid, a)
            worst = max(worst, res_n)
    res.checks.add("A v = λ v for every eigenvector", worst <= 1e-9, f"largest relative residual {worst:.1e}")
    res.checks.add("multiplicities add up to the dimension", sum(al for _, al, _ in eig_rows) == n, f"{sum(al for _, al, _ in eig_rows)} of {n}")
    res.checks.add("geometric ≤ algebraic multiplicity for every λ", all(g <= al for _, al, g in eig_rows), "always true; a failure would mean a wrong eigenspace")
    check_equal(res.checks, "Σ λ (with multiplicity) = tr A", sp.Matrix([[sum(v * al for v, al, _ in eig_rows)]]), sp.Matrix([[a.trace()]]))
    check_equal(res.checks, "Π λ (with multiplicity) = det A", sp.Matrix([[sp.Mul(*[v ** al for v, al, _ in eig_rows])]]), sp.Matrix([[a.det()]]))
    coeffs = [c for c in cp_poly.all_coeffs()]
    check_equal(res.checks, "Cayley–Hamilton: p(A) = 0", _poly_at_matrix(coeffs, a), sp.zeros(n, n))
    if not free_parameters(a):
        res.outputs["gershgorin"] = _gershgorin(a)
        res.figures.append("eigenplane")
        if n in (2, 3) and all(abs(complex(sp.N(e)).imag) < 1e-12 for e in a):
            res.figures.append("transform")
    _entries_note(res, a)
    return res


def _sort_key(v: sp.Expr) -> tuple[float, float]:
    try:
        c = complex(sp.N(v))
        return (c.real, c.imag)
    except (TypeError, ValueError):
        return (0.0, 0.0)


def _is_plain(v: sp.Expr) -> bool:
    return bool(v.is_Rational or v.is_Integer)


def _fmt_c(x: complex) -> str:
    return f"{x.real:.6g}" if abs(x.imag) < 1e-12 else f"{x.real:.6g}{x.imag:+.6g}i"


def _max_abs(m: sp.Matrix, ref: sp.Matrix) -> float:
    free = free_parameters(m) or free_parameters(ref)
    if free:
        from math_rep.modules.matrix_core import generic_point
        pt = generic_point(sorted(set(free_parameters(m)) | set(free_parameters(ref)), key=str))
        m, ref = m.subs(pt), ref.subs(pt)
    try:
        scale = max(1.0, max(abs(complex(sp.N(e))) for e in ref))
        return float(max(abs(complex(sp.N(e))) for e in m) / scale)
    except (TypeError, ValueError):
        return float("nan")


def _orthonormalise(vecs: list[sp.Matrix]) -> list[sp.Matrix]:
    """Orthonormal basis of the span (Gram–Schmidt, exact; dependent vectors dropped)."""
    out: list[sp.Matrix] = []
    for v in vecs:
        u = v
        for q in out:
            u = u - (q.H * v)[0, 0] * q
        u = u.applyfunc(sp.simplify)
        nrm = sp.sqrt(sp.simplify((u.H * u)[0, 0]))
        if nrm == 0:
            continue
        out.append(u.applyfunc(lambda e: sp.simplify(e / nrm)))
    return out


def _eigen_numeric(a: sp.Matrix, poly_info: tuple | None = None) -> OpResult:
    n = a.rows
    arr = to_numpy(a)
    res = OpResult("Eigen-decomposition", exact=False)
    if poly_info is not None:
        cp, factored = poly_info[0], poly_info[1]
        res.outputs["characteristic_polynomial"] = cp
        res.step("Characteristic polynomial det(A − λI) (exact)", rf"p(\lambda) = {sp.latex(cp)} = {sp.latex(factored)}")
        if len(poly_info) > 2:
            res.note(f"Exact eigenvalues are not written out: {poly_info[2]}. They are computed numerically instead (the polynomial above is exact).")
    herm = bool(np.allclose(arr, arr.conj().T, atol=1e-12 * max(1.0, float(np.max(np.abs(arr))))))
    if herm:
        w, v = np.linalg.eigh(arr)
        res.step("A is Hermitian: eigh() gives real eigenvalues and ORTHONORMAL eigenvectors", "")
    else:
        w, v = np.linalg.eig(arr)
        order = np.lexsort((w.imag, w.real))
        w, v = w[order], v[:, order]
    scale = max(1.0, float(np.max(np.abs(arr))))
    resid = float(np.max(np.linalg.norm(arr @ v - v * w, axis=0))) / scale
    res.outputs.update({"eigenvalues_numeric": w, "spectral_radius": float(np.max(np.abs(w)))})
    res.note(f"Computed numerically ({'matrix larger than the exact limit' if n > MAX_EXACT_DIM else 'exact route not used'}); eigenvalues are rounded floating-point numbers.")
    res.eq(rf"\sigma(A) \approx \{{{', '.join(_fmt_c(complex(x)) for x in w[:8])}{', ...' if n > 8 else ''}\}}")
    if n <= 8:
        pm, dm = from_numpy(v), from_numpy(np.diag(w))
        res.outputs.update({"P": pm, "D": dm})
        res.step("Eigenvector matrix P (columns are unit eigenvectors)", L(pm))
        res.step("Eigenvalue matrix D", L(dm))
    cond = float(np.linalg.cond(v))
    res.outputs["eigenvector_condition"] = cond
    if not herm and cond > 1e8:
        res.note(f"The eigenvector matrix is nearly singular (κ ≈ {cond:.2g}): A is defective or nearly so, and the eigenvectors are not reliable.")
    res.checks.add("A v = λ v for every eigenvector", resid <= 1e-9 * max(1.0, n), f"largest relative residual {resid:.1e}")
    if herm:
        res.checks.add("Qᴴ Q = I (orthonormal eigenvectors)", float(np.max(np.abs(v.conj().T @ v - np.eye(n)))) < 1e-9, f"deviation {float(np.max(np.abs(v.conj().T @ v - np.eye(n)))):.1e}")
    tr = np.trace(arr)
    res.checks.add("Σ λ = tr A", abs(np.sum(w) - tr) <= 1e-8 * max(1.0, abs(tr), float(np.sum(np.abs(w)))), f"Σλ = {_fmt_c(complex(np.sum(w)))}, tr A = {_fmt_c(complex(tr))}")
    sign, logabs = np.linalg.slogdet(arr)
    log_prod = float(np.sum(np.log(np.abs(w) + 1e-300)))
    res.checks.add("|Π λ| = |det A|", abs(log_prod - logabs) <= 1e-6 * max(1.0, abs(logabs)) or logabs < -600, f"log|Πλ| = {log_prod:.8g}, log|det| = {float(logabs):.8g}")
    res.outputs["gershgorin"] = _gershgorin(a)
    res.figures.append("eigenplane")
    if n in (2, 3) and not np.iscomplexobj(arr):
        res.figures.append("transform")
    return res


# ------------------------------------------------------------------------------------------ Jordan form

@operation("jordan", "Jordan normal form", "Eigen & decompositions", "A = P J P⁻¹ with the Jordan blocks listed (exact, up to 5 × 5).", square_only=True,
           keywords=("jordan form", "jordan normal form", "generalized eigenvector", "defective"))
def _jordan(a, b, p):
    if a.rows > 5 or not exact_feasible(a) or free_parameters(a):
        raise MatrixOpError("The exact Jordan form needs a numeric (non-decimal) matrix up to 5 × 5.")
    out, ok = try_timed(lambda: a.jordan_form(), "Jordan form", 10.0)
    if not ok:
        raise MatrixOpError("The Jordan form took too long for this matrix.")
    pm, jm = out
    n = a.rows
    blocks = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and jm[j, j + 1] == 1:
            j += 1
        blocks.append((jm[i, i], j - i + 1))
        i = j + 1
    res = OpResult("Jordan normal form", primary=jm)
    res.outputs.update({"P": pm, "J": jm, "blocks": blocks})
    res.eq(rf"{L(a)} = {L(pm)}\,{L(jm)}\,{L(pm)}^{{-1}}")
    for val, size in blocks:
        res.step(f"Jordan block for λ = {sp.sstr(val)} of size {size}", rf"J_{{{size}}}({latex_scalar(val)})")
    if all(s == 1 for _, s in blocks):
        res.note("Every block has size 1: A is diagonalisable and J is just the diagonal matrix of eigenvalues.")
    check_equal(res.checks, "P J P⁻¹ = A", pm * jm * pm.inv(), a)
    check_equal(res.checks, "tr J = tr A", sp.Matrix([[jm.trace()]]), sp.Matrix([[a.trace()]]))
    check_equal(res.checks, "det J = det A", sp.Matrix([[jm.det()]]), sp.Matrix([[a.det()]]))
    return res


# ------------------------------------------------------------------------------------------ LU, QR, Cholesky

@operation("lu", "LU decomposition", "Eigen & decompositions", "P A = L U with partial pivoting (the row swaps are shown in P).",
           keywords=("lu decomposition", "lu factorization", "lu factorisation"))
def _lu(a, b, p):
    if max(a.shape) > MAX_EXACT_DIM * 2:
        raise MatrixOpError(f"LU is shown exactly up to {MAX_EXACT_DIM * 2} × {MAX_EXACT_DIM * 2}.")
    lm, um, perm = a.LUdecomposition()
    pm = sp.eye(a.rows)
    for i, j in perm:
        pm.row_swap(i, j)
    if not (pm * a - lm * um).applyfunc(sp.simplify).is_zero_matrix:
        pm = pm.T
    lm, um = tidy(lm), tidy(um)
    res = OpResult("LU decomposition", primary=um)
    res.outputs.update({"P": pm, "L": lm, "U": um})
    res.eq(rf"{L(pm)}{L(a)} = {L(lm)}{L(um)}")
    res.step("L is unit lower triangular (multipliers used in elimination); U is the echelon form; P records the row swaps", rf"L = {L(lm)},\quad U = {L(um)},\quad P = {L(pm)}")
    check_equal(res.checks, "P A = L U", pm * a, lm * um)
    res.checks.add("L is lower triangular with unit diagonal", all(lm[i, j] == 0 for i in range(lm.rows) for j in range(i + 1, lm.cols)) and all(lm[i, i] == 1 for i in range(min(lm.shape))), "structure")
    res.checks.add("U is upper triangular", all(um[i, j] == 0 for i in range(um.rows) for j in range(min(i, um.cols))), "structure")
    if a.rows == a.cols and not free_parameters(a):
        check_equal(res.checks, "det A = ± Π diag(U)", sp.Matrix([[a.det()]]), sp.Matrix([[sp.simplify(pm.det() * sp.Mul(*[um[i, i] for i in range(a.rows)]))]]))
    _entries_note(res, a)
    return res


@operation("qr", "QR decomposition", "Eigen & decompositions", "A = Q R with orthonormal columns in Q (Gram–Schmidt) and R upper triangular.",
           keywords=("qr decomposition", "qr factorization", "qr factorisation"))
def _qr(a, b, p):
    m, n = a.shape
    if m < n:
        raise MatrixOpError("QR needs at least as many rows as columns.")
    res = OpResult("QR decomposition")
    if exact_feasible(a) and max(a.shape) <= MAX_EXACT_DIM and not free_parameters(a) and a.rank() == n:
        qm, rm = a.QRdecomposition()
        qm, rm = tidy(qm), tidy(rm)
    else:
        need_numbers(a, "QR")
        qn, rn = np.linalg.qr(to_numpy(a))
        qm, rm = from_numpy(qn), from_numpy(rn)
        res.exact = False
        res.note("Computed numerically (the matrix is large, has decimals, or is rank-deficient). Column signs of Q are a convention.")
    res.primary = rm
    res.outputs.update({"Q": qm, "R": rm})
    res.eq(rf"{L(a)} = {L(qm)}\,{L(rm)}")
    res.step("Q has orthonormal columns; R is upper triangular", rf"Q = {L(qm)},\quad R = {L(rm)}")
    check_equal(res.checks, "Qᴴ Q = I (orthonormal columns)", qm.H * qm, sp.eye(qm.cols), tol=1e-8)
    check_equal(res.checks, "Q R = A", qm * rm, a, tol=1e-8)
    res.checks.add("R is upper triangular", all(abs(complex(sp.N(rm[i, j]))) < 1e-10 for i in range(rm.rows) for j in range(min(i, rm.cols))), "structure")
    return res


@operation("cholesky", "Cholesky decomposition", "Eigen & decompositions", "A = L Lᵀ for a symmetric positive-definite matrix.", square_only=True,
           keywords=("cholesky",))
def _cholesky(a, b, p):
    n = a.rows
    need_numbers(a, "Cholesky")
    if not tidy(a - a.H).is_zero_matrix:
        raise MatrixOpError("Cholesky needs a symmetric (Hermitian) matrix, and A is not: A ≠ Aᴴ.")
    minors = [a[:k, :k].det() for k in range(1, n + 1)] if exact_feasible(a) else []
    if exact_feasible(a) and n <= MAX_EXACT_DIM:
        if any(sp.N(m_) <= 0 for m_ in minors):
            raise MatrixOpError("A is not positive definite: its leading principal minors are " + ", ".join(sp.sstr(m_) for m_ in minors) + " (all must be > 0).")
        lm = tidy(a.cholesky())
        res = OpResult("Cholesky decomposition", primary=lm)
    else:
        arr = to_numpy(a)
        try:
            ln = np.linalg.cholesky(arr)
        except np.linalg.LinAlgError:
            raise MatrixOpError("A is not positive definite (the Cholesky factorisation failed).") from None
        lm = from_numpy(ln)
        res = OpResult("Cholesky decomposition", primary=lm, exact=False)
        res.note("Computed numerically.")
    res.outputs["L"] = lm
    res.eq(rf"{L(a)} = {L(lm)}\,{L(lm)}^{{H}}")
    if minors:
        res.step("Sylvester's criterion: all leading principal minors are positive", ", ".join(rf"\Delta_{{{k + 1}}} = {latex_scalar(m_)}" for k, m_ in enumerate(minors)))
    check_equal(res.checks, "L Lᴴ = A", lm * lm.H, a, tol=1e-8)
    res.checks.add("L is lower triangular with a positive diagonal", all(lm[i, j] == 0 or abs(complex(sp.N(lm[i, j]))) < 1e-12 for i in range(n) for j in range(i + 1, n))
                   and all(complex(sp.N(lm[i, i])).real > 0 for i in range(n)), "structure")
    return res


# ------------------------------------------------------------------------------------------ SVD, pseudo-inverse

@operation("svd", "Singular value decomposition", "Eigen & decompositions", "A = U Σ Vᴴ, singular values, rank, condition number and the best rank-k approximation.",
           params=(OpParam("k", "Rank-k approximation (0 = skip)", "int", 0, minimum=0, maximum=60),), keywords=("svd", "singular value", "singular values", "low rank approximation"))
def _svd(a, b, p):
    need_numbers(a, "The SVD")
    arr = to_numpy(a)
    m, n = arr.shape
    u, s, vh = np.linalg.svd(arr)
    k_all = min(m, n)
    sig = np.zeros((m, n))
    sig[:k_all, :k_all] = np.diag(s)
    res = OpResult("Singular value decomposition", exact=False)
    res.outputs.update({"U": from_numpy(u), "S": from_numpy(sig), "V": from_numpy(vh.conj().T), "singular_values": s})
    res.eq(rf"\sigma = \{{{', '.join(f'{x:.6g}' for x in s[:8])}{', ...' if len(s) > 8 else ''}\}}")
    if max(m, n) <= 6:
        res.step("A = U Σ Vᴴ", rf"U = {L(from_numpy(u))},\quad \Sigma = {L(from_numpy(sig))},\quad V = {L(from_numpy(vh.conj().T))}")
    else:
        res.step("A = U Σ Vᴴ (factors not written out for a matrix this large)", rf"\sigma_1 = {s[0]:.6g},\ \ldots,\ \sigma_{{{k_all}}} = {s[-1]:.6g}")
    gram = a.H * a
    short_form = exact_feasible(a) and max(m, n) <= 4 and not any(f.degree() >= 3 for f, _ in sp.Poly(gram.charpoly(LAMBDA).as_expr(), LAMBDA).factor_list()[1])
    if exact_feasible(a) and max(m, n) <= 4 and not short_form:
        res.note("Exact singular values are not written out: AᴴA has an irreducible characteristic polynomial of degree 3 or more, so its roots have no short closed form.")
    if short_form:
        ev, ok = try_timed(lambda: gram.eigenvals(), "singular values", 5.0)
        if ok and ev:
            exact_sig = sorted([sp.simplify(sp.sqrt(val)) for val, mult in ev.items() for _ in range(mult) if val != 0], key=lambda x: -float(sp.re(sp.N(x))))
            res.step("Exact nonzero singular values: square roots of the eigenvalues of AᴴA", ", ".join(rf"\sigma = {latex_scalar(x)}" for x in exact_sig))
            res.checks.add("exact singular values agree with the numeric SVD", all(abs(float(sp.N(x)) - float(sv)) < 1e-9 * max(1.0, float(s[0])) for x, sv in zip(exact_sig, s)), "√eig(AᴴA) vs SVD")
    rank = int(np.sum(s > max(m, n) * np.finfo(float).eps * (s[0] if s.size else 1)))
    cond = float("inf") if rank < k_all else float(s[0] / s[-1])
    res.outputs.update({"rank": rank, "cond": cond})
    res.step("Rank (number of nonzero singular values) and condition number", rf"\operatorname{{rank}} = {rank},\quad \kappa_2 = {cond:.6g}" if np.isfinite(cond) else rf"\operatorname{{rank}} = {rank},\quad \kappa_2 = \infty")
    scale = max(1.0, float(np.max(np.abs(arr))))
    res.checks.add("U Σ Vᴴ = A", float(np.max(np.abs(u @ sig @ vh - arr))) <= 1e-10 * scale * max(m, n), f"largest difference {float(np.max(np.abs(u @ sig @ vh - arr))):.1e}")
    res.checks.add("U and V have orthonormal columns", float(np.max(np.abs(u.conj().T @ u - np.eye(m)))) < 1e-10 and float(np.max(np.abs(vh @ vh.conj().T - np.eye(n)))) < 1e-10, "UᴴU = I, VᴴV = I")
    res.checks.add("singular values are non-negative and sorted", bool(np.all(s >= 0) and np.all(np.diff(s) <= 1e-12)), "σ₁ ≥ σ₂ ≥ … ≥ 0")
    res.checks.add("‖A‖_F² = Σ σᵢ²", abs(float(np.sum(np.abs(arr) ** 2)) - float(np.sum(s ** 2))) <= 1e-9 * max(1.0, float(np.sum(s ** 2))), f"{float(np.sum(np.abs(arr) ** 2)):.8g} vs {float(np.sum(s ** 2)):.8g}")
    k = p["k"]
    if 0 < k < k_all:
        ak = (u[:, :k] * s[:k]) @ vh[:k, :]
        err_f = float(np.linalg.norm(arr - ak))
        res.primary = from_numpy(ak)
        res.outputs["low_rank"] = from_numpy(ak)
        res.step(f"Best rank-{k} approximation (Eckart–Young): keep the {k} largest σ", L(from_numpy(ak)) if max(m, n) <= 6 else rf"\lVert A - A_{{{k}}}\rVert_F = {err_f:.6g}")
        res.checks.add("error ‖A − Aₖ‖_F = √(σₖ₊₁² + …)", abs(err_f - float(np.sqrt(np.sum(s[k:] ** 2)))) < 1e-9 * max(1.0, float(s[0])), f"{err_f:.8g}")
        res.checks.add("error ‖A − Aₖ‖₂ = σₖ₊₁", abs(float(np.linalg.norm(arr - ak, 2)) - float(s[k])) < 1e-9 * max(1.0, float(s[0])), f"{float(np.linalg.norm(arr - ak, 2)):.8g}")
    elif k >= k_all and k > 0:
        res.note(f"k = {k} is not smaller than the rank bound {k_all}: the 'approximation' would be A itself.")
    res.note("Singular vectors are unique only up to sign (or a phase), so U and V may differ in sign from a textbook answer.")
    if m == n == 2 or m == n == 3:
        if not np.iscomplexobj(arr):
            res.figures.append("transform")
    res.figures.append("singular")
    return res


@operation("pinv", "Pseudo-inverse A⁺", "Eigen & decompositions", "Moore–Penrose inverse (works for any shape), verified by the four Penrose conditions.",
           keywords=("pseudo inverse", "pseudoinverse", "moore penrose", "moore-penrose"))
def _pinv(a, b, p):
    need_numbers(a, "The pseudo-inverse")
    res = OpResult("Pseudo-inverse")
    if exact_feasible(a) and max(a.shape) <= 5:
        pv, ok = try_timed(lambda: a.pinv(), "pseudo-inverse", 6.0)
        if not ok:
            pv = from_numpy(np.linalg.pinv(to_numpy(a)))
            res.exact = False
            res.note("The exact pseudo-inverse timed out; the numeric one is shown.")
        pv = tidy(pv)
    else:
        pv = from_numpy(np.linalg.pinv(to_numpy(a)))
        res.exact = False
        res.note("Computed numerically from the SVD (A⁺ = V Σ⁺ Uᴴ).")
    res.primary = pv
    res.outputs["pinv"] = pv
    res.eq(rf"{L(a)}^{{+}} = {L(pv)}")
    check_equal(res.checks, "A A⁺ A = A", a * pv * a, a, tol=1e-8)
    check_equal(res.checks, "A⁺ A A⁺ = A⁺", pv * a * pv, pv, tol=1e-8)
    check_equal(res.checks, "(A A⁺)ᴴ = A A⁺", (a * pv).H, a * pv, tol=1e-8)
    check_equal(res.checks, "(A⁺ A)ᴴ = A⁺ A", (pv * a).H, pv * a, tol=1e-8)
    if a.rows == a.cols and exact_feasible(a) and a.det() != 0:
        res.note("A is invertible, so A⁺ = A⁻¹.")
    return res


# ------------------------------------------------------------------------------------------ Gram–Schmidt

@operation("gram_schmidt", "Gram–Schmidt orthonormalisation", "Eigen & decompositions", "Turn the columns of A into an orthonormal basis of the same span.",
           keywords=("gram schmidt", "gram-schmidt", "orthonormal basis", "orthogonalize", "orthogonalise"))
def _gram_schmidt(a, b, p):
    need_numbers(a, "Gram–Schmidt")
    if max(a.shape) > MAX_EXACT_DIM:
        qn, _ = np.linalg.qr(to_numpy(a))
        q = from_numpy(qn)
        res = OpResult("Gram–Schmidt", primary=q, exact=False)
        res.note("Computed numerically with a QR factorisation (same span; signs are a convention).")
    else:
        res = OpResult("Gram–Schmidt")
        out: list[sp.Matrix] = []
        for j in range(a.cols):
            v = a[:, j]
            u = v
            terms = []
            for k_, qk in enumerate(out):
                coeff = sp.simplify((qk.H * v)[0, 0])
                u = u - coeff * qk
                terms.append(rf"({latex_scalar(coeff)})\,q_{{{k_ + 1}}}")
            u = u.applyfunc(sp.simplify)
            nrm = sp.simplify(sp.sqrt(sp.simplify((u.H * u)[0, 0])))
            if nrm == 0:
                res.step(f"Column {j + 1} lies in the span of the previous ones: dropped", "")
                continue
            q = u.applyfunc(lambda e: sp.simplify(e / nrm))
            out.append(q)
            sub = (" - " + " - ".join(terms)) if terms else ""
            res.step(f"q_{len(out)}: subtract the projections of column {j + 1} on the earlier q's, then normalise", rf"u = a_{{{j + 1}}}{sub},\ \ \lVert u\rVert = {latex_scalar(nrm)},\ \ q_{{{len(out)}}} = {L(q)}")
        if not out:
            raise MatrixOpError("All columns are zero, so there is no basis to build.")
        q = sp.Matrix.hstack(*out)
        res.primary = q
    res.outputs["Q"] = q
    res.eq(rf"{L(a)} \;\longrightarrow\; Q = {L(q)}")
    check_equal(res.checks, "Qᴴ Q = I (orthonormal)", q.H * q, sp.eye(q.cols), tol=1e-8)
    r_a = int(np.linalg.matrix_rank(to_numpy(a)))
    res.checks.add("same span: rank [A | Q] = rank A = rank Q", int(np.linalg.matrix_rank(np.hstack([to_numpy(a), to_numpy(q)]))) == r_a == q.cols,
                   f"ranks {int(np.linalg.matrix_rank(np.hstack([to_numpy(a), to_numpy(q)])))}, {r_a}, {q.cols}")
    check_equal(res.checks, "Q Qᴴ A = A (A's columns are reproduced)", q * q.H * a, a, tol=1e-8)
    if q.cols < a.cols:
        res.note(f"The columns of A are dependent: {a.cols - q.cols} column(s) added nothing new, so Q has {q.cols} columns.")
    return res
