"""
Matrix workbench, part 9: 3-WAY ARRAYS (the "3D matrix") -- Streamlit-free.

WHAT A 3D "MATRIX" IS, STATED HONESTLY. An array with rows, columns AND depth is a rank-3 TENSOR (a 3-way array), not a matrix:
there is no determinant, inverse or eigenvalue of a 3-way array in the sense those words have for matrices, and offering them would
be wrong. What does exist, and is useful, is below. The array is stored as its DEPTH SLICES: T[i, j, k] = slices[k][i, j], each a
matrix of the same size (so every matrix operation of the workbench applies to a slice).

  info             shape, norms, the three unfoldings' ranks (the multilinear rank), slice-wise summary;
  slice_op         apply a matrix operation (trace, determinant, rank, transpose, inverse, eigenvalues, norm) to EVERY slice;
  reduce           sum / mean / max / min along an axis, giving a matrix;
  unfold           mode-n unfolding X_(n) (Kolda–Bader convention): the matrix whose columns are the mode-n fibres -- after
                   which every matrix operation applies; `fold` is its exact inverse and the round trip is checked;
  mode_product     T ×ₙ U, multiplying every mode-n fibre by a matrix U (exact: (T ×ₙ U)_(n) = U X_(n));
  batch_multiply   multiply every slice by a matrix, on the left or the right;
  hosvd            Tucker decomposition T ≈ G ×₁U₁ ×₂U₂ ×₃U₃ by the higher-order SVD, with truncation and an error bound;
  cp               CANDECOMP/PARAFAC: T ≈ Σᵣ λᵣ aᵣ ∘ bᵣ ∘ cᵣ by alternating least squares, with the error for each rank.

CHECKS: fold(unfold(T)) = T, the mode product against NumPy's tensordot, orthonormal factors, ‖T‖ = ‖G‖ at full multilinear rank,
the HOSVD truncation error against its known bound, and the monotone decrease of the ALS error.

CP IS NOT THE SAME AS MATRIX RANK. The best rank-R CP approximation may not exist, finding the exact tensor rank is NP-hard, and
the factors are unique only up to permutation and scaling; the result says so. R is a choice, not something the data decides.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from math_rep.modules.matrix_core import MAX_DEPTH, MAX_DIM, MatrixInputError, free_parameters, from_numpy, is_exact, latex_scalar, parse_cell, to_numpy
from math_rep.modules.matrix_framework import L, MatrixOpError, OpParam, OpResult, check_equal, coerce_params, need_numbers
from math_rep.modules.matrix_framework import Operation  # noqa: F401  (re-exported for typing)

MAX_ARRAY_ENTRIES = 4000


@dataclass(frozen=True)
class ArrayOperation:
    key: str
    label: str
    description: str
    run: Callable[..., OpResult]
    params: tuple[OpParam, ...] = ()
    needs_matrix: bool = False          # a second input, the matrix U / B
    matrix_label: str = "U"
    keywords: tuple[str, ...] = ()


ARRAY_OPERATIONS: dict[str, ArrayOperation] = {}


def array_operation(key: str, label: str, description: str, *, params: tuple[OpParam, ...] = (), needs_matrix: bool = False,
                    matrix_label: str = "U", keywords: tuple[str, ...] = ()):
    def wrap(fn):
        ARRAY_OPERATIONS[key] = ArrayOperation(key, label, description, fn, params, needs_matrix, matrix_label, keywords)
        return fn
    return wrap


# ------------------------------------------------------------------------------------------ conversions

def shape_of(slices: Sequence[sp.Matrix]) -> tuple[int, int, int]:
    return slices[0].rows, slices[0].cols, len(slices)


def check_array(slices: Sequence[sp.Matrix]) -> None:
    if not slices:
        raise MatrixOpError("The array has no slices.")
    if len({m.shape for m in slices}) != 1:
        raise MatrixOpError("All slices must have the same number of rows and columns.")
    r, c, d = shape_of(slices)
    if d > MAX_DEPTH or r > MAX_DIM or c > MAX_DIM:
        raise MatrixOpError(f"Arrays are limited to {MAX_DEPTH} slices and {MAX_DIM} rows/columns.")
    if r * c * d > MAX_ARRAY_ENTRIES:
        raise MatrixOpError(f"That array has {r * c * d} entries; the limit is {MAX_ARRAY_ENTRIES}.")


def to_array(slices: Sequence[sp.Matrix]) -> np.ndarray:
    """A float/complex NumPy array of shape (rows, cols, depth)."""
    need_numbers(sp.Matrix.vstack(*slices), "This operation")
    return np.stack([to_numpy(m) for m in slices], axis=2)


def exact_array(slices: Sequence[sp.Matrix]) -> np.ndarray:
    """An object array of SymPy numbers, shape (rows, cols, depth) (for exact unfolding and mode products)."""
    r, c, d = shape_of(slices)
    out = np.empty((r, c, d), dtype=object)
    for k, m in enumerate(slices):
        for i in range(r):
            for j in range(c):
                out[i, j, k] = m[i, j]
    return out


def from_array(arr: np.ndarray) -> list[sp.Matrix]:
    """Depth slices (SymPy matrices) from an array of shape (rows, cols, depth); object arrays keep their exact entries."""
    if arr.dtype == object:
        return [sp.Matrix(arr[:, :, k].tolist()) for k in range(arr.shape[2])]
    return [from_numpy(arr[:, :, k]) for k in range(arr.shape[2])]


def unfold(arr: np.ndarray, mode: int) -> np.ndarray:
    """Mode-n unfolding (Kolda–Bader): rows index the mode-n index, columns the remaining indices, earlier modes varying fastest."""
    return np.reshape(np.moveaxis(arr, mode, 0), (arr.shape[mode], -1), order="F")


def fold(mat: np.ndarray, mode: int, shape: tuple[int, ...]) -> np.ndarray:
    moved = (shape[mode],) + tuple(s for i, s in enumerate(shape) if i != mode)
    return np.moveaxis(np.reshape(mat, moved, order="F"), 0, mode)


def array_latex(slices: Sequence[sp.Matrix], limit: int = 4) -> str:
    parts = [rf"\text{{slice }}k={k + 1}:\ {L(m)}" for k, m in enumerate(slices[:limit])]
    if len(slices) > limit:
        parts.append(rf"\cdots\ (\text{{{len(slices) - limit} more}})")
    return r"\quad ".join(parts)


# ------------------------------------------------------------------------------------------ the library of arrays

ARRAY_LIBRARY: dict[str, tuple[str, str]] = {
    "zeros": ("Zeros", "all entries 0"), "ones": ("Ones", "all entries 1"),
    "random_int": ("Random integers", "seeded; the same seed gives the same array"),
    "rank1": ("Rank-1 outer product a ∘ b ∘ c", "T[i,j,k] = a[i]·b[j]·c[k]"),
    "ramp": ("Ramp i + j + k", "entries grow along every axis"),
    "superdiagonal": ("Super-diagonal (identity tensor)", "1 where i = j = k, else 0"),
    "gaussian": ("Gaussian blob", "a smooth bump (decimals rounded to 2 places)"),
}


def build_array(kind: str, rows: int, cols: int, depth: int, *, low: int = -5, high: int = 5, seed: int = 1,
                a: str = "1, 2", b: str = "1, 0, -1", c: str = "1, 1") -> list[sp.Matrix]:
    if kind not in ARRAY_LIBRARY:
        raise MatrixInputError(f"Unknown array '{kind}'.")
    if not (1 <= rows <= MAX_DIM and 1 <= cols <= MAX_DIM and 1 <= depth <= MAX_DEPTH):
        raise MatrixInputError(f"Sizes must be 1–{MAX_DIM} for rows/columns and 1–{MAX_DEPTH} for depth.")
    if rows * cols * depth > MAX_ARRAY_ENTRIES:
        raise MatrixInputError(f"That would be {rows * cols * depth} entries; the limit is {MAX_ARRAY_ENTRIES}.")
    if kind == "zeros":
        return [sp.zeros(rows, cols) for _ in range(depth)]
    if kind == "ones":
        return [sp.ones(rows, cols) for _ in range(depth)]
    if kind == "random_int":
        if low > high:
            raise MatrixInputError("The lowest value must not exceed the highest.")
        rng = np.random.default_rng(seed)
        vals = rng.integers(low, high + 1, size=(rows, cols, depth))
        return [sp.Matrix(rows, cols, [int(v) for v in vals[:, :, k].reshape(-1)]) for k in range(depth)]
    if kind == "rank1":
        def vec(text: str, n: int, name: str) -> list[sp.Expr]:
            cells = [parse_cell(x) for x in text.replace(";", ",").split(",") if x.strip()]
            if len(cells) != n:
                raise MatrixInputError(f"Vector {name} needs {n} entries (it has {len(cells)}).")
            return cells
        va, vb, vc = vec(a, rows, "a"), vec(b, cols, "b"), vec(c, depth, "c")
        return [sp.Matrix(rows, cols, lambda i, j, k=k: va[i] * vb[j] * vc[k]) for k in range(depth)]
    if kind == "ramp":
        return [sp.Matrix(rows, cols, lambda i, j, k=k: i + j + k) for k in range(depth)]
    if kind == "superdiagonal":
        return [sp.Matrix(rows, cols, lambda i, j, k=k: 1 if i == j == k else 0) for k in range(depth)]
    cx, cy, cz = (rows - 1) / 2, (cols - 1) / 2, (depth - 1) / 2
    sig = max(rows, cols, depth) / 3 or 1
    ii, jj, kk = np.meshgrid(np.arange(rows), np.arange(cols), np.arange(depth), indexing="ij")
    vals = np.round(np.exp(-((ii - cx) ** 2 + (jj - cy) ** 2 + (kk - cz) ** 2) / (2 * sig ** 2)), 2)
    return [sp.Matrix(rows, cols, [sp.Rational(str(float(v))) for v in vals[:, :, k].reshape(-1)]) for k in range(depth)]


# ------------------------------------------------------------------------------------------ running

def run_array_operation(key: str, slices: Sequence[sp.Matrix], matrix: sp.Matrix | None = None, params: dict | None = None) -> OpResult:
    if key not in ARRAY_OPERATIONS:
        raise MatrixOpError(f"Unknown array operation '{key}'.")
    op = ARRAY_OPERATIONS[key]
    check_array(slices)
    if op.needs_matrix and matrix is None:
        raise MatrixOpError(f"This operation needs the matrix {op.matrix_label}.")
    shim = Operation(key, op.label, "Basics", op.description, op.run, params=op.params)
    p = coerce_params(shim, params)
    from math_rep.modules.timeout_utils import ComputationTimeoutError, run_with_timeout
    from math_rep.modules.matrix_framework import OPERATION_TIMEOUT
    try:
        return run_with_timeout(lambda: op.run(list(slices), matrix, p), timeout=OPERATION_TIMEOUT, label=op.label)
    except (MatrixOpError, MatrixInputError):
        raise
    except ComputationTimeoutError as exc:
        raise MatrixOpError(f"That took too long ({exc}).") from None
    except (ValueError, TypeError, np.linalg.LinAlgError, ZeroDivisionError) as exc:
        raise MatrixOpError(f"The computation could not be completed ({type(exc).__name__}: {exc}).") from None


# ------------------------------------------------------------------------------------------ operations

@array_operation("info", "Shape, norms & multilinear rank", "Dimensions, norms and the ranks of the three unfoldings.", keywords=("shape", "norm", "multilinear rank"))
def _info(slices, u, p):
    r, c, d = shape_of(slices)
    res = OpResult("3-way array")
    res.outputs["array"] = slices
    res.eq(rf"T \in \mathbb{{R}}^{{{r}\times {c}\times {d}}}\quad ({r * c * d}\ \text{{entries}})")
    res.step("Depth slices T[:, :, k] (each is an ordinary matrix)", array_latex(slices))
    if is_exact(sp.Matrix.vstack(*slices)) and not any(free_parameters(m) for m in slices) and r * c * d <= 400:
        ex = exact_array(slices)
        ranks = [sp.Matrix(unfold(ex, n).tolist()).rank() for n in range(3)]
        exact_note = "exact"
    else:
        arr = to_array(slices)
        ranks = [int(np.linalg.matrix_rank(unfold(arr, n))) for n in range(3)]
        exact_note = "numerical"
    arr = to_array(slices)
    fro = float(np.linalg.norm(arr))
    res.outputs.update({"multilinear_rank": tuple(ranks), "frobenius": fro})
    res.step(f"Multilinear rank (ranks of the three unfoldings, {exact_note})", rf"(\operatorname{{rank}}X_{{(1)}}, \operatorname{{rank}}X_{{(2)}}, \operatorname{{rank}}X_{{(3)}}) = ({ranks[0]}, {ranks[1]}, {ranks[2]})")
    res.step("Frobenius norm ‖T‖ = √(Σ entries²)", rf"\lVert T\rVert_F = {fro:.8g}")
    res.step("Largest / smallest entry", rf"\max = {np.max(arr.real):.6g},\ \min = {np.min(arr.real):.6g}")
    res.checks.add("multilinear ranks do not exceed the dimensions", all(rk <= dim for rk, dim in zip(ranks, (r, c, d))), f"{tuple(ranks)} ≤ {(r, c, d)}")
    res.checks.add("‖T‖_F equals the norm of every unfolding", all(abs(float(np.linalg.norm(unfold(arr, n))) - fro) < 1e-9 * max(1.0, fro) for n in range(3)), "unfolding only rearranges entries")
    res.note("A 3-way array has no determinant, inverse or eigenvalues. Use the slice-wise operations, or unfold it into a matrix.")
    res.figures.append("array")
    return res


_SLICE_OPS: dict[str, str] = {"trace": "trace", "determinant": "determinant", "rank": "rank", "frobenius norm": "", "sum of entries": "",
                              "transpose": "transpose", "inverse": "inverse", "eigenvalues": "eigen"}      # "" = computed here, not by a registered operation


@array_operation("slice_op", "Apply a matrix operation to every slice", "Trace, determinant, rank, norm, transpose, inverse or eigenvalues of each depth slice.",
                 params=(OpParam("op", "Operation", "choice", "determinant", choices=tuple(_SLICE_OPS)),), keywords=("each slice", "slice wise", "batched"))
def _slice_op(slices, u, p):
    from math_rep.modules.matrix_catalog import run_operation          # (local import: keeps this module importable without pulling in every operation module)
    op = p["op"]
    res = OpResult(f"{op} of each slice")
    values: list = []
    out_slices: list[sp.Matrix] = []
    for k, m in enumerate(slices):
        label = f"slice {k + 1}"
        if op == "frobenius norm":
            val = sp.sqrt(sum(sp.Abs(e) ** 2 for e in m))
            values.append(sp.simplify(val))
        elif op == "sum of entries":
            values.append(sp.simplify(sum(m)))
        elif op in ("transpose", "inverse"):
            if op == "inverse" and m.rows != m.cols:
                raise MatrixOpError("Inverse needs square slices.")
            try:
                out = run_operation(_SLICE_OPS[op], m)
            except MatrixOpError as exc:
                raise MatrixOpError(f"{label}: {exc}") from None
            if out.primary is None:
                raise MatrixOpError(f"{label} is singular, so the inverse does not exist for every slice.")
            out_slices.append(out.primary)
            for c_ in out.checks.checks:
                res.checks.add(f"{label}: {c_.label}", c_.passed, c_.detail)
            continue
        else:
            if op in ("trace", "determinant", "eigenvalues") and m.rows != m.cols:
                raise MatrixOpError(f"{op.capitalize()} needs square slices.")
            try:
                out = run_operation(_SLICE_OPS[op], m)
            except MatrixOpError as exc:
                raise MatrixOpError(f"{label}: {exc}") from None
            if op == "eigenvalues":
                ev = out.outputs.get("eigenvalues_numeric")
                values.append(", ".join(f"{x.real:.5g}{'' if abs(x.imag) < 1e-12 else f'{x.imag:+.4g}i'}" for x in np.asarray(ev)) if ev is not None else "")
            else:
                values.append(out.outputs.get({"trace": "trace", "determinant": "determinant", "rank": "rank"}[op]))
            for c_ in out.checks.checks:
                res.checks.add(f"{label}: {c_.label}", c_.passed, c_.detail)
    if out_slices:
        res.outputs["array"] = out_slices
        res.eq(rf"\text{{{op} of every slice}}:\ " + array_latex(out_slices, 3))
        for k, m in enumerate(out_slices):
            res.step(f"Slice {k + 1}", L(m))
    else:
        res.outputs["values"] = values
        res.eq(rf"\text{{{op}}} = \left({', '.join(latex_scalar(v) if not isinstance(v, str) else v for v in values)}\right)")
        for k, v in enumerate(values):
            res.step(f"Slice {k + 1}", latex_scalar(v) if not isinstance(v, str) else rf"\lambda = \{{{v}\}}")
    return res


@array_operation("reduce", "Reduce along an axis (sum, mean, max, min)", "Collapse one axis of the array into a matrix.",
                 params=(OpParam("how", "Reduction", "choice", "sum", choices=("sum", "mean", "max", "min")), OpParam("axis", "Axis", "choice", "depth", choices=("rows", "columns", "depth", "all"))),
                 keywords=("sum over", "mean over", "collapse"))
def _reduce(slices, u, p):
    arr = to_array(slices)
    axis = {"rows": 0, "columns": 1, "depth": 2}.get(p["axis"])
    reducers: dict[str, Callable[..., Any]] = {"sum": np.sum, "mean": np.mean, "max": np.max, "min": np.min}
    fn = reducers[p["how"]]
    out = fn(arr) if axis is None else fn(arr, axis=axis)
    res = OpResult(f"{p['how']} over {p['axis']}", exact=False)
    if axis is None:
        res.eq(rf"\text{{{p['how']} of all entries}} = {float(np.real(out)):.8g}")
        res.outputs["value"] = out
        res.checks.add("agrees with the sum over the three axes in turn" if p["how"] == "sum" else "value lies between the smallest and largest entry",
                       abs(np.sum(np.sum(np.sum(arr, axis=0), axis=0), axis=0) - out) < 1e-9 * max(1.0, abs(out)) if p["how"] == "sum" else bool(np.min(arr.real) - 1e-12 <= np.real(out) <= np.max(arr.real) + 1e-12), "consistency")
        return res
    m = from_numpy(np.asarray(out))
    res.primary = m
    res.outputs["matrix"] = m
    res.eq(rf"\text{{{p['how']} over {p['axis']}}}:\ {L(m)}")
    if is_exact(sp.Matrix.vstack(*slices)) and p["how"] == "sum":
        ex = exact_array(slices)
        exact_sum = sp.Matrix(np.sum(ex, axis=axis).tolist())
        res.primary = exact_sum
        res.exact = True
        res.eq(rf"\text{{sum over {p['axis']}}}:\ {L(exact_sum)}")
        check_equal(res.checks, "exact sum agrees with NumPy", exact_sum, m, tol=1e-9)
    res.checks.add("result has the expected shape", tuple(np.asarray(out).shape) == tuple(s for i, s in enumerate(arr.shape) if i != axis), f"{np.asarray(out).shape}")
    return res


@array_operation("unfold", "Unfold into a matrix (mode-n)", "The mode-n unfolding X₍ₙ₎: mode-n fibres become columns. Then every matrix operation applies.",
                 params=(OpParam("mode", "Mode n", "choice", "1", choices=("1", "2", "3")),), keywords=("matricization", "flatten", "unfolding"))
def _unfold(slices, u, p):
    n = int(p["mode"]) - 1
    shape = (*shape_of(slices),)
    ex = exact_array(slices)
    un = unfold(ex, n)
    m = sp.Matrix(un.tolist())
    res = OpResult(f"Mode-{n + 1} unfolding", primary=m)
    res.outputs["matrix"] = m
    res.eq(rf"X_{{({n + 1})}} \in \mathbb{{R}}^{{{m.rows}\times {m.cols}}}\quad " + (L(m) if m.rows * m.cols <= 60 else r"\text{(too large to print)}"))
    res.step("Rule", rf"\text{{the mode-{n + 1} index picks the row; the other two indices, the first varying fastest, pick the column}}")
    back = fold(un, n, shape)
    res.checks.add("fold(unfold(T)) = T (round trip)", bool(np.all(back == ex)) if ex.dtype == object else bool(np.allclose(back, ex)), "exactly the original array")
    arr = to_array(slices)
    res.checks.add("‖X₍ₙ₎‖_F = ‖T‖_F", abs(float(np.linalg.norm(unfold(arr, n))) - float(np.linalg.norm(arr))) < 1e-9 * max(1.0, float(np.linalg.norm(arr))), "unfolding rearranges, never changes, entries")
    res.note("Use this matrix as A (the 'Use as matrix' button) to take its rank, SVD, etc.")
    return res


@array_operation("mode_product", "Mode-n product  T ×ₙ U", "Multiply every mode-n fibre of the array by the matrix U.", needs_matrix=True, matrix_label="U (J × Iₙ)",
                 params=(OpParam("mode", "Mode n", "choice", "1", choices=("1", "2", "3")),), keywords=("mode product", "n-mode product", "multilinear"))
def _mode_product(slices, umat, p):
    n = int(p["mode"]) - 1
    shape = shape_of(slices)
    if umat.cols != shape[n]:
        raise MatrixOpError(f"For a mode-{n + 1} product U needs {shape[n]} columns (the size of mode {n + 1}), but it has {umat.cols}.")
    ex = exact_array(slices)
    un = sp.Matrix(unfold(ex, n).tolist())
    prod = (umat * un).applyfunc(sp.expand)
    new_shape = tuple(umat.rows if i == n else s for i, s in enumerate(shape))
    arr_out = fold(np.array(prod.tolist(), dtype=object), n, new_shape)
    out_slices = from_array(arr_out)
    res = OpResult(f"T ×_{n + 1} U")
    res.outputs["array"] = out_slices
    res.eq(rf"T \times_{{{n + 1}}} U \in \mathbb{{R}}^{{{new_shape[0]}\times {new_shape[1]}\times {new_shape[2]}}}")
    res.step("Identity used: (T ×ₙ U)₍ₙ₎ = U · T₍ₙ₎", rf"U\,X_{{({n + 1})}} = {L(umat)}\,{L(un) if un.rows * un.cols <= 36 else r'X'} \to {prod.rows}\times {prod.cols}")
    for k, m in enumerate(out_slices[:4]):
        res.step(f"Result slice {k + 1}", L(m))
    if is_exact(sp.Matrix.vstack(*slices)) and is_exact(umat) and not free_parameters(umat) and not any(free_parameters(m) for m in slices):
        t_np = to_array(slices)
        ref = np.moveaxis(np.tensordot(to_numpy(umat), t_np, axes=([1], [n])), 0, n)
        got = to_array(out_slices)
        res.checks.add("agrees with NumPy's tensordot", float(np.max(np.abs(ref - got))) < 1e-9 * max(1.0, float(np.max(np.abs(ref)))), f"largest difference {float(np.max(np.abs(ref - got))):.1e}")
    res.checks.add("result has the expected shape", shape_of(out_slices) == new_shape, f"{shape_of(out_slices)}")
    return res


@array_operation("batch_multiply", "Multiply every slice by a matrix", "Each depth slice Aₖ becomes Aₖ·B (right) or B·Aₖ (left).", needs_matrix=True, matrix_label="B",
                 params=(OpParam("side", "Multiply from the", "choice", "right", choices=("right", "left")),), keywords=("batched matrix multiplication", "matmul each slice"))
def _batch_multiply(slices, bmat, p):
    out = []
    for k, m in enumerate(slices):
        if p["side"] == "right":
            if m.cols != bmat.rows:
                raise MatrixOpError(f"Slice {k + 1} · B needs B to have {m.cols} rows (it has {bmat.rows}).")
            out.append((m * bmat).applyfunc(sp.expand))
        else:
            if bmat.cols != m.rows:
                raise MatrixOpError(f"B · slice {k + 1} needs B to have {m.rows} columns (it has {bmat.cols}).")
            out.append((bmat * m).applyfunc(sp.expand))
    res = OpResult("Batched product")
    res.outputs["array"] = out
    res.eq(rf"\text{{each slice multiplied by }} B \text{{ on the {p['side']}}}:\ " + array_latex(out, 3))
    if not any(free_parameters(m) for m in slices) and not free_parameters(bmat):
        t_np, b_np = to_array(slices), to_numpy(bmat)
        got = to_array(out)
        ref = np.einsum("ijk,jl->ilk", t_np, b_np) if p["side"] == "right" else np.einsum("ij,jlk->ilk", b_np, t_np)
        res.checks.add("agrees with NumPy's einsum", float(np.max(np.abs(ref - got))) < 1e-9 * max(1.0, float(np.max(np.abs(ref)))), f"largest difference {float(np.max(np.abs(ref - got))):.1e}")
    return res


@array_operation("hosvd", "Tucker decomposition (HOSVD)", "T ≈ G ×₁U₁ ×₂U₂ ×₃U₃ with orthonormal factors; choose the multilinear ranks to compress.",
                 params=(OpParam("r1", "Rank r₁ (0 = full)", "int", 0, minimum=0, maximum=60), OpParam("r2", "Rank r₂ (0 = full)", "int", 0, minimum=0, maximum=60),
                         OpParam("r3", "Rank r₃ (0 = full)", "int", 0, minimum=0, maximum=60)), keywords=("tucker", "hosvd", "higher order svd", "core tensor"))
def _hosvd(slices, u, p):
    arr = to_array(slices)
    if np.iscomplexobj(arr):
        raise MatrixOpError("HOSVD is implemented for real arrays.")
    shape = arr.shape
    ranks = [min(shape[i], p[f"r{i + 1}"] or shape[i]) for i in range(3)]
    factors, sigmas = [], []
    for n in range(3):
        uu, s, _ = np.linalg.svd(unfold(arr, n), full_matrices=False)
        factors.append(uu[:, :ranks[n]])
        sigmas.append(s)
    core = np.einsum("ijk,ia,jb,kc->abc", arr, factors[0], factors[1], factors[2])
    recon = np.einsum("abc,ia,jb,kc->ijk", core, factors[0], factors[1], factors[2])
    err = float(np.linalg.norm(arr - recon))
    nrm = float(np.linalg.norm(arr))
    res = OpResult("Tucker (HOSVD)", exact=False)
    res.outputs.update({"core": from_numpy(core.reshape(core.shape[0], -1)), "core_array": from_array(core), "factors": [from_numpy(f) for f in factors],
                        "reconstruction": from_array(recon), "relative_error": err / nrm if nrm else 0.0, "ranks": tuple(ranks), "array": from_array(recon)})
    res.eq(rf"T \approx G \times_1 U_1 \times_2 U_2 \times_3 U_3,\quad \text{{core }}{ranks[0]}\times {ranks[1]}\times {ranks[2]},\quad \frac{{\lVert T - \hat T\rVert}}{{\lVert T\rVert}} = {err / nrm if nrm else 0:.3g}")
    for n in range(3):
        res.step(f"Singular values of the mode-{n + 1} unfolding (the kept ones are the first {ranks[n]})", ", ".join(f"{x:.4g}" for x in sigmas[n][:8]))
    stored = sum(f.size for f in factors) + core.size
    res.step("Storage: core + factors versus the full array", rf"{stored}\ \text{{numbers vs }}{arr.size}")
    for n in range(3):
        res.checks.add(f"U_{n + 1} has orthonormal columns", bool(np.allclose(factors[n].T @ factors[n], np.eye(ranks[n]), atol=1e-9)), "UᵀU = I")
    bound = float(np.sqrt(sum(float(np.sum(sigmas[n][ranks[n]:] ** 2)) for n in range(3))))
    res.checks.add("truncation error ≤ √(Σₙ Σ_{i>rₙ} σᵢ⁽ⁿ⁾²) (the HOSVD error bound)", err <= bound + 1e-9 * max(1.0, nrm), f"{err:.4g} ≤ {bound:.4g}")
    if ranks == list(shape):
        res.checks.add("full ranks: the reconstruction is exact", err <= 1e-9 * max(1.0, nrm), f"error {err:.1e}")
        res.checks.add("full ranks: ‖G‖ = ‖T‖", abs(float(np.linalg.norm(core)) - nrm) <= 1e-9 * max(1.0, nrm), f"{float(np.linalg.norm(core)):.8g}")
    else:
        res.checks.add("‖G‖ ≤ ‖T‖ (truncation only removes energy)", float(np.linalg.norm(core)) <= nrm + 1e-9, f"{float(np.linalg.norm(core)):.6g} ≤ {nrm:.6g}")
    res.note("HOSVD is a good compression but not the best possible multilinear-rank approximation; refining it (HOOI) lowers the error slightly.")
    res.figures.append("array")
    return res


def _khatri_rao(mats: Sequence[np.ndarray]) -> np.ndarray:
    """Column-wise Kronecker product of the matrices in the order given (the first varies slowest)."""
    out = mats[0]
    for m in mats[1:]:
        out = np.einsum("ir,jr->ijr", out, m).reshape(-1, out.shape[1])
    return out


def cp_als(arr: np.ndarray, rank: int, *, seed: int = 0, iters: int = 500, tol: float = 1e-12) -> tuple[list[np.ndarray], np.ndarray, list[float]]:
    """Alternating least squares for T ≈ Σ λ_r a_r ∘ b_r ∘ c_r. Returns (unit-column factors, weights, error per iteration)."""
    rng = np.random.default_rng(seed)
    shape = arr.shape
    factors = [rng.normal(size=(s, rank)) for s in shape]
    norm_t = float(np.linalg.norm(arr))
    history: list[float] = []
    weights = np.ones(rank)
    for _ in range(iters):
        for n in range(3):
            others = [m for m in range(3) if m != n]
            # X_(n) ≈ F_n (⊙_{m≠n, later modes first} F_m)ᵀ for the Fortran-order unfolding
            kr = _khatri_rao([factors[m] for m in sorted(others, reverse=True)])
            gram = np.ones((rank, rank))
            for m in others:
                gram = gram * (factors[m].T @ factors[m])
            factors[n] = unfold(arr, n) @ kr @ np.linalg.pinv(gram)
            if n < 2:
                norms = np.linalg.norm(factors[n], axis=0)
                norms[norms == 0] = 1.0
                factors[n] = factors[n] / norms
        weights = np.linalg.norm(factors[2], axis=0)
        weights_safe = np.where(weights == 0, 1.0, weights)
        factors[2] = factors[2] / weights_safe
        recon = np.einsum("r,ir,jr,kr->ijk", weights, *factors)
        history.append(float(np.linalg.norm(arr - recon)))
        factors[2] = factors[2] * weights_safe            # keep the weights inside the last factor between sweeps
        if len(history) > 1 and abs(history[-2] - history[-1]) <= tol * max(norm_t, 1e-30):
            break
    weights = np.linalg.norm(factors[2], axis=0)
    weights_safe = np.where(weights == 0, 1.0, weights)
    factors[2] = factors[2] / weights_safe
    order = np.argsort(-weights)
    return [f[:, order] for f in factors], weights[order], history


@array_operation("cp", "CP decomposition (CANDECOMP/PARAFAC)", "T ≈ Σᵣ λᵣ aᵣ ∘ bᵣ ∘ cᵣ by alternating least squares; the error for each rank 1…R is tabulated.",
                 params=(OpParam("rank", "Rank R", "int", 2, minimum=1, maximum=12), OpParam("seed", "Random seed", "int", 0, minimum=0, maximum=10 ** 6),
                         OpParam("restarts", "Random restarts", "int", 5, minimum=1, maximum=20)), keywords=("cp decomposition", "parafac", "candecomp", "tensor rank", "rank one terms"))
def _cp(slices, u, p):
    arr = to_array(slices)
    if np.iscomplexobj(arr):
        raise MatrixOpError("CP is implemented for real arrays.")
    nrm = float(np.linalg.norm(arr))
    if nrm == 0:
        raise MatrixOpError("The array is all zeros.")
    rank = p["rank"]
    table = []
    best_full: tuple | None = None
    for r in range(1, rank + 1):
        best = None
        for s in range(p["restarts"]):
            fac, w, hist = cp_als(arr, r, seed=p["seed"] + 1000 * r + s)
            if best is None or hist[-1] < best[2][-1]:
                best = (fac, w, hist)
        assert best is not None
        table.append((r, best[2][-1] / nrm))
        if r == rank:
            best_full = best
    assert best_full is not None
    fac, w, hist = best_full
    recon = np.einsum("r,ir,jr,kr->ijk", w, *fac)
    err = float(np.linalg.norm(arr - recon))
    res = OpResult(f"CP rank {rank}", exact=False)
    res.outputs.update({"weights": w, "factors": [from_numpy(f) for f in fac], "relative_error": err / nrm, "error_by_rank": table, "reconstruction": from_array(recon), "array": from_array(recon)})
    res.eq(rf"T \approx \sum_{{r=1}}^{{{rank}}} \lambda_r\, a_r \circ b_r \circ c_r,\quad \frac{{\lVert T - \hat T\rVert}}{{\lVert T\rVert}} = {err / nrm:.3g}")
    res.step("Weights λᵣ (factor columns are unit length)", ", ".join(f"{x:.5g}" for x in w))
    for name, f in zip("ABC", fac):
        if f.shape[0] * f.shape[1] <= 40:
            res.step(f"Factor {name}", L(from_array(f.reshape(f.shape[0], f.shape[1], 1))[0]))
    res.step("Relative error by rank (best of the restarts)", ", ".join(rf"R={r}: {e:.3g}" for r, e in table))
    res.checks.add("the ALS error never increases from one sweep to the next", all(b_ <= a_ + 1e-9 * nrm for a_, b_ in zip(hist, hist[1:])), f"{len(hist)} sweeps, final error {hist[-1]:.3g}")
    res.checks.add("the error does not increase as the rank grows", all(b_ <= a_ + 1e-6 for (_, a_), (_, b_) in zip(table, table[1:])), "more terms can only fit better (best of restarts)")
    res.checks.add("reconstruction error is consistent with the reported relative error", abs(err / nrm - hist[-1] / nrm) < 1e-8, f"{err / nrm:.3g}")
    if err / nrm < 1e-8:
        res.note(f"The array is (numerically) exactly a sum of {rank} rank-one terms.")
    res.note("CP factors are unique only up to permutation and scaling, the best rank-R approximation need not exist, and the exact tensor rank is hard to compute: choose R from the error table, not from a formula.")
    return res
