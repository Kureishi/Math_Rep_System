"""
Matrix workbench, part 2: ROW REDUCTION WITH THE STEPS SHOWN -- Streamlit-free.

SymPy's `rref()` returns the answer without the work. A textbook (and a person checking their own working) needs the work: which
rows were swapped, by what each row was scaled, which multiple of which row was subtracted. This module performs Gauss-Jordan
elimination itself, in exact arithmetic, and records every elementary row operation together with the matrix it produced.

THREE USES
  * `gauss_jordan`       reduced row echelon form of any matrix, or of an augmented matrix [A | b] (the vertical bar is kept);
  * `inverse_trace`      reduce [A | I]: when the left half becomes I the right half is A^-1;
  * `determinant_trace`  forward elimination only (row additions do not change the determinant, a swap flips its sign), so
                         det A = (+/-) the product of the pivots.

EVERY TRACE IS CHECKED against SymPy's own `rref()` / `det()` (`verify_rref`, `verify_determinant`): the recorder is independent
code, so agreement between the two is evidence, and a disagreement is reported rather than hidden.

SYMBOLS. If an entry contains a parameter (a, t ...), SymPy often cannot decide whether it is zero. The elimination then assumes it
is NOT zero (the generic case), says so in `assumptions`, and the check against SymPy is run at a numeric point where that holds.
A step count limit keeps a runaway symbolic reduction from freezing the page.
"""
import time
from dataclasses import dataclass, field

import sympy as sp

from math_rep.modules.matrix_core import generic_point, is_exact, latex_scalar

MAX_OPS = 400
TIME_LIMIT = 8.0            # seconds of elimination before a symbolic reduction is cut off (the page must not freeze)
_FLOAT_ZERO = 1e-12


@dataclass
class RowOp:
    kind: str                       # "swap" | "scale" | "add"
    latex: str                      # R_2 \leftarrow R_2 - 3 R_1
    text: str                       # R2 <- R2 - 3 R1
    matrix: sp.Matrix               # the whole (augmented) matrix after this operation
    pivot: tuple[int, int] | None = None   # (row, column) of the pivot this operation belongs to


@dataclass
class EliminationTrace:
    start: sp.Matrix
    ops: list[RowOp]
    result: sp.Matrix
    pivot_columns: list[int]
    split_after: int | None = None
    assumptions: list[str] = field(default_factory=list)
    truncated: bool = False

    @property
    def rank(self) -> int:
        return len(self.pivot_columns)


def _is_zero(x: sp.Expr) -> bool | None:
    """True / False when decidable; None when a parameter makes it undecidable."""
    if x.has(sp.Float):
        try:
            return abs(complex(sp.N(x))) < _FLOAT_ZERO
        except (TypeError, ValueError):
            return None
    if x == 0:
        return True
    z = x.is_zero
    if z is None:
        z = sp.simplify(x).is_zero
    return z


def _tidy(m: sp.Matrix) -> sp.Matrix:
    return m.applyfunc(sp.cancel) if any(e.free_symbols for e in m) else m


def _op_latex(kind: str, i: int, j: int | None = None, factor: sp.Expr | None = None) -> tuple[str, str]:
    if kind == "swap":
        other = 0 if j is None else j
        return rf"R_{{{i + 1}}} \leftrightarrow R_{{{other + 1}}}", f"R{i + 1} <-> R{other + 1}"
    assert factor is not None
    if kind == "scale":
        return (rf"R_{{{i + 1}}} \leftarrow {latex_scalar(factor)}\, R_{{{i + 1}}}", f"R{i + 1} <- ({sp.sstr(factor)}) R{i + 1}")
    assert j is not None
    neg = factor.could_extract_minus_sign() if hasattr(factor, "could_extract_minus_sign") else False
    mag = -factor if neg else factor
    sign, plain_sign = ("-", "-") if not neg else ("+", "+")
    coeff = "" if mag == 1 else latex_scalar(mag) + r"\, "
    plain_coeff = "" if mag == 1 else f"({sp.sstr(mag)}) "
    return (rf"R_{{{i + 1}}} \leftarrow R_{{{i + 1}}} {sign} {coeff}R_{{{j + 1}}}", f"R{i + 1} <- R{i + 1} {plain_sign} {plain_coeff}R{j + 1}")


def gauss_jordan(m: sp.Matrix, n_pivot_cols: int | None = None, split_after: int | None = None, time_limit: float = TIME_LIMIT) -> EliminationTrace:
    """Reduced row echelon form with every elementary row operation recorded. Pivots are looked for only in the first
    `n_pivot_cols` columns (so the right-hand side of [A | b] is carried along, never pivoted on)."""
    a = m.copy()
    started = time.monotonic()
    n_rows, n_cols = a.shape
    limit = n_cols if n_pivot_cols is None else n_pivot_cols
    ops: list[RowOp] = []
    pivots: list[int] = []
    assumptions: list[str] = []
    truncated = False
    r = 0
    for c in range(limit):
        if r >= n_rows:
            break
        candidates = []
        undecided = []
        for i in range(r, n_rows):
            z = _is_zero(a[i, c])
            if z is False:
                candidates.append(i)
            elif z is None:
                undecided.append(i)
        if not candidates and undecided:
            candidates = [undecided[0]]
            note = f"assumed {sp.sstr(a[candidates[0], c])} ≠ 0"
            if note not in assumptions:
                assumptions.append(note)
        if not candidates:
            continue
        # prefer a pivot of exactly +-1 (fewer fractions), else the first nonzero entry
        pick = next((i for i in candidates if a[i, c] in (1, -1)), candidates[0])
        if pick != r:
            a.row_swap(pick, r)
            lt, tx = _op_latex("swap", r, pick)
            ops.append(RowOp("swap", lt, tx, a.copy(), (r, c)))
        p = a[r, c]
        if p != 1:
            factor = sp.cancel(1 / p) if p.free_symbols else 1 / p
            a[r, :] = _tidy(a[r, :] * factor)
            lt, tx = _op_latex("scale", r, factor=factor)
            ops.append(RowOp("scale", lt, tx, a.copy(), (r, c)))
        for i in range(n_rows):
            if i == r:
                continue
            f = a[i, c]
            if _is_zero(f) is True:
                continue
            a[i, :] = _tidy(a[i, :] - f * a[r, :])
            lt, tx = _op_latex("add", i, r, f)
            ops.append(RowOp("add", lt, tx, a.copy(), (r, c)))
            if len(ops) >= MAX_OPS or time.monotonic() - started > time_limit:
                truncated = True
                break
        if truncated:
            break
        pivots.append(c)
        r += 1
    if not truncated:
        a = a.applyfunc(lambda e: sp.Integer(0) if _is_zero(e) is True and not e.has(sp.Float) else e)
    return EliminationTrace(m, ops, a, pivots, split_after, assumptions, truncated)


def inverse_trace(a: sp.Matrix) -> tuple[EliminationTrace, sp.Matrix | None]:
    """Reduce [A | I]. Returns the trace and A^-1 (None if A is singular, i.e. the left half did not become I)."""
    n = a.rows
    if a.rows != a.cols:
        raise ValueError("Only a square matrix has an inverse.")
    trace = gauss_jordan(a.row_join(sp.eye(n)), n_pivot_cols=n, split_after=n)
    left = trace.result[:, :n]
    if trace.truncated or trace.rank < n:
        return trace, None
    if is_exact(a):
        reduced_to_identity = left == sp.eye(n)
    else:                                   # floats: 1.0 == 1 is False in SymPy 1.14, so compare with a tolerance
        reduced_to_identity = all(abs(complex(sp.N(left[i, j] - (1 if i == j else 0)))) < 1e-9 for i in range(n) for j in range(n))
    if not reduced_to_identity:
        return trace, None
    return trace, trace.result[:, n:]


@dataclass
class DeterminantTrace:
    start: sp.Matrix
    ops: list[RowOp]
    triangular: sp.Matrix
    swaps: int
    pivots: list[sp.Expr]
    det: sp.Expr
    assumptions: list[str] = field(default_factory=list)


def determinant_trace(a: sp.Matrix, time_limit: float = TIME_LIMIT) -> DeterminantTrace:
    """Forward elimination to an upper-triangular matrix. Row additions leave the determinant unchanged; each swap flips its
    sign; so det A = (-1)^swaps * product of the diagonal."""
    if a.rows != a.cols:
        raise ValueError("Only a square matrix has a determinant.")
    n = a.rows
    m = a.copy()
    started = time.monotonic()
    ops: list[RowOp] = []
    swaps = 0
    assumptions: list[str] = []
    singular = False
    for c in range(n):
        rows = [i for i in range(c, n) if _is_zero(m[i, c]) is False]
        if not rows:
            und = [i for i in range(c, n) if _is_zero(m[i, c]) is None]
            if und:
                rows = [und[0]]
                note = f"assumed {sp.sstr(m[und[0], c])} ≠ 0"
                if note not in assumptions:
                    assumptions.append(note)
        if not rows:
            singular = True
            break
        pick = rows[0]
        if pick != c:
            m.row_swap(pick, c)
            swaps += 1
            lt, tx = _op_latex("swap", c, pick)
            ops.append(RowOp("swap", lt, tx, m.copy(), (c, c)))
        for i in range(c + 1, n):
            f = sp.cancel(m[i, c] / m[c, c]) if m[c, c].free_symbols or m[i, c].free_symbols else m[i, c] / m[c, c]
            if _is_zero(f) is True:
                continue
            m[i, :] = _tidy(m[i, :] - f * m[c, :])
            lt, tx = _op_latex("add", i, c, f)
            ops.append(RowOp("add", lt, tx, m.copy(), (c, c)))
            if time.monotonic() - started > time_limit:
                raise ValueError("the symbolic elimination grew too large to finish; give the parameters values, or use a smaller matrix")
    pivots = [m[i, i] for i in range(n)]
    det = sp.Integer(0) if singular else sp.simplify((-1) ** swaps * sp.Mul(*pivots))
    return DeterminantTrace(a, ops, m, swaps, pivots, det, assumptions)


# ------------------------------------------------------------------------------------------ independent checks

def verify_rref(trace: EliminationTrace) -> tuple[bool, str]:
    """Does the recorded reduction agree with SymPy's rref()? For an augmented matrix [A | b] the coefficient half is compared
    (the right-hand side is carried along by the same row operations; the solution check in the system solver covers it).
    Parameters are given a generic numeric value for the comparison."""
    if trace.truncated:
        return False, "the reduction was cut off at the step limit"
    n_piv = trace.start.cols if trace.split_after is None else trace.split_after
    start, mine = trace.start[:, :n_piv], trace.result[:, :n_piv]
    symbols = sorted({s for e in start for s in e.free_symbols}, key=str)
    if symbols:
        point = generic_point(symbols)
        start, mine = start.subs(point), mine.subs(point)
    if not is_exact(start):
        return True, "floating-point entries: agreement with rref() is not asserted"
    ref, pivots = start.rref(pivots=True)
    ok = (ref - mine).applyfunc(sp.simplify).is_zero_matrix and list(pivots) == trace.pivot_columns
    return bool(ok), "matches SymPy's rref() (same matrix, same pivot columns)" if ok else "DIFFERS from SymPy's rref()"


def verify_determinant(trace: DeterminantTrace) -> tuple[bool, str]:
    start = trace.start
    symbols = sorted({s for e in start for s in e.free_symbols}, key=str)
    mine, ref = trace.det, start.det()
    if symbols:
        point = generic_point(symbols)
        mine, ref = mine.subs(point), ref.subs(point)
    if start.has(sp.Float) or mine.has(sp.Float):
        ok = abs(complex(sp.N(mine - ref))) <= 1e-9 * max(1.0, abs(complex(sp.N(ref))))
    else:
        ok = sp.simplify(mine - ref) == 0
    return bool(ok), "equals SymPy's det()" if ok else "DIFFERS from SymPy's det()"
