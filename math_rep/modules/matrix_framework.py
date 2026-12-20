"""
Matrix workbench, part 3: THE FRAMEWORK every matrix operation plugs into -- Streamlit-free.

An operation is a small declaration (`Operation`: key, label, category, how many matrices it takes, which parameters) plus one
function that returns an `OpResult`. The page lists the registered operations by category, builds the parameter widgets from the
declaration, runs the function, and draws the result the same way for all of them:

    equations   the operation SHOWN with its matrices, in LaTeX:   [A] [B] = [C]
    steps       the working, one titled LaTeX line per step
    checks      statements that must be true if the answer is right, each EVALUATED (A A^-1 = I, P D P^-1 = A, ...),
                with the numbers behind the verdict -- the app never says "verified" because nothing contradicted it
    notes       what a reader should know (assumed non-zero pivots, exact vs numeric, a timeout that forced a fallback)
    outputs     the named results, so a follow-up (a plot, "use as matrix B", a hand-off to another mode) can reuse them

Operations register themselves with `@operation(...)` in their own modules (matrix_ops, matrix_decomp, matrix_calc, matrix_ode);
`modules/matrix_catalog.py` imports them all, so the registry is complete wherever it is imported.

CHECKS. `check_equal` is the workhorse. It first tries to prove two matrices equal EXACTLY (the difference simplifies to the zero
matrix); if that is not possible (too large, a timeout, floats) it compares numerically at a generic parameter point and reports the
largest difference. Either way the detail text says which it was.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy as sp

from math_rep.modules.matrix_core import (MAX_EXACT_DIM, MatrixInputError, free_parameters, generic_point, is_exact, latex_matrix)
from math_rep.modules.quantum_common import CheckList
from math_rep.modules.timeout_utils import ComputationBusyError, ComputationTimeoutError, run_with_timeout


OPERATION_TIMEOUT = 30.0          # seconds for one whole operation


class MatrixOpError(ValueError):
    """An operation cannot be done on these inputs (the message says why and what to change)."""


# ------------------------------------------------------------------------------------------ declarations

@dataclass(frozen=True)
class OpParam:
    name: str
    label: str
    kind: str                       # "int" | "float" | "text" | "choice" | "bool"
    default: Any
    choices: tuple[str, ...] = ()
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None


@dataclass
class OpResult:
    title: str
    equations: list[str] = field(default_factory=list)
    steps: list[tuple[str, str]] = field(default_factory=list)
    checks: CheckList = field(default_factory=CheckList)
    notes: list[str] = field(default_factory=list)
    outputs: dict[str, Any] = field(default_factory=dict)
    primary: sp.Matrix | None = None            # the main matrix result, which the page can keep as a new matrix
    exact: bool = True
    trace: Any = None                           # an EliminationTrace, for the animated row reduction
    figures: list[str] = field(default_factory=list)    # hints for the page: "heatmap", "transform", "eigenplane", "phase", "series", ...

    def eq(self, latex: str) -> "OpResult":
        self.equations.append(latex)
        return self

    def step(self, description: str, latex: str = "") -> "OpResult":
        self.steps.append((description, latex))
        return self

    def note(self, text: str) -> "OpResult":
        if text not in self.notes:
            self.notes.append(text)
        return self


@dataclass(frozen=True)
class Operation:
    key: str
    label: str
    category: str
    description: str
    run: Callable[..., OpResult]
    arity: int = 1                              # 0: no matrix (parameters only), 1: A, 2: A and B
    optional_b: bool = False                    # B may be left out (the operation has a default)
    second_label: str = "B"
    square_only: bool = False
    params: tuple[OpParam, ...] = ()
    keywords: tuple[str, ...] = ()


CATEGORIES: tuple[str, ...] = ("Basics", "Linear systems", "Eigen & decompositions", "Matrix functions & applications",
                               "Calculus with matrices", "Linear differential equations")

OPERATIONS: dict[str, Operation] = {}


def operation(key: str, label: str, category: str, description: str, *, arity: int = 1, optional_b: bool = False,
              second_label: str = "B", square_only: bool = False, params: tuple[OpParam, ...] = (),
              keywords: tuple[str, ...] = ()) -> Callable[[Callable[..., OpResult]], Callable[..., OpResult]]:
    """Register `fn(a, b, p) -> OpResult` as a workbench operation. `a`, `b` are SymPy matrices (b is None when not given),
    `p` is a dict of the declared parameters."""
    if category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}")

    def wrap(fn: Callable[..., OpResult]) -> Callable[..., OpResult]:
        if key in OPERATIONS:
            raise ValueError(f"operation {key!r} registered twice")
        OPERATIONS[key] = Operation(key, label, category, description, fn, arity, optional_b, second_label, square_only, params, keywords)
        return fn
    return wrap


def by_category() -> list[tuple[str, list[Operation]]]:
    return [(c, [o for o in OPERATIONS.values() if o.category == c]) for c in CATEGORIES if any(o.category == c for o in OPERATIONS.values())]


def coerce_params(op: Operation, supplied: dict[str, Any] | None) -> dict[str, Any]:
    """The declared parameters with defaults filled in and values converted/validated."""
    supplied = supplied or {}
    out: dict[str, Any] = {}
    for p in op.params:
        v = supplied.get(p.name, p.default)
        try:
            if p.kind == "int":
                v = int(v)
            elif p.kind == "float":
                v = float(v)
            elif p.kind == "bool":
                v = bool(v)
            else:
                v = str(v)
        except (TypeError, ValueError):
            raise MatrixOpError(f"{p.label}: '{v}' is not a valid {p.kind}.") from None
        if p.kind in ("int", "float"):
            if p.minimum is not None and v < p.minimum:
                raise MatrixOpError(f"{p.label} must be at least {p.minimum:g}.")
            if p.maximum is not None and v > p.maximum:
                raise MatrixOpError(f"{p.label} must be at most {p.maximum:g}.")
        if p.kind == "choice" and p.choices and v not in p.choices:
            raise MatrixOpError(f"{p.label}: choose one of {', '.join(p.choices)}.")
        out[p.name] = v
    return out


def run_operation(key: str, a: sp.Matrix | None, b: sp.Matrix | None = None, params: dict[str, Any] | None = None,
                  symbols: Sequence[str] = ()) -> OpResult:
    """Run a registered operation. Every failure the user can act on is a MatrixOpError with a readable message. `symbols` are the
    parameter names declared for the matrices (text parameters such as a scalar k may use them); the operation reads them from
    p["_symbols"]."""
    if key not in OPERATIONS:
        raise MatrixOpError(f"Unknown operation '{key}'.")
    op = OPERATIONS[key]
    if op.arity >= 1 and a is None:
        raise MatrixOpError("This operation needs the matrix A.")
    if op.arity == 2 and b is None and not op.optional_b:
        raise MatrixOpError(f"This operation needs a second matrix ({op.second_label}).")
    if op.square_only and a is not None and a.rows != a.cols:
        raise MatrixOpError(f"{op.label} needs a square matrix, but A is {a.rows} × {a.cols}.")
    p = coerce_params(op, params)
    p["_symbols"] = list(symbols)
    try:
        # a ceiling on the whole operation (individual exact steps have shorter limits and fall back to numeric ones): whatever
        # happens inside, the page gets an answer or a message, never a frozen screen
        return run_with_timeout(lambda: op.run(a, b, p), timeout=OPERATION_TIMEOUT, label=op.label)
    except (MatrixOpError, MatrixInputError):
        raise
    except ComputationTimeoutError as exc:
        raise MatrixOpError(f"That took too long ({exc}). Try a smaller matrix, numeric entries, or raise the time limit in Advanced settings.") from None
    except ComputationBusyError as exc:
        raise MatrixOpError(str(exc)) from None
    except (np.linalg.LinAlgError, ZeroDivisionError, sp.SympifyError, sp.matrices.exceptions.MatrixError) as exc:
        raise MatrixOpError(f"The computation failed: {exc}") from None
    except (ValueError, TypeError, NotImplementedError, OverflowError) as exc:
        raise MatrixOpError(f"The computation could not be completed ({type(exc).__name__}: {exc}).") from None


# ------------------------------------------------------------------------------------------ small helpers used by every operation

def L(m: sp.MatrixBase, **kw: Any) -> str:
    return latex_matrix(m, **kw)


def as_matrix(x: Any) -> sp.Matrix:
    return x if isinstance(x, sp.MatrixBase) else sp.Matrix([[x]])


def need_same_shape(a: sp.Matrix, b: sp.Matrix, what: str) -> None:
    if a.shape != b.shape:
        raise MatrixOpError(f"{what} needs matrices of the same size, but A is {a.rows} × {a.cols} and B is {b.rows} × {b.cols}.")


def need_numbers(m: sp.Matrix, what: str) -> None:
    free = free_parameters(m)
    if free:
        raise MatrixOpError(f"{what} needs numbers: give the parameter(s) {', '.join(map(str, free))} values (the 'Parameter values' panel).")


def _num(m: sp.Matrix, point: dict[sp.Symbol, Any]) -> np.ndarray:
    return np.array(m.subs(point).evalf(), dtype=complex)


def residual(lhs: Any, rhs: Any) -> tuple[float, dict[sp.Symbol, Any]]:
    """Largest entry-wise |lhs - rhs| (relative to the size of the entries, at least 1), evaluated at a generic point if the
    matrices contain parameters. Returns (nan, point) if the entries cannot be evaluated."""
    l, r = as_matrix(lhs), as_matrix(rhs)
    free = sorted(set(free_parameters(l)) | set(free_parameters(r)), key=str)
    point = generic_point(free) if free else {}
    try:
        al, ar = _num(l, point), _num(r, point)
    except (TypeError, ValueError):
        return float("nan"), point
    if al.shape != ar.shape:
        return float("inf"), point
    scale = max(1.0, float(np.max(np.abs(al))) if al.size else 1.0, float(np.max(np.abs(ar))) if ar.size else 1.0)
    return float(np.max(np.abs(al - ar)) / scale) if al.size else 0.0, point


def check_equal(checks: CheckList, label: str, lhs: Any, rhs: Any, *, tol: float = 1e-9) -> bool:
    """Add a check that lhs == rhs (matrices or scalars): proved exactly if possible, else compared numerically."""
    l, r = as_matrix(lhs), as_matrix(rhs)
    if l.shape != r.shape:
        return checks.add(label, False, f"the shapes differ ({l.rows}×{l.cols} vs {r.rows}×{r.cols})")
    if is_exact(l) and is_exact(r) and max(l.shape) <= MAX_EXACT_DIM:
        try:
            diff = run_with_timeout(lambda: (l - r).applyfunc(sp.simplify), timeout=3.0, label="identity check")
            if diff.is_zero_matrix:
                return checks.add(label, True, "exactly equal (the difference simplifies to zero)")
        except ComputationTimeoutError:
            pass
        except ComputationBusyError:
            pass
    res, point = residual(l, r)
    if res != res:                                           # nan
        return checks.add(label, False, "could not be evaluated numerically")
    where = f" at {', '.join(f'{k} = {sp.sstr(v)}' for k, v in point.items())}" if point else ""
    ok = res <= tol
    return checks.add(label, ok, (f"equal to numerical precision{where}: largest relative difference {res:.1e}" if ok
                                  else f"DIFFER{where}: largest relative difference {res:.1e}"))


def check_true(checks: CheckList, label: str, condition: bool, detail_ok: str, detail_bad: str) -> bool:
    return checks.add(label, bool(condition), detail_ok if condition else detail_bad)


def numeric_or_none(e: Any) -> complex | None:
    try:
        return complex(sp.N(e))
    except (TypeError, ValueError):
        return None


def timed(fn: Callable[[], Any], label: str, timeout: float = 6.0) -> Any:
    """Run `fn` with a time limit. Raises ComputationTimeoutError (caught by run_operation) on timeout."""
    return run_with_timeout(fn, timeout=timeout, label=label)


def try_timed(fn: Callable[[], Any], label: str, timeout: float = 6.0) -> tuple[Any, bool]:
    """(value, True) on success; (None, False) if it timed out (so the caller can fall back to a numeric method)."""
    try:
        return run_with_timeout(fn, timeout=timeout, label=label), True
    except (ComputationTimeoutError, ComputationBusyError):
        return None, False


def tidy(m: sp.Matrix) -> sp.Matrix:
    """Simplify the entries of a small exact matrix (with a time limit); leave a large or float matrix as it is."""
    if not is_exact(m) or max(m.shape) > 4:
        return m.applyfunc(sp.expand) if free_parameters(m) and is_exact(m) else m
    out, ok = try_timed(lambda: m.applyfunc(sp.simplify), "simplify", 3.0)
    return out if ok else m
