"""
Matrix workbench, part 1: getting a matrix IN and OUT -- Streamlit-free.

WHAT THIS MODULE OWNS
  * the cell grid -> SymPy matrix conversion (`grid_to_matrix`): every cell is a typed expression, read by the same safe parser the
    quantum modes use (numbers, fractions, pi, sqrt(...), I, and any parameter names the caller declares), never Python's eval;
  * paste formats (`parse_matrix_text`): Python/NumPy nested lists, MATLAB `[1 2; 3 4]`, LaTeX `bmatrix` bodies, and plain
    comma / tab / space separated rows (so a block copied from a spreadsheet or a textbook works);
  * a library of named matrices (`LIBRARY`): identity, rotations, shears, Hilbert, Vandermonde, graph Laplacians, a Markov chain,
    Pauli, DFT, a companion matrix, a seeded random integer matrix ...;
  * `latex_matrix`: one place that decides how a matrix is typeset (SQUARE brackets, an optional augmentation bar, floats cut to a
    readable number of digits), so every result in the workbench looks the same;
  * `to_numpy` and the size policy (`is_exact`, `exact_feasible`): when a computation should be exact and when it must be numeric.

WHY DECIMALS BECOME FRACTIONS. A typed 0.1 is read as the exact fraction 1/10, not the binary float 0.1000000000000000055...: a
matrix you type should not silently turn into a floating-point matrix (whose eigenvalues then come out as 2.0000000000000004 and
whose rank test is a coin flip). A matrix is only treated as numeric if the entries are numeric by construction (e.g. exp(1.5)), and
`is_exact` says which case it is, so the pages can say "computed numerically" when that is what happened.

SIZE POLICY. Exact (symbolic) linear algebra is comfortable up to about 6 x 6; beyond that the exact answers are huge or never
arrive. The workbench keeps exact arithmetic up to MAX_EXACT_DIM, runs a NumPy/SciPy path above it, and always says which one ran.
"""
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy as sp

from math_rep.modules.quantum_common import ExpressionError, safe_expression

MAX_EXACT_DIM = 6            # rows or columns: above this, exact symbolic algorithms are not attempted
MAX_GRID_DIM = 12            # the cell editor's limit (bigger matrices come in by paste or file)
MAX_DIM = 60                 # the absolute limit for any matrix (paste, upload, library)
MAX_DEPTH = 8                # slices of a 3-way array
MAX_CELL_CHARS = 120

RESERVED_NAMES = frozenset({"I", "E", "pi", "e", "sin", "cos", "tan", "exp", "log", "ln", "sqrt", "Abs", "abs", "sinh", "cosh", "tanh"})


class MatrixInputError(ValueError):
    """The matrix text or grid cannot be read (the message says where and what to fix)."""


# ------------------------------------------------------------------------------------------ parameters (symbol names)

def parse_symbol_names(text: str) -> list[str]:
    """Parameter names from 'a, b, t' (commas or spaces). Each must be an identifier that is not a reserved constant/function."""
    names: list[str] = []
    for raw in re.split(r"[,\s;]+", text.strip()):
        if not raw:
            continue
        if not raw.isidentifier():
            raise MatrixInputError(f"'{raw}' is not a valid parameter name (use letters, digits and underscores, starting with a letter).")
        if raw in RESERVED_NAMES:
            raise MatrixInputError(f"'{raw}' is reserved (a constant or a function); choose another parameter name.")
        if raw not in names:
            names.append(raw)
    if len(names) > 8:
        raise MatrixInputError("At most 8 parameters are supported.")
    return names


# ------------------------------------------------------------------------------------------ cells -> matrix

def _exact_floats(expr: sp.Expr) -> sp.Expr:
    """Replace literal decimals by the exact fractions they were typed as (0.1 -> 1/10)."""
    floats = [f for f in expr.atoms(sp.Float)]
    if not floats:
        return expr
    repl: dict[sp.Basic, sp.Basic] = {}
    for f in floats:
        try:
            repl[f] = sp.Rational(str(f))
        except (ValueError, TypeError):
            continue
    return expr.xreplace(repl)


def parse_cell(text: str, symbols: Sequence[str] = (), *, exact_decimals: bool = True) -> sp.Expr:
    """One cell. An empty cell is 0. Raises MatrixInputError naming the problem."""
    cell = "" if text is None else str(text).strip()
    if cell == "" or cell.lower() == "nan":
        return sp.Integer(0)
    if len(cell) > MAX_CELL_CHARS:
        raise MatrixInputError(f"A cell is longer than {MAX_CELL_CHARS} characters.")
    try:
        expr = safe_expression(cell, list(symbols))
    except ExpressionError as exc:
        raise MatrixInputError(str(exc)) from None
    if not isinstance(expr, sp.Expr):
        raise MatrixInputError(f"'{cell}' is not a number or an expression.")
    return _exact_floats(expr) if exact_decimals else expr


def grid_to_matrix(cells: Sequence[Sequence[Any]], symbols: Sequence[str] = ()) -> sp.Matrix:
    """A rectangular grid of cell texts as a SymPy matrix. The error names the cell that cannot be read."""
    if not cells or not cells[0]:
        raise MatrixInputError("The matrix is empty.")
    n_rows, n_cols = len(cells), len(cells[0])
    if n_rows > MAX_DIM or n_cols > MAX_DIM:
        raise MatrixInputError(f"Matrices larger than {MAX_DIM} x {MAX_DIM} are not supported.")
    rows: list[list[sp.Expr]] = []
    for i, row in enumerate(cells):
        if len(row) != n_cols:
            raise MatrixInputError(f"Row {i + 1} has {len(row)} entries but row 1 has {n_cols}.")
        out_row = []
        for j, cell in enumerate(row):
            try:
                out_row.append(parse_cell(cell, symbols))
            except MatrixInputError as exc:
                raise MatrixInputError(f"Entry ({i + 1}, {j + 1}): {exc}") from None
        rows.append(out_row)
    return sp.Matrix(rows)


def stack_to_matrices(slices: Sequence[Sequence[Sequence[Any]]], symbols: Sequence[str] = ()) -> list[sp.Matrix]:
    """The depth slices of a 3-way array, each a matrix of the same shape."""
    if not slices:
        raise MatrixInputError("The array has no slices.")
    if len(slices) > MAX_DEPTH:
        raise MatrixInputError(f"At most {MAX_DEPTH} slices are supported.")
    mats = []
    for k, s in enumerate(slices):
        try:
            mats.append(grid_to_matrix(s, symbols))
        except MatrixInputError as exc:
            raise MatrixInputError(f"Slice {k + 1}: {exc}") from None
    if len({m.shape for m in mats}) != 1:
        raise MatrixInputError("All slices of a 3-way array must have the same number of rows and columns.")
    return mats


def matrix_to_cells(m: sp.Matrix) -> list[list[str]]:
    """The inverse of grid_to_matrix: text that grid_to_matrix reads back to the same matrix."""
    return [[sp.sstr(m[i, j]) for j in range(m.cols)] for i in range(m.rows)]


def blank_cells(rows: int, cols: int, fill: str = "0") -> list[list[str]]:
    return [[fill for _ in range(cols)] for _ in range(rows)]


def resize_cells(cells: Sequence[Sequence[str]], rows: int, cols: int, fill: str = "0") -> list[list[str]]:
    """The same entries in a grid of the new size: kept where they still fit, `fill` elsewhere (so changing the size never
    throws away what was typed)."""
    out = blank_cells(rows, cols, fill)
    for i in range(min(rows, len(cells))):
        for j in range(min(cols, len(cells[i]))):
            out[i][j] = str(cells[i][j])
    return out


# ------------------------------------------------------------------------------------------ paste formats

def _split_top_level(text: str, seps: str) -> list[str]:
    """Split on any separator character that is not inside (), [] or {}."""
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if depth == 0 and ch in seps:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _latex_to_plain(s: str) -> str:
    """Just enough LaTeX to read a matrix body: \\frac, \\sqrt, \\pi, \\cdot, \\times, braces."""
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", " ").replace("\\!", "").replace("\\;", " ")
    s = re.sub(r"\\(sin|cos|tan|exp|log|ln|sinh|cosh|tanh)\b", r"\1", s)
    return s.replace("{", "(").replace("}", ")")


def _strip_outer(s: str) -> str:
    """Remove ONE pair of brackets that encloses the whole text, e.g. '[1, sqrt(2)]' -> '1, sqrt(2)'. (str.strip("[]()") would also eat the
    closing parenthesis of a final entry such as sqrt(2).)"""
    s = s.strip()
    pairs = {"[": "]", "(": ")"}
    if len(s) >= 2 and s[0] in pairs and s[-1] == pairs[s[0]]:
        depth = 0
        for i, ch in enumerate(s):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            if depth == 0 and i < len(s) - 1:
                return s                      # the opening bracket closes before the end: it does not enclose everything
        return s[1:-1].strip()
    return s


def parse_matrix_text(text: str) -> list[list[str]]:
    """Cell texts from pasted text. Understands, in this order:
         LaTeX      \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}   (also pmatrix, matrix, array; or just 1 & 2 \\\\ 3 & 4)
         nested     [[1, 2], [3, 4]]   or   ((1, 2), (3, 4))
         MATLAB     [1 2; 3 4]   or   [1, 2; 3, 4]
         rows       one row per line, cells separated by commas, tabs or spaces (a spreadsheet selection pasted as it is)
       Raises MatrixInputError when the rows are not all the same length."""
    raw = (text or "").strip()
    if not raw:
        raise MatrixInputError("Nothing to read: paste a matrix first.")
    if len(raw) > 20000:
        raise MatrixInputError("That text is too long to be a matrix (limit 20,000 characters).")

    rows: list[list[str]]
    if "\\\\" in raw or "&" in raw or "\\begin" in raw:
        body = re.sub(r"\\begin\{[a-zA-Z*]+\}(\{[^}]*\})?|\\end\{[a-zA-Z*]+\}", "", raw)
        body = _latex_to_plain(body)
        rows = [[c.strip() for c in _split_top_level(r, "&")] for r in re.split(r"\\\\", body) if r.strip()]
    elif raw.lstrip().startswith(("[[", "((", "[ [", "( (")):
        inner = raw.strip()[1:-1] if raw.strip()[-1] in "])" else raw.strip()[1:]
        rows = [[c.strip() for c in _split_top_level(_strip_outer(r), ",")]
                for r in _split_top_level(inner, ",") if _strip_outer(r)]
        if not rows:
            raise MatrixInputError("Could not find any rows in that nested list.")
    elif raw.startswith("[") and raw.endswith("]") and ("\n" not in raw or ";" in raw):
        inner = raw[1:-1]
        rows = []
        for r in _split_top_level(inner.replace("\n", ";"), ";"):
            r = r.strip()
            if not r:
                continue
            rows.append([c.strip() for c in (_split_top_level(r, ",") if "," in r else _split_top_level(r, " \t")) if c.strip()])
    else:
        rows = []
        for line in raw.splitlines():
            line = _strip_outer(line)
            if not line:
                continue
            cells: list[str]
            if "\t" in line:
                cells = line.split("\t")
            elif "," in line:
                cells = _split_top_level(line, ",")
            elif ";" in line and not line.endswith(";"):
                cells = _split_top_level(line, ";")
            else:
                cells = _split_top_level(line, " ")
            rows.append([c.strip() for c in cells if c.strip() != "" or "\t" in line])
    rows = [r for r in rows if r]
    if not rows:
        raise MatrixInputError("Could not find any entries in that text.")
    width = len(rows[0])
    for idx, row_cells in enumerate(rows):
        if len(row_cells) != width:
            raise MatrixInputError(f"Row {idx + 1} has {len(row_cells)} entries but row 1 has {width}. Every row needs the same number of entries.")
    if len(rows) > MAX_DIM or width > MAX_DIM:
        raise MatrixInputError(f"Matrices larger than {MAX_DIM} x {MAX_DIM} are not supported.")
    return rows


def parse_array_text(text: str) -> list[list[list[str]]]:
    """A 3-way array from pasted text: slices separated by a blank line or a line of dashes ('---'), or a triple-nested list
    [[[...]]] with the DEPTH index first."""
    raw = (text or "").strip()
    if not raw:
        raise MatrixInputError("Nothing to read: paste the slices first.")
    if raw.startswith("[[["):
        try:
            data = json.loads(raw)
        except ValueError:
            raise MatrixInputError("That nested list is not valid (check the brackets and commas).") from None
        if not isinstance(data, list) or not all(isinstance(s, list) and all(isinstance(r, list) for r in s) for s in data):
            raise MatrixInputError("Expected a list of slices, each a list of rows.")
        return [[[str(c) for c in r] for r in s] for s in data]
    chunks = [c for c in re.split(r"\n\s*\n|\n\s*-{3,}\s*\n", raw) if c.strip()]
    return [parse_matrix_text(c) for c in chunks]


def parse_csv_bytes(data: bytes) -> list[list[str]]:
    """A matrix from an uploaded CSV/TSV/TXT file (utf-8 or latin-1; a header row of non-numbers is skipped)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    rows = parse_matrix_text(text)
    first = rows[0]

    def numeric(c: str) -> bool:
        try:
            float(c)
            return True
        except ValueError:
            return False
    if len(rows) > 1 and not any(numeric(c) for c in first) and all(numeric(c) for c in rows[1]):
        rows = rows[1:]
    return rows


# ------------------------------------------------------------------------------------------ the saved form

@dataclass
class MatrixSpec:
    """A named matrix as the page stores it (JSON-friendly: names, cell texts, parameter names)."""
    name: str
    cells: list[list[str]]
    params: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps({"name": self.name, "cells": self.cells, "params": self.params})

    @staticmethod
    def from_json(text: str) -> "MatrixSpec":
        try:
            d = json.loads(text)
            return MatrixSpec(str(d["name"]), [[str(c) for c in r] for r in d["cells"]], [str(p) for p in d.get("params", [])])
        except (ValueError, KeyError, TypeError):
            raise MatrixInputError("That is not a saved matrix.") from None

    def matrix(self) -> sp.Matrix:
        return grid_to_matrix(self.cells, self.params)


# ------------------------------------------------------------------------------------------ exactness and conversion

def is_exact(m: sp.MatrixBase) -> bool:
    """True when no entry contains a floating-point number (so exact algorithms apply and results are not rounded)."""
    return not any(e.has(sp.Float) for e in m)


def free_parameters(m: sp.MatrixBase) -> list[sp.Symbol]:
    return sorted({s for e in m for s in e.free_symbols}, key=str)


_GENERIC = [sp.Rational(13, 7), sp.Rational(17, 11), sp.Rational(19, 13), sp.Rational(23, 5), sp.Rational(29, 17), sp.Rational(31, 19),
            sp.Rational(37, 23), sp.Rational(41, 29)]


def generic_point(symbols: Sequence[sp.Symbol]) -> dict[sp.Symbol, sp.Rational]:
    """A numeric value for each parameter, away from zero and from small integers: a 'generic' point, used to check an identity
    that holds for all parameter values (and to avoid dividing by an accidental zero)."""
    return {s: _GENERIC[i % len(_GENERIC)] for i, s in enumerate(symbols)}


def exact_feasible(m: sp.MatrixBase, limit: int = MAX_EXACT_DIM) -> bool:
    """Exact symbolic algorithms are worth attempting: small enough, and no floats."""
    return max(m.shape) <= limit and is_exact(m)


def to_numpy(m: sp.MatrixBase) -> np.ndarray:
    """The matrix as a float (or complex) NumPy array. Raises MatrixInputError if a parameter has no value."""
    free = free_parameters(m)
    if free:
        raise MatrixInputError(f"The matrix still contains the parameter(s) {', '.join(map(str, free))}: give them values first.")
    try:
        arr = np.array(m.evalf(), dtype=complex)
    except (TypeError, ValueError):
        raise MatrixInputError("Some entry could not be evaluated to a number.") from None
    if not np.all(np.isfinite(arr)):
        raise MatrixInputError("An entry is infinite or undefined (for example a division by zero).")
    return arr.real.copy() if np.all(np.abs(arr.imag) < 1e-300) else arr


def from_numpy(a: np.ndarray, digits: int = 15) -> sp.Matrix:
    """A SymPy matrix of floats from an array (complex allowed)."""
    arr = np.asarray(a)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return sp.Matrix(arr.shape[0], arr.shape[1],
                     lambda i, j: sp.Float(float(arr[i, j].real), digits) + (sp.I * sp.Float(float(arr[i, j].imag), digits)
                                                                          if np.iscomplexobj(arr) and arr[i, j].imag != 0 else 0))


def substitute(m: sp.Matrix, values: dict[str, float | sp.Expr]) -> sp.Matrix:
    """Give parameters values (exact if the value is exact)."""
    return m.subs({sp.Symbol(k): sp.Rational(str(v)) if isinstance(v, float) else v for k, v in values.items()})


def same_matrix(a: sp.Matrix, b: sp.Matrix, tol: float = 1e-9) -> bool:
    """Equal as matrices: exactly if both are exact, else to a relative tolerance."""
    if a.shape != b.shape:
        return False
    diff = (a - b).applyfunc(sp.simplify) if is_exact(a) and is_exact(b) else (a - b)
    if diff.is_zero_matrix:
        return True
    try:
        scale = max(1.0, float(max(abs(complex(sp.N(e))) for e in a)), float(max(abs(complex(sp.N(e))) for e in b)))
        return float(max(abs(complex(sp.N(e))) for e in diff)) <= tol * scale
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------------------------------ typesetting

def _entry_latex(e: sp.Expr, digits: int) -> str:
    if e.has(sp.Float):
        try:
            e = sp.N(e, digits)
        except (TypeError, ValueError):
            pass
        # 1.00000 -> 1, 0.250000 -> 0.25
        # (SymPy 1.14 compares Float(1.0) == 1 as False, so integrality is tested on the Python float)
        e = e.xreplace({f: sp.Integer(int(float(f))) for f in e.atoms(sp.Float) if abs(float(f)) < 1e15 and float(f).is_integer()})
    return sp.latex(e)


def latex_matrix(m: sp.MatrixBase, *, split_after: int | None = None, digits: int = 6, delim: str = "[") -> str:
    """LaTeX for a matrix with SQUARE brackets. `split_after=k` draws a vertical bar after column k (an augmented matrix [A | b]).
    Floats are cut to `digits` significant digits, with trailing zeros dropped."""
    if m.rows == 0 or m.cols == 0:
        return r"\left[\;\right]"
    left, right = ("[", "]") if delim == "[" else ("(", ")")
    if split_after is not None and 0 < split_after < m.cols:
        spec = "c" * split_after + "|" + "c" * (m.cols - split_after)
    else:
        spec = "c" * m.cols
    body = r" \\ ".join(" & ".join(_entry_latex(m[i, j], digits) for j in range(m.cols)) for i in range(m.rows))
    return rf"\left{left}\begin{{array}}{{{spec}}} {body} \end{{array}}\right{right}"


def latex_scalar(e: Any, digits: int = 6) -> str:
    return _entry_latex(sp.sympify(e), digits)


def latex_equation(parts: Sequence[str]) -> str:
    """Join already-typeset pieces (matrices and operators) into one display line."""
    return " ".join(parts)


# ------------------------------------------------------------------------------------------ the library of named matrices

@dataclass(frozen=True)
class LibParam:
    name: str
    label: str
    kind: str                 # "int" | "float" | "text" | "choice"
    default: Any
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class LibraryEntry:
    key: str
    label: str
    description: str
    params: tuple[LibParam, ...]
    build: Callable[..., sp.Matrix]


def _deg(deg: Any) -> sp.Expr:
    """An angle in degrees as an exact radian value where possible (30, 45, 60, 90 ... give exact sines and cosines)."""
    d = parse_cell(str(deg), [])            # the safe cell parser: library text fields are never handed to sympify/eval
    if d.free_symbols:
        raise MatrixInputError("The angle must be a number of degrees (for example 30, 45 or 22.5).")
    return sp.pi * d / 180


def _rotation2(deg: Any) -> sp.Matrix:
    a = _deg(deg)
    return sp.Matrix([[sp.cos(a), -sp.sin(a)], [sp.sin(a), sp.cos(a)]]).applyfunc(sp.simplify)


def _rotation3(axis: str, deg: Any) -> sp.Matrix:
    a = _deg(deg)
    c, s = sp.simplify(sp.cos(a)), sp.simplify(sp.sin(a))
    if axis == "x":
        return sp.Matrix([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return sp.Matrix([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _reflection2(deg: Any) -> sp.Matrix:
    a = 2 * _deg(deg)
    return sp.Matrix([[sp.cos(a), sp.sin(a)], [sp.sin(a), -sp.cos(a)]]).applyfunc(sp.simplify)


def _vandermonde(points: str) -> sp.Matrix:
    xs = [parse_cell(p) for p in re.split(r"[,\s;]+", points.strip()) if p]
    if not 2 <= len(xs) <= 10:
        raise MatrixInputError("Give between 2 and 10 points, separated by commas.")
    return sp.Matrix(len(xs), len(xs), lambda i, j: xs[i] ** j)


def _path_laplacian(n: int) -> sp.Matrix:
    m = sp.zeros(n)
    for i in range(n - 1):
        m[i, i + 1] = m[i + 1, i] = -1
    for i in range(n):
        m[i, i] = sum(-m[i, j] for j in range(n) if j != i)
    return m


def _cycle_laplacian(n: int) -> sp.Matrix:
    m = sp.zeros(n)
    for i in range(n):
        m[i, (i + 1) % n] -= 1
        m[(i + 1) % n, i] -= 1
    for i in range(n):
        m[i, i] = -sum(m[i, j] for j in range(n) if j != i)
    return m


def _ring_markov(n: int) -> sp.Matrix:
    """Random walk on a ring: stay with probability 1/2, step to each neighbour with 1/4 (rows sum to 1)."""
    m = sp.zeros(n)
    for i in range(n):
        m[i, i] += sp.Rational(1, 2)
        m[i, (i + 1) % n] += sp.Rational(1, 4)
        m[i, (i - 1) % n] += sp.Rational(1, 4)
    return m


def _dft(n: int) -> sp.Matrix:
    w = sp.exp(-2 * sp.pi * sp.I / n)
    return sp.Matrix(n, n, lambda j, k: sp.simplify(w ** (j * k))) / sp.sqrt(n)


def _companion(coeffs: str) -> sp.Matrix:
    """Companion matrix of a_n x^n + ... + a_0 from 'a_n, ..., a_0' (highest power first)."""
    cs = [parse_cell(c) for c in re.split(r"[,\s;]+", coeffs.strip()) if c]
    if not 3 <= len(cs) <= 9:
        raise MatrixInputError("Give 3 to 9 coefficients (degree 2 to 8), highest power first.")
    if cs[0] == 0:
        raise MatrixInputError("The leading coefficient must not be zero.")
    n = len(cs) - 1
    m = sp.zeros(n)
    for i in range(n - 1):
        m[i + 1, i] = 1
    for i in range(n):
        m[i, n - 1] = -cs[n - i] / cs[0]
    return m


def _random_int(rows: int, cols: int, low: int, high: int, seed: int) -> sp.Matrix:
    if low > high:
        raise MatrixInputError("The lowest value must not exceed the highest.")
    rng = np.random.default_rng(seed)
    return sp.Matrix(int(rows), int(cols), [int(v) for v in rng.integers(int(low), int(high) + 1, size=int(rows) * int(cols))])


def _diagonal(entries: str) -> sp.Matrix:
    es = [parse_cell(c) for c in re.split(r"[,\s;]+", entries.strip()) if c]
    if not es:
        raise MatrixInputError("Give the diagonal entries, separated by commas.")
    return sp.diag(*es)


_N = LibParam("n", "Size n", "int", 3, minimum=1, maximum=12)
_DEG = LibParam("deg", "Angle (degrees)", "text", "45")

LIBRARY: dict[str, LibraryEntry] = {e.key: e for e in (
    LibraryEntry("identity", "Identity", "ones on the diagonal, zeros elsewhere", (_N,), lambda n: sp.eye(int(n))),
    LibraryEntry("zeros", "Zero matrix", "all entries 0", (LibParam("rows", "Rows", "int", 3, minimum=1, maximum=12),
                                                             LibParam("cols", "Columns", "int", 3, minimum=1, maximum=12)),
                 lambda rows, cols: sp.zeros(int(rows), int(cols))),
    LibraryEntry("ones", "All ones", "every entry 1", (LibParam("rows", "Rows", "int", 3, minimum=1, maximum=12),
                                                         LibParam("cols", "Columns", "int", 3, minimum=1, maximum=12)),
                 lambda rows, cols: sp.ones(int(rows), int(cols))),
    LibraryEntry("diagonal", "Diagonal", "diagonal matrix from a list of entries", (LibParam("entries", "Diagonal entries", "text", "1, 2, 3"),), _diagonal),
    LibraryEntry("rotation2", "Rotation (2D)", "counter-clockwise rotation of the plane", (_DEG,), _rotation2),
    LibraryEntry("rotation3", "Rotation (3D)", "rotation about a coordinate axis",
                 (LibParam("axis", "Axis", "choice", "z", choices=("x", "y", "z")), _DEG), _rotation3),
    LibraryEntry("reflection2", "Reflection (2D)", "reflection across the line through the origin at the given angle", (_DEG,), _reflection2),
    LibraryEntry("shear2", "Shear (2D)", "[[1, k], [0, 1]]", (LibParam("k", "Shear factor k", "text", "1"),),
                 lambda k: sp.Matrix([[1, parse_cell(k)], [0, 1]])),
    LibraryEntry("hilbert", "Hilbert", "H[i][j] = 1/(i+j-1): famously ill-conditioned", (LibParam("n", "Size n", "int", 4, minimum=1, maximum=12),),
                 lambda n: sp.Matrix(int(n), int(n), lambda i, j: sp.Rational(1, i + j + 1))),
    LibraryEntry("vandermonde", "Vandermonde", "rows (1, x, x², ...) for the given points", (LibParam("points", "Points x", "text", "1, 2, 3"),), _vandermonde),
    LibraryEntry("pascal", "Pascal", "symmetric matrix of binomial coefficients", (LibParam("n", "Size n", "int", 4, minimum=1, maximum=12),),
                 lambda n: sp.Matrix(int(n), int(n), lambda i, j: sp.binomial(i + j, i))),
    LibraryEntry("path_laplacian", "Graph Laplacian (path)", "degree matrix minus adjacency of a path graph", (_N,), lambda n: _path_laplacian(int(n))),
    LibraryEntry("cycle_laplacian", "Graph Laplacian (cycle)", "degree matrix minus adjacency of a cycle graph", (LibParam("n", "Size n", "int", 4, minimum=3, maximum=12),),
                 lambda n: _cycle_laplacian(int(n))),
    LibraryEntry("ring_markov", "Markov chain (ring walk)", "row-stochastic: stay 1/2, step to each neighbour 1/4", (LibParam("n", "States n", "int", 4, minimum=3, maximum=12),),
                 lambda n: _ring_markov(int(n))),
    LibraryEntry("pauli", "Pauli matrix", "σx, σy or σz", (LibParam("which", "Which", "choice", "x", choices=("x", "y", "z")),),
                 lambda which: {"x": sp.Matrix([[0, 1], [1, 0]]), "y": sp.Matrix([[0, -sp.I], [sp.I, 0]]), "z": sp.Matrix([[1, 0], [0, -1]])}[which]),
    LibraryEntry("dft", "DFT (unitary)", "discrete Fourier transform matrix, normalised", (LibParam("n", "Size n", "int", 4, minimum=2, maximum=8),), lambda n: _dft(int(n))),
    LibraryEntry("companion", "Companion matrix", "of a polynomial: its eigenvalues are the roots", (LibParam("coeffs", "Coefficients (highest power first)", "text", "1, -6, 11, -6"),), _companion),
    LibraryEntry("random_int", "Random integers", "seeded, so the same seed gives the same matrix",
                 (LibParam("rows", "Rows", "int", 3, minimum=1, maximum=12), LibParam("cols", "Columns", "int", 3, minimum=1, maximum=12),
                  LibParam("low", "Lowest", "int", -5, minimum=-1000, maximum=1000), LibParam("high", "Highest", "int", 5, minimum=-1000, maximum=1000),
                  LibParam("seed", "Seed", "int", 1, minimum=0, maximum=10 ** 6)), _random_int),
)}


def build_library(key: str, **params: Any) -> sp.Matrix:
    """The named matrix with the given parameters (missing ones take their defaults)."""
    if key not in LIBRARY:
        raise MatrixInputError(f"Unknown library matrix '{key}'.")
    entry = LIBRARY[key]
    values = {p.name: params.get(p.name, p.default) for p in entry.params}
    try:
        m = entry.build(**values)
    except MatrixInputError:
        raise
    except (ValueError, TypeError, ZeroDivisionError, sp.SympifyError) as exc:
        raise MatrixInputError(f"Could not build {entry.label}: {exc}") from None
    if m.rows > MAX_DIM or m.cols > MAX_DIM:
        raise MatrixInputError(f"Matrices larger than {MAX_DIM} x {MAX_DIM} are not supported.")
    return m
