"""
Matrix workbench, part 10: MATRIX EXPRESSIONS -- Streamlit-free.

Type an expression over the named matrices -- `A*B - 2*C^T`, `inv(A)*b`, `A^3 + Id`, `det(A*B)`, `kron(A, B)` -- and get the value
with every intermediate result shown (the matrix-to-matrix calculations written out).

SAFE. The text is parsed into a Python syntax tree and walked by hand: only names, numbers, + - * / ^ (and @ for the matrix
product), and the functions below are accepted -- never `eval`.

  names        the matrices defined in the workbench, plus any declared parameter (a scalar symbol);
  operators    A + B, A - B, A*B (matrix product; a number or parameter on one side scales), A/k (k a scalar), A^n (integer n, negative n
               = inverse power), A^T (transpose), A^H (conjugate transpose), A^-1 (inverse), -A;
  functions    inv, T, H, det, tr, rank, exp, kron, had (Hadamard), norm (Frobenius) -- and sin, cos, sqrt, ... of NUMBERS only;
  Id           the identity, sized from the matrix it is combined with (A + 2*Id).

VERIFIED TWICE. The expression is evaluated exactly with SymPy and again, independently, with NumPy (numeric matrices only); the two
must agree, and the result says by how much. Shape errors name the operands and their sizes ("A is 2×3 and B is 2×3: columns of A
must equal rows of B").
"""
import ast
from collections.abc import Callable
from typing import Any

import numpy as np
import sympy as sp
from scipy import linalg as sla

from math_rep.modules.matrix_core import MAX_DIM, free_parameters, from_numpy, is_exact, latex_matrix, latex_scalar, to_numpy
from math_rep.modules.matrix_framework import MatrixOpError, OpResult, check_equal, tidy

MAX_EXPR_CHARS = 300
_SCALAR_FUNCS: dict[str, Callable] = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs}
_MATRIX_FUNCS = {"inv": 1, "T": 1, "H": 1, "det": 1, "tr": 1, "rank": 1, "exp": 1, "kron": 2, "had": 2, "norm": 1}
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div,
            ast.Pow, ast.USub, ast.UAdd, ast.MatMult)


class _Identity:
    """k times the identity, before it knows its size (so 2*Id + A works: the size comes from A)."""

    def __init__(self, k: Any = 1):
        self.k = k


def _shape_text(v: Any) -> str:
    return f"{v.rows}×{v.cols}" if isinstance(v, sp.MatrixBase) else "a number"


def _describe(node: ast.AST) -> str:
    return ast.unparse(node)


class _Ring:
    """The operations an expression uses, written once per number system so the same tree can be evaluated exactly and numerically."""
    name = "abstract"

    def add(self, a, b): raise NotImplementedError
    def mul(self, a, b): raise NotImplementedError
    def scale(self, k, a): raise NotImplementedError
    def power(self, a, n): raise NotImplementedError
    def inv(self, a): raise NotImplementedError
    def transpose(self, a): raise NotImplementedError
    def adjoint(self, a): raise NotImplementedError
    def det(self, a): raise NotImplementedError
    def trace(self, a): raise NotImplementedError
    def rank(self, a): raise NotImplementedError
    def expm(self, a): raise NotImplementedError
    def kron(self, a, b): raise NotImplementedError
    def hadamard(self, a, b): raise NotImplementedError
    def norm(self, a): raise NotImplementedError
    def identity(self, n): raise NotImplementedError


class _SymRing(_Ring):
    name = "exact (SymPy)"

    def add(self, a, b): return a + b
    def mul(self, a, b): return a * b
    def scale(self, k, a): return k * a
    def power(self, a, n): return a ** n
    def inv(self, a): return a.inv()
    def transpose(self, a): return a.T
    def adjoint(self, a): return a.H
    def det(self, a): return a.det()
    def trace(self, a): return a.trace()
    def rank(self, a): return sp.Integer(a.rank())
    def expm(self, a): return a.exp()
    def kron(self, a, b): return sp.Matrix(sp.kronecker_product(a, b))
    def hadamard(self, a, b): return sp.Matrix(a.rows, a.cols, lambda i, j: a[i, j] * b[i, j])
    def norm(self, a): return sp.sqrt(sum(sp.Abs(e) ** 2 for e in a))
    def identity(self, n): return sp.eye(n)


class _NumRing(_Ring):
    name = "numeric (NumPy)"

    def add(self, a, b): return a + b
    def mul(self, a, b): return a @ b
    def scale(self, k, a): return k * a
    def power(self, a, n): return np.linalg.matrix_power(a, n)
    def inv(self, a): return np.linalg.inv(a)
    def transpose(self, a): return a.T
    def adjoint(self, a): return a.conj().T
    def det(self, a): return np.linalg.det(a)
    def trace(self, a): return np.trace(a)
    def rank(self, a): return np.linalg.matrix_rank(a)
    def expm(self, a): return sla.expm(a)
    def kron(self, a, b): return np.kron(a, b)
    def hadamard(self, a, b): return a * b
    def norm(self, a): return np.linalg.norm(a)
    def identity(self, n): return np.eye(n)


class _Evaluator:
    def __init__(self, env: dict[str, Any], scalars: dict[str, Any], ring: _Ring):
        self.env, self.scalars, self.ring = env, scalars, ring
        self.steps: list[tuple[str, Any]] = []

    # ---- helpers ---------------------------------------------------------------------------------------------------
    def is_mat(self, v: Any) -> bool:
        return isinstance(v, (sp.MatrixBase, np.ndarray))

    def shape(self, v: Any) -> tuple[int, int]:
        return (v.rows, v.cols) if isinstance(v, sp.MatrixBase) else (v.shape[0], v.shape[1])

    def resolve_identity(self, a: Any, b: Any) -> tuple[Any, Any]:
        """Give an unsized k·Id the size of the matrix it is combined with."""
        if isinstance(a, _Identity) and self.is_mat(b):
            a = self.ring.scale(a.k, self.ring.identity(self.shape(b)[0]))
        if isinstance(b, _Identity) and self.is_mat(a):
            b = self.ring.scale(b.k, self.ring.identity(self.shape(a)[0]))
        return a, b

    def record(self, node: ast.AST, value: Any) -> Any:
        if isinstance(node, (ast.BinOp, ast.Call, ast.UnaryOp)):
            self.steps.append((_describe(node), value))
        return value

    # ---- the walk --------------------------------------------------------------------------------------------------
    def eval(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return self.eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise MatrixOpError("Only plain numbers are allowed in an expression.")
            return sp.Rational(str(node.value)) if self.ring.name.startswith("exact") else float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "Id":
                return _Identity(sp.Integer(1) if self.ring.name.startswith("exact") else 1.0)
            if node.id in self.env:
                return self.env[node.id]
            if node.id in self.scalars:
                return self.scalars[node.id]
            names = ", ".join(sorted(self.env)) or "(none defined)"
            raise MatrixOpError(f"Unknown name '{node.id}'. Matrices available: {names}; also Id and the declared parameters {', '.join(sorted(self.scalars)) or '(none)'}.")
        if isinstance(node, ast.UnaryOp):
            v = self.eval(node.operand)
            if isinstance(node.op, ast.USub):
                if isinstance(v, _Identity):
                    return _Identity(-v.k)
                return self.record(node, self.ring.scale(-1 if self.ring.name.startswith("exact") else -1.0, v) if self.is_mat(v) else -v)
            return v
        if isinstance(node, ast.BinOp):
            return self.binop(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        raise MatrixOpError(f"Unsupported syntax: {type(node).__name__}.")

    def binop(self, node: ast.BinOp) -> Any:
        op = node.op
        text = _describe(node)
        if isinstance(op, ast.Pow):
            return self.power(node)
        left, right = self.eval(node.left), self.eval(node.right)
        if isinstance(op, (ast.Mult, ast.Div)):                      # a number times Id is still an unsized identity
            if isinstance(left, _Identity) and not self.is_mat(right) and not isinstance(right, _Identity):
                return _Identity(left.k * right if isinstance(op, ast.Mult) else left.k / right)
            if isinstance(right, _Identity) and isinstance(op, ast.Mult) and not self.is_mat(left) and not isinstance(left, _Identity):
                return _Identity(right.k * left)
        left, right = self.resolve_identity(left, right)
        if isinstance(left, _Identity) or isinstance(right, _Identity):
            raise MatrixOpError("Id needs a matrix to size itself from, e.g. A + 2*Id.")
        lm, rm = self.is_mat(left), self.is_mat(right)
        if isinstance(op, (ast.Add, ast.Sub)):
            if lm != rm:
                raise MatrixOpError(f"'{text}' adds a number to a matrix. Use Id for a multiple of the identity (for example A + 2*Id).")
            if lm:
                if self.shape(left) != self.shape(right):
                    raise MatrixOpError(f"'{text}': {_describe(node.left)} is {self._st(left)} and {_describe(node.right)} is {self._st(right)}; they must be the same size to be added.")
                return self.record(node, self.ring.add(left, right if isinstance(op, ast.Add) else self.ring.scale(-1 if self.ring.name.startswith("exact") else -1.0, right)))
            return self.record(node, left + right if isinstance(op, ast.Add) else left - right)
        if isinstance(op, (ast.Mult, ast.MatMult)):
            if lm and rm:
                if self.shape(left)[1] != self.shape(right)[0]:
                    raise MatrixOpError(f"'{text}': {_describe(node.left)} is {self._st(left)} and {_describe(node.right)} is {self._st(right)}; the columns of the left ({self.shape(left)[1]}) must equal the rows of the right ({self.shape(right)[0]}).")
                return self.record(node, self.ring.mul(left, right))
            if lm or rm:
                return self.record(node, self.ring.scale(right, left) if lm else self.ring.scale(left, right))
            return self.record(node, left * right)
        if isinstance(op, ast.Div):
            if rm:
                raise MatrixOpError(f"'{text}' divides by a matrix. Use inv(B) instead: A*inv(B) or inv(B)*A (the order matters).")
            return self.record(node, self.ring.scale(1 / right, left) if lm else left / right)
        raise MatrixOpError("Unsupported operator.")

    def _st(self, v: Any) -> str:
        r, c = self.shape(v)
        return f"{r}×{c}"

    def power(self, node: ast.BinOp) -> Any:
        base = self.eval(node.left)
        exp_node = node.right
        text = _describe(node)
        if isinstance(exp_node, ast.Name) and exp_node.id in ("T", "H"):
            if not self.is_mat(base):
                raise MatrixOpError(f"'{text}': only a matrix can be transposed.")
            return self.record(node, self.ring.transpose(base) if exp_node.id == "T" else self.ring.adjoint(base))
        exponent = self.eval(exp_node)
        if self.is_mat(exponent) or isinstance(exponent, _Identity):
            raise MatrixOpError(f"'{text}': the exponent must be a number (use exp(A) for an exponential).")
        if self.is_mat(base):
            r, c = self.shape(base)
            if r != c:
                raise MatrixOpError(f"'{text}': {_describe(node.left)} is {r}×{c}; only a square matrix has powers.")
            try:
                n = int(exponent)
                if n != exponent:
                    raise ValueError
            except (TypeError, ValueError):
                raise MatrixOpError(f"'{text}': matrix powers must be integers (for example A^3 or A^-1).") from None
            if abs(n) > 30:
                raise MatrixOpError("Matrix powers are limited to |n| ≤ 30.")
            try:
                return self.record(node, self.ring.power(base, n))
            except (ValueError, np.linalg.LinAlgError, sp.matrices.exceptions.NonInvertibleMatrixError):
                raise MatrixOpError(f"'{text}': {_describe(node.left)} is singular, so it has no negative power.") from None
        return self.record(node, base ** exponent)

    def call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise MatrixOpError("Unsupported function call.")
        name = node.func.id
        args = [self.eval(a) for a in node.args]
        text = _describe(node)
        if name in _MATRIX_FUNCS:
            if len(args) != _MATRIX_FUNCS[name]:
                raise MatrixOpError(f"{name} takes {_MATRIX_FUNCS[name]} argument(s).")
            if name == "exp" and not self.is_mat(args[0]):
                return self.record(node, sp.exp(args[0]) if self.ring.name.startswith("exact") else float(np.exp(args[0])))
            if not all(self.is_mat(a) for a in args):
                raise MatrixOpError(f"'{text}': {name} needs matrix argument(s).")
            a = args[0]
            square = {"inv", "det", "tr", "exp"}
            if name in square and self.shape(a)[0] != self.shape(a)[1]:
                raise MatrixOpError(f"'{text}': {name} needs a square matrix, but {_describe(node.args[0])} is {self._st(a)}.")
            if name == "had" and self.shape(args[0]) != self.shape(args[1]):
                raise MatrixOpError(f"'{text}': Hadamard product needs equal sizes ({self._st(args[0])} vs {self._st(args[1])}).")
            if name == "kron" and (self.shape(args[0])[0] * self.shape(args[1])[0] > MAX_DIM or self.shape(args[0])[1] * self.shape(args[1])[1] > MAX_DIM):
                raise MatrixOpError(f"'{text}' would be larger than {MAX_DIM}×{MAX_DIM}.")
            try:
                value = {"inv": lambda: self.ring.inv(a), "T": lambda: self.ring.transpose(a), "H": lambda: self.ring.adjoint(a), "det": lambda: self.ring.det(a),
                         "tr": lambda: self.ring.trace(a), "rank": lambda: self.ring.rank(a), "exp": lambda: self.ring.expm(a),
                         "kron": lambda: self.ring.kron(args[0], args[1]), "had": lambda: self.ring.hadamard(args[0], args[1]), "norm": lambda: self.ring.norm(a)}[name]()
            except (ValueError, np.linalg.LinAlgError, sp.matrices.exceptions.NonInvertibleMatrixError):
                raise MatrixOpError(f"'{text}': the matrix is singular, so it has no inverse.") from None
            return self.record(node, value)
        if name in _SCALAR_FUNCS and len(args) == 1 and not self.is_mat(args[0]) and not isinstance(args[0], _Identity):
            value = _SCALAR_FUNCS[name](args[0]) if self.ring.name.startswith("exact") else complex(sp.N(_SCALAR_FUNCS[name](sp.sympify(args[0]))))
            return self.record(node, value)
        raise MatrixOpError(f"'{name}' is not available (or was given a matrix). Functions: {', '.join(sorted(_MATRIX_FUNCS))}; sin, cos, tan, exp, log, sqrt, abs of numbers.")


def parse_expression(text: str) -> ast.Expression:
    if not isinstance(text, str) or not text.strip():
        raise MatrixOpError("The expression is empty.")
    if len(text) > MAX_EXPR_CHARS:
        raise MatrixOpError(f"The expression is longer than {MAX_EXPR_CHARS} characters.")
    try:
        # '^' means power here (as in a textbook), not Python's XOR: XOR binds looser than * and +, which would read A^-1*b as A^(-1*b)
        tree = ast.parse(text.strip().replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise MatrixOpError(f"Could not read '{text}' ({exc.msg}). Write products explicitly (2*A, not 2A) and use ^T for the transpose.") from None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise MatrixOpError(f"'{text}' uses something that is not allowed ({type(node).__name__}); only names, numbers, + - * / ^ and the listed functions.")
        if isinstance(node, ast.Constant) and (isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
            raise MatrixOpError("Only plain numbers are allowed in an expression.")
    return tree


def names_used(text: str) -> list[str]:
    """The names an expression mentions, in order of first appearance (functions and Id excluded)."""
    try:
        tree = parse_expression(text)
    except MatrixOpError:
        return []
    funcs = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    out: list[str] = []
    # ast.walk is breadth-first; sort by position so the names come out in the order they are written
    for n in sorted((n for n in ast.walk(tree) if isinstance(n, ast.Name)), key=lambda n: (n.lineno, n.col_offset)):
        if n.id not in funcs and n.id not in ("Id", "T", "H") and n.id not in out:
            out.append(n.id)
    return out


def _value_latex(v: Any) -> str:
    return latex_matrix(v) if isinstance(v, sp.MatrixBase) else latex_scalar(v)


def evaluate_expression(text: str, env: dict[str, sp.Matrix], symbols: list[str] | None = None) -> OpResult:
    """Evaluate a matrix expression exactly, with every intermediate step, cross-checked numerically."""
    tree = parse_expression(text)
    scalars = {s: sp.Symbol(s) for s in (symbols or [])}
    ev = _Evaluator(env, scalars, _SymRing())
    try:
        value = ev.eval(tree)
    except (ValueError, TypeError, ZeroDivisionError, sp.SympifyError) as exc:
        raise MatrixOpError(f"Could not evaluate '{text}': {exc}") from None
    if isinstance(value, _Identity):
        raise MatrixOpError("Id needs a matrix to size itself from.")
    if isinstance(value, sp.MatrixBase):
        value = tidy(value)
    res = OpResult(text.strip(), primary=value if isinstance(value, sp.MatrixBase) else None)
    res.outputs["value"] = value
    res.exact = all(is_exact(m) for m in env.values()) if env else True
    shown = sorted({n for n in names_used(text) if n in env})
    res.eq(" ".join([rf"\text{{{text.strip()}}}", "="]) + " " + _value_latex(value))
    for src, val in ev.steps:
        res.step(src, rf"{_value_latex(val)}")
    if shown:
        res.step("The matrices used", r",\quad ".join(rf"{n} = {latex_matrix(env[n])}" for n in shown if env[n].rows * env[n].cols <= 36))
    # independent numeric evaluation
    used = [n for n in names_used(text) if n in env]
    numbers = all(not free_parameters(env[n]) for n in used) and not any(s in names_used(text) for s in (symbols or []))
    if numbers and not isinstance(value, _Identity):
        try:
            nenv = {n: to_numpy(env[n]) for n in used}
            nev = _Evaluator(nenv, {}, _NumRing())
            nval = nev.eval(tree)
            if isinstance(value, sp.MatrixBase):
                check_equal(res.checks, "agrees with an independent NumPy evaluation", value, from_numpy(np.asarray(nval)), tol=1e-8)
            else:
                a, b = complex(sp.N(value)), complex(np.asarray(nval).reshape(-1)[0]) if np.ndim(nval) else complex(nval)
                res.checks.add("agrees with an independent NumPy evaluation", abs(a - b) <= 1e-8 * max(1.0, abs(a)), f"{a:.8g} vs {b:.8g}")
        except (MatrixOpError, np.linalg.LinAlgError, ValueError, TypeError) as exc:
            res.checks.add("independent NumPy evaluation", False, f"could not be repeated numerically: {exc}")
    return res
