"""
Electromagnetism and fields, shared pieces -- Streamlit-free.

  * CONSTANTS (SI, CODATA through scipy): eps0, mu0, c, k = 1/(4 pi eps0), the elementary charge. Every EM module works in SI units; the page
    converts for display. The one place that does not is the 2-D boundary-value solver, which works per unit length along z and says so.
  * QUADRATURE that the checks rest on: Gauss-Legendre nodes, and a sphere rule (Gauss-Legendre in cos(theta) times the trapezoid rule in phi)
    that integrates every spherical harmonic up to a stated degree EXACTLY. A flux through a closed surface, an average over a sphere and the
    far-field power all use it, so "the numerical flux equals Q/eps0" is a statement about a quadrature that is itself verified.
  * NUMERICAL CALCULUS on a field given as a function of points: central-difference gradient, divergence, curl and Jacobian. They are the
    independent route to "div B = 0" and "curl E = 0" that does not share any code with the formula that produced the field.
  * TYPED INPUT: numbers, vectors and tables go through the app's guarded expression parser (never `eval` / `sympify` on raw text).
  * ENGINEERING FORMAT for display (1.2e-9 C -> '1.2 nC').

The checks of every EM tool use the CheckList of modules/quantum_common.py: a verdict AND the numbers behind it.
"""
import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import sympy as sp
from scipy import constants as sc

from math_rep.modules.quantum_common import CheckList, ExpressionError, safe_expression

EPS0 = float(sc.epsilon_0)
MU0 = float(sc.mu_0)
C0 = float(sc.c)
K_E = 1.0 / (4.0 * math.pi * EPS0)
E_CHARGE = float(sc.e)
M_ELECTRON = float(sc.m_e)
M_PROTON = float(sc.m_p)

Vec = Sequence[float] | np.ndarray        # a 3-vector given as a tuple, a list or an array

MAX_POINTS = 5000            # point charges / current-path vertices accepted from typed input

__all__ = ["Vec", "CheckList", "EMError", "EPS0", "MU0", "C0", "K_E", "E_CHARGE", "M_ELECTRON", "M_PROTON"]


class EMError(ValueError):
    """Bad input to an electromagnetism tool; the message says what to change."""


# ------------------------------------------------------------------------------------------ typed input

def parse_number(text: str | float | int, what: str = "value") -> float:
    """A real number from text such as 1e-9, 2*pi, 3/4 (guarded expression parser)."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        v = float(text)
    else:
        try:
            expr = safe_expression(str(text), [])
            z = complex(sp.N(expr))
        except (ExpressionError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise EMError(f"{what}: '{text}' is not a number ({exc}).") from None
        if abs(z.imag) > 1e-14 * max(1.0, abs(z.real)):
            raise EMError(f"{what}: '{text}' is not a real number.")
        v = z.real
    if not math.isfinite(v):
        raise EMError(f"{what}: '{text}' is not finite.")
    return float(v)


def split_tokens(text: str) -> list[str]:
    """Tokens separated by commas, semicolons or white space (a comma inside brackets is kept out: expressions here have none)."""
    return [t for t in text.replace(";", " ").replace(",", " ").split() if t]


def parse_vector(text: str | list | tuple | np.ndarray, what: str = "vector", n: int = 3) -> np.ndarray:
    """n real numbers from '1, 0, 2*pi' (or from a sequence)."""
    if isinstance(text, (list, tuple, np.ndarray)):
        toks: list = list(text)
    else:
        toks = split_tokens(str(text))
    if len(toks) != n:
        raise EMError(f"{what}: give {n} numbers separated by commas (got {len(toks)}).")
    return np.array([parse_number(t, what) for t in toks], dtype=float)


def parse_table(text: str, columns: int, what: str = "table", max_rows: int = MAX_POINTS) -> np.ndarray:
    """Rows of `columns` numbers, one row per line (a '#' starts a comment); returns an (n, columns) array."""
    rows = []
    for k, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = split_tokens(line)
        if len(toks) != columns:
            raise EMError(f"{what}, line {k}: expected {columns} numbers, found {len(toks)} in '{raw.strip()}'.")
        rows.append([parse_number(t, f"{what}, line {k}") for t in toks])
        if len(rows) > max_rows:
            raise EMError(f"{what}: more than {max_rows} rows.")
    if not rows:
        raise EMError(f"{what}: it is empty.")
    return np.array(rows, dtype=float)


def unit_vector(v: np.ndarray, what: str = "direction") -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-300 or not math.isfinite(n):
        raise EMError(f"{what}: the vector must not be zero.")
    return v / n


def orthonormal_frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(e1, e2, axis_hat): a right-handed orthonormal frame whose third vector is the given axis."""
    n = unit_vector(axis, "axis")
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(helper, n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2, n


# ------------------------------------------------------------------------------------------ quadrature

@lru_cache(maxsize=64)
def gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of the n-point Gauss-Legendre rule on [-1, 1] (exact for polynomials up to degree 2n - 1)."""
    if n < 1:
        raise EMError("A quadrature rule needs at least one point.")
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def gl_interval(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [a, b]."""
    x, w = gauss_legendre(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


@lru_cache(maxsize=32)
def _sphere_rule(n_theta: int, n_phi: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = gauss_legendre(n_theta)
    phi = (np.arange(n_phi) + 0.5) * (2.0 * math.pi / n_phi)
    st = np.sqrt(np.clip(1.0 - x * x, 0.0, None))
    nx = st[:, None] * np.cos(phi)[None, :]
    ny = st[:, None] * np.sin(phi)[None, :]
    nz = np.broadcast_to(x[:, None], nx.shape)
    normals = np.stack([nx, ny, nz], axis=-1).reshape(-1, 3)
    weights = (w[:, None] * np.full(n_phi, 2.0 * math.pi / n_phi)[None, :]).reshape(-1)
    return normals, weights


def sphere_quadrature(n_theta: int = 32, n_phi: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals (N, 3) and weights (N,) summing to 4 pi: Gauss-Legendre in cos(theta), trapezoid in phi (n_phi defaults to 2 n_theta).

    The rule integrates Y_lm EXACTLY when l <= 2 n_theta - 1 and |m| < n_phi, so for a smooth integrand the error falls faster than any power of n."""
    if n_theta < 2:
        raise EMError("A sphere rule needs at least 2 polar nodes.")
    return _sphere_rule(int(n_theta), int(n_phi or 2 * n_theta))


# ------------------------------------------------------------------------------------------ numerical calculus of a field

def central_gradient(f, pts: np.ndarray, h: float) -> np.ndarray:
    """Gradient of the scalar function f(points) -> (N,) by central differences with step h; returns (N, 3)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    out = np.zeros_like(pts)
    for j in range(3):
        d = np.zeros(3)
        d[j] = h
        out[:, j] = (np.asarray(f(pts + d)) - np.asarray(f(pts - d))) / (2.0 * h)
    return out


def jacobian(fn, pts: np.ndarray, h: float) -> np.ndarray:
    """J[n, i, j] = d F_i / d x_j of the vector field fn(points) -> (N, 3), by central differences with step h."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    jac = np.zeros((pts.shape[0], 3, 3))
    for j in range(3):
        d = np.zeros(3)
        d[j] = h
        jac[:, :, j] = (np.asarray(fn(pts + d)) - np.asarray(fn(pts - d))) / (2.0 * h)
    return jac


def divergence(fn, pts: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """(div F, scale) at each point: the divergence and the sum of the absolute partial derivatives it is made of (what 'zero' must be compared with)."""
    jac = jacobian(fn, pts, h)
    diag = np.stack([jac[:, 0, 0], jac[:, 1, 1], jac[:, 2, 2]], axis=1)
    return diag.sum(axis=1), np.abs(diag).sum(axis=1)


def curl(fn, pts: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """(curl F, scale): the curl (N, 3) and, per point, the largest absolute entry of the Jacobian (the natural size of 'zero')."""
    jac = jacobian(fn, pts, h)
    c = np.stack([jac[:, 2, 1] - jac[:, 1, 2], jac[:, 0, 2] - jac[:, 2, 0], jac[:, 1, 0] - jac[:, 0, 1]], axis=1)
    return c, np.abs(jac).reshape(len(jac), -1).max(axis=1)


def random_points_away_from(centres: np.ndarray, count: int, radius: float, min_distance: float, seed: int = 0) -> np.ndarray:
    """Random points in a ball of the given radius about the origin that keep at least min_distance from every centre (deterministic for a seed)."""
    rng = np.random.default_rng(seed)
    centres = np.atleast_2d(np.asarray(centres, dtype=float)).reshape(-1, 3)
    out: list[np.ndarray] = []
    tries = 0
    while len(out) < count and tries < 200 * count:
        tries += 1
        p = rng.normal(size=3)
        p *= radius * rng.random() ** (1 / 3) / np.linalg.norm(p)
        if centres.size == 0 or float(np.min(np.linalg.norm(centres - p, axis=1))) >= min_distance:
            out.append(p)
    if len(out) < count:
        raise EMError("Could not place check points away from the sources; enlarge the region.")
    return np.array(out)


# ------------------------------------------------------------------------------------------ small helpers

def rel_err(a, b, floor: float = 1e-300) -> float:
    """max |a - b| / max(|b|, floor) over arrays."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), floor))


_PREFIXES = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p"), (1e-15, "f")]


def eng(value: float, unit: str = "", digits: int = 4) -> str:
    """Engineering notation: eng(1.2e-9, 'C') -> '1.2 nC'; eng(0, 'V') -> '0 V'; non-finite values are shown as they are."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g} {unit}".strip()
    mag = abs(value)
    for scale, prefix in _PREFIXES:
        if mag >= scale * 0.9995:
            return f"{value / scale:.{digits}g} {prefix}{unit}".strip()
    return f"{value:.{digits}g} {unit}".strip()
