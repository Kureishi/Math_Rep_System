"""
Research tools, part 0: the OPTIONAL JAX BACKEND -- Streamlit-free. JAX is an accelerator and an automatic-differentiation engine, never a requirement: with it absent (the normal case; see requirements-jax.txt) every function here returns the same numbers from NumPy and SymPy.
WHAT IT PROVIDES
  * `compile_model(expr, names)`: a vectorised function of an (n, d) array of inputs, built with SymPy's lambdify for "jax" (then jitted) when JAX is usable, for "numpy" otherwise; the name of the backend that was used is returned with it.
  * `gradient_model(expr, names)`: the (n, d) matrix of partial derivatives -- by jax.grad under vmap/jit when JAX is usable, by SYMBOLIC differentiation (SymPy, lambdified to NumPy) otherwise. Both are exact derivatives, so the two routes must agree: `cross_check` evaluates them on the same random points and compares them with the NumPy values (and, for the gradient, with a central finite difference
    that involves neither), which is how a wrong JAX install or a JAX/NumPy dtype difference would show.
  * `describe()`: one line for the health check and the page.
JAX runs in 64-bit mode here (jax_enable_x64), because the sensitivity indices and the finite-difference comparison are meaningless at single precision. MRS_JAX=off disables it; MRS_JAX=on makes a missing install an error message on the page instead of a silent fallback. This module does not touch the CuPy backend of modules/gpu.py: that one accelerates the data-parallel simulation kernels, this one the model evaluations and derivatives of the research tools.
"""
import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from math_rep.modules.quantum_common import CheckList


class BackendError(ValueError):
    """The requested backend cannot be used; the message says why."""


_STATE: dict[str, Any] = {"checked": False, "jax": None, "jnp": None, "why": ""}


def _load() -> bool:
    if _STATE["checked"]:
        return _STATE["jax"] is not None
    _STATE["checked"] = True
    if os.environ.get("MRS_JAX", "auto").lower() == "off":
        _STATE["why"] = "disabled by MRS_JAX=off"
        return False
    try:
        jax = importlib.import_module("jax")
        jax.config.update("jax_enable_x64", True)
        jnp = importlib.import_module("jax.numpy")
        float(jnp.sum(jnp.arange(3.0)))                          # does a trivial computation actually run?
    except Exception as exc:  # noqa: BLE001  (a missing wheel, an unsupported platform, a broken install: all mean "not usable")
        _STATE["why"] = f"not installed or not usable ({type(exc).__name__}); see requirements-jax.txt"
        return False
    _STATE["jax"], _STATE["jnp"] = jax, jnp
    return True


def reset() -> None:
    """Forget the cached detection (tests, or after changing MRS_JAX)."""
    _STATE.update(checked=False, jax=None, jnp=None, why="")


def jax_available() -> bool:
    return _load()


def describe() -> str:
    if _load():
        jax = _STATE["jax"]
        return f"JAX {jax.__version__} on {', '.join(sorted({d.platform for d in jax.devices()}))} (64-bit)"
    return f"NumPy/SymPy only: JAX is {_STATE['why']}"


def _choose(backend: str) -> str:
    if backend not in ("auto", "numpy", "jax"):
        raise BackendError(f"Unknown backend '{backend}' (auto, numpy or jax).")
    want_jax = backend == "jax" or (backend == "auto" and os.environ.get("MRS_JAX", "auto").lower() != "off")
    if backend == "jax" and not _load():
        raise BackendError(f"JAX was requested but is {_STATE['why']}.")
    if os.environ.get("MRS_JAX", "auto").lower() == "on" and not _load():
        raise BackendError(f"MRS_JAX=on but JAX is {_STATE['why']}.")
    return "jax" if want_jax and _load() else "numpy"


def _symbols(expr: sp.Expr, names: list[str]) -> list[sp.Symbol]:
    syms = [sp.Symbol(n) for n in names]
    extra = expr.free_symbols - set(syms)
    if extra:
        raise BackendError("The model uses symbol(s) that are not inputs: " + ", ".join(sorted(s.name for s in extra)))
    return syms


def compile_model(expr: sp.Expr, names: list[str], backend: str = "auto") -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """(f, backend name): f maps an (n, d) array to the (n,) model values, columns in the order of `names`."""
    syms = _symbols(expr, names)
    which = _choose(backend)
    if which == "jax":
        jax, jnp = _STATE["jax"], _STATE["jnp"]
        raw = sp.lambdify(syms, expr, modules="jax")
        fn = jax.jit(lambda x: jnp.broadcast_to(raw(*[x[:, i] for i in range(len(syms))]), (x.shape[0],)))
        return (lambda x: np.asarray(fn(jnp.asarray(np.atleast_2d(x), dtype=float)), dtype=float)), "jax"
    raw = sp.lambdify(syms, expr, modules=["numpy", {"Heaviside": lambda a, b=0.0: np.heaviside(a, b)}])

    def f(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        with np.errstate(all="ignore"):
            return np.broadcast_to(np.asarray(raw(*[x[:, i] for i in range(len(syms))]), dtype=float), (x.shape[0],)).copy()
    return f, "numpy"


def gradient_model(expr: sp.Expr, names: list[str], backend: str = "auto") -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """(g, backend name): g maps (n, d) to the (n, d) matrix of ∂f/∂x_i."""
    syms = _symbols(expr, names)
    which = _choose(backend)
    if which == "jax":
        jax, jnp = _STATE["jax"], _STATE["jnp"]
        raw = sp.lambdify(syms, expr, modules="jax")
        scalar = lambda v: raw(*[v[i] for i in range(len(syms))])                 # noqa: E731
        fn = jax.jit(jax.vmap(jax.grad(scalar)))
        return (lambda x: np.asarray(fn(jnp.asarray(np.atleast_2d(x), dtype=float)), dtype=float)), "jax"
    parts = [sp.lambdify(syms, sp.diff(expr, s), modules="numpy") for s in syms]

    def g(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        cols = [np.broadcast_to(np.asarray(p(*[x[:, i] for i in range(len(syms))]), dtype=float), (x.shape[0],)) for p in parts]
        return np.stack(cols, axis=1)
    return g, "numpy"


@dataclass
class CrossCheck:
    backend: str
    checks: CheckList


def cross_check(expr: sp.Expr | None = None, names: list[str] | None = None, seed: int = 0) -> CrossCheck:
    """The backends against each other and against a finite difference, on random points."""
    names = names or ["x1", "x2", "x3"]
    if expr is None:
        x1, x2, x3 = (sp.Symbol(n) for n in names)
        expr = sp.sin(x1) + 7 * sp.sin(x2) ** 2 + 0.1 * x3 ** 4 * sp.sin(x1)
    ck = CheckList()
    pts = np.random.default_rng(seed).uniform(-3, 3, size=(200, len(names)))
    f_np, _ = compile_model(expr, names, "numpy")
    g_np, _ = compile_model_grad_numpy(expr, names)
    h = 1e-6
    fd = np.stack([(f_np(pts + h * np.eye(len(names))[i]) - f_np(pts - h * np.eye(len(names))[i])) / (2 * h) for i in range(len(names))], axis=1)
    ck.add("the symbolic gradient agrees with a central finite difference of the model", float(np.max(np.abs(g_np(pts) - fd))) < 1e-5 * (1 + float(np.max(np.abs(fd)))), f"largest difference {float(np.max(np.abs(g_np(pts) - fd))):.1e}")
    if not _load():
        ck.add("JAX is not installed: the NumPy/SymPy route is the one in use (nothing to compare)", True, describe())
        return CrossCheck("numpy", ck)
    f_jx, _ = compile_model(expr, names, "jax")
    g_jx, _ = gradient_model(expr, names, "jax")
    ck.add("jitted JAX model values equal the NumPy values", float(np.max(np.abs(f_jx(pts) - f_np(pts)))) < 1e-10 * (1 + float(np.max(np.abs(f_np(pts))))), f"largest difference {float(np.max(np.abs(f_jx(pts) - f_np(pts)))):.1e}")
    ck.add("jax.grad (vmapped, jitted) equals the symbolic gradient", float(np.max(np.abs(g_jx(pts) - g_np(pts)))) < 1e-9 * (1 + float(np.max(np.abs(g_np(pts))))), f"largest difference {float(np.max(np.abs(g_jx(pts) - g_np(pts)))):.1e}")
    return CrossCheck("jax", ck)


def compile_model_grad_numpy(expr: sp.Expr, names: list[str]) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    return gradient_model(expr, names, "numpy")
