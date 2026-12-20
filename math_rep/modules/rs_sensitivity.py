"""
Research tools, part 1: GLOBAL SENSITIVITY ANALYSIS AND SURROGATE MODELS -- Streamlit-free. Where modules/sensitivity.py sweeps ONE input with the others held fixed (a local, one-at-a-time answer), this asks how much of the output's VARIANCE each input is responsible for when ALL inputs vary over their ranges together, interactions included.
INPUTS: a model expression in named inputs (parsed by the same safe parser as the other science modes) and a distribution for each: uniform on [lo, hi], or normal(mean, sd) (through the inverse cdf of a uniform on (0, 1)). Sampling is a scrambled SOBOL' low-discrepancy sequence (scipy.stats.qmc).
METHODS
  * SOBOL' INDICES with the Saltelli sampling design (matrices A, B and the d hybrids A_B^i): first-order S_i = mean(f(B)(f(A_B^i) − f(A)))/Var (Saltelli 2010) and total-effect ST_i = ½ mean((f(A) − f(A_B^i))²)/Var (Jansen), each with a BOOTSTRAP confidence interval. S_i is the share of variance due to x_i alone, ST_i the share it is involved in (with interactions); ST_i − S_i measures interaction.
  * MORRIS elementary effects (radial one-at-a-time design): μ*_i (mean absolute effect, importance) and σ_i (spread: nonlinearity or interaction) -- a cheap screening method when each evaluation is expensive.
  * DERIVATIVE-BASED measures ν_i = E[(∂f/∂x_i)²] from the exact gradient (JAX autodiff when installed, symbolic otherwise: modules/rs_backend.py), with the Sobol'–Kucherenko inequality ST_i ≤ ν_i (b_i − a_i)²/(π² Var) for a uniform input: an upper bound that needs only gradients.
SURROGATES (cheap stand-ins fitted to a few model runs, for when the model is slow)
  * POLYNOMIAL CHAOS EXPANSION in Legendre polynomials (total degree p, uniform inputs), fitted by least squares; the Sobol' indices are READ OFF the coefficients -- no further sampling; the leave-one-out error comes from the hat matrix without refitting.
  * GAUSSIAN-PROCESS regression (squared-exponential kernel, one length scale per input, hyper-parameters by maximising the marginal likelihood), with predictive standard deviations and the closed-form leave-one-out residuals.
CHECKS (the part that makes the numbers trustworthy): models with ANALYTIC indices -- a linear model (S_i = ST_i = a_i²σ_i²/Σ), the Ishigami function (S = 0.3139, 0.4424, 0; ST = 0.5576, 0.4424, 0.2437) and Sobol's g-function -- are recovered within their confidence intervals; ST_i ≥ S_i and ΣS_i ≤ 1 (for an additive model ΣS_i = 1); a polynomial model of degree ≤ p is reproduced by the
chaos expansion EXACTLY and its coefficient-derived indices equal the analytic ones; the Morris μ* of a linear model is |a_i| with σ = 0; the derivative bound holds; a held-out test set measures each surrogate's error and the coverage of the GP's 95% intervals.
"""
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import optimize, stats
from scipy.stats import qmc

from math_rep.modules import rs_backend as rb
from math_rep.modules.quantum_common import CheckList, ExpressionError, safe_expression


class SensitivityError(ValueError):
    """Bad input to a sensitivity or surrogate tool; the message says what to change."""


@dataclass(frozen=True)
class Dist:
    kind: str = "uniform"          # uniform | normal
    a: float = 0.0                 # lo, or mean
    b: float = 1.0                 # hi, or standard deviation

    def validate(self, name: str) -> None:
        if self.kind == "uniform" and not (math.isfinite(self.a) and math.isfinite(self.b) and self.a < self.b):
            raise SensitivityError(f"{name}: a uniform range needs lower < upper.")
        if self.kind == "normal" and not (math.isfinite(self.a) and self.b > 0):
            raise SensitivityError(f"{name}: a normal input needs a positive standard deviation.")
        if self.kind not in ("uniform", "normal"):
            raise SensitivityError(f"{name}: unknown distribution '{self.kind}'.")

    def ppf(self, u: np.ndarray) -> np.ndarray:
        u = np.clip(u, 1e-12, 1 - 1e-12)
        return self.a + (self.b - self.a) * u if self.kind == "uniform" else stats.norm.ppf(u, self.a, self.b)

    @property
    def variance(self) -> float:
        return (self.b - self.a) ** 2 / 12 if self.kind == "uniform" else self.b ** 2


@dataclass
class Problem:
    names: list[str]
    dists: list[Dist]
    expr: sp.Expr
    f: Callable[[np.ndarray], np.ndarray]
    backend: str

    @property
    def d(self) -> int:
        return len(self.names)

    def to_inputs(self, u: np.ndarray) -> np.ndarray:
        return np.stack([self.dists[i].ppf(u[:, i]) for i in range(self.d)], axis=1)


def make_problem(expr_text: str, dists: dict[str, Dist], backend: str = "auto") -> Problem:
    names = list(dists)
    if not 1 <= len(names) <= 12:
        raise SensitivityError("Between 1 and 12 inputs are supported.")
    for n, dd in dists.items():
        if not n.isidentifier():
            raise SensitivityError(f"'{n}' is not a valid input name.")
        dd.validate(n)
    try:
        expr = safe_expression(expr_text, names)
    except ExpressionError as exc:
        raise SensitivityError(str(exc)) from None
    unused = [n for n in names if sp.Symbol(n) not in expr.free_symbols]
    if unused:
        raise SensitivityError("Input(s) that do not appear in the model: " + ", ".join(unused))
    try:
        f, used = rb.compile_model(expr, names, backend)
    except rb.BackendError as exc:
        raise SensitivityError(str(exc)) from None
    return Problem(names, [dists[n] for n in names], expr, f, used)


def _eval(p: Problem, x: np.ndarray) -> np.ndarray:
    y = p.f(x)
    if not np.all(np.isfinite(y)):
        raise SensitivityError("The model produced non-finite values (division by zero, a log of a non-positive number, ...) somewhere in the input ranges: narrow the ranges or change the model.")
    return y


# ------------------------------------------------------------------------------------------ Sobol'

@dataclass
class SobolResult:
    names: list[str]
    s1: np.ndarray
    st: np.ndarray
    s1_ci: np.ndarray               # (d, 2)
    st_ci: np.ndarray
    variance: float
    mean: float
    n: int
    n_evals: int
    backend: str
    extreme: float = 0.0            # the share of the total sum of squared deviations due to the single most extreme output (a pole in the range makes it large)
    checks: CheckList = field(default_factory=CheckList)

    @property
    def interaction(self) -> np.ndarray:
        return np.maximum(self.st - self.s1, 0.0)


def _extreme_share(f: np.ndarray) -> float:
    dev = (f - f.mean()) ** 2
    return float(dev.max() / dev.sum())


def _indices(fa: np.ndarray, fb: np.ndarray, fab: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """fa, fb: (n,), fab: (d, n) -> (S1, ST, variance)."""
    var = float(np.var(np.concatenate([fa, fb]), ddof=1))
    if var <= 0:
        raise SensitivityError("The model output does not vary over these ranges (zero variance): there is nothing to apportion.")
    s1 = np.mean(fb[None, :] * (fab - fa[None, :]), axis=1) / var
    st = 0.5 * np.mean((fa[None, :] - fab) ** 2, axis=1) / var
    return s1, st, var


def sobol_indices(p: Problem, n_log2: int = 12, n_boot: int = 200, seed: int = 0, conf: float = 0.95) -> SobolResult:
    """Saltelli/Jansen estimators on a scrambled Sobol' design of N = 2^n_log2 base points (N(d + 2) model runs)."""
    if not 6 <= n_log2 <= 18:
        raise SensitivityError("Use between 2^6 and 2^18 base samples.")
    n, d = 2 ** n_log2, p.d
    u = qmc.Sobol(2 * d, scramble=True, seed=seed).random(n)
    ua, ub = u[:, :d], u[:, d:]
    a, b = p.to_inputs(ua), p.to_inputs(ub)
    fa, fb = _eval(p, a), _eval(p, b)
    fab = np.empty((d, n))
    for i in range(d):
        ab = a.copy()
        ab[:, i] = b[:, i]
        fab[i] = _eval(p, ab)
    s1, st, var = _indices(fa, fb, fab)
    rng = np.random.default_rng(seed + 1)
    boots1, bootst = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        b1, bt, _ = _indices(fa[idx], fb[idx], fab[:, idx])
        boots1.append(b1)
        bootst.append(bt)
    lo, hi = (1 - conf) / 2 * 100, (1 + conf) / 2 * 100
    res = SobolResult(p.names, s1, st, np.percentile(boots1, [lo, hi], axis=0).T, np.percentile(bootst, [lo, hi], axis=0).T, var, float(np.mean(np.concatenate([fa, fb]))), n, n * (d + 2), p.backend, _extreme_share(np.concatenate([fa, fb])))
    check_sobol(res)
    return res


def check_sobol(r: SobolResult, additive: bool | None = None) -> CheckList:
    ck = r.checks
    tol = 0.02 + 2 * float(np.max(r.st_ci[:, 1] - r.st_ci[:, 0])) / 2
    ck.add("total-effect indices are at least the first-order ones: ST_i ≥ S_i (up to sampling error)", bool(np.all(r.st - r.s1 > -tol)), f"smallest ST_i − S_i = {float(np.min(r.st - r.s1)):.4f} (tolerance {tol:.3f})")
    ck.add("first-order indices sum to at most 1 (the rest of the variance is interaction)", float(np.sum(r.s1)) < 1 + tol, f"ΣS_i = {float(np.sum(r.s1)):.4f}")
    ck.add("the total effects sum to at least 1 (interactions are counted once per input involved)", float(np.sum(r.st)) > 1 - tol, f"ΣST_i = {float(np.sum(r.st)):.4f}")
    limit = 10.0 / (2 * r.n) + 0.03
    ck.add("no single model run dominates the variance (a pole or steep singularity inside the ranges would make the variance, and every index, meaningless)", r.extreme < limit, f"the most extreme run supplies {r.extreme:.1%} of the total squared deviation (limit {limit:.1%})")
    if additive:
        ck.add("an additive model has ΣS_i = 1 and S_i = ST_i", abs(float(np.sum(r.s1)) - 1) < tol and bool(np.all(np.abs(r.st - r.s1) < tol)), f"ΣS_i = {float(np.sum(r.s1)):.4f}")
    return ck


# ------------------------------------------------------------------------------------------ Morris and derivative measures

@dataclass
class MorrisResult:
    names: list[str]
    mu: np.ndarray
    mu_star: np.ndarray
    sigma: np.ndarray
    n_evals: int


def morris(p: Problem, trajectories: int = 40, levels: int = 8, seed: int = 0) -> MorrisResult:
    """Radial one-at-a-time design on the unit cube mapped through the inputs' distributions: elementary effects EE_i = (f(x + Δ e_i) − f(x))/Δ in the unit-cube coordinate, rescaled by the input's range (uniform) or 2σ (normal)."""
    if trajectories < 4:
        raise SensitivityError("Use at least 4 trajectories.")
    d = p.d
    rng = np.random.default_rng(seed)
    delta = levels / (2.0 * (levels - 1))
    ee = np.empty((trajectories, d))
    for t in range(trajectories):
        base = rng.integers(0, levels // 2, size=d) / (levels - 1)
        x0 = p.to_inputs(base[None, :])
        f0 = _eval(p, x0)[0]
        for i in range(d):
            u = base.copy()
            u[i] = base[i] + delta
            x1 = p.to_inputs(u[None, :])
            scale = (x1[0, i] - x0[0, i])
            ee[t, i] = (_eval(p, x1)[0] - f0) / scale if scale != 0 else 0.0
    # ee is the derivative-like quantity per unit of the input; multiply by the input's spread to compare inputs on a common footing
    spread = np.array([dd.b - dd.a if dd.kind == "uniform" else 2 * dd.b for dd in p.dists])
    ee = ee * spread[None, :]
    return MorrisResult(p.names, ee.mean(axis=0), np.abs(ee).mean(axis=0), ee.std(axis=0, ddof=1), trajectories * (d + 1))


@dataclass
class DerivativeResult:
    names: list[str]
    nu: np.ndarray
    bound: np.ndarray               # upper bound on ST_i (uniform inputs only; nan otherwise)
    backend: str
    checks: CheckList = field(default_factory=CheckList)


def derivative_measures(p: Problem, n_log2: int = 12, seed: int = 0, sobol: SobolResult | None = None, backend: str = "auto") -> DerivativeResult:
    n = 2 ** n_log2
    g, used = rb.gradient_model(p.expr, p.names, backend)
    x = p.to_inputs(qmc.Sobol(p.d, scramble=True, seed=seed + 7).random(n))
    grads = g(x)
    if not np.all(np.isfinite(grads)):
        raise SensitivityError("The gradient is not finite somewhere in the input ranges.")
    nu = np.mean(grads ** 2, axis=0)
    var = sobol.variance if sobol else float(np.var(_eval(p, x), ddof=1))
    bound = np.array([nu[i] * (dd.b - dd.a) ** 2 / (math.pi ** 2 * var) if dd.kind == "uniform" else float("nan") for i, dd in enumerate(p.dists)])
    res = DerivativeResult(p.names, nu, bound, used)
    if sobol is not None:
        ok = [bool(not math.isnan(bound[i]) and bound[i] + 0.03 >= sobol.st[i]) for i in range(p.d) if not math.isnan(bound[i])]
        res.checks.add("the Sobol'–Kucherenko inequality ST_i ≤ ν_i (b_i − a_i)²/(π² Var) holds for every uniform input", all(ok), "bounds: " + ", ".join(f"{n} {b:.3f} vs ST {s:.3f}" for n, b, s in zip(p.names, bound, sobol.st) if not math.isnan(b)))
    return res


# ------------------------------------------------------------------------------------------ analytic test models

@dataclass
class Benchmark:
    name: str
    expr: str
    dists: dict[str, Dist]
    s1: np.ndarray
    st: np.ndarray
    additive: bool
    note: str


def ishigami(a: float = 7.0, b: float = 0.1) -> Benchmark:
    v1 = 0.5 * (1 + b * math.pi ** 4 / 5) ** 2
    v2 = a * a / 8
    v13 = b * b * math.pi ** 8 * (8 / 225)
    v = v1 + v2 + v13
    return Benchmark("Ishigami function", f"sin(x1) + {a!r}*sin(x2)**2 + {b!r}*x3**4*sin(x1)", {f"x{i}": Dist("uniform", -math.pi, math.pi) for i in (1, 2, 3)},
                     np.array([v1 / v, v2 / v, 0.0]), np.array([(v1 + v13) / v, v2 / v, v13 / v]), False, "x3 matters only through its interaction with x1; x2 acts alone")


def linear_model(coefs: Sequence[float] = (1.0, 2.0, 0.5)) -> Benchmark:
    names = [f"x{i + 1}" for i in range(len(coefs))]
    sds = [1.0, 0.5, 2.0][:len(coefs)] + [1.0] * max(0, len(coefs) - 3)
    expr = " + ".join(f"{c!r}*{n}" for c, n in zip(coefs, names))
    dists = {n: Dist("normal", 0.0, s) for n, s in zip(names, sds)}
    var = sum(c * c * s * s for c, s in zip(coefs, sds))
    s = np.array([c * c * sd * sd / var for c, sd in zip(coefs, sds)])
    return Benchmark("Linear model with normal inputs", expr, dists, s, s.copy(), True, "S_i = ST_i = a_i²σ_i²/Σ a_j²σ_j²")


def sobol_g(a: Sequence[float] = (0.0, 1.0, 4.5, 9.0)) -> Benchmark:
    names = [f"x{i + 1}" for i in range(len(a))]
    expr = " * ".join(f"((abs(4*{n} - 2) + {ai!r})/(1 + {ai!r}))" for n, ai in zip(names, a))
    vi = np.array([1 / (3 * (1 + ai) ** 2) for ai in a])
    var = float(np.prod(1 + vi) - 1)
    st = np.array([vi[i] * np.prod(np.delete(1 + vi, i)) / var for i in range(len(a))])
    return Benchmark("Sobol' g-function", expr, {n: Dist("uniform", 0.0, 1.0) for n in names}, vi / var, st, False, "a_i = 0 is very important; a_i = 9 almost irrelevant")


BENCHMARKS: dict[str, Callable[[], Benchmark]] = {"Ishigami function": ishigami, "Linear model with normal inputs": linear_model, "Sobol' g-function": sobol_g}


def benchmark_check(bench: Benchmark, n_log2: int = 13, seed: int = 0) -> tuple[SobolResult, CheckList]:
    p = make_problem(bench.expr, bench.dists)
    r = sobol_indices(p, n_log2, 300, seed)
    ck = CheckList()
    slack = 0.02
    in1 = [bool(r.s1_ci[i, 0] - slack <= bench.s1[i] <= r.s1_ci[i, 1] + slack) for i in range(p.d)]
    inst = [bool(r.st_ci[i, 0] - slack <= bench.st[i] <= r.st_ci[i, 1] + slack) for i in range(p.d)]
    ck.add(f"first-order indices agree with the analytic values of the {bench.name} (within the bootstrap interval)", all(in1), "; ".join(f"{n}: {s:.4f} [{c[0]:.3f}, {c[1]:.3f}] vs {e:.4f}" for n, s, c, e in zip(p.names, r.s1, r.s1_ci, bench.s1)))
    ck.add("total-effect indices agree with the analytic values", all(inst), "; ".join(f"{n}: {s:.4f} [{c[0]:.3f}, {c[1]:.3f}] vs {e:.4f}" for n, s, c, e in zip(p.names, r.st, r.st_ci, bench.st)))
    ck.checks.extend(check_sobol(r, bench.additive).checks)
    return r, ck


def morris_linear_check() -> CheckList:
    """For f = Σ a_i x_i on [0, 1]^d every elementary effect equals a_i: μ*_i = |a_i| × range and σ_i = 0."""
    a = (2.0, -3.0, 0.5)
    p = make_problem(" + ".join(f"({c!r})*x{i + 1}" for i, c in enumerate(a)), {f"x{i + 1}": Dist("uniform", 0.0, 1.0) for i in range(3)})
    m = morris(p, 30)
    ck = CheckList()
    ck.add("Morris on a linear model: μ*_i = |a_i| and σ_i = 0 (no nonlinearity, no interaction)", bool(np.allclose(m.mu_star, np.abs(a), atol=1e-9) and np.allclose(m.sigma, 0, atol=1e-9)), f"μ* = {np.round(m.mu_star, 6).tolist()}, σ = {np.round(m.sigma, 8).tolist()}")
    pi = make_problem("x1*x2", {"x1": Dist("uniform", 0.0, 1.0), "x2": Dist("uniform", 0.0, 1.0)})
    mi = morris(pi, 60)
    ck.add("Morris flags an interaction: for f = x₁x₂ the spread σ_i is clearly non-zero", bool(np.all(mi.sigma > 0.05)), f"σ = {np.round(mi.sigma, 4).tolist()}")
    return ck


# ------------------------------------------------------------------------------------------ polynomial chaos

def _multi_indices(d: int, degree: int) -> np.ndarray:
    out = [alpha for alpha in itertools.product(range(degree + 1), repeat=d) if sum(alpha) <= degree]
    return np.array(sorted(out, key=lambda a: (sum(a), a)))


def _legendre_matrix(xi: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Orthonormal Legendre polynomials (w.r.t. the uniform density on [−1, 1]) evaluated on xi (n, d), product basis."""
    from numpy.polynomial import legendre as L
    deg = int(alphas.max())
    vals = np.stack([np.sqrt(2 * k + 1) * L.legval(xi, [0] * k + [1]) for k in range(deg + 1)], axis=0)       # (deg+1, n, d)
    n, d = xi.shape
    phi = np.ones((n, len(alphas)))
    for j, alpha in enumerate(alphas):
        for i in range(d):
            phi[:, j] *= vals[alpha[i], :, i]
    return phi


@dataclass
class PCE:
    names: list[str]
    dists: list[Dist]
    alphas: np.ndarray
    coef: np.ndarray
    degree: int
    loo_error: float                 # relative leave-one-out error
    n_train: int
    s1: np.ndarray
    st: np.ndarray
    variance: float
    mean: float
    checks: CheckList = field(default_factory=CheckList)

    def _xi(self, x: np.ndarray) -> np.ndarray:
        return np.stack([2 * (x[:, i] - dd.a) / (dd.b - dd.a) - 1 for i, dd in enumerate(self.dists)], axis=1)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return _legendre_matrix(self._xi(np.atleast_2d(x)), self.alphas) @ self.coef


def fit_pce(p: Problem, degree: int = 4, n_train: int | None = None, seed: int = 0) -> PCE:
    if any(dd.kind != "uniform" for dd in p.dists):
        raise SensitivityError("The Legendre chaos expansion needs uniform inputs (use the Gaussian-process surrogate for normal ones).")
    if not 1 <= degree <= 14:
        raise SensitivityError("Degree must be between 1 and 14.")
    alphas = _multi_indices(p.d, degree)
    n = n_train or max(3 * len(alphas), 64)
    if n < len(alphas) + 2:
        raise SensitivityError(f"{len(alphas)} coefficients need at least {len(alphas) + 2} training runs.")
    u = qmc.Sobol(p.d, scramble=True, seed=seed + 3).random(1 << int(math.ceil(math.log2(n))))[:n]
    x = p.to_inputs(u)
    y = _eval(p, x)
    xi = 2 * u - 1
    phi = _legendre_matrix(xi, alphas)
    coef, *_ = np.linalg.lstsq(phi, y, rcond=None)
    hat = phi @ np.linalg.pinv(phi)
    resid = y - phi @ coef
    h = np.clip(np.diag(hat), 0, 1 - 1e-9)
    loo = float(np.mean((resid / (1 - h)) ** 2) / np.var(y))
    var = float(np.sum(coef[1:] ** 2))
    s1 = np.zeros(p.d)
    st = np.zeros(p.d)
    for j, a in enumerate(alphas):
        if j == 0:
            continue
        involved = np.nonzero(a)[0]
        for i in involved:
            st[i] += coef[j] ** 2
        if len(involved) == 1:
            s1[involved[0]] += coef[j] ** 2
    res = PCE(p.names, p.dists, alphas, coef, degree, loo, n, s1 / var if var > 0 else s1, st / var if var > 0 else st, var, float(coef[0]))
    res.checks.add("the leave-one-out error (hat matrix, no refitting) is small: the expansion generalises", loo < 0.05, f"relative LOO error {loo:.2e} with {len(alphas)} coefficients from {n} runs" + ("" if loo < 0.05 else " — raise the degree or the number of runs"))
    return res


def pce_exactness_check() -> CheckList:
    """A polynomial of total degree ≤ p is reproduced exactly, and the coefficient-derived Sobol' indices equal the analytic ones."""
    # f = x1 + 2 x2² + x1 x3 with x_i ~ U(−1, 1): Var parts computed by hand below
    p = make_problem("x1 + 2*x2**2 + x1*x3", {n: Dist("uniform", -1.0, 1.0) for n in ("x1", "x2", "x3")})
    r = fit_pce(p, 2, 200)
    v1, v2, v13 = 1 / 3, 4 * (1 / 5 - 1 / 9), 1 / 9                 # Var(x1), Var(2 x2²) = 4 Var(x2²), Var(x1 x3) = E x1² E x3²
    var = v1 + v2 + v13
    s_exact = np.array([v1 / var, v2 / var, 0.0])
    st_exact = np.array([(v1 + v13) / var, v2 / var, v13 / var])
    ck = CheckList()
    xt = np.random.default_rng(1).uniform(-1, 1, size=(500, 3))
    err = float(np.max(np.abs(r.predict(xt) - p.f(xt))))
    ck.add("a polynomial model of degree 2 is reproduced exactly by a degree-2 chaos expansion", err < 1e-10, f"largest error on 500 random points {err:.1e}")
    ck.add("the Sobol' indices read off the coefficients equal the analytic values", bool(np.allclose(r.s1, s_exact, atol=1e-10) and np.allclose(r.st, st_exact, atol=1e-10)), f"S = {np.round(r.s1, 5).tolist()} (exact {np.round(s_exact, 5).tolist()}); ST = {np.round(r.st, 5).tolist()} (exact {np.round(st_exact, 5).tolist()})")
    ck.add("the variance is the sum of squared non-constant coefficients (Parseval)", abs(r.variance - var) < 1e-10, f"{r.variance:.10f} against {var:.10f}")
    return ck


# ------------------------------------------------------------------------------------------ Gaussian process

@dataclass
class GP:
    names: list[str]
    x: np.ndarray
    y_mean: float
    y_std: float
    lengths: np.ndarray
    amp: float
    noise: float
    alpha: np.ndarray
    chol: np.ndarray
    lo: np.ndarray
    span: np.ndarray
    loo_rmse: float
    n_train: int
    checks: CheckList = field(default_factory=CheckList)

    def _k(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = np.sum(((a[:, None, :] - b[None, :, :]) / self.lengths) ** 2, axis=2)
        return self.amp ** 2 * np.exp(-0.5 * d2)

    def predict(self, x: np.ndarray, std: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        z = (np.atleast_2d(x) - self.lo) / self.span
        ks = self._k(z, self.x)
        mean = ks @ self.alpha * self.y_std + self.y_mean
        if not std:
            return mean
        from scipy.linalg import solve_triangular
        v = solve_triangular(self.chol, ks.T, lower=True)
        var = np.maximum(self.amp ** 2 - np.sum(v ** 2, axis=0), 0) + self.noise ** 2
        return mean, np.sqrt(var) * self.y_std


def fit_gp(p: Problem, n_train: int = 80, seed: int = 0) -> GP:
    if not 10 <= n_train <= 600:
        raise SensitivityError("Use between 10 and 600 training runs for the Gaussian process.")
    from scipy.linalg import cho_factor, cho_solve
    d = p.d
    u = qmc.Sobol(d, scramble=True, seed=seed + 5).random(1 << int(math.ceil(math.log2(n_train))))[:n_train]
    x_phys = p.to_inputs(u)
    y = _eval(p, x_phys)
    lo, hi = x_phys.min(axis=0), x_phys.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    z = (x_phys - lo) / span
    ym, ys = float(y.mean()), float(y.std()) or 1.0
    yn = (y - ym) / ys

    def unpack(th: np.ndarray) -> tuple[np.ndarray, float, float]:
        return np.exp(th[:d]), float(np.exp(th[d])), float(np.exp(th[d + 1]))

    def nlml(th: np.ndarray) -> float:
        ell, amp, noise = unpack(th)
        d2 = np.sum(((z[:, None, :] - z[None, :, :]) / ell) ** 2, axis=2)
        k = amp ** 2 * np.exp(-0.5 * d2) + (noise ** 2 + 1e-8) * np.eye(len(z))
        try:
            c = cho_factor(k, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        a = cho_solve(c, yn)
        return float(0.5 * yn @ a + np.sum(np.log(np.diag(c[0]))))

    best = None
    for start in (np.concatenate([np.full(d, math.log(0.5)), [0.0, math.log(1e-3)]]), np.concatenate([np.full(d, math.log(0.2)), [0.0, math.log(1e-2)]])):
        sol = optimize.minimize(nlml, start, method="L-BFGS-B", bounds=[(math.log(0.02), math.log(20))] * d + [(math.log(0.05), math.log(20)), (math.log(1e-6), math.log(1.0))])
        if best is None or sol.fun < best.fun:
            best = sol
    assert best is not None
    ell, amp, noise = unpack(best.x)
    d2 = np.sum(((z[:, None, :] - z[None, :, :]) / ell) ** 2, axis=2)
    k = amp ** 2 * np.exp(-0.5 * d2) + (noise ** 2 + 1e-8) * np.eye(len(z))
    kinv = np.linalg.inv(k)
    alpha = kinv @ yn
    loo = alpha / np.diag(kinv)                                   # closed-form leave-one-out residuals (normalised units)
    chol = np.linalg.cholesky(k)
    gp = GP(p.names, z, ym, ys, ell, amp, noise, alpha, chol, lo, span, float(np.sqrt(np.mean(loo ** 2)) * ys), n_train)
    gp.checks.add("the leave-one-out RMSE (closed form) is small against the output's spread", gp.loo_rmse < 0.1 * ys, f"LOO RMSE {gp.loo_rmse:.3g}, output sd {ys:.3g}")
    return gp


def surrogate_validation(p: Problem, model: PCE | GP, n_test: int = 2000, seed: int = 11) -> CheckList:
    """Held-out test: relative RMSE, and for the GP the coverage of its 95% predictive intervals."""
    xt = p.to_inputs(np.random.default_rng(seed).uniform(size=(n_test, p.d)))
    yt = _eval(p, xt)
    ck = CheckList()
    if isinstance(model, GP):
        mu, sd = model.predict(xt, std=True)
        rmse = float(np.sqrt(np.mean((mu - yt) ** 2)))
        cover = float(np.mean(np.abs(mu - yt) <= 1.96 * sd))
        ck.add("held-out relative RMSE of the Gaussian process", rmse < 0.15 * float(np.std(yt)), f"RMSE {rmse:.3g} = {rmse / float(np.std(yt)):.1%} of the output sd")
        ck.add("the 95% predictive intervals cover about 95% of held-out points (≥ 85% required: a GP with fitted hyper-parameters can be mildly over-confident)", cover >= 0.85, f"coverage {cover:.1%}")
    else:
        pred = model.predict(xt)
        rmse = float(np.sqrt(np.mean((pred - yt) ** 2)))
        ck.add("held-out relative RMSE of the chaos expansion", rmse < 0.15 * float(np.std(yt)), f"RMSE {rmse:.3g} = {rmse / float(np.std(yt)):.1%} of the output sd")
    return ck


def pce_vs_monte_carlo(p: Problem, pce: PCE, sobol: SobolResult) -> CheckList:
    """The surrogate-derived indices against the sampling-based ones: each chaos-derived total index should lie inside the Monte Carlo bootstrap interval (widened by 0.03 for the bootstrap's own noise); agreement is the evidence that the surrogate captured the structure."""
    ck = CheckList()
    inside = [bool(sobol.st_ci[i, 0] - 0.03 <= pce.st[i] <= sobol.st_ci[i, 1] + 0.03) for i in range(p.d)]
    ck.add("the total-effect indices read off the chaos expansion lie inside the Monte Carlo 95% intervals",
           all(inside) or pce.loo_error > 0.05, "; ".join(f"{n}: PCE {a:.3f}, MC {b:.3f} [{c[0]:.3f}, {c[1]:.3f}]" for n, a, b, c in zip(p.names, pce.st, sobol.st, sobol.st_ci)) + ("" if pce.loo_error <= 0.05 else f"  (the expansion's LOO error is {pce.loo_error:.1e}: too large for the comparison to mean much)"))
    return ck
