"""
Research tools, part 5b: THE CLAIM CHECKER -- Streamlit-free. A quantitative claim from a paper, a lecture or a draft ("the period of this pendulum is 2.84 s", "drag scales as the square of the speed", "the new catalyst raises the yield", "the data follow y = 3e^(-x/2)") is checked against numbers, with the dimensional analysis done first and the verdict worded as statistics allows.
CLAIM TYPES
  * NUMERIC VALUE: a formula in named variables (each with a value, a unit and optionally a standard uncertainty), a claimed result with unit and tolerance. First the DIMENSIONS are propagated through the formula (adding a length to a time, or taking the sine of a length, is an error that names the offending terms); then the claimed unit must have the formula's dimension, else no value can make the claim true. Then the value is computed in SI,
    converted to the claimed unit, and compared within the stated tolerance -- or, when uncertainties are given, within the combined uncertainty (first-order propagation, z-score). When the claim is wrong the ratio is diagnosed: powers of ten (a prefix slip), 2π or π (frequency against angular frequency, radius against circumference), 2 or ½ (diameter against radius), g, 60, 3600, 1000 (g against kg, ms against s).
  * SCALING LAW y ∝ xᵖ: least squares on logarithms; a t-test of the claimed exponent with a 95% confidence interval; R²; a curvature test (a quadratic term in log-log) that flags a law that is not a single power over the range; honest wording when the data cannot tell (few points, a wide interval).
  * MEAN VALUE: a one-sample t-test of the data mean against the claimed value. * DIFFERENCE between two groups: Welch's t-test, a confidence interval for the difference, Cohen's d. * TREND: Spearman's rank correlation and the Theil–Sen slope with its confidence interval (robust to outliers). * MODEL: χ² and reduced χ² of the data against a stated function (with known σ, or σ estimated from the scatter),
    the runs test on the sign of the residuals (structure the fit missed) and a normality test of the residuals.
THE VERDICT is one of: consistent / supported, not supported, inconclusive (the data cannot distinguish the claim from alternatives -- stated with the interval that shows why), invalid (dimensionally impossible). 'Supported' means the claim was tested and not rejected, never that it was proved.
`verify_checker` tests the tests: with TRUE claims the rate of wrongful rejection over many simulated data sets is about 5% (inside the binomial interval); with FALSE claims the rejection rate (the power) is high; the dimension propagation is run on formulas whose dimensions are known.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import stats

from math_rep.modules import rs_units as ru
from math_rep.modules.quantum_common import CheckList, ExpressionError, safe_expression


class ClaimError(ValueError):
    """The claim cannot be evaluated as stated; the message says what to change."""


@dataclass
class Verdict:
    kind: str
    status: str                     # consistent | supported | not supported | inconclusive | invalid
    summary: str
    evidence: dict[str, float | str] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)
    checks: CheckList = field(default_factory=CheckList)


# ------------------------------------------------------------------------------------------ dimension propagation

def expr_dimension(expr: sp.Expr, dims: dict[str, tuple[float, ...]]) -> tuple[float, ...]:
    """The dimension vector of a formula, or ClaimError saying which operation is dimensionally impossible."""
    zero = tuple(0.0 for _ in ru.DIMS)

    def show(d: tuple[float, ...]) -> str:
        return ru.Unit("", 1.0, d).dim_text()

    def walk(e: sp.Expr) -> tuple[float, ...]:
        if e.is_Number or e in (sp.pi, sp.E):
            return zero
        if e.is_Symbol:
            if e.name not in dims:
                raise ClaimError(f"'{e.name}' has no unit: give every variable a value and unit.")
            return tuple(dims[e.name])
        if e.is_Add:
            ds = [walk(a) for a in e.args]
            if any(any(abs(x - y) > 1e-9 for x, y in zip(ds[0], d)) for d in ds[1:]):
                bad = next(i for i, d in enumerate(ds) if any(abs(x - y) > 1e-9 for x, y in zip(ds[0], d)))
                raise ClaimError(f"Cannot add or subtract quantities of different dimension: '{e.args[0]}' is {show(ds[0])} but '{e.args[bad]}' is {show(ds[bad])}.")
            return ds[0]
        if e.is_Mul:
            tot = list(zero)
            for a in e.args:
                tot = [x + y for x, y in zip(tot, walk(a))]
            return tuple(tot)
        if e.is_Pow:
            b, p = e.args
            if p.free_symbols and any(abs(x) > 1e-12 for x in walk(p)):
                raise ClaimError(f"The exponent '{p}' must be dimensionless.")
            if p.free_symbols:
                if any(abs(x) > 1e-12 for x in walk(b)):
                    raise ClaimError(f"A dimensional base '{b}' cannot carry a variable exponent.")
                return zero
            return tuple(x * float(p) for x in walk(b))
        if isinstance(e, sp.Function) or e.func.__name__ in ("exp", "log", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "erf"):
            for a in e.args:
                d = walk(a)
                if any(abs(x) > 1e-9 for x in d):
                    raise ClaimError(f"The argument of {e.func.__name__} must be dimensionless, but '{a}' is {show(d)}.")
            return zero
        if e.func.__name__ in ("Abs", "re", "im", "sign"):
            return walk(e.args[0])
        if e.func.__name__ in ("Max", "Min"):
            ds = [walk(a) for a in e.args]
            return ds[0]
        raise ClaimError(f"The operation '{e.func.__name__}' is not supported in a claim formula.")
    return walk(expr)


_FACTORS = [(2 * math.pi, "2π (frequency against angular frequency, or radius against circumference)"), (math.pi, "π (diameter or radius against circumference or area)"), (2.0, "2 (a radius taken for a diameter, or the reverse)"), (4.0, "4 (a radius or diameter squared, or an area/circumference slip)"),
            (math.sqrt(2.0), "√2 (an rms against a peak value)"), (9.80665, "g = 9.81 (a mass taken for a weight, or the reverse)"), (60.0, "60 (minutes against seconds)"), (3600.0, "3600 (hours against seconds)"), (24.0, "24 (days against hours)"), (1000.0, "1000 (kilo-: grams against kilograms, milli-: ms against s)"),
            (4 * math.pi, "4π (a sphere's area, or the Coulomb constant's 4πε₀)"), (math.pi ** 2, "π² (an angular against an ordinary frequency, squared)"), (365.25, "365.25 (years against days)"), (2.54, "2.54 (inches against centimetres)"), (0.3048, "0.3048 (feet against metres)")]


def diagnose_ratio(ratio: float) -> str:
    """A guess at what a wrong factor is: the ratio of the claimed value to the computed one."""
    if not (math.isfinite(ratio) and ratio > 0):
        return "The claimed and computed values have opposite signs or one is zero: a sign error or a missing term."
    lg = math.log10(ratio)
    if abs(lg - round(lg)) < 0.006 and round(lg) != 0:
        return f"The claim is {ratio:.4g} times the computed value: a power of ten (10^{round(lg)}): look for a unit-prefix slip."
    for f, why in _FACTORS:
        for r, name in ((ratio, f), (1.0 / ratio, 1.0 / f)):
            if abs(r / f - 1) < 0.01:
                return f"The claim is {ratio:.4g} times the computed value: close to {'1/' if name != f else ''}{why}."
    return f"The claim is {ratio:.4g} times the computed value: no common factor matches, so look for a different formula or a wrong input."


# ------------------------------------------------------------------------------------------ numeric claims

@dataclass
class Variable:
    name: str
    value: float
    unit: str = ""
    sd: float = 0.0


def check_numeric_claim(formula: str, variables: list[Variable], claimed: float, claimed_unit: str = "", rel_tol: float = 0.02, claimed_sd: float = 0.0) -> Verdict:
    names = [v.name for v in variables]
    if len(set(names)) != len(names):
        raise ClaimError("Variable names must be distinct.")
    try:
        expr = safe_expression(formula, names)
    except ExpressionError as exc:
        raise ClaimError(str(exc)) from None
    units: dict[str, ru.Unit] = {}
    for v in variables:
        try:
            units[v.name] = ru.parse_unit(v.unit)
        except ru.UnitError as exc:
            raise ClaimError(f"Variable '{v.name}': {exc}") from None
        if units[v.name].offset:
            raise ClaimError(f"Variable '{v.name}' is in {v.unit}, which has an offset: use kelvin in formulas (or a temperature difference).")
        if not math.isfinite(v.value):
            raise ClaimError(f"Variable '{v.name}' has no finite value.")
    try:
        cu = ru.parse_unit(claimed_unit)
    except ru.UnitError as exc:
        raise ClaimError(f"Claimed unit: {exc}") from None
    verdict = Verdict("numeric value", "inconclusive", "")
    ck = verdict.checks
    try:
        dim = expr_dimension(expr, {n: u.dim for n, u in units.items()})
    except ClaimError as exc:
        verdict.status = "invalid"
        verdict.summary = f"Dimensionally impossible: {exc}"
        ck.add("the formula is dimensionally consistent", False, str(exc))
        return verdict
    ck.add("the formula is dimensionally consistent", True, f"its dimension is {ru.Unit('', 1.0, dim).dim_text()}")
    if any(abs(a - b) > 1e-9 for a, b in zip(dim, cu.dim)):
        verdict.status = "invalid"
        verdict.summary = f"Dimensionally impossible: the formula gives {ru.Unit('', 1.0, dim).dim_text()} but the claim is stated in {claimed_unit or 'no unit'} ({cu.dim_text()}). No value can make this claim true."
        ck.add("the claimed unit has the formula's dimension", False, verdict.summary)
        return verdict
    ck.add("the claimed unit has the formula's dimension", True, cu.dim_text())
    syms = [sp.Symbol(n) for n in names]
    f = sp.lambdify(syms, expr, "numpy")
    si_vals = [units[v.name].to_si(v.value) for v in variables]
    computed_si = float(f(*si_vals))
    grads = [float(sp.lambdify(syms, sp.diff(expr, s), "numpy")(*si_vals)) for s in syms]
    sd_si = math.sqrt(sum((g * units[v.name].factor * v.sd) ** 2 for g, v in zip(grads, variables)))
    computed = float(cu.from_si(computed_si))
    sd_c = sd_si / cu.factor
    ratio = claimed / computed if computed != 0 else float("inf")
    verdict.evidence = {"computed": computed, "claimed": claimed, "unit": claimed_unit, "ratio claimed/computed": ratio, "computed sd": sd_c}
    if sd_c > 0 or claimed_sd > 0:
        comb = math.hypot(sd_c, claimed_sd)
        z = (claimed - computed) / comb if comb > 0 else float("inf")
        verdict.evidence["z"] = z
        if abs(z) < 2.0:
            verdict.status = "consistent"
            verdict.summary = f"Consistent: computed {computed:.5g} ± {sd_c:.2g} {claimed_unit}, claimed {claimed:.5g}" + (f" ± {claimed_sd:.2g}" if claimed_sd else "") + f" (z = {z:+.2f}, within 2 combined standard uncertainties)."
        else:
            verdict.status = "not supported"
            verdict.summary = f"Not supported: computed {computed:.5g} ± {sd_c:.2g} {claimed_unit}, claimed {claimed:.5g} (z = {z:+.2f}). " + diagnose_ratio(ratio)
    else:
        err = abs(claimed - computed) / abs(computed) if computed != 0 else float("inf")
        verdict.evidence["relative difference"] = err
        if err <= rel_tol:
            verdict.status = "consistent"
            verdict.summary = f"Consistent: computed {computed:.5g} {claimed_unit}, claimed {claimed:.5g} (relative difference {err:.2%}, tolerance {rel_tol:.1%})."
        else:
            verdict.status = "not supported"
            verdict.summary = f"Not supported: computed {computed:.5g} {claimed_unit}, claimed {claimed:.5g} (relative difference {err:.2%}, tolerance {rel_tol:.1%}). " + diagnose_ratio(ratio)
    if sd_c == 0 and claimed_sd == 0:
        verdict.caveats.append("No uncertainties were given, so the comparison uses the stated relative tolerance only.")
    ck.add("the computed value in SI converts to the claimed unit and back unchanged", abs(cu.to_si(computed) - computed_si) <= 1e-9 * max(abs(computed_si), 1e-300), f"{computed_si:.8g} SI")
    return verdict


# ------------------------------------------------------------------------------------------ data claims

def _arrays(*cols: np.ndarray, minimum: int = 3) -> list[np.ndarray]:
    out = [np.asarray(c, dtype=float).ravel() for c in cols]
    if len({len(c) for c in out}) != 1:
        raise ClaimError("The columns must have the same length.")
    keep = np.all([np.isfinite(c) for c in out], axis=0)
    out = [c[keep] for c in out]
    if len(out[0]) < minimum:
        raise ClaimError(f"Need at least {minimum} valid data points.")
    return out


def check_scaling_claim(x: np.ndarray, y: np.ndarray, exponent: float, alpha: float = 0.05) -> Verdict:
    x, y = _arrays(x, y, minimum=4)
    if np.any(x <= 0) or np.any(y <= 0):
        raise ClaimError("A power law is tested on logarithms: x and y must be positive.")
    lx, ly = np.log(x), np.log(y)
    n = len(lx)
    res = stats.linregress(lx, ly)
    se = res.stderr
    tcrit = stats.t.ppf(1 - alpha / 2, n - 2)
    lo, hi = res.slope - tcrit * se, res.slope + tcrit * se
    t_stat = (res.slope - exponent) / se if se > 0 else float("inf")
    p_val = float(2 * stats.t.sf(abs(t_stat), n - 2)) if se > 0 else 0.0
    # curvature: add a quadratic term in log-log
    design = np.stack([np.ones(n), lx - lx.mean(), (lx - lx.mean()) ** 2], axis=1)
    coef, rss, *_ = np.linalg.lstsq(design, ly, rcond=None)
    resid = ly - design @ coef
    s2 = float(resid @ resid) / (n - 3) if n > 3 else float("nan")
    cov = s2 * np.linalg.inv(design.T @ design) if n > 3 else None
    curv_p = float(2 * stats.t.sf(abs(coef[2] / math.sqrt(cov[2, 2])), n - 3)) if cov is not None and cov[2, 2] > 0 else float("nan")
    v = Verdict("scaling law", "inconclusive", "", {"fitted exponent": float(res.slope), "standard error": float(se), "CI low": float(lo), "CI high": float(hi), "R²": float(res.rvalue ** 2), "claimed exponent": exponent, "p (exponent = claimed)": p_val, "curvature p": curv_p})
    if curv_p < 0.01:
        v.caveats.append(f"The log-log plot is significantly curved (p = {curv_p:.2g}): the data are not a single power law over this range, so one exponent is not the whole story (local slopes differ).")
    if n < 6:
        v.caveats.append(f"Only {n} points: the interval is wide and the t-test weak.")
    if hi - lo > 1.0:
        v.status = "inconclusive"
        v.summary = f"Inconclusive: the fitted exponent is {res.slope:.3f} with a {100 * (1 - alpha):.0f}% interval [{lo:.2f}, {hi:.2f}], too wide to distinguish the claimed {exponent:g} from many alternatives."
    elif lo <= exponent <= hi:
        v.status = "supported" if curv_p >= 0.01 or math.isnan(curv_p) else "inconclusive"
        v.summary = (f"Supported: the claimed exponent {exponent:g} lies inside the {100 * (1 - alpha):.0f}% interval [{lo:.3f}, {hi:.3f}] of the fitted exponent {res.slope:.3f} (p = {p_val:.2g}, R² = {res.rvalue ** 2:.4f})." if v.status == "supported" else
                     f"Inconclusive: the claimed exponent {exponent:g} is within the interval [{lo:.3f}, {hi:.3f}] but the log-log relation is curved, so a single exponent does not describe the data.")
    else:
        v.status = "not supported"
        v.summary = f"Not supported: the fitted exponent is {res.slope:.3f} ± {se:.3f} (95% interval [{lo:.3f}, {hi:.3f}]), which excludes the claimed {exponent:g} (p = {p_val:.2g})."
    v.checks.add("the fitted slope equals the analytic least-squares slope Cov(ln x, ln y)/Var(ln x)", abs(res.slope - float(np.cov(lx, ly, ddof=1)[0, 1] / np.var(lx, ddof=1))) < 1e-10, f"{res.slope:.10f}")
    v.checks.add("the interval is the t-interval with n − 2 degrees of freedom around the slope", abs((hi - lo) / 2 - tcrit * se) < 1e-12, f"n = {n}, t = {tcrit:.4f}")
    return v


def check_mean_claim(data: np.ndarray, claimed: float, alpha: float = 0.05) -> Verdict:
    (d,) = _arrays(data, minimum=3)
    n = len(d)
    m, s = float(d.mean()), float(d.std(ddof=1))
    se = s / math.sqrt(n)
    t = (m - claimed) / se if se > 0 else float("inf")
    p = float(2 * stats.t.sf(abs(t), n - 1)) if se > 0 else 0.0
    tcrit = stats.t.ppf(1 - alpha / 2, n - 1)
    lo, hi = m - tcrit * se, m + tcrit * se
    v = Verdict("mean value", "supported" if p >= alpha else "not supported", "", {"mean": m, "standard error": se, "CI low": lo, "CI high": hi, "t": float(t), "p": p, "n": float(n)})
    v.summary = (f"Supported: the data mean {m:.5g} ± {se:.2g} (95% interval [{lo:.5g}, {hi:.5g}]) is consistent with the claimed {claimed:g} (t = {t:+.2f}, p = {p:.2g})." if v.status == "supported" else
                 f"Not supported: the data mean {m:.5g} ± {se:.2g} (95% interval [{lo:.5g}, {hi:.5g}]) differs from the claimed {claimed:g} (t = {t:+.2f}, p = {p:.2g}).")
    if n < 10:
        v.caveats.append(f"Only {n} values: the t-test assumes roughly normal data, which cannot be checked at this size.")
    elif stats.shapiro(d).pvalue < 0.01:
        v.caveats.append("The data are significantly non-normal (Shapiro–Wilk): the t-test is approximate; the median or a bootstrap may be more appropriate.")
    if p >= alpha and (hi - lo) > 0.5 * abs(claimed) > 0:
        v.status = "inconclusive"
        v.summary += " The interval is wide compared with the claimed value, so the data could not have rejected many nearby values either."
    return v


def check_difference_claim(a: np.ndarray, b: np.ndarray, claim: str = "differ", alpha: float = 0.05) -> Verdict:
    (aa,), (bb,) = _arrays(a, minimum=3), _arrays(b, minimum=3)
    if claim not in ("differ", "a larger", "a smaller", "equal"):
        raise ClaimError("claim must be 'differ', 'a larger', 'a smaller' or 'equal'.")
    res = stats.ttest_ind(aa, bb, equal_var=False)
    diff = float(aa.mean() - bb.mean())
    va, vb = aa.var(ddof=1) / len(aa), bb.var(ddof=1) / len(bb)
    se = math.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(aa) - 1) + vb ** 2 / (len(bb) - 1))
    tcrit = stats.t.ppf(1 - alpha / 2, dof)
    lo, hi = diff - tcrit * se, diff + tcrit * se
    pooled = math.sqrt(((len(aa) - 1) * aa.var(ddof=1) + (len(bb) - 1) * bb.var(ddof=1)) / (len(aa) + len(bb) - 2))
    d = diff / pooled if pooled > 0 else float("inf")
    p_two = float(res.pvalue)
    v = Verdict("difference of two groups", "inconclusive", "", {"difference of means": diff, "CI low": lo, "CI high": hi, "Welch t": float(res.statistic), "p (two-sided)": p_two, "Cohen d": d})
    if claim == "differ":
        v.status = "supported" if p_two < alpha else "not supported"
        v.summary = f"{'Supported' if p_two < alpha else 'Not supported'}: the means differ by {diff:+.4g} (95% interval [{lo:.4g}, {hi:.4g}], Welch p = {p_two:.2g}, Cohen d = {d:.2f})."
    elif claim in ("a larger", "a smaller"):
        sign = 1 if claim == "a larger" else -1
        p_one = p_two / 2 if sign * diff > 0 else 1 - p_two / 2
        v.evidence["p (one-sided)"] = p_one
        v.status = "supported" if p_one < alpha else "not supported"
        v.summary = f"{'Supported' if p_one < alpha else 'Not supported'}: {claim} — the means differ by {diff:+.4g} (one-sided p = {p_one:.2g}, 95% interval for the difference [{lo:.4g}, {hi:.4g}])."
    else:
        v.status = "supported" if p_two >= alpha else "not supported"
        v.summary = (f"Not rejected, but this is not evidence of equality: p = {p_two:.2g}; the difference {diff:+.4g} could be anywhere in [{lo:.4g}, {hi:.4g}]. 'No significant difference' only shows the data cannot tell, unless that whole interval is small enough to be called equal." if p_two >= alpha else
                     f"Not supported: the means differ by {diff:+.4g} (p = {p_two:.2g}).")
        if p_two >= alpha:
            v.status = "inconclusive"
    if min(len(aa), len(bb)) < 8:
        v.caveats.append("A group has fewer than 8 values: the t-test is sensitive to non-normality at this size.")
    return v


def check_trend_claim(x: np.ndarray, y: np.ndarray, direction: str = "increasing", alpha: float = 0.05) -> Verdict:
    x, y = _arrays(x, y, minimum=5)
    if direction not in ("increasing", "decreasing"):
        raise ClaimError("direction must be 'increasing' or 'decreasing'.")
    rho, p = stats.spearmanr(x, y)
    ts = stats.theilslopes(y, x, 1 - alpha)
    slope, lo, hi = float(ts[0]), float(ts[2]), float(ts[3])
    sgn = 1 if direction == "increasing" else -1
    ok = sgn * rho > 0 and p < alpha
    v = Verdict("trend", "supported" if ok else ("not supported" if sgn * rho < 0 and p < alpha else "inconclusive"), "", {"Spearman rho": float(rho), "p": float(p), "Theil–Sen slope": slope, "slope CI low": lo, "slope CI high": hi})
    if v.status == "supported":
        v.summary = f"Supported: y is {direction} with x (Spearman ρ = {rho:+.2f}, p = {p:.2g}; Theil–Sen slope {slope:.4g}, 95% interval [{lo:.4g}, {hi:.4g}])."
    elif v.status == "not supported":
        v.summary = f"Not supported: the trend is the opposite way (Spearman ρ = {rho:+.2f}, p = {p:.2g})."
    else:
        v.summary = f"Inconclusive: no significant monotonic trend (Spearman ρ = {rho:+.2f}, p = {p:.2g}); the slope could be anywhere in [{lo:.4g}, {hi:.4g}]."
    v.caveats.append("A monotonic trend is not a straight line: a Spearman correlation says the order is preserved, nothing about linearity.")
    return v


def check_model_claim(x: np.ndarray, y: np.ndarray, model: str, params: dict[str, float], sigma: float | None = None, alpha: float = 0.05) -> Verdict:
    x, y = _arrays(x, y, minimum=6)
    try:
        expr = safe_expression(model, ["x", *params])
    except ExpressionError as exc:
        raise ClaimError(str(exc)) from None
    f = sp.lambdify(sp.Symbol("x"), expr.subs({sp.Symbol(k): v for k, v in params.items()}), "numpy")
    with np.errstate(all="ignore"):
        pred = np.broadcast_to(np.asarray(f(x), dtype=float), x.shape)
    if not np.all(np.isfinite(pred)):
        raise ClaimError("The model is not finite at some data points.")
    r = y - pred
    n = len(x)
    ndof = n                                                          # parameters are stated, not fitted
    sig = sigma if sigma else float(r.std(ddof=0))
    chi2 = float(np.sum((r / sig) ** 2))
    p = float(stats.chi2.sf(chi2, ndof)) if sigma else float("nan")
    signs = np.sign(r)
    signs = signs[signs != 0]
    n1, n2 = int(np.sum(signs > 0)), int(np.sum(signs < 0))
    runs = 1 + int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 1
    mu = 2 * n1 * n2 / (n1 + n2) + 1 if n1 + n2 else 1
    var = (mu - 1) * (mu - 2) / (n1 + n2 - 1) if n1 + n2 > 1 else 1.0
    zr = (runs - mu) / math.sqrt(var) if var > 0 else 0.0
    p_runs = float(2 * stats.norm.sf(abs(zr)))
    v = Verdict("model", "inconclusive", "", {"chi²": chi2, "degrees of freedom": float(ndof), "reduced chi²": chi2 / ndof, "p (chi²)": p, "runs-test p": p_runs, "residual mean": float(r.mean()), "residual sd": float(r.std(ddof=1))})
    if sigma:
        good = p >= alpha and p_runs >= alpha
        v.status = "supported" if good else "not supported"
        v.summary = (f"Supported: the data are consistent with the stated model (χ² = {chi2:.1f} for {ndof} points, reduced χ² = {chi2 / ndof:.2f}, p = {p:.2g}; residual runs test p = {p_runs:.2g})." if good else
                     f"Not supported: χ² = {chi2:.1f} for {ndof} points (reduced {chi2 / ndof:.2f}, p = {p:.2g}); runs-test p = {p_runs:.2g}." + (" The residuals are in long runs of one sign: the model misses structure." if p_runs < alpha else ""))
    else:
        v.status = "supported" if p_runs >= alpha else "not supported"
        v.summary = (f"Without a stated measurement uncertainty χ² cannot be tested. The residual scatter is {r.std(ddof=1):.3g}; the runs test finds {'no' if p_runs >= alpha else 'significant'} systematic structure (p = {p_runs:.2g})." + (" Give σ for a χ² test." if p_runs >= alpha else " The model misses structure in the data."))
        v.status = "inconclusive" if p_runs >= alpha else "not supported"
    if n > 8 and stats.shapiro(r).pvalue < 0.01:
        v.caveats.append("The residuals are significantly non-normal (Shapiro–Wilk).")
    return v


# ------------------------------------------------------------------------------------------ verify the checker

def verify_checker(n_sim: int = 400, seed: int = 0) -> CheckList:
    ck = CheckList()
    rng = np.random.default_rng(seed)
    lo_b, hi_b = (v / n_sim for v in stats.binom.interval(0.99, n_sim, 0.05))
    # true scaling claim: rejection ≈ alpha ; false claim: high power
    rej_true = rej_false = 0
    x = np.linspace(1, 20, 25)
    for _ in range(n_sim):
        y = 2.0 * x ** 2.0 * np.exp(rng.normal(0, 0.08, x.size))
        rej_true += check_scaling_claim(x, y, 2.0).status == "not supported"
        rej_false += check_scaling_claim(x, y, 2.3).status == "not supported"
    ck.add(f"a TRUE scaling claim (y ∝ x², noisy data) is wrongly rejected about 5% of the time (99% binomial interval [{lo_b:.3f}, {hi_b:.3f}] over {n_sim} data sets)", lo_b <= rej_true / n_sim <= hi_b, f"wrongly rejected {rej_true / n_sim:.3f}")
    ck.add("a FALSE scaling claim (exponent 2.3 when the truth is 2) is rejected almost always (power ≥ 0.9)", rej_false / n_sim >= 0.9, f"rejected {rej_false / n_sim:.3f}")
    rt = rf = 0
    for _ in range(n_sim):
        d = rng.normal(5.0, 1.0, 20)
        rt += check_mean_claim(d, 5.0).status == "not supported"
        rf += check_mean_claim(d, 5.8).status == "not supported"
    ck.add("a TRUE mean claim is wrongly rejected about 5% of the time", lo_b <= rt / n_sim <= hi_b, f"wrongly rejected {rt / n_sim:.3f}")
    ck.add("a FALSE mean claim (0.8 σ off, n = 20) is rejected with high power (≥ 0.8)", rf / n_sim >= 0.8, f"rejected {rf / n_sim:.3f}")
    rd = 0
    for _ in range(n_sim):
        rd += check_difference_claim(rng.normal(0, 1, 15), rng.normal(0, 1, 15), "differ").status == "supported"
    ck.add("two samples from the SAME distribution are called different about 5% of the time (Welch)", lo_b <= rd / n_sim <= hi_b, f"called different {rd / n_sim:.3f}")
    # dimension propagation on formulas with known dimensions
    pend = check_numeric_claim("2*pi*sqrt(L/g)", [Variable("L", 2.0, "m"), Variable("g", 9.80665, "m/s^2")], 2.8365, "s", 0.005)
    ck.add("T = 2π√(L/g) for L = 2 m: 2.8365 s is consistent", pend.status == "consistent", pend.summary)
    wrong = check_numeric_claim("2*pi*sqrt(L/g)", [Variable("L", 2.0, "m"), Variable("g", 9.80665, "m/s^2")], 0.4515, "s", 0.005)
    ck.add("a claim that is off by exactly 2π is rejected and the factor is named", wrong.status == "not supported" and "2π" in wrong.summary, wrong.summary[:200])
    bad_unit = check_numeric_claim("2*pi*sqrt(L/g)", [Variable("L", 2.0, "m"), Variable("g", 9.80665, "m/s^2")], 2.84, "m", 0.01)
    ck.add("the same value claimed in metres is dimensionally impossible", bad_unit.status == "invalid", bad_unit.summary[:160])
    mixed = check_numeric_claim("L + t", [Variable("L", 2.0, "m"), Variable("t", 3.0, "s")], 5.0, "m", 0.01)
    ck.add("adding a length to a time is refused, naming both", mixed.status == "invalid" and "length" in mixed.summary and "time" in mixed.summary, mixed.summary[:160])
    prefix = check_numeric_claim("m*v**2/2", [Variable("m", 2.0, "g"), Variable("v", 3.0, "m/s")], 9.0, "J", 0.01)
    ck.add("a gram taken for a kilogram is diagnosed as a power of ten (kinetic energy of 2 g at 3 m/s is 0.009 J, not 9 J)", prefix.status == "not supported" and "power of ten" in prefix.summary, prefix.summary[:200])
    unc = check_numeric_claim("a*b", [Variable("a", 2.0, "m", 0.02), Variable("b", 3.0, "m", 0.03)], 6.2, "m^2", 0.0)
    ck.add("with uncertainties the claim is judged by a z-score: 6.2 against 6.00 ± 0.085 is 2.3σ away: not supported", unc.status == "not supported" and abs(float(unc.evidence["z"])) > 2, unc.summary[:200])
    return ck
