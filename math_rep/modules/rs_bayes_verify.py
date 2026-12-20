"""
Research tools, part 2: VERIFYING THE BAYESIAN TOOLS -- Streamlit-free. The app reports posterior means, credible intervals, effective sample sizes and R-hat. This module asks the question those numbers cannot answer about themselves: is the machinery that produced them CORRECT? Every test has a known right answer:
  * THE DIAGNOSTICS. `integrated_time` is run on AR(1) series whose autocorrelation time is known in closed form, τ = (1 + φ)/(1 − φ); `split_rhat` on independent chains (must be ≈ 1) and on chains with different means (must be far above 1.01-1.05); the effective sample size is N/τ by definition.
  * THE SAMPLER AGAINST THE EXACT POSTERIOR. For a linear model with Gaussian noise of known σ and normal priors the posterior is Gaussian and available in closed form (the conjugate update). The ensemble sampler of modules/mcmc.py is run on the same data; its posterior mean must lie within a few Monte Carlo standard errors (σ_post/√ESS) of the exact one, and its covariance within a few per cent.
  * SIMULATION-BASED CALIBRATION (Talts et al. 2018). Draw θ* from the PRIOR, simulate data from θ*, compute the posterior, and record the rank of θ* among L posterior draws. If inference is exact, the ranks over many repetitions are UNIFORM on {0, …, L}, whatever the model and prior -- an end-to-end test of prior, likelihood, sampler and post-processing together. Uniformity is tested by a χ² test on the rank histogram;
    a U-shaped histogram means over-confident posteriors, a hump under-confident, a tilt a bias. Because a test that cannot fail proves nothing, the calibration is also run on a DELIBERATELY BROKEN posterior (draws shrunk towards the mean, i.e. too narrow) and must be rejected.
  * FREQUENTIST COVERAGE. With a weak prior and many repeated data sets from one fixed truth, the 68% and 95% credible intervals must contain the truth about 68% and 95% of the time (within the binomial confidence interval for the number of repetitions): for the MCMC tool and for the conjugate Normal-Inverse-Gamma regression of modules/statistical_inference.py, whose posterior is also compared with an independent implementation of the closed-form update.
"""
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from math_rep.modules import mcmc as mc
from math_rep.modules import statistical_inference as si
from math_rep.modules.quantum_common import CheckList


class VerifyError(ValueError):
    """Bad input to a verification tool; the message says what to change."""


# ------------------------------------------------------------------------------------------ diagnostics

def check_diagnostics(seed: int = 0) -> CheckList:
    ck = CheckList()
    rng = np.random.default_rng(seed)
    phi, steps, walkers = 0.9, 40000, 8
    tau_true = (1 + phi) / (1 - phi)
    chain = np.empty((steps, walkers, 1))
    e = rng.normal(size=(steps, walkers))
    chain[0, :, 0] = e[0] / math.sqrt(1 - phi ** 2)
    for t in range(1, steps):
        chain[t, :, 0] = phi * chain[t - 1, :, 0] + e[t]
    tau, reliable = mc.integrated_time(chain)
    ck.add(f"integrated autocorrelation time of an AR(1) series with φ = {phi}: τ = (1 + φ)/(1 − φ) = {tau_true:.1f}", abs(float(tau[0]) - tau_true) < 0.15 * tau_true and reliable, f"estimated {float(tau[0]):.2f}, exact {tau_true:.2f}, reliable = {reliable}")
    white = rng.normal(size=(20000, 8, 1))
    tau_w, _ = mc.integrated_time(white)
    ck.add("independent draws have τ ≈ 1 (the effective sample size equals the number of draws)", abs(float(tau_w[0]) - 1.0) < 0.1, f"τ = {float(tau_w[0]):.3f}")
    ess = steps * walkers / float(tau[0])
    ck.add("effective sample size = N/τ (by definition), and it is far below N for a slowly mixing chain", ess < 0.2 * steps * walkers, f"N = {steps * walkers}, ESS = {ess:.0f}")
    rh_iid = float(mc.split_rhat(white)[0])
    ck.add("split-R̂ of independent chains is 1 within sampling error (< 1.02)", rh_iid < 1.02, f"R̂ = {rh_iid:.4f}")
    bad = rng.normal(size=(2000, 8, 1)) + (np.arange(8) % 2 * 3.0)[None, :, None]               # four walkers centred at 0, four at 3
    rh_bad = float(mc.split_rhat(bad)[0])
    ck.add("split-R̂ of chains stuck in different places is far above the 1.05 warning level", rh_bad > 1.5, f"R̂ = {rh_bad:.3f}")
    trend = rng.normal(size=(2000, 8, 1)) + np.linspace(0, 4, 2000)[:, None, None]
    ck.add("split-R̂ detects a non-stationary chain (a drifting mean) even when all walkers drift together", float(mc.split_rhat(trend)[0]) > 1.05, f"R̂ = {float(mc.split_rhat(trend)[0]):.3f}")
    return ck


# ------------------------------------------------------------------------------------------ exact posterior

def exact_linear_posterior(xs: np.ndarray, ys: np.ndarray, sigma: float, prior_mean: np.ndarray, prior_sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Posterior (mean, covariance) of (a, b) in y = a + b x with N(0, σ²) noise (σ known) and independent normal priors."""
    design = np.stack([np.ones_like(xs), xs], axis=1)
    prec = design.T @ design / sigma ** 2 + np.diag(1.0 / prior_sd ** 2)
    cov = np.linalg.inv(prec)
    mean = cov @ (design.T @ ys / sigma ** 2 + prior_mean / prior_sd ** 2)
    return mean, cov


def _linear_data(rng: np.random.Generator, theta: np.ndarray, n: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, 1.0, n)
    return xs, theta[0] + theta[1] * xs + rng.normal(0, sigma, n)


def mcmc_vs_exact(seed: int = 3, n: int = 15, sigma: float = 0.3, steps: int = 6000) -> tuple[CheckList, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    xs, ys = _linear_data(rng, np.array([1.0, 2.0]), n, sigma)
    prior = {"a": mc.Prior("normal", 0.0, 5.0), "b": mc.Prior("normal", 0.0, 5.0)}
    post = mc.sample_posterior(xs, ys, "a + b*x", ["a", "b"], sigma=sigma, steps=steps, priors=prior, seed=seed)
    mean, cov = exact_linear_posterior(xs, ys, sigma, np.zeros(2), np.full(2, 5.0))
    sd = np.sqrt(np.diag(cov))
    est_mean = post.samples[:, :2].mean(axis=0)
    est_cov = np.cov(post.samples[:, :2], rowvar=False)
    mcse = sd / np.sqrt(np.maximum(post.ess[:2], 1.0))
    z = np.abs(est_mean - mean) / mcse
    ck = CheckList()
    ck.add("the sampler's posterior means agree with the exact conjugate means within 4 Monte Carlo standard errors (σ_post/√ESS)", bool(np.all(z < 4.0)), f"exact {np.round(mean, 4).tolist()}, sampled {np.round(est_mean, 4).tolist()}, |difference|/MCSE = {np.round(z, 2).tolist()} (ESS {np.round(post.ess[:2]).astype(int).tolist()})")
    ratio = np.sqrt(np.diag(est_cov)) / sd
    corr_exact = cov[0, 1] / (sd[0] * sd[1])
    corr_est = est_cov[0, 1] / math.sqrt(est_cov[0, 0] * est_cov[1, 1])
    ck.add("the sampled standard deviations are within 5% of the exact ones and the correlation within 0.03", bool(np.all(np.abs(ratio - 1) < 0.05)) and abs(corr_est - corr_exact) < 0.03, f"sd ratios {np.round(ratio, 4).tolist()}; correlation sampled {corr_est:.4f}, exact {corr_exact:.4f}")
    ck.add("the sampler reports itself converged (R̂ < 1.05, a reliable τ)", bool(np.all(post.rhat[:2] < 1.05)) and post.tau_reliable, f"R̂ = {np.round(post.rhat[:2], 4).tolist()}, τ = {np.round(post.tau[:2], 1).tolist()}")
    return ck, {"exact_mean": mean, "sampled_mean": est_mean, "exact_sd": sd, "sampled_sd": np.sqrt(np.diag(est_cov))}


# ------------------------------------------------------------------------------------------ simulation-based calibration

@dataclass
class SBCResult:
    kind: str
    names: list[str]
    ranks: np.ndarray                 # (n_sims, D) integers 0..L
    L: int
    n_sims: int
    p_values: np.ndarray
    histograms: np.ndarray            # (D, bins)
    bins: int
    checks: CheckList = field(default_factory=CheckList)


def _chi2_uniform(ranks: np.ndarray, L: int, bins: int) -> tuple[float, np.ndarray]:
    edges = np.linspace(0, L + 1, bins + 1)
    hist, _ = np.histogram(ranks, bins=edges)
    expected = np.diff(edges) / (L + 1) * len(ranks)                                   # unequal bin widths are allowed for
    chi2 = float(np.sum((hist - expected) ** 2 / expected))
    return float(stats.chi2.sf(chi2, bins - 1)), hist


def sbc(kind: str = "conjugate", n_sims: int = 200, seed: int = 0, L: int = 49, bins: int = 5, distort: float = 1.0, steps: int = 1000,
        progress: Callable[[float], None] | None = None) -> SBCResult:
    """Simulation-based calibration of the linear-Gaussian model y = a + b x (σ known) with N(0, 2²) priors. kind = 'conjugate' (exact posterior draws, fast: tests the method and this module) or 'mcmc' (the app's sampler). `distort` < 1 shrinks the posterior draws towards their mean: a
    deliberately over-confident 'posterior' that the test must reject."""
    if kind not in ("conjugate", "mcmc"):
        raise VerifyError("kind must be 'conjugate' or 'mcmc'.")
    if not 20 <= n_sims <= 2000:
        raise VerifyError("Use between 20 and 2000 simulations.")
    if not 0.05 <= distort <= 3.0:
        raise VerifyError("distort must lie between 0.05 and 3.")
    rng = np.random.default_rng(seed)
    n, sigma, prior_sd = 10, 0.5, 2.0
    ranks = np.empty((n_sims, 2), dtype=int)
    prior = {"a": mc.Prior("normal", 0.0, prior_sd), "b": mc.Prior("normal", 0.0, prior_sd)}
    for s in range(n_sims):
        theta = rng.normal(0.0, prior_sd, 2)
        xs, ys = _linear_data(rng, theta, n, sigma)
        if kind == "conjugate":
            mean, cov = exact_linear_posterior(xs, ys, sigma, np.zeros(2), np.full(2, prior_sd))
            draws = rng.multivariate_normal(mean, cov, size=L)
        else:
            post = mc.sample_posterior(xs, ys, "a + b*x", ["a", "b"], sigma=sigma, steps=steps, priors=prior, seed=int(rng.integers(1 << 30)))
            chain = post.chain[post.burn:, :, :2]
            thin = max(1, int(math.ceil(float(np.max(post.tau)))))
            w = chain.shape[1]
            picks = [(j % w, (j // w) * thin) for j in range(L)]
            if max(t for _, t in picks) >= chain.shape[0]:
                raise VerifyError("The chain is too short to take that many thinned draws: raise the steps.")
            draws = np.array([chain[t, wk, :] for wk, t in picks])
        if distort != 1.0:
            m = draws.mean(axis=0)
            draws = m + distort * (draws - m)
        ranks[s] = np.sum(draws < theta[None, :], axis=0)
        if progress:
            progress((s + 1) / n_sims)
    pv, hist = zip(*[_chi2_uniform(ranks[:, d], L, bins) for d in range(2)])
    res = SBCResult(kind, ["a", "b"], ranks, L, n_sims, np.array(pv), np.array(hist), bins)
    broken = distort != 1.0
    if broken:
        res.checks.add("a deliberately over-confident posterior (draws shrunk towards their mean) is REJECTED by the calibration test: the test has power", bool(np.all(res.p_values < 0.01)), f"χ² p-values {np.round(res.p_values, 5).tolist()}; rank histograms {res.histograms.tolist()}")
    else:
        res.checks.add("the ranks of the true parameters are uniform on {0, …, L} (χ² test, p > 0.01 for each parameter; a correct sampler fails this by chance once in a hundred runs)", bool(np.all(res.p_values > 0.01)), f"p-values {np.round(res.p_values, 3).tolist()}; histograms over {bins} bins: {res.histograms.tolist()}")
        mean_rank = ranks.mean(axis=0) / L
        se = math.sqrt(1 / (12 * n_sims))
        res.checks.add("the mean normalised rank is 1/2 (no bias)", bool(np.all(np.abs(mean_rank - 0.5) < 4 * se)), f"mean ranks {np.round(mean_rank, 3).tolist()}, standard error {se:.3f}")
    return res


# ------------------------------------------------------------------------------------------ coverage

def _binomial_interval(n: int, p: float, conf: float = 0.99) -> tuple[float, float]:
    lo, hi = stats.binom.interval(conf, n, p)
    return lo / n, hi / n


def coverage_mcmc(n_rep: int = 80, seed: int = 5, steps: int = 800, progress: Callable[[float], None] | None = None) -> CheckList:
    rng = np.random.default_rng(seed)
    truth, sigma, n = np.array([1.0, 2.0]), 0.3, 12
    prior = {"a": mc.Prior("normal", 0.0, 10.0), "b": mc.Prior("normal", 0.0, 10.0)}
    hit68 = np.zeros(2)
    hit95 = np.zeros(2)
    for r in range(n_rep):
        xs, ys = _linear_data(rng, truth, n, sigma)
        post = mc.sample_posterior(xs, ys, "a + b*x", ["a", "b"], sigma=sigma, steps=steps, priors=prior, seed=int(rng.integers(1 << 30)))
        for d, s in enumerate(post.summaries[:2]):
            hit68[d] += s.lo68 <= truth[d] <= s.hi68
            hit95[d] += s.lo95 <= truth[d] <= s.hi95
        if progress:
            progress((r + 1) / n_rep)
    ck = CheckList()
    for level, hits in ((0.68, hit68), (0.95, hit95)):
        lo, hi = _binomial_interval(n_rep, level)
        frac = hits / n_rep
        ck.add(f"{level:.0%} credible intervals contain the truth {level:.0%} of the time (inside the 99% binomial interval [{lo:.2f}, {hi:.2f}] for {n_rep} repetitions)", bool(np.all((frac >= lo) & (frac <= hi))), f"coverage of a and b: {np.round(frac, 3).tolist()}")
    return ck


def conjugate_regression_checks(seed: int = 7, n_rep: int = 600) -> CheckList:
    """The Normal-Inverse-Gamma regression of statistical_inference.py: against an independent implementation of the closed-form update, and by coverage."""
    ck = CheckList()
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 5, 12)
    ys = 1.5 + 0.8 * xs + rng.normal(0, 0.4, xs.size)
    lam = 1e-6
    res = si.bayesian_linear_regression(list(xs), list(ys), "polynomial", 1, prior_precision=lam)
    if res.error or len(res.parameters) != 2:
        ck.add("the conjugate regression ran", False, str(res.error))
        return ck
    design = np.stack([xs, np.ones_like(xs)], axis=1)               # columns in the order [x, 1] (highest power first, as the module documents)
    lam_n = design.T @ design + lam * np.eye(2)
    mu = np.linalg.solve(lam_n, design.T @ ys)
    a_n = 1e-3 + len(xs) / 2
    b_n = 1e-3 + 0.5 * (ys @ ys - mu @ lam_n @ mu)
    se = np.sqrt(b_n / a_n * np.diag(np.linalg.inv(lam_n)))
    got = np.array([[p.posterior_mean, p.posterior_std] for p in res.parameters])
    ck.add("the posterior means and standard deviations equal an independent implementation of the Normal-Inverse-Gamma update", bool(np.allclose(got[:, 0], mu, rtol=1e-9) and np.allclose(got[:, 1], se, rtol=1e-9)), f"means {np.round(got[:, 0], 6).tolist()} vs {np.round(mu, 6).tolist()}; sds {np.round(got[:, 1], 6).tolist()} vs {np.round(se, 6).tolist()}")
    ols = np.linalg.lstsq(design, ys, rcond=None)[0]
    ck.add("with this diffuse prior the posterior mean is the least-squares estimate (to 1e-5)", bool(np.allclose(mu, ols, atol=1e-5)), f"max difference {float(np.max(np.abs(mu - ols))):.1e}")
    n_obs, p_par = len(xs), 2
    nu = 2 * (1e-3 + n_obs / 2)
    t_app = stats.t.ppf(0.975, nu)
    # The app's prior is a proper Normal-Inverse-Gamma with shape a0 ≈ 0, so the posterior shape is a0 + n/2, not (n − p)/2 as under the reference prior (flat in β, 1/σ² for σ²).
    # Its intervals are therefore EXACT Bayesian intervals for that prior, but as frequentist intervals they are narrower than the t-interval by √((n − p)/n); the coverage this implies is a closed form:
    scale = t_app * math.sqrt((n_obs - p_par) / n_obs)
    predicted = float(stats.t.cdf(scale, n_obs - p_par) - stats.t.cdf(-scale, n_obs - p_par))
    ref_predicted = 0.95
    truth = np.array([0.8, 1.5])
    hits = np.zeros(2)
    pred_hits = 0
    for _ in range(n_rep):
        y = truth[1] + truth[0] * xs + rng.normal(0, 0.4, xs.size)
        r = si.bayesian_linear_regression(list(xs), list(y), "polynomial", 1, credible_level=0.95)
        for d, p in enumerate(r.parameters):
            hits[d] += p.credible_lower <= truth[d] <= p.credible_upper
        y_new = truth[1] + truth[0] * 2.5 + rng.normal(0, 0.4)
        m, lo, hi = r.posterior_predictive_fn(np.array([2.5, 1.0]))               # type: ignore[operator]
        pred_hits += lo <= y_new <= hi
    lo_c, hi_c = _binomial_interval(n_rep, predicted)
    ck.add(f"the 95% credible intervals for slope and intercept have exactly the frequentist coverage that the app's prior implies, {predicted:.4f} at n = {n_obs} (not 95%): inside the 99% binomial interval [{lo_c:.3f}, {hi_c:.3f}] over {n_rep} data sets", bool(np.all((hits / n_rep >= lo_c) & (hits / n_rep <= hi_c))),
           f"observed {np.round(hits / n_rep, 3).tolist()}; the shortfall of {ref_predicted - predicted:.1%} comes from the prior's shape parameter (n/2 instead of (n − p)/2), not from arithmetic: the posterior formulas were verified above and shrink to nominal as n grows")
    ck.add("posterior-predictive intervals for a new observation have the same implied coverage", lo_c <= pred_hits / n_rep <= hi_c, f"observed {pred_hits / n_rep:.3f}, implied {predicted:.4f}")
    # the same intervals with a larger sample: the shortfall shrinks towards nominal, as the theory says
    big = 60
    xb = np.linspace(0, 5, big)
    hb = 0.0
    n_big = max(200, n_rep // 2)
    for _ in range(n_big):
        r = si.bayesian_linear_regression(list(xb), list(truth[1] + truth[0] * xb + rng.normal(0, 0.4, big)), "polynomial", 1, credible_level=0.95)
        hb += r.parameters[0].credible_lower <= truth[0] <= r.parameters[0].credible_upper
    sc = stats.t.ppf(0.975, 2 * (1e-3 + big / 2)) * math.sqrt((big - 2) / big)
    pred_big = float(stats.t.cdf(sc, big - 2) - stats.t.cdf(-sc, big - 2))
    lo_b, hi_b = _binomial_interval(n_big, pred_big)
    ck.add(f"at n = {big} the implied coverage is {pred_big:.4f} (the shortfall has shrunk from {ref_predicted - predicted:.1%} to {ref_predicted - pred_big:.1%}) and the observed coverage agrees", lo_b <= hb / n_big <= hi_b, f"observed {hb / n_big:.3f} over {n_big} data sets, binomial interval [{lo_b:.3f}, {hi_b:.3f}]")
    return ck


def run_suite(quick: bool = True, progress: Callable[[float], None] | None = None) -> dict[str, CheckList]:
    """Everything above, in order. quick=True uses the smaller repetition counts (a minute); False the larger ones."""
    out: dict[str, CheckList] = {}
    out["Diagnostics against closed forms (AR(1), R̂)"] = check_diagnostics()
    out["Sampler against the exact conjugate posterior"] = mcmc_vs_exact()[0]
    out["Calibration of the exact posterior (the method itself)"] = sbc("conjugate", 300).checks
    out["Calibration of a deliberately over-confident posterior (the test must fail it)"] = sbc("conjugate", 300, distort=0.6).checks
    out["Simulation-based calibration of the MCMC sampler"] = sbc("mcmc", 60 if quick else 150, progress=progress).checks
    out["Coverage of the MCMC credible intervals"] = coverage_mcmc(60 if quick else 150)
    out["Conjugate Bayesian regression"] = conjugate_regression_checks(n_rep=300 if quick else 800)
    return out
