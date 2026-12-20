"""Cross-cutting research tools: sensitivity and surrogates, Bayesian verification, spectral analysis, units and ingestion, digitizer, claim checker, JAX backend."""
import math
import os

import numpy as np
import pytest
import sympy as sp

from math_rep.modules import rs_backend as rb
from math_rep.modules import rs_bayes_verify as bv
from math_rep.modules import rs_claims as rc
from math_rep.modules import rs_digitize as rd
from math_rep.modules import rs_ingest as ri
from math_rep.modules import rs_links as rl
from math_rep.modules import rs_plots as plots
from math_rep.modules import rs_sensitivity as rs
from math_rep.modules import rs_spectral as rsp
from math_rep.modules import rs_units as ru
from math_rep.modules import palette
from math_rep.modules.dimensional_analysis import _dimension_vector
from math_rep.modules.units_checker import parse_unit as legacy_parse
from sympy.physics.units.systems.si import SI


def failed(ck):
    return [(c.label, c.detail) for c in ck.checks if not c.passed]


# ------------------------------------------------------------------------------------------ backend

def test_backend_numpy_route_and_cross_check(monkeypatch):
    monkeypatch.setenv("MRS_JAX", "off")
    rb.reset()
    try:
        assert not rb.jax_available() and "NumPy" in rb.describe()
        x, y = sp.symbols("x y")
        f, used = rb.compile_model(x ** 2 + sp.sin(y), ["x", "y"])
        assert used == "numpy" and np.allclose(f(np.array([[2.0, 0.0], [1.0, math.pi / 2]])), [4.0, 2.0])
        g, _ = rb.gradient_model(x ** 2 * y, ["x", "y"])
        assert np.allclose(g(np.array([[3.0, 2.0]])), [[12.0, 9.0]])
        assert not failed(rb.cross_check().checks)
        with pytest.raises(rb.BackendError):
            rb.compile_model(x, ["x"], "jax")
        with pytest.raises(rb.BackendError):
            rb.compile_model(x + y, ["x"])
    finally:
        monkeypatch.delenv("MRS_JAX", raising=False)
        rb.reset()


def test_backend_jax_agrees_with_numpy_when_installed():
    rb.reset()
    if not rb.jax_available():
        pytest.skip("JAX is not installed")
    cc = rb.cross_check()
    assert cc.backend == "jax" and not failed(cc.checks)
    x, y = sp.symbols("x y")
    fj, _ = rb.compile_model(sp.exp(x) * sp.cos(y), ["x", "y"], "jax")
    fn, _ = rb.compile_model(sp.exp(x) * sp.cos(y), ["x", "y"], "numpy")
    pts = np.random.default_rng(0).uniform(-2, 2, (50, 2))
    assert np.allclose(fj(pts), fn(pts), atol=1e-12)


# ------------------------------------------------------------------------------------------ sensitivity

@pytest.mark.parametrize("name", list(rs.BENCHMARKS))
def test_sobol_recovers_analytic_indices(name):
    bench = rs.BENCHMARKS[name]()
    r, ck = rs.benchmark_check(bench, 12)
    assert not failed(ck)
    assert np.all(np.abs(r.st - bench.st) < 0.06)


def test_ishigami_analytic_values():
    b = rs.ishigami()
    assert np.allclose(b.s1, [0.3139, 0.4424, 0.0], atol=1e-4) and np.allclose(b.st, [0.5576, 0.4424, 0.2437], atol=1e-4)


def test_morris_and_pce_exactness():
    assert not failed(rs.morris_linear_check())
    assert not failed(rs.pce_exactness_check())


def test_pce_reads_ishigami_indices_from_coefficients():
    b = rs.ishigami()
    p = rs.make_problem(b.expr, b.dists)
    pce = rs.fit_pce(p, 10, 1200)
    assert pce.loo_error < 1e-3 and np.allclose(pce.st, b.st, atol=0.01) and np.allclose(pce.s1, b.s1, atol=0.01)
    assert not failed(rs.surrogate_validation(p, pce))


def test_gp_on_a_smooth_model_and_input_errors():
    p = rs.make_problem("sin(x1) + 0.5*x2**2", {"x1": rs.Dist("uniform", -2, 2), "x2": rs.Dist("uniform", -1, 1)})
    gp = rs.fit_gp(p, 60)
    assert not failed(gp.checks) and not failed(rs.surrogate_validation(p, gp))
    with pytest.raises(rs.SensitivityError):
        rs.make_problem("x1 + x2", {"x1": rs.Dist("uniform", 0, 1)})                      # x2 not declared
    with pytest.raises(rs.SensitivityError):
        rs.make_problem("x1", {"x1": rs.Dist("uniform", 1, 0)})
    with pytest.raises(rs.SensitivityError):
        rs.make_problem("x1 + x2", {"x1": rs.Dist("uniform", 0, 1), "x2": rs.Dist("uniform", 0, 1), "x3": rs.Dist("uniform", 0, 1)})   # x3 unused
    with pytest.raises(rs.SensitivityError):
        rs.sobol_indices(rs.make_problem("log(x1)", {"x1": rs.Dist("uniform", -1, 1)}), 8)                  # log of negative numbers: non-finite
    pole = rs.sobol_indices(rs.make_problem("1/x1", {"x1": rs.Dist("uniform", -1, 1)}), 8)               # finite everywhere sampled, but a pole in the range
    assert failed(pole.checks) and pole.extreme > 0.1


def test_derivative_bound_holds_for_a_uniform_model():
    b = rs.ishigami()
    p = rs.make_problem(b.expr, b.dists)
    sob = rs.sobol_indices(p, 12)
    d = rs.derivative_measures(p, 12, 0, sob)
    assert not failed(d.checks) and np.all(d.bound + 0.03 >= sob.st)


# ------------------------------------------------------------------------------------------ Bayesian verification

def test_diagnostics_and_sampler_against_exact():
    assert not failed(bv.check_diagnostics())
    ck, info = bv.mcmc_vs_exact()
    assert not failed(ck) and np.allclose(info["sampled_mean"], info["exact_mean"], atol=0.05)


def test_sbc_accepts_exact_and_rejects_broken_posteriors():
    ok = bv.sbc("conjugate", 300)
    assert not failed(ok.checks) and np.all(ok.p_values > 0.01)
    broken = bv.sbc("conjugate", 300, distort=0.6)
    assert not failed(broken.checks) and np.all(broken.p_values < 0.01)              # the broken posterior is rejected: the test has power
    wide = bv.sbc("conjugate", 300, distort=1.8)
    assert np.all(wide.p_values < 0.01)
    with pytest.raises(bv.VerifyError):
        bv.sbc("nonsense")


def test_sbc_of_the_mcmc_sampler_and_coverage():
    assert not failed(bv.sbc("mcmc", 40).checks)
    assert not failed(bv.coverage_mcmc(40))


def test_conjugate_regression_is_correct_and_calibrated():
    assert not failed(bv.conjugate_regression_checks(n_rep=300))


# ------------------------------------------------------------------------------------------ spectral

def test_spectral_checks():
    for name, ck in rsp.run_suite().items():
        assert not failed(ck), name


def test_peak_recovery_and_errors():
    t, y, truth = rsp.synth("two tones", 1024, 100.0, 0.2, 3)
    spec = rsp.periodogram(t, y, "flattop")
    peaks = rsp.find_peaks(spec, 2, t=t, y=y)
    assert abs(peaks[0].fit.freq - 7.3) < 4 * peaks[0].fit.freq_sd + 1e-3 and abs(peaks[1].fit.freq - 19.1) < 4 * peaks[1].fit.freq_sd + 1e-3
    with pytest.raises(rsp.SpectralError):
        rsp.periodogram(np.arange(5.0), np.arange(5.0))
    tu, yu, _ = rsp.synth("one tone", 512, 100.0, 0.1, 0, uneven=True)
    with pytest.raises(rsp.SpectralError):
        rsp.periodogram(tu, yu)
    with pytest.raises(rsp.SpectralError):
        rsp.periodogram(np.array([0, 1, 1, 2] * 8, dtype=float), np.arange(32.0))        # duplicate time stamps
    assert rsp.alias_candidates(3.0, 10.0)[0] == pytest.approx(7.0) or 13.0 in rsp.alias_candidates(3.0, 10.0)


# ------------------------------------------------------------------------------------------ units and ingestion

@pytest.mark.parametrize("u", ["m", "km", "mm/s", "kg*m/s^2", "N", "J", "W", "Pa", "Hz", "V", "ohm", "ft", "inch", "mph", "L", "min", "h", "day", "g", "m/s^2", "cm^3", "A", "K", "mol", "rad"])
def test_unit_parser_agrees_with_the_older_parser(u):
    mine = ru.parse_unit(u)
    old = legacy_parse(u)
    factor, _ = SI._collect_factor_and_dimension(old)
    old_dim = _dimension_vector(u)
    assert tuple(old_dim) == tuple(int(round(x)) for x in mine.dim)
    mass_exp = old_dim[1]
    assert math.isclose(float(factor) / 1000.0 ** mass_exp, mine.factor, rel_tol=1e-6)         # sympy's internal mass base is the gram


def test_unit_parser_extra_units_and_errors():
    assert ru.convert(1.0, "atm", "kPa") == pytest.approx(101.325)
    assert ru.convert(25.0, "°C", "K") == pytest.approx(298.15)
    assert ru.convert(212.0, "°F", "°C") == pytest.approx(100.0)
    assert ru.convert(1.0, "kWh", "J") == pytest.approx(3.6e6)
    assert ru.convert(1.0, "eV", "J") == pytest.approx(1.602176634e-19)
    assert ru.parse_unit("m s^-2").dim == ru.parse_unit("m/s^2").dim == ru.parse_unit("m/s²").dim
    assert ru.parse_unit("min").factor == 60 and ru.parse_unit("cd").dim[6] == 1               # exact names win over prefix readings
    for bad in ("furlong", "m/", "°C/m", "kg**", "m^"):
        with pytest.raises(ru.UnitError):
            ru.parse_unit(bad)
    with pytest.raises(ru.UnitError):
        ru.convert(1.0, "kPa", "m")


def test_ingest_sample_decimal_comma_units_and_missing():
    t = ri.parse_text(ri.SAMPLE)
    assert t.delimiter == ";" and t.decimal == "," and t.n_rows == 6 and not failed(t.checks)
    x, y, _, _ = ri.to_xy(t, "time", "pressure", "s", "Pa")
    assert np.allclose(x, [0, 0.01, 0.02, 0.04, 0.05]) and y[0] == pytest.approx(101300.0)              # the NA row is dropped from the pair
    assert t.column("temperature").in_unit("K")[0] == pytest.approx(293.15)
    assert not failed(ri.expect_dimension(t, "time", "s")) and failed(ri.expect_dimension(t, "pressure", "s"))
    with pytest.raises(ri.IngestError):
        t.column("pressure").in_unit("m")
    with pytest.raises(ri.IngestError):
        t.column("nope")


def test_ingest_formats_and_problems():
    t = ri.parse_text("t [s]\tV [mV]\n0\t1.5\n1\t2.5\n2\tx\n3\t4\n")
    assert t.delimiter == "\t" and any("neither numbers" in w for w in t.warnings) and t.column("V").n_missing == 1
    d = ri.parse_text("2024-01-01T00:00:00,5\n2024-01-01T00:00:10,6\n2024-01-01T00:00:20,7\n")
    assert not d.has_header and np.allclose(d.columns[0].values, [0, 10, 20])
    assert ri.parse_text("1 2\n3 4\n5 6\n").n_rows == 3
    r = ri.parse_text("a,b\n1,2\n3\n5,6,7\n")
    assert any("different number of fields" in w for w in r.warnings)
    with pytest.raises(ri.IngestError):
        ri.parse_text("a b\nx y\n")
    with pytest.raises(ri.IngestError):
        ri.parse_text("only one line")
    assert ri.split_header("Force, N") == ("Force", "N") and ri.split_header("rate (per day)")[1] == ""
    assert ri.time_axis_report(np.array([0.0, 1.0, 2.0, 3.0]))["even"] and not ri.time_axis_report(np.array([0.0, 1.0, 1.0, 3.0]))["monotonic"]
    assert "time" in ri.to_si_csv(t).splitlines()[0]


def test_ingest_excel_roundtrip(tmp_path):
    import pandas as pd
    p = tmp_path / "d.xlsx"
    pd.DataFrame({"x [cm]": [1, 2, 3], "y [N]": [4.0, 5.0, 6.5]}).to_excel(p, index=False)
    t = ri.parse_bytes(p.read_bytes(), "d.xlsx")
    assert np.allclose(t.column("x").si(), [0.01, 0.02, 0.03]) and t.column("y").unit_text == "N"
    with pytest.raises(ri.IngestError):
        ri.parse_bytes(b"not a workbook", "bad.xlsx")


# ------------------------------------------------------------------------------------------ digitizer

def test_digitizer_self_test_and_calibration_errors():
    assert not failed(rd.self_test())
    with pytest.raises(rd.DigitizeError):
        rd.calibrate([(0, 0, 0, 0), (1, 1, 1, 1)])
    with pytest.raises(rd.DigitizeError):
        rd.calibrate([(0, 0, 0, 1), (10, 0, 1, 1), (0, 10, 0, 10)], xlog=True)                 # x = 0 on a log axis
    with pytest.raises(rd.DigitizeError):
        rd.load_image(b"not an image")


def test_calibration_handles_a_rotated_scan():
    th = math.radians(7)
    def pix(x, y):                                           # data (x, y) to pixels with a 7-degree rotation and a flip of the row axis
        u, v = 100 + 40 * x, 400 - 40 * y
        return (100 + (u - 100) * math.cos(th) - (v - 400) * math.sin(th), 400 + (u - 100) * math.sin(th) + (v - 400) * math.cos(th))
    refs = [(*pix(x, y), x, y) for x, y in ((0, 0), (5, 0), (0, 5), (5, 5))]
    cal = rd.calibrate(refs)
    u, v = pix(2.5, 3.5)
    x, y = cal.to_data(np.array([u]), np.array([v]))
    assert abs(x[0] - 2.5) < 1e-9 and abs(y[0] - 3.5) < 1e-9 and cal.residual_px < 1e-9


# ------------------------------------------------------------------------------------------ claims

def test_dimension_propagation():
    x, y, t = sp.symbols("x y t")
    d = {"x": ru.parse_unit("m").dim, "y": ru.parse_unit("m").dim, "t": ru.parse_unit("s").dim}
    assert rc.expr_dimension(x / t, d) == ru.parse_unit("m/s").dim
    assert rc.expr_dimension(sp.sqrt(x * y), d) == ru.parse_unit("m").dim
    assert rc.expr_dimension(sp.sin(x / y), d) == tuple(0.0 for _ in ru.DIMS)
    with pytest.raises(rc.ClaimError):
        rc.expr_dimension(sp.sin(x), d)
    with pytest.raises(rc.ClaimError):
        rc.expr_dimension(x + t, d)


def test_numeric_claims_and_ratio_diagnosis():
    pend = [rc.Variable("L", 2.0, "m"), rc.Variable("g", 9.80665, "m/s^2")]
    assert rc.check_numeric_claim("2*pi*sqrt(L/g)", pend, 2.8365, "s", 0.005).status == "consistent"
    assert "2π" in rc.check_numeric_claim("2*pi*sqrt(L/g)", pend, 2.8375 / (2 * math.pi), "s", 0.005).summary
    assert rc.check_numeric_claim("2*pi*sqrt(L/g)", pend, 2.84, "kg").status == "invalid"
    assert "power of ten" in rc.diagnose_ratio(1000.0) and "1000" in rc.diagnose_ratio(1000.0)
    assert "π" in rc.diagnose_ratio(math.pi)
    with pytest.raises(rc.ClaimError):
        rc.check_numeric_claim("a*b", [rc.Variable("a", 1, "m")], 1, "m")                       # b has no value
    with pytest.raises(rc.ClaimError):
        rc.check_numeric_claim("T", [rc.Variable("T", 20, "°C")], 20, "K")                      # offset temperature in a formula
    withsd = rc.check_numeric_claim("a*b", [rc.Variable("a", 2.0, "m", 0.02), rc.Variable("b", 3.0, "m", 0.03)], 6.1, "m^2")
    assert withsd.status == "consistent" and abs(float(withsd.evidence["z"])) < 2


def test_data_claims():
    rng = np.random.default_rng(0)
    x = np.linspace(1, 20, 25)
    y = 2 * x ** 2 * np.exp(rng.normal(0, 0.05, x.size))
    assert rc.check_scaling_claim(x, y, 2.0).status == "supported" and rc.check_scaling_claim(x, y, 3.0).status == "not supported"
    curved = np.exp(0.3 * np.log(x) ** 2 + np.log(x))
    assert rc.check_scaling_claim(x, curved, float(np.polyfit(np.log(x), np.log(curved), 1)[0])).status == "inconclusive"
    assert rc.check_scaling_claim(x[:5], y[:5] * np.exp(rng.normal(0, 0.5, 5)), 2.0).status == "inconclusive"
    assert rc.check_mean_claim(rng.normal(5, 1, 30), 5.0).status == "supported" and rc.check_mean_claim(rng.normal(5, 1, 30), 7.0).status == "not supported"
    assert rc.check_difference_claim(rng.normal(0, 1, 40), rng.normal(2, 1, 40), "a smaller").status == "supported"
    assert rc.check_difference_claim(rng.normal(0, 1, 40), rng.normal(2, 1, 40), "a larger").status == "not supported"
    assert rc.check_trend_claim(x, x + rng.normal(0, 1, x.size), "increasing").status == "supported"
    assert rc.check_trend_claim(x, -x + rng.normal(0, 1, x.size), "increasing").status == "not supported"
    good = rc.check_model_claim(x, 3 * x + 1 + rng.normal(0, 0.5, x.size), "a*x + b", {"a": 3.0, "b": 1.0}, sigma=0.5)
    bad = rc.check_model_claim(x, 3 * x + 1 + 0.3 * x + rng.normal(0, 0.5, x.size), "a*x + b", {"a": 3.0, "b": 1.0}, sigma=0.5)
    assert good.status == "supported" and bad.status == "not supported"
    with pytest.raises(rc.ClaimError):
        rc.check_scaling_claim(x, -y, 2.0)
    with pytest.raises(rc.ClaimError):
        rc.check_mean_claim(np.array([1.0, 2.0]), 1.0)


def test_the_claim_checker_has_the_error_rates_it_claims():
    assert not failed(rc.verify_checker(300))


# ------------------------------------------------------------------------------------------ figures and links

def test_figures_and_links_build():
    b = rs.ishigami()
    p = rs.make_problem(b.expr, b.dists)
    r = rs.sobol_indices(p, 9)
    t, y, _ = rsp.synth("two tones")
    sp_ = rsp.periodogram(t, y)
    sp_.peaks = rsp.find_peaks(sp_, 2, t=t, y=y)
    f, tt, s = rsp.spectrogram(*rsp.synth("chirp", 4096)[:2])
    png, tr = rd._render("line")
    img = rd.load_image(png)
    cal = rd.calibrate(tr["refs"])
    mask = rd.colour_mask(img, tr["colour"], 60, tr["box"])
    ex = rd.extract_curve(mask, cal)
    sb = bv.sbc("conjugate", 100)
    figs = [plots.sobol_figure(r, (b.s1, b.st)), plots.morris_figure(rs.morris(p, 8)), plots.parity_figure(np.arange(5.0), np.arange(5.0), np.ones(5), "t"), plots.rank_figure(sb.histograms, sb.names, sb.bins, sb.n_sims),
            plots.spectrum_figure(sp_), plots.series_figure(t, y), plots.spectrogram_figure(f, tt, s), plots.digitized_figure(img, ex, mask), plots.scaling_figure(np.arange(1, 9.0), np.arange(1, 9.0) ** 2, 2.0, 1.8)]
    assert all(palette.describe_figure(fg) for fg in figs)
    assert rl.posterior_step() is not None and rl.fitting_step() is not None and rl.dimensional_step() is not None
