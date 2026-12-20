"""
🔬 Research tools -- the page. Seven tabs: Data (ingest a file or pasted text with units), Sensitivity & surrogates (Sobol', Morris, derivative bounds, polynomial chaos, Gaussian process), Verify Bayesian tools (diagnostics, sampler against the exact posterior, simulation-based calibration, coverage), Spectral analysis (periodogram, Welch, Lomb–Scargle, peak fits against the Cramér–Rao bound, spectrogram),
Plot digitizer, Claim checker, Backend & guide (the optional JAX backend). Every tool ends with the checks that were run on its result; every test has a known right answer. A dataset ingested on the first tab is offered to the others. The mathematics is in modules/rs_*.py (Streamlit-free, tested without a browser).
"""
import io
from collections.abc import Callable
from typing import Any

import numpy as np
import streamlit as st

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
from math_rep.modules.quantum_common import CheckList
from math_rep.ui.a11y import show_figure
from math_rep.ui.common import render_template_bar
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps

ICON = {"consistent": "✅", "supported": "✅", "not supported": "❌", "inconclusive": "❔", "invalid": "⛔"}


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in list(ss) if isinstance(k, str) and k.startswith("rs_") and k not in ("rs_store", "rs_table") and isinstance(ss[k], (str, int, float, bool))}


def _store() -> dict[str, Any]:
    return st.session_state.setdefault("rs_store", {})


def _run(label: str, key: str, fn: Callable[[Callable[[float], None]], Any], help_text: str = "") -> Any:
    """A button that runs `fn(progress)` and keeps the result in session state (a Streamlit button is True only on its own click)."""
    if st.button(label, key=f"rs_btn_{key}", help=help_text or None):
        bar = st.progress(0.0, text="Working…")
        try:
            def tick(p: float) -> None:
                bar.progress(min(max(p, 0.0), 1.0), text="Working…")
            _store()[key] = fn(tick)
            _store()[key + "_err"] = None
        except (rs.SensitivityError, bv.VerifyError, rsp.SpectralError, rd.DigitizeError, rc.ClaimError, ri.IngestError, ru.UnitError, rb.BackendError) as exc:
            _store()[key + "_err"] = str(exc)
        finally:
            bar.empty()
    if _store().get(key + "_err"):
        st.error(_store()[key + "_err"])
    return _store().get(key)


def _numbers(text: str) -> np.ndarray:
    parts = [p for p in text.replace(";", " ").replace(",", " ").split() if p]
    try:
        return np.array([float(p) for p in parts])
    except ValueError:
        raise rc.ClaimError("Enter numbers separated by spaces, commas or new lines.") from None


def _dataset_columns() -> ri.Table | None:
    return st.session_state.get("rs_table")


# ------------------------------------------------------------------------------------------ tab 1: data

def _data_tab() -> None:
    st.caption("Read a file or pasted text, find each column's unit from its header, and convert to SI. The result is offered to the Spectral analysis and Claim checker tabs.")
    c = st.columns([2, 1])
    up = c[0].file_uploader("A CSV, TSV, text or Excel file", type=["csv", "tsv", "txt", "dat", "xlsx", "xls"], key="rs_d_file")
    if c[1].button("Use the sample file", key="rs_d_sample"):
        st.session_state["rs_d_text"] = ri.SAMPLE
    text = st.text_area("…or paste a table (headers like  time [ms],  pressure (kPa),  T, °C,  I / uA)", key="rs_d_text", height=150)
    try:
        if up is not None:
            tab = ri.parse_bytes(up.getvalue(), up.name)
        elif text.strip():
            tab = ri.parse_text(text)
        else:
            st.info("Upload a file, paste a table, or use the sample.")
            return
    except (ri.IngestError, ru.UnitError) as exc:
        st.error(str(exc))
        return
    st.session_state["rs_table"] = tab
    st.markdown(f"**{tab.n_rows} rows × {len(tab.columns)} columns** — delimiter `{'tab' if tab.delimiter == chr(9) else tab.delimiter}`, decimal `{tab.decimal}`, header {'found' if tab.has_header else 'not found'}")
    for w in tab.warnings:
        st.warning(w)
    rows = []
    for col in tab.columns:
        rows.append({"column": col.name, "unit": col.unit_text or "—", "dimension": col.unit.dim_text() if col.unit else "unitless", "missing": col.n_missing, "SI factor": f"{col.unit.factor:.6g}" if col.unit else "1", "SI offset": f"{col.unit.offset:g}" if col.unit and col.unit.offset else "0"})
    st.table(rows)
    render_checks(tab.checks, "Ingestion")
    cc = st.columns(3)
    name = cc[0].selectbox("Convert a column", [x.name for x in tab.columns], key="rs_d_conv_col")
    dst = cc[1].text_input("to unit", tab.column(name).unit_text or "", key="rs_d_conv_unit")
    try:
        vals = tab.column(name).in_unit(dst) if dst else tab.column(name).values
        cc[2].metric("first values", ", ".join(f"{v:.6g}" for v in vals[:3]))
    except (ri.IngestError, ru.UnitError) as exc:
        cc[2].error(str(exc))
    st.download_button("Download the table in SI units (CSV)", ri.to_si_csv(tab), "table_SI.csv", "text/csv", key="rs_d_dl")
    render_next_steps([s for s in [rl.fitting_step(), rl.dimensional_step()] if s is not None], "rs_ns_d")


# ------------------------------------------------------------------------------------------ tab 2: sensitivity

def _parse_dists(text: str) -> dict[str, rs.Dist]:
    out: dict[str, rs.Dist] = {}
    for line in [ln for ln in text.splitlines() if ln.strip()]:
        if ":" not in line:
            raise rs.SensitivityError(f"'{line.strip()}': write  name: lo, hi   or   name: normal mean, sd.")
        name, spec = line.split(":", 1)
        spec = spec.strip()
        kind = "uniform"
        if spec.lower().startswith("normal"):
            kind, spec = "normal", spec[6:]
        try:
            a, b = (float(v) for v in spec.replace(";", ",").split(","))
        except ValueError:
            raise rs.SensitivityError(f"'{line.strip()}': two numbers are expected after the colon.") from None
        out[name.strip()] = rs.Dist(kind, a, b)
    return out


def _sensitivity_tab() -> None:
    pick = st.selectbox("Model", [*rs.BENCHMARKS, "Your own"], key="rs_s_pick", help="The three benchmarks have analytic Sobol' indices, shown as markers on the chart.")
    bench = None
    if pick != "Your own":
        bench = rs.BENCHMARKS[pick]()
        expr = bench.expr
        dtext = "\n".join(f"{n}: {d.a:.6g}, {d.b:.6g}" if d.kind == "uniform" else f"{n}: normal {d.a:.6g}, {d.b:.6g}" for n, d in bench.dists.items())
        st.code(expr, language="text")
        st.caption(bench.note)
    else:
        expr = st.text_input("Model expression", "a*x1 + x2**2 + x1*x3", key="rs_s_expr")
        dtext = st.text_area("Inputs, one per line:  name: lo, hi   (uniform)   or   name: normal mean, sd", "x1: 0, 1\nx2: -1, 1\nx3: 0, 2\na: 1, 3", key="rs_s_dists", height=110)
    c = st.columns(4)
    n_log2 = int(c[0].slider("base samples 2^k", 8, 15, 12, key="rs_s_n"))
    backend = c[1].selectbox("backend", ["auto", "numpy", "jax"], key="rs_s_backend", help=rb.describe())
    seed = int(c[2].number_input("seed", 0, 10_000, 0, key="rs_s_seed"))
    c[3].caption(rb.describe())
    try:
        dists = _parse_dists(dtext)
        prob = rs.make_problem(expr, dists, backend)
    except (rs.SensitivityError,) as exc:
        st.error(str(exc))
        return

    def go(progress: Callable[[float], None]) -> dict[str, Any]:
        sob = rs.sobol_indices(prob, n_log2, 200, seed)
        progress(0.4)
        mor = rs.morris(prob, 40, 8, seed)
        progress(0.6)
        der = rs.derivative_measures(prob, min(n_log2, 13), seed, sob, backend)
        progress(0.8)
        extra = rs.benchmark_check(bench, n_log2, seed)[1] if bench else None
        return {"sob": sob, "mor": mor, "der": der, "bench": extra, "sig": (expr, dtext, n_log2, backend, seed)}
    res = _run("Compute Sobol' indices, Morris screening and derivative bounds", "sens", go)
    if res and res["sig"] == (expr, dtext, n_log2, backend, seed):
        sob: rs.SobolResult = res["sob"]
        st.caption(f"{sob.n_evals} model runs on the {prob.backend} backend; output mean {sob.mean:.4g}, variance {sob.variance:.4g}.")
        show_figure(plots.sobol_figure(sob, (bench.s1, bench.st) if bench else None), width="stretch", key="rs_s_fig")
        st.table({"input": sob.names, "S (first-order)": [f"{v:.4f}" for v in sob.s1], "ST (total)": [f"{v:.4f}" for v in sob.st], "interaction ST − S": [f"{v:.4f}" for v in sob.interaction], "95% interval of ST": [f"[{a:.3f}, {b:.3f}]" for a, b in sob.st_ci]})
        render_checks(sob.checks, "Sobol' indices")
        if res["bench"] is not None:
            render_checks(res["bench"], "Against the analytic indices")
        with st.expander("Morris screening and derivative-based bounds"):
            show_figure(plots.morris_figure(res["mor"]), width="stretch", key="rs_s_mor")
            der: rs.DerivativeResult = res["der"]
            st.table({"input": der.names, "ν = E[(∂f/∂x)²]": [f"{v:.4g}" for v in der.nu], "upper bound on ST": [f"{v:.3f}" if v == v else "—" for v in der.bound]})
            st.caption(f"Gradients from the {der.backend} backend.")
            render_checks(der.checks, "Derivative bound")
    elif res:
        st.info("The inputs changed since this was computed — run it again.")
    st.markdown("#### Surrogate models")
    cc = st.columns(3)
    kind = cc[0].radio("Surrogate", ["Polynomial chaos", "Gaussian process"], key="rs_s_kind", horizontal=True)
    deg = int(cc[1].slider("PCE degree", 1, 12, 10, key="rs_s_deg", disabled=kind != "Polynomial chaos"))
    ntr = int(cc[2].slider("training runs", 30, 600, 600, 10, key="rs_s_ntr"))

    def fit(progress: Callable[[float], None]) -> dict[str, Any]:
        model = rs.fit_pce(prob, deg, ntr, seed) if kind == "Polynomial chaos" else rs.fit_gp(prob, min(ntr, 300), seed)
        progress(0.6)
        xt = prob.to_inputs(np.random.default_rng(11).uniform(size=(1500, prob.d)))
        yt = prob.f(xt)
        if isinstance(model, rs.GP):
            mu, sd = model.predict(xt, std=True)
        else:
            mu, sd = model.predict(xt), None
        return {"model": model, "val": rs.surrogate_validation(prob, model), "xt": xt, "yt": yt, "mu": mu, "sd": sd, "sig": (expr, dtext, kind, deg, ntr, seed)}
    out = _run("Fit the surrogate and validate it on held-out points", "surr", fit)
    if out and out["sig"] == (expr, dtext, kind, deg, ntr, seed):
        show_figure(plots.parity_figure(out["yt"], out["mu"], out["sd"], plots.gp_pce_note(out["model"])), width="stretch", key="rs_s_par")
        render_checks(out["model"].checks, "Surrogate fit")
        render_checks(out["val"], "Held-out validation")
        if isinstance(out["model"], rs.PCE) and res and res["sig"] == (expr, dtext, n_log2, backend, seed):
            pce: rs.PCE = out["model"]
            st.table({"input": pce.names, "S from the coefficients": [f"{v:.4f}" for v in pce.s1], "ST from the coefficients": [f"{v:.4f}" for v in pce.st]})
            render_checks(rs.pce_vs_monte_carlo(prob, pce, res["sob"]), "Surrogate indices against Monte Carlo")


# ------------------------------------------------------------------------------------------ tab 3: Bayesian verification

def _bayes_tab() -> None:
    st.caption("Each test has a known right answer, so a failure means the tool is wrong, not that the data are odd.")
    c = st.columns(3)
    n_sims = int(c[0].slider("SBC simulations (MCMC)", 20, 200, 60, 10, key="rs_b_n"))
    n_rep = int(c[1].slider("coverage repetitions", 20, 200, 60, 10, key="rs_b_rep"))
    steps = int(c[2].slider("MCMC steps per run", 600, 4000, 1000, 100, key="rs_b_steps"))
    parts = {
        "Diagnostics against closed forms (AR(1), R̂)": lambda p: bv.check_diagnostics(),
        "Sampler against the exact conjugate posterior": lambda p: bv.mcmc_vs_exact()[0],
        "Calibration of the exact posterior (the method itself)": lambda p: bv.sbc("conjugate", 300).checks,
        "Calibration of a deliberately over-confident posterior (the test must fail it)": lambda p: bv.sbc("conjugate", 300, distort=0.6).checks,
        "Conjugate Bayesian regression": lambda p: bv.conjugate_regression_checks(n_rep=400),
    }

    def go(progress: Callable[[float], None]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        total = len(parts) + 2
        for i, (name, fn) in enumerate(parts.items()):
            out[name] = fn(progress)
            progress((i + 1) / total)
        sbc = bv.sbc("mcmc", n_sims, steps=steps, progress=lambda q: progress((len(parts) + q * 0.5) / total))
        out["Simulation-based calibration of the MCMC sampler"] = sbc.checks
        out["_sbc"] = sbc
        out["Coverage of the MCMC credible intervals"] = bv.coverage_mcmc(n_rep, steps=min(steps, 1000), progress=lambda q: progress((len(parts) + 1 + q) / total * 0.999))
        return out
    res = _run("Run the whole verification suite", "bayes", go, "About a minute at the default sizes")
    if res:
        sbc: bv.SBCResult = res["_sbc"]
        passed = sum(1 for k, v in res.items() if k != "_sbc" and v.passed)
        total = sum(1 for k in res if k != "_sbc")
        (st.success if passed == total else st.error)(f"{passed} of {total} test groups passed.")
        show_figure(plots.rank_figure(sbc.histograms, sbc.names, sbc.bins, sbc.n_sims), width="stretch", key="rs_b_rank")
        for name, ck in res.items():
            if name != "_sbc":
                render_checks(ck, name)
    render_next_steps([s for s in [rl.posterior_step()] if s is not None], "rs_ns_b")


# ------------------------------------------------------------------------------------------ tab 4: spectral

def _series_input() -> tuple[np.ndarray, np.ndarray] | None:
    src = st.radio("Data", ["Test signal", "Ingested table", "Paste time, value pairs"], horizontal=True, key="rs_sp_src")
    try:
        if src == "Test signal":
            c = st.columns(4)
            kind = c[0].selectbox("signal", ["two tones", "one tone", "chirp", "noise"], key="rs_sp_kind")
            noise = float(c[1].number_input("noise sd", 0.0, 5.0, 0.3, key="rs_sp_noise"))
            uneven = c[2].checkbox("30% of samples missing (uneven)", False, key="rs_sp_uneven")
            fs = float(c[3].number_input("sampling rate", 1.0, 1000.0, 100.0, key="rs_sp_fs"))
            t, y, truth = rsp.synth(kind, 1024 if kind != "chirp" else 4096, fs, noise, 0, uneven)
            if truth:
                st.caption("Truth: " + ", ".join(f"{k} = {v:g}" for k, v in truth.items()))
            return t, y
        if src == "Ingested table":
            tab = _dataset_columns()
            if tab is None:
                st.info("Ingest a table on the Data tab first.")
                return None
            c = st.columns(2)
            tn = c[0].selectbox("time column", [x.name for x in tab.columns], key="rs_sp_t")
            yn = c[1].selectbox("value column", [x.name for x in tab.columns], index=min(1, len(tab.columns) - 1), key="rs_sp_y")
            x, y, _, _ = ri.to_xy(tab, tn, yn, "s" if tab.column(tn).unit and tab.column(tn).unit.dim == ru.parse_unit("s").dim else None)           # type: ignore[union-attr]
            st.caption(f"Time in {'seconds' if tab.column(tn).unit and tab.column(tn).unit.dim == ru.parse_unit('s').dim else tab.column(tn).unit_text or 'the column’s own unit'}.")      # type: ignore[union-attr]
            return x, y
        txt = st.text_area("time, value (one pair per line)", "0 0.1\n0.1 0.8\n0.2 1.0\n0.3 0.6", key="rs_sp_paste")
        arr = _numbers(txt)
        if len(arr) % 2:
            raise rsp.SpectralError("An even number of values is needed (time, value pairs).")
        return arr[0::2], arr[1::2]
    except (rsp.SpectralError, ri.IngestError, rc.ClaimError, ru.UnitError) as exc:
        st.error(str(exc))
        return None


def _spectral_tab() -> None:
    data = _series_input()
    if data is None:
        return
    t, y = data
    try:
        tt, yy = rsp._clean(t, y)
        info = rsp.sampling_info(tt)
    except rsp.SpectralError as exc:
        st.error(str(exc))
        return
    m = st.columns(4)
    m[0].metric("samples", f"{int(info['n'])}")
    m[1].metric("duration", f"{info['duration']:.4g}")
    m[2].metric("sampling", "even" if info["even"] else "uneven")
    m[3].metric("Nyquist" if info["even"] else "mean Nyquist", f"{info['nyquist']:.4g}" if info["even"] else f"{0.5 * info['n'] / info['duration']:.4g}")
    show_figure(plots.series_figure(tt, yy), width="stretch", key="rs_sp_series")
    c = st.columns(4)
    method = c[0].selectbox("method", ["Periodogram", "Welch", "Lomb–Scargle"], index=2 if not info["even"] else 0, key="rs_sp_method")
    window = c[1].selectbox("window", list(rsp.WINDOWS), index=1, key="rs_sp_win", disabled=method == "Lomb–Scargle")
    detrend = c[2].selectbox("detrend", ["mean", "linear", "none"], key="rs_sp_detr", disabled=method == "Lomb–Scargle")
    segs = int(c[3].slider("Welch segments", 2, 32, 8, key="rs_sp_seg", disabled=method != "Welch"))
    if not info["even"] and method != "Lomb–Scargle":
        st.info(f"The samples are unevenly spaced, so the {method.lower()} method cannot be used; showing the Lomb–Scargle periodogram instead.")
        method = "Lomb–Scargle"
    try:
        if method == "Periodogram":
            spec = rsp.periodogram(tt, yy, window, detrend)
        elif method == "Welch":
            spec = rsp.welch(tt, yy, segs, 0.5, window, detrend)
        else:
            spec = rsp.lomb_scargle(tt, yy)
        spec.peaks = rsp.find_peaks(spec, 5, t=tt, y=yy)
    except rsp.SpectralError as exc:
        st.error(str(exc))
        return
    show_figure(plots.spectrum_figure(spec), width="stretch", key="rs_sp_fig")
    rows = []
    for p in spec.peaks:
        rows.append({"frequency": f"{p.freq:.5g}", "amplitude": f"{p.amp:.4g}", "S/N (peak/noise floor)": f"{p.snr:.3g}", "false-alarm prob.": f"{p.fap:.2g}" if p.fap is not None else "—",
                     "fit f ± σ": f"{p.fit.freq:.6g} ± {p.fit.freq_sd:.2g}" if p.fit else "—", "Cramér–Rao σ_f": f"{p.fit.crb_freq_sd:.2g}" if p.fit else "—", "alias candidates": ", ".join(f"{a:.4g}" for a in p.aliases[:3]) or "—"})
    st.table(rows)
    st.caption(f"Resolution ≈ {spec.resolution:.3g} (two tones closer than this are not separated). The fit's σ_f is compared with the Cramér–Rao bound, the best any unbiased estimator can achieve.")
    if info["even"] and len(tt) >= 512:
        with st.expander("Spectrogram (frequency against time)"):
            win = int(st.slider("window length (samples)", 32, min(1024, len(tt) // 2), min(256, len(tt) // 4), 16, key="rs_sp_swin"))
            f, ts, s = rsp.spectrogram(tt, yy, win, 0.75)
            show_figure(plots.spectrogram_figure(f, ts, s), width="stretch", key="rs_sp_sg")
    with st.expander("Self-test: the spectral tools against signals with known spectra"):
        res = _run("Run the spectral self-test", "sp_suite", lambda p: rsp.run_suite())
        if res:
            for name, ck in res.items():
                render_checks(ck, name)


# ------------------------------------------------------------------------------------------ tab 5: digitizer

def _digitizer_tab() -> None:
    st.caption("Upload a picture of a chart, mark reference points with known values, pick the curve's colour, and read the numbers off. Hover over the image to read pixel coordinates.")
    up = st.file_uploader("Image of a chart (PNG, JPG, …)", type=["png", "jpg", "jpeg", "bmp", "gif", "webp"], key="rs_g_file")
    c = st.columns([1, 1, 1])
    if c[0].button("Make a synthetic test chart", key="rs_g_synth"):
        png, tr = rd._render("line")
        st.session_state["rs_g_demo"] = (png, tr)
    demo = st.session_state.get("rs_g_demo")
    try:
        if up is not None:
            img = rd.load_image(up.getvalue())
            default_refs = "0, 0, 0, 0\n100, 0, 1, 0\n0, 100, 0, 1"
            default_box = (0, 0, img.shape[1] - 1, img.shape[0] - 1)
            default_col = "#1f77b4"
        elif demo is not None:
            img = rd.load_image(demo[0])
            tr = demo[1]
            default_refs = "\n".join(f"{a:.1f}, {b:.1f}, {x:g}, {y:g}" for a, b, x, y in tr["refs"])
            default_box = tr["box"]
            default_col = "#1f77b4"
            st.info("A synthetic chart (a known curve): the reference corners below are exact, so the extraction can be compared with the truth.")
        else:
            st.info("Upload an image, or make a synthetic test chart.")
            _digitizer_selftest()
            return
    except rd.DigitizeError as exc:
        st.error(str(exc))
        return
    ex0 = rd.Extraction(np.array([]), np.array([]), np.array([]), np.array([]), "none", 0)
    fig = plots.digitized_figure(img, ex0)
    show_figure(fig, width="stretch", key="rs_g_img")
    refs_text = st.text_area("Reference points, one per line:  pixel column u, pixel row v, x value, y value  (at least 3, not on one line)", default_refs, key=f"rs_g_refs_{'up' if up is not None else 'demo'}", height=100)
    cc = st.columns(4)
    xlog = cc[0].checkbox("x axis is logarithmic", False, key="rs_g_xlog")
    ylog = cc[1].checkbox("y axis is logarithmic", False, key="rs_g_ylog")
    colour = cc[2].color_picker("curve / marker colour", default_col, key="rs_g_col")
    tol = float(cc[3].slider("colour tolerance", 10, 200, 60, key="rs_g_tol"))
    b = st.columns(4)
    box = (int(b[0].number_input("plot area: left", 0, img.shape[1], default_box[0], key=f"rs_g_b0_{'u' if up is not None else 'd'}")), int(b[1].number_input("top", 0, img.shape[0], default_box[1], key=f"rs_g_b1_{'u' if up is not None else 'd'}")),
           int(b[2].number_input("right", 0, img.shape[1], default_box[2], key=f"rs_g_b2_{'u' if up is not None else 'd'}")), int(b[3].number_input("bottom", 0, img.shape[0], default_box[3], key=f"rs_g_b3_{'u' if up is not None else 'd'}")))
    mode = st.radio("Extract", ["Curve (one point per pixel column)", "Markers (centroids of blobs)"], horizontal=True, key="rs_g_mode")
    try:
        pts = [tuple(float(v) for v in ln.replace(";", ",").split(",")) for ln in refs_text.splitlines() if ln.strip()]
        if any(len(p) != 4 for p in pts):
            raise rd.DigitizeError("Each reference line needs four numbers: u, v, x, y.")
        cal = rd.calibrate([(p[0], p[1], p[2], p[3]) for p in pts], xlog, ylog)
        rgb = tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))
        mask = rd.colour_mask(img, rgb, tol, box)                                     # type: ignore[arg-type]
        ex = rd.extract_curve(mask, cal) if mode.startswith("Curve") else rd.extract_markers(mask, cal)
    except (rd.DigitizeError, ValueError) as exc:
        st.error(str(exc))
        return
    render_checks(cal.checks, "Calibration")
    st.caption(rd.resolution_note(cal))
    show_figure(plots.digitized_figure(img, ex, mask), width="stretch", key="rs_g_res")
    for n in ex.notes:
        st.warning(n)
    st.metric("points extracted", len(ex.x))
    st.table({"x": [f"{v:.6g}" for v in ex.x[:12]], "y": [f"{v:.6g}" for v in ex.y[:12]]})
    csv_text = "x,y\n" + "\n".join(f"{a!r},{b!r}" for a, b in zip(ex.x, ex.y))
    cd = st.columns(2)
    cd[0].download_button("Download the points (CSV)", csv_text, "digitized.csv", "text/csv", key="rs_g_dl")
    if cd[1].button("Use as the dataset for the other tabs", key="rs_g_use"):
        st.session_state["rs_table"] = ri.parse_text("x,y\n" + "\n".join(f"{a!r},{b!r}" for a, b in zip(ex.x, ex.y)))
        st.success("Stored: pick it in the Spectral analysis or Claim checker tabs.")
    render_next_steps([s for s in [rl.fitting_step()] if s is not None], "rs_ns_g")
    _digitizer_selftest()


def _digitizer_selftest() -> None:
    with st.expander("Self-test: digitize synthetic charts with known data"):
        res = _run("Run the digitizer self-test", "dig_test", lambda p: rd.self_test())
        if res:
            render_checks(res, "Digitizer against known charts")


# ------------------------------------------------------------------------------------------ tab 6: claims

def _claims_tab() -> None:
    kind = st.selectbox("Kind of claim", ["A computed number with units", "A scaling law  y ∝ xᵖ", "The mean of the data is …", "Two groups differ", "A trend", "The data follow a model"], key="rs_c_kind")
    tab = _dataset_columns()
    verdict: rc.Verdict | None = None
    try:
        if kind.startswith("A computed"):
            formula = st.text_input("Formula in named variables", "2*pi*sqrt(L/g)", key="rs_c_formula")
            vtext = st.text_area("Variables, one per line:  name = value unit  [± sd]", "L = 2.0 m\ng = 9.80665 m/s^2", key="rs_c_vars", height=90)
            c = st.columns(3)
            claimed = float(c[0].number_input("claimed value", value=2.84, format="%.6g", key="rs_c_val"))
            cunit = c[1].text_input("claimed unit", "s", key="rs_c_unit")
            tol = float(c[2].number_input("relative tolerance", 0.0001, 1.0, 0.01, format="%.4f", key="rs_c_tol"))
            variables = []
            for line in [ln for ln in vtext.splitlines() if ln.strip()]:
                if "=" not in line:
                    raise rc.ClaimError(f"'{line.strip()}': write  name = value unit.")
                nm, rest = line.split("=", 1)
                sd = 0.0
                if "±" in rest or "+-" in rest:
                    rest, sdt = rest.replace("+-", "±").split("±", 1)
                    sd_parts = sdt.split()
                    sd = float(sd_parts[0])
                parts = rest.split(None, 1)
                variables.append(rc.Variable(nm.strip(), float(parts[0]), parts[1].strip() if len(parts) > 1 else "", sd))
            verdict = rc.check_numeric_claim(formula, variables, claimed, cunit, tol)
        else:
            src = st.radio("Data from", ["Paste numbers", "Ingested table"], horizontal=True, key="rs_c_src")
            cols: dict[str, np.ndarray] = {}
            if src == "Ingested table":
                if tab is None:
                    st.info("Ingest a table on the Data tab first.")
                    return
                names = [c.name for c in tab.columns]
                if kind.startswith("The mean"):
                    cols["data"] = tab.column(st.selectbox("column", names, key="rs_c_col1")).values
                elif kind.startswith("Two groups"):
                    cols["a"] = tab.column(st.selectbox("group A column", names, key="rs_c_col1")).values
                    cols["b"] = tab.column(st.selectbox("group B column", names, index=min(1, len(names) - 1), key="rs_c_col2")).values
                else:
                    cols["x"] = tab.column(st.selectbox("x column", names, key="rs_c_col1")).values
                    cols["y"] = tab.column(st.selectbox("y column", names, index=min(1, len(names) - 1), key="rs_c_col2")).values
            else:
                labels = {"data": "values"} if kind.startswith("The mean") else ({"a": "group A", "b": "group B"} if kind.startswith("Two groups") else {"x": "x values", "y": "y values"})
                for k, lab in labels.items():
                    cols[k] = _numbers(st.text_area(lab, "1 2 3 4 5 6 7 8" if k in ("x", "a", "data") else "2.1 3.9 6.2 7.8 10.1 12.2 13.8 16.1", key=f"rs_c_paste_{k}", height=60))
            if kind.startswith("A scaling"):
                p = float(st.number_input("claimed exponent p", -10.0, 10.0, 1.0, key="rs_c_p"))
                verdict = rc.check_scaling_claim(cols["x"], cols["y"], p)
            elif kind.startswith("The mean"):
                verdict = rc.check_mean_claim(cols["data"], float(st.number_input("claimed mean", value=4.5, format="%.6g", key="rs_c_mean")))
            elif kind.startswith("Two groups"):
                verdict = rc.check_difference_claim(cols["a"], cols["b"], st.selectbox("claim", ["differ", "a larger", "a smaller", "equal"], key="rs_c_diff"))
            elif kind.startswith("A trend"):
                verdict = rc.check_trend_claim(cols["x"], cols["y"], st.selectbox("direction", ["increasing", "decreasing"], key="rs_c_dir"))
            else:
                model = st.text_input("model y = f(x; parameters)", "a*x + b", key="rs_c_model")
                ptxt = st.text_input("parameter values (name=value, comma separated)", "a=2, b=0", key="rs_c_params")
                params = {}
                for item in [i for i in ptxt.split(",") if i.strip()]:
                    nm, val = item.split("=")
                    params[nm.strip()] = float(val)
                sg = float(st.number_input("measurement uncertainty σ (0 = unknown)", 0.0, 1e6, 0.0, format="%.6g", key="rs_c_sigma"))
                verdict = rc.check_model_claim(cols["x"], cols["y"], model, params, sg or None)
            if kind.startswith("A scaling") and verdict is not None and "fitted exponent" in verdict.evidence:
                x, y = rc._arrays(cols["x"], cols["y"], minimum=4)
                if np.all(x > 0) and np.all(y > 0):
                    show_figure(plots.scaling_figure(x, y, float(verdict.evidence["fitted exponent"]), p), width="stretch", key="rs_c_fig")
    except (rc.ClaimError, ValueError, ri.IngestError, ru.UnitError) as exc:
        st.error(str(exc))
        return
    if verdict is not None:
        icon = ICON.get(verdict.status, "•")
        (st.success if verdict.status in ("consistent", "supported") else st.error if verdict.status in ("not supported", "invalid") else st.warning)(f"{icon} **{verdict.status.capitalize()}** — {verdict.summary}")
        for cav in verdict.caveats:
            st.caption("⚠️ " + cav)
        if verdict.evidence:
            st.table({"quantity": list(verdict.evidence), "value": [f"{v:.6g}" if isinstance(v, float) else str(v) for v in verdict.evidence.values()]})
        render_checks(verdict.checks, "Checks on this verdict")
    with st.expander("Verify the claim checker itself (error rates over simulated data)"):
        res = _run("Run the verification", "claim_ver", lambda p: rc.verify_checker())
        if res:
            render_checks(res, "False-rejection rates, power and dimension propagation")


# ------------------------------------------------------------------------------------------ tab 7: backend + guide

def _backend_tab() -> None:
    st.markdown(f"**Backend:** {rb.describe()}")
    st.caption("JAX is optional (requirements-jax.txt). With it, model evaluations are jitted and gradients come from automatic differentiation; without it, the same numbers come from NumPy and SymPy. MRS_JAX=off disables it.")
    res = _run("Cross-check the backends (values and gradients, against a finite difference)", "bk", lambda p: rb.cross_check())
    if res:
        st.caption(f"Backend used: {res.backend}")
        render_checks(res.checks, "Backends")
    st.markdown("""
**Data.** Headers like `time [ms]`, `pressure (kPa)`, `T, °C` or `I / uA` give each column its unit; values convert to SI (offset temperatures exactly); a column of the wrong dimension for its role is caught.

**Sensitivity & surrogates.** Sobol' indices (Saltelli/Jansen estimators with bootstrap intervals), Morris screening and derivative bounds say which inputs drive the output's variance; a polynomial-chaos expansion gives the indices from its coefficients, a Gaussian process gives predictions with uncertainty. The analytic benchmarks (Ishigami, the g-function, a linear model) show that the estimators work.

**Verifying the Bayesian tools.** The diagnostics against closed forms, the sampler against the exact posterior, simulation-based calibration (with a deliberately broken posterior that the test must reject), and the coverage of credible intervals.

**Spectral analysis.** Periodogram, Welch, Lomb–Scargle for uneven sampling; peaks are refined by a sinusoid fit whose uncertainty is compared with the Cramér–Rao bound; aliases are listed; false-alarm probabilities are calibrated by simulation.

**Plot digitizer.** An affine calibration from reference points (log axes supported), colour-based extraction of curves and markers, and a self-test on charts drawn from known data.

**Claim checker.** Dimensions first, then numbers, then statistics; the wording never says "proved". Its own error rates are measured by simulation.
""")


def render_research_tab() -> None:
    st.subheader("🔬 Research tools")
    st.caption("Ingest data with units, find which inputs matter, check that the Bayesian tools are calibrated, analyse spectra, digitize plots and test claims — each tool tested against cases with known answers.")
    render_template_bar("research_tools", _template_payload)
    tabs = st.tabs(["📥 Data", "🎯 Sensitivity & surrogates", "✅ Verify Bayesian tools", "🔊 Spectral analysis", "🖼️ Plot digitizer", "⚖️ Claim checker", "⚙️ Backend & guide"])
    with tabs[0]:
        _data_tab()
    with tabs[1]:
        _sensitivity_tab()
    with tabs[2]:
        _bayes_tab()
    with tabs[3]:
        _spectral_tab()
    with tabs[4]:
        _digitizer_tab()
    with tabs[5]:
        _claims_tab()
    with tabs[6]:
        _backend_tab()
