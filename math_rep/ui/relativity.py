"""
🌌 General relativity -- the page. Six tabs: Curvature & fields (Christoffel → Riemann → Ricci → Einstein → Weyl, invariants, field equations, singularity classifier), Geodesics (any metric, with the conserved
quantities monitored; Schwarzschild periapsis advance and light deflection against their exact values), Potentials (V_eff(r) with horizons, photon sphere and ISCO marked; Kerr's closed-form radii), Coordinate changes
(the invariants must not change), Cones & Penrose, Gravitational waves (plane waves, a circular binary, the inspiral). Plus a Guide. G = c = 1, signature (−,+,+,+).
The mathematics is in modules/gr_*.py (Streamlit-free, tested without a browser); this file collects inputs and shows each result with the checks that were run on it.
(The Special relativity & scattering page is ui/special_relativity.py.)
"""
import math
from typing import Any

import numpy as np
import streamlit as st
import sympy as sp

from math_rep.modules import gr_cones as gc
from math_rep.modules import gr_curvature as gcv
from math_rep.modules import gr_geodesics as gg
from math_rep.modules import gr_plots as plots
from math_rep.modules import gr_potential as gp
from math_rep.modules import gr_transforms as gt
from math_rep.modules import gr_waves as gw
from math_rep.modules.gr_metrics import PRESETS, GRInputError, GRMetric, parse_in_symbols, parse_user_metric, preset
from math_rep.modules.quantum_common import CheckList
from math_rep.modules.timeout_utils import ComputationTimeoutError
from math_rep.ui.a11y import show_figure
from math_rep.ui.common import persist_on_click, render_template_bar
from math_rep.ui.lab_common import render_checks

GEODESIC_METRICS = ["schwarzschild", "reissner_nordstrom", "kerr", "schwarzschild_de_sitter", "minkowski_spherical"]
STATIC_METRICS = ["schwarzschild", "reissner_nordstrom", "schwarzschild_de_sitter"]
CONE_METRICS = ["schwarzschild", "schwarzschild_ef", "minkowski", "kerr", "reissner_nordstrom"]


def _label(key: str) -> str:
    return preset(key).name


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in list(ss) if isinstance(k, str) and k.startswith("gr_") and isinstance(ss[k], (str, int, float, bool))}


def _num(text: str, what: str) -> float:
    try:
        return float(complex(parse_in_symbols(text, {}).evalf()).real)
    except (GRInputError, TypeError, ValueError) as exc:
        raise GRInputError(f"{what}: '{text}' is not a number ({exc}).") from None


def _params(metric: GRMetric, prefix: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if metric.params:
        cols = st.columns(len(metric.params))
        for col, (k, v0) in zip(cols, sorted(metric.params.items())):
            out[k] = float(col.number_input(k, value=float(v0), key=f"{prefix}_p_{metric.key}_{k}", format="%.6g"))
    return out


def _latex(e: sp.Expr | sp.Matrix) -> str:
    return sp.latex(e)


def _guard(fn):
    try:
        return fn()
    except (GRInputError, ComputationTimeoutError) as exc:
        st.error(str(exc))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        st.error(f"This input could not be evaluated: {exc}")
    return None


def _fresh(res: Any, sig: tuple) -> Any:
    """A stored result only if it was made for the inputs now on screen."""
    if res is None:
        return None
    if res[0] != sig:
        st.info("The inputs changed since this result was computed — run it again to refresh.")
        return None
    return res[1]


# ------------------------------------------------------------------------------------------ tab 1

def _metric_input(prefix: str, keys: list[str] | None = None, allow_custom: bool = True) -> tuple[GRMetric | None, dict[str, float], tuple]:
    names = list(PRESETS) if keys is None else keys
    choices = [*names, "custom"] if allow_custom else names
    key = st.selectbox("Metric", choices, format_func=lambda k: "Your own metric" if k == "custom" else _label(k), key=f"{prefix}_metric")
    if key != "custom":
        metric = preset(key)
        st.caption(metric.description)
        params = _params(metric, prefix)
        return metric, params, (key, tuple(sorted(params.items())))
    coords = st.text_input("Coordinates (time first, comma separated)", "t, x, y, z", key=f"{prefix}_c_coords")
    rows = st.text_area("Metric g_ab: one row per line, entries separated by ';' (symbols: the coordinates and any parameters)", "-1; 0; 0; 0\n0; 1; 0; 0\n0; 0; 1; 0\n0; 0; 0; 1", key=f"{prefix}_c_rows", height=120)
    pars = st.text_input("Parameters with default values (name=value, comma separated)", "", key=f"{prefix}_c_pars")
    try:
        grid = [[c.strip() for c in line.split(";")] for line in rows.strip().splitlines() if line.strip()]
        pdef = {}
        for item in [p for p in pars.split(",") if p.strip()]:
            if "=" not in item:
                raise GRInputError(f"Parameter '{item.strip()}': write name=value.")
            n, v = item.split("=", 1)
            pdef[n.strip()] = _num(v, n.strip())
        metric = parse_user_metric(grid, coords.split(","), pdef)
    except GRInputError as exc:
        st.error(str(exc))
        return None, {}, ()
    params = _params(metric, prefix)
    return metric, params, ("custom", coords, rows, pars, tuple(sorted(params.items())))


def _curvature_tab() -> None:
    metric, params, sig = _metric_input("gr_cv")
    if metric is None:
        return
    st.caption("The first run of a rich metric (a full Kerr tensor takes about half a minute) is the slow one; every result is shown with the identities that were checked on it.")

    def run(progress):
        try:
            return sig, gcv.compute_curvature(metric, progress=progress, params=params)
        except (GRInputError, ComputationTimeoutError) as exc:
            return sig, str(exc)

    out = persist_on_click("Compute the curvature", "gr_cv_run", "gr_cv_result", True, run, run_label="Computing curvature", stoppable=False)
    res = _fresh(out, sig)
    if res is None:
        return
    if isinstance(res, str):
        st.error(res)
        return
    curv: gcv.Curvature = res
    c1, c2, c3 = st.columns(3)
    c1.metric("Flat?", "yes" if curv.is_flat else "no")
    c2.metric("Ricci-flat?", "yes" if curv.is_ricci_flat else "no")
    c3.metric("Dimension", curv.n)
    st.markdown("**Invariants**")
    for name, expr in curv.invariants.items():
        st.latex(rf"\text{{{name}}} = " + _latex(expr))
    st.latex(r"R_{ab} = " + _latex(curv.ricci))
    with st.expander("Einstein tensor G_ab"):
        st.latex(_latex(curv.einstein))
    render_checks(curv.checks, "Identities valid for any metric")
    st.markdown("#### Field equations  G_ab + Λ g_ab = 8π T_ab")
    src = st.radio("Source T_ab", ["Vacuum", "Custom T_ab", "Electromagnetic field F_ab"], horizontal=True, key="gr_cv_src")
    lam_txt = st.text_input("Cosmological constant Λ", "0", key="gr_cv_lam")
    n = curv.n
    zero_grid = "\n".join("; ".join("0" for _ in range(n)) for _ in range(n))
    grid_text = None
    if src != "Vacuum":
        grid_text = st.text_area("T_ab" if src == "Custom T_ab" else "F_ab (antisymmetric)", zero_grid, key=f"gr_cv_grid_{src}", height=110)

    def fe():
        lam = parse_in_symbols(lam_txt, metric.symbols_by_name())
        t = None
        if grid_text is not None:
            rows = [[c.strip() for c in line.split(";")] for line in grid_text.strip().splitlines() if line.strip()]
            t = gcv.parse_tensor_rows(metric, rows) if src == "Custom T_ab" else gcv.electromagnetic_stress_energy(curv, rows)
        return gcv.verify_field_equations(curv, t, lam)
    r = _guard(fe)
    if r is not None:
        (st.success if r.satisfied else st.warning)("The field equations are satisfied." if r.satisfied else f"The field equations are NOT satisfied: {len(r.nonzero)} non-zero residual component(s).")
        if not r.satisfied:
            with st.expander("Non-zero residual components"):
                for i, j, e in r.nonzero[:8]:
                    st.latex(rf"E_{{{i}{j}}} = " + _latex(e))
    c1, c2 = st.columns(2)
    with c1.expander("Read it as a fluid (diagonal metrics)"):
        fl = _guard(lambda: gcv.perfect_fluid_decomposition(curv, parse_in_symbols(lam_txt, metric.symbols_by_name())))
        if fl is not None:
            st.latex(r"\rho = " + _latex(fl.density))
            for i, p in enumerate(fl.pressures, 1):
                st.latex(rf"p_{{{i}}} = " + _latex(p))
            st.caption(fl.note)
    with c2.expander("Singularities: curvature or coordinates?"):
        loci = _guard(lambda: gcv.analyze_singularities(curv, params))
        if loci is not None:
            if not loci:
                st.write("No candidate loci found.")
            for lc in loci:
                st.markdown(f"**{lc.description}** — {lc.kind}")
                st.caption(lc.evidence)


# ------------------------------------------------------------------------------------------ tab 2

def _geodesics_tab() -> None:
    metric, params, msig = _metric_input("gr_gd", GEODESIC_METRICS, allow_custom=False)
    if metric is None:
        return
    mode = st.radio("Start from", ["Energy and angular momentum", "Bound orbit (Schwarzschild: apoapsis, periapsis)", "Light ray (Schwarzschild: impact parameter)"], key="gr_gd_mode")
    method = st.selectbox("Integrator", list(gg.METHODS), key="gr_gd_method")
    try:
        if mode.startswith("Energy"):
            c = st.columns(4)
            kind = c[0].selectbox("Kind", ["timelike", "null"], key="gr_gd_kind")
            r0 = float(c[1].number_input("starting radius r₀", 2.5, 1e4, 20.0, key="gr_gd_r0", format="%.6g"))
            e_val = float(c[2].number_input("E", 0.01, 10.0, 0.97, key="gr_gd_E", format="%.6g"))
            l_val = float(c[3].number_input("L", 0.0, 1e3, 4.2, key="gr_gd_L", format="%.6g"))
            c = st.columns(2)
            lam = float(c[0].number_input("range of the affine parameter (proper time)", 1.0, 1e6, 600.0, key="gr_gd_lam", format="%.6g"))
            inward = c[1].checkbox("moving inward", True, key="gr_gd_in")
            sig = (msig, mode, kind, r0, e_val, l_val, lam, inward, method)

            def run(progress):
                try:
                    system = gg.build_system(metric, params)
                    x0, u0 = gg.initial_from_conserved(system, r0, e_val, l_val, kind, inward)
                    return sig, gg.integrate_geodesic(system, x0, u0, lam, kind=kind, method=method, r_stop=gg.default_r_stop(metric, params), progress=progress, n_samples=3000)
                except (GRInputError, ComputationTimeoutError) as exc:
                    return sig, str(exc)
            out = persist_on_click("Integrate the geodesic", "gr_gd_run", "gr_gd_result", True, run, run_label="Integrating the geodesic", stoppable=True)
            _show_geodesic(_fresh(out, sig))
        elif mode.startswith("Bound"):
            if metric.key != "schwarzschild":
                st.info("This tool uses the Schwarzschild metric: choose it above.")
                return
            m_val = params.get("M", 1.0)
            c = st.columns(2)
            ra = float(c[0].number_input("apoapsis r_a", 6.0, 1e4, 100.0, key="gr_gd_ra", format="%.6g"))
            rp = float(c[1].number_input("periapsis r_p", 2.1, 1e4, 40.0, key="gr_gd_rp", format="%.6g"))
            sig_b: tuple = (msig, mode, ra, rp, method)

            def run_b(progress):
                try:
                    e, l_ = gp.schwarzschild_orbit_from_turning_points(m_val, ra, rp)
                    system = gg.build_system(metric, params)
                    x0, u0 = gg.initial_from_conserved(system, ra, e, l_, "timelike", True)
                    a_semi = 0.5 * (ra + rp)
                    res = gg.integrate_geodesic(system, x0, u0, 3.3 * 2 * math.pi * math.sqrt(a_semi ** 3 / m_val), method=method, n_samples=3000, progress=progress)
                    return sig_b, (res, gp.schwarzschild_precession(m_val, ra, rp), gp.weak_field_precession(m_val, ra, rp), e, l_)
                except (GRInputError, ComputationTimeoutError) as exc:
                    return sig_b, str(exc)
            out = persist_on_click("Integrate the orbit and compare the precession", "gr_gd_run_b", "gr_gd_result_b", True, run_b, run_label="Integrating the orbit", stoppable=True)
            r = _fresh(out, sig_b)
            if isinstance(r, str):
                st.error(r)
            elif r is not None:
                res, exact, weak, e, l_ = r
                adv = gg.periapsis_advance(res)
                c = st.columns(4)
                c[0].metric("E, L", f"{e:.5f}, {l_:.5f}")
                c[1].metric("integrated advance / orbit", f"{np.mean(adv):.6g} rad" if adv else "—")
                c[2].metric("exact (elliptic integral)", f"{exact:.6g} rad")
                c[3].metric("weak field 6πM/p", f"{weak:.6g} rad")
                if adv:
                    st.caption(f"Relative difference integrated vs exact: {abs(np.mean(adv) - exact) / abs(exact):.2e}")
                _show_geodesic(res)
        else:
            if metric.key != "schwarzschild":
                st.info("This tool uses the Schwarzschild metric: choose it above.")
                return
            m_val = params.get("M", 1.0)
            b = float(st.number_input("impact parameter b (capture below 3√3 M ≈ 5.196 M)", 0.5, 1e4, 12.0, key="gr_gd_b", format="%.6g"))
            sig_l: tuple = (msig, mode, b, method)

            def run_l(progress):
                try:
                    system = gg.build_system(metric, params)
                    r0 = 400.0
                    x0, u0 = gg.initial_from_conserved(system, r0, 1.0, b, "null", True)
                    res = gg.integrate_geodesic(system, x0, u0, 3.0 * r0, kind="null", method=method, r_return=r0, r_stop=gg.default_r_stop(metric, params), n_samples=3000, progress=progress)
                    phi = res.column("phi")
                    return sig_l, (res, float(phi[-1] - phi[0]) - math.pi, gp.schwarzschild_deflection(m_val, b, r0), gp.weak_field_deflection(m_val, b))
                except (GRInputError, ComputationTimeoutError) as exc:
                    return sig_l, str(exc)
            out = persist_on_click("Trace the ray and compare the deflection", "gr_gd_run_l", "gr_gd_result_l", True, run_l, run_label="Tracing the light ray", stoppable=True)
            r = _fresh(out, sig_l)
            if isinstance(r, str):
                st.error(r)
            elif r is not None:
                res, num_defl, exact, weak = r
                c = st.columns(3)
                c[0].metric("integrated deflection", f"{num_defl:.8g} rad")
                c[1].metric("exact (from r₀ = 400 M)", f"{exact:.8g} rad")
                c[2].metric("weak field 4M/b + 15πM²/4b²", f"{weak:.6g} rad")
                _show_geodesic(res, flyby=True)
    except GRInputError as exc:
        st.error(str(exc))


def _show_geodesic(res: Any, flyby: bool = False) -> None:
    if res is None:
        return
    if isinstance(res, str):
        st.error(res)
        return
    st.caption(f"Stopped because: {res.reason}. {len(res.lam)} samples, {res.n_rhs} right-hand-side evaluations, {res.method}, rtol {res.rtol:g}.")
    show_figure(plots.orbit_figure_2d(res), width="stretch", key="gr_gd_fig2d")
    c1, c2 = st.columns(2)
    if c1.checkbox("3D view", False, key="gr_gd_3d"):
        show_figure(plots.orbit_figure_3d(res), width="stretch", key="gr_gd_fig3d")
    if c2.checkbox("Conserved quantities against the parameter", True, key="gr_gd_cons"):
        show_figure(plots.conserved_figure(res), width="stretch", key="gr_gd_figc")
    checks = res.checks
    if flyby:                                           # a flyby is meant to stop when the ray returns to its starting radius: that is not a failure to reach the range
        checks = CheckList()
        checks.checks = [c for c in res.checks.checks if c.label != "reached the requested range"]
        st.caption("The run was set to end when the ray returned to its starting radius, so 'reached the requested range' is not asked.")
    render_checks(checks, "Conserved quantities and the norm")


# ------------------------------------------------------------------------------------------ tab 3

def _potential_tab() -> None:
    which = st.radio("Spacetime", ["Static f(r)", "Kerr"], horizontal=True, key="gr_pt_which")
    try:
        if which == "Static f(r)":
            src = st.selectbox("f(r)", [*STATIC_METRICS, "your own f(r)"], format_func=lambda k: "Your own f(r)" if k == "your own f(r)" else _label(k), key="gr_pt_src")
            if src == "your own f(r)":
                f_text = st.text_input("f(r) in r and parameters", "1 - 2*M/r + q^2/r^2", key="gr_pt_f")
                p_text = st.text_input("Parameters (name=value, comma separated)", "M=1, q=0.5", key="gr_pt_pars")
                pdef: dict[str, float] = {}
                for item in [p for p in p_text.split(",") if p.strip()]:
                    n, v = item.split("=", 1)
                    pdef[n.strip()] = _num(v, n.strip())
                spacetime = gp.static_from_text(f_text, pdef)
            else:
                spacetime = gp.static_from_metric(preset(src))
            cols = st.columns(max(1, len(spacetime.params)))
            params = {k: float(col.number_input(k, value=float(v), key=f"gr_pt_p_{src}_{k}", format="%.6g")) for col, (k, v) in zip(cols, sorted(spacetime.params.items()))}
            c = st.columns(3)
            ls = [x for x in c[0].text_input("Angular momenta L (comma separated)", "3.5, 4.0, 4.6", key="gr_pt_L").split(",") if x.strip()]
            light = c[1].checkbox("light (null geodesics)", False, key="gr_pt_light")
            r_max = float(c[2].number_input("r range up to", 5.0, 500.0, 30.0, key="gr_pt_rmax"))
            e_sq = st.text_input("Energy² line (optional)", "", key="gr_pt_E2")
            markers = gp.static_markers(spacetime, params, r_max=r_max)
            r_min = max(0.05, min([m.r for m in markers if m.kind == "horizon"] + [1.0]) * 0.9)
            r = np.linspace(r_min, r_max, 800)
            curves = [(f"L = {_num(x, 'L'):g}", gp.veff_static(spacetime, _num(x, "L"), r, params, light)) for x in ls]
            show_figure(plots.veff_figure(r, curves, markers, _num(e_sq, "E²") if e_sq.strip() else None), width="stretch", key="gr_pt_fig")
            if markers:
                st.table({"feature": [m.kind for m in markers], "r": [f"{m.r:.6g}" for m in markers], "stable": ["" if m.stable is None else ("stable" if m.stable else "unstable") for m in markers]})
        else:
            c = st.columns(2)
            m_val = float(c[0].number_input("M", 0.1, 100.0, 1.0, key="gr_pt_kM", format="%.6g"))
            a_val = float(c[1].slider("spin a / M", 0.0, 1.0, 0.9, key="gr_pt_ka"))
            kc = gp.kerr_characteristics(m_val, a_val * m_val)
            st.table({"radius": ["outer horizon", "inner horizon", "ergosphere (equator)", "ISCO (prograde)", "ISCO (retrograde)", "photon orbit (prograde)", "photon orbit (retrograde)", "marginally bound (prograde)", "marginally bound (retrograde)"],
                      "r": [f"{x:.6g}" if x is not None else "—" for x in (kc.outer_horizon, kc.inner_horizon, kc.ergosphere_equator, kc.isco_prograde, kc.isco_retrograde, kc.photon_prograde, kc.photon_retrograde, kc.bound_prograde, kc.bound_retrograde)]})
            st.caption(f"Closed-form ISCO against the numerical minimum of L along circular orbits: {kc.numeric_isco_error:.2e}; the radial potential R and R′ vanish at the circular orbits to {kc.circular_residual:.2e}.")
            lval = float(st.number_input("L for the potential curve", 0.0, 20.0, 3.0, key="gr_pt_kL"))
            r = np.linspace((kc.outer_horizon or m_val) * 1.01, 30 * m_val, 800)
            show_figure(plots.veff_figure(r, [(f"L = {lval:g}", np.asarray(gp.kerr_veff(r, lval, m_val, a_val * m_val)))], [gp.Marker("ISCO", kc.isco_prograde, "ISCO"), gp.Marker("horizon", kc.outer_horizon or 0.0, "horizon")]), width="stretch", key="gr_pt_kfig")
    except (GRInputError, ValueError) as exc:
        st.error(str(exc))


# ------------------------------------------------------------------------------------------ tab 4

def _transform_tab() -> None:
    mode = st.radio("Transformation", ["A standard one", "Your own"], horizontal=True, key="gr_tf_mode")
    if mode == "A standard one":
        key = st.selectbox("Change of coordinates", list(gt.TRANSFORM_PRESETS), format_func=lambda k: gt.TRANSFORM_PRESETS[k].label, key="gr_tf_key")
        p = gt.TRANSFORM_PRESETS[key]
        st.caption(p.note)
        sig: tuple = ("preset", key)

        def run(progress):
            try:
                return sig, gt.apply_preset(key, progress=progress)
            except (GRInputError, ComputationTimeoutError) as exc:
                return sig, str(exc)
    else:
        src = st.selectbox("Start from", list(PRESETS), format_func=_label, key="gr_tf_src")
        old = preset(src)
        st.caption("Old coordinates: " + ", ".join(old.coord_names) + ".")
        new_names = st.text_input("New coordinate names (comma separated)", ", ".join(old.coord_names), key="gr_tf_new")
        direction = st.radio("The expressions give", ["old coordinates in terms of the new", "new coordinates in terms of the old"], key="gr_tf_dir")
        exprs = st.text_area("One expression per coordinate, in order", "\n".join(old.coord_names), key="gr_tf_exprs", height=100)
        sig = ("own", src, new_names, direction, exprs)

        def run(progress):
            try:
                lines = [e.strip() for e in exprs.splitlines() if e.strip()]
                names_new = [n.strip() for n in new_names.split(",")]
                if direction.startswith("old"):
                    return sig, gt.transform_metric(old, names_new, old_in_terms_of_new=lines, progress=progress)
                return sig, gt.transform_metric(old, names_new, new_in_terms_of_old=lines, progress=progress)
            except (GRInputError, ComputationTimeoutError) as exc:
                return sig, str(exc)
    out = persist_on_click("Transform and compare the invariants", "gr_tf_run", "gr_tf_result", True, run, run_label="Transforming the metric", stoppable=False)
    res = _fresh(out, sig)
    if res is None:
        return
    if isinstance(res, str):
        st.error(res)
        return
    st.markdown(f"**New components** ({res.mode} mode)")
    st.latex(_latex(res.components))
    with st.expander("Jacobian"):
        st.latex(_latex(res.jacobian))
    st.markdown("**Curvature invariants, old against new**")
    st.table({"invariant": [c.name for c in res.comparisons], "old coordinates": [str(c.old) for c in res.comparisons], "new coordinates": [str(c.new) for c in res.comparisons], "equal": ["✅" if c.equal else "❌" for c in res.comparisons]})
    render_checks(res.checks, "Transformation checks")


# ------------------------------------------------------------------------------------------ tab 5

def _cones_tab() -> None:
    key = st.selectbox("Metric", CONE_METRICS, format_func=_label, key="gr_cn_metric")
    metric = preset(key)
    params = _params(metric, "gr_cn")
    names = metric.coord_names
    c = st.columns(2)
    default_a = names.index("r") if "r" in names else min(1, len(names) - 1)
    ca = c[0].selectbox("horizontal coordinate", names, index=default_a, key=f"gr_cn_a_{key}")
    cb = c[1].selectbox("vertical coordinate", names, index=0, key=f"gr_cn_b_{key}")
    if ca == cb:
        st.info("Pick two different coordinates.")
        return
    c = st.columns(5)
    a_lo, a_hi = float(c[0].number_input("min (horizontal)", value=1.0, key=f"gr_cn_alo_{key}")), float(c[1].number_input("max (horizontal)", value=8.0, key=f"gr_cn_ahi_{key}"))
    b_lo, b_hi = float(c[2].number_input("min (vertical)", value=0.0, key=f"gr_cn_blo_{key}")), float(c[3].number_input("max (vertical)", value=4.0, key=f"gr_cn_bhi_{key}"))
    n_pts = int(c[4].slider("points per axis", 3, 12, 6, key="gr_cn_n"))
    try:
        cones = gc.light_cones(metric, (ca, cb), np.linspace(a_lo, a_hi, n_pts), np.linspace(b_lo, b_hi, n_pts), params=params, aspect=(a_hi - a_lo) / max(b_hi - b_lo, 1e-9))
        show_figure(plots.cones_figure(cones, (ca, cb), aspect=(a_hi - a_lo) / max(b_hi - b_lo, 1e-9)), width="stretch", key="gr_cn_fig")
        n_closed = sum(1 for cn in cones if not cn.open)
        if n_closed:
            st.caption(f"{n_closed} of {len(cones)} cones are degenerate here (coordinate singularity or a non-Lorentzian region) and are drawn closed.")
    except (GRInputError, ValueError) as exc:
        st.error(str(exc))
    st.markdown("#### Penrose diagram")
    kind = gc.penrose_supported(metric)
    if kind is None:
        st.caption("A closed-form Penrose diagram is available for Minkowski and Schwarzschild; choose one of those above.")
    elif kind == "minkowski":
        show_figure(plots.penrose_figure(gc.minkowski_penrose(), "Minkowski space"), width="stretch", key="gr_cn_pen")
    else:
        show_figure(plots.penrose_figure(gc.schwarzschild_penrose(params.get("M", 1.0)), "Maximally extended Schwarzschild"), width="stretch", key="gr_cn_pen")


# ------------------------------------------------------------------------------------------ tab 6

def _waves_tab() -> None:
    which = st.radio("Topic", ["Plane waves", "Circular binary", "Inspiral"], horizontal=True, key="gr_gw_which")
    try:
        if which == "Plane waves":
            c = st.columns(4)
            nx, ny, nz = (float(c[i].number_input(f"direction n_{ax}", value=v, key=f"gr_gw_n{ax}")) for i, (ax, v) in enumerate((("x", 0.0), ("y", 0.0), ("z", 1.0))))
            omega = float(c[3].number_input("ω", 0.1, 20.0, 1.0, key="gr_gw_om"))
            c = st.columns(3)
            ap = float(c[0].number_input("A₊", value=0.05, key="gr_gw_ap", format="%.4g"))
            ac = float(c[1].number_input("A×", value=0.0, key="gr_gw_ac", format="%.4g"))
            off = c[2].checkbox("off-shell wave number (the check should fail)", False, key="gr_gw_off")
            wave = gw.plane_wave([nx, ny, nz], ap, ac, omega, omega * 1.3 if off else None)
            render_checks(gw.check_plane_wave(wave), "Linearised vacuum equations, TT gauge and gauge invariance")
            times = np.linspace(0, 4 * math.pi / omega, 90)
            pos, dev = gw.geodesic_deviation_ring(omega, ap, ac, times)
            st.caption(f"Ring of test masses: geodesic-deviation equation integrated numerically against the closed form, largest difference {dev:.2e}.")
            show_figure(plots.ring_animation_figure(pos, times), width="stretch", key="gr_gw_ring")
            rc = gw.free_particle_check(ap, ac, omega, 4 * math.pi / omega)
            st.caption(f"A particle released at rest keeps its TT coordinates (drift {rc.max_coordinate_drift:.1e}); the proper separation follows (1 + h/2)L₀ to first order (error {rc.max_separation_error:.1e}).")
        elif which == "Circular binary":
            c = st.columns(5)
            m1 = float(c[0].number_input("m₁", 0.01, 1e3, 1.0, key="gr_gw_m1"))
            m2 = float(c[1].number_input("m₂", 0.01, 1e3, 1.0, key="gr_gw_m2"))
            a = float(c[2].number_input("separation a", 1.0, 1e5, 20.0, key="gr_gw_a"))
            inc = float(c[3].slider("inclination ι", 0.0, 1.5, 0.0, key="gr_gw_inc"))
            d = float(c[4].number_input("distance D", 1.0, 1e9, 1000.0, key="gr_gw_D"))
            b = gw.circular_binary(m1, m2, a, inc, d)
            c = st.columns(3)
            c[0].metric("orbital ω", f"{b.omega:.6g}")
            c[1].metric("h amplitude", f"{b.h_amplitude:.4g}")
            c[2].metric("radiated power", f"{b.power:.4g}")
            tt = np.linspace(0, 6 * math.pi / b.omega, 400)
            t_sym = b.quad.t
            hp = gw.sample_series(b.quad.h_plus, t_sym, tt)
            hx = gw.sample_series(b.quad.h_cross, t_sym, tt)
            show_figure(plots.waveform_figure(tt, hp, hx), width="stretch", key="gr_gw_wf")
            render_checks(b.checks, "Symbolic quadrupole against closed forms")
        else:
            c = st.columns(4)
            m1 = float(c[0].number_input("m₁", 0.01, 1e3, 1.0, key="gr_gw_im1"))
            m2 = float(c[1].number_input("m₂", 0.01, 1e3, 1.0, key="gr_gw_im2"))
            a0 = float(c[2].number_input("initial separation", 10.0, 1e6, 200.0, key="gr_gw_ia"))
            d = float(c[3].number_input("distance D", 1.0, 1e9, 1e4, key="gr_gw_iD"))
            ins = gw.peters_inspiral(m1, m2, a0, 1.0, 1.0, d)
            c = st.columns(3)
            c[0].metric("time to merger", f"{ins.merger_time:.5g}")
            c[1].metric("chirp mass", f"{ins.chirp_mass:.5g}")
            c[2].metric("final f_GW", f"{ins.f_gw[-1]:.4g}")
            show_figure(plots.inspiral_figure(ins), width="stretch", key="gr_gw_insp")
            render_checks(ins.checks, "Numerical inspiral against Peters' closed forms")
    except (GRInputError, ValueError) as exc:
        st.error(str(exc))


def _guide() -> None:
    st.markdown("""
**Conventions.** G = c = 1, signature (−,+,+,+), the MTW sign convention (a 2-sphere has positive Ricci scalar). Einstein's equations are G_ab + Λ g_ab = 8π T_ab.

**Curvature & fields.** Christoffel symbols → Riemann → Ricci → Einstein → Weyl for a preset or a metric you type, with the four invariants (R, R_ab R^ab, Kretschmann, Weyl²). Every run checks identities valid for any metric
(∇g = 0, the Riemann symmetries, the contracted Bianchi identity, a traceless Weyl tensor, K = C² + 2Ric² − R²/3). The field equations are tested for vacuum, a custom T_ab or an electromagnetic F_ab; the singularity classifier
separates a curvature singularity (invariants blow up) from a coordinate artefact (only the components misbehave).

**Geodesics.** The integrator monitors every conserved quantity it can identify (E, L, the norm, total L², Carter's constant for Kerr) and reports the drift. The bound-orbit and light-ray modes compare the integrated periapsis
advance and deflection with the exact elliptic-integral results.

**Potentials, coordinate changes, cones and waves.** V_eff(r) with horizons, photon sphere, ISCO and marginally bound orbit marked, and Kerr's closed-form radii cross-checked numerically; coordinate changes must leave the curvature
invariants unchanged and the Ricci tensor must transform as a tensor; light cones show causal structure; plane waves, a circular binary and the inspiral are checked against linearised gravity and Peters' formulas.
""")


def render_relativity_tab() -> None:
    st.subheader("🌌 General relativity")
    st.caption("Curvature, field equations, geodesics, potentials, coordinate changes, light cones and gravitational waves — every result is shown with the checks that were run on it. G = c = 1, signature (−,+,+,+).")
    render_template_bar("general_relativity", _template_payload)
    tabs = st.tabs(["📐 Curvature & fields", "🛰️ Geodesics", "⛰️ Potentials", "🔄 Coordinate changes", "💡 Cones & Penrose", "🌊 Gravitational waves", "📖 Guide"])
    with tabs[0]:
        _curvature_tab()
    with tabs[1]:
        _geodesics_tab()
    with tabs[2]:
        _potential_tab()
    with tabs[3]:
        _transform_tab()
    with tabs[4]:
        _cones_tab()
    with tabs[5]:
        _waves_tab()
    with tabs[6]:
        _guide()
