"""
💧 Fluids -- the page. Five tabs: Viscous flows (plane Poiseuille/Couette, pipe, Taylor–Couette, Stokes' two problems: each substituted into the Navier–Stokes equations and solved a second way numerically), Boundary layers (Falkner–Skan: Blasius, Hiemenz, adverse gradients and separation), Potential flow (superposition by complex potential, the cylinder with circulation: d'Alembert and Kutta–Joukowski),
Waves & solitons (KdV solitons and their collisions, the breakup of a hump, the water-wave soliton, the hydraulic jump, the dam break against the exact solution), Dimensional analysis (Buckingham π groups, built on the Dimensional-analysis module, with the scaling laws tested on the exact solutions), Guide.
The mathematics is in modules/fl_*.py (Streamlit-free, tested without a browser); this file collects inputs and shows each result with the checks that were run on it.
"""
from collections.abc import Callable
from typing import Any

import numpy as np
import streamlit as st
import sympy as sp

from math_rep.modules import fl_boundary as fb
from math_rep.modules import fl_dimless as fd
from math_rep.modules import fl_flows as ff
from math_rep.modules import fl_links as fl
from math_rep.modules import fl_plots as plots
from math_rep.modules import fl_potential as fp
from math_rep.modules import fl_waves as fw
from math_rep.modules.fl_flows import FluidError
from math_rep.ui.a11y import show_figure
from math_rep.ui.common import render_template_bar
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in list(ss) if isinstance(k, str) and k.startswith("fl_") and k != "fl_cache" and isinstance(ss[k], (str, int, float, bool))}


def _cached(token: tuple, fn: Callable[[], Any], label: str = "Computing…") -> Any:
    cache = st.session_state.setdefault("fl_cache", {})
    if token not in cache:
        with st.spinner(label):
            cache[token] = fn()
        while len(cache) > 12:
            cache.pop(next(iter(cache)))
    return cache[token]


# ------------------------------------------------------------------------------------------ tab 1

def _viscous_tab() -> None:
    which = st.selectbox("Flow", ["Plane Poiseuille / Couette", "Pipe (Hagen–Poiseuille)", "Taylor–Couette", "Stokes' first problem (started plate)", "Stokes' second problem (oscillating plate)"], key="fl_v_which")
    try:
        c = st.columns(4)
        if which.startswith("Plane"):
            g = float(c[0].number_input("pressure gradient G = −dp/dx", -50.0, 50.0, 2.0, key="fl_pp_g"))
            h = float(c[1].number_input("gap h", 0.01, 100.0, 1.0, key="fl_pp_h"))
            mu = float(c[2].number_input("viscosity μ", 0.001, 100.0, 0.5, key="fl_pp_mu"))
            uw = float(c[3].number_input("upper wall speed U", -20.0, 20.0, 0.0, key="fl_pp_u"))
            flow = _cached(("pp", g, h, mu, uw), lambda: ff.plane_poiseuille(g, h, mu, 1.0, uw))
            slabel = "y"
        elif which.startswith("Pipe"):
            g = float(c[0].number_input("pressure gradient G = −dp/dz", 0.001, 1000.0, 4.0, key="fl_pi_g"))
            r = float(c[1].number_input("radius R", 0.001, 10.0, 0.5, key="fl_pi_r", format="%.4g"))
            mu = float(c[2].number_input("viscosity μ", 0.0001, 100.0, 0.1, key="fl_pi_mu", format="%.4g"))
            rho = float(c[3].number_input("density ρ", 0.1, 20000.0, 1.0, key="fl_pi_rho"))
            flow = _cached(("pipe", g, r, mu, rho), lambda: ff.pipe_poiseuille(g, r, mu, rho))
            slabel = "r"
        elif which.startswith("Taylor"):
            ri = float(c[0].number_input("inner radius", 0.1, 10.0, 1.0, key="fl_tc_ri"))
            ro = float(c[1].number_input("outer radius", 0.2, 20.0, 2.0, key="fl_tc_ro"))
            wi = float(c[2].number_input("inner Ω", -20.0, 20.0, 1.0, key="fl_tc_wi"))
            wo = float(c[3].number_input("outer Ω", -20.0, 20.0, 0.0, key="fl_tc_wo"))
            flow = _cached(("tc", ri, ro, wi, wo), lambda: ff.taylor_couette(ri, ro, wi, wo))
            slabel = "r"
        elif which.startswith("Stokes' first"):
            nu = float(c[0].number_input("kinematic viscosity ν", 0.0001, 10.0, 0.01, key="fl_s1_nu", format="%.4g"))
            t = float(c[1].number_input("time t", 0.01, 1000.0, 2.0, key="fl_s1_t"))
            u0 = float(c[2].number_input("plate speed U", 0.1, 20.0, 1.0, key="fl_s1_u"))
            flow = _cached(("s1", nu, t, u0), lambda: ff.stokes_first(u0, nu, t), "Solving the diffusion problem numerically…")
            slabel = "y"
        else:
            nu = float(c[0].number_input("kinematic viscosity ν", 0.0001, 10.0, 0.01, key="fl_s2_nu", format="%.4g"))
            om = float(c[1].number_input("frequency ω", 0.01, 100.0, 2.0, key="fl_s2_om"))
            t = float(c[2].number_input("time t", 0.0, 100.0, 1.0, key="fl_s2_t"))
            flow = _cached(("s2", nu, om, t), lambda: ff.stokes_second(1.0, nu, om, t))
            slabel = "y"
    except FluidError as exc:
        st.error(str(exc))
        return
    if flow.note:
        st.caption(flow.note)
    for name, e in flow.fields.items():
        st.latex(name + " = " + sp.latex(e))
    cols = st.columns(min(len(flow.metrics), 4))
    for i, (k, v) in enumerate(flow.metrics.items()):
        cols[i % len(cols)].metric(k, f"{v:.5g}")
    series = {k: v for k, v in flow.profile.items() if k != "s"}
    show_figure(plots.profile_figure(flow.profile["s"], series, slabel, flow.name), width="stretch", key="fl_v_fig")
    render_checks(flow.checks, "The solution against the Navier–Stokes equations")
    if which.startswith("Plane") and "G" in flow.params:
        U, h, g, mu = flow.params["U"], flow.params["h"], flow.params["G"], flow.params["mu"]
        grad = sp.Matrix([[0, sp.Float(U / h + g * h / (2 * mu), 12)], [0, 0]])          # du/dy at y = 0
        render_next_steps([s for s in [fl.gradient_step(grad, "the wall velocity gradient ∇u (shear at y = 0)")] if s is not None], "fl_ns1")


# ------------------------------------------------------------------------------------------ tab 2

def _boundary_tab() -> None:
    beta = float(st.slider("Falkner–Skan parameter β (0 = flat plate, 1 = stagnation point, below 0 = adverse gradient)", -0.19, 1.9, 0.0, 0.01, key="fl_b_beta"))
    try:
        res = _cached(("fs", beta), lambda: fb.falkner_skan(beta))
    except FluidError as exc:
        st.error(str(exc))
        return
    st.latex(r"f''' + f f'' + \beta (1 - f'^2) = 0,\quad f(0) = f'(0) = 0,\ f'(\infty) = 1,\qquad m = \frac{\beta}{2-\beta}")
    c = st.columns(5)
    c[0].metric("f″(0)", f"{res.wall_shear:.6f}")
    c[1].metric("C_f √Re_x", f"{res.cf_sqrt_re:.5f}")
    c[2].metric("δ*/√(νx/U)", f"{res.d_star_coeff:.5f}")
    c[3].metric("θ/√(νx/U)", f"{res.theta_coeff:.5f}")
    c[4].metric("shape factor H", f"{res.shape_factor:.4f}")
    show_figure(plots.bl_profiles_figure(_cached(("fam", beta), lambda: {b: fb.falkner_skan(b) for b in sorted({-0.15, 0.0, 0.5, 1.0, round(beta, 3)})})), width="stretch", key="fl_b_fig")
    render_checks(res.checks, "The similarity solution")
    with st.expander("Thickness against distance along the wall"):
        nu = float(st.number_input("ν", 1e-7, 1.0, 1e-3, key="fl_b_nu", format="%.3g"))
        xs = np.linspace(0.1, 2.0, 100)
        gr = fb.thickness_growth(res, xs, nu)
        show_figure(plots.lines_figure(xs, {"δ₉₉": gr["delta99"], "δ*": gr["delta*"], "θ": gr["theta"]}, "x", "thickness", f"Boundary-layer thicknesses for U_e = x^{res.m:.3g}"), width="stretch", key="fl_b_fig2")
    with st.expander("Where does it separate?"):
        root, ck = _cached(("sep",), fb.separation_beta)
        st.metric("separation parameter β_sep", f"{root:.6f}")
        render_checks(ck, "Zero wall shear")


# ------------------------------------------------------------------------------------------ tab 3

def _potential_tab() -> None:
    which = st.radio("Flow", ["Cylinder with circulation", "Build your own (superposition)", "Source in a stream (Rankine half-body)"], horizontal=True, key="fl_p_which")
    try:
        if which.startswith("Cylinder"):
            c = st.columns(4)
            u = float(c[0].number_input("stream speed U", 0.1, 50.0, 1.0, key="fl_c_u"))
            a = float(c[1].number_input("radius a", 0.1, 10.0, 1.0, key="fl_c_a"))
            g = float(c[2].slider("circulation Γ (counter-clockwise)", -30.0, 30.0, 3.0, key="fl_c_g"))
            rho = float(c[3].number_input("density ρ", 0.1, 20000.0, 1.0, key="fl_c_rho"))
            cyl = _cached(("cyl", u, a, g, rho), lambda: fp.cylinder(u, a, g, rho))
            m = st.columns(4)
            m[0].metric("drag per span", f"{cyl.drag:.2e}")
            m[1].metric("lift per span", f"{cyl.lift:.6g}")
            m[2].metric("−ρUΓ", f"{-rho * u * g:.6g}")
            m[3].metric("Γ/(4πUa)", f"{g / (4 * np.pi * u * a):.4f}")
            grid = _cached(("cylgrid", u, a, g), lambda: fp.grid_fields(cyl.flow, (-3 * a, 3 * a), (-3 * a, 3 * a), 141))
            show_figure(plots.streamlines_figure(grid, f"Streamlines, Γ = {g:g}", a), width="stretch", key="fl_c_fig")
            show_figure(plots.cp_figure(cyl.theta, cyl.cp, g), width="stretch", key="fl_c_cp")
            render_checks(cyl.checks, "The flow against the physics")
        elif which.startswith("Build"):
            n = int(st.slider("number of elements", 1, 4, 2, key="fl_e_n"))
            elems = []
            for i in range(n):
                c = st.columns(4)
                kind = c[0].selectbox(f"element {i + 1}", ["uniform", "source", "vortex", "doublet"], index=min(i, 1) if i < 2 else 2, key=f"fl_e_k{i}")
                s = float(c[1].number_input("strength", -50.0, 50.0, 1.0 if i == 0 else 3.0, key=f"fl_e_s{i}", help="uniform: speed along +x; source: volume flux; vortex: circulation (counter-clockwise); doublet: κ in κ/(2π(z−z₀))"))
                x0 = float(c[2].number_input("x₀", -5.0, 5.0, 0.0 if i == 0 else float(i), key=f"fl_e_x{i}"))
                y0 = float(c[3].number_input("y₀", -5.0, 5.0, 0.0, key=f"fl_e_y{i}"))
                elems.append(fp.Element(kind, s, 0.0 if kind == "uniform" else x0, 0.0 if kind == "uniform" else y0))
            flow = _cached(("sup", tuple((e.kind, e.strength, e.x0, e.y0) for e in elems)), lambda: fp.superposition(elems))
            st.latex(r"w(z) = " + sp.latex(flow.w))
            grid = _cached(("supgrid", tuple((e.kind, e.strength, e.x0, e.y0) for e in elems)), lambda: fp.grid_fields(flow, (-5, 5), (-5, 5), 141))
            show_figure(plots.streamlines_figure(grid, "Streamlines of the superposition"), width="stretch", key="fl_e_fig")
            render_checks(flow.checks, "The potential")
        else:
            c = st.columns(2)
            u = float(c[0].number_input("stream speed U", 0.1, 50.0, 1.0, key="fl_h_u"))
            m_ = float(c[1].number_input("source strength m", 0.1, 100.0, 4.0, key="fl_h_m"))
            ck, info = _cached(("half", u, m_), lambda: fp.rankine_half_body(u, m_))
            st.metric("stagnation point x = −m/(2πU)", f"{info['stagnation x']:.5g}")
            st.metric("asymptotic half-width m/(2U)", f"{info['asymptotic half-width']:.5g}")
            flow = fp.superposition([fp.Element("uniform", u), fp.Element("source", m_)])
            show_figure(plots.streamlines_figure(_cached(("halfgrid", u, m_), lambda: fp.grid_fields(flow, (-6, 10), (-6, 6), 161)), "Source in a uniform stream"), width="stretch", key="fl_h_fig")
            render_checks(ck, "Rankine half-body")
            render_checks(_cached(("srcflux",), fp.source_flux_check), "Flux of a source through circles")
    except FluidError as exc:
        st.error(str(exc))


# ------------------------------------------------------------------------------------------ tab 4

def _waves_tab() -> None:
    which = st.radio("Topic", ["KdV: one soliton", "KdV: two solitons collide", "KdV: a hump breaks up", "Water-wave soliton", "Hydraulic jump", "Dam break"], horizontal=True, key="fl_w_which")
    try:
        if which == "KdV: one soliton":
            k = float(st.slider("κ (height 2κ², speed 4κ²)", 0.3, 2.0, 1.0, 0.05, key="fl_k1_k"))
            render_checks(fw.check_soliton(k), "Soliton against the equation and its invariants")
            run = _cached(("k1", k), lambda: fw.one_soliton(k), "Integrating the KdV equation…")
            show_figure(plots.kdv_snapshots_figure(run.x, run.t, run.u, [0, len(run.t) // 2, len(run.t) - 1]), width="stretch", key="fl_k1_fig")
            render_checks(run.checks, "Pseudo-spectral solution against the exact one")
        elif which == "KdV: two solitons collide":
            c = st.columns(2)
            k1 = float(c[0].slider("κ₁ (faster)", 0.6, 2.0, 1.4, 0.05, key="fl_k2_k1"))
            k2 = float(c[1].slider("κ₂ (slower)", 0.3, 1.5, 0.9, 0.05, key="fl_k2_k2"))
            run = _cached(("k2", k1, k2), lambda: fw.two_solitons(k1, k2), "Integrating the collision…")
            show_figure(plots.kdv_heatmap_figure(run.x, run.t, run.u), width="stretch", key="fl_k2_hm")
            show_figure(plots.kdv_snapshots_figure(run.x, run.t, run.u, [0, len(run.t) // 2, len(run.t) - 1]), width="stretch", key="fl_k2_fig")
            render_checks(run.checks, "Conservation and phase shifts")
        elif which == "KdV: a hump breaks up":
            c = st.columns(2)
            a = float(c[0].number_input("hump height A", 0.5, 8.0, 4.0, key="fl_k3_a"))
            w = float(c[1].number_input("hump width w", 1.0, 6.0, 3.0, key="fl_k3_w"))
            run = _cached(("k3", a, w), lambda: fw.breakup(a, w), "Integrating the break-up…")
            show_figure(plots.kdv_heatmap_figure(run.x, run.t, run.u), width="stretch", key="fl_k3_hm")
            show_figure(plots.kdv_snapshots_figure(run.x, run.t, run.u, [0, len(run.t) // 3, len(run.t) - 1]), width="stretch", key="fl_k3_fig")
            render_checks(run.checks, "Inverse-scattering prediction")
        elif which == "Water-wave soliton":
            c = st.columns(3)
            a = float(c[0].number_input("amplitude a", 0.001, 5.0, 0.2, key="fl_ws_a"))
            h = float(c[1].number_input("depth h", 0.01, 100.0, 1.0, key="fl_ws_h"))
            g = float(c[2].number_input("g", 0.1, 30.0, 9.81, key="fl_ws_g"))
            render_checks(fw.water_soliton(a, h, g), "Long-wave soliton")
            render_checks(fw.linear_wave_speed(h, g), "Linear shallow-water waves")
        elif which == "Hydraulic jump":
            c = st.columns(3)
            h1 = float(c[0].number_input("upstream depth h₁", 0.01, 10.0, 0.2, key="fl_hj_h"))
            fr = float(c[1].slider("upstream Froude number", 0.3, 8.0, 3.0, key="fl_hj_fr"))
            g = float(c[2].number_input("g", 0.1, 30.0, 9.81, key="fl_hj_g"))
            vals, ck = fw.hydraulic_jump(h1, fr, g)
            m = st.columns(4)
            for col, (label, value) in zip(m, [("h₂/h₁", vals["h2/h1"]), ("Fr₂", vals["Fr2"]), ("head loss", vals["head loss"]), ("u₂", vals["u2"])]):
                col.metric(label, f"{value:.5g}")
            render_checks(ck, "Conservation across the jump and the second law")
        else:
            c = st.columns(3)
            hl = float(c[0].number_input("left depth", 0.1, 10.0, 1.0, key="fl_db_hl"))
            hr = float(c[1].number_input("right depth", 0.01, 9.9, 0.2, key="fl_db_hr"))
            t = float(c[2].number_input("time", 0.1, 4.0, 2.0, key="fl_db_t"))
            d = _cached(("db", hl, hr, t), lambda: fw.dam_break(hl, hr, t), "Running the finite-volume simulation…")
            show_figure(plots.dam_break_figure(d), width="stretch", key="fl_db_fig")
            render_checks(d.checks, "Dam break against Stoker's solution")
            with st.expander("Grid convergence"):
                render_checks(_cached(("dbc", hl, hr), lambda: fw.dam_break_convergence(hl, hr, min(t, 1.5)), "Refining the grid…"), "Convergence")
    except FluidError as exc:
        st.error(str(exc))


# ------------------------------------------------------------------------------------------ tab 5

def _dimension_tab() -> None:
    names = [*fd.PRESETS, "Your own"]
    pick = st.selectbox("Problem", names, key="fl_d_pick")
    try:
        if pick == "Your own":
            text = st.text_area("Variables, one per line as  name: unit  (SI units, e.g. rho: kg/m^3)", "G: Pa/m\nD: m\nrho: kg/m^3\nmu: Pa*s\nV: m/s", key="fl_d_text", height=130)
            units = {}
            for line in [x for x in text.splitlines() if x.strip()]:
                if ":" not in line:
                    raise FluidError(f"'{line.strip()}': write name: unit.")
                n, u = line.split(":", 1)
                units[n.strip()] = u.strip()
            res = fd.pi_groups(units)
        else:
            res = fd.analyse_preset(pick)
    except FluidError as exc:
        st.error(str(exc))
        return
    st.markdown(f"**{len(res.variables)} variables, rank {res.rank} ⇒ {len(res.groups)} dimensionless group(s)**")
    for g in res.expressions:
        st.latex(r"\Pi = " + sp.latex(g))
    st.table({"variable": list(res.variables), "unit": list(res.variables.values())})
    render_checks(res.checks, "Buckingham π")
    render_next_steps([s for s in [fl.dimension_matrix_step(res.matrix), fl.dimensional_step()] if s is not None], "fl_ns5")
    with st.expander("The theorem's consequence, tested on this mode's exact solutions"):
        render_checks(_cached(("scal",), fd.scaling_checks, "Solving at several scales…"), "Dimensionless numbers are universal")


def _guide() -> None:
    st.markdown("""
**Viscous flows.** Each exact solution is substituted into the incompressible Navier–Stokes equations (the residual is simplified to zero), checked against its boundary conditions, and then solved a second, independent way — a boundary-value solver for the plane and Taylor–Couette flows, quadrature for the pipe flux
(Q = πGR⁴/8μ), and a Crank–Nicolson finite-difference solve of the diffusion equation for Stokes' first problem.

**Boundary layers.** The Falkner–Skan family (outer speed U_e ∝ x^m) by collocation. Tested against the known wall shear (0.46960, 1.23259, 0.92768), against the boundary-layer equations and continuity on a grid, against von Kármán's momentum integral, and against the Hartree separation value β = −0.19884, which is found by making β an unknown.

**Potential flow.** φ and ψ are built in real form and compared with the complex potential (Cauchy–Riemann, harmonicity, dw/dz = u − iv). For the cylinder the surface pressure is *integrated*: drag is zero (d'Alembert), lift is −ρUΓ for counter-clockwise Γ (Kutta–Joukowski), and Blasius's contour-integral theorem gives the same force.

**Waves & solitons.** KdV is solved by a Fourier pseudo-spectral method with an integrating factor. A soliton is compared with the exact one; two solitons collide and emerge with the closed-form phase shifts; a hump's soliton heights follow the discrete spectrum of the Schrödinger operator. The shallow-water pieces are the hydraulic jump (the second law forbids the reverse jump) and the dam break against Stoker's exact solution.

**Dimensional analysis.** The null space of the dimension matrix gives the π groups (it builds on the Dimensional-analysis module's unit parsing); the scaling consequences are tested on the exact solutions above.

**Limits.** Incompressible, constant-property flow; steady laminar similarity solutions (the page notes when Re or Rayleigh's criterion says the solution would not be realised); 2-D potential flow; a first-order scheme for the dam break; periodic boundaries for KdV.
""")


def render_fluids_tab() -> None:
    st.subheader("💧 Fluids")
    st.caption("Exact viscous flows, boundary layers, potential flow, shallow-water waves and KdV solitons, and Buckingham π — each result shown with the equations and exact solutions it was checked against.")
    render_template_bar("fluids", _template_payload)
    tabs = st.tabs(["🫗 Viscous flows", "🧱 Boundary layers", "🌀 Potential flow", "🌊 Waves & solitons", "🔣 Dimensional analysis", "📖 Guide"])
    with tabs[0]:
        _viscous_tab()
    with tabs[1]:
        _boundary_tab()
    with tabs[2]:
        _potential_tab()
    with tabs[3]:
        _waves_tab()
    with tabs[4]:
        _dimension_tab()
    with tabs[5]:
        _guide()
