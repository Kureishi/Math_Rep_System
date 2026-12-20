"""
Electromagnetism, tabs 4-6: ENERGY FLOW (Poynting's theorem, forces and momentum), RADIATION (Larmor, Liénard-Wiechert, charges in fields) and the MAXWELL / VECTOR-CALCULUS CHECKER.
The mathematics is in modules/em_energy.py, modules/em_radiation.py and modules/em_maxwell.py.
"""
import math

import numpy as np
import streamlit as st
import sympy as sp

from math_rep.modules import em_energy as ee
from math_rep.modules import em_links as el
from math_rep.modules import em_maxwell as emx
from math_rep.modules import em_plots as plots
from math_rep.modules import em_radiation as er
from math_rep.modules import em_statics as es
from math_rep.modules.em_common import C0, E_CHARGE, M_ELECTRON, M_PROTON, EMError, eng, parse_vector
from math_rep.ui.a11y import show_figure
from math_rep.ui.em_common import cached, fmt_vec, num, persisted
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps


# ------------------------------------------------------------------------------------------ energy flow

def _fdtd_panel() -> None:
    st.markdown("A 1-D plane wave (E_x, H_y) on a Yee grid between **perfectly conducting walls**, driven by a sheet of current. The energy bookkeeping is the discrete Poynting theorem, which this scheme obeys exactly.")
    c1, c2, c3 = st.columns(3)
    length = c1.number_input("Box length (m)", min_value=0.5, value=6.0, key="em_fd_len", format="%.6g")
    cells = int(c2.slider("Cells", 100, 4000, 600, key="em_fd_cells"))
    f0 = c3.number_input("Frequency f0 (Hz)", min_value=1e3, value=300e6, key="em_fd_f0", format="%.6g")
    d1, d2, d3 = st.columns(3)
    er_t = d1.text_input("εr(z)", "1 + 3*Heaviside(z-4)", key="em_fd_er", help="relative permittivity as a function of z (metres)")
    sg_t = d2.text_input("σ(z) in S/m", "0.05*Heaviside(z-4.5)", key="em_fd_sigma")
    src = d3.selectbox("Source", ["pulse", "cw"], key="em_fd_src")
    e1, e2, e3 = st.columns(3)
    sz = e1.number_input("Source position (m)", min_value=0.01, value=1.5, key="em_fd_sz", format="%.6g")
    t_end = e2.number_input("Run time (ns)", min_value=1.0, value=60.0, key="em_fd_t", format="%.6g")
    walls = e3.selectbox("Ends", ["pec", "abc"], key="em_fd_walls", format_func=lambda w: "perfectly conducting walls (closed)" if w == "pec" else "absorbing ends (open)")
    try:
        spec = ee.FDTDSpec(length=length, cells=cells, er=er_t, sigma=sg_t, source_z=sz, source=src, f0=f0, t_end=t_end * 1e-9, walls=walls)
        run = cached(("fdtd", length, cells, er_t, sg_t, src, f0, sz, t_end, walls), lambda: ee.run_fdtd(spec))
    except EMError as exc:
        st.error(str(exc))
        return
    show_figure(plots.fdtd_figure(run.z, run.t, run.E, run.t_all, run.energy, run.work, run.joule), width="stretch", key="em_fd_fig")
    m1, m2, m3 = st.columns(3)
    m1.metric("energy stored at the end", eng(float(run.energy[-1]), "J/m²"))
    m2.metric("work done by the source", eng(float(run.work[-1]), "J/m²"))
    m3.metric("heat produced", eng(float(run.joule[-1]), "J/m²"))
    st.caption(f"{len(run.t_all):,} steps of {eng(run.dt, 's')} on cells of {eng(run.dz, 'm')} (Courant number {spec.courant}).")
    render_checks(run.checks, "Poynting-theorem checks")


def _interface_panel() -> None:
    st.markdown("A pulse meets a dielectric interface at normal incidence. R and T come from the **energy fluxes** of the simulated pulses, not from the Fresnel formulas they are then compared with.")
    c1, c2 = st.columns(2)
    n1 = c1.number_input("n₁ (incident side)", min_value=1.0, value=1.0, key="em_fr_n1", format="%.6g")
    n2 = c2.number_input("n₂", min_value=1.0, value=2.0, key="em_fr_n2", format="%.6g")
    res = persisted("em_fr", "Run the interface experiment", lambda: ee.fresnel_experiment(n1, n2))
    if res is not None:
        show_figure(plots.pulses_figure(res.t, res.e_incident, res.e_reflected, res.e_transmitted), width="stretch", key="em_fr_fig")
        m1, m2, m3 = st.columns(3)
        m1.metric("R measured / Fresnel", f"{res.r_measured:.4f} / {res.r_exact:.4f}")
        m2.metric("T measured / Fresnel", f"{res.t_measured:.4f} / {res.t_exact:.4f}")
        m3.metric("R + T", f"{res.r_measured + res.t_measured:.4f}")
        render_checks(res.checks, "Interface checks")
        render_next_steps(el.present(el.optics_step(res.n1, res.n2)), "em_fr_ns")


def _medium_panel() -> None:
    st.markdown("A continuous wave enters a conducting half-space; its amplitude falls as exp(−α z) with α = Im k, k² = ω²μ0ε + iωμ0σ.")
    c1, c2, c3 = st.columns(3)
    sigma = c1.number_input("Conductivity σ (S/m)", min_value=1e-3, value=0.5, key="em_at_sigma", format="%.6g")
    er_ = c2.number_input("εr", min_value=1.0, value=1.0, key="em_at_er", format="%.6g")
    f0 = c3.number_input("Frequency (Hz)", min_value=1e5, value=300e6, key="em_at_f0", format="%.6g")
    res = persisted("em_at", "Run the attenuation experiment", lambda: ee.attenuation_experiment(sigma, er_, f0))
    if res is not None:
        z0 = res.z - res.z[0]
        fig = plots.convergence_figure(z0 + 1e-12, {"simulated amplitude": res.envelope / res.envelope[0]}, None, "depth into the medium (m)", "|E| / |E| at the surface", "Field amplitude inside the conductor")
        fig.update_xaxes(type="linear")
        show_figure(fig, width="stretch", key="em_at_fig")
        st.caption(f"α measured {res.alpha_measured:.4f} /m, exact {res.alpha_exact:.4f} /m; skin depth 1/α = {eng(res.skin_depth, 'm')}.")
        render_checks(res.checks, "Attenuation checks")
    if st.button("Check the radiation of a current sheet (η0 K/2)", key="em_sheet_run"):
        _, _, ck = ee.sheet_current_amplitude()
        st.session_state["em_sheet_ck"] = ck
    if "em_sheet_ck" in st.session_state:
        render_checks(st.session_state["em_sheet_ck"], "Current sheet")


def _steady_panel() -> None:
    which = st.radio("Example", ["Resistive wire", "Charging capacitor", "Coaxial cable"], horizontal=True, key="em_sf_which")
    try:
        if which == "Resistive wire":
            c1, c2, c3, c4 = st.columns(4)
            ex = ee.resistive_wire(c1.number_input("I (A)", value=2.0, key="em_w_I", format="%.6g"), c2.number_input("radius (m)", min_value=1e-6, value=1e-3, key="em_w_a", format="%.6g"),
                                   c3.number_input("length (m)", min_value=1e-3, value=1.0, key="em_w_L", format="%.6g"), c4.number_input("σ (S/m)", min_value=1.0, value=5.8e7, key="em_w_s", format="%.6g"))
            st.caption("E along the wire is I/(σA); H circles it (Ampère). S = E × H points INTO the wire everywhere: the energy that heats a resistor arrives through its sides, not along it.")
        elif which == "Charging capacitor":
            c1, c2, c3, c4 = st.columns(4)
            ex = ee.charging_capacitor(c1.number_input("plate radius (m)", min_value=1e-4, value=0.05, key="em_c_a", format="%.6g"), c2.number_input("gap (m)", min_value=1e-5, value=2e-3, key="em_c_d", format="%.6g"),
                                       c3.number_input("V (V)", value=100.0, key="em_c_V", format="%.6g"), c4.number_input("dV/dt (V/s)", value=1e3, key="em_c_dv", format="%.6g"))
            st.caption("B_φ comes from the Ampère–Maxwell law with the displacement current; S points radially inward at the edge of the gap.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            ex = ee.coax_power(c1.number_input("V (V)", value=50.0, key="em_x_V", format="%.6g"), c2.number_input("I (A)", value=0.5, key="em_x_I", format="%.6g"),
                               c3.number_input("inner radius (m)", min_value=1e-6, value=1e-3, key="em_x_a", format="%.6g"), c4.number_input("outer radius (m)", min_value=2e-6, value=4e-3, key="em_x_b", format="%.6g"))
    except EMError as exc:
        st.error(str(exc))
        return
    st.table({"quantity": [r[0] for r in ex.rows], "value": [f"{eng(r[1], r[2])}" for r in ex.rows]})
    render_checks(ex.checks, f"{ex.title}: checks")


def _stress_panel() -> None:
    which = st.radio("Question", ["Force on charges inside a sphere", "Force between two current loops", "The stress tensor at a point", "Radiation pressure"], horizontal=True, key="em_st_which")
    try:
        if which == "Force on charges inside a sphere":
            st.caption("Charges inside the sphere feel the force ∮ T·n dA; it is compared with the Coulomb forces of the charges outside.")
            text = st.text_area("Charges `q x y z`", "1e-9 0 0 0\n-2e-9 0.1 0 0\n3e-9 1.0 0.3 0\n1.5e-9 -0.8 0.5 0.2", key="em_st_text", height=110)
            c1, c2 = st.columns(2)
            centre = parse_vector(c1.text_input("Sphere centre", "0.05, 0, 0", key="em_st_c"), "centre")
            radius = c2.number_input("Sphere radius (m)", min_value=1e-4, value=0.4, key="em_st_r", format="%.6g")
            charges = es.parse_charges(text)
            inside = np.linalg.norm(charges.pos - centre, axis=1) < radius
            ck, f_s, f_d = ee.charges_by_stress(charges, inside, centre, radius)
            st.caption(f"{int(inside.sum())} charge(s) inside, {int((~inside).sum())} outside. Force from the stress tensor: {fmt_vec(f_s, 'N')}; direct sum: {fmt_vec(f_d, 'N')}.")
            render_checks(ck, "Stress tensor against Coulomb")
        elif which == "Force between two current loops":
            c1, c2, c3, c4 = st.columns(4)
            r1 = c1.number_input("loop 1 radius (m)", min_value=1e-3, value=0.1, key="em_sl_r1", format="%.6g")
            i1 = c2.number_input("I₁ (A)", value=3.0, key="em_sl_i1", format="%.6g")
            r2 = c3.number_input("loop 2 radius (m)", min_value=1e-3, value=0.12, key="em_sl_r2", format="%.6g")
            i2 = c4.number_input("I₂ (A)", value=2.0, key="em_sl_i2", format="%.6g")
            gap = st.number_input("Distance between the planes (m)", min_value=0.05, value=0.3, key="em_sl_gap", format="%.6g")
            l1, l2 = es.loop_wire((0, 0, 0), r1, (0, 0, 1), i1), es.loop_wire((0, 0, gap), r2, (0, 0, 1), i2)
            ck, f_s, f_d = ee.loops_by_stress(l1, l2, np.zeros(3), 1.4 * r1)
            st.caption(f"Force on loop 1: stress tensor {fmt_vec(f_s, 'N')}, direct I∮dl×B {fmt_vec(f_d, 'N')} (parallel currents attract).")
            render_checks(ck, "Stress tensor against I dl × B")
        elif which == "The stress tensor at a point":
            c1, c2 = st.columns(2)
            e = parse_vector(c1.text_input("E (V/m)", "1000, 0, 0", key="em_sp_E"), "E")
            b = parse_vector(c2.text_input("B (T)", "0, 0, 0", key="em_sp_B"), "B")
            t, ev, ck = ee.stress_properties(e, b)
            st.latex(r"T = \begin{pmatrix}" + r"\\".join("&".join(f"{t[i, j]:.4g}" for j in range(3)) for i in range(3)) + r"\end{pmatrix}\ \mathrm{Pa}")
            st.caption("Principal stresses (eigenvalues): " + ", ".join(f"{x:.4g}" for x in ev) + " Pa — negative is tension along a field line… the sign convention is T·n = force per area on the volume the normal points out of.")
            render_checks(ck, "Stress tensor identities")
            render_next_steps(el.present(el.stress_step(t)), "em_sp_ns")
        else:
            e0 = num("Plane-wave amplitude E0 (V/m)", "em_pw_e0", 100.0, 1e-9)
            st.caption(f"Intensity S = ε0 c E0²/2 on average; momentum flux u = ε0 E² (peak {eng(8.8541878128e-12 * e0 ** 2, 'Pa')}).")
            render_checks(ee.plane_wave_pressure(e0), "Momentum flux of a plane wave")
    except EMError as exc:
        st.error(str(exc))


def energy_tab() -> None:
    tabs = st.tabs(["🌊 Pulse & energy (FDTD)", "🔀 Interface (Fresnel)", "🧱 Conducting medium", "🔌 Steady fluxes", "⚙️ Stress tensor & forces"])
    with tabs[0]:
        _fdtd_panel()
    with tabs[1]:
        _interface_panel()
    with tabs[2]:
        _medium_panel()
    with tabs[3]:
        _steady_panel()
    with tabs[4]:
        _stress_panel()


# ------------------------------------------------------------------------------------------ radiation

def _radiation_panel() -> None:
    st.markdown("The exact Liénard–Wiechert fields of a charge on a prescribed path, evaluated at the retarded time; the Poynting flux through a large sphere is compared with Larmor's and Liénard's closed forms.")
    kind = st.selectbox("Path", ["Oscillating charge (Hertzian dipole)", "Circular orbit", "Typed path"], key="em_rad_kind")
    c1, c2, c3 = st.columns(3)
    q = c1.number_input("Charge q (C)", value=1e-9, key="em_rad_q", format="%.6g")
    try:
        if kind.startswith("Oscillating"):
            amp = c2.number_input("Amplitude A (m)", min_value=1e-9, value=1e-3, key="em_rad_A", format="%.6g")
            f = c3.number_input("Frequency (Hz)", min_value=1e3, value=100e6, key="em_rad_f", format="%.6g")
            traj = er.oscillating_charge(q, amp, f)
        elif kind == "Circular orbit":
            rad = c2.number_input("Orbit radius (m)", min_value=1e-6, value=0.5, key="em_rad_R", format="%.6g")
            f = c3.number_input("Frequency (Hz)", min_value=1e3, value=80e6, key="em_rad_f2", format="%.6g")
            traj = er.circular_charge(q, rad, f)
        else:
            x = st.text_input("x(t)", "0.01*sin(w*t)", key="em_rad_x")
            y = st.text_input("y(t)", "0.005*sin(2*w*t)", key="em_rad_y")
            z = st.text_input("z(t)", "0", key="em_rad_z")
            w = c2.number_input("ω (rad/s)", min_value=1e3, value=2 * math.pi * 30e6, key="em_rad_w", format="%.6g")
            traj = er.custom_charge(q, x, y, z, {"w": w}, 2 * math.pi / w)
    except EMError as exc:
        st.error(str(exc))
        return
    st.caption(traj.description)
    res = cached(("rad", kind, q, traj.description), lambda: er.check_radiation(traj))
    ck, f1, f2 = res
    p_ref = er.mean_lienard_power(traj)
    m1, m2, m3 = st.columns(3)
    m1.metric("mean power, from the fields' Poynting flux", eng(f1.mean_power, "W"))
    m2.metric("mean power, Liénard formula", eng(p_ref, "W"))
    m3.metric("sphere radius used", eng(f1.radius, "m"))
    theta = np.arccos(np.clip(f1.normals[:, 2], -1, 1))
    closed = None
    if traj.name == "oscillating charge" and traj.period is not None:
        a0 = traj.extent * (2 * math.pi / traj.period) ** 2
        closed = 0.5 * er.q_pattern(q, a0, theta)
    show_figure(plots.pattern_figure(theta, f1.pattern, closed, "Mean radiated power per solid angle against the polar angle (every direction of the sphere rule)"), width="stretch", key="em_rad_pat")
    render_checks(ck, "Radiated power: Poynting flux against Larmor / Liénard")
    c1, c2 = st.columns(2)
    with c1.expander("∮ dP/dΩ dΩ = Larmor power"):
        render_checks(er.check_larmor_integral(q), "Angular integral")
    with c2.expander("Uniform motion: no radiation, Lorentz-contracted Coulomb field"):
        beta = num("β = v/c", "em_um_beta", 0.8, 0.0, 0.99)
        if beta > 0:
            render_checks(er.check_uniform_motion(q, beta), "Uniform motion")


def _motion_panel() -> None:
    st.markdown("A charged particle in uniform E and B, advanced by the Boris scheme (a half electric kick, a magnetic rotation that preserves |p| exactly, a half kick), relativistic.")
    which = st.radio("Experiment", ["Gyration in a magnetic field", "E × B drift"], horizontal=True, key="em_bo_which")
    species = st.radio("Particle", ["electron", "proton"], horizontal=True, key="em_bo_species")
    q, m = (-E_CHARGE, M_ELECTRON) if species == "electron" else (E_CHARGE, M_PROTON)
    try:
        if which.startswith("Gyration"):
            c1, c2 = st.columns(2)
            b = c1.number_input("B (T)", min_value=1e-6, value=1e-3, key="em_bo_B", format="%.6g")
            beta = c2.slider("speed v/c", 0.001, 0.95, 0.3, key="em_bo_beta")
            run, ck = cached(("boris", species, b, beta), lambda: er.check_gyration(q, m, b, beta))
            show_figure(plots.trajectory_figure(run.r, f"{species} orbit in B = {b:g} T"), width="stretch", key="em_bo_fig")
            g = 1 / math.sqrt(1 - beta ** 2)
            p_rad = er.cyclotron_power(q, m, b, beta)
            st.caption(f"γ = {g:.4g}; gyroradius {eng(g * m * beta * C0 / (abs(q) * b), 'm')}; cyclotron radiation power q⁴B²γ²v²/(6π ε0 m² c³) = {eng(p_rad, 'W')}, kinetic energy {eng((g - 1) * m * C0 ** 2, 'J')}, so it would lose its energy in about {eng((g - 1) * m * C0 ** 2 / p_rad, 's')} if nothing fed it.")
            render_checks(ck, "Boris integrator against the closed forms")
        else:
            c1, c2 = st.columns(2)
            e = c1.number_input("E (V/m), along x", value=100.0, key="em_bo_E", format="%.6g")
            b = c2.number_input("B (T), along z", min_value=1e-5, value=0.01, key="em_bo_B2", format="%.6g")
            run, ck = cached(("exb", species, e, b), lambda: er.check_exb_drift(q, m, e, b))
            show_figure(plots.trajectory_figure(run.r, f"{species}: cycloid drifting at E/B"), width="stretch", key="em_bo_fig2")
            render_checks(ck, "Drift against E × B/B²")
    except EMError as exc:
        st.error(str(exc))


def radiation_tab() -> None:
    tabs = st.tabs(["📡 Radiated power & patterns", "🌀 Motion in fields"])
    with tabs[0]:
        _radiation_panel()
    with tabs[1]:
        _motion_panel()


# ------------------------------------------------------------------------------------------ the Maxwell checker

def _show_expr(label: str, e: sp.Expr) -> None:
    tex = sp.latex(e)
    if len(tex) < 500:
        st.latex(f"{label} = {tex}")
    else:
        st.markdown(f"**{label}** = (long expression)")
        st.code(sp.sstr(e), language="text")


def _cb_field_preset() -> None:
    e, b = emx.FIELD_PRESETS[st.session_state["em_mx_fpreset"]]
    for i in range(3):
        st.session_state[f"em_mx_e{i}"], st.session_state[f"em_mx_b{i}"] = e[i], b[i]


def _cb_pot_preset() -> None:
    v, a, chi = emx.POTENTIAL_PRESETS[st.session_state["em_mx_ppreset"]]
    st.session_state["em_mx_V"], st.session_state["em_mx_chi"] = v, chi
    for i in range(3):
        st.session_state[f"em_mx_a{i}"] = a[i]


def _fields_panel() -> None:
    ss = st.session_state
    if "em_mx_e0" not in ss:
        ss["em_mx_fpreset"] = "Plane wave in vacuum"
        _cb_field_preset()
    st.markdown("Give E(x, y, z, t) and B(x, y, z, t). Constants are any other names (`c`, `eps0` are the physical ones; `mu0 = 1/(eps0 c²)`).")
    st.selectbox("Example", list(emx.FIELD_PRESETS), key="em_mx_fpreset", on_change=_cb_field_preset)
    cols = st.columns(3)
    for i, n in enumerate("xyz"):
        cols[i].text_input(f"E_{n}", key=f"em_mx_e{i}")
    for i, n in enumerate("xyz"):
        cols[i].text_input(f"B_{n}", key=f"em_mx_b{i}")
    try:
        e_t, b_t = [ss[f"em_mx_e{i}"] for i in range(3)], [ss[f"em_mx_b{i}"] for i in range(3)]
        rep = cached(("mxf", tuple(e_t), tuple(b_t)), lambda: emx.check_maxwell(e_t, b_t))
    except EMError as exc:
        st.error(str(exc))
        return
    _show_expr(r"\rho = \varepsilon_0\nabla\cdot E", rep.rho)
    for n, jc in zip("xyz", rep.J):
        _show_expr(f"J_{n}", jc)
    st.caption("Source-free (ρ = 0 and J = 0): the fields are a vacuum solution." if rep.source_free else "The fields need sources — the ρ and J above.")
    render_checks(rep.checks, "Maxwell's equations and their consequences")


def _potentials_panel() -> None:
    ss = st.session_state
    if "em_mx_V" not in ss:
        ss["em_mx_ppreset"] = "Plane wave in the Lorenz gauge"
        _cb_pot_preset()
    st.markdown("Give V and A; E = −∇V − ∂A/∂t, B = ∇×A. The gauge conditions and gauge invariance are tested, then every Maxwell check on the resulting fields.")
    st.selectbox("Example", list(emx.POTENTIAL_PRESETS), key="em_mx_ppreset", on_change=_cb_pot_preset)
    st.text_input("V(x, y, z, t)", key="em_mx_V")
    cols = st.columns(3)
    for i, n in enumerate("xyz"):
        cols[i].text_input(f"A_{n}", key=f"em_mx_a{i}")
    st.text_input("Gauge function χ(x, y, z, t) to test invariance (V → V − ∂χ/∂t, A → A + ∇χ)", key="em_mx_chi")
    try:
        rep = cached(("mxp", ss["em_mx_V"], tuple(ss[f"em_mx_a{i}"] for i in range(3)), ss["em_mx_chi"]), lambda: emx.check_potentials(ss["em_mx_V"], [ss[f"em_mx_a{i}"] for i in range(3)], ss["em_mx_chi"]))
    except EMError as exc:
        st.error(str(exc))
        return
    st.caption(f"Lorenz condition: {'holds' if rep.lorenz.holds else 'does not hold'} ({rep.lorenz.note}). Coulomb condition: {'holds' if rep.coulomb.holds else 'does not hold'}.")
    render_checks(rep.gauge_checks, "Gauge invariance")
    render_checks(rep.maxwell.checks, "Maxwell's equations for the fields these potentials give")


def _curvilinear_panel() -> None:
    st.markdown("Gradient, divergence, curl and Laplacian in cylindrical or spherical coordinates from the scale factors, checked against the Cartesian operators and against the Christoffel-symbol divergence of the Tensor calculus mode.")
    c1, c2 = st.columns(2)
    system = c1.selectbox("Coordinates", ["spherical", "cylindrical"], key="em_cv_sys")
    kind = c2.radio("Field", ["vector", "scalar"], horizontal=True, key="em_cv_kind")
    cs = emx.SYSTEMS[system]
    if kind == "vector":
        defaults = {"spherical": ["1/r**2", "0", "0"], "cylindrical": ["rho", "rho**2", "z*rho"]}[system]
        cols = st.columns(3)
        comps = [cols[i].text_input(f"F_{cs.coords[i]} (orthonormal component)", defaults[i], key=f"em_cv_c{i}_{system}") for i in range(3)]
    else:
        comps = [st.text_input("f", {"spherical": "r**2*cos(theta)*sin(phi)", "cylindrical": "rho**2*sin(2*phi)+z**2"}[system], key=f"em_cv_f_{system}")]
    try:
        rep = cached(("cv", system, kind, tuple(comps)), lambda: emx.curvilinear_report(system, kind, comps))
    except EMError as exc:
        st.error(str(exc))
        return
    if rep.div is not None:
        _show_expr(r"\nabla\cdot F", rep.div)
        for n, c in zip(cs.coords, rep.curl or []):
            _show_expr(rf"(\nabla\times F)_{{{n}}}".replace("rho", r"\rho").replace("theta", r"\theta").replace("phi", r"\phi"), c)
    if rep.grad is not None and rep.laplacian is not None:
        for n, g in zip(cs.coords, rep.grad):
            _show_expr(rf"(\nabla f)_{{{n}}}".replace("rho", r"\rho").replace("theta", r"\theta").replace("phi", r"\phi"), g)
        _show_expr(r"\nabla^2 f", rep.laplacian)
    render_checks(rep.checks, "Three routes to the same operators")
    render_next_steps(el.present(el.tensor_step(system)), "em_cv_ns")


def maxwell_tab() -> None:
    which = st.radio("Check", ["Fields E, B", "Potentials V, A", "Curvilinear coordinates"], horizontal=True, key="em_mx_which")
    if which == "Fields E, B":
        _fields_panel()
    elif which == "Potentials V, A":
        _potentials_panel()
    else:
        _curvilinear_panel()
