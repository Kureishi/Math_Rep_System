"""
Electromagnetism, tabs 1 and 2: COULOMB AND BIOT-SAVART, and MULTIPOLES.

Each panel builds its source from a preset (with the closed form it will be compared with) or from typed text, draws a field map, and ends with every check that was run. The
mathematics is in modules/em_statics.py and modules/em_multipoles.py; this file collects inputs, shows errors beside the field that caused them and offers hand-offs.
"""
import math

import numpy as np
import streamlit as st

from math_rep.modules import em_links as el
from math_rep.modules import em_multipoles as mp
from math_rep.modules import em_plots as plots
from math_rep.modules import em_statics as es
from math_rep.modules import gpu
from math_rep.modules.em_common import EMError, K_E, MU0, eng, parse_number, parse_table, parse_vector
from math_rep.ui.a11y import show_figure
from math_rep.ui.em_common import cached, fmt_vec, num
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps
from math_rep.ui.theme import backend_chip

PLANES = {"xy": "xy (looking along z)", "xz": "xz (looking along y)", "yz": "yz (looking along x)"}
ELECTRIC_KINDS = ["Typed point charges", "Uniform ring", "Uniform disk", "Uniform segment", "Spherical shell", "Solid ball"]
KIND_KEY = {"Uniform ring": "ring", "Uniform disk": "disk", "Uniform segment": "segment", "Spherical shell": "shell", "Solid ball": "ball"}
MAGNETIC_KINDS = ["Circular loop", "Long straight wire", "Helmholtz pair", "Solenoid (stack of rings)", "Square loop", "Toroidal coil", "Typed path (polyline)", "Parametric curve"]
MAG_KEY = {"Circular loop": "loop", "Long straight wire": "wire", "Helmholtz pair": "helmholtz", "Solenoid (stack of rings)": "solenoid", "Square loop": "square", "Toroidal coil": "toroid"}
DEFAULT_CHARGES = "1e-9   0.10  0  0\n-1e-9 -0.10  0  0\n0.5e-9 0  0.15 0"
DEFAULT_PATH = "0 0 -0.1\n0.1 0 -0.1\n0.1 0 0.1\n0 0 0.1\n0 0 -0.1"


def _plane_controls(prefix: str, default_plane: str, half: float) -> tuple[str, float, float, int]:
    c1, c2, c3, c4 = st.columns(4)
    plane = str(c1.selectbox("Slice plane", list(PLANES), index=list(PLANES).index(default_plane), format_func=lambda k: PLANES[str(k)], key=f"{prefix}_plane"))
    offset = num("Offset along the third axis (m)", f"{prefix}_offset", 0.0)
    c2.empty()
    half_w = c3.number_input("Half-width of the map (m)", min_value=1e-6, value=float(half), key=f"{prefix}_half", format="%.6g")
    n = int(c4.slider("Map resolution", 24, 120, 64, key=f"{prefix}_n"))
    return plane, offset, float(half_w), n


# ------------------------------------------------------------------------------------------ electrostatics

def _electric_panel() -> None:
    st.markdown("Coulomb's law summed over point charges (continuous shapes are turned into many point charges by Gauss–Legendre rules). Lengths in metres, charges in coulombs.")
    kind = st.selectbox("Charge distribution", ELECTRIC_KINDS, key="em_el_kind")
    system = None
    try:
        if kind == "Typed point charges":
            text = st.text_area("Charges: one per line, `q  x  y  z`", value=DEFAULT_CHARGES, key="em_el_text", height=120, help="Charge in coulombs, position in metres; '#' starts a comment; expressions such as 2e-9 or 1/3 are fine.")
            charges = es.parse_charges(text)
            title, closed, extent = "point charges", None, float(np.abs(charges.pos).max() or 0.1)
        else:
            c1, c2 = st.columns(2)
            q = c1.number_input("Total charge Q (C)", value=1e-9, key="em_el_q", format="%.6g")
            size = c2.number_input("Length L (segment) or radius R (m)", min_value=1e-6, value=0.2 if kind == "Uniform segment" else 0.1, key="em_el_size", format="%.6g")
            key = KIND_KEY[kind]
            system = cached(("el_preset", key, q, size), lambda: es.build_electric_preset(key, **({"Q": q, "L": size} if key == "segment" else {"Q": q, "R": size})))
            charges, title, closed, extent = system.charges, system.title, system.closed_form, size * 1.5
    except EMError as exc:
        st.error(str(exc))
        return
    plane, offset, half, n = _plane_controls("em_el", "xy", max(2.0 * extent, 0.1))
    _, _, pts = es.slice_grid(plane, offset, half, n)
    def field_map() -> tuple[np.ndarray, np.ndarray, str]:
        backend = gpu.select(len(pts) * charges.n, "field_pairs")
        gpu.reset_last()
        e_, v_ = es.coulomb(charges, pts, 0.0, backend)
        return e_, v_, gpu.last_used() or gpu.CPU.name

    e, v, used = cached(("el_map", charges.n, float(charges.q.sum()), float(np.abs(charges.pos).sum()), float(np.abs(charges.q).sum()), plane, offset, half, n), field_map)
    a, b, c = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}[plane]
    u = np.linspace(-half, half, n)
    near = np.zeros(len(pts), bool)
    cell = 2 * half / (n - 1)
    for p in charges.pos:
        near |= np.linalg.norm(pts - p, axis=1) < 0.6 * cell
    e = np.where(near[:, None], np.nan, e)
    v = np.where(near, np.nan, v)
    eu, ev, vv = e[:, a].reshape(n, n), e[:, b].reshape(n, n), v.reshape(n, n)
    markers = [(float(p[a]), float(p[b]), float(q_)) for p, q_ in zip(charges.pos, charges.q) if abs(p[c] - offset) < 0.5 * cell] if charges.n <= 60 else []
    seeds = np.array([[m[0] + 0.05 * half * math.cos(t), m[1] + 0.05 * half * math.sin(t)] for m in markers for t in np.linspace(0, 2 * math.pi, 9)[:-1]]) if markers else None
    show_figure(plots.field_map_figure(u, u, eu, ev, np.where(np.isfinite(vv), vv, np.nan), f"Electric field of {title} in the {plane} plane", (f"{'xyz'[a]} (m)", f"{'xyz'[b]} (m)"), markers, "V/m", seeds), width="stretch", key="em_el_fig")
    backend_chip(used)
    m1, m2, m3 = st.columns(3)
    m1.metric("total charge", eng(charges.total, "C"))
    m2.metric("charges / nodes", f"{charges.n:,}")
    if charges.n <= 3000:
        m3.metric("interaction energy k Σ qᵢqⱼ/r", eng(es.electrostatic_energy(charges), "J") if charges.spacing == 0 else "(node sum: not a field energy)")
    probe_txt = st.text_input("Probe point (x, y, z)", value="0.05, 0.05, 0.1", key="em_el_probe")
    try:
        pp = parse_vector(probe_txt, "Probe point")
        ep, vp = es.coulomb(charges, pp[None, :], 0.0, gpu.CPU)
        st.caption(f"At {fmt_vec(pp, 'm')}: E = {fmt_vec(ep[0], 'V/m')}, |E| = {eng(float(np.linalg.norm(ep[0])), 'V/m')}, V = {eng(float(vp[0]), 'V')}")
    except EMError as exc:
        st.caption(str(exc))
    if closed is not None:
        render_checks(closed, f"Closed form for the {title}")
    with st.spinner("Checking Gauss's law and E = −∇V…"):
        gk = cached(("el_gauss", charges.n, float(charges.total), float(np.abs(charges.pos).sum()), float(np.abs(charges.q).sum())), lambda: (es.check_gauss(charges), es.check_potential_field(charges)))
    render_checks(gk[0], "Gauss's law by numerical flux")
    render_checks(gk[1], "Potential, curl and divergence")


# ------------------------------------------------------------------------------------------ magnetostatics

def _parse_constants(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for tok in [t for t in text.replace(";", ",").split(",") if t.strip()]:
        if "=" not in tok:
            raise EMError(f"Constants are written name=value (got '{tok.strip()}').")
        k, v = tok.split("=", 1)
        out[k.strip()] = parse_number(v, f"constant {k.strip()}")
    return out


def _magnetic_panel() -> None:
    st.markdown("The Biot–Savart law for current paths: exact straight-segment sums for polylines, Gauss–Legendre quadrature of r(t) for curves. Amperes and metres.")
    kind = st.selectbox("Current system", MAGNETIC_KINDS, key="em_mag_kind")
    c1, c2 = st.columns(2)
    cur = c1.number_input("Current I (A)", value=1.0, key="em_mag_current", format="%.6g")
    system = None
    try:
        if kind in MAG_KEY:
            key = MAG_KEY[kind]
            if key == "wire":
                size = c2.number_input("Wire length (m)", min_value=1.0, value=400.0, key="em_mag_size", format="%.6g")
                params = {"I": cur, "L": size}
            elif key == "square":
                size = c2.number_input("Side a (m)", min_value=1e-6, value=0.2, key="em_mag_size", format="%.6g")
                params = {"I": cur, "a": size}
            elif key == "toroid":
                size = c2.number_input("Ring radius R (m)", min_value=1e-3, value=0.3, key="em_mag_size", format="%.6g")
                minor = st.number_input("Tube radius a (m)", min_value=1e-4, value=0.05, key="em_mag_minor", format="%.6g")
                turns = st.slider("Turns", 4, 120, 40, key="em_mag_turns")
                params = {"I": cur, "R": size, "a": minor, "N": float(turns)}
            elif key == "solenoid":
                size = c2.number_input("Radius R (m)", min_value=1e-4, value=0.05, key="em_mag_size", format="%.6g")
                length = st.number_input("Length (m)", min_value=1e-3, value=0.4, key="em_mag_len", format="%.6g")
                turns = st.slider("Rings", 5, 120, 60, key="em_mag_turns2")
                params = {"I": cur, "R": size, "L": length, "N": float(turns)}
            else:
                size = c2.number_input("Radius R (m)", min_value=1e-4, value=0.1, key="em_mag_size", format="%.6g")
                params = {"I": cur, "R": size}
            system = cached(("mag_preset", key, tuple(sorted(params.items()))), lambda: es.build_magnetic_preset(key, **params))
            wires, title, closed, probes = system.wires, system.title, system.closed_form, system.probes
            extent = size * (3 if key in ("loop", "helmholtz", "square") else 1.2)
            if key == "wire":
                extent = 1.0
            if key == "solenoid":
                extent = params["L"]
        elif kind == "Typed path (polyline)":
            text = st.text_area("Path: one vertex per line, `x y z` (the current runs from the first to the last)", value=DEFAULT_PATH, key="em_mag_path", height=130)
            wires = [es.polyline_wire(parse_table(text, 3, "Path"), cur, "typed path")]
            title, closed, probes = "typed path", None, np.zeros((0, 3))
            extent = float(np.abs(wires[0].vertices).max()) * 2
        else:
            cx, cy, cz = st.columns(3)
            xt = cx.text_input("x(t)", "R*cos(t)", key="em_mag_x")
            yt = cy.text_input("y(t)", "R*sin(t)", key="em_mag_y")
            zt = cz.text_input("z(t)", "h*t/(2*pi)", key="em_mag_z")
            t1, t2, t3 = st.columns(3)
            t0 = t1.text_input("t from", "0", key="em_mag_t0")
            tend = t2.text_input("t to", "6*2*pi", key="em_mag_t1")
            consts = t3.text_input("Constants", "R=0.1, h=0.05", key="em_mag_consts", help="name=value, comma separated")
            wires = [es.curve_wire(xt, yt, zt, parse_number(t0, "t from"), parse_number(tend, "t to"), cur, _parse_constants(consts), panels=200)]
            title, closed, probes = "parametric path", None, np.zeros((0, 3))
            extent = float(np.abs(wires[0].vertices).max()) * 2.5
    except EMError as exc:
        st.error(str(exc))
        return
    plane, offset, half, n = _plane_controls("em_mag", "xz", max(extent, 0.05))
    _, _, pts = es.slice_grid(plane, offset, half, n)
    def field_map_b() -> tuple[np.ndarray, str]:
        backend = gpu.select(len(pts) * sum(w.n_terms for w in wires), "field_pairs")
        gpu.reset_last()
        return es.b_field(wires, pts, backend), gpu.last_used() or gpu.CPU.name

    b, used = cached(("mag_map", plane, offset, half, n, tuple(round(float(w.current), 12) for w in wires), tuple(round(float(np.abs(w.vertices).sum()), 9) for w in wires)), field_map_b)
    a_, b_, c_ = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}[plane]
    u = np.linspace(-half, half, n)
    cross = es.plane_crossings(wires, plane, offset)
    cell = 2 * half / (n - 1)
    mag = np.linalg.norm(b, axis=1)
    near = np.zeros(len(pts), bool)
    for x, y, _s in cross:
        proj = np.zeros(3)
        proj[a_], proj[b_] = x, y
        near |= np.hypot(pts[:, a_] - x, pts[:, b_] - y) < 0.7 * cell
    bu, bv = np.where(near, np.nan, b[:, a_]).reshape(n, n), np.where(near, np.nan, b[:, b_]).reshape(n, n)
    seeds = None
    if cross:
        seeds = np.array([[x + 0.08 * half * math.cos(t), y + 0.08 * half * math.sin(t)] for x, y, _ in cross[:6] for t in np.linspace(0, 2 * math.pi, 7)[:-1]])
    show_figure(plots.field_map_figure(u, u, bu, bv, None, f"Magnetic field of the {title} in the {plane} plane (in-plane field lines)", (f"{'xyz'[a_]} (m)", f"{'xyz'[b_]} (m)"), (), "T", seeds, cross[:80]), width="stretch", key="em_mag_fig")
    backend_chip(used)
    st.caption("● out of the page, ✕ into the page: where the current crosses the slice. Field lines are those of the in-plane components.")
    m1, m2 = st.columns(2)
    m1.metric("largest |B| on the map", eng(float(np.nanmax(mag[~near])) if np.any(~near) else float("nan"), "T"))
    m2.metric("current terms summed", f"{sum(w.n_terms for w in wires):,}")
    probe_txt = st.text_input("Probe point (x, y, z)", value="0.0, 0.0, 0.05", key="em_mag_probe")
    try:
        pp = parse_vector(probe_txt, "Probe point")
        bp = es.b_field(wires, pp[None, :], gpu.CPU)[0]
        st.caption(f"At {fmt_vec(pp, 'm')}: B = {fmt_vec(bp, 'T')}, |B| = {eng(float(np.linalg.norm(bp)), 'T')}")
    except EMError as exc:
        st.caption(str(exc))
    if closed is not None:
        render_checks(closed, f"Closed form for the {title}")
    with st.spinner("Checking ∇·B, flux and Ampère's law…"):
        ck = cached(("mag_check", kind, tuple(round(float(w.current), 12) for w in wires), tuple(round(float(np.abs(w.vertices).sum()), 9) for w in wires)), lambda: es.check_magnetic(wires))
    render_checks(ck, "∇·B, flux, ∇×B and Ampère's law")


def statics_tab() -> None:
    which = st.radio("Field", ["⚡ Electric (Coulomb)", "🧲 Magnetic (Biot–Savart)"], horizontal=True, key="em_statics_which")
    if which.startswith("⚡"):
        _electric_panel()
    else:
        _magnetic_panel()


# ------------------------------------------------------------------------------------------ multipoles

def multipoles_tab() -> None:
    st.markdown("The far field of a set of charges as a series of multipoles: the potential V = k Σₗ r⁻⁽ˡ⁺¹⁾ Σᵢ qᵢ rᵢˡ Pₗ(cos γᵢ). Each term is compared with the exact sum, with a rigorous bound and with an independent route (spherical moments).")
    choice = st.selectbox("Charge set", [*mp.PRESETS, "Typed point charges"], key="em_mp_preset")
    c1, c2, c3 = st.columns(3)
    q = c1.number_input("Charge scale q (C)", value=1e-9, key="em_mp_q", format="%.6g")
    d = c2.number_input("Size d (m)", min_value=1e-6, value=0.1, key="em_mp_d", format="%.6g")
    lmax = int(c3.slider("Highest multipole in the check", 2, 6, 4, key="em_mp_lmax"))
    try:
        if choice == "Typed point charges":
            charges = es.parse_charges(st.text_area("Charges: `q x y z`", value=DEFAULT_CHARGES, key="em_mp_text", height=110))
        else:
            charges = mp.preset_charges(choice, q, d)
        origin_txt = st.text_input("Origin (x, y, z) — leave 0, 0, 0 for the natural centre", value="0, 0, 0", key="em_mp_origin")
        origin = parse_vector(origin_txt, "Origin")
        mom, ck = cached(("mp", choice, q, d, lmax, origin_txt, float(np.abs(charges.pos).sum()), float(charges.q.sum())), lambda: mp.check_multipoles(charges, origin, lmax))
    except EMError as exc:
        st.error(str(exc))
        return
    m1, m2, m3 = st.columns(3)
    m1.metric("monopole Q", eng(mom.monopole, "C"))
    m2.metric("dipole |p|", eng(float(np.linalg.norm(mom.dipole)), "C·m"))
    m3.metric("charge-set radius a", eng(mom.extent, "m"))
    st.markdown("**Quadrupole tensor** Q_jk = Σ q (3 x_j x_k − r² δ_jk), in C·m²:")
    st.latex(r"Q = \begin{pmatrix}" + r"\\".join("&".join(f"{mom.quadrupole[i, j]:.4g}" for j in range(3)) for i in range(3)) + r"\end{pmatrix}")
    ev = np.linalg.eigvalsh(mom.quadrupole)
    st.caption("Principal quadrupole moments (eigenvalues, sum 0): " + ", ".join(f"{x:.4g}" for x in ev))
    # error against distance
    normal = np.array([0.6, 0.3, 0.74])
    normal /= np.linalg.norm(normal)
    rs = mom.extent * np.array([2.5, 3.5, 5, 7, 10, 14, 20, 28, 40])
    pts = mom.origin[None, :] + rs[:, None] * normal[None, :]
    exact = es.coulomb(charges, pts, 0.0, gpu.CPU)[1]
    terms = mp.legendre_terms(charges, pts, 6, mom.origin)
    series = {f"truncated after l = {L}": np.abs(exact - terms[: L + 1].sum(axis=0)) for L in (0, 1, 2, 3) if np.any(np.abs(exact - terms[: L + 1].sum(axis=0)) > 1e-14 * np.abs(exact).max())}
    if series:
        show_figure(plots.convergence_figure(rs / mom.extent, series, None, "distance r / a", "|V − V_L| (volts)", "Error of the truncated multipole series along one direction"), width="stretch", key="em_mp_fig")
    render_checks(ck, "Multipole checks")
    steps = el.present(el.quadrupole_step(mom.quadrupole))
    render_next_steps(steps, "em_mp_ns")
    with st.expander("A dipole in an external field: U = −p·E, F = (p·∇)E, τ = p × E"):
        pc1, pc2 = st.columns(2)
        ptxt = pc1.text_input("Dipole moment p (C·m)", "1e-9, 0, 2e-9", key="em_dip_p")
        postxt = pc2.text_input("Position (m)", "0.3, 0.2, 0.1", key="em_dip_pos")
        pot = st.text_input("External potential V(x, y, z) in volts", "x**2*y + 3*z*x - y*z**2", key="em_dip_V", help="E = −∇V is taken exactly (symbolic).")
        try:
            study = mp.dipole_in_field(parse_vector(ptxt, "p"), parse_vector(postxt, "position"), pot)
            st.caption(f"U = {eng(study.energy_formula, 'J')}, F = {fmt_vec(study.force_formula, 'N')}, τ = {fmt_vec(study.torque_formula, 'N·m')}")
            render_checks(study.checks, "A charge pair ±q at ±d/2 against the dipole formulas, d halved four times")
        except EMError as exc:
            st.error(str(exc))
    with st.expander("A magnetic dipole: a current loop far away"):
        mc1, mc2 = st.columns(2)
        cur = mc1.number_input("Loop current (A)", value=2.0, key="em_mdip_I", format="%.6g")
        rad = mc2.number_input("Loop radius (m)", min_value=1e-4, value=0.05, key="em_mdip_R", format="%.6g")
        ck2, rows = mp.magnetic_dipole_study(cur, rad)
        st.caption(f"m = I π R² = {eng(cur * math.pi * rad ** 2, 'A·m²')}; the dipole field is μ0/(4π) (3 (m·r̂) r̂ − m)/r³.")
        show_figure(plots.convergence_figure([r for r, _ in rows], {"relative error of the dipole field": [e for _, e in rows]}, {"(R/r)²": -2.0}, "r / R", "relative error", "Loop field → dipole field"), width="stretch", key="em_mdip_fig")
        render_checks(ck2, "Magnetic dipole")
    st.caption(f"Constants used: k = 1/(4π ε0) = {K_E:.6e} N·m²/C², μ0 = {MU0:.6e} N/A².")
