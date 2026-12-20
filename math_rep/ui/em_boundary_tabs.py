"""
Electromagnetism, tab 3: BOUNDARY-VALUE PROBLEMS -- a 2-D Laplace/Poisson solver with electrodes and dielectrics, the method of images, Laplace's equation on a sphere and
spheres in a uniform field, and the capacitance matrix. The mathematics is in modules/em_boundary.py and modules/em_images.py.
"""
import math

import numpy as np
import streamlit as st

from math_rep.modules import em_boundary as eb
from math_rep.modules import em_images as ei
from math_rep.modules import em_links as el
from math_rep.modules import em_plots as plots
from math_rep.modules.em_common import EMError, eng, parse_number
from math_rep.ui.a11y import show_figure
from math_rep.ui.em_common import cached, num, persisted
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps
from math_rep.ui.operator_input import operator_field


def _shape_text(shapes: list[eb.Shape], key: str) -> str:
    return "\n".join(f"{s.kind} {' '.join(f'{x:g}' for x in s.a)} {key}={s.value:g}" for s in shapes)


def _cb_box_preset() -> None:
    pb = eb.PRESETS[st.session_state["em_bx_preset"]]
    ss = st.session_state
    ss.update({"em_bx_lx": pb.lx, "em_bx_ly": pb.ly, "em_bx_n": pb.n, "em_bx_bottom": pb.bottom, "em_bx_top": pb.top, "em_bx_left": pb.left, "em_bx_right": pb.right, "em_bx_rho": pb.rho,
               "em_bx_el": _shape_text(pb.electrodes, "V"), "em_bx_di": _shape_text(pb.dielectrics, "er")})


def _problem_from_widgets() -> eb.Problem2D:
    ss = st.session_state
    return eb.Problem2D(float(ss["em_bx_lx"]), float(ss["em_bx_ly"]), int(ss["em_bx_n"]), ss["em_bx_bottom"], ss["em_bx_top"], ss["em_bx_left"], ss["em_bx_right"], ss["em_bx_rho"],
                        eb.parse_shapes(ss["em_bx_el"], "V", "Electrodes"), eb.parse_shapes(ss["em_bx_di"], "er", "Dielectrics"))


def _box_panel() -> None:
    ss = st.session_state
    first = "Box with one raised wall (Laplace)"
    if "em_bx_lx" not in ss:
        ss["em_bx_preset"] = first
        _cb_box_preset()
    st.markdown("div(ε grad V) = −ρ on a rectangle, **per unit length along z** (ρ in C/m², charges in C/m, capacitance in F/m). Edge potentials are expressions in x and y; electrodes and dielectrics are shapes.")
    st.selectbox("Example", list(eb.PRESETS), key="em_bx_preset", on_change=_cb_box_preset)
    c1, c2, c3 = st.columns(3)
    c1.number_input("Width Lx (m)", min_value=1e-6, key="em_bx_lx", format="%.6g")
    c2.number_input("Height Ly (m)", min_value=1e-6, key="em_bx_ly", format="%.6g")
    c3.slider("Nodes along x", 21, 241, key="em_bx_n")
    e1, e2, e3, e4 = st.columns(4)
    e1.text_input("V on the bottom edge", key="em_bx_bottom")
    e2.text_input("V on the top edge", key="em_bx_top")
    e3.text_input("V on the left edge", key="em_bx_left")
    e4.text_input("V on the right edge", key="em_bx_right")
    st.text_input("Free charge density ρ(x, y) (C/m²)", key="em_bx_rho", help="e.g. 1e-9*exp(-((x-0.5)**2+(y-0.5)**2)/0.01)")
    g1, g2 = st.columns(2)
    g1.text_area("Electrodes (conductors at a fixed potential)", key="em_bx_el", height=100, help="rect x0 y0 x1 y1 V=1 · circle cx cy r V=1 · outside cx cy r V=0 (a conductor everywhere outside the circle)")
    g2.text_area("Dielectrics", key="em_bx_di", height=100, help="rect x0 y0 x1 y1 er=4 · circle cx cy r er=4")
    try:
        pb = _problem_from_widgets()
        token = ("box", pb.lx, pb.ly, pb.n, pb.bottom, pb.top, pb.left, pb.right, pb.rho, tuple((s.kind, s.a, s.value) for s in pb.electrodes), tuple((s.kind, s.a, s.value) for s in pb.dielectrics))
        sol = cached(token, lambda: eb.solve(pb))
    except EMError as exc:
        st.error(str(exc))
        return
    show_figure(plots.boundary_figure(sol), width="stretch", key="em_bx_fig")
    m1, m2, m3 = st.columns(3)
    m1.metric("grid", f"{len(sol.x)} × {len(sol.y)} (h = {eng(sol.h, 'm')})")
    m2.metric("field energy", eng(sol.energy_quadratic, "J/m"))
    m3.metric("charge on the walls", eng(sol.wall_charge, "C/m"))
    if sol.electrode_charge:
        st.caption("Charge on each electrode (C/m): " + ", ".join(f"{k + 1}: {q:.5g}" for k, q in enumerate(sol.electrode_charge)))
    render_checks(sol.checks, "Checks on this solution")
    extra = eb.check_against_spectral(pb)
    series = eb.check_against_series(pb, sol)
    render_checks(extra, "Against a different algorithm (sine transform)")
    render_checks(series, "Against the exact series")
    with st.expander("Grid refinement study (observed order of accuracy)"):
        probes_txt = st.text_input("Probe points as fractions of the box, `fx fy; fx fy`", "0.5 0.5; 0.3 0.6", key="em_bx_probes")
        try:
            probes = np.array([[float(v) for v in row.split()] for row in probes_txt.split(";") if row.strip()])
            res = persisted("em_bx_conv", "Run the refinement study", lambda: eb.refinement_study(pb, probes))
            if res is not None:
                render_checks(res.checks, "Convergence under refinement")
        except (ValueError, IndexError):
            st.error("Give pairs of numbers between 0 and 1 separated by semicolons.")
    with st.expander("Green's function of the grounded rectangle"):
        st.caption("G with ∇²G = −δ as a double sine series, against the finite-volume solution for a point source, the logarithmic singularity and reciprocity.")
        res = persisted("em_bx_green", "Run the Green's function checks", lambda: eb.check_green())
        if res is not None:
            render_checks(res, "Green's function")
    lap = eb.laplacian_matrix(4, 3)
    render_next_steps(el.present(el.laplacian_step(lap)), "em_bx_ns")


# ------------------------------------------------------------------------------------------ images

IMAGE_KINDS = ["Grounded plane", "Grounded sphere", "Isolated neutral sphere", "Sphere held at a potential", "Two parallel grounded planes", "Grounded wedge (angle π/n)", "Dielectric half-space"]


def _potential_map(system, plane: str, half: float, n: int, mask) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(-half, half, n)
    uu, vv = np.meshgrid(u, u)
    pts = np.zeros((n * n, 3))
    if plane == "xz":
        pts[:, 0], pts[:, 2] = uu.ravel(), vv.ravel()
    else:
        pts[:, 0], pts[:, 1] = uu.ravel(), vv.ravel()
    v = np.asarray(system.potential(pts), float)
    v = np.where(mask(pts), v, np.nan)
    return u, uu, v.reshape(n, n)


def _images_panel() -> None:
    st.markdown("A point charge near a conductor or dielectric is replaced by the charge plus a few image charges placed where the physical region is not. Each system is then tested against what must be true of the conductor, not against the images.")
    kind = st.selectbox("System", IMAGE_KINDS, key="em_im_kind")
    c1, c2, c3 = st.columns(3)
    q = c1.number_input("Charge q (C)", value=1e-9, key="em_im_q", format="%.6g")
    try:
        if kind == "Grounded plane":
            d = c2.number_input("Height d (m)", min_value=1e-4, value=0.1, key="em_im_d", format="%.6g")
            system, plane, half, mask = ei.plane_images(q, d), "xz", 3 * d, (lambda p: p[:, 2] > 1e-9)
        elif kind in ("Grounded sphere", "Isolated neutral sphere", "Sphere held at a potential"):
            r = c2.number_input("Sphere radius R (m)", min_value=1e-4, value=0.1, key="em_im_R", format="%.6g")
            d = c3.number_input("Charge distance from the centre d (m)", min_value=1e-4, value=0.3, key="em_im_ds", format="%.6g")
            mode = {"Grounded sphere": "grounded", "Isolated neutral sphere": "isolated", "Sphere held at a potential": "potential"}[kind]
            v0 = num("Potential V0 (V)", "em_im_v0", 100.0) if mode == "potential" else 0.0
            system, plane, half, mask = ei.sphere_images(q, d, r, mode, v0), "xz", 2.2 * d, (lambda p, r=r: np.linalg.norm(p, axis=1) > r * 1.0005)  # type: ignore[misc]
        elif kind == "Two parallel grounded planes":
            g = c2.number_input("Gap g (m)", min_value=1e-3, value=0.2, key="em_im_gap", format="%.6g")
            z0 = c3.number_input("Charge height z0 (m)", min_value=1e-4, value=0.06, key="em_im_z0", format="%.6g")
            system, plane, half, mask = ei.two_plane_images(q, z0, g), "xz", 0.8 * g, (lambda p, g=g: (p[:, 2] > 1e-9) & (p[:, 2] < g - 1e-9))  # type: ignore[misc]
        elif kind == "Grounded wedge (angle π/n)":
            nn = int(c2.slider("n", 1, 6, 3, key="em_im_n"))
            rho = c3.number_input("Charge distance from the apex (m)", min_value=1e-3, value=0.1, key="em_im_rho", format="%.6g")
            system, plane, half = ei.wedge_images(q, rho, 0.4 * math.pi / nn, nn), "xy", 2.5 * rho
            mask = lambda p, nn=nn: (np.arctan2(p[:, 1], p[:, 0]) > 1e-9) & (np.arctan2(p[:, 1], p[:, 0]) < math.pi / nn - 1e-9)       # type: ignore[misc]  # noqa: E731
        else:
            d = c2.number_input("Height d (m)", min_value=1e-4, value=0.1, key="em_im_d2", format="%.6g")
            er1 = num("εr above (the charge's medium)", "em_im_e1", 1.0, 1.0)
            er2 = num("εr below", "em_im_e2", 4.0, 1.0)
            di = ei.dielectric_images(q, d, er1, er2)
            u = np.linspace(-3 * d, 3 * d, 61)
            uu, vv = np.meshgrid(u, u)
            pts = np.stack([uu.ravel(), np.zeros(3721), vv.ravel()], axis=1)
            v = di.potential(pts).reshape(61, 61)
            fig = plots.sphere_slice_figure(u, u, v, 1e-9, "Potential across a dielectric interface (the dashed line is z = 0)")
            show_figure(fig, width="stretch", key="em_im_fig_d")
            st.caption(f"Image in the upper medium: {eng(di.q_image, 'C')} at z = −d; field below is that of {eng(di.q_transmitted, 'C')} at the charge's position, divided by εr₂.")
            render_checks(ei.check_dielectric(di), "Interface conditions")
            return
    except EMError as exc:
        st.error(str(exc))
        return
    u, _, v = _potential_map(system, plane, half, 61, mask)
    zlab = "z (m)" if plane == "xz" else "y (m)"
    show_figure(plots.sphere_slice_figure(u, u, np.where(np.isfinite(v), np.clip(v, np.nanpercentile(v, 3), np.nanpercentile(v, 97)), np.nan), 1e-9, f"Potential in the {plane} plane ({system.description})"), width="stretch", key="em_im_fig")
    st.caption(f"Real charge: {eng(q, 'C')}. Image charges: " + (", ".join(f"{eng(float(c), 'C')} at z = {p[2]:.3g} m" for c, p in zip(system.images.q[:6], system.images.pos[:6])) + (" …" if system.images.n > 6 else "")) + f". Vertical axis: {zlab}.")
    if system.kind == "plane":
        d_pl = system.params["d"]
        rho_axis = np.linspace(0, 3 * d_pl, 120)
        show_figure(plots.charge_density_figure(rho_axis, ei.surface_charge_plane(system, rho_axis), -q * d_pl / (2 * math.pi * (rho_axis ** 2 + d_pl ** 2) ** 1.5)), width="stretch", key="em_im_sigma")
    with st.spinner("Checking the conductor…"):
        ck = cached(("img", kind, q, tuple(sorted(system.params.items()))), lambda: ei.check_images(system))
    render_checks(ck, "Boundary conditions, induced charge and force")


# ------------------------------------------------------------------------------------------ spheres

def _sphere_panel() -> None:
    which = st.radio("Problem", ["V given on a sphere (Laplace inside and outside)", "Sphere in a uniform field"], horizontal=True, key="em_sp_which")
    try:
        if which.startswith("V given"):
            presets = {"Two hemispheres at +V0 and −V0": "100*sign(cos(theta))", "V0 cos θ": "100*cos(theta)", "V0 (3cos²θ − 1)/2": "100*(3*cos(theta)**2-1)/2", "A cap": "100*Heaviside(cos(theta)-0.8)", "Custom": ""}
            ch = st.selectbox("Boundary potential V(R, θ)", list(presets), key="em_sp_preset")
            text = st.text_input("V(R, θ) in volts — an expression in theta", presets[ch] or "50*cos(theta)**3", key=f"em_sp_text_{ch}")
            r = num("Sphere radius R (m)", "em_sp_R", 0.2, 1e-4)
            lmax = int(st.slider("Highest l", 4, 80, 40, key="em_sp_lmax"))
            sol = cached(("sph", text, r, lmax), lambda: ei.sphere_boundary_problem(text, r, lmax))
            x = np.linspace(-2.5 * r, 2.5 * r, 81)
            xx, zz = np.meshgrid(x, x)
            pts = np.stack([xx.ravel(), np.zeros(81 * 81), zz.ravel()], axis=1)
            v = sol.potential(pts).reshape(81, 81)
            show_figure(plots.sphere_slice_figure(x, x, v, r, "Potential in a plane through the centre"), width="stretch", key="em_sp_fig")
            st.caption("Coefficients Aₗ (V): " + ", ".join(f"A{l} = {a:.4g}" for l, a in enumerate(sol.coeffs[:8]) if abs(a) > 1e-9 * (np.abs(sol.coeffs).max() + 1e-300)) + " …")
            render_checks(sol.checks, "Checks on the expansion")
        else:
            kind = st.radio("Sphere", ["conductor", "dielectric"], horizontal=True, key="em_sp_kind")
            c1, c2, c3 = st.columns(3)
            e0 = c1.number_input("Uniform field E0 (V/m)", value=1000.0, key="em_sp_e0", format="%.6g")
            r = c2.number_input("Radius R (m)", min_value=1e-4, value=0.1, key="em_sp_R2", format="%.6g")
            er = c3.number_input("εr (dielectric)", min_value=1.0, value=4.0, key="em_sp_er", format="%.6g") if kind == "dielectric" else 1.0
            s = cached(("usph", kind, e0, r, er), lambda: ei.uniform_field_sphere(kind, e0, r, er))
            x = np.linspace(-3 * r, 3 * r, 81)
            xx, zz = np.meshgrid(x, x)
            pts = np.stack([xx.ravel(), np.zeros(81 * 81), zz.ravel()], axis=1)
            show_figure(plots.sphere_slice_figure(x, x, s.potential(pts).reshape(81, 81), r, f"Potential of a {kind} sphere in a uniform field"), width="stretch", key="em_sp_fig2")
            render_checks(s.checks, "Boundary conditions and the dipole moment")
    except EMError as exc:
        st.error(str(exc))


# ------------------------------------------------------------------------------------------ capacitance

CAP_PRESETS = ["Coaxial cable (inner disc at 1 V, outer conductor grounded)", "Two charged cylinders (+1 V and −1 V)", "Parallel plates (finite width, in a box)", "Dielectric slab between plates"]


def _capacitance_panel() -> None:
    st.markdown("One solve per electrode (unit potential on it, the others grounded) gives the **capacitance matrix** C with Q = C V. Its properties are checked, and closed forms are shown where the geometry has one.")
    name = st.selectbox("Geometry (from the box solver's examples)", CAP_PRESETS, key="em_cap_preset")
    n = int(st.slider("Nodes along x", 61, 201, 121, key="em_cap_n"))
    pb = eb.Problem2D(**{**eb.PRESETS[name].__dict__, "n": n})
    try:
        c, op, ck = cached(("cap", name, n), lambda: eb.capacitance_matrix(pb))
    except EMError as exc:
        st.error(str(exc))
        return
    st.markdown("**C (F per metre):**")
    st.latex(r"C = \begin{pmatrix}" + r"\\".join("&".join(f"{c[i, j]:.5e}" for j in range(c.shape[1])) for i in range(c.shape[0])) + r"\end{pmatrix}")
    if name.startswith("Coaxial"):
        want = eb.coax_capacitance(0.1, 0.4)
        st.caption(f"Closed form 2π ε0/ln(b/a) = {want:.5e} F/m; the grid gives C₁₁ = {c[0, 0]:.5e} F/m ({abs(c[0, 0] / want - 1):.2%} off: the disc is drawn with staircase nodes, so the error falls only like h).")
    elif name.startswith("Two"):
        st.caption(f"Between the two cylinders with the box far away: π ε0/arccosh(d/2a) = {eb.two_cylinders_capacitance(0.06, 0.3):.5e} F/m; the grounded walls of this box add capacitance to ground, which is why C₁₁ differs.")
    elif name.startswith("Parallel"):
        st.caption(f"Without fringing, ε0 w/d = {eb.parallel_plate_capacitance(0.5, 0.18):.5e} F/m; the grid includes the fringe field and the grounded box.")
    render_checks(ck, "Capacitance-matrix checks")
    render_next_steps(el.present(el.capacitance_step(c)), "em_cap_ns")
    with st.expander("Matrix tools: charges, energy, floating conductors"):
        st.caption("Use the matrix above, a matrix typed here, or one from the Matrix workbench.")
        cm = operator_field("Capacitance matrix C (F/m)", "em_cap_mat", "[[3e-11, -1e-11], [-1e-11, 4e-11]]", what="capacitance matrix")
        if cm is not None:
            cm = np.real(cm)
            vtxt = st.text_input("Conductor potentials (V), one per conductor", ", ".join(["1"] + ["0"] * (cm.shape[0] - 1)), key="em_cap_v")
            ftxt = st.text_input("Conductors left floating (0-based indices, optional)", "", key="em_cap_float")
            try:
                v = np.array([parse_number(t, "potential") for t in vtxt.replace(";", ",").split(",") if t.strip()])
                fl = [int(t) for t in ftxt.replace(";", ",").split(",") if t.strip()]
                an = eb.analyze_capacitance(cm, v, fl or None)
                st.caption(f"Charges Q = C V = {', '.join(f'{x:.4g}' for x in an.charges)} C/m;  stored energy W = ½ VᵀCV = {eng(an.energy, 'J/m')}")
                if an.floating:
                    st.caption("Floating conductors settle at " + ", ".join(f"{x:.5g} V" for x in an.floating["potentials"]) + "; the effective capacitance matrix of the driven conductors:")
                    st.dataframe(an.floating["effective_capacitance"], hide_index=True)
                render_checks(an.checks, "Checks on this matrix")
            except (EMError, ValueError) as exc:
                st.error(str(exc))


def boundary_tab() -> None:
    tabs = st.tabs(["🟦 2-D box solver", "🪞 Method of images", "🌐 Spheres & harmonics", "🔋 Capacitance matrix"])
    with tabs[0]:
        _box_panel()
    with tabs[1]:
        _images_panel()
    with tabs[2]:
        _sphere_panel()
    with tabs[3]:
        _capacitance_panel()
