"""
🔭 Optics: transfer matrices & polarization -- the page.

Three tools, each computed live (they are cheap) and each ending with the checks that were evaluated:

  Rays & beams      type a system (`free 100, lens 50, free 100`), get its ABCD matrix written out as a product, the focal length and
                    focal planes, the image for an object distance, traced rays, a Gaussian beam through it, and a resonator's stability;
  Polarization      a Jones or Stokes input through a sequence of polarizers, wave plates, rotators, filters and depolarizers: the state
                    after every element, its ellipse, the Poincaré-sphere path, the Mueller and Jones matrices, a rotating-analyzer curve;
  Thin films        the transfer-matrix method for a multilayer: reflectance, transmittance, absorptance against wavelength or angle,
                    Bragg mirrors and anti-reflection coatings, and the Bloch band structure of a periodic stack.

The mathematics lives in modules/optics_*.py (Streamlit-free, tested without a browser); this page only collects inputs, shows errors
next to the field that caused them, and hands matrices to the Matrix workbench.
"""
import math
from typing import Any

import numpy as np
import streamlit as st
import sympy as sp

from math_rep.modules import matrix_core as mc
from math_rep.modules import matrix_links as ml
from math_rep.modules import optics_films as of
from math_rep.modules import optics_plots as op
from math_rep.modules import optics_polarization as opol
from math_rep.modules import optics_rays as orays
from math_rep.ui.a11y import show_figure
from math_rep.ui.common import render_template_bar
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps

RAY_PRESETS = {
    "Single thin lens (imaging)": "free 150, lens 50, free 75",
    "Laser focused by a lens": "free 100, lens 200",
    "Beam expander (f₁ = 20, f₂ = 100)": "lens 20, free 120, lens 100",
    "Keplerian telescope (afocal)": "lens 100, free 120, lens 20",
    "4f relay": "free 50, lens 50, free 100, lens 50, free 50",
    "Thick biconvex lens (n = 1.5)": "thicklens n=1.5 R1=100 R2=-100 t=10",
    "Glass plate (apparent depth)": "slab n=1.5 t=30",
    "Concave mirror (R = 200)": "mirror 200",
    "Lens, then a glass window": "free 80, lens 60, free 20, slab n=1.5 t=10, free 40",
}
POL_PRESETS = {
    "Three polarizers (the extra one in the middle lets light through)": "P 0, P 45, P 90",
    "Quarter-wave plate: linear → circular": "QWP 45",
    "Half-wave plate rotates linear polarization": "HWP 22.5",
    "Circular analyzer (QWP then polarizer)": "QWP 45, P 0",
    "Faraday-style rotation then analyzer": "ROT 30, P 0",
    "Depolarizer keeps half the polarization": "DEP 0.5, P 0",
    "Compensate a retarder": "WP delta=60 theta=20, WP delta=-60 theta=20",
}
FILM_PRESETS = {
    "MgF₂ single-layer anti-reflection on glass": ("QW n=1.38", "1.0", "1.52"),
    "Ideal single-layer AR (n = √(n₀ n_s))": ("QW n=1.2329", "1.0", "1.52"),
    "Bragg mirror, 8 pairs (TiO₂ / SiO₂)": ("(QW n=2.35, QW n=1.46) x 8", "1.0", "1.52"),
    "Fabry–Perot filter (two Bragg mirrors, half-wave spacer)": ("(QW n=2.35, QW n=1.46) x 5, HW n=1.46, (QW n=1.46, QW n=2.35) x 5", "1.0", "1.52"),
    "Thin silver film (absorbing), 30 nm": ("n=0.05+3.5i d=30", "1.0", "1.52"),
    "5 µm glass slab in air (thin-film fringes)": ("n=1.5 d=5000", "1.0", "1.0"),
    "Bare interface, air → glass": ("", "1.0", "1.52"),
}
STATE_CHOICES = {"H": "horizontal linear (H)", "V": "vertical linear (V)", "D": "diagonal +45° (D)", "A": "anti-diagonal −45° (A)", "R": "right circular (R)", "L": "left circular (L)",
                 "ellipse": "ellipse: azimuth and ellipticity", "jones": "Jones components", "stokes": "Stokes vector (partially polarized allowed)"}
TEMPLATE_KEYS = ["opt_rays_text", "opt_rays_symbols", "opt_rays_heights", "opt_rays_angles", "opt_beam_wavelength", "opt_beam_w0", "opt_beam_back", "opt_pol_state", "opt_pol_text", "opt_pol_azimuth",
                 "opt_pol_ellipticity", "opt_pol_jones", "opt_pol_stokes", "opt_film_stack", "opt_film_n0", "opt_film_ns", "opt_film_lambda0", "opt_film_theta", "opt_film_lmin", "opt_film_lmax"]


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in TEMPLATE_KEYS if k in ss and isinstance(ss[k], (str, int, float, bool))}


def _num(label: str, key: str, value: float, lo: float | None = None, hi: float | None = None, **kw: Any) -> float:
    return float(st.number_input(label, min_value=lo, max_value=hi, value=float(value), key=key, format="%.6g", **kw))


def _tex(m: sp.Matrix) -> str:
    return mc.latex_matrix(m, digits=5)


def _float_list(text: str, what: str) -> list[float] | None:
    try:
        return [float(x) for x in text.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        st.error(f"{what}: give numbers separated by commas.")
        return None


# ------------------------------------------------------------------------------------------ rays and beams

def _cb_ray_preset() -> None:
    st.session_state["opt_rays_text"] = RAY_PRESETS[st.session_state["opt_rays_preset"]]


def _rays_tab() -> None:
    ss = st.session_state
    ss.setdefault("opt_rays_text", RAY_PRESETS["Single thin lens (imaging)"])
    st.markdown("Each element is a 2 × 2 matrix acting on a ray (height y, angle θ); the system is their product. Lengths are in one unit (millimetres below).")
    st.selectbox("Example systems", list(RAY_PRESETS), key="opt_rays_preset", on_change=_cb_ray_preset)
    st.text_area("System — the light meets the elements in this order", key="opt_rays_text", height=90,
                 help="free d · lens f · mirror R · interface n2 [R] · slab n t · thicklens n R1 R2 t   (comma separated; key=value allowed; R = inf is flat)")
    st.text_input("Symbols to keep as formulas (optional, e.g.  d, f)", key="opt_rays_symbols", help="With d and f declared, `free d, lens f, free d` gives the matrix as a formula in d and f.")
    symbols = [s for s in ss.get("opt_rays_symbols", "").replace(";", ",").split(",") if s.strip()]
    try:
        symbols = [s.strip() for s in symbols]
        els = orays.parse_system(ss["opt_rays_text"], symbols)
    except orays.OpticsError as exc:
        st.error(str(exc))
        return
    props = orays.properties(els)
    mats = els if len(els) <= 6 else None
    st.latex("M = " + (" ".join(_tex(el.matrix) for el in reversed(els)) + " = " if mats else "") + _tex(props.matrix))
    cols = st.columns(3)
    cols[0].metric("det M", sp.sstr(props.determinant))
    f_eff = props.focal_length
    cols[1].metric("effective focal length", "afocal" if f_eff is None else sp.sstr(sp.nsimplify(f_eff, rational=True) if f_eff.is_number and not f_eff.free_symbols else f_eff))
    cols[2].metric("back / front focal distance", "—" if props.afocal else f"{sp.sstr(props.back_focal_distance)} / {sp.sstr(props.front_focal_distance)}")
    with st.expander("The elements, one by one"):
        for k, el in enumerate(els, 1):
            st.latex(rf"\text{{{k}. {el.label}}}:\ {_tex(el.matrix)}" + (rf"\quad(\text{{{el.group}}})" if el.group else ""))
    numeric = not any(m.free_symbols for el in els for m in el.matrix)
    if numeric:
        orays.check_rays(els, props)
        c1, c2 = st.columns(2)
        f_guess = float(props.focal_length) if props.focal_length is not None and props.focal_length.is_number else 100.0
        s_o = c1.number_input("Object distance in front of the system (mm)", min_value=0.0, value=abs(2 * f_guess) if f_guess else 100.0, key="opt_rays_object", format="%.6g")
        img = orays.check_imaging(els, props, sp.nsimplify(s_o, rational=True))
        if img["afocal_image"]:
            c2.info("The object sits at the front focal point: the image is at infinity.")
        else:
            si, mg = float(img["image_distance"]), float(img["magnification"])
            c2.metric("image position / magnification", f"{abs(si):.5g} mm {'behind' if si >= 0 else 'in front of'} the output plane / m = {mg:.4g}")
            c2.caption(("inverted" if mg < 0 else "upright") + f", {'enlarged' if abs(mg) > 1 else 'reduced'}" + (" (the image lies inside the system: the output plane is past it)" if si < 0 else ""))
        h = _float_list(st.text_input("Ray heights (mm)", value="0, 5, -5, 10", key="opt_rays_heights"), "Ray heights")
        a = _float_list(st.text_input("Ray angles (rad)", value="0.05, 0, 0, -0.02", key="opt_rays_angles"), "Ray angles")
        if h and a and len(h) == len(a):
            show_figure(op.ray_diagram_figure(els, h, a), width="stretch", key="opt_rays_fig")
        elif h and a:
            st.error("Give as many angles as heights.")
        _beam_panel(els, props)
        _cavity_panel(els)
    else:
        st.caption("Give numbers (remove the symbols) to trace rays, image an object, propagate a beam or analyse a resonator.")
    render_checks(props.checks)
    if numeric:
        steps = [s for s in [ml.open_in_workbench("🔢 Open the system matrix in the Matrix workbench", "eigenvalues of a round-trip matrix decide a resonator's stability; its determinant, inverse and powers follow",
                                                   {"A": props.matrix}, operation="eigen", key="optics_matrix")] if s]
        render_next_steps(steps, "opt_rays_ns")


def _beam_panel(els: list[orays.Element], props: orays.SystemProperties) -> None:
    st.markdown("#### Gaussian beam")
    c = st.columns(3)
    wl_nm = c[0].number_input("Wavelength in vacuum (nm)", min_value=1.0, value=1064.0, key="opt_beam_wavelength", format="%.6g")
    w0 = c[1].number_input("Waist radius w₀ (mm)", min_value=1e-4, value=0.5, key="opt_beam_w0", format="%.6g")
    back = c[2].number_input("Waist is this far BEFORE the first element (mm)", value=0.0, key="opt_beam_back", format="%.6g")
    wl = wl_nm * 1e-6
    n_in = float(sp.N(props.n_in))
    try:
        q0 = orays.q_from_waist(w0, wl, n_in, back)
        run = orays.propagate_beam(els, q0, wl, n_in)
    except orays.OpticsError as exc:
        st.error(str(exc))
        return
    o = run.out
    m = st.columns(4)
    m[0].metric("w at the output", f"{o['w']:.5g} mm")
    m[1].metric("wavefront radius R", "flat" if math.isinf(o["R"]) else f"{o['R']:.5g} mm")
    m[2].metric("waist behind the system", f"{o['z_to_waist']:.5g} mm", help="Distance from the output plane to the new waist (negative: the waist lies inside/before the output plane).")
    m[3].metric("new waist w₀′ / Rayleigh range", f"{o['w0']:.4g} / {o['z_R']:.4g} mm")
    show_figure(op.beam_figure(run, els), width="stretch", key="opt_beam_fig")
    render_checks(run.checks, "Checks on the beam")


def _cavity_panel(els: list[orays.Element]) -> None:
    with st.expander("Resonator stability (two mirrors, or the system above as one round trip)"):
        mode = st.radio("Resonator", ["two-mirror cavity", "the system above is one period"], horizontal=True, key="opt_cav_mode")
        wl = st.number_input("Wavelength (nm)", min_value=1.0, value=1064.0, key="opt_cav_wl", format="%.6g") * 1e-6
        try:
            if mode == "two-mirror cavity":
                c = st.columns(3)
                length = c[0].number_input("Length L (mm)", min_value=1e-3, value=100.0, key="opt_cav_L", format="%.6g")
                r1 = c[1].text_input("Mirror 1 radius R₁ (mm, inf = flat)", value="200", key="opt_cav_r1")
                r2 = c[2].text_input("Mirror 2 radius R₂ (mm, inf = flat)", value="200", key="opt_cav_r2")
                res = orays.two_mirror_cavity(length, math.inf if r1.strip().lower() == "inf" else float(r1), math.inf if r2.strip().lower() == "inf" else float(r2), wl)
            else:
                res = orays.cavity_modes(orays.compose(els), wl)
        except (orays.OpticsError, ValueError) as exc:
            st.error(str(exc))
            return
        if res.g1 is not None and res.g2 is not None:
            st.latex(rf"g_1 = {res.g1:.4g},\ g_2 = {res.g2:.4g},\ g_1 g_2 = {res.g1 * res.g2:.4g}")
        st.latex(rf"\tfrac{{A+D}}{{2}} = {res.stability:.5g}\ \Rightarrow\ \text{{{'STABLE' if res.stable else 'UNSTABLE'}}}")
        if res.stable and res.w is not None:
            st.success(f"Fundamental mode at the start of the period: w = {res.w:.5g} mm, R = {'flat' if math.isinf(res.radius or 0) else f'{res.radius:.5g} mm'}.")
        render_checks(res.checks, "Checks on the resonator")


# ------------------------------------------------------------------------------------------ polarization

def _cb_pol_preset() -> None:
    st.session_state["opt_pol_text"] = POL_PRESETS[st.session_state["opt_pol_preset"]]


def _pol_input() -> tuple[np.ndarray | None, np.ndarray | None]:
    """(Jones vector, Stokes vector): one of them is None."""
    kind = st.selectbox("Input light", list(STATE_CHOICES), format_func=lambda k: STATE_CHOICES[k], key="opt_pol_state")
    try:
        if kind in opol.NAMED_STATES:
            return opol.NAMED_STATES[kind][1].copy(), None
        if kind == "ellipse":
            c = st.columns(2)
            az = c[0].number_input("Azimuth ψ (degrees from horizontal)", value=30.0, key="opt_pol_azimuth", format="%.6g")
            el = c[1].number_input("Ellipticity χ (degrees, −45 … 45; + = right-handed)", value=15.0, min_value=-45.0, max_value=45.0, key="opt_pol_ellipticity", format="%.6g")
            return opol.jones_from_angles(az, el), None
        if kind == "jones":
            txt = st.text_input("Jones vector Ex, Ey (complex allowed, normalised for you)", value="1, I", key="opt_pol_jones")
            return opol.parse_input_state(txt), None
        txt = st.text_input("Stokes vector S0, S1, S2, S3", value="1, 0.3, 0.2, 0.1", key="opt_pol_stokes")
        parts = [float(x) for x in txt.replace(";", ",").split(",") if x.strip()]
        if len(parts) != 4:
            raise opol.OpticsError("A Stokes vector has four numbers: S0, S1, S2, S3.")
        s = np.array(parts)
        if s[0] <= 0 or math.sqrt(s[1] ** 2 + s[2] ** 2 + s[3] ** 2) > s[0] * (1 + 1e-9):
            raise opol.OpticsError("Not a physical Stokes vector: it needs S0 > 0 and S0² ≥ S1² + S2² + S3².")
        return None, s
    except (opol.OpticsError, ValueError) as exc:
        st.error(str(exc))
        return None, None


def _pol_tab() -> None:
    ss = st.session_state
    ss.setdefault("opt_pol_text", "QWP 45")
    with st.expander("Conventions used (sign conventions decide the handedness)"):
        st.markdown("Waves travel toward the observer as exp[i(kz − ωt)]; angles run counter-clockwise from horizontal; **right-circular** light turns clockwise as seen "
                    "facing the source, E ∝ (1, −i)/√2; Stokes S3 > 0 is right-circular; a retarder delays its slow axis, so a quarter-wave plate with its fast axis "
                    "horizontal turns 45° light into LEFT-circular light.")
    e_in, s_in = _pol_input()
    if e_in is None and s_in is None:
        return
    st.selectbox("Example sequences", list(POL_PRESETS), key="opt_pol_preset", on_change=_cb_pol_preset)
    st.text_area("Elements — in the order the light meets them", key="opt_pol_text", height=80,
                 help="P θ · HWP θ · QWP θ · WP delta=δ theta=θ · ROT θ · ND t · PP tmax tmin θ · CPR · CPL · DEP d   (angles in degrees)")
    try:
        els = opol.parse_sequence(ss["opt_pol_text"])
        run = opol.run_sequence(els, e_in, s_in)
    except opol.OpticsError as exc:
        st.error(str(exc))
        return
    rows = [{"stage": f"{i}. {st_.label}", "intensity": round(st_.ellipse.intensity, 5), "degree of polarization": round(st_.ellipse.dop, 5), "azimuth ψ (°)": round(st_.ellipse.azimuth, 3),
             "ellipticity χ (°)": round(st_.ellipse.ellipticity, 3), "state": st_.ellipse.handedness} for i, st_ in enumerate(run.stages)]
    st.dataframe(rows, hide_index=True, width="stretch")
    last = run.stages[-1]
    st.success(f"Output: {last.ellipse.handedness} polarization, azimuth {last.ellipse.azimuth:.2f}°, ellipticity {last.ellipse.ellipticity:.2f}°, "
               f"intensity {last.ellipse.intensity:.5g} (input {run.stages[0].ellipse.intensity:.5g}).")
    t1, t2, t3, t4 = st.tabs(["Ellipses", "Poincaré sphere", "Analyzer scan", "Matrices"])
    with t1:
        show_figure(op.ellipse_figure(run.stages), width="stretch", key="opt_pol_ellipses")
    with t2:
        show_figure(op.poincare_figure(run.stages), width="stretch", key="opt_pol_poincare")
    with t3:
        show_figure(op.malus_figure(last.stokes), width="stretch", key="opt_pol_malus") if last.stokes[0] > 1e-12 else st.caption("No light is left to analyse.")
    with t4:
        st.latex(r"M = " + _tex(sp.Matrix(np.round(run.mueller, 8).tolist())))
        if run.jones is not None:
            st.latex(r"J = " + _tex(sp.Matrix(np.round(run.jones, 8).tolist())))
            ev = opol.eigenpolarizations(run.jones)
            st.caption("Polarization states the element combination leaves unchanged (Jones eigenvectors): " + "; ".join(f"{e.handedness} ψ = {e.azimuth:.1f}°, χ = {e.ellipticity:.1f}°" for _, _, e in ev))
        else:
            st.caption("This sequence contains a depolarizer or a partially polarized input, so only the Mueller matrix exists.")
    render_checks(run.checks)
    ok, got, want = opol.check_malus(20.0, 70.0)
    st.caption(f"Malus' law self-test through the Jones code: a 20° linear input behind a polarizer at 70° gives {got:.8f} (cos²50° = {want:.8f}) — {'✓' if ok else '✗'}.")
    pieces = {"M": run.mueller}
    if run.jones is not None:
        pieces["J"] = run.jones
    step = ml.open_in_workbench("🔢 Open the Mueller / Jones matrices in the Matrix workbench", "eigen-decomposition, SVD (diattenuation and retardance) and products of these matrices", pieces, operation="svd", key="optics_pol")
    render_next_steps([step] if step else [], "opt_pol_ns")


# ------------------------------------------------------------------------------------------ thin films

def _cb_film_preset() -> None:
    stack, n0, ns = FILM_PRESETS[st.session_state["opt_film_preset"]]
    st.session_state["opt_film_stack"], st.session_state["opt_film_n0"], st.session_state["opt_film_ns"] = stack, n0, ns


def _cb_bragg() -> None:
    ss = st.session_state
    nh, nl, pairs = ss["opt_bragg_nh"], ss["opt_bragg_nl"], int(ss["opt_bragg_pairs"])
    ss["opt_film_stack"] = f"(QW n={nh:g}, QW n={nl:g}) x {pairs}"


def _films_tab() -> None:
    ss = st.session_state
    ss.setdefault("opt_film_stack", FILM_PRESETS["Bragg mirror, 8 pairs (TiO₂ / SiO₂)"][0])
    ss.setdefault("opt_film_n0", "1.0")
    ss.setdefault("opt_film_ns", "1.52")
    st.markdown("Layers are listed from the incident side. Waves vary as exp[i(kz − ωt)], so an absorbing layer has n = n′ + iκ with κ ≥ 0.")
    st.selectbox("Examples", list(FILM_PRESETS), key="opt_film_preset", on_change=_cb_film_preset)
    c = st.columns(4)
    n0_text = c[0].text_input("Incident medium n₀", key="opt_film_n0")
    ns_text = c[1].text_input("Substrate n_s (complex allowed)", key="opt_film_ns")
    lam0 = c[2].number_input("Design wavelength λ₀ (nm)", min_value=10.0, value=550.0, key="opt_film_lambda0", format="%.6g")
    theta = c[3].number_input("Angle of incidence (°)", min_value=0.0, max_value=89.0, value=0.0, key="opt_film_theta", format="%.6g")
    st.text_area("Stack", key="opt_film_stack", height=80,
                 help="n=2.35 d=60 · n=1.46+0.01i d=100 · QW n=… (quarter-wave at λ₀) · HW n=… · repetition: (QW n=2.35, QW n=1.46) x 8")
    with st.expander("Build a Bragg mirror"):
        b = st.columns(4)
        b[0].number_input("n high", min_value=1.01, value=2.35, key="opt_bragg_nh", format="%.4g")
        b[1].number_input("n low", min_value=1.0, value=1.46, key="opt_bragg_nl", format="%.4g")
        b[2].number_input("pairs", min_value=1, max_value=100, value=8, step=1, key="opt_bragg_pairs")
        b[3].button("Write the stack", key="opt_bragg_go", on_click=_cb_bragg)
    try:
        n0 = float(of.parse_index(n0_text).real)
        ns = of.parse_index(ns_text)
        layers = of.parse_stack(ss["opt_film_stack"], lam0)
    except of.OpticsError as exc:
        st.error(str(exc))
        return
    d = st.columns(3)
    lmin = d[0].number_input("Plot from (nm)", min_value=10.0, value=400.0, key="opt_film_lmin", format="%.6g")
    lmax = d[1].number_input("to (nm)", min_value=11.0, value=800.0, key="opt_film_lmax", format="%.6g")
    pol = d[2].radio("Polarization", ["average", "s and p", "s", "p"], horizontal=True, key="opt_film_pol")
    if lmax <= lmin:
        st.error("The upper wavelength must exceed the lower one.")
        return
    lam = np.linspace(lmin, lmax, 400)
    try:
        ana = of.analyse_stack(n0, layers, ns, lam, theta)
        at0 = of.analyse_stack(n0, layers, ns, np.array([lam0]), theta)
    except of.OpticsError as exc:
        st.error(str(exc))
        return
    m = st.columns(4)
    m[0].metric("R at λ₀ (s | p)", f"{at0.R['s'][0]:.4f} | {at0.R['p'][0]:.4f}")
    m[1].metric("T at λ₀ (s | p)", f"{at0.T['s'][0]:.4f} | {at0.T['p'][0]:.4f}")
    m[2].metric("A at λ₀ (s | p)", f"{at0.A['s'][0]:.4f} | {at0.A['p'][0]:.4f}")
    m[3].metric("layers / total thickness", f"{len(layers)} / {sum(l.d for l in layers):.5g} nm")
    keys = ["avg"] if pol == "average" else ["s", "p"] if pol == "s and p" else [pol]
    series = {("average" if k == "avg" else k): (ana.R[k], ana.T[k], ana.A[k]) for k in keys}
    t1, t2, t3, t4 = st.tabs(["Spectrum", "Index profile", "Angle scan", "Band structure"])
    with t1:
        show_figure(op.spectrum_figure(lam, series), width="stretch", key="opt_film_spec")
    with t2:
        show_figure(op.index_profile_figure(n0, layers, ns), width="stretch", key="opt_film_index")
    with t3:
        ang = np.linspace(0.0, 89.0, 180)
        r = {p_: of.stack_response(n0, layers, ns, lam0, ang, p_) for p_ in ("s", "p")}
        sel = ["s", "p"] if pol in ("s and p", "average") else [pol]
        show_figure(op.spectrum_figure(ang, {k: (r[k].R, r[k].T, r[k].A) for k in sel}, "angle of incidence (°)", f"R, T, A against angle at λ = {lam0:g} nm"), width="stretch", key="opt_film_angle")
        crit = of.critical_angle(n0, float(ns.real))
        st.caption(f"Brewster angle of the bare interface: {of.brewster_angle(n0, float(ns.real)):.3f}°" + (f"; critical angle {crit:.3f}°" if crit else "") + ".")
    with t4:
        _bands_panel(n0, layers)
    render_checks(ana.checks)
    with st.expander("Textbook self-test through the same code (Brewster, total internal reflection, quarter-wave coatings)"):
        render_checks(of.check_special_cases(n0, float(ns.real), lam0), "Closed-form identities")
        if len(layers) >= 2 and all(abs(l.n.imag) < 1e-15 for l in layers) and ns.imag == 0:
            hi, lo = max(layers[0].n.real, layers[1].n.real), min(layers[0].n.real, layers[1].n.real)
            if hi > lo and abs(layers[0].d * layers[0].n.real - lam0 / 4) < 1e-6 * lam0:
                pairs = len(layers) // 2
                render_checks(of.check_bragg(hi, lo, pairs, lam0, n0, float(ns.real)), f"Bragg mirror with {pairs} pairs: closed forms")
    unit = of.unit_cell_matrix(n0, layers, lam0, theta, "s") if layers else None
    if unit is not None:
        step = ml.open_in_workbench("🔢 Open the stack's characteristic matrix at λ₀ in the Matrix workbench", "the transfer matrix of the stack (det = 1 for lossless layers): eigenvalues, powers for N periods",
                                    {"M": unit.reshape(2, 2)}, operation="eigen", key="optics_film")
        render_next_steps([step] if step else [], "opt_film_ns")


def _bands_panel(n0: float, layers: list[of.Layer]) -> None:
    st.markdown("Bloch bands of a periodic stack: the unit cell repeated forever. The default cell is the first two layers of the stack.")
    cell_text = st.text_input("Unit cell", value="", key="opt_cell_text", placeholder="leave empty to use the first two layers of the stack, or e.g.  QW n=2.35, QW n=1.46")
    try:
        cell = of.parse_stack(cell_text, st.session_state.get("opt_film_lambda0", 550.0)) if cell_text.strip() else layers[:2]
        if not cell:
            st.caption("Add layers (or type a unit cell) to see the band structure.")
            return
        bands = of.band_structure(n0, cell, st.session_state.get("opt_film_theta", 0.0), "s")
    except of.OpticsError as exc:
        st.caption(str(exc))
        return
    show_figure(op.band_figure(bands), width="stretch", key="opt_film_bands")
    if bands.gaps:
        st.caption("Photonic band gaps (Λ/λ): " + "; ".join(f"{lo:.4f} – {hi:.4f}" for lo, hi in bands.gaps[:6]) + f"   (period Λ = {bands.period:.5g} nm).")
    else:
        st.caption("No gap in this frequency range.")


# ------------------------------------------------------------------------------------------ guide and page

def _guide() -> None:
    st.markdown("""
**Rays & beams.** Type the system in the order the light meets it. Each element is a 2 × 2 matrix [[A, B], [C, D]] acting on (height, angle); the system matrix is the product with the
first element rightmost. With (y, θ) the determinant equals n_in/n_out, which is the first check. From the matrix come the focal length −1/C, the focal planes, imaging
(B = 0 for the object-to-image matrix), traced rays, and — through the complex beam parameter q → (A q + B)/(C q + D) — the Gaussian beam's radius, wavefront radius, new waist and Rayleigh
range. A round trip with |A + D|/2 < 1 is a stable resonator, and q = (A q + B)/(C q + D) gives its mode.

**Polarization.** Jones vectors for fully polarized light, Stokes vectors and Mueller matrices for anything (partially polarized light, depolarizers). The sequence is followed element
by element; the ellipse, the Poincaré-sphere path, the total Jones and Mueller matrices and a rotating-analyzer curve are shown. A retarder acts on the sphere as a rotation by its retardance
about (cos 2θ, sin 2θ, 0); every Mueller matrix is tested for physical realisability (Cloude's coherency matrix).

**Thin films.** The characteristic-matrix method for a stack on a substrate, s or p, any angle, complex indices. R + T + A = 1 is how absorption is *defined*, so for a lossless stack the
independent check is that A = 0, that det M = 1 and that reversing the stack gives the same transmittance. Single interfaces are compared with the Fresnel formulas, Brewster's angle and total
internal reflection; the quarter-wave coating and the Bragg mirror with their closed forms; the stop-band width with (4/π) arcsin((n_H − n_L)/(n_H + n_L)).

**Limits.** Paraxial rays only (no aberrations); Gaussian beams in the paraxial, fundamental-mode approximation; thin films are planar, isotropic and coherent (no scattering, no thick
incoherent substrates); polarization elements are ideal unless you give their parameters.
""")


def render_optics_tab() -> None:
    st.subheader("🔭 Optics: transfer matrices & polarization")
    st.caption("Ray-transfer matrices and Gaussian beams, Jones/Stokes/Mueller polarization, and thin-film multilayers — each result with the checks that were actually run.")
    render_template_bar("optics_transfer", _template_payload)
    tabs = st.tabs(["🔦 Rays & beams", "🌀 Polarization", "🧱 Thin films & crystals", "📖 Guide"])
    with tabs[0]:
        _rays_tab()
    with tabs[1]:
        _pol_tab()
    with tabs[2]:
        _films_tab()
    with tabs[3]:
        _guide()
