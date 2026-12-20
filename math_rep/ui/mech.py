"""
⚙️ Analytical mechanics -- the page. Tabs: Lagrangian ⇄ Hamiltonian (Euler–Lagrange, Legendre transform, Noether charges evaluated along a numerical trajectory, the principle of stationary action, Routh reduction),
Poisson brackets & canonical transformations, Small oscillations & normal modes, Rigid bodies (inertia tensors, Euler's equations, stability of rotation, the heavy top) and Constraints (Lagrange multipliers).
The Lagrangian/Hamiltonian front end is the project's modules/cc_hamiltonian.py; the new mathematics is in modules/mech_*.py (Streamlit-free, tested without a browser).
"""
import math
from typing import Any

import numpy as np
import streamlit as st
import sympy as sp

from math_rep.modules import cc_hamiltonian as ch
from math_rep.modules import mech_common as mc
from math_rep.modules import mech_constraints as mcn
from math_rep.modules import mech_links as ml
from math_rep.modules import mech_modes as mm
from math_rep.modules import mech_plots as plots
from math_rep.modules import mech_poisson as mp
from math_rep.modules import mech_rigid as mr
from math_rep.modules.cc_common import CrossCuttingError
from math_rep.modules.mech_common import MechError
from math_rep.modules.quantum_common import ExpressionError, safe_expression
from math_rep.ui.a11y import show_figure
from math_rep.ui.common import render_template_bar
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps
from math_rep.ui.operator_input import operator_field

L_PRESETS = [k for k, v in ch.PRESETS.items() if v[3] == "L"]
PRESET_Z0 = {"harmonic": "1, 0", "pendulum": "0.8, 0", "gravity": "0, 1", "free2d": "0, 0, 1, 0.5", "central": "1, 0, 0, 0.9", "polar_central": "1, 0, 0, 0.9", "coupled": "0.5, 0, 0, 0",
             "double_pendulum": "0.5, 0.3, 0, 0"}
PRESET_T = {"harmonic": 10.0, "pendulum": 10.0, "gravity": 3.0, "free2d": 5.0, "central": 6.0, "polar_central": 6.0, "coupled": 12.0, "double_pendulum": 8.0}


def _num(text: str, what: str) -> float:
    try:
        return float(complex(safe_expression(text, []).evalf()).real)
    except (ExpressionError, TypeError, ValueError) as exc:
        raise MechError(f"{what}: '{text}' is not a number ({exc}).") from None


def _numbers(text: str, what: str) -> list[float]:
    return [_num(t, what) for t in text.replace(";", ",").split(",") if t.strip()]


def _params(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for tok in [t for t in text.replace(";", ",").split(",") if t.strip()]:
        if "=" not in tok:
            raise MechError(f"Parameters are written name=value (got '{tok.strip()}').")
        k, v = tok.split("=", 1)
        out[k.strip()] = _num(v, f"parameter {k.strip()}")
    return out


def _cached(token: tuple, fn):
    cache = st.session_state.setdefault("me_cache", {})
    if token not in cache:
        cache[token] = fn()
        while len(cache) > 14:
            cache.pop(next(iter(cache)))
    return cache[token]


def _persist(key: str, label: str, fn):
    if st.button(label, key=f"{key}_run"):
        try:
            with st.spinner("Computing…"):
                st.session_state[f"{key}_result"] = fn()
        except (MechError, CrossCuttingError) as exc:
            st.session_state[f"{key}_result"] = None
            st.error(str(exc))
    return st.session_state.get(f"{key}_result")


def _latex(e: sp.Expr) -> str:
    return sp.latex(e).replace("\\dot", "\\dot")


# ------------------------------------------------------------------------------------------ tab 1

def _system_controls(prefix: str, allow_custom: bool = True) -> tuple[ch.MechanicalSystem | None, str]:
    names = [*L_PRESETS, *(["custom Lagrangian"] if allow_custom else [])]
    key = st.selectbox("System", names, key=f"{prefix}sys")
    try:
        if key == "custom Lagrangian":
            l_text = st.text_input("Lagrangian L(q, q̇) — velocities are written <name>dot", "m*xdot^2/2 - k*x^2/2 - a*x^4", key=f"{prefix}ltext")
            coords = [c.strip() for c in st.text_input("Coordinates", "x", key=f"{prefix}coords").split(",") if c.strip()]
            params = _params(st.text_input("Parameters", "m=1, k=1, a=0.1", key=f"{prefix}params"))
            return mc.build_system(l_text, coords, params, "custom"), "custom"
        text, coords, defaults, _, desc = ch.PRESETS[key]
        params = {}
        cols = st.columns(max(1, len(defaults)))
        for col, (k, v) in zip(cols, defaults.items()):
            params[k] = float(col.number_input(k, value=float(v), key=f"{prefix}p_{key}_{k}", format="%.6g"))
        st.caption(f"L = {text}   —   {desc}")
        return ch.preset_system(key, params), key
    except (MechError, CrossCuttingError) as exc:
        st.error(str(exc))
        return None, key


def _lagrange_tab() -> None:
    sys_, key = _system_controls("me_")
    if sys_ is None:
        return
    st.markdown("**Euler–Lagrange equations** (solved for the accelerations):")
    for coord_name, acc in zip(sys_.coords, sys_.accelerations or []):
        st.latex(rf"\ddot{{{coord_name}}} = {_latex(sp.simplify(acc))}")
    if sys_.H is not None:
        st.latex(r"H = " + _latex(sp.simplify(sys_.H)) + r"\qquad p_i = \partial L/\partial\dot q_i")
    c1, c2 = st.columns([3, 1])
    z0_text = c1.text_input("Initial state: positions, then velocities", PRESET_Z0.get(key, ", ".join(["0.5"] * sys_.n + ["0"] * sys_.n)), key=f"me_z0_{key}")
    t_end = float(c2.number_input("Duration", 0.1, 200.0, PRESET_T.get(key, 6.0), key=f"me_t_{key}"))
    try:
        z0 = _numbers(z0_text, "Initial state")
        traj = _cached(("traj", sys_.name, sys_.L.__str__() if sys_.L is not None else "", tuple(sorted(sys_.params.items())), tuple(z0), t_end), lambda: mc.simulate(sys_, z0, t_end, 600))
        hamil = _cached(("hamil", sys_.name, tuple(sorted(sys_.params.items())), tuple(z0), t_end), lambda: mc.hamilton_simulate(sys_, z0, t_end, 600))
        charges = ch.noether_charges(sys_)
    except (MechError, CrossCuttingError) as exc:
        st.error(str(exc))
        return
    if sys_.n >= 2:
        show_figure(plots.path_figure(traj.q[0], traj.q[1], f"Path in the ({sys_.coords[0]}, {sys_.coords[1]}) plane", sys_.coords[0], sys_.coords[1]), width="stretch", key="me_path")
    show_figure(plots.series_figure(traj.t, {c: traj.q[i] for i, c in enumerate(sys_.coords)}, "Coordinates against time", "q"), width="stretch", key="me_q")
    diff = float(np.abs(traj.q - hamil.q).max())
    st.caption(f"Integrated twice: from the Euler–Lagrange accelerations and from Hamilton's equations (p = ∂L/∂q̇, the Legendre transform): largest difference of the coordinates {diff:.2e}.")
    st.markdown("**Noether charges** found automatically, each evaluated on the *numerical* path:")
    series: dict[str, np.ndarray] = {}
    rows = []
    for c in charges:
        v = mc.evaluate_along(sys_, c.charge, traj)
        series[f"{c.kind}: {sp.sstr(c.charge)[:40]}"] = v
        rows.append({"kind": c.kind, "charge": sp.sstr(c.charge), "symbolic check": "conserved" if c.verified else "not verified", "variation along the path": f"{mc.constancy(v):.1e}"})
    if rows:
        st.dataframe(rows, hide_index=True)
        show_figure(plots.conservation_figure(traj.t, series), width="stretch", key="me_cons")
    else:
        st.info("No symmetry was found for this Lagrangian.")
    cks = ch.verify_system(sys_, None, min(t_end, 10.0), charges)
    render_checks(cks, "The Lagrangian ⇄ Hamiltonian self-checks (Legendre transform, Hamilton against Euler–Lagrange, conservation)")
    with st.expander("The principle of stationary action"):
        T = float(st.number_input("Interval T", 0.05, 10.0, min(1.0, t_end), key="me_act_T"))
        try:
            act = _cached(("act", sys_.name, tuple(sorted(sys_.params.items())), tuple(z0), T), lambda: mc.action_stationarity(sys_, z0, T))
            show_figure(plots.action_figure(act.eps, act.s_true, act.s_line), width="stretch", key="me_act")
            render_checks(act.checks, "S[q + εη] on the true path and on a bumped path with the same end points")
        except MechError as exc:
            st.error(str(exc))
    cyc = [c.description for c in charges if c.kind == "cyclic coordinate"]
    if cyc and sys_.n >= 2:
        with st.expander("Routh reduction of a cyclic coordinate"):
            names = [sys_.coords[i] for i, q in enumerate(sys_.q) if sp.simplify(sp.diff(sys_.L, q)) == 0] if sys_.L is not None else []
            if names:
                which = st.selectbox("Cyclic coordinate to eliminate", names, key="me_routh_c")
                res = _persist("me_routh", "Reduce and compare", lambda: mp.routh_reduce(sys_, which, z0, min(t_end, 12.0)))
                if res is not None:
                    st.latex(r"R = " + _latex(res.routhian) + rf"\qquad p_{{{res.cyclic}}} = {res.momentum:.6g}")
                    show_figure(plots.series_figure(res.t, {**{f"full {sys_.coords[i]}": res.full[k] for k, i in enumerate([j for j in range(sys_.n) if sys_.coords[j] != res.cyclic])},
                                                            **{f"reduced {n}": res.reduced_traj[k] for k, n in enumerate(res.reduced.coords)}}, "Remaining coordinates: full system and Routhian", "q"), width="stretch", key="me_routh_fig")
                    render_checks(res.checks, "Routh reduction")


# ------------------------------------------------------------------------------------------ tab 2

def _cb_canon() -> None:
    ex = mp.CANONICAL_EXAMPLES[st.session_state["me_can_ex"]]
    ss = st.session_state
    ss["me_can_coords"] = ", ".join(ex["coords"])
    ss["me_can_Q"], ss["me_can_P"] = "; ".join(ex["Q"]), "; ".join(ex["P"])
    ss["me_can_H"], ss["me_can_iq"], ss["me_can_ip"] = ex["H"] or "", "; ".join(ex["inv_q"] or []), "; ".join(ex["inv_p"] or [])


def _poisson_tab() -> None:
    which = st.radio("Tool", ["Poisson algebra of functions", "Angular momentum algebra", "Canonical transformations"], horizontal=True, key="me_pb_which")
    try:
        if which == "Poisson algebra of functions":
            coords = [c.strip() for c in st.text_input("Coordinates (momenta are p_<name>)", "x, y", key="me_pb_coords").split(",") if c.strip()]
            c1, c2, c3 = st.columns(3)
            f = c1.text_input("f", "x*p_y - y*p_x", key="me_pb_f")
            g = c2.text_input("g", "p_x^2 + p_y^2", key="me_pb_g")
            h = c3.text_input("h", "x^2*p_x", key="me_pb_h")
            ham = st.text_input("Hamiltonian H (optional, for df/dt = {f, H})", "p_x^2/2 + p_y^2/2 + (x^2 + y^2)/2", key="me_pb_H")
            rep = _cached(("pb", tuple(coords), f, g, h, ham), lambda: mp.poisson_algebra(coords, f, g, h, ham or None))
            for name, v in rep.brackets.items():
                st.latex(rf"{name.replace('{', r'\{').replace('}', r'\}')} = {_latex(v)}")
            render_checks(rep.checks, "Identities of the Poisson bracket")
        elif which == "Angular momentum algebra":
            rep = _cached(("lalg",), mp.angular_momentum_algebra)
            st.caption("A particle in 3-D: {L_i, L_j} = ε_ijk L_k, {L², L_i} = 0, Poisson's theorem and the Laplace–Runge–Lenz vector of the Kepler problem.")
            render_checks(rep.checks, "The algebra of rotations and the hidden symmetry of the Kepler problem")
        else:
            if "me_can_Q" not in st.session_state:
                st.session_state["me_can_ex"] = list(mp.CANONICAL_EXAMPLES)[0]
                _cb_canon()
            st.selectbox("Example", list(mp.CANONICAL_EXAMPLES), key="me_can_ex", on_change=_cb_canon)
            st.text_input("Coordinates", key="me_can_coords")
            c1, c2 = st.columns(2)
            c1.text_input("Q (one per coordinate, separated by ;)", key="me_can_Q")
            c2.text_input("P (separated by ;)", key="me_can_P")
            st.text_input("H(q, p) (optional, for the dynamics check)", key="me_can_H")
            c3, c4 = st.columns(2)
            c3.text_input("inverse: q(Q, P) (optional, names Q1 … P1 …)", key="me_can_iq")
            c4.text_input("inverse: p(Q, P)", key="me_can_ip")
            ss = st.session_state
            split = lambda t: [x.strip() for x in t.split(";") if x.strip()]                        # noqa: E731
            coords = [c.strip() for c in ss["me_can_coords"].split(",") if c.strip()]
            rep = _cached(("can", tuple(coords), ss["me_can_Q"], ss["me_can_P"], ss["me_can_H"], ss["me_can_iq"], ss["me_can_ip"]),
                          lambda: mp.check_canonical(coords, split(ss["me_can_Q"]), split(ss["me_can_P"]), ss["me_can_H"] or None, split(ss["me_can_iq"]) or None, split(ss["me_can_ip"]) or None,
                                                     [0.3, 0.6] if len(coords) == 1 else None))
            (st.success if rep.canonical else st.error)("canonical transformation ✓" if rep.canonical else "NOT a canonical transformation: the brackets below show why")
            if rep.K is not None:
                st.latex(r"K(Q, P) = " + _latex(rep.K))
            render_checks(rep.checks, "{Q, Q}, {P, P}, {Q, P}, the symplectic Jacobian and the dynamics")
    except (MechError, CrossCuttingError) as exc:
        st.error(str(exc))


# ------------------------------------------------------------------------------------------ tab 3

def _modes_tab() -> None:
    src = st.radio("Input", ["Lagrangian", "Matrices M and K", "Chain of N masses"], horizontal=True, key="me_md_src")
    try:
        sys_ = None
        if src == "Lagrangian":
            sys_, key = _system_controls("me_md_")
            if sys_ is None:
                return
            guess = _numbers(st.text_input("Guess for the equilibrium", ", ".join(["0.1"] * sys_.n), key=f"me_md_guess_{key}"), "guess")
            modes = _cached(("modes", sys_.name, str(sys_.L), tuple(sorted(sys_.params.items())), tuple(guess)), lambda: mm.from_lagrangian(sys_, guess))
        elif src == "Matrices M and K":
            m_ = operator_field("Mass matrix M", "me_md_M", "[[1, 0], [0, 1]]", what="mass matrix")
            k_ = operator_field("Stiffness matrix K", "me_md_K", "[[2, -1], [-1, 2]]", what="stiffness matrix")
            if m_ is None or k_ is None:
                return
            modes = mm.normal_modes(np.real(m_), np.real(k_))
        else:
            c1, c2, c3 = st.columns(3)
            n = int(c1.slider("N", 1, 30, 6, key="me_md_N"))
            mass = c2.number_input("m", 0.01, 100.0, 1.0, key="me_md_m")
            kk = c3.number_input("k", 0.01, 100.0, 1.0, key="me_md_k")
            mat_m, mat_k = mm.chain_matrices(n, mass, kk)
            modes = mm.normal_modes(mat_m, mat_k)
    except (MechError, CrossCuttingError, ValueError) as exc:
        st.error(str(exc))
        return
    show_figure(plots.spectrum_figure(modes.omega2, 2 * math.sqrt(kk / mass) * np.sin(np.arange(1, n + 1) * math.pi / (2 * (n + 1))) if src.startswith("Chain") else None), width="stretch", key="me_md_spec")
    show_figure(plots.modes_figure(modes.shapes[:, :12], modes.omega2[:12], modes.names), width="stretch", key="me_md_modes")
    st.caption("ω = " + ", ".join(f"{w:.5g}" + ("i" if w2 < -1e-12 else "") for w, w2 in zip(modes.omega[:12], modes.omega2[:12])) + (" …" if len(modes.omega) > 12 else ""))
    render_checks(modes.checks, "Checks on M, K and the modes")
    render_checks(mm.check_modal_solution(modes), "Analytic modal solution against numerical integration")
    if src.startswith("Chain"):
        render_checks(mm.check_chain(n, mass, kk), "The chain's closed forms")
    if sys_ is not None:
        res = _persist("me_md_nl", "Check against the nonlinear system (small-amplitude oscillation)", lambda: mm.check_nonlinear(sys_, modes))
        if res is not None:
            render_checks(res, "Nonlinear simulation at amplitude 10⁻³")
    render_next_steps([s for s in [ml.modes_step(modes.M, modes.K)] if s is not None], "me_md_ns")


# ------------------------------------------------------------------------------------------ tab 4

def _rigid_tab() -> None:
    which = st.radio("Topic", ["Inertia tensors", "Free rotation (Euler's equations)", "Stability of rotation", "Heavy symmetric top"], horizontal=True, key="me_rb_which")
    try:
        if which == "Inertia tensors":
            _inertia_panel()
        elif which == "Free rotation (Euler's equations)":
            _free_panel()
        elif which == "Stability of rotation":
            _stability_panel()
        else:
            _top_panel()
    except (MechError, CrossCuttingError) as exc:
        st.error(str(exc))


def _inertia_panel() -> None:
    src = st.radio("Body", ["Solid shape", "Point masses", "Tensor (typed or from the workbench)"], horizontal=True, key="me_in_src")
    if src == "Solid shape":
        c1, c2 = st.columns(2)
        kind = c1.selectbox("Shape", list(mr.SOLID_PARAMS), key="me_in_kind")
        mass = c2.number_input("Mass M", 1e-6, 1e6, 2.0, key="me_in_M")
        cols = st.columns(len(mr.SOLID_PARAMS[kind]))
        dims = {k: float(col.number_input(k, 1e-6, 1e6, 1.0 + 0.5 * i, key=f"me_in_{kind}_{k}")) for i, (col, k) in enumerate(zip(cols, mr.SOLID_PARAMS[kind]))}
        s = mr.solid(kind, mass, **dims)
        tensor = np.diag(s.closed)
        st.caption(s.description)
        render_checks(mr.check_solid(s), "Closed form against quadrature")
        render_checks(mr.check_tensor(tensor), "Properties of the tensor")
    elif src == "Point masses":
        text = st.text_area("Point masses: `m x y z`", "1 0 0 0\n2 1 0 0\n1.5 0 1 0.5\n0.5 -1 0.3 2", key="me_in_pts", height=120)
        masses, pos = mr.parse_points(text, _num)
        total, com, icm, i0 = mr.inertia_from_points(masses, pos)
        tensor = icm
        st.caption(f"Total mass {total:.5g}; centre of mass {np.array2string(com, precision=4)}. Tensor about the centre of mass:")
        render_checks(mr.check_tensor(icm, total, masses, pos), "Properties of the tensor and the parallel-axis theorem")
    else:
        t = operator_field("Inertia tensor I (3 × 3, symmetric)", "me_in_mat", "[[3, 0.5, 0], [0.5, 2, 0], [0, 0, 4]]", what="inertia tensor")
        if t is None:
            return
        tensor = np.real(np.asarray(t, complex))
        if tensor.shape != (3, 3):
            st.error("The inertia tensor must be 3 × 3.")
            return
        render_checks(mr.check_tensor(tensor), "Properties of the tensor")
    w, v = mr.principal_axes(tensor)
    st.caption("Principal moments " + ", ".join(f"{x:.5g}" for x in w) + "; principal axes (columns):")
    st.dataframe(v, hide_index=True)
    try:
        show_figure(plots.inertia_figure(tensor), width="stretch", key="me_in_fig")
    except ValueError as exc:
        st.caption(str(exc))
    render_next_steps([s for s in [ml.inertia_step(tensor)] if s is not None], "me_in_ns")


def _moments(prefix: str) -> np.ndarray:
    c1, c2, c3 = st.columns(3)
    return np.array([c1.number_input("I₁", 0.01, 100.0, 1.0, key=f"{prefix}_i1"), c2.number_input("I₂", 0.01, 100.0, 2.0, key=f"{prefix}_i2"), c3.number_input("I₃", 0.01, 100.0, 3.0, key=f"{prefix}_i3")])


def _free_panel() -> None:
    i = _moments("me_fr")
    w0 = np.array(_numbers(st.text_input("Initial angular velocity ω (body frame)", "0.4, 1.0, 0.3", key="me_fr_w0"), "ω"))
    t_end = float(st.number_input("Duration", 1.0, 300.0, 30.0, key="me_fr_t"))
    run = _cached(("free", tuple(i), tuple(w0), t_end), lambda: mr.free_rotation(i, w0, t_end))
    show_figure(plots.rotation_figure(run.t, run.w, run.l_space, run.energy), width="stretch", key="me_fr_fig")
    show_figure(plots.polhode_figure(run.w, i), width="stretch", key="me_fr_pol")
    render_checks(run.checks, "Conservation laws, with the orientation integrated alongside")


def _stability_panel() -> None:
    i = _moments("me_st")
    st.caption("Spin about one principal axis with a small perturbation; the linear theory predicts exponential growth about the intermediate axis and oscillation about the others.")
    cols = st.columns(3)
    rows = []
    for ax in range(3):
        res = _cached(("stab", tuple(i), ax), lambda ax=ax: mr.axis_stability(i, ax))
        label = "intermediate axis (unstable)" if res.kind == "growth" else "extreme axis (stable)"
        cols[ax].metric(f"axis {ax + 1}: {label}", f"λ = {res.predicted.real:.4g}" if res.kind == "growth" else f"ω = {res.predicted.imag:.4g}", help=f"measured {res.measured:.5g}")
        rows.append(res)
    for ax, res in enumerate(rows):
        render_checks(res.checks, f"Axis {ax + 1}")
    show_figure(plots.series_figure(rows[1].run.t, {"ω₁": rows[1].run.w[:, 0], "ω₂ (spin axis 2)": rows[1].run.w[:, 1], "ω₃": rows[1].run.w[:, 2]}, "Tumbling about the intermediate axis (the flip of a book)", "ω"), width="stretch", key="me_st_fig")


def _top_panel() -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    i1 = c1.number_input("I₁", 1e-4, 10.0, 0.02, key="me_tp_i1", format="%.5g")
    i3 = c2.number_input("I₃", 1e-4, 10.0, 0.005, key="me_tp_i3", format="%.5g")
    m = c3.number_input("M", 1e-3, 100.0, 0.5, key="me_tp_m")
    g = c4.number_input("g", 0.1, 100.0, 9.81, key="me_tp_g")
    ell = c5.number_input("l", 1e-3, 10.0, 0.1, key="me_tp_l")
    sys_ = mr.top_system(i1, i3, m, g, ell)
    st.latex(r"L = \tfrac12 I_1(\dot\theta^2 + \dot\phi^2\sin^2\theta) + \tfrac12 I_3(\dot\psi + \dot\phi\cos\theta)^2 - M g l\cos\theta")
    which = st.radio("Motion", ["Steady precession", "Nutation (released from rest in φ)"], horizontal=True, key="me_tp_which")
    c1, c2 = st.columns(2)
    theta = c1.slider("Inclination θ₀ (rad)", 0.1, 1.5, 0.8, key="me_tp_th")
    spin = c2.number_input("Spin ω₃ = ψ' + φ' cos θ", 1.0, 1000.0, 200.0, key="me_tp_w3")
    if which == "Steady precession":
        root = st.radio("Root", ["slow", "fast"], horizontal=True, key="me_tp_root")
        ck, traj, rate = mr.check_steady_precession(i1, i3, m, g, ell, theta, spin, root)
        roots = mr.steady_precession_rates(i1, i3, m, g, ell, theta, spin)
        st.caption("Roots of M g l = φ'(I₃ω₃ − I₁ φ' cos θ): " + (", ".join(f"{r:.5g}" for r in roots) if roots else "none (the spin is too slow)"))
        if traj is not None:
            show_figure(plots.series_figure(traj.t, {"θ": traj.q[0], "φ": traj.q[1]}, "θ stays constant while φ advances", "angle"), width="stretch", key="me_tp_fig")
        render_checks(ck, "Steady precession")
    else:
        rep = _cached(("top", i1, i3, m, g, ell, theta, spin), lambda: mr.top_run(sys_, theta, 0.0, spin, 0.0, 3.0))
        show_figure(plots.series_figure(rep.traj.t, {"θ": rep.traj.q[0], "φ": rep.traj.q[1]}, "Nutation: θ oscillates while the axis precesses", "angle"), width="stretch", key="me_tp_fig2")
        render_checks(rep.checks, "Noether charges of the top (cyclic φ and ψ, energy) along the numerical trajectory")


# ------------------------------------------------------------------------------------------ tab 5

def _constraints_tab() -> None:
    name = st.selectbox("Example", [*mcn.CONSTRAINT_PRESETS, "Custom"], key="me_cn_ex")
    st.caption("Cartesian coordinates with one holonomic constraint g(q) = 0: M q̈ = F + λ∇g, with λ from ġ = 0. The constraint force is λ∇g.")
    try:
        if name == "Custom":
            l_text = st.text_input("Lagrangian (Cartesian)", "m*(xdot^2 + ydot^2)/2 - m*g*y", key="me_cn_l")
            coords = [c.strip() for c in st.text_input("Coordinates", "x, y", key="me_cn_coords").split(",") if c.strip()]
            g_text = st.text_input("Constraint g(q) = 0", "x^2 + y^2 - l^2", key="me_cn_g")
            params = _params(st.text_input("Parameters", "m=1, g=9.81, l=1", key="me_cn_params"))
            z0 = _numbers(st.text_input("Initial state (positions, velocities)", "0.6, -0.8, 0.96, 0.72", key="me_cn_z0"), "initial state")
            t_end = float(st.number_input("Duration", 0.1, 60.0, 4.0, key="me_cn_t"))
            run = _cached(("cn", l_text, tuple(coords), g_text, tuple(sorted(params.items())), tuple(z0), t_end), lambda: mcn.constrained_motion(l_text, coords, g_text, params, z0, t_end))
        else:
            run = _cached(("cnp", name), lambda: mcn.run_preset(name))
    except (MechError, CrossCuttingError) as exc:
        st.error(str(exc))
        return
    n = run.system.n
    if n >= 2:
        show_figure(plots.path_figure(run.q[0], run.q[1], "Path", run.system.coords[0], run.system.coords[1]), width="stretch", key="me_cn_path")
    show_figure(plots.force_figure(run.t, {"|constraint force|": np.linalg.norm(run.force, axis=0), "λ": run.lam}), width="stretch", key="me_cn_force")
    render_checks(run.checks, "The constraint is kept, the force does no work, and independent reductions agree")


# ------------------------------------------------------------------------------------------ the page

def _guide() -> None:
    st.markdown("""
**Lagrangian ⇄ Hamiltonian.** Choose a system or type a Lagrangian (velocities are `<name>dot`). The Euler–Lagrange accelerations, the Legendre-transformed Hamiltonian and the Noether charges (cyclic
coordinates, energy, and a search for linear symmetries) come from the project's Hamiltonian front end; here each charge is **evaluated along a numerical trajectory** and must stay constant, the same path is
integrated from the Euler–Lagrange and from Hamilton's equations, the **principle of stationary action** is tested directly (S[q + εη] on the true path and on a bumped path with the same end points; the second
variation is positive only before a conjugate point), and a **cyclic coordinate can be eliminated** by Routh reduction, the reduced dynamics being compared with the full ones.

**Poisson brackets & canonical transformations.** Fundamental brackets, antisymmetry, Leibniz and Jacobi for functions you type, df/dt = {f, H}; the algebra of angular momentum, Poisson's theorem and the
Laplace–Runge–Lenz vector. A transformation is canonical iff {Q, Q} = 0, {P, P} = 0, {Q, P} = δ; it is tested symbolically *and* by the symplectic Jacobian, and with the inverse and H typed, the dynamics of K(Q, P) is
compared with the transformed dynamics of H. Two non-canonical maps are included to show rejection.

**Normal modes.** From a Lagrangian (equilibrium found, M and K from its Hessians), from typed or workbench matrices, or the chain of N masses. The modes are M-orthonormal and diagonalise K; the analytic modal
solution is compared with an integration of the linear equations, the chain with ω_j = 2√(k/m) sin(jπ/(2(N+1))), and for a Lagrangian the frequency is measured in the *nonlinear* simulation.

**Rigid bodies.** Inertia tensors from point masses or shapes (closed form against an independent quadrature, parallel-axis theorem, principal axes; the tensor opens in the Matrix workbench), Euler's equations with the
orientation integrated alongside (L in the space frame is a constant vector), the linear stability of rotation (growth about the intermediate axis against the measured rate), and the heavy symmetric top (cyclic φ and ψ;
steady precession from the quadratic M g l = φ'(I₃ω₃ − I₁φ' cos θ)).

**Constraints.** A Cartesian Lagrangian with one holonomic constraint: the multiplier λ gives the constraint force; the pendulum tension is compared with m(lθ̇² + g cos θ), the bead on a parabola with the one-coordinate
Lagrangian, the spherical pendulum with the conservation of L_z.

**Limits.** Autonomous systems only for trajectories; at most 4 degrees of freedom for symbolic Lagrangians; one constraint at a time; the Poisson tools are symbolic (a zero test falls back to 40-digit numerics and says so).
""")


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in list(ss) if isinstance(k, str) and k.startswith("me_") and k != "me_cache" and isinstance(ss[k], (str, int, float, bool))}


def render_mech_tab() -> None:
    st.subheader("⚙️ Analytical mechanics")
    st.caption("Lagrangian and Hamiltonian mechanics with Noether charges checked along numerical paths, Poisson brackets and canonical transformations, normal modes, rigid bodies and constraint forces.")
    render_template_bar("analytical_mechanics", _template_payload)
    tabs = st.tabs(["🧮 Lagrangian ⇄ Hamiltonian", "🔗 Poisson & canonical", "〰️ Normal modes", "🌀 Rigid bodies", "📎 Constraints", "📖 Guide"])
    with tabs[0]:
        _lagrange_tab()
    with tabs[1]:
        _poisson_tab()
    with tabs[2]:
        _modes_tab()
    with tabs[3]:
        _rigid_tab()
    with tabs[4]:
        _constraints_tab()
    with tabs[5]:
        _guide()
