"""
🚀 Special relativity & scattering kinematics -- the page. Tabs: Lorentz transformations (boosts as matrices, composition and the Thomas–Wigner rotation, standard effects, proper time, hyperbolic motion, Rindler),
Particle kinematics (2 → 2 events built by boosting, thresholds, decays, Compton), Scattering (classical orbits, partial waves, Born approximation, relativistic cross sections), Guide.
The mathematics is in modules/rel_lorentz.py, rel_kinematics.py and rel_scatter.py (Streamlit-free, tested without a browser).
"""
import math
from typing import Any

import numpy as np
import streamlit as st

from math_rep.modules import rel_kinematics as rk
from math_rep.modules import rel_links as rlk
from math_rep.modules import rel_lorentz as rl
from math_rep.modules import rel_plots as plots
from math_rep.modules import rel_scatter as rs
from math_rep.modules.quantum_common import ExpressionError, safe_expression
from math_rep.modules.rel_lorentz import RelError
from math_rep.ui.a11y import show_figure
from math_rep.ui.common import render_template_bar
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps

PROCESSES = {
    "p p → p p (elastic, GeV)": (0.938, 0.938, 0.938, 0.938, 5.0),
    "π⁻ p → K⁰ Λ": (0.1396, 0.938, 0.4976, 1.1157, 1.5),
    "K⁻ p → π⁻ Σ⁺": (0.4937, 0.938, 0.1396, 1.1894, 2.0),
    "π p → π p (heavy target)": (0.1396, 0.938, 0.1396, 0.938, 2.0),
    "p e → p e (light target)": (0.938, 0.000511, 0.938, 0.000511, 10.0),
    "custom": (1.0, 1.0, 1.0, 1.0, 5.0),
}


def _num(text: str, what: str) -> float:
    try:
        return float(complex(safe_expression(text, []).evalf()).real)
    except (ExpressionError, TypeError, ValueError) as exc:
        raise RelError(f"{what}: '{text}' is not a number ({exc}).") from None


def _vec(text: str, what: str) -> np.ndarray:
    parts = [t for t in text.replace(";", ",").split(",") if t.strip()]
    if len(parts) != 3:
        raise RelError(f"{what}: give three numbers separated by commas.")
    return np.array([_num(t, what) for t in parts], float)


def _cached(token: tuple, fn):
    cache = st.session_state.setdefault("rl_cache", {})
    if token not in cache:
        cache[token] = fn()
        while len(cache) > 16:
            cache.pop(next(iter(cache)))
    return cache[token]


def _persist(key: str, label: str, fn):
    if st.button(label, key=f"{key}_run"):
        try:
            with st.spinner("Computing…"):
                st.session_state[f"{key}_result"] = fn()
        except RelError as exc:
            st.session_state[f"{key}_result"] = None
            st.error(str(exc))
    return st.session_state.get(f"{key}_result")


def _latex_matrix(m: np.ndarray) -> str:
    return r"\begin{pmatrix}" + r"\\".join("&".join(f"{x:.5g}" for x in row) for row in m) + r"\end{pmatrix}"


# ------------------------------------------------------------------------------------------ tab 1

def _lorentz_tab() -> None:
    st.markdown("Natural units c = 1: β = v/c, and times and lengths in the same unit. A boost is a 4 × 4 matrix acting on (t, x, y, z).")
    try:
        b1 = _vec(st.text_input("Boost velocity β₁ (three components)", "0.6, 0, 0", key="rl_b1"), "β₁")
        rep = _cached(("boost", tuple(b1)), lambda: rl.check_boost(b1))
        st.latex(r"\Lambda(\vec\beta_1) = " + _latex_matrix(rep.matrix))
        st.caption(f"γ = {rl.gamma_of(b1):.6g}, rapidity η = {rl.rapidity(float(np.linalg.norm(b1))):.6g}")
        render_checks(rep.checks, "The boost is a Lorentz transformation")
        render_next_steps([s for s in [rlk.boost_step(rep.matrix)] if s is not None], "rl_ns")
        with st.expander("Composition of two boosts (and the Thomas–Wigner rotation)", expanded=True):
            b2 = _vec(st.text_input("Second boost β₂", "0, 0.7, 0", key="rl_b2"), "β₂")
            render_checks(_cached(("comp", tuple(b1), tuple(b2)), lambda: rl.check_composition(b1, b2)), "Λ(β₂) Λ(β₁)")
        with st.expander("Time dilation, length contraction, simultaneity, Doppler shift and aberration"):
            c1, c2 = st.columns(2)
            beta = float(c1.slider("β along x", 0.0, 0.99, 0.8, key="rl_eff_b"))
            theta = float(c2.slider("photon angle θ in S (rad)", 0.0, 3.14, 1.0, key="rl_eff_th"))
            eff = rl.standard_effects(beta, theta)
            st.table({"quantity": [r[0] for r in eff.rows], "from the boost matrix": [f"{r[1]:.8g}" for r in eff.rows], "textbook formula": [f"{r[2]:.8g}" for r in eff.rows]})
            render_checks(eff.checks, "Effects against their formulas")
            ev = [("A (origin)", np.array([0.0, 0.0, 0, 0])), ("B", np.array([2.0, 1.0, 0, 0])), ("C", np.array([1.0, 3.0, 0, 0]))]
            show_figure(plots.minkowski_figure(ev, rl.boost([beta, 0, 0])), width="stretch", key="rl_mink")
        with st.expander("Proper time: the twin paradox and hyperbolic motion"):
            c1, c2 = st.columns(2)
            tb = float(c1.slider("twin's speed β", 0.0, 0.99, 0.8, key="rl_twin_b"))
            acc = float(c2.number_input("proper acceleration a", 0.1, 10.0, 1.0, key="rl_hyp_a"))
            _, _, ck = rl.twin_paradox(tb, 10.0)
            render_checks(ck, "Twin paradox (numerical ∫√(1 − v²) dt)")
            data, ck2 = _cached(("hyp", acc), lambda: rl.hyperbolic_motion(acc, 5.0))
            show_figure(plots.lines_figure(data["t"], {"x(t)": data["x"], "τ(t)": data["tau"], "v(t)": data["v"]}, "t", "value", "Hyperbolic motion (constant proper acceleration)"), width="stretch", key="rl_hyp")
            render_checks(ck2, "Hyperbolic motion")
        with st.expander("Accelerated frame: Rindler space is flat (through the Tensor-calculus module)"):
            res = _persist("rl_rind", "Analyse the Rindler metric", lambda: rl.rindler_flatness(2.0))
            if res is not None:
                render_checks(res[0], f"Metric {res[1]}")
    except RelError as exc:
        st.error(str(exc))


# ------------------------------------------------------------------------------------------ tab 2

def _kin_tab() -> None:
    which = st.radio("Topic", ["2 → 2 events", "Thresholds", "Two-body decay", "Compton scattering"], horizontal=True, key="rl_k_which")
    try:
        if which == "2 → 2 events":
            name = st.selectbox("Process (target at rest in the lab; masses in GeV)", list(PROCESSES), key="rl_k_proc")
            d = PROCESSES[name]
            c = st.columns(5)
            m1, m2, m3, m4, e = (float(c[i].number_input(lab, 0.0, 1e4, float(d[i]), key=f"rl_k_{name}_{i}", format="%.6g")) for i, lab in enumerate(["m₁ (beam)", "m₂ (target)", "m₃", "m₄", "beam energy E₁"]))
            s = rk.s_from_lab(m1, m2, e)
            pi = rk.cm_momentum(s, m1, m2)
            st.caption(f"s = {s:.6g} GeV², √s = {math.sqrt(s):.6g} GeV, p* = {pi:.6g} GeV; threshold beam energy for this final state: {rk.threshold_energy(m1, m2, [m3, m4]):.6g} GeV")
            cos = float(st.slider("cos θ* (CM angle of product 3)", -1.0, 1.0, 0.3, key="rl_k_cos"))
            ev = rk.build_event(m1, m2, m3, m4, e, cos)
            st.table({"particle": ["1 (beam)", "2 (target)", "3", "4"], "E": [f"{p[0]:.6g}" for p in (ev.p1, ev.p2, ev.p3, ev.p4)], "p_x": [f"{p[1]:.6g}" for p in (ev.p1, ev.p2, ev.p3, ev.p4)],
                      "p_z": [f"{p[3]:.6g}" for p in (ev.p1, ev.p2, ev.p3, ev.p4)]})
            s_, t_, u_ = ev.mandelstam
            st.caption(f"Mandelstam: s = {s_:.6g}, t = {t_:.6g}, u = {u_:.6g} (sum {s_ + t_ + u_:.6g} = Σm² = {m1 ** 2 + m2 ** 2 + m3 ** 2 + m4 ** 2:.6g})")
            render_checks(ev.checks, "This event")
            cs = np.linspace(-1, 1, 201)
            th_lab = [math.degrees(rk.lab_angle(m1, m2, m3, m4, e, float(x))[1]) for x in cs]
            th_formula = [math.degrees(rk.lab_angle(m1, m2, m3, m4, e, float(x))[0]) for x in cs]
            show_figure(plots.lines_figure(cs, {"lab angle of the constructed event": np.array(th_lab), "closed form": np.array(th_formula)}, "cos θ* (CM)", "θ_lab (degrees)", "Lab angle of product 3 against CM angle"), width="stretch", key="rl_k_fig")
            render_checks(_cached(("kin", m1, m2, m3, m4, e), lambda: rk.check_kinematics(m1, m2, m3, m4, e)), "Scan over the CM angle")
        elif which == "Thresholds":
            c1, c2, c3 = st.columns(3)
            m1 = float(c1.number_input("beam mass", 0.0, 1e3, 0.938, key="rl_t_m1", format="%.6g"))
            m2 = float(c2.number_input("target mass (at rest)", 1e-6, 1e3, 0.938, key="rl_t_m2", format="%.6g"))
            fin = [_num(x, "final mass") for x in st.text_input("Final-state masses (comma separated)", "0.938, 0.938, 0.938, 0.938", key="rl_t_fin").split(",") if x.strip()]
            e_th = rk.threshold_energy(m1, m2, fin)
            c3.metric("threshold beam energy", f"{e_th:.6g} GeV", help=f"kinetic energy {e_th - m1:.6g}")
            st.caption("p + p → p + p + p + p̄ needs E_th = 7 m_p (kinetic 6 m_p): try masses 0.938 × 4. In a head-on collider the threshold is only Σm_f/2 per beam.")
            render_checks(rk.threshold_check(m1, m2, fin), "At the threshold")
        elif which == "Two-body decay":
            c1, c2, c3, c4 = st.columns(4)
            M = float(c1.number_input("parent mass M", 1e-3, 1e3, 0.1396, key="rl_d_M", format="%.6g"))
            a = float(c2.number_input("product 1 mass", 0.0, 1e3, 0.1057, key="rl_d_a", format="%.6g"))
            b = float(c3.number_input("product 2 mass", 0.0, 1e3, 0.0, key="rl_d_b", format="%.6g"))
            g = float(c4.number_input("parent γ", 1.0, 1e3, 4.0, key="rl_d_g", format="%.6g"))
            dec = _cached(("dec", M, a, b, g), lambda: rk.two_body_decay(M, a, b, g))
            st.caption(f"In the parent's rest frame E₁* = {dec.e_star:.6g}, p* = {dec.p_star:.6g}. In the lab, E₁ is uniform between {dec.e_min:.6g} and {dec.e_max:.6g}.")
            show_figure(plots.histogram_figure(dec.samples, dec.e_min, dec.e_max, "Lab energy of product 1 (isotropic decay): flat", "E₁ (lab)"), width="stretch", key="rl_d_fig")
            render_checks(dec.checks, "Two-body decay")
        else:
            c1, c2, c3 = st.columns(3)
            e = float(c1.number_input("photon energy", 1e-6, 1e3, 0.5, key="rl_c_e", format="%.6g"))
            m = float(c2.number_input("electron mass", 1e-6, 1e3, 0.511, key="rl_c_m", format="%.6g"))
            cth = float(c3.slider("cos θ", -1.0, 1.0, 0.2, key="rl_c_cos"))
            render_checks(rk.compton(e, m, cth), "Compton scattering from a 2 → 2 event")
    except RelError as exc:
        st.error(str(exc))


# ------------------------------------------------------------------------------------------ tab 3

def _scatter_tab() -> None:
    which = st.radio("Topic", ["Classical orbits", "Partial waves", "Born approximation", "Relativistic cross sections"], horizontal=True, key="rl_s_which")
    try:
        if which == "Classical orbits":
            kind = st.selectbox("Potential", ["Coulomb  V = k/r", "Yukawa  V = k e^{−μr}/r", "Hard sphere"], key="rl_c_kind")
            if kind == "Hard sphere":
                res = rs.hard_sphere_classical(1.0)
                show_figure(plots.deflection_figure(res.b, res.theta_num, res.theta_exact), width="stretch", key="rl_cl_hs")
                render_checks(res.checks, "Hard sphere, classically")
                return
            c1, c2, c3 = st.columns(3)
            k = float(c1.number_input("strength k", 0.01, 100.0, 1.0, key="rl_cl_k"))
            e = float(c2.number_input("energy E", 0.01, 100.0, 0.5, key="rl_cl_e"))
            mu = float(c3.number_input("μ (Yukawa)", 0.0, 10.0, 0.5, key="rl_cl_mu")) if kind.startswith("Yukawa") else 0.0
            pot = rs.Potential("coulomb", k) if kind.startswith("Coulomb") else rs.Potential("yukawa", k, mu)
            res = _persist("rl_cl", "Integrate the orbits", lambda: rs.classical_cross_section(pot, e))
            if res is not None:
                show_figure(plots.deflection_figure(res.b, res.theta_num, res.theta_exact), width="stretch", key="rl_cl_fig")
                render_checks(res.checks, "Orbit integration against Rutherford")
        elif which == "Partial waves":
            kind = st.selectbox("Potential", ["Attractive square well", "Repulsive step", "Yukawa", "Custom V(r)"], key="rl_pw_kind")
            c1, c2, c3 = st.columns(3)
            k = float(c1.number_input("k", 0.05, 20.0, 1.2, key="rl_pw_k"))
            a = float(c2.number_input("range a", 0.1, 10.0, 1.0, key="rl_pw_a"))
            v0 = float(c3.number_input("depth / height V₀ (ħ = m = 1)", 0.01, 200.0, 2.0, key="rl_pw_v0"))
            brk: tuple[float, ...] = ()
            if kind == "Attractive square well":
                u = lambda r: -2 * v0 if r < a else 0.0                         # noqa: E731
                brk, rmax = (a,), 5 * a
            elif kind == "Repulsive step":
                u = lambda r: 2 * v0 if r < a else 0.0                          # noqa: E731
                brk, rmax = (a,), 5 * a
            elif kind == "Yukawa":
                u = lambda r: 2 * v0 * math.exp(-r / a) / r                      # noqa: E731
                rmax = 25 * a
            else:
                expr = st.text_input("V(r)", "-3*exp(-r^2)", key="rl_pw_expr")
                pot = rs.custom_potential(expr)
                u = lambda r: 2 * float(pot.v(np.array([r]))[0])                 # noqa: E731
                rmax = 8 * a
            lmax = int(min(40, max(4, math.ceil(k * a * 1.5) + 4)))
            pw = _cached(("pw", kind, k, a, v0, st.session_state.get("rl_pw_expr", "")), lambda: _pw(u, k, rmax, lmax, brk))
            c1, c2, c3 = st.columns(3)
            c1.metric("σ_tot (partial waves)", f"{pw.sigma_sum:.6g}")
            c2.metric("∫|f|² dΩ", f"{pw.sigma_integral:.6g}")
            c3.metric("optical theorem (4π/k) Im f(0)", f"{pw.sigma_optical:.6g}")
            show_figure(plots.deltas_vs_l_figure(pw.deltas), width="stretch", key="rl_pw_l")
            th = np.linspace(0.02, math.pi, 200)
            show_figure(plots.polar_xsec_figure(th, {"|f(θ)|²": np.abs(pw.f(th)) ** 2}, "Differential cross section from the partial waves"), width="stretch", key="rl_pw_xs")
            render_checks(pw.checks, "Partial-wave checks")
            if kind in ("Attractive square well", "Repulsive step"):
                with st.expander("Against the exact formulas, the hard-sphere limit and Levinson's theorem"):
                    if kind == "Attractive square well":
                        render_checks(rs.check_well(v0, a, k, min(4, pw.lmax)), "Square well: variable phase against log-derivative matching")
                        render_checks(rs.levinson(v0, a), "Levinson's theorem")
                    render_checks(rs.check_hard_sphere(k, a), "Hard sphere")
        elif which == "Born approximation":
            render_checks(rs.check_born(), "Born amplitude: quadrature against closed forms (Yukawa, Gaussian, spherical well)")
            res = _persist("rl_born", "Compare Born with the exact partial-wave result (weak Yukawa)", lambda: rs.check_born_vs_exact())
            if res is not None:
                render_checks(res, "Born against exact, and the Coulomb limit")
        else:
            c1, c2 = st.columns(2)
            amp = float(c1.number_input("|M|² (constant)", 1e-6, 1e6, 2.0, key="rl_x_m2"))
            sq = float(c2.number_input("√s (GeV)", 2.0, 1000.0, 5.0, key="rl_x_s"))
            render_checks(rs.check_constant_amplitude(amp, sq ** 2), "σ from dσ/dΩ* and from dσ/dt")
            sig, ck = rs.qed_mumu(float(st.number_input("√s for e⁺e⁻ → μ⁺μ⁻ (GeV)", 1.0, 1000.0, 10.0, key="rl_x_mu")))
            st.metric("σ(e⁺e⁻ → μ⁺μ⁻)", f"{sig:.5g} nb")
            render_checks(ck, "Muon-pair production in the massless limit")
    except RelError as exc:
        st.error(str(exc))


def _pw(u, k: float, rmax: float, lmax: int, brk: tuple[float, ...]):
    deltas = np.array([rs.phase_shift_variable(u, k, l, rmax, breaks=brk) for l in range(lmax + 1)])
    f = rs.amplitude(deltas, k)
    sig = 4 * math.pi / k ** 2 * float(np.sum((2 * np.arange(lmax + 1) + 1) * np.sin(deltas) ** 2))
    x, w = np.polynomial.legendre.leggauss(max(64, 2 * lmax + 8))
    sig_int = 2 * math.pi * float(np.sum(w * np.abs(f(np.arccos(x))) ** 2))
    sig_opt = 4 * math.pi / k * float(f(np.array([0.0]))[0].imag)
    from math_rep.modules.quantum_common import CheckList
    ck = CheckList()
    ck.add("three routes to σ_tot agree: the partial-wave sum, ∫|f|² dΩ, and the optical theorem", abs(sig_int - sig) < 1e-8 * max(sig, 1e-30) and abs(sig_opt - sig) < 1e-8 * max(sig, 1e-30), f"{sig:.10g}, {sig_int:.10g}, {sig_opt:.10g}")
    ck.add("the series has converged: the highest phase shifts are negligible", float(np.abs(np.sin(deltas[-3:])).max()) < 1e-4, f"|sin δ| for the last three l: {', '.join(f'{abs(math.sin(d)):.1e}' for d in deltas[-3:])} (l_max = {lmax})")
    return rs.PartialWaveResult(k, deltas, sig, sig_int, sig_opt, f, lmax, ck)


def _guide() -> None:
    st.markdown("""
**Lorentz transformations.** The boost is a 4 × 4 matrix, tested for ΛᵀηΛ = η, det = 1, Λ⁰⁰ ≥ 1, the inverse Λ(−β) and the eigenvalues e^{±η}, 1, 1. Collinear boosts add rapidities; non-collinear boosts multiply to a
boost **and a rotation** whose Thomas–Wigner angle is extracted by polar decomposition and compared with its closed form. Time dilation, length contraction, simultaneity, Doppler shift and aberration come from the matrix and
are compared with their formulas; proper time is a numerical integral; hyperbolic motion has its four-acceleration differentiated numerically; the Rindler metric is analysed by the Tensor-calculus module (flat, with a non-zero connection).

**Particle kinematics.** Events are *built* — the final state is set up in the CM frame and boosted to the lab with the same matrices — and then examined: four-momentum conservation, mass shells, s + t + u = Σm², p* from the Källén
function against p* from boosting, the lab angle against its closed form, the maximum lab angle, the range of t, the threshold behaviour (all products move with the CM at E_th). A two-body decay of a parent in flight has a *flat* lab-energy
spectrum (Monte Carlo) and π⁰ → γγ has the minimum opening angle 2 arcsin(1/γ). Compton scattering is an event with a massless beam.

**Scattering.** Classical orbits are integrated (deflection function → dσ/dΩ against Rutherford); phase shifts come from the variable-phase equation and are compared with the hard-sphere and square-well formulas; σ is computed by the
partial-wave sum, by integrating |f|² and by the optical theorem (three routes); Levinson's theorem and the scattering length are tested; the Born amplitude is a numerical oscillatory integral against closed forms, approaches the exact result at high energy
and tends to Rutherford for μ → 0; the relativistic part checks dσ/dΩ* against dσ/dt and e⁺e⁻ → μ⁺μ⁻ = 4πα²/3s.

**Limits.** Natural units c = 1; spinless quantum scattering with ħ = m = 1; pure Coulomb partial waves are not computed (long range); the amplitudes of the relativistic examples are those stated, not derived from a Lagrangian.
""")


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in list(ss) if isinstance(k, str) and k.startswith("rl_") and k != "rl_cache" and isinstance(ss[k], (str, int, float, bool))}


def render_special_relativity_tab() -> None:
    st.subheader("🚀 Special relativity & scattering kinematics")
    st.caption("Lorentz boosts as matrices, events built by boosting and checked against four-momentum conservation, thresholds and decays, classical and quantum scattering.")
    render_template_bar("relativity_scattering", _template_payload)
    tabs = st.tabs(["🚀 Lorentz transformations", "💥 Particle kinematics", "🎯 Scattering", "📖 Guide"])
    with tabs[0]:
        _lorentz_tab()
    with tabs[1]:
        _kin_tab()
    with tabs[2]:
        _scatter_tab()
    with tabs[3]:
        _guide()
