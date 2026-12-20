"""
🌡️ Thermodynamics -- the page. Four tabs: Potentials & Maxwell relations (any free energy F(T, V, N): the derived quantities, the four Maxwell relations as symbolic identities, C_P − C_V, the thermodynamic equation of state, Euler and Gibbs–Duhem, the closed-loop first law,
stability, and the bridge from a partition function), Equations of state (van der Waals, Redlich–Kwong, Dieterici: critical point, Maxwell construction two ways, Clausius–Clapeyron, corresponding states, the critical exponent), Heat engines (Carnot, Otto, Diesel, Brayton, Stirling built leg by leg and
checked against the laws), Entropy production (Joule expansion, heat conduction, mixing and the Gibbs paradox, the endoreversible Curzon–Ahlborn engine), Guide. The mathematics is in modules/thermo_potentials.py, thermo_eos.py and thermo_cycles.py (Streamlit-free, tested without a browser).
"""
from collections.abc import Callable
from typing import Any

import numpy as np
import streamlit as st
import sympy as sp

from math_rep.modules import thermo_cycles as tc
from math_rep.modules import thermo_eos as te
from math_rep.modules import thermo_links as tl
from math_rep.modules import thermo_plots as plots
from math_rep.modules import thermo_potentials as tp
from math_rep.modules.quantum_common import ExpressionError, safe_expression
from math_rep.ui.a11y import show_figure
from math_rep.ui.common import render_template_bar
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps


def _num(text: str, what: str) -> float:
    try:
        return float(complex(safe_expression(text, []).evalf()).real)
    except (ExpressionError, TypeError, ValueError) as exc:
        raise tp.ThermoError(f"{what}: '{text}' is not a number ({exc}).") from None


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in list(ss) if isinstance(k, str) and k.startswith("th_") and k != "th_cache" and isinstance(ss[k], (str, int, float, bool))}


def _cached(token: tuple, fn: Callable[[], Any]) -> Any:
    cache = st.session_state.setdefault("th_cache", {})
    if token not in cache:
        cache[token] = fn()
        while len(cache) > 14:
            cache.pop(next(iter(cache)))
    return cache[token]


def _params_text(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in [p for p in text.split(",") if p.strip()]:
        if "=" not in item:
            raise tp.ThermoError(f"Constant '{item.strip()}': write name=value.")
        n, v = item.split("=", 1)
        out[n.strip()] = _num(v, n.strip())
    return out


# ------------------------------------------------------------------------------------------ tab 1

def _fluid_input() -> tp.Fluid:
    names = [*tp.PRESETS, "Typed F(T, V, N)", "From ln Z(T, V, N)"]
    pick = st.selectbox("Fluid", names, key="th_fluid")
    if pick in tp.PRESETS:
        if pick == "Van der Waals gas":
            c = st.columns(2)
            a = float(c[0].number_input("a (attraction)", 0.01, 100.0, 1.0, key="th_vdw_a", format="%.6g"))
            b = float(c[1].number_input("b (excluded volume)", 0.001, 10.0, 0.1, key="th_vdw_b", format="%.6g"))
            fluid = tp.van_der_waals(a, b)
        else:
            fluid = tp.PRESETS[pick]()  # type: ignore[operator]
    else:
        typed = pick.startswith("Typed")
        text = st.text_input("F(T, V, N)" if typed else "ln Z(T, V, N)", "-N*T*(log(V/N) + 3/2*log(T) + 1)" if typed else "N*log(V) + 3*N/2*log(T) - N*log(N) + N", key="th_typed")
        consts = _params_text(st.text_input("Constants (name=value, comma separated)", "", key="th_consts"))
        c = st.columns(3)
        state = {"T": float(c[0].number_input("check state: T", 0.05, 1e4, 1.3, key="th_st_T")), "V": float(c[1].number_input("V", 0.05, 1e6, 700.0, key="th_st_V")), "N": float(c[2].number_input("N", 1.0, 1e6, 100.0, key="th_st_N"))}
        fluid = tp.from_expression(text, consts, state) if typed else tp.from_partition_function(text, consts, state)
    st.caption(fluid.description)
    return fluid


def _potentials_tab() -> None:
    try:
        fluid = _fluid_input()
        rep = _cached(("fluid", fluid.name, str(fluid.F), tuple(sorted(fluid.state.items()))), lambda: tp.check_fluid(fluid))
    except (tp.ThermoError, ExpressionError) as exc:
        st.error(str(exc))
        return
    st.markdown("**Derived from F by differentiation**")
    st.latex(r"F = " + sp.latex(fluid.F))
    vals = tp.reduced_property_table(rep.derived)
    s = fluid.state
    st.caption(f"Values at the check state T = {s['T']:g}, V = {s['V']:g}, N = {s['N']:g} (k_B = 1).")
    cols = st.columns(4)
    for i, (k, v) in enumerate(vals.items()):
        cols[i % 4].metric(k, f"{v:.5g}")
    with st.expander("The derived expressions"):
        for k, e in rep.derived.all.items():
            st.latex(k + " = " + sp.latex(e))
    st.markdown("**Maxwell relations** (each side formed by Jacobians in (T, V), then tested as a symbolic identity)")
    st.table({"relation": [r.name for r in rep.maxwell], "holds": ["✅" if r.holds else "❌" for r in rep.maxwell], "how it was tested": [r.how for r in rep.maxwell]})
    render_checks(rep.checks, "Thermodynamic identities")
    render_next_steps([x for x in (tl.hessian_step(fluid), tl.statmech_step()) if x is not None], "th_ns")
    with st.expander("The bridge from statistical mechanics: F = −T ln Z for free particles reproduces the ideal gas"):
        render_checks(_cached(("bridge",), tl.ideal_gas_bridge), "ln Z → F → P, S, U, C_V, μ")


# ------------------------------------------------------------------------------------------ tab 2

def _eos_tab() -> None:
    try:
        c = st.columns(4)
        kind = c[0].selectbox("Equation of state", te.KINDS, key="th_eos_kind")
        a = float(c[1].number_input("a", 0.01, 100.0, 1.0, key="th_eos_a", format="%.6g"))
        b = float(c[2].number_input("b", 0.001, 10.0, 0.1, key="th_eos_b", format="%.6g"))
        ratio = float(c[3].slider("T / T_c for the checks", 0.55, 0.98, 0.85, key="th_eos_ratio"))
        eos = te.make_eos(kind, a, b)
        rep = _cached(("eos", kind, a, b, ratio), lambda: te.check_eos(eos, ratio))
    except (te.EOSError, ValueError) as exc:
        st.error(str(exc))
        return
    m = st.columns(4)
    m[0].metric("T_c", f"{rep.tc:.6g}")
    m[1].metric("v_c", f"{rep.vc:.6g}")
    m[2].metric("P_c", f"{rep.pc:.6g}")
    m[3].metric("Z_c = P_c v_c / T_c", f"{rep.pc * rep.vc / rep.tc:.6f}")
    st.latex(r"P = " + sp.latex(eos.P))
    show_figure(plots.isotherms_figure(eos), width="stretch", key="th_eos_iso")
    show_figure(_cached(("dome", kind, a, b), lambda: plots.coexistence_figure(eos)), width="stretch", key="th_eos_dome")
    render_checks(rep.checks, f"{kind}: critical point, Maxwell construction (two ways) and Clausius–Clapeyron")
    c1, c2 = st.columns(2)
    with c1.expander("Law of corresponding states"):
        render_checks(_cached(("cs", kind, ratio), lambda: te.corresponding_states(kind, ratio)), "Two gases, one reduced curve")
    with c2.expander("Critical exponent β"):
        slope, ck = _cached(("beta", kind), lambda: te.critical_exponent(kind))
        st.metric("fitted β", f"{slope:.4f}")
        render_checks(ck, "Mean-field exponent")


# ------------------------------------------------------------------------------------------ tab 3

LABELS = {"t_hot": "T hot", "t_cold": "T cold", "v1": "V₁", "expansion_ratio": "expansion ratio V₂/V₁", "t1": "T₁ (lowest)", "v_min": "V min", "compression_ratio": "compression ratio r", "t3": "T₃ (peak)",
          "cutoff_ratio": "cutoff ratio ρ", "pressure_ratio": "pressure ratio", "v_max": "V max"}


def _engines_tab() -> None:
    c = st.columns(3)
    kind = c[0].selectbox("Cycle", tc.KINDS, key="th_cy_kind")
    f = float(c[1].selectbox("Gas: degrees of freedom f", [3, 5, 6], format_func=lambda x: {3: "3 (monatomic)", 5: "5 (diatomic)", 6: "6 (polyatomic)"}[x], key="th_cy_f"))
    n = float(c[2].number_input("N (particles; k_B = 1)", 0.1, 1e6, 1.0, key="th_cy_n", format="%.6g"))
    defaults = tc.DEFAULTS[kind]
    cols = st.columns(len(defaults))
    p = {k: float(col.number_input(LABELS.get(k, k), value=float(v), key=f"th_cy_{kind}_{k}", format="%.6g")) for col, (k, v) in zip(cols, defaults.items())}
    try:
        cyc = _cached(("cycle", kind, f, n, tuple(sorted(p.items()))), lambda: tc.make_cycle(kind, f, n, **p))
    except (tc.CycleError, KeyError) as exc:
        st.error(str(exc))
        return
    m = st.columns(4)
    m[0].metric("net work W", f"{cyc.work:.5g}")
    m[1].metric("heat in Q_in", f"{cyc.q_hot_isotherm if kind == 'Stirling' else cyc.q_in:.5g}", help="Stirling: with an ideal regenerator only the hot isotherm counts")
    top = cyc.work / cyc.q_hot_isotherm if kind == "Stirling" else cyc.efficiency
    m[2].metric("efficiency η", f"{top:.5f}")
    m[3].metric("Carnot limit 1 − T_min/T_max", f"{cyc.carnot_limit:.5f}")
    if cyc.note:
        st.caption(cyc.note)
    show_figure(plots.pv_figure(cyc), width="stretch", key="th_cy_pv")
    show_figure(plots.ts_figure(cyc), width="stretch", key="th_cy_ts")
    st.table({"leg": [lg.name for lg in cyc.legs], "W = ∫P dV": [f"{lg.work:.6g}" for lg in cyc.legs], "ΔU": [f"{lg.d_u:.6g}" for lg in cyc.legs], "Q = ΔU + W": [f"{lg.heat:.6g}" if abs(lg.heat) > 1e-7 * (abs(cyc.work) + 1) else "0 (adiabatic)" for lg in cyc.legs],
              "ΔS = ∫δQ/T": [f"{lg.d_s:.6g}" if abs(lg.d_s) > 1e-9 else "0" for lg in cyc.legs]})
    render_checks(cyc.checks, "The cycle against the first and second laws")
    with st.expander("The second law with two reservoirs (entropy of the universe per cycle)", expanded=True):
        d = st.columns(2)
        th = float(d[0].number_input("hot reservoir T_H", value=float(cyc.t_max * 1.0), key=f"th_cy_th_{kind}", format="%.6g", help=f"at least T_max = {cyc.t_max:.5g}"))
        tcold = float(d[1].number_input("cold reservoir T_C", value=float(cyc.t_min * 1.0), key=f"th_cy_tc_{kind}", format="%.6g", help=f"at most T_min = {cyc.t_min:.5g}"))
        try:
            res = tc.two_reservoirs(cyc, th, tcold)
            r = st.columns(3)
            r[0].metric("ΔS_universe per cycle", f"{res.d_s_universe:.5g}")
            r[1].metric("lost work (vs Carnot between the reservoirs)", f"{res.lost_work:.5g}")
            r[2].metric("Q_out", f"{res.q_out:.5g}")
            render_checks(res.checks, "Reservoirs")
        except tc.CycleError as exc:
            st.error(str(exc))


# ------------------------------------------------------------------------------------------ tab 4

def _entropy_tab() -> None:
    which = st.radio("Process", ["Free (Joule) expansion", "Heat conduction", "Mixing and the Gibbs paradox", "Endoreversible engine (Curzon–Ahlborn)"], horizontal=True, key="th_ep_which")
    try:
        if which.startswith("Free"):
            c = st.columns(4)
            n = float(c[0].number_input("N", 1.0, 1e6, 100.0, key="th_j_n"))
            v1 = float(c[1].number_input("V₁", 0.1, 1e6, 1.0, key="th_j_v1"))
            v2 = float(c[2].number_input("V₂", 0.2, 1e6, 3.0, key="th_j_v2"))
            t = float(c[3].number_input("T", 0.1, 1e4, 1.3, key="th_j_t"))
            res = _cached(("joule", n, v1, v2, t), lambda: tc.joule_expansion(n, v1, v2, t))
            m = st.columns(len(res.rows))
            for col, (k, v) in zip(m, res.rows.items()):
                col.metric(k, f"{v:.6g}")
            render_checks(res.checks, res.name)
        elif which.startswith("Heat"):
            c = st.columns(5)
            c1 = float(c[0].number_input("C₁", 0.1, 1e4, 2.0, key="th_h_c1"))
            t1 = float(c[1].number_input("T₁", 1.0, 1e5, 400.0, key="th_h_t1"))
            c2 = float(c[2].number_input("C₂", 0.1, 1e4, 3.0, key="th_h_c2"))
            t2 = float(c[3].number_input("T₂", 1.0, 1e5, 300.0, key="th_h_t2"))
            k = float(c[4].number_input("conductance K", 0.01, 1e3, 0.5, key="th_h_k"))
            res = _cached(("cond", c1, t1, c2, t2, k), lambda: tc.heat_conduction(c1, t1, c2, t2, k))
            m = st.columns(len(res.rows))
            for col, (kk, v) in zip(m, res.rows.items()):
                col.metric(kk, f"{v:.6g}")
            s = res.series
            show_figure(plots.lines_figure(s["t"], {"T₁": s["T_1"], "T₂": s["T_2"]}, "time", "temperature", "The two bodies approach a common temperature"), width="stretch", key="th_h_fig1")
            show_figure(plots.lines_figure(s["t"], {"σ (entropy production rate)": s["σ"], "∫σ dt": s["S_produced"]}, "time", "entropy production", "Entropy production: never negative, and its integral is the total"), width="stretch", key="th_h_fig2")
            render_checks(res.checks, res.name)
        elif which.startswith("Mixing"):
            c = st.columns(4)
            n1 = float(c[0].number_input("N₁", 1.0, 1e6, 100.0, key="th_m_n1"))
            n2 = float(c[1].number_input("N₂", 1.0, 1e6, 100.0, key="th_m_n2"))
            t = float(c[2].number_input("T", 0.1, 1e4, 1.3, key="th_m_t"))
            same = c[3].checkbox("the same gas on both sides", False, key="th_m_same")
            res = _cached(("mix", n1, n2, t, same), lambda: tc.mixing(n1, n2, t, same))
            m = st.columns(2)
            for col, (k, v) in zip(m, res.rows.items()):
                col.metric(k, f"{v:.6g}")
            render_checks(res.checks, res.name)
        else:
            c = st.columns(3)
            th = float(c[0].number_input("T hot", 2.0, 1e5, 600.0, key="th_ca_th"))
            tcold = float(c[1].number_input("T cold", 1.0, 1e5, 300.0, key="th_ca_tc"))
            k = float(c[2].number_input("conductance K", 0.01, 1e3, 1.0, key="th_ca_k"))
            res = _cached(("ca", th, tcold, k), lambda: tc.curzon_ahlborn(th, tcold, k))
            m = st.columns(4)
            m[0].metric("maximum power", f"{res.power:.5g}")
            m[1].metric("efficiency at maximum power", f"{res.efficiency:.5f}")
            m[2].metric("1 − √(T_c/T_h)", f"{res.eta_ca:.5f}")
            m[3].metric("Carnot", f"{res.eta_carnot:.5f}")
            show_figure(plots.engine_figure(res), width="stretch", key="th_ca_fig")
            render_checks(res.checks, "Curzon–Ahlborn")
    except (tc.CycleError, ValueError) as exc:
        st.error(str(exc))


def _guide() -> None:
    st.markdown("""
**Potentials & Maxwell relations.** A fluid is a Helmholtz free energy F(T, V, N) — a preset (ideal gas with the Sackur–Tetrode entropy, van der Waals, photon gas), a typed expression, or −T ln Z from a partition function. S, P, μ, U, H, G, C_V, κ_T, α and C_P follow by
differentiation. Partial derivatives at a chosen constant are Jacobians in (T, V), so each Maxwell relation is a statement about specific functions, zero-tested symbolically (and numerically at 30 digits when that is inconclusive). Also tested: C_P − C_V = TVα²/κ_T (two ways),
(∂U/∂V)_T = T(∂P/∂T)_V − P, Euler and Gibbs–Duhem for extensive fluids, the first law around a closed loop, and stability (C_V > 0, κ_T > 0).

**Equations of state.** The critical point from P_v = P_vv = 0; coexistence by the Maxwell equal-area rule *and* by equality of chemical potentials (their agreement is the statement that the two are the same law); Clausius–Clapeyron with the latent heat from a Maxwell relation;
the law of corresponding states; the mean-field exponent β = 1/2.

**Heat engines.** Each cycle is built leg by leg; work, heat and entropy are obtained by quadrature along the path, then compared with the laws: adiabats exchange no heat, ΣQ = ΣW, W is the enclosed area, ∮δQ/T = 0, η against its closed form, η ≤ Carnot. With two reservoirs
the entropy of the universe changes by Q_out/T_C − Q_in/T_H ≥ 0, and the lost work is T_C ΔS (Gouy–Stodola).

**Entropy production.** Free expansion, conduction (Fourier's law integrated, production rate K(T₁ − T₂)²/T₁T₂), mixing (different gases ΔS > 0, the same gas exactly 0 — the 1/N! of the Sackur–Tetrode entropy) and the endoreversible engine whose efficiency at maximum power is 1 − √(T_c/T_h).

**Limits.** k_B = 1; cycles use an ideal gas with f quadratic degrees of freedom and quasi-static legs; the Sackur–Tetrode comparisons are for the monatomic gas (ħ = m = 1).
""")


def render_thermo_tab() -> None:
    st.subheader("🌡️ Thermodynamics")
    st.caption("Potentials and Maxwell relations derived symbolically, equations of state and phase coexistence, heat engines built leg by leg, and entropy production — each result shown with the laws it was checked against.")
    render_template_bar("thermodynamics", _template_payload)
    tabs = st.tabs(["⚗️ Potentials & Maxwell relations", "💧 Equations of state", "🔧 Heat engines", "♨️ Entropy production", "📖 Guide"])
    with tabs[0]:
        _potentials_tab()
    with tabs[1]:
        _eos_tab()
    with tabs[2]:
        _engines_tab()
    with tabs[3]:
        _entropy_tab()
    with tabs[4]:
        _guide()
