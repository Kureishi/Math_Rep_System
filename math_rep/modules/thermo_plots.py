"""Thermodynamics figures -- Streamlit-free Plotly, colours only from modules/palette.py. Each takes the result object of its module and returns a plain go.Figure."""
import numpy as np
import plotly.graph_objects as go

from math_rep.modules import palette
from math_rep.modules.thermo_cycles import Cycle, Endoreversible, _entropy
from math_rep.modules.thermo_eos import EOS, coexistence_curve, critical_point, coexistence_equal_area, isotherm

BLUE, VERMILLION, PURPLE, GREEN, GRAY = palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.GRAY


def pv_figure(cyc: Cycle) -> go.Figure:
    """The cycle in the P–V plane, each leg its own colour, with the corner states labelled and the enclosed area (the net work) in the title."""
    fig = go.Figure()
    for k, leg in enumerate(cyc.legs):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=leg.v, y=leg.p, mode="lines", line=dict(color=colour, dash=dash, width=3), name=leg.name))
    fig.add_trace(go.Scatter(x=[s[2] for s in cyc.states], y=[s[3] for s in cyc.states], mode="markers+text", text=[s[0] for s in cyc.states], textposition="top right", marker=dict(size=9, color=GRAY), showlegend=False))
    fig.update_xaxes(title_text="V")
    fig.update_yaxes(title_text="P")
    fig.update_layout(title=f"{cyc.kind} cycle in the P–V plane: enclosed area W = {cyc.work:.5g}", height=440, legend=dict(orientation="h", y=-0.25))
    return fig


def ts_figure(cyc: Cycle) -> go.Figure:
    """The same cycle in the T–S plane: the area is the net heat Q_in − Q_out, which is W."""
    fig = go.Figure()
    for k, leg in enumerate(cyc.legs):
        colour, dash = palette.line_style(k)
        s = np.asarray(_entropy(leg.t, leg.v, cyc.n, cyc.f))
        fig.add_trace(go.Scatter(x=s, y=leg.t, mode="lines", line=dict(color=colour, dash=dash, width=3), name=leg.name))
    fig.update_xaxes(title_text="S (up to an additive constant)")
    fig.update_yaxes(title_text="T")
    fig.update_layout(title=f"{cyc.kind} cycle in the T–S plane: area = Q_in − Q_out = {cyc.q_in - cyc.q_out:.5g}", height=440, legend=dict(orientation="h", y=-0.25))
    return fig


def isotherms_figure(eos: EOS, ratios: tuple[float, ...] = (0.8, 0.9, 1.0, 1.1), with_dome: bool = True) -> go.Figure:
    """Isotherms of an equation of state in the reduced plane (v/v_c, P/P_c), the coexistence dome and the Maxwell tie lines of the subcritical ones."""
    tc, vc, pc = critical_point(eos)
    fig = go.Figure()
    for k, rt in enumerate(ratios):
        t = rt * tc
        v, p = isotherm(eos, t, 0.38 * vc, 8 * vc)
        colour, dash = palette.line_style(k)
        ok = np.isfinite(p) & (p > -0.2 * pc) & (p < 1.8 * pc)
        fig.add_trace(go.Scatter(x=v[ok] / vc, y=p[ok] / pc, mode="lines", line=dict(color=colour, dash=dash, width=2.5), name=f"T/T_c = {rt:g}"))
        if rt < 1.0:
            try:
                c = coexistence_equal_area(eos, t)
                fig.add_trace(go.Scatter(x=[c.v_liquid / vc, c.v_gas / vc], y=[c.p_sat / pc] * 2, mode="lines", line=dict(color=colour, width=1.5, dash="dot"), showlegend=False, hoverinfo="skip"))
            except ValueError:
                pass
    if with_dome:
        cc = coexistence_curve(eos)
        vv = np.concatenate([cc["v_l"], cc["v_g"][::-1]]) / vc
        pp = np.concatenate([cc["P"], cc["P"][::-1]]) / pc
        fig.add_trace(go.Scatter(x=vv, y=pp, mode="lines", line=dict(color=GRAY, width=2), name="coexistence"))
    fig.add_trace(go.Scatter(x=[1.0], y=[1.0], mode="markers", marker=dict(size=11, color=VERMILLION), name="critical point"))
    fig.update_xaxes(title_text="v / v_c")
    fig.update_yaxes(title_text="P / P_c", range=[0, 1.6])
    fig.update_layout(title=f"{eos.kind}: isotherms, Maxwell construction and coexistence", height=460, legend=dict(orientation="h", y=-0.25))
    return fig


def coexistence_figure(eos: EOS) -> go.Figure:
    """The coexistence curve in the (T, v) plane and the saturation pressure P_s(T) (Clausius–Clapeyron's curve)."""
    from plotly.subplots import make_subplots
    tc, vc, pc = critical_point(eos)
    cc = coexistence_curve(eos)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("T against v (the dome)", "saturation pressure P_s(T)"))
    fig.add_trace(go.Scatter(x=cc["v_l"] / vc, y=cc["T"] / tc, mode="lines", line=dict(color=BLUE, width=3), name="liquid"), row=1, col=1)
    fig.add_trace(go.Scatter(x=cc["v_g"] / vc, y=cc["T"] / tc, mode="lines", line=dict(color=VERMILLION, width=3), name="gas"), row=1, col=1)
    fig.add_trace(go.Scatter(x=cc["T"] / tc, y=cc["P"] / pc, mode="lines", line=dict(color=GREEN, width=3), name="P_s"), row=1, col=2)
    fig.update_xaxes(title_text="v / v_c", row=1, col=1)
    fig.update_yaxes(title_text="T / T_c", row=1, col=1)
    fig.update_xaxes(title_text="T / T_c", row=1, col=2)
    fig.update_yaxes(title_text="P_s / P_c", row=1, col=2)
    fig.update_layout(title=f"{eos.kind}: coexistence in reduced variables", height=420, legend=dict(orientation="h", y=-0.25))
    return fig


def lines_figure(x: np.ndarray, series: dict[str, np.ndarray], xlabel: str, ylabel: str, title: str) -> go.Figure:
    fig = go.Figure()
    for k, (name, y) in enumerate(series.items()):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=colour, dash=dash, width=2.5), name=name))
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text=ylabel)
    fig.update_layout(title=title, height=380, legend=dict(orientation="h", y=-0.25))
    return fig


def engine_figure(res: Endoreversible) -> go.Figure:
    """Efficiency against power for the endoreversible engine: a loop with its maximum-power point at the Curzon–Ahlborn efficiency, below Carnot's."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res.scan["power"], y=res.scan["efficiency"], mode="lines", line=dict(color=BLUE, width=3), name="efficiency against power"))
    fig.add_trace(go.Scatter(x=[res.power], y=[res.efficiency], mode="markers", marker=dict(size=12, color=VERMILLION), name="maximum power"))
    fig.add_hline(y=res.eta_carnot, line=dict(color=GRAY, dash="dash"), annotation_text="Carnot")
    fig.add_hline(y=res.eta_ca, line=dict(color=GREEN, dash="dot"), annotation_text="Curzon–Ahlborn", annotation_position="bottom right")
    fig.update_xaxes(title_text="power")
    fig.update_yaxes(title_text="efficiency", range=[0, min(1.0, res.eta_carnot * 1.15)])
    fig.update_layout(title="Endoreversible engine: efficiency at maximum power", height=400, legend=dict(orientation="h", y=-0.25))
    return fig
