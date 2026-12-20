"""Relativity and scattering figures -- Streamlit-free Plotly, colours only from modules/palette.py."""
import math
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from math_rep.modules import palette

BLUE, VERMILLION, PURPLE, GREEN, SKY, ORANGE, GRAY = (palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.SKY, palette.ORANGE, palette.GRAY)


def minkowski_figure(events: Sequence[tuple[str, np.ndarray]], lam: np.ndarray, extent: float = 5.0) -> go.Figure:
    """Events (t, x) in S with the axes of the boosted frame S' drawn: x' = Λx. Light cone dashed."""
    fig = go.Figure()
    for sgn in (1, -1):
        fig.add_trace(go.Scatter(x=[-extent, extent], y=[sgn * -extent, sgn * extent], mode="lines", line=dict(color=GRAY, dash="dash", width=1.5), showlegend=False, hoverinfo="skip"))
    inv = np.linalg.inv(lam)
    t_axis = inv @ np.array([1.0, 0, 0, 0])               # the ct' axis (x' = 0) in S
    x_axis = inv @ np.array([0.0, 1.0, 0, 0])             # the x' axis (ct' = 0) in S
    for vec, name, col in ((t_axis, "ct' axis", VERMILLION), (x_axis, "x' axis", BLUE)):
        s = extent / max(abs(vec[0]), abs(vec[1]), 1e-9)
        fig.add_trace(go.Scatter(x=[-s * vec[1], s * vec[1]], y=[-s * vec[0], s * vec[0]], mode="lines", line=dict(color=col, width=2.5), name=name))
    for name, ev in events:
        fig.add_trace(go.Scatter(x=[ev[1]], y=[ev[0]], mode="markers+text", text=[name], textposition="top right", marker=dict(size=11, color=PURPLE), showlegend=False))
    fig.update_xaxes(title_text="x", range=[-extent, extent])
    fig.update_yaxes(title_text="ct", range=[-extent, extent], scaleanchor="x", scaleratio=1)
    fig.update_layout(title="Spacetime diagram: the boosted frame's axes close up towards the light cone", height=480, legend=dict(orientation="h", y=-0.15))
    return fig


def lines_figure(x: np.ndarray, series: dict[str, np.ndarray], xlabel: str, ylabel: str, title: str, logx: bool = False, logy: bool = False) -> go.Figure:
    fig = go.Figure()
    for k, (name, y) in enumerate(series.items()):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=colour, dash=dash, width=2.5), name=name))
    fig.update_xaxes(title_text=xlabel, type="log" if logx else "linear")
    fig.update_yaxes(title_text=ylabel, type="log" if logy else "linear")
    fig.update_layout(title=title, height=400, legend=dict(orientation="h", y=-0.25))
    return fig


def histogram_figure(samples: np.ndarray, lo: float, hi: float, title: str, xlabel: str) -> go.Figure:
    hist, edges = np.histogram(samples, bins=40, range=(lo, hi))
    fig = go.Figure(go.Bar(x=0.5 * (edges[1:] + edges[:-1]), y=hist / hist.mean(), marker_color=BLUE, name="Monte Carlo"))
    fig.add_hline(y=1.0, line=dict(color=VERMILLION, dash="dash", width=2), annotation_text="uniform")
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text="relative frequency", range=[0, 1.6])
    fig.update_layout(title=title, height=360, showlegend=False)
    return fig


def polar_xsec_figure(theta: np.ndarray, curves: dict[str, np.ndarray], title: str = "dσ/dΩ") -> go.Figure:
    fig = go.Figure()
    for k, (name, y) in enumerate(curves.items()):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=np.degrees(theta), y=y, mode="lines", line=dict(color=colour, dash=dash, width=2.5), name=name))
    fig.update_xaxes(title_text="scattering angle (degrees)")
    fig.update_yaxes(title_text="dσ/dΩ", type="log")
    fig.update_layout(title=title, height=400, legend=dict(orientation="h", y=-0.25))
    return fig


def phase_shift_figure(k: np.ndarray, deltas: dict[str, np.ndarray]) -> go.Figure:
    fig = go.Figure()
    for n, (name, y) in enumerate(deltas.items()):
        colour, dash = palette.line_style(n)
        fig.add_trace(go.Scatter(x=k, y=y / math.pi, mode="lines+markers", line=dict(color=colour, dash=dash, width=2.5), marker=dict(size=5), name=name))
    fig.update_xaxes(title_text="k")
    fig.update_yaxes(title_text="δ / π")
    fig.update_layout(title="Phase shifts", height=400, legend=dict(orientation="h", y=-0.25))
    return fig


def deltas_vs_l_figure(deltas: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Bar(x=np.arange(len(deltas)), y=deltas / math.pi, marker_color=BLUE))
    fig.update_xaxes(title_text="l")
    fig.update_yaxes(title_text="δ_l / π (mod π)")
    fig.update_layout(title="Phase shifts at this energy", height=340, showlegend=False)
    return fig


def deflection_figure(b: np.ndarray, num: np.ndarray, exact: np.ndarray | None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=b, y=np.degrees(num), mode="markers", marker=dict(color=BLUE, size=8), name="integrated orbits"))
    if exact is not None and np.all(np.isfinite(exact)):
        fig.add_trace(go.Scatter(x=b, y=np.degrees(exact), mode="lines", line=dict(color=VERMILLION, dash="dash", width=2.5), name="closed form"))
    fig.update_xaxes(title_text="impact parameter b", type="log")
    fig.update_yaxes(title_text="deflection Θ (degrees)")
    fig.update_layout(title="Deflection function", height=400, legend=dict(orientation="h", y=-0.25))
    return fig
