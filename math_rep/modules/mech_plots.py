"""Analytical-mechanics figures -- Streamlit-free Plotly, colours only from modules/palette.py."""
import math
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from math_rep.modules import palette

BLUE, VERMILLION, PURPLE, GREEN, SKY, ORANGE, GRAY = (palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.SKY, palette.ORANGE, palette.GRAY)


def series_figure(t: np.ndarray, series: dict[str, np.ndarray], title: str, ylabel: str = "value", logy: bool = False) -> go.Figure:
    fig = go.Figure()
    for k, (name, y) in enumerate(series.items()):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color=colour, dash=dash, width=2.5), name=name))
    fig.update_xaxes(title_text="t")
    fig.update_yaxes(title_text=ylabel, type="log" if logy else "linear")
    fig.update_layout(title=title, height=400, legend=dict(orientation="h", y=-0.25))
    return fig


def conservation_figure(t: np.ndarray, charges: dict[str, np.ndarray], title: str = "Conserved quantities along the numerical trajectory (relative change)") -> go.Figure:
    series = {}
    for name, v in charges.items():
        scale = max(float(np.abs(v).max()), 1e-300)
        series[name] = np.maximum(np.abs(v - v[0]) / scale, 1e-18)
    return series_figure(t, series, title, "|Q(t) − Q(0)| / max|Q|", logy=True)


def path_figure(x: np.ndarray, y: np.ndarray, title: str, xlabel: str = "x", ylabel: str = "y") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=BLUE, width=2.5), name="path"))
    fig.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers", marker=dict(color=GREEN, size=11), name="start"))
    fig.add_trace(go.Scatter(x=[x[-1]], y=[y[-1]], mode="markers", marker=dict(color=VERMILLION, size=11, symbol="diamond"), name="end"))
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text=ylabel)
    fig.update_layout(title=title, height=420, legend=dict(orientation="h", y=-0.2))
    return fig


def action_figure(eps: np.ndarray, s_true: np.ndarray, s_line: np.ndarray) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("S(ε) − S(0), true path", "S(ε) − S(0), straight line (not a solution)"))
    fig.add_trace(go.Scatter(x=eps, y=s_true - s_true[2], mode="lines+markers", line=dict(color=BLUE, width=2.5), name="true path"), row=1, col=1)
    fig.add_trace(go.Scatter(x=eps, y=s_line - s_line[2], mode="lines+markers", line=dict(color=VERMILLION, width=2.5), name="line"), row=1, col=2)
    fig.update_xaxes(title_text="ε")
    fig.update_yaxes(title_text="ΔS")
    fig.update_layout(height=380, showlegend=False)
    return fig


def modes_figure(shapes: np.ndarray, omega2: np.ndarray, names: Sequence[str]) -> go.Figure:
    n = shapes.shape[1]
    cols = min(n, 4)
    rows = math.ceil(n / cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"ω = {math.sqrt(abs(w)):.4g}" + (" (unstable)" if w < -1e-12 else "") for w in omega2])
    for j in range(n):
        v = shapes[:, j] / max(float(np.abs(shapes[:, j]).max()), 1e-300)
        fig.add_trace(go.Bar(x=list(names), y=v, marker_color=[BLUE if x >= 0 else VERMILLION for x in v], showlegend=False), row=j // cols + 1, col=j % cols + 1)
    fig.update_yaxes(range=[-1.15, 1.15])
    fig.update_layout(height=260 * rows + 60, title="Normal modes (mode shapes, scaled to unit amplitude)")
    return fig


def spectrum_figure(omega2: np.ndarray, closed: np.ndarray | None = None) -> go.Figure:
    fig = go.Figure()
    w = np.sqrt(np.abs(omega2))
    fig.add_trace(go.Scatter(x=np.arange(1, len(w) + 1), y=w, mode="markers", marker=dict(color=BLUE, size=10), name="from K v = ω² M v"))
    if closed is not None:
        fig.add_trace(go.Scatter(x=np.arange(1, len(closed) + 1), y=closed, mode="lines", line=dict(color=VERMILLION, dash="dash", width=2), name="closed form"))
    fig.update_xaxes(title_text="mode number")
    fig.update_yaxes(title_text="ω")
    fig.update_layout(title="Frequencies", height=360, legend=dict(orientation="h", y=-0.25))
    return fig


def rotation_figure(t: np.ndarray, w: np.ndarray, l_space: np.ndarray, energy: np.ndarray) -> go.Figure:
    fig = make_subplots(rows=1, cols=3, subplot_titles=("ω in the body frame", "L in the space frame (constant)", "kinetic energy"))
    for k, name in enumerate(("ω₁", "ω₂", "ω₃")):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=t, y=w[:, k], mode="lines", line=dict(color=colour, dash=dash, width=2.2), name=name), row=1, col=1)
    for k, name in enumerate(("L_x", "L_y", "L_z")):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=t, y=l_space[:, k], mode="lines", line=dict(color=colour, dash=dash, width=2.2), name=name), row=1, col=2)
    fig.add_trace(go.Scatter(x=t, y=energy, mode="lines", line=dict(color=BLUE, width=2.2), name="T"), row=1, col=3)
    fig.update_xaxes(title_text="t")
    fig.update_layout(height=380, legend=dict(orientation="h", y=-0.25))
    return fig


def polhode_figure(w: np.ndarray, inertia: np.ndarray) -> go.Figure:
    """The tip of ω in the body frame (the polhode), on the ellipsoid of constant energy, seen along the axis of largest moment."""
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=w[:, 0], y=w[:, 1], z=w[:, 2], mode="lines", line=dict(color=BLUE, width=4), name="polhode"))
    fig.update_layout(title="Polhode: the path of ω in the body frame", height=480, scene=dict(xaxis_title="ω₁", yaxis_title="ω₂", zaxis_title="ω₃"))
    return fig


def inertia_figure(i_tensor: np.ndarray) -> go.Figure:
    """The inertia ellipsoid (semi-axes 1/√Iₖ along the principal axes) with the principal axes drawn."""
    w, v = np.linalg.eigh(0.5 * (i_tensor + i_tensor.T))
    if float(w.min()) <= 1e-12 * max(float(w.max()), 1e-300):
        raise ValueError("a zero principal moment: the inertia ellipsoid is not bounded")
    u, s = np.meshgrid(np.linspace(0, 2 * math.pi, 40), np.linspace(0, math.pi, 20))
    pts = np.stack([np.cos(u) * np.sin(s) / np.sqrt(w[0]), np.sin(u) * np.sin(s) / np.sqrt(w[1]), np.cos(s) / np.sqrt(w[2])], axis=-1) @ v.T
    fig = go.Figure(go.Surface(x=pts[..., 0], y=pts[..., 1], z=pts[..., 2], opacity=0.55, colorscale=palette.SEQUENTIAL, showscale=False))
    for k in range(3):
        a = v[:, k] / math.sqrt(w[k]) * 1.25
        fig.add_trace(go.Scatter3d(x=[-a[0], a[0]], y=[-a[1], a[1]], z=[-a[2], a[2]], mode="lines", line=dict(color=VERMILLION if k == 0 else (GREEN if k == 1 else PURPLE), width=6), name=f"axis {k + 1} (I = {w[k]:.4g})"))
    fig.update_layout(title="Inertia ellipsoid and principal axes", height=480, scene=dict(aspectmode="data"), legend=dict(orientation="h", y=-0.1))
    return fig


def force_figure(t: np.ndarray, forces: dict[str, np.ndarray]) -> go.Figure:
    return series_figure(t, forces, "Constraint force", "force")
