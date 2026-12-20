"""
Quantum-information figures -- Streamlit-free Plotly (drawn through ui/a11y.show_figure; colours only from modules/palette.py).
Density matrices and Liouvillian spectra reuse the matrix workbench's `heatmap_figure` (complex entries: magnitude and phase) and
`eigenplane_figure`.

  bloch_figure            the Bloch ball: a state, a trajectory, and (for a channel) the image of the unit sphere as an ellipsoid;
  populations_figure      the diagonal of ρ(t);
  observables_figure      purity, entropy and chosen expectation values against time;
  schmidt_figure          the Schmidt spectrum (pure states) or eigenvalues of the reduced state;
  entanglement_scan_figure  concurrence, negativity, CHSH/2√2 and entropy against a parameter (e.g. the Werner mixing p).
"""
import math
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from math_rep.modules import palette

BLUE, VERMILLION, PURPLE, GREEN, SKY, ORANGE, GRAY = (palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.SKY, palette.ORANGE, palette.GRAY)


def _sphere(fig: go.Figure) -> None:
    u, v = np.mgrid[0:2 * np.pi:50j, 0:np.pi:25j]
    fig.add_trace(go.Surface(x=np.cos(u) * np.sin(v), y=np.sin(u) * np.sin(v), z=np.cos(v), opacity=0.12, showscale=False, hoverinfo="skip",
                             colorscale=[[0, "rgba(138,143,152,0.5)"], [1, "rgba(138,143,152,0.5)"]]))
    t = np.linspace(0, 2 * np.pi, 100)
    for xs, ys, zs, nm in ((np.cos(t), np.sin(t), 0 * t, "equator"), (0 * t, np.cos(t), np.sin(t), "meridian"), (np.cos(t), 0 * t, np.sin(t), "meridian 2")):
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=GRAY, width=2), name=nm, showlegend=False, hoverinfo="skip"))
    for label, (a, b, c) in {"|0⟩": (0, 0, 1), "|1⟩": (0, 0, -1), "|+⟩": (1, 0, 0), "|−⟩": (-1, 0, 0), "|+i⟩": (0, 1, 0), "|−i⟩": (0, -1, 0)}.items():
        fig.add_trace(go.Scatter3d(x=[1.15 * a], y=[1.15 * b], z=[1.15 * c], mode="text", text=[label], showlegend=False, hoverinfo="skip", textfont=dict(size=13)))


def bloch_figure(trajectory: np.ndarray | None = None, states: Sequence[np.ndarray] = (), channel: tuple[np.ndarray, np.ndarray] | None = None, title: str = "Bloch ball") -> go.Figure:
    """`trajectory` (steps, 3) is drawn as a path; `states` as points; `channel` = (T, t) draws the image of the unit sphere r → T r + t."""
    fig = go.Figure()
    _sphere(fig)
    if channel is not None:
        t_mat, t_vec = channel
        u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
        pts = np.array([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
        img = np.tensordot(t_mat, pts, axes=(1, 0)) + t_vec.reshape(3, 1, 1)
        fig.add_trace(go.Surface(x=img[0], y=img[1], z=img[2], opacity=0.55, showscale=False, hoverinfo="skip",
                                 colorscale=[[0, "rgba(204,121,167,0.9)"], [1, "rgba(204,121,167,0.9)"]], name="image of the Bloch sphere"))
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", marker=dict(size=8, color=PURPLE, symbol="circle"), name="image of the unit sphere (the channel's output states)"))
        fig.add_trace(go.Scatter3d(x=[float(t_vec[0])], y=[float(t_vec[1])], z=[float(t_vec[2])], mode="markers", marker=dict(size=6, color=VERMILLION), name="image of the maximally mixed state"))
    if trajectory is not None and len(trajectory):
        tr = np.asarray(trajectory)
        fig.add_trace(go.Scatter3d(x=tr[:, 0], y=tr[:, 1], z=tr[:, 2], mode="lines", line=dict(color=BLUE, width=6), name="trajectory", hovertemplate="(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>"))
        fig.add_trace(go.Scatter3d(x=[tr[0, 0]], y=[tr[0, 1]], z=[tr[0, 2]], mode="markers", marker=dict(size=7, color=GREEN), name="start"))
        fig.add_trace(go.Scatter3d(x=[tr[-1, 0]], y=[tr[-1, 1]], z=[tr[-1, 2]], mode="markers", marker=dict(size=7, color=VERMILLION), name="end"))
    for k, s in enumerate(states):
        fig.add_trace(go.Scatter3d(x=[s[0]], y=[s[1]], z=[s[2]], mode="markers", marker=dict(size=7, color=palette.line_style(k)[0]), name=f"state {k + 1}"))
    fig.update_layout(title=title, height=560, scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="cube", xaxis=dict(range=[-1.3, 1.3]), yaxis=dict(range=[-1.3, 1.3]), zaxis=dict(range=[-1.3, 1.3])),
                      legend=dict(orientation="h", y=-0.05))
    return fig


def populations_figure(times: np.ndarray, pops: np.ndarray, labels: Sequence[str] | None = None, title: str = "Populations ρ_ii(t)") -> go.Figure:
    fig = go.Figure()
    n = pops.shape[1]
    for i in range(min(n, 12)):
        colour, dash = palette.line_style(i)
        fig.add_trace(go.Scatter(x=times, y=pops[:, i], mode="lines", line=dict(color=colour, dash=dash, width=2.4), name=(labels[i] if labels else f"|{i}⟩"),
                                 hovertemplate="t = %{x:.4g}, p = %{y:.5f}<extra></extra>"))
    fig.update_xaxes(title_text="time")
    fig.update_yaxes(title_text="probability", range=[-0.02, 1.02])
    fig.update_layout(title=title if n <= 12 else f"{title} (first 12 of {n})", height=380, legend=dict(orientation="h", y=-0.25))
    return fig


def observables_figure(times: np.ndarray, purity: np.ndarray, entropy: np.ndarray, expectations: dict[str, np.ndarray] | None = None, title: str = "Purity, entropy and expectation values") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=times, y=purity, mode="lines", line=dict(color=BLUE, width=2.6), name="purity Tr ρ²", hovertemplate="t = %{x:.4g}: %{y:.5f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=times, y=entropy, mode="lines", line=dict(color=VERMILLION, width=2.6, dash="dash"), name="entropy S (bits)", hovertemplate="t = %{x:.4g}: %{y:.5f}<extra></extra>"))
    for k, (name, y) in enumerate((expectations or {}).items(), start=2):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=times, y=y, mode="lines", line=dict(color=colour, dash=dash, width=2.2), name=f"⟨{name}⟩", hovertemplate=f"⟨{name}⟩ = %{{y:.5f}} at t = %{{x:.4g}}<extra></extra>"))
    fig.update_xaxes(title_text="time")
    fig.update_yaxes(title_text="value")
    fig.update_layout(title=title, height=380, legend=dict(orientation="h", y=-0.25))
    return fig


def schmidt_figure(values: Sequence[float] | np.ndarray, title: str = "Schmidt spectrum λᵢ = sᵢ² (probabilities of the Schmidt pairs)") -> go.Figure:
    v = np.asarray(values, dtype=float)
    fig = go.Figure(go.Bar(x=[f"{i + 1}" for i in range(len(v))], y=v, marker_color=BLUE, hovertemplate="#%{x}: %{y:.6f}<extra></extra>"))
    fig.update_xaxes(title_text="Schmidt index")
    fig.update_yaxes(title_text="weight", range=[0, 1.02])
    fig.update_layout(title=title, height=320)
    return fig


def entanglement_scan_figure(x: np.ndarray, concurrence: np.ndarray, negativity: np.ndarray, chsh: np.ndarray, xlabel: str = "p", title: str = "Entanglement measures along the family") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=concurrence, mode="lines", line=dict(color=BLUE, width=2.6), name="concurrence C", hovertemplate="C = %{y:.4f} at %{x:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=negativity, mode="lines", line=dict(color=VERMILLION, width=2.6, dash="dash"), name="negativity N", hovertemplate="N = %{y:.4f} at %{x:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=chsh / (2 * math.sqrt(2)), mode="lines", line=dict(color=GREEN, width=2.6, dash="dot"), name="CHSH max / 2√2", hovertemplate="%{y:.4f} at %{x:.3f}<extra></extra>"))
    fig.add_hline(y=1 / math.sqrt(2), line=dict(color=GRAY, width=1, dash="dot"))
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text="value", range=[-0.02, 1.05])
    fig.update_layout(title=title + " (dotted: CHSH classical bound 2 ⇒ 1/√2)", height=400, legend=dict(orientation="h", y=-0.25))
    return fig
