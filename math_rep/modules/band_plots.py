"""Band-structure figures -- Streamlit-free Plotly, colours only from modules/palette.py."""
import math
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from math_rep.modules import palette

BLUE, VERMILLION, PURPLE, GREEN, SKY, ORANGE, GRAY = (palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.SKY, palette.ORANGE, palette.GRAY)


def bands_figure(dist: np.ndarray, energies: np.ndarray, ticks: Sequence[tuple[float, str]], title: str = "Band structure", fermi: float | None = None, gap: tuple[float, float] | None = None) -> go.Figure:
    fig = go.Figure()
    for n in range(energies.shape[1]):
        colour, dash = palette.line_style(n)
        fig.add_trace(go.Scatter(x=dist, y=energies[:, n], mode="lines", line=dict(color=colour, dash=dash, width=2.5), name=f"band {n + 1}", hovertemplate="E = %{y:.4f}<extra>band " + str(n + 1) + "</extra>"))
    if gap is not None and gap[1] > gap[0]:
        fig.add_hrect(y0=gap[0], y1=gap[1], fillcolor="rgba(120,120,120,0.15)", line_width=0, annotation_text="gap", annotation_position="top left")
    if fermi is not None:
        fig.add_hline(y=fermi, line=dict(color=GRAY, dash="dot", width=1.5))
    for x, _ in ticks:
        fig.add_vline(x=x, line=dict(color=GRAY, width=0.8))
    fig.update_xaxes(tickmode="array", tickvals=[x for x, _ in ticks], ticktext=[t for _, t in ticks], title_text="wave vector")
    fig.update_yaxes(title_text="energy")
    fig.update_layout(title=title, height=460, legend=dict(orientation="h", y=-0.2))
    return fig


def dos_figure(energy: np.ndarray, g: np.ndarray, exact: np.ndarray | None = None, title: str = "Density of states") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=energy, y=g, mode="lines", line=dict(color=BLUE, width=2.5), name="numerical (Gaussian-smoothed histogram)"))
    if exact is not None:
        fig.add_trace(go.Scatter(x=energy, y=exact, mode="lines", line=dict(color=VERMILLION, dash="dash", width=2), name="closed form"))
        top = float(np.nanpercentile(exact[exact > 0], 98)) if np.any(exact > 0) else None
        if top:
            fig.update_yaxes(range=[0, 2.2 * top])
    fig.update_xaxes(title_text="energy")
    fig.update_yaxes(title_text="states per energy per cell")
    fig.update_layout(title=title, height=380, legend=dict(orientation="h", y=-0.25))
    return fig


def curvature_figure(curv: np.ndarray, title: str = "Berry curvature of the occupied bands") -> go.Figure:
    n = curv.shape[0]
    f = np.arange(n) / n
    fig = go.Figure(go.Heatmap(x=f, y=f, z=curv.T, colorscale=palette.DIVERGING, zmid=0.0, colorbar=dict(title="Ω"), hovertemplate="f₁ = %{x:.3f}, f₂ = %{y:.3f}, Ω = %{z:.3g}<extra></extra>"))
    fig.update_xaxes(title_text="k₁ (fraction of b₁)")
    fig.update_yaxes(title_text="k₂ (fraction of b₂)", scaleanchor="x", scaleratio=1)
    fig.update_layout(title=title, height=460)
    return fig


def scan_figure(values: np.ndarray, chern: np.ndarray, gap: np.ndarray, xlabel: str, expected: Sequence[float] = ()) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, subplot_titles=("Chern number", "direct gap"))
    fig.add_trace(go.Scatter(x=values, y=chern, mode="lines+markers", line=dict(color=BLUE, width=2.5), marker=dict(size=6), name="C"), row=1, col=1)
    fig.add_trace(go.Scatter(x=values, y=gap, mode="lines+markers", line=dict(color=VERMILLION, width=2.5), marker=dict(size=6), name="gap"), row=2, col=1)
    for x in expected:
        fig.add_vline(x=x, line=dict(color=GRAY, dash="dot", width=1.2))
    fig.update_xaxes(title_text=xlabel, row=2, col=1)
    fig.update_layout(height=520, showlegend=False)
    return fig


def ribbon_figure(kappa: np.ndarray, bands: np.ndarray, bottom: np.ndarray, top: np.ndarray, fermi: float, title: str = "Ribbon spectrum: bottom-edge states (vermilion), top-edge states (blue), bulk (grey)") -> go.Figure:
    fig = go.Figure()
    n = bands.shape[1]
    for b in range(n):
        wb, wt = bottom[:, b], top[:, b]
        colour = np.where(wb > 0.5, 1, np.where(wt > 0.5, 2, 0))
        for code, col in ((0, "rgba(130,130,130,0.45)"), (1, VERMILLION), (2, BLUE)):
            y = np.where(colour == code, bands[:, b], np.nan)
            if np.isnan(y).all():
                continue
            fig.add_trace(go.Scatter(x=kappa, y=y, mode="lines", line=dict(color=col, width=2.2 if code else 1), showlegend=False, hoverinfo="skip"))
    fig.add_hline(y=fermi, line=dict(color=GRAY, dash="dot", width=1.5))
    fig.update_xaxes(title_text="κ (fraction of 2π along the ribbon)")
    fig.update_yaxes(title_text="energy")
    fig.update_layout(title=title, height=460)
    return fig


def chain_spectrum_figure(energies: np.ndarray, window: tuple[float, float], loc: np.ndarray | None = None, title: str = "Spectrum of an open chain") -> go.Figure:
    fig = go.Figure()
    inside = (energies > window[0] + 1e-6) & (energies < window[1] - 1e-6)
    fig.add_trace(go.Scatter(x=np.flatnonzero(~inside), y=energies[~inside], mode="markers", marker=dict(color=GRAY, size=6), name="bulk states"))
    if inside.any():
        fig.add_trace(go.Scatter(x=np.flatnonzero(inside), y=energies[inside], mode="markers", marker=dict(color=VERMILLION, size=10, symbol="diamond"), name="states in the gap"))
    fig.add_hrect(y0=window[0], y1=window[1], fillcolor="rgba(120,120,120,0.12)", line_width=0)
    fig.update_xaxes(title_text="state number")
    fig.update_yaxes(title_text="energy")
    fig.update_layout(title=title, height=400, legend=dict(orientation="h", y=-0.25))
    return fig


def winding_figure(z: np.ndarray, title: str = "H₀₁(k) in the complex plane (the winding number counts the turns about the origin)") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=z.real, y=z.imag, mode="lines", line=dict(color=BLUE, width=3), name="H₀₁(k)"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(color=VERMILLION, size=12, symbol="x"), name="origin"))
    fig.update_xaxes(title_text="Re H₀₁")
    fig.update_yaxes(title_text="Im H₀₁", scaleanchor="x", scaleratio=1)
    fig.update_layout(title=title, height=380, legend=dict(orientation="h", y=-0.25))
    return fig


def kp_figure(e: np.ndarray, f: np.ndarray, edges: Sequence[tuple[float, float]], title: str = "Kronig–Penney: cos(ka) = f(E)") -> go.Figure:
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], subplot_titles=("f(E) and the allowed bands |f| ≤ 1", "E(k)"))
    fig.add_trace(go.Scatter(x=e, y=np.clip(f, -4, 4), mode="lines", line=dict(color=BLUE, width=2.5), name="f(E)"), row=1, col=1)
    for lo, hi in edges:
        fig.add_vrect(x0=lo, x1=hi, fillcolor="rgba(0,158,115,0.18)", line_width=0, row=1, col=1)
    for y in (-1.0, 1.0):
        fig.add_hline(y=y, line=dict(color=GRAY, dash="dot", width=1.2), row=1, col=1)
    fig.update_xaxes(title_text="energy", row=1, col=1)
    fig.update_yaxes(title_text="cos ka", range=[-3, 3], row=1, col=1)
    fig.update_layout(title=title, height=440, showlegend=False)
    return fig


def kp_dispersion_figure(curves: Sequence[tuple[np.ndarray, np.ndarray]], a: float, plane_waves: tuple[np.ndarray, np.ndarray] | None = None, title: str = "E(k) in the reduced zone") -> go.Figure:
    fig = go.Figure()
    for n, (k, e) in enumerate(curves):
        colour, dash = palette.line_style(n)
        fig.add_trace(go.Scatter(x=np.concatenate([-k[::-1], k]) * a / math.pi, y=np.concatenate([e[::-1], e]), mode="lines", line=dict(color=colour, dash=dash, width=2.5), name=f"band {n + 1} (closed form)"))
    if plane_waves is not None:
        kk, ee = plane_waves
        for b in range(ee.shape[1]):
            fig.add_trace(go.Scatter(x=kk * a / math.pi, y=ee[:, b], mode="markers", marker=dict(color=VERMILLION, size=4), name="plane waves" if b == 0 else None, showlegend=b == 0))
    fig.update_xaxes(title_text="k a / π")
    fig.update_yaxes(title_text="energy")
    fig.update_layout(title=title, height=440, legend=dict(orientation="h", y=-0.2))
    return fig
