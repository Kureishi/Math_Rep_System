"""Fluids figures -- Streamlit-free Plotly, colours only from modules/palette.py."""
import numpy as np
import plotly.graph_objects as go

from math_rep.modules import palette

BLUE, VERMILLION, PURPLE, GREEN, GRAY = palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.GRAY


def lines_figure(x: np.ndarray, series: dict[str, np.ndarray], xlabel: str, ylabel: str, title: str, markers: dict[str, tuple[float, float]] | None = None) -> go.Figure:
    fig = go.Figure()
    for k, (name, y) in enumerate(series.items()):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=colour, dash=dash, width=2.5), name=name))
    for name, (mx, my) in (markers or {}).items():
        fig.add_trace(go.Scatter(x=[mx], y=[my], mode="markers", marker=dict(size=10, color=VERMILLION), name=name))
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text=ylabel)
    fig.update_layout(title=title, height=400, legend=dict(orientation="h", y=-0.25))
    return fig


def profile_figure(s: np.ndarray, series: dict[str, np.ndarray], slabel: str, title: str) -> go.Figure:
    """Velocity profile with the coordinate on the vertical axis, as a profile is usually drawn."""
    fig = go.Figure()
    for k, (name, u) in enumerate(series.items()):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=u, y=s, mode="lines", line=dict(color=colour, dash=dash, width=3), name=name))
    fig.update_xaxes(title_text="velocity")
    fig.update_yaxes(title_text=slabel)
    fig.update_layout(title=title, height=420, legend=dict(orientation="h", y=-0.25))
    return fig


def streamlines_figure(grid: dict[str, np.ndarray], title: str, body_radius: float | None = None, n_lines: int = 31) -> go.Figure:
    """Streamlines as level sets of ψ, with the speed as a faint background."""
    x, y, psi = grid["x"], grid["y"], grid["psi"]
    speed = np.hypot(grid["u"], grid["v"])
    speed = np.where(np.isfinite(speed), np.minimum(speed, np.nanpercentile(speed, 97)), np.nan)
    p = np.where(np.isfinite(psi), psi, np.nan)
    lo, hi = np.nanpercentile(p, 3), np.nanpercentile(p, 97)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=x, y=y, z=speed, colorscale="Greys", opacity=0.35, showscale=False, hoverinfo="skip"))
    fig.add_trace(go.Contour(x=x, y=y, z=p, contours=dict(start=lo, end=hi, size=(hi - lo) / n_lines, coloring="none"), line=dict(color=BLUE, width=1.6), showscale=False, name="streamlines", hoverinfo="skip"))
    if body_radius:
        th = np.linspace(0, 2 * np.pi, 200)
        fig.add_trace(go.Scatter(x=body_radius * np.cos(th), y=body_radius * np.sin(th), mode="lines", fill="toself", line=dict(color=VERMILLION, width=2), fillcolor="rgba(120,120,120,0.6)", name="body"))
    fig.update_xaxes(title_text="x", range=[x[0], x[-1]])
    fig.update_yaxes(title_text="y", range=[y[0], y[-1]], scaleanchor="x")
    fig.update_layout(title=title, height=520, showlegend=False)
    return fig


def cp_figure(theta: np.ndarray, cp: np.ndarray, gamma: float) -> go.Figure:
    fig = lines_figure(np.degrees(theta), {"C_p = 1 − (q/U)²": cp}, "θ (degrees)", "pressure coefficient", f"Surface pressure coefficient on the cylinder, Γ = {gamma:g}")
    return fig


def bl_profiles_figure(fam: dict[float, object]) -> go.Figure:
    fig = go.Figure()
    for k, (beta, res) in enumerate(fam.items()):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=res.fp, y=res.eta, mode="lines", line=dict(color=colour, dash=dash, width=3), name=f"β = {beta:g}"))        # type: ignore[attr-defined]
    fig.update_xaxes(title_text="u/U_e = f′(η)", range=[0, 1.02])
    fig.update_yaxes(title_text="η", range=[0, 8])
    fig.update_layout(title="Falkner–Skan velocity profiles: favourable gradients fill the profile, adverse ones drain it", height=440, legend=dict(orientation="h", y=-0.25))
    return fig


def kdv_snapshots_figure(x: np.ndarray, t: np.ndarray, u: np.ndarray, picks: list[int]) -> go.Figure:
    fig = go.Figure()
    for k, i in enumerate(picks):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=x, y=u[i], mode="lines", line=dict(color=colour, dash=dash, width=2.5), name=f"t = {t[i]:.3g}"))
    fig.update_xaxes(title_text="x")
    fig.update_yaxes(title_text="u")
    fig.update_layout(title="KdV snapshots", height=420, legend=dict(orientation="h", y=-0.25))
    return fig


def kdv_heatmap_figure(x: np.ndarray, t: np.ndarray, u: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Heatmap(x=x, y=t, z=u, colorscale="Viridis", colorbar=dict(title="u")))
    fig.update_xaxes(title_text="x")
    fig.update_yaxes(title_text="t")
    fig.update_layout(title="Space–time: the straight ridges are solitons (steeper = faster); at a collision they bend and pass through each other", height=460)
    return fig


def dam_break_figure(d: object) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.x, y=d.h_exact, mode="lines", line=dict(color=BLUE, width=3), name="exact (Stoker)"))                            # type: ignore[attr-defined]
    fig.add_trace(go.Scatter(x=d.x, y=d.h_num, mode="lines", line=dict(color=VERMILLION, width=2, dash="dash"), name="finite volume (HLL)"))        # type: ignore[attr-defined]
    fig.update_xaxes(title_text="x")
    fig.update_yaxes(title_text="depth h")
    fig.update_layout(title="Dam break: rarefaction fan, plateau and shock", height=420, legend=dict(orientation="h", y=-0.25))
    return fig
