"""
Electromagnetism figures -- Streamlit-free Plotly (drawn through ui/a11y.show_figure; colours only from modules/palette.py).

  field_map_figure        a slice through a field: log|F| as colour, in-plane field lines, optional equipotentials, sources marked;
  streamlines             in-plane field lines by RK4 on the grid (used by the maps);
  convergence_figure      an error against a parameter on log axes with reference slopes (multipole truncation, grid refinement, dipole pair);
  boundary_figure         the 2-D potential with equipotentials, field lines and the electrodes outlined;
  charge_density_figure   a surface charge density along a line (the induced charge on a conductor);
  fdtd_figure             the space-time map of E(z, t) and the energy bookkeeping (stored, source work, heat);
  pulses_figure           the incident, reflected and transmitted pulses of an interface experiment;
  pattern_figure          a radiation pattern on a polar plot, numerical flux against the closed form;
  trajectory_figure       a charged particle's path (Boris) in the plane of its motion;
  sphere_slice_figure     a potential in an (x, z) slice through a sphere.
"""
import math
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.interpolate import RegularGridInterpolator

from math_rep.modules import palette
from math_rep.modules.em_boundary import Solution2D

BLUE, VERMILLION, PURPLE, GREEN, SKY, ORANGE, GRAY = (palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.SKY, palette.ORANGE, palette.GRAY)


def streamlines(u: np.ndarray, v: np.ndarray, fu: np.ndarray, fv: np.ndarray, seeds: np.ndarray, step: float | None = None, max_steps: int = 500, both: bool = True) -> list[np.ndarray]:
    """Field lines of the in-plane vector (fu, fv) given on the grid (rows follow v, columns u): RK4 in arc length for every seed at once, each line ending where it
    leaves the grid or reaches a point where the field is undefined (a masked source)."""
    iu = RegularGridInterpolator((v, u), fu, bounds_error=False, fill_value=np.nan)
    iv = RegularGridInterpolator((v, u), fv, bounds_error=False, fill_value=np.nan)
    h = step or 0.01 * float(u[-1] - u[0])

    def direction(p: np.ndarray, sgn: float) -> np.ndarray:
        q = np.stack([p[:, 1], p[:, 0]], axis=1)
        a, b = iu(q), iv(q)
        n = np.hypot(a, b)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = sgn * np.stack([a, b], axis=1) / n[:, None]
        d[~((n > 0) & np.isfinite(n))] = np.nan
        return d

    seeds = np.atleast_2d(np.asarray(seeds, float))
    lines = []
    for sgn in ((1.0, -1.0) if both else (1.0,)):
        p = seeds.copy()
        alive = np.ones(len(p), bool)
        paths = [[p[k].copy()] for k in range(len(p))]
        for _ in range(max_steps):
            if not alive.any():
                break
            k1 = direction(p, sgn)
            k2 = direction(p + 0.5 * h * k1, sgn)
            k3 = direction(p + 0.5 * h * k2, sgn)
            k4 = direction(p + h * k3, sgn)
            new = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            ok = alive & np.all(np.isfinite(new), axis=1)
            for k in np.flatnonzero(ok):
                paths[k].append(new[k].copy())
            alive = ok
            p = np.where(ok[:, None], new, p)
        lines += [np.array(pt) for pt in paths if len(pt) > 2]
    return lines


def field_map_figure(u: np.ndarray, v: np.ndarray, fu: np.ndarray, fv: np.ndarray, potential: np.ndarray | None, title: str, axis_labels: tuple[str, str] = ("x (m)", "y (m)"),
                     markers: Sequence[tuple[float, float, float]] = (), unit: str = "V/m", seeds: np.ndarray | None = None, wires: Sequence[tuple[float, float, float]] = ()) -> go.Figure:
    """log10 |F| as colour (capped near singularities), in-plane field lines, optional equipotentials; markers are (u, v, charge) with the sign colouring, wires (u, v, ±1) the crossing of a current."""
    mag = np.hypot(fu, fv)
    finite = mag[np.isfinite(mag) & (mag > 0)]
    cap = float(np.percentile(finite, 98)) if finite.size else 1.0
    shown = np.log10(np.clip(mag, cap * 1e-6, cap))
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=u, y=v, z=shown, colorscale=palette.SEQUENTIAL, colorbar=dict(title=f"log₁₀|F| ({unit})"), hovertemplate="u = %{x:.3g}, v = %{y:.3g}, log|F| = %{z:.3g}<extra></extra>"))
    if potential is not None and np.all(np.isfinite(potential)):
        lo, hi = np.percentile(potential, [3, 97])
        if hi > lo:
            fig.add_trace(go.Contour(x=u, y=v, z=potential, contours=dict(start=lo, end=hi, size=(hi - lo) / 12, coloring="none", showlabels=False), line=dict(color=GRAY, width=1), showscale=False, name="equipotentials", hoverinfo="skip"))
    if seeds is None:
        sx, sy = np.meshgrid(np.linspace(u[0], u[-1], 8)[1:-1], np.linspace(v[0], v[-1], 8)[1:-1])
        seeds = np.stack([sx.ravel(), sy.ravel()], axis=1)
    for k, ln in enumerate(streamlines(u, v, fu, fv, seeds)):
        fig.add_trace(go.Scatter(x=ln[:, 0], y=ln[:, 1], mode="lines", line=dict(color="rgba(255,255,255,0.85)", width=1.2), showlegend=False, hoverinfo="skip"))
    for x, y, q in markers:
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", marker=dict(size=12, color=VERMILLION if q > 0 else BLUE, symbol="circle" if q > 0 else "diamond", line=dict(color="white", width=1.5)),
                                 name="positive charge" if q > 0 else "negative charge", legendgroup="+" if q > 0 else "-", showlegend=False, hovertemplate=f"q = {q:.3g} C<extra></extra>"))
    for x, y, s in wires:
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", marker=dict(size=11, color=PURPLE, symbol="circle-dot" if s > 0 else "x", line=dict(color="white", width=1.5)), showlegend=False,
                                 hovertemplate="current " + ("out of" if s > 0 else "into") + " the page<extra></extra>"))
    fig.update_xaxes(title_text=axis_labels[0], range=[float(u[0]), float(u[-1])])
    fig.update_yaxes(title_text=axis_labels[1], range=[float(v[0]), float(v[-1])], scaleanchor="x", scaleratio=1)
    fig.update_layout(title=title, height=520, showlegend=False)
    return fig


def convergence_figure(x: Sequence[float], series: dict[str, Sequence[float]], slopes: dict[str, float] | None = None, xlabel: str = "parameter", ylabel: str = "error", title: str = "Convergence") -> go.Figure:
    fig = go.Figure()
    xs = np.asarray(x, float)
    for k, (name, ys) in enumerate(series.items()):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=xs, y=np.maximum(np.asarray(ys, float), 1e-300), mode="lines+markers", line=dict(color=colour, dash=dash, width=2), marker=dict(size=7), name=name))
    for k, (name, s) in enumerate((slopes or {}).items()):
        ys0 = np.asarray(next(iter(series.values())), float)
        y_ref = float(ys0[np.argmax(ys0 > 0)] if np.any(ys0 > 0) else 1.0)
        fig.add_trace(go.Scatter(x=xs, y=y_ref * (xs / xs[0]) ** s, mode="lines", line=dict(color=GRAY, dash="dot", width=1.5), name=name))
    fig.update_xaxes(type="log", title_text=xlabel)
    fig.update_yaxes(type="log", title_text=ylabel)
    fig.update_layout(title=title, height=420, legend=dict(orientation="h", y=-0.3))
    return fig


def boundary_figure(sol: Solution2D, title: str = "Potential, equipotentials and field lines") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=sol.x, y=sol.y, z=sol.V, colorscale=palette.DIVERGING, zmid=0.0, colorbar=dict(title="V (volts)"), hovertemplate="x = %{x:.3g}, y = %{y:.3g}, V = %{z:.4g}<extra></extra>"))
    lo, hi = float(np.nanmin(sol.V)), float(np.nanmax(sol.V))
    if hi > lo:
        fig.add_trace(go.Contour(x=sol.x, y=sol.y, z=sol.V, contours=dict(start=lo, end=hi, size=(hi - lo) / 16, coloring="none"), line=dict(color=GRAY, width=1), showscale=False, hoverinfo="skip", name="equipotentials"))
    if np.any(sol.fixed):
        fig.add_trace(go.Contour(x=sol.x, y=sol.y, z=sol.fixed.astype(float), contours=dict(start=0.5, end=0.5, size=1, coloring="none"), line=dict(color=palette.INK, width=2.5), showscale=False, hoverinfo="skip", name="electrodes"))
    ey, ex = sol.Ey, sol.Ex
    sx, sy = np.meshgrid(np.linspace(sol.x[0], sol.x[-1], 12)[1:-1], np.linspace(sol.y[0], sol.y[-1], 12)[1:-1])
    for ln in streamlines(sol.x, sol.y, ex, ey, np.stack([sx.ravel(), sy.ravel()], axis=1), step=0.01 * float(sol.x[-1]), max_steps=400):
        fig.add_trace(go.Scatter(x=ln[:, 0], y=ln[:, 1], mode="lines", line=dict(color="rgba(30,30,30,0.55)", width=1), showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(title_text="x (m)", range=[float(sol.x[0]), float(sol.x[-1])])
    fig.update_yaxes(title_text="y (m)", range=[float(sol.y[0]), float(sol.y[-1])], scaleanchor="x", scaleratio=1)
    fig.update_layout(title=title, height=560, showlegend=False)
    return fig


def charge_density_figure(rho: np.ndarray, sigma: np.ndarray, exact: np.ndarray | None = None, title: str = "Induced surface charge density") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rho, y=sigma, mode="lines", line=dict(color=BLUE, width=3), name="from the image charges (σ = ε₀ E_n)"))
    if exact is not None:
        fig.add_trace(go.Scatter(x=rho, y=exact, mode="lines", line=dict(color=VERMILLION, width=2, dash="dash"), name="closed form"))
    fig.update_xaxes(title_text="distance along the conductor (m)")
    fig.update_yaxes(title_text="σ (C/m²)")
    fig.update_layout(title=title, height=380, legend=dict(orientation="h", y=-0.3))
    return fig


def fdtd_figure(z: np.ndarray, t: np.ndarray, e: np.ndarray, t_all: np.ndarray, energy: np.ndarray, work: np.ndarray, joule: np.ndarray, title: str = "Pulse in space and time, and where the energy went") -> go.Figure:
    fig = make_subplots(rows=2, cols=1, row_heights=[0.6, 0.4], vertical_spacing=0.16, subplot_titles=("E(z, t) (V/m)", "energy per unit area (J/m²)"))
    m = float(np.max(np.abs(e))) or 1.0
    fig.add_trace(go.Heatmap(x=z, y=t * 1e9, z=e, colorscale=palette.DIVERGING, zmid=0.0, zmin=-m, zmax=m, colorbar=dict(title="E (V/m)", len=0.55, y=0.8), hovertemplate="z = %{x:.3g} m, t = %{y:.3g} ns, E = %{z:.3g}<extra></extra>"), row=1, col=1)
    for k, (name, y) in enumerate((("stored in the field", energy), ("work done by the source", work), ("heat produced", joule))):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=t_all * 1e9, y=y, mode="lines", line=dict(color=colour, dash=dash, width=2), name=name), row=2, col=1)
    fig.add_trace(go.Scatter(x=t_all * 1e9, y=work - joule, mode="lines", line=dict(color=GRAY, dash="dot", width=1.5), name="work − heat (must equal the stored energy)"), row=2, col=1)
    fig.update_xaxes(title_text="z (m)", row=1, col=1)
    fig.update_yaxes(title_text="t (ns)", row=1, col=1)
    fig.update_xaxes(title_text="t (ns)", row=2, col=1)
    fig.update_layout(title=title, height=720, legend=dict(orientation="h", y=-0.12))
    return fig


def pulses_figure(t: np.ndarray, incident: np.ndarray, reflected: np.ndarray, transmitted: np.ndarray, title: str = "Incident, reflected and transmitted pulses") -> go.Figure:
    fig = go.Figure()
    for k, (name, y) in enumerate((("incident", incident), ("reflected", reflected), ("transmitted", transmitted))):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=t * 1e9, y=y, mode="lines", line=dict(color=colour, dash=dash, width=2), name=name))
    fig.update_xaxes(title_text="t (ns)")
    fig.update_yaxes(title_text="E at the monitor (V/m)")
    fig.update_layout(title=title, height=400, legend=dict(orientation="h", y=-0.25))
    return fig


def pattern_figure(theta: np.ndarray, numeric: np.ndarray, closed: np.ndarray | None = None, title: str = "Radiation pattern dP/dΩ") -> go.Figure:
    order = np.argsort(theta)
    fig = go.Figure()
    for sign in (1, -1):
        fig.add_trace(go.Scatterpolar(theta=np.degrees(sign * theta[order]), r=numeric[order], mode="markers", marker=dict(color=BLUE, size=6), name="Poynting flux of the exact fields", showlegend=sign == 1, legendgroup="n"))
        if closed is not None:
            fig.add_trace(go.Scatterpolar(theta=np.degrees(sign * theta[order]), r=closed[order], mode="lines", line=dict(color=VERMILLION, width=2, dash="dash"), name="closed form", showlegend=sign == 1, legendgroup="c"))
    fig.update_layout(title=title, height=460, polar=dict(angularaxis=dict(rotation=90, direction="clockwise")), legend=dict(orientation="h", y=-0.12))
    return fig


def trajectory_figure(r: np.ndarray, title: str = "Path of the particle", plane: tuple[int, int] = (0, 1)) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r[:, plane[0]], y=r[:, plane[1]], mode="lines", line=dict(color=BLUE, width=2), name="path"))
    fig.add_trace(go.Scatter(x=[r[0, plane[0]]], y=[r[0, plane[1]]], mode="markers", marker=dict(color=GREEN, size=11), name="start"))
    fig.add_trace(go.Scatter(x=[r[-1, plane[0]]], y=[r[-1, plane[1]]], mode="markers", marker=dict(color=VERMILLION, size=11, symbol="diamond"), name="end"))
    fig.update_xaxes(title_text="xyz"[plane[0]] + " (m)")
    fig.update_yaxes(title_text="xyz"[plane[1]] + " (m)", scaleanchor="x", scaleratio=1)
    fig.update_layout(title=title, height=440, legend=dict(orientation="h", y=-0.2))
    return fig


def sphere_slice_figure(x: np.ndarray, z: np.ndarray, v: np.ndarray, radius: float, title: str = "Potential in a plane through the centre") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=x, y=z, z=v, colorscale=palette.DIVERGING, zmid=0.0, colorbar=dict(title="V (volts)"), hovertemplate="x = %{x:.3g}, z = %{y:.3g}, V = %{z:.4g}<extra></extra>"))
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    if hi > lo:
        fig.add_trace(go.Contour(x=x, y=z, z=v, contours=dict(start=lo, end=hi, size=(hi - lo) / 16, coloring="none"), line=dict(color=GRAY, width=1), showscale=False, hoverinfo="skip"))
    th = np.linspace(0, 2 * math.pi, 200)
    fig.add_trace(go.Scatter(x=radius * np.cos(th), y=radius * np.sin(th), mode="lines", line=dict(color=palette.INK, width=2.5), showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(title_text="x (m)")
    fig.update_yaxes(title_text="z (m)", scaleanchor="x", scaleratio=1)
    fig.update_layout(title=title, height=520, showlegend=False)
    return fig
