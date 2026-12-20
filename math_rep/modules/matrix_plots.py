"""
Matrix workbench, part 11: FIGURES -- Streamlit-free (Plotly, drawn through ui/a11y.show_figure so they follow the light/dark theme).

  heatmap_figure          a matrix as an annotated heat map (complex entries: magnitude and phase panels);
  sparsity_figure         the nonzero pattern;
  transform_2d_figure     what a 2 × 2 matrix DOES: the unit grid, square and circle before and after, the images of the basis
                          vectors (the columns of A), the real eigenvector lines and the singular axes;
  transform_3d_figure     the same for 3 × 3: the unit cube and sphere become a parallelepiped and an ellipsoid;
  eigenplane_figure       the eigenvalues in the complex plane with the Gershgorin discs that must contain them;
  phase_portrait_figure   trajectories of x' = A x for a 2 × 2 system, with the eigendirections and the direction of flow;
  series_figure           components of a solution against time;
  sweep_figure            eigenvalues against a parameter, with the stability changes marked;
  quadform_figure         level curves of a 2-variable quadratic form with its principal axes;
  surface_figure          a function of two variables with its critical points marked (minimum / maximum / saddle);
  modes_figure            the mode shapes of a vibrating system;
  scree_figure, scores_figure   PCA;
  array_cubes_figure      a 3-way array as coloured cubes (or a volume when it is large), slices_figure as a slider through the
                          depth slices;
  reduction_figure        row reduction as an animation, one frame per elementary row operation.

COLOUR. Only the colour-blind-safe palette of modules/palette.py (Okabe-Ito based) is used, plus its sequential and diverging
scales; nothing is drawn in pure black. Every figure is also described in text by palette.describe_figure.
"""
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import plotly.graph_objects as go
import sympy as sp
from plotly.subplots import make_subplots

from math_rep.modules import palette
from math_rep.modules.matrix_core import MatrixInputError, to_numpy

BLUE, VERMILLION, PURPLE, GREEN, SKY, ORANGE, GRAY = (palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.SKY, palette.ORANGE, palette.GRAY)
MAX_ANNOTATED = 144
MAX_CUBES = 1000


def _fmt(x: complex | float) -> str:
    if isinstance(x, complex) and abs(x.imag) > 1e-12:
        return f"{x.real:.3g}{x.imag:+.2g}i"
    v = float(np.real(x))
    if v == 0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-3:
        return f"{v:.2e}"
    return f"{v:.4g}"


def _array(m: Any) -> np.ndarray:
    if isinstance(m, np.ndarray):
        return m
    try:
        return to_numpy(m)
    except MatrixInputError:
        raise
    except (TypeError, ValueError) as exc:
        raise MatrixInputError(f"Cannot draw this matrix numerically ({exc}).") from None


# ------------------------------------------------------------------------------------------ heat maps

def heatmap_figure(m: Any, title: str = "", *, annotate: bool = True) -> go.Figure:
    a = _array(m)
    rows, cols = a.shape
    xs, ys = [str(j + 1) for j in range(cols)], [str(i + 1) for i in range(rows)]
    show_text = annotate and rows * cols <= MAX_ANNOTATED
    if np.iscomplexobj(a) and np.any(np.abs(a.imag) > 1e-12):
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Magnitude |z|", "Phase (radians)"), horizontal_spacing=0.24)
        mag, ph = np.abs(a), np.angle(a)
        fig.add_trace(go.Heatmap(z=mag, x=xs, y=ys, colorscale=palette.SEQUENTIAL, text=[[_fmt(abs(v)) for v in r] for r in a] if show_text else None,
                                 texttemplate="%{text}" if show_text else None, colorbar=dict(x=0.43, thickness=10)), row=1, col=1)
        fig.add_trace(go.Heatmap(z=ph, x=xs, y=ys, colorscale=palette.DIVERGING, zmid=0, zmin=-math.pi, zmax=math.pi,
                                 text=[[f"{np.angle(v):.2f}" for v in r] for r in a] if show_text else None, texttemplate="%{text}" if show_text else None,
                                 colorbar=dict(x=1.0, thickness=10)), row=1, col=2)
        for c in (1, 2):
            fig.update_yaxes(autorange="reversed", title_text="row" if c == 1 else None, row=1, col=c)
            fig.update_xaxes(title_text="column", row=1, col=c)
        fig.update_layout(title=title or "Complex matrix", height=max(320, 60 * rows + 160))
        return fig
    z = np.real(a)
    mixed = z.min() < 0 < z.max()
    fig = go.Figure(go.Heatmap(z=z, x=xs, y=ys, colorscale=palette.DIVERGING if mixed else palette.SEQUENTIAL, zmid=0 if mixed else None,
                               text=[[_fmt(v) for v in r] for r in z] if show_text else None, texttemplate="%{text}" if show_text else None,
                               hovertemplate="row %{y}, column %{x}: %{z:.6g}<extra></extra>", colorbar=dict(thickness=12)))
    fig.update_yaxes(autorange="reversed", title_text="row")
    fig.update_xaxes(title_text="column", side="top" if rows > 12 else "bottom")
    fig.update_layout(title=title or f"Matrix {rows} × {cols}", height=max(300, min(700, 48 * rows + 150)))
    return fig


def sparsity_figure(m: Any, title: str = "Nonzero pattern") -> go.Figure:
    a = _array(m)
    nz = (np.abs(a) > 1e-12).astype(float)
    fig = go.Figure(go.Heatmap(z=nz, x=[str(j + 1) for j in range(a.shape[1])], y=[str(i + 1) for i in range(a.shape[0])], showscale=False,
                               colorscale=[[0, "rgba(138,143,152,0.12)"], [1, BLUE]], xgap=1, ygap=1, hovertemplate="row %{y}, column %{x}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title_text="row", scaleanchor="x")
    fig.update_xaxes(title_text="column")
    fig.update_layout(title=f"{title} ({int(nz.sum())} of {nz.size} entries are nonzero)", height=max(300, min(560, 28 * a.shape[0] + 160)))
    return fig


def singular_figure(values: Sequence[float], title: str = "Singular values") -> go.Figure:
    s = np.asarray(values, dtype=float)
    fig = go.Figure(go.Bar(x=[f"σ{i + 1}" for i in range(len(s))], y=s, marker_color=BLUE, hovertemplate="%{x} = %{y:.6g}<extra></extra>"))
    positive = s[s > 0]
    if positive.size and positive.max() / positive.min() > 1e3:
        fig.update_yaxes(type="log")
    fig.update_yaxes(title_text="value")
    fig.update_layout(title=title, height=340)
    return fig


# ------------------------------------------------------------------------------------------ linear maps

def _real_eigen(a: np.ndarray) -> list[tuple[float, np.ndarray]]:
    w, v = np.linalg.eig(a)
    out = []
    for i in range(len(w)):
        if abs(w[i].imag) < 1e-10 and np.all(np.abs(v[:, i].imag) < 1e-10):
            vec = v[:, i].real
            nrm = np.linalg.norm(vec)
            if nrm > 0:
                out.append((float(w[i].real), vec / nrm))
    return out


def transform_2d_figure(m: Any, *, show_eigen: bool = True, show_svd: bool = True) -> go.Figure:
    a = _array(m)
    if a.shape != (2, 2) or np.iscomplexobj(a):
        raise MatrixInputError("The transformation picture needs a real 2 × 2 matrix.")
    fig = go.Figure()
    ks = np.arange(-2, 3)
    first = True
    for k in ks:                                              # original grid
        for p0, p1 in (((k, -2), (k, 2)), ((-2, k), (2, k))):
            fig.add_trace(go.Scatter(x=[p0[0], p1[0]], y=[p0[1], p1[1]], mode="lines", line=dict(color=GRAY, width=1), opacity=0.35, name="original grid",
                                     legendgroup="orig", showlegend=first, hoverinfo="skip"))
            first = False
    first = True
    for k in ks:                                              # transformed grid
        for p0, p1 in (((k, -2), (k, 2)), ((-2, k), (2, k))):
            q0, q1 = a @ np.array(p0, float), a @ np.array(p1, float)
            fig.add_trace(go.Scatter(x=[q0[0], q1[0]], y=[q0[1], q1[1]], mode="lines", line=dict(color=BLUE, width=1.4), opacity=0.55, name="image of the grid",
                                     legendgroup="img", showlegend=first, hoverinfo="skip"))
            first = False
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float).T
    fig.add_trace(go.Scatter(x=sq[0], y=sq[1], mode="lines", fill="toself", fillcolor="rgba(138,143,152,0.25)", line=dict(color=GRAY, width=2), name="unit square", hoverinfo="skip"))
    isq = a @ sq
    det = float(np.linalg.det(a))
    fig.add_trace(go.Scatter(x=isq[0], y=isq[1], mode="lines", fill="toself", fillcolor="rgba(0,114,178,0.22)", line=dict(color=BLUE, width=2.5),
                             name=f"image of the square (area × {abs(det):.4g}{', orientation flipped' if det < 0 else ''})", hoverinfo="skip"))
    th = np.linspace(0, 2 * np.pi, 200)
    circ = np.array([np.cos(th), np.sin(th)])
    fig.add_trace(go.Scatter(x=circ[0], y=circ[1], mode="lines", line=dict(color=GRAY, width=1.5, dash="dash"), name="unit circle", hoverinfo="skip"))
    ell = a @ circ
    fig.add_trace(go.Scatter(x=ell[0], y=ell[1], mode="lines", line=dict(color=VERMILLION, width=2.5), name="image of the circle (ellipse)", hoverinfo="skip"))
    for j, (col, nm) in enumerate(((PURPLE, "A e₁ (column 1)"), (GREEN, "A e₂ (column 2)"))):
        fig.add_trace(go.Scatter(x=[0, a[0, j]], y=[0, a[1, j]], mode="lines+markers", line=dict(color=col, width=3), marker=dict(size=[0, 9], symbol="arrow", angleref="previous"), name=nm,
                                 hovertemplate=f"column {j + 1}: ({a[0, j]:.4g}, {a[1, j]:.4g})<extra></extra>"))
    extent = float(max(2.2, np.max(np.abs(isq)) * 1.15, np.max(np.abs(ell)) * 1.1, np.max(np.abs(a)) * 1.2))
    if show_eigen:
        for lam, vec in _real_eigen(a):
            fig.add_trace(go.Scatter(x=[-extent * vec[0], extent * vec[0]], y=[-extent * vec[1], extent * vec[1]], mode="lines", line=dict(color=ORANGE, width=2, dash="dash"),
                                     name=f"eigenvector line (λ = {lam:.4g})", hoverinfo="name"))
    if show_svd:
        u, s, _ = np.linalg.svd(a)
        for i in range(2):
            fig.add_trace(go.Scatter(x=[-s[i] * u[0, i], s[i] * u[0, i]], y=[-s[i] * u[1, i], s[i] * u[1, i]], mode="lines+markers", line=dict(color=SKY, width=3, dash="dot"),
                                     marker=dict(size=6), name=f"singular axis σ{i + 1} = {s[i]:.4g}", hoverinfo="name"))
    fig.update_xaxes(range=[-extent, extent], zeroline=True, title_text="x")
    fig.update_yaxes(range=[-extent, extent], scaleanchor="x", scaleratio=1, zeroline=True, title_text="y")
    fig.update_layout(title=f"What the matrix does to the plane (det = {det:.4g})", height=560, legend=dict(orientation="h", y=-0.2, font=dict(size=11)))
    return fig


def _unit_cube_edges() -> list[tuple[np.ndarray, np.ndarray]]:
    pts = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    edges = []
    for p in pts:
        for q in pts:
            if np.sum(np.abs(p - q)) == 1 and tuple(p) < tuple(q):
                edges.append((p, q))
    return edges


def transform_3d_figure(m: Any, *, show_eigen: bool = True, show_svd: bool = True) -> go.Figure:
    a = _array(m)
    if a.shape != (3, 3) or np.iscomplexobj(a):
        raise MatrixInputError("The 3-D transformation picture needs a real 3 × 3 matrix.")
    fig = go.Figure()
    for k, (p, q) in enumerate(_unit_cube_edges()):
        fig.add_trace(go.Scatter3d(x=[p[0], q[0]], y=[p[1], q[1]], z=[p[2], q[2]], mode="lines", line=dict(color=GRAY, width=4), name="unit cube", legendgroup="cube", showlegend=k == 0, hoverinfo="skip"))
    for k, (p, q) in enumerate(_unit_cube_edges()):
        ip, iq = a @ p, a @ q
        fig.add_trace(go.Scatter3d(x=[ip[0], iq[0]], y=[ip[1], iq[1]], z=[ip[2], iq[2]], mode="lines", line=dict(color=BLUE, width=6), name="image of the cube (parallelepiped)",
                                   legendgroup="par", showlegend=k == 0, hoverinfo="skip"))
    u_, v_ = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    sphere = np.array([np.cos(u_) * np.sin(v_), np.sin(u_) * np.sin(v_), np.cos(v_)])
    ellipsoid = np.tensordot(a, sphere, axes=(1, 0))
    flat = [[0, "rgba(204,121,167,0.45)"], [1, "rgba(204,121,167,0.45)"]]
    fig.add_trace(go.Surface(x=ellipsoid[0], y=ellipsoid[1], z=ellipsoid[2], showscale=False, colorscale=flat, opacity=0.35, name="image of the unit sphere", hoverinfo="skip"))
    det = float(np.linalg.det(a))
    scale = float(max(1.0, np.max(np.abs(ellipsoid)), np.max(np.abs(a))))
    if show_eigen:
        for lam, vec in _real_eigen(a):
            fig.add_trace(go.Scatter3d(x=[-scale * vec[0], scale * vec[0]], y=[-scale * vec[1], scale * vec[1]], z=[-scale * vec[2], scale * vec[2]], mode="lines",
                                       line=dict(color=ORANGE, width=5, dash="dash"), name=f"eigenvector line (λ = {lam:.4g})", hoverinfo="name"))
    if show_svd:
        u, s, _ = np.linalg.svd(a)
        for i in range(3):
            fig.add_trace(go.Scatter3d(x=[-s[i] * u[0, i], s[i] * u[0, i]], y=[-s[i] * u[1, i], s[i] * u[1, i]], z=[-s[i] * u[2, i], s[i] * u[2, i]], mode="lines+markers",
                                       line=dict(color=SKY, width=6), marker=dict(size=3), name=f"singular axis σ{i + 1} = {s[i]:.4g}", hoverinfo="name"))
    fig.update_layout(title=f"What the matrix does to space (det = {det:.4g}: volume × {abs(det):.4g})", height=600, scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
                      legend=dict(orientation="h", y=-0.05, font=dict(size=11)))
    return fig


def eigenplane_figure(eigs: Sequence[complex] | np.ndarray, gershgorin: Sequence[tuple[complex, float]] | None = None, title: str = "Eigenvalues in the complex plane") -> go.Figure:
    w = np.asarray(eigs, dtype=complex)
    fig = go.Figure()
    reach = float(max(1.0, np.max(np.abs(w)) * 1.15)) if w.size else 1.0
    if gershgorin:
        for k, (c, r) in enumerate(gershgorin):
            fig.add_shape(type="circle", xref="x", yref="y", x0=c.real - r, x1=c.real + r, y0=c.imag - r, y1=c.imag + r, line=dict(color=SKY, width=1.5), fillcolor="rgba(74,155,200,0.10)")
            reach = max(reach, abs(c.real) + r * 1.05, abs(c.imag) + r * 1.05)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(symbol="circle-open", color=SKY, size=12), name="Gershgorin discs (each row's disc; the eigenvalues lie in their union)"))
    fig.add_trace(go.Scatter(x=w.real, y=w.imag, mode="markers", marker=dict(size=11, color=BLUE, line=dict(width=1, color="#FFFFFF")), name="eigenvalues",
                             hovertemplate="λ = %{x:.6g} %{y:+.6g}i<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=GRAY, width=1, dash="dot"))
    fig.add_hline(y=0, line=dict(color=GRAY, width=1, dash="dot"))
    fig.update_xaxes(range=[-reach, reach], title_text="Re λ")
    fig.update_yaxes(range=[-reach, reach], scaleanchor="x", scaleratio=1, title_text="Im λ")
    fig.update_layout(title=title, height=480, legend=dict(orientation="h", y=-0.22, font=dict(size=11)))
    return fig


# ------------------------------------------------------------------------------------------ ODE pictures

def phase_portrait_figure(m: Any, title: str = "Phase portrait of x′ = A x") -> go.Figure:
    a = _array(m)
    if a.shape != (2, 2) or np.iscomplexobj(a):
        raise MatrixInputError("A phase portrait needs a real 2 × 2 matrix.")
    from scipy.linalg import expm
    w = np.linalg.eigvals(a)
    rate = float(max(np.max(np.abs(w.real)), 0.25))
    horizon = float(min(12.0, max(1.5, 3.0 / rate)))
    box = 3.0
    fig = go.Figure()
    angles = np.linspace(0, 2 * np.pi, 13)[:-1]
    starts = [np.array([r * np.cos(t), r * np.sin(t)]) for r in (0.7, 1.6, 2.5) for t in angles + (0.0 if r != 1.6 else np.pi / 12)]
    for k, x0 in enumerate(starts):
        pts = []
        for direction in (1, -1):
            ts = np.linspace(0, direction * horizon, 120)
            path = np.array([expm(a * t) @ x0 for t in ts])
            keep = np.all(np.abs(path) <= box * 1.05, axis=1)
            stop = int(np.argmin(keep)) if not np.all(keep) else len(keep)
            path = path[:stop]
            pts.append(path if direction == 1 else path[::-1])
        full = np.vstack([pts[1][:-1], pts[0]]) if len(pts[1]) > 1 else pts[0]
        if len(full) < 2:
            continue
        sizes = np.zeros(len(full))
        sizes[min(len(full) - 1, int(0.75 * len(full)))] = 9
        fig.add_trace(go.Scatter(x=full[:, 0], y=full[:, 1], mode="lines+markers", line=dict(color=BLUE, width=1.4), opacity=0.8,
                                 marker=dict(size=sizes, symbol="arrow", angleref="previous", color=BLUE), name="trajectories", legendgroup="traj", showlegend=k == 0,
                                 hovertemplate="x = %{x:.3g}, y = %{y:.3g}<extra></extra>"))
    for lam, vec in _real_eigen(a):
        fig.add_trace(go.Scatter(x=[-box * vec[0], box * vec[0]], y=[-box * vec[1], box * vec[1]], mode="lines", line=dict(color=ORANGE, width=2.5, dash="dash"),
                                 name=f"eigendirection (λ = {lam:.4g}: {'grows' if lam > 0 else 'decays' if lam < 0 else 'fixed'})", hoverinfo="name"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=10, color=VERMILLION, symbol="x"), name="equilibrium (origin)"))
    fig.update_xaxes(range=[-box, box], title_text="x₁", zeroline=True)
    fig.update_yaxes(range=[-box, box], scaleanchor="x", scaleratio=1, title_text="x₂", zeroline=True)
    fig.update_layout(title=title, height=560, legend=dict(orientation="h", y=-0.2, font=dict(size=11)))
    return fig


def series_figure(t: np.ndarray, x: np.ndarray, names: Sequence[str] | None = None, title: str = "Solution components against time") -> go.Figure:
    x = np.atleast_2d(np.asarray(x))
    if x.shape[0] != len(t):
        x = x.T
    fig = go.Figure()
    n = x.shape[1]
    complex_part = np.iscomplexobj(x) and np.max(np.abs(x.imag)) > 1e-9
    for i in range(min(n, 12)):
        colour, dash = palette.line_style(i)
        fig.add_trace(go.Scatter(x=t, y=x[:, i].real, mode="lines", line=dict(color=colour, dash=dash, width=2.2), name=(names[i] if names else f"x{i + 1}"),
                                 hovertemplate="t = %{x:.4g}, value = %{y:.5g}<extra></extra>"))
    fig.update_xaxes(title_text="t")
    fig.update_yaxes(title_text="value" + (" (real part)" if complex_part else ""))
    fig.update_layout(title=title if n <= 12 else f"{title} (first 12 of {n})", height=400, legend=dict(orientation="h", y=-0.25))
    return fig


def sweep_figure(values: np.ndarray, eigs: np.ndarray, parameter: str, crossings: Sequence[tuple[float, complex, float]] = ()) -> go.Figure:
    n = eigs.shape[1]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16, subplot_titles=("Real parts of the eigenvalues", "Imaginary parts of the eigenvalues"))
    for i in range(min(n, 12)):
        colour, dash = palette.line_style(i)
        fig.add_trace(go.Scatter(x=values, y=eigs[:, i].real, mode="lines", line=dict(color=colour, dash=dash, width=2), name=f"λ{i + 1}", legendgroup=f"l{i}",
                                 hovertemplate=f"{parameter} = %{{x:.4g}}, Re = %{{y:.5g}}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=values, y=eigs[:, i].imag, mode="lines", line=dict(color=colour, dash=dash, width=2), name=f"λ{i + 1}", legendgroup=f"l{i}", showlegend=False,
                                 hovertemplate=f"{parameter} = %{{x:.4g}}, Im = %{{y:.5g}}<extra></extra>"), row=2, col=1)
    fig.add_hline(y=0, line=dict(color=GRAY, width=1.5, dash="dot"), row=1, col=1)
    for root, _, _ in crossings:
        fig.add_vline(x=root, line=dict(color=VERMILLION, width=1.5, dash="dash"))
    fig.update_xaxes(title_text=parameter, row=2, col=1)
    fig.update_yaxes(title_text="Re λ", row=1, col=1)
    fig.update_yaxes(title_text="Im λ", row=2, col=1)
    fig.update_layout(title="Eigenvalues as the parameter varies" + (f" (stability changes at {', '.join(f'{r:.4g}' for r, _, _ in crossings)})" if crossings else ""), height=620,
                      legend=dict(orientation="h", y=-0.14))
    return fig


# ------------------------------------------------------------------------------------------ scalar fields

def quadform_figure(m: Any, title: str = "Level curves of the quadratic form q(x) = xᵀSx") -> go.Figure:
    s = _array(m)
    if s.shape != (2, 2) or np.iscomplexobj(s):
        raise MatrixInputError("The level-curve picture needs a real 2 × 2 matrix.")
    s = (s + s.T) / 2
    w, v = np.linalg.eigh(s)
    reach = 3.0
    g = np.linspace(-reach, reach, 121)
    xx, yy = np.meshgrid(g, g)
    q = s[0, 0] * xx ** 2 + 2 * s[0, 1] * xx * yy + s[1, 1] * yy ** 2
    zmax = float(max(abs(q.min()), abs(q.max()), 1e-9))
    fig = go.Figure(go.Contour(x=g, y=g, z=q, colorscale=palette.DIVERGING, zmid=0, zmin=-zmax, zmax=zmax, ncontours=18, colorbar=dict(title="q", thickness=12),
                               hovertemplate="x = %{x:.3g}, y = %{y:.3g}, q = %{z:.4g}<extra></extra>"))
    for i in range(2):
        fig.add_trace(go.Scatter(x=[-reach * v[0, i], reach * v[0, i]], y=[-reach * v[1, i], reach * v[1, i]], mode="lines", line=dict(color=ORANGE if i == 0 else GREEN, width=2.5, dash="dash"),
                                 name=f"principal axis {i + 1} (λ = {w[i]:.4g})"))
    fig.update_xaxes(title_text="x₁", range=[-reach, reach])
    fig.update_yaxes(title_text="x₂", range=[-reach, reach], scaleanchor="x", scaleratio=1)
    fig.update_layout(title=title, height=520, legend=dict(orientation="h", y=-0.2))
    return fig


def surface_figure(expr: sp.Expr, variables: Sequence[sp.Symbol], critical: Sequence[dict[str, Any]] = (), title: str = "") -> go.Figure:
    if len(variables) != 2:
        raise MatrixInputError("The surface picture needs a function of exactly two variables.")
    f = sp.lambdify(list(variables), expr, "numpy")
    pts = [(float(sp.N(c["point"][variables[0]])), float(sp.N(c["point"][variables[1]]))) for c in critical if all(isinstance(sp.N(c["point"][v]), sp.Number) for v in variables)]
    cx = [p[0] for p in pts] or [0.0]
    cy = [p[1] for p in pts] or [0.0]
    span = max(2.0, 1.6 * max(max(cx) - min(cx), max(cy) - min(cy), 1.0))
    x0, y0 = (max(cx) + min(cx)) / 2, (max(cy) + min(cy)) / 2
    g1, g2 = np.linspace(x0 - span, x0 + span, 70), np.linspace(y0 - span, y0 + span, 70)
    xx, yy = np.meshgrid(g1, g2)
    with np.errstate(all="ignore"):
        zz = np.array(f(xx, yy), dtype=float) * np.ones_like(xx)
    finite = zz[np.isfinite(zz)]
    if finite.size:
        lo, hi = np.percentile(finite, 2), np.percentile(finite, 98)
        zz = np.clip(zz, lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo))
    fig = go.Figure(go.Surface(x=g1, y=g2, z=zz, colorscale=palette.SEQUENTIAL, opacity=0.9, colorbar=dict(thickness=12, title="f"), hovertemplate="x = %{x:.3g}, y = %{y:.3g}, f = %{z:.4g}<extra></extra>"))
    colours = {"MIN": GREEN, "MAX": VERMILLION, "SAD": PURPLE}
    for c in critical:
        key = "MIN" if "MINIMUM" in c["kind"] else "MAX" if "MAXIMUM" in c["kind"] else "SAD"
        px, py = float(sp.N(c["point"][variables[0]])), float(sp.N(c["point"][variables[1]]))
        pz = float(sp.N(c["value"]))
        fig.add_trace(go.Scatter3d(x=[px], y=[py], z=[pz], mode="markers", marker=dict(size=7, color=colours[key], line=dict(color="#FFFFFF", width=1)), name=c["kind"].split(" (")[0].lower(),
                                   hovertemplate=f"({px:.3g}, {py:.3g}), f = {pz:.4g}<extra></extra>"))
    fig.update_layout(title=title or f"f({variables[0]}, {variables[1]}) with its critical points", height=600,
                      scene=dict(xaxis_title=str(variables[0]), yaxis_title=str(variables[1]), zaxis_title="f"), legend=dict(orientation="h", y=-0.05))
    return fig


def modes_figure(modes: Any, omega: Sequence[float]) -> go.Figure:
    v = _array(modes)
    n = v.shape[1]
    shown = min(n, 6)
    fig = make_subplots(rows=shown, cols=1, vertical_spacing=min(0.12, 0.5 / max(shown, 1)), subplot_titles=[f"Mode {i + 1}: ω = {omega[i]:.4g} rad/s" for i in range(shown)])
    for i in range(shown):
        colour, _ = palette.line_style(i)
        fig.add_trace(go.Bar(x=[f"mass {j + 1}" for j in range(v.shape[0])], y=v[:, i], marker_color=colour, showlegend=False, hovertemplate="%{x}: %{y:.4g}<extra></extra>"), row=i + 1, col=1)
        fig.add_hline(y=0, line=dict(color=GRAY, width=1), row=i + 1, col=1)
        fig.update_yaxes(title_text="amplitude", row=i + 1, col=1)
    fig.update_layout(title="Mode shapes (relative displacement of each mass)", height=230 * shown + 80)
    return fig


def scree_figure(ratio: Sequence[float]) -> go.Figure:
    r = np.asarray(ratio, dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[f"PC{i + 1}" for i in range(len(r))], y=100 * r, marker_color=BLUE, name="explained variance (%)", hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[f"PC{i + 1}" for i in range(len(r))], y=100 * np.cumsum(r), mode="lines+markers", line=dict(color=VERMILLION, width=2.5), name="cumulative (%)",
                             hovertemplate="%{x}: %{y:.2f}% cumulative<extra></extra>"))
    fig.update_yaxes(title_text="percent of total variance", range=[0, 105])
    fig.update_layout(title="Variance explained by each principal component", height=380, legend=dict(orientation="h", y=-0.25))
    return fig


def scores_figure(scores: np.ndarray, loadings: np.ndarray | None = None, ratio: Sequence[float] | None = None) -> go.Figure:
    s = np.asarray(scores, dtype=float)
    if s.shape[1] < 2:
        raise MatrixInputError("Two components are needed for the score plot.")
    fig = go.Figure(go.Scatter(x=s[:, 0], y=s[:, 1], mode="markers+text" if len(s) <= 40 else "markers", text=[str(i + 1) for i in range(len(s))] if len(s) <= 40 else None,
                               textposition="top center", marker=dict(size=9, color=BLUE, line=dict(width=1, color="#FFFFFF")), name="observations",
                               hovertemplate="observation %{text}: (%{x:.3g}, %{y:.3g})<extra></extra>" if len(s) <= 40 else "(%{x:.3g}, %{y:.3g})<extra></extra>"))
    if loadings is not None and loadings.shape[1] >= 2:
        k = float(np.max(np.abs(s[:, :2]))) or 1.0
        for j in range(loadings.shape[0]):
            fig.add_trace(go.Scatter(x=[0, k * loadings[j, 0]], y=[0, k * loadings[j, 1]], mode="lines+markers+text", line=dict(color=VERMILLION, width=2), marker=dict(size=[0, 8], symbol="arrow", angleref="previous"),
                                     text=["", f"var {j + 1}"], textposition="top center", name="variable loadings", legendgroup="load", showlegend=j == 0))
    pct = (lambda i: f" ({100 * ratio[i]:.1f}%)") if ratio is not None else (lambda i: "")
    fig.update_xaxes(title_text=f"PC1{pct(0)}", zeroline=True)
    fig.update_yaxes(title_text=f"PC2{pct(1)}", zeroline=True)
    fig.update_layout(title="Observations in the first two principal components", height=480, legend=dict(orientation="h", y=-0.2))
    return fig


# ------------------------------------------------------------------------------------------ 3-way arrays

def _cube_mesh(centres: np.ndarray, values: np.ndarray, size: float = 0.9) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h = size / 2
    corner = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * h
    tris = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    n = len(centres)
    verts = (centres[:, None, :] + corner[None, :, :]).reshape(-1, 3)
    offs = (np.arange(n) * 8)[:, None, None]
    faces = (tris[None, :, :] + offs).reshape(-1, 3)
    intensity = np.repeat(values, 8)
    return verts[:, 0], verts[:, 1], verts[:, 2], faces[:, 0], faces[:, 1], faces[:, 2], intensity


def array_cubes_figure(arr: np.ndarray, *, hide_zeros: bool = True, title: str = "") -> go.Figure:
    t = np.real(np.asarray(arr))
    r, c, d = t.shape
    mixed = t.min() < 0 < t.max()
    if t.size <= MAX_CUBES:
        idx = np.argwhere(np.abs(t) > 1e-12) if hide_zeros else np.argwhere(np.ones_like(t, dtype=bool))
        if len(idx) == 0:
            idx = np.argwhere(np.ones_like(t, dtype=bool))
        vals = t[idx[:, 0], idx[:, 1], idx[:, 2]]
        centres = idx.astype(float)
        x, y, z, i, j, k, inten = _cube_mesh(centres, vals)
        labels = np.repeat([f"T[{a_ + 1}, {b_ + 1}, {c_ + 1}] = {_fmt(v)}" for (a_, b_, c_), v in zip(idx, vals)], 8)
        # axes: x = column index, y = row index, z = depth, so the picture reads like the printed slices
        fig = go.Figure(go.Mesh3d(x=y, y=x, z=z, i=i, j=j, k=k, intensity=inten, colorscale=palette.DIVERGING if mixed else palette.SEQUENTIAL, cmid=0 if mixed else None,
                                  text=labels, hoverinfo="text", flatshading=True, colorbar=dict(title="value", thickness=12), lighting=dict(ambient=0.7, diffuse=0.6), showscale=True))
        shown_note = f"{len(idx)} of {t.size} cells" if len(idx) < t.size else f"{t.size} cells"
    else:
        gx, gy, gz = np.meshgrid(np.arange(c), np.arange(r), np.arange(d))
        fig = go.Figure(go.Volume(x=gx.flatten(), y=gy.flatten(), z=gz.flatten(), value=t[gy.flatten(), gx.flatten(), gz.flatten()],
                                  isomin=float(t.min()), isomax=float(t.max()), opacity=0.12, surface_count=14, colorscale=palette.DIVERGING if mixed else palette.SEQUENTIAL,
                                  colorbar=dict(title="value", thickness=12)))
        shown_note = f"volume rendering of {t.size} cells"
    fig.update_layout(title=title or f"3-way array {r} × {c} × {d} ({shown_note})", height=600,
                      scene=dict(xaxis=dict(title="column", autorange=True), yaxis=dict(title="row", autorange="reversed"), zaxis=dict(title="depth slice"), aspectmode="data"))
    return fig


def slices_figure(arr: np.ndarray, title: str = "") -> go.Figure:
    t = np.real(np.asarray(arr))
    r, c, d = t.shape
    zmin, zmax = float(t.min()), float(t.max())
    mixed = zmin < 0 < zmax
    zlim = max(abs(zmin), abs(zmax)) if mixed else max(abs(zmin), abs(zmax), 1e-12)
    xs, ys = [str(j + 1) for j in range(c)], [str(i + 1) for i in range(r)]
    show_text = r * c <= MAX_ANNOTATED

    def hm(k: int) -> go.Heatmap:
        return go.Heatmap(z=t[:, :, k], x=xs, y=ys, colorscale=palette.DIVERGING if mixed else palette.SEQUENTIAL, zmin=-zlim if mixed else zmin, zmax=zlim if mixed else zmax,
                          zmid=0 if mixed else None, text=[[_fmt(v) for v in row] for row in t[:, :, k]] if show_text else None, texttemplate="%{text}" if show_text else None,
                          colorbar=dict(thickness=12), hovertemplate="row %{y}, column %{x}: %{z:.6g}<extra></extra>")
    fig = go.Figure(data=[hm(0)], frames=[go.Frame(data=[hm(k)], name=str(k), layout=go.Layout(title_text=f"Slice k = {k + 1} of {d}")) for k in range(d)])
    fig.update_layout(title=title or f"Slice k = 1 of {d}", height=max(380, min(700, 48 * r + 230)),
                      updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.12, buttons=[dict(label="▶ Play", method="animate", args=[None, {"frame": {"duration": 700, "redraw": True}, "fromcurrent": True}])])],
                      sliders=[dict(active=0, x=0.15, len=0.8, y=-0.1, currentvalue=dict(prefix="slice k = ", font=dict(size=13)),
                                    steps=[dict(label=str(k + 1), method="animate", args=[[str(k)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]) for k in range(d)])])
    fig.update_yaxes(autorange="reversed", title_text="row")
    fig.update_xaxes(title_text="column")
    return fig


# ------------------------------------------------------------------------------------------ row reduction

def reduction_figure(trace: Any) -> go.Figure:
    """One frame per elementary row operation. The matrices must be numeric (no parameters)."""
    frames_m = [trace.start] + [op.matrix for op in trace.ops]
    labels = ["start"] + [op.text for op in trace.ops]
    arrays = [np.real(_array(m)) for m in frames_m]
    rows, cols = arrays[0].shape
    zlim = float(max(1.0, max(np.max(np.abs(a)) for a in arrays)))
    xs = [str(j + 1) for j in range(cols)]
    ys = [str(i + 1) for i in range(rows)]
    show_text = rows * cols <= MAX_ANNOTATED
    split = trace.split_after

    def hm(k: int) -> go.Heatmap:
        a = arrays[k]
        return go.Heatmap(z=a, x=xs, y=ys, colorscale=palette.DIVERGING, zmin=-zlim, zmax=zlim, zmid=0, text=[[_fmt(v) for v in r_] for r_ in a] if show_text else None,
                          texttemplate="%{text}" if show_text else None, showscale=False, xgap=1, ygap=1, hovertemplate="row %{y}, column %{x}: %{z:.6g}<extra></extra>")
    fig = go.Figure(data=[hm(0)], frames=[go.Frame(data=[hm(k)], name=str(k), layout=go.Layout(title_text=f"Step {k}: {labels[k]}")) for k in range(len(arrays))])
    if split:
        fig.add_vline(x=split - 0.5, line=dict(color=GRAY, width=3))
    fig.update_layout(title="Step 0: start", height=max(340, min(640, 60 * rows + 210)),
                      updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.14, buttons=[dict(label="▶ Play", method="animate", args=[None, {"frame": {"duration": 900, "redraw": True}, "fromcurrent": True}])])],
                      sliders=[dict(active=0, x=0.15, len=0.8, y=-0.12, currentvalue=dict(prefix="step ", font=dict(size=13)),
                                    steps=[dict(label=str(k), method="animate", args=[[str(k)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]) for k in range(len(arrays))])])
    fig.update_yaxes(autorange="reversed", title_text="row")
    fig.update_xaxes(title_text="column")
    return fig
