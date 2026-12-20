"""
Optics figures -- Streamlit-free Plotly (drawn through ui/a11y.show_figure; colours only from modules/palette.py).

  ray_diagram_figure       paraxial rays through a system of lenses, mirrors and interfaces, with the elements marked;
  beam_figure              the Gaussian beam envelope ±w(z) through the system;
  index_profile_figure     the refractive index along a thin-film stack;
  ellipse_figure           the polarization ellipse after each element, with the sense of rotation;
  poincare_figure          the Poincaré sphere with the state's path through the sequence;
  malus_figure             intensity behind a rotating analyzer;
  spectrum_figure          R, T, A against wavelength (or angle);
  band_figure              the photonic band diagram of a periodic stack, gaps shaded.
"""
import math
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from math_rep.modules import palette
from math_rep.modules.optics_films import Bands, Layer
from math_rep.modules.optics_polarization import Stage, analyzer_scan, jones_from_angles
from math_rep.modules.optics_rays import BeamRun, Element, trace_rays

BLUE, VERMILLION, PURPLE, GREEN, SKY, ORANGE, GRAY = (palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.SKY, palette.ORANGE, palette.GRAY)


def _short(text: str, n: int = 26) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


# ------------------------------------------------------------------------------------------ rays and beams

def _element_marks(fig: go.Figure, elements: Sequence[Element], z: np.ndarray, half_height: float, row: int | None = None) -> None:
    seen = set()
    for el, zz in zip(elements, z[1:]):
        if el.kind == "free":
            continue
        z0 = float(zz)
        colour = {"lens": BLUE, "mirror": VERMILLION, "interface": GRAY}[el.kind]
        name = {"lens": "lens", "mirror": "mirror", "interface": "interface"}[el.kind]
        kw = dict(row=row, col=1) if row else {}
        fig.add_trace(go.Scatter(x=[z0, z0], y=[-half_height, half_height], mode="lines", line=dict(color=colour, width=4 if el.kind != "interface" else 2, dash="solid" if el.kind != "interface" else "dot"),
                                 name=name, legendgroup=name, showlegend=name not in seen, hovertemplate=f"{el.label}<extra></extra>"), **kw)
        seen.add(name)


def ray_diagram_figure(elements: list[Element], heights: Sequence[float], angles: Sequence[float], title: str = "Paraxial rays through the system") -> go.Figure:
    tr = trace_rays(elements, list(heights), list(angles))
    z = tr["z"]
    fig = go.Figure()
    ymax = max(1e-9, max(float(np.max(np.abs(ys))) for ys, _ in tr["paths"]), max(abs(h) for h in heights))
    for k, (ys, _) in enumerate(tr["paths"]):
        colour, dash = palette.line_style(k)
        fig.add_trace(go.Scatter(x=z, y=ys, mode="lines", line=dict(color=colour, dash=dash, width=2), name=f"ray {k + 1}", hovertemplate="z = %{x:.4g}, y = %{y:.4g}<extra></extra>"))
    _element_marks(fig, elements, z, 1.15 * ymax)
    fig.add_hline(y=0, line=dict(color=GRAY, width=1, dash="dot"))
    fig.update_xaxes(title_text="distance along the axis")
    fig.update_yaxes(title_text="height y", range=[-1.3 * ymax, 1.3 * ymax])
    fig.update_layout(title=title, height=440, legend=dict(orientation="h", y=-0.25))
    return fig


def beam_figure(run: BeamRun, elements: list[Element], title: str = "Gaussian beam radius w(z)") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=run.z, y=run.w, mode="lines", line=dict(color=BLUE, width=2.5), name="beam radius w(z)", fill=None, hovertemplate="z = %{x:.4g}, w = %{y:.4g}<extra></extra>"))
    fig.add_trace(go.Scatter(x=run.z, y=-run.w, mode="lines", line=dict(color=BLUE, width=2.5), fill="tonexty", fillcolor="rgba(0,114,178,0.18)", showlegend=False, hoverinfo="skip"))
    wmax = float(np.max(run.w))
    z = np.array(run.boundaries)
    _element_marks(fig, elements, z, 1.15 * wmax)
    fig.update_xaxes(title_text="distance along the axis")
    fig.update_yaxes(title_text="±w(z)", range=[-1.3 * wmax, 1.3 * wmax])
    fig.update_layout(title=title, height=420, legend=dict(orientation="h", y=-0.25))
    return fig


def index_profile_figure(n0: float, layers: list[Layer], ns: complex, title: str = "Refractive index along the stack") -> go.Figure:
    total = sum(layer.d for layer in layers) or 100.0
    pad = max(0.15 * total, 20.0)
    xs = [-pad, 0.0]
    ys = [n0, n0]
    z = 0.0
    for layer in layers:
        xs += [z, z + layer.d]
        ys += [layer.n.real, layer.n.real]
        z += layer.d
    xs += [z, z + pad]
    ys += [complex(ns).real, complex(ns).real]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=BLUE, width=3, shape="hv"), name="n (real part)", hovertemplate="z = %{x:.4g} nm, n = %{y:.4g}<extra></extra>"))
    absorb = [(layer, sum(l.d for l in layers[:i])) for i, layer in enumerate(layers) if layer.n.imag > 0]
    for layer, z0 in absorb:
        fig.add_vrect(x0=z0, x1=z0 + layer.d, fillcolor="rgba(213,94,0,0.15)", line_width=0)
    fig.update_xaxes(title_text="depth from the incident side (nm)")
    fig.update_yaxes(title_text="n", range=[0, max(ys) * 1.2])
    fig.update_layout(title=title + (" — shaded layers absorb" if absorb else ""), height=320)
    return fig


# ------------------------------------------------------------------------------------------ polarization

def _ellipse_points(stokes: np.ndarray, samples: int = 120) -> tuple[np.ndarray, np.ndarray, float]:
    """x(t), y(t) of the POLARIZED part's field over one optical cycle, amplitude √(S0·DOP); and the unpolarized fraction."""
    s0 = float(stokes[0])
    pol = math.sqrt(max(0.0, stokes[1] ** 2 + stokes[2] ** 2 + stokes[3] ** 2))
    if pol < 1e-12 * max(1.0, s0):
        return np.zeros(0), np.zeros(0), 1.0
    psi = 0.5 * math.degrees(math.atan2(stokes[2], stokes[1]))
    chi = 0.5 * math.degrees(math.asin(max(-1, min(1, stokes[3] / pol))))
    e = jones_from_angles(psi, chi) * math.sqrt(pol)
    t = np.linspace(0, 2 * np.pi, samples)
    field = np.real(np.outer(e, np.exp(-1j * t)))             # E(t) = Re[E e^{−iωt}] at z = 0
    return field[0], field[1], 1 - pol / s0 if s0 > 0 else 1.0


def ellipse_figure(stages: Sequence[Stage], max_cols: int = 2) -> go.Figure:
    n = len(stages)
    cols = min(max_cols, n)
    rows = math.ceil(n / cols)
    titles = [f"{i}. {_short(st.label, 13)}" for i, st in enumerate(stages)]
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, horizontal_spacing=0.16, vertical_spacing=min(0.2, 0.5 / rows))
    reach = max(1e-9, max(math.sqrt(max(st.stokes[0], 0)) for st in stages)) * 1.2
    for i, st in enumerate(stages):
        r, c = divmod(i, cols)
        x, y, unpol = _ellipse_points(st.stokes)
        colour = palette.line_style(i)[0]
        if x.size:
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=colour, width=3), showlegend=False,
                                     hovertemplate=f"{st.ellipse.handedness}, azimuth {st.ellipse.azimuth:.1f}°<extra></extra>"), row=r + 1, col=c + 1)
            k = len(x) // 6
            fig.add_trace(go.Scatter(x=[x[k], x[k + 2]], y=[y[k], y[k + 2]], mode="markers", marker=dict(size=[0, 11], symbol="arrow", angleref="previous", color=colour), showlegend=False, hoverinfo="skip"),
                          row=r + 1, col=c + 1)
        rad = math.sqrt(max(st.stokes[0], 0.0) * unpol)
        if rad > 1e-9:
            th = np.linspace(0, 2 * np.pi, 80)
            fig.add_trace(go.Scatter(x=rad * np.cos(th), y=rad * np.sin(th), mode="lines", line=dict(color=GRAY, width=1.5, dash="dot"), showlegend=False, hoverinfo="skip"), row=r + 1, col=c + 1)
        fig.update_xaxes(range=[-reach, reach], showticklabels=False, zeroline=True, row=r + 1, col=c + 1)
        fig.update_yaxes(range=[-reach, reach], showticklabels=False, zeroline=True, scaleanchor=f"x{i + 1 if i else ''}", scaleratio=1, row=r + 1, col=c + 1)
    fig.update_layout(title="Polarization ellipse after each element (field over one cycle; arrow = sense of rotation; dotted = unpolarized part)", height=max(300, 250 * rows + 60))
    return fig


def poincare_figure(stages: Sequence[Stage], title: str = "Poincaré sphere: the state after each element") -> go.Figure:
    u, v = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    fig = go.Figure(go.Surface(x=np.cos(u) * np.sin(v), y=np.sin(u) * np.sin(v), z=np.cos(v), opacity=0.18, showscale=False, hoverinfo="skip",
                               colorscale=[[0, "rgba(138,143,152,0.5)"], [1, "rgba(138,143,152,0.5)"]]))
    t = np.linspace(0, 2 * np.pi, 120)
    for xs, ys, zs, nm in ((np.cos(t), np.sin(t), 0 * t, "equator (linear states)"), (0 * t, np.cos(t), np.sin(t), "meridian S2 = 0"), (np.cos(t), 0 * t, np.sin(t), "meridian S1–S3")):
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=GRAY, width=2), name=nm, hoverinfo="skip", showlegend=nm.startswith("equator")))
    pts = []
    for st in stages:
        s0 = st.stokes[0]
        pts.append(st.stokes[1:] / s0 if s0 > 1e-12 else np.zeros(3))
    p = np.array(pts)
    fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines+markers+text", line=dict(color=BLUE, width=6), marker=dict(size=6, color=VERMILLION),
                               text=[str(i) for i in range(len(p))], textposition="top center", name="path (0 = input)",
                               hovertemplate=[f"{i}. {_short(st.label, 40)}<br>S/S0 = ({q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f})<extra></extra>" for i, (st, q) in enumerate(zip(stages, p))]))
    for nm, (a, b, c) in {"H (S1 = +1)": (1, 0, 0), "V": (-1, 0, 0), "D (+45°)": (0, 1, 0), "A": (0, -1, 0), "R": (0, 0, 1), "L": (0, 0, -1)}.items():
        fig.add_trace(go.Scatter3d(x=[1.12 * a], y=[1.12 * b], z=[1.12 * c], mode="text", text=[nm.split(" ")[0]], showlegend=False, hoverinfo="skip", textfont=dict(size=13)))
    fig.update_layout(title=title, height=600, scene=dict(xaxis_title="S1/S0", yaxis_title="S2/S0", zaxis_title="S3/S0 (+ right circular)", aspectmode="cube"), legend=dict(orientation="h", y=-0.05))
    return fig


def malus_figure(s_in: np.ndarray, title: str = "Intensity behind a rotating analyzer") -> go.Figure:
    ang = np.linspace(0, 180, 361)
    inten = analyzer_scan(s_in, ang)
    fig = go.Figure(go.Scatter(x=ang, y=inten, mode="lines", line=dict(color=BLUE, width=3), name="I(θ) = ½(S0 + S1 cos 2θ + S2 sin 2θ)", hovertemplate="θ = %{x:.1f}°, I = %{y:.4g}<extra></extra>"))
    pol = math.sqrt(s_in[1] ** 2 + s_in[2] ** 2)
    fig.add_hline(y=0.5 * s_in[0], line=dict(color=GRAY, width=1, dash="dot"))
    fig.update_xaxes(title_text="analyzer angle θ (degrees)")
    fig.update_yaxes(title_text="intensity", rangemode="tozero")
    fig.update_layout(title=f"{title} (visibility {pol / s_in[0]:.3f})" if s_in[0] > 0 else title, height=360)
    return fig


# ------------------------------------------------------------------------------------------ films

def spectrum_figure(x: np.ndarray, series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], xlabel: str = "wavelength (nm)", title: str = "Reflectance, transmittance and absorptance") -> go.Figure:
    """`series` maps a polarization label to (R, T, A)."""
    fig = go.Figure()
    k = 0
    for label, (r, t, a) in series.items():
        suffix = f" ({label})" if len(series) > 1 else ""
        for name, y, col in (("R", r, VERMILLION), ("T", t, BLUE), ("A", a, GREEN)):
            if name == "A" and float(np.max(np.abs(y))) < 1e-9:
                continue
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=col, width=2.4, dash=palette.line_style(k)[1] if len(series) > 1 else "solid"), name=f"{name}{suffix}",
                                     hovertemplate=f"{name}{suffix}: %{{y:.5f}} at %{{x:.4g}}<extra></extra>"))
        k += 1
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text="fraction of the power", range=[-0.02, 1.02])
    fig.update_layout(title=title, height=420, legend=dict(orientation="h", y=-0.25))
    return fig


def band_figure(bands: Bands, title: str = "Photonic band diagram (normal-incidence Bloch bands)") -> go.Figure:
    fig = go.Figure()
    for lo, hi in bands.gaps:
        fig.add_hrect(y0=lo, y1=hi, fillcolor="rgba(213,94,0,0.16)", line_width=0)
    k = bands.bloch_phase / math.pi
    f = bands.frequency
    ok = bands.allowed
    # draw each allowed branch separately so the curve does not jump across a gap
    start = None
    for i in range(len(f) + 1):
        inside = i < len(f) and ok[i]
        if inside and start is None:
            start = i
        if not inside and start is not None:
            fig.add_trace(go.Scatter(x=k[start:i], y=f[start:i], mode="lines", line=dict(color=BLUE, width=2.6), showlegend=False,
                                     hovertemplate="KΛ/π = %{x:.3f}, Λ/λ = %{y:.4f}<extra></extra>"))
            start = None
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=BLUE, width=2.6), name="allowed band"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(symbol="square", size=12, color="rgba(213,94,0,0.4)"), name="photonic band gap"))
    fig.update_xaxes(title_text="Bloch phase KΛ/π", range=[0, 1])
    fig.update_yaxes(title_text="normalised frequency Λ/λ")
    fig.update_layout(title=title, height=480, legend=dict(orientation="h", y=-0.2))
    return fig
