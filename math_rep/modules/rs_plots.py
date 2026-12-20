"""Research-tools figures -- Streamlit-free Plotly, colours only from modules/palette.py."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from math_rep.modules import palette
from math_rep.modules.rs_digitize import Extraction
from math_rep.modules.rs_sensitivity import GP, PCE, MorrisResult, SobolResult
from math_rep.modules.rs_spectral import Spectrum

BLUE, VERMILLION, PURPLE, GREEN, GRAY = palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.GRAY


def sobol_figure(r: SobolResult, bench: tuple[np.ndarray, np.ndarray] | None = None) -> go.Figure:
    fig = go.Figure()
    for name, vals, ci, colour in (("first-order S", r.s1, r.s1_ci, BLUE), ("total-effect ST", r.st, r.st_ci, VERMILLION)):
        fig.add_trace(go.Bar(x=r.names, y=vals, name=name, marker_color=colour, error_y=dict(type="data", symmetric=False, array=np.maximum(ci[:, 1] - vals, 0), arrayminus=np.maximum(vals - ci[:, 0], 0))))
    if bench is not None:
        fig.add_trace(go.Scatter(x=r.names, y=bench[0], mode="markers", marker=dict(symbol="diamond-open", size=13, color=GRAY, line=dict(width=2)), name="analytic S"))
        fig.add_trace(go.Scatter(x=r.names, y=bench[1], mode="markers", marker=dict(symbol="x-open", size=13, color=PURPLE, line=dict(width=2)), name="analytic ST"))
    fig.update_yaxes(title_text="share of the output variance")
    fig.update_layout(barmode="group", title=f"Sobol' indices ({r.n_evals} model runs; bars: 95% bootstrap interval)", height=420, legend=dict(orientation="h", y=-0.25))
    return fig


def morris_figure(m: MorrisResult) -> go.Figure:
    fig = go.Figure(go.Scatter(x=m.mu_star, y=m.sigma, mode="markers+text", text=m.names, textposition="top center", marker=dict(size=12, color=BLUE)))
    fig.update_xaxes(title_text="μ* (mean |elementary effect|: importance)")
    fig.update_yaxes(title_text="σ (spread: nonlinearity or interaction)")
    fig.update_layout(title="Morris screening: far from the origin = important; high σ/μ* = interacts or is nonlinear", height=400)
    return fig


def parity_figure(y_true: np.ndarray, y_pred: np.ndarray, sd: np.ndarray | None, title: str) -> go.Figure:
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", marker=dict(size=5, color=BLUE, opacity=0.5), error_y=dict(type="data", array=1.96 * sd, visible=True, thickness=0.6, color="rgba(120,120,120,0.35)") if sd is not None else None, name="held-out points"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=VERMILLION, dash="dash"), name="perfect"))
    fig.update_xaxes(title_text="model")
    fig.update_yaxes(title_text="surrogate")
    fig.update_layout(title=title, height=420, legend=dict(orientation="h", y=-0.25))
    return fig


def rank_figure(hist: np.ndarray, names: list[str], bins: int, n_sims: int) -> go.Figure:
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=[f"rank of {n}" for n in names])
    expected = n_sims / bins
    for k, h in enumerate(hist):
        fig.add_trace(go.Bar(x=list(range(1, bins + 1)), y=h, marker_color=BLUE, showlegend=False), row=1, col=k + 1)
        fig.add_hline(y=expected, line=dict(color=VERMILLION, dash="dash"), row=1, col=k + 1)
    fig.update_layout(title="Rank histograms of the true parameters (calibrated inference: flat, at the dashed line)", height=360)
    return fig


def spectrum_figure(spec: Spectrum, peaks: bool = True, log: bool = True) -> go.Figure:
    fig = go.Figure(go.Scatter(x=spec.f, y=spec.psd, mode="lines", line=dict(color=BLUE, width=1.6), name=f"{spec.method} PSD"))
    if peaks:
        fig.add_trace(go.Scatter(x=[p.freq for p in spec.peaks], y=[p.psd for p in spec.peaks], mode="markers", marker=dict(size=10, color=VERMILLION), name="peaks"))
    fig.update_xaxes(title_text="frequency")
    fig.update_yaxes(title_text="PSD (units²/Hz)", type="log" if log else "linear")
    fig.update_layout(title=f"{spec.method} spectrum ({spec.window} window, resolution ≈ {spec.resolution:.3g})", height=420, legend=dict(orientation="h", y=-0.25))
    return fig


def series_figure(t: np.ndarray, y: np.ndarray, title: str = "The series") -> go.Figure:
    fig = go.Figure(go.Scatter(x=t, y=y, mode="lines+markers" if len(t) < 400 else "lines", line=dict(color=BLUE, width=1.4), marker=dict(size=4)))
    fig.update_xaxes(title_text="time")
    fig.update_yaxes(title_text="value")
    fig.update_layout(title=title, height=320)
    return fig


def spectrogram_figure(f: np.ndarray, t: np.ndarray, s: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Heatmap(x=t, y=f, z=10 * np.log10(np.maximum(s, 1e-30)), colorscale="Viridis", colorbar=dict(title="dB")))
    fig.update_xaxes(title_text="time")
    fig.update_yaxes(title_text="frequency")
    fig.update_layout(title="Spectrogram", height=420)
    return fig


def digitized_figure(img: np.ndarray, ex: Extraction, mask: np.ndarray | None = None) -> go.Figure:
    h, w = img.shape[:2]
    fig = go.Figure(go.Image(z=img))
    if mask is not None:
        vv, uu = np.nonzero(mask)
        sel = slice(None, None, max(1, len(uu) // 4000))
        fig.add_trace(go.Scatter(x=uu[sel], y=vv[sel], mode="markers", marker=dict(size=2, color="rgba(255,0,255,0.35)"), name="matched pixels"))
    fig.add_trace(go.Scatter(x=ex.u, y=ex.v, mode="markers", marker=dict(size=6, color=VERMILLION, symbol="x"), name="extracted points"))
    fig.update_xaxes(range=[0, w], showgrid=False)
    fig.update_yaxes(range=[h, 0], scaleanchor="x", showgrid=False)
    fig.update_layout(title="The image with the extracted points", height=min(700, max(360, int(560 * h / w))), margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.05))
    return fig


def scaling_figure(x: np.ndarray, y: np.ndarray, fitted: float, claimed: float) -> go.Figure:
    lx, ly = np.log(x), np.log(y)
    b = float(np.mean(ly) - fitted * np.mean(lx))
    xx = np.linspace(x.min(), x.max(), 100)
    # claimed line passes through the data's centroid in log space
    c = float(np.mean(ly) - claimed * np.mean(lx))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker=dict(size=8, color=BLUE), name="data"))
    fig.add_trace(go.Scatter(x=xx, y=np.exp(b) * xx ** fitted, mode="lines", line=dict(color=GREEN, width=3), name=f"fitted exponent {fitted:.3f}"))
    fig.add_trace(go.Scatter(x=xx, y=np.exp(c) * xx ** claimed, mode="lines", line=dict(color=VERMILLION, width=2, dash="dash"), name=f"claimed exponent {claimed:g}"))
    fig.update_xaxes(title_text="x", type="log")
    fig.update_yaxes(title_text="y", type="log")
    fig.update_layout(title="Log–log view of the scaling claim", height=400, legend=dict(orientation="h", y=-0.25))
    return fig


def gp_pce_note(model: GP | PCE) -> str:
    return f"{type(model).__name__}: " + (f"leave-one-out error {model.loo_error:.2e}" if isinstance(model, PCE) else f"leave-one-out RMSE {model.loo_rmse:.3g}")
