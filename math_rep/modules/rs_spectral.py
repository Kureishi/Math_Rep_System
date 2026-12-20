"""
Research tools, part 3: SPECTRAL ANALYSIS OF MEASURED DATA -- Streamlit-free. Measured series are noisy, finite, often unevenly sampled and sometimes sampled too slowly; this module estimates their spectra and says how far to trust each peak.
METHODS
  * PERIODOGRAM / FFT for evenly sampled data: optional detrending, a window (rectangular, Hann, Hamming, Blackman, flat-top), one-sided power spectral density in units²/Hz (scaled so that its integral over frequency is the variance) and amplitude spectrum (scaled so that a sinusoid of amplitude A shows a peak A, for the flat-top window exactly, for the others after the window's coherent-gain correction).
  * WELCH's method (averaged, overlapping, windowed segments): a smoother estimate with lower variance and lower resolution.
  * LOMB–SCARGLE for UNEVENLY sampled data (gaps, jitter, missed samples): the least-squares fit of sinusoids at each trial frequency, normalised so that white noise has an exponential distribution; the false-alarm probability of a peak from the Horne–Baliunas number of independent frequencies.
  * PEAK FINDING with parabolic interpolation of the log-spectrum, then a NONLINEAR LEAST-SQUARES SINUSOID FIT (frequency, amplitude, phase, offset) started at the peak, with uncertainties from the Jacobian, compared with the CRAMÉR–RAO bound σ_f = √6 σ_noise / (π A T √N) (for N samples over duration T) for the frequency of a sinusoid in white noise -- the best any unbiased estimator can do.
  * ALIAS CANDIDATES: a tone above the Nyquist frequency f_s/2 appears at |f − k f_s|; for a peak at f_obs the true frequency could be any |f_obs + k f_s| -- listed so that the possibility is not forgotten.
  * SPECTROGRAM (short-time Fourier transform) for signals whose frequency changes in time.
CHECKS, all against signals with known spectra: Parseval's theorem (Σ|y|² = Σ|Y|²/N for the unwindowed transform; the PSD integrates to the variance); a sinusoid's frequency and amplitude are recovered within the Cramér–Rao uncertainty (and the Monte Carlo scatter of the fitted frequency over noise realisations equals the bound); the periodogram of white noise follows the exponential (χ²₂) law
(Kolmogorov–Smirnov test); Welch averaging reduces the variance by about the number of independent segments; Lomb–Scargle at even sampling gives the same peak as the FFT, and at uneven sampling still finds the tone that the FFT of the interpolated data blurs; the false-alarm probability is CALIBRATED by simulation (about 5% of pure-noise series show a 'significant' peak at FAP < 0.05); aliasing is detected; a chirp's spectrogram follows its instantaneous frequency.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, signal, stats

from math_rep.modules.quantum_common import CheckList


class SpectralError(ValueError):
    """Bad input to a spectral tool; the message says what to change."""


WINDOWS = ("rectangular", "hann", "hamming", "blackman", "flattop")


def _clean(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t, y = np.asarray(t, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    if t.shape != y.shape:
        raise SpectralError("Time and value columns must have the same length.")
    keep = np.isfinite(t) & np.isfinite(y)
    t, y = t[keep], y[keep]
    if len(t) < 16:
        raise SpectralError("Need at least 16 valid samples.")
    order = np.argsort(t)
    t, y = t[order], y[order]
    if np.any(np.diff(t) <= 0):
        raise SpectralError("Time stamps must be strictly increasing (duplicates found).")
    return t, y


def sampling_info(t: np.ndarray) -> dict[str, float | bool]:
    dt = np.diff(t)
    med = float(np.median(dt))
    even = bool(np.max(np.abs(dt - med)) < 1e-6 * med + 1e-12)
    return {"even": even, "dt": med, "fs": 1 / med, "nyquist": 0.5 / med, "duration": float(t[-1] - t[0]), "n": float(len(t)), "dt_cv": float(np.std(dt) / med)}


def _window(name: str, n: int) -> np.ndarray:
    if name not in WINDOWS:
        raise SpectralError(f"Unknown window '{name}'.")
    return np.ones(n) if name == "rectangular" else signal.windows.get_window(name, n, fftbins=False)


@dataclass
class Spectrum:
    f: np.ndarray
    psd: np.ndarray
    amp: np.ndarray
    method: str
    window: str
    resolution: float
    info: dict[str, float | bool]
    enbw: float = 1.0
    power: np.ndarray | None = None          # Lomb–Scargle only: the standardised power (Exp(1) for white noise)
    peaks: list["Peak"] = field(default_factory=list)
    checks: CheckList = field(default_factory=CheckList)


@dataclass
class Peak:
    freq: float
    amp: float
    psd: float
    snr: float
    fap: float | None = None
    fit: "SineFit | None" = None
    aliases: list[float] = field(default_factory=list)


def periodogram(t: np.ndarray, y: np.ndarray, window: str = "hann", detrend: str = "mean") -> Spectrum:
    t, y = _clean(t, y)
    info = sampling_info(t)
    if not info["even"]:
        raise SpectralError("The samples are unevenly spaced: use the Lomb–Scargle periodogram (or resample).")
    n, dt = len(y), float(info["dt"])
    if detrend == "mean":
        y = y - y.mean()
    elif detrend == "linear":
        y = signal.detrend(y)
    elif detrend != "none":
        raise SpectralError("detrend must be 'none', 'mean' or 'linear'.")
    w = _window(window, n)
    yw = y * w
    spec = np.fft.rfft(yw)
    f = np.fft.rfftfreq(n, dt)
    s2 = float(np.sum(w ** 2))
    psd = np.abs(spec) ** 2 * dt / s2
    psd[1:-1 if n % 2 == 0 else None] *= 2                                          # one-sided
    amp = 2 * np.abs(spec) / float(np.sum(w))                                         # a sinusoid of amplitude A peaks at A (coherent-gain corrected)
    amp[0] /= 2
    enbw = n * s2 / float(np.sum(w)) ** 2                                             # equivalent noise bandwidth in bins
    res = Spectrum(f, psd, amp, "periodogram", window, 1.0 / (n * dt) * enbw, info, enbw)
    return res


def welch(t: np.ndarray, y: np.ndarray, segments: int = 8, overlap: float = 0.5, window: str = "hann", detrend: str = "mean") -> Spectrum:
    t, y = _clean(t, y)
    info = sampling_info(t)
    if not info["even"]:
        raise SpectralError("Welch's method needs evenly spaced samples: use Lomb–Scargle for uneven sampling.")
    if not 1 <= segments <= len(y) // 8:
        raise SpectralError("Too many segments for this many samples.")
    if not 0 <= overlap < 0.95:
        raise SpectralError("The overlap must be between 0 and 0.95.")
    nper = int(len(y) / (1 + (segments - 1) * (1 - overlap)))
    f, psd = signal.welch(y, fs=float(info["fs"]), window=window if window != "rectangular" else "boxcar", nperseg=nper, noverlap=int(nper * overlap), detrend=False if detrend == "none" else detrend if detrend == "linear" else "constant", scaling="density")
    w = _window(window, nper)
    enbw = nper * float(np.sum(w ** 2)) / float(np.sum(w)) ** 2
    return Spectrum(f, psd, np.sqrt(psd * float(info["fs"]) / nper), "Welch", window, float(info["fs"]) / nper * enbw, info, enbw)


def lomb_scargle(t: np.ndarray, y: np.ndarray, fmax: float | None = None, oversample: int = 10) -> Spectrum:
    t, y = _clean(t, y)
    info = sampling_info(t)
    n, tt = len(y), float(info["duration"])
    f_hi = fmax or (float(info["nyquist"]) if info["even"] else 0.5 * n / tt)
    freqs = np.linspace(1.0 / (oversample * tt), f_hi, int(oversample * f_hi * tt))
    yc = y - y.mean()
    var = float(np.var(yc, ddof=1))
    if var <= 0:
        raise SpectralError("The series is constant.")
    power = signal.lombscargle(t - t[0], yc, 2 * math.pi * freqs, normalize=False) / var                    # standardised: white noise gives Exp(1)
    psd = 2.0 * power * var * (tt / n)                                                                          # units²/Hz with the average sampling rate n/T
    amp = np.sqrt(np.maximum(4.0 * power * var / n, 0.0))                                                       # a sinusoid of amplitude A gives P = n A²/4
    return Spectrum(freqs, psd, amp, "Lomb–Scargle", "none", 1.0 / tt, info, 1.0, power=power)


def false_alarm(power: float, n: int, n_freq: float | None = None) -> float:
    """Probability that pure white noise produces a peak at least this high anywhere in the searched band (Horne & Baliunas, with M independent frequencies)."""
    m = n_freq if n_freq is not None else max(1.0, -6.362 + 1.193 * n + 0.00098 * n ** 2)
    single = math.exp(-power)
    return float(1.0 - (1.0 - single) ** m) if single < 1 else 1.0


def alias_candidates(f_obs: float, fs: float, k_max: int = 3) -> list[float]:
    """Frequencies that sampling at fs would fold onto f_obs: |f_obs + k fs| for k = 1, 2, … (and f_obs − k fs when positive)."""
    out = sorted({abs(f_obs + k * fs) for k in range(1, k_max + 1)} | {f_obs - k * fs for k in range(1, k_max + 1) if f_obs - k * fs > 0})
    return [float(v) for v in out]


@dataclass
class SineFit:
    freq: float
    amp: float
    phase: float
    offset: float
    freq_sd: float
    amp_sd: float
    crb_freq_sd: float
    noise_sd: float


def fit_sinusoid(t: np.ndarray, y: np.ndarray, f0: float) -> SineFit:
    """y ≈ c + A cos(2πf t + φ): variable projection over f (linear in the rest), then Jacobian uncertainties."""
    t, y = _clean(t, y)
    tc = t - t.mean()

    def lin(f: float) -> tuple[np.ndarray, np.ndarray]:
        m = np.stack([np.cos(2 * math.pi * f * tc), np.sin(2 * math.pi * f * tc), np.ones_like(tc)], axis=1)
        coef, *_ = np.linalg.lstsq(m, y, rcond=None)
        return coef, y - m @ coef

    span = 1.0 / (t[-1] - t[0])
    sol = optimize.minimize_scalar(lambda f: float(np.sum(lin(f)[1] ** 2)), bounds=(max(f0 - span, 1e-12), f0 + span), method="bounded", options={"xatol": 1e-12 * max(f0, 1.0)})
    f = float(sol.x)
    coef, res = lin(f)
    a, b, c = coef
    amp, phase = math.hypot(a, b), math.atan2(-b, a)

    def model(p: np.ndarray) -> np.ndarray:
        return p[3] + p[1] * np.cos(2 * math.pi * p[0] * tc + p[2])

    p0 = np.array([f, amp, phase, c])
    jac = np.stack([(model(p0 + h) - model(p0 - h)) / (2e-7 * max(abs(p0[k]), 1.0)) for k, h in enumerate(np.eye(4) * 1e-7 * np.maximum(np.abs(p0), 1.0))], axis=1)
    sigma2 = float(np.sum(res ** 2) / (len(y) - 4))
    cov = sigma2 * np.linalg.inv(jac.T @ jac)
    n = len(t)
    crb = math.sqrt(6 * sigma2) / (math.pi * amp * (t[-1] - t[0]) * math.sqrt(n)) if amp > 0 else float("inf")
    return SineFit(f, amp, phase, float(c), float(math.sqrt(cov[0, 0])), float(math.sqrt(cov[1, 1])), crb, math.sqrt(sigma2))


def find_peaks(spec: Spectrum, n_peaks: int = 5, min_snr: float = 0.0, t: np.ndarray | None = None, y: np.ndarray | None = None, refine: bool = True) -> list[Peak]:
    """The strongest local maxima of the PSD, parabolically interpolated, with signal-to-noise against the median PSD, a sinusoid fit when the data are given, and alias candidates."""
    if spec.psd.size < 5:
        raise SpectralError("The spectrum is too short for peak finding.")
    idx, _ = signal.find_peaks(spec.psd)
    idx = idx[spec.f[idx] > 0]
    floor = float(np.median(spec.psd[1:]))
    order = idx[np.argsort(spec.psd[idx])[::-1]]
    peaks: list[Peak] = []
    n = int(spec.info["n"])
    for i in order:
        if len(peaks) >= n_peaks:
            break
        snr = float(spec.psd[i] / (floor / math.log(2))) if floor > 0 else float("inf")
        if snr < min_snr:
            continue
        f0 = float(spec.f[i])
        if 0 < i < len(spec.f) - 1:
            y0, y1, y2 = np.log(np.maximum(spec.psd[[i - 1, i, i + 1]], 1e-300))
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            f0 = float(spec.f[i] + off * (spec.f[1] - spec.f[0]))
        pk = Peak(f0, float(spec.amp[i]), float(spec.psd[i]), snr)
        if spec.power is not None:
            pk.fap = false_alarm(float(spec.power[i]), n)
        if refine and t is not None and y is not None:
            try:
                pk.fit = fit_sinusoid(t, y, f0)
            except (ValueError, np.linalg.LinAlgError):
                pk.fit = None
        if spec.info["even"]:
            pk.aliases = alias_candidates(f0, float(spec.info["fs"]))
        peaks.append(pk)
    return peaks


def spectrogram(t: np.ndarray, y: np.ndarray, window_len: int = 256, overlap: float = 0.75) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, y = _clean(t, y)
    info = sampling_info(t)
    if not info["even"]:
        raise SpectralError("The spectrogram needs evenly spaced samples.")
    if not 16 <= window_len <= len(y) // 2:
        raise SpectralError("The window must be at least 16 samples and at most half the series.")
    f, tt, s = signal.spectrogram(y - y.mean(), fs=float(info["fs"]), window="hann", nperseg=window_len, noverlap=int(window_len * overlap), scaling="density")
    return f, tt + t[0], s


# ------------------------------------------------------------------------------------------ test signals

def synth(kind: str = "two tones", n: int = 1024, fs: float = 100.0, noise: float = 0.3, seed: int = 0, uneven: bool = False) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    if uneven:
        t = np.sort(rng.uniform(0, n / fs, size=int(0.7 * n)))
    truth: dict[str, float] = {}
    if kind == "two tones":
        y = 1.0 * np.sin(2 * math.pi * 7.3 * t + 0.4) + 0.4 * np.sin(2 * math.pi * 19.1 * t)
        truth = {"f1": 7.3, "a1": 1.0, "f2": 19.1, "a2": 0.4}
    elif kind == "one tone":
        y = 1.0 * np.sin(2 * math.pi * 7.3 * t + 0.4)
        truth = {"f1": 7.3, "a1": 1.0}
    elif kind == "chirp":
        k = 20.0 / t[-1]
        y = np.sin(2 * math.pi * (5.0 * t + 0.5 * k * t ** 2))
        truth = {"f0": 5.0, "rate": k}
    elif kind == "noise":
        y = np.zeros_like(t)
    else:
        raise SpectralError(f"Unknown test signal '{kind}'.")
    return t, y + rng.normal(0, noise, size=len(t)), truth


# ------------------------------------------------------------------------------------------ checks

def check_parseval(seed: int = 0) -> CheckList:
    t, y, _ = synth("two tones", 1000, 100.0, 0.3, seed)
    ck = CheckList()
    spec = np.fft.fft(y)
    lhs, rhs = float(np.sum(y ** 2)), float(np.sum(np.abs(spec) ** 2) / len(y))
    ck.add("Parseval's theorem: Σ|y|² = (1/N) Σ|Y|² for the unwindowed transform", abs(lhs - rhs) < 1e-9 * lhs, f"{lhs:.8g} against {rhs:.8g}")
    p = periodogram(t, y, "rectangular", "mean")
    df = p.f[1] - p.f[0]
    total = float(np.sum(p.psd) * df)
    ck.add("the one-sided PSD integrates to the variance of the (mean-removed) data", abs(total - float(np.var(y))) < 0.01 * float(np.var(y)), f"∫PSD df = {total:.6g}, variance {float(np.var(y)):.6g}")
    p2 = periodogram(t, y, "hann", "mean")
    total2 = float(np.sum(p2.psd) * (p2.f[1] - p2.f[0]))
    ck.add("the same holds with a window (the PSD is normalised by Σw²)", abs(total2 - float(np.var(y))) < 0.03 * float(np.var(y)), f"∫PSD df = {total2:.6g}")
    return ck


def check_tone_recovery(seed: int = 0, n_mc: int = 150) -> CheckList:
    ck = CheckList()
    t, y, truth = synth("one tone", 1024, 100.0, 0.3, seed)
    for w in ("hann", "flattop"):
        sp_ = periodogram(t, y, w, "mean")
        pk = find_peaks(sp_, 1, t=t, y=y)[0]
        tol = 0.02 if w == "flattop" else 0.06
        ck.add(f"a {w}-windowed periodogram puts the peak amplitude at the true A = 1 (to {tol:.0%}) and the frequency within one bin", abs(pk.amp - 1.0) < tol and abs(pk.freq - truth["f1"]) < sp_.f[1], f"peak {pk.freq:.4f} Hz, amplitude {pk.amp:.4f}")
    fit = find_peaks(periodogram(t, y, "hann"), 1, t=t, y=y)[0].fit
    assert fit is not None
    ck.add("the sinusoid fit recovers frequency and amplitude within 3 of its own standard errors", abs(fit.freq - truth["f1"]) < 3 * fit.freq_sd and abs(fit.amp - 1.0) < 3 * fit.amp_sd, f"f = {fit.freq:.5f} ± {fit.freq_sd:.5f} (true 7.3), A = {fit.amp:.4f} ± {fit.amp_sd:.4f}")
    ck.add("the fit's frequency uncertainty equals the Cramér–Rao bound σ_f = √6 σ/(π A T √N) (within 10%)", abs(fit.freq_sd / fit.crb_freq_sd - 1) < 0.10, f"fit {fit.freq_sd:.3e}, bound {fit.crb_freq_sd:.3e}")
    fs_mc = []
    for k in range(n_mc):
        tt, yy, _ = synth("one tone", 512, 100.0, 0.5, seed + 100 + k)
        fs_mc.append(fit_sinusoid(tt, yy, 7.3).freq)
    tt, yy, _ = synth("one tone", 512, 100.0, 0.5, 0)
    crb = fit_sinusoid(tt, yy, 7.3).crb_freq_sd
    ratio = float(np.std(fs_mc, ddof=1)) / crb
    ck.add(f"over {n_mc} noise realisations the scatter of the fitted frequency matches the Cramér–Rao bound (ratio 1 ± 0.2)", abs(ratio - 1) < 0.2, f"empirical sd {float(np.std(fs_mc, ddof=1)):.3e}, bound {crb:.3e}, ratio {ratio:.3f}")
    return ck


def check_noise_statistics(seed: int = 0) -> CheckList:
    ck = CheckList()
    rng = np.random.default_rng(seed)
    sig = 1.3
    n, fs = 4096, 50.0
    t = np.arange(n) / fs
    y = rng.normal(0, sig, n)
    p = periodogram(t, y, "rectangular", "mean")
    norm = p.psd[1:-1] / (2 * sig ** 2 / fs)                                  # → unit-mean exponential for white noise
    ks = stats.kstest(norm, "expon")
    ck.add("white-noise periodogram ordinates follow the exponential (χ²₂) law about the true level 2σ²/f_s (KS test, p > 0.01)", ks.pvalue > 0.01, f"KS p-value {ks.pvalue:.3f}; mean of normalised ordinates {float(norm.mean()):.3f}")
    var_p = float(np.var(p.psd[1:-1]))
    segs = 16
    w = welch(t, y, segments=segs, overlap=0.5, window="hann")
    var_w = float(np.var(w.psd[2:-2]))
    reduction = var_p / var_w
    ck.add("Welch averaging of K segments cuts the variance of the PSD estimate by about K (here by at least K/3)", reduction > segs / 3, f"variance ratio periodogram/Welch = {reduction:.1f} with {segs} half-overlapping segments")
    ck.add("the Welch estimate has the same mean level 2σ²/f_s (unbiased)", abs(float(np.mean(w.psd[2:-2])) - 2 * sig ** 2 / fs) < 0.05 * 2 * sig ** 2 / fs, f"mean {float(np.mean(w.psd[2:-2])):.4f}, true {2 * sig ** 2 / fs:.4f}")
    return ck


def check_lomb_scargle(seed: int = 0, n_noise: int = 300) -> CheckList:
    ck = CheckList()
    t, y, truth = synth("one tone", 1024, 100.0, 0.3, seed)
    ls = lomb_scargle(t, y)
    fft = periodogram(t, y, "rectangular")
    ck.add("at even sampling the Lomb–Scargle peak sits at the FFT peak", abs(float(ls.f[np.argmax(ls.psd)]) - float(fft.f[np.argmax(fft.psd)])) < 0.15, f"LS {float(ls.f[np.argmax(ls.psd)]):.3f} Hz, FFT {float(fft.f[np.argmax(fft.psd)]):.3f} Hz")
    tu, yu, _ = synth("one tone", 1024, 100.0, 0.3, seed, uneven=True)
    lsu = lomb_scargle(tu, yu)
    fpk = float(lsu.f[np.argmax(lsu.psd)])
    ck.add("with 30% of the samples missing at random the Lomb–Scargle periodogram still finds the tone (|Δf| < 0.1 Hz)", abs(fpk - truth["f1"]) < 0.1, f"peak at {fpk:.3f} Hz (true {truth['f1']})")
    t0 = np.arange(1024) / 100.0
    fft_interp = periodogram(t0, np.interp(t0, tu, yu), "hann")
    fit_u = fit_sinusoid(tu, yu, fpk)
    interp_amp = float(np.max(fft_interp.amp))
    ck.add("(for contrast) the sinusoid fit to the gappy data recovers the amplitude better than the FFT of linearly interpolated data, which attenuates it",
           abs(fit_u.amp - 1.0) < abs(interp_amp - 1.0), f"fit amplitude {fit_u.amp:.3f}, interpolated-FFT amplitude {interp_amp:.3f}, true 1")
    rng = np.random.default_rng(seed + 9)
    n_obs = 200
    sig_hits = 0
    for _ in range(n_noise):
        tn = np.sort(rng.uniform(0, 100, n_obs))
        yn = rng.normal(0, 1, n_obs)
        spn = lomb_scargle(tn, yn)
        assert spn.power is not None
        sig_hits += false_alarm(float(np.max(spn.power)), n_obs) < 0.05
    frac = sig_hits / n_noise
    lo, hi = stats.binom.interval(0.99, n_noise, 0.05)
    ck.add("the false-alarm probability is calibrated: about 5% of pure-noise series show a peak with FAP < 0.05 (99% binomial interval)", lo / n_noise <= frac <= hi / n_noise, f"{frac:.3f} of {n_noise} noise series (expected 0.05, interval [{lo / n_noise:.3f}, {hi / n_noise:.3f}])")
    return ck


def check_aliasing() -> CheckList:
    ck = CheckList()
    fs, f_true = 10.0, 13.0
    t = np.arange(512) / fs
    y = np.sin(2 * math.pi * f_true * t)
    p = periodogram(t, y, "hann")
    pk = find_peaks(p, 1, refine=False)[0]
    ck.add("a 13 Hz tone sampled at 10 Hz appears at |13 − 10| = 3 Hz", abs(pk.freq - 3.0) < 0.05, f"peak at {pk.freq:.3f} Hz")
    ck.add("the alias candidates for the 3 Hz peak include the true 13 Hz", any(abs(a - f_true) < 0.06 for a in pk.aliases), f"candidates {np.round(pk.aliases, 2).tolist()} Hz")
    return ck


def check_chirp(seed: int = 0) -> CheckList:
    t, y, truth = synth("chirp", 4096, 100.0, 0.2, seed)
    f, tt, s = spectrogram(t, y, 256, 0.75)
    track = f[np.argmax(s, axis=0)]
    expected = truth["f0"] + truth["rate"] * tt
    err = float(np.max(np.abs(track - expected)[2:-2]))
    res = float(f[1] - f[0])
    return _ck("the spectrogram's ridge follows the chirp's instantaneous frequency f(t) = f₀ + kt (within two frequency bins)", err < 2 * res + 0.0, f"largest deviation {err:.3f} Hz, bin width {res:.3f} Hz")


def _ck(label: str, ok: bool, detail: str) -> CheckList:
    c = CheckList()
    c.add(label, ok, detail)
    return c


def run_suite() -> dict[str, CheckList]:
    return {"Parseval and PSD normalisation": check_parseval(), "Tone recovery and the Cramér–Rao bound": check_tone_recovery(), "Noise statistics and Welch averaging": check_noise_statistics(), "Lomb–Scargle and false-alarm calibration": check_lomb_scargle(),
            "Aliasing": check_aliasing(), "Chirp in the spectrogram": check_chirp()}
