"""
Optics, part 3: THIN FILMS AND 1-D PHOTONIC CRYSTALS BY THE TRANSFER-MATRIX METHOD -- Streamlit-free.

THE METHOD (Born & Wolf / Macleod). A layer of complex index n = n' + iκ (κ ≥ 0 absorbs; waves vary as exp[i(kz − ωt)]) and thickness d,
traversed at the complex angle θ_j given by Snell's law n_0 sin θ_0 = n_j sin θ_j, has the characteristic matrix
        M_j = [[cos δ_j,  −i sin δ_j / η_j], [−i η_j sin δ_j,  cos δ_j]],   δ_j = 2π n_j d cos θ_j / λ,
with the tilted optical admittance η_j = n_j cos θ_j for s-polarization and n_j / cos θ_j for p. The stack's matrix is the product
M = M_1 M_2 ⋯ M_N (first layer from the incident side) and, with the substrate admittance η_s,
        [B; C] = M [1; η_s],   r = (η_0 B − C)/(η_0 B + C),   t = 2η_0/(η_0 B + C),
        R = |r|²,   T = Re(η_s)/Re(η_0) · |t|²,   A = 1 − R − T.
An evanescent substrate (total internal reflection) has imaginary η_s, so T = 0 and R = 1 without a special case.

STACK TEXT. Layers from the incident side, comma or newline separated:  `n=2.35 d=60`  `n=1.46+0.01i d=100`  `QW n=2.35` (a quarter-wave
layer at the design wavelength λ₀)  `HW n=1.46`  and repetition  `(QW n=2.35, QW n=1.46) x 8`.

CHECKS, none of which reuses the transfer-matrix result it checks: a stack with no layers against the Fresnel formulas; Brewster's
angle (R_p = 0); total internal reflection beyond the critical angle; for lossless stacks R + T = 1 and det M = 1 and the same T
from the reversed side (reciprocity); at normal incidence s = p; the quarter-wave anti-reflection coating
R = ((n_0 n_s − n_1²)/(n_0 n_s + n_1²))² and its zero at n_1 = √(n_0 n_s); a Bragg mirror against its closed-form peak reflectance
((n_0 − (n_H/n_L)^{2N} n_s)/(n_0 + (n_H/n_L)^{2N} n_s))² and stop-band width (4/π) arcsin((n_H − n_L)/(n_H + n_L)); and absorption A ≥ 0.
"""
import math
import re
from dataclasses import dataclass, field

import numpy as np

from math_rep.modules.optics_rays import OpticsError
from math_rep.modules.quantum_common import CheckList

MAX_LAYERS = 400
TOL = 1e-9


@dataclass(frozen=True)
class Layer:
    n: complex
    d: float                 # nm
    label: str = ""


# ------------------------------------------------------------------------------------------ the text language

def _complex(text: str) -> complex:
    t = text.strip().replace(" ", "").replace("i", "j").replace("I", "j")
    try:
        v = complex(t)
    except ValueError:
        raise OpticsError(f"'{text}' is not a refractive index (examples: 1.5, 2.35, 1.46+0.01i).") from None
    if v.real <= 0:
        raise OpticsError(f"The refractive index must have a positive real part (got {text}).")
    if v.imag < -1e-15:
        raise OpticsError(f"The imaginary part of the index must be ≥ 0 (absorption); got {text}. (This tool uses waves exp[i(kz − ωt)], so κ > 0 absorbs.)")
    return v


def parse_index(text: str) -> complex:
    """A refractive index from text: 1.5, 2.35, 1.46+0.01i (κ ≥ 0)."""
    return _complex(text)


def _parse_layer(tok: str, lambda0: float) -> Layer:
    parts = tok.replace("=", " = ").split()
    head = parts[0].upper()
    kind = head if head in ("QW", "HW") else ""
    rest = parts[1:] if kind else parts
    vals: dict[str, str] = {}
    pos = []
    i = 0
    while i < len(rest):
        if i + 2 < len(rest) + 0 and rest[i + 1] == "=":
            vals[rest[i].lower()] = rest[i + 2]
            i += 3
        else:
            pos.append(rest[i])
            i += 1
    n_text = vals.get("n", pos[0] if pos else None)
    if n_text is None:
        raise OpticsError(f"'{tok}': a layer needs n (for example  n=1.46 d=100  or  QW n=2.35).")
    n = _complex(n_text)
    if kind:
        d = lambda0 / (4 * n.real) if kind == "QW" else lambda0 / (2 * n.real)
        return Layer(n, d, f"{kind} n={n_text} ({d:.4g} nm)")
    d_text = vals.get("d", pos[1] if len(pos) > 1 else None)
    if d_text is None:
        raise OpticsError(f"'{tok}': a layer needs a thickness d in nm.")
    try:
        d = float(d_text)
    except ValueError:
        raise OpticsError(f"'{tok}': the thickness '{d_text}' is not a number (nm).") from None
    if d < 0:
        raise OpticsError("A layer thickness cannot be negative.")
    return Layer(n, d, f"n={n_text}, d={d:g} nm")


def _split_top(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth == 0 and ch in ",;\n":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def parse_stack(text: str, lambda0: float = 550.0) -> list[Layer]:
    """Layers from the incident side. An empty text is a bare interface (no layers)."""
    if lambda0 <= 0:
        raise OpticsError("The design wavelength must be positive.")
    out: list[Layer] = []
    for tok in _split_top(text or ""):
        m = re.fullmatch(r"\((.*)\)\s*[x×*]\s*(\d+)", tok, flags=re.S)
        if m:
            reps = int(m.group(2))
            if not 1 <= reps <= MAX_LAYERS:
                raise OpticsError(f"A repetition count must be between 1 and {MAX_LAYERS}.")
            inner = parse_stack(m.group(1), lambda0)
            out.extend(inner * reps)
        else:
            out.append(_parse_layer(tok, lambda0))
        if len(out) > MAX_LAYERS:
            raise OpticsError(f"At most {MAX_LAYERS} layers are supported.")
    return out


# ------------------------------------------------------------------------------------------ the transfer-matrix method

def _cos_theta(n_j: complex, sin_theta0_n0: complex) -> np.ndarray:
    s = sin_theta0_n0 / n_j
    c = np.sqrt(1 - s ** 2 + 0j)
    return np.where((n_j * c).imag < -1e-15, -c, c)


def _admittance(n_j: complex, c: np.ndarray, pol: str) -> np.ndarray:
    return n_j * c if pol == "s" else n_j / np.where(np.abs(c) < 1e-15, 1e-15, c)


@dataclass
class FilmResult:
    r: np.ndarray
    t: np.ndarray
    R: np.ndarray
    T: np.ndarray
    A: np.ndarray
    matrix: np.ndarray            # the stack's characteristic matrix, shape (..., 2, 2)


def stack_response(n0: float, layers: list[Layer], ns: complex, wavelength: np.ndarray | float, theta0_deg: np.ndarray | float = 0.0, pol: str = "s") -> FilmResult:
    """Reflection and transmission of the stack for arrays of wavelength (nm) and/or incidence angle (broadcast together)."""
    if pol not in ("s", "p"):
        raise OpticsError("Polarization must be 's' or 'p'.")
    if n0 <= 0 or complex(ns).real <= 0:
        raise OpticsError("The incident and substrate indices must be positive.")
    lam = np.asarray(wavelength, dtype=float)
    th = np.radians(np.asarray(theta0_deg, dtype=float))
    lam, th = np.broadcast_arrays(lam, th)
    if np.any(lam <= 0):
        raise OpticsError("Wavelengths must be positive.")
    sin0 = n0 * np.sin(th)
    c0 = np.sqrt(1 - (sin0 / n0) ** 2 + 0j)
    eta0 = _admittance(n0, c0, pol)
    m = np.zeros(lam.shape + (2, 2), dtype=complex)
    m[..., 0, 0] = 1
    m[..., 1, 1] = 1
    for layer in layers:
        c = _cos_theta(layer.n, sin0)
        eta = _admittance(layer.n, c, pol)
        delta = 2 * np.pi * layer.n * layer.d * c / lam
        cd, sd = np.cos(delta), np.sin(delta)
        mj = np.zeros_like(m)
        mj[..., 0, 0] = cd
        mj[..., 0, 1] = -1j * sd / eta                 # −i: waves exp[i(kz − ωt)] with n = n' + iκ (Macleod's +i belongs to n − iκ)
        mj[..., 1, 0] = -1j * eta * sd
        mj[..., 1, 1] = cd
        m = m @ mj
    cs = _cos_theta(complex(ns), sin0)
    etas = _admittance(complex(ns), cs, pol)
    b = m[..., 0, 0] + m[..., 0, 1] * etas
    cc = m[..., 1, 0] + m[..., 1, 1] * etas
    r = (eta0 * b - cc) / (eta0 * b + cc)
    t = 2 * eta0 / (eta0 * b + cc)
    refl = np.abs(r) ** 2
    trans = (etas.real / eta0.real) * np.abs(t) ** 2
    return FilmResult(r, t, refl, trans, 1 - refl - trans, m)


# ------------------------------------------------------------------------------------------ closed forms used as independent checks

def fresnel(n0: float, n1: complex, theta0_deg: float, pol: str) -> tuple[complex, float, float]:
    """(r, R, T) of a single interface by the textbook formulas (no matrices)."""
    th = math.radians(theta0_deg)
    s1 = n0 * math.sin(th) / n1
    c1 = np.sqrt(1 - s1 ** 2 + 0j)
    if (n1 * c1).imag < 0:
        c1 = -c1
    c0 = math.cos(th)
    r = (n0 * c0 - n1 * c1) / (n0 * c0 + n1 * c1) if pol == "s" else (n1 * c0 - n0 * c1) / (n1 * c0 + n0 * c1)
    refl = abs(r) ** 2
    if (n1 * c1).imag > 1e-12 and abs((n1 * c1).real) < 1e-12:        # evanescent: all the light is reflected
        return complex(r), float(refl), 0.0
    return complex(r), float(refl), float(1 - refl)                    # lossless interface: what is not reflected is transmitted


def brewster_angle(n0: float, n1: float) -> float:
    return math.degrees(math.atan2(n1, n0))


def critical_angle(n0: float, n1: float) -> float | None:
    return math.degrees(math.asin(n1 / n0)) if n0 > n1 else None


def ar_ideal_index(n0: float, ns: float) -> float:
    return math.sqrt(n0 * ns)


def quarter_wave_reflectance(n0: float, n1: float, ns: float) -> float:
    return ((n0 * ns - n1 ** 2) / (n0 * ns + n1 ** 2)) ** 2


def bragg_stack(n_high: float, n_low: float, pairs: int, lambda0: float, high_first: bool = True) -> list[Layer]:
    if pairs < 1:
        raise OpticsError("A Bragg mirror needs at least one pair.")
    if n_high <= n_low:
        raise OpticsError("n_high must be larger than n_low.")
    h = Layer(complex(n_high), lambda0 / (4 * n_high), f"H n={n_high:g}")
    l = Layer(complex(n_low), lambda0 / (4 * n_low), f"L n={n_low:g}")
    return ([h, l] if high_first else [l, h]) * pairs


def bragg_peak_reflectance(n_high: float, n_low: float, pairs: int, n0: float, ns: float, high_first: bool = True) -> float:
    """R at the design wavelength of (HL)^N (H next to the incident medium): Y = (n_H/n_L)^{2N} n_s, R = ((n0 − Y)/(n0 + Y))²."""
    ratio = (n_high / n_low) ** (2 * pairs)
    y = ratio * ns if high_first else ns / ratio
    return ((n0 - y) / (n0 + y)) ** 2


def bragg_fractional_bandwidth(n_high: float, n_low: float) -> float:
    """Δω/ω₀ of the first stop band of a quarter-wave stack at normal incidence."""
    return 4 / math.pi * math.asin((n_high - n_low) / (n_high + n_low))


# ------------------------------------------------------------------------------------------ Bloch bands of a periodic stack

@dataclass
class Bands:
    frequency: np.ndarray            # normalised frequency Λ/λ (Λ = the period)
    half_trace: np.ndarray           # (A + D)/2 of the unit cell
    bloch_phase: np.ndarray          # K Λ in [0, π] where propagating, NaN in a gap
    allowed: np.ndarray              # bool
    gaps: list[tuple[float, float]]  # (low, high) in Λ/λ
    period: float


def unit_cell_matrix(n0: float, cell: list[Layer], wavelength: np.ndarray | float, theta0_deg: float = 0.0, pol: str = "s") -> np.ndarray:
    """The unit cell's characteristic matrix (the stack_response matrix with no substrate involved)."""
    return stack_response(n0, cell, complex(1.0), wavelength, theta0_deg, pol).matrix


def band_structure(n0: float, cell: list[Layer], theta0_deg: float = 0.0, pol: str = "s", f_max: float = 1.2, points: int = 1500) -> Bands:
    """cos(KΛ) = (A + D)/2 of the unit cell: allowed bands where |(A + D)/2| ≤ 1, gaps where it exceeds 1."""
    if not cell:
        raise OpticsError("The unit cell needs at least one layer.")
    period = sum(layer.d for layer in cell)
    if period <= 0:
        raise OpticsError("The unit cell has zero thickness.")
    f = np.linspace(f_max / points, f_max, points)
    lam = period / f
    m = unit_cell_matrix(n0, cell, lam, theta0_deg, pol)
    half = ((m[..., 0, 0] + m[..., 1, 1]) / 2)
    if np.max(np.abs(half.imag)) > 1e-8 * max(1.0, np.max(np.abs(half.real))):
        raise OpticsError("Band structure needs a lossless cell (real indices).")
    h = half.real
    allowed = np.abs(h) <= 1
    phase = np.where(allowed, np.arccos(np.clip(h, -1, 1)), np.nan)
    gaps: list[tuple[float, float]] = []
    start = None
    for i, ok in enumerate(allowed):
        if not ok and start is None:
            start = f[i]
        if ok and start is not None:
            gaps.append((float(start), float(f[i - 1])))
            start = None
    if start is not None:
        gaps.append((float(start), float(f[-1])))
    return Bands(f, h, phase, allowed, gaps, period)


# ------------------------------------------------------------------------------------------ checks on a computed stack

@dataclass
class StackAnalysis:
    wavelengths: np.ndarray
    R: dict[str, np.ndarray]
    T: dict[str, np.ndarray]
    A: dict[str, np.ndarray]
    theta: float
    lossless: bool
    checks: CheckList = field(default_factory=CheckList)


def analyse_stack(n0: float, layers: list[Layer], ns: complex, wavelengths: np.ndarray, theta0_deg: float = 0.0) -> StackAnalysis:
    """Spectra for s and p (and their average) with the checks that hold for ANY stack."""
    res = {p: stack_response(n0, layers, ns, wavelengths, theta0_deg, p) for p in ("s", "p")}
    lossless = all(abs(layer.n.imag) < 1e-15 for layer in layers) and abs(complex(ns).imag) < 1e-15
    out = StackAnalysis(wavelengths, {p: res[p].R for p in res}, {p: res[p].T for p in res}, {p: res[p].A for p in res}, theta0_deg, lossless)
    out.R["avg"] = 0.5 * (res["s"].R + res["p"].R)
    out.T["avg"] = 0.5 * (res["s"].T + res["p"].T)
    out.A["avg"] = 0.5 * (res["s"].A + res["p"].A)
    cl = out.checks
    cl.add("0 ≤ R ≤ 1 and 0 ≤ T ≤ 1 everywhere", bool(all(np.all(x > -1e-9) and np.all(x < 1 + 1e-9) for x in (res["s"].R, res["p"].R, res["s"].T, res["p"].T))), "reflectance and transmittance are probabilities")
    if lossless:
        dev = max(float(np.max(np.abs(res[p].R + res[p].T - 1))) for p in res)
        cl.add("lossless stack: R + T = 1 (energy conservation)", dev <= 1e-9, f"largest |R + T − 1| = {dev:.1e}")
        if layers:
            det = max(float(np.max(np.abs(np.linalg.det(res[p].matrix) - 1))) for p in res)
            cl.add("lossless stack: det M = 1", det <= 1e-9, f"largest |det M − 1| = {det:.1e}")
        # reciprocity: send the light from the substrate side through the reversed stack
        sin_s = n0 * math.sin(math.radians(theta0_deg)) / complex(ns).real
        if abs(sin_s) < 1 - 1e-9 and layers:
            th_back = math.degrees(math.asin(sin_s))
            back = {p: stack_response(complex(ns).real, list(reversed(layers)), complex(n0), wavelengths, th_back, p) for p in ("s", "p")}
            dev = max(float(np.max(np.abs(back[p].T - res[p].T))) for p in res)
            cl.add("reciprocity: the same T from the substrate side through the reversed stack", dev <= 1e-9, f"largest difference {dev:.1e}")
    else:
        cl.add("absorption is non-negative (A ≥ 0)", bool(all(np.all(res[p].A > -1e-9) for p in res)), f"smallest A = {min(float(np.min(res[p].A)) for p in res):.2e}")
    if abs(theta0_deg) < 1e-12:
        dev = float(np.max(np.abs(res["s"].R - res["p"].R)))
        cl.add("at normal incidence s and p are identical", dev <= 1e-9, f"largest |R_s − R_p| = {dev:.1e}")
    if not layers and lossless:
        # a bare interface against the Fresnel formulas (the wavelength does not matter)
        ok = True
        worst = 0.0
        for p in ("s", "p"):
            _, rf, _ = fresnel(n0, complex(ns), theta0_deg, p)
            worst = max(worst, abs(rf - float(res[p].R.reshape(-1)[0])))
        ok = worst <= 1e-9
        cl.add("a bare interface matches the Fresnel formulas", ok, f"largest |R − R_Fresnel| = {worst:.1e}")
    return out


def check_special_cases(n0: float, ns: float, wavelength0: float = 550.0) -> CheckList:
    """The textbook identities, recomputed from scratch through the transfer-matrix code (a self-test, shown on the page)."""
    cl = CheckList()
    # Brewster
    if ns != n0:
        tb = brewster_angle(n0, ns)
        rp = float(stack_response(n0, [], complex(ns), wavelength0, tb, "p").R)
        cl.add(f"Brewster's angle {tb:.4g}°: R_p = 0 at the interface {n0:g} → {ns:g}", rp < 1e-12, f"R_p = {rp:.1e}")
    ca = critical_angle(n0, ns)
    if ca is not None:
        beyond = stack_response(n0, [], complex(ns), wavelength0, min(89.0, ca + 1.0), "s")
        cl.add(f"total internal reflection beyond the critical angle {ca:.4g}°: R = 1, T = 0", abs(float(beyond.R) - 1) < 1e-9 and float(beyond.T) < 1e-9, f"R = {float(beyond.R):.12f}")
    # quarter-wave AR
    n1 = ar_ideal_index(n0, ns)
    layer = Layer(complex(n1), wavelength0 / (4 * n1))
    r0 = float(stack_response(n0, [layer], complex(ns), wavelength0, 0.0, "s").R)
    cl.add(f"quarter-wave coating with n = √(n₀ n_s) = {n1:.4g}: R = 0 at the design wavelength", r0 < 1e-12, f"R = {r0:.1e}")
    other = 1.0 + 0.5 * (n0 + ns)
    lay2 = Layer(complex(other), wavelength0 / (4 * other))
    r2 = float(stack_response(n0, [lay2], complex(ns), wavelength0, 0.0, "s").R)
    cl.add(f"quarter-wave layer with n = {other:.4g}: R = ((n₀n_s − n²)/(n₀n_s + n²))²", abs(r2 - quarter_wave_reflectance(n0, other, ns)) < 1e-12, f"R = {r2:.8f}")
    return cl


def check_bragg(n_high: float, n_low: float, pairs: int, lambda0: float, n0: float, ns: float) -> CheckList:
    cl = CheckList()
    st = bragg_stack(n_high, n_low, pairs, lambda0)
    r = float(stack_response(n0, st, complex(ns), lambda0, 0.0, "s").R)
    want = bragg_peak_reflectance(n_high, n_low, pairs, n0, ns)
    cl.add(f"peak reflectance of (HL)^{pairs} matches ((n₀ − Y)/(n₀ + Y))², Y = (n_H/n_L)^{2 * pairs} n_s", abs(r - want) < 1e-9, f"transfer matrix {r:.10f}, closed form {want:.10f}")
    bands = band_structure(n0, st[:2], 0.0, "s", f_max=1.5, points=6000)
    f0 = (st[0].d + st[1].d) / lambda0                       # Λ/λ0 at the design wavelength (centre of the first gap)
    gap = next((g for g in bands.gaps if g[0] < f0 < g[1]), None)
    if gap is not None:
        width = (gap[1] - gap[0]) / f0
        theory = bragg_fractional_bandwidth(n_high, n_low)
        cl.add("stop-band width from the Bloch condition matches (4/π) arcsin((n_H − n_L)/(n_H + n_L))", abs(width - theory) < 5e-3, f"Δω/ω₀ = {width:.4f} (closed form {theory:.4f})")
        centre = 0.5 * (gap[0] + gap[1])
        cl.add("the first gap is centred on the design wavelength", abs(centre - f0) / f0 < 5e-3, f"gap centre at Λ/λ = {centre:.4f}, design Λ/λ₀ = {f0:.4f}")
    else:
        cl.add("the design wavelength lies inside a stop band", False, "no gap found around Λ/λ₀")
    return cl
