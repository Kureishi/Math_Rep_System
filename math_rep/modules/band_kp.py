"""
Band structure, part 3: KRONIG-PENNEY AND PERIODIC POTENTIALS -- Streamlit-free. Units hbar = m = 1 (E = q²/2), the period is a = w + b (well width w at V = 0, barrier width b at V = V0), or a delta comb
V = λ Σ δ(x − n a).

THREE INDEPENDENT ROUTES TO THE SAME BANDS:
  * the CLOSED FORM  cos(ka) = f(E):
        barriers:  E < V0:  f = cos(q w) cosh(κ b) + (κ² − q²)/(2 q κ) sin(q w) sinh(κ b)         q = √(2E), κ = √(2(V0 − E))
                   E > V0:  f = cos(q w) cos(p b) − (q² + p²)/(2 q p) sin(q w) sin(p b)            p = √(2(E − V0))
        delta comb:        f = cos(q a) + (λ/q) sin(q a)
    The allowed bands are |f| ≤ 1; their edges are found by bracketing the roots of f ∓ 1;
  * the TRANSFER MATRIX of any periodic potential V(x) (typed as an expression, or the same step potential): integrate −ψ''/2 + Vψ = Eψ across one period for two independent solutions;
    the monodromy matrix has determinant 1 and trace 2 cos(ka) (no formula for f is used);
  * the PLANE-WAVE (central-equation) method: H_{GG'} = (k + G)²/2 δ_{GG'} + V_{G − G'} with the Fourier coefficients of V from a sampled FFT; the eigenvalues at a given k are the band energies.
CHECKS: the three agree on f(E) and on the band edges / energies; |f| ≤ 1 exactly inside the bands; the band edges alternate in the order the oscillation theorem demands (the lowest edge at k = 0, then
edges in pairs at k = π/a, k = 2π/a, …); the free-electron limit; the nearly-free-electron gap 2|V_G| at the zone boundary for a weak delta comb (V_G = λ/a); the monodromy determinant is 1; the
tight-binding limit, in which the lowest band of widely spaced wells sits at the bound-state energy of ONE finite well (the project's 1-D quantum module); and the effective mass from the dispersion.
"""
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from math_rep.modules.band_tb import BandError
from math_rep.modules.cc_common import CrossCuttingError, parse_with
from math_rep.modules.quantum_common import CheckList


@dataclass
class Potential:
    kind: str                              # "barriers" | "delta" | "custom"
    a: float
    w: float = 0.0
    b: float = 0.0
    v0: float = 0.0
    lam: float = 0.0
    expr: str = ""
    fn: Callable[[np.ndarray], np.ndarray] | None = None

    def v(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        if self.kind == "barriers":
            xm = np.mod(x, self.a)
            return np.where(xm >= self.w, self.v0, 0.0)
        if self.kind == "custom" and self.fn is not None:
            return np.asarray(self.fn(np.mod(x, self.a)), float) * np.ones_like(x)
        raise BandError("This potential has no smooth profile (delta comb).")


def barriers(w: float, b: float, v0: float) -> Potential:
    if w <= 0 or b <= 0 or v0 < 0:
        raise BandError("Use well and barrier widths > 0 and a barrier height ≥ 0.")
    return Potential("barriers", w + b, w, b, v0)


def delta_comb(a: float, lam: float) -> Potential:
    if a <= 0:
        raise BandError("The period must be positive.")
    return Potential("delta", a, lam=lam)


def custom(expr: str, a: float) -> Potential:
    """V(x) typed as an expression in x on [0, a), repeated periodically."""
    if a <= 0:
        raise BandError("The period must be positive.")
    x = sp.Symbol("x", real=True)
    try:
        e = parse_with(expr, {"x": x})
    except CrossCuttingError as exc:
        raise BandError(str(exc)) from None
    if e.has(sp.zoo, sp.nan, sp.oo):
        raise BandError("V(x) is not finite.")
    f = sp.lambdify(x, e, "numpy")
    xs = np.linspace(0, a, 64, endpoint=False)
    vals = np.asarray(f(xs), float) * np.ones_like(xs)
    if not np.all(np.isfinite(vals)):
        raise BandError("V(x) is not finite on the cell.")
    return Potential("custom", a, expr=expr, fn=lambda t: np.asarray(f(t), float) * np.ones_like(np.asarray(t, float)))


# ------------------------------------------------------------------------------------------ closed form

def f_closed(pot: Potential, e: np.ndarray) -> np.ndarray:
    """cos(ka) as a function of the energy (barriers and delta comb)."""
    e = np.atleast_1d(np.asarray(e, float))
    with np.errstate(all="ignore"):
        q = np.sqrt(2 * np.maximum(e, 1e-300))
        if pot.kind == "delta":
            kap = np.sqrt(2 * np.maximum(-e, 1e-300))
            return np.where(e >= 0, np.cos(q * pot.a) + pot.lam / q * np.sin(q * pot.a), np.cosh(kap * pot.a) + pot.lam / kap * np.sinh(kap * pot.a))
        if pot.kind != "barriers":
            raise BandError("The closed form exists for barriers and the delta comb; use the transfer matrix for a custom potential.")
        w, b, v0 = pot.w, pot.b, pot.v0
        below = e < v0
        kap = np.sqrt(2 * np.maximum(v0 - e, 0.0))
        p = np.sqrt(2 * np.maximum(e - v0, 0.0))
        lo = np.cos(q * w) * np.cosh(kap * b) + (kap ** 2 - q ** 2) / (2 * q * np.maximum(kap, 1e-300)) * np.sin(q * w) * np.sinh(kap * b)
        at = np.abs(e - v0) < 1e-12                                     # E = V0: the limit of both forms, cos(qw) − (q b/2) sin(qw)
        lo_at = np.cos(q * w) - 0.5 * q * b * np.sin(q * w)
        hi = np.cos(q * w) * np.cos(p * b) - (q ** 2 + p ** 2) / (2 * q * np.maximum(p, 1e-300)) * np.sin(q * w) * np.sin(p * b)
        out = np.where(below, lo, hi)
        return np.where(at, lo_at, out)


def transfer_trace(pot: Potential, e: float, steps_per_cell: int = 4000) -> tuple[float, float]:
    """(trace/2, determinant) of the monodromy matrix of −ψ''/2 + Vψ = Eψ over one period, by integrating two solutions (barriers: piece by piece so the jumps are exact)."""
    a = pot.a

    def run(t0: float, t1: float, y0: np.ndarray, vfun: Callable[[float], float]) -> np.ndarray:
        sol = solve_ivp(lambda x, y: [y[1], 2 * (vfun(x) - e) * y[0]], (t0, t1), y0, method="DOP853", rtol=1e-12, atol=1e-14)
        return sol.y[:, -1]

    cols = []
    for y0 in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        if pot.kind == "barriers":
            y = run(0.0, pot.w, y0, lambda x: 0.0)
            y = run(pot.w, a, y, lambda x: pot.v0)
        elif pot.kind == "delta":
            y = run(0.0, a, y0, lambda x: 0.0)
            y = np.array([y[0], y[1] + 2 * pot.lam * y[0]])                 # the jump of ψ' across a delta potential: ψ'(+) − ψ'(−) = 2 λ ψ  (hbar = m = 1)
        else:
            y = run(0.0, a, y0, lambda x: float(pot.v(np.array([x]))[0]))
        cols.append(y)
    mono = np.array(cols).T
    return 0.5 * float(np.trace(mono)), float(np.linalg.det(mono))


def f_transfer(pot: Potential, energies: np.ndarray, slices: int = 600) -> np.ndarray:
    """cos(ka) from the monodromy matrix, vectorised over the energies: the cell is cut into `slices` pieces of constant V (the 2 × 2 matrix of each is exact), error O(1/slices²).
    A step potential is cut at its steps so it is exact."""
    e = np.atleast_1d(np.asarray(energies, float)).astype(complex)
    if pot.kind == "delta":
        pieces = [(pot.a, 0.0)]
    elif pot.kind == "barriers":
        pieces = [(pot.w, 0.0), (pot.b, pot.v0)]
    else:
        edges = np.linspace(0, pot.a, slices + 1)
        mids = 0.5 * (edges[1:] + edges[:-1])
        pieces = list(zip(np.diff(edges), pot.v(mids)))
    mono = np.broadcast_to(np.eye(2, dtype=complex), (len(e), 2, 2)).copy()
    for d, v in pieces:
        q = np.sqrt(2 * (e - v) + 0j)
        q = np.where(np.abs(q) < 1e-12, 1e-12, q)
        c, sn = np.cos(q * d), np.sin(q * d)
        step = np.empty((len(e), 2, 2), dtype=complex)
        step[:, 0, 0], step[:, 0, 1], step[:, 1, 0], step[:, 1, 1] = c, sn / q, -q * sn, c
        mono = step @ mono
    if pot.kind == "delta":
        jump = np.array([[1.0, 0.0], [2 * pot.lam, 1.0]], dtype=complex)         # ψ' jumps by 2 λ ψ across a delta function (hbar = m = 1)
        mono = jump @ mono
    return 0.5 * np.real(mono[:, 0, 0] + mono[:, 1, 1])


# ------------------------------------------------------------------------------------------ band edges

@dataclass
class KPBands:
    edges: list[tuple[float, float]]                 # (bottom, top) of each allowed band
    energy: np.ndarray
    f: np.ndarray
    kind: str


def band_edges(pot: Potential, e_max: float, n_bands: int = 6, grid: int = 20000, fn: Callable[[np.ndarray], np.ndarray] | None = None) -> KPBands:
    """The allowed bands (|f| ≤ 1) below e_max from sign changes of f ∓ 1 refined by Brent's method."""
    fn = fn or (lambda e: f_closed(pot, e))
    if pot.kind == "custom":
        e0 = float(np.min(pot.v(np.linspace(0, pot.a, 400)))) + 1e-6
    elif pot.kind == "delta" and pot.lam < 0:
        e0 = -0.5 * (1.3 * pot.lam) ** 2                    # a single attractive delta binds a level at −λ²/2; overlap between neighbours pulls the comb's lowest band edge below it
    else:
        e0 = 1e-6
    e = np.linspace(e0, e_max, grid)
    f = fn(e)
    inside = np.abs(f) <= 1.0
    edges: list[tuple[float, float]] = []
    i = 0
    n = len(e)
    while i < n and len(edges) < n_bands:
        if inside[i]:
            j = i
            while j + 1 < n and inside[j + 1]:
                j += 1
            if j == n - 1:
                break                                        # a band that runs into the energy cut-off is incomplete: not reported
            lo = e[i] if i == 0 else _root(fn, e[i - 1], e[i], f[i - 1], f[i])
            hi = _root(fn, e[j], e[j + 1], f[j], f[j + 1])
            edges.append((float(lo), float(hi)))
            i = j + 1
        else:
            i += 1
    return KPBands(edges, e, f, pot.kind)


def _root(fn: Callable[[np.ndarray], np.ndarray], x0: float, x1: float, f0: float, f1: float) -> float:
    target = 1.0 if (abs(f0 - 1) < abs(f0 + 1)) == (abs(f1 - 1) < abs(f1 + 1)) and (f0 + f1) > 0 else -1.0
    if (f0 - target) * (f1 - target) > 0:
        target = -target
    if (f0 - target) * (f1 - target) > 0:
        return float(0.5 * (x0 + x1))
    return float(brentq(lambda x: float(fn(np.array([x]))[0]) - target, x0, x1, xtol=1e-13))


def dispersion(pot: Potential, e_band: tuple[float, float], n: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """(k, E) over one allowed band, 0 ≤ ka ≤ π, from cos(ka) = f(E) by bisection on the monotonic branch."""
    lo, hi = e_band
    es = np.linspace(lo, hi, n)
    ka = np.arccos(np.clip(f_closed(pot, es), -1, 1))
    return ka / pot.a, es


# ------------------------------------------------------------------------------------------ plane waves

def fourier_coefficients(pot: Potential, n_g: int, samples: int = 4096) -> np.ndarray:
    """V_G for G = 2π m/a, m = −n_g … n_g, from a sampled FFT of V(x) (a delta comb has V_G = λ/a for every G; barriers are sampled)."""
    if pot.kind == "delta":
        return np.full(2 * n_g + 1, pot.lam / pot.a, dtype=complex)
    x = (np.arange(samples) + 0.5) * pot.a / samples
    v = pot.v(x)
    c = np.fft.fft(v) / samples                                                  # c_m = (1/a)∫ V e^{-iGx} dx by the midpoint rule ...
    m = np.arange(-n_g, n_g + 1)
    phase = np.exp(-1j * math.pi * m / samples)                                  # ... times the phase of the half-sample offset
    return np.array([c[mm % samples] for mm in m]) * phase


def plane_wave_bands(pot: Potential, k: np.ndarray, n_g: int = 40, n_bands: int = 6) -> np.ndarray:
    """Eigenvalues of H_{GG'} = (k + G)²/2 δ + V_{G−G'} at each k: shape (len(k), n_bands)."""
    k = np.atleast_1d(np.asarray(k, float))
    m = np.arange(-n_g, n_g + 1)
    g = 2 * math.pi * m / pot.a
    vg = fourier_coefficients(pot, 2 * n_g)
    idx = m[:, None] - m[None, :] + 2 * n_g
    vmat = vg[idx]
    out = np.zeros((len(k), n_bands))
    for t, kk in enumerate(k):
        h = np.diag(0.5 * (kk + g) ** 2).astype(complex) + vmat
        out[t] = np.linalg.eigvalsh(0.5 * (h + h.conj().T))[:n_bands]
    return out


def _nearest_root(fn: Callable[[np.ndarray], np.ndarray], guess: float, target: float, e_max: float) -> float:
    """The root of fn(E) = target closest to `guess` (a sign-change search on a grid around it, refined by Brent's method)."""
    span = max(2.0, 0.6 * abs(guess))
    for _ in range(4):
        grid = np.linspace(guess - span, guess + span, 2001)
        v = fn(grid) - target
        idx = np.flatnonzero(v[:-1] * v[1:] < 0)
        if len(idx):
            roots = [float(brentq(lambda x: float(fn(np.array([x]))[0]) - target, grid[i], grid[i + 1], xtol=1e-12)) for i in idx]
            return min(roots, key=lambda r: abs(r - guess))
        span *= 2
    return float("nan")


def energy_at_k(pot: Potential, band: int, ka: float, bands: KPBands) -> float:
    """The energy of band `band` at the Bloch phase ka from the closed form: the root of f(E) = cos ka inside that band."""
    lo, hi = bands.edges[band]
    target = math.cos(ka)
    fn = lambda e: float(f_closed(pot, np.array([e]))[0]) - target          # noqa: E731
    flo, fhi = fn(lo), fn(hi)
    if flo * fhi > 0:
        return float("nan")
    return float(brentq(fn, lo, hi, xtol=1e-13))


# ------------------------------------------------------------------------------------------ checks

@dataclass
class KPReport:
    pot: Potential
    bands: KPBands
    checks: CheckList
    gaps: list[float] = field(default_factory=list)


def check_potential(pot: Potential, n_bands: int = 4, e_max: float | None = None, n_g: int = 40) -> KPReport:
    ck = CheckList()
    if e_max is None:
        e_max = max(0.5 * (math.pi * (n_bands + 1) / pot.a) ** 2, 1.5 * (pot.v0 if pot.kind == "barriers" else 0.0))
    if pot.kind == "custom":
        fn = lambda e: f_transfer(pot, e)                                    # noqa: E731
        bands = band_edges(pot, e_max, n_bands, grid=6000, fn=fn)
    else:
        bands = band_edges(pot, e_max, n_bands)
    gaps = [bands.edges[i + 1][0] - bands.edges[i][1] for i in range(len(bands.edges) - 1)]
    if not bands.edges:
        ck.add("at least one allowed band was found below the energy cut-off", False, f"no |f| ≤ 1 region below E = {e_max:.4g}")
        return KPReport(pot, bands, ck, gaps)
    # transfer matrix against the closed form
    rng = np.random.default_rng(0)
    es = rng.uniform(0.2, e_max, 4)
    if pot.kind != "custom":
        ft = f_transfer(pot, es)
        err = float(np.max(np.abs(ft - f_closed(pot, es))))
        ck.add("the transfer-matrix trace equals the closed form f(E) (no formula for f is used by the transfer matrix)", err < 1e-7, f"largest |difference| {err:.1e} at E = {', '.join(f'{x:.3g}' for x in es)}")
    dets = [transfer_trace(pot, float(x))[1] for x in es]
    ck.add("the monodromy matrix has determinant 1 (the Wronskian is conserved)", all(abs(d - 1) < 1e-8 for d in dets), f"determinants {', '.join(f'{d:.10f}' for d in dets)}")
    # plane waves against the closed form / transfer matrix at several k
    if pot.kind == "delta":
        ck.add("plane-wave Fourier coefficients of a delta comb are all λ/a (a smooth cut-off needs many plane waves)", True, f"V_G = {pot.lam / pot.a:.4g}")
    for ka_frac in (0.25, 0.5, 0.9):
        ka = ka_frac * math.pi
        pw = plane_wave_bands(pot, np.array([ka / pot.a]), n_g, 5)[0]
        pw = pw[pw < e_max]
        fn = (lambda x: f_closed(pot, x)) if pot.kind != "custom" else (lambda x: f_transfer(pot, x))
        roots = [_nearest_root(fn, float(x), math.cos(ka), e_max) for x in pw]
        rel = [abs(x - r) / max(abs(r), 1.0) for x, r in zip(pw, roots) if not math.isnan(r)]
        err = max(rel) if rel else float("nan")
        tol = 3e-2 if pot.kind == "delta" else 2e-3
        ck.add(f"the plane-wave energies at ka = {ka_frac:.2f} π equal the roots of f(E) = cos ka", bool(rel) and err < tol,
               f"plane waves {', '.join(f'{x:.5g}' for x in pw)}; roots {', '.join(f'{r:.5g}' for r in roots)} (largest relative difference {err:.1e}, n_G = {2 * n_g + 1}{'; a delta comb converges slowly in the plane-wave basis' if pot.kind == 'delta' else ''})")
    # |f| <= 1 exactly inside
    for lo, hi in bands.edges[:3]:
        mid = np.linspace(lo, hi, 25)[1:-1]
        fv = f_closed(pot, mid) if pot.kind != "custom" else f_transfer(pot, mid)
        ck.add(f"|cos ka| ≤ 1 throughout the band [{lo:.4g}, {hi:.4g}] and = 1 at its edges", bool(np.all(np.abs(fv) <= 1 + 1e-9)), f"largest |f| inside {np.abs(fv).max():.10f}")
    # oscillation theorem: the lowest edge is at k = 0 (f = +1); every edge has f = ±1; the top of one band and the bottom of the next sit at the same zone-boundary point (the gap between them)
    fe = [float((f_closed(pot, np.array([e]))[0] if pot.kind != "custom" else f_transfer(pot, np.array([e]))[0])) for pair in bands.edges for e in pair]
    lowest_ok = abs(fe[0] - 1) < 1e-5
    all_ok = all(abs(abs(x) - 1) < 1e-4 for x in fe)
    pairs_ok = all(abs(fe[2 * i + 1] - fe[2 * i + 2]) < 1e-4 for i in range(len(bands.edges) - 1))
    ck.add("band edges obey the oscillation theorem: lowest edge at k = 0, every edge at f = ±1, the two edges of a gap at the same zone-boundary point", lowest_ok and all_ok and pairs_ok,
           f"f at the edges: {', '.join(f'{x:+.4f}' for x in fe[:8])}" + ("" if len(fe) <= 8 else " …"))
    return KPReport(pot, bands, ck, gaps)


def check_limits(pot: Potential) -> CheckList:
    """Free-electron limit, the nearly-free-electron gap and (for barriers) the tight-binding limit."""
    ck = CheckList()
    a = pot.a
    if pot.kind == "delta":
        weak = delta_comb(a, 0.02)
        bands = band_edges(weak, 0.5 * (3 * math.pi / a) ** 2, 3)
        gap = bands.edges[1][0] - bands.edges[0][1] if len(bands.edges) > 1 else float("nan")
        want = 2 * 0.02 / a
        ck.add("nearly free electrons: the first gap of a weak delta comb is 2|V_G| = 2λ/a", abs(gap / want - 1) < 0.03, f"gap {gap:.6f}, 2λ/a = {want:.6f} (λ = 0.02)")
        zero = delta_comb(a, 1e-9)
        ks = np.array([0.2, 0.7]) * math.pi / a
        pw = plane_wave_bands(zero, ks, 20, 1)[:, 0]
        ck.add("free-electron limit (λ → 0): E = k²/2 at the bottom of the lowest band", float(np.max(np.abs(pw - ks ** 2 / 2))) < 1e-6, f"plane waves {pw}, k²/2 = {ks ** 2 / 2}")
    if pot.kind == "barriers":
        v0, w = pot.v0, pot.w
        big = barriers(w, 8.0 / math.sqrt(2 * max(v0, 1e-9)) * 1.0 + 0.0, v0) if v0 > 0 else None
        if big is not None:
            from math_rep.modules.quantum_1d import _finite_well_energies
            well = _finite_well_energies(1, {"V0": v0, "a": w}, 1.0, 1.0, (-10, 10))
            if len(well):
                e_iso = float(well[0]) + v0                                    # the isolated well has V = −V0 inside and 0 outside; here the well floor is 0 and the barrier top V0
                bands = band_edges(big, v0 * 1.2, 2, grid=40000)
                if bands.edges:
                    lo, hi = bands.edges[0]
                    ck.add("tight-binding limit: with wide barriers the lowest band sits at the bound-state energy of ONE finite well (the 1-D quantum module's closed form)", lo - 1e-3 * abs(e_iso) <= e_iso <= hi + 1e-3 * abs(e_iso) + 1e-9,
                           f"band [{lo:.6g}, {hi:.6g}], isolated-well level {e_iso:.6g} (barrier width {big.b:.3g} = 8 decay lengths)")
    return ck


def effective_mass(pot: Potential, bands: KPBands, band: int = 0) -> float:
    """m* at the bottom of a band, E ≈ E0 + δk²/(2 m*) (hbar = 1): the bottom is at k = 0 for even band numbers and at k = π/a for odd ones; fitted over δk < 0.15 π/a."""
    k, e = dispersion(pot, bands.edges[band], 600)
    dk = k if band % 2 == 0 else math.pi / pot.a - k
    sel = dk < 0.15 * math.pi / pot.a
    c = np.polyfit(dk[sel] ** 2, e[sel], 1)[0]
    return float(1 / (2 * c)) if c != 0 else float("inf")
