"""
Band structure, part 2: BERRY PHASES AND TOPOLOGY -- Streamlit-free.

THE QUANTITIES (periodic gauge, occupied bands n = 1 … N_occ):
  * ZAK PHASE (1-D): γ = −Im ln Π_j det ⟨u_a(k_j)|u_b(k_{j+1})⟩ around the Brillouin zone: gauge invariant (the determinant of the overlap matrix removes both the phase and the mixing of the occupied
    bands), defined mod 2π. With inversion symmetry it is 0 or π; for a chiral two-band chain the WINDING NUMBER ν = (1/2π)∮ d arg H_01(k) is an integer and γ = π ν mod 2π.
  * CHERN NUMBER (2-D): the Fukui–Hatsugai–Suzuki lattice formula: link variables U_μ(k) = det⟨u(k)|u(k + μ)⟩ normalised to modulus 1, plaquette fluxes Φ = −Im ln(U1(k) U2(k+1̂) / (U1(k+2̂) U2(k))) in
    the principal branch, C = ΣΦ/2π. BY CONSTRUCTION this sum is an exact integer once every |Φ| < π, so "it is an integer" is not a test; the tests are listed below.
  * for a TWO-BAND model H = d0 + d·σ a second, eigenvector-free route: the solid angle swept by d̂(k) on the Brillouin torus, C_lower = (1/4π) Σ (signed solid angles of the plaquettes, in
    Van Oosterom–Strackee form), with C_upper = −C_lower.

CHECKS THAT DO TEST SOMETHING:
  * the eigenvector route (FHS) and the d̂ route (no eigenvectors at all) agree, and both are the same on a grid twice as fine (the grid is fine enough);
  * every plaquette flux is below π (otherwise the lattice formula is not trustworthy and the page says so);
  * the gap stays open: the invariant is only defined while it does, and a SCAN over a parameter shows that C changes exactly where the gap closes (and the known critical values: QWZ at m = 0, ±2;
    Haldane at |M| = 3√3 t₂ |sin φ|; SSH at v = w);
  * BULK–BOUNDARY CORRESPONDENCE: an open SSH chain has 2ν states inside the gap, localised at the ends; a ribbon of a Chern insulator has |C| net edge branches crossing the gap on one edge
    (counted from the real-space ribbon spectrum, which uses none of the Berry machinery);
  * the Zak phase of a chiral chain equals π times the winding number, and the winding number is an integer.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from math_rep.modules.band_tb import BandError, TBModel, gaps, ribbon_hamiltonian, uniform_grid
from math_rep.modules.band_tb import open_chain_spectrum as _open_chain
from math_rep.modules.quantum_common import CheckList


def _occupied(model: TBModel, filling: int) -> list[int]:
    if not 1 <= filling < model.m:
        raise BandError(f"The number of occupied bands must be between 1 and {model.m - 1}.")
    return list(range(filling))


# ------------------------------------------------------------------------------------------ 1-D: Zak phase and winding

def zak_phase(model: TBModel, filling: int = 1, nk: int = 600) -> float:
    """The Zak phase of the lowest `filling` bands, in (−π, π]."""
    if model.dim != 1:
        raise BandError("The Zak phase is defined for 1-D models.")
    occ = _occupied(model, filling)
    f = uniform_grid(1, nk)
    _, v = np.linalg.eigh(model.bloch(f))
    u = v[:, :, occ]
    nxt = np.roll(u, -1, axis=0)
    ov = np.einsum("nia,nib->nab", np.conj(u), nxt)
    det = np.linalg.det(ov)
    return float(-np.angle(np.prod(det / np.abs(det))))


def winding_number(model: TBModel, nk: int = 2000) -> float | None:
    """ν = (1/2π) ∮ d arg H_01(k) for a two-orbital chiral chain (zero diagonal); None when the model is not of that kind."""
    if model.dim != 1 or model.m != 2:
        return None
    h = model.bloch(uniform_grid(1, nk))
    if np.abs(h[:, 0, 0]).max() > 1e-12 or np.abs(h[:, 1, 1]).max() > 1e-12:
        return None
    z = h[:, 0, 1]
    if np.abs(z).min() < 1e-9:
        return float("nan")
    ang = np.angle(np.roll(z, -1) / z)
    return float(np.sum(ang) / (2 * math.pi))


# ------------------------------------------------------------------------------------------ 2-D: Chern number

@dataclass
class ChernResult:
    chern: float
    chern_solid_angle: float | None
    chern_fine: float
    max_flux: float
    min_gap: float
    nk: int
    curvature: np.ndarray                    # Berry curvature on the plaquettes (flux / area), shape (nk, nk)
    flux: np.ndarray
    gapped: bool
    checks: CheckList = field(default_factory=CheckList)


def _link(u: np.ndarray, axis: int) -> np.ndarray:
    nxt = np.roll(u, -1, axis=axis)
    ov = np.einsum("xyia,xyib->xyab", np.conj(u), nxt)
    det = np.linalg.det(ov)
    return det / np.maximum(np.abs(det), 1e-300)


def _fhs(model: TBModel, occ: list[int], nk: int) -> tuple[float, np.ndarray]:
    f = uniform_grid(2, nk)
    _, v = np.linalg.eigh(model.bloch(f))
    u = v[:, :, occ].reshape(nk, nk, model.m, len(occ))
    u1, u2 = _link(u, 0), _link(u, 1)
    phase = u1 * np.roll(u2, -1, axis=0) / (np.roll(u1, -1, axis=1) * u2)
    flux = -np.angle(phase)
    return float(flux.sum() / (2 * math.pi)), flux


def _solid_angle_chern(model: TBModel, nk: int) -> float | None:
    """C of the lower band of a two-band model from the solid angle swept by d̂(k) (no eigenvectors)."""
    if model.m != 2:
        return None
    h = model.bloch(uniform_grid(2, nk))
    d = np.stack([h[:, 0, 1].real, -h[:, 0, 1].imag, (h[:, 0, 0] - h[:, 1, 1]).real / 2], axis=1)
    n = np.linalg.norm(d, axis=1)
    if n.min() < 1e-9:
        return None
    d = (d / n[:, None]).reshape(nk, nk, 3)
    a, b = d, np.roll(d, -1, axis=0)
    c, e = np.roll(b, -1, axis=1), np.roll(d, -1, axis=1)

    def tri(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        num = np.einsum("xyi,xyi->xy", p, np.cross(q, r))
        den = 1 + np.einsum("xyi,xyi->xy", p, q) + np.einsum("xyi,xyi->xy", q, r) + np.einsum("xyi,xyi->xy", r, p)
        return 2 * np.arctan2(num, den)

    return float((tri(a, b, c) + tri(a, c, e)).sum() / (4 * math.pi))


def chern_number(model: TBModel, filling: int = 1, nk: int = 40) -> ChernResult:
    if model.dim != 2:
        raise BandError("The Chern number is defined for 2-D models.")
    if nk < 6 or nk > 400:
        raise BandError("Use between 6 and 400 k points per direction.")
    occ = _occupied(model, filling)
    g = gaps(model, filling, 60)
    c, flux = _fhs(model, occ, nk)
    c2, _ = _fhs(model, occ, 2 * nk) if 2 * nk <= 400 else (float("nan"), flux)
    sa = _solid_angle_chern(model, nk) if filling == 1 and model.m == 2 else None
    area = (1.0 / nk) ** 2
    res = ChernResult(c, sa, c2, float(np.abs(flux).max()), g.direct, nk, flux / area, flux, g.direct > 1e-6)
    ck = res.checks
    if not res.gapped:
        ck.add("the occupied and empty bands are separated by a gap", False, f"the direct gap is {g.direct:.2e}: the Chern number is not defined where the bands touch")
        return res
    ck.add("every plaquette flux is below π (the lattice formula is reliable)", res.max_flux < math.pi - 1e-3, f"largest |Φ| = {res.max_flux:.3f} rad on {nk} × {nk} plaquettes")
    ck.add("C comes out as an integer (exact by construction once |Φ| < π)", abs(c - round(c)) < 1e-9, f"C = {c:.12f}")
    if not math.isnan(c2):
        ck.add(f"the Chern number is unchanged on a grid twice as fine ({2 * nk} × {2 * nk})", abs(c - c2) < 1e-9, f"{c:.6f} against {c2:.6f}")
    if sa is not None:
        ck.add("the eigenvector (FHS) route and the d̂ solid-angle route (no eigenvectors) agree", abs(c - sa) < 1e-6 and abs(sa - round(sa)) < 1e-6, f"FHS {c:.8f}, solid angle {sa:.8f}")
    return res


@dataclass
class Scan:
    values: np.ndarray
    chern: np.ndarray
    gap: np.ndarray
    changes_at: list[float]
    checks: CheckList


def chern_scan(build, values: np.ndarray, filling: int = 1, nk: int = 30, expected_critical: list[float] | None = None) -> Scan:
    """C and the direct gap as one parameter varies. C may only change between two values where the gap is small, and it must change across each expected critical value."""
    cs, gp = [], []
    for v in values:
        model = build(float(v))
        g = gaps(model, filling, 50).direct
        gp.append(g)
        cs.append(chern_number(model, filling, nk).chern if g > 1e-3 else float("nan"))
    cs_a, gp_a = np.array(cs), np.array(gp)
    ck = CheckList()
    changes = []
    bad = []
    valid = [i for i in range(len(values)) if not math.isnan(cs_a[i])]
    for i0, i1 in zip(valid[:-1], valid[1:]):
        if round(cs_a[i0]) != round(cs_a[i1]):
            changes.append(float(0.5 * (values[i0] + values[i1])))
            if i1 == i0 + 1 and min(gp_a[i0], gp_a[i1]) > 0.35 * np.nanmax(gp_a):
                bad.append(float(values[i0]))
    ck.add("C changes only between parameter values where the gap is small (it cannot change while the gap is open)", not bad,
           f"{len(changes)} change(s), at {', '.join(f'{c:.3g}' for c in changes) or 'none'}" + (f"; changed with a large gap near {bad}" if bad else ""))
    if expected_critical:
        step = float(np.max(np.diff(values)))
        for c0 in expected_critical:
            idx = int(np.argmin(np.abs(values - c0)))
            ck.add(f"the gap closes (to within the scan resolution) at the known critical value {c0:.4g}", gp_a[idx] < 0.5 * float(np.nanmax(gp_a)) and float(np.min(np.abs(np.array(changes) - c0), initial=np.inf)) <= 1.01 * step,
                   f"gap at the nearest scan point {gp_a[idx]:.3g}, C changes within one step of it" if changes else "no change of C found")
    return Scan(values, cs_a, gp_a, changes, ck)


# ------------------------------------------------------------------------------------------ bulk-boundary correspondence

@dataclass
class EdgeStates1D:
    energies: np.ndarray                    # eigenvalues inside the bulk gap
    localisation: np.ndarray                # weight on the outer 15 % of cells at the two ends
    spectrum: np.ndarray
    gap_window: tuple[float, float]
    n_in_gap: int


def open_chain_edge_states(model: TBModel, filling: int = 1, n_cells: int = 60) -> EdgeStates1D:
    if model.dim != 1:
        raise BandError("Use a 1-D model.")
    g = gaps(model, filling, 1500)
    window = (g.vbm, g.cbm)
    e, v = _open_chain(model, n_cells)
    inside = (e > window[0] + 1e-6) & (e < window[1] - 1e-6)
    ends = max(2, int(0.15 * n_cells))
    w = np.abs(v) ** 2
    cells = np.arange(len(e)) // model.m
    loc = np.array([w[(cells < ends) | (cells >= n_cells - ends), k].sum() for k in np.flatnonzero(inside)])
    return EdgeStates1D(e[inside], loc, e, window, int(inside.sum()))


def check_zak_and_edges(model: TBModel, filling: int = 1) -> CheckList:
    ck = CheckList()
    z = zak_phase(model, filling)
    z2 = zak_phase(model, filling, 1500)
    ck.add("the Zak phase does not change with the k mesh (gauge invariant, converged)", abs(math.remainder(z - z2, 2 * math.pi)) < 1e-6, f"γ = {z:.8f} rad with 600 points, {z2:.8f} with 1500")
    nu = winding_number(model)
    if nu is not None and not math.isnan(nu):
        ck.add("the winding number of H₀₁(k) is an integer", abs(nu - round(nu)) < 1e-9, f"ν = {nu:.10f}")
        ck.add("the Zak phase is π ν (mod 2π) for a chiral chain", abs(math.remainder(z - math.pi * round(nu), 2 * math.pi)) < 1e-6, f"γ = {z:.6f}, π ν = {math.pi * round(nu):.6f}")
    g = gaps(model, filling, 1500)
    ck.add("the bulk is gapped", g.direct > 1e-6, f"direct gap {g.direct:.4g}")
    if g.direct > 1e-6:
        es = open_chain_edge_states(model, filling)
        if nu is not None and not math.isnan(nu):
            ck.add("bulk–boundary correspondence: an open chain has 2|ν| states in the gap", es.n_in_gap == 2 * abs(round(nu)), f"{es.n_in_gap} state(s) in the gap ({es.gap_window[0]:.4g}, {es.gap_window[1]:.4g}); |ν| = {abs(round(nu))}")
            if es.n_in_gap:
                ck.add("those states are localised at the ends of the chain", bool(np.all(es.localisation > 0.9)), f"weight on the outer 15 % of the chain: {', '.join(f'{x:.3f}' for x in es.localisation)}")
    return ck


@dataclass
class EdgeCount2D:
    kappa: np.ndarray
    bands: np.ndarray                       # (nk, n)
    bottom_weight: np.ndarray               # (nk, n)
    top_weight: np.ndarray
    net_bottom: int
    net_top: int
    fermi: float
    crossings: list[tuple[float, int, str]]


def ribbon_edge_count(model: TBModel, filling: int = 1, width: int = 16, nk: int = 240, fermi: float | None = None) -> EdgeCount2D:
    """Signed crossings of a ribbon's edge states through the middle of the bulk gap, edge by edge."""
    if model.dim != 2:
        raise BandError("A ribbon needs a 2-D model.")
    g = gaps(model, filling, 80)
    if g.direct < 1e-6 or g.indirect <= 0:
        raise BandError("The bulk has no gap, so there are no edge states to count.")
    ef = 0.5 * (g.vbm + g.cbm) + 0.12 * (g.cbm - g.vbm) if fermi is None else fermi         # slightly off the middle: edge states of the two edges often cross the exact middle at the same k
    kappa = np.arange(nk) / nk
    h = ribbon_hamiltonian(model, width, kappa)
    e, v = np.linalg.eigh(h)
    cells = np.arange(model.m * width) // model.m
    near = max(2, width // 4)
    w2 = np.abs(v) ** 2
    bottom = w2[:, cells < near, :].sum(axis=1)
    top = w2[:, cells >= width - near, :].sum(axis=1)
    below = (e < ef).sum(axis=1)
    cross: list[tuple[float, int, str]] = []
    nb = nt = 0
    for j in range(nk):
        j2 = (j + 1) % nk
        d = int(below[j2] - below[j])
        if d == 0:
            continue
        # the state that crosses: the eigenvalue closest to the Fermi level on either side of the step
        n_here, n_next = int(np.argmin(np.abs(e[j] - ef))), int(np.argmin(np.abs(e[j2] - ef)))
        cand = [(abs(e[j, n_here] - ef), j, n_here), (abs(e[j2, n_next] - ef), j2, n_next)]
        _, jj, nn = min(cand)
        sign = -d                                   # one more state below the Fermi level means an eigenvalue crossed downward (negative slope)
        if bottom[jj, nn] > 0.5:
            nb += sign
            cross.append((float(kappa[j]), sign, "bottom"))
        elif top[jj, nn] > 0.5:
            nt += sign
            cross.append((float(kappa[j]), sign, "top"))
        else:
            cross.append((float(kappa[j]), sign, "bulk"))
    return EdgeCount2D(kappa, e, bottom, top, int(nb), int(nt), float(ef), cross)


def check_edges_2d(model: TBModel, c: ChernResult, filling: int = 1, width: int = 16) -> CheckList:
    ck = CheckList()
    if not c.gapped:
        return ck
    allb = model.bands(uniform_grid(2, 40))
    ratio = c.min_gap / max(float(allb.max() - allb.min()), 1e-12)
    if ratio < 0.015:
        ck.add("edge-state count skipped: the gap is under 1.5 % of the bandwidth", True, f"the edge states would reach more than 80 cells into the bulk (gap/bandwidth = {ratio:.4f}); the Chern number above is still valid")
        return ck
    width = int(np.clip(8.0 / max(ratio, 1e-3), width, 80))                  # an edge state reaches about (bandwidth/gap) cells into the bulk: the ribbon must be wider than that
    ec = ribbon_edge_count(model, filling, width)
    n_int = int(round(c.chern))
    ck.add("bulk–boundary correspondence: the net number of edge branches on one edge equals |C|", abs(ec.net_bottom) == abs(n_int), f"net crossings: bottom edge {ec.net_bottom:+d}, top edge {ec.net_top:+d}; |C| = {abs(n_int)} (ribbon of {width} cells)")
    ck.add("the two edges carry opposite chirality (a ribbon has no net current)", ec.net_bottom + ec.net_top == 0, f"{ec.net_bottom:+d} and {ec.net_top:+d}")
    bulk = [c_ for c_ in ec.crossings if c_[2] == "bulk"]
    ck.add("no bulk state crosses the middle of the gap", not bulk, f"{len(bulk)} crossing(s) of bulk character")
    return ck


# ------------------------------------------------------------------------------------------ known results to compare with

def known_chern(model: TBModel) -> int | None:
    """|C| from the closed-form phase diagram of the preset (None when there is no closed form)."""
    if model.name == "Qi–Wu–Zhang model":
        m = abs(model.params["m"])
        return None if min(abs(m), abs(m - 2)) < 1e-9 else (1 if 0 < m < 2 else 0)
    if model.name == "Haldane model":
        p = model.params
        if abs(p["t2"]) > abs(p["t"]) / 3 + 1e-12:
            return None
        crit = 3 * math.sqrt(3) * abs(p["t2"]) * abs(math.sin(p["phi"]))
        return None if abs(abs(p["M"]) - crit) < 1e-9 else (1 if abs(p["M"]) < crit else 0)
    return None


def known_winding(model: TBModel) -> int | None:
    if model.name == "SSH chain":
        v, w = model.params["v"], model.params["w"]
        return None if abs(v - w) < 1e-12 else (1 if w > v else 0)
    return None
