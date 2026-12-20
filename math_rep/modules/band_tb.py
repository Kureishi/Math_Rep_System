"""
Band structure, part 1: TIGHT-BINDING MODELS -- Streamlit-free, no LLM. Units: hopping amplitudes in the unit you choose (energies come out in the same unit), lattice constant a = 1
unless a preset says otherwise, hbar = 1.

A model is a lattice (1 or 2 primitive vectors), a set of orbitals in the unit cell with on-site energies, and a list of BONDS (i, j, R, t) meaning <i, cell 0| H |j, cell R> = t; the
Hermitian conjugate of every bond is added automatically, so each bond is listed once. The Bloch Hamiltonian in the PERIODIC gauge is
        H_ij(f) = sum_R t_ij(R) exp(2 pi i f.R),         f the crossing in fractions of the reciprocal vectors, H(f + 1) = H(f)  (exactly),
which is the gauge in which the eigenvectors live on the Brillouin-zone torus (what the Chern number needs). The POSITION gauge multiplies each element by exp(i k.(d_j - d_i)); it has the
same eigenvalues (checked) but H(k + G) differs from H(k) by a unitary, which is why the Berry quantities use the periodic one.

PRESETS: monatomic chain, SSH, Rice-Mele, square lattice (nearest and next-nearest), graphene (with a staggered mass), the Haldane model and the Qi-Wu-Zhang model. A CUSTOM model is typed as
lattice vectors, orbitals and bond lines.

WHAT IS COMPUTED: the bands along a high-symmetry path, direct and indirect gaps, effective masses at band edges (finite differences against the closed form for the chain), the density of states
(histogram with Gaussian smoothing on a uniform grid, against the closed forms of the 1-D chain and the 2-D square lattice), and the real-space counterparts: an open chain or ribbon, a ring or a torus.

CHECKS (each compares two routes):
  * H(k) is Hermitian, periodic in the periodic gauge, and has the same spectrum in the position gauge;
  * every eigenvalue lies inside the Gershgorin bound built from the on-site energies and bond amplitudes;
  * the REAL-SPACE Hamiltonian of a ring (1-D) or torus (2-D) has EXACTLY the Bloch eigenvalues at the allowed k points, which tests the Bloch construction against an independent assembly;
  * traces: the mean of tr H(k) is the sum of on-site energies and the mean of tr H(k)^2 is the sum of squared hopping amplitudes (Parseval), on a grid fine enough that it is exact;
  * the sum rules of the density of states: its integral is the number of bands, and the closed forms for the chain and square lattice.
"""
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.special as special
import sympy as sp

from math_rep.modules.quantum_common import CheckList

MAX_ORBITALS = 8
MAX_BONDS = 200


class BandError(ValueError):
    """Bad input to a band-structure tool; the message says what to change."""


@dataclass
class Bond:
    i: int
    j: int
    R: tuple[int, ...]
    t: complex


@dataclass
class TBModel:
    name: str
    dim: int
    lattice: np.ndarray                    # (dim, dim): the primitive vectors as rows
    positions: np.ndarray                  # (m, dim): orbital positions inside the cell (Cartesian)
    onsite: np.ndarray                     # (m,)
    bonds: list[Bond]
    labels: list[str]
    path: Sequence[tuple[str, Sequence[float]]]
    description: str = ""
    params: dict[str, float] = field(default_factory=dict)
    known: dict[str, str] = field(default_factory=dict)       # closed-form facts the page may quote

    @property
    def m(self) -> int:
        return len(self.onsite)

    def all_bonds(self) -> list[Bond]:
        out = list(self.bonds)
        out += [Bond(b.j, b.i, tuple(-r for r in b.R), np.conj(b.t)) for b in self.bonds]
        return out

    def reciprocal(self) -> np.ndarray:
        """The reciprocal vectors as rows: a_i . b_j = 2 pi delta_ij."""
        return 2 * math.pi * np.linalg.inv(self.lattice).T

    def bloch(self, f: np.ndarray, gauge: str = "periodic") -> np.ndarray:
        """H(f) for fractional k points f of shape (N, dim): returns (N, m, m)."""
        f = np.atleast_2d(np.asarray(f, float))
        if f.shape[1] != self.dim:
            raise BandError(f"This model has {self.dim} k-dimension(s); got points with {f.shape[1]}.")
        h = np.zeros((len(f), self.m, self.m), dtype=complex)
        for k in range(self.m):
            h[:, k, k] += self.onsite[k]
        kc = f @ self.reciprocal() if gauge == "position" else None
        for b in self.all_bonds():
            phase = np.exp(2j * math.pi * (f @ np.array(b.R, float)))
            if kc is not None:
                phase = phase * np.exp(1j * (kc @ (self.positions[b.j] - self.positions[b.i])))
            h[:, b.i, b.j] += b.t * phase
        return h

    def bands(self, f: np.ndarray) -> np.ndarray:
        return np.linalg.eigvalsh(self.bloch(f))

    def bond_matrices(self) -> dict[tuple[int, ...], np.ndarray]:
        """T(R): the m x m hopping matrix to the cell R (including the conjugates), keyed by R."""
        out: dict[tuple[int, ...], np.ndarray] = {}
        for b in self.all_bonds():
            out.setdefault(b.R, np.zeros((self.m, self.m), dtype=complex))[b.i, b.j] += b.t
        return out


def _bond(i: int, j: int, r: Sequence[int], t: complex) -> Bond:
    return Bond(i, j, tuple(int(x) for x in r), complex(t))


# ------------------------------------------------------------------------------------------ models

def chain(t: float = 1.0, eps: float = 0.0) -> TBModel:
    """E(k) = eps - 2 t cos k."""
    return TBModel("Monatomic chain", 1, np.array([[1.0]]), np.array([[0.0]]), np.array([eps]), [_bond(0, 0, (1,), -t)], ["A"], [("Γ", (0.0,)), ("X", (0.5,)), ("Γ'", (1.0,))],
                   f"one orbital per cell, hopping −{t:g}: E(k) = {eps:g} − 2·{t:g}·cos k", {"t": t, "eps": eps}, {"dispersion": "E = eps - 2 t cos k"})


def ssh(v: float = 0.5, w: float = 1.0, u: float = 0.0) -> TBModel:
    """Two orbitals A, B per cell; intracell hopping v, intercell hopping w, staggered on-site energy ±u (u = 0: the SSH chain; u ≠ 0: Rice-Mele)."""
    name = "SSH chain" if u == 0 else "Rice–Mele chain"
    return TBModel(name, 1, np.array([[1.0]]), np.array([[0.0], [0.5]]), np.array([u, -u]), [_bond(0, 1, (0,), v), _bond(0, 1, (-1,), w)], ["A", "B"],
                   [("Γ", (0.0,)), ("X", (0.5,)), ("Γ'", (1.0,))], f"intracell hopping v = {v:g}, intercell w = {w:g}" + (f", staggered potential ±{u:g}" if u else ""), {"v": v, "w": w, "u": u},
                   {"gap": "2|v − w| at k = π (u = 0)", "winding": "1 if w > v else 0"})


def square(t: float = 1.0, t2: float = 0.0, eps: float = 0.0) -> TBModel:
    """E = eps - 2 t (cos kx + cos ky) - 4 t2 cos kx cos ky."""
    bonds = [_bond(0, 0, (1, 0), -t), _bond(0, 0, (0, 1), -t)]
    if t2:
        bonds += [_bond(0, 0, (1, 1), -t2), _bond(0, 0, (1, -1), -t2)]
    return TBModel("Square lattice", 2, np.eye(2), np.array([[0.0, 0.0]]), np.array([eps]), bonds, ["A"], [("Γ", (0.0, 0.0)), ("X", (0.5, 0.0)), ("M", (0.5, 0.5)), ("Γ'", (0.0, 0.0))],
                   f"nearest-neighbour hopping −{t:g}" + (f", next-nearest −{t2:g}" if t2 else ""), {"t": t, "t2": t2, "eps": eps}, {"dispersion": "E = eps - 2 t (cos kx + cos ky) - 4 t2 cos kx cos ky"})


def _honeycomb(t: float, mass: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Bond]]:
    a = np.array([[1.0, 0.0], [0.5, math.sqrt(3) / 2]])
    pos = np.array([[0.0, 0.0], (a[0] + a[1]) / 3])
    bonds = [_bond(0, 1, (0, 0), -t), _bond(0, 1, (-1, 0), -t), _bond(0, 1, (0, -1), -t)]
    return a, pos, np.array([mass, -mass]), bonds


GRAPHENE_PATH = [("Γ", (0.0, 0.0)), ("M", (0.5, 0.0)), ("K", (1 / 3, 2 / 3)), ("Γ'", (0.0, 0.0))]


def graphene(t: float = 1.0, mass: float = 0.0) -> TBModel:
    a, pos, on, bonds = _honeycomb(t, mass)
    return TBModel("Graphene" if mass == 0 else "Gapped graphene (staggered mass)", 2, a, pos, on, bonds, ["A", "B"], GRAPHENE_PATH,
                   f"honeycomb lattice, hopping −{t:g}" + (f", staggered on-site ±{mass:g}" if mass else ""), {"t": t, "M": mass},
                   {"dirac": "E = ±t|1 + e^{ik·a1} + e^{ik·a2}|; gap 2|M| at K for a staggered mass"})


def haldane(t: float = 1.0, t2: float = 0.1, phi: float = math.pi / 2, mass: float = 0.0) -> TBModel:
    a, pos, on, bonds = _honeycomb(t, mass)
    nnn = [(1, 0), (-1, 1), (0, -1)]
    z = t2 * np.exp(1j * phi)
    bonds += [_bond(0, 0, r, z) for r in nnn] + [_bond(1, 1, r, np.conj(z)) for r in nnn]
    return TBModel("Haldane model", 2, a, pos, on, bonds, ["A", "B"], GRAPHENE_PATH, f"graphene with complex next-nearest hopping t₂ = {t2:g}, φ = {phi:.4g}, mass ±{mass:g}",
                   {"t": t, "t2": t2, "phi": phi, "M": mass}, {"chern": "|C| = 1 if |M| < 3√3 t₂ |sin φ|, else 0"})


def qwz(m: float = 1.0) -> TBModel:
    """H = sin kx σx + sin ky σy + (m + cos kx + cos ky) σz (the Qi-Wu-Zhang model)."""
    bonds = [_bond(0, 0, (1, 0), 0.5), _bond(1, 1, (1, 0), -0.5), _bond(0, 0, (0, 1), 0.5), _bond(1, 1, (0, 1), -0.5),
             _bond(0, 1, (1, 0), -0.5j), _bond(0, 1, (-1, 0), 0.5j), _bond(0, 1, (0, 1), -0.5), _bond(0, 1, (0, -1), 0.5)]
    return TBModel("Qi–Wu–Zhang model", 2, np.eye(2), np.array([[0.0, 0.0], [0.0, 0.0]]), np.array([m, -m]), bonds, ["↑", "↓"], [("Γ", (0.0, 0.0)), ("X", (0.5, 0.0)), ("M", (0.5, 0.5)), ("Γ'", (0.0, 0.0))],
                   f"H = sin kx σx + sin ky σy + ({m:g} + cos kx + cos ky) σz", {"m": m}, {"chern": "C = 0 for |m| > 2; |C| = 1 for 0 < |m| < 2; the gap closes at m = 0, ±2"})


PRESETS = {
    "Monatomic chain": lambda p: chain(p.get("t", 1.0), p.get("eps", 0.0)),
    "SSH chain": lambda p: ssh(p.get("v", 0.5), p.get("w", 1.0), 0.0),
    "Rice–Mele chain": lambda p: ssh(p.get("v", 0.5), p.get("w", 1.0), p.get("u", 0.3)),
    "Square lattice": lambda p: square(p.get("t", 1.0), p.get("t2", 0.0), p.get("eps", 0.0)),
    "Graphene": lambda p: graphene(p.get("t", 1.0), p.get("M", 0.0)),
    "Haldane model": lambda p: haldane(p.get("t", 1.0), p.get("t2", 0.1), p.get("phi", math.pi / 2), p.get("M", 0.0)),
    "Qi–Wu–Zhang model": lambda p: qwz(p.get("m", 1.0)),
}
PRESET_PARAMS: dict[str, dict[str, float]] = {
    "Monatomic chain": {"t": 1.0, "eps": 0.0}, "SSH chain": {"v": 0.5, "w": 1.0}, "Rice–Mele chain": {"v": 0.5, "w": 1.0, "u": 0.3}, "Square lattice": {"t": 1.0, "t2": 0.0, "eps": 0.0},
    "Graphene": {"t": 1.0, "M": 0.0}, "Haldane model": {"t": 1.0, "t2": 0.1, "phi": math.pi / 2, "M": 0.0}, "Qi–Wu–Zhang model": {"m": 1.0}}


def build_preset(name: str, params: dict[str, float] | None = None) -> TBModel:
    if name not in PRESETS:
        raise BandError(f"Unknown model '{name}'.")
    p = {**PRESET_PARAMS[name], **(params or {})}
    return PRESETS[name](p)


def custom_model(dim: int, lattice_text: str, orbital_text: str, bond_text: str, parse) -> TBModel:
    """A model typed as text. lattice: one primitive vector per line; orbitals: `label x [y] onsite`; bonds: `i j R1 [R2] t` (t may be complex as 1+2j via two numbers `re im`)."""
    if dim not in (1, 2):
        raise BandError("Use 1 or 2 dimensions.")
    lat = np.array([[parse(x, "lattice") for x in line.replace(",", " ").split()] for line in lattice_text.strip().splitlines() if line.strip()], float)
    if lat.shape != (dim, dim):
        raise BandError(f"Give {dim} lattice vector(s) with {dim} component(s) each.")
    if abs(np.linalg.det(lat)) < 1e-12:
        raise BandError("The lattice vectors are not independent.")
    labels, pos, on = [], [], []
    for k, line in enumerate([ln for ln in orbital_text.strip().splitlines() if ln.strip() and not ln.strip().startswith("#")], 1):
        tok = line.replace(",", " ").split()
        if len(tok) != dim + 2:
            raise BandError(f"Orbital line {k}: expected `label {'x y' if dim == 2 else 'x'} onsite`.")
        labels.append(tok[0])
        pos.append([parse(x, f"orbital {k}") for x in tok[1:1 + dim]])
        on.append(parse(tok[-1], f"orbital {k}"))
    if not 1 <= len(labels) <= MAX_ORBITALS:
        raise BandError(f"Use between 1 and {MAX_ORBITALS} orbitals.")
    bonds = []
    for k, line in enumerate([ln for ln in bond_text.strip().splitlines() if ln.strip() and not ln.strip().startswith("#")], 1):
        tok = line.replace(",", " ").split()
        if len(tok) not in (2 + dim + 1, 2 + dim + 2):
            raise BandError(f"Bond line {k}: expected `i j {'R1 R2' if dim == 2 else 'R1'} t` (or `… re im`), with i and j counted from 1.")
        i, j = int(parse(tok[0], f"bond {k}")) - 1, int(parse(tok[1], f"bond {k}")) - 1
        if not (0 <= i < len(labels) and 0 <= j < len(labels)):
            raise BandError(f"Bond line {k}: orbitals are numbered 1 to {len(labels)}.")
        r = tuple(int(parse(x, f"bond {k}")) for x in tok[2:2 + dim])
        amp = complex(parse(tok[2 + dim], f"bond {k}"), parse(tok[3 + dim], f"bond {k}") if len(tok) == 2 + dim + 2 else 0.0)
        if i == j and all(x == 0 for x in r):
            raise BandError(f"Bond line {k}: a bond from an orbital to itself in the same cell is an on-site energy; put it in the orbital line.")
        bonds.append(_bond(i, j, r, amp))
    if not bonds:
        raise BandError("Give at least one bond.")
    if len(bonds) > MAX_BONDS:
        raise BandError(f"At most {MAX_BONDS} bonds.")
    path = [("Γ", (0.0,) * dim), ("X", (0.5,) + (0.0,) * (dim - 1)), ("Γ'", (1.0,) + (0.0,) * (dim - 1))] if dim == 1 else \
        [("Γ", (0.0, 0.0)), ("X", (0.5, 0.0)), ("M", (0.5, 0.5)), ("Γ'", (0.0, 0.0))]
    return TBModel("Custom model", dim, lat, np.array(pos, float).reshape(len(labels), dim), np.array(on, float), bonds, labels, path, f"{len(labels)} orbital(s), {len(bonds)} bond(s)")


# ------------------------------------------------------------------------------------------ paths, bands, gaps

def k_path(model: TBModel, n_per_segment: int = 80) -> tuple[np.ndarray, np.ndarray, list[tuple[float, str]]]:
    """(fractional points, cumulative path length, [(position, label)]) along the model's high-symmetry path (lengths in 1/lattice-constant units)."""
    pts, dist, ticks, total = [], [], [], 0.0
    b = model.reciprocal()
    nodes = [np.array(p, float) for _, p in model.path]
    for s in range(len(nodes) - 1):
        seg = np.linspace(nodes[s], nodes[s + 1], n_per_segment, endpoint=(s == len(nodes) - 2))
        length = float(np.linalg.norm((nodes[s + 1] - nodes[s]) @ b))
        ticks.append((total, model.path[s][0]))
        for k, f in enumerate(seg):
            pts.append(f)
            dist.append(total + length * k / n_per_segment)
        total += length
    ticks.append((total, model.path[-1][0]))
    return np.array(pts), np.array(dist), ticks


@dataclass
class Gaps:
    filling: int                          # number of occupied bands used
    direct: float
    direct_at: np.ndarray
    indirect: float
    vbm: float
    cbm: float
    vbm_at: np.ndarray
    cbm_at: np.ndarray
    metal: bool


def uniform_grid(dim: int, n: int) -> np.ndarray:
    g = np.arange(n) / n
    return g[:, None] if dim == 1 else np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)


def gaps(model: TBModel, filling: int, n: int | None = None) -> Gaps:
    """The direct gap min_k [E_(filling+1) − E_filling], the indirect gap min E_(filling+1) − max E_filling, and where they occur (uniform grid)."""
    if not 1 <= filling < model.m:
        raise BandError(f"The number of occupied bands must be between 1 and {model.m - 1}.")
    n = n or (800 if model.dim == 1 else 90)
    f = uniform_grid(model.dim, n)
    e = model.bands(f)
    lo, hi = e[:, filling - 1], e[:, filling]
    dg = hi - lo
    kd, kv, kc = int(np.argmin(dg)), int(np.argmax(lo)), int(np.argmin(hi))
    ind = float(hi[kc] - lo[kv])
    return Gaps(filling, float(dg[kd]), f[kd], ind, float(lo[kv]), float(hi[kc]), f[kv], f[kc], ind <= 1e-9)


def effective_mass(model: TBModel, band: int, f0: Sequence[float] | np.ndarray, direction: Sequence[float] | np.ndarray | None = None, step: float = 2e-3) -> float:
    """m* = 1/(d²E/dk²) (hbar = 1, k in 1/length) along `direction` (fractional units) by a central difference at f0."""
    f0_arr = np.asarray(f0, float)
    d = np.asarray(direction if direction is not None else [1.0] + [0.0] * (model.dim - 1), float)
    kd = float(np.linalg.norm(d @ model.reciprocal()))
    pts = np.array([f0_arr - step * d, f0_arr, f0_arr + step * d])
    e = model.bands(pts)[:, band]
    h = step * kd
    curv = (e[0] - 2 * e[1] + e[2]) / h ** 2
    return float("inf") if abs(curv) < 1e-14 else 1.0 / curv


# ------------------------------------------------------------------------------------------ density of states

@dataclass
class DOS:
    energy: np.ndarray
    g: np.ndarray                         # states per energy per unit cell (all bands)
    total_bands: int
    integral: float
    nk: int
    sigma: float
    band_edges: tuple[float, float]


def density_of_states(model: TBModel, n: int | None = None, sigma: float | None = None, points: int = 1200, window: tuple[float, float] | None = None) -> DOS:
    """g(E) = (1/N_k) sum_{k,n} G_sigma(E − E_n(k)) on a uniform grid with Gaussian broadening sigma."""
    n = n or (4000 if model.dim == 1 else 160)
    if model.dim == 2 and n > 400:
        raise BandError("At most 400 × 400 k points.")
    e = model.bands(uniform_grid(model.dim, n)).ravel()
    lo, hi = float(e.min()), float(e.max())
    span = hi - lo
    sigma = sigma or span / 160
    if window is None:
        window = (lo - 6 * sigma, hi + 6 * sigma)
    grid = np.linspace(window[0], window[1], points)
    hist, edges = np.histogram(e, bins=points * 2, range=(window[0] - 0.5 * (grid[1] - grid[0]), window[1] + 0.5 * (grid[1] - grid[0])))
    centres = 0.5 * (edges[1:] + edges[:-1])
    kernel = np.exp(-0.5 * ((grid[:, None] - centres[None, :]) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
    g = (kernel @ hist) / (len(e) / model.m)
    return DOS(grid, g, model.m, float(np.trapezoid(g, grid)), n, sigma, (lo, hi))


def chain_dos(e: np.ndarray, t: float, eps: float = 0.0) -> np.ndarray:
    """g(E) = 1/(π sqrt(4t² − (E − eps)²)) per site for E = eps − 2t cos k."""
    x = np.asarray(e, float) - eps
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(x) < 2 * abs(t), 1.0 / (math.pi * np.sqrt(4 * t * t - x * x)), 0.0)


def square_dos(e: np.ndarray, t: float) -> np.ndarray:
    """g(E) = K(sqrt(1 − (E/4t)²))/(2 π² t) for the nearest-neighbour square lattice (the logarithmic van Hove singularity at E = 0)."""
    x = np.asarray(e, float) / (4 * abs(t))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = 1.0 - x * x
        return np.where(np.abs(x) < 1, special.ellipk(np.clip(m, 0, 1)) / (2 * math.pi ** 2 * abs(t)), 0.0)


# ------------------------------------------------------------------------------------------ real-space counterparts

def finite_hamiltonian(model: TBModel, cells: Sequence[int], periodic: Sequence[bool]) -> np.ndarray:
    """The real-space Hamiltonian of `cells` unit cells (per direction), open or periodic in each direction: an independent assembly from the same bonds."""
    cells = tuple(int(c) for c in cells)
    if len(cells) != model.dim or len(periodic) != model.dim or any(c < 1 for c in cells):
        raise BandError("Give one cell count and one boundary condition per dimension.")
    if int(np.prod(cells)) * model.m > 4000:
        raise BandError("That system is too large for a dense diagonalisation (limit 4000 orbitals).")
    n_cells = int(np.prod(cells))
    idx = np.arange(n_cells).reshape(cells)
    h = np.zeros((n_cells * model.m, n_cells * model.m), dtype=complex)
    for c in np.ndindex(*cells):
        base = int(idx[c]) * model.m
        for k in range(model.m):
            h[base + k, base + k] += model.onsite[k]
    for b in model.all_bonds():
        for c in np.ndindex(*cells):
            tgt = tuple(c[d] + b.R[d] for d in range(model.dim))
            wrapped = []
            ok = True
            for d in range(model.dim):
                x = tgt[d]
                if 0 <= x < cells[d]:
                    wrapped.append(x)
                elif periodic[d]:
                    wrapped.append(x % cells[d])
                else:
                    ok = False
                    break
            if ok:
                h[int(idx[c]) * model.m + b.i, int(idx[tuple(wrapped)]) * model.m + b.j] += b.t
    return h


def ring_vs_bloch(model: TBModel, n_cells: int = 12) -> tuple[float, np.ndarray, np.ndarray]:
    """(largest eigenvalue difference, real-space ring spectrum, Bloch spectrum at f = j/N): they must agree to rounding. 1-D models only."""
    if model.dim != 1:
        raise BandError("The ring comparison is for 1-D models; use the torus for 2-D.")
    real = np.linalg.eigvalsh(finite_hamiltonian(model, (n_cells,), (True,)))
    bloch = np.sort(model.bands(uniform_grid(1, n_cells)).ravel())
    return float(np.max(np.abs(real - bloch))), real, bloch


def torus_vs_bloch(model: TBModel, cells: tuple[int, int] = (5, 4)) -> tuple[float, np.ndarray, np.ndarray]:
    if model.dim != 2:
        raise BandError("The torus comparison is for 2-D models.")
    real = np.linalg.eigvalsh(finite_hamiltonian(model, cells, (True, True)))
    g = np.stack(np.meshgrid(np.arange(cells[0]) / cells[0], np.arange(cells[1]) / cells[1], indexing="ij"), axis=-1).reshape(-1, 2)
    bloch = np.sort(model.bands(g).ravel())
    return float(np.max(np.abs(real - bloch))), real, bloch


def ribbon_hamiltonian(model: TBModel, width: int, kappa: np.ndarray) -> np.ndarray:
    """Open along the second lattice direction (width cells), Bloch along the first with fractional momentum kappa: shape (len(kappa), m·width, m·width)."""
    if model.dim != 2:
        raise BandError("A ribbon needs a 2-D model.")
    kappa = np.atleast_1d(np.asarray(kappa, float))
    n = model.m * width
    h = np.zeros((len(kappa), n, n), dtype=complex)
    for y in range(width):
        for k in range(model.m):
            h[:, y * model.m + k, y * model.m + k] += model.onsite[k]
    for b in model.all_bonds():
        phase = np.exp(2j * math.pi * kappa * b.R[0])
        for y in range(width):
            y2 = y + b.R[1]
            if 0 <= y2 < width:
                h[:, y * model.m + b.i, y2 * model.m + b.j] += b.t * phase
    return h


def open_chain_spectrum(model: TBModel, n_cells: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """(eigenvalues, eigenvectors) of an open chain of n_cells cells."""
    w, v = np.linalg.eigh(finite_hamiltonian(model, (n_cells,), (False,)))
    return w, v


# ------------------------------------------------------------------------------------------ symmetries

@dataclass
class Symmetries:
    time_reversal: bool
    chiral: bool                          # a sublattice operator S = diag(+1, −1, +1, …) anticommutes with H(k): E ↔ −E is then guaranteed state by state
    spectrum_symmetric: bool              # the SPECTRUM is symmetric about E = 0 (chiral symmetry implies it; the converse is false: the Rice–Mele chain has it without chiral symmetry)
    inversion_k: bool


def symmetries(model: TBModel, seed: int = 0) -> Symmetries:
    """Which symmetries the SPECTRUM and Bloch Hamiltonian show: time reversal H(−k)* = H(k); a chiral spectrum E ↔ −E at every k; E(k) = E(−k) (inversion in the spectrum)."""
    rng = np.random.default_rng(seed)
    f = rng.random((8, model.dim))
    h, hm = model.bloch(f), model.bloch(-f)
    tr = bool(np.allclose(np.conj(hm), h, atol=1e-10))
    e = model.bands(f)
    sym = bool(np.allclose(e, -e[:, ::-1], atol=1e-9))
    s_op = np.diag([(-1.0) ** i for i in range(model.m)])
    chiral = bool(np.allclose(s_op @ h @ s_op, -h, atol=1e-10))
    inv = bool(np.allclose(e, model.bands(-f), atol=1e-9))
    return Symmetries(tr, chiral, sym, inv)


# ------------------------------------------------------------------------------------------ the check list

def check_model(model: TBModel, seed: int = 1) -> CheckList:
    ck = CheckList()
    rng = np.random.default_rng(seed)
    f = rng.random((10, model.dim))
    h = model.bloch(f)
    ck.add("H(k) is Hermitian", bool(np.allclose(h, np.conj(np.swapaxes(h, 1, 2)), atol=1e-12)), f"largest |H − H†| = {np.abs(h - np.conj(np.swapaxes(h, 1, 2))).max():.1e}")
    shift = np.ones(model.dim)
    ck.add("H(k + G) = H(k) in the periodic gauge", bool(np.allclose(model.bloch(f + shift), h, atol=1e-12)), f"largest difference {np.abs(model.bloch(f + shift) - h).max():.1e}")
    e_pos = np.linalg.eigvalsh(model.bloch(f, "position"))
    ck.add("the position gauge has the same spectrum (gauge equivalence)", bool(np.allclose(e_pos, np.linalg.eigvalsh(h), atol=1e-10)), f"largest eigenvalue difference {np.abs(e_pos - np.linalg.eigvalsh(h)).max():.1e}")
    radius = np.zeros(model.m)
    for t_r in model.bond_matrices().values():
        radius += np.abs(t_r).sum(axis=1)
    bound_hi, bound_lo = float(np.max(model.onsite + radius)), float(np.min(model.onsite - radius))
    e_all = model.bands(uniform_grid(model.dim, 400 if model.dim == 1 else 40))
    ck.add("every eigenvalue lies inside the Gershgorin bound of the bonds", bool(e_all.min() >= bound_lo - 1e-9 and e_all.max() <= bound_hi + 1e-9), f"bands in [{e_all.min():.5g}, {e_all.max():.5g}], bound [{bound_lo:.5g}, {bound_hi:.5g}]")
    if model.dim == 1:
        d, _, _ = ring_vs_bloch(model, 12)
        ck.add("a real-space RING has exactly the Bloch eigenvalues at k = 2πj/N (an independent assembly)", d < 1e-10, f"largest eigenvalue difference over {12 * model.m} levels: {d:.1e}")
    else:
        d, _, _ = torus_vs_bloch(model, (5, 4))
        ck.add("a real-space TORUS has exactly the Bloch eigenvalues at the allowed k points (an independent assembly)", d < 1e-10, f"largest eigenvalue difference over {20 * model.m} levels: {d:.1e}")
    n = 16
    hk = model.bloch(uniform_grid(model.dim, n))
    tr1 = float(np.mean(np.trace(hk, axis1=1, axis2=2).real))
    ck.add("the mean of tr H(k) is the sum of the on-site energies", abs(tr1 - float(model.onsite.sum())) < 1e-10 * (1 + abs(tr1)), f"{tr1:.8g} against {model.onsite.sum():.8g}")
    tr2 = float(np.mean(np.einsum("nij,nji->n", hk, hk).real))
    mats = model.bond_matrices()
    parseval = sum(float(np.sum(np.abs(t) ** 2)) for r, t in mats.items() if any(r)) + float(np.sum(np.abs(mats.get((0,) * model.dim, np.zeros((model.m, model.m)))) ** 2)) + float(np.sum(model.onsite ** 2))
    ck.add("the mean of tr H(k)² is the sum of the squared hopping amplitudes (Parseval)", abs(tr2 - parseval) < 1e-9 * (1 + parseval), f"{tr2:.8g} from the bands, {parseval:.8g} from the bonds")
    return ck


def check_dos(model: TBModel, dos: DOS) -> CheckList:
    ck = CheckList()
    ck.add("the density of states integrates to the number of bands", abs(dos.integral - dos.total_bands) < 2e-3 * dos.total_bands, f"∫g dE = {dos.integral:.5f}, bands per cell = {dos.total_bands}")
    if model.name == "Monatomic chain":
        t, eps = model.params["t"], model.params["eps"]
        inside = (dos.energy > eps - 1.6 * t) & (dos.energy < eps + 1.6 * t)
        exact = chain_dos(dos.energy, t, eps)
        err = float(np.max(np.abs(dos.g[inside] - exact[inside]) / exact[inside]))
        ck.add("the chain's DOS equals 1/(π √(4t² − E²)) away from the van Hove edges", err < 0.05, f"largest relative difference {err:.2e} for |E − eps| < 1.6 t (smoothing σ = {dos.sigma:.3g})")
    if model.name == "Square lattice" and model.params["t2"] == 0 and model.params["eps"] == 0:
        t = model.params["t"]
        inside = (np.abs(dos.energy) < 3.0 * t) & (np.abs(dos.energy) > 0.3 * t)
        exact = square_dos(dos.energy, t)
        err = float(np.max(np.abs(dos.g[inside] - exact[inside]) / exact[inside]))
        ck.add("the square lattice's DOS equals K(√(1 − (E/4t)²))/(2π² t) away from E = 0 and the band edges", err < 0.08, f"largest relative difference {err:.2e} (the logarithmic van Hove peak at E = 0 is excluded)")
    return ck
