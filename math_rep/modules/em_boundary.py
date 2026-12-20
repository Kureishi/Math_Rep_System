"""
Electromagnetism, part 3: LAPLACE AND POISSON BOUNDARY-VALUE PROBLEMS IN 2-D, GREEN'S FUNCTIONS AND CAPACITANCE -- Streamlit-free.

THE PROBLEM. div(eps grad V) = -rho on the rectangle [0, Lx] x [0, Ly], per unit length along z (so eps is in F/m, rho in C/m^2, a charge Q in C/m),
with a potential given on each of the four edges, any number of ELECTRODES (conductors at a fixed potential: rectangles, discs, or "outside a circle" for the
outer conductor of a cable) and DIELECTRIC regions (relative permittivity eps_r). The finite-volume scheme on a square node grid of spacing h couples
neighbours with the harmonic-mean permittivity of the link, which makes the matrix K symmetric positive definite (so reciprocity holds exactly) and gives a
discrete Gauss law: the charge on a conductor is the sum over its outgoing links of eps (V_i - V_j), and (K V)_i = rho_i h^2 at every free node.

WHAT IS CHECKED, and against what:
  * the sparse solve against a DIFFERENT algorithm: for a homogeneous region with grounded walls the discrete sine transform (DST-I) diagonalises K, so it
    reproduces the sparse solution to rounding -- while the DST with the CONTINUOUS eigenvalues (k pi/L)^2 is the spectral answer, whose difference from the grid
    solution is the discretisation error and must fall as h^2;
  * charge conservation: the charges on all conductors (electrodes and walls) sum to minus the free charge;
  * ENERGY, two ways: W = (1/2) sum_links eps (V_i - V_j)^2 (the quadratic form) against (1/2) integral eps |E|^2 dA from the central-difference field -- two
    different discretisations that agree to O(h^2) on smooth fields -- and, for conductors, W = (1/2) sum Q_k V_k;
  * Gauss's law along a CONTOUR: the flux of eps E around a closed rectangle about an electrode, from the interpolated field, equals the charge from the links;
  * the maximum principle (no free charge: V stays between its boundary extremes);
  * an exact series for the rectangle (separation of variables, four sinh series) at interior points for Laplace's equation with edge data;
  * a convergence study under grid refinement (observed order), via the project's convergence-study tool (modules/cc_convergence.py);
  * the CAPACITANCE MATRIX C (Q = C V) from one solve per electrode: symmetric (reciprocity: nothing in the solver imposes it between different solves),
    positive definite, non-positive off-diagonals, non-negative row sums for grounded walls, and W = (1/2) V^T C V equal to the field energy for a random V;
    with closed forms for the coaxial cable, two parallel cylinders and a wire over a ground plane.
GREEN'S FUNCTION of the grounded rectangle, del^2 G = -delta, as a double sine series; the potential of a line charge lambda at r0 is lambda G/eps0. It is compared
with the finite-volume answer for a point source, with the logarithmic singularity -ln(r)/(2 pi) of the free-space 2-D Green's function, and (in the tests) with
the same quantity from the method of images.
"""
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import sympy as sp
from scipy import fft as sfft
from scipy.interpolate import RegularGridInterpolator

from math_rep.modules.cc_common import CrossCuttingError, parse_with
from math_rep.modules.em_common import EPS0, CheckList, EMError, gauss_legendre, parse_number

MAX_NODES = 250_000


# ------------------------------------------------------------------------------------------ shapes typed as text

@dataclass(frozen=True)
class Shape:
    kind: str                              # rect | circle | outside
    a: tuple[float, ...]
    value: float                           # electrode potential (V) or relative permittivity
    label: str = ""

    def mask(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.kind == "rect":
            x0, y0, x1, y1 = self.a
            return (x >= min(x0, x1) - 1e-12) & (x <= max(x0, x1) + 1e-12) & (y >= min(y0, y1) - 1e-12) & (y <= max(y0, y1) + 1e-12)
        cx, cy, r = self.a
        inside = (x - cx) ** 2 + (y - cy) ** 2 <= r * r * (1 + 1e-12)
        return inside if self.kind == "circle" else ~inside


def parse_shapes(text: str, key: str, what: str) -> list[Shape]:
    """Lines such as `rect 0.2 0.3 0.8 0.35 V=1`, `circle 0.5 0.5 0.1 V=1`, `outside 0.5 0.5 0.4 V=0` (key = 'V' for electrodes, 'er' for dielectrics)."""
    out: list[Shape] = []
    for k, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.replace(",", " ").split()
        kind = toks[0].lower()
        need = {"rect": 4, "circle": 3, "outside": 3}.get(kind)
        if need is None or (kind == "outside" and key == "er"):
            raise EMError(f"{what}, line {k}: start with rect, circle{' or outside' if key == 'V' else ''} (got '{toks[0]}').")
        nums = toks[1:1 + need]
        rest = " ".join(toks[1 + need:]).replace(" =", "=").replace("= ", "=")
        m = re.fullmatch(rf"{key}=(\S+)", rest.strip(), flags=re.I)
        if len(nums) != need or not m:
            raise EMError(f"{what}, line {k}: expected {need} numbers and {key}=value, e.g. `{kind} {' '.join(['0.5'] * need)} {key}=1`.")
        vals = tuple(parse_number(t, f"{what}, line {k}") for t in nums)
        if kind != "rect" and vals[2] <= 0:
            raise EMError(f"{what}, line {k}: the radius must be positive.")
        v = parse_number(m.group(1), f"{what}, line {k}")
        if key == "er" and v < 1:
            raise EMError(f"{what}, line {k}: a relative permittivity is at least 1.")
        out.append(Shape(kind, vals, v, line))
    return out


# ------------------------------------------------------------------------------------------ the problem and its solution

@dataclass
class Problem2D:
    lx: float = 1.0
    ly: float = 1.0
    n: int = 81                                        # nodes along x
    bottom: str = "0"                                  # V on y = 0 as an expression in x (and y)
    top: str = "0"
    left: str = "0"
    right: str = "0"
    rho: str = "0"                                     # free charge per area, C/m^2, expression in x, y
    electrodes: list[Shape] = field(default_factory=list)
    dielectrics: list[Shape] = field(default_factory=list)


@dataclass
class Solution2D:
    x: np.ndarray
    y: np.ndarray
    h: float
    V: np.ndarray                                      # (ny, nx)
    Ex: np.ndarray
    Ey: np.ndarray
    er: np.ndarray
    rho: np.ndarray
    fixed: np.ndarray                                  # bool (ny, nx)
    electrode_id: np.ndarray                           # int (ny, nx): -1 none, k electrode index
    electrode_charge: list[float]                      # C per metre
    wall_charge: float
    free_charge: float
    energy_quadratic: float                            # (1/2) sum eps (dV)^2, J per metre
    energy_field: float                                # (1/2) integral eps |E|^2 dA
    checks: CheckList = field(default_factory=CheckList)
    problem: Problem2D | None = None

    def sampler(self) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        f = RegularGridInterpolator((self.y, self.x), self.V, bounds_error=False, fill_value=None)
        return lambda xs, ys: f(np.stack([np.asarray(ys, float), np.asarray(xs, float)], axis=-1))


def _expr_grid(text: str, xs: np.ndarray, ys: np.ndarray, what: str) -> np.ndarray:
    syms = {"x": sp.Symbol("x", real=True), "y": sp.Symbol("y", real=True)}
    try:
        e = parse_with(text, syms)
    except CrossCuttingError as exc:
        raise EMError(f"{what}: {exc}") from None
    if e.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise EMError(f"{what}: '{text}' is not finite (a division by zero?).")
    try:
        f = sp.lambdify((syms["x"], syms["y"]), e, "numpy")
        with np.errstate(all="ignore"):
            v = np.asarray(f(xs, ys), dtype=float) * np.ones_like(xs)
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        raise EMError(f"{what}: '{text}' cannot be evaluated on the grid ({exc}).") from None
    if not np.all(np.isfinite(v)):
        raise EMError(f"{what}: '{text}' is not finite everywhere on the grid.")
    return v


class Poisson2D:
    """The assembled, factorised operator for one geometry; `solve` takes the free charge and the fixed potentials."""

    def __init__(self, pb: Problem2D):
        if pb.lx <= 0 or pb.ly <= 0:
            raise EMError("The box must have positive width and height.")
        if pb.n < 9:
            raise EMError("Use at least 9 nodes along x.")
        self.pb = pb
        self.nx = int(pb.n)
        self.h = pb.lx / (self.nx - 1)
        self.ny = int(round(pb.ly / self.h)) + 1
        if self.nx * self.ny > MAX_NODES:
            raise EMError(f"{self.nx * self.ny:,} nodes is too many (limit {MAX_NODES:,}); lower the resolution.")
        self.ly = (self.ny - 1) * self.h
        self.x = np.arange(self.nx) * self.h
        self.y = np.arange(self.ny) * self.h
        self.X, self.Y = np.meshgrid(self.x, self.y)
        er = np.ones((self.ny, self.nx))
        for s in pb.dielectrics:
            er[s.mask(self.X, self.Y)] = s.value
        self.er = er
        self.electrode_id = -np.ones((self.ny, self.nx), dtype=int)
        for k, s in enumerate(pb.electrodes):
            self.electrode_id[s.mask(self.X, self.Y)] = k
        self.fixed = self.electrode_id >= 0
        self.wall = np.zeros_like(self.fixed)
        self.wall[0, :] = self.wall[-1, :] = self.wall[:, 0] = self.wall[:, -1] = True
        self.fixed_all = self.fixed | self.wall
        n = self.nx * self.ny
        idx = np.arange(n).reshape(self.ny, self.nx)
        rows, cols, w = [], [], []
        for a, b, ea, eb in ((idx[:, :-1], idx[:, 1:], er[:, :-1], er[:, 1:]), (idx[:-1, :], idx[1:, :], er[:-1, :], er[1:, :])):
            wt = EPS0 * 2 * ea * eb / (ea + eb)
            rows.append(a.ravel())
            cols.append(b.ravel())
            w.append(wt.ravel())
        i, j, wt = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
        self.links = (i, j, wt)
        diag = np.bincount(i, wt, n) + np.bincount(j, wt, n)
        self.K = (sps.diags(diag) - sps.coo_matrix((wt, (i, j)), shape=(n, n)) - sps.coo_matrix((wt, (j, i)), shape=(n, n))).tocsr()
        self.free = np.flatnonzero(~self.fixed_all.ravel())
        self.dir = np.flatnonzero(self.fixed_all.ravel())
        self.Kff = self.K[self.free][:, self.free].tocsc()
        self.Kfd = self.K[self.free][:, self.dir].tocsr()
        self.lu = spla.splu(self.Kff) if len(self.free) else None

    def boundary_values(self, electrode_values: list[float] | None = None) -> np.ndarray:
        pb = self.pb
        v = np.zeros((self.ny, self.nx))
        v[-1, :] = _expr_grid(pb.top, self.X[-1, :], self.Y[-1, :], "Top edge")
        v[0, :] = _expr_grid(pb.bottom, self.X[0, :], self.Y[0, :], "Bottom edge")
        left = _expr_grid(pb.left, self.X[:, 0], self.Y[:, 0], "Left edge")
        right = _expr_grid(pb.right, self.X[:, -1], self.Y[:, -1], "Right edge")
        v[1:-1, 0], v[1:-1, -1] = left[1:-1], right[1:-1]
        vals = electrode_values if electrode_values is not None else [s.value for s in pb.electrodes]
        for k, val in enumerate(vals):
            v[self.electrode_id == k] = val
        return v

    def solve_values(self, rho: np.ndarray, vfixed: np.ndarray) -> np.ndarray:
        v = vfixed.copy().ravel()
        if self.lu is not None:
            rhs = (rho.ravel() * self.h ** 2)[self.free] - self.Kfd @ v[self.dir]
            v[self.free] = self.lu.solve(rhs)
        return v.reshape(self.ny, self.nx)

    def charges(self, v: np.ndarray) -> np.ndarray:
        """(K V) at every node: the free charge rho h^2 at a free node, the conductor's charge share at a fixed one."""
        return (self.K @ v.ravel()).reshape(self.ny, self.nx)


def _field(v: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(v, h, edge_order=2)
    return -gx, -gy


def _cell_field_energy(v: np.ndarray, er: np.ndarray, h: float) -> float:
    """½ ∫ ε |E|² dA with E taken at the centre of each cell from the four corner potentials: a different discretisation from the link sum."""
    ex = -((v[:-1, 1:] - v[:-1, :-1]) + (v[1:, 1:] - v[1:, :-1])) / (2 * h)
    ey = -((v[1:, :-1] - v[:-1, :-1]) + (v[1:, 1:] - v[:-1, 1:])) / (2 * h)
    ecell = 0.25 * (er[:-1, :-1] + er[:-1, 1:] + er[1:, :-1] + er[1:, 1:])
    return 0.5 * float(np.sum(ecell * EPS0 * (ex ** 2 + ey ** 2)) * h * h)


def solve(pb: Problem2D, with_checks: bool = True) -> Solution2D:
    op = Poisson2D(pb)
    rho = _expr_grid(pb.rho, op.X, op.Y, "Charge density")
    rho = np.where(op.fixed_all, 0.0, rho)
    v = op.solve_values(rho, op.boundary_values())
    ex, ey = _field(v, op.h)
    q = op.charges(v)
    qe = [float(q[op.electrode_id == k].sum()) for k in range(len(pb.electrodes))]
    # a link between two nodes of the same electrode carries no net charge, so the node sum equals the outgoing-link sum
    wall_only = op.wall & ~op.fixed
    q_wall = float(q[wall_only].sum())
    free_q = float(rho.sum() * op.h ** 2)
    i, j, wt = op.links
    vr = v.ravel()
    e_quad = 0.5 * float(np.sum(wt * (vr[i] - vr[j]) ** 2))
    e_field = _cell_field_energy(v, op.er, op.h)
    sol = Solution2D(op.x, op.y, op.h, v, ex, ey, op.er, rho, op.fixed, op.electrode_id, qe, q_wall, free_q, e_quad, e_field, problem=pb)
    if with_checks:
        sol.checks = check_solution(op, sol)
    return sol


# ------------------------------------------------------------------------------------------ checks on one solution

def _contour_flux(sol: Solution2D, op: Poisson2D, k: int, margin: int = 3) -> tuple[float, float] | None:
    """The flux of eps E around a rectangle `margin` cells outside electrode k's bounding box, and the free charge inside it (None if it is not usable)."""
    ys, xs = np.nonzero(sol.electrode_id == k)
    if len(xs) == 0:
        return None
    i0, i1, j0, j1 = xs.min() - margin, xs.max() + margin, ys.min() - margin, ys.max() + margin
    if i0 < 1 or j0 < 1 or i1 > op.nx - 2 or j1 > op.ny - 2:
        return None
    ring = np.zeros_like(sol.fixed)
    ring[j0, i0:i1 + 1] = ring[j1, i0:i1 + 1] = ring[j0:j1 + 1, i0] = ring[j0:j1 + 1, i1] = True
    if np.any(sol.fixed[ring]):
        return None
    inside = np.zeros_like(sol.fixed)
    inside[j0 + 1:j1, i0 + 1:i1] = True
    if np.any(sol.fixed[inside] & (sol.electrode_id[inside] != k)):
        return None
    e = op.er * EPS0
    h = op.h

    def edge_sum(fv: np.ndarray) -> float:
        return float(fv.sum() - 0.5 * (fv[0] + fv[-1])) * h

    top = edge_sum((e * sol.Ey)[j1, i0:i1 + 1])
    bottom = -edge_sum((e * sol.Ey)[j0, i0:i1 + 1])
    right = edge_sum((e * sol.Ex)[j0:j1 + 1, i1])
    left = -edge_sum((e * sol.Ex)[j0:j1 + 1, i0])
    free_in = float(sol.rho[inside].sum() * h * h)
    return top + bottom + right + left, free_in


def check_solution(op: Poisson2D, sol: Solution2D) -> CheckList:
    ck = CheckList()
    v = sol.V
    # discrete residual
    res = op.K @ v.ravel()
    resid = np.abs(res[op.free] - (sol.rho.ravel() * op.h ** 2)[op.free]).max() if len(op.free) else 0.0
    scale = np.abs(res).max() + 1e-300
    ck.add("the discrete equations K V = ρ h² hold at every free node", resid <= 1e-9 * scale, f"largest residual {resid:.2e} C/m against the largest nodal charge {scale:.2e}")
    # charge conservation
    total = sum(sol.electrode_charge) + sol.wall_charge + sol.free_charge
    qall = op.charges(v)
    scale_q = float(np.abs(qall.ravel()[op.dir]).sum() + np.abs(sol.rho).sum() * op.h ** 2) + 1e-300
    ck.add("charge conservation: conductors + free charge sum to zero", abs(total) <= 1e-9 * scale_q,
           f"electrodes {sum(sol.electrode_charge):.4e}, walls {sol.wall_charge:.4e}, free {sol.free_charge:.4e} C/m (sum {total:.1e})")
    # energy two ways
    if sol.energy_quadratic > 0:
        rel = abs(sol.energy_field - sol.energy_quadratic) / sol.energy_quadratic
        bv = [v[0, 0], v[0, 1], v[1, 0], v[0, -1], v[0, -2], v[1, -1], v[-1, 0], v[-2, 0], v[-1, 1], v[-1, -1], v[-1, -2], v[-2, -1]]
        jump = max(abs(bv[0] - bv[1]), abs(bv[0] - bv[2]), abs(bv[3] - bv[4]), abs(bv[3] - bv[5]), abs(bv[6] - bv[7]), abs(bv[6] - bv[8]), abs(bv[9] - bv[10]), abs(bv[9] - bv[11]))
        sharp = jump > 0.2 * (float(np.ptp(v)) + 1e-300) / 4
        ck.add("energy: ½Σ ε(ΔV)² (links) against ½∫ε|E|² dA (cell-centred field)", rel < (0.3 if sharp else 0.03),
               f"{sol.energy_quadratic:.5e} J/m against {sol.energy_field:.5e} J/m, difference {rel:.2%} " + ("(the edge data jump at a corner, where the energy integral is only logarithmically convergent)" if sharp else "(two discretisations of one integral: O(h²))"))
    # energy = 1/2 sum Q V (the exact discrete identity) -- for fixed nodes and free charge
    q = op.charges(v)
    w_id = 0.5 * float((q.ravel()[op.dir] * v.ravel()[op.dir]).sum() + (sol.rho.ravel() * op.h ** 2 * v.ravel())[op.free].sum())
    if sol.energy_quadratic > 0:
        ck.add("energy identity: ½ Σ(Q_conductors V) + ½ ∫ρV equals the quadratic form", abs(w_id - sol.energy_quadratic) <= 1e-8 * sol.energy_quadratic, f"{w_id:.8e} J/m against {sol.energy_quadratic:.8e} J/m")
    # maximum principle
    if np.all(sol.rho == 0):
        lo, hi = float(v.ravel()[op.dir].min()), float(v.ravel()[op.dir].max())
        ck.add("maximum principle: with no free charge V stays between its boundary extremes", float(v.min()) >= lo - 1e-9 * (abs(lo) + abs(hi) + 1e-300) and float(v.max()) <= hi + 1e-9 * (abs(lo) + abs(hi) + 1e-300),
               f"V in [{v.min():.5g}, {v.max():.5g}] V, boundary values in [{lo:.5g}, {hi:.5g}] V")
    # contour Gauss law
    for k, qk in enumerate(sol.electrode_charge[:3]):
        cf = _contour_flux(sol, op, k)
        if cf is None:
            continue
        flux, free_in = cf
        want = qk + free_in
        if abs(want) > 1e-14:
            ck.add(f"Gauss's law along a contour around electrode {k + 1}", abs(flux - want) <= 0.03 * abs(want) + 1e-12 * scale_q, f"∮ε E·n dl = {flux:.5e} C/m, charge inside = {want:.5e} C/m (interpolated field, O(h))")
    return ck


# ------------------------------------------------------------------------------------------ a different algorithm: the sine transform

def spectral_poisson(rho: np.ndarray, h: float, discrete: bool = True, eps_r: float = 1.0) -> np.ndarray:
    """V on a grid with V = 0 on the walls, from the DST-I of the interior charge: discrete=True uses the eigenvalues of the 5-point operator (identical to the
    finite-volume solution of a homogeneous region), discrete=False the continuous (k pi/L)^2 (the spectral solution, the 'true' answer for a smooth source)."""
    ny, nx = rho.shape
    inner = rho[1:-1, 1:-1]
    rh = sfft.dstn(inner, type=1)
    my, mx = np.meshgrid(np.arange(1, ny - 1), np.arange(1, nx - 1), indexing="ij")
    if discrete:
        lam = (2 - 2 * np.cos(mx * math.pi / (nx - 1))) / h ** 2 + (2 - 2 * np.cos(my * math.pi / (ny - 1))) / h ** 2
    else:
        lam = (mx * math.pi / ((nx - 1) * h)) ** 2 + (my * math.pi / ((ny - 1) * h)) ** 2
    v = np.zeros_like(rho)
    v[1:-1, 1:-1] = sfft.idstn(rh / (EPS0 * eps_r * lam), type=1)
    return v


def check_against_spectral(pb: Problem2D) -> CheckList:
    """For the homogeneous region with grounded walls and a free charge: the sparse solution against the DST (same discrete operator) and against the continuous spectral solution."""
    ck = CheckList()
    if pb.electrodes or pb.dielectrics or any(t.strip() != "0" for t in (pb.bottom, pb.top, pb.left, pb.right)):
        ck.add("the DST comparison needs a homogeneous box with grounded walls", True, "skipped for this geometry")
        return ck
    sol = solve(pb, with_checks=False)
    v_d = spectral_poisson(sol.rho, sol.h, True)
    e1 = float(np.abs(sol.V - v_d).max() / (np.abs(sol.V).max() + 1e-300))
    ck.add("the sparse solve equals the sine-transform solve of the same discrete operator", e1 < 1e-9, f"largest relative difference {e1:.2e}")
    v_c = spectral_poisson(sol.rho, sol.h, False)
    e2 = float(np.abs(sol.V - v_c).max() / (np.abs(v_c).max() + 1e-300))
    ck.add("the grid solution is within O(h²) of the continuous spectral solution", e2 < 5 * (sol.h / min(pb.lx, sol.y[-1])) ** 2 * 10 + 1e-12, f"largest relative difference {e2:.2e} at h = {sol.h:.3g} m")
    return ck


# ------------------------------------------------------------------------------------------ separation of variables for Laplace's equation

def _sh_ratio(a: np.ndarray, s: float | np.ndarray, length: float) -> np.ndarray:
    """sinh(a s)/sinh(a L) for 0 <= s <= L without overflow."""
    return (np.exp(a * (s - length)) - np.exp(-a * (s + length))) / (1 - np.exp(-2 * a * length))


def laplace_rectangle_series(lx: float, ly: float, bottom: Callable, top: Callable, left: Callable, right: Callable, x: np.ndarray, y: np.ndarray, modes: int = 400) -> np.ndarray:
    """V(x, y) of Laplace's equation with edge potentials given as functions of x (bottom, top) or y (left, right): four sinh series (exact, no grid)."""
    xq, wq = gauss_legendre(2000)
    n = np.arange(1, modes + 1)
    xs, ys = 0.5 * lx * (xq + 1), 0.5 * ly * (xq + 1)
    out = np.zeros(np.broadcast(x, y).shape)

    def coeff(g: Callable, s: np.ndarray, length: float) -> np.ndarray:
        gv = np.asarray(g(s), float) * np.ones_like(s)
        return (2 / length) * 0.5 * length * (np.sin(np.outer(n, s) * math.pi / length) @ (gv * wq))

    bn, tn = coeff(bottom, xs, lx), coeff(top, xs, lx)
    ln_, rn = coeff(left, ys, ly), coeff(right, ys, ly)
    ax, ay = n * math.pi / lx, n * math.pi / ly
    xf, yf = np.asarray(x, float)[..., None], np.asarray(y, float)[..., None]
    out += (np.sin(ax * xf) * (bn * _sh_ratio(ax, ly - yf, ly) + tn * _sh_ratio(ax, yf, ly))).sum(-1)
    out += (np.sin(ay * yf) * (ln_ * _sh_ratio(ay, lx - xf, lx) + rn * _sh_ratio(ay, xf, lx))).sum(-1)
    return out


def check_against_series(pb: Problem2D, sol: Solution2D | None = None) -> CheckList:
    """For Laplace's equation (no charge, no electrodes, no dielectric) the grid solution against the exact series at interior points."""
    ck = CheckList()
    if pb.electrodes or pb.dielectrics or pb.rho.strip() != "0":
        ck.add("the series comparison needs Laplace's equation in a box with edge potentials only", True, "skipped for this geometry")
        return ck
    sol = sol or solve(pb, with_checks=False)
    syms = {"x": sp.Symbol("x", real=True), "y": sp.Symbol("y", real=True)}

    def mk(text: str, var: str) -> Callable:
        e = parse_with(text, syms)
        f = sp.lambdify((syms["x"], syms["y"]), e, "numpy")
        ly = sol.y[-1]
        def call(s_: np.ndarray) -> np.ndarray:
            a_, b_ = ((s_, np.zeros_like(s_)) if var == "bottom" else (s_, np.full_like(s_, ly)) if var == "top" else (np.zeros_like(s_), s_) if var == "left" else (np.full_like(s_, pb.lx), s_))
            return np.asarray(f(a_, b_), float) * np.ones_like(s_)
        return call
    try:
        fb, ft, fl, fr = mk(pb.bottom, "bottom"), mk(pb.top, "top"), mk(pb.left, "left"), mk(pb.right, "right")
    except CrossCuttingError as exc:
        raise EMError(str(exc)) from None
    xs = np.array([0.31, 0.5, 0.68, 0.42, 0.77]) * pb.lx
    ys = np.array([0.5, 0.27, 0.64, 0.8, 0.45]) * sol.y[-1]
    exact = laplace_rectangle_series(pb.lx, sol.y[-1], fb, ft, fl, fr, xs, ys)
    got = sol.sampler()(xs, ys)
    err = float(np.abs(got - exact).max() / (np.abs(exact).max() + 1e-300))
    corners_ok = abs(float(fb(np.array([0.0]))[0]) - float(fl(np.array([0.0]))[0])) < 1e-12
    ck.add("the grid solution agrees with the exact separation-of-variables series at interior points", err < 0.02 if corners_ok else err < 0.08,
           f"largest relative difference {err:.2e} at {len(xs)} points" + ("" if corners_ok else " (the edge data disagree at a corner, which limits the accuracy: Gibbs phenomenon)"))
    return ck


# ------------------------------------------------------------------------------------------ convergence under refinement

def refinement_study(pb: Problem2D, probes: np.ndarray, levels: int = 4, n0: int = 17):
    """The potential at fixed probe points as the grid is refined (n, 2n - 1, ...): returns the project's ConvergenceResult (observed order, Richardson value, GCI)."""
    from math_rep.modules.cc_convergence import convergence_study
    probes = np.atleast_2d(np.asarray(probes, float))

    def run(h: float) -> np.ndarray:
        n = int(round(1.0 / h)) + 1
        p2 = Problem2D(**{**pb.__dict__, "n": n})
        s = solve(p2, with_checks=False)
        return s.sampler()(probes[:, 0] * pb.lx, probes[:, 1] * s.y[-1])

    return convergence_study(run, 1.0 / (n0 - 1), levels, 2.0, expected_order=2.0, order_tol=0.4, name="grid refinement of the potential at the probe points")


# ------------------------------------------------------------------------------------------ Green's function of the grounded rectangle

def green_rectangle(x: np.ndarray, y: np.ndarray, x0: float, y0: float, lx: float, ly: float, modes: int = 150) -> np.ndarray:
    """G(r; r0) with del^2 G = -delta(r - r0) and G = 0 on the walls: (4/(Lx Ly)) sum sin sin sin sin / ((m pi/Lx)^2 + (n pi/Ly)^2). The potential of a line charge lambda is lambda G/eps0."""
    m = np.arange(1, modes + 1)
    lam = (m[:, None] * math.pi / lx) ** 2 + (m[None, :] * math.pi / ly) ** 2
    sx = np.sin(m * math.pi * np.asarray(x, float)[..., None] / lx) * np.sin(m * math.pi * x0 / lx)
    sy = np.sin(m * math.pi * np.asarray(y, float)[..., None] / ly) * np.sin(m * math.pi * y0 / ly)
    return 4 / (lx * ly) * np.einsum("...m,...n,mn->...", sx, sy, 1 / lam)


def check_green(lx: float = 1.0, ly: float = 0.8, x0: float = 0.37, y0: float = 0.45, n: int = 161, modes: int = 200) -> CheckList:
    ck = CheckList()
    pb = Problem2D(lx, ly, n)
    op = Poisson2D(pb)
    i0, j0 = int(round(x0 / op.h)), int(round(y0 / op.h))
    xs, ys = op.x[i0], op.y[j0]
    rho = np.zeros((op.ny, op.nx))
    rho[j0, i0] = 1.0 / op.h ** 2                                  # a unit line charge on one node
    v = op.solve_values(rho, np.zeros((op.ny, op.nx)))
    probes = [(xs + 0.2, ys + 0.1), (xs - 0.15, ys), (xs, ys - 0.25), (xs + 0.05, ys - 0.3), (0.2, 0.2)]
    px = np.array([p[0] for p in probes])
    py = np.array([p[1] for p in probes])
    f = RegularGridInterpolator((op.y, op.x), v, bounds_error=False, fill_value=None)
    grid = f(np.stack([py, px], axis=-1)) * EPS0
    ser = green_rectangle(px, py, xs, ys, lx, op.ly, modes)
    err = float(np.abs(grid - ser).max() / np.abs(ser).max())
    ck.add("the finite-volume point-source solution agrees with the eigenfunction series for G", err < 0.02, f"largest relative difference {err:.2e} at {len(px)} points ≥ 0.1 m from the source (h = {op.h:.3g} m)")
    # the logarithmic singularity: G = -ln r/(2 pi) + smooth
    r = np.array([0.02, 0.04, 0.08])
    gs = green_rectangle(xs + r, np.full(3, ys), xs, ys, lx, op.ly, 1200)
    slope = float((gs[2] - gs[0]) / (math.log(r[2]) - math.log(r[0])))
    ck.add("close to the source G = −ln(r)/(2π) + smooth: the coefficient of ln r is −1/(2π)", abs(slope * (-2 * math.pi) - 1) < 0.03, f"measured slope {slope:.5f}, −1/(2π) = {-1 / (2 * math.pi):.5f}")
    # reciprocity of the finite-volume solution
    j2, i2 = int(round(0.7 * op.ly / op.h)), int(round(0.2 * lx / op.h))
    rho2 = np.zeros_like(rho)
    rho2[j2, i2] = 1.0 / op.h ** 2
    v2 = op.solve_values(rho2, np.zeros_like(v))
    ck.add("reciprocity: G(r₁; r₂) = G(r₂; r₁) for the finite-volume operator", abs(v[j2, i2] - v2[j0, i0]) <= 1e-10 * abs(v[j2, i2]), f"{v[j2, i2] * EPS0:.10e} against {v2[j0, i0] * EPS0:.10e}")
    return ck


# ------------------------------------------------------------------------------------------ capacitance

def capacitance_matrix(pb: Problem2D) -> tuple[np.ndarray, Poisson2D, CheckList]:
    """C (F per metre) with Q = C V for the electrodes of `pb` inside grounded walls: one solve per electrode (the factorisation is shared), plus the checks."""
    k = len(pb.electrodes)
    if k < 1:
        raise EMError("Add at least one electrode.")
    op = Poisson2D(pb)
    zero = np.zeros((op.ny, op.nx))
    cols = []
    sols = []
    for j in range(k):
        vals = [1.0 if m == j else 0.0 for m in range(k)]
        v0 = np.zeros((op.ny, op.nx))
        for m, val in enumerate(vals):
            v0[op.electrode_id == m] = val
        v = op.solve_values(zero, v0)
        q = op.charges(v)
        cols.append([float(q[op.electrode_id == m].sum()) for m in range(k)])
        sols.append(v)
    c = np.array(cols).T                                           # c[i, j] = charge on i when electrode j is at 1 V
    ck = CheckList()
    asym = float(np.abs(c - c.T).max() / (np.abs(c).max() + 1e-300))
    ck.add("reciprocity: C is symmetric (each column came from a separate solve)", asym < 1e-9, f"largest |C_ij − C_ji| / max|C| = {asym:.2e}")
    ev = np.linalg.eigvalsh(0.5 * (c + c.T))
    semi = abs(float(ev.min())) <= 1e-9 * float(ev.max())
    ck.add("C is positive definite (field energy is positive for every set of potentials)", float(ev.min()) > 0 or semi,
           f"eigenvalues from {ev.min():.4e} to {ev.max():.4e} F/m" + (" -- the zero one is the common-mode potential: no conductor is grounded in this set, so shifting every potential changes nothing" if semi else ""))
    off = c - np.diag(np.diag(c))
    ck.add("diagonal entries positive, off-diagonal entries ≤ 0 (induction)", bool(np.all(np.diag(c) > 0) and np.all(off <= 1e-9 * np.abs(c).max())), "diagonal " + ", ".join(f"{d:.4e}" for d in np.diag(c)))
    rows = c.sum(axis=1)
    ck.add("row sums ≥ 0: each conductor's capacitance to the grounded walls is non-negative", bool(np.all(rows >= -1e-9 * np.abs(c).max())), "row sums " + ", ".join(f"{s:.4e}" for s in rows))
    rng = np.random.default_rng(5)
    vv = rng.normal(size=k)
    vfull = np.zeros((op.ny, op.nx))
    for m in range(k):
        vfull[op.electrode_id == m] = vv[m]
    vtot = op.solve_values(zero, vfull)
    ex, ey = _field(vtot, op.h)
    w_field = 0.5 * float(np.sum(op.er * EPS0 * (ex ** 2 + ey ** 2)) * op.h ** 2)
    w_c = 0.5 * float(vv @ c @ vv)
    ck.add("W = ½ Vᵀ C V equals the field energy ½∫ε|E|² for random potentials", abs(w_c - w_field) <= 0.03 * w_c, f"{w_c:.5e} J/m from C against {w_field:.5e} J/m from the field (difference {abs(w_c - w_field) / w_c:.2%})")
    return c, op, ck


def coax_capacitance(a: float, b: float, eps_r: float = 1.0) -> float:
    """C per length of a coaxial cable: 2 pi eps0 eps_r / ln(b/a)."""
    return 2 * math.pi * EPS0 * eps_r / math.log(b / a)


def two_cylinders_capacitance(a: float, d: float) -> float:
    """C per length between two parallel cylinders of radius a with axes d apart: pi eps0 / arccosh(d/(2a))."""
    return math.pi * EPS0 / math.acosh(d / (2 * a))


def wire_over_plane_capacitance(a: float, height: float) -> float:
    """C per length of a cylinder of radius a with axis `height` above a ground plane: 2 pi eps0 / arccosh(height/a)."""
    return 2 * math.pi * EPS0 / math.acosh(height / a)


def parallel_plate_capacitance(width: float, gap: float, eps_r: float = 1.0) -> float:
    """C per length of wide parallel plates, ignoring the fringe field: eps0 eps_r width / gap."""
    return EPS0 * eps_r * width / gap


# ------------------------------------------------------------------------------------------ matrix tools for a capacitance matrix (the Matrix workbench's territory)

@dataclass
class CapacitanceAnalysis:
    charges: np.ndarray
    energy: float
    potential_coefficients: np.ndarray
    checks: CheckList
    floating: dict[str, np.ndarray] = field(default_factory=dict)


def analyze_capacitance(c: np.ndarray, v: np.ndarray, floating: list[int] | None = None) -> CapacitanceAnalysis:
    """Q = C V, W = ½ Vᵀ C V, the coefficients of potential P = C⁻¹, and (optionally) conductors left FLOATING (Q = 0): their potentials follow from the
    Schur complement, V_f = −C_ff⁻¹ C_fb V_b, and the effective capacitance matrix of the driven ones is C_bb − C_bf C_ff⁻¹ C_fb."""
    c = np.asarray(c, float)
    v = np.asarray(v, float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise EMError("The capacitance matrix must be square.")
    if v.shape != (c.shape[0],):
        raise EMError(f"Give {c.shape[0]} potentials, one per conductor.")
    ck = CheckList()
    scale = float(np.abs(c).max()) + 1e-300
    ck.add("C is symmetric (reciprocity)", float(np.abs(c - c.T).max()) <= 1e-9 * scale, f"largest |C_ij − C_ji| = {np.abs(c - c.T).max():.2e}")
    ev = np.linalg.eigvalsh(0.5 * (c + c.T))
    semi = abs(float(ev.min())) <= 1e-9 * float(ev.max())
    ck.add("C is positive definite (a field has positive energy)", float(ev.min()) > 0 or semi, f"smallest eigenvalue {ev.min():.4e}" + (" (zero: the conductors form an isolated set, only potential DIFFERENCES matter)" if semi else ""))
    off = c - np.diag(np.diag(c))
    ck.add("Maxwell sign pattern: C_ii > 0 and C_ij ≤ 0 for i ≠ j", bool(np.all(np.diag(c) > 0) and np.all(off <= 1e-12 * scale)), "diagonal " + ", ".join(f"{d:.4g}" for d in np.diag(c)))
    q = c @ v
    w = 0.5 * float(v @ q)
    p = np.linalg.inv(c) if float(ev.min()) > 1e-9 * float(ev.max()) else np.full_like(c, np.nan)
    if np.all(np.isfinite(p)):
        ck.add("P = C⁻¹ recovers the potentials from the charges", float(np.abs(p @ q - v).max()) <= 1e-9 * (np.abs(v).max() + 1e-300), f"largest |P Q − V| = {np.abs(p @ q - v).max():.2e}")
    out = CapacitanceAnalysis(q, w, p, ck)
    if floating:
        n = c.shape[0]
        fl = sorted(set(int(k) for k in floating))
        if any(k < 0 or k >= n for k in fl) or len(fl) >= n:
            raise EMError("Choose at least one driven conductor and valid floating indices.")
        bd = [k for k in range(n) if k not in fl]
        cff, cfb, cbb = c[np.ix_(fl, fl)], c[np.ix_(fl, bd)], c[np.ix_(bd, bd)]
        vf = -np.linalg.solve(cff, cfb @ v[bd])
        ceff = cbb - cfb.T @ np.linalg.solve(cff, cfb)
        full = v.copy()
        full[fl] = vf
        ck.add("the floating conductors carry no net charge", float(np.abs((c @ full)[fl]).max()) <= 1e-9 * scale * (np.abs(full).max() + 1e-300), f"largest residual charge {np.abs((c @ full)[fl]).max():.2e}")
        out.floating = {"potentials": vf, "effective_capacitance": ceff, "driven": np.array(bd), "floating": np.array(fl)}
    return out


# ------------------------------------------------------------------------------------------ a small grid operator, for the Matrix workbench

def laplacian_matrix(nx: int, ny: int) -> np.ndarray:
    """The 5-point −∇² (units of 1/h²) on an nx × ny block of interior nodes with grounded walls: the matrix whose inverse is the discrete Green's function."""
    ix = sps.diags([2 * np.ones(nx), -np.ones(nx - 1), -np.ones(nx - 1)], [0, -1, 1])
    iy = sps.diags([2 * np.ones(ny), -np.ones(ny - 1), -np.ones(ny - 1)], [0, -1, 1])
    return (sps.kron(sps.identity(ny), ix) + sps.kron(iy, sps.identity(nx))).toarray()


def laplacian_eigenvalues(nx: int, ny: int) -> np.ndarray:
    """The closed form of the same matrix's eigenvalues: (2 − 2 cos(j pi/(nx + 1))) + (2 − 2 cos(k pi/(ny + 1)))."""
    j = np.arange(1, nx + 1)
    k = np.arange(1, ny + 1)
    return np.sort((2 - 2 * np.cos(j * math.pi / (nx + 1)))[None, :].repeat(ny, 0).ravel() + (2 - 2 * np.cos(k * math.pi / (ny + 1)))[:, None].repeat(nx, 1).ravel())


# ------------------------------------------------------------------------------------------ presets

PRESETS: dict[str, Problem2D] = {
    "Box with one raised wall (Laplace)": Problem2D(1.0, 1.0, 81, "0", "100", "0", "0"),
    "Box, two walls at ±V (a linear ramp would be exact)": Problem2D(1.0, 1.0, 81, "0", "0", "100*y", "100*y"),
    "Charged blob in a grounded box (Poisson)": Problem2D(1.0, 1.0, 81, "0", "0", "0", "0", "1e-9*exp(-((x-0.5)**2+(y-0.5)**2)/0.01)"),
    "Parallel plates (finite width, in a box)": Problem2D(1.0, 1.0, 101, "0", "0", "0", "0", "0", [Shape("rect", (0.25, 0.60, 0.75, 0.62), 1.0), Shape("rect", (0.25, 0.40, 0.75, 0.42), 0.0)]),
    "Coaxial cable (inner disc at 1 V, outer conductor grounded)": Problem2D(1.0, 1.0, 161, "0", "0", "0", "0", "0", [Shape("circle", (0.5, 0.5, 0.1), 1.0), Shape("outside", (0.5, 0.5, 0.4), 0.0)]),
    "Dielectric slab between plates": Problem2D(1.0, 1.0, 101, "0", "0", "0", "0", "0", [Shape("rect", (0.2, 0.7, 0.8, 0.72), 1.0), Shape("rect", (0.2, 0.28, 0.8, 0.30), 0.0)], [Shape("rect", (0.2, 0.30, 0.8, 0.50), 4.0)]),
    "Two charged cylinders (+1 V and −1 V)": Problem2D(1.0, 1.0, 161, "0", "0", "0", "0", "0", [Shape("circle", (0.35, 0.5, 0.06), 1.0), Shape("circle", (0.65, 0.5, 0.06), -1.0)]),
}

__all__ = ["Problem2D", "Shape", "Solution2D", "Poisson2D", "solve", "parse_shapes", "PRESETS"]
