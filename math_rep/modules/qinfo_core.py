"""
Quantum information, part 1: STATES, ENTROPIES AND ENTANGLEMENT -- Streamlit-free.

A state is a density matrix ρ (Hermitian, trace 1, positive semi-definite) on a system with subsystem dimensions `dims`
(for n qubits dims = [2]*n). A pure state is given as a ket and turned into ρ = |ψ⟩⟨ψ|.

MEASURES (all computed from ρ, in bits unless asked for nats):
  purity Tr ρ², von Neumann entropy S(ρ), linear entropy, spectrum, Bloch vector (one qubit);
  fidelity F(ρ, σ) = (Tr √(√ρ σ √ρ))² (Uhlmann, equal to |⟨ψ|φ⟩|² for pure states), trace distance ½‖ρ − σ‖₁, relative entropy S(ρ‖σ);
  partial trace and partial transpose over any subset of subsystems;
  for a bipartition A|B: the Schmidt decomposition (pure states), entanglement entropy, the mutual information I(A:B),
  the negativity N = (‖ρ^{T_B}‖₁ − 1)/2 and logarithmic negativity, the PPT test, and for two qubits Wootters' concurrence,
  the entanglement of formation and the Horodecki CHSH maximum 2√(s₁² + s₂²).

CHECKS that are computed on every analysis and do not reuse the number they check:
  ρ is a state (Hermitian, trace 1, no negative eigenvalue); 1/d ≤ Tr ρ² ≤ 1; 0 ≤ S ≤ log d; the Fuchs–van de Graaf inequalities
  1 − √F ≤ T ≤ √(1 − F); subadditivity and Araki–Lieb |S_A − S_B| ≤ S_AB ≤ S_A + S_B; for a PURE bipartite state S_A = S_B, the
  Schmidt coefficients squared equal the eigenvalues of the reduced state, the entanglement of formation and entropy of entanglement
  agree, and the negativity equals ((Σ√λᵢ)² − 1)/2; for two qubits concurrence > 0 exactly when the negativity > 0 (Peres–Horodecki)
  and a separable state obeys the CHSH bound 2.
"""
import math
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import linalg as sla

from math_rep.modules.matrix_core import MatrixInputError, grid_to_matrix, parse_cell, parse_matrix_text, to_numpy
from math_rep.modules.quantum_common import CheckList

MAX_STATE_DIM = 16
MAX_OPERATOR_DIM = 24           # operators (Hamiltonians, jump operators) may be a little larger than states: a truncated oscillator
TOL = 1e-9

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)
PAULIS = [I2, SX, SY, SZ]


class QInfoError(ValueError):
    """The state, channel or dynamics cannot be built from these inputs (the message says what to change)."""


# ------------------------------------------------------------------------------------------ parsing

def parse_dims(text: str) -> list[int]:
    """'2,2' or '2 2 2' -> [2, 2, 2]."""
    parts = [p for p in re.split(r"[,\s;x×]+", (text or "").strip()) if p]
    if not parts:
        raise QInfoError("Give the subsystem dimensions, for example 2, 2 for two qubits.")
    try:
        dims = [int(p) for p in parts]
    except ValueError:
        raise QInfoError("The subsystem dimensions must be whole numbers, for example 2, 2.") from None
    if any(d < 2 for d in dims):
        raise QInfoError("Every subsystem needs dimension at least 2.")
    if math.prod(dims) > MAX_STATE_DIM:
        raise QInfoError(f"The total dimension {math.prod(dims)} exceeds the limit of {MAX_STATE_DIM} (four qubits).")
    return dims


def parse_ket(text: str) -> np.ndarray:
    """Amplitudes 'a, b, c, …' (numbers, fractions, sqrt(2), I) as a normalised complex vector."""
    cells = [c for c in re.split(r"[,;\n]+", (text or "").strip()) if c.strip()]
    if not cells:
        raise QInfoError("Give the amplitudes of the ket, for example 1, 0, 0, 1 (it is normalised for you).")
    try:
        v = np.array([complex(sp.N(parse_cell(c, []))) for c in cells], dtype=complex)
    except (MatrixInputError, TypeError, ValueError) as exc:
        raise QInfoError(f"Amplitudes must be numbers: {exc}") from None
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-14:
        raise QInfoError("A ket cannot be zero.")
    if len(v) > MAX_STATE_DIM:
        raise QInfoError(f"The state has {len(v)} amplitudes; the limit is {MAX_STATE_DIM}.")
    return v / nrm


def parse_operator(text: str, dim: int | None = None, what: str = "operator") -> np.ndarray:
    """A complex matrix from pasted text ([[0,1],[1,0]], MATLAB, LaTeX, rows); entries are numbers or expressions without parameters."""
    try:
        rows = parse_matrix_text(text)
        m = to_numpy(grid_to_matrix(rows, []))
    except MatrixInputError as exc:
        raise QInfoError(f"The {what} could not be read: {exc}") from None
    m = np.asarray(m, dtype=complex)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise QInfoError(f"The {what} must be a square matrix (it is {m.shape[0]} × {m.shape[1]}).")
    if dim is not None and m.shape[0] != dim:
        raise QInfoError(f"The {what} must be {dim} × {dim} to act on this system (it is {m.shape[0]} × {m.shape[0]}).")
    if m.shape[0] > MAX_OPERATOR_DIM:
        raise QInfoError(f"The {what} is larger than the limit {MAX_OPERATOR_DIM} × {MAX_OPERATOR_DIM}.")
    return m


def split_matrices(text: str, dim: int | None = None, what: str = "operator") -> list[np.ndarray]:
    """Several matrices separated by a blank line (or a line of ---), e.g. Kraus operators or jump operators."""
    chunks = [c for c in re.split(r"\n\s*\n|\n\s*-{3,}\s*\n", (text or "").strip()) if c.strip()]
    if not chunks:
        raise QInfoError(f"Give at least one {what}.")
    return [parse_operator(c, dim, what) for c in chunks]


# ------------------------------------------------------------------------------------------ states

def density_from_ket(psi: np.ndarray) -> np.ndarray:
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    return np.outer(psi, psi.conj())


def ket_ghz(n: int) -> np.ndarray:
    v = np.zeros(2 ** n, dtype=complex)
    v[0] = v[-1] = 1 / math.sqrt(2)
    return v


def ket_w(n: int) -> np.ndarray:
    v = np.zeros(2 ** n, dtype=complex)
    for k in range(n):
        v[1 << k] = 1 / math.sqrt(n)
    return v


BELL = {"Φ+": np.array([1, 0, 0, 1]) / math.sqrt(2), "Φ−": np.array([1, 0, 0, -1]) / math.sqrt(2), "Ψ+": np.array([0, 1, 1, 0]) / math.sqrt(2), "Ψ−": np.array([0, 1, -1, 0]) / math.sqrt(2)}


def named_state(name: str, **kw: float) -> tuple[np.ndarray, list[int], str]:
    """(ρ, dims, description). Names: bell:Φ+|Φ−|Ψ+|Ψ−, ghz, w, zeros, plus, werner, mixed, random_pure, random_mixed, thermal."""
    n = int(kw.get("n", 2))
    if name.startswith("bell:"):
        key = name.split(":", 1)[1]
        if key not in BELL:
            raise QInfoError(f"Unknown Bell state '{key}'.")
        return density_from_ket(BELL[key].astype(complex)), [2, 2], f"Bell state |{key}⟩"
    if name in ("ghz", "w", "zeros", "plus") and not 1 <= n <= 4:
        raise QInfoError("Use between 1 and 4 qubits.")
    if name == "ghz":
        return density_from_ket(ket_ghz(n)), [2] * n, f"{n}-qubit GHZ state"
    if name == "w":
        if n < 2:
            raise QInfoError("A W state needs at least 2 qubits.")
        return density_from_ket(ket_w(n)), [2] * n, f"{n}-qubit W state"
    if name == "zeros":
        v = np.zeros(2 ** n, dtype=complex)
        v[0] = 1
        return density_from_ket(v), [2] * n, f"|{'0' * n}⟩"
    if name == "plus":
        return density_from_ket(np.ones(2 ** n, dtype=complex) / math.sqrt(2 ** n)), [2] * n, f"|+⟩^⊗{n}"
    if name == "werner":
        p = float(kw.get("p", 0.8))
        if not 0 <= p <= 1:
            raise QInfoError("The Werner parameter p must lie in [0, 1].")
        rho = p * density_from_ket(BELL["Ψ−"].astype(complex)) + (1 - p) * np.eye(4, dtype=complex) / 4
        return rho, [2, 2], f"Werner state p = {p:g}  (p|Ψ−⟩⟨Ψ−| + (1−p) I/4)"
    if name == "mixed":
        d = int(kw.get("d", 2))
        if not 2 <= d <= MAX_STATE_DIM:
            raise QInfoError(f"The dimension must be between 2 and {MAX_STATE_DIM}.")
        return np.eye(d, dtype=complex) / d, [d], f"maximally mixed state, d = {d}"
    if name == "random_pure":
        dims = [2] * n
        rng = np.random.default_rng(int(kw.get("seed", 1)))
        v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        return density_from_ket(v / np.linalg.norm(v)), dims, f"random pure state of {n} qubit(s) (seed {int(kw.get('seed', 1))})"
    if name == "random_mixed":
        dims = [2] * n
        rng = np.random.default_rng(int(kw.get("seed", 1)))
        d = 2 ** n
        g = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho = g @ g.conj().T
        return rho / np.trace(rho).real, dims, f"random mixed state of {n} qubit(s) (Hilbert–Schmidt ensemble, seed {int(kw.get('seed', 1))})"
    raise QInfoError(f"Unknown state '{name}'.")


def thermal_state(h: np.ndarray, beta: float) -> np.ndarray:
    if beta < 0:
        raise QInfoError("β = 1/(k_B T) must not be negative.")
    w, v = np.linalg.eigh((h + h.conj().T) / 2)
    p = np.exp(-beta * (w - w.min()))
    p /= p.sum()
    return (v * p) @ v.conj().T


# ------------------------------------------------------------------------------------------ validity and single-state measures

def validity(rho: np.ndarray, tol: float = 1e-8) -> tuple[bool, str]:
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        return False, "ρ must be a square matrix"
    if not np.allclose(rho, rho.conj().T, atol=tol):
        return False, f"ρ is not Hermitian (largest asymmetry {float(np.max(np.abs(rho - rho.conj().T))):.2e})"
    tr = np.trace(rho).real
    if abs(tr - 1) > tol * max(1.0, abs(tr)):
        return False, f"Tr ρ = {tr:.8g}, not 1"
    lam = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    if lam.min() < -tol:
        return False, f"ρ has a negative eigenvalue {lam.min():.3e}: it is not positive semi-definite"
    return True, f"Hermitian, Tr ρ = 1, smallest eigenvalue {lam.min():.2e}"


def require_state(rho: np.ndarray) -> np.ndarray:
    ok, msg = validity(rho)
    if not ok:
        raise QInfoError(f"This is not a density matrix: {msg}.")
    return (rho + rho.conj().T) / 2


def eigenvalues(rho: np.ndarray) -> np.ndarray:
    lam = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    return np.clip(lam, 0.0, None)[::-1]


def purity(rho: np.ndarray) -> float:
    return float(np.trace(rho @ rho).real)


def entropy(rho: np.ndarray, base: float = 2.0) -> float:
    lam = eigenvalues(rho)
    lam = lam[lam > 1e-15]
    return max(0.0, float(-np.sum(lam * np.log(lam)) / math.log(base)))


def bloch_vector(rho: np.ndarray) -> np.ndarray:
    if rho.shape != (2, 2):
        raise QInfoError("The Bloch vector is defined for a single qubit.")
    return np.array([np.trace(p @ rho).real for p in (SX, SY, SZ)])


def sqrtm_psd(a: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((a + a.conj().T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T


def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Uhlmann fidelity F = (Tr √(√ρ σ √ρ))²  (squared convention: equals |⟨ψ|φ⟩|² for pure states)."""
    sr = sqrtm_psd(rho)
    m = sr @ sigma @ sr
    w = np.clip(np.linalg.eigvalsh((m + m.conj().T) / 2), 0, None)
    return float(min(1.0, np.sum(np.sqrt(w)) ** 2))


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    return float(0.5 * np.sum(np.abs(np.linalg.eigvalsh((rho - sigma + (rho - sigma).conj().T) / 2))))


def relative_entropy(rho: np.ndarray, sigma: np.ndarray, base: float = 2.0) -> float:
    """S(ρ‖σ) = Tr ρ (log ρ − log σ); +inf if the support of ρ is not inside the support of σ."""
    wr, vr = np.linalg.eigh((rho + rho.conj().T) / 2)
    ws, vs = np.linalg.eigh((sigma + sigma.conj().T) / 2)
    total = 0.0
    for i, lam in enumerate(wr):
        if lam < 1e-14:
            continue
        overlap = np.abs(vs.conj().T @ vr[:, i]) ** 2
        if np.any((ws < 1e-14) & (overlap > 1e-12)):
            return math.inf
        total += lam * (math.log(lam) - float(np.sum(overlap[ws > 1e-14] * np.log(ws[ws > 1e-14]))))
    return float(total / math.log(base))


# ------------------------------------------------------------------------------------------ subsystems

def partial_trace(rho: np.ndarray, dims: list[int], keep: list[int]) -> np.ndarray:
    """ρ reduced to the subsystems in `keep` (in increasing order)."""
    n = len(dims)
    if math.prod(dims) != rho.shape[0]:
        raise QInfoError(f"The dimensions {dims} (product {math.prod(dims)}) do not match a {rho.shape[0]} × {rho.shape[0]} matrix.")
    keep = sorted(keep)
    if not keep or any(k < 0 or k >= n for k in keep):
        raise QInfoError("Choose at least one valid subsystem to keep.")
    t = rho.reshape(dims + dims)
    traced = [i for i in range(n) if i not in keep]
    # trace out from the highest index down so earlier axes keep their positions
    for k, i in enumerate(sorted(traced, reverse=True)):
        remaining = t.ndim // 2
        t = np.trace(t, axis1=i, axis2=i + remaining)
    d_keep = math.prod(dims[i] for i in keep)
    return t.reshape(d_keep, d_keep)


def partial_transpose(rho: np.ndarray, dims: list[int], subsystems: list[int]) -> np.ndarray:
    n = len(dims)
    t = rho.reshape(dims + dims)
    perm = list(range(2 * n))
    for s in subsystems:
        perm[s], perm[s + n] = perm[s + n], perm[s]
    return t.transpose(perm).reshape(rho.shape)


# ------------------------------------------------------------------------------------------ bipartite entanglement

def schmidt_coefficients(psi: np.ndarray, dims: list[int], subsystem_a: list[int]) -> np.ndarray:
    """Schmidt coefficients (descending) of a pure state across A | rest."""
    n = len(dims)
    a = sorted(subsystem_a)
    b = [i for i in range(n) if i not in a]
    t = np.asarray(psi, dtype=complex).reshape(dims).transpose(a + b)
    m = t.reshape(math.prod(dims[i] for i in a), math.prod(dims[i] for i in b))
    return np.linalg.svd(m, compute_uv=False)


def negativity(rho: np.ndarray, dims: list[int], subsystems: list[int]) -> float:
    w = np.linalg.eigvalsh((lambda m: (m + m.conj().T) / 2)(partial_transpose(rho, dims, subsystems)))
    return float(np.sum(np.abs(w[w < 0])))


def log_negativity(rho: np.ndarray, dims: list[int], subsystems: list[int]) -> float:
    pt = partial_transpose(rho, dims, subsystems)
    w = np.linalg.eigvalsh((pt + pt.conj().T) / 2)
    return float(math.log2(max(1.0, np.sum(np.abs(w)))))


def concurrence(rho: np.ndarray) -> float:
    """Wootters: C = max(0, λ₁ − λ₂ − λ₃ − λ₄), λᵢ the square roots of the eigenvalues of ρ ρ̃ in decreasing order, ρ̃ = (σy⊗σy) ρ* (σy⊗σy)."""
    if rho.shape != (4, 4):
        raise QInfoError("Concurrence is defined for two qubits (a 4 × 4 density matrix).")
    yy = np.kron(SY, SY)
    rt = yy @ rho.conj() @ yy
    ev = np.linalg.eigvals(rho @ rt)
    lam = np.sort(np.sqrt(np.clip(ev.real, 0, None)))[::-1]
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


def binary_entropy(x: float) -> float:
    if x <= 0 or x >= 1:
        return 0.0
    return float(-x * math.log2(x) - (1 - x) * math.log2(1 - x))


def entanglement_of_formation(c: float) -> float:
    return binary_entropy((1 + math.sqrt(max(0.0, 1 - c * c))) / 2)


def chsh_max(rho: np.ndarray) -> float:
    """Horodecki: the largest CHSH value over all measurement settings is 2√(s₁² + s₂²), s the two largest singular values of T_ij = Tr ρ σᵢ⊗σⱼ."""
    if rho.shape != (4, 4):
        raise QInfoError("The CHSH maximum is defined for two qubits.")
    t = np.array([[np.trace(rho @ np.kron(PAULIS[i], PAULIS[j])).real for j in (1, 2, 3)] for i in (1, 2, 3)])
    s = np.sort(np.linalg.svd(t, compute_uv=False))[::-1]
    return float(2 * math.sqrt(s[0] ** 2 + s[1] ** 2))


# ------------------------------------------------------------------------------------------ the analysis

@dataclass
class StateReport:
    rho: np.ndarray
    dims: list[int]
    pure: bool
    purity: float
    entropy: float
    spectrum: np.ndarray
    bloch: np.ndarray | None
    subsystem: list[int]                      # the subsystems forming A
    reduced_a: np.ndarray | None = None
    reduced_b: np.ndarray | None = None
    entropy_a: float | None = None
    entropy_b: float | None = None
    mutual_information: float | None = None
    negativity: float | None = None
    log_negativity: float | None = None
    ppt: bool | None = None
    schmidt: np.ndarray | None = None
    concurrence: float | None = None
    eof: float | None = None
    chsh: float | None = None
    checks: CheckList = field(default_factory=CheckList)


def analyse_state(rho: np.ndarray, dims: list[int], subsystem_a: list[int] | None = None) -> StateReport:
    rho = require_state(np.asarray(rho, dtype=complex))
    d = rho.shape[0]
    if math.prod(dims) != d:
        raise QInfoError(f"The dimensions {dims} (product {math.prod(dims)}) do not match the {d} × {d} state.")
    lam = eigenvalues(rho)
    pur = purity(rho)
    pure = pur > 1 - 1e-9
    rep = StateReport(rho, dims, pure, pur, entropy(rho), lam, bloch_vector(rho) if d == 2 else None, subsystem_a or [])
    cl = rep.checks
    ok, msg = validity(rho)
    cl.add("ρ is a density matrix (Hermitian, trace 1, positive semi-definite)", ok, msg)
    cl.add("1/d ≤ Tr ρ² ≤ 1", 1 / d - 1e-9 <= pur <= 1 + 1e-9, f"Tr ρ² = {pur:.8f}, 1/d = {1 / d:.6f}")
    cl.add("0 ≤ S(ρ) ≤ log₂ d", -1e-9 <= rep.entropy <= math.log2(d) + 1e-9, f"S = {rep.entropy:.6f} bits, log₂ d = {math.log2(d):.6f}")
    cl.add("the eigenvalues sum to 1", abs(float(np.sum(lam)) - 1) < 1e-9, f"Σλ = {float(np.sum(lam)):.12f}")
    if pure:
        cl.add("a pure state (Tr ρ² = 1) has zero entropy", rep.entropy < 1e-6, f"S = {rep.entropy:.2e}")
    # fidelity/trace-distance consistency against the maximally mixed state
    mm = np.eye(d, dtype=complex) / d
    f, t = fidelity(rho, mm), trace_distance(rho, mm)
    cl.add("Fuchs–van de Graaf: 1 − √F ≤ T ≤ √(1 − F) (against the maximally mixed state)", 1 - math.sqrt(f) - 1e-8 <= t <= math.sqrt(max(0.0, 1 - f)) + 1e-8, f"F = {f:.6f}, T = {t:.6f}")
    if len(dims) < 2 or not subsystem_a:
        return rep
    n = len(dims)
    a = sorted(subsystem_a)
    b = [i for i in range(n) if i not in a]
    if not b or any(i < 0 or i >= n for i in a):
        raise QInfoError("Choose a proper subset of the subsystems for A (the rest forms B).")
    rep.reduced_a, rep.reduced_b = partial_trace(rho, dims, a), partial_trace(rho, dims, b)
    rep.entropy_a, rep.entropy_b = entropy(rep.reduced_a), entropy(rep.reduced_b)
    sab = rep.entropy
    rep.mutual_information = rep.entropy_a + rep.entropy_b - sab
    rep.negativity = negativity(rho, dims, b)
    rep.log_negativity = log_negativity(rho, dims, b)
    rep.ppt = rep.negativity < 1e-9
    cl.add("the reduced states have trace 1", abs(np.trace(rep.reduced_a).real - 1) < 1e-9 and abs(np.trace(rep.reduced_b).real - 1) < 1e-9, "Tr ρ_A = Tr ρ_B = 1")
    cl.add("subadditivity and Araki–Lieb: |S_A − S_B| ≤ S_AB ≤ S_A + S_B", abs(rep.entropy_a - rep.entropy_b) - 1e-8 <= sab <= rep.entropy_a + rep.entropy_b + 1e-8,
           f"S_A = {rep.entropy_a:.5f}, S_B = {rep.entropy_b:.5f}, S_AB = {sab:.5f}")
    cl.add("the mutual information I(A:B) = S_A + S_B − S_AB is non-negative", rep.mutual_information >= -1e-8, f"I = {rep.mutual_information:.6f} bits")
    if pure:
        psi = np.linalg.eigh(rho)[1][:, -1]
        sc = schmidt_coefficients(psi, dims, a)
        rep.schmidt = sc
        lam_a = eigenvalues(rep.reduced_a)
        k = min(len(sc), len(lam_a))
        cl.add("pure state: S_A = S_B", abs(rep.entropy_a - rep.entropy_b) < 1e-8, f"S_A = {rep.entropy_a:.8f}, S_B = {rep.entropy_b:.8f}")
        cl.add("pure state: Schmidt coefficients squared equal the eigenvalues of the reduced state", bool(np.allclose(np.sort(sc[:k] ** 2)[::-1], lam_a[:k], atol=1e-8)),
               f"Σ s² = {float(np.sum(sc ** 2)):.10f}")
        cl.add("pure state: negativity = ((Σ s)² − 1)/2 from the Schmidt coefficients", abs(rep.negativity - (float(np.sum(sc)) ** 2 - 1) / 2) < 1e-7, f"N = {rep.negativity:.8f}")
    if dims == [2, 2]:
        rep.concurrence = concurrence(rho)
        rep.eof = entanglement_of_formation(rep.concurrence)
        rep.chsh = chsh_max(rho)
        cl.add("two qubits: concurrence > 0 exactly when the negativity > 0 (Peres–Horodecki)", (rep.concurrence > 1e-7) == (rep.negativity > 1e-7), f"C = {rep.concurrence:.6f}, N = {rep.negativity:.6f}")
        cl.add("two qubits: a separable (PPT) state obeys the CHSH bound S ≤ 2", (not rep.ppt) or rep.chsh <= 2 + 1e-8, f"S_max = {rep.chsh:.6f}")
        cl.add("two qubits: S_max ≤ 2√2 (Tsirelson)", rep.chsh <= 2 * math.sqrt(2) + 1e-8, f"S_max = {rep.chsh:.6f}")
        if pure:
            cl.add("two qubits, pure: entanglement of formation = entropy of entanglement", abs(rep.eof - rep.entropy_a) < 1e-6, f"E_F = {rep.eof:.8f}, S_A = {rep.entropy_a:.8f}")
            psi = np.linalg.eigh(rho)[1][:, -1]
            cl.add("two qubits, pure: concurrence = 2|ad − bc|", abs(rep.concurrence - 2 * abs(psi[0] * psi[3] - psi[1] * psi[2])) < 1e-7, f"C = {rep.concurrence:.8f}")
    return rep


def sqrtm(a: np.ndarray) -> np.ndarray:
    return sla.sqrtm(a)


def compare_states(rho: np.ndarray, sigma: np.ndarray) -> tuple[dict[str, float], CheckList]:
    """Fidelity, trace distance and relative entropies of two states of the same size, with the Fuchs–van de Graaf check."""
    rho, sigma = require_state(np.asarray(rho, dtype=complex)), require_state(np.asarray(sigma, dtype=complex))
    if rho.shape != sigma.shape:
        raise QInfoError(f"The states have different sizes ({rho.shape[0]} and {sigma.shape[0]}).")
    f, t = fidelity(rho, sigma), trace_distance(rho, sigma)
    out = {"fidelity": f, "sqrt_fidelity": math.sqrt(f), "trace_distance": t, "relative_entropy_rho_sigma": relative_entropy(rho, sigma), "relative_entropy_sigma_rho": relative_entropy(sigma, rho)}
    cl = CheckList()
    cl.add("Fuchs–van de Graaf: 1 − √F ≤ T ≤ √(1 − F)", 1 - math.sqrt(f) - 1e-8 <= t <= math.sqrt(max(0.0, 1 - f)) + 1e-8, f"F = {f:.6f}, T = {t:.6f}")
    cl.add("0 ≤ F ≤ 1 and 0 ≤ T ≤ 1", -1e-9 <= f <= 1 + 1e-9 and -1e-9 <= t <= 1 + 1e-9, f"F = {f:.6f}, T = {t:.6f}")
    cl.add("symmetry: F(ρ, σ) = F(σ, ρ)", abs(f - fidelity(sigma, rho)) < 1e-8, f"difference {abs(f - fidelity(sigma, rho)):.1e}")
    cl.add("relative entropies are non-negative (Klein's inequality)", all(v >= -1e-8 for v in (out["relative_entropy_rho_sigma"], out["relative_entropy_sigma_rho"])), "S(ρ‖σ) ≥ 0, S(σ‖ρ) ≥ 0")
    return out, cl
