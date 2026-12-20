"""
Quantum information, part 2: QUANTUM CHANNELS -- Streamlit-free.

A channel Φ maps states to states: Φ(ρ) = Σ_k K_k ρ K_k† with the Kraus operators K_k, trace preserving when Σ K_k† K_k = I.
Every channel here is described by its Kraus operators; from them the module derives
  * the CHOI matrix J = Σ_ij |i⟩⟨j| ⊗ Φ(|i⟩⟨j|) = Σ_k |K_k⟩⟩⟨⟨K_k|  (|K⟩⟩ = Σ_i |i⟩ ⊗ K|i⟩), positive semi-definite exactly for a
    completely positive map, with Tr J = d_in, and Tr_out J = I for a trace-preserving one;
  * for one qubit the PAULI TRANSFER MATRIX and the affine action on the Bloch ball r → T r + t (an ellipsoid: unit sphere ↦ image);
  * the minimal Kraus rank (rank of J), unitality (Φ(I) = I), entanglement breaking (PPT Choi matrix, exact for qubits),
    the entanglement fidelity F_e = ⟨Φ+|J|Φ+⟩/d and the average gate fidelity F_avg = (d F_e + 1)/(d + 1) against the identity;
  * composition of channels (Kraus products).

NAMED CHANNELS (qubit unless stated): identity, bit flip p, phase flip p, bit-phase flip p, depolarizing p
(ρ → (1 − p)ρ + (p/3)(XρX + YρY + ZρZ)), generalised depolarizing p on dimension d (ρ → (1 − p)ρ + p I/d), phase damping λ,
amplitude damping γ, generalised amplitude damping (γ, N), a general Pauli channel (p_x, p_y, p_z), a unitary, or custom Kraus operators.

CHECKS (`check_channel`): trace preservation, complete positivity (Choi eigenvalues ≥ 0), Tr J = d_in, Tr_out J = I; outputs of
random input states are valid states; the Kraus operators recovered from the Choi eigen-decomposition reproduce the action; the
trace distance and the relative entropy never increase (data processing, 40 seeded random pairs); a unital channel never increases
purity; and for a qubit the affine Bloch map reproduces the channel on random states.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from math_rep.modules.qinfo_core import (I2, MAX_STATE_DIM, PAULIS, SX, SY, SZ, QInfoError, density_from_ket, partial_transpose, purity, relative_entropy, trace_distance, validity)
from math_rep.modules.quantum_common import CheckList


@dataclass
class Channel:
    name: str
    kraus: list[np.ndarray]
    d_in: int
    d_out: int
    description: str = ""
    checks: CheckList = field(default_factory=CheckList)

    def apply(self, rho: np.ndarray) -> np.ndarray:
        return sum((k @ rho @ k.conj().T for k in self.kraus), np.zeros((self.d_out, self.d_out), dtype=complex))


# ------------------------------------------------------------------------------------------ builders

def _probability(p: float, what: str = "p") -> float:
    if not 0 <= p <= 1:
        raise QInfoError(f"The probability {what} must lie in [0, 1].")
    return float(p)


def make_channel(name: str, **kw: float) -> Channel:
    """Named qubit channels (and the generalised depolarizing channel on dimension d)."""
    if name == "identity":
        return Channel("identity", [I2], 2, 2, "ρ → ρ")
    if name == "bit_flip":
        p = _probability(kw["p"])
        return Channel(f"bit flip (p = {p:g})", [math.sqrt(1 - p) * I2, math.sqrt(p) * SX], 2, 2, "X applied with probability p")
    if name == "phase_flip":
        p = _probability(kw["p"])
        return Channel(f"phase flip (p = {p:g})", [math.sqrt(1 - p) * I2, math.sqrt(p) * SZ], 2, 2, "Z applied with probability p: dephasing, coherences shrink by 1 − 2p")
    if name == "bit_phase_flip":
        p = _probability(kw["p"])
        return Channel(f"bit-phase flip (p = {p:g})", [math.sqrt(1 - p) * I2, math.sqrt(p) * SY], 2, 2, "Y applied with probability p")
    if name == "depolarizing":
        p = _probability(kw["p"])
        return Channel(f"depolarizing (p = {p:g})", [math.sqrt(1 - p) * I2] + [math.sqrt(p / 3) * s for s in (SX, SY, SZ)], 2, 2, "ρ → (1 − p)ρ + (p/3)(XρX + YρY + ZρZ): the Bloch ball shrinks by 1 − 4p/3")
    if name == "depolarizing_d":
        p = _probability(kw["p"])
        d = int(kw.get("d", 3))
        if not 2 <= d <= 4:
            raise QInfoError("The generalised depolarizing channel is offered for d = 2 to 4.")
        # ρ → (1 − p)ρ + p I/d via the d² Weyl–Heisenberg operators
        ops = _weyl(d)
        weights = [1 - p + p / d ** 2] + [p / d ** 2] * (d ** 2 - 1)
        return Channel(f"depolarizing, d = {d} (p = {p:g})", [math.sqrt(w) * k for w, k in zip(weights, ops)], d, d, "ρ → (1 − p)ρ + p I/d")
    if name == "phase_damping":
        lam = _probability(kw["lam"], "λ")
        return Channel(f"phase damping (λ = {lam:g})", [np.diag([1, math.sqrt(1 - lam)]).astype(complex), np.diag([0, math.sqrt(lam)]).astype(complex)], 2, 2, "coherences shrink by √(1 − λ), populations unchanged")
    if name == "amplitude_damping":
        g = _probability(kw["gamma"], "γ")
        return Channel(f"amplitude damping (γ = {g:g})", [np.array([[1, 0], [0, math.sqrt(1 - g)]], dtype=complex), np.array([[0, math.sqrt(g)], [0, 0]], dtype=complex)], 2, 2,
                       "|1⟩ decays to |0⟩ with probability γ (T1 relaxation); fixed point |0⟩")
    if name == "gen_amplitude_damping":
        g, n = _probability(kw["gamma"], "γ"), _probability(kw["N"], "N")
        k = [math.sqrt(1 - n) * np.array([[1, 0], [0, math.sqrt(1 - g)]]), math.sqrt(1 - n) * np.array([[0, math.sqrt(g)], [0, 0]]),
             math.sqrt(n) * np.array([[math.sqrt(1 - g), 0], [0, 1]]), math.sqrt(n) * np.array([[0, 0], [math.sqrt(g), 0]])]
        return Channel(f"generalised amplitude damping (γ = {g:g}, N = {n:g})", [x.astype(complex) for x in k], 2, 2, "relaxation toward a thermal state with |0⟩ population 1 − N")
    if name == "pauli":
        px, py, pz = (_probability(kw[k], k) for k in ("px", "py", "pz"))
        if px + py + pz > 1 + 1e-12:
            raise QInfoError("The Pauli probabilities must sum to at most 1.")
        return Channel(f"Pauli channel (px = {px:g}, py = {py:g}, pz = {pz:g})", [math.sqrt(max(0.0, 1 - px - py - pz)) * I2, math.sqrt(px) * SX, math.sqrt(py) * SY, math.sqrt(pz) * SZ], 2, 2,
                       "X, Y, Z applied with probabilities px, py, pz")
    raise QInfoError(f"Unknown channel '{name}'.")


def _weyl(d: int) -> list[np.ndarray]:
    w = np.exp(2j * np.pi / d)
    x = np.roll(np.eye(d), 1, axis=0).astype(complex)
    z = np.diag([w ** k for k in range(d)])
    return [np.linalg.matrix_power(x, a) @ np.linalg.matrix_power(z, b) for a in range(d) for b in range(d)]


def unitary_channel(u: np.ndarray) -> Channel:
    if not np.allclose(u.conj().T @ u, np.eye(u.shape[0]), atol=1e-8):
        raise QInfoError("This matrix is not unitary (U†U ≠ I).")
    return Channel("unitary", [u.astype(complex)], u.shape[0], u.shape[0], "ρ → UρU†")


def custom_channel(kraus: list[np.ndarray]) -> Channel:
    if not kraus:
        raise QInfoError("Give at least one Kraus operator.")
    shapes = {k.shape for k in kraus}
    if len(shapes) != 1:
        raise QInfoError("All Kraus operators must have the same shape.")
    d_out, d_in = next(iter(shapes))
    if d_in > MAX_STATE_DIM or d_out > MAX_STATE_DIM:
        raise QInfoError(f"The dimension limit is {MAX_STATE_DIM}.")
    return Channel("custom channel", [np.asarray(k, dtype=complex) for k in kraus], d_in, d_out, "Σ K ρ K†")


def compose(first: Channel, second: Channel) -> Channel:
    """`second ∘ first`: apply `first`, then `second`."""
    if first.d_out != second.d_in:
        raise QInfoError(f"The output dimension of the first channel ({first.d_out}) must equal the input dimension of the second ({second.d_in}).")
    return Channel(f"{second.name} ∘ {first.name}", [b @ a for a in first.kraus for b in second.kraus], first.d_in, second.d_out, "composition")


# ------------------------------------------------------------------------------------------ representations

def choi_matrix(ch: Channel) -> np.ndarray:
    """J = Σ_k |K_k⟩⟩⟨⟨K_k|, |K⟩⟩ = Σ_i |i⟩ ⊗ K|i⟩  (input index first, output second): J = Σ_ij |i⟩⟨j| ⊗ Φ(|i⟩⟨j|)."""
    d_in, d_out = ch.d_in, ch.d_out
    j = np.zeros((d_in * d_out, d_in * d_out), dtype=complex)
    for k in ch.kraus:
        v = np.concatenate([k[:, i] for i in range(d_in)])
        j += np.outer(v, v.conj())
    return j


def kraus_from_choi(j: np.ndarray, d_in: int, d_out: int, tol: float = 1e-10) -> list[np.ndarray]:
    w, v = np.linalg.eigh((j + j.conj().T) / 2)
    out = []
    for lam, vec in zip(w, v.T):
        if lam > tol:
            out.append(math.sqrt(lam) * np.stack([vec[i * d_out:(i + 1) * d_out] for i in range(d_in)], axis=1))
    return out


def pauli_transfer_matrix(ch: Channel) -> np.ndarray:
    """R_ij = ½ Tr[σᵢ Φ(σⱼ)] (real 4 × 4, qubit): the channel acting on the Pauli (Stokes-like) coordinates (1, x, y, z)."""
    if ch.d_in != 2 or ch.d_out != 2:
        raise QInfoError("The Pauli transfer matrix is defined for a qubit channel.")
    return np.array([[0.5 * np.trace(PAULIS[i] @ ch.apply(PAULIS[j])).real for j in range(4)] for i in range(4)])


def bloch_affine(ch: Channel) -> tuple[np.ndarray, np.ndarray]:
    """(T, t) with r' = T r + t for a qubit channel (T the 3 × 3 block of the Pauli transfer matrix, t its first column)."""
    r = pauli_transfer_matrix(ch)
    return r[1:, 1:], r[1:, 0]


def is_unital(ch: Channel, tol: float = 1e-9) -> bool:
    return ch.d_in == ch.d_out and np.allclose(ch.apply(np.eye(ch.d_in, dtype=complex)), np.eye(ch.d_in), atol=tol)


def is_entanglement_breaking(ch: Channel, tol: float = 1e-9) -> bool | None:
    """For a qubit channel: entanglement breaking iff the Choi matrix is PPT (Horodecki). None for other sizes (PPT is only necessary)."""
    if ch.d_in != 2 or ch.d_out != 2:
        return None
    j = choi_matrix(ch)
    pt = partial_transpose(j, [2, 2], [1])
    return bool(np.linalg.eigvalsh((pt + pt.conj().T) / 2).min() >= -tol)


def entanglement_fidelity(ch: Channel) -> float:
    """F_e = ⟨Φ+|(id ⊗ Φ)(|Φ+⟩⟨Φ+|)|Φ+⟩ against the identity channel (needs d_in = d_out)."""
    if ch.d_in != ch.d_out:
        raise QInfoError("The fidelity with the identity needs equal input and output dimensions.")
    d = ch.d_in
    phi = np.zeros(d * d, dtype=complex)
    for i in range(d):
        phi[i * d + i] = 1 / math.sqrt(d)
    return float((phi.conj() @ choi_matrix(ch) @ phi).real / d)


def average_fidelity(ch: Channel) -> float:
    d = ch.d_in
    return (d * entanglement_fidelity(ch) + 1) / (d + 1)


# ------------------------------------------------------------------------------------------ checks

def _random_state(d: int, rng: np.random.Generator, rank: int | None = None) -> np.ndarray:
    r = rank or d
    g = rng.normal(size=(d, r)) + 1j * rng.normal(size=(d, r))
    rho = g @ g.conj().T
    return rho / np.trace(rho).real


def check_channel(ch: Channel, seed: int = 0) -> CheckList:
    cl = ch.checks = CheckList()
    d_in, d_out = ch.d_in, ch.d_out
    tp = sum(k.conj().T @ k for k in ch.kraus)
    err = float(np.max(np.abs(tp - np.eye(d_in))))
    cl.add("trace preserving: Σ K†K = I", err <= 1e-9, f"largest deviation {err:.1e}")
    j = choi_matrix(ch)
    lam = np.linalg.eigvalsh((j + j.conj().T) / 2)
    cl.add("completely positive: the Choi matrix has no negative eigenvalue", lam.min() >= -1e-10, f"smallest eigenvalue {lam.min():.2e}")
    cl.add("Tr J = d_in", abs(np.trace(j).real - d_in) < 1e-9, f"Tr J = {np.trace(j).real:.10f}")
    pt_out = j.reshape(d_in, d_out, d_in, d_out)
    tr_out = np.einsum("iaja->ij", pt_out)
    cl.add("Tr_out J = I (trace preservation seen from the Choi matrix)", bool(np.allclose(tr_out, np.eye(d_in), atol=1e-9)), "the Choi matrix marginal on the input is the identity")
    rng = np.random.default_rng(seed)
    states = [_random_state(d_in, rng, int(rng.integers(1, d_in + 1))) for _ in range(40)]
    outs = [ch.apply(s) for s in states]
    cl.add("outputs of random input states are valid density matrices", all(validity(o, 1e-8)[0] for o in outs), "Hermitian, trace 1, positive semi-definite for 40 random inputs")
    kr = kraus_from_choi(j, d_in, d_out)
    same = all(np.allclose(sum(k @ s @ k.conj().T for k in kr), o, atol=1e-8) for s, o in zip(states[:10], outs[:10]))
    cl.add(f"Kraus operators recovered from the Choi eigen-decomposition ({len(kr)} of them) reproduce the channel", same, "minimal Kraus decomposition")
    if d_in == d_out:
        worst_t = max(trace_distance(ch.apply(a), ch.apply(b)) - trace_distance(a, b) for a, b in zip(states[:20], states[20:])) if d_in == d_out else 0.0
        cl.add("data processing: the trace distance between two states never increases", worst_t <= 1e-9, f"largest increase {worst_t:.1e}")
        inc = []
        for a, b in zip(states[:20], states[20:]):
            before = relative_entropy(a, b)
            after = relative_entropy(ch.apply(a), ch.apply(b))
            if math.isfinite(before) and math.isfinite(after):
                inc.append(after - before)
        cl.add("data processing: the relative entropy S(ρ‖σ) never increases", (max(inc) if inc else 0.0) <= 1e-8, f"largest increase {(max(inc) if inc else 0.0):.1e} over {len(inc)} pairs")
        if is_unital(ch):
            worst_p = max(purity(ch.apply(s)) - purity(s) for s in states)
            cl.add("unital channel: purity never increases", worst_p <= 1e-9, f"largest increase {worst_p:.1e}")
    if d_in == 2 and d_out == 2:
        t, tv = bloch_affine(ch)
        ok = True
        worst = 0.0
        for s in states[:10]:
            r = np.array([np.trace(p @ s).real for p in (SX, SY, SZ)])
            out = np.array([np.trace(p @ ch.apply(s)).real for p in (SX, SY, SZ)])
            worst = max(worst, float(np.max(np.abs(t @ r + tv - out))))
        ok = bool(worst < 1e-9)
        cl.add("qubit: the affine Bloch map r' = T r + t reproduces the channel", ok, f"largest difference {worst:.1e}")
        sv = np.linalg.svd(t, compute_uv=False)
        cl.add("qubit: the Bloch ball is mapped inside itself (‖T‖ ≤ 1 and |t| ≤ 1)", bool(sv.max() <= 1 + 1e-9 and np.linalg.norm(tv) <= 1 + 1e-9), f"‖T‖ = {sv.max():.6f}, |t| = {np.linalg.norm(tv):.6f}")
    return cl


def apply_to_ket(ch: Channel, psi: np.ndarray) -> np.ndarray:
    return ch.apply(density_from_ket(psi))
