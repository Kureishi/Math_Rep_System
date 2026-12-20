"""
Quantum information, part 3: OPEN-SYSTEM DYNAMICS (the Lindblad master equation) -- Streamlit-free.

        dρ/dt = −i [H, ρ] + Σ_k γ_k ( L_k ρ L_k† − ½ { L_k† L_k, ρ } )          (ħ = 1)

with a Hamiltonian H and jump operators L_k with rates γ_k ≥ 0. The module builds the LIOUVILLIAN SUPEROPERATOR with column stacking,
vec(A X B) = (Bᵀ ⊗ A) vec X, so that d vec ρ/dt = 𝓛 vec ρ and ρ(t) = unvec(exp(𝓛 t) vec ρ₀):

        𝓛 = −i (I ⊗ H − Hᵀ ⊗ I) + Σ_k γ_k ( L̄_k ⊗ L_k − ½ I ⊗ L_k† L_k − ½ (L_k† L_k)ᵀ ⊗ I ).

From 𝓛 it derives the exact evolution at any times, the STEADY STATES (null space of 𝓛), and the RELAXATION SPECTRUM (the eigenvalues of
𝓛, whose real parts are ≤ 0; the smallest nonzero |Re λ| is the spectral gap and 1/gap the slowest relaxation time).

QUBIT CONVENTION: |0⟩ is the ground state (Bloch +z) and |1⟩ the excited state, σ₋ = |0⟩⟨1|, and
H = −(δ/2) σz + (Ω/2) σx so that |1⟩ lies δ above |0⟩ and Ω is the Rabi frequency. Decay σ₋ at rate γ₁(n̄ + 1), absorption σ₊ at rate
γ₁ n̄, and pure dephasing σz at rate γ_φ/2 (so coherences decay at γ_φ on their own); then T₁ = 1/(γ₁(2n̄ + 1)) and
1/T₂ = γ₁(2n̄ + 1)/2 + γ_φ.

PRESETS: a driven, damped, dephased qubit in a thermal bath; a damped harmonic oscillator in a truncated Fock space; two qubits with
exchange coupling and local decay; or any H and jump operators you give.

CHECKS (`check_dynamics`): Tr ρ(t) = 1 and ρ(t) Hermitian and positive for every sampled time; 𝓛 is trace preserving (vec(I)ᵀ𝓛 = 0) and
Hermiticity preserving; the exponential-propagator solution against an INDEPENDENT numerical integration of the master equation (DOP853,
no superoperator); no Liouvillian eigenvalue has a positive real part; each steady state satisfies 𝓛ρ = 0 and is a state; the long-time
state equals the steady state when it is unique; and analytic benchmarks where they exist (qubit decay and dephasing toward the thermal
population, the Rabi-driven steady state Ω²/(γ² + 2Ω²), the oscillator's ⟨n⟩(t) = n̄ + (n₀ − n̄) e^{−κt}, and independence of two
uncoupled qubits).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg as sla
from scipy.integrate import solve_ivp

from math_rep.modules.qinfo_core import I2, SX, SZ, QInfoError, bloch_vector, entropy, purity, validity
from math_rep.modules.quantum_common import CheckList

MAX_TIMES = 600
MAX_LINDBLAD_DIM = 24          # the Liouvillian is d² × d²: 576 × 576 at the limit
SIGMA_MINUS = np.array([[0, 1], [0, 0]], dtype=complex)      # |0⟩⟨1|: lowers the excited state |1⟩ to the ground state |0⟩
SIGMA_PLUS = SIGMA_MINUS.conj().T


@dataclass
class Jump:
    op: np.ndarray
    rate: float
    label: str = ""


@dataclass
class OpenSystem:
    h: np.ndarray
    jumps: list[Jump]
    label: str = "custom system"
    benchmark: dict[str, float] | None = None       # parameters of a closed-form benchmark, when one applies

    @property
    def dim(self) -> int:
        return self.h.shape[0]


# ------------------------------------------------------------------------------------------ building

def build_system(h: np.ndarray, jumps: list[tuple[np.ndarray, float]], label: str = "custom system") -> OpenSystem:
    h = np.asarray(h, dtype=complex)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise QInfoError("The Hamiltonian must be a square matrix.")
    if h.shape[0] > MAX_LINDBLAD_DIM:
        raise QInfoError(f"The dimension limit for open-system dynamics is {MAX_LINDBLAD_DIM}.")
    if not np.allclose(h, h.conj().T, atol=1e-9 * max(1.0, float(np.max(np.abs(h))))):
        raise QInfoError("The Hamiltonian must be Hermitian (H = H†).")
    out = []
    for i, (op, g) in enumerate(jumps):
        op = np.asarray(op, dtype=complex)
        if op.shape != h.shape:
            raise QInfoError(f"Jump operator {i + 1} is {op.shape[0]} × {op.shape[1]} but the Hamiltonian is {h.shape[0]} × {h.shape[0]}.")
        if g < 0:
            raise QInfoError(f"The rate of jump operator {i + 1} must not be negative.")
        out.append(Jump(op, float(g), f"L{i + 1}"))
    return OpenSystem((h + h.conj().T) / 2, out, label)


def qubit_model(delta: float = 0.0, rabi: float = 0.0, gamma1: float = 0.0, gamma_phi: float = 0.0, n_th: float = 0.0) -> OpenSystem:
    if min(gamma1, gamma_phi, n_th) < 0:
        raise QInfoError("Rates and the thermal occupation must not be negative.")
    h = -0.5 * delta * SZ + 0.5 * rabi * SX
    jumps: list[tuple[np.ndarray, float]] = []
    if gamma1 > 0:
        jumps.append((SIGMA_MINUS, gamma1 * (n_th + 1)))
        if n_th > 0:
            jumps.append((SIGMA_PLUS, gamma1 * n_th))
    if gamma_phi > 0:
        jumps.append((SZ, gamma_phi / 2))
    sysm = build_system(h, jumps, f"qubit (δ = {delta:g}, Ω = {rabi:g}, γ₁ = {gamma1:g}, γφ = {gamma_phi:g}, n̄ = {n_th:g})")
    sysm.benchmark = {"kind": 1.0, "delta": delta, "rabi": rabi, "gamma1": gamma1, "gamma_phi": gamma_phi, "n_th": n_th}
    return sysm


def lowering(n: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, n)), 1).astype(complex)


def oscillator_model(levels: int = 20, omega: float = 1.0, kappa: float = 0.2, n_th: float = 0.0) -> OpenSystem:
    if not 3 <= levels <= MAX_LINDBLAD_DIM:
        raise QInfoError(f"The Fock-space truncation must be between 3 and {MAX_LINDBLAD_DIM} levels.")
    if min(kappa, n_th) < 0:
        raise QInfoError("κ and n̄ must not be negative.")
    a = lowering(levels)
    h = omega * a.conj().T @ a
    jumps = []
    if kappa > 0:
        jumps.append((a, kappa * (n_th + 1)))
        if n_th > 0:
            jumps.append((a.conj().T, kappa * n_th))
    sysm = build_system(h, jumps, f"damped oscillator (ω = {omega:g}, κ = {kappa:g}, n̄ = {n_th:g}, {levels} levels)")
    sysm.benchmark = {"kind": 2.0, "kappa": kappa, "n_th": n_th, "levels": float(levels)}
    return sysm


def two_qubit_model(coupling: float = 0.5, gamma_a: float = 0.1, gamma_b: float = 0.1, gamma_phi: float = 0.0) -> OpenSystem:
    if min(gamma_a, gamma_b, gamma_phi) < 0:
        raise QInfoError("Rates must not be negative.")
    sm = SIGMA_MINUS
    h = coupling * (np.kron(SIGMA_PLUS, sm) + np.kron(sm, SIGMA_PLUS))
    jumps = []
    if gamma_a > 0:
        jumps.append((np.kron(sm, I2), gamma_a))
    if gamma_b > 0:
        jumps.append((np.kron(I2, sm), gamma_b))
    if gamma_phi > 0:
        jumps += [(np.kron(SZ, I2), gamma_phi / 2), (np.kron(I2, SZ), gamma_phi / 2)]
    sysm = build_system(h, jumps, f"two qubits (exchange J = {coupling:g}, γ_A = {gamma_a:g}, γ_B = {gamma_b:g}, γφ = {gamma_phi:g})")
    sysm.benchmark = {"kind": 3.0, "coupling": coupling, "gamma_a": gamma_a, "gamma_b": gamma_b, "gamma_phi": gamma_phi}
    return sysm


# ------------------------------------------------------------------------------------------ the superoperator and its uses

def vec(rho: np.ndarray) -> np.ndarray:
    return rho.reshape(-1, order="F")


def unvec(v: np.ndarray, d: int) -> np.ndarray:
    return v.reshape(d, d, order="F")


def liouvillian(sysm: OpenSystem) -> np.ndarray:
    d = sysm.dim
    eye = np.eye(d)
    lv = -1j * (np.kron(eye, sysm.h) - np.kron(sysm.h.T, eye))
    for j in sysm.jumps:
        ldl = j.op.conj().T @ j.op
        lv = lv + j.rate * (np.kron(j.op.conj(), j.op) - 0.5 * np.kron(eye, ldl) - 0.5 * np.kron(ldl.T, eye))
    return lv


def evolve(lv: np.ndarray, rho0: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    """ρ(t) at each time (non-decreasing, starting at or after 0) from the matrix exponential of the Liouvillian."""
    d = rho0.shape[0]
    v = vec(rho0)
    out = []
    t_prev = 0.0
    prop_cache: dict[float, np.ndarray] = {}
    for t in times:
        dt = float(t - t_prev)
        if dt > 0:
            key = round(dt, 12)
            if key not in prop_cache:
                prop_cache[key] = sla.expm(lv * dt)
            v = prop_cache[key] @ v
        out.append(unvec(v, d).copy())
        t_prev = float(t)
    return out


def reference_evolve(sysm: OpenSystem, rho0: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    """The master equation integrated DIRECTLY as a matrix ODE (no superoperator, no exponential): an independent route to ρ(t)."""
    d = sysm.dim
    h = sysm.h

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        rho = y.reshape(d, d)
        out = -1j * (h @ rho - rho @ h)
        for j in sysm.jumps:
            ldl = j.op.conj().T @ j.op
            out = out + j.rate * (j.op @ rho @ j.op.conj().T - 0.5 * (ldl @ rho + rho @ ldl))
        return out.reshape(-1)
    sol = solve_ivp(rhs, (0.0, float(times[-1])), rho0.astype(complex).reshape(-1), t_eval=times, method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise QInfoError(f"The reference integration failed ({sol.message}).")
    return [sol.y[:, k].reshape(d, d) for k in range(len(times))]


@dataclass
class Steady:
    states: list[np.ndarray]          # an orthonormal-ish basis of the null space, each normalised to trace 1 when possible
    unique: bool
    count: int
    residual: float


def steady_states(lv: np.ndarray, d: int, tol: float = 1e-9) -> Steady:
    u, s, vh = np.linalg.svd(lv)
    scale = max(1.0, float(s[0]))
    null = [i for i in range(len(s)) if s[i] <= tol * scale]
    states = []
    for i in null:
        rho = unvec(vh[i].conj(), d)
        rho = (rho + rho.conj().T) / 2
        tr = np.trace(rho)
        if abs(tr) > 1e-9:
            rho = rho / tr
        states.append(rho)
    resid = max((float(np.linalg.norm(lv @ vec(r))) for r in states), default=float("nan"))
    return Steady(states, len(states) == 1, len(states), resid)


@dataclass
class Relaxation:
    eigenvalues: np.ndarray
    gap: float | None
    time: float | None
    max_real: float


def relaxation(lv: np.ndarray, tol: float = 1e-9) -> Relaxation:
    ev = np.linalg.eigvals(lv)
    scale = max(1.0, float(np.max(np.abs(ev))))
    nonzero = [abs(e.real) for e in ev if abs(e) > tol * scale and abs(e.real) > tol * scale]
    gap = min(nonzero) if nonzero else None
    return Relaxation(ev, gap, 1 / gap if gap else None, float(np.max(ev.real)))


# ------------------------------------------------------------------------------------------ observables over time

@dataclass
class Trajectory:
    times: np.ndarray
    rhos: list[np.ndarray]
    populations: np.ndarray            # (steps, d)
    purity: np.ndarray
    entropy: np.ndarray
    bloch: np.ndarray | None           # (steps, 3) for a single qubit
    expectations: dict[str, np.ndarray]
    min_eigenvalue: np.ndarray
    trace: np.ndarray


def trajectory(rhos: list[np.ndarray], times: np.ndarray, observables: dict[str, np.ndarray] | None = None) -> Trajectory:
    d = rhos[0].shape[0]
    pops = np.array([np.real(np.diag(r)) for r in rhos])
    pur = np.array([purity((r + r.conj().T) / 2) for r in rhos])
    ent = np.array([entropy(np.clip((r + r.conj().T) / 2, -1e9, 1e9)) if validity(r, 1e-6)[0] else float("nan") for r in rhos])
    blo = np.array([bloch_vector((r + r.conj().T) / 2) for r in rhos]) if d == 2 else None
    ex = {name: np.array([np.trace(op @ r).real for r in rhos]) for name, op in (observables or {}).items()}
    mine = np.array([np.linalg.eigvalsh((r + r.conj().T) / 2).min() for r in rhos])
    tr = np.array([np.trace(r).real for r in rhos])
    return Trajectory(times, rhos, pops, pur, ent, blo, ex, mine, tr)


# ------------------------------------------------------------------------------------------ checks

@dataclass
class DynamicsRun:
    system: OpenSystem
    liouvillian: np.ndarray
    trajectory: Trajectory
    steady: Steady
    relaxation: Relaxation
    checks: CheckList = field(default_factory=CheckList)


def simulate(sysm: OpenSystem, rho0: np.ndarray, t_end: float, steps: int = 200, observables: dict[str, np.ndarray] | None = None) -> DynamicsRun:
    if t_end <= 0:
        raise QInfoError("The final time must be positive.")
    if not 2 <= steps <= MAX_TIMES:
        raise QInfoError(f"Use between 2 and {MAX_TIMES} time steps.")
    ok, msg = validity(rho0)
    if not ok:
        raise QInfoError(f"The initial state is not a density matrix: {msg}.")
    if rho0.shape != sysm.h.shape:
        raise QInfoError(f"The initial state is {rho0.shape[0]} × {rho0.shape[0]} but the system is {sysm.dim} × {sysm.dim}.")
    times = np.linspace(0.0, t_end, steps)
    lv = liouvillian(sysm)
    rhos = evolve(lv, rho0, times)
    run = DynamicsRun(sysm, lv, trajectory(rhos, times, observables), steady_states(lv, sysm.dim), relaxation(lv))
    check_dynamics(run, rho0)
    return run


def check_dynamics(run: DynamicsRun, rho0: np.ndarray) -> None:
    cl = run.checks
    tr = run.trajectory
    d = run.system.dim
    lv = run.liouvillian
    cl.add("Tr ρ(t) = 1 at every sampled time", float(np.max(np.abs(tr.trace - 1))) <= 1e-8, f"largest |Tr ρ − 1| = {float(np.max(np.abs(tr.trace - 1))):.1e}")
    herm = max(float(np.max(np.abs(r - r.conj().T))) for r in tr.rhos)
    cl.add("ρ(t) stays Hermitian", herm <= 1e-8, f"largest asymmetry {herm:.1e}")
    cl.add("ρ(t) stays positive semi-definite", float(np.min(tr.min_eigenvalue)) >= -1e-8, f"smallest eigenvalue over time {float(np.min(tr.min_eigenvalue)):.2e}")
    vi = vec(np.eye(d))
    cl.add("the Liouvillian is trace preserving: vec(I)ᵀ 𝓛 = 0", float(np.max(np.abs(vi @ lv))) <= 1e-9 * max(1.0, float(np.max(np.abs(lv)))), f"largest entry {float(np.max(np.abs(vi @ lv))):.1e}")
    cl.add("no Liouvillian eigenvalue has a positive real part", run.relaxation.max_real <= 1e-8 * max(1.0, float(np.max(np.abs(run.relaxation.eigenvalues)))), f"largest Re λ = {run.relaxation.max_real:.2e}")
    ref = reference_evolve(run.system, rho0, tr.times)
    diff = max(float(np.max(np.abs(a - b))) for a, b in zip(tr.rhos, ref))
    cl.add("the exponential-propagator solution agrees with a direct numerical integration of the master equation (DOP853)", diff <= 1e-6, f"largest entry difference {diff:.1e}")
    st = run.steady
    if st.count:
        cl.add("the steady state(s) satisfy 𝓛ρ = 0", st.residual <= 1e-8, f"residual {st.residual:.1e}")
        if st.unique:
            valid, vmsg = validity(st.states[0], 1e-7)
            cl.add("the unique steady state is a valid density matrix", valid, vmsg)
            if run.relaxation.time is not None:
                late = evolve(lv, rho0, np.array([min(40.0 * run.relaxation.time, 1e6)]))[0]
                dist = float(np.max(np.abs(late - st.states[0])))
                cl.add("after many relaxation times the state equals the steady state", dist <= 1e-5, f"largest entry difference {dist:.1e} at t = {min(40.0 * run.relaxation.time, 1e6):.4g}")
        else:
            cl.add("several steady states exist (the dynamics has conserved quantities): the one reached depends on ρ₀", True, f"{st.count} independent steady states")
    _check_benchmarks(run, rho0)


def _check_benchmarks(run: DynamicsRun, rho0: np.ndarray) -> None:
    b = run.system.benchmark
    if not b:
        return
    cl = run.checks
    tr = run.trajectory
    t = tr.times
    kind = int(b["kind"])
    if kind == 1:
        g1, gp, nth, om, de = b["gamma1"], b["gamma_phi"], b["n_th"], b["rabi"], b["delta"]
        if abs(om) < 1e-14:
            gamma = g1 * (2 * nth + 1)
            p_th = nth / (2 * nth + 1) if gamma > 0 else float(rho0[1, 1].real)
            p1 = p_th + (float(rho0[1, 1].real) - p_th) * np.exp(-gamma * t)
            err = float(np.max(np.abs(tr.populations[:, 1] - p1)))
            cl.add("closed form: ρ₁₁(t) = p_th + (ρ₁₁(0) − p_th) e^{−γ₁(2n̄+1) t}", err <= 1e-7, f"largest difference {err:.1e}")
            c_rate = gamma / 2 + gp
            coh = np.abs(np.array([r[0, 1] for r in tr.rhos]))
            want = abs(rho0[0, 1]) * np.exp(-c_rate * t)
            err2 = float(np.max(np.abs(coh - want)))
            cl.add("closed form: |ρ₀₁(t)| = |ρ₀₁(0)| e^{−(γ₁(2n̄+1)/2 + γφ) t}  (1/T₂ = 1/(2T₁) + γφ)", err2 <= 1e-7, f"largest difference {err2:.1e}")
        elif abs(de) < 1e-14 and g1 > 0 and gp == 0 and nth == 0:
            want_ss = om ** 2 / (g1 ** 2 + 2 * om ** 2)
            if run.steady.unique:
                got = float(run.steady.states[0][1, 1].real)
                cl.add("closed form: resonant Rabi-driven steady state ρ₁₁ = Ω²/(γ² + 2Ω²)", abs(got - want_ss) <= 1e-7, f"steady state {got:.8f}, formula {want_ss:.8f}")
    elif kind == 2:
        k, nth = b["kappa"], b["n_th"]
        levels = int(b["levels"])
        n_op = np.diag(np.arange(levels)).astype(complex)
        mean_n = np.array([np.trace(n_op @ r).real for r in tr.rhos])
        top = np.array([np.real(r[-1, -1]) + np.real(r[-2, -2]) for r in tr.rhos])
        n0 = float(np.trace(n_op @ rho0).real)
        if k > 0 and float(np.max(top)) < 1e-6 and nth == 0:
            want = nth + (n0 - nth) * np.exp(-k * t)
            err = float(np.max(np.abs(mean_n - want)))
            cl.add("closed form: ⟨n⟩(t) = n̄ + (n₀ − n̄) e^{−κ t}", err <= 1e-6, f"largest difference {err:.1e} (population in the top two levels ≤ {float(np.max(top)):.1e}, so the truncation is harmless)")
        elif k > 0:
            cl.add("closed form for ⟨n⟩(t) not applied: the state reaches the truncation edge or the bath is thermal", True, "increase the number of levels to compare")
    elif kind == 3 and abs(b["coupling"]) < 1e-14:
        # two uncoupled qubits starting in a product state evolve independently
        rho_a = np.einsum("ijkj->ik", rho0.reshape(2, 2, 2, 2))
        rho_b = np.einsum("ijil->jl", rho0.reshape(2, 2, 2, 2))
        if np.allclose(np.kron(rho_a, rho_b), rho0, atol=1e-9):
            ma = qubit_model(0, 0, b["gamma_a"], b["gamma_phi"], 0)
            mb = qubit_model(0, 0, b["gamma_b"], b["gamma_phi"], 0)
            la, lb = liouvillian(ma), liouvillian(mb)
            ra, rb = evolve(la, rho_a, t), evolve(lb, rho_b, t)
            err = max(float(np.max(np.abs(np.kron(x, y) - z))) for x, y, z in zip(ra, rb, tr.rhos))
            cl.add("uncoupled qubits in a product state evolve independently: ρ(t) = ρ_A(t) ⊗ ρ_B(t)", err <= 1e-7, f"largest difference {err:.1e}")
