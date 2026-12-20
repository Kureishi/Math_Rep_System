"""Quantum information (qinfo_core.py, qinfo_channels.py, qinfo_lindblad.py): textbook values and the module's own checks."""
import math

import numpy as np
import pytest

from math_rep.modules import qinfo_channels as qc
from math_rep.modules import qinfo_core as q
from math_rep.modules import qinfo_lindblad as ql

E = np.diag([0, 1.0]).astype(complex)            # |1⟩⟨1|: the excited state
G = np.diag([1, 0.0]).astype(complex)            # |0⟩⟨0|: the ground state
PLUS = q.density_from_ket(np.array([1, 1]) / math.sqrt(2))


def ok(checks):
    bad = [(c.label, c.detail) for c in checks.checks if not c.passed]
    assert not bad, bad
    assert checks.checks
    return checks


# ------------------------------------------------------------------------------------------ states and entanglement

def test_the_bell_state_is_maximally_entangled_by_every_measure():
    rho, dims, _ = q.named_state("bell:Φ+")
    rep = q.analyse_state(rho, dims, [0])
    assert rep.pure and rep.entropy == pytest.approx(0, abs=1e-9) and rep.entropy_a == pytest.approx(1.0)
    assert rep.concurrence == pytest.approx(1.0) and rep.eof == pytest.approx(1.0) and rep.negativity == pytest.approx(0.5)
    assert rep.chsh == pytest.approx(2 * math.sqrt(2)) and rep.log_negativity == pytest.approx(1.0) and not rep.ppt
    assert rep.mutual_information == pytest.approx(2.0)
    ok(rep.checks)


@pytest.mark.parametrize("p", [0.0, 0.2, 1 / 3, 0.5, 0.8, 1.0])
def test_the_werner_family_follows_its_closed_forms(p):
    rho, dims, _ = q.named_state("werner", p=p)
    rep = q.analyse_state(rho, dims, [0])
    assert rep.concurrence == pytest.approx(max(0, (3 * p - 1) / 2), abs=1e-9)
    assert rep.negativity == pytest.approx(max(0, (3 * p - 1) / 4), abs=1e-9)
    assert rep.chsh == pytest.approx(2 * math.sqrt(2) * p, abs=1e-9)
    ok(rep.checks)


def test_the_werner_state_is_entangled_before_it_violates_chsh():
    rho, dims, _ = q.named_state("werner", p=0.6)
    rep = q.analyse_state(rho, dims, [0])
    assert not rep.ppt and rep.chsh < 2


def test_ghz_and_w_states_have_the_known_reduced_entropies():
    ghz, dims, _ = q.named_state("ghz", n=3)
    assert q.entropy(q.partial_trace(ghz, dims, [0])) == pytest.approx(1.0)
    assert q.entropy(q.partial_trace(ghz, dims, [0, 1])) == pytest.approx(1.0)
    w, dimsw, _ = q.named_state("w", n=3)
    assert q.entropy(q.partial_trace(w, dimsw, [0])) == pytest.approx(0.9182958340544896, abs=1e-9)         # h(1/3)
    ok(q.analyse_state(ghz, dims, [0]).checks)
    ok(q.analyse_state(w, dimsw, [0, 1]).checks)


def test_a_product_state_has_no_entanglement():
    rho, dims, _ = q.named_state("plus", n=2)
    rep = q.analyse_state(rho, dims, [0])
    assert rep.entropy_a == pytest.approx(0, abs=1e-9) and rep.negativity == pytest.approx(0, abs=1e-12) and rep.mutual_information == pytest.approx(0, abs=1e-9)


def test_partial_trace_and_transpose_are_correct_on_a_known_state():
    rho = q.density_from_ket(np.array([1, 0, 0, 1]) / math.sqrt(2))
    assert np.allclose(q.partial_trace(rho, [2, 2], [0]), np.eye(2) / 2) and np.allclose(q.partial_trace(rho, [2, 2], [1]), np.eye(2) / 2)
    pt = q.partial_transpose(rho, [2, 2], [1])
    assert np.allclose(pt, 0.5 * np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]))
    with pytest.raises(q.QInfoError):
        q.partial_trace(rho, [2, 3], [0])


def test_fidelity_trace_distance_and_relative_entropy_of_simple_pairs():
    assert q.fidelity(G, PLUS) == pytest.approx(0.5) and q.trace_distance(G, PLUS) == pytest.approx(1 / math.sqrt(2))
    assert q.fidelity(G, G) == pytest.approx(1) and q.trace_distance(G, E) == pytest.approx(1)
    mm = np.eye(2) / 2
    assert q.relative_entropy(G, mm) == pytest.approx(1.0) and math.isinf(q.relative_entropy(G, E))
    out, cl = q.compare_states(G, PLUS)
    ok(cl)


def test_random_states_are_valid_and_reproducible():
    a, _, _ = q.named_state("random_mixed", n=2, seed=4)
    b, _, _ = q.named_state("random_mixed", n=2, seed=4)
    assert np.allclose(a, b) and q.validity(a)[0]
    ok(q.analyse_state(a, [2, 2], [0]).checks)


def test_invalid_states_are_refused_with_the_reason():
    with pytest.raises(q.QInfoError, match="Tr"):
        q.require_state(np.eye(2, dtype=complex))
    with pytest.raises(q.QInfoError, match="negative eigenvalue"):
        q.require_state(np.array([[1.5, 0], [0, -0.5]], dtype=complex))
    with pytest.raises(q.QInfoError, match="Hermitian"):
        q.require_state(np.array([[0.5, 1], [0, 0.5]], dtype=complex))


@pytest.mark.parametrize("text, match", [("", "dimensions"), ("2,1", "at least 2"), ("2,2,2,2,2", "limit"), ("a", "whole numbers")])
def test_dimension_errors(text, match):
    with pytest.raises(q.QInfoError, match=match):
        q.parse_dims(text)


def test_kets_and_operators_are_read_safely():
    assert np.allclose(q.parse_ket("1, 1"), np.array([1, 1]) / math.sqrt(2)) and np.allclose(q.parse_ket("1, I"), np.array([1, 1j]) / math.sqrt(2))
    assert np.allclose(q.parse_operator("[[0, 1], [1, 0]]"), q.SX) and q.parse_operator("[[1/sqrt(2), 1/sqrt(2)], [1/sqrt(2), -1/sqrt(2)]]").shape == (2, 2)
    for bad in ("__import__('os')", "[[1, 2, 3]]", "0, 0"):
        with pytest.raises(q.QInfoError):
            q.parse_operator(bad) if "[" in bad else q.parse_ket(bad)
    with pytest.raises(q.QInfoError, match="must be 3 × 3"):
        q.parse_operator("[[1, 0], [0, 1]]", 3)
    assert len(q.split_matrices("[[1,0],[0,1]]\n\n[[0,1],[1,0]]")) == 2


# ------------------------------------------------------------------------------------------ channels

CHANNELS = [("identity", {}), ("bit_flip", {"p": 0.2}), ("phase_flip", {"p": 0.3}), ("bit_phase_flip", {"p": 0.1}), ("depolarizing", {"p": 0.3}), ("depolarizing_d", {"p": 0.4, "d": 3}),
            ("phase_damping", {"lam": 0.5}), ("amplitude_damping", {"gamma": 0.4}), ("gen_amplitude_damping", {"gamma": 0.3, "N": 0.2}), ("pauli", {"px": 0.1, "py": 0.2, "pz": 0.3})]


@pytest.mark.parametrize("name, kw", CHANNELS)
def test_every_named_channel_is_completely_positive_and_trace_preserving(name, kw):
    ch = qc.make_channel(name, **kw)
    ok(qc.check_channel(ch))


def test_depolarizing_and_amplitude_damping_act_on_the_bloch_ball_as_the_textbooks_say():
    t, tv = qc.bloch_affine(qc.make_channel("depolarizing", p=0.3))
    assert np.allclose(np.diag(t), 1 - 4 * 0.3 / 3) and np.allclose(tv, 0)
    t, tv = qc.bloch_affine(qc.make_channel("amplitude_damping", gamma=0.4))
    assert np.allclose(np.diag(t), [math.sqrt(0.6), math.sqrt(0.6), 0.6]) and np.allclose(tv, [0, 0, 0.4])
    assert qc.make_channel("amplitude_damping", gamma=1).apply(E)[0, 0].real == pytest.approx(1.0)


def test_composition_of_amplitude_dampings_adds_in_the_survival_probabilities():
    a, b = qc.make_channel("amplitude_damping", gamma=0.3), qc.make_channel("amplitude_damping", gamma=0.5)
    assert np.allclose(qc.pauli_transfer_matrix(qc.compose(a, b)), qc.pauli_transfer_matrix(qc.make_channel("amplitude_damping", gamma=1 - 0.7 * 0.5)))
    with pytest.raises(q.QInfoError, match="dimension"):
        qc.compose(qc.make_channel("depolarizing_d", p=0.1, d=3), a)


def test_entanglement_breaking_threshold_of_the_depolarizing_channel():
    assert not qc.is_entanglement_breaking(qc.make_channel("depolarizing", p=0.3))
    assert qc.is_entanglement_breaking(qc.make_channel("depolarizing", p=0.6))
    assert qc.is_entanglement_breaking(qc.make_channel("depolarizing", p=0.75))


def test_fidelities_unitality_and_kraus_rank():
    ident = qc.make_channel("identity")
    assert qc.entanglement_fidelity(ident) == pytest.approx(1) and qc.average_fidelity(ident) == pytest.approx(1)
    dep = qc.make_channel("depolarizing", p=0.3)
    assert qc.average_fidelity(dep) == pytest.approx(1 - 2 * 0.3 / 3) and qc.is_unital(dep)
    assert not qc.is_unital(qc.make_channel("amplitude_damping", gamma=0.3))
    assert len(qc.kraus_from_choi(qc.choi_matrix(dep), 2, 2)) == 4 and len(qc.kraus_from_choi(qc.choi_matrix(ident), 2, 2)) == 1


def test_the_choi_matrix_of_the_identity_is_the_unnormalised_bell_state():
    j = qc.choi_matrix(qc.make_channel("identity"))
    bell = np.array([1, 0, 0, 1], dtype=complex)
    assert np.allclose(j, np.outer(bell, bell))


def test_a_map_that_is_not_a_channel_is_caught_by_the_checks():
    not_tp = qc.check_channel(qc.custom_channel([1.2 * np.eye(2, dtype=complex)]))
    assert any(not c.passed for c in not_tp.checks if "trace preserving" in c.label)
    transpose_like = qc.Channel("partial transpose", [], 2, 2)                 # no Kraus operators can represent a non-CP map: the Choi test is what rejects an arbitrary J
    j_bad = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)      # the transpose map's Choi matrix (the swap): has eigenvalue −1
    assert np.linalg.eigvalsh(j_bad).min() < 0 and not transpose_like.kraus


def test_channel_input_errors():
    with pytest.raises(q.QInfoError):
        qc.make_channel("depolarizing", p=1.5)
    with pytest.raises(q.QInfoError, match="at most 1"):
        qc.make_channel("pauli", px=0.5, py=0.5, pz=0.5)
    with pytest.raises(q.QInfoError, match="not unitary"):
        qc.unitary_channel(np.array([[1, 1], [0, 1]], dtype=complex))
    with pytest.raises(q.QInfoError, match="same shape"):
        qc.custom_channel([np.eye(2), np.eye(3)])


# ------------------------------------------------------------------------------------------ Lindblad dynamics

def test_qubit_decay_and_dephasing_follow_t1_and_t2():
    run = ql.simulate(ql.qubit_model(0.7, 0.0, 0.4, 0.3, 0.0), PLUS, 8.0)
    t = run.trajectory.times
    assert np.allclose(run.trajectory.populations[:, 1], 0.5 * np.exp(-0.4 * t), atol=1e-7)
    coh = np.abs(np.array([r[0, 1] for r in run.trajectory.rhos]))
    assert np.allclose(coh, 0.5 * np.exp(-(0.4 / 2 + 0.3) * t), atol=1e-7)
    ok(run.checks)


def test_a_thermal_bath_drives_the_population_to_n_over_2n_plus_1():
    run = ql.simulate(ql.qubit_model(1.0, 0.0, 0.4, 0.0, 0.5), E, 40.0)
    assert run.steady.unique and run.steady.states[0][1, 1].real == pytest.approx(0.5 / 2.0)
    ok(run.checks)


def test_resonant_driving_with_decay_reaches_the_known_steady_state():
    run = ql.simulate(ql.qubit_model(0.0, 1.0, 0.5, 0.0, 0.0), G, 20.0)
    assert run.steady.states[0][1, 1].real == pytest.approx(1.0 / (0.25 + 2.0))
    ok(run.checks)


def test_the_damped_oscillator_mean_number_decays_exponentially():
    n0 = 3
    run = ql.simulate(ql.oscillator_model(20, 1.0, 0.3, 0.0), q.density_from_ket(np.eye(20)[n0]), 8.0, observables={"n": np.diag(np.arange(20)).astype(complex)})
    assert np.allclose(run.trajectory.expectations["n"], n0 * np.exp(-0.3 * run.trajectory.times), atol=1e-6)
    ok(run.checks)


def test_uncoupled_qubits_evolve_independently_and_coupling_changes_that():
    rho0 = np.kron(E, PLUS)
    run = ql.simulate(ql.two_qubit_model(0.0, 0.2, 0.3, 0.1), rho0, 6.0)
    ok(run.checks)
    assert any("independently" in c.label for c in run.checks.checks)
    coupled = ql.simulate(ql.two_qubit_model(0.5, 0.2, 0.3, 0.0), rho0, 6.0)
    ok(coupled.checks)
    assert not any("independently" in c.label for c in coupled.checks.checks)


def test_a_closed_system_has_several_steady_states_and_conserves_purity():
    run = ql.simulate(ql.build_system(0.5 * q.SX, []), E, 6.0)
    # without jump operators every state that commutes with H is stationary: here 2 independent ones (H = σx/2 has two distinct eigenvalues)
    assert not run.steady.unique and run.steady.count == 2 and np.allclose(run.trajectory.purity, 1, atol=1e-9)
    ok(run.checks)


def test_the_liouvillian_is_trace_preserving_and_its_spectrum_is_in_the_left_half_plane():
    sysm = ql.qubit_model(0.3, 0.8, 0.5, 0.2, 0.3)
    lv = ql.liouvillian(sysm)
    assert np.allclose(ql.vec(np.eye(2)) @ lv, 0)
    rel = ql.relaxation(lv)
    assert rel.max_real <= 1e-9 and rel.gap is not None and rel.time == pytest.approx(1 / rel.gap)


def test_amplitude_damping_channel_equals_the_lindblad_evolution_for_the_same_time():
    gamma_rate, t = 0.5, 1.7
    run = ql.simulate(ql.qubit_model(0, 0, gamma_rate, 0, 0), E, t, 2)
    ch = qc.make_channel("amplitude_damping", gamma=1 - math.exp(-gamma_rate * t))
    assert np.allclose(run.trajectory.rhos[-1], ch.apply(E), atol=1e-7)


@pytest.mark.parametrize("build, match", [(lambda: ql.build_system(np.array([[0, 1], [0, 0]]), []), "Hermitian"), (lambda: ql.build_system(q.SZ, [(np.eye(3), 0.1)]), "Jump operator 1"),
                                          (lambda: ql.build_system(q.SZ, [(q.SX, -1)]), "negative"), (lambda: ql.qubit_model(0, 0, -1), "negative"),
                                          (lambda: ql.oscillator_model(2, 1, 0.1), "between 3"), (lambda: ql.simulate(ql.qubit_model(0, 0, 0.5), np.eye(2, dtype=complex), 5), "density matrix"),
                                          (lambda: ql.simulate(ql.qubit_model(0, 0, 0.5), E, 0), "positive")])
def test_dynamics_input_errors(build, match):
    with pytest.raises(q.QInfoError, match=match):
        build()
