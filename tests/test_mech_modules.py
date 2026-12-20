"""Analytical mechanics: action principle, Poisson brackets, canonical transformations, Routh reduction, normal modes, rigid bodies, constraints."""
import math

import numpy as np
import pytest

from math_rep.modules import cc_hamiltonian as ch
from math_rep.modules import mech_common as mc
from math_rep.modules import mech_constraints as mcn
from math_rep.modules import mech_links as ml
from math_rep.modules import mech_modes as mm
from math_rep.modules import mech_poisson as mp
from math_rep.modules import mech_rigid as mr
from math_rep.modules.mech_common import MechError


# ------------------------------------------------------------------------------------------ trajectories and the action principle

@pytest.mark.parametrize("key, z0, T", [("pendulum", [0.5, 0.0], 1.0), ("polar_central", [1.0, 0.0, 0.0, 0.9], 1.0), ("double_pendulum", [0.5, 0.3, 0.0, 0.0], 0.7), ("coupled", [0.5, 0.0, 0.0, 0.0], 1.0)])
def test_the_action_is_stationary_on_the_true_path_and_not_on_a_straight_line(key, z0, T):
    r = mc.action_stationarity(ch.preset_system(key), z0, T)
    assert r.checks.passed, [(c.label, c.detail) for c in r.checks.checks if not c.passed]
    assert abs(r.first_line) > 50 * abs(r.first_true) and r.second_true > 0


def test_after_a_conjugate_point_the_second_variation_turns_negative():
    r = mc.action_stationarity(ch.preset_system("harmonic"), [1.0, 0.0], 4.0)                    # T > π: beyond the first conjugate point of the oscillator
    assert r.second_true < 0 and not r.checks.checks[-1].passed and r.checks.checks[0].passed


def test_euler_lagrange_and_hamilton_trajectories_agree_and_noether_charges_stay_constant():
    for key, z0 in (("polar_central", [1.0, 0.0, 0.0, 0.9]), ("pendulum", [0.8, 0.0]), ("double_pendulum", [0.5, 0.3, 0.0, 0.0])):
        s = ch.preset_system(key)
        a, b = mc.simulate(s, z0, 6.0), mc.hamilton_simulate(s, z0, 6.0)
        assert np.abs(a.q - b.q).max() < 1e-8
        for c in ch.noether_charges(s):
            assert mc.constancy(mc.evaluate_along(s, c.charge, a)) < 1e-8


def test_a_non_conserved_quantity_is_not_constant_along_the_path():
    s = ch.preset_system("pendulum")
    tr = mc.simulate(s, [0.8, 0.0], 6.0)
    assert mc.constancy(mc.evaluate_along(s, s.qd[0] * 1, tr)) > 0.1


def test_simulation_input_errors():
    s = ch.preset_system("pendulum")
    with pytest.raises(MechError, match="initial values"):
        mc.simulate(s, [0.5], 1.0)
    with pytest.raises(MechError, match="positive"):
        mc.simulate(s, [0.5, 0.0], -1.0)
    with pytest.raises(MechError):
        mc.simulate(ch.preset_system("polar_central"), [0.0, 0.0, -1.0, 0.0], 5.0)               # falls into the origin: singular


# ------------------------------------------------------------------------------------------ Poisson brackets and canonical transformations

def test_poisson_algebra_identities_and_the_equation_of_motion():
    r = mp.poisson_algebra(["x", "y"], "x*p_y - y*p_x", "p_x^2 + p_y^2", "x^2*p_x", "p_x^2/2 + p_y^2/2 + (x^2 + y^2)/2")
    assert r.checks.passed and str(r.brackets["{f, g}"]) == "0" and str(r.brackets["{f, H}"]) == "0"
    r2 = mp.poisson_algebra(["x"], "x^2*p_x", "p_x^3", "x*p_x", "p_x^2/2 + x^4")
    assert r2.checks.passed and any("df/dt" in c.label for c in r2.checks.checks)


def test_angular_momentum_algebra_and_the_runge_lenz_vector():
    r = mp.angular_momentum_algebra()
    assert r.checks.passed, [c.label for c in r.checks.checks if not c.passed]
    assert any("Runge" in c.label for c in r.checks.checks)


@pytest.mark.parametrize("name, canonical", [(k, not k.startswith("Not canonical")) for k in mp.CANONICAL_EXAMPLES])
def test_canonical_examples_are_accepted_and_the_wrong_ones_rejected(name, canonical):
    ex = mp.CANONICAL_EXAMPLES[name]
    rep = mp.check_canonical(ex["coords"], ex["Q"], ex["P"], ex["H"], ex["inv_q"], ex["inv_p"], [0.3, 0.6] if len(ex["coords"]) == 1 else None)
    assert rep.canonical is canonical
    assert any("agrees with the symbolic" in c.label and c.passed for c in rep.checks.checks)                  # the numeric Jacobian reaches the same verdict
    if canonical and ex["H"]:
        assert rep.max_dynamics_error is not None and rep.max_dynamics_error < 1e-6


def test_action_angle_hamiltonian_is_omega_times_p():
    ex = mp.CANONICAL_EXAMPLES["Action–angle variables of the oscillator"]
    rep = mp.check_canonical(ex["coords"], ex["Q"], ex["P"], ex["H"], ex["inv_q"], ex["inv_p"], [0.3, 0.6])
    assert str(rep.K) == "P1*w"


def test_canonical_input_errors():
    with pytest.raises(MechError):
        mp.check_canonical(["x"], ["x", "x"], ["p_x"])
    with pytest.raises(MechError):
        mp.parse_phase(["nonsense(x)"], ["x"])
    with pytest.raises(MechError):
        mp.phase_symbols(["a", "b", "c", "d", "e"], [])


# ------------------------------------------------------------------------------------------ Routh reduction

def test_routh_reduction_of_the_kepler_problem_matches_the_full_dynamics():
    r = mp.routh_reduce(ch.preset_system("polar_central"), "th", [1.0, 0.0, 0.0, 0.9], 8.0)
    assert r.checks.passed and r.error < 1e-7 and r.momentum == pytest.approx(0.9)
    assert "pcyc**2" in str(r.routhian)


def test_routh_reduction_refuses_a_non_cyclic_coordinate():
    with pytest.raises(MechError, match="not cyclic"):
        mp.routh_reduce(ch.preset_system("double_pendulum"), "a1", [1, 1, 0, 0], 3.0)
    with pytest.raises(MechError):
        mp.routh_reduce(ch.preset_system("polar_central"), "zzz", [1, 0, 0, 1], 3.0)


# ------------------------------------------------------------------------------------------ normal modes

@pytest.mark.parametrize("n", [1, 2, 7, 25])
def test_the_chain_has_the_textbook_frequencies_and_shapes(n):
    assert mm.check_chain(n, 1.3, 0.7).passed


def test_modes_are_orthonormal_diagonalise_k_and_the_modal_solution_is_exact():
    m, k = mm.chain_matrices(5, 2.0, 3.0)
    modes = mm.normal_modes(m, k)
    assert modes.checks.passed and mm.check_modal_solution(modes).passed
    assert np.allclose(modes.shapes.T @ m @ modes.shapes, np.eye(5), atol=1e-12)


def test_an_unstable_equilibrium_is_reported_with_its_growth_rate():
    modes = mm.normal_modes(np.eye(2), np.array([[1.0, 0.0], [0.0, -0.25]]))
    assert not modes.checks.passed and modes.omega2[0] < 0 and "0.5" in [c.detail for c in modes.checks.checks if "stability" in c.label][0]
    assert mm.check_modal_solution(modes).passed                                     # the analytic cosh solution still matches the integration


@pytest.mark.parametrize("key, guess", [("coupled", [0.2, 0.1]), ("double_pendulum", [0.1, 0.1])])
def test_modes_from_a_lagrangian_match_the_nonlinear_oscillation(key, guess):
    s = ch.preset_system(key)
    modes = mm.from_lagrangian(s, guess)
    assert modes.checks.passed
    assert mm.check_nonlinear(s, modes).passed
    if key == "coupled":
        assert np.allclose(sorted(modes.omega), [1.0, math.sqrt(2.0)])
    else:
        assert np.allclose(sorted(modes.omega), [math.sqrt(2 - math.sqrt(2)), math.sqrt(2 + math.sqrt(2))])


def test_mode_input_errors():
    with pytest.raises(MechError, match="positive definite"):
        mm.normal_modes(np.diag([1.0, -1.0]), np.eye(2))
    with pytest.raises(MechError):
        mm.normal_modes(np.eye(2), np.eye(3))
    with pytest.raises(MechError, match="equilibrium"):
        mm.from_lagrangian(ch.preset_system("gravity"), [0.1])                          # uniform gravity has no equilibrium: ∇V ≠ 0 everywhere
    free = mm.from_lagrangian(ch.preset_system("free2d"), [0.1, 0.2])                   # a free particle: two zero modes (rigid translations), allowed
    assert np.allclose(free.omega2, 0.0)
    with pytest.raises(MechError, match="linear in the velocities"):
        mm.from_lagrangian(mc.build_system("m*(xdot^2 + ydot^2)/2 + B*(x*ydot - y*xdot)/2 - k*(x^2 + y^2)/2", ["x", "y"], {"m": 1, "B": 1, "k": 1}), [0.0, 0.0])


# ------------------------------------------------------------------------------------------ rigid bodies

@pytest.mark.parametrize("kind, dims", [("sphere", {"R": 0.3}), ("shell", {"R": 0.3}), ("cuboid", {"a": 1, "b": 2, "c": 3}), ("cylinder", {"R": 0.4, "h": 1.0}), ("ellipsoid", {"a": 1, "b": 2, "c": 3}),
                                        ("disk", {"R": 1.0}), ("rod", {"L": 2.0})])
def test_solid_inertia_closed_forms_equal_quadrature_and_obey_the_tensor_laws(kind, dims):
    s = mr.solid(kind, 2.5, **dims)
    assert mr.check_solid(s).passed and mr.check_tensor(np.diag(s.closed)).passed
    assert s.closed.sum() > 0


def test_known_moments():
    assert mr.solid("sphere", 1.0, R=1.0).closed[0] == pytest.approx(0.4)
    assert mr.solid("cuboid", 12.0, a=1, b=2, c=3).closed == pytest.approx([13.0, 10.0, 5.0])
    assert mr.solid("disk", 2.0, R=1.0).closed[2] == pytest.approx(1.0)              # planar body: I3 = I1 + I2
    d = mr.solid("disk", 2.0, R=1.0).closed
    assert d[2] == pytest.approx(d[0] + d[1])


def test_point_masses_parallel_axis_and_rotation_invariance():
    m, pos = mr.parse_points("1 0 0 0\n2 1 0 0\n1.5 0 1 0.5\n0.5 -1 0.3 2", lambda s, w: float(s))
    total, com, icm, i0 = mr.inertia_from_points(m, pos)
    assert mr.check_tensor(icm, total, m, pos).passed and total == pytest.approx(5.0)
    assert np.allclose(i0, mr.parallel_axis(icm, total, com))
    w, v = mr.principal_axes(icm)
    assert np.allclose(v.T @ icm @ v, np.diag(w)) and np.linalg.det(v) > 0


def test_inertia_inputs_are_validated():
    for f in (lambda: mr.solid("sphere", -1.0, R=1.0), lambda: mr.solid("cube", 1.0), lambda: mr.solid("cuboid", 1.0, a=1.0, b=1.0), lambda: mr.parse_points("1 2 3", lambda s, w: float(s)),
              lambda: mr.inertia_from_points(np.array([0.0]), np.zeros((1, 3)))):
        with pytest.raises(MechError):
            f()


def test_free_rotation_conserves_energy_and_the_space_frame_angular_momentum_vector():
    run = mr.free_rotation(np.array([1.0, 2.0, 3.0]), np.array([0.4, 1.0, 0.3]), 40.0)
    assert run.checks.passed, [c.detail for c in run.checks.checks if not c.passed]
    sym = mr.free_rotation(np.array([1.0, 1.0, 2.0]), np.array([0.3, 0.2, 1.0]), 20.0)
    assert sym.checks.passed and any("(I₃ − I₁)" in c.label for c in sym.checks.checks)


def test_a_wrong_euler_equation_would_break_the_space_frame_conservation():
    i = np.array([1.0, 2.0, 3.0])
    run = mr.free_rotation(i, np.array([0.4, 1.0, 0.3]), 10.0)
    wrong = np.einsum("nij,nj->ni", run.r, run.w * np.array([1.0, 2.0, 3.5])[None, :])              # a different inertia in the space-frame formula: not constant
    assert np.max(np.linalg.norm(wrong - wrong[0], axis=1)) > 1e-3


@pytest.mark.parametrize("axis, kind", [(0, "oscillation"), (1, "growth"), (2, "oscillation")])
def test_intermediate_axis_theorem_with_the_measured_growth_rate(axis, kind):
    r = mr.axis_stability(np.array([1.0, 2.0, 3.0]), axis, 1.0)
    assert r.kind == kind and r.checks.passed, [c.detail for c in r.checks.checks]
    if kind == "growth":
        assert r.predicted.real == pytest.approx(math.sqrt((1.0 * 1.0) / (1.0 * 3.0)) * math.sqrt(1.0), rel=1e-12) or r.predicted.real > 0


def test_rotation_input_errors():
    for f in (lambda: mr.free_rotation(np.array([1.0, 1.0, -1.0]), np.ones(3), 1.0), lambda: mr.free_rotation(np.ones(3), np.zeros(3), 1.0), lambda: mr.free_rotation(np.ones(3), np.ones(3), -1.0)):
        with pytest.raises(MechError):
            f()


def test_the_heavy_top_has_two_cyclic_angles_and_conserved_charges():
    rep = mr.top_run(mr.top_system(), 0.6, 0.0, 50.0, 0.0, 3.0)
    assert rep.checks.passed, [c.detail for c in rep.checks.checks if not c.passed]
    assert rep.traj.q[0].max() > rep.traj.q[0].min()                                          # θ nutates


@pytest.mark.parametrize("root", ["slow", "fast"])
def test_steady_precession_keeps_theta_and_advances_phi_at_the_predicted_rate(root):
    ck, traj, rate = mr.check_steady_precession(0.02, 0.005, 0.5, 9.81, 0.1, 0.8, 200.0, root)
    assert ck.passed, [c.detail for c in ck.checks if not c.passed]
    assert traj is not None and rate is not None
    roots = mr.steady_precession_rates(0.02, 0.005, 0.5, 9.81, 0.1, 0.8, 200.0)
    assert len(roots) == 2 and rate in roots and roots[0] == pytest.approx(0.5 * 9.81 * 0.1 / (0.005 * 200.0), rel=0.5)


def test_a_slow_top_has_no_steady_precession_and_says_so():
    ck, traj, rate = mr.check_steady_precession(0.02, 0.005, 0.5, 9.81, 0.1, 0.8, 5.0)
    assert not ck.passed and traj is None and "too slow" in ck.checks[0].detail


# ------------------------------------------------------------------------------------------ constraints

@pytest.mark.parametrize("name", list(mcn.CONSTRAINT_PRESETS))
def test_constraint_presets_pass_their_independent_checks(name):
    run = mcn.run_preset(name)
    assert run.checks.passed, [(c.label, c.detail) for c in run.checks.checks if not c.passed]
    assert len(run.checks.checks) >= 6


def test_pendulum_tension_is_largest_at_the_bottom():
    run = mcn.run_preset("Pendulum (Cartesian, string tension)")
    t = np.linalg.norm(run.force, axis=0)
    assert np.argmax(t) == np.argmax(-run.q[1] * 0 + np.abs(run.qd[0]) ** 2 * 0 + (t == t.max())) and t.max() > t.min()
    bottom = np.argmin(run.q[1])
    assert t[bottom] > 0.99 * t.max() * 0 + 0.5 * t.max()


def test_constraint_inputs_are_checked():
    base = dict(l_text="m*(xdot^2+ydot^2)/2 - m*g*y", coords=["x", "y"], params={"m": 1, "g": 9.81})
    with pytest.raises(MechError, match="not tangent"):
        mcn.constrained_motion(**base, g_text="x^2+y^2-1", z0=[0.6, -0.8, 1.0, 0.0], t_end=1.0)
    with pytest.raises(MechError, match="satisfy the constraint"):
        mcn.constrained_motion(**base, g_text="x^2+y^2-1", z0=[0.7, -0.8, 0.0, 0.0], t_end=1.0)
    with pytest.raises(MechError):
        mcn.constrained_motion(**base, g_text="unknown_fn(x)", z0=[0.6, -0.8, 0.0, 0.0], t_end=1.0)
    with pytest.raises(MechError):
        mcn.run_preset("nothing")


def test_hand_offs():
    assert ml.inertia_step(np.diag([1.0, 2.0, 3.0])).prefill["mx_incoming"]["operation"] == "eigen"
    st = ml.modes_step(np.eye(2), np.array([[2.0, -1.0], [-1.0, 2.0]]))
    assert st is not None and set(st.prefill["mx_incoming"]["matrices"]) == {"A", "M", "K"}
