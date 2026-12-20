"""Optics: Jones / Stokes / Mueller polarization (optics_polarization.py). Conventions are pinned (a wrong sign flips handedness), then
textbook behaviour: Malus, the three-polarizer result, wave plates, the Poincaré-sphere picture of a retarder, physical realisability."""
import math

import numpy as np
import pytest
import sympy as sp

from math_rep.modules import optics_polarization as p


def ok(checks):
    bad = [(c.label, c.detail) for c in checks.checks if not c.passed]
    assert not bad, bad
    assert checks.checks
    return checks


H, V, D, A, R, L = (p.NAMED_STATES[k][1] for k in "HVDARL")


# ------------------------------------------------------------------------------------------ conventions

def test_stokes_convention_makes_right_circular_light_positive_s3():
    assert np.allclose(p.stokes(H), [1, 1, 0, 0]) and np.allclose(p.stokes(D), [1, 0, 1, 0])
    assert np.allclose(p.stokes(R), [1, 0, 0, 1]) and np.allclose(p.stokes(L), [1, 0, 0, -1])
    assert p.ellipse_parameters(p.stokes(R)).handedness == "right" and p.ellipse_parameters(p.stokes(L)).handedness == "left"


def test_the_azimuth_ellipticity_parametrisation_matches_the_poincare_coordinates():
    for psi, chi in ((30, 20), (-70, -10), (0, 45), (90, 0)):
        s = p.stokes(p.jones_from_angles(psi, chi))
        want = [math.cos(math.radians(2 * chi)) * math.cos(math.radians(2 * psi)), math.cos(math.radians(2 * chi)) * math.sin(math.radians(2 * psi)), math.sin(math.radians(2 * chi))]
        assert np.allclose(s[1:], want, atol=1e-12)
        e = p.ellipse_parameters(s)
        assert e.ellipticity == pytest.approx(chi, abs=1e-9)


def test_a_quarter_wave_plate_with_horizontal_fast_axis_turns_45_degrees_into_left_circular():
    run = p.run_sequence(p.parse_sequence("QWP 0"), D)
    assert run.stages[-1].ellipse.handedness == "left" and run.stages[-1].stokes[3] == pytest.approx(-1)
    ok(run.checks)
    right = p.run_sequence(p.parse_sequence("QWP 90"), D)                 # fast axis vertical: the opposite sense
    assert right.stages[-1].ellipse.handedness == "right"


# ------------------------------------------------------------------------------------------ behaviour

@pytest.mark.parametrize("alpha, theta", [(0, 0), (20, 70), (45, 45), (10, 100), (-30, 60)])
def test_malus_law(alpha, theta):
    good, got, want = p.check_malus(alpha, theta)
    assert good and got == pytest.approx(math.cos(math.radians(theta - alpha)) ** 2)


def test_three_polarizers_let_a_quarter_of_the_light_through_but_two_crossed_none():
    run = p.run_sequence(p.parse_sequence("P 0, P 45, P 90"), H)
    assert [round(s.stokes[0], 9) for s in run.stages] == [1.0, 1.0, 0.5, 0.25]
    ok(run.checks)
    crossed = p.run_sequence(p.parse_sequence("P 0, P 90"), H)
    assert crossed.stages[-1].stokes[0] == pytest.approx(0, abs=1e-12)


def test_a_half_wave_plate_reflects_the_polarization_azimuth_about_its_axis():
    for alpha in (0, 20, -35):
        for theta in (22.5, 10, 60):
            run = p.run_sequence([p.retarder(sp.Integer(180), sp.Float(theta))], p.jones_from_angles(alpha, 0))
            out = run.stages[-1].ellipse.azimuth
            assert (out - (2 * theta - alpha) + 90) % 180 - 90 == pytest.approx(0, abs=1e-9)
            ok(run.checks)


def test_a_quarter_wave_plate_at_45_degrees_makes_circular_light_from_horizontal():
    s = p.run_sequence(p.parse_sequence("QWP 45"), H).stages[-1]
    assert abs(s.stokes[3]) == pytest.approx(1.0) and s.ellipse.dop == pytest.approx(1.0)


def test_two_matched_retarders_with_opposite_retardance_cancel():
    run = p.run_sequence(p.parse_sequence("WP delta=60 theta=20, WP delta=-60 theta=20"), p.jones_from_angles(33, 12))
    assert np.allclose(run.jones, np.eye(2), atol=1e-12) and np.allclose(run.stages[-1].stokes, run.stages[0].stokes)


def test_a_rotator_turns_linear_light_and_a_nd_filter_only_attenuates():
    run = p.run_sequence(p.parse_sequence("ROT 30, ND 0.25"), p.jones_from_angles(10, 0))
    assert run.stages[-1].ellipse.azimuth == pytest.approx(40) and run.stages[-1].stokes[0] == pytest.approx(0.25)


def test_circular_polarizers_pass_their_own_handedness_only():
    assert p.run_sequence(p.parse_sequence("CPR"), R).stages[-1].stokes[0] == pytest.approx(1.0)
    assert p.run_sequence(p.parse_sequence("CPR"), L).stages[-1].stokes[0] == pytest.approx(0.0, abs=1e-12)
    assert p.run_sequence(p.parse_sequence("CPL"), H).stages[-1].stokes[0] == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------ Stokes / Mueller

def test_a_depolarizer_lowers_the_degree_of_polarization_and_keeps_the_intensity():
    run = p.run_sequence(p.parse_sequence("DEP 0.5"), None, np.array([1.0, 0.6, 0.0, 0.0]))
    assert run.stages[-1].ellipse.dop == pytest.approx(0.3) and run.stages[-1].stokes[0] == pytest.approx(1.0)
    ok(run.checks)
    assert run.jones is None


def test_partially_polarized_input_through_a_polarizer_obeys_the_analyzer_formula():
    s_in = np.array([1.0, 0.4, 0.3, 0.2])
    run = p.run_sequence(p.parse_sequence("P 25"), None, s_in)
    assert run.stages[-1].stokes[0] == pytest.approx(p.analyzer_scan(s_in, np.array([25.0]))[0])


def test_mueller_matrices_of_ideal_elements():
    assert np.allclose(p.linear_polarizer(sp.Integer(0)).mueller, 0.5 * np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]))
    assert np.allclose(p.retarder(sp.Integer(180), sp.Integer(0)).mueller, np.diag([1, 1, -1, -1]))
    assert np.allclose(p.rotator(sp.Integer(45)).mueller, [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], atol=1e-12) or \
        np.allclose(p.rotator(sp.Integer(45)).mueller, [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], atol=1e-12)


def test_the_cloude_test_accepts_real_devices_and_rejects_impossible_ones():
    assert p.mueller_is_physical(np.eye(4))[0] and p.mueller_is_physical(np.diag([1, 0.5, 0.5, 0.5]))[0]
    assert not p.mueller_is_physical(np.diag([1, 2, 2, 2]))[0]
    assert not p.mueller_is_physical(np.diag([1, -1, -1, -1]))[0]          # inversion of the Poincaré sphere is not a physical device
    assert p.mueller_is_physical(np.diag([1, 1, -1, -1]))[0]               # a half-wave plate is: a rotation by π


def test_a_retarder_is_a_rotation_of_the_poincare_sphere_by_its_retardance():
    run = p.run_sequence([p.retarder(sp.Integer(70), sp.Integer(15))], p.jones_from_angles(0, 0))
    assert any("rotation by δ" in c.label and c.passed for c in run.checks.checks)
    r3 = p.retarder(sp.Integer(70), sp.Integer(15)).mueller[1:, 1:]
    assert np.allclose(r3 @ r3.T, np.eye(3)) and np.linalg.det(r3) == pytest.approx(1)
    assert np.arccos((np.trace(r3) - 1) / 2) == pytest.approx(math.radians(70))


def test_jones_and_mueller_paths_agree_for_a_long_random_sequence():
    run = p.run_sequence(p.parse_sequence("P 10, QWP 33, WP delta=117 theta=71, ROT 12, PP 0.9 0.2 40, HWP 5"), p.jones_from_angles(25, 18))
    ok(run.checks)
    assert np.allclose(run.mueller, p.mueller_from_jones(run.jones))


def test_eigenpolarizations_of_a_quarter_wave_plate_are_its_axes():
    ev = p.eigenpolarizations(p.retarder(sp.Integer(90), sp.Integer(0)).jones)
    azimuths = sorted(round(abs(e.azimuth)) % 180 for _, _, e in ev)
    assert azimuths == [0, 90]


# ------------------------------------------------------------------------------------------ the text language

@pytest.mark.parametrize("bad, match", [("", "empty"), ("FOO 3", "Unknown element"), ("WP", "needs"), ("ND 2", "ND"), ("PP 0.2 0.5", "tmin"), ("DEP 3", "depolarizer")])
def test_sequence_errors_are_explained(bad, match):
    with pytest.raises(p.OpticsError, match=match):
        p.parse_sequence(bad)


@pytest.mark.parametrize("text", ["H", "v", "azimuth=30 ellipticity=10", "1, I", "1/sqrt(2), -I/sqrt(2)"])
def test_input_states_are_read_and_normalised(text):
    e = p.parse_input_state(text)
    assert np.linalg.norm(e) == pytest.approx(1.0)


@pytest.mark.parametrize("bad", ["", "X", "0, 0", "1", "azimuth=30 ellipticity=60"])
def test_bad_input_states_are_refused(bad):
    with pytest.raises(p.OpticsError):
        p.parse_input_state(bad)


def test_the_tests_do_not_evaluate_python_in_angles():
    with pytest.raises(p.OpticsError):
        p.parse_sequence("P __import__('os')")
