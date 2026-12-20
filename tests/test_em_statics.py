"""Electromagnetism part 1: Coulomb and Biot-Savart -- closed forms, Gauss's law by numerical flux, E = -grad V, div B = 0, Ampere's law."""
import math

import numpy as np
import pytest

from math_rep.modules import em_statics as es
from math_rep.modules import gpu
from math_rep.modules.em_common import EMError, EPS0, K_E, MU0


@pytest.mark.parametrize("kind", ["ring", "disk", "segment", "shell", "ball"])
def test_every_electric_preset_agrees_with_its_closed_form_and_obeys_gauss(kind):
    sys_ = es.build_electric_preset(kind)
    assert sys_.closed_form.passed, [c.detail for c in sys_.closed_form.checks if not c.passed]
    assert es.check_gauss(sys_.charges).passed
    assert es.check_potential_field(sys_.charges).passed


def test_point_charge_field_and_potential():
    cs = es.parse_charges("2e-9 0 0 0")
    e, v = es.coulomb(cs, np.array([[0.3, 0, 0], [0, -0.5, 0]]), 0.0, gpu.CPU)
    assert e[0, 0] == pytest.approx(K_E * 2e-9 / 0.09, rel=1e-13) and v[1] == pytest.approx(K_E * 2e-9 / 0.5, rel=1e-13)
    assert e[1, 1] < 0                                      # a positive charge pushes outward: towards -y at y < 0


def test_two_equal_and_opposite_charges_have_zero_total_flux_and_a_dipole_field_far_away():
    cs = es.parse_charges("1e-9 0 0 0.05\n-1e-9 0 0 -0.05")
    assert es.check_gauss(cs).passed
    far = np.array([[0.0, 0.0, 5.0]])
    e = es.coulomb(cs, far, 0.0, gpu.CPU)[0][0, 2]
    p = 1e-9 * 0.1
    assert e == pytest.approx(2 * K_E * p / 5.0 ** 3, rel=1e-3)


def test_gauss_check_notices_a_field_that_is_not_coulombs():
    cs = es.parse_charges("1e-9 0 0 0")
    ck = es.check_gauss(cs, soft=0.4)                      # a softened field has a different flux through a small sphere
    assert not ck.passed


def test_energy_of_two_charges():
    assert es.electrostatic_energy(es.parse_charges("1e-9 0 0 0\n2e-9 0.1 0 0")) == pytest.approx(K_E * 2e-18 / 0.1, rel=1e-13)


def test_bad_charge_input_is_explained():
    with pytest.raises(EMError, match="line 2"):
        es.parse_charges("1e-9 0 0 0\n1e-9 0 0")
    with pytest.raises(EMError, match="same point"):
        es.parse_charges("1e-9 0 0 0\n1e-9 0 0 0")


@pytest.mark.parametrize("kind", ["loop", "wire", "helmholtz", "solenoid", "square", "toroid"])
def test_every_magnetic_preset_agrees_with_its_closed_forms_and_obeys_the_field_equations(kind):
    sys_ = es.build_magnetic_preset(kind)
    assert sys_.closed_form.passed, [c.detail for c in sys_.closed_form.checks if not c.passed]
    ck = es.check_magnetic(sys_.wires)
    assert ck.passed, [c.detail for c in ck.checks if not c.passed]
    assert any("Ampère" in c.label for c in ck.checks)


def test_ampere_circles_include_one_that_links_current_and_one_that_does_not():
    ws = es.build_magnetic_preset("loop").wires
    circles = es.ampere_circles(ws)
    currents = {round(abs(c[4]), 9) for c in circles}
    assert 0.0 in currents and 1.0 in currents


def test_an_open_path_skips_ampere_and_says_so():
    w = es.polyline_wire(np.array([[0, 0, -0.5], [0, 0, 0.5]]), 2.0)
    assert not w.closed
    ck = es.check_magnetic([w])
    assert ck.passed and any("OPEN" in c.label for c in ck.checks) and not any(c.label.startswith("Ampère's law,") for c in ck.checks)
    assert any("∇·B = 0" in c.label for c in ck.checks)


def test_segment_field_is_exact_and_perpendicular_to_the_axis_and_the_radius():
    w = es.polyline_wire(np.array([[0, 0, -1.0], [0, 0, 1.0]]), 3.0)
    b = es.b_field([w], np.array([[0.2, 0, 0.3]]), gpu.CPU)[0]
    d, a1, a2 = 0.2, 1.3 / math.hypot(0.2, 1.3), 0.7 / math.hypot(0.2, 0.7)
    assert b[1] == pytest.approx(MU0 * 3.0 / (4 * math.pi * d) * (a1 + a2), rel=1e-12) and abs(b[0]) < 1e-18 and abs(b[2]) < 1e-18


def test_loop_exact_elliptic_formula_matches_biot_savart_off_axis():
    w = es.loop_wire((0, 0, 0), 0.1, (0, 0, 1), 1.0)
    rho, z = np.array([0.04, 0.15]), np.array([0.07, -0.02])
    b = es.b_field([w], np.stack([rho, np.zeros(2), z], axis=1), gpu.CPU)
    br, bz = es.loop_field_exact(1.0, 0.1, rho, z)
    assert np.allclose(b[:, 0], br, rtol=1e-9) and np.allclose(b[:, 2], bz, rtol=1e-9)


def test_curve_wire_helix_matches_the_polyline_of_the_same_helix():
    helix = es.curve_wire("0.05*cos(t)", "0.05*sin(t)", "0.01*t", 0.0, 4 * math.pi, 2.0)
    ts = np.linspace(0, 4 * math.pi, 4001)
    poly = es.polyline_wire(np.stack([0.05 * np.cos(ts), 0.05 * np.sin(ts), 0.01 * ts], axis=1), 2.0)
    pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.02, 0.05]])
    assert np.allclose(es.b_field([helix], pts, gpu.CPU), es.b_field([poly], pts, gpu.CPU), rtol=1e-5)
    assert not helix.closed


def test_curve_wire_rejects_unknown_names_and_bad_ranges():
    with pytest.raises(EMError):
        es.curve_wire("foo(t)", "0", "0", 0, 1, 1.0)
    with pytest.raises(EMError, match="t_end"):
        es.curve_wire("t", "0", "0", 1, 0, 1.0)


def test_enclosed_current_counts_signed_piercings():
    loop = es.loop_wire((0, 0, 0), 0.1, (0, 0, 1), 3.0)
    assert es.enclosed_current([loop], (0.1, 0, 0), 0.05, (0, 1, 0)) == pytest.approx(3.0)
    assert es.enclosed_current([loop], (0.1, 0, 0), 0.05, (0, -1, 0)) == pytest.approx(-3.0)
    assert es.enclosed_current([loop], (0, 0, 0), 0.05, (0, 0, 1)) == 0.0


def test_plane_crossings_have_the_right_sense():
    loop = es.loop_wire((0, 0, 0), 0.1, (0, 0, 1), 1.0)
    cr = {round(x, 3): s for x, _, s in es.plane_crossings([loop], "xz", 0.0)}
    assert cr[0.1] == -1.0 and cr[-0.1] == 1.0               # counter-clockwise about +z: into the page (y > 0 side is behind) at +x


def test_field_lines_follow_the_field_and_stop_at_a_charge():
    cs = es.parse_charges("1e-9 0 0 0\n-1e-9 0.2 0 0")
    lines = es.trace_lines(lambda p: es.coulomb(cs, p, 0.0, gpu.CPU)[0], np.array([[0.02, 0.0, 0.0]]), 0.005, 400, 5.0, cs.pos[1:], 0.01)
    end = lines[0][-1]
    assert np.linalg.norm(end - np.array([0.2, 0, 0])) < 0.02


def test_gpu_and_cpu_agree_when_a_gpu_exists_and_the_cpu_path_is_the_default():
    cs = es.build_electric_preset("ring").charges
    pts = np.random.default_rng(0).normal(size=(50, 3))
    e1, v1 = es.coulomb(cs, pts, 0.0, gpu.CPU)
    e2, v2 = es.coulomb(cs, pts)
    assert np.allclose(e1, e2) and np.allclose(v1, v2)
    assert gpu.THRESHOLDS["field_pairs"] > 0


def test_infinite_line_and_plane_closed_forms():
    assert es.infinite_line_field(1e-9, 0.1) == pytest.approx(1e-9 / (2 * math.pi * EPS0 * 0.1))
    assert es.infinite_plane_field(1e-6) == pytest.approx(1e-6 / (2 * EPS0))
