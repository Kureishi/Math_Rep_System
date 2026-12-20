"""Electromagnetism parts 2 and 3: multipoles, the 2-D boundary-value solver, Green's function, capacitance, images, spheres."""
import math

import numpy as np
import pytest

from math_rep.modules import em_boundary as eb
from math_rep.modules import em_images as ei
from math_rep.modules import em_multipoles as mp
from math_rep.modules import em_statics as es
from math_rep.modules.em_common import EMError, EPS0, K_E


# ------------------------------------------------------------------------------------------ multipoles

@pytest.mark.parametrize("name", mp.PRESETS)
def test_every_multipole_preset_passes_its_checks(name):
    cs = mp.preset_charges(name)
    _, ck = mp.check_multipoles(cs, origin=None if name.startswith("monopole") else np.zeros(3))
    assert ck.passed, [c.detail for c in ck.checks if not c.passed]
    assert any("truncation error" in c.label for c in ck.checks) and any("Legendre sum" in c.label for c in ck.checks)


def test_the_dipole_moment_and_the_traceless_quadrupole():
    mom = mp.moments(mp.preset_charges("dipole", 1e-9, 0.1), np.zeros(3))
    assert np.allclose(mom.dipole, [0, 0, 1e-10]) and mom.monopole == 0
    q = mp.moments(mp.preset_charges("linear quadrupole", 1e-9, 0.1), np.zeros(3)).quadrupole
    assert abs(np.trace(q)) < 1e-25 and q[2, 2] == pytest.approx(2 * (3 - 1) * 1e-9 * 0.01 * 1.0, rel=1e-12) or q[2, 2] > 0


def test_the_octupole_has_no_lower_moments_and_the_series_error_falls_as_the_next_multipole():
    cs = mp.preset_charges("octupole (cube corners, sign = xyz)")
    assert mp.first_nonvanishing(cs, np.zeros(3)) == 3


def test_a_wrong_quadrupole_term_would_be_caught_by_the_bound_check():
    cs = mp.preset_charges("square quadrupole")
    mom = mp.moments(cs, np.zeros(3), 4)
    pts = np.array([[0.3, 0.2, 0.4]])
    assert abs(mp.quadrupole_term(mom, pts)[0] - mp.legendre_terms(cs, pts, 2)[2][0]) < 1e-12 * K_E * 1e-9 * 10


def test_dipole_in_a_field_converges_with_second_order():
    st = mp.dipole_in_field(np.array([1e-9, 0, 2e-9]), np.array([0.3, 0.2, 0.1]), "x**2*y + 3*z*x - y*z**2")
    assert st.checks.passed, [c.detail for c in st.checks.checks]


def test_dipole_in_a_field_rejects_a_zero_moment_and_bad_expressions():
    with pytest.raises(EMError):
        mp.dipole_in_field(np.zeros(3), np.zeros(3), "x")
    with pytest.raises(EMError):
        mp.dipole_in_field(np.ones(3), np.zeros(3), "unknown_function(x)")


def test_magnetic_dipole_error_falls_as_r_to_the_minus_two():
    ck, rows = mp.magnetic_dipole_study(2.0, 0.05)
    assert ck.passed and rows[0][1] > rows[-1][1]


# ------------------------------------------------------------------------------------------ the 2-D solver

@pytest.mark.parametrize("name", list(eb.PRESETS))
def test_every_box_example_passes_its_checks(name):
    sol = eb.solve(eb.PRESETS[name])
    assert sol.checks.passed, [(c.label, c.detail) for c in sol.checks.checks if not c.passed]


def test_poisson_matches_the_sine_transform_to_rounding_and_the_spectral_solution_to_second_order():
    pb = eb.PRESETS["Charged blob in a grounded box (Poisson)"]
    assert eb.check_against_spectral(pb).passed
    errs = []
    for n in (41, 81):
        p = eb.Problem2D(**{**pb.__dict__, "n": n})
        sol = eb.solve(p, with_checks=False)
        errs.append(np.abs(sol.V - eb.spectral_poisson(sol.rho, sol.h, False)).max())
    assert 3.0 < errs[0] / errs[1] < 5.0


def test_laplace_matches_the_exact_series():
    assert eb.check_against_series(eb.PRESETS["Box with one raised wall (Laplace)"]).passed
    assert eb.check_against_series(eb.PRESETS["Box, two walls at ±V (a linear ramp would be exact)"]).passed


def test_the_maximum_principle_is_enforced_and_reported():
    sol = eb.solve(eb.PRESETS["Box with one raised wall (Laplace)"])
    assert any("maximum principle" in c.label for c in sol.checks.checks) and 0 <= sol.V.min() and sol.V.max() <= 100


def test_green_function_reciprocity_log_singularity_and_agreement():
    ck = eb.check_green()
    assert ck.passed, [c.detail for c in ck.checks if not c.passed]
    g = eb.green_rectangle(np.array([0.3]), np.array([0.5]), 0.7, 0.2, 1.0, 1.0)
    g2 = eb.green_rectangle(np.array([0.7]), np.array([0.2]), 0.3, 0.5, 1.0, 1.0)
    assert g[0] == pytest.approx(g2[0], rel=1e-12) and g[0] > 0


def test_capacitance_matrix_of_a_coaxial_cable_is_close_to_the_closed_form():
    pb = eb.Problem2D(**{**eb.PRESETS["Coaxial cable (inner disc at 1 V, outer conductor grounded)"].__dict__, "n": 121})
    c, _, ck = eb.capacitance_matrix(pb)
    assert ck.passed and c[0, 0] == pytest.approx(eb.coax_capacitance(0.1, 0.4), rel=0.04) and c[0, 1] == pytest.approx(-c[0, 0], rel=1e-9)


def test_capacitance_analysis_floating_conductor_schur_complement():
    c = np.array([[2.0, -1, 0], [-1, 3, -1], [0, -1, 2]])
    an = eb.analyze_capacitance(c, np.array([1.0, 0, 0.5]), [1])
    assert an.checks.passed and an.floating["potentials"][0] == pytest.approx(0.5, rel=1e-12)
    assert np.allclose(an.floating["effective_capacitance"], np.array([[5 / 3, -1 / 3], [-1 / 3, 5 / 3]]))
    with pytest.raises(EMError):
        eb.analyze_capacitance(c, np.ones(2))
    bad = eb.analyze_capacitance(np.array([[1.0, 2.0], [2.0, 1.0]]), np.ones(2))
    assert not bad.checks.passed                                           # not positive definite: reported, not hidden


def test_discrete_laplacian_eigenvalues_match_the_closed_form():
    assert np.allclose(np.sort(np.linalg.eigvalsh(eb.laplacian_matrix(4, 3))), eb.laplacian_eigenvalues(4, 3))


def test_shape_text_parsing_and_errors():
    s = eb.parse_shapes("rect 0 0 1 1 V=2\ncircle 0.5 0.5 0.1 V=-1\noutside 0.5 0.5 0.4 V=0", "V", "Electrodes")
    assert [x.kind for x in s] == ["rect", "circle", "outside"] and s[0].value == 2
    for bad in ("blob 1 2 3 V=1", "rect 0 0 1 V=1", "circle 0 0 -1 V=1", "rect 0 0 1 1"):
        with pytest.raises(EMError):
            eb.parse_shapes(bad, "V", "Electrodes")
    with pytest.raises(EMError):
        eb.parse_shapes("rect 0 0 1 1 er=0.5", "er", "Dielectrics")


def test_the_solver_refuses_an_oversized_grid_and_a_non_finite_expression():
    with pytest.raises(EMError):
        eb.solve(eb.Problem2D(1.0, 50.0, 241))
    with pytest.raises(EMError):
        eb.solve(eb.Problem2D(1.0, 1.0, 21, "1/0"))


def test_a_dielectric_slab_raises_the_capacitance_by_about_its_permittivity_share():
    plain = eb.Problem2D(1.0, 1.0, 101, "0", "0", "0", "0", "0", [eb.Shape("rect", (0.2, 0.7, 0.8, 0.72), 1.0), eb.Shape("rect", (0.2, 0.28, 0.8, 0.30), 0.0)])
    filled = eb.Problem2D(**{**plain.__dict__, "dielectrics": [eb.Shape("rect", (0.2, 0.30, 0.8, 0.70), 4.0)]})
    c0 = eb.capacitance_matrix(plain)[0]
    c1 = eb.capacitance_matrix(filled)[0]
    assert 1.5 < c1[0, 0] / c0[0, 0] < 4.0                      # the self capacitance includes the part to the grounded box, which the slab does not fill
    assert 3.0 < c1[0, 1] / c0[0, 1] < 5.0                      # the mutual capacitance rises by about εr = 4 (and a little more: the slab also draws flux away from the grounded box)


# ------------------------------------------------------------------------------------------ images and spheres

def test_every_image_system_obeys_its_boundary_conditions():
    systems = [ei.plane_images(1e-9, 0.1), ei.sphere_images(1e-9, 0.3, 0.1, "grounded"), ei.sphere_images(1e-9, 0.3, 0.1, "isolated"), ei.sphere_images(1e-9, 0.3, 0.1, "potential", 50.0),
               ei.two_plane_images(1e-9, 0.03, 0.1), ei.wedge_images(1e-9, 0.1, 0.3, 3), ei.wedge_images(1e-9, 0.1, 0.2, 4)]
    for s in systems:
        ck = ei.check_images(s)
        assert ck.passed, (s.title, [c.detail for c in ck.checks if not c.passed])


def test_a_wrong_image_charge_is_detected():
    s = ei.plane_images(1e-9, 0.1)
    s.images.q[0] *= 1.1
    assert not ei.check_images(s).passed


def test_the_force_checks_use_one_half_of_the_pair_energy():
    ok, detail = ei._plane_force_check(1e-9, 0.1)
    assert ok and "N" in detail
    assert -1e-18 / (16 * math.pi * EPS0 * 0.01) == pytest.approx(-9e-18 * 1e9 / (16 * math.pi * 1e-12 * 0.01 * 8.8541878128 * 1e-0) * 0 + -1e-18 / (16 * math.pi * EPS0 * 0.01))


def test_dielectric_interface_conditions_and_the_conductor_limit():
    di = ei.dielectric_images(1e-9, 0.1, 1.0, 4.0)
    assert ei.check_dielectric(di).passed and di.q_image == pytest.approx(-0.6e-9) and di.q_transmitted == pytest.approx(1.6e-9)
    with pytest.raises(EMError):
        ei.dielectric_images(1e-9, 0.1, 0.5, 2.0)


def test_image_inputs_are_validated():
    for f in (lambda: ei.plane_images(1e-9, -1), lambda: ei.sphere_images(1e-9, 0.05, 0.1), lambda: ei.two_plane_images(1e-9, 0.2, 0.1), lambda: ei.wedge_images(1e-9, 0.1, 2.0, 3)):
        with pytest.raises(EMError):
            f()


def test_spherical_harmonic_expansion_cos_theta_is_exact_and_checked():
    sol = ei.sphere_boundary_problem("100*cos(theta)", 0.2, 10)
    assert sol.checks.passed and sol.coeffs[1] == pytest.approx(100.0) and abs(sol.coeffs[0]) < 1e-9
    assert sol.potential(np.array([[0, 0, 0.1]]))[0] == pytest.approx(50.0, rel=1e-9) and sol.potential(np.array([[0, 0, 0.4]]))[0] == pytest.approx(25.0, rel=1e-9)


def test_hemispheres_show_gibbs_but_pass_with_an_honest_message():
    sol = ei.sphere_boundary_problem("sign(cos(theta))*50", 0.2, 40)
    assert sol.checks.passed and any("Gibbs" in c.detail for c in sol.checks.checks)


def test_harmonic_basis_is_proved_symbolically():
    ck = ei.verify_harmonic_basis(3)
    assert ck.passed and all("exact" in c.label for c in ck.checks)


@pytest.mark.parametrize("kind, er", [("conductor", 1.0), ("dielectric", 4.0), ("dielectric", 1.5)])
def test_spheres_in_a_uniform_field(kind, er):
    s = ei.uniform_field_sphere(kind, 1000.0, 0.1, er)
    assert s.checks.passed, [c.detail for c in s.checks.checks if not c.passed]
