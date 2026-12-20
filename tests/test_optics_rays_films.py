"""Optics: ray-transfer matrices and Gaussian beams (optics_rays.py) and thin films / photonic crystals (optics_films.py).
Known answers first (lensmaker, thin-lens equation, textbook coatings and mirrors), the module's own checks second."""
import math

import numpy as np
import pytest
import sympy as sp

from math_rep.modules import optics_films as of
from math_rep.modules import optics_rays as o

WL = 0.001064                       # 1064 nm in mm


def ok(checks):
    bad = [(c.label, c.detail) for c in checks.checks if not c.passed]
    assert not bad, bad
    assert checks.checks
    return checks


# ------------------------------------------------------------------------------------------ the text language

def test_the_system_language_builds_the_expected_matrices():
    m = o.compose(o.parse_system("free 100, lens 50, free 100"))
    assert m == sp.Matrix([[-1, 0], [sp.Rational(-1, 50), -1]])
    d, f = sp.symbols("d f")
    assert o.compose(o.parse_system("free d, lens f, free d", ["d", "f"])) == sp.Matrix([[(f - d) / f, d * (2 * f - d) / f], [-1 / f, (f - d) / f]]).applyfunc(sp.simplify)
    assert o.compose(o.parse_system("slab n=1.5 t=30")) == sp.Matrix([[1, 20], [0, 1]])


@pytest.mark.parametrize("bad, match", [("", "empty"), ("foo 3", "Unknown element"), ("lens", "needs f"), ("free -5", "negative"), ("interface n1=2 n2=1.5", "does not match"),
                                        ("free 1 2", "too many"), ("lens f=0", "non-zero"), ("slab n=1.5", "needs t")])
def test_system_errors_name_the_token(bad, match):
    with pytest.raises(o.OpticsError, match=match):
        o.parse_system(bad)


def test_the_thick_lens_matches_the_lensmakers_formula():
    els = o.parse_system("thicklens n=1.5 R1=100 R2=-100 t=10")
    props = o.properties(els)
    n, r1, r2, t = 1.5, 100.0, -100.0, 10.0
    power = (n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2))
    assert float(props.focal_length) == pytest.approx(1 / power, rel=1e-12)
    ok(props.checks)


def test_the_determinant_is_the_index_ratio_and_an_interface_changes_it():
    props = o.properties(o.parse_system("interface 1.5 R=50"))
    assert props.determinant == sp.Rational(2, 3) and props.n_out == sp.Rational(3, 2)
    ok(props.checks)


def test_a_telescope_is_afocal_and_a_lens_has_focal_planes():
    tele = o.properties(o.parse_system("lens 100, free 120, lens 20"))
    assert tele.afocal and tele.focal_length is None
    lens = o.properties(o.parse_system("lens 50"))
    assert lens.focal_length == 50 and lens.back_focal_distance == 50 and lens.front_focal_distance == -50


def test_rays_traced_by_the_physics_agree_with_the_matrix_for_a_composite_system():
    els = o.parse_system("free 30, thicklens n=1.6 R1=80 R2=-120 t=8, free 60, mirror 150, free 20")
    props = o.properties(els)
    o.check_rays(els, props)
    ok(props.checks)


def test_a_thin_lens_images_by_the_lens_equation_and_a_virtual_image_has_the_right_sign():
    els = o.parse_system("lens 50")
    props = o.properties(els)
    img = o.check_imaging(els, props, sp.Integer(150))
    assert img["image_distance"] == 75 and img["magnification"] == sp.Rational(-1, 2)
    virt = o.check_imaging(els, props, sp.Integer(30))
    assert virt["image_distance"] == -75 and virt["magnification"] == 2.5 or virt["magnification"] == sp.Rational(5, 2)
    ok(props.checks)
    focal = o.imaging(props, sp.Integer(50))
    assert focal["afocal_image"]


# ------------------------------------------------------------------------------------------ Gaussian beams

def test_free_propagation_follows_the_rayleigh_formula():
    q0 = o.q_from_waist(0.5, WL)
    z_r = math.pi * 0.25 / WL
    run = o.propagate_beam(o.parse_system("free 1000"), q0, WL)
    assert run.out["w"] == pytest.approx(0.5 * math.sqrt(1 + (1000 / z_r) ** 2), rel=1e-12)
    ok(run.checks)


def test_a_thin_lens_moves_the_waist_as_selfs_formula_says():
    run = o.propagate_beam(o.parse_system("free 100, lens 50"), o.q_from_waist(0.5, WL), WL)
    zr = math.pi * 0.25 / WL
    assert run.out["w0"] == pytest.approx(0.5 / math.sqrt((1 - 100 / 50) ** 2 + (zr / 50) ** 2), rel=1e-9)
    ok(run.checks)


def test_a_flat_interface_keeps_the_radius_and_scales_the_rayleigh_range():
    run = o.propagate_beam(o.parse_system("interface 1.5"), o.q_from_waist(0.5, WL), WL)
    assert run.out["w"] == pytest.approx(0.5, rel=1e-12) and run.out["z_R"] == pytest.approx(1.5 * math.pi * 0.25 / WL, rel=1e-12)
    ok(run.checks)


def test_a_beam_cannot_be_propagated_through_symbolic_lengths():
    with pytest.raises(o.OpticsError, match="numbers"):
        o.propagate_beam(o.parse_system("free d", ["d"]), o.q_from_waist(0.5, WL), WL)


def test_the_symmetric_cavity_mode_matches_the_closed_form_and_stability_criteria_agree():
    res = o.two_mirror_cavity(100.0, 200.0, 200.0, WL)
    # the mode radius AT A MIRROR is w² = (λL/π)√(g₂/(g₁(1 − g₁g₂))); the WAIST in the middle is w₀² = (λ/2π)√(L(2R − L)), and they are linked by w² = w₀²(1 + (L/2z_R)²)
    w0 = math.sqrt(WL / (2 * math.pi) * math.sqrt(100 * (2 * 200 - 100)))
    z_r = math.pi * w0 ** 2 / WL
    assert res.stable and res.w == pytest.approx(w0 * math.sqrt(1 + (50 / z_r) ** 2), rel=1e-9)
    assert res.w ** 2 == pytest.approx(WL * 100 / math.pi * math.sqrt(0.5 / (0.5 * (1 - 0.25))), rel=1e-9)
    ok(res.checks)
    unstable = o.two_mirror_cavity(100.0, 40.0, 40.0, WL)
    assert not unstable.stable
    ok(unstable.checks)
    flat_concave = o.two_mirror_cavity(100.0, math.inf, 200.0, WL)
    assert flat_concave.stable
    ok(flat_concave.checks)


def test_a_confocal_cavity_sits_on_the_stability_boundary_of_g1g2():
    res = o.two_mirror_cavity(100.0, 100.0, 100.0, WL)
    assert res.g1 == 0 and res.stability == pytest.approx(-1.0)


# ------------------------------------------------------------------------------------------ thin films

def test_the_stack_language_builds_quarter_wave_layers_and_repeats():
    layers = of.parse_stack("(QW n=2.35, QW n=1.46) x 3, n=1.5+0.01i d=50", 550)
    assert len(layers) == 7 and layers[0].d == pytest.approx(550 / (4 * 2.35)) and layers[-1].n == 1.5 + 0.01j
    assert of.parse_stack("", 550) == []


@pytest.mark.parametrize("bad, match", [("n=1.5", "thickness"), ("QW", "needs n"), ("n=-1 d=3", "positive"), ("n=1.5-0.1i d=3", "imaginary part"), ("(QW n=2) x 0", "between 1"), ("n=1.5 d=abc", "not a number")])
def test_stack_errors_are_explained(bad, match):
    with pytest.raises(o.OpticsError, match=match):
        of.parse_stack(bad)


@pytest.mark.parametrize("n0, ns", [(1.0, 1.5), (1.5, 1.0), (1.0, 2.4)])
def test_the_textbook_identities_hold_through_the_transfer_matrix_code(n0, ns):
    ok(of.check_special_cases(n0, ns))


def test_a_single_interface_gives_the_fresnel_reflectance_and_brewsters_angle():
    r = of.stack_response(1.0, [], 1.5, 550.0, 0.0, "s")
    assert float(r.R) == pytest.approx(0.04, rel=1e-12)
    assert float(of.stack_response(1.0, [], 1.5, 550.0, of.brewster_angle(1.0, 1.5), "p").R) < 1e-20
    assert of.brewster_angle(1.0, 1.5) == pytest.approx(56.3099, abs=1e-4)


def test_total_internal_reflection_has_unit_reflectance_and_no_transmission():
    r = of.stack_response(1.5, [], 1.0, 550.0, 60.0, "s")
    assert float(r.R) == pytest.approx(1.0, abs=1e-12) and float(r.T) < 1e-12


def test_the_ideal_quarter_wave_coating_cancels_the_reflection():
    n1 = of.ar_ideal_index(1.0, 1.52)
    r = of.stack_response(1.0, [of.Layer(complex(n1), 550 / (4 * n1))], 1.52, 550.0, 0.0, "s")
    assert float(r.R) < 1e-20
    mgf2 = of.stack_response(1.0, [of.Layer(1.38 + 0j, 550 / (4 * 1.38))], 1.52, 550.0, 0.0, "s")
    assert float(mgf2.R) == pytest.approx(of.quarter_wave_reflectance(1.0, 1.38, 1.52), rel=1e-12) and float(mgf2.R) == pytest.approx(0.0126, abs=2e-4)


def test_a_bragg_mirror_reaches_its_closed_form_peak_and_stop_band():
    ok(of.check_bragg(2.35, 1.46, 8, 550.0, 1.0, 1.52))
    r = of.stack_response(1.0, of.bragg_stack(2.35, 1.46, 8, 550.0), 1.52, 550.0, 0.0, "s")
    assert float(r.R) > 0.99


def test_lossless_stacks_conserve_energy_and_are_reciprocal_at_any_angle():
    lam = np.linspace(400, 800, 120)
    for theta in (0.0, 30.0, 65.0):
        ana = of.analyse_stack(1.0, of.bragg_stack(2.35, 1.46, 5, 550.0) + [of.Layer(1.8 + 0j, 70)], 1.52, lam, theta)
        ok(ana.checks)
        assert ana.lossless and np.max(np.abs(ana.A["s"])) < 1e-9


def test_absorbing_layers_absorb_and_a_silver_film_reflects():
    lam = np.linspace(400, 800, 50)
    ana = of.analyse_stack(1.0, [of.Layer(1.5 + 0.05j, 100), of.Layer(2.0 + 0.2j, 40)], 1.52, lam, 30.0)
    ok(ana.checks)
    assert not ana.lossless and np.all(ana.A["avg"] > 0)
    silver = of.stack_response(1.0, [of.Layer(0.05 + 3.5j, 30)], 1.52, 550.0, 0.0, "s")
    assert 0.7 < float(silver.R) < 0.95 and float(silver.A) > 0 and float(silver.R + silver.T + silver.A) == pytest.approx(1.0)


def test_a_thick_glass_slab_shows_fabry_perot_fringes_between_zero_and_a_maximum():
    lam = np.linspace(500, 600, 2000)
    r = of.stack_response(1.0, [of.Layer(1.5 + 0j, 5000)], 1.0, lam, 0.0, "s")
    rmax = (2 * 0.2 / (1 + 0.2 ** 2)) ** 2                 # Airy maximum of an uncoated plate: (2r/(1 + r²))², r = (n − 1)/(n + 1) = 0.2
    assert float(np.max(r.R)) == pytest.approx(rmax, rel=1e-3) and float(np.min(r.R)) < 1e-6


def test_the_band_structure_has_a_gap_at_the_design_wavelength():
    cell = of.bragg_stack(2.35, 1.46, 1, 550.0)
    bands = of.band_structure(1.0, cell, 0.0, "s")
    f0 = sum(l.d for l in cell) / 550.0
    assert any(lo < f0 < hi for lo, hi in bands.gaps)
    with pytest.raises(o.OpticsError, match="lossless"):
        of.band_structure(1.0, [of.Layer(1.5 + 0.1j, 100)], 0.0, "s")
    with pytest.raises(o.OpticsError, match="at least one layer"):
        of.band_structure(1.0, [], 0.0, "s")


def test_bad_physical_inputs_are_refused():
    with pytest.raises(o.OpticsError):
        of.stack_response(1.0, [], 1.5, -5.0, 0.0, "s")
    with pytest.raises(o.OpticsError, match="'s' or 'p'"):
        of.stack_response(1.0, [], 1.5, 550.0, 0.0, "x")
    with pytest.raises(o.OpticsError, match="larger"):
        of.bragg_stack(1.4, 2.0, 3, 550.0)
