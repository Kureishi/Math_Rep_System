"""Electromagnetism parts 5-7: Poynting's theorem (FDTD, steady fluxes, stress tensor), radiation (Larmor, Lienard-Wiechert, Boris), and the Maxwell checker."""
import math

import numpy as np
import pytest

from math_rep.modules import em_energy as ee
from math_rep.modules import em_maxwell as emx
from math_rep.modules import em_radiation as er
from math_rep.modules import em_statics as es
from math_rep.modules.em_common import C0, EMError, EPS0, MU0

SMALL = dict(cells=360, length=6.0, source_z=2.0, t_end=45e-9)


# ------------------------------------------------------------------------------------------ FDTD and Poynting

def test_the_discrete_poynting_theorem_holds_to_rounding_with_loss_and_a_source():
    run = ee.run_fdtd(ee.FDTDSpec(sigma="0.2*Heaviside(z-3)", er="1 + 3*Heaviside(z-4)", **SMALL))
    assert run.checks.passed, [c.detail for c in run.checks.checks if not c.passed]
    scale = run.energy.max()
    assert abs(np.cumsum(run.residual)).max() < 1e-10 * scale
    assert run.joule[-1] > 0 and run.work[-1] > run.energy[-1]            # some of the work became heat


def test_a_lossless_closed_box_keeps_its_energy_after_the_source_stops():
    run = ee.run_fdtd(ee.FDTDSpec(**SMALL))
    assert run.checks.passed and any("stays constant" in c.label for c in run.checks.checks)
    assert run.joule[-1] == 0.0


def test_absorbing_ends_do_not_pretend_to_conserve_energy():
    run = ee.run_fdtd(ee.FDTDSpec(walls="abc", **SMALL))
    assert run.checks.passed and any("open boundaries" in c.label for c in run.checks.checks)
    assert run.energy[-1] < 0.2 * run.energy.max()                         # most of the pulse has left


def test_the_time_step_may_not_break_the_courant_limit_and_inputs_are_validated():
    with pytest.raises(EMError, match="Courant"):
        ee.run_fdtd(ee.FDTDSpec(dt=1.0, **SMALL))
    for bad in (dict(cells=5), dict(courant=1.5), dict(source_z=99.0), dict(source="chirp"), dict(walls="open")):
        with pytest.raises(EMError):
            ee.run_fdtd(ee.FDTDSpec(**{**SMALL, **bad}))
    with pytest.raises(EMError, match="not finite"):
        ee.run_fdtd(ee.FDTDSpec(er="1/0", **SMALL))


def test_a_sheet_of_current_radiates_eta_k_over_two():
    _, expected, ck = ee.sheet_current_amplitude()
    assert ck.passed and expected == pytest.approx(math.sqrt(MU0 / EPS0) / 2)


@pytest.mark.parametrize("n1, n2", [(1.0, 2.0), (1.5, 1.0)])
def test_fresnel_reflectance_and_transmittance_come_out_of_the_energy_fluxes(n1, n2):
    ex = ee.fresnel_experiment(n1, n2)
    assert ex.checks.passed, [c.detail for c in ex.checks.checks if not c.passed]
    assert ex.r_measured == pytest.approx(((n1 - n2) / (n1 + n2)) ** 2, abs=0.01) and ex.r_measured + ex.t_measured == pytest.approx(1.0, abs=0.015)


def test_wave_decay_in_a_conductor_follows_the_complex_wavenumber():
    ex = ee.attenuation_experiment(0.5)
    assert ex.checks.passed and ex.alpha_measured == pytest.approx(ex.alpha_exact, rel=0.03)
    k = ee.complex_k(2 * math.pi * 300e6, 1.0, 0.5)
    assert k.imag == pytest.approx(ex.alpha_exact) and k.real > 0
    with pytest.raises(EMError, match="skin depth"):
        ee.attenuation_experiment(5000.0)


# ------------------------------------------------------------------------------------------ steady fluxes and the stress tensor

@pytest.mark.parametrize("fn", [ee.resistive_wire, ee.charging_capacitor, ee.coax_power])
def test_steady_poynting_examples_obey_their_theorems(fn):
    ex = fn()
    assert ex.checks.passed, [c.detail for c in ex.checks.checks if not c.passed]


def test_the_wire_flux_is_i_squared_r_and_independent_of_the_cylinder():
    ex = ee.resistive_wire(2.0, 1e-3, 1.0, 5.8e7)
    r = 1.0 / (5.8e7 * math.pi * 1e-6)
    fluxes = [v for name, v, _ in ex.rows if name.startswith("inward flux")]
    assert all(f == pytest.approx(4.0 * r, rel=1e-10) for f in fluxes) and len(fluxes) == 3


def test_stress_tensor_force_on_charges_and_on_current_loops():
    ch = es.ChargeSet(np.array([[0, 0, 0], [0.1, 0, 0], [1.0, 0.3, 0], [-0.8, 0.5, 0.2]]), np.array([1e-9, -2e-9, 3e-9, 1.5e-9]))
    ck, f_s, f_d = ee.charges_by_stress(ch, np.array([True, True, False, False]), np.array([0.05, 0, 0]), 0.4)
    assert ck.passed and np.allclose(f_s, f_d, rtol=1e-6, atol=1e-12)
    l1, l2 = es.loop_wire((0, 0, 0), 0.1, (0, 0, 1), 3.0), es.loop_wire((0, 0, 0.3), 0.12, (0, 0, 1), 2.0)
    ck2, g_s, g_d = ee.loops_by_stress(l1, l2, np.zeros(3), 0.14)
    assert ck2.passed and g_s[2] > 0 and np.allclose(g_s, g_d, rtol=1e-4, atol=1e-12)         # parallel currents attract: loop 1 is pulled toward +z


def test_stress_tensor_selection_errors_are_explained():
    ch = es.ChargeSet(np.array([[0, 0, 0], [1.0, 0, 0]]), np.array([1e-9, 1e-9]))
    with pytest.raises(EMError):
        ee.charges_by_stress(ch, np.array([True, True]), np.zeros(3), 0.5)
    with pytest.raises(EMError, match="enclose"):
        ee.loops_by_stress(es.loop_wire((0, 0, 0), 0.1, (0, 0, 1), 1.0), es.loop_wire((0, 0, 0.05), 0.12, (0, 0, 1), 1.0), np.zeros(3), 0.2)


def test_stress_tensor_identities_and_radiation_pressure():
    t, ev, ck = ee.stress_properties(np.array([100.0, 0, 0]), np.zeros(3))
    assert ck.passed and np.allclose(sorted(ev), [-0.5 * EPS0 * 1e4, -0.5 * EPS0 * 1e4, 0.5 * EPS0 * 1e4], rtol=1e-12)
    assert ee.stress_properties(np.array([100.0, 0, 0]), np.array([0, 0, 1e-4]))[2].passed
    assert ee.plane_wave_pressure(37.0).passed


# ------------------------------------------------------------------------------------------ radiation

def test_larmor_integral_and_uniform_motion():
    assert er.check_larmor_integral().passed
    ck = er.check_uniform_motion(1e-9, 0.8)
    assert ck.passed, [c.detail for c in ck.checks if not c.passed]
    with pytest.raises(EMError, match="speed of light"):
        er.uniform_charge(1e-9, (C0, 0, 0))


def test_oscillating_dipole_power_pattern_and_conservation():
    tr = er.oscillating_charge(1e-9, 1e-3, 100e6)
    ck, f1, f2 = er.check_radiation(tr)
    assert ck.passed, [c.detail for c in ck.checks if not c.passed]
    w = 2 * math.pi * 100e6
    assert f1.mean_power == pytest.approx((1e-9 * 1e-3) ** 2 * w ** 4 / (12 * math.pi * EPS0 * C0 ** 3), rel=5e-3)


def test_relativistic_circular_motion_radiates_gamma_to_the_fourth():
    tr = er.circular_charge(1e-9, 0.5, 80e6)
    ck, f1, _ = er.check_radiation(tr)
    g = 1 / math.sqrt(1 - tr.max_beta ** 2)
    assert ck.passed and f1.mean_power == pytest.approx(1e-18 * g ** 4 * (tr.max_beta * C0) ** 4 / 0.25 / (6 * math.pi * EPS0 * C0 ** 3), rel=5e-3)


def test_a_typed_path_uses_exact_derivatives_and_is_checked():
    w = 2 * math.pi * 30e6
    tr = er.custom_charge(1e-9, "0.01*sin(w*t)", "0.005*sin(2*w*t)", "0", {"w": w}, 2 * math.pi / w)
    assert tr.max_beta < 0.01 and er.check_radiation(tr)[0].passed
    with pytest.raises(EMError):
        er.custom_charge(1e-9, "1e9*t", "0", "0", {}, None)                               # faster than light
    with pytest.raises(EMError):
        er.custom_charge(1e-9, "nonsense(t)", "0", "0", {}, None)


def test_the_retarded_time_solves_its_equation():
    tr = er.circular_charge(1e-9, 0.2, 50e6)
    x = np.array([[3.0, 1.0, 0.5], [-2.0, 4.0, 1.0]])
    t = 1e-7
    t_r = er.retarded_time(tr, x, t)
    resid = t - t_r - np.linalg.norm(x - tr.pos(t_r), axis=1) / C0
    assert np.abs(resid).max() < 1e-18 and np.all(t_r < t)


@pytest.mark.parametrize("kw", [dict(), dict(q=1.602176634e-19, relativistic=False, speed_fraction=0.01)])
def test_boris_gyration_conserves_momentum_and_matches_radius_and_frequency(kw):
    run, ck = er.check_gyration(**kw)
    assert ck.passed, [c.detail for c in ck.checks if not c.passed]
    pn = np.linalg.norm(run.p, axis=1)
    assert np.ptp(pn) / pn[0] < 1e-12


def test_exb_drift_is_independent_of_the_particle():
    for q, m in ((1.602176634e-19, 1.67262192e-27), (-1.602176634e-19, 9.1093837e-31)):
        assert er.check_exb_drift(q, m, 100.0, 0.01)[1].passed


def test_cyclotron_power_matches_the_lienard_formula():
    q, m, b, bf = 1.602176634e-19, 9.1093837e-31, 0.01, 0.1
    g = 1 / math.sqrt(1 - bf ** 2)
    a = q * bf * C0 * b / (g * m)
    assert er.cyclotron_power(q, m, b, bf) == pytest.approx(er.lienard_power(q, np.array([[bf * C0, 0, 0]]), np.array([[0, a, 0]]))[0], rel=1e-12)


# ------------------------------------------------------------------------------------------ the Maxwell checker

@pytest.mark.parametrize("name", [n for n in emx.FIELD_PRESETS if "inconsistent" not in n])
def test_field_presets_satisfy_maxwell(name):
    rep = emx.check_maxwell(*emx.FIELD_PRESETS[name])
    assert rep.checks.passed, [(c.label, c.detail) for c in rep.checks.checks if not c.passed]


def test_the_vacuum_solutions_are_source_free_and_the_conducting_wave_needs_a_current():
    assert emx.check_maxwell(*emx.FIELD_PRESETS["Plane wave in vacuum"]).source_free
    rep = emx.check_maxwell(*emx.FIELD_PRESETS["Wave in a conducting medium (a damped wave: sources appear)"])
    assert not rep.source_free and rep.J[0] != 0 and rep.rho == 0
    assert rep.checks.passed                                       # continuity and Poynting still hold for the sources it needs


def test_an_inconsistent_pair_is_rejected_by_the_right_check():
    rep = emx.check_maxwell(*emx.FIELD_PRESETS["An inconsistent pair (div B ≠ 0: the checker must object)"])
    failed = [c.label for c in rep.checks.checks if not c.passed]
    assert failed and all("div B" in f for f in failed)


def test_faraday_catches_a_wave_with_the_wrong_magnetic_amplitude():
    rep = emx.check_maxwell(["E0*cos(k*(z - c*t))", "0", "0"], ["0", "2*E0/c*cos(k*(z - c*t))", "0"])
    assert not rep.checks.passed and any("Faraday" in c.label and not c.passed for c in rep.checks.checks)


def test_potentials_the_hertzian_dipole_is_a_source_free_lorenz_gauge_solution():
    v, a, chi = emx.POTENTIAL_PRESETS["Hertzian dipole from the retarded potentials (away from the origin)"]
    rep = emx.check_potentials(v, a, chi)
    assert rep.lorenz.holds and not rep.coulomb.holds and rep.gauge_checks.passed and rep.maxwell.checks.passed and rep.maxwell.source_free


def test_a_potential_pair_that_violates_the_lorenz_condition_is_reported():
    rep = emx.check_potentials("x*t", ["0", "0", "0"], "0")
    assert not rep.lorenz.holds and rep.gauge_checks.passed


@pytest.mark.parametrize("system, kind, comps", [("spherical", "vector", ["1/r**2", "0", "0"]), ("spherical", "vector", ["r*cos(theta)", "-r*sin(theta)", "0"]),
                                                 ("cylindrical", "vector", ["rho", "rho**2", "z*rho"]), ("spherical", "scalar", ["r**2*cos(theta)*sin(phi)"]),
                                                 ("cylindrical", "scalar", ["rho**2*sin(2*phi)+z**2"])])
def test_curvilinear_operators_agree_with_the_cartesian_ones_and_with_the_christoffel_divergence(system, kind, comps):
    rep = emx.curvilinear_report(system, kind, comps)
    assert rep.checks.passed, [(c.label, c.detail) for c in rep.checks.checks if not c.passed]
    if kind == "vector":
        assert any("Christoffel" in c.label for c in rep.checks.checks)


def test_curvilinear_known_results():
    import sympy as sp
    r, th = sp.symbols("r theta", positive=True)
    assert emx.curvilinear_report("spherical", "vector", ["1/r**2", "0", "0"]).div == 0              # the Coulomb field is divergence-free away from the origin
    assert sp.simplify(emx.curvilinear_report("spherical", "vector", ["r*cos(theta)", "-r*sin(theta)", "0"]).div - sp.cos(th)) == 0
    assert emx.curvilinear_report("cylindrical", "vector", ["rho", "rho**2", "z*rho"]).div == sp.Symbol("rho", positive=True) + 2


def test_metric_rows_for_the_tensor_calculus_hand_off():
    coords, rows = emx.metric_rows("spherical")
    assert coords == ["r", "theta", "phi"] and rows[2][2] == "(r*sin(theta))**2" and rows[0][1] == "0"


def test_input_validation_of_the_checker():
    for f in (lambda: emx.check_maxwell(["x", "y"], ["0", "0", "0"]), lambda: emx.check_maxwell(["x"] * 3, ["__import__('os')", "0", "0"]),
              lambda: emx.curvilinear_report("toroidal", "vector", ["1", "0", "0"]), lambda: emx.curvilinear_report("spherical", "scalar", ["1", "2"])):
        with pytest.raises(EMError):
            f()
