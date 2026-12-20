"""Special relativity and scattering kinematics: independent oracles for the Lorentz, kinematics and scattering modules."""
import math

import numpy as np
import pytest
from scipy import special

from math_rep.modules import rel_kinematics as rk
from math_rep.modules import rel_links as rlk
from math_rep.modules import rel_lorentz as rl
from math_rep.modules import rel_plots as plots
from math_rep.modules import rel_scatter as rs
from math_rep.modules import palette
from math_rep.modules.rel_lorentz import RelError

RNG = np.random.default_rng(7)


def random_beta() -> np.ndarray:
    v = RNG.normal(size=3)
    return v / np.linalg.norm(v) * RNG.uniform(0.05, 0.95)


@pytest.mark.parametrize("i", range(5))
def test_boost_is_a_lorentz_transformation(i):
    b = random_beta()
    lam = rl.boost(b)
    assert np.allclose(lam.T @ rl.ETA @ lam, rl.ETA, atol=1e-12)
    assert math.isclose(np.linalg.det(lam), 1.0, rel_tol=1e-12) and lam[0, 0] >= 1
    assert np.allclose(rl.boost(-b) @ lam, np.eye(4), atol=1e-12)
    eta = math.atanh(np.linalg.norm(b))
    ev = sorted(np.linalg.eigvals(lam).real)
    assert np.allclose(ev, sorted([math.exp(-eta), 1, 1, math.exp(eta)]), atol=1e-10)
    assert rl.check_boost(b).checks.passed


def test_collinear_boosts_add_rapidities_and_velocities_add_relativistically():
    b1, b2 = 0.6, 0.7
    lam = rl.boost([b2, 0, 0]) @ rl.boost([b1, 0, 0])
    assert math.isclose(lam[0, 0], math.cosh(math.atanh(b1) + math.atanh(b2)), rel_tol=1e-12)
    w = rl.add_velocities(np.array([0.9, 0, 0]), np.array([0.9, 0, 0]))
    assert math.isclose(w[0], 1.8 / 1.81, rel_tol=1e-12)
    assert np.linalg.norm(rl.add_velocities(np.array([0.99, 0, 0]), np.array([0, 0.99, 0]))) < 1


def test_thomas_wigner_rotation_appears_only_for_non_collinear_boosts():
    b1, b2 = np.array([0.6, 0, 0]), np.array([0, 0.7, 0])
    prod = rl.boost(b2) @ rl.boost(b1)
    _, r = rl.decompose(prod)
    ang = rl.rotation_angle(r)
    assert ang > 0.05 and math.isclose(ang, rl.thomas_wigner_angle(b1, b2), rel_tol=1e-9)
    assert math.isclose(rl.thomas_wigner_angle(np.array([0.5, 0, 0]), np.array([0.3, 0, 0])), 0.0, abs_tol=1e-6)
    assert rl.check_composition(b1, b2).passed


def test_standard_effects_and_proper_time():
    eff = rl.standard_effects(0.8, 1.1)
    assert eff.checks.passed and all(abs(a - b) < 1e-9 for _, a, b in eff.rows)
    half, closed, ck = rl.twin_paradox(0.8, 10.0)
    assert ck.passed and math.isclose(half, 12.0, rel_tol=1e-8) and math.isclose(closed, 12.0)
    data, ck = rl.hyperbolic_motion(1.0, 4.0)
    assert ck.passed and math.isclose(data["tau"][-1], math.asinh(4.0), rel_tol=1e-6)
    ck, text = rl.rindler_flatness(1.0)
    assert ck.passed and text


def test_speed_of_light_is_refused():
    with pytest.raises(RelError):
        rl.boost([1.0, 0, 0])
    with pytest.raises(RelError):
        rl.standard_effects(1.0)
    with pytest.raises(RelError):
        rl.rapidity(1.2)


def test_threshold_energies_and_cm_momentum():
    m = 0.938
    assert math.isclose(rk.threshold_energy(m, m, [m] * 4), 7 * m, rel_tol=1e-12)          # p p -> p p p pbar
    assert math.isclose(rk.cm_momentum(25.0, 0.0, 0.0), 2.5)
    assert math.isclose(rk.kallen(1, 1, 1), -3.0)
    with pytest.raises(RelError):
        rk.cm_momentum(1.0, 0.938, 0.938)
    assert rk.threshold_check(m, m, [m] * 4).passed


@pytest.mark.parametrize("masses,e", [((0.938, 0.938, 0.938, 0.938), 5.0), ((0.1396, 0.938, 0.4976, 1.1157), 1.5), ((0.938, 0.000511, 0.938, 0.000511), 10.0)])
def test_built_events_conserve_four_momentum_and_stay_on_shell(masses, e):
    for c in (-0.9, 0.0, 0.7):
        ev = rk.build_event(*masses, e, c)
        assert np.allclose(ev.p1 + ev.p2, ev.p3 + ev.p4, atol=1e-9)
        for p, m in zip((ev.p1, ev.p2, ev.p3, ev.p4), masses):
            assert abs(rl.mdot(p, p) - m * m) < 1e-8 * max(1.0, e * e)
        s, t, u = ev.mandelstam
        assert abs(s + t + u - sum(m * m for m in masses)) < 1e-8 * max(1.0, s)
        a, b = rk.lab_angle(*masses, e, c)
        assert abs(a - b) < 1e-9
    assert rk.check_kinematics(*masses, e).passed


def test_decays_and_compton():
    d = rk.two_body_decay(0.1349768, 0.0, 0.0, 4.0)
    assert math.isclose(d.e_star, 0.1349768 / 2) and d.checks.passed
    assert d.e_min < d.e_max and d.samples.min() >= d.e_min - 1e-12 and d.samples.max() <= d.e_max + 1e-12
    with pytest.raises(RelError):
        rk.two_body_decay(0.1, 0.1, 0.1)
    assert rk.compton(0.5, 0.511, 0.0).passed and rk.compton(0.5, 0.511, -1.0).passed


def test_classical_scattering_against_rutherford_and_hard_sphere():
    assert math.isclose(float(rs.rutherford_theta(2.0, 1.0, 1.0)), 2 * math.atan(1.0))
    res = rs.classical_cross_section(rs.Potential("coulomb", 1.0), 0.5)
    assert res.checks.passed and np.allclose(res.theta_num, res.theta_exact, rtol=2e-3)
    hs = rs.hard_sphere_classical(1.0)
    assert hs.checks.passed and np.allclose(hs.theta_exact, math.pi - 2 * np.arcsin(hs.b))


def test_phase_shifts_against_closed_forms():
    k, a = 1.3, 1.0
    for l in range(4):
        exact = math.atan2(special.spherical_jn(l, k * a), special.spherical_yn(l, k * a))
        assert abs(math.sin(rs.hard_sphere_delta(l, k, a) - exact)) < 1e-10
    u = lambda r: -2 * 3.0 if r < a else 0.0      # noqa: E731
    num = rs.phase_shift_variable(u, 0.8, 0, 5.0, breaks=(a,))
    assert abs(math.sin(num - rs.well_delta(0, 0.8, a, 3.0))) < 1e-6
    assert rs.check_hard_sphere().passed and rs.check_well(3.0, 1.0, 0.8).passed
    assert rs.levinson(6.0, 1.0).passed


def test_low_energy_hard_sphere_cross_section_is_four_pi_a_squared():
    a = 1.0
    k = 0.01
    sigma = 4 * math.pi / k ** 2 * math.sin(rs.hard_sphere_delta(0, k, a)) ** 2
    assert math.isclose(sigma, 4 * math.pi * a * a, rel_tol=1e-3)


def test_born_amplitude_and_relativistic_cross_sections():
    for kind, extra in (("yukawa", 1.0), ("gaussian", 1.0)):
        v0 = 0.7
        if kind == "yukawa":
            f = rs.born_amplitude(lambda r: v0 * math.exp(-extra * r), 1.2)
        else:
            f = rs.born_amplitude(lambda r: r * v0 * math.exp(-r * r / extra ** 2), 1.2)
        assert math.isclose(f, rs.born_closed(kind, 1.2, v0, extra), rel_tol=1e-6)
    assert rs.check_born().passed and rs.check_constant_amplitude().passed
    sigma, ck = rs.qed_mumu(10.0)
    assert ck.passed and math.isclose(sigma, 0.868, rel_tol=2e-3)
    with pytest.raises(RelError):
        rs.born_amplitude(lambda r: r, -1.0)
    with pytest.raises(RelError):
        rs.custom_potential("nonsense(r")


def test_figures_and_hand_off():
    lam = rl.boost([0.6, 0, 0])
    figs = [plots.minkowski_figure([("A", np.zeros(4)), ("B", np.array([2.0, 1.0, 0, 0]))], lam), plots.lines_figure(np.arange(3.0), {"a": np.arange(3.0)}, "x", "y", "t"),
            plots.histogram_figure(np.random.default_rng(0).uniform(0, 1, 100), 0, 1, "h", "x"), plots.polar_xsec_figure(np.linspace(0.1, 3, 5), {"a": np.ones(5)}),
            plots.phase_shift_figure(np.linspace(0.1, 2, 4), {"l=0": np.arange(4.0)}), plots.deltas_vs_l_figure(np.array([1.0, 0.5, 0.1])), plots.deflection_figure(np.linspace(1, 2, 4), np.ones(4), np.ones(4))]
    assert all(palette.describe_figure(f) for f in figs)
    step = rlk.boost_step(lam)
    assert step is not None and "Matrix" in step.mode
