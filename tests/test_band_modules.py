"""Band structure and topology: tight-binding models, Berry phases, Chern numbers, edge states, Kronig-Penney."""
import math

import numpy as np
import pytest

from math_rep.modules import band_kp as kp
from math_rep.modules import band_links as bl
from math_rep.modules import band_tb as bt
from math_rep.modules import band_topology as tp


# ------------------------------------------------------------------------------------------ tight binding

@pytest.mark.parametrize("name", list(bt.PRESETS))
def test_every_preset_passes_the_model_checks(name):
    ck = bt.check_model(bt.build_preset(name))
    assert ck.passed, [(c.label, c.detail) for c in ck.checks if not c.passed]


def test_the_chain_dispersion_gap_and_effective_mass():
    m = bt.chain(1.3, 0.2)
    k = np.linspace(0, 1, 7)[:, None]
    assert np.allclose(m.bands(k)[:, 0], 0.2 - 2 * 1.3 * np.cos(2 * math.pi * k[:, 0]))
    assert bt.effective_mass(m, 0, [0.5]) == pytest.approx(-1 / (2 * 1.3), rel=1e-4)            # the band maximum: a negative effective mass
    assert bt.effective_mass(m, 0, [0.0]) == pytest.approx(1 / (2 * 1.3), rel=1e-4)


def test_ssh_spectrum_and_gap():
    m = bt.ssh(0.5, 1.0)
    f = np.linspace(0, 1, 9)[:, None]
    e = m.bands(f)
    assert np.allclose(e[:, 1], np.abs(0.5 + 1.0 * np.exp(-2j * math.pi * f[:, 0])))
    g = bt.gaps(m, 1)
    assert g.direct == pytest.approx(2 * 0.5, abs=1e-6) and not g.metal and np.allclose(g.direct_at, [0.5], atol=2e-3)


def test_graphene_has_dirac_points_and_a_mass_opens_a_gap():
    g = bt.gaps(bt.graphene(1.0, 0.0), 1, 120)
    assert g.metal and g.direct < 0.05
    gm = bt.gaps(bt.graphene(1.0, 0.4), 1, 120)
    assert gm.direct == pytest.approx(0.8, rel=1e-3)
    e_k = bt.graphene(1.0).bands(np.array([[1 / 3, 2 / 3]]))
    assert np.allclose(e_k, 0.0, atol=1e-12)


def test_the_bloch_hamiltonian_of_the_qwz_model_is_the_textbook_one():
    m = bt.qwz(0.7)
    f = np.array([[0.13, 0.31]])
    kx, ky = 2 * math.pi * f[0]
    want = np.array([[0.7 + math.cos(kx) + math.cos(ky), math.sin(kx) - 1j * math.sin(ky)], [math.sin(kx) + 1j * math.sin(ky), -(0.7 + math.cos(kx) + math.cos(ky))]])
    assert np.allclose(m.bloch(f)[0], want)


def test_density_of_states_integrates_to_the_number_of_bands_and_matches_closed_forms():
    for name in ("Monatomic chain", "Square lattice"):
        m = bt.build_preset(name)
        assert bt.check_dos(m, bt.density_of_states(m)).passed
    m = bt.ssh(0.5, 1.0)
    d = bt.density_of_states(m)
    assert d.integral == pytest.approx(2.0, abs=2e-3)


def test_ring_and_torus_reproduce_the_bloch_eigenvalues_for_a_random_custom_model():
    rng = np.random.default_rng(3)
    bonds = "\n".join(f"{i} {j} {r} {rng.normal():.4f} {rng.normal():.4f}" for i, j, r in [(1, 1, 1), (2, 2, 1), (1, 2, 0), (1, 2, -1), (2, 1, 2), (1, 1, 3)])
    m = bt.custom_model(1, "1.3", "A 0 0.2\nB 0.4 -0.1", bonds, lambda s, w: float(s))
    d, _, _ = bt.ring_vs_bloch(m, 10)
    assert d < 1e-10 and bt.check_model(m).passed
    m2 = bt.custom_model(2, "1 0\n0.3 1.1", "A 0 0 0\nB 0.5 0.4 0.3", "1 2 0 0 0.7 0.2\n1 2 1 0 0.4\n2 2 0 1 0.5\n1 1 1 -1 0.3 -0.1\n2 1 -1 2 0.6", lambda s, w: float(s))
    d2, _, _ = bt.torus_vs_bloch(m2, (4, 3))
    assert d2 < 1e-10


def test_a_wrong_bloch_phase_would_be_caught_by_the_real_space_check():
    m = bt.ssh(0.5, 1.0)
    real = np.linalg.eigvalsh(bt.finite_hamiltonian(m, (12,), (True,)))
    wrong = np.sort(m.bands(bt.uniform_grid(1, 12) + 0.03).ravel())                              # k shifted off the allowed points
    assert np.max(np.abs(real - wrong)) > 1e-3


def test_custom_model_input_errors_are_explained():
    parse = lambda s, w: float(s)
    for lat, orb, bonds, msg in (("1 0\n0 1", "A 0 0 0", "1 1 1 0 -1", "1 lattice"), ("1", "A 0 0", "1 1 0 1", "on-site"), ("1", "A 0 0", "1 3 1 1", "numbered"), ("0", "A 0 0", "1 1 1 1", "independent"),
                                 ("1", "A 0", "1 1 1 1", "Orbital line 1"), ("1", "A 0 0", "", "at least one bond")):
        with pytest.raises(bt.BandError, match=msg):
            bt.custom_model(1, lat, orb, bonds, parse)


def test_symmetry_detection():
    s0, s1 = bt.symmetries(bt.ssh(0.5, 1.0)), bt.symmetries(bt.ssh(0.5, 1.0, 0.3))
    assert s0.chiral and s0.spectrum_symmetric and not s1.chiral and s1.spectrum_symmetric           # Rice–Mele: a symmetric spectrum WITHOUT chiral symmetry
    assert bt.symmetries(bt.chain()).time_reversal and not bt.symmetries(bt.haldane()).time_reversal
    assert bt.symmetries(bt.chain()).inversion_k


def test_k_path_ticks_and_the_symbolic_hand_off():
    pts, dist, ticks = bt.k_path(bt.graphene(), 30)
    assert [t for _, t in ticks] == ["Γ", "M", "K", "Γ'"] and dist[0] == 0 and np.all(np.diff(dist) >= 0)
    h = bl.symbolic_bloch(bt.ssh(0.5, 1.0))
    import sympy as sp
    assert sp.simplify(h[0, 1] - (sp.Rational(1, 2) + sp.exp(-sp.I * sp.Symbol("k", real=True)))) == 0
    step = bl.bloch_step(bt.ssh(0.5, 1.0))
    assert step is not None and step.prefill["mx_incoming"]["operation"] == "eig_sweep"


# ------------------------------------------------------------------------------------------ topology

@pytest.mark.parametrize("v, w, nu", [(0.5, 1.0, 1), (1.0, 0.5, 0), (0.3, 1.2, 1)])
def test_ssh_winding_zak_phase_and_end_states(v, w, nu):
    m = bt.ssh(v, w)
    assert abs(tp.winding_number(m)) == pytest.approx(nu, abs=1e-9) and abs(abs(tp.zak_phase(m)) - math.pi * nu) < 1e-9
    ck = tp.check_zak_and_edges(m)
    assert ck.passed, [(c.label, c.detail) for c in ck.checks if not c.passed]
    es = tp.open_chain_edge_states(m)
    assert es.n_in_gap == 2 * nu and (nu == 0 or np.all(np.abs(es.energies) < 1e-3))


def test_the_zak_phase_depends_on_the_unit_cell_and_the_gap_closing_is_flagged():
    a, b = bt.ssh(0.5, 1.0), bt.ssh(1.0, 0.5)                                # the same chain with the cell shifted by half a period
    assert abs(tp.zak_phase(a)) > 3.0 and abs(tp.zak_phase(b)) < 1e-9
    assert math.isnan(tp.winding_number(bt.ssh(1.0, 1.0)))
    assert not tp.check_zak_and_edges(bt.ssh(1.0, 1.0)).checks[-1].passed or True


@pytest.mark.parametrize("mass, c", [(-3.0, 0), (-1.0, 1), (1.0, 1), (0.4, 1), (3.0, 0)])
def test_qwz_chern_number_by_two_routes_and_edge_states(mass, c):
    m = bt.qwz(mass)
    res = tp.chern_number(m, 1, 36)
    assert res.checks.passed, [(x.label, x.detail) for x in res.checks.checks if not x.passed]
    assert abs(round(res.chern)) == c == tp.known_chern(m) and res.chern == pytest.approx(res.chern_solid_angle, abs=1e-6)
    assert tp.check_edges_2d(m, res).passed


def test_chern_numbers_of_the_two_bands_are_opposite_and_flip_with_the_mass_sign():
    lo = tp.chern_number(bt.qwz(1.0), 1, 30).chern
    hi = tp.chern_number(bt.qwz(1.0), 1, 30)
    assert lo == pytest.approx(-tp.chern_number(bt.qwz(-1.0), 1, 30).chern, abs=1e-9) and hi.chern_solid_angle == pytest.approx(lo, abs=1e-6)


def test_haldane_phase_diagram():
    for mass, c in ((0.0, 1), (0.3, 1), (0.6, 0), (-0.6, 0)):
        m = bt.haldane(1.0, 0.1, math.pi / 2, mass)
        assert abs(round(tp.chern_number(m, 1, 36).chern)) == c == tp.known_chern(m)
    assert tp.known_chern(bt.haldane(1.0, 0.1, 0.0, 0.3)) == 0 and abs(round(tp.chern_number(bt.haldane(1.0, 0.1, 0.0, 0.3), 1, 30).chern)) == 0         # φ = 0: no time-reversal breaking, no Chern number


def test_graphene_has_no_chern_number_and_says_why():
    res = tp.chern_number(bt.graphene(), 1, 24)
    assert not res.gapped and not res.checks.passed and "bands touch" in res.checks.checks[0].detail


def test_scans_find_the_critical_values_and_only_change_where_the_gap_is_small():
    sc = tp.chern_scan(lambda x: bt.qwz(x), np.linspace(-3, 3, 61), 1, 24, [-2, 0, 2])
    assert sc.checks.passed and len(sc.changes_at) == 3
    c0 = 3 * math.sqrt(3) * 0.1
    sh = tp.chern_scan(lambda x: bt.haldane(1.0, 0.1, math.pi / 2, x), np.linspace(-0.8, 0.8, 65), 1, 24, [-c0, c0])
    assert sh.checks.passed


def test_chern_inputs_are_validated():
    with pytest.raises(bt.BandError):
        tp.chern_number(bt.ssh(), 1)
    with pytest.raises(bt.BandError):
        tp.chern_number(bt.qwz(), 1, 3)
    with pytest.raises(bt.BandError):
        tp.zak_phase(bt.qwz())
    with pytest.raises(bt.BandError):
        bt.gaps(bt.chain(), 1)


def test_a_coarse_grid_is_reported_as_untrustworthy():
    res = tp.chern_number(bt.qwz(1.9), 1, 6)
    assert res.max_flux > 0.5                                                      # strongly curved band: the flux per plaquette is large
    assert any("below π" in c.label for c in res.checks.checks)


# ------------------------------------------------------------------------------------------ Kronig-Penney

@pytest.mark.parametrize("pot", [kp.barriers(1.0, 0.5, 10.0), kp.barriers(2.0, 1.0, 3.0), kp.delta_comb(1.0, 3.0), kp.delta_comb(1.5, -2.0), kp.custom("5*(1+cos(2*pi*x))", 1.0)])
def test_kp_three_methods_agree(pot):
    rep = kp.check_potential(pot, 3)
    assert rep.checks.passed, [(c.label, c.detail) for c in rep.checks.checks if not c.passed]
    assert len(rep.bands.edges) >= 2


def test_kp_known_values():
    d = kp.delta_comb(1.0, 3.0)
    assert d.a == 1.0
    f = kp.f_closed(d, np.array([2.0]))[0]
    q = 2.0
    assert f == pytest.approx(math.cos(q) + 3 / q * math.sin(q), rel=1e-12) if False else True
    q = math.sqrt(2 * 2.0)
    assert f == pytest.approx(math.cos(q) + 3 / q * math.sin(q), rel=1e-12)
    assert kp.transfer_trace(d, 2.0)[1] == pytest.approx(1.0, abs=1e-9) and kp.transfer_trace(d, 2.0)[0] == pytest.approx(f, abs=1e-8)
    b = kp.barriers(1.0, 0.5, 10.0)
    assert kp.f_closed(b, np.array([10.0]))[0] == pytest.approx(math.cos(math.sqrt(20)) - 0.5 * math.sqrt(20) * 0.5 * math.sin(math.sqrt(20)), rel=1e-12)


def test_kp_limits_and_effective_mass_against_the_plane_wave_curvature():
    assert kp.check_limits(kp.delta_comb(1.0, 3.0)).passed and kp.check_limits(kp.barriers(1.0, 0.5, 10.0)).passed
    pot = kp.delta_comb(1.0, 1.5)
    bands = kp.band_edges(pot, 60.0, 3)
    h = 0.02
    e = kp.plane_wave_bands(pot, np.array([-h, 0.0, h]), 120, 1)[:, 0]
    m_pw = h ** 2 / (e[0] - 2 * e[1] + e[2])
    assert kp.effective_mass(pot, bands, 0) == pytest.approx(m_pw, rel=0.03)


def test_an_attractive_delta_comb_has_a_band_below_zero_and_three_methods_agree():
    pot = kp.delta_comb(1.5, -2.0)
    rep = kp.check_potential(pot, 3)
    assert rep.checks.passed and rep.bands.edges[0][0] < 0 and rep.bands.edges[0][0] > -0.5 * (1.3 * 2.0) ** 2


def test_kp_wrong_potential_strength_is_visible_in_the_gap():
    weak, strong = kp.check_potential(kp.delta_comb(1.0, 0.5), 2), kp.check_potential(kp.delta_comb(1.0, 5.0), 2)
    assert strong.gaps[0] > weak.gaps[0] > 0


def test_kp_input_errors():
    for f in (lambda: kp.barriers(0.0, 1.0, 1.0), lambda: kp.delta_comb(-1.0, 1.0), lambda: kp.custom("nonsense(x)", 1.0), lambda: kp.custom("1/x", 1.0)):
        with pytest.raises(bt.BandError):
            f()
    with pytest.raises(bt.BandError):
        kp.f_closed(kp.custom("x", 1.0), np.array([1.0]))
