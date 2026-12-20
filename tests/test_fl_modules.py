"""Fluids: exact flows, boundary layers, potential flow, waves and solitons, π groups -- closed forms and known values as the oracle."""
import math

import numpy as np
import pytest
import sympy as sp
from scipy import integrate, special

from math_rep.modules import fl_boundary as fb
from math_rep.modules import fl_dimless as fd
from math_rep.modules import fl_flows as ff
from math_rep.modules import fl_links as fl
from math_rep.modules import fl_plots as plots
from math_rep.modules import fl_potential as fp
from math_rep.modules import fl_waves as fw
from math_rep.modules import palette
from math_rep.modules.fl_flows import FluidError


def failed(ck):
    return [c.label for c in ck.checks if not c.passed]


@pytest.mark.parametrize("args", [(2.0, 1.0, 0.5, 1.0, 0.0), (0.0, 1.0, 0.5, 1.0, 2.0), (-3.0, 1.0, 0.5, 1.0, 1.0), (40.0, 0.2, 0.01, 1.0, 0.0)])
def test_plane_flows_satisfy_navier_stokes(args):
    f = ff.plane_poiseuille(*args)
    assert not failed(f.checks)


def test_plane_flow_numbers():
    g, h, mu = 2.0, 1.0, 0.5
    f = ff.plane_poiseuille(g, h, mu)
    assert math.isclose(f.metrics["flux per width Q"], g * h ** 3 / (12 * mu), rel_tol=1e-10)
    assert math.isclose(f.metrics["u_max"], g * h * h / (8 * mu), rel_tol=1e-6)
    c = ff.plane_poiseuille(0.0, 2.0, 0.5, 1.0, 3.0)                       # plane Couette: linear profile, constant shear U/h
    assert np.allclose(c.profile["u"], 3.0 * c.profile["s"] / 2.0, atol=1e-12)
    with pytest.raises(FluidError):
        ff.plane_poiseuille(1.0, -1.0, 0.5)


def test_pipe_flow_hagen_poiseuille():
    g, r, mu = 4.0, 0.5, 0.1
    f = ff.pipe_poiseuille(g, r, mu, 1.0)
    assert not failed(f.checks)
    assert math.isclose(f.metrics["flux Q"], math.pi * g * r ** 4 / (8 * mu), rel_tol=1e-10)
    assert math.isclose(f.metrics["mean speed"], 0.5 * f.metrics["u_max"], rel_tol=1e-10)
    assert math.isclose(f.metrics["Darcy friction factor"] * f.metrics["Reynolds number"], 64.0, rel_tol=1e-9)
    # halving the radius cuts the flux sixteen-fold
    assert math.isclose(ff.pipe_poiseuille(g, r / 2, mu, 1.0).metrics["flux Q"] / f.metrics["flux Q"], 1 / 16, rel_tol=1e-10)


@pytest.mark.parametrize("w", [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, -1.0)])
def test_taylor_couette(w):
    f = ff.taylor_couette(1.0, 2.0, w[0], w[1])
    assert not failed(f.checks)
    if w == (1.0, 1.0):                                              # rigid rotation: no shear, no torque
        assert abs(f.metrics["B"]) < 1e-12 and abs(f.metrics["torque per length"]) < 1e-10
    with pytest.raises(FluidError):
        ff.taylor_couette(2.0, 1.0)


def test_stokes_problems():
    s1 = ff.stokes_first(1.0, 0.01, 2.0)
    assert not failed(s1.checks)
    assert np.allclose(s1.profile["exact"], special.erfc(s1.profile["s"] / (2 * math.sqrt(0.02))), atol=1e-14)
    s2 = ff.stokes_second(1.0, 0.01, 2.0, 1.0)
    assert not failed(s2.checks) and math.isclose(s2.metrics["penetration depth δ"], math.sqrt(0.01), rel_tol=1e-12)


@pytest.mark.parametrize("beta,fpp", [(0.0, 0.469600), (0.5, 0.927680), (1.0, 1.232588)])
def test_falkner_skan_known_wall_shear(beta, fpp):
    r = fb.falkner_skan(beta)
    assert abs(r.wall_shear - fpp) < 2e-5 and not failed(r.checks)


def test_blasius_classical_numbers():
    r = fb.falkner_skan(0.0)
    assert abs(r.cf_sqrt_re - 0.6641) < 2e-4 and abs(r.d_star_coeff - 1.7208) < 4e-4 and abs(r.shape_factor - 2.591) < 2e-3
    assert abs(r.wall_shear / math.sqrt(2) - 0.33206) < 1e-4               # the classical scaling


def test_falkner_skan_trends_separation_and_limits():
    adverse, plate, stag = fb.falkner_skan(-0.15), fb.falkner_skan(0.0), fb.falkner_skan(1.0)
    assert adverse.wall_shear < plate.wall_shear < stag.wall_shear
    assert adverse.shape_factor > plate.shape_factor > stag.shape_factor
    root, ck = fb.separation_beta()
    assert ck.passed and abs(root + 0.198838) < 2e-5
    with pytest.raises(FluidError):
        fb.falkner_skan(-0.3)
    with pytest.raises(FluidError):
        fb.falkner_skan(2.5)
    gr = fb.thickness_growth(plate, np.array([0.5, 2.0]), 1e-3)                # δ ∝ √x for the flat plate
    assert math.isclose(gr["delta99"][1] / gr["delta99"][0], 2.0, rel_tol=1e-9)


@pytest.mark.parametrize("gamma", [0.0, 3.0, 4 * math.pi, 20.0, -5.0])
def test_cylinder_dalembert_and_kutta_joukowski(gamma):
    c = fp.cylinder(1.5, 0.7, gamma, 2.0)
    assert not failed(c.checks)
    assert abs(c.drag) < 1e-6 and math.isclose(c.lift, -2.0 * 1.5 * gamma, rel_tol=1e-5, abs_tol=1e-9)


def test_potential_flow_building_blocks():
    s = fp.source_flux_check(3.0, 2.0)
    assert s.passed
    ck, info = fp.rankine_half_body(1.0, 2.0)
    assert ck.passed and math.isclose(info["asymptotic half-width"], 1.0)
    with pytest.raises(FluidError):
        fp.superposition([])
    with pytest.raises(FluidError):
        fp.cylinder(-1.0)
    flow = fp.superposition([fp.Element("uniform", 1.0), fp.Element("vortex", 2.0, 1.0, 0.0)])
    assert not failed(flow.checks)


def test_kdv_soliton_and_invariants():
    assert not failed(fw.check_soliton(1.3))
    r = fw.one_soliton(1.0)
    assert not failed(r.checks)


def test_kdv_collision_phase_shift_and_breakup():
    r = fw.two_solitons(1.4, 0.9)
    assert not failed(r.checks)
    assert math.isclose(r.info["shift fast"], math.log(2.3 / 0.5) / 1.4, rel_tol=1e-12)
    b = fw.breakup(4.0, 3.0)
    assert not failed(b.checks) and b.info["n_solitons"] == 6
    with pytest.raises(FluidError):
        fw.two_solitons(0.9, 1.4)


def test_schrodinger_spectrum_of_a_poschl_teller_well():
    n, length, w, a = 512, 120.0, 3.0, 4.0
    x = (np.arange(n) - n // 2) * (length / n)
    kap = fw.schrodinger_solitons(a / np.cosh(x / w) ** 2, length)
    ell = 0.5 * (-1 + math.sqrt(1 + 4 * a * w * w))
    exact = np.sort([(ell - j) / w for j in range(6)])
    assert np.allclose(kap, exact, atol=1e-6)


def test_water_soliton_and_shallow_water():
    assert not failed(fw.water_soliton(0.2, 1.0))
    assert not failed(fw.linear_wave_speed(1.0))
    vals, ck = fw.hydraulic_jump(0.2, 3.0)
    assert ck.passed and math.isclose(vals["h2/h1"], 0.5 * (math.sqrt(73) - 1), rel_tol=1e-12) and vals["Fr2"] < 1
    _, ck2 = fw.hydraulic_jump(0.2, 0.6)                              # a jump from subcritical flow would create energy
    assert ck2.passed and fw.hydraulic_jump(0.2, 0.6)[0]["head loss"] < 0
    with pytest.raises(FluidError):
        fw.hydraulic_jump(-1.0, 2.0)


def test_dam_break_against_stoker():
    hm, um, s = fw.stoker(1.0, 0.2, 9.81)
    assert math.isclose(um, 2 * (math.sqrt(9.81) - math.sqrt(9.81 * hm)), rel_tol=1e-10) and hm > 0.2
    d = fw.dam_break(1.0, 0.2, 2.0)
    assert not failed(d.checks) and abs(float(d.h_num.sum() - d.h_exact.sum())) / float(d.h_exact.sum()) < 0.02
    assert fw.dam_break_convergence().passed
    with pytest.raises(FluidError):
        fw.dam_break(0.2, 1.0)


def test_pi_groups():
    r = fd.pi_groups({"G": "Pa/m", "D": "m", "rho": "kg/m^3", "mu": "Pa*s", "V": "m/s"})
    assert len(r.groups) == 2 and r.checks.passed and fd.in_span(r, {"rho": 1, "V": 1, "D": 1, "mu": -1})
    assert not fd.in_span(r, {"rho": 1, "V": 1, "D": 2, "mu": -1})              # a wrong power of D is not a dimensionless group
    assert len(fd.pi_groups({"Q": "m^3/s", "G": "Pa/m", "R": "m", "mu": "Pa*s"}).groups) == 1
    for name in fd.PRESETS:
        assert fd.analyse_preset(name).checks.passed
    assert fd.scaling_checks().passed
    with pytest.raises(FluidError):
        fd.pi_groups({"a": "furlong", "b": "m"})
    with pytest.raises(FluidError):
        fd.pi_groups({"a": "m"})


def test_figures_and_hand_offs():
    c = fp.cylinder(1, 1, 3, 1)
    g = fp.grid_fields(c.flow, (-3, 3), (-3, 3), 61)
    run = fw.one_soliton(1.0)
    figs = [plots.streamlines_figure(g, "s", 1.0), plots.cp_figure(c.theta, c.cp, 3.0), plots.bl_profiles_figure(fb.profile_family((0.0, 1.0))), plots.profile_figure(np.arange(3.0), {"a": np.arange(3.0)}, "y", "t"),
            plots.dam_break_figure(fw.dam_break()), plots.kdv_snapshots_figure(run.x, run.t, run.u, [0, -1]), plots.kdv_heatmap_figure(run.x, run.t, run.u)]
    assert all(palette.describe_figure(f) for f in figs)
    assert fl.gradient_step(sp.Matrix([[0, 2.0], [0, 0]])) is not None and fl.dimensional_step() is not None
    assert fl.dimension_matrix_step(fd.pi_groups({"a": "m", "b": "s"}).matrix) is not None
