"""Thermodynamics: potentials, equations of state, cycles and entropy production, with closed forms as the oracle."""
import math

import numpy as np
import pytest
import sympy as sp

from math_rep.modules import palette
from math_rep.modules import thermo_cycles as tc
from math_rep.modules import thermo_eos as te
from math_rep.modules import thermo_links as tl
from math_rep.modules import thermo_plots as plots
from math_rep.modules import thermo_potentials as tp


@pytest.mark.parametrize("name", list(tp.PRESETS))
def test_every_preset_fluid_passes_its_identities(name):
    rep = tp.check_fluid(tp.PRESETS[name]())
    assert rep.checks.passed, [c.label for c in rep.checks.checks if not c.passed]
    assert all(r.holds for r in rep.maxwell)


def test_ideal_gas_derived_quantities():
    d = tp.derive(tp.ideal_gas())
    t, v, n = tp.T, tp.V, tp.N
    assert sp.simplify(d.P * v - n * t) == 0
    assert sp.simplify(d.U - sp.Rational(3, 2) * n * t) == 0
    assert sp.simplify(d.Cp - d.Cv - n) == 0 and sp.simplify(d.gamma - sp.Rational(5, 3)) == 0


def test_typed_fluid_and_bad_input():
    f = tp.from_expression("-N*T*(log(V/N) + 3/2*log(T) + 1)", {}, {"T": 1.3, "V": 700.0, "N": 100.0})
    assert tp.check_fluid(f).checks.passed
    with pytest.raises(tp.ThermoError):
        tp.from_expression("-N*T*log(V/q)", {}, {"T": 1.0, "V": 1.0, "N": 1.0})


def test_partition_function_bridge_reproduces_the_ideal_gas():
    ck = tl.ideal_gas_bridge()
    assert ck.passed and tl.hessian_step(tp.ideal_gas()) is not None and tl.statmech_step() is not None


@pytest.mark.parametrize("kind", te.KINDS)
def test_equations_of_state(kind):
    e = te.make_eos(kind, 1.0, 0.1)
    rep = te.check_eos(e)
    assert rep.checks.passed
    if kind == "van der Waals":
        assert math.isclose(rep.tc, 8 / 27 / 0.1, rel_tol=1e-9) and math.isclose(rep.vc, 0.3, rel_tol=1e-9)
    with pytest.raises(te.EOSError):
        te.make_eos(kind, -1.0, 0.1)


def test_corresponding_states_and_exponent():
    assert te.corresponding_states().passed
    slope, ck = te.critical_exponent()
    assert ck.passed and abs(slope - 0.5) < 0.03


@pytest.mark.parametrize("kind", tc.KINDS)
@pytest.mark.parametrize("f", [3.0, 5.0])
def test_every_cycle_passes_the_laws(kind, f):
    cyc = tc.make_cycle(kind, f, 2.0, **tc.DEFAULTS[kind])
    assert cyc.checks.passed, [c.label for c in cyc.checks.checks if not c.passed]
    assert cyc.work > 0 and len(cyc.legs) == 4


def test_efficiencies_match_textbook_formulas():
    g = 5 / 3
    otto = tc.make_cycle("Otto", 3.0, 1.0, t1=300.0, v_min=1.0, compression_ratio=8.0, t3=1800.0)
    assert math.isclose(otto.efficiency, 1 - 8 ** (1 - g), rel_tol=1e-4)
    car = tc.make_cycle("Carnot", 3.0, 1.0, **tc.DEFAULTS["Carnot"])
    assert math.isclose(car.efficiency, 0.5, rel_tol=1e-5)
    br = tc.make_cycle("Brayton", 5.0, 1.0, **tc.DEFAULTS["Brayton"])
    assert math.isclose(br.efficiency, 1 - 8 ** (-(1.4 - 1) / 1.4), rel_tol=1e-4)
    # an Otto engine is less efficient than Carnot between its extreme temperatures
    assert otto.efficiency < otto.carnot_limit


def test_carnot_work_is_the_isothermal_work_difference():
    c = tc.make_cycle("Carnot", 3.0, 1.0, t_hot=600.0, t_cold=300.0, v1=1.0, expansion_ratio=2.0)
    assert math.isclose(c.work, (600 - 300) * math.log(2.0), rel_tol=1e-6)


def test_bad_cycle_inputs_are_refused():
    with pytest.raises(tc.CycleError):
        tc.make_cycle("Carnot", 3.0, 1.0, t_hot=300.0, t_cold=600.0, v1=1.0, expansion_ratio=2.0)
    with pytest.raises(tc.CycleError):
        tc.make_cycle("Otto", 3.0, 1.0, t1=300.0, v_min=1.0, compression_ratio=8.0, t3=400.0)
    with pytest.raises(tc.CycleError):
        tc.make_cycle("Wankel", 3.0, 1.0)


def test_two_reservoirs_second_law():
    car = tc.make_cycle("Carnot", 3.0, 1.0, **tc.DEFAULTS["Carnot"])
    assert abs(tc.two_reservoirs(car, 600.0, 300.0).d_s_universe) < 1e-9
    otto = tc.make_cycle("Otto", 3.0, 1.0, **tc.DEFAULTS["Otto"])
    r = tc.two_reservoirs(otto, 1900.0, 250.0)
    assert r.checks.passed and r.d_s_universe > 0 and r.lost_work > 0
    with pytest.raises(tc.CycleError):
        tc.two_reservoirs(otto, 1000.0, 250.0)


def test_irreversible_processes_produce_entropy():
    j = tc.joule_expansion(100.0, 1.0, 3.0, 1.3)
    assert j.checks.passed and math.isclose(j.rows["ΔS_universe"], 100 * math.log(3.0))
    h = tc.heat_conduction(2.0, 400.0, 3.0, 300.0, 0.5)
    assert h.checks.passed and h.rows["ΔS_universe"] > 0 and math.isclose(h.rows["final temperature"], 340.0)
    assert np.all(h.series["σ"] >= 0)
    assert tc.heat_conduction(1.0, 300.0, 1.0, 300.0, 1.0).rows["ΔS_universe"] == pytest.approx(0.0, abs=1e-12)
    diff, same = tc.mixing(100.0, 300.0), tc.mixing(100.0, 300.0, same_gas=True)
    assert diff.checks.passed and diff.rows["ΔS_mix"] > 0
    assert same.checks.passed and abs(same.rows["ΔS_mix"]) < 1e-7


def test_curzon_ahlborn_efficiency():
    r = tc.curzon_ahlborn(600.0, 300.0, 1.0)
    assert r.checks.passed and math.isclose(r.efficiency, 1 - math.sqrt(0.5), rel_tol=1e-6) and r.efficiency < r.eta_carnot
    with pytest.raises(tc.CycleError):
        tc.curzon_ahlborn(300.0, 600.0)


def test_every_figure_builds_with_a_description():
    cyc = tc.make_cycle("Diesel", 5.0, 1.0, **tc.DEFAULTS["Diesel"])
    e = te.make_eos("van der Waals", 1.0, 0.1)
    figs = [plots.pv_figure(cyc), plots.ts_figure(cyc), plots.isotherms_figure(e), plots.coexistence_figure(e), plots.engine_figure(tc.curzon_ahlborn()),
            plots.lines_figure(np.arange(3.0), {"a": np.arange(3.0)}, "x", "y", "t")]
    assert all(palette.describe_figure(f) for f in figs)
