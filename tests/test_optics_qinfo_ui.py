"""Optics and Quantum-information: figures, hand-offs, routing, and the two pages driven through Streamlit's AppTest."""
import json
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from streamlit.testing.v1 import AppTest

import math_rep.modules.chains as chains_module
import math_rep.modules.history as history_module
import math_rep.modules.settings_profiles as profiles_module
import math_rep.modules.templates as templates_module
from math_rep.modules import layout_audit, palette
from math_rep.modules import matrix_core as mc
from math_rep.modules import matrix_links as ml
from math_rep.modules import optics_films as of
from math_rep.modules import optics_plots as op
from math_rep.modules import optics_polarization as opol
from math_rep.modules import optics_rays as orays
from math_rep.modules import qinfo_channels as qc
from math_rep.modules import qinfo_core as qcore
from math_rep.modules import qinfo_lindblad as ql
from math_rep.modules import qinfo_plots as qp
from math_rep.modules import router as rt
from math_rep.modules.command_palette import MODE_LABELS

APP_PATH = str(Path(__file__).resolve().parent.parent / "math_rep" / "app.py")
OPTICS, QINFO, WORKBENCH = "🔭 Optics: transfer matrices", "🧬 Quantum information", "🔢 Matrix workbench"
M = sp.Matrix


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(history_module, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(chains_module, "DB_PATH", tmp_path / "chains.db")
    monkeypatch.setattr(templates_module, "DB_PATH", tmp_path / "templates.db")
    monkeypatch.setattr(profiles_module, "DB_PATH", tmp_path / "profiles.db")


# ------------------------------------------------------------------------------------------ figures

def _figures() -> dict:
    f = {}
    els = orays.parse_system("free 100, lens 50, free 120")
    f["rays"] = op.ray_diagram_figure(els, [0.0, 5, -5], [0.05, 0, 0])
    wl = 0.001064
    f["beam"] = op.beam_figure(orays.propagate_beam(els, orays.q_from_waist(0.5, wl), wl), els)
    f["index"] = op.index_profile_figure(1.0, of.bragg_stack(2.35, 1.46, 3, 550) + [of.Layer(1.5 + 0.05j, 80)], 1.52)
    run = opol.run_sequence(opol.parse_sequence("P 0, QWP 45, HWP 22.5, DEP 0.5, P 30"), None, np.array([1, 0.3, 0.2, 0.1]))
    f["ellipses"] = op.ellipse_figure(run.stages)
    f["poincare"] = op.poincare_figure(run.stages)
    f["malus"] = op.malus_figure(run.stages[0].stokes)
    lam = np.linspace(400, 800, 200)
    a = of.analyse_stack(1.0, of.bragg_stack(2.35, 1.46, 6, 550), 1.52, lam, 0)
    f["spectrum"] = op.spectrum_figure(lam, {"s": (a.R["s"], a.T["s"], a.A["s"]), "p": (a.R["p"], a.T["p"], a.A["p"])})
    f["bands"] = op.band_figure(of.band_structure(1.0, of.bragg_stack(2.35, 1.46, 1, 550)))
    sim = ql.simulate(ql.qubit_model(0.5, 0.8, 0.3, 0.1, 0.2), np.diag([0, 1.0]).astype(complex), 10.0)
    tr = sim.trajectory
    f["bloch_traj"] = qp.bloch_figure(trajectory=tr.bloch)
    f["bloch_channel"] = qp.bloch_figure(channel=qc.bloch_affine(qc.make_channel("amplitude_damping", gamma=0.4)))
    f["populations"] = qp.populations_figure(tr.times, tr.populations)
    f["observables"] = qp.observables_figure(tr.times, tr.purity, tr.entropy, {"σz": tr.bloch[:, 2]})
    f["schmidt"] = qp.schmidt_figure([0.7, 0.3])
    ps = np.linspace(0, 1, 21)
    cs = [qcore.concurrence(qcore.named_state("werner", p=float(p))[0]) for p in ps]
    f["scan"] = qp.entanglement_scan_figure(ps, np.array(cs), np.array(cs) / 2, 2 * np.sqrt(2) * ps)
    return f


FIGS = _figures()


@pytest.mark.parametrize("name", sorted(FIGS))
def test_every_figure_is_described_in_text_has_a_clean_layout_and_no_pure_black(name):
    fig = FIGS[name]
    palette.apply_theme(fig, False)
    assert len(fig.data) >= 1 and fig.layout.title.text and len(palette.describe_figure(fig)) > 20
    for width in (420, 700, 1100):
        assert layout_audit.audit(fig, width) == [], (name, width)
    text = fig.to_json()
    json.loads(text)
    assert '"black"' not in text.lower() and '#000000"' not in text.lower()


def test_the_ray_diagram_draws_every_ray_through_every_element_boundary():
    fig = FIGS["rays"]
    paths = [t for t in fig.data if (t.name or "").startswith("ray ")]
    assert len(paths) == 3 and all(len(t.x) == 4 for t in paths)          # input plane + 3 elements


def test_the_ellipse_picture_draws_the_sense_of_rotation_for_circular_light():
    stages = opol.run_sequence(opol.parse_sequence("QWP 45"), opol.NAMED_STATES["H"][1]).stages
    fig = op.ellipse_figure(stages)
    xs, ys = np.array(fig.data[2].x), np.array(fig.data[2].y)                # the output ellipse (a circle): radius 1, traversed clockwise or counter-clockwise by handedness
    assert np.allclose(np.hypot(xs, ys), np.hypot(xs, ys)[0]) and abs(np.hypot(xs, ys)[0] - 1 / np.sqrt(2)) < 1e-9          # |Ex| = |Ey| = 1/√2 for unit intensity
    cross = xs[:-1] * ys[1:] - ys[:-1] * xs[1:]
    assert np.all(cross * np.sign(cross[0]) > 0)


# ------------------------------------------------------------------------------------------ hand-offs

def test_numpy_matrices_become_short_exact_workbench_cells_that_read_back():
    a = np.array([[1 / np.sqrt(2), 1j / np.sqrt(2)], [0.5, 1 - 0.25j]])
    m = ml.array_to_matrix(a)
    assert m[0, 0] == sp.sqrt(2) / 2 and m[1, 0] == sp.Rational(1, 2)
    assert np.allclose(mc.to_numpy(mc.grid_to_matrix(mc.matrix_to_cells(m))), a, atol=1e-11)


def test_the_hand_off_to_the_workbench_carries_the_matrices_and_the_operation():
    step = ml.open_in_workbench("x", "y", {"M": np.eye(2)}, operation="eigen")
    inc = step.prefill[ml.INCOMING_KEY]
    assert inc["matrices"]["M"] == [["1", "0"], ["0", "1"]] and inc["operation"] == "eigen" and inc["select"] == "M"
    assert ml.open_in_workbench("x", "y", {"M": np.eye(61)}) is None


def test_hermitian_matrices_are_offered_to_quantum_information_with_the_right_kind():
    rho = M([[sp.Rational(1, 2), sp.Rational(1, 2)], [sp.Rational(1, 2), sp.Rational(1, 2)]])
    keys = {s.key: s for s in ml.quantum_steps(rho)}
    assert set(keys) == {"density", "hamiltonian"} and keys["density"].prefill["qi_state_kind"] == "rho" and keys["hamiltonian"].prefill["qi_dyn_model"] == "custom"
    assert {s.key for s in ml.quantum_steps(M([[0, 1], [1, 0]]))} == {"hamiltonian"}
    assert ml.quantum_steps(M([[1, 2], [3, 4]])) == [] and ml.quantum_steps(M([[sp.Symbol("a"), 0], [0, 1]])) == []


@pytest.mark.parametrize("query, mode", [("gaussian beam waist after a lens", OPTICS), ("jones matrix of a quarter-wave plate", OPTICS), ("reflectance of a quarter wave anti-reflection coating", OPTICS),
                                         ("bragg mirror with 8 pairs", OPTICS), ("entanglement entropy of a bell state", QINFO), ("amplitude damping channel", QINFO),
                                         ("Lindblad dynamics of an open quantum system", QINFO), ("concurrence of a Werner state", QINFO)])
def test_requests_route_to_the_new_modes(query, mode):
    assert rt.route(query).mode == mode


def test_the_new_modes_are_registered():
    assert OPTICS in MODE_LABELS and QINFO in MODE_LABELS


# ------------------------------------------------------------------------------------------ the pages

def open_mode(label: str) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=240)
    at.run()
    at.session_state["app_mode"] = label
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def errors(at: AppTest) -> list[str]:
    return [e.value for e in at.error if "LM Studio" not in e.value]


def verdicts(at: AppTest) -> list[str]:
    return [m.value for m in at.success if "checks passed" in m.value]


def test_the_optics_page_renders_with_every_tab_computed_and_checked():
    at = open_mode(OPTICS)
    assert not errors(at) and len(verdicts(at)) >= 3
    assert any(m.label == "det M" for m in at.metric) and any("Output:" in s.value for s in at.success)


def test_optics_example_systems_and_symbols():
    at = open_mode(OPTICS)
    at.selectbox(key="opt_rays_preset").set_value("Keplerian telescope (afocal)").run()
    assert at.session_state["opt_rays_text"] == "lens 100, free 120, lens 20" and not at.exception
    assert any(m.value == "afocal" for m in at.metric)
    at.text_input(key="opt_rays_symbols").set_value("d, f").run()
    at.text_area(key="opt_rays_text").set_value("free d, lens f, free d").run()
    assert not at.exception and not errors(at)
    assert any("Give numbers" in c.value for c in at.caption)


def test_optics_input_errors_are_explained_beside_the_field():
    at = open_mode(OPTICS)
    at.text_area(key="opt_rays_text").set_value("foo 3").run()
    assert any("Unknown element" in e for e in errors(at)) and not at.exception
    at.text_area(key="opt_pol_text").set_value("WP").run()
    assert any("needs delta" in e or "WP" in e for e in errors(at))
    at.text_area(key="opt_film_stack").set_value("n=2 d=abc").run()
    assert any("not a number" in e for e in errors(at)) and not at.exception


def test_polarization_page_follows_a_sequence_and_a_stokes_input():
    at = open_mode(OPTICS)
    at.selectbox(key="opt_pol_state").set_value("D").run()
    at.text_area(key="opt_pol_text").set_value("QWP 0").run()
    assert any("left polarization" in s.value for s in at.success)
    at.selectbox(key="opt_pol_state").set_value("stokes").run()
    at.text_area(key="opt_pol_text").set_value("DEP 0.5, P 0").run()
    assert not at.exception and not errors(at)
    at.text_input(key="opt_pol_stokes").set_value("1, 2, 0, 0").run()
    assert any("Not a physical Stokes vector" in e for e in errors(at))


def test_thin_film_examples_run_and_a_bad_wavelength_range_is_refused():
    at = open_mode(OPTICS)
    for preset in ("Fabry–Perot filter (two Bragg mirrors, half-wave spacer)", "Thin silver film (absorbing), 30 nm", "Bare interface, air → glass"):
        at.selectbox(key="opt_film_preset").set_value(preset).run()
        assert not at.exception and not errors(at), preset
    at.number_input(key="opt_film_lmax").set_value(300.0).run()
    assert any("upper wavelength" in e for e in errors(at))


def test_optics_matrix_hand_off_opens_in_the_workbench_with_the_operation_chosen():
    at = open_mode(OPTICS)
    at.button(key="ns_opt_rays_ns_optics_matrix").click().run()
    assert at.session_state["app_mode"] == WORKBENCH and not at.exception
    assert at.session_state["mx_matrices"]["A"][0][0] == "-1/2" and at.session_state["mx_op"] == "eigen"      # default system: free 150, lens 50, free 75 → A = 1 − 75/50


def test_the_quantum_information_page_renders_checked_and_scans_the_werner_family():
    at = open_mode(QINFO)
    assert not errors(at) and verdicts(at)
    at.selectbox(key="qi_named").set_value("werner").run()
    assert not at.exception
    at.button(key="qi_werner_go").click().run()
    assert any("Closed forms for the Werner family" in str(m.value) or "checks passed" in m.value for m in at.success) and not at.exception


def test_state_input_errors_are_explained():
    at = open_mode(QINFO)
    at.radio(key="qi_state_kind").set_value("ket").run()
    at.text_input(key="qi_ket").set_value("0, 0, 0").run()
    assert any("zero" in e for e in errors(at))
    at.text_input(key="qi_ket").set_value("1, 0, 0, 1").run()
    at.text_input(key="qi_dims").set_value("2, 3").run()
    assert any("multiply to 6" in e for e in errors(at)) and not at.exception


def test_every_channel_kind_renders_and_composition_works():
    at = open_mode(QINFO)
    for kind in qc_kinds():
        at.selectbox(key="qi_chan").set_value(kind).run()
        assert not at.exception, kind
    at.selectbox(key="qi_chan").set_value("bit_flip").run()
    at.checkbox(key="qi_compose").set_value(True).run()
    assert not at.exception and not errors(at)


def qc_kinds() -> list[str]:
    from math_rep.ui.qinfo import CHANNELS
    return list(CHANNELS)


@pytest.mark.parametrize("model", ["qubit", "oscillator", "two qubits", "custom"])
def test_every_dynamics_model_simulates_with_its_checks(model):
    at = open_mode(QINFO)
    at.radio(key="qi_dyn_model").set_value(model).run()
    at.button(key="qi_dyn_go").click().run()
    assert not at.exception and not errors(at) and verdicts(at)
    at.number_input(key="qi_t_end").set_value(3.0).run()
    assert any("have changed since this result" in w.value for w in at.warning)


def test_a_hand_off_from_the_workbench_opens_a_density_matrix_in_quantum_information():
    at = open_mode(WORKBENCH)
    at.selectbox(key="mx_cat").set_value("Eigen & decompositions").run()
    at.selectbox(key="mx_op").set_value("eigen").run()
    at.text_input(key="mx_cell_A_0_0_0").set_value("1/2").run()
    at.text_input(key="mx_cell_A_0_0_1").set_value("1/2").run()
    at.text_input(key="mx_cell_A_0_1_0").set_value("1/2").run()
    at.text_input(key="mx_cell_A_0_1_1").set_value("1/2").run()
    at.button(key="mx_run").click().run()
    assert "ns_mxr_density" in [b.key for b in at.button]
    at.button(key="ns_mxr_density").click().run()
    assert at.session_state["app_mode"] == QINFO and not at.exception and not errors(at)
    assert at.session_state["qi_state_kind"] == "rho" and verdicts(at)


def test_the_page_opens_the_density_matrix_in_the_workbench_and_back():
    at = open_mode(QINFO)
    at.button(key="ns_qi_ns_state_state").click().run()
    assert at.session_state["app_mode"] == WORKBENCH and not at.exception
    assert at.session_state["mx_matrices"]["rho"][0][0] == "1/2" and at.session_state["mx_op"] == "eigen"
