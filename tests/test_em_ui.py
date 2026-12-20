"""Electromagnetism: figures, hand-offs, routing and the page driven through Streamlit's AppTest."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import math_rep.modules.chains as chains_module
import math_rep.modules.history as history_module
import math_rep.modules.settings_profiles as profiles_module
import math_rep.modules.templates as templates_module
from math_rep.modules import em_boundary as eb
from math_rep.modules import em_energy as ee
from math_rep.modules import em_images as ei
from math_rep.modules import em_links as el
from math_rep.modules import em_plots as plots
from math_rep.modules import em_radiation as er
from math_rep.modules import em_statics as es
from math_rep.modules import layout_audit, palette
from math_rep.modules import router as rt
from math_rep.modules.command_palette import MODE_LABELS

APP_PATH = str(Path(__file__).resolve().parent.parent / "math_rep" / "app.py")
EM = "⚡ Electromagnetism & fields"


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(history_module, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(chains_module, "DB_PATH", tmp_path / "chains.db")
    monkeypatch.setattr(templates_module, "DB_PATH", tmp_path / "templates.db")
    monkeypatch.setattr(profiles_module, "DB_PATH", tmp_path / "profiles.db")


# ------------------------------------------------------------------------------------------ figures

def _figures() -> dict:
    f = {}
    u = np.linspace(-1, 1, 30)
    uu, vv = np.meshgrid(u, u)
    f["field"] = plots.field_map_figure(u, u, uu / (uu ** 2 + vv ** 2 + 0.1), vv / (uu ** 2 + vv ** 2 + 0.1), np.log(uu ** 2 + vv ** 2 + 0.1), "t", markers=[(0.0, 0.0, 1.0), (0.5, 0.5, -1.0)], wires=[(0.2, 0.2, 1.0)])
    f["conv"] = plots.convergence_figure([1, 2, 4], {"a": [1e-2, 2.5e-3, 6e-4]}, {"slope": -2.0})
    f["boundary"] = plots.boundary_figure(eb.solve(eb.PRESETS["Parallel plates (finite width, in a box)"], with_checks=False))
    f["sigma"] = plots.charge_density_figure(np.linspace(0, 1, 20), np.linspace(1, 0, 20), np.linspace(1, 0, 20))
    run = ee.run_fdtd(ee.FDTDSpec(cells=120, length=3.0, source_z=1.0, t_end=15e-9, snapshots=20))
    f["fdtd"] = plots.fdtd_figure(run.z, run.t, run.E, run.t_all, run.energy, run.work, run.joule)
    f["pulses"] = plots.pulses_figure(np.linspace(0, 1e-8, 50), np.sin(np.linspace(0, 6, 50)), np.zeros(50), np.cos(np.linspace(0, 6, 50)))
    th = np.linspace(0, np.pi, 30)
    f["pattern"] = plots.pattern_figure(th, np.sin(th) ** 2, np.sin(th) ** 2)
    f["traj"] = plots.trajectory_figure(np.random.default_rng(0).normal(size=(40, 3)))
    f["sphere"] = plots.sphere_slice_figure(u, u, uu, 0.5)
    return f


def test_every_figure_builds_and_has_a_description_and_safe_colours():
    for name, fig in _figures().items():
        assert palette.describe_figure(fig), name
        for tr in fig.data:
            line_colour = getattr(getattr(tr, "line", None), "color", None)
            if isinstance(line_colour, str) and line_colour.startswith("#"):
                assert line_colour.upper() in {c.upper() for c in (palette.BLUE, palette.VERMILLION, palette.PURPLE, palette.GREEN, palette.SKY, palette.ORANGE, palette.GRAY)}, (name, line_colour)


def test_streamlines_follow_a_uniform_field_and_stop_at_the_edge():
    u = np.linspace(-1, 1, 21)
    lines = plots.streamlines(u, u, np.ones((21, 21)), np.zeros((21, 21)), np.array([[-0.5, 0.0]]), step=0.05, both=False)
    assert lines and lines[0][-1][0] > 0.9 and np.allclose(lines[0][:, 1], 0.0, atol=1e-12)


# ------------------------------------------------------------------------------------------ hand-offs and routing

def test_the_hand_offs_carry_their_matrices_and_prefills():
    q = np.diag([1.0, 1.0, -2.0])
    step = el.quadrupole_step(q)
    assert step is not None and step.prefill["mx_incoming"]["operation"] == "eigen" and step.prefill["mx_incoming"]["matrices"]["Q"][2][2] == "-2"
    assert el.capacitance_step(np.array([[2.0, -1], [-1, 2]])) is not None and el.stress_step(np.eye(3)) is not None
    lap = el.laplacian_step(eb.laplacian_matrix(4, 3))
    assert lap is not None and len(lap.prefill["mx_incoming"]["matrices"]["L"]) == 12
    o = el.optics_step(1.0, 2.0)
    assert o is not None and o.prefill == {"opt_film_stack": "", "opt_film_n0": 1.0, "opt_film_ns": 2.0}
    t = el.tensor_step("spherical")
    assert t is not None and t.prefill["tensor_coords"] == "r, theta, phi" and t.prefill["metric_2_2"] == "(r*sin(theta))**2"
    assert el.present(None, step) == [step]


@pytest.mark.parametrize("query", ["electric field of a charged ring", "biot-savart law for a solenoid", "method of images with a grounded sphere", "capacitance matrix of two conductors",
                                   "poynting vector of a plane wave", "larmor formula for an accelerated charge", "multipole expansion of a charge distribution", "maxwell stress tensor force"])
def test_requests_route_to_the_electromagnetism_mode(query):
    assert rt.route(query).mode == EM


def test_the_mode_is_registered_and_in_the_science_group():
    from math_rep.modules.mode_registry import REGISTRY
    assert EM in MODE_LABELS
    spec = next(s for s in REGISTRY.specs if s.label == EM)
    assert spec.group == "Science" and spec.module == "ui.em" and not spec.needs_client


def test_existing_routes_are_not_stolen():
    for query, mode in (("jones matrix of a quarter-wave plate", "🔭 Optics: transfer matrices"), ("fresnel reflectance", "🔭 Optics: transfer matrices")):
        assert rt.route(query).mode == mode


# ------------------------------------------------------------------------------------------ the page

def open_mode(label: str) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    at.session_state["app_mode"] = label
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def errors(at: AppTest) -> list[str]:
    return [e.value for e in at.error if "LM Studio" not in e.value]


def verdicts(at: AppTest) -> list[str]:
    return [m.value for m in at.success if "checks passed" in m.value]


def test_the_page_renders_with_every_default_panel_computed_and_checked():
    at = open_mode(EM)
    assert not errors(at) and len(verdicts(at)) >= 15
    assert not [m for m in at.error if "read the failures" in m.value]
    assert any(m.label == "total charge" for m in at.metric)


def test_every_charge_distribution_and_current_system_renders_and_passes():
    at = open_mode(EM)
    for kind in ("Uniform ring", "Uniform disk", "Uniform segment", "Spherical shell", "Solid ball"):
        at.selectbox(key="em_el_kind").set_value(kind).run()
        assert not at.exception and not errors(at), kind
    at.radio(key="em_statics_which").set_value("🧲 Magnetic (Biot–Savart)").run()
    for kind in ("Circular loop", "Long straight wire", "Helmholtz pair", "Square loop", "Typed path (polyline)", "Parametric curve"):
        at.selectbox(key="em_mag_kind").set_value(kind).run()
        assert not at.exception and not errors(at), kind
    assert not [m for m in at.error if "read the failures" in m.value]


def test_bad_inputs_are_explained_beside_the_field_not_as_a_crash():
    at = open_mode(EM)
    at.selectbox(key="em_el_kind").set_value("Typed point charges").run()
    at.text_area(key="em_el_text").set_value("1e-9 0 0").run()
    assert not at.exception and any("line 1" in e for e in errors(at))
    at.text_area(key="em_el_text").set_value("1e-9 0 0 0\n1e-9 0 0 0").run()
    assert any("same point" in e for e in errors(at)) and not at.exception


def test_the_box_solver_page_follows_a_preset_and_reports_input_errors():
    at = open_mode(EM)
    at.selectbox(key="em_bx_preset").set_value("Coaxial cable (inner disc at 1 V, outer conductor grounded)").run()
    assert not at.exception and not errors(at) and at.session_state["em_bx_el"].startswith("circle")
    at.text_input(key="em_bx_top").set_value("1/0").run()
    assert any("not finite" in e for e in errors(at)) and not at.exception


def test_the_multipole_and_maxwell_panels_respond():
    at = open_mode(EM)
    at.selectbox(key="em_mp_preset").set_value("octupole (cube corners, sign = xyz)").run()
    assert not at.exception and not errors(at)
    at.selectbox(key="em_mx_fpreset").set_value("An inconsistent pair (div B ≠ 0: the checker must object)").run()
    assert not at.exception and any("checks passed" in e.value and "read the failures" in e.value for e in at.error)
    at.radio(key="em_mx_which").set_value("Curvilinear coordinates").run()
    assert not at.exception and not errors(at)


def test_the_experiment_buttons_compute_and_keep_their_results():
    at = open_mode(EM)
    at.button(key="em_fr_run").click().run()
    assert not at.exception and any("R + T" == m.label for m in at.metric)
    at.selectbox(key="em_bx_preset").set_value("Charged blob in a grounded box (Poisson)").run()
    assert any("R + T" == m.label for m in at.metric)                            # the earlier result survives another interaction


def test_every_image_system_renders():
    at = open_mode(EM)
    at.selectbox(key="em_im_kind").set_value("Grounded sphere").run()
    assert not at.exception and not errors(at)
    at.selectbox(key="em_im_kind").set_value("Dielectric half-space").run()
    assert not at.exception and not errors(at)
    for kind in ("Isolated neutral sphere", "Sphere held at a potential", "Two parallel grounded planes", "Grounded wedge (angle π/n)", "Grounded plane"):
        at.selectbox(key="em_im_kind").set_value(kind).run()
        assert not at.exception and not errors(at), kind
