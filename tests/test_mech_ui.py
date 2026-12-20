"""Analytical mechanics: figures, routing and the page driven through AppTest."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import math_rep.modules.chains as chains_module
import math_rep.modules.history as history_module
import math_rep.modules.settings_profiles as profiles_module
import math_rep.modules.templates as templates_module
from math_rep.modules import cc_hamiltonian as ch
from math_rep.modules import mech_common as mc
from math_rep.modules import mech_constraints as mcn
from math_rep.modules import mech_modes as mm
from math_rep.modules import mech_plots as plots
from math_rep.modules import mech_rigid as mr
from math_rep.modules import palette
from math_rep.modules import router as rt
from math_rep.modules.command_palette import MODE_LABELS

APP_PATH = str(Path(__file__).resolve().parent.parent / "math_rep" / "app.py")
MECH = "⚙️ Analytical mechanics"


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(history_module, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(chains_module, "DB_PATH", tmp_path / "chains.db")
    monkeypatch.setattr(templates_module, "DB_PATH", tmp_path / "templates.db")
    monkeypatch.setattr(profiles_module, "DB_PATH", tmp_path / "profiles.db")


def test_every_figure_builds_with_a_description_and_safe_colours():
    s = ch.preset_system("double_pendulum")
    tr = mc.simulate(s, [0.5, 0.3, 0, 0], 3.0, 100)
    act = mc.action_stationarity(ch.preset_system("pendulum"), [0.5, 0.0], 1.0)
    m, k = mm.chain_matrices(5)
    modes = mm.normal_modes(m, k)
    run = mr.free_rotation(np.array([1.0, 2.0, 3.0]), np.array([0.4, 1.0, 0.3]), 10.0, 200)
    cr = mcn.run_preset("Pendulum (Cartesian, string tension)")
    figs = [plots.series_figure(tr.t, {"a": tr.q[0]}, "t"), plots.conservation_figure(tr.t, {"E": np.ones(100) + 1e-9 * np.arange(100)}), plots.path_figure(tr.q[0], tr.q[1], "p"),
            plots.action_figure(act.eps, act.s_true, act.s_line), plots.modes_figure(modes.shapes, modes.omega2, modes.names), plots.spectrum_figure(modes.omega2, np.sqrt(modes.omega2)),
            plots.rotation_figure(run.t, run.w, run.l_space, run.energy), plots.polhode_figure(run.w, np.array([1.0, 2.0, 3.0])), plots.inertia_figure(np.diag([1.0, 2.0, 3.0])), plots.force_figure(cr.t, {"F": np.linalg.norm(cr.force, axis=0)})]
    for f in figs:
        assert palette.describe_figure(f)
    with pytest.raises(ValueError, match="zero principal moment"):
        plots.inertia_figure(np.diag([1.0, 2.0, 0.0]))


@pytest.mark.parametrize("query", ["euler-lagrange equations for a double pendulum", "poisson bracket of angular momentum", "inertia tensor of a cuboid", "normal modes of coupled oscillators",
                                   "noether theorem cyclic coordinate", "lagrange multiplier constraint force of a pendulum", "heavy symmetric top precession"])
def test_requests_route_to_the_mechanics_mode(query):
    assert rt.route(query).mode == MECH


def test_the_mode_is_registered_and_old_routes_survive():
    from math_rep.modules.mode_registry import REGISTRY
    spec = next(s for s in REGISTRY.specs if s.label == MECH)
    assert MECH in MODE_LABELS and spec.group == "Science" and not spec.needs_client
    assert rt.route("jones matrix of a quarter-wave plate").mode == "🔭 Optics: transfer matrices"
    assert rt.route("band structure of graphene").mode == "🌐 Band structure & topology"


def open_mode() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    at.session_state["app_mode"] = MECH
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def errors(at: AppTest) -> list[str]:
    return [e.value for e in at.error if "LM Studio" not in e.value]


def test_the_page_renders_and_every_lagrangian_preset_works():
    at = open_mode()
    assert not errors(at) and len([m for m in at.success if "checks passed" in m.value]) >= 4
    for key in ("pendulum", "polar_central", "double_pendulum", "coupled", "gravity", "free2d", "central"):
        at.selectbox(key="me_sys").set_value(key).run()
        assert not at.exception, key
        assert not [e for e in errors(at) if "read the failures" in e], key


def test_a_custom_lagrangian_and_its_errors():
    at = open_mode()
    at.selectbox(key="me_sys").set_value("custom Lagrangian").run()
    assert not at.exception and not [e for e in errors(at) if "read the failures" in e]
    at.text_input(key="me_ltext").set_value("m*xdot^2/2 - nonsense(x)").run()
    assert not at.exception and errors(at)
    at.text_input(key="me_ltext").set_value("m*xdot^2/2 - k*x^2/2 - a*x^4").run()
    assert not at.exception and not errors(at)


def test_poisson_and_canonical_panels():
    at = open_mode()
    for which in ("Angular momentum algebra", "Canonical transformations", "Poisson algebra of functions"):
        at.radio(key="me_pb_which").set_value(which).run()
        assert not at.exception and not [e for e in errors(at) if "read the failures" in e], which
    at.radio(key="me_pb_which").set_value("Canonical transformations").run()
    at.selectbox(key="me_can_ex").set_value("Not canonical: Q = x p, P = x").run()
    assert not at.exception and any("NOT a canonical" in e for e in errors(at))


def test_normal_mode_sources_and_rigid_body_topics_and_constraints():
    at = open_mode()
    at.radio(key="me_md_src").set_value("Chain of N masses").run()
    assert not at.exception and not errors(at)
    at.radio(key="me_md_src").set_value("Lagrangian").run()
    assert not at.exception
    for which in ("Free rotation (Euler's equations)", "Stability of rotation", "Heavy symmetric top", "Inertia tensors"):
        at.radio(key="me_rb_which").set_value(which).run()
        assert not at.exception and not [e for e in errors(at) if "read the failures" in e], which
    for name in mcn.CONSTRAINT_PRESETS:
        at.selectbox(key="me_cn_ex").set_value(name).run()
        assert not at.exception and not errors(at), name
    at.selectbox(key="me_cn_ex").set_value("Custom").run()
    at.text_input(key="me_cn_z0").set_value("0.6, -0.8, 1.0, 0.0").run()
    assert not at.exception and any("tangent" in e for e in errors(at))
