"""The Special relativity, General relativity and Thermodynamics pages driven through AppTest, plus routing and registration."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import math_rep.modules.chains as chains_module
import math_rep.modules.history as history_module
import math_rep.modules.settings_profiles as profiles_module
import math_rep.modules.templates as templates_module
from math_rep.modules import router as rt
from math_rep.modules.command_palette import MODE_LABELS
from math_rep.modules.mode_registry import REGISTRY

APP_PATH = str(Path(__file__).resolve().parent.parent / "math_rep" / "app.py")
SR, GR, TH = "🚀 Special relativity & scattering", "🌌 General relativity", "🌡️ Thermodynamics"


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(history_module, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(chains_module, "DB_PATH", tmp_path / "chains.db")
    monkeypatch.setattr(templates_module, "DB_PATH", tmp_path / "templates.db")
    monkeypatch.setattr(profiles_module, "DB_PATH", tmp_path / "profiles.db")


def open_mode(label: str) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    at.session_state["app_mode"] = label
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def errors(at: AppTest) -> list[str]:
    return [e.value for e in at.error if "LM Studio" not in e.value]


def test_the_three_modes_have_their_own_pages():
    pages = {s.label: (s.module, s.function) for s in REGISTRY.specs}
    assert pages[GR] == ("ui.relativity", "render_relativity_tab")
    assert pages[SR] == ("ui.special_relativity", "render_special_relativity_tab")
    assert pages[TH] == ("ui.thermo", "render_thermo_tab")
    assert all(label in MODE_LABELS for label in (SR, GR, TH))
    import importlib

    from math_rep.modules.mode_spec import import_path
    for mod, fn in (pages[GR], pages[SR], pages[TH]):
        assert callable(getattr(importlib.import_module(import_path(mod)), fn))


@pytest.mark.parametrize("query,mode", [("lorentz boost of a four-vector", SR), ("threshold energy for pair production", SR), ("born approximation phase shift", SR),
                                        ("geodesic around a kerr black hole", GR), ("carnot cycle efficiency", TH), ("derive the maxwell relations for a fluid", TH), ("van der waals critical point", TH),
                                        ("entropy production in joule expansion", TH)])
def test_requests_route_to_the_right_mode(query, mode):
    assert rt.route(query).mode == mode


def test_general_relativity_page_renders_and_computes():
    at = open_mode(GR)
    assert not errors(at)
    at.button(key="gr_cv_run").click().run()
    assert not at.exception and not errors(at) and any("checks passed" in m.value for m in at.success)
    at.button(key="gr_tf_run").click().run()
    assert not at.exception and not errors(at)
    at.radio(key="gr_gd_mode").set_value("Light ray (Schwarzschild: impact parameter)").run()
    at.button(key="gr_gd_run_l").click().run()
    assert not at.exception and not errors(at) and any(m.label == "exact (from r₀ = 400 M)" for m in at.metric)


def test_special_relativity_page_works_in_every_tab_and_reports_bad_input():
    at = open_mode(SR)
    assert not errors(at) and any("checks passed" in m.value for m in at.success)
    at.text_input(key="rl_b1").set_value("1.2, 0, 0").run()
    assert not at.exception and any("below the speed of light" in e for e in errors(at))
    at.text_input(key="rl_b1").set_value("0.6, 0, 0").run()
    at.radio(key="rl_k_which").set_value("Two-body decay").run()
    assert not at.exception and not errors(at)
    at.radio(key="rl_s_which").set_value("Partial waves").run()
    assert not at.exception and not errors(at)


def test_thermodynamics_page_every_tab_and_input_error():
    at = open_mode(TH)
    assert not errors(at) and any("checks passed" in m.value for m in at.success)
    for kind in ("Carnot", "Otto", "Diesel", "Brayton", "Stirling"):
        at.selectbox(key="th_cy_kind").set_value(kind).run()
        assert not at.exception and not errors(at), kind
    for which in ("Free (Joule) expansion", "Heat conduction", "Mixing and the Gibbs paradox", "Endoreversible engine (Curzon–Ahlborn)"):
        at.radio(key="th_ep_which").set_value(which).run()
        assert not at.exception and not errors(at), which
    at.selectbox(key="th_fluid").set_value("Typed F(T, V, N)").run()
    at.text_input(key="th_typed").set_value("-N*T*log(V/q)").run()
    assert not at.exception and errors(at)
    at.selectbox(key="th_eos_kind").set_value("Dieterici").run()
    assert not at.exception


def test_fluids_page_every_tab_and_input_error():
    at = open_mode("💧 Fluids")
    assert not errors(at) and any("checks passed" in m.value for m in at.success)
    for which in ("Pipe (Hagen–Poiseuille)", "Taylor–Couette", "Stokes' first problem (started plate)", "Stokes' second problem (oscillating plate)"):
        at.selectbox(key="fl_v_which").set_value(which).run()
        assert not at.exception and not errors(at), which
    at.slider(key="fl_b_beta").set_value(1.0).run()
    assert not at.exception and not errors(at)
    for which in ("Build your own (superposition)", "Source in a stream (Rankine half-body)"):
        at.radio(key="fl_p_which").set_value(which).run()
        assert not at.exception and not errors(at), which
    for which in ("KdV: one soliton", "Water-wave soliton", "Hydraulic jump", "Dam break"):
        at.radio(key="fl_w_which").set_value(which).run()
        assert not at.exception and not errors(at), which
    at.selectbox(key="fl_d_pick").set_value("Your own").run()
    at.text_area(key="fl_d_text").set_value("a: furlong\nb: m").run()
    assert not at.exception and errors(at)


def test_fluids_mode_is_registered_and_routed():
    pages = {s.label: (s.module, s.function) for s in REGISTRY.specs}
    assert pages["💧 Fluids"] == ("ui.fluids", "render_fluids_tab") and "💧 Fluids" in MODE_LABELS
    for q in ("laminar boundary layer thickness", "flow past a cylinder with circulation", "kdv soliton collision", "hydraulic jump and dam break"):
        assert rt.route(q).mode == "💧 Fluids", q
