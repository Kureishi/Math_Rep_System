"""The Research tools page driven through AppTest: every tab renders, the buttons run their tools, and bad input is reported rather than raised."""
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
RS = "🔬 Research tools"


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(history_module, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(chains_module, "DB_PATH", tmp_path / "chains.db")
    monkeypatch.setattr(templates_module, "DB_PATH", tmp_path / "templates.db")
    monkeypatch.setattr(profiles_module, "DB_PATH", tmp_path / "profiles.db")


def open_page() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    at.session_state["app_mode"] = RS
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def errors(at: AppTest) -> list[str]:
    return [e.value for e in at.error if "LM Studio" not in e.value]


def test_registered_and_routed():
    pages = {s.label: (s.module, s.function) for s in REGISTRY.specs}
    assert pages[RS] == ("ui.research", "render_research_tab") and RS in MODE_LABELS
    for q, mode in (("sobol sensitivity indices for my model", RS), ("lomb-scargle periodogram of unevenly sampled data", RS), ("digitize a plot from an image", RS), ("simulation-based calibration of the sampler", RS)):
        assert rt.route(q).mode == mode, q


def test_page_renders_all_tabs_and_ingests_the_sample():
    at = open_page()
    assert len(at.tabs) == 7 and not errors(at)
    at.button(key="rs_d_sample").click().run()
    assert not at.exception and not errors(at)
    assert any("rows" in m.value for m in at.markdown)
    at.selectbox(key="rs_d_conv_col").set_value("pressure").run()
    at.text_input(key="rs_d_conv_unit").set_value("m").run()                         # a change of dimension is reported, not computed
    assert not at.exception and any("dimensions differ" in e.value for e in at.error)


def test_sensitivity_surrogate_and_backend_buttons():
    at = open_page()
    at.slider(key="rs_s_n").set_value(9).run()
    at.button(key="rs_btn_sens").click().run()
    assert not at.exception and not errors(at) and any("checks passed" in m.value for m in at.success)
    at.button(key="rs_btn_surr").click().run()                                         # default degree 10 with 600 runs (right for the Ishigami default)
    assert not at.exception and not errors(at)
    at.slider(key="rs_s_ntr").set_value(150).run()
    at.slider(key="rs_s_deg").set_value(8).run()
    at.button(key="rs_btn_surr").click().run()                                         # 165 coefficients cannot be fitted from 150 runs: said, not raised
    assert not at.exception and any("coefficients need at least" in e for e in errors(at))
    at.slider(key="rs_s_deg").set_value(6).run()
    at.selectbox(key="rs_s_pick").set_value("Your own").run()
    at.text_input(key="rs_s_expr").set_value("x1 + y").run()                         # y is not declared as an input
    assert not at.exception and errors(at)
    at.button(key="rs_btn_bk").click().run()
    assert not at.exception


def test_spectral_digitizer_and_claims_tabs():
    at = open_page()
    at.radio(key="rs_sp_src").set_value("Test signal").run()
    at.selectbox(key="rs_sp_method").set_value("Welch").run()
    assert not at.exception and not errors(at)
    at.checkbox(key="rs_sp_uneven").set_value(True).run()
    assert not at.exception and not errors(at)
    at.button(key="rs_btn_sp_suite").click().run()
    assert not at.exception and not errors(at)
    at.button(key="rs_g_synth").click().run()
    assert not at.exception and not errors(at)
    at.button(key="rs_btn_dig_test").click().run()
    assert not at.exception and not errors(at)
    assert any(m.label == "points extracted" for m in at.metric)
    # claims: the default pendulum claim is 2.84 s against a computed 2.8375 s at 1% tolerance, so it is consistent
    assert any("Consistent" in s.value for s in at.success)
    at.text_input(key="rs_c_unit").set_value("m").run()
    assert not at.exception and any("Dimensionally impossible" in e.value for e in at.error)
    at.text_input(key="rs_c_unit").set_value("s").run()
    at.selectbox(key="rs_c_kind").set_value("A scaling law  y ∝ xᵖ").run()
    assert not at.exception and not errors(at)
    at.button(key="rs_btn_claim_ver").click().run()
    assert not at.exception and not errors(at)


def test_bayesian_verification_runs_with_small_sizes():
    at = open_page()
    at.slider(key="rs_b_n").set_value(20).run()
    at.slider(key="rs_b_rep").set_value(20).run()
    at.slider(key="rs_b_steps").set_value(600).run()
    at.button(key="rs_btn_bayes").click().run()
    assert not at.exception and not errors(at)
    assert any("test groups passed" in m.value for m in list(at.success) + list(at.error))
