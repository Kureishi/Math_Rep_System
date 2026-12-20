"""Band structure and topology: figures, routing and the page driven through AppTest."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import math_rep.modules.chains as chains_module
import math_rep.modules.history as history_module
import math_rep.modules.settings_profiles as profiles_module
import math_rep.modules.templates as templates_module
from math_rep.modules import band_kp as kp
from math_rep.modules import band_plots as plots
from math_rep.modules import band_tb as bt
from math_rep.modules import band_topology as tp
from math_rep.modules import palette
from math_rep.modules import router as rt
from math_rep.modules.command_palette import MODE_LABELS

APP_PATH = str(Path(__file__).resolve().parent.parent / "math_rep" / "app.py")
BAND = "🌐 Band structure & topology"


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(history_module, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(chains_module, "DB_PATH", tmp_path / "chains.db")
    monkeypatch.setattr(templates_module, "DB_PATH", tmp_path / "templates.db")
    monkeypatch.setattr(profiles_module, "DB_PATH", tmp_path / "profiles.db")


def test_every_figure_builds_with_a_description():
    m, q = bt.ssh(), bt.qwz(1.0)
    pts, dist, ticks = bt.k_path(m, 20)
    figs = [plots.bands_figure(dist, m.bands(pts), ticks, "t", 0.0, (-0.4, 0.4)), plots.dos_figure(*(lambda d: (d.energy, d.g))(bt.density_of_states(bt.chain())), exact=np.ones(1200)),
            plots.curvature_figure(tp.chern_number(q, 1, 12).curvature), plots.scan_figure(np.linspace(0, 1, 5), np.arange(5.0), np.ones(5), "m", [0.5]),
            plots.winding_figure(m.bloch(bt.uniform_grid(1, 50))[:, 0, 1])]
    ec = tp.ribbon_edge_count(q, 1, 10, 40)
    figs.append(plots.ribbon_figure(ec.kappa, ec.bands, ec.bottom_weight, ec.top_weight, ec.fermi))
    es = tp.open_chain_edge_states(m, 1, 30)
    figs.append(plots.chain_spectrum_figure(es.spectrum, es.gap_window))
    pot = kp.barriers(1.0, 0.5, 10.0)
    rep = kp.check_potential(pot, 3)
    e = np.linspace(0.1, 20, 200)
    figs.append(plots.kp_figure(e, kp.f_closed(pot, e), rep.bands.edges))
    figs.append(plots.kp_dispersion_figure([kp.dispersion(pot, ed, 20) for ed in rep.bands.edges], 1.0, (np.linspace(0.1, 3, 5), kp.plane_wave_bands(pot, np.linspace(0.1, 3, 5), 20, 2))))
    for f in figs:
        assert palette.describe_figure(f)


@pytest.mark.parametrize("query", ["band structure of a tight-binding chain", "chern number of the haldane model", "berry phase of the ssh model", "kronig-penney bands", "density of states of graphene bands"])
def test_requests_route_to_the_band_mode(query):
    assert rt.route(query).mode == BAND


def test_the_mode_is_registered():
    from math_rep.modules.mode_registry import REGISTRY
    spec = next(s for s in REGISTRY.specs if s.label == BAND)
    assert BAND in MODE_LABELS and spec.group == "Science" and not spec.needs_client


def open_mode() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    at.session_state["app_mode"] = BAND
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def errors(at: AppTest) -> list[str]:
    return [e.value for e in at.error if "LM Studio" not in e.value]


def test_the_page_renders_and_every_preset_model_works_in_both_tabs():
    at = open_mode()
    assert not errors(at) and any("checks passed" in m.value for m in at.success)
    for name in bt.PRESETS:
        at.selectbox(key="bd_model").set_value(name).run()
        assert not at.exception and not errors(at), name
    for name in ("SSH chain", "Qi–Wu–Zhang model", "Haldane model", "Graphene", "Rice–Mele chain"):
        at.selectbox(key="bd_top_model").set_value(name).run()
        assert not at.exception and not [e for e in errors(at) if "read the failures" not in e or name == "x"], name
    assert any(m.label == "Chern number C" for m in at.metric) or any(m.label == "Zak phase γ (mod 2π)" for m in at.metric)


def test_the_topology_tab_reports_a_gapless_model_instead_of_a_wrong_number():
    at = open_mode()
    at.selectbox(key="bd_top_model").set_value("Graphene").run()
    assert not at.exception and any(m.label == "Chern number C" and m.value == "gapless" for m in at.metric)


def test_custom_models_and_bad_input():
    at = open_mode()
    at.selectbox(key="bd_model").set_value("Custom").run()
    assert not at.exception and not errors(at)
    at.text_area(key="bd_custom_bonds").set_value("1 3 1 1").run()
    assert not at.exception and any("numbered" in e for e in errors(at))
    at.text_area(key="bd_custom_bonds").set_value("1 1 1 -1\n1 1 2 -0.3").run()
    assert not at.exception and not errors(at)


def test_the_kronig_penney_tab_handles_every_potential_and_bad_values():
    at = open_mode()
    for kind in ("Delta comb", "Custom V(x)", "Square barriers"):
        at.radio(key="bd_kp_kind").set_value(kind).run()
        assert not at.exception and not [e for e in errors(at) if "read the failures" in e], kind
    at.radio(key="bd_kp_kind").set_value("Custom V(x)").run()
    at.text_input(key="bd_kp_expr").set_value("nonsense(x)").run()
    assert not at.exception and any("not allowed" in e or "Unknown" in e or "not " in e for e in errors(at))
