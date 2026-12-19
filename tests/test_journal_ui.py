"""The Research journal's concept list: each saved problem can be read (its whole solution as Markdown) or opened in the solver like the History list does."""
import json

import pytest

from modules import history
from modules.equation_engine import build_model
from modules.solve_compare import deterministic_report
from tests.conftest import KINEMATICS_TWO_TARGET_JSON
from tests.test_ui_smoke import _app
from ui import journal

MODE = "📔 Research journal"
CAR = "A car accelerates from 8 m/s to 20 m/s in 6 seconds. How far does it travel?"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "history.db")
    model = build_model(json.loads(KINEMATICS_TWO_TARGET_JSON))
    history.save(CAR, model, deterministic_report(model), {}, [])


def _journal_page():
    at = _app()
    at.run(timeout=120)
    at.session_state["app_mode"] = MODE
    at.run(timeout=120)
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def test_every_listed_problem_has_a_read_and_an_open_button():
    at = _journal_page()
    keys = [b.key for b in at.button if b.key]
    assert any(k.startswith("journal_read_") for k in keys) and any(k.startswith("journal_open_") for k in keys)


def test_open_loads_the_problem_into_the_solver_like_history_does():
    at = _journal_page()
    next(b for b in at.button if b.key and b.key.startswith("journal_open_")).click()
    at.run(timeout=120)
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert at.session_state["problem_text"] == CAR and at.session_state["report"] is not None
    assert at.session_state["app_mode"] == "📝 Word problem solver"


def test_the_solution_markdown_has_the_problem_and_the_working():
    entry_id = history.all_ids()[0]
    md = journal._solution_markdown(entry_id)
    assert md is not None and CAR in md and "$$" in md          # the problem statement and the equations as LaTeX
    assert journal._solution_markdown(10 ** 6) is None          # an entry that is gone reads as None, not as an error
