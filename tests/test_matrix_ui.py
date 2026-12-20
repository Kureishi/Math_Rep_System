"""Matrix workbench: the page, driven through Streamlit's AppTest (the real app.py in-process).

What is covered: the page renders; typing into the cell grid reaches the matrix; resizing never loses typed entries; paste, upload
formats and the named matrices fill a matrix; operations run and show their checks; an out-of-date result is flagged; bad input is
explained rather than raised; parameters and calculus; the expression and 3-way array tabs; templates; and the hand-offs in both
directions (to Tensor calculus and Circuits & control, and an incoming system from the solver)."""
from pathlib import Path

import pytest
import sympy as sp
from streamlit.testing.v1 import AppTest

import math_rep.modules.chains as chains_module
import math_rep.modules.history as history_module
import math_rep.modules.settings_profiles as profiles_module
import math_rep.modules.templates as templates_module
from math_rep.modules import matrix_links as ml
from math_rep.modules.command_palette import MODE_LABELS

APP_PATH = str(Path(__file__).resolve().parent.parent / "math_rep" / "app.py")
LABEL = "🔢 Matrix workbench"
TIMEOUT = 240


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(history_module, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(chains_module, "DB_PATH", tmp_path / "chains.db")
    monkeypatch.setattr(templates_module, "DB_PATH", tmp_path / "templates.db")
    monkeypatch.setattr(profiles_module, "DB_PATH", tmp_path / "profiles.db")


def open_workbench() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    at.session_state["app_mode"] = LABEL
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def pick(at: AppTest, category: str, op: str, **widgets) -> None:
    at.selectbox(key="mx_cat").set_value(category).run()
    at.selectbox(key="mx_op").set_value(op).run()
    for key, value in widgets.items():
        (at.selectbox(key=key) if key.startswith(("mx_pick", "mx_p_")) and any(s.key == key for s in at.selectbox) else at.text_input(key=key)).set_value(value)
    at.run()


def run(at: AppTest) -> AppTest:
    at.button(key="mx_run").click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def verdicts(at: AppTest) -> list[str]:
    return [m.value for m in at.success if "checks passed" in m.value]


def errors(at: AppTest) -> list[str]:
    return [e.value for e in at.error if "LM Studio" not in e.value]


def test_the_workbench_is_registered_in_the_mode_list():
    assert LABEL in MODE_LABELS


def test_the_page_renders_with_a_bracket_grid_and_the_default_matrices():
    at = open_workbench()
    assert list(at.session_state["mx_matrices"]) == ["A", "B", "b"]
    assert [at.text_input(key=f"mx_cell_A_0_{i}_{j}").value for i in range(2) for j in range(2)] == ["2", "1", "1", "3"]
    assert any("st-key-mx_bracket" in m.value or "mx_bracket_" in m.value for m in at.markdown)         # the bracket CSS is on the page
    assert any("A is 2 × 2, exact" in c.value for c in at.caption)


def test_typing_into_a_cell_reaches_the_matrix_and_changes_the_result_and_flags_the_old_one():
    at = open_workbench()
    pick(at, "Basics", "determinant")
    run(at)
    assert verdicts(at) and any("-5" in l.value or "5" in l.value for l in at.latex)
    first = [l.value for l in at.latex if "det" in l.value][0]
    at.text_input(key="mx_cell_A_0_0_0").set_value("5").run()
    assert at.session_state["mx_matrices"]["A"][0][0] == "5"
    assert any("have changed since this result" in w.value for w in at.warning)
    run(at)
    assert not any("have changed since this result" in w.value for w in at.warning)
    assert [l.value for l in at.latex if "det" in l.value][0] != first


def test_shrinking_and_regrowing_a_matrix_keeps_what_was_typed():
    at = open_workbench()
    at.text_input(key="mx_cell_A_0_1_1").set_value("42").run()
    at.number_input(key="mx_rows_A").set_value(1).run()
    at.number_input(key="mx_cols_A").set_value(1).run()
    assert at.session_state["mx_dims"]["A"] == (1, 1)
    at.number_input(key="mx_rows_A").set_value(2).run()
    at.number_input(key="mx_cols_A").set_value(2).run()
    assert at.text_input(key="mx_cell_A_0_1_1").value == "42"


def test_a_matrix_larger_than_the_bracket_grid_switches_to_the_spreadsheet_editor():
    at = open_workbench()
    at.number_input(key="mx_rows_A").set_value(9).run()
    at.number_input(key="mx_cols_A").set_value(9).run()
    assert not at.exception and at.session_state["mx_dims"]["A"] == (9, 9)
    assert any("too large for the bracket grid" in c.value for c in at.caption)


def test_paste_fills_a_matrix_and_a_ragged_paste_is_explained():
    at = open_workbench()
    at.text_area(key="mx_paste_A").set_value("[1 2 3; 4 5 6]").run()
    at.button(key="mx_paste_go_A").click().run()
    assert at.session_state["mx_matrices"]["A"] == [["1", "2", "3"], ["4", "5", "6"]] and at.session_state["mx_dims"]["A"] == (2, 3)
    at.text_area(key="mx_paste_A").set_value("1 2\n3").run()
    at.button(key="mx_paste_go_A").click().run()
    assert any("Row 2 has 1" in e for e in errors(at)) and at.session_state["mx_dims"]["A"] == (2, 3)


def test_a_named_matrix_fills_the_selected_one():
    at = open_workbench()
    at.selectbox(key="mx_lib_key").set_value("hilbert").run()
    at.button(key="mx_lib_go").click().run()
    assert at.session_state["mx_dims"]["A"] == (4, 4) and at.session_state["mx_matrices"]["A"][1][2] == "1/4"
    assert not at.exception


def test_adding_a_matrix_validates_the_name_and_deleting_keeps_at_least_one():
    at = open_workbench()
    at.text_input(key="mx_new_name").set_value("Id").run()
    at.button(key="mx_add").click().run()
    assert any("reserved" in e for e in errors(at))
    at.text_input(key="mx_new_name").set_value("Q").run()
    at.button(key="mx_add").click().run()
    assert "Q" in at.session_state["mx_matrices"] and at.radio(key="mx_select").value == "Q"
    at.button(key="mx_del_Q").click().run()
    assert "Q" not in at.session_state["mx_matrices"]


def test_every_category_opens_and_runs_its_first_operation():
    at = open_workbench()
    for category in ["Basics", "Linear systems", "Eigen & decompositions", "Matrix functions & applications", "Linear differential equations"]:
        at.selectbox(key="mx_cat").set_value(category).run()
        run(at)
        assert not errors(at) or category == "Calculus with matrices", (category, errors(at))
        assert verdicts(at), category


def test_the_second_matrix_defaults_to_the_column_for_a_linear_system():
    at = open_workbench()
    pick(at, "Linear systems", "solve")
    assert at.selectbox(key="mx_pick_b_solve").value == "b"
    run(at)
    assert verdicts(at) and any("x" in l.value for l in at.latex)


def test_a_failing_operation_is_an_explanation_not_an_exception():
    at = open_workbench()
    pick(at, "Basics", "add")
    at.selectbox(key="mx_pick_b_add").set_value("b").run()
    run(at)
    assert any("same size" in e for e in errors(at)) and not verdicts(at)


def test_unreadable_cells_are_reported_by_position():
    at = open_workbench()
    at.text_input(key="mx_cell_A_0_0_1").set_value("2+").run()
    assert any("Entry (1, 2)" in e for e in errors(at))
    pick(at, "Basics", "determinant")
    run(at)
    assert any("Entry (1, 2)" in e for e in errors(at)) and not at.exception


def test_parameters_make_a_symbolic_matrix_and_numeric_operations_ask_for_values():
    at = open_workbench()
    at.text_input(key="mx_params").set_value("a").run()
    at.text_input(key="mx_cell_A_0_0_0").set_value("a").run()
    pick(at, "Basics", "determinant")
    run(at)
    assert verdicts(at) and any("a" in l.value for l in at.latex)
    pick(at, "Basics", "norms")
    run(at)
    assert any("needs numbers" in e for e in errors(at))
    at.checkbox(key="mx_subst").set_value(True).run()
    run(at)
    assert not errors(at) and verdicts(at)


def test_a_jacobian_with_declared_variables_and_keeping_the_result_as_a_new_matrix():
    at = open_workbench()
    at.text_input(key="mx_params").set_value("x, y").run()
    at.radio(key="mx_select").set_value("b").run()
    at.text_input(key="mx_cell_b_0_0_0").set_value("x**2*y").run()
    at.text_input(key="mx_cell_b_0_1_0").set_value("5*x+sin(y)").run()
    at.selectbox(key="mx_cat").set_value("Calculus with matrices").run()
    at.selectbox(key="mx_op").set_value("jacobian").run()
    at.selectbox(key="mx_pick_a_jacobian").set_value("b").run()
    run(at)
    assert verdicts(at)
    at.button(key="mxr_use").click().run()
    assert "C" in at.session_state["mx_matrices"] and at.session_state["mx_dims"]["C"] == (2, 2)
    assert at.session_state["mx_matrices"]["C"][0][0] == "2*x*y"


def test_the_row_reduction_result_has_working_and_an_animation_tab():
    at = open_workbench()
    pick(at, "Basics", "rref")
    run(at)
    assert any("Show the working" in e.label for e in at.expander)
    assert any("Row reduction animated" in t.label for t in at.tabs)


def test_the_expression_tab_evaluates_and_explains():
    at = open_workbench()
    at.button(key="mx_expr_go").click().run()
    assert not at.exception and verdicts(at)
    at.text_input(key="mx_expr").set_value("A*B + 7").run()
    assert any("expression has changed" in w.value for w in at.warning)
    at.button(key="mx_expr_go").click().run()
    assert any("adds a number to a matrix" in e for e in errors(at))
    at.text_input(key="mx_expr").set_value("__import__('os').getcwd()").run()
    at.button(key="mx_expr_go").click().run()
    assert errors(at) and not at.exception


def test_the_three_way_array_tab_edits_runs_and_reuses_results():
    at = open_workbench()
    assert at.session_state["mx_adims"] == (2, 3, 2)
    at.number_input(key="mx_adepth").set_value(3).run()
    assert at.session_state["mx_adims"] == (2, 3, 3) and not at.exception
    at.selectbox(key="mx_aop").set_value("hosvd").run()
    at.button(key="mx_arun").click().run()
    assert not at.exception and verdicts(at)
    at.selectbox(key="mx_aop").set_value("slice_op").run()
    at.button(key="mx_arun").click().run()
    assert any("square slices" in e for e in errors(at))
    at.selectbox(key="mx_alib_kind").set_value("rank1").run()
    at.button(key="mx_alib_go").click().run()
    assert at.session_state["mx_adims"][2] == 3 and not at.exception


def test_pasting_slices_defines_the_array():
    at = open_workbench()
    at.text_area(key="mx_apaste").set_value("1 2\n3 4\n\n5 6\n7 8").run()
    at.button(key="mx_apaste_go").click().run()
    assert at.session_state["mx_adims"] == (2, 2, 2) and at.session_state["mx_array"][1] == [["5", "6"], ["7", "8"]]


def test_a_template_saves_and_restores_the_matrices():
    at = open_workbench()
    at.text_input(key="mx_cell_A_0_0_0").set_value("9").run()
    at.text_input(key="matrix_workbench_template_name").set_value("nine").run()
    at.button(key="matrix_workbench_template_save").click().run()
    assert not at.exception
    at.text_input(key="mx_cell_A_0_0_0").set_value("1").run()
    at.button(key="matrix_workbench_template_load").click().run()
    assert at.session_state["mx_matrices"]["A"][0][0] == "9" and at.text_input(key=f"mx_cell_A_{at.session_state['mx_ver']['A']}_0_0").value == "9"


def _save_template(at: AppTest, name: str) -> None:
    at.text_input(key="matrix_workbench_template_name").set_value(name).run()
    at.button(key="matrix_workbench_template_save").click().run()
    at.run()                                    # the choice list is built before the save runs, so it shows the new name one run later
    assert not at.exception


def _saved_names() -> set[str]:
    return {t.name for t in templates_module.list_templates("matrix_workbench")}


def test_a_saved_template_is_deleted_only_after_confirming():
    at = open_workbench()
    _save_template(at, "one")
    _save_template(at, "two")
    assert _saved_names() == {"one", "two"}
    at.button(key="matrix_workbench_template_delete").click().run()
    assert any("cannot be undone" in w.value for w in at.warning) and _saved_names() == {"one", "two"}, "asks first, deletes nothing yet"
    at.button(key="matrix_workbench_template_delete_yes").click().run()
    assert not at.exception and len(_saved_names()) == 1
    assert not any("cannot be undone" in w.value for w in at.warning)
    left = at.selectbox(key="matrix_workbench_template_choice").value
    assert left is not None and left.split(" (")[0] in _saved_names(), "the list now offers only what is left"


def test_cancelling_or_choosing_another_template_keeps_the_pending_delete_from_firing():
    at = open_workbench()
    _save_template(at, "one")
    _save_template(at, "two")
    at.button(key="matrix_workbench_template_delete").click().run()
    at.button(key="matrix_workbench_template_delete_no").click().run()
    assert _saved_names() == {"one", "two"} and not any("cannot be undone" in w.value for w in at.warning)
    at.button(key="matrix_workbench_template_delete").click().run()
    other = [o for o in at.selectbox(key="matrix_workbench_template_choice").options if o != at.selectbox(key="matrix_workbench_template_choice").value][0]
    at.selectbox(key="matrix_workbench_template_choice").set_value(other).run()
    assert not any("cannot be undone" in w.value for w in at.warning) and _saved_names() == {"one", "two"}


# ------------------------------------------------------------------------------------------ hand-offs

def eigen_result() -> AppTest:
    at = open_workbench()
    pick(at, "Eigen & decompositions", "eigen")
    return run(at)


def test_a_symmetric_matrix_opens_in_tensor_calculus_as_a_metric():
    at = eigen_result()
    at.button(key="ns_mxr_metric").click().run()
    assert at.session_state["app_mode"] == "🧮 Tensor calculus" and at.session_state["tensor_coords"] == "x1, x2" and at.session_state["metric_0_1"] == "1"
    assert not at.exception


def test_the_characteristic_polynomial_opens_in_the_circuits_lab_as_a_plant():
    at = eigen_result()
    at.button(key="ns_mxr_plant").click().run()
    assert at.session_state["app_mode"] == "🔌 Circuits & control lab" and at.session_state["ck_p_den"] == "1 -5 5" and not at.exception


def test_a_system_from_the_solver_opens_in_the_workbench_ready_to_solve():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    a, b = sp.Matrix([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]), sp.Matrix([8, -11, -3])
    (step,) = ml.for_linear_system(a, b)
    at.session_state["_pending_mode"] = step.mode
    at.session_state["_pending_prefill"] = step.prefill
    at.run()
    assert not at.exception and at.session_state["app_mode"] == LABEL
    assert at.session_state["mx_matrices"]["A"][0] == ["2", "1", "-1"] and at.session_state["mx_op"] == "solve" and at.session_state["mx_cat"] == "Linear systems"
    assert at.selectbox(key="mx_op").value == "solve"
    run(at)
    assert verdicts(at) and any("2" in l.value and "3" in l.value for l in at.latex)


def test_an_incoming_payload_with_a_bad_matrix_does_not_crash_the_page():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    at.session_state["_pending_mode"] = LABEL
    at.session_state["_pending_prefill"] = {ml.INCOMING_KEY: {"matrices": {"A": [[]]}, "select": "A"}}
    at.run()
    assert not at.exception


def test_per_matrix_widgets_keep_their_value_when_another_matrix_is_chosen():
    """Rows, Columns, the cells and the paste box exist once per matrix, so picking another matrix stops drawing them.

    Streamlit then drops their values, and re-seeding them from session_state is not enough in a real browser: the re-created
    widget is drawn at its default (Rows 1, Columns 1, blank cells) and the next run saves those defaults over the matrix, so
    A -> B -> A emptied A and repeating it shrank it. AppTest cannot see this (it passes with or without the fix), so the guard is
    on the source: every widget whose key names the matrix must say persist_state=\"session\".
    """
    import ast

    source = (Path(__file__).resolve().parent.parent / "math_rep" / "ui" / "matrix_inputs.py").read_text(encoding="utf-8")
    checked = 0
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("number_input", "text_input", "text_area")):
            continue
        key = next((kw.value for kw in node.keywords if kw.arg == "key"), None)
        key_text = ast.unparse(key) if key is not None else ""
        # the cell widgets take their key from a local variable built as f"mx_cell_{name}_..."
        if not (any(p in key_text for p in ("mx_rows_", "mx_cols_", "mx_paste_")) or key_text == "key"):
            continue
        checked += 1
        persist = next((kw.value for kw in node.keywords if kw.arg == "persist_state"), None)
        assert isinstance(persist, ast.Constant) and persist.value == "session", f"{key_text} must pass persist_state=\"session\""
    assert checked == 4, f"expected the 4 per-matrix widgets (rows, columns, cell, paste box), found {checked}"
