"""Matrix workbench: getting a matrix in and out (modules/matrix_core.py) and the row-reduction recorder (modules/matrix_steps.py)."""
import numpy as np
import pytest
import sympy as sp

from math_rep.modules import matrix_core as mc
from math_rep.modules import matrix_steps as steps

M = sp.Matrix


# ------------------------------------------------------------------------------------------ cells and grids

def test_decimals_are_read_as_the_exact_fractions_they_were_typed_as():
    m = mc.grid_to_matrix([["0.1", "0.25"], ["1/3", "-2.5"]])
    assert m == M([[sp.Rational(1, 10), sp.Rational(1, 4)], [sp.Rational(1, 3), sp.Rational(-5, 2)]]) and mc.is_exact(m)


def test_an_empty_cell_is_zero_and_constants_and_functions_are_understood():
    m = mc.grid_to_matrix([["", "pi"], ["sqrt(2)", "I"]])
    assert m[0, 0] == 0 and m[0, 1] == sp.pi and m[1, 0] == sp.sqrt(2) and m[1, 1] == sp.I


def test_parameters_must_be_declared_and_are_then_symbols():
    with pytest.raises(mc.MatrixInputError, match="Entry \\(1, 2\\)"):
        mc.grid_to_matrix([["1", "a"]])
    m = mc.grid_to_matrix([["1", "a"]], ["a"])
    assert mc.free_parameters(m) == [sp.Symbol("a")]


def test_the_error_names_the_cell_and_a_ragged_grid_is_refused():
    with pytest.raises(mc.MatrixInputError, match="Entry \\(2, 1\\)"):
        mc.grid_to_matrix([["1", "2"], ["2+", "3"]])
    with pytest.raises(mc.MatrixInputError, match="Row 2 has 1"):
        mc.grid_to_matrix([["1", "2"], ["3"]])
    with pytest.raises(mc.MatrixInputError):
        mc.grid_to_matrix([])


@pytest.mark.parametrize("bad", ["__import__('os')", "open('x')", "1;2", "a.b", "lambda: 1", "[1]"])
def test_cells_are_never_evaluated_as_python(bad):
    with pytest.raises(mc.MatrixInputError):
        mc.parse_cell(bad, [])


def test_parameter_names_are_validated():
    assert mc.parse_symbol_names("a, b  t") == ["a", "b", "t"]
    for bad in ("1a", "sin", "I", "a-b"):
        with pytest.raises(mc.MatrixInputError):
            mc.parse_symbol_names(bad)
    with pytest.raises(mc.MatrixInputError, match="At most 8"):
        mc.parse_symbol_names(",".join(f"p{i}" for i in range(9)))


def test_resizing_never_throws_away_what_was_typed_when_growing_back():
    cells = [["1", "2"], ["3", "4"]]
    grown = mc.resize_cells(cells, 3, 3)
    assert grown[0][:2] == ["1", "2"] and grown[2] == ["0", "0", "0"]
    assert mc.resize_cells(grown, 2, 2) == cells


def test_cells_round_trip_through_text():
    m = M([[sp.Rational(1, 3), sp.sqrt(2)], [sp.pi, sp.I]])
    assert mc.grid_to_matrix(mc.matrix_to_cells(m)) == m


# ------------------------------------------------------------------------------------------ paste formats

@pytest.mark.parametrize("text", ["[[1,2],[3,4]]", "[1 2; 3 4]", "[1, 2; 3, 4]", "((1,2),(3,4))", "1 2\n3 4", "1,2\n3,4", "1\t2\n3\t4", "\\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}", "1 & 2 \\\\ 3 & 4",
                                  "[[1, 2],\n [3, 4]]"])
def test_every_paste_format_reads_the_same_matrix(text):
    assert mc.parse_matrix_text(text) == [["1", "2"], ["3", "4"]]


def test_latex_fractions_and_roots_are_translated():
    rows = mc.parse_matrix_text("\\begin{pmatrix} \\frac{1}{2} & \\sqrt{2} \\\\ \\pi & 0 \\end{pmatrix}")
    m = mc.grid_to_matrix(rows)
    assert m == M([[sp.Rational(1, 2), sp.sqrt(2)], [sp.pi, 0]])


def test_expressions_with_commas_inside_brackets_are_not_split():
    rows = mc.parse_matrix_text("[[max_(1,2), 3], [4, 5]]".replace("max_", "f"))
    assert rows[0] == ["f(1,2)", "3"]


@pytest.mark.parametrize("text, match", [("", "Nothing to read"), ("1 2\n3", "Row 2 has 1"), ("   \n  ", "Nothing to read")])
def test_unreadable_paste_is_explained(text, match):
    with pytest.raises(mc.MatrixInputError, match=match):
        mc.parse_matrix_text(text)


def test_a_huge_paste_is_refused():
    with pytest.raises(mc.MatrixInputError, match="too long"):
        mc.parse_matrix_text("1 " * 20000)


def test_a_csv_header_row_is_skipped():
    rows = mc.parse_csv_bytes(b"x,y\n1,2\n3,4\n")
    assert rows == [["1", "2"], ["3", "4"]]
    assert mc.parse_csv_bytes("1;2\n3;4\n".encode("latin-1").replace(b";", b",")) == [["1", "2"], ["3", "4"]]


def test_a_three_way_array_pastes_as_blank_line_separated_slices_or_a_nested_list():
    assert mc.parse_array_text("1 2\n3 4\n\n5 6\n7 8") == [[["1", "2"], ["3", "4"]], [["5", "6"], ["7", "8"]]]
    assert mc.parse_array_text("1 2\n3 4\n---\n5 6\n7 8")[1] == [["5", "6"], ["7", "8"]]
    assert mc.parse_array_text("[[[1,2],[3,4]],[[5,6],[7,8]]]")[1][1] == ["7", "8"]
    with pytest.raises(mc.MatrixInputError):
        mc.parse_array_text("[[[1,2],[3,4]],")


def test_slices_must_match_in_shape_and_number():
    assert len(mc.stack_to_matrices([[["1", "2"]], [["3", "4"]]])) == 2
    with pytest.raises(mc.MatrixInputError, match="same number"):
        mc.stack_to_matrices([[["1", "2"]], [["3"]]])
    with pytest.raises(mc.MatrixInputError, match="At most"):
        mc.stack_to_matrices([[["1"]]] * (mc.MAX_DEPTH + 1))


def test_a_saved_matrix_round_trips_and_a_bad_one_is_refused():
    spec = mc.MatrixSpec("A", [["1", "a"], ["0", "2"]], ["a"])
    back = mc.MatrixSpec.from_json(spec.to_json())
    assert back == spec and back.matrix() == spec.matrix()
    with pytest.raises(mc.MatrixInputError):
        mc.MatrixSpec.from_json("{not json")


# ------------------------------------------------------------------------------------------ the library

@pytest.mark.parametrize("key", list(mc.LIBRARY))
def test_every_library_matrix_builds_with_its_defaults(key):
    m = mc.build_library(key)
    assert 1 <= m.rows <= mc.MAX_DIM and 1 <= m.cols <= mc.MAX_DIM


def test_library_matrices_have_the_properties_they_are_named_for():
    r = mc.build_library("rotation2", deg=30)
    assert r.T * r == sp.eye(2) and sp.simplify(r.det()) == 1 and r[0, 0] == sp.sqrt(3) / 2
    r3 = mc.build_library("rotation3", axis="x", deg=90)
    assert r3.T * r3 == sp.eye(3) and r3[2, 1] == 1
    h = mc.build_library("hilbert", n=3)
    assert h == h.T and h[1, 2] == sp.Rational(1, 4)
    lap = mc.build_library("cycle_laplacian", n=5)
    assert lap * sp.ones(5, 1) == sp.zeros(5, 1)
    mk = mc.build_library("ring_markov", n=4)
    assert mk * sp.ones(4, 1) == sp.ones(4, 1)
    p = mc.build_library("pauli", which="y")
    assert p * p == sp.eye(2) and p == p.H
    dft = mc.build_library("dft", n=4)
    assert (dft * dft.H).applyfunc(sp.simplify) == sp.eye(4)
    comp = mc.build_library("companion", coeffs="1, -6, 11, -6")
    assert sorted(comp.eigenvals()) == [1, 2, 3]
    v = mc.build_library("vandermonde", points="1, 2, 3")
    assert v.det() == 2
    pas = mc.build_library("pascal", n=4)
    assert pas[3, 3] == 20


def test_the_random_matrix_is_seeded_and_within_range():
    a = mc.build_library("random_int", rows=4, cols=3, low=-2, high=2, seed=7)
    b = mc.build_library("random_int", rows=4, cols=3, low=-2, high=2, seed=7)
    c = mc.build_library("random_int", rows=4, cols=3, low=-2, high=2, seed=8)
    assert a == b and a != c and a.shape == (4, 3) and all(-2 <= x <= 2 for x in a)
    with pytest.raises(mc.MatrixInputError):
        mc.build_library("random_int", low=3, high=1)


@pytest.mark.parametrize("key, kw", [("companion", {"coeffs": "0, 1, 2"}), ("companion", {"coeffs": "1, 2"}), ("vandermonde", {"points": "1"}), ("diagonal", {"entries": ""}),
                                     ("rotation2", {"deg": "abc"}), ("nonsense", {})])
def test_bad_library_parameters_are_explained(key, kw):
    with pytest.raises(mc.MatrixInputError):
        mc.build_library(key, **kw)


# ------------------------------------------------------------------------------------------ typesetting and numbers

def test_matrices_are_typeset_with_square_brackets_and_an_optional_bar():
    tex = mc.latex_matrix(M([[1, 2, 3], [4, 5, 6]]), split_after=2)
    assert tex.startswith(r"\left[") and tex.endswith(r"\right]") and "ccc" not in tex and "cc|c" in tex
    assert "(" not in mc.latex_matrix(M([[1]])).replace(r"\begin", "")


def test_floats_are_cut_to_readable_digits_and_whole_numbers_lose_their_point():
    tex = mc.latex_matrix(M([[sp.Float(0.5), sp.Float(2.0)], [sp.Float(1) / 3, sp.Float(1e-20)]]))
    assert "0.333333" in tex and " 2 " in tex.replace("&", " ") and "0.5" in tex


def test_to_numpy_refuses_unevaluated_parameters_and_infinities():
    with pytest.raises(mc.MatrixInputError, match="parameter"):
        mc.to_numpy(M([[sp.Symbol("a")]]))
    with pytest.raises(mc.MatrixInputError):
        mc.to_numpy(M([[sp.zoo]]))
    assert mc.to_numpy(M([[1, sp.I]])).dtype == complex and mc.to_numpy(M([[1, 2]])).dtype == float


def test_from_numpy_round_trips_real_and_complex():
    a = np.array([[1.5, -2.0], [0.25, 3.0]])
    assert np.allclose(mc.to_numpy(mc.from_numpy(a)), a)
    c = np.array([[1 + 2j, 0], [3j, 4]])
    assert np.allclose(mc.to_numpy(mc.from_numpy(c)), c)


def test_exactness_and_size_policy():
    assert mc.exact_feasible(M([[1, 2], [3, 4]]))
    assert not mc.exact_feasible(M([[0.5, 1], [1, 2]]).applyfunc(sp.Float))
    assert not mc.exact_feasible(sp.eye(mc.MAX_EXACT_DIM + 1))
    assert mc.same_matrix(M([[1, 2]]), M([[1, 2 + 1e-12]]).applyfunc(sp.Float))
    assert not mc.same_matrix(M([[1]]), M([[2]]))


def test_a_generic_point_avoids_small_integers():
    pt = mc.generic_point([sp.Symbol("a"), sp.Symbol("b")])
    assert all(v.q > 1 for v in pt.values()) and len(set(pt.values())) == 2


# ------------------------------------------------------------------------------------------ row reduction

def test_gauss_jordan_solves_the_textbook_system_and_matches_sympy():
    a = M([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
    t = steps.gauss_jordan(a.row_join(M([8, -11, -3])), n_pivot_cols=3, split_after=3)
    assert t.result == M([[1, 0, 0, 2], [0, 1, 0, 3], [0, 0, 1, -1]]) and t.pivot_columns == [0, 1, 2]
    assert steps.verify_rref(t)[0] and all(op.kind in ("swap", "scale", "add") for op in t.ops)
    assert t.ops[0].text.startswith("R1 <-") and "\\leftarrow" in t.ops[0].latex


def test_every_recorded_row_operation_is_a_valid_elementary_operation():
    """Replay the log on the starting matrix: each recorded matrix must follow from the previous by exactly the stated operation."""
    a = M([[0, 2, 1], [1, 1, 0], [2, 0, 3]])
    t = steps.gauss_jordan(a)
    prev = a
    for op in t.ops:
        diff_rows = [i for i in range(a.rows) if prev[i, :] != op.matrix[i, :]]
        if op.kind == "swap":
            assert len(diff_rows) == 2 and prev[diff_rows[0], :] == op.matrix[diff_rows[1], :]
        else:
            assert len(diff_rows) == 1
        prev = op.matrix
    assert prev == t.result == a.rref()[0]


def test_rank_deficient_and_inconsistent_systems_are_reduced_honestly():
    t = steps.gauss_jordan(M([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    assert t.rank == 2 and t.result[2, :] == sp.zeros(1, 3) and steps.verify_rref(t)[0]
    t2 = steps.gauss_jordan(M([[1, 1, 2], [1, 1, 3]]), n_pivot_cols=2, split_after=2)
    assert t2.pivot_columns == [0] and t2.result[1, 2] != 0                    # the inconsistent row 0 = 1 survives


def test_the_inverse_by_reduction_matches_and_a_singular_matrix_has_none():
    a = M([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
    trace, inv = steps.inverse_trace(a)
    assert inv == a.inv() and trace.split_after == 3
    assert steps.inverse_trace(M([[1, 2], [2, 4]]))[1] is None
    with pytest.raises(ValueError):
        steps.inverse_trace(M([[1, 2, 3]]))


def test_float_matrices_reduce_with_a_tolerance_not_an_exact_zero_test():
    a = M([[0.5, 1.25], [2.0, 3.0]])
    _, inv = steps.inverse_trace(a)
    assert inv is not None and np.allclose(mc.to_numpy(inv), np.linalg.inv(mc.to_numpy(a)))


def test_the_determinant_by_elimination_tracks_swaps_and_pivots():
    a = M([[0, 2, 1], [1, 1, 0], [2, 0, 3]])
    d = steps.determinant_trace(a)
    assert d.det == a.det() and d.swaps >= 1 and steps.verify_determinant(d)[0]
    assert steps.determinant_trace(M([[1, 2], [2, 4]])).det == 0


def test_symbolic_pivots_are_assumed_nonzero_and_say_so():
    a = sp.Symbol("a")
    t = steps.gauss_jordan(M([[a, 1], [1, a]]))
    assert t.assumptions and "≠ 0" in t.assumptions[0] and steps.verify_rref(t)[0]
    assert steps.determinant_trace(M([[a, 1], [1, a]])).det == a ** 2 - 1


def test_a_runaway_reduction_is_cut_off_and_flagged():
    big = M(8, 8, lambda i, j: sp.Symbol(f"s{i}{j}"))
    t = steps.gauss_jordan(big, time_limit=0.3)
    assert t.truncated and not steps.verify_rref(t)[0]
    with pytest.raises(ValueError, match="too large"):
        steps.determinant_trace(M(7, 7, lambda i, j: sp.Symbol(f"s{i}{j}")), time_limit=0.2)


def test_library_text_fields_are_never_evaluated_as_python():
    for bad in ("__import__('os').system('echo hi')", "open('x')", "a", "pi*x"):
        with pytest.raises(mc.MatrixInputError):
            mc.build_library("rotation2", deg=bad)
    assert abs(float(sp.N(mc.build_library("rotation2", deg="22.5")[0, 0])) - np.cos(np.radians(22.5))) < 1e-12


@pytest.mark.parametrize("text", ["[[1, sqrt(2)], [3, 4]]", "[[sqrt(2), 1], [4, sqrt(3)]]", "[1 sqrt(2); 3 4]", "1, sqrt(2)\n3, 4", "1 sqrt(2)\n3 4", "((1, sqrt(2)), (3, 4))",
                                  "\\begin{bmatrix} 1 & \\sqrt{2} \\\\ 3 & 4 \\end{bmatrix}", "[[1/sqrt(2), 1/sqrt(2)], [1/sqrt(2), -1/sqrt(2)]]"])
def test_entries_ending_in_a_closing_parenthesis_survive_every_paste_format(text):
    """Regression: str.strip('[]()') removed the final ')' of an entry such as sqrt(2), so '[[1, sqrt(2)], [3, 4]]' failed to read."""
    rows = mc.parse_matrix_text(text)
    m = mc.grid_to_matrix(rows)
    assert m.shape == (2, 2) and all(e.is_number for e in m)
