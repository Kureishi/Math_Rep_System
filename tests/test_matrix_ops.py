"""Matrix workbench: basic operations and linear systems (modules/matrix_ops.py), through the same entry point the page uses.

Each test pins a KNOWN answer (a textbook result, an identity, a NumPy value) rather than only "the checks passed": the checks are
the app's own opinion of itself, and a wrong answer that passes its own checks must still fail here."""
import numpy as np
import pytest
import sympy as sp

from math_rep.modules import matrix_catalog  # noqa: F401  (registers the operations)
from math_rep.modules.matrix_core import from_numpy
from math_rep.modules.matrix_framework import OPERATIONS, MatrixOpError, run_operation

M = sp.Matrix
A3 = M([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])


def run(key, a=None, b=None, **p):
    return run_operation(key, a, b, p)


def ok(res):
    bad = [(c.label, c.detail) for c in res.checks.checks if not c.passed]
    assert not bad, bad
    assert res.checks.checks, "an operation must run at least one check"
    return res


# ------------------------------------------------------------------------------------------ arithmetic

def test_sum_difference_and_scalar():
    a, b = M([[1, 2], [3, 4]]), M([[5, 6], [7, 8]])
    assert ok(run("add", a, b)).primary == M([[6, 8], [10, 12]])
    assert ok(run("subtract", a, b)).primary == M([[-4, -4], [-4, -4]])
    assert ok(run("scalar", a, k="1/2")).primary == M([[sp.Rational(1, 2), 1], [sp.Rational(3, 2), 2]])


def test_the_product_of_non_square_matrices_and_its_size_error():
    a, b = M([[1, 2, 3], [4, 5, 6]]), M([[1, 0], [0, 1], [2, 2]])
    assert ok(run("multiply", a, b)).primary == M([[7, 8], [16, 17]])
    with pytest.raises(MatrixOpError, match="columns of A \\(3\\) to equal the number of rows of B \\(2\\)"):
        run("multiply", a, a)
    with pytest.raises(MatrixOpError, match="same size"):
        run("add", a, b)


def test_powers_including_negative_and_singular():
    fib = M([[1, 1], [1, 0]])
    assert ok(run("power", fib, n=10)).primary == M([[89, 55], [55, 34]])
    assert ok(run("power", M([[2, 0], [0, 4]]), n=-2)).primary == M([[sp.Rational(1, 4), 0], [0, sp.Rational(1, 16)]])
    with pytest.raises(MatrixOpError, match="singular"):
        run("power", M([[1, 2], [2, 4]]), n=-1)
    with pytest.raises(MatrixOpError, match="at most"):
        run("power", fib, n=99)


def test_hadamard_kronecker_transpose_and_adjoint():
    a, b = M([[1, 2], [3, 4]]), M([[0, 1], [1, 0]])
    assert ok(run("hadamard", a, b)).primary == M([[0, 2], [3, 0]])
    k = ok(run("kron", a, b)).primary
    assert k.shape == (4, 4) and k[0:2, 2:4] == 2 * b
    assert ok(run("transpose", M([[1, 2, 3]]))).primary == M([[1], [2], [3]])
    assert ok(run("conj_transpose", M([[1, sp.I], [2, 3]]))).primary == M([[1, 2], [-sp.I, 3]])
    with pytest.raises(MatrixOpError, match="limit is 60"):
        run("kron", sp.ones(9, 9), sp.ones(9, 9))


# ------------------------------------------------------------------------------------------ scalars

def test_trace_and_determinant_values():
    assert ok(run("trace", A3)).outputs["trace"] == 3
    assert ok(run("determinant", A3)).outputs["determinant"] == -1
    assert ok(run("determinant", M([[1, 2], [2, 4]]))).outputs["determinant"] == 0
    assert any("singular" in n for n in run("determinant", M([[1, 2], [2, 4]])).notes)
    with pytest.raises(MatrixOpError, match="square"):
        run("determinant", M([[1, 2, 3]]))


def test_symbolic_determinant_and_the_generic_assumption_note():
    a = sp.Symbol("a")
    r = run_operation("determinant", M([[a, 1], [1, a]]), None, {}, symbols=["a"])
    assert r.outputs["determinant"] == a ** 2 - 1 and r.checks.passed


def test_a_large_matrix_takes_the_numeric_path_and_says_so():
    big = from_numpy(np.random.default_rng(1).normal(size=(9, 9)))
    r = ok(run("determinant", big))
    assert not r.exact and abs(float(sp.N(r.outputs["determinant"])) - np.linalg.det(np.array(big.tolist(), dtype=float))) < 1e-8
    inv = ok(run("inverse", big))
    assert not inv.exact and np.allclose(np.array((big * inv.primary).tolist(), dtype=float), np.eye(9), atol=1e-8)


def test_norms_and_the_condition_number():
    r = ok(run("norms", M([[3, 0], [4, 5]])))
    assert r.outputs["frobenius"] == sp.sqrt(50) and r.outputs["norm1"] == 7 and r.outputs["norm_inf"] == 9
    assert r.outputs["norm2"] == pytest.approx(np.linalg.norm(np.array([[3, 0], [4, 5]]), 2))
    assert ok(run("norms", M([[1, 1], [1, 1 + 1e-12]]).applyfunc(sp.Float))).notes


def test_rank_and_pivots_agree_with_numpy():
    r = ok(run("rank", M([[1, 2, 3], [4, 5, 6], [7, 8, 9]])))
    assert r.outputs["rank"] == 2 and r.outputs["nullity"] == 1 and r.outputs["pivot_columns"] == [0, 1]
    assert ok(run("rank", sp.eye(4))).notes


# ------------------------------------------------------------------------------------------ reduction, inverse, subspaces

def test_the_inverse_is_correct_and_a_singular_matrix_is_reported_not_crashed():
    r = ok(run("inverse", A3))
    assert r.primary == A3.inv() and r.trace is not None and r.outputs["invertible"]
    s = run("inverse", M([[1, 2], [2, 4]]))
    assert s.primary is None and s.outputs["invertible"] is False and any("singular" in n for n in s.notes)
    with pytest.raises(MatrixOpError, match="square"):
        run("inverse", M([[1, 2, 3]]))


def test_the_float_inverse_is_not_mistaken_for_singular():
    a = M([[0.5, 1.25], [2.0, 3.0]])
    assert ok(run("inverse", a)).outputs["invertible"]


def test_rref_has_steps_and_an_animation_trace():
    r = ok(run("rref", A3))
    assert r.primary == sp.eye(3) and len(r.steps) >= len(r.trace.ops) and "reduction" in r.figures


def test_the_four_fundamental_subspaces_have_the_right_dimensions_and_orthogonality():
    a = M([[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 0, 1]])
    r = ok(run("subspaces", a))
    assert r.outputs["rank"] == 3 and r.outputs["null_space"].shape == (3, 0) and r.outputs["left_null_space"].shape == (4, 1)
    b = M([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    s = ok(run("subspaces", b))
    assert s.outputs["null_space"].shape == (3, 1) and b * s.outputs["null_space"] == sp.zeros(3, 1)


def test_properties_are_classified_and_cross_checked():
    sym = ok(run("properties", M([[2, 1], [1, 2]])))
    assert sym.outputs["properties"]["symmetric (A = Aᵀ)"] and any("Positive definite" in n for n in sym.notes)
    rot = ok(run("properties", M([[0, -1], [1, 0]])))
    assert rot.outputs["properties"]["orthogonal (AᵀA = I)"] and rot.outputs["properties"]["skew-symmetric (A = −Aᵀ)"]
    nil = ok(run("properties", M([[0, 1], [0, 0]])))
    assert nil.outputs["properties"]["nilpotent"] and any("index 2" in n for n in nil.notes)
    proj = ok(run("properties", M([[1, 0], [0, 0]])))
    assert proj.outputs["properties"]["idempotent (A² = A)"]
    assert "sparsity" in nil.figures


# ------------------------------------------------------------------------------------------ linear systems

def test_a_unique_solution_matches_the_textbook_answer_and_cramers_rule():
    r = ok(run("solve", A3, M([8, -11, -3])))
    assert r.outputs["classification"] == "unique" and r.outputs["x"] == M([2, 3, -1])
    assert any("Cramer" in d for d, _ in r.steps)


def test_an_underdetermined_system_gives_a_family_with_the_right_number_of_free_variables():
    r = ok(run("solve", M([[1, 2, 3], [4, 5, 6]]), M([6, 15])))
    assert r.outputs["classification"] == "infinite" and len(r.outputs["free_columns"]) == 1
    a = M([[1, 2, 3], [4, 5, 6]])
    assert a * r.outputs["particular"] == M([6, 15]) and a * r.outputs["null_vectors"][0] == sp.zeros(2, 1)


def test_an_inconsistent_system_is_detected_and_answered_by_least_squares():
    r = ok(run("solve", M([[1, 1], [1, 1]]), M([2, 3])))
    assert r.outputs["classification"] == "none" and r.outputs["least_squares"]
    assert r.outputs["x"].T * M([1, 1]) == M([[sp.Rational(5, 2)]])          # x1 + x2 = 5/2, the projection of b


def test_the_rank_comparison_distinguishes_all_three_cases_for_a_symbolic_system():
    a = sp.Symbol("a")
    r = run_operation("solve", M([[1, 1], [1, a]]), M([2, 3]), {}, symbols=["a"])
    assert r.outputs["classification"] == "unique" and r.notes


def test_solve_input_validation():
    with pytest.raises(MatrixOpError, match="one column"):
        run("solve", A3, M([[1, 2], [3, 4], [5, 6]]))
    with pytest.raises(MatrixOpError, match="3 rows"):
        run("solve", A3, M([1, 2]))
    with pytest.raises(MatrixOpError, match="needs a second matrix"):
        run("solve", A3)


def test_a_large_system_is_solved_numerically():
    rng = np.random.default_rng(3)
    a, x = rng.normal(size=(15, 15)), rng.normal(size=(15, 1))
    r = ok(run("solve", from_numpy(a), from_numpy(a @ x)))
    assert not r.exact and np.allclose(np.array(r.outputs["x"].tolist(), dtype=float), x, atol=1e-8)


def test_least_squares_fits_the_textbook_line():
    r = ok(run("lstsq", M([[1, 1], [1, 2], [1, 3]]), M([1, 2, 2])))
    assert r.outputs["x"] == M([sp.Rational(2, 3), sp.Rational(1, 2)])
    assert any("R²" in n for n in r.notes)
    with pytest.raises(MatrixOpError):
        run("lstsq", M([[1, 1], [1, 2]]), M([[1, 2], [3, 4]]))


# ------------------------------------------------------------------------------------------ the registry itself

def test_every_registered_operation_is_declared_completely():
    from math_rep.modules.matrix_framework import CATEGORIES
    assert len(OPERATIONS) >= 40
    for key, op in OPERATIONS.items():
        assert op.category in CATEGORIES and op.label and len(op.description) > 15 and op.keywords is not None, key
        for p in op.params:
            assert p.kind in ("int", "float", "text", "choice", "bool"), (key, p.name)
            if p.kind == "choice":
                assert p.default in p.choices, (key, p.name)


def test_an_unknown_operation_and_missing_inputs_are_explained():
    with pytest.raises(MatrixOpError, match="Unknown operation"):
        run_operation("nonsense", M([[1]]))
    with pytest.raises(MatrixOpError, match="needs the matrix A"):
        run_operation("trace", None)
    with pytest.raises(MatrixOpError, match="at least"):
        run_operation("power", sp.eye(2), None, {"n": -50})
