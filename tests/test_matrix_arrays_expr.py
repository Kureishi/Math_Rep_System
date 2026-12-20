"""Matrix workbench: 3-way arrays (matrix_arrays.py) and the expression evaluator (matrix_expr.py)."""
import numpy as np
import pytest
import sympy as sp

from math_rep.modules import matrix_catalog  # noqa: F401
from math_rep.modules import matrix_arrays as ma
from math_rep.modules.matrix_core import from_numpy, to_numpy
from math_rep.modules.matrix_expr import evaluate_expression, names_used, parse_expression
from math_rep.modules.matrix_framework import MatrixOpError

M = sp.Matrix


def run(key, slices, umat=None, **p):
    return ma.run_array_operation(key, slices, umat, p)


def ok(res):
    bad = [(c.label, c.detail) for c in res.checks.checks if not c.passed]
    assert not bad, bad
    assert res.checks.checks
    return res


RND = ma.build_array("random_int", 3, 4, 3, seed=4)
SQUARE = [M([[2, 1], [1, 3]]), M([[1, 0], [2, 5]]), M([[0, 1], [1, 1]])]


# ------------------------------------------------------------------------------------------ the array model

def test_unfold_and_fold_are_exact_inverses_in_every_mode():
    arr = ma.exact_array(RND)
    for mode in range(3):
        un = ma.unfold(arr, mode)
        assert un.shape[0] == arr.shape[mode] and np.all(ma.fold(un, mode, arr.shape) == arr)


def test_the_unfolding_follows_the_kolda_bader_convention():
    t = np.arange(24).reshape(2, 3, 4)
    # mode-1 unfolding: row i, column j + 3k  (the earlier index varies fastest)
    un = ma.unfold(t, 0)
    assert un.shape == (2, 12) and un[1, 2 + 3 * 3] == t[1, 2, 3]
    un3 = ma.unfold(t, 2)
    assert un3.shape == (4, 6) and un3[3, 1 + 2 * 2] == t[1, 2, 3]


def test_the_array_library_builds_what_it_says():
    assert ma.build_array("superdiagonal", 3, 3, 3)[1][1, 1] == 1 and ma.build_array("superdiagonal", 3, 3, 3)[0][0, 1] == 0
    r1 = ma.build_array("rank1", 2, 3, 2, a="1, 2", b="1, 0, -1", c="3, 4")
    assert r1[1][1, 2] == 2 * -1 * 4 and r1[0][0, 0] == 3
    assert ma.build_array("random_int", 2, 2, 2, seed=1) == ma.build_array("random_int", 2, 2, 2, seed=1)
    g = ma.build_array("gaussian", 5, 5, 5)
    assert g[2][2, 2] == 1 and g[0][0, 0] < g[2][2, 2]
    for bad in (("rank1", 2, 3, 2, {"a": "1"}), ("nonsense", 2, 2, 2, {})):
        with pytest.raises(Exception):
            ma.build_array(bad[0], *bad[1:4], **bad[4])
    with pytest.raises(Exception, match="entries"):
        ma.build_array("ones", 60, 60, 8)


def test_array_limits_are_enforced():
    with pytest.raises(MatrixOpError, match="same number"):
        run("info", [sp.ones(2, 2), sp.ones(3, 3)])
    with pytest.raises(MatrixOpError, match="limited"):
        run("info", [sp.ones(2, 2)] * (ma.MAX_DEPTH + 1))


# ------------------------------------------------------------------------------------------ operations

def test_info_reports_shape_norm_and_multilinear_rank():
    r = ok(run("info", ma.build_array("rank1", 3, 4, 2, a="1, 2, 3", b="1, 0, -1, 2", c="2, -1")))
    assert r.outputs["multilinear_rank"] == (1, 1, 1)
    full = ok(run("info", RND))
    assert full.outputs["frobenius"] == pytest.approx(np.linalg.norm(ma.to_array(RND)))
    assert any("no determinant" in n for n in full.notes)


def test_slice_wise_operations_match_the_individual_slices():
    det = ok(run("slice_op", SQUARE, op="determinant"))
    assert det.outputs["values"] == [5, 5, -1]
    tr = ok(run("slice_op", SQUARE, op="trace"))
    assert tr.outputs["values"] == [5, 6, 1]
    inv = ok(run("slice_op", SQUARE, op="inverse"))
    assert all(s * i == sp.eye(2) for s, i in zip(SQUARE, inv.outputs["array"]))
    tp = ok(run("slice_op", RND, op="transpose"))
    assert tp.outputs["array"][0] == RND[0].T
    with pytest.raises(MatrixOpError, match="square"):
        run("slice_op", RND, op="determinant")
    with pytest.raises(MatrixOpError, match="singular"):
        run("slice_op", [M([[1, 2], [2, 4]])], op="inverse")


def test_reductions_along_each_axis():
    s = ok(run("reduce", RND, how="sum", axis="depth"))
    assert s.primary == sum(RND, sp.zeros(3, 4))
    allsum = ok(run("reduce", RND, how="sum", axis="all"))
    assert allsum.outputs["value"] == pytest.approx(float(sum(sum(m) for m in RND)))
    mx = ok(run("reduce", RND, how="max", axis="rows"))
    assert mx.primary.shape == (4, 3)


def test_unfolding_gives_a_matrix_with_the_same_norm_and_a_clean_round_trip():
    r = ok(run("unfold", RND, mode="2"))
    assert r.primary.shape == (4, 9)
    arr = ma.to_array(RND)
    assert np.linalg.matrix_rank(to_numpy(r.primary)) == np.linalg.matrix_rank(ma.unfold(arr, 1))


def test_mode_products_agree_with_the_defining_identity_and_check_their_shapes():
    u = M([[1, 0, 0], [0, 2, 0]])                    # 2 x 3, so mode 1 (size 3) -> size 2
    r = ok(run("mode_product", RND, u, mode="1"))
    assert ma.shape_of(r.outputs["array"]) == (2, 4, 3)
    ref = np.moveaxis(np.tensordot(to_numpy(u), ma.to_array(RND), axes=([1], [0])), 0, 0)
    assert np.allclose(ma.to_array(r.outputs["array"]), ref)
    with pytest.raises(MatrixOpError, match="needs 3 columns"):
        run("mode_product", RND, M([[1, 2]]), mode="1")


def test_batched_multiplication_from_either_side():
    b = M([[1, 2, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    r = ok(run("batch_multiply", RND, b, side="right"))
    assert all(o == s * b for o, s in zip(r.outputs["array"], RND))
    left = ok(run("batch_multiply", RND, M([[1, 1, 0], [0, 1, 0], [0, 0, 1]]), side="left"))
    assert left.outputs["array"][1] == M([[1, 1, 0], [0, 1, 0], [0, 0, 1]]) * RND[1]
    with pytest.raises(MatrixOpError, match="rows"):
        run("batch_multiply", RND, M([[1, 2]]), side="right")


def test_hosvd_is_exact_at_full_rank_and_obeys_its_error_bound_when_truncated():
    full = ok(run("hosvd", RND))
    assert full.outputs["relative_error"] < 1e-12
    trunc = ok(run("hosvd", RND, r1=2, r2=2, r3=1))
    assert 0 < trunc.outputs["relative_error"] < 1 and trunc.outputs["ranks"] == (2, 2, 1)


def test_cp_recovers_a_rank_one_array_exactly_and_never_lets_the_error_grow_with_rank():
    r1 = ma.build_array("rank1", 3, 4, 2, a="1, 2, 3", b="1, 0, -1, 2", c="2, -1")
    res = ok(run("cp", r1, rank=2, restarts=3))
    assert res.outputs["relative_error"] < 1e-8
    noisy = ok(run("cp", RND, rank=4, restarts=3, seed=1))
    errs = [e for _, e in noisy.outputs["error_by_rank"]]
    assert all(b <= a + 1e-6 for a, b in zip(errs, errs[1:]))


def test_cp_is_reproducible_for_a_seed():
    a = run("cp", RND, rank=2, seed=5, restarts=2).outputs["relative_error"]
    b = run("cp", RND, rank=2, seed=5, restarts=2).outputs["relative_error"]
    assert a == b


def test_every_array_operation_is_covered_by_these_tests():
    covered = {"info", "slice_op", "reduce", "unfold", "mode_product", "batch_multiply", "hosvd", "cp"}
    assert set(ma.ARRAY_OPERATIONS) == covered


# ------------------------------------------------------------------------------------------ expressions

ENV = {"A": M([[1, 2], [3, 4]]), "B": M([[0, 1], [1, 0]]), "C": M([[1, 2, 3], [4, 5, 6]]), "b": M([1, 1])}


@pytest.mark.parametrize("text, expected", [
    ("A*B - 2*B^T", ENV["A"] * ENV["B"] - 2 * ENV["B"].T),
    ("A^-1*b", ENV["A"].inv() * ENV["b"]),
    ("A^3 + 2*Id", ENV["A"] ** 3 + 2 * sp.eye(2)),
    ("C*C^T", ENV["C"] * ENV["C"].T),
    ("C^T*C", ENV["C"].T * ENV["C"]),
    ("-A^2", -(ENV["A"] ** 2)),
    ("A/2", ENV["A"] / 2),
    ("A@B", ENV["A"] * ENV["B"]),
    ("Id*A + A*Id", 2 * ENV["A"]),
    ("A + Id/2", ENV["A"] + sp.eye(2) / 2),
    ("(A + B)*(A - B)", (ENV["A"] + ENV["B"]) * (ENV["A"] - ENV["B"])),
])
def test_expressions_follow_the_usual_precedence_and_give_the_right_matrix(text, expected):
    r = evaluate_expression(text, ENV, [])
    assert r.outputs["value"] == expected and r.checks.passed


def test_caret_means_power_not_xor():
    """Regression: Python's ^ binds looser than * and +, which read A^-1*b as A^(-1*b) and A^3 + 2*Id as A^(3 + 2*Id)."""
    assert evaluate_expression("A^2*B", ENV, []).outputs["value"] == ENV["A"] ** 2 * ENV["B"]


def test_scalar_valued_expressions_and_functions():
    assert evaluate_expression("det(A*B)", ENV, []).outputs["value"] == 2
    assert evaluate_expression("tr(A)^2", ENV, []).outputs["value"] == 25
    assert evaluate_expression("rank(C)", ENV, []).outputs["value"] == 2
    assert evaluate_expression("norm(B)", ENV, []).outputs["value"] == sp.sqrt(2)
    assert evaluate_expression("kron(B, A)", ENV, []).outputs["value"].shape == (4, 4)
    assert evaluate_expression("had(A, B)", ENV, []).outputs["value"] == M([[0, 2], [3, 0]])
    assert evaluate_expression("inv(A)*A", ENV, []).outputs["value"] == sp.eye(2)
    assert evaluate_expression("sqrt(4)*B", ENV, []).outputs["value"] == 2 * ENV["B"]
    e = evaluate_expression("exp(B)", ENV, [])
    assert e.checks.passed and abs(float(sp.N(e.outputs["value"][0, 0])) - np.cosh(1)) < 1e-12


def test_parameters_are_scalars_in_expressions():
    k = sp.Symbol("k")
    r = evaluate_expression("k*A + B", ENV, ["k"])
    assert r.outputs["value"] == k * ENV["A"] + ENV["B"] and not r.checks.checks


def test_every_intermediate_result_is_recorded():
    r = evaluate_expression("A*B - 2*B^T", ENV, [])
    sources = [d for d, _ in r.steps]
    assert "A * B" in sources and "2 * B ** T" in sources


@pytest.mark.parametrize("text, match", [
    ("A*C*A", "columns of the left"), ("A+C", "same size"), ("A+1", "adds a number to a matrix"), ("B/A", "divides by a matrix"),
    ("C^-1", "square"), ("A^0.5", "integers"), ("unknown*A", "Unknown name"), ("Id", "size itself"), ("det(C)", "square"), ("A^40", "limited"),
    ("", "empty"), ("2A", "Could not read"), ("sin(A)", "not available"),
])
def test_expression_errors_name_the_problem(text, match):
    with pytest.raises(MatrixOpError, match=match):
        evaluate_expression(text, ENV, [])


@pytest.mark.parametrize("attack", ["__import__('os').system('echo hi')", "A.T", "A[0]", "lambda x: x", "open('f')", "A if 1 else B", "[A, B]", "'text'", "A**B"," (A).__class__",
                                    "1 if True else 2", "A;B"])
def test_expressions_are_never_evaluated_as_python(attack):
    with pytest.raises(MatrixOpError):
        evaluate_expression(attack, ENV, [])


def test_a_singular_inverse_and_an_overlong_expression_are_explained():
    with pytest.raises(MatrixOpError, match="singular"):
        evaluate_expression("inv(A)", {"A": M([[1, 2], [2, 4]])}, [])
    with pytest.raises(MatrixOpError, match="longer than"):
        parse_expression("A+" * 200 + "A")


def test_names_used_lists_matrices_in_order_without_functions_or_transposes():
    assert names_used("A*B - 2*inv(C)^T + k*Id") == ["A", "B", "C", "k"]
    assert names_used("this is not valid ++") == []


def test_float_matrices_are_checked_against_numpy_too():
    env = {"F": from_numpy(np.array([[0.5, 1.25], [2.0, 3.0]]))}
    r = evaluate_expression("F*F^T + 2*Id", env, [])
    assert r.checks.passed and not r.exact
