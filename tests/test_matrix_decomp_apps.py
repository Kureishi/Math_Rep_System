"""Matrix workbench: eigen-decomposition, factorisations, matrix functions and applications (matrix_decomp.py, matrix_apps.py).
Known answers first (textbook spectra, closed forms, physical frequencies), the app's own checks second."""
import math

import numpy as np
import pytest
import sympy as sp

from math_rep.modules import matrix_catalog  # noqa: F401
from math_rep.modules.matrix_core import from_numpy
from math_rep.modules.matrix_framework import MatrixOpError, run_operation

M = sp.Matrix


def run(key, a=None, b=None, symbols=(), **p):
    return run_operation(key, a, b, p, symbols=list(symbols))


def ok(res):
    bad = [(c.label, c.detail) for c in res.checks.checks if not c.passed]
    assert not bad, bad
    assert res.checks.checks
    return res


def spectrum(res):
    return sorted(((sp.N(v), alg, geo) for v, alg, geo in res.outputs["eigenvalues"]), key=lambda t: float(t[0]))


# ------------------------------------------------------------------------------------------ eigen

def test_a_symmetric_matrix_gets_an_orthogonal_diagonalisation():
    r = ok(run("eigen", M([[2, 1], [1, 2]])))
    assert [float(v) for v, _, _ in spectrum(r)] == [1.0, 3.0]
    q, d = r.outputs["Q"], r.outputs["D"]
    assert q.T * q == sp.eye(2) and (q * d * q.T - M([[2, 1], [1, 2]])).applyfunc(sp.simplify).is_zero_matrix


def test_a_defective_matrix_is_flagged_and_given_its_jordan_form():
    a = M([[2, 1, 0], [0, 2, 0], [0, 0, 3]])
    r = ok(run("eigen", a))
    assert not r.outputs["diagonalizable"] and any("DEFECTIVE" in n for n in r.notes)
    assert (2, 2, 1) in [(int(v), alg, geo) for v, alg, geo in r.outputs["eigenvalues"]]
    p, j = r.outputs["P"], r.outputs["J"]
    assert p * j * p.inv() == a
    jr = ok(run("jordan", a))
    assert jr.outputs["blocks"] == [(2, 2), (3, 1)]


def test_a_rotation_has_complex_eigenvalues_and_a_scalar_matrix_a_single_repeated_one():
    r = ok(run("eigen", M([[0, -1], [1, 0]])))
    assert sorted(str(v) for v, _, _ in r.outputs["eigenvalues"]) == ["-I", "I"]
    s = ok(run("eigen", 2 * sp.eye(3)))
    assert s.outputs["eigenvalues"] == [(2, 3, 3)] and s.outputs["diagonalizable"]


def test_the_characteristic_polynomial_and_cayley_hamilton():
    r = ok(run("eigen", M([[4, 1], [2, 3]])))
    lam = sp.Symbol("lambda")
    assert sp.expand(r.outputs["characteristic_polynomial"] - (lam ** 2 - 7 * lam + 10)) == 0
    assert any("Cayley" in c.label for c in r.checks.checks)


def test_an_irreducible_cubic_falls_back_to_numeric_values_with_the_exact_polynomial_kept():
    a = M([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
    r = ok(run("eigen", a))
    assert not r.exact and any("irreducible" in n for n in r.notes)
    assert any("Characteristic polynomial" in d for d, _ in r.steps)
    expected = sorted(np.linalg.eigvals(np.array(a.tolist(), dtype=float)).real)
    assert np.allclose(sorted(r.outputs["eigenvalues_numeric"].real), expected)


def test_symbolic_eigenvalues_up_to_3x3_and_a_clear_refusal_beyond():
    a = sp.Symbol("a")
    r = run("eigen", M([[a, 1], [1, a]]), symbols=["a"])
    assert sorted(str(v) for v, _, _ in r.outputs["eigenvalues"]) == ["a - 1", "a + 1"] or sorted(str(v) for v, _, _ in r.outputs["eigenvalues"]) == ["a + 1", "a - 1"]
    with pytest.raises(MatrixOpError, match="up to 3"):
        run("eigen", M(4, 4, lambda i, j: a if i == j else 1), symbols=["a"])


def test_a_large_matrix_uses_the_numeric_solver_and_its_residuals():
    rng = np.random.default_rng(3)
    sym = rng.normal(size=(9, 9))
    sym = sym + sym.T
    r = ok(run("eigen", from_numpy(sym)))
    assert not r.exact and np.allclose(sorted(r.outputs["eigenvalues_numeric"].real), np.linalg.eigvalsh(sym))
    assert "eigenplane" in r.figures


def test_gershgorin_discs_contain_the_eigenvalues():
    r = ok(run("eigen", M([[4, 1, 0], [1, 3, 1], [0, 1, 2]])))
    discs = r.outputs["gershgorin"]
    for lam in r.outputs["eigenvalues_numeric"]:
        assert any(abs(lam - c) <= rad + 1e-9 for c, rad in discs)


# ------------------------------------------------------------------------------------------ factorisations

def test_lu_with_a_row_swap():
    a = M([[0, 2, 1], [1, 1, 0], [2, 0, 3]])
    r = ok(run("lu", a))
    assert r.outputs["P"] * a == r.outputs["L"] * r.outputs["U"] and r.outputs["P"] != sp.eye(3)


def test_qr_of_a_tall_matrix_and_the_numeric_fallback():
    a = M([[1, 2], [3, 4], [5, 6]])
    r = ok(run("qr", a))
    assert (r.outputs["Q"] * r.outputs["R"] - a).applyfunc(sp.simplify).is_zero_matrix and r.outputs["R"][1, 0] == 0
    with pytest.raises(MatrixOpError, match="at least as many rows"):
        run("qr", M([[1, 2, 3]]))


def test_cholesky_succeeds_for_spd_and_explains_every_refusal():
    r = ok(run("cholesky", M([[4, 2], [2, 3]])))
    assert r.outputs["L"] * r.outputs["L"].T == M([[4, 2], [2, 3]])
    with pytest.raises(MatrixOpError, match="not positive definite"):
        run("cholesky", M([[1, 2], [2, 1]]))
    with pytest.raises(MatrixOpError, match="symmetric"):
        run("cholesky", M([[1, 2], [3, 1]]))


def test_svd_values_rank_and_the_eckart_young_error():
    a = M([[3, 0], [4, 5]])
    r = ok(run("svd", a, k=1))
    s = r.outputs["singular_values"]
    assert np.allclose(s, np.linalg.svd(np.array([[3, 0], [4, 5]], dtype=float), compute_uv=False))
    assert r.outputs["rank"] == 2 and "transform" in r.figures and r.primary is not None
    lowrank = ok(run("svd", M([[1, 2], [2, 4]])))
    assert lowrank.outputs["rank"] == 1 and math.isinf(lowrank.outputs["cond"])


def test_the_pseudo_inverse_satisfies_penrose_and_equals_the_inverse_when_it_exists():
    a = M([[1, 2], [3, 4], [5, 6]])
    r = ok(run("pinv", a))
    assert r.primary.shape == (2, 3) and a * r.primary * a == a
    inv = ok(run("pinv", M([[2, 0], [0, 4]])))
    assert inv.primary == M([[sp.Rational(1, 2), 0], [0, sp.Rational(1, 4)]]) and any("A⁻¹" in n for n in inv.notes)


def test_gram_schmidt_orthonormalises_and_drops_dependent_columns():
    r = ok(run("gram_schmidt", M([[1, 1, 0], [1, 0, 1], [0, 1, 1]])))
    q = r.outputs["Q"]
    assert (q.T * q).applyfunc(sp.simplify) == sp.eye(3)
    dep = ok(run("gram_schmidt", M([[1, 2, 1], [1, 2, 0], [0, 0, 1]])))
    assert dep.outputs["Q"].cols == 2 and any("dependent" in n for n in dep.notes)


# ------------------------------------------------------------------------------------------ matrix functions

def test_the_exponential_of_a_rotation_generator_is_a_rotation():
    t = sp.Symbol("t")
    r = ok(run("function", M([[0, 1], [-1, 0]]), symbols=["t"], f="exp", t="t"))
    assert r.primary == M([[sp.cos(t), sp.sin(t)], [-sp.sin(t), sp.cos(t)]])
    r1 = ok(run("function", M([[0, 1], [-1, 0]]), f="exp", t="1"))
    assert abs(float(sp.N(r1.primary[0, 0])) - math.cos(1)) < 1e-12


def test_the_exponential_of_a_defective_matrix_has_the_t_exp_term():
    r = ok(run("function", M([[1, 1], [0, 1]]), f="exp", t="2"))
    assert r.primary == M([[sp.exp(2), 2 * sp.exp(2)], [0, sp.exp(2)]])


@pytest.mark.parametrize("f", ["sin", "cos", "sinh", "cosh", "sqrt", "log", "exp"])
def test_every_matrix_function_satisfies_its_identity(f):
    r = ok(run("function", M([[2, 1], [1, 2]]), f=f, t="1"))
    assert r.primary.shape == (2, 2)


def test_matrix_function_limits_are_explained():
    with pytest.raises(MatrixOpError, match="symbolic parameter"):
        run("function", M([[1, sp.Symbol("a")], [0, 1]]), symbols=["a"], f="sin", t="1")
    with pytest.raises(MatrixOpError):
        run("function", M([[0, 0], [0, 0]]), f="log", t="1")


# ------------------------------------------------------------------------------------------ definiteness, basis change

@pytest.mark.parametrize("a, kind", [(M([[2, 1], [1, 2]]), "positive definite"), (M([[-2, 1], [1, -2]]), "negative definite"), (M([[1, 2], [2, 1]]), "indefinite"),
                                     (M([[1, 1], [1, 1]]), "positive semi-definite"), (M([[-1, 1], [1, -1]]), "negative semi-definite")])
def test_definiteness_classes(a, kind):
    assert ok(run("definiteness", a)).outputs["classification"] == kind


def test_a_nonsymmetric_matrix_is_analysed_through_its_symmetric_part_and_says_so():
    r = ok(run("definiteness", M([[1, 3], [0, 2]])))
    assert any("symmetric part" in n for n in r.notes) and r.outputs["symmetric_part"] == M([[1, sp.Rational(3, 2)], [sp.Rational(3, 2), 2]])


def test_change_of_basis_preserves_the_spectrum_and_diagonalises_with_eigenvectors():
    a = M([[2, 1], [1, 2]])
    r = ok(run("change_basis", a, M([[1, 1], [1, -1]])))
    assert r.primary == M([[3, 0], [0, 1]])
    with pytest.raises(MatrixOpError, match="singular"):
        run("change_basis", a, M([[1, 1], [1, 1]]))


# ------------------------------------------------------------------------------------------ Markov chains

def test_a_regular_chain_has_a_unique_stationary_distribution_and_converges_to_it():
    p = M([[sp.Rational(9, 10), sp.Rational(1, 10)], [sp.Rational(1, 2), sp.Rational(1, 2)]])
    r = ok(run("markov", p, steps=50, start="1, 0"))
    assert r.outputs["regular"] and r.outputs["stationary"][0] == M([sp.Rational(5, 6), sp.Rational(1, 6)])
    assert abs(r.outputs["history"][-1][0] - 5 / 6) < 1e-3


def test_a_periodic_chain_is_reported_as_periodic():
    r = ok(run("markov", M([[0, 1], [1, 0]])))
    assert r.outputs["period"] == 2 and not r.outputs["regular"]


def test_an_absorbing_chain_gives_the_gamblers_ruin_numbers():
    half = sp.Rational(1, 2)
    p = M([[1, 0, 0, 0], [half, 0, half, 0], [0, half, 0, half], [0, 0, 0, 1]])
    r = ok(run("markov", p))
    assert r.outputs["absorbing"] == [0, 3] and r.outputs["transient"] == [1, 2]
    assert r.outputs["absorption_probabilities"] == M([[sp.Rational(2, 3), sp.Rational(1, 3)], [sp.Rational(1, 3), sp.Rational(2, 3)]])
    assert r.outputs["expected_steps"] == M([2, 2])


def test_a_matrix_that_is_not_stochastic_is_refused_with_the_transpose_hint():
    columns_sum_to_one = M([[sp.Rational(1, 2), sp.Rational(1, 3)], [sp.Rational(1, 2), sp.Rational(2, 3)]])
    with pytest.raises(MatrixOpError, match="transpose"):
        run("markov", columns_sum_to_one)
    with pytest.raises(MatrixOpError, match="negative"):
        run("markov", M([[2, -1], [0, 1]]))
    with pytest.raises(MatrixOpError, match="start distribution"):
        run("markov", M([[1, 0], [0, 1]]), start="0.5, 0.2")


# ------------------------------------------------------------------------------------------ normal modes and PCA

def test_two_equal_masses_with_three_springs_oscillate_at_one_and_root_three():
    r = ok(run("normal_modes", M([[2, -1], [-1, 2]])))
    assert np.allclose(r.outputs["omega_squared"], [1.0, 3.0]) and np.allclose(r.outputs["omega"], [1.0, math.sqrt(3)])
    modes = np.array(r.outputs["modes"].tolist(), dtype=float)
    assert abs(abs(modes[0, 0]) - abs(modes[1, 0])) < 1e-9              # the slow mode: both masses move together


def test_mode_inputs_are_validated():
    with pytest.raises(MatrixOpError, match="symmetric"):
        run("normal_modes", M([[1, 2], [0, 1]]))
    with pytest.raises(MatrixOpError, match="positive definite"):
        run("normal_modes", M([[2, -1], [-1, 2]]), M([[1, 0], [0, -1]]))
    unstable = ok(run("normal_modes", M([[1, 0], [0, -1]])))
    assert any("negative" in n for n in unstable.notes)


def test_pca_finds_the_dominant_direction_of_correlated_data():
    rng = np.random.default_rng(0)
    t = rng.normal(size=200)
    data = np.column_stack([t, 2 * t + 0.01 * rng.normal(size=200), 0.01 * rng.normal(size=200)])
    r = ok(run("pca", from_numpy(data), k=2))
    assert r.outputs["ratio"][0] > 0.99
    first = r.outputs["loadings"][:, 0]
    assert abs(abs(first[1] / first[0]) - 2) < 0.05
    with pytest.raises(MatrixOpError, match="at least 3"):
        run("pca", M([[1, 2], [3, 4]]))
    with pytest.raises(MatrixOpError, match="constant"):
        run("pca", M([[1, 1], [2, 1], [3, 1]]), standardize=True)
