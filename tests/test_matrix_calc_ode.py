"""Matrix workbench: calculus with matrices (matrix_calc.py) and linear ODEs through matrices (matrix_ode.py)."""
import numpy as np
import pytest
import sympy as sp

from math_rep.modules import matrix_catalog  # noqa: F401
from math_rep.modules.matrix_framework import MatrixOpError, run_operation
from math_rep.modules.matrix_ode import classify_equilibrium

M = sp.Matrix
x, y, t, mu = sp.symbols("x y t mu")


def run(key, a=None, b=None, symbols=(), **p):
    return run_operation(key, a, b, p, symbols=list(symbols))


def ok(res):
    bad = [(c.label, c.detail) for c in res.checks.checks if not c.passed]
    assert not bad, bad
    assert res.checks.checks
    return res


# ------------------------------------------------------------------------------------------ Jacobian, Hessian

def test_the_jacobian_of_polar_to_cartesian_has_determinant_r():
    r_, th = sp.symbols("r theta")
    res = ok(run("jacobian", M([r_ * sp.cos(th), r_ * sp.sin(th)]), symbols=["r", "theta"], variables="r, theta"))
    assert res.outputs["jacobian"] == M([[sp.cos(th), -r_ * sp.sin(th)], [sp.sin(th), r_ * sp.cos(th)]])
    assert sp.simplify(res.outputs["determinant"] - r_) == 0


def test_a_damped_pendulum_equilibrium_is_a_stable_spiral_and_the_undamped_inverted_one_a_saddle():
    f = M([y, -sp.sin(x) - y / 2])
    r = ok(run("jacobian", f, symbols=["x", "y"], variables="x, y", point="x=0, y=0"))
    assert r.outputs["classification"] == "stable spiral (focus)" and r.outputs["jacobian_at_point"] == M([[0, 1], [-1, -sp.Rational(1, 2)]])
    s = ok(run("jacobian", M([y, sp.sin(x)]), symbols=["x", "y"], variables="x, y", point="x=0, y=0"))
    assert s.outputs["classification"] == "saddle"
    away = ok(run("jacobian", f, symbols=["x", "y"], variables="x, y", point="x=1, y=0"))
    assert "classification" not in away.outputs and any("not an equilibrium" in n for n in away.notes)


def test_variables_must_be_declared_and_the_point_complete():
    with pytest.raises(MatrixOpError, match="Declare"):
        run("jacobian", M([sp.Symbol("x")]), symbols=[], variables="x")
    with pytest.raises(MatrixOpError, match="give a value for y"):
        run("jacobian", M([x, y]), symbols=["x", "y"], variables="x, y", point="x=1")
    with pytest.raises(MatrixOpError, match="single column"):
        run("jacobian", M([[x, y], [y, x]]), symbols=["x", "y"], variables="x, y")


def test_the_hessian_classifies_critical_points_correctly():
    r = ok(run("hessian", M([x ** 3 - 3 * x + y ** 2]), symbols=["x", "y"], variables="x, y"))
    kinds = {(c["point"][x], c["point"][y]): c["kind"] for c in r.outputs["critical_points"]}
    assert "MINIMUM" in kinds[(1, 0)] and "SADDLE" in kinds[(-1, 0)]
    saddle = ok(run("hessian", M([x * y]), symbols=["x", "y"], variables="x, y"))
    assert "SADDLE" in saddle.outputs["critical_points"][0]["kind"]
    flat = ok(run("hessian", M([x ** 4 + y ** 2]), symbols=["x", "y"], variables="x, y"))
    assert "inconclusive" in flat.outputs["critical_points"][0]["kind"]


def test_the_hessian_needs_a_scalar_function():
    with pytest.raises(MatrixOpError, match="1 × 1"):
        run("hessian", M([x, y]), symbols=["x", "y"], variables="x, y")


# ------------------------------------------------------------------------------------------ d/dt and integrals

def test_the_derivative_of_a_rotation_matrix_and_jacobis_formula():
    rot = M([[sp.cos(t), -sp.sin(t)], [sp.sin(t), sp.cos(t)]])
    r = ok(run("diff_matrix", rot, symbols=["t"], var="t", order=1))
    assert r.outputs["derivative"] == M([[-sp.sin(t), -sp.cos(t)], [sp.cos(t), -sp.sin(t)]])
    assert any("d(det A)/dt" in c.label for c in r.checks.checks) and any("d(A⁻¹)/dt" in c.label for c in r.checks.checks)


def test_the_product_rule_respects_the_order_of_noncommuting_matrices():
    a, b = M([[1, t], [0, 1]]), M([[t, 0], [1, t ** 2]])
    r = ok(run("diff_matrix", a, b, symbols=["t"], var="t"))
    da, db = a.diff(t), b.diff(t)
    assert r.outputs["product_derivative"] == (da * b + a * db).applyfunc(sp.expand) or (r.outputs["product_derivative"] - (da * b + a * db)).applyfunc(sp.simplify).is_zero_matrix
    assert (r.outputs["product_derivative"] - (da * b + db * a)).applyfunc(sp.simplify) != sp.zeros(2, 2)        # B'A would be the wrong order


def test_second_derivatives_and_errors():
    r = ok(run("diff_matrix", M([[t ** 3, sp.exp(t)]]), symbols=["t"], var="t", order=2))
    assert r.outputs["derivative"] == M([[6 * t, sp.exp(t)]])
    with pytest.raises(MatrixOpError, match="exactly one"):
        run("diff_matrix", M([[t]]), symbols=["t", "x"], var="t, x")


def test_indefinite_and_definite_matrix_integrals_with_quadrature_checks():
    a = M([[t, 1], [sp.exp(t), sp.cos(t)]])
    ind = ok(run("integrate_matrix", a, symbols=["t"], var="t"))
    assert ind.outputs["integral"] == M([[t ** 2 / 2, t], [sp.exp(t), sp.sin(t)]])
    d = ok(run("integrate_matrix", a, symbols=["t"], var="t", lower="0", upper="1"))
    assert d.outputs["integral"] == M([[sp.Rational(1, 2), 1], [sp.E - 1, sp.sin(1)]])
    assert any("quadrature" in c.label for c in d.checks.checks)
    with pytest.raises(MatrixOpError, match="both limits"):
        run("integrate_matrix", a, symbols=["t"], var="t", lower="0")


def test_an_integral_with_no_closed_form_is_reported_not_faked():
    with pytest.raises(MatrixOpError, match="No closed form"):
        run("integrate_matrix", M([[sp.exp(t ** 3) * sp.sin(t ** 2 + sp.log(t))]]), symbols=["t"], var="t")


# ------------------------------------------------------------------------------------------ eigenvalues vs parameter

def test_a_hopf_crossing_is_found_at_the_right_parameter_value():
    r = ok(run("eig_sweep", M([[mu, -1], [1, mu]]), symbols=["mu"], var="mu", minimum=-2.0, maximum=2.0, points=400))
    assert len(r.outputs["crossings"]) == 1
    root, lead, _ = r.outputs["crossings"][0]
    assert abs(root) < 1e-9 and abs(abs(lead.imag) - 1) < 1e-6
    assert any("complex pair" in desc or "complex pair" in latex for desc, latex in r.steps)


def test_a_real_eigenvalue_crossing_zero_and_the_no_change_case():
    r = ok(run("eig_sweep", M([[mu, 1], [1, -1]]), symbols=["mu"], var="mu", minimum=-2.0, maximum=2.0))
    assert len(r.outputs["crossings"]) == 1 and abs(r.outputs["crossings"][0][0] - (-1)) < 1e-6      # det = -mu - 1 changes sign at mu = -1
    quiet = ok(run("eig_sweep", M([[-1 - mu ** 2, 0], [0, -2]]), symbols=["mu"], var="mu", minimum=-1.0, maximum=1.0))
    assert quiet.outputs["crossings"] == []


def test_sweep_errors():
    with pytest.raises(MatrixOpError, match="does not contain"):
        run("eig_sweep", M([[1, 2], [3, 4]]), symbols=["mu"], var="mu")
    with pytest.raises(MatrixOpError, match="smaller"):
        run("eig_sweep", M([[mu, 0], [0, 1]]), symbols=["mu"], var="mu", minimum=2.0, maximum=1.0)


# ------------------------------------------------------------------------------------------ classification

@pytest.mark.parametrize("eigs, kind", [([-1, -2], "stable node"), ([1, 2], "unstable node"), ([1, -1], "saddle"), ([-1 + 2j, -1 - 2j], "stable spiral (focus)"),
                                        ([1 + 2j, 1 - 2j], "unstable spiral (focus)"), ([1j, -1j], "centre"), ([0, -1], "non-isolated equilibria")])
def test_the_two_by_two_classification_table(eigs, kind):
    assert classify_equilibrium(np.array(eigs))[0] == kind


def test_a_repeated_eigenvalue_is_a_star_only_when_the_matrix_is_scalar():
    assert classify_equilibrium(np.array([-1.0, -1.0]), -np.eye(2))[0] == "stable star node"
    assert classify_equilibrium(np.array([-1.0, -1.0]), np.array([[-1.0, 1.0], [0.0, -1.0]]))[0] == "stable degenerate (improper) node"


def test_higher_dimensional_stability():
    assert classify_equilibrium(np.array([-1, -2, -3]))[0] == "asymptotically stable"
    assert classify_equilibrium(np.array([-1, 0.5, -3]))[0] == "unstable"
    assert classify_equilibrium(np.array([-1, 0, -3]))[0] == "marginal (neutral)"


# ------------------------------------------------------------------------------------------ x' = A x

def test_the_scalar_decay_has_the_exact_exponential_solution():
    r = ok(run("linear_ode", M([[-1]]), M([2])))
    assert sp.simplify(r.outputs["solution"][0] - 2 * sp.exp(-sp.Symbol("t", real=True))) == 0
    assert np.allclose(r.outputs["X"][:, 0], 2 * np.exp(-r.outputs["t_values"]), atol=1e-8)


def test_a_spiral_sink_and_a_saddle_are_classified_and_the_solution_is_verified():
    sink = ok(run("linear_ode", M([[-1, 2], [-2, -1]]), M([1, 0])))
    assert sink.outputs["classification"] == "stable spiral (focus)" and "phase" in sink.figures
    saddle = ok(run("linear_ode", M([[1, 0], [0, -2]]), M([1, 1])))
    assert saddle.outputs["classification"] == "saddle"


def test_the_forced_system_relaxes_to_the_equilibrium():
    r = ok(run("linear_ode", M([[-2, 0], [0, -3]]), M([0, 0]), forcing="4, 6", t_end=12.0))
    assert r.outputs["equilibrium"] == M([2, 2]) and np.allclose(r.outputs["X"][-1], [2, 2], atol=1e-6)


def test_without_an_initial_condition_the_general_solution_is_given():
    r = ok(run("linear_ode", M([[0, 1], [-2, -3]])))
    assert "solution" not in r.outputs and any("General solution" in d for d, _ in r.steps)


def test_a_defective_system_is_flagged_and_a_large_one_solved_numerically():
    d = ok(run("linear_ode", M([[-1, 1], [0, -1]]), M([0, 1]), t_end=8.0))
    assert d.outputs["classification"] == "stable degenerate (improper) node"
    big = np.diag(np.arange(-8, 0, 1.0)) + 0.1 * np.ones((8, 8))
    r = ok(run("linear_ode", M(big.tolist()), M([1] * 8)))
    assert not r.exact or r.outputs["X"].shape == (200, 8)


def test_ode_input_validation():
    with pytest.raises(MatrixOpError, match="initial condition"):
        run("linear_ode", M([[1, 0], [0, 1]]), M([1, 2, 3]))
    with pytest.raises(MatrixOpError, match="2 entries"):
        run("linear_ode", M([[1, 0], [0, 1]]), M([1, 2]), forcing="1, 2, 3")


# ------------------------------------------------------------------------------------------ higher order and A(t)

def test_the_damped_oscillator_through_its_companion_matrix():
    r = ok(run("companion_ode", coeffs="1, 3, 2", initial="1, 0"))
    tt = sp.Symbol("t", real=True)
    assert sp.simplify(r.outputs["y"] - (2 * sp.exp(-tt) - sp.exp(-2 * tt))) == 0
    assert r.outputs["companion"] == M([[0, 1], [-2, -3]])


def test_repeated_roots_give_the_t_exp_term_and_complex_roots_the_sine():
    tt = sp.Symbol("t", real=True)
    rep = ok(run("companion_ode", coeffs="1, 2, 1", initial="1, 1"))
    assert sp.simplify(rep.outputs["y"] - (1 + 2 * tt) * sp.exp(-tt)) == 0
    osc = ok(run("companion_ode", coeffs="1, 0, 4", initial="0, 2"))
    assert sp.simplify(osc.outputs["y"] - sp.sin(2 * tt)) == 0 and osc.outputs["classification"] == "centre"


def test_companion_input_validation():
    with pytest.raises(MatrixOpError, match="leading"):
        run("companion_ode", coeffs="0, 1, 2", initial="1, 0")
    with pytest.raises(MatrixOpError, match="initial values"):
        run("companion_ode", coeffs="1, 3, 2", initial="1")


def test_a_commuting_time_dependent_system_has_a_closed_form_and_a_noncommuting_one_does_not():
    comm = ok(run("time_varying_ode", M([[0, t], [-t, 0]]), M([1, 0]), symbols=["t"]))
    tt = sp.Symbol("t")
    assert "solution" in comm.outputs and sp.simplify(comm.outputs["solution"][0] - sp.cos(tt ** 2 / 2)) == 0
    non = ok(run("time_varying_ode", M([[0, 1], [-t, 0]]), M([1, 0]), symbols=["t"]))
    assert "solution" not in non.outputs and any("does not commute" in n for n in non.notes)


def test_the_time_varying_system_must_depend_on_t():
    with pytest.raises(MatrixOpError, match="depend on t"):
        run("time_varying_ode", M([[0, 1], [-1, 0]]), M([1, 0]))
    with pytest.raises(MatrixOpError, match="Only t may"):
        run("time_varying_ode", M([[0, t * x], [-1, 0]]), M([1, 0]), symbols=["t", "x"])
