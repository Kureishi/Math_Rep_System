import json

from math_rep.modules.equation_engine import build_model, extract_model
from math_rep.modules.verifier import verify, confidence_label


def test_kinematics_verifies_cleanly(kinematics_json, fake_client_factory):
    model = build_model(json.loads(kinematics_json))
    client = fake_client_factory(final_answers={"a": 2.0})
    report = verify(model, client, "car problem")
    assert report.passed
    assert report.sympy_numeric_answers["a"] == 2.0


def test_buggy_equation_fails_cross_check(kinematics_buggy_json, fake_client_factory):
    """The missing '*t' term makes the derived answer wrong (12 instead of
    2); the independent re-solve (which got the right answer) should catch
    the disagreement."""
    model = build_model(json.loads(kinematics_buggy_json))
    client = fake_client_factory(final_answers={"a": 2.0})
    report = verify(model, client, "car problem")
    assert not report.passed
    cross_check = next(c for c in report.checks if "cross-check" in c.label)
    assert not cross_check.passed


def test_numeric_balance_detects_inconsistency(fake_client_factory):
    """Every symbol is known but the equation doesn't actually balance --
    should fail even without an independent cross-check being possible."""
    model = build_model({
        "variables": [
            {"symbol": "x", "meaning": "x", "known_value": "5", "unit": None},
            {"symbol": "y", "meaning": "y", "known_value": "10", "unit": None},
        ],
        "equations": [{"name": "bad", "kind": "equation", "expression": "Eq(x, y)", "derivation": "x"}],
        "solve_for": [], "assumptions": [],
    })
    report = verify(model, fake_client_factory(), "x")
    balance_check = next(c for c in report.checks if "Numeric balance" in c.label)
    assert not balance_check.passed


def test_dimensional_check_catches_unit_mismatch(fake_client_factory):
    """distance = velocity is numerically checkable but dimensionally
    nonsensical -- this is the whole point of having a separate check."""
    model = build_model({
        "variables": [
            {"symbol": "d", "meaning": "distance", "known_value": None, "unit": "m"},
            {"symbol": "v", "meaning": "velocity", "known_value": "5", "unit": "m/s"},
        ],
        "equations": [{"name": "wrong dims", "kind": "equation", "expression": "Eq(d, v)", "derivation": "x"}],
        "solve_for": ["d"], "assumptions": [],
    })
    report = verify(model, fake_client_factory(), "x")
    dim_check = next(c for c in report.checks if "Dimensional consistency" in c.label)
    assert not dim_check.passed


def test_dimensional_check_passes_consistent_equation(kinematics_json, fake_client_factory):
    model = build_model(json.loads(kinematics_json))
    report = verify(model, fake_client_factory(final_answers={"a": 2.0}), "x")
    dim_check = next(c for c in report.checks if "Dimensional consistency" in c.label)
    assert dim_check.passed


def test_unrecognized_unit_skips_gracefully_instead_of_crashing(fake_client_factory):
    model = build_model({
        "variables": [{"symbol": "x", "meaning": "widgets", "known_value": "5", "unit": "sprockets"}],
        "equations": [{"name": "trivial", "kind": "equation", "expression": "Eq(x, 5)", "derivation": "x"}],
        "solve_for": [], "assumptions": [],
    })
    report = verify(model, fake_client_factory(), "x")
    assert report.passed  # unresolved unit should be skipped, not treated as a failure


def test_inequality_satisfied(inequality_json, fake_client_factory):
    model = build_model(json.loads(inequality_json))
    # substitute a known v that satisfies v <= limit
    for v in model.variables:
        if v.symbol == "v":
            v.known_value = 55.0
    report = verify(model, fake_client_factory(), "x")
    constraint_check = next(c for c in report.checks if "Constraint satisfied" in c.label)
    assert constraint_check.passed


def test_inequality_violated_fails(inequality_json, fake_client_factory):
    model = build_model(json.loads(inequality_json))
    for v in model.variables:
        if v.symbol == "v":
            v.known_value = 80.0  # exceeds the 65 mph limit
    report = verify(model, fake_client_factory(), "x")
    assert not report.passed
    constraint_check = next(c for c in report.checks if "Constraint satisfied" in c.label)
    assert not constraint_check.passed


def test_ode_solution_verified_symbolically(ode_json, fake_client_factory):
    model = build_model(json.loads(ode_json))
    report = verify(model, fake_client_factory(), "x")
    assert report.passed
    ode_check = next(c for c in report.checks if "ODE solution check" in c.label)
    assert ode_check.passed


def test_confidence_label_buckets():
    assert confidence_label(0.001) == "essentially exact"
    assert confidence_label(0.1) == "comfortable margin"
    assert confidence_label(0.5) == "adequate margin"
    assert confidence_label(0.95) == "borderline -- close to the tolerance limit"


def test_report_confidence_reflects_worst_check(kinematics_json, fake_client_factory):
    model = build_model(json.loads(kinematics_json))
    # exact agreement -> high confidence
    exact_report = verify(model, fake_client_factory(final_answers={"a": 2.0}), "x")
    label, ratio = exact_report.confidence()
    assert label == "essentially exact"

    # 1.8% off against a 2% default tolerance -> should read as borderline
    borderline_report = verify(model, fake_client_factory(final_answers={"a": 2.036}), "x")
    label2, ratio2 = borderline_report.confidence()
    assert borderline_report.passed  # still within tolerance...
    assert label2 == "borderline -- close to the tolerance limit"  # ...but flagged as risky
    assert ratio2 > ratio


def test_two_target_system_solves_and_verifies_both(kinematics_two_target_json, fake_client_factory):
    model = build_model(json.loads(kinematics_two_target_json))
    client = fake_client_factory(final_answers={"a": 2.0, "d": 84.0})
    report = verify(model, client, "x")
    assert report.passed
    assert report.sympy_numeric_answers["a"] == 2.0
    assert report.sympy_numeric_answers["d"] == 84.0


def test_extract_model_end_to_end_with_workspace_context(fake_client_factory):
    """Confirms known_context actually reaches the prompt sent to the model
    -- this was a real bug (workspace values existed but were never wired
    into extraction calls) caught during manual testing."""
    client = fake_client_factory(payload_json=json.dumps({
        "problem_domain": "test", "problem_type": "algebraic",
        "variables": [{"symbol": "d", "meaning": "distance", "known_value": "84", "unit": "m"}],
        "equations": [], "solve_for": [], "assumptions": [],
    }))
    extract_model(client, "using d from the workspace, ...", known_context="- d = 84 m (previously solved)")
    assert len(client.calls) == 1
    _, user_msg = client.calls[0]
    assert "d = 84 m" in user_msg


def test_ode_dimensional_check_passes_when_consistent(ode_json, fake_client_factory):
    model = build_model(json.loads(ode_json))
    report = verify(model, fake_client_factory(), "x")
    dim_check = next(c for c in report.checks if "Dimensional consistency" in c.label)
    assert dim_check.passed


def test_ode_dimensional_check_catches_wrong_rate_constant_unit(fake_client_factory):
    """k given in grams instead of a rate (1/year) -- dN/dt has dimension
    mass/time, but k*N would have dimension mass*mass = mass^2. This is
    exactly the class of unit-mixup a numeric check can't catch, since
    the numbers could still "work" while the physics is nonsense."""
    model = build_model({
        "problem_domain": "decay", "problem_type": "ode", "independent_variable": "t",
        "variables": [
            {"symbol": "N", "meaning": "mass", "known_value": None, "unit": "g", "is_function": True},
            {"symbol": "t", "meaning": "time", "known_value": None, "unit": "years", "is_function": False},
            {"symbol": "k", "meaning": "rate", "known_value": "0.1", "unit": "g", "is_function": False},
        ],
        "equations": [{"name": "decay (bad units)", "kind": "ode",
                       "expression": "Eq(Derivative(N(t), t), -k*N(t))", "derivation": "x"}],
        "initial_conditions": [{"expression": "N(0)", "value": "500"}],
        "solve_for": ["N"], "assumptions": [],
    })
    report = verify(model, fake_client_factory(), "x")
    dim_check = next(c for c in report.checks if "Dimensional consistency" in c.label)
    assert not dim_check.passed
    assert not report.passed


def test_ode_dimensional_check_skips_gracefully_without_units(fake_client_factory):
    model = build_model({
        "problem_domain": "decay", "problem_type": "ode", "independent_variable": "t",
        "variables": [
            {"symbol": "N", "meaning": "mass", "known_value": None, "unit": None, "is_function": True},
            {"symbol": "t", "meaning": "time", "known_value": None, "unit": None, "is_function": False},
            {"symbol": "k", "meaning": "rate", "known_value": "0.1", "unit": None, "is_function": False},
        ],
        "equations": [{"name": "decay (no units)", "kind": "ode",
                       "expression": "Eq(Derivative(N(t), t), -k*N(t))", "derivation": "x"}],
        "initial_conditions": [{"expression": "N(0)", "value": "500"}],
        "solve_for": ["N"], "assumptions": [],
    })
    report = verify(model, fake_client_factory(), "x")
    dim_checks = [c for c in report.checks if "Dimensional consistency" in c.label]
    assert dim_checks == []  # skipped entirely, not treated as a failure
    assert report.passed


def test_solve_sympy_handles_complex_solution_without_crashing():
    """Regression test: a target that solves to a complex number (e.g.
    sqrt of a negative input, describing a physically impossible
    scenario) must be skipped gracefully, not raise TypeError -- found
    by modules/adversarial_testing.py, which discovered this could crash
    verify() for any real problem whose given inputs happen to produce a
    non-real root."""
    from math_rep.modules.verifier import _solve_sympy
    model = build_model({
        "problem_domain": "kinematics", "problem_type": "algebraic",
        "variables": [
            {"symbol": "d", "meaning": "distance", "known_value": "-9", "unit": "m"},
            {"symbol": "t", "meaning": "time", "known_value": None, "unit": "s"},
        ],
        "equations": [{"name": "e", "kind": "equation", "expression": "Eq(t, sqrt(d))", "derivation": ""}],
        "solve_for": ["t"], "assumptions": [],
    })
    assert _solve_sympy(model) == {}  # no crash, and no bogus complex-derived answer either


def test_verify_survives_a_complex_solution_end_to_end(fake_client_factory):
    model = build_model({
        "problem_domain": "kinematics", "problem_type": "algebraic",
        "variables": [
            {"symbol": "d", "meaning": "distance", "known_value": "-9", "unit": "m"},
            {"symbol": "t", "meaning": "time", "known_value": None, "unit": "s"},
        ],
        "equations": [{"name": "e", "kind": "equation", "expression": "Eq(t, sqrt(d))", "derivation": ""}],
        "solve_for": ["t"], "assumptions": [],
    })
    report = verify(model, fake_client_factory(), "x")  # must not raise
    assert "t" not in report.sympy_numeric_answers
