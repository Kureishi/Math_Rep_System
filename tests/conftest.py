"""
Shared fixtures for the test suite.

FakeClient stands in for LMStudioClient so tests never need a live LM
Studio server -- it routes based on distinctive phrases in the system
prompt (the same routing technique used throughout manual testing while
building this app), and can be pointed at a custom extraction payload via
`payload_json`.
"""
import os

# One BLAS/OpenMP thread per process. This must be set before NumPy is first imported, which is why it is the first thing in the first conftest. With pytest-xdist (`-n auto`)
# every worker would otherwise start a thread pool as large as the machine, so N workers run N x cores threads: tests slow down by orders of magnitude and, on Windows,
# a worker can die inside the BLAS library. setdefault: an explicit setting in the environment (for example from CI) wins.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pytest  # noqa: E402
from hypothesis import settings as _hypothesis_settings  # noqa: E402

# Hypothesis' default 200ms per-example deadline is wrong for this suite.
# Nearly every property test drives SymPy, whose first call on a fresh
# expression shape populates internal caches (a cold call can take 3x+
# what the identical warm call does) -- so the deadline fails
# nondeterministically depending on runner load and example order, and
# Hypothesis then reports it as a FlakyFailure ("failed on the first call
# but not a subsequent one"). Observed for real:
# test_is_exactly_zero_rejects_genuinely_nonzero_polynomial took 256ms cold
# vs 76ms warm. The deadline is a timing check, not a correctness check
# (correctness is what the property assertions test), so it's disabled
# suite-wide rather than played whack-a-mole with a bigger number per test.
# Each test's own @settings(max_examples=...) still applies on top of this.
_hypothesis_settings.register_profile("math_rep_system", deadline=None)
_hypothesis_settings.load_profile("math_rep_system")


class FakeClient:
    """A stand-in LLM client. Routes by looking for phrases that only
    appear in one specific system prompt in the real app, so it can tell
    apart extraction / narration / scenario / independent-cross-check
    calls without any special-casing from the caller."""

    def __init__(self, payload_json: str = "{}", final_answers: dict[str, float] | None = None,
                 narration: str | None = None, scenarios: str | None = None, worksheet: str | None = None):
        self.payload_json = payload_json
        self.final_answers = final_answers or {}
        self.narration = narration or '["step explanation"]'
        self.scenarios = scenarios or '[{"scenario": "test scenario", "mapping": "x -> y"}]'
        self.worksheet = worksheet or '["generated worksheet problem text"]'
        self.calls: list[tuple[str, str]] = []  # (system, user) log, for call-count assertions

    def chat(self, system: str, user: str, temperature: float = 0.0,
              json_mode: bool = False, model: str | None = None) -> str:
        self.calls.append((system, user))
        combined = system + user
        if "FINAL_NUMERIC_ANSWER" in combined:
            if not self.final_answers:
                return "FINAL_NUMERIC_ANSWER[x]: 0"
            return "\n".join(f"FINAL_NUMERIC_ANSWER[{k}]: {v}" for k, v in self.final_answers.items())
        if "explain math steps" in system.lower():
            return self.narration
        if "worksheet" in system.lower():
            return self.worksheet
        if "creative but mathematically" in system.lower():
            return self.scenarios
        return self.payload_json

    def list_models(self):
        return ["fake-model"]

    def is_available(self):
        return True, "Connected (fake)."


@pytest.fixture
def fake_client_factory():
    """Returns the FakeClient class itself so tests can construct
    instances with custom payload_json/final_answers per test."""
    return FakeClient


# ---------------------------------------------------------------- sample payloads

KINEMATICS_JSON = """{
  "problem_domain": "kinematics",
  "problem_type": "algebraic",
  "variables": [
    {"symbol": "v", "meaning": "final velocity", "known_value": "20", "unit": "m/s"},
    {"symbol": "u", "meaning": "initial velocity", "known_value": "8", "unit": "m/s"},
    {"symbol": "t", "meaning": "time elapsed", "known_value": "6", "unit": "s"},
    {"symbol": "a", "meaning": "acceleration", "known_value": null, "unit": "m/s^2"}
  ],
  "equations": [
    {"name": "kinematic velocity equation", "kind": "equation",
     "expression": "Eq(v, u + a*t)", "derivation": "final velocity equals initial velocity plus acceleration times time"}
  ],
  "solve_for": ["a"],
  "assumptions": ["acceleration is uniform (constant)"]
}"""

KINEMATICS_TWO_TARGET_JSON = """{
  "problem_domain": "kinematics",
  "problem_type": "algebraic",
  "variables": [
    {"symbol": "v", "meaning": "final velocity", "known_value": "20", "unit": "m/s"},
    {"symbol": "u", "meaning": "initial velocity", "known_value": "8", "unit": "m/s"},
    {"symbol": "t", "meaning": "time elapsed", "known_value": "6", "unit": "s"},
    {"symbol": "a", "meaning": "acceleration", "known_value": null, "unit": "m/s^2"},
    {"symbol": "d", "meaning": "distance traveled", "known_value": null, "unit": "m"}
  ],
  "equations": [
    {"name": "final velocity equation", "kind": "equation", "expression": "Eq(v, a*t + u)", "derivation": "x"},
    {"name": "displacement equation", "kind": "equation", "expression": "Eq(d, 0.5*a*t**2 + t*u)", "derivation": "x"}
  ],
  "solve_for": ["a", "d"],
  "assumptions": ["acceleration is uniform"]
}"""

KINEMATICS_BUGGY_JSON = """{
  "problem_domain": "kinematics",
  "problem_type": "algebraic",
  "variables": [
    {"symbol": "v", "meaning": "final velocity", "known_value": "20", "unit": "m/s"},
    {"symbol": "u", "meaning": "initial velocity", "known_value": "8", "unit": "m/s"},
    {"symbol": "t", "meaning": "time elapsed", "known_value": "6", "unit": "s"},
    {"symbol": "a", "meaning": "acceleration", "known_value": null, "unit": "m/s^2"}
  ],
  "equations": [
    {"name": "kinematic velocity equation (missing *t)", "kind": "equation",
     "expression": "Eq(v, u + a)", "derivation": "WRONG on purpose: missing the *t term"}
  ],
  "solve_for": ["a"],
  "assumptions": []
}"""

INEQUALITY_JSON = """{
  "problem_domain": "speed limit constraint",
  "problem_type": "algebraic",
  "variables": [
    {"symbol": "v", "meaning": "speed", "known_value": null, "unit": "mph"},
    {"symbol": "limit", "meaning": "posted speed limit", "known_value": "65", "unit": "mph"}
  ],
  "equations": [
    {"name": "speed constraint", "kind": "inequality", "expression": "v <= limit", "derivation": "x"}
  ],
  "solve_for": ["v"],
  "assumptions": []
}"""

ODE_JSON = """{
  "problem_domain": "radioactive decay",
  "problem_type": "ode",
  "independent_variable": "t",
  "variables": [
    {"symbol": "N", "meaning": "remaining mass", "known_value": null, "unit": "g", "is_function": true},
    {"symbol": "t", "meaning": "time", "known_value": null, "unit": "years", "is_function": false},
    {"symbol": "k", "meaning": "decay constant", "known_value": "0.1", "unit": "1/year", "is_function": false}
  ],
  "equations": [
    {"name": "decay ODE", "kind": "ode", "expression": "Eq(Derivative(N(t), t), -k*N(t))",
     "derivation": "rate of decay proportional to remaining mass"}
  ],
  "initial_conditions": [{"expression": "N(0)", "value": "500"}],
  "solve_for": ["N"],
  "assumptions": ["continuous decay"]
}"""


COUPLED_ODE_JSON = """{
  "problem_domain": "decay chain",
  "problem_type": "ode",
  "independent_variable": "t",
  "variables": [
    {"symbol": "A", "meaning": "parent isotope", "known_value": null, "unit": "g", "is_function": true},
    {"symbol": "B", "meaning": "daughter isotope", "known_value": null, "unit": "g", "is_function": true},
    {"symbol": "t", "meaning": "time", "known_value": null, "unit": "years", "is_function": false},
    {"symbol": "k1", "meaning": "A decay rate", "known_value": "0.5", "unit": "1/year", "is_function": false},
    {"symbol": "k2", "meaning": "B decay rate", "known_value": "0.2", "unit": "1/year", "is_function": false}
  ],
  "equations": [
    {"name": "A decay", "kind": "ode", "expression": "Eq(Derivative(A(t), t), -k1*A(t))", "derivation": "x"},
    {"name": "B production/decay", "kind": "ode",
     "expression": "Eq(Derivative(B(t), t), k1*A(t) - k2*B(t))", "derivation": "x"}
  ],
  "initial_conditions": [
    {"expression": "A(0)", "value": "1000"},
    {"expression": "B(0)", "value": "0"}
  ],
  "solve_for": ["A", "B"],
  "assumptions": []
}"""

MULTI_CONSTRAINT_JSON = """{
  "problem_domain": "resource allocation",
  "problem_type": "algebraic",
  "variables": [
    {"symbol": "x", "meaning": "units of product A", "known_value": null, "unit": null},
    {"symbol": "y", "meaning": "units of product B", "known_value": null, "unit": null}
  ],
  "equations": [
    {"name": "budget constraint", "kind": "inequality", "expression": "x + y <= 10", "derivation": "x"},
    {"name": "time constraint", "kind": "inequality", "expression": "2*x + y <= 15", "derivation": "x"},
    {"name": "x non-negative", "kind": "inequality", "expression": "x >= 0", "derivation": "x"},
    {"name": "y non-negative", "kind": "inequality", "expression": "y >= 0", "derivation": "x"}
  ],
  "solve_for": [],
  "assumptions": []
}"""


@pytest.fixture
def kinematics_json():
    return KINEMATICS_JSON


RECURRENCE_JSON = """{
  "problem_domain": "savings", "problem_type": "recurrence", "independent_variable": "n",
  "variables": [
    {"symbol": "a", "meaning": "balance", "known_value": null, "unit": "USD", "is_function": true},
    {"symbol": "n", "meaning": "year", "known_value": null, "unit": null, "is_function": false}
  ],
  "equations": [
    {"name": "annual deposit", "kind": "recurrence", "expression": "Eq(a(n+1), a(n) + 500)", "derivation": "x"}
  ],
  "initial_conditions": [{"expression": "a(0)", "value": "1000"}],
  "solve_for": ["a"], "assumptions": []
}"""

PIECEWISE_JSON = """{
  "problem_domain": "tax", "problem_type": "algebraic",
  "variables": [
    {"symbol": "x", "meaning": "income", "known_value": "15000", "unit": "USD"},
    {"symbol": "tax", "meaning": "tax owed", "known_value": null, "unit": "USD"}
  ],
  "equations": [
    {"name": "tax bracket", "kind": "equation",
     "expression": "Eq(tax, Piecewise((0.1*x, x <= 10000), (0.2*x - 1000, True)))", "derivation": "x"}
  ],
  "solve_for": ["tax"], "assumptions": []
}"""

OPTIMIZATION_UNCONSTRAINED_JSON = """{
  "problem_domain": "min quadratic", "problem_type": "algebraic",
  "variables": [{"symbol": "x", "meaning": "x", "known_value": null, "unit": null}],
  "equations": [],
  "objective": {"expression": "x**2 - 4*x + 7", "direction": "minimize", "optimize_over": ["x"]},
  "solve_for": ["x"], "assumptions": []
}"""

OPTIMIZATION_CONSTRAINED_JSON = """{
  "problem_domain": "min surface area", "problem_type": "algebraic",
  "variables": [
    {"symbol": "r", "meaning": "radius", "known_value": null, "unit": null},
    {"symbol": "h", "meaning": "height", "known_value": null, "unit": null},
    {"symbol": "V", "meaning": "volume", "known_value": "100", "unit": null}
  ],
  "equations": [
    {"name": "volume", "kind": "equation", "expression": "Eq(V, pi*r**2*h)", "derivation": "x"}
  ],
  "objective": {"expression": "2*pi*r**2 + 2*pi*r*h", "direction": "minimize", "optimize_over": ["r"]},
  "solve_for": ["r"], "assumptions": []
}"""


@pytest.fixture
def kinematics_two_target_json():
    return KINEMATICS_TWO_TARGET_JSON


@pytest.fixture
def kinematics_buggy_json():
    return KINEMATICS_BUGGY_JSON


@pytest.fixture
def inequality_json():
    return INEQUALITY_JSON


@pytest.fixture
def ode_json():
    return ODE_JSON


@pytest.fixture
def coupled_ode_json():
    return COUPLED_ODE_JSON


@pytest.fixture
def multi_constraint_json():
    return MULTI_CONSTRAINT_JSON


@pytest.fixture
def recurrence_json():
    return RECURRENCE_JSON


@pytest.fixture
def piecewise_json():
    return PIECEWISE_JSON


@pytest.fixture
def optimization_unconstrained_json():
    return OPTIMIZATION_UNCONSTRAINED_JSON


@pytest.fixture
def optimization_constrained_json():
    return OPTIMIZATION_CONSTRAINED_JSON


# ------------------------------------------------------------------------------------------ optional: audit every multi-panel figure the tests build
# MRS_AUDIT_FIGURES=1 pytest tests/test_*plots*.py   -> modules/layout_audit.py is run, at three page widths, on every figure made with make_subplots during the run, and the
# likely problems are written to figure_layout_audit.txt (and listed in the terminal summary). Off by default: it keeps every figure alive.
import os as _os

if _os.environ.get("MRS_AUDIT_FIGURES"):
    import plotly.subplots as _subplots

    _AUDITED: list = []
    _real_make_subplots = _subplots.make_subplots

    def _recording_make_subplots(*args, **kwargs):
        fig = _real_make_subplots(*args, **kwargs)
        _AUDITED.append((_current_test(), fig))
        return fig

    def _current_test() -> str:
        return _os.environ.get("PYTEST_CURRENT_TEST", "?").split(" ")[0]

    _subplots.make_subplots = _recording_make_subplots
    for _mod in ("math_rep.modules.plotter", "math_rep.modules.sm_plots", "math_rep.modules.discover_plots", "math_rep.modules.showcase_plots", "math_rep.modules.mcmc_plots", "math_rep.modules.circuits_plots",
                 "math_rep.modules.dynamics_plots", "math_rep.modules.chemistry_plots", "math_rep.modules.quantum_plots", "math_rep.modules.waves_plots"):
        try:
            __import__(_mod)
            if hasattr(__import__(_mod, fromlist=["x"]), "make_subplots"):
                setattr(__import__(_mod, fromlist=["x"]), "make_subplots", _recording_make_subplots)
        except Exception:                                                        # noqa: BLE001 -- an optional dev tool must never break the suite
            pass


def pytest_terminal_summary(terminalreporter):
    if not _os.environ.get("MRS_AUDIT_FIGURES"):
        return
    from math_rep.modules import layout_audit
    seen: dict[tuple, str] = {}
    for test, fig in _AUDITED:
        layout_audit.fit_subplot_titles(fig)                      # as ui.a11y.show_figure does before drawing
        for width_name, issues in layout_audit.audit_all_widths(fig).items():
            for issue in issues:
                seen.setdefault((str(issue), width_name), test)
    lines = [f"[{w}] {i}   (built in {t})" for (i, w), t in sorted(seen.items(), key=lambda kv: (kv[0][1], kv[0][0]))]
    from pathlib import Path
    Path("figure_layout_audit.txt").write_text(f"{len(_AUDITED)} multi-panel figures audited\n" + "\n".join(lines) + "\n", encoding="utf-8")
    terminalreporter.write_line(f"figure layout audit: {len(_AUDITED)} figures, {len(lines)} likely problem(s) (see figure_layout_audit.txt)")
