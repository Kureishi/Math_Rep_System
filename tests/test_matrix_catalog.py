"""Matrix workbench: the catalogue as a whole. Every registered operation must have a working sample input here, so adding an
operation without exercising it fails this file. Each sample must run, produce checks, and have them all pass."""
import numpy as np
import pytest
import sympy as sp

from math_rep.modules import matrix_catalog
from math_rep.modules.matrix_core import from_numpy
from math_rep.modules.matrix_framework import CATEGORIES, OPERATIONS, MatrixOpError, by_category, run_operation

M = sp.Matrix
x, y, t, mu = sp.symbols("x y t mu")
A3 = M([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
SYM = M([[2, 1], [1, 2]])
DATA = from_numpy(np.random.default_rng(0).normal(size=(12, 3)))
HALF = sp.Rational(1, 2)
CHAIN = M([[HALF, HALF, 0], [HALF, 0, HALF], [0, HALF, HALF]])

# key -> (A, B, parameters, declared symbols)
SAMPLES = {
    "add": (SYM, SYM, {}, []), "subtract": (SYM, SYM, {}, []), "multiply": (A3, A3, {}, []), "scalar": (SYM, None, {"k": "3"}, []), "power": (SYM, None, {"n": 4}, []),
    "hadamard": (SYM, SYM, {}, []), "kron": (SYM, SYM, {}, []), "transpose": (A3, None, {}, []), "conj_transpose": (M([[1, sp.I]]), None, {}, []),
    "trace": (A3, None, {}, []), "determinant": (A3, None, {}, []), "norms": (A3, None, {}, []), "rref": (A3, None, {}, []), "rank": (A3, None, {}, []),
    "inverse": (A3, None, {}, []), "subspaces": (A3, None, {}, []), "properties": (SYM, None, {}, []),
    "solve": (A3, M([8, -11, -3]), {}, []), "lstsq": (M([[1, 1], [1, 2], [1, 3]]), M([1, 2, 2]), {}, []),
    "eigen": (SYM, None, {}, []), "jordan": (M([[2, 1], [0, 2]]), None, {}, []), "lu": (A3, None, {}, []), "qr": (A3, None, {}, []), "cholesky": (M([[4, 2], [2, 3]]), None, {}, []),
    "svd": (A3, None, {"k": 1}, []), "pinv": (M([[1, 2], [3, 4], [5, 6]]), None, {}, []), "gram_schmidt": (A3, None, {}, []),
    "function": (SYM, None, {"f": "exp", "t": "1"}, []), "definiteness": (SYM, None, {}, []), "change_basis": (SYM, M([[1, 1], [1, -1]]), {}, []),
    "markov": (CHAIN, None, {"steps": 5, "start": ""}, []), "normal_modes": (SYM, None, {}, []), "pca": (DATA, None, {"k": 2, "standardize": False}, []),
    "jacobian": (M([x ** 2 * y, x + y]), None, {"variables": "x, y", "point": ""}, ["x", "y"]), "hessian": (M([x ** 2 + y ** 2]), None, {"variables": "x, y"}, ["x", "y"]),
    "diff_matrix": (M([[t, t ** 2]]), None, {"var": "t", "order": 1}, ["t"]), "integrate_matrix": (M([[t, 1]]), None, {"var": "t", "lower": "", "upper": ""}, ["t"]),
    "eig_sweep": (M([[mu, 1], [-1, mu]]), None, {"var": "mu", "minimum": -1.0, "maximum": 1.0, "points": 60}, ["mu"]),
    "linear_ode": (M([[-1, 2], [-2, -1]]), M([1, 0]), {}, []), "companion_ode": (None, None, {"coeffs": "1, 3, 2", "initial": "1, 0"}, []),
    "time_varying_ode": (M([[0, t], [-t, 0]]), M([1, 0]), {}, ["t"]),
}


def test_every_registered_operation_has_a_sample_and_every_sample_an_operation():
    assert set(SAMPLES) == set(OPERATIONS)


@pytest.mark.parametrize("key", sorted(SAMPLES))
def test_every_operation_runs_and_all_its_checks_pass(key):
    a, b, params, symbols = SAMPLES[key]
    res = run_operation(key, a, b, params, symbols=symbols)
    failed = [(c.label, c.detail) for c in res.checks.checks if not c.passed]
    assert not failed, failed
    assert res.checks.checks and res.title
    assert res.equations or res.steps, "a result must show its working or the operation it performed"
    assert isinstance(res.exact, bool)


@pytest.mark.parametrize("key", sorted(OPERATIONS))
def test_every_operation_rejects_missing_inputs_with_a_message_not_a_traceback(key):
    op = OPERATIONS[key]
    if op.arity == 0:
        return
    with pytest.raises(MatrixOpError):
        run_operation(key, None, None, {})


def test_the_catalogue_is_grouped_into_the_declared_categories_without_duplicates():
    groups = by_category()
    assert [c for c, _ in groups] == [c for c in CATEGORIES if c in dict(groups)]
    keys = [o.key for _, ops in groups for o in ops]
    assert len(keys) == len(set(keys)) == len(OPERATIONS)
    labels = [o.label for _, ops in groups for o in ops]
    assert len(labels) == len(set(labels))


def test_importing_the_catalogue_registers_everything_from_a_cold_start():
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-c", "import math_rep.modules.matrix_catalog as c; print(len(c.OPERATIONS))"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and int(out.stdout.strip()) == len(matrix_catalog.OPERATIONS)


def test_the_mathematics_modules_do_not_import_streamlit():
    import pathlib
    for p in pathlib.Path(matrix_catalog.__file__).parent.glob("matrix_*.py"):
        text = p.read_text(encoding="utf-8")
        assert "import streamlit" not in text and "from streamlit" not in text, p.name
