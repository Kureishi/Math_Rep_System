"""
Matrix workbench: the COMPLETE operation catalogue -- Streamlit-free.

Importing this module imports every module that registers operations (matrix_ops, matrix_decomp, matrix_apps, matrix_calc,
matrix_ode), so `matrix_framework.OPERATIONS` is complete wherever the catalogue is used. The page and the tests import from here
and never from the individual modules, which is what keeps "an operation exists" and "it is on the page" the same fact.
"""
from math_rep.modules import matrix_apps, matrix_calc, matrix_decomp, matrix_ode, matrix_ops  # noqa: F401  (imported for registration)
from math_rep.modules.matrix_framework import CATEGORIES, OPERATIONS, Operation, OpResult, by_category, run_operation  # noqa: F401

__all__ = ["CATEGORIES", "OPERATIONS", "Operation", "OpResult", "by_category", "run_operation"]
