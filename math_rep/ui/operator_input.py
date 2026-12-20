"""
A matrix (operator) input shared by the Optics and Quantum-information pages.

The person either TYPES the matrix (any of the paste formats the Matrix workbench reads: [[0,1],[1,0]], MATLAB, LaTeX, rows, entries
such as `1/sqrt(2)` or `I`) or picks one of the matrices already defined in the Matrix workbench, so a matrix built there (a
Hamiltonian, a Jones matrix) is one selection away. A matrix that cannot be read is explained next to the field and the caller gets
None, never an exception.
"""
import numpy as np
import streamlit as st

from math_rep.modules import matrix_core as mc
from math_rep.modules.qinfo_core import QInfoError, parse_operator, split_matrices

TYPE_IT = "(type it below)"


def workbench_names() -> list[str]:
    """The names of the matrices currently defined in the Matrix workbench (empty if it has not been opened)."""
    store = st.session_state.get("mx_matrices")
    return list(store) if isinstance(store, dict) else []


def _from_workbench(name: str) -> np.ndarray:
    from math_rep.ui import matrix_inputs as mi
    mi.init_state()
    m = mi.parse_matrix(name)
    return np.asarray(mc.to_numpy(m), dtype=complex)


def operator_field(label: str, key: str, default: str, *, dim: int | None = None, what: str = "operator", height: int = 90, help: str | None = None) -> np.ndarray | None:
    """Draw the field and return the matrix (complex NumPy array), or None if it cannot be read (the reason is shown)."""
    names = workbench_names()
    source = TYPE_IT
    if names:
        source = st.selectbox(f"{label} — source", [TYPE_IT, *names], key=f"{key}_source", help="Take a matrix from the Matrix workbench instead of typing one.")
    try:
        if source != TYPE_IT:
            m = _from_workbench(source)
            if m.ndim != 2 or m.shape[0] != m.shape[1]:
                raise QInfoError(f"Workbench matrix {source} is not square.")
            if dim is not None and m.shape[0] != dim:
                raise QInfoError(f"Workbench matrix {source} is {m.shape[0]} × {m.shape[0]}; this needs {dim} × {dim}.")
            return m
    except (mc.MatrixInputError, QInfoError) as exc:
        st.error(f"{label}: {exc}")
        return None
    text = st.text_area(label, value=default, key=key, height=height, help=help or "Rows of entries, e.g. [[0, 1], [1, 0]]; entries may be 1/sqrt(2), I, pi, …")
    try:
        return parse_operator(text, dim, what)
    except QInfoError as exc:
        st.error(f"{label}: {exc}")
        return None


def operator_list_field(label: str, key: str, default: str, *, dim: int | None = None, what: str = "operator", height: int = 160) -> list[np.ndarray] | None:
    """Several matrices separated by a blank line (Kraus operators, jump operators)."""
    text = st.text_area(label, value=default, key=key, height=height, help="Separate the matrices with a blank line.")
    try:
        return split_matrices(text, dim, what)
    except QInfoError as exc:
        st.error(f"{label}: {exc}")
        return None
