"""Small helpers shared by the electromagnetism pages (ui/em*.py)."""
from collections.abc import Callable
from typing import Any

import numpy as np
import streamlit as st

from math_rep.modules.em_common import EMError

CACHE_KEY = "em_cache"
CACHE_SIZE = 12


def num(label: str, key: str, value: float, lo: float | None = None, hi: float | None = None, **kw: Any) -> float:
    return float(st.number_input(label, min_value=lo, max_value=hi, value=float(value), key=key, format="%.6g", **kw))


def cached(token: tuple, compute: Callable[[], Any]) -> Any:
    """Compute once per distinct input: a small per-session cache, so changing an unrelated widget does not repeat a multi-second check."""
    cache: dict = st.session_state.setdefault(CACHE_KEY, {})
    if token in cache:
        return cache[token]
    value = compute()
    cache[token] = value
    while len(cache) > CACHE_SIZE:
        cache.pop(next(iter(cache)))
    return value


def persisted(key: str, label: str, compute: Callable[[], Any], help: str | None = None) -> Any | None:
    """A run button for a heavy computation: the result is kept in session_state, because a button is True only on the rerun it causes."""
    if st.button(label, key=f"{key}_run", help=help):
        try:
            with st.spinner("Computing…"):
                st.session_state[f"{key}_result"] = compute()
        except EMError as exc:
            st.session_state[f"{key}_result"] = None
            st.error(str(exc))
    return st.session_state.get(f"{key}_result")


def vec_text(label: str, key: str, default: str, help: str | None = None) -> str:
    return st.text_input(label, value=default, key=key, help=help or "three numbers separated by commas")


def fmt_vec(v: np.ndarray, unit: str = "", digits: int = 4) -> str:
    return "(" + ", ".join(f"{x:.{digits}g}" for x in v) + ")" + (f" {unit}" if unit else "")
