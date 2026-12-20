"""
🧬 Quantum information & open systems -- the page.

  States & entanglement   a state (named, a ket, a typed density matrix, or thermal) → purity, entropy, Bloch vector, the density matrix as a
                          picture, and across a bipartition the entanglement entropy, mutual information, negativity, PPT test, and for two qubits
                          the concurrence, entanglement of formation and CHSH maximum; comparison with a second state; the Werner family scanned;
  Channels                a noisy process as Kraus operators → Choi matrix, Pauli transfer matrix, the image of the Bloch ball, unital?
                          entanglement-breaking? fidelities; composition of two channels;
  Open dynamics           the Lindblad master equation for a qubit, an oscillator, two qubits or any H and jump operators: populations, purity,
                          Bloch trajectory, steady state, the Liouvillian spectrum and relaxation time.

Each result carries the checks that were computed (a density matrix is a density matrix, entropies obey their bounds, a channel is
completely positive and trace preserving, the exponential solution agrees with a direct integration of the master equation, closed
forms where they exist). The mathematics is in modules/qinfo_*.py (Streamlit-free); the page collects inputs and explains errors beside the field.
"""
import json
import math
from typing import Any

import numpy as np
import streamlit as st

from math_rep.modules import matrix_core as mc
from math_rep.modules import matrix_links as ml
from math_rep.modules import matrix_plots as mp
from math_rep.modules import qinfo_channels as qc
from math_rep.modules import qinfo_core as qcore
from math_rep.modules import qinfo_lindblad as ql
from math_rep.modules import qinfo_plots as qp
from math_rep.ui.a11y import show_figure
from math_rep.ui.common import render_template_bar
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps
from math_rep.ui.operator_input import operator_field, operator_list_field

NAMED_STATES = {
    "bell:Φ+": "Bell state |Φ+⟩ = (|00⟩ + |11⟩)/√2", "bell:Φ−": "Bell state |Φ−⟩", "bell:Ψ+": "Bell state |Ψ+⟩", "bell:Ψ−": "Bell state |Ψ−⟩ (singlet)",
    "ghz": "GHZ state (n qubits)", "w": "W state (n qubits)", "zeros": "product state |0…0⟩", "plus": "product state |+⟩^⊗n", "werner": "Werner state (singlet + noise, parameter p)",
    "mixed": "maximally mixed state (dimension d)", "random_pure": "random pure state (n qubits)", "random_mixed": "random mixed state (n qubits)",
}
CHANNELS = {
    "identity": "identity", "bit_flip": "bit flip (p)", "phase_flip": "phase flip / dephasing (p)", "bit_phase_flip": "bit-phase flip (p)", "depolarizing": "depolarizing (p)",
    "depolarizing_d": "depolarizing on dimension d (p, d)", "phase_damping": "phase damping (λ)", "amplitude_damping": "amplitude damping, T1 decay (γ)",
    "gen_amplitude_damping": "generalised amplitude damping (γ, N)", "pauli": "Pauli channel (px, py, pz)", "unitary": "unitary (type U)", "custom": "custom Kraus operators",
}
QUBIT_STATES = {"0": "|0⟩ (ground, Bloch +z)", "1": "|1⟩ (excited, Bloch −z)", "+": "|+⟩ (Bloch +x)", "+i": "|+i⟩ (Bloch +y)", "ket": "ket amplitudes…"}
TEMPLATE_KEYS = ["qi_state_kind", "qi_named", "qi_n", "qi_p", "qi_d", "qi_seed", "qi_ket", "qi_rho_text", "qi_dims", "qi_thermal_h", "qi_beta", "qi_chan", "qi_cp", "qi_cgamma", "qi_clam", "qi_cN",
                 "qi_cpx", "qi_cpy", "qi_cpz", "qi_dyn_model", "qi_q_delta", "qi_q_rabi", "qi_q_g1", "qi_q_gphi", "qi_q_nth", "qi_o_levels", "qi_o_kappa", "qi_o_nth", "qi_t_end", "qi_steps"]


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in TEMPLATE_KEYS if k in ss and isinstance(ss[k], (str, int, float, bool))}


def _fmt(mapping: dict[str, str]):
    """A format_func for a selectbox/radio over the keys of `mapping` (dict.get returns Optional, which the widgets' types reject)."""
    return lambda key: mapping[key]


def _default_dims(d: int) -> str:
    k = int(round(math.log2(d))) if d > 0 else 0
    return ", ".join(["2"] * k) if 2 ** k == d and k >= 1 else str(d)


def _qubit_ket(code: str, key: str) -> np.ndarray:
    if code == "ket":
        return qcore.parse_ket(st.text_input("Amplitudes (a, b)", value="1, I", key=key))
    return {"0": np.array([1, 0], dtype=complex), "1": np.array([0, 1], dtype=complex), "+": np.array([1, 1], dtype=complex) / math.sqrt(2), "+i": np.array([1, 1j], dtype=complex) / math.sqrt(2)}[code]


def _hand(label: str, reason: str, mats: dict[str, Any], key: str, operation: str | None = None) -> None:
    step = ml.open_in_workbench(label, reason, mats, operation=operation, key=key)
    render_next_steps([step] if step else [], f"qi_ns_{key}")


# ------------------------------------------------------------------------------------------ states

def _state_source(prefix: str = "qi") -> tuple[np.ndarray, list[int], str] | None:
    """The state chosen in the widgets whose keys start with `prefix`, or None (with the reason shown)."""
    kind = st.radio("State", ["named", "ket", "rho", "thermal"], horizontal=True, key=f"{prefix}_state_kind",
                    format_func=_fmt({"named": "Named", "ket": "Pure state (ket)", "rho": "Density matrix", "thermal": "Thermal state"}))
    try:
        if kind == "named":
            name = str(st.selectbox("Named state", list(NAMED_STATES), key=f"{prefix}_named", format_func=_fmt(NAMED_STATES)))
            kw: dict[str, float] = {}
            c = st.columns(3)
            if name in ("ghz", "w", "zeros", "plus", "random_pure", "random_mixed"):
                kw["n"] = c[0].number_input("Qubits n", min_value=1, max_value=4, value=3 if name in ("ghz", "w") else 2, step=1, key=f"{prefix}_n")
            if name == "werner":
                kw["p"] = c[0].number_input("Mixing p (1 = pure singlet)", min_value=0.0, max_value=1.0, value=0.8, key=f"{prefix}_p")
            if name == "mixed":
                kw["d"] = c[0].number_input("Dimension d", min_value=2, max_value=16, value=2, step=1, key=f"{prefix}_d")
            if name.startswith("random"):
                kw["seed"] = c[1].number_input("Seed", min_value=0, value=1, step=1, key=f"{prefix}_seed")
            return qcore.named_state(name, **kw)
        if kind == "ket":
            psi = qcore.parse_ket(st.text_input("Amplitudes in the computational basis (normalised for you)", value="1, 0, 0, 1", key=f"{prefix}_ket"))
            dims = qcore.parse_dims(st.text_input("Subsystem dimensions", value=_default_dims(len(psi)), key=f"{prefix}_dims"))
            if math.prod(dims) != len(psi):
                raise qcore.QInfoError(f"The dimensions {dims} multiply to {math.prod(dims)} but the ket has {len(psi)} amplitudes.")
            return qcore.density_from_ket(psi), dims, f"pure state with {len(psi)} amplitudes"
        if kind == "rho":
            rho = operator_field("Density matrix ρ", f"{prefix}_rho_text", "[[1/2, 0, 0, 1/2], [0, 0, 0, 0], [0, 0, 0, 0], [1/2, 0, 0, 1/2]]", what="density matrix", height=120)
            if rho is None:
                return None
            dims = qcore.parse_dims(st.text_input("Subsystem dimensions", value=_default_dims(rho.shape[0]), key=f"{prefix}_dims_rho"))
            if math.prod(dims) != rho.shape[0]:
                raise qcore.QInfoError(f"The dimensions {dims} multiply to {math.prod(dims)} but ρ is {rho.shape[0]} × {rho.shape[0]}.")
            return qcore.require_state(rho), dims, "typed density matrix"
        h = operator_field("Hamiltonian H", f"{prefix}_thermal_h", "[[0, 0.5], [0.5, 1]]", what="Hamiltonian")
        if h is None:
            return None
        beta = st.number_input("Inverse temperature β = 1/(k_B T)", min_value=0.0, value=1.0, key=f"{prefix}_beta", format="%.6g")
        dims = qcore.parse_dims(st.text_input("Subsystem dimensions", value=_default_dims(h.shape[0]), key=f"{prefix}_dims_th"))
        if math.prod(dims) != h.shape[0]:
            raise qcore.QInfoError(f"The dimensions {dims} multiply to {math.prod(dims)} but H is {h.shape[0]} × {h.shape[0]}.")
        return qcore.thermal_state(h, beta), dims, f"thermal state of H at β = {beta:g}"
    except qcore.QInfoError as exc:
        st.error(str(exc))
        return None


def _states_tab() -> None:
    src = _state_source("qi")
    if src is None:
        return
    rho, dims, desc = src
    d = rho.shape[0]
    a_default = [0] if len(dims) > 1 else []
    a = st.multiselect("Subsystem(s) forming A (the rest is B)", list(range(len(dims))), default=a_default, format_func=lambda i: f"subsystem {i + 1} (dim {dims[i]})", key="qi_subsystem") if len(dims) > 1 else []
    try:
        rep = qcore.analyse_state(rho, dims, a if a and len(a) < len(dims) else None)
    except qcore.QInfoError as exc:
        st.error(str(exc))
        return
    st.markdown(f"**{desc}** — dimension {d}" + (f", {len(dims)} subsystems {dims}" if len(dims) > 1 else ""))
    m = st.columns(4)
    m[0].metric("purity Tr ρ²", f"{rep.purity:.6f}")
    m[1].metric("entropy S(ρ)", f"{rep.entropy:.6f} bits")
    m[2].metric("rank", str(int(np.sum(rep.spectrum > 1e-9))))
    m[3].metric("kind", "pure" if rep.pure else "mixed")
    t1, t2, t3 = st.tabs(["Density matrix", "Bloch ball" if d == 2 else "Spectrum", "Entanglement"])
    with t1:
        if d <= 16:
            show_figure(mp.heatmap_figure(rho, "Density matrix ρ"), width="stretch", key="qi_rho_fig")
    with t2:
        if rep.bloch is not None:
            st.latex(rf"\vec r = ({rep.bloch[0]:.4f},\ {rep.bloch[1]:.4f},\ {rep.bloch[2]:.4f}),\quad |\vec r| = {np.linalg.norm(rep.bloch):.4f}")
            show_figure(qp.bloch_figure(states=[rep.bloch]), width="stretch", key="qi_bloch_fig")
        else:
            st.latex(r"\lambda = \{" + ", ".join(f"{x:.5f}" for x in rep.spectrum[:12]) + (r", \ldots" if d > 12 else "") + r"\}")
            show_figure(qp.schmidt_figure(rep.spectrum, "Eigenvalues of ρ"), width="stretch", key="qi_spec_fig")
    with t3:
        if rep.entropy_a is None:
            st.caption("Choose the subsystem(s) forming A to see entanglement across the A | B cut (needs at least two subsystems).")
        else:
            c = st.columns(4)
            c[0].metric("S(A) | S(B)", f"{rep.entropy_a:.4f} | {rep.entropy_b:.4f}")
            c[1].metric("mutual information I(A:B)", f"{rep.mutual_information:.4f} bits")
            c[2].metric("negativity N", f"{rep.negativity:.5f}")
            c[3].metric("log-negativity", f"{rep.log_negativity:.5f}")
            st.write("PPT (positive partial transpose): " + ("**yes** — no entanglement is detected by the partial-transpose test" if rep.ppt else "**no** — the state is entangled"))
            if rep.concurrence is not None:
                e = st.columns(3)
                e[0].metric("concurrence C", f"{rep.concurrence:.5f}")
                e[1].metric("entanglement of formation", f"{rep.eof:.5f} ebits")
                chsh = rep.chsh if rep.chsh is not None else 0.0
                e[2].metric("CHSH maximum", f"{chsh:.5f}", delta="violates the bound 2" if chsh > 2 + 1e-9 else "within the classical bound", delta_color="off")
            if rep.schmidt is not None:
                show_figure(qp.schmidt_figure(rep.schmidt ** 2), width="stretch", key="qi_schmidt_fig")
    render_checks(rep.checks)
    _compare_panel(rho, d)
    _werner_panel()
    _hand("🔢 Open ρ in the Matrix workbench", "eigenvalues, definiteness (ρ ≥ 0), matrix functions such as log ρ and √ρ", {"rho": rho}, "state", "eigen")


def _compare_panel(rho: np.ndarray, d: int) -> None:
    with st.expander("Compare with a second state"):
        st.caption("Use any state of the same dimension: its fidelity, trace distance and relative entropy to the one above.")
        other = _state_source("qi2")
        if other is None:
            return
        if other[0].shape != rho.shape:
            st.info(f"Choose a second state of the same dimension: the first is {rho.shape[0]} × {rho.shape[0]}, this one is {other[0].shape[0]} × {other[0].shape[0]}.")
            return
        try:
            out, cl = qcore.compare_states(rho, other[0])
        except qcore.QInfoError as exc:
            st.error(str(exc))
            return
        c = st.columns(4)
        c[0].metric("fidelity F", f"{out['fidelity']:.6f}")
        c[1].metric("trace distance", f"{out['trace_distance']:.6f}")
        c[2].metric("S(ρ‖σ)", "∞" if math.isinf(out["relative_entropy_rho_sigma"]) else f"{out['relative_entropy_rho_sigma']:.5f}")
        c[3].metric("S(σ‖ρ)", "∞" if math.isinf(out["relative_entropy_sigma_rho"]) else f"{out['relative_entropy_sigma_rho']:.5f}")
        render_checks(cl)


def _werner_panel() -> None:
    with st.expander("Scan the Werner family  ρ(p) = p|Ψ−⟩⟨Ψ−| + (1 − p) I/4"):
        if st.button("Compute the scan", key="qi_werner_go"):
            ps = np.linspace(0, 1, 101)
            cs_l: list[float] = []
            ns_l: list[float] = []
            ch_l: list[float] = []
            for p in ps:
                rho = qcore.named_state("werner", p=float(p))[0]
                cs_l.append(qcore.concurrence(rho))
                ns_l.append(qcore.negativity(rho, [2, 2], [1]))
                ch_l.append(qcore.chsh_max(rho))
            cs, ns_, ch = np.array(cs_l), np.array(ns_l), np.array(ch_l)
            from math_rep.modules.quantum_common import CheckList
            cl = CheckList()
            cl.add("concurrence = max(0, (3p − 1)/2)", float(np.max(np.abs(cs - np.maximum(0, (3 * ps - 1) / 2)))) < 1e-7, f"largest difference {float(np.max(np.abs(cs - np.maximum(0, (3 * ps - 1) / 2)))):.1e}")
            cl.add("negativity = max(0, (3p − 1)/4)", float(np.max(np.abs(ns_ - np.maximum(0, (3 * ps - 1) / 4)))) < 1e-7, f"largest difference {float(np.max(np.abs(ns_ - np.maximum(0, (3 * ps - 1) / 4)))):.1e}")
            cl.add("CHSH maximum = 2√2 p", float(np.max(np.abs(ch - 2 * math.sqrt(2) * ps))) < 1e-7, f"largest difference {float(np.max(np.abs(ch - 2 * math.sqrt(2) * ps))):.1e}")
            st.session_state["qi_werner"] = (ps, cs, ns_, ch, cl)
        got = st.session_state.get("qi_werner")
        if got:
            ps, cs, ns_, ch, cl = got
            show_figure(qp.entanglement_scan_figure(ps, cs, ns_, ch, "mixing parameter p"), width="stretch", key="qi_werner_fig")
            st.caption("The state is entangled exactly for p > 1/3, but it violates the CHSH inequality only for p > 1/√2 ≈ 0.707: entanglement is not the same as Bell nonlocality.")
            render_checks(cl, "Closed forms for the Werner family")


# ------------------------------------------------------------------------------------------ channels

def _build_channel(prefix: str, key_prefix: str) -> qc.Channel | None:
    name = str(st.selectbox("Channel", list(CHANNELS), key=f"{key_prefix}_chan", format_func=_fmt(CHANNELS)))
    c = st.columns(3)
    try:
        if name in ("bit_flip", "phase_flip", "bit_phase_flip", "depolarizing"):
            return qc.make_channel(name, p=c[0].number_input("p", min_value=0.0, max_value=1.0, value=0.2, key=f"{key_prefix}_cp"))
        if name == "depolarizing_d":
            return qc.make_channel(name, p=c[0].number_input("p", min_value=0.0, max_value=1.0, value=0.3, key=f"{key_prefix}_cp"), d=int(c[1].number_input("d", min_value=2, max_value=4, value=3, step=1, key=f"{key_prefix}_cd")))
        if name == "phase_damping":
            return qc.make_channel(name, lam=c[0].number_input("λ", min_value=0.0, max_value=1.0, value=0.3, key=f"{key_prefix}_clam"))
        if name == "amplitude_damping":
            return qc.make_channel(name, gamma=c[0].number_input("γ", min_value=0.0, max_value=1.0, value=0.3, key=f"{key_prefix}_cgamma"))
        if name == "gen_amplitude_damping":
            return qc.make_channel(name, gamma=c[0].number_input("γ", min_value=0.0, max_value=1.0, value=0.3, key=f"{key_prefix}_cgamma"), N=c[1].number_input("N (thermal weight of |0⟩ → 1 − N)", min_value=0.0, max_value=1.0, value=0.2, key=f"{key_prefix}_cN"))
        if name == "pauli":
            return qc.make_channel(name, px=c[0].number_input("px", min_value=0.0, max_value=1.0, value=0.1, key=f"{key_prefix}_cpx"), py=c[1].number_input("py", min_value=0.0, max_value=1.0, value=0.1, key=f"{key_prefix}_cpy"),
                                   pz=c[2].number_input("pz", min_value=0.0, max_value=1.0, value=0.2, key=f"{key_prefix}_cpz"))
        if name == "unitary":
            u = operator_field("Unitary U", f"{key_prefix}_unitary", "[[1/sqrt(2), 1/sqrt(2)], [1/sqrt(2), -1/sqrt(2)]]", what="unitary")
            return qc.unitary_channel(u) if u is not None else None
        if name == "custom":
            ks = operator_list_field("Kraus operators (separate with a blank line)", f"{key_prefix}_kraus", "[[1, 0], [0, 0.8660254037844386]]\n\n[[0, 0.5], [0, 0]]", what="Kraus operator")
            return qc.custom_channel(ks) if ks else None
        return qc.make_channel("identity")
    except qcore.QInfoError as exc:
        st.error(str(exc))
        return None


def _channels_tab() -> None:
    st.markdown("A channel Φ(ρ) = Σ KρK† with Σ K†K = I. Choose one, optionally follow it with a second, and see what it does to a qubit state and to the whole Bloch ball.")
    ch = _build_channel("1", "qi")
    if ch is None:
        return
    with st.expander("Then apply a second channel (composition)"):
        use2 = st.checkbox("Compose with another channel", key="qi_compose")
        ch2 = _build_channel("2", "qi2") if use2 else None
    if use2 and ch2 is not None:
        try:
            ch = qc.compose(ch, ch2)
        except qcore.QInfoError as exc:
            st.error(str(exc))
            return
    cl = qc.check_channel(ch)
    st.markdown(f"**{ch.name}** — {ch.description}")
    j = qc.choi_matrix(ch)
    rank = int(np.sum(np.linalg.eigvalsh((j + j.conj().T) / 2) > 1e-9))
    m = st.columns(4)
    m[0].metric("Kraus rank (minimal)", str(rank))
    m[1].metric("unital (Φ(I) = I)", "yes" if qc.is_unital(ch) else "no")
    eb = qc.is_entanglement_breaking(ch)
    m[2].metric("entanglement breaking", "—" if eb is None else ("yes" if eb else "no"))
    if ch.d_in == ch.d_out:
        m[3].metric("avg gate fidelity vs identity", f"{qc.average_fidelity(ch):.5f}")
    t1, t2, t3, t4 = st.tabs(["Kraus & Choi", "Bloch ball" if ch.d_in == 2 else "Action on a state", "Pauli transfer matrix", "Apply to a state"])
    with t1:
        for k, kr in enumerate(ch.kraus[:6], 1):
            st.latex(rf"K_{{{k}}} = " + mc.latex_matrix(ml.array_to_matrix(kr), digits=5))
        if len(ch.kraus) > 6:
            st.caption(f"{len(ch.kraus) - 6} more Kraus operators not shown.")
        show_figure(mp.heatmap_figure(j, "Choi matrix J (positive semi-definite ⇔ completely positive)"), width="stretch", key="qi_choi_fig")
    with t2:
        if ch.d_in == 2 and ch.d_out == 2:
            t_mat, t_vec = qc.bloch_affine(ch)
            st.latex(r"\vec r\,' = T\vec r + \vec t,\quad T = " + mc.latex_matrix(ml.array_to_matrix(t_mat), digits=4) + r",\ \vec t = " + mc.latex_matrix(ml.array_to_matrix(t_vec), digits=4))
            show_figure(qp.bloch_figure(channel=(t_mat, t_vec), title="The channel's image of the Bloch ball (an ellipsoid)"), width="stretch", key="qi_chan_bloch")
        else:
            st.caption("The Bloch-ball picture is for a qubit channel.")
    with t3:
        if ch.d_in == 2 and ch.d_out == 2:
            r = qc.pauli_transfer_matrix(ch)
            st.latex(r"R_{ij} = \tfrac12 \operatorname{Tr}[\sigma_i\,\Phi(\sigma_j)] = " + mc.latex_matrix(ml.array_to_matrix(r), digits=4))
        else:
            st.caption("The Pauli transfer matrix is defined for a qubit channel.")
    with t4:
        if ch.d_in == 2:
            code = str(st.selectbox("Input state", list(QUBIT_STATES), key="qi_chan_state", format_func=_fmt(QUBIT_STATES)))
            try:
                psi = _qubit_ket(code, "qi_chan_ket")
            except qcore.QInfoError as exc:
                st.error(str(exc))
                return
            rin = qcore.density_from_ket(psi)
            rout = ch.apply(rin)
            c = st.columns(3)
            c[0].metric("fidelity of output with input", f"{qcore.fidelity(rin, rout):.5f}")
            c[1].metric("purity in → out", f"{qcore.purity(rin):.4f} → {qcore.purity(rout):.4f}")
            c[2].metric("entropy out", f"{qcore.entropy(rout):.4f} bits")
            show_figure(qp.bloch_figure(states=[qcore.bloch_vector(rin), qcore.bloch_vector(rout)], title="Input (state 1) and output (state 2)"), width="stretch", key="qi_chan_io")
        else:
            st.caption("Applying to a typed state is offered for qubit channels.")
    render_checks(cl)
    _hand("🔢 Open the Choi matrix in the Matrix workbench", "positivity (definiteness), rank and eigen-decomposition give the Kraus operators", {"J": j}, "choi", "definiteness")


# ------------------------------------------------------------------------------------------ open dynamics

def _initial_state(model: str, dim: int) -> np.ndarray | None:
    try:
        if model == "qubit":
            return qcore.density_from_ket(_qubit_ket(str(st.selectbox("Initial state", list(QUBIT_STATES), index=1, key="qi_init", format_func=_fmt(QUBIT_STATES))), "qi_init_ket"))
        if model == "oscillator":
            kind = st.radio("Initial state", ["Fock |n⟩", "coherent |α⟩", "thermal"], horizontal=True, key="qi_osc_kind")
            if kind == "Fock |n⟩":
                n = int(st.number_input("n", min_value=0, max_value=dim - 1, value=min(3, dim - 1), step=1, key="qi_osc_n"))
                return qcore.density_from_ket(np.eye(dim)[n].astype(complex))
            if kind == "coherent |α⟩":
                alpha = st.number_input("α (real)", value=1.5, key="qi_osc_alpha", format="%.6g")
                v = np.array([alpha ** k / math.sqrt(math.factorial(k)) for k in range(dim)], dtype=complex)
                return qcore.density_from_ket(v / np.linalg.norm(v))
            nbar = st.number_input("mean occupation n̄", min_value=0.0, value=1.0, key="qi_osc_nbar", format="%.6g")
            h = np.diag(np.arange(dim)).astype(complex)
            beta = math.log(1 + 1 / nbar) if nbar > 0 else 50.0
            return qcore.thermal_state(h, beta)
        if model == "two qubits":
            code = str(st.selectbox("Initial state", ["10", "11", "01", "Ψ+", "product ⊗"], key="qi_init2", format_func=_fmt({"10": "|10⟩: A excited, B ground (|1⟩ = excited)", "11": "|11⟩ both excited", "01": "|01⟩", "Ψ+": "Bell |Ψ+⟩", "product ⊗": "product of two qubit kets"})))
            if code == "product ⊗":
                a = _qubit_ket(str(st.selectbox("Qubit A", list(QUBIT_STATES), key="qi_init2a", format_func=_fmt(QUBIT_STATES))), "qi_init2a_ket")
                b = _qubit_ket(str(st.selectbox("Qubit B", list(QUBIT_STATES), key="qi_init2b", format_func=_fmt(QUBIT_STATES))), "qi_init2b_ket")
                return qcore.density_from_ket(np.kron(a, b))
            if code == "Ψ+":
                return qcore.density_from_ket(qcore.BELL["Ψ+"].astype(complex))
            v = np.zeros(4, dtype=complex)
            v[int(code, 2)] = 1
            return qcore.density_from_ket(v)
        rho = operator_field("Initial density matrix ρ₀", "qi_init_custom", "[[0, 0], [0, 1]]", dim=dim, what="density matrix")
        return qcore.require_state(rho) if rho is not None else None
    except qcore.QInfoError as exc:
        st.error(str(exc))
        return None


def _build_model(model: str) -> ql.OpenSystem | None:
    c = st.columns(3)
    try:
        if model == "qubit":
            return ql.qubit_model(c[0].number_input("detuning δ", value=0.0, key="qi_q_delta", format="%.6g"), c[1].number_input("Rabi frequency Ω", value=0.0, key="qi_q_rabi", format="%.6g"),
                                  c[2].number_input("decay rate γ₁", min_value=0.0, value=0.3, key="qi_q_g1", format="%.6g"), c[0].number_input("pure dephasing γφ", min_value=0.0, value=0.0, key="qi_q_gphi", format="%.6g"),
                                  c[1].number_input("thermal occupation n̄", min_value=0.0, value=0.0, key="qi_q_nth", format="%.6g"))
        if model == "oscillator":
            return ql.oscillator_model(int(c[0].number_input("Fock levels (truncation)", min_value=3, max_value=24, value=16, step=1, key="qi_o_levels")), c[1].number_input("frequency ω", value=1.0, key="qi_o_omega", format="%.6g"),
                                       c[2].number_input("damping κ", min_value=0.0, value=0.3, key="qi_o_kappa", format="%.6g"), c[0].number_input("thermal occupation n̄", min_value=0.0, value=0.0, key="qi_o_nth", format="%.6g"))
        if model == "two qubits":
            return ql.two_qubit_model(c[0].number_input("exchange coupling J", value=0.5, key="qi_t_j", format="%.6g"), c[1].number_input("decay γ_A", min_value=0.0, value=0.1, key="qi_t_ga", format="%.6g"),
                                      c[2].number_input("decay γ_B", min_value=0.0, value=0.1, key="qi_t_gb", format="%.6g"), c[0].number_input("dephasing γφ", min_value=0.0, value=0.0, key="qi_t_gphi", format="%.6g"))
        h = operator_field("Hamiltonian H", "qi_c_h", "[[0, 0.5], [0.5, 0]]", what="Hamiltonian")
        if h is None:
            return None
        jumps = operator_list_field("Jump operators (blank line between them)", "qi_c_jumps", "[[0, 1], [0, 0]]", dim=h.shape[0], what="jump operator", height=110)
        rates_text = st.text_input("Rates γ_k (one per jump operator, comma separated)", value="0.2", key="qi_c_rates")
        if jumps is None:
            return None
        rates = [float(x) for x in rates_text.replace(";", ",").split(",") if x.strip()]
        if len(rates) == 1 and len(jumps) > 1:
            rates = rates * len(jumps)
        if len(rates) != len(jumps):
            raise qcore.QInfoError(f"{len(jumps)} jump operator(s) need {len(jumps)} rate(s); {len(rates)} given.")
        return ql.build_system(h, list(zip(jumps, rates)), "custom open system")
    except (qcore.QInfoError, ValueError) as exc:
        st.error(str(exc))
        return None


def _dynamics_tab() -> None:
    ss = st.session_state
    st.markdown("dρ/dt = −i[H, ρ] + Σ γ_k (L ρ L† − ½{L†L, ρ}). Pick a model, an initial state and a time span, then simulate.")
    model = st.radio("Model", ["qubit", "oscillator", "two qubits", "custom"], horizontal=True, key="qi_dyn_model",
                     format_func=_fmt({"qubit": "Qubit (drive, decay, dephasing, thermal bath)", "oscillator": "Damped oscillator", "two qubits": "Two coupled qubits", "custom": "Custom H and jump operators"}))
    sysm = _build_model(model)
    if sysm is None:
        return
    st.caption(sysm.label)
    rho0 = _initial_state(model, sysm.dim)
    if rho0 is None:
        return
    c = st.columns(2)
    t_end = c[0].number_input("Simulate until t =", min_value=0.01, value=15.0, key="qi_t_end", format="%.6g")
    steps = int(c[1].number_input("Time steps", min_value=2, max_value=ql.MAX_TIMES, value=200, step=10, key="qi_steps"))
    fp = json.dumps({"label": sysm.label, "h": repr(np.round(sysm.h, 9).tolist()), "j": [(repr(np.round(j.op, 9).tolist()), j.rate) for j in sysm.jumps], "rho": repr(np.round(rho0, 9).tolist()), "t": t_end, "n": steps})
    if st.button("Simulate", type="primary", key="qi_dyn_go"):
        try:
            obs: dict[str, np.ndarray] = {}
            if model == "oscillator":
                obs["n"] = np.diag(np.arange(sysm.dim)).astype(complex)
            run = ql.simulate(sysm, rho0, t_end, steps, obs)
            ss["qi_dyn_result"] = {"run": run, "fp": fp, "model": model}
        except qcore.QInfoError as exc:
            ss["qi_dyn_result"] = {"error": str(exc), "fp": fp}
    stored = ss.get("qi_dyn_result")
    if not stored:
        st.caption("Press Simulate. The result comes with the checks that were run, including a comparison with a direct numerical integration of the master equation.")
        return
    if stored["fp"] != fp:
        st.warning("The model or settings have changed since this result was computed. Press Simulate to update it.")
    if stored.get("error"):
        st.error(stored["error"])
        return
    _show_dynamics(stored["run"], stored["model"])


def _show_dynamics(run: ql.DynamicsRun, model: str) -> None:
    tr = run.trajectory
    rel = run.relaxation
    m = st.columns(4)
    m[0].metric("spectral gap (slowest decay rate)", "none" if rel.gap is None else f"{rel.gap:.5g}")
    m[1].metric("slowest relaxation time", "—" if rel.time is None else f"{rel.time:.5g}")
    m[2].metric("steady states", "unique" if run.steady.unique else f"{run.steady.count}")
    m[3].metric("purity at the end", f"{tr.purity[-1]:.5f}")
    b = run.system.benchmark
    if model == "qubit" and b:
        gamma = b["gamma1"] * (2 * b["n_th"] + 1)
        if gamma > 0:
            st.info(f"T₁ = 1/(γ₁(2n̄+1)) = {1 / gamma:.5g};  T₂: 1/T₂ = γ₁(2n̄+1)/2 + γφ ⇒ T₂ = {1 / (gamma / 2 + b['gamma_phi']):.5g}  (valid without a drive).")
    tabs = ["Populations", "Purity & entropy"] + (["Bloch ball"] if tr.bloch is not None else []) + ["Steady state", "Liouvillian spectrum"]
    tt = st.tabs(tabs)
    with tt[0]:
        d = run.system.dim
        labels = [f"|{format(i, f'0{int(math.log2(d))}b')}⟩" for i in range(d)] if d in (4, 8) else None
        show_figure(qp.populations_figure(tr.times, tr.populations, labels), width="stretch", key="qi_pop_fig")
    with tt[1]:
        extra = dict(tr.expectations)
        if run.system.dim == 4:
            extra["concurrence"] = np.array([qcore.concurrence((r + r.conj().T) / 2) if qcore.validity(r, 1e-6)[0] else float("nan") for r in tr.rhos])
        show_figure(qp.observables_figure(tr.times, tr.purity, tr.entropy, extra), width="stretch", key="qi_obs_fig")
    i = 2
    if tr.bloch is not None:
        with tt[i]:
            show_figure(qp.bloch_figure(trajectory=tr.bloch, title="Bloch-vector trajectory"), width="stretch", key="qi_traj_fig")
        i += 1
    with tt[i]:
        if run.steady.count:
            ss0 = run.steady.states[0]
            if not run.steady.unique:
                st.caption(f"{run.steady.count} independent steady states: the first is shown (which one is reached depends on the initial state).")
            show_figure(mp.heatmap_figure(ss0, "Steady state ρ_ss"), width="stretch", key="qi_ss_fig")
            st.caption(f"Steady-state purity {qcore.purity(ss0):.5f}, entropy {qcore.entropy(ss0):.5f} bits.")
        else:
            st.caption("No steady state was found.")
    with tt[i + 1]:
        show_figure(mp.eigenplane_figure(rel.eigenvalues, None, "Liouvillian eigenvalues (all have Re λ ≤ 0)"), width="stretch", key="qi_liou_fig")
    render_checks(run.checks)
    mats: dict[str, Any] = {"rho_end": tr.rhos[-1]}
    if run.steady.count:
        mats["rho_ss"] = run.steady.states[0]
    if run.liouvillian.shape[0] <= mc.MAX_DIM:
        mats["Liouvillian"] = run.liouvillian
    _hand("🔢 Open ρ, the steady state and the Liouvillian in the Matrix workbench", "eigenvalues of the Liouvillian give the relaxation spectrum; the null space gives the steady states", mats, "dyn", "eigen")


# ------------------------------------------------------------------------------------------ guide and page

def _guide() -> None:
    st.markdown("""
**States.** A state is a density matrix ρ (Hermitian, trace 1, no negative eigenvalue). Pure states can be typed as a ket. From ρ the page gives purity, von Neumann entropy (bits), the Bloch vector
of a qubit, and — for a cut A | B — the entanglement entropy, mutual information, negativity (from the partial transpose), the PPT test and, for two qubits, Wootters' concurrence, the entanglement of
formation and the Horodecki CHSH maximum 2√(s₁² + s₂²). Fidelity is the squared (Uhlmann) form, F = |⟨ψ|φ⟩|² for pure states.

**Channels.** Kraus operators K_k give Φ(ρ) = Σ K ρ K†. The Choi matrix is positive exactly for completely positive maps; its trace and partial trace test trace preservation. For a qubit the channel
is also an affine map of the Bloch ball, r → T r + t, so the unit sphere maps to an ellipsoid. A qubit channel is entanglement breaking exactly when its Choi matrix is PPT.

**Open dynamics.** The Lindblad equation is solved exactly through the Liouvillian superoperator (column stacking: vec(AXB) = (Bᵀ ⊗ A) vec X) and compared with a direct numerical integration that does
not use it. The eigenvalues of the Liouvillian are the relaxation spectrum (all Re λ ≤ 0); its null space gives the steady states. Qubit convention: |0⟩ is the ground state, |1⟩ the excited state.

**Limits.** States up to dimension 16 (four qubits); dynamics up to dimension 24 (a 576 × 576 Liouvillian); time-independent Hamiltonians and rates (the Markovian, Lindblad form); the Bloch-ball
picture and Pauli transfer matrix are for single qubits. Closed forms are used as checks only where they exist, and the page says when it does not apply one.
""")


def render_qinfo_tab() -> None:
    st.subheader("🧬 Quantum information & open systems")
    st.caption("Density matrices and entanglement, quantum channels, and Lindblad dynamics — each result with the checks that were actually run.")
    render_template_bar("quantum_information", _template_payload)
    tabs = st.tabs(["🔗 States & entanglement", "📡 Channels", "🌡️ Open dynamics", "📖 Guide"])
    with tabs[0]:
        _states_tab()
    with tabs[1]:
        _channels_tab()
    with tabs[2]:
        _dynamics_tab()
    with tabs[3]:
        _guide()
