from math_rep.modules.mode_spec import ModeSpec

MODE = ModeSpec(
    label="🧬 Quantum information",
    keywords=("density matrix", "entanglement", "entangled", "concurrence", "negativity", "entropy of entanglement", "schmidt decomposition", "partial trace", "bell state", "ghz state",
              "werner state", "quantum channel", "kraus operators", "choi matrix", "depolarizing channel", "amplitude damping", "dephasing", "decoherence", "lindblad", "lindblad equation",
              "open quantum system", "von neumann entropy", "fidelity between states", "trace distance", "chsh", "purity of a state", "liouvillian", "t1 and t2"),
    module="ui.qinfo", function="render_qinfo_tab",
    needs_client=False,
    order=72,
    group="Science",
)
