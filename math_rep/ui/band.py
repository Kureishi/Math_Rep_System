"""
🌐 Band structure & topology -- the page. Four tabs: Bands & DOS (tight-binding models), Topology (Zak phase, winding, Chern number, edge states), Kronig–Penney (periodic potentials by three
independent methods), Guide. The mathematics is in modules/band_tb.py, band_topology.py and band_kp.py (Streamlit-free, tested without a browser); this file collects inputs and shows checks.
"""
import math
from typing import Any

import numpy as np
import streamlit as st

from math_rep.modules import band_kp as kp
from math_rep.modules import band_links as bl
from math_rep.modules import band_plots as plots
from math_rep.modules import band_tb as bt
from math_rep.modules import band_topology as tp
from math_rep.modules.quantum_common import ExpressionError, safe_expression
from math_rep.ui.a11y import show_figure
from math_rep.ui.common import render_template_bar
from math_rep.ui.lab_common import render_checks
from math_rep.ui.next_steps import render_next_steps

PARAM_HELP = {"t": "hopping amplitude", "eps": "on-site energy", "v": "intracell hopping", "w": "intercell hopping", "u": "staggered on-site energy ±u", "t2": "next-nearest hopping",
              "M": "staggered on-site mass ±M", "phi": "phase of the next-nearest hopping (radians)", "m": "mass parameter"}


def _parse(text: str, what: str) -> float:
    try:
        return float(complex(safe_expression(text, []).evalf()).real)
    except (ExpressionError, TypeError, ValueError) as exc:
        raise bt.BandError(f"{what}: '{text}' is not a number ({exc}).") from None


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in list(ss) if isinstance(k, str) and k.startswith("bd_") and k != "bd_cache" and isinstance(ss[k], (str, int, float, bool))}


def _cached(token: tuple, fn):
    cache = st.session_state.setdefault("bd_cache", {})
    if token not in cache:
        cache[token] = fn()
        while len(cache) > 12:
            cache.pop(next(iter(cache)))
    return cache[token]


def _model_controls(prefix: str) -> tuple[bt.TBModel | None, int]:
    names = [*bt.PRESETS, "Custom"]
    pre = prefix or "bd_"
    name = st.selectbox("Model", names, key=f"{pre}model")
    try:
        if name == "Custom":
            dim = int(st.radio("Dimension", [1, 2], horizontal=True, key=f"{pre}custom_dim"))
            lat = st.text_area("Lattice vectors (one per line)", "1" if dim == 1 else "1 0\n0 1", key=f"{pre}custom_lat", height=70)
            orb = st.text_area("Orbitals: `label x [y] onsite`", "A 0 0" if dim == 1 else "A 0 0 0", key=f"{pre}custom_orb", height=70)
            bonds = st.text_area("Bonds: `i j R1 [R2] t` (orbitals from 1; add `re im` for a complex amplitude; the conjugate is added automatically)", "1 1 1 -1" if dim == 1 else "1 1 1 0 -1\n1 1 0 1 -1", key=f"{pre}custom_bonds", height=90)
            model = bt.custom_model(dim, lat, orb, bonds, _parse)
        else:
            cols = st.columns(len(bt.PRESET_PARAMS[name]))
            params = {}
            for col, (k, v0) in zip(cols, bt.PRESET_PARAMS[name].items()):
                params[k] = float(col.number_input(f"{k}", value=float(v0), key=f"{pre}p_{name}_{k}", format="%.6g", help=PARAM_HELP.get(k)))
            model = bt.build_preset(name, params)
    except bt.BandError as exc:
        st.error(str(exc))
        return None, 0
    st.caption(f"{model.name}: {model.description}")
    default_fill = max(1, model.m // 2)
    fill = int(st.number_input("Occupied bands (the lowest N)", 1, max(1, model.m - 1), default_fill, key=f"{pre}filling")) if model.m > 1 else 0
    return model, min(fill, model.m - 1) if model.m > 1 else 0


def _bands_tab() -> None:
    model, fill = _model_controls("")
    if model is None:
        return
    n_seg = int(st.slider("k points per segment", 20, 200, 80, key="bd_nseg"))
    pts, dist, ticks = bt.k_path(model, n_seg)
    e = model.bands(pts)
    gp = bt.gaps(model, fill) if fill else None
    fermi = None if gp is None or gp.metal else 0.5 * (gp.vbm + gp.cbm)
    show_figure(plots.bands_figure(dist, e, ticks, f"Bands of the {model.name.lower()}", fermi, (gp.vbm, gp.cbm) if gp is not None and not gp.metal else None), width="stretch", key="bd_bands")
    m1, m2, m3 = st.columns(3)
    m1.metric("bandwidth (all bands)", f"{float(e.max() - e.min()):.5g}")
    if gp is not None:
        m2.metric("direct gap", f"{gp.direct:.5g}")
        m3.metric("indirect gap" if not gp.metal else "bands overlap", f"{gp.indirect:.5g}" if not gp.metal else "metal")
        if not gp.metal:
            st.caption(f"Valence-band maximum {gp.vbm:.5g} at f = {np.array2string(gp.vbm_at, precision=3)}; conduction-band minimum {gp.cbm:.5g} at f = {np.array2string(gp.cbm_at, precision=3)}; direct gap at f = {np.array2string(gp.direct_at, precision=3)}.")
    sym = bt.symmetries(model)
    st.caption("Symmetries seen in H(k): time reversal H(−k)* = H(k): " + ("yes" if sym.time_reversal else "no") + "; chiral (sublattice) symmetry: " + ("yes" if sym.chiral else "no") + "; spectrum symmetric about E = 0: " + ("yes" if sym.spectrum_symmetric else "no") + "; E(k) = E(−k): " + ("yes" if sym.inversion_k else "no") + ".")
    mass_txt = ""
    try:
        f0 = np.array(model.path[0][1], float)
        mass_txt = f"Effective mass of band 1 at Γ along the first direction: m* = {bt.effective_mass(model, 0, f0):.5g} (ħ = 1)."
        if model.name == "Monatomic chain":
            mass_txt += f" Closed form ħ²/(2 t a²) = {1 / (2 * model.params['t']):.5g}."
    except bt.BandError:
        pass
    if mass_txt:
        st.caption(mass_txt)
    render_checks(_cached(("chk", model.name, model.description, tuple(np.round(model.onsite, 9)), len(model.bonds)), lambda: bt.check_model(model)), "Checks on the model and its Bloch Hamiltonian")
    with st.expander("Density of states"):
        sigma_frac = st.slider("Gaussian broadening (fraction of the bandwidth)", 0.002, 0.05, 0.00625, key="bd_sigma")
        span = float(e.max() - e.min()) or 1.0
        n_k = 4000 if model.dim == 1 else int(st.slider("k points per direction", 40, 300, 160, key="bd_dosn"))
        dos = _cached(("dos", model.name, model.description, sigma_frac, n_k), lambda: bt.density_of_states(model, n_k, sigma_frac * span))
        exact = None
        if model.name == "Monatomic chain":
            exact = bt.chain_dos(dos.energy, model.params["t"], model.params["eps"])
        elif model.name == "Square lattice" and model.params["t2"] == 0 and model.params["eps"] == 0:
            exact = bt.square_dos(dos.energy, model.params["t"])
        show_figure(plots.dos_figure(dos.energy, dos.g, exact), width="stretch", key="bd_dos")
        render_checks(bt.check_dos(model, dos), "Sum rule and closed forms")
    steps = []
    try:
        steps = [bl.bloch_step(model)]
    except Exception:  # noqa: BLE001 -- a model whose symbolic matrix cannot be built simply offers no hand-off
        pass
    render_next_steps([s for s in steps if s is not None], "bd_ns")


def _topology_tab() -> None:
    model, fill = _model_controls("bd_top_")
    if model is None or not fill:
        st.info("Topology needs at least two bands.") if model is not None else None
        return
    try:
        if model.dim == 1:
            _topology_1d(model, fill)
        else:
            _topology_2d(model, fill)
    except bt.BandError as exc:
        st.error(str(exc))


def _topology_1d(model: bt.TBModel, fill: int) -> None:
    z = tp.zak_phase(model, fill)
    nu = tp.winding_number(model)
    m1, m2 = st.columns(2)
    m1.metric("Zak phase γ (mod 2π)", f"{z:.6f} rad = {z / math.pi:.4f} π")
    m2.metric("winding number ν", "not a chiral two-band chain" if nu is None else ("gap closes: undefined" if math.isnan(nu) else f"{nu:+.4f}"))
    known = tp.known_winding(model)
    if known is not None:
        st.caption(f"Closed form for the SSH chain: ν = 1 if w > v, else 0 (here |ν| = {known}).")
    if nu is not None and not math.isnan(nu):
        f = bt.uniform_grid(1, 400)
        show_figure(plots.winding_figure(model.bloch(f)[:, 0, 1]), width="stretch", key="bd_wind")
    ck = _cached(("zak", model.name, model.description, fill), lambda: tp.check_zak_and_edges(model, fill))
    es = tp.open_chain_edge_states(model, fill) if bt.gaps(model, fill, 800).direct > 1e-6 else None
    if es is not None:
        show_figure(plots.chain_spectrum_figure(es.spectrum, es.gap_window), width="stretch", key="bd_chain")
        st.caption(f"An open chain of 60 cells has {es.n_in_gap} state(s) in the bulk gap (shaded).")
    render_checks(ck, "Zak phase, winding number and bulk–boundary correspondence")


def _topology_2d(model: bt.TBModel, fill: int) -> None:
    nk = int(st.slider("k points per direction", 12, 120, 40, key="bd_nk"))
    res = _cached(("chern", model.name, model.description, fill, nk), lambda: tp.chern_number(model, fill, nk))
    m1, m2, m3 = st.columns(3)
    m1.metric("Chern number C", f"{res.chern:+.6f}" if res.gapped else "gapless")
    m2.metric("direct gap", f"{res.min_gap:.5g}")
    m3.metric("largest plaquette flux", f"{res.max_flux:.3f} rad")
    if res.chern_solid_angle is not None:
        st.caption(f"Independent route (solid angle swept by d̂(k), no eigenvectors): C = {res.chern_solid_angle:+.6f}. The lattice sum is an integer by construction once every flux is below π; the real tests are below.")
    kc = tp.known_chern(model)
    if kc is not None:
        st.caption(f"Closed-form phase diagram: |C| = {kc} here ({model.known.get('chern', '')}).")
    if res.gapped:
        show_figure(plots.curvature_figure(res.curvature), width="stretch", key="bd_curv")
    render_checks(res.checks, "Chern number checks")
    if res.gapped:
        ck = _cached(("edge2d", model.name, model.description, fill, nk), lambda: tp.check_edges_2d(model, res, fill))
        try:
            ec = tp.ribbon_edge_count(model, fill, 24, 200)
            show_figure(plots.ribbon_figure(ec.kappa, ec.bands, ec.bottom_weight, ec.top_weight, ec.fermi), width="stretch", key="bd_ribbon")
        except bt.BandError:
            pass
        render_checks(ck, "Bulk–boundary correspondence (a ribbon open along the second lattice direction)")
    if model.name in ("Qi–Wu–Zhang model", "Haldane model"):
        with st.expander("Scan a parameter: C changes only where the gap closes"):
            p = model.params

            def build(x: float) -> bt.TBModel:
                return bt.qwz(x) if model.name == "Qi–Wu–Zhang model" else bt.haldane(p["t"], p["t2"], p["phi"], x)

            if model.name == "Qi–Wu–Zhang model":
                lo, hi, crit, label = -3.0, 3.0, [-2.0, 0.0, 2.0], "m"
            else:
                c0 = 3 * math.sqrt(3) * abs(p["t2"]) * abs(math.sin(p["phi"]))
                lo, hi, crit, label = -2.2 * c0, 2.2 * c0, [-c0, c0], "M"
            scan = _cached(("scan", model.name, tuple(sorted(model.params.items()))), lambda: tp.chern_scan(build, np.linspace(lo, hi, 61), fill, 24, crit))
            show_figure(plots.scan_figure(scan.values, scan.chern, scan.gap, label, crit), width="stretch", key="bd_scan")
            render_checks(scan.checks, "Phase diagram")
    st.caption("A gapless model (graphene, M = 0) has no Chern number; add a staggered mass or the Haldane phase and it becomes a Chern insulator or a trivial one.")


def _kp_tab() -> None:
    kind = st.radio("Potential", ["Square barriers", "Delta comb", "Custom V(x)"], horizontal=True, key="bd_kp_kind")
    try:
        if kind == "Square barriers":
            c1, c2, c3 = st.columns(3)
            pot = kp.barriers(c1.number_input("Well width w", 0.05, 10.0, 1.0, key="bd_kp_w"), c2.number_input("Barrier width b", 0.05, 10.0, 0.5, key="bd_kp_b"), c3.number_input("Barrier height V0", 0.0, 1000.0, 10.0, key="bd_kp_v0"))
        elif kind == "Delta comb":
            c1, c2 = st.columns(2)
            pot = kp.delta_comb(c1.number_input("Period a", 0.1, 10.0, 1.0, key="bd_kp_a"), c2.number_input("Strength λ (V = λ Σ δ(x − na))", -50.0, 50.0, 3.0, key="bd_kp_lam"))
        else:
            c1, c2 = st.columns([3, 1])
            pot = kp.custom(c1.text_input("V(x) on 0 ≤ x < a", "5*(1+cos(2*pi*x/a))".replace("/a", ""), key="bd_kp_expr"), c2.number_input("Period a", 0.1, 10.0, 1.0, key="bd_kp_a2"))
        n_bands = int(st.slider("Bands to find", 2, 5, 3, key="bd_kp_n"))
        rep = _cached(("kp", pot.kind, pot.a, pot.w, pot.b, pot.v0, pot.lam, pot.expr, n_bands), lambda: kp.check_potential(pot, n_bands))
    except bt.BandError as exc:
        st.error(str(exc))
        return
    st.caption("ħ = m = 1, E = q²/2.")
    if not rep.bands.edges:
        render_checks(rep.checks, "Checks")
        return
    e_top = rep.bands.edges[-1][1] * 1.05
    es = np.linspace(rep.bands.energy[0], e_top, 1500)
    f = kp.f_closed(pot, es) if pot.kind != "custom" else kp.f_transfer(pot, es)
    show_figure(plots.kp_figure(es, f, rep.bands.edges), width="stretch", key="bd_kp_f")
    if pot.kind != "custom":
        curves = [kp.dispersion(pot, ed, 120) for ed in rep.bands.edges]
        ks = np.linspace(0.02, 0.98, 25) * math.pi / pot.a
        pw = kp.plane_wave_bands(pot, ks, 30, len(rep.bands.edges))
        show_figure(plots.kp_dispersion_figure(curves, pot.a, (ks, pw)), width="stretch", key="bd_kp_disp")
    st.caption("Band edges: " + "; ".join(f"[{lo:.5g}, {hi:.5g}]" for lo, hi in rep.bands.edges) + (f". Gaps: " + ", ".join(f"{g:.5g}" for g in rep.gaps) if rep.gaps else ""))
    if pot.kind != "custom":
        st.caption(f"Effective mass at the bottom of band 1: m* = {kp.effective_mass(pot, rep.bands, 0):.5g}.")
    render_checks(rep.checks, "Three methods against each other")
    if pot.kind in ("barriers", "delta"):
        render_checks(_cached(("kplim", pot.kind, pot.a, pot.w, pot.b, pot.v0, pot.lam), lambda: kp.check_limits(pot)), "Limits: free electrons, nearly free electrons, tight binding")


def _guide() -> None:
    st.markdown("""
**Bands & DOS.** Choose a tight-binding model (chain, SSH, Rice–Mele, square, graphene, Haldane, Qi–Wu–Zhang) or type your own: lattice vectors, orbitals and bonds `i j R t` (each bond once; the conjugate is
added). The Bloch Hamiltonian H(k) = Σ_R T(R) e^{ik·R} is diagonalised along a high-symmetry path; gaps, effective masses, the density of states and symmetries are derived. The model is checked against a
**real-space ring or torus** (exactly the Bloch eigenvalues), a Gershgorin bound, trace and Parseval identities, and the density of states against its closed forms and sum rule.

**Topology.** In 1-D: the Zak phase (gauge-invariant Wilson loop), the winding number of H₀₁(k), and the **bulk–boundary correspondence** — an open SSH chain has 2|ν| states in the gap, localised at the ends.
In 2-D: the Chern number by the Fukui–Hatsugai–Suzuki lattice method (an integer *by construction* once every plaquette flux is below π, so that is not the test), compared with an eigenvector-free solid-angle
formula, stability under refinement, the phase diagram (C changes only where the gap closes) and the **edge-state count** of a ribbon (|C| net branches per edge). Where the gap is under 1.5 % of the bandwidth the
edge count is skipped and the page says so.

**Kronig–Penney.** Square barriers, a delta comb or any V(x), by the closed form cos ka = f(E), by a transfer matrix, and by plane waves: they must agree, the band edges must obey the oscillation theorem, and the
limits (free electrons, the 2|V_G| gap of nearly free electrons, one finite well in the tight-binding limit) are tested.

**Limits.** Spinless single-particle models; ħ = 1; the Berry quantities use the periodic gauge (the Zak phase depends on the choice of unit cell, as it must). Graphene (gapless) has no Chern number.
Hand-off: H(k) opens in the Matrix workbench's eigenvalue sweep (set the sweep parameter to k).
""")


def render_band_tab() -> None:
    st.subheader("🌐 Band structure & topology")
    st.caption("Tight-binding bands, density of states, Berry phase and Chern number with bulk–boundary correspondence, and the Kronig–Penney model by three independent methods.")
    render_template_bar("band_structure", _template_payload)
    tabs = st.tabs(["📈 Bands & DOS", "🌀 Topology", "∿ Kronig–Penney", "📖 Guide"])
    with tabs[0]:
        _bands_tab()
    with tabs[1]:
        _topology_tab()
    with tabs[2]:
        _kp_tab()
    with tabs[3]:
        _guide()
