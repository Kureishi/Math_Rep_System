"""
Optics, part 2: POLARIZATION -- Jones calculus, Stokes vectors, Mueller matrices -- Streamlit-free.

CONVENTIONS (stated because every sign in polarization optics depends on them, and a textbook with the opposite choice gives the
opposite handedness):
  * the wave travels along +z toward the observer and varies as exp[i(kz − ωt)] (Hecht's convention);
  * x is horizontal, y vertical, and angles are measured counter-clockwise from x as the observer sees them;
  * RIGHT-circular light rotates CLOCKWISE as seen by an observer facing the source: E ∝ (1, −i)/√2; LEFT-circular is (1, +i)/√2;
  * Stokes parameters  S0 = |Ex|² + |Ey|²,  S1 = |Ex|² − |Ey|²,  S2 = 2 Re(Ex* Ey),  S3 = −2 Im(Ex* Ey),  so S3 > 0 is RIGHT-circular;
  * a retarder with retardance δ and fast axis at θ delays the SLOW axis by +δ in phase: J = R(θ) diag(1, e^{iδ}) R(−θ), so a
    quarter-wave plate with its fast axis horizontal turns 45° linear light into LEFT-circular light, (1, i)/√2.

ELEMENTS (a small text language, `parse_sequence`):   P θ   HWP θ   QWP θ   WP delta=δ theta=θ   ROT θ   ND t   PP tmax tmin θ   CPR   CPL   DEP d
(P linear polarizer, HWP/QWP half/quarter-wave plates, WP a general retarder, ROT an optical rotator, ND a neutral-density filter
of intensity transmission t, PP a partial polarizer, CPR/CPL circular polarizers, DEP a depolarizer that keeps a fraction d of the
polarization.) Angles are in degrees. The first six (and ND, PP, CPR/CPL) have a Jones matrix; DEP does not, so a sequence that
contains it is followed with Stokes vectors and Mueller matrices only.

MUELLER MATRICES are built from Jones matrices by M_ij = ½ Tr(Σ_i J Σ_j J†) with Σ = (I, σz, σx, −σy), which makes the Stokes
convention above hold by construction, and are accepted only if the Cloude coherency matrix is positive semi-definite
(`mueller_is_physical`), the necessary and sufficient condition for a Mueller matrix to describe a real device.

CHECKS: the Stokes inequality at every stage, intensity never increasing for passive elements and conserved for lossless ones
(J†J = I), the Jones path against the Mueller path, physical realisability of every Mueller matrix, a retarder acting on the
Poincaré sphere as a rotation by δ about the axis (cos 2θ, sin 2θ, 0), and Malus' law.
"""
import math
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from math_rep.modules.matrix_core import MatrixInputError, parse_cell
from math_rep.modules.optics_rays import OpticsError
from math_rep.modules.quantum_common import CheckList

I2 = np.eye(2, dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA = [I2, SZ, SX, -SY]                      # S_i = Tr(Σ_i ρ) with ρ = E E†  (gives S3 > 0 for right-circular light)
TOL = 1e-9

NAMED_STATES = {
    "H": ("horizontal linear", np.array([1, 0], dtype=complex)), "V": ("vertical linear", np.array([0, 1], dtype=complex)),
    "D": ("diagonal (+45°)", np.array([1, 1], dtype=complex) / math.sqrt(2)), "A": ("anti-diagonal (−45°)", np.array([1, -1], dtype=complex) / math.sqrt(2)),
    "R": ("right circular", np.array([1, -1j], dtype=complex) / math.sqrt(2)), "L": ("left circular", np.array([1, 1j], dtype=complex) / math.sqrt(2)),
}


# ------------------------------------------------------------------------------------------ states

def rotation(theta_deg: float) -> np.ndarray:
    t = math.radians(theta_deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]], dtype=complex)


def jones_from_angles(azimuth_deg: float, ellipticity_deg: float) -> np.ndarray:
    """Unit Jones vector with the major axis at `azimuth` and ellipticity angle χ (tan χ = minor/major; χ > 0 right-handed)."""
    if abs(ellipticity_deg) > 45 + 1e-12:
        raise OpticsError("The ellipticity angle must lie between −45° and +45°.")
    c = math.radians(ellipticity_deg)
    return rotation(azimuth_deg) @ np.array([math.cos(c), -1j * math.sin(c)], dtype=complex)


def stokes(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype=complex)
    return np.array([abs(e[0]) ** 2 + abs(e[1]) ** 2, abs(e[0]) ** 2 - abs(e[1]) ** 2, 2 * (np.conj(e[0]) * e[1]).real, -2 * (np.conj(e[0]) * e[1]).imag])


def stokes_from_density(rho: np.ndarray) -> np.ndarray:
    return np.array([np.trace(s @ rho).real for s in SIGMA])


def density_from_stokes(s: np.ndarray) -> np.ndarray:
    return 0.5 * sum((s[i] * SIGMA[i] for i in range(4)), np.zeros((2, 2), dtype=complex))


@dataclass
class Ellipse:
    intensity: float
    dop: float
    azimuth: float            # degrees, in (−90, 90]
    ellipticity: float        # degrees, −45..45
    handedness: str           # "right" | "left" | "linear" | "unpolarized"
    axis_ratio: float         # minor/major of the ellipse of the POLARIZED part


def ellipse_parameters(s: np.ndarray) -> Ellipse:
    s0 = float(s[0])
    pol = math.sqrt(max(0.0, s[1] ** 2 + s[2] ** 2 + s[3] ** 2))
    if s0 <= 1e-15:
        return Ellipse(0.0, 0.0, 0.0, 0.0, "unpolarized", 0.0)
    dop = min(1.0, pol / s0)
    if pol <= 1e-12 * max(1.0, s0):
        return Ellipse(s0, 0.0, 0.0, 0.0, "unpolarized", 0.0)
    psi = 0.5 * math.degrees(math.atan2(s[2], s[1]))
    chi = 0.5 * math.degrees(math.asin(max(-1.0, min(1.0, s[3] / pol))))
    hand = "linear" if abs(s[3]) <= 1e-9 * pol else ("right" if s[3] > 0 else "left")
    return Ellipse(s0, dop, psi, chi, hand, abs(math.tan(math.radians(chi))))


# ------------------------------------------------------------------------------------------ elements

@dataclass(frozen=True)
class PolElement:
    kind: str
    label: str
    jones: np.ndarray | None          # None for depolarizing elements
    mueller: np.ndarray
    lossless: bool                    # J†J = I
    jones_sym: sp.Matrix | None = None
    params: dict[str, float] = field(default_factory=dict)


def mueller_from_jones(j: np.ndarray) -> np.ndarray:
    return np.array([[0.5 * np.trace(SIGMA[i] @ j @ SIGMA[k] @ j.conj().T).real for k in range(4)] for i in range(4)])


def _sym_rotation(theta: sp.Expr) -> sp.Matrix:
    t = sp.pi * theta / 180
    return sp.Matrix([[sp.cos(t), -sp.sin(t)], [sp.sin(t), sp.cos(t)]])


def _build(kind: str, label: str, j_sym: sp.Matrix, params: dict[str, float], lossless: bool) -> PolElement:
    j = np.array(j_sym.evalf(), dtype=complex)
    return PolElement(kind, label, j, mueller_from_jones(j), lossless, j_sym.applyfunc(sp.simplify), params)


def linear_polarizer(theta: sp.Expr) -> PolElement:
    r = _sym_rotation(theta)
    return _build("polarizer", f"linear polarizer at {sp.sstr(theta)}°", r * sp.Matrix([[1, 0], [0, 0]]) * r.T, {"theta": float(sp.N(theta))}, False)


def retarder(delta: sp.Expr, theta: sp.Expr, name: str | None = None) -> PolElement:
    r = _sym_rotation(theta)
    d = sp.pi * delta / 180
    label = name or f"retarder δ = {sp.sstr(delta)}°, fast axis {sp.sstr(theta)}°"
    return _build("retarder", label, r * sp.Matrix([[1, 0], [0, sp.exp(sp.I * d)]]) * r.T, {"delta": float(sp.N(delta)), "theta": float(sp.N(theta))}, True)


def rotator(theta: sp.Expr) -> PolElement:
    return _build("rotator", f"rotator by {sp.sstr(theta)}°", _sym_rotation(theta), {"theta": float(sp.N(theta))}, True)


def neutral_density(t: sp.Expr) -> PolElement:
    if not (t.is_number and 0 < t <= 1):
        raise OpticsError("An ND filter's intensity transmission must lie in (0, 1].")
    return _build("nd", f"ND filter, intensity transmission {sp.sstr(t)}", sp.sqrt(t) * sp.eye(2), {"t": float(sp.N(t))}, False)


def partial_polarizer(tmax: sp.Expr, tmin: sp.Expr, theta: sp.Expr) -> PolElement:
    if not (tmax.is_number and tmin.is_number and 0 <= tmin <= tmax <= 1):
        raise OpticsError("A partial polarizer needs 0 ≤ tmin ≤ tmax ≤ 1 (intensity transmissions along and across its axis).")
    r = _sym_rotation(theta)
    return _build("partial", f"partial polarizer T∥ = {sp.sstr(tmax)}, T⊥ = {sp.sstr(tmin)} at {sp.sstr(theta)}°", r * sp.Matrix([[sp.sqrt(tmax), 0], [0, sp.sqrt(tmin)]]) * r.T,
                  {"tmax": float(sp.N(tmax)), "tmin": float(sp.N(tmin)), "theta": float(sp.N(theta))}, False)


def circular_polarizer(handedness: str) -> PolElement:
    v = sp.Matrix([1, -sp.I]) / sp.sqrt(2) if handedness == "right" else sp.Matrix([1, sp.I]) / sp.sqrt(2)
    return _build("circular", f"{handedness}-circular polarizer", v * v.H, {}, False)


def depolarizer(d: sp.Expr) -> PolElement:
    if not (d.is_number and 0 <= d <= 1):
        raise OpticsError("A depolarizer keeps a fraction d of the polarization, 0 ≤ d ≤ 1.")
    m = np.diag([1.0, float(sp.N(d)), float(sp.N(d)), float(sp.N(d))])
    return PolElement("depolarizer", f"depolarizer keeping {sp.sstr(d)} of the polarization", None, m, False, None, {"d": float(sp.N(d))})


# ------------------------------------------------------------------------------------------ the text language

_SPLIT = re.compile(r"[,;\n]+")


def _angle(text: str, what: str) -> sp.Expr:
    try:
        return parse_cell(text, [])
    except MatrixInputError as exc:
        raise OpticsError(f"{what}: {exc}") from None


def parse_sequence(text: str) -> list[PolElement]:
    """Elements in the order the light meets them. Raises OpticsError naming the token."""
    if not text or not text.strip():
        raise OpticsError("The sequence is empty: add an element, for example  P 0, HWP 22.5, P 90.")
    out: list[PolElement] = []
    for raw in _SPLIT.split(text.strip()):
        tok = raw.strip()
        if not tok:
            continue
        parts = tok.replace("=", " = ").split()
        key = parts[0].upper()
        rest = parts[1:]
        vals: dict[str, str] = {}
        pos: list[str] = []
        i = 0
        while i < len(rest):
            if i + 2 < len(rest) + 0 and rest[i + 1] == "=":
                vals[rest[i].lower()] = rest[i + 2]
                i += 3
            else:
                pos.append(rest[i])
                i += 1

        def arg(names: tuple[str, ...], index: int, default: str | None = None) -> str:
            for nme in names:
                if nme in vals:
                    return vals[nme]
            if index < len(pos):
                return pos[index]
            if default is not None:
                return default
            raise OpticsError(f"'{tok}': {key} needs {names[0]}.")
        if key in ("P", "POL"):
            out.append(linear_polarizer(_angle(arg(("theta", "angle"), 0, "0"), "P angle")))
        elif key == "HWP":
            out.append(retarder(sp.Integer(180), _angle(arg(("theta", "angle"), 0, "0"), "HWP angle"), f"half-wave plate, fast axis {arg(('theta', 'angle'), 0, '0')}°"))
        elif key == "QWP":
            out.append(retarder(sp.Integer(90), _angle(arg(("theta", "angle"), 0, "0"), "QWP angle"), f"quarter-wave plate, fast axis {arg(('theta', 'angle'), 0, '0')}°"))
        elif key in ("WP", "RET", "RETARDER"):
            out.append(retarder(_angle(arg(("delta", "retardance"), 0), "WP retardance"), _angle(arg(("theta", "angle"), 1, "0"), "WP angle")))
        elif key in ("ROT", "ROTATOR"):
            out.append(rotator(_angle(arg(("theta", "angle"), 0), "ROT angle")))
        elif key == "ND":
            out.append(neutral_density(_angle(arg(("t", "transmission"), 0), "ND transmission")))
        elif key == "PP":
            out.append(partial_polarizer(_angle(arg(("tmax",), 0), "PP tmax"), _angle(arg(("tmin",), 1), "PP tmin"), _angle(arg(("theta", "angle"), 2, "0"), "PP angle")))
        elif key == "CPR":
            out.append(circular_polarizer("right"))
        elif key == "CPL":
            out.append(circular_polarizer("left"))
        elif key in ("DEP", "DEPOLARIZER"):
            out.append(depolarizer(_angle(arg(("d",), 0, "0"), "DEP fraction")))
        else:
            raise OpticsError(f"Unknown element '{parts[0]}'. Use: P, HWP, QWP, WP, ROT, ND, PP, CPR, CPL, DEP.")
    if not out:
        raise OpticsError("The sequence is empty.")
    return out


def parse_input_state(text: str) -> np.ndarray:
    """A Jones vector from a name (H V D A R L), 'azimuth=ψ ellipticity=χ' in degrees, or two complex components 'ex, ey'. Normalised."""
    t = (text or "").strip()
    if t.upper() in NAMED_STATES:
        return NAMED_STATES[t.upper()][1].copy()
    m = re.fullmatch(r"\s*(?:azimuth|psi|ψ)\s*=\s*(\S+)\s*[, ]\s*(?:ellipticity|chi|χ)\s*=\s*(\S+)\s*", t, flags=re.I)
    if m:
        return jones_from_angles(float(sp.N(_angle(m.group(1), "azimuth"))), float(sp.N(_angle(m.group(2), "ellipticity"))))
    parts = [p for p in re.split(r"[;,]", t) if p.strip()]
    if len(parts) == 2:
        try:
            e = np.array([complex(sp.N(parse_cell(p, []))) for p in parts], dtype=complex)
        except (MatrixInputError, TypeError, ValueError):
            raise OpticsError("The two Jones components must be numbers (complex allowed: 1, I  or  1, -I).") from None
        nrm = np.linalg.norm(e)
        if nrm == 0:
            raise OpticsError("A Jones vector cannot be zero.")
        return e / nrm
    raise OpticsError("Give the input as a name (H, V, D, A, R, L), as  azimuth=30 ellipticity=10  (degrees), or as two Jones components  1, I.")


# ------------------------------------------------------------------------------------------ analysis

def mueller_is_physical(m: np.ndarray, tol: float = 1e-9) -> tuple[bool, float]:
    """Cloude's test: H = ¼ Σ_ij M_ij (Σ_i ⊗ Σ_j*) must be positive semi-definite. Returns (physical, smallest eigenvalue)."""
    h = np.zeros((4, 4), dtype=complex)
    for i in range(4):
        for j in range(4):
            h += 0.25 * m[i, j] * np.kron(SIGMA[i], SIGMA[j].conj())
    w = np.linalg.eigvalsh((h + h.conj().T) / 2)
    return bool(w.min() >= -tol * max(1.0, float(np.abs(m).max()))), float(w.min())


@dataclass
class Stage:
    label: str
    stokes: np.ndarray
    ellipse: Ellipse
    jones: np.ndarray | None


@dataclass
class PolarizationRun:
    stages: list[Stage]
    mueller: np.ndarray
    jones: np.ndarray | None
    elements: list[PolElement]
    checks: CheckList = field(default_factory=CheckList)


def run_sequence(elements: list[PolElement], e_in: np.ndarray | None = None, s_in: np.ndarray | None = None) -> PolarizationRun:
    """The state after every element. Give a Jones vector (a fully polarized input) or a Stokes vector (any input, needed for
    partially polarized light or a depolarizer)."""
    if e_in is None and s_in is None:
        raise OpticsError("Give an input state.")
    s0 = stokes(e_in) if e_in is not None else np.asarray(s_in, dtype=float)
    jones_path = e_in is not None and all(el.jones is not None for el in elements)
    stages = [Stage("input", s0, ellipse_parameters(s0), e_in if e_in is not None else None)]
    s = s0.copy()
    e = np.asarray(e_in, dtype=complex).copy() if jones_path and e_in is not None else None
    m_tot = np.eye(4)
    j_tot = np.eye(2, dtype=complex) if jones_path else None
    for el in elements:
        s = el.mueller @ s
        m_tot = el.mueller @ m_tot
        if jones_path and el.jones is not None:
            e = el.jones @ e
            j_tot = el.jones @ j_tot
        stages.append(Stage(el.label, s.copy(), ellipse_parameters(s), e.copy() if e is not None else None))
    run = PolarizationRun(stages, m_tot, j_tot, elements)
    check_run(run, s0)
    return run


def check_run(run: PolarizationRun, s_in: np.ndarray) -> None:
    cl = run.checks
    # (1) the Stokes inequality at every stage
    worst = max((np.sqrt(max(0.0, st.stokes[1] ** 2 + st.stokes[2] ** 2 + st.stokes[3] ** 2)) - st.stokes[0]) / max(1e-12, abs(st.stokes[0])) for st in run.stages if st.stokes[0] > 1e-12) \
        if any(st.stokes[0] > 1e-12 for st in run.stages) else 0.0
    cl.add("every stage satisfies S0 ≥ √(S1² + S2² + S3²) (degree of polarization ≤ 1)", worst <= 1e-9, f"largest excess {worst:.1e}")
    # (2) intensity: never grows; unchanged across lossless elements
    grows = [st.label for prev, st in zip(run.stages, run.stages[1:]) if st.stokes[0] > prev.stokes[0] * (1 + 1e-9) + 1e-12]
    cl.add("no passive element increases the intensity", not grows, "intensity is non-increasing along the sequence" if not grows else f"increases at: {', '.join(grows)}")
    lossless_ok = True
    detail = "J†J = I for every lossless element and the intensity is unchanged across it"
    for prev, st, el in zip(run.stages, run.stages[1:], run.elements):
        if el.lossless and el.jones is not None:
            unitary = np.allclose(el.jones.conj().T @ el.jones, np.eye(2), atol=1e-9)
            kept = abs(st.stokes[0] - prev.stokes[0]) <= 1e-9 * max(1.0, prev.stokes[0])
            if not (unitary and kept):
                lossless_ok = False
                detail = f"{el.label}: unitary={unitary}, intensity kept={kept}"
    if any(el.lossless for el in run.elements):
        cl.add("lossless elements are unitary and conserve intensity", lossless_ok, detail)
    # (3) Jones path against Mueller path
    if run.jones is not None and run.stages[0].jones is not None:
        s_j = stokes(run.jones @ run.stages[0].jones)
        s_m = run.mueller @ s_in
        diff = float(np.max(np.abs(s_j - s_m)))
        cl.add("Stokes vector from the Jones matrix equals M·S_in from the Mueller matrix", diff <= 1e-9 * max(1.0, s_in[0]), f"largest difference {diff:.1e}")
        cl.add("the total Mueller matrix equals the Mueller matrix built from the total Jones matrix", bool(np.allclose(run.mueller, mueller_from_jones(run.jones), atol=1e-9)), "M(J_total) = M_k ⋯ M_1")
    # (4) every Mueller matrix is physically realisable
    bad = [el.label for el in run.elements if not mueller_is_physical(el.mueller)[0]]
    ok_total, lam = mueller_is_physical(run.mueller)
    cl.add("every element's Mueller matrix passes Cloude's positivity test", not bad, "all coherency matrices are positive semi-definite" if not bad else f"fails for: {', '.join(bad)}")
    cl.add("the total Mueller matrix passes Cloude's positivity test", ok_total, f"smallest coherency eigenvalue {lam:.2e}")
    # (5) a pure retarder is a rotation of the Poincaré sphere by its retardance about (cos 2θ, sin 2θ, 0)
    for el in run.elements:
        if el.kind == "retarder":
            r3 = el.mueller[1:, 1:]
            delta, theta = math.radians(el.params["delta"]), math.radians(el.params["theta"])
            orth = np.allclose(r3 @ r3.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(r3) - 1) < 1e-9
            axis = np.array([math.cos(2 * theta), math.sin(2 * theta), 0.0])
            fixed = np.allclose(r3 @ axis, axis, atol=1e-9)
            ang = math.acos(max(-1.0, min(1.0, (np.trace(r3) - 1) / 2)))
            cl.add(f"{el.label}: acts on the Poincaré sphere as a rotation by δ about (cos 2θ, sin 2θ, 0)", orth and fixed and abs(ang - (delta % (2 * math.pi) if (delta % (2 * math.pi)) <= math.pi else 2 * math.pi - (delta % (2 * math.pi)))) < 1e-8,
                   f"rotation angle {math.degrees(ang):.6g}° (δ = {el.params['delta']:.6g}°)")
            break


def analyzer_scan(s_in: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    """Intensity behind an ideal linear analyzer at each angle (from the Stokes vector alone: ½(S0 + S1 cos 2θ + S2 sin 2θ))."""
    th = np.radians(angles_deg)
    return 0.5 * (s_in[0] + s_in[1] * np.cos(2 * th) + s_in[2] * np.sin(2 * th))


def check_malus(alpha_deg: float, theta_deg: float) -> tuple[bool, float, float]:
    """Malus' law for a linear input at α through a polarizer at θ: I/I0 = cos²(θ − α), computed through the Jones matrix."""
    e = jones_from_angles(alpha_deg, 0.0)
    out = linear_polarizer(sp.Float(theta_deg)).jones @ e
    got = float(np.vdot(out, out).real)
    want = math.cos(math.radians(theta_deg - alpha_deg)) ** 2
    return abs(got - want) < 1e-9, got, want


def eigenpolarizations(j: np.ndarray) -> list[tuple[complex, np.ndarray, Ellipse]]:
    """The input states a Jones matrix leaves unchanged in polarization (its eigenvectors), with eigenvalues and ellipses."""
    w, v = np.linalg.eig(j)
    return [(w[i], v[:, i] / np.linalg.norm(v[:, i]), ellipse_parameters(stokes(v[:, i] / np.linalg.norm(v[:, i])))) for i in range(2)]
