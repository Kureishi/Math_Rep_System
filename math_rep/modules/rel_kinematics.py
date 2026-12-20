"""
Special relativity, part 2: PARTICLE KINEMATICS -- Streamlit-free, natural units (c = 1; masses, energies and momenta in one unit such as GeV).

TWO-BODY → TWO-BODY (1 + 2 → 3 + 4, the target at rest in the lab). The Mandelstam variables s = (p₁ + p₂)², t = (p₁ − p₃)², u = (p₁ − p₄)² obey s + t + u = Σ m². In the centre-of-mass frame
        p* = λ^{1/2}(s, m₁², m₂²)/(2√s)   (the Källén function λ(a, b, c) = a² + b² + c² − 2ab − 2ac − 2bc),
and the THRESHOLD energy for producing masses Σm_f from a beam of mass m₁ on a target m₂ at rest is E_th = ((Σm_f)² − m₁² − m₂²)/(2 m₂); at threshold every product moves with the velocity of the centre of mass.
EVENTS ARE BUILT, NOT ASSUMED: the final state is set up in the CM frame at a chosen angle and boosted to the lab with the Lorentz matrices of modules/rel_lorentz.py; then the checks look at the resulting four-vectors:
4-momentum conservation, every particle on its mass shell, s + t + u = Σm², p* from the Källén formula against p* from boosting the beam into the CM frame, the lab angle against the closed form tan θ = sin θ*/(γ (cos θ* + β/β₃*)),
the MAXIMUM lab angle when the CM velocity exceeds the product's CM velocity, the extremes of t at θ* = 0 and π.
TWO-BODY DECAY M → m₁ + m₂: E₁* = (M² + m₁² − m₂²)/(2M), p* = λ^{1/2}/(2M); for a parent in flight the lab energy of a decay product from an isotropic decay is UNIFORMLY distributed between γ(E* − β p*) and γ(E* + β p*)
(a Monte Carlo with a fixed seed tests this), and the opening angle has a minimum for a fast parent. COMPTON scattering is a 2 → 2 with a massless beam: E'/E = 1/(1 + (E/m)(1 − cos θ)) is compared with the constructed event.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from math_rep.modules import rel_lorentz as rl
from math_rep.modules.rel_lorentz import RelError, mdot
from math_rep.modules.quantum_common import CheckList


def kallen(a: float, b: float, c: float) -> float:
    return a * a + b * b + c * c - 2 * a * b - 2 * a * c - 2 * b * c


def threshold_energy(m1: float, m2: float, finals: list[float]) -> float:
    """Beam energy (target at rest) at which the final state can just be produced."""
    if m1 < 0 or m2 <= 0 or any(m < 0 for m in finals) or not finals:
        raise RelError("Use m₁ ≥ 0, m₂ > 0 and non-negative final masses.")
    return max((sum(finals) ** 2 - m1 ** 2 - m2 ** 2) / (2 * m2), m1)


def s_from_lab(m1: float, m2: float, e1: float) -> float:
    if e1 < m1:
        raise RelError("The beam energy cannot be below its mass.")
    return m1 ** 2 + m2 ** 2 + 2 * e1 * m2


def cm_momentum(s: float, m1: float, m2: float) -> float:
    lam = kallen(s, m1 ** 2, m2 ** 2)
    if lam < 0:
        raise RelError(f"√s = {math.sqrt(s):.6g} is below the threshold m₁ + m₂ = {m1 + m2:.6g}.")
    return math.sqrt(lam) / (2 * math.sqrt(s))


@dataclass
class Event:
    p1: np.ndarray
    p2: np.ndarray
    p3: np.ndarray
    p4: np.ndarray
    masses: tuple[float, float, float, float]
    cos_cm: float
    beta_cm: np.ndarray
    s: float
    checks: CheckList = field(default_factory=CheckList)

    @property
    def mandelstam(self) -> tuple[float, float, float]:
        return mdot(self.p1 + self.p2, self.p1 + self.p2), mdot(self.p1 - self.p3, self.p1 - self.p3), mdot(self.p1 - self.p4, self.p1 - self.p4)


def build_event(m1: float, m2: float, m3: float, m4: float, e_lab: float, cos_cm: float, phi: float = 0.0) -> Event:
    """1 + 2 → 3 + 4 with the target at rest and the beam along +z; the product 3 goes at the CM angle θ* (cos θ* = cos_cm)."""
    if not -1.0 <= cos_cm <= 1.0:
        raise RelError("cos θ* must lie in [−1, 1].")
    s = s_from_lab(m1, m2, e_lab)
    if math.sqrt(s) < m3 + m4 - 1e-12:
        raise RelError(f"Below threshold: √s = {math.sqrt(s):.6g} < m₃ + m₄ = {m3 + m4:.6g}.")
    pl = math.sqrt(max(e_lab ** 2 - m1 ** 2, 0.0))
    p1 = np.array([e_lab, 0, 0, pl])
    p2 = np.array([m2, 0, 0, 0])
    beta_cm = np.array([0, 0, pl / (e_lab + m2)])
    lam = rl.boost(beta_cm)                                  # x' = Λ x: lab → CM frame (the CM moves with +β)
    pf = math.sqrt(max(kallen(s, m3 ** 2, m4 ** 2), 0.0)) / (2 * math.sqrt(s))
    sin = math.sqrt(max(1 - cos_cm ** 2, 0.0))
    e3, e4 = math.sqrt(m3 ** 2 + pf ** 2), math.sqrt(m4 ** 2 + pf ** 2)
    d = np.array([sin * math.cos(phi), sin * math.sin(phi), cos_cm])
    p3_cm, p4_cm = np.concatenate([[e3], pf * d]), np.concatenate([[e4], -pf * d])
    back = np.linalg.inv(lam)                                # CM → lab
    ev = Event(p1, p2, back @ p3_cm, back @ p4_cm, (m1, m2, m3, m4), cos_cm, beta_cm, s)
    ck = ev.checks
    tot_in, tot_out = p1 + p2, ev.p3 + ev.p4
    ck.add("four-momentum is conserved: p₁ + p₂ = p₃ + p₄", float(np.abs(tot_in - tot_out).max()) < 1e-10 * max(1.0, abs(e_lab)), f"largest component of the difference {np.abs(tot_in - tot_out).max():.1e}")
    off = max(abs(mdot(p, p) - m ** 2) for p, m in zip((p1, p2, ev.p3, ev.p4), (m1, m2, m3, m4)))
    ck.add("every particle is on its mass shell: p² = m²", off < 1e-9 * max(1.0, e_lab ** 2), f"largest |p² − m²| = {off:.1e}")
    s_, t_, u_ = ev.mandelstam
    ck.add("s + t + u = m₁² + m₂² + m₃² + m₄²", abs(s_ + t_ + u_ - (m1 ** 2 + m2 ** 2 + m3 ** 2 + m4 ** 2)) < 1e-9 * max(1.0, s), f"s = {s_:.6g}, t = {t_:.6g}, u = {u_:.6g}; sum {s_ + t_ + u_:.8g}")
    ck.add("s from the final state equals s from the initial state, (p₃ + p₄)² = (p₁ + p₂)²", abs(mdot(tot_out, tot_out) - s) < 1e-9 * max(1.0, s), f"{mdot(tot_out, tot_out):.8g} against {s:.8g}")
    p1_cm = lam @ p1
    pi_cm = float(np.linalg.norm(p1_cm[1:]))
    ck.add("p* from the Källén function equals |p₁| after boosting the beam into the CM frame", abs(pi_cm - cm_momentum(s, m1, m2)) < 1e-9 * max(1.0, pi_cm), f"{pi_cm:.10g} against {cm_momentum(s, m1, m2):.10g}")
    return ev


def lab_angle(m1: float, m2: float, m3: float, m4: float, e_lab: float, cos_cm: float) -> tuple[float, float]:
    """(θ_lab from the closed form tan θ = sin θ*/(γ (cos θ* + β/β₃*)), θ_lab from the constructed event)."""
    ev = build_event(m1, m2, m3, m4, e_lab, cos_cm)
    pl = ev.p3[1:]
    th_event = math.atan2(math.hypot(pl[0], pl[1]), pl[2])
    beta = float(ev.beta_cm[2])
    g = 1 / math.sqrt(1 - beta ** 2)
    pf = math.sqrt(max(kallen(ev.s, m3 ** 2, m4 ** 2), 0.0)) / (2 * math.sqrt(ev.s))
    e3 = math.sqrt(m3 ** 2 + pf ** 2)
    b3 = pf / e3
    sin = math.sqrt(max(1 - cos_cm ** 2, 0.0))
    th_formula = math.atan2(sin, g * (cos_cm + beta / b3))
    return th_formula, th_event


def check_kinematics(m1: float, m2: float, m3: float, m4: float, e_lab: float) -> CheckList:
    """Scan the CM angle: the lab angle formula, the maximum lab angle, the range of t, and the threshold behaviour."""
    ck = CheckList()
    cs = np.linspace(-1, 1, 41)
    worst = 0.0
    for c in cs:
        a, b = lab_angle(m1, m2, m3, m4, e_lab, float(c))
        worst = max(worst, abs(a - b))
    ck.add("the lab angle of a product equals the closed form tan θ = sin θ*/(γ (cos θ* + β/β₃*)) at 41 CM angles", worst < 1e-8, f"largest difference {worst:.1e} rad")
    evs = [build_event(m1, m2, m3, m4, e_lab, float(c)) for c in cs]
    ts = np.array([e.mandelstam[1] for e in evs])
    s = evs[0].s
    pi, pf = cm_momentum(s, m1, m2), cm_momentum(s, m3, m4)
    e1s = math.sqrt(m1 ** 2 + pi ** 2)
    e3s = math.sqrt(m3 ** 2 + pf ** 2)
    t_ext = (m1 ** 2 + m3 ** 2 - 2 * (e1s * e3s - pi * pf), m1 ** 2 + m3 ** 2 - 2 * (e1s * e3s + pi * pf))      # θ* = 0 (t_max, forward) and π (t_min)
    ck.add("t runs between m₁² + m₃² − 2(E₁*E₃* ∓ p*p'*) as the CM angle goes from 0 to π", abs(ts.max() - t_ext[0]) < 1e-8 * max(1.0, abs(t_ext[0])) and abs(ts.min() - t_ext[1]) < 1e-8 * max(1.0, abs(t_ext[1])),
           f"constructed range [{ts.min():.6g}, {ts.max():.6g}], closed form [{t_ext[1]:.6g}, {t_ext[0]:.6g}]")
    beta_cm = float(evs[0].beta_cm[2])
    pf_e = math.sqrt(m3 ** 2 + pf ** 2)
    b3 = pf / pf_e
    near_back = [build_event(m1, m2, m3, m4, e_lab, float(c)) for c in -1 + np.logspace(-9, -2, 20)]            # the approach to backward scattering in the CM frame
    angles = np.array([math.atan2(math.hypot(*e.p3[1:3]), e.p3[3]) for e in [*evs, *near_back]])
    if beta_cm > b3 + 1e-9:
        g3, gcm = 1 / math.sqrt(1 - b3 ** 2), 1 / math.sqrt(1 - beta_cm ** 2)
        th_max = math.asin(min(1.0, g3 * b3 / (gcm * beta_cm)))
        scan = np.array([lab_angle(m1, m2, m3, m4, e_lab, float(c))[1] for c in np.linspace(-1, 1, 4001)])
        ck.add("when the CM moves faster than the product does in the CM frame there is a MAXIMUM lab angle, sin θ_max = γ₃β₃/(γ_cm β_cm)", abs(scan.max() - th_max) < 1e-5, f"scan {scan.max():.8f} rad, formula {th_max:.8f} rad ({math.degrees(th_max):.4f}°)")
    elif abs(beta_cm - b3) <= 1e-9 * max(1.0, b3):
        ck.add("β_cm = β₃* exactly (equal-mass elastic scattering): the lab angle reaches π/2 and no more", abs(float(angles.max()) - math.pi / 2) < 0.01 and float(angles.max()) <= math.pi / 2 + 1e-9, f"largest lab angle in the scan {math.degrees(angles.max()):.3f}°")
    else:
        ck.add("the CM does not outrun the product (β_cm < β₃*): the lab angle reaches π (backward scattering exists)", float(angles.max()) > math.pi / 2, f"largest lab angle in the scan {math.degrees(angles.max()):.2f}°")
    return ck


def threshold_check(m1: float, m2: float, finals: list[float]) -> CheckList:
    """At the threshold energy every product moves with the CM velocity; just below it the process is forbidden."""
    ck = CheckList()
    e_th = threshold_energy(m1, m2, finals)
    s = s_from_lab(m1, m2, e_th)
    ck.add("at E_th, √s equals the sum of the final masses", abs(math.sqrt(s) - sum(finals)) < 1e-9 * max(1.0, sum(finals)), f"√s = {math.sqrt(s):.10g}, Σm_f = {sum(finals):.10g}")
    if len(finals) == 2:
        ev = build_event(m1, m2, finals[0], finals[1], e_th * (1 + 1e-12), 0.3)
        v3, v4, vcm = ev.p3[1:] / ev.p3[0], ev.p4[1:] / ev.p4[0], ev.beta_cm
        ck.add("at threshold both products move with the velocity of the centre of mass (they are at rest in the CM frame)", float(np.abs(v3 - vcm).max()) < 1e-5 and float(np.abs(v4 - vcm).max()) < 1e-5, f"β_cm = {vcm[2]:.8f}; β₃ = {np.array2string(v3, precision=8)}, β₄ = {np.array2string(v4, precision=8)}")
        try:
            build_event(m1, m2, finals[0], finals[1], e_th * (1 - 1e-6) if e_th > m1 * (1 + 1e-6) else m1, 0.0)
            ck.add("just below threshold the process is forbidden", e_th <= m1 * (1 + 1e-9), "the beam is already above threshold")
        except RelError:
            ck.add("just below threshold the process is forbidden", True, "√s < m₃ + m₄ is refused")
    return ck


# ------------------------------------------------------------------------------------------ decays and Compton

@dataclass
class Decay:
    e_star: float
    p_star: float
    e_min: float
    e_max: float
    samples: np.ndarray
    checks: CheckList


def two_body_decay(m_parent: float, m1: float, m2: float, gamma: float = 3.0, n: int = 200000, seed: int = 1) -> Decay:
    if m_parent <= m1 + m2:
        raise RelError("The parent must be heavier than the sum of the products.")
    if gamma < 1:
        raise RelError("γ ≥ 1.")
    e_s = (m_parent ** 2 + m1 ** 2 - m2 ** 2) / (2 * m_parent)
    p_s = math.sqrt(kallen(m_parent ** 2, m1 ** 2, m2 ** 2)) / (2 * m_parent)
    beta = math.sqrt(1 - 1 / gamma ** 2)
    rng = np.random.default_rng(seed)
    cos = rng.uniform(-1, 1, n)
    e_lab = gamma * (e_s + beta * p_s * cos)                # boost of an isotropic decay: E = γ(E* + β p* cos θ*)
    lo, hi = gamma * (e_s - beta * p_s), gamma * (e_s + beta * p_s)
    ck = CheckList()
    ck.add("the two products share the parent's energy: E₁* + E₂* = M and the momenta balance", abs(e_s + math.sqrt(m2 ** 2 + p_s ** 2) - m_parent) < 1e-10 * m_parent, f"E₁* = {e_s:.8g}, p* = {p_s:.8g}")
    hist, edges = np.histogram(e_lab, bins=20, range=(lo, hi))
    flat = float(np.abs(hist / hist.mean() - 1).max())
    ck.add("for an isotropic decay the lab energy of a product is uniform between γ(E* − βp*) and γ(E* + βp*) (Monte Carlo, 20 bins)", flat < 0.05, f"largest deviation of a bin from the mean {flat:.3f} with {n:,} events (statistical ≈ {3 / math.sqrt(n / 20):.3f})")
    # one boosted event: the invariant mass of the two products
    lam = rl.boost([0, 0, beta])
    back = np.linalg.inv(lam)
    p1 = back @ np.array([e_s, 0, 0, p_s])
    p2 = back @ np.array([math.sqrt(m2 ** 2 + p_s ** 2), 0, 0, -p_s])
    inv = math.sqrt(max(mdot(p1 + p2, p1 + p2), 0.0))
    ck.add("the invariant mass of the two products in the lab equals the parent mass (a boosted event)", abs(inv - m_parent) < 1e-9 * m_parent, f"{inv:.10g} against {m_parent:.10g}")
    if m1 == 0 and m2 == 0:
        cs = np.linspace(-1, 1, 20001)
        sn = np.sqrt(1 - cs ** 2)
        k1 = np.stack([np.full_like(cs, e_s), p_s * sn, np.zeros_like(cs), p_s * cs], axis=1) @ back.T
        k2 = np.stack([np.full_like(cs, e_s), -p_s * sn, np.zeros_like(cs), -p_s * cs], axis=1) @ back.T
        ang = np.arccos(np.clip(np.sum(k1[:, 1:] * k2[:, 1:], axis=1) / (np.linalg.norm(k1[:, 1:], axis=1) * np.linalg.norm(k2[:, 1:], axis=1)), -1, 1))
        want = 2 * math.asin(m_parent / (2 * e_s * gamma))
        ck.add("two massless products of a parent in flight: the minimum opening angle is 2 arcsin(M/E_parent) = 2 arcsin(1/γ) (π⁰ → γγ)", abs(float(ang.min()) - 2 * math.asin(1 / gamma)) < 1e-6 and abs(want - 2 * math.asin(1 / gamma)) < 1e-12, f"scan {math.degrees(float(ang.min())):.6f}°, formula {math.degrees(2 * math.asin(1 / gamma)):.6f}° (γ = {gamma:g})")
    return Decay(e_s, p_s, lo, hi, e_lab, ck)


def compton(e_photon: float, m: float, cos_theta: float) -> CheckList:
    """A photon on a free electron at rest: the constructed 2 → 2 event against E'/E = 1/(1 + (E/m)(1 − cos θ))."""
    if e_photon <= 0 or m <= 0:
        raise RelError("Use a positive photon energy and mass.")
    ck = CheckList()
    # the CM-angle route: build the event at the CM angle that gives this lab angle
    best = min((abs(lab_angle(0.0, m, 0.0, m, e_photon, c)[1] - math.acos(cos_theta)), c) for c in np.linspace(-1, 1, 20001))[1]
    ev = build_event(0.0, m, 0.0, m, e_photon, float(best))
    e_event = float(ev.p3[0])
    th = math.atan2(math.hypot(*ev.p3[1:3]), ev.p3[3])
    e_formula = e_photon * m / (m + e_photon * (1 - math.cos(th)))
    ck.add("Compton: the constructed event's photon energy equals E m/(m + E (1 − cos θ)) at its own scattering angle", abs(e_event - e_formula) < 1e-9 * e_photon, f"θ = {math.degrees(th):.5f}°, E' = {e_event:.10g}; formula {e_formula:.10g}")
    dlam = 1 / e_event - 1 / e_photon
    ck.add("the wavelength shift is (1 − cos θ)/m: λ' − λ = (1 − cos θ) h/(m c) in these units", abs(dlam - (1 - math.cos(th)) / m) < 1e-9 / e_photon, f"Δ(1/E) = {dlam:.10g}, (1 − cos θ)/m = {(1 - math.cos(th)) / m:.10g}")
    ck.add("momentum conservation in the event (the recoil electron closes the triangle)", float(np.abs(ev.p1 + ev.p2 - ev.p3 - ev.p4).max()) < 1e-10 * e_photon, "p₁ + p₂ − p₃ − p₄ = 0")
    return ck
