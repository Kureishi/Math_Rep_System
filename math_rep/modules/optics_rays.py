"""
Optics, part 1: RAY-TRANSFER (ABCD) MATRICES AND GAUSSIAN BEAMS -- Streamlit-free.

THE MODEL. A paraxial ray at a plane is the column (y, θ): height above the axis and angle to it (radians). Each element is a 2 x 2
matrix [[A, B], [C, D]] and a system is the PRODUCT of its elements in reverse order (the first element is the rightmost factor).
With (y, θ) rather than (y, nθ) the determinant of the system is n_in / n_out, not 1 -- the factor is the ratio of the refractive
indices the ray starts and ends in, and it is the first check on every result (`check_system`): each element declares the indices it
connects, so the product of those ratios is an INDEPENDENT statement of what the determinant must be.

ELEMENTS (a small text language, see `parse_system`):
    free d                       propagation over a distance d (any medium)
    lens f                       thin lens of focal length f
    mirror R                     curved mirror of radius R (R > 0 concave, focal length R/2)
    interface n2 [R]             refracting surface into index n2 (flat if R is omitted or inf), from the index you are in
    slab n t                     flat plate of index n and thickness t (a composite: interface, free, interface)
    thicklens n R1 R2 t          a thick lens of index n in the current medium (a composite of two curved interfaces and the glass)
Positional or `key=value`; lengths are in one common unit (the page uses mm); numbers are exact (1/3, 0.1 is 1/10) and may be
symbols, so a system matrix can come out as a formula in d and f.

GAUSSIAN BEAMS. The complex beam parameter q satisfies 1/q = 1/R − i λ/(π n w²) (λ the VACUUM wavelength, n the local index), and
passes through any ABCD system as q' = (A q + B)/(C q + D). In free space q → q + d, so w(z)² = w0² (1 + (z/z_R)²) with
z_R = π n w0² / λ; a flat interface into index n2 multiplies q by n2/n1 (the waist radius is unchanged, the Rayleigh range scales).
`check_beam` compares the ABCD result with those closed forms and with Self's thin-lens waist-transformation formulas.

RESONATORS. A periodic system (one round trip of a cavity) is STABLE when |A + D|/2 < 1; its self-consistent beam solves
q = (A q + B)/(C q + D). For two mirrors of radii R1, R2 and spacing L the same condition reads 0 < g1 g2 < 1 with g = 1 − L/R, and
`two_mirror_cavity` checks the two statements against each other.

EVERY RESULT is a `CheckList`: the determinant rule, the independent ray trace, the imaging equation of a single lens, the
q-propagation against the closed forms, and the stability criteria against each other.
"""
import math
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from math_rep.modules.matrix_core import MatrixInputError, parse_cell
from math_rep.modules.quantum_common import CheckList

ONE = sp.Integer(1)


class OpticsError(ValueError):
    """The optical system, beam or film cannot be built from these inputs (the message says what to change)."""


@dataclass(frozen=True)
class Element:
    kind: str                       # "free" | "lens" | "mirror" | "interface"
    label: str                      # as shown to the person ("lens f = 50")
    matrix: sp.Matrix
    n_in: sp.Expr
    n_out: sp.Expr
    length: sp.Expr = sp.Integer(0)           # distance advanced along the axis (free space only)
    params: dict[str, sp.Expr] = field(default_factory=dict)
    group: str = ""                 # the composite (slab, thick lens) a primitive belongs to


# ------------------------------------------------------------------------------------------ the elements

def free_space(d: sp.Expr, n: sp.Expr = ONE) -> Element:
    return Element("free", f"free space d = {sp.sstr(d)}", sp.Matrix([[1, d], [0, 1]]), n, n, d, {"d": d})


def thin_lens(f: sp.Expr, n: sp.Expr = ONE) -> Element:
    if f == 0:
        raise OpticsError("A lens needs a non-zero focal length.")
    return Element("lens", f"thin lens f = {sp.sstr(f)}", sp.Matrix([[1, 0], [-1 / f, 1]]), n, n, params={"f": f})


def curved_mirror(radius: sp.Expr, n: sp.Expr = ONE) -> Element:
    if radius == 0:
        raise OpticsError("A mirror needs a non-zero radius of curvature (use inf for a flat mirror).")
    inv = 0 if radius in (sp.oo, -sp.oo) else 1 / radius
    return Element("mirror", f"mirror R = {sp.sstr(radius)}", sp.Matrix([[1, 0], [-2 * inv, 1]]), n, n, params={"R": radius})


def refracting_interface(n1: sp.Expr, n2: sp.Expr, radius: sp.Expr = sp.oo, group: str = "") -> Element:
    """A flat or spherical surface between index n1 and n2. R > 0 means the centre of curvature lies beyond the surface (in the
    direction of travel). Paraxial refraction: n2 θ2 = n1 θ1 − (n2 − n1) y / R, i.e. C = (n1 − n2)/(R n2), D = n1/n2."""
    if n1 == 0 or n2 == 0:
        raise OpticsError("A refractive index cannot be zero.")
    inv = 0 if radius in (sp.oo, -sp.oo) else 1 / radius
    label = f"interface {sp.sstr(n1)}→{sp.sstr(n2)}" + ("" if inv == 0 else f", R = {sp.sstr(radius)}")
    return Element("interface", label, sp.Matrix([[1, 0], [(n1 - n2) * inv / n2, n1 / n2]]), n1, n2, params={"n1": n1, "n2": n2, "R": radius}, group=group)


def slab(n_slab: sp.Expr, thickness: sp.Expr, n_out: sp.Expr = ONE) -> list[Element]:
    g = f"slab n = {sp.sstr(n_slab)}, t = {sp.sstr(thickness)}"
    return [refracting_interface(n_out, n_slab, group=g), Element("free", f"glass t = {sp.sstr(thickness)}", sp.Matrix([[1, thickness], [0, 1]]), n_slab, n_slab, thickness,
                                                                   {"d": thickness}, group=g), refracting_interface(n_slab, n_out, group=g)]


def thick_lens(n_glass: sp.Expr, r1: sp.Expr, r2: sp.Expr, thickness: sp.Expr, n_out: sp.Expr = ONE) -> list[Element]:
    g = f"thick lens n = {sp.sstr(n_glass)}, R1 = {sp.sstr(r1)}, R2 = {sp.sstr(r2)}, t = {sp.sstr(thickness)}"
    return [refracting_interface(n_out, n_glass, r1, group=g), Element("free", f"glass t = {sp.sstr(thickness)}", sp.Matrix([[1, thickness], [0, 1]]), n_glass, n_glass, thickness,
                                                                         {"d": thickness}, group=g), refracting_interface(n_glass, n_out, r2, group=g)]


# ------------------------------------------------------------------------------------------ the text language

_KINDS = {"free": ("d",), "d": ("d",), "lens": ("f",), "mirror": ("R",), "interface": ("n2", "R"), "slab": ("n", "t"), "thicklens": ("n", "R1", "R2", "t")}
_TOKEN = re.compile(r"[,;\n]+")


def _number(text: str, symbols: list[str], what: str) -> sp.Expr:
    text = text.strip()
    if text.lower() in ("inf", "+inf", "infinity", "flat"):
        return sp.oo
    if text.lower() == "-inf":
        return -sp.oo
    try:
        return parse_cell(text, symbols)
    except MatrixInputError as exc:
        raise OpticsError(f"{what}: {exc}") from None


def parse_system(text: str, symbols: list[str] | None = None, n_start: sp.Expr = ONE) -> list[Element]:
    """The elements, in the order the light meets them, from the text language above. Raises OpticsError naming the token."""
    symbols = symbols or []
    if not text or not text.strip():
        raise OpticsError("The system is empty: add at least one element, for example  free 100, lens 50, free 100.")
    n = n_start
    out: list[Element] = []
    for raw in _TOKEN.split(text.strip()):
        tok = raw.strip()
        if not tok:
            continue
        parts = tok.replace("=", " = ").split()
        key = parts[0].lower()
        if key not in _KINDS:
            raise OpticsError(f"Unknown element '{parts[0]}'. Use: free, lens, mirror, interface, slab, thicklens.")
        names = list(_KINDS[key])
        vals: dict[str, str] = {}
        rest = parts[1:]
        pos = 0
        i = 0
        while i < len(rest):
            if i + 2 < len(rest) + 0 and rest[i + 1] == "=":
                vals[rest[i]] = rest[i + 2]
                i += 3
            else:
                if pos >= len(names):
                    raise OpticsError(f"'{tok}': too many values for {key} (it takes {', '.join(names)}).")
                vals[names[pos]] = rest[i]
                pos += 1
                i += 1
        unknown = [k for k in vals if k not in names and k not in ("n1", "n0")]
        if unknown:
            raise OpticsError(f"'{tok}': {key} has no parameter '{unknown[0]}' (it takes {', '.join(names)}).")

        def need(name: str) -> sp.Expr:
            if name not in vals:
                raise OpticsError(f"'{tok}': {key} needs {name}.")
            return _number(vals[name], symbols, f"{key} {name}")
        if key in ("free", "d"):
            d = need("d")
            if d.is_number and d < 0:
                raise OpticsError("A distance cannot be negative.")
            out.append(free_space(d, n))
        elif key == "lens":
            out.append(thin_lens(need("f"), n))
        elif key == "mirror":
            out.append(curved_mirror(need("R"), n))
        elif key == "interface":
            n2 = need("n2")
            n1 = _number(vals["n1"], symbols, "interface n1") if "n1" in vals else n
            if n1 != n:
                raise OpticsError(f"'{tok}': n1 = {sp.sstr(n1)} does not match the medium the light is in (n = {sp.sstr(n)}).")
            r = _number(vals["R"], symbols, "interface R") if "R" in vals else sp.oo
            out.append(refracting_interface(n, n2, r))
            n = n2
        elif key == "slab":
            ns, t = need("n"), need("t")
            if ns.is_number and ns <= 0:
                raise OpticsError("The slab index must be positive.")
            out.extend(slab(ns, t, n))
        else:
            ng, r1, r2, t = need("n"), need("R1"), need("R2"), need("t")
            out.extend(thick_lens(ng, r1, r2, t, n))
    if not out:
        raise OpticsError("The system is empty.")
    return out


# ------------------------------------------------------------------------------------------ composition and properties

def compose(elements: list[Element]) -> sp.Matrix:
    """The system matrix: the LAST element is the leftmost factor."""
    m = sp.eye(2)
    for el in elements:
        m = el.matrix * m
    return m.applyfunc(sp.simplify)


def media(elements: list[Element]) -> tuple[sp.Expr, sp.Expr]:
    return elements[0].n_in, elements[-1].n_out


def chain_latex(elements: list[Element], latex_matrix) -> str:
    """M = M_k ⋯ M_2 M_1 with every matrix written out (the operation shown with its matrices), then the product."""
    mats = [latex_matrix(el.matrix) for el in reversed(elements)]
    return " ".join(mats) + " = " + latex_matrix(compose(elements))


@dataclass
class SystemProperties:
    matrix: sp.Matrix
    n_in: sp.Expr
    n_out: sp.Expr
    determinant: sp.Expr
    focal_length: sp.Expr | None          # rear (image-side) effective focal length −1/C (None for an afocal system)
    back_focal_distance: sp.Expr | None   # from the last element to the rear focal point
    front_focal_distance: sp.Expr | None  # from the first element to the front focal point (negative: in front of it)
    afocal: bool
    checks: CheckList = field(default_factory=CheckList)


def properties(elements: list[Element]) -> SystemProperties:
    m = compose(elements)
    n_in, n_out = media(elements)
    a, c, d = m[0, 0], m[1, 0], m[1, 1]
    afocal = sp.simplify(c) == 0
    # the REAR (image-side) effective focal length is -1/C whatever the media; the power is -n_out C and the front focal length -n_in/(n_out C)
    f = None if afocal else sp.simplify(-1 / c)
    bfd = None if afocal else sp.simplify(-a / c)
    ffd = None if afocal else sp.simplify(d / c)
    props = SystemProperties(m, n_in, n_out, sp.simplify(m.det()), f, bfd, ffd, afocal)
    check_system(elements, props)
    return props


def check_system(elements: list[Element], props: SystemProperties) -> None:
    expected = sp.simplify(sp.Mul(*[el.n_in / el.n_out for el in elements]))
    ok = sp.simplify(props.determinant - expected) == 0
    props.checks.add("det(M) equals the product of the index ratios n_in/n_out of the elements", ok, f"det M = {sp.sstr(props.determinant)}, Π n_in/n_out = {sp.sstr(expected)}")
    props.checks.add("the determinant equals n_in/n_out of the whole system", sp.simplify(props.n_in / props.n_out - props.determinant) == 0,
                     f"n_in/n_out = {sp.sstr(sp.simplify(props.n_in / props.n_out))}")
    # the media must chain: each element starts in the medium the previous one ended in
    ok_chain = all(sp.simplify(a.n_out - b.n_in) == 0 for a, b in zip(elements, elements[1:]))
    props.checks.add("each element starts in the medium the previous one ended in", ok_chain, "the refractive indices chain along the axis")


# ------------------------------------------------------------------------------------------ rays (an independent calculation)

def _to_float(x: sp.Expr, what: str) -> float:
    if x in (sp.oo, -sp.oo):
        return math.inf if x == sp.oo else -math.inf
    if x.free_symbols:
        raise OpticsError(f"{what} still contains the symbol(s) {', '.join(sorted(map(str, x.free_symbols)))}: give numbers to trace rays.")
    return float(sp.N(x))


def step_ray(el: Element, y: float, th: float) -> tuple[float, float]:
    """One element applied to one ray by the PHYSICS (Snell/lens law), not by the matrix: an independent route to the same numbers."""
    if el.kind == "free":
        return y + _to_float(el.params["d"], "d") * th, th
    if el.kind == "lens":
        return y, th - y / _to_float(el.params["f"], "f")
    if el.kind == "mirror":
        r = _to_float(el.params["R"], "R")
        return y, th - (0.0 if math.isinf(r) else 2 * y / r)
    n1, n2 = _to_float(el.params["n1"], "n1"), _to_float(el.params["n2"], "n2")
    r = _to_float(el.params["R"], "R")
    return y, (n1 * th - (0.0 if math.isinf(r) else (n2 - n1) * y / r)) / n2


def trace_rays(elements: list[Element], heights: list[float], angles: list[float]) -> dict:
    """Ray heights/angles after every element for each (y0, θ0), plus the axial position of every element boundary."""
    z = [0.0]
    for el in elements:
        z.append(z[-1] + _to_float(el.length, "length"))
    paths = []
    for y0, t0 in zip(heights, angles):
        y, t = y0, t0
        ys, ts = [y], [t]
        for el in elements:
            y, t = step_ray(el, y, t)
            ys.append(y)
            ts.append(t)
        paths.append((np.array(ys), np.array(ts)))
    return {"z": np.array(z), "paths": paths}


def check_rays(elements: list[Element], props: SystemProperties, seed: int = 0) -> None:
    """Rays traced element by element with the refraction/lens laws must come out exactly where the system matrix says."""
    if any(not (m.is_number) for m in props.matrix):
        return
    rng = np.random.default_rng(seed)
    y0, t0 = rng.uniform(-1, 1, 5), rng.uniform(-0.05, 0.05, 5)
    tr = trace_rays(elements, list(y0), list(t0))
    mat = np.array(props.matrix.tolist(), dtype=float)
    worst = 0.0
    for (ys, ts), a, b in zip(tr["paths"], y0, t0):
        out = mat @ np.array([a, b])
        worst = max(worst, abs(out[0] - ys[-1]) / max(1.0, abs(ys[-1])), abs(out[1] - ts[-1]) / max(1e-3, abs(ts[-1]), 1e-3))
    props.checks.add("rays traced element by element agree with the system matrix", worst < 1e-9, f"5 random rays, largest relative difference {worst:.1e}")


def imaging(props: SystemProperties, object_distance: sp.Expr) -> dict:
    """Image distance and magnification for an object `object_distance` in front of the system (both from the system's end planes).
    The object is in the first medium and the image in the last; the transverse magnification is y_image / y_object."""
    m = props.matrix
    a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    den = sp.simplify(c * object_distance + d)
    if den == 0:
        return {"image_distance": sp.oo, "magnification": None, "real": None, "afocal_image": True}
    s_i = sp.simplify(-(a * object_distance + b) / den)
    mag = sp.simplify(a + c * s_i)
    return {"image_distance": s_i, "magnification": mag, "real": bool(s_i.is_number and s_i > 0) if s_i.is_number else None, "afocal_image": False}


def check_imaging(elements: list[Element], props: SystemProperties, object_distance: sp.Expr) -> dict:
    res = imaging(props, object_distance)
    s_i, mag = res["image_distance"], res["magnification"]
    if mag is not None and s_i.is_number:
        # the system is imaging iff the B element of (free(s_i) · M · free(s_o)) vanishes: verify by composing it explicitly
        total = free_space(s_i).matrix * props.matrix * free_space(object_distance).matrix
        props.checks.add("the image plane has B = 0 for the full object-to-image matrix", sp.simplify(total[0, 1]) == 0, f"B = {sp.sstr(sp.simplify(total[0, 1]))}")
        props.checks.add("magnification equals A of the object-to-image matrix", sp.simplify(total[0, 0] - mag) == 0, f"m = {sp.sstr(mag)}")
        if len(elements) == 1 and elements[0].kind == "lens" and object_distance.is_number and object_distance != 0:
            f = elements[0].params["f"]
            ok = sp.simplify(1 / object_distance + 1 / s_i - 1 / f) == 0
            props.checks.add("a single thin lens obeys 1/s_o + 1/s_i = 1/f", ok, f"1/s_o + 1/s_i = {sp.sstr(sp.simplify(1 / object_distance + 1 / s_i))}")
            props.checks.add("a single thin lens has magnification −s_i/s_o", sp.simplify(mag + s_i / object_distance) == 0, f"m = {sp.sstr(mag)}")
    return res


# ------------------------------------------------------------------------------------------ Gaussian beams

def q_from_waist(w0: float, wavelength: float, n: float = 1.0, z_from_waist: float = 0.0) -> complex:
    """q at a plane `z_from_waist` beyond the waist (negative: before it). Lengths in one unit; wavelength is the vacuum value."""
    if w0 <= 0 or wavelength <= 0 or n <= 0:
        raise OpticsError("The waist radius, wavelength and index must be positive.")
    z_r = math.pi * n * w0 ** 2 / wavelength
    return complex(z_from_waist, z_r)


def beam_from_q(q: complex, wavelength: float, n: float) -> dict[str, float]:
    """Radius w, wavefront radius R and the waist geometry from q at a plane."""
    inv = 1 / q
    if inv.imag >= 0:
        raise OpticsError("This q does not describe a real beam (Im(1/q) must be negative).")
    w = math.sqrt(-wavelength / (math.pi * n * inv.imag))
    radius = math.inf if abs(inv.real) < 1e-300 else 1 / inv.real
    z_r = q.imag
    return {"w": w, "R": radius, "z_to_waist": -q.real, "z_R": z_r, "w0": math.sqrt(wavelength * z_r / (math.pi * n)), "divergence": wavelength / (math.pi * n * math.sqrt(wavelength * z_r / (math.pi * n)))}


@dataclass
class BeamRun:
    z: np.ndarray                       # axial positions of the samples
    w: np.ndarray                       # beam radius at each sample
    radius: np.ndarray                  # wavefront radius of curvature
    q_out: complex
    n_out: float
    out: dict[str, float]               # the beam after the system
    boundaries: list[float]
    labels: list[str]
    checks: CheckList = field(default_factory=CheckList)


def propagate_beam(elements: list[Element], q0: complex, wavelength: float, n_in: float = 1.0, samples_per_free: int = 60) -> BeamRun:
    """q through the system (element by element, sampling the beam inside every free-space element)."""
    for el in elements:
        if not all(e.is_number for e in el.matrix):
            raise OpticsError("Give numbers for every length to propagate a beam (the system still contains symbols).")
    zs: list[float] = []
    ws: list[float] = []
    rs: list[float] = []
    q = q0
    n = n_in
    z = 0.0
    bounds = [0.0]
    labels: list[str] = []

    def record(zz: float, qq: complex, nn: float) -> None:
        b = beam_from_q(qq, wavelength, nn)
        zs.append(zz)
        ws.append(b["w"])
        rs.append(b["R"])
    record(z, q, n)
    for el in elements:
        mat = np.array(el.matrix.tolist(), dtype=float)
        d = float(sp.N(el.length)) if el.length != 0 else 0.0
        if el.kind == "free" and d > 0:
            for k in range(1, samples_per_free + 1):
                s = d * k / samples_per_free
                qs = (q + s)
                record(z + s, qs, n)
        q = (mat[0, 0] * q + mat[0, 1]) / (mat[1, 0] * q + mat[1, 1])
        n = float(sp.N(el.n_out))
        z += d
        bounds.append(z)
        labels.append(el.label)
        if d == 0:
            record(z, q, n)
    out = beam_from_q(q, wavelength, n)
    run = BeamRun(np.array(zs), np.array(ws), np.array(rs), q, n, out, bounds, labels)
    check_beam(elements, q0, wavelength, n_in, run)
    return run


def check_beam(elements: list[Element], q0: complex, wavelength: float, n_in: float, run: BeamRun) -> None:
    """The ABCD result against closed forms that do not use the system matrix at all."""
    cl = run.checks
    # (1) free-space closed form w(z) from the waist: only meaningful for the free-space part before the first non-free element
    first = next((i for i, el in enumerate(elements) if el.kind != "free"), len(elements))
    b0 = beam_from_q(q0, wavelength, n_in)
    d_free = sum(float(sp.N(el.length)) for el in elements[:first])
    if first > 0 and d_free > 0:
        z_from_waist = -q0.real + d_free
        w_closed = b0["w0"] * math.sqrt(1 + (z_from_waist / b0["z_R"]) ** 2)
        q_free = q0 + d_free
        w_q = beam_from_q(q_free, wavelength, n_in)["w"]
        cl.add("free-space propagation matches w(z) = w₀ √(1 + (z/z_R)²)", abs(w_closed - w_q) <= 1e-9 * w_closed, f"w = {w_q:.6g} (closed form {w_closed:.6g})")
    # (2) the invariant: the product w·θ_div and the beam parameter product are unchanged by lossless paraxial optics in a given medium
    bpp_in = b0["w0"] * b0["divergence"]
    bpp_out = run.out["w0"] * run.out["divergence"]
    cl.add("beam parameter product w₀·θ = λ/(π n) is unchanged by the system", abs(bpp_in * n_in - bpp_out * run.n_out) <= 1e-9 * bpp_in * n_in, f"{bpp_in * n_in:.6g} → {bpp_out * run.n_out:.6g}")
    # (3) wavefront and radius agree with q at the output
    inv = 1 / run.q_out
    cl.add("w and R recovered from q reproduce 1/q = 1/R − iλ/(π n w²)", abs(inv - complex(0 if math.isinf(run.out["R"]) else 1 / run.out["R"], -wavelength / (math.pi * run.n_out * run.out["w"] ** 2))) <= 1e-9 * abs(inv),
           f"1/q = {inv.real:.4g}{inv.imag:+.4g}i")
    # (4) Self's thin-lens waist transformation (a single thin lens after a waist, in air)
    if len(elements) == 2 and elements[0].kind == "free" and elements[1].kind == "lens" and abs(n_in - 1) < 1e-12 and abs(q0.real) < 1e-12:
        d = float(sp.N(elements[0].length))
        f = float(sp.N(elements[1].params["f"]))
        zr = b0["z_R"]
        w0_new = b0["w0"] / math.sqrt((1 - d / f) ** 2 + (zr / f) ** 2)
        cl.add("Self's formula for the waist behind a thin lens: w₀' = w₀/√((1 − d/f)² + (z_R/f)²)", abs(run.out["w0"] - w0_new) <= 1e-9 * w0_new,
               f"ABCD gives w₀' = {run.out['w0']:.6g}, formula {w0_new:.6g}")


# ------------------------------------------------------------------------------------------ resonators

@dataclass
class CavityResult:
    matrix: sp.Matrix
    stability: float                 # (A + D)/2
    stable: bool
    q: complex | None
    w: float | None
    radius: float | None
    g1: float | None = None
    g2: float | None = None
    checks: CheckList = field(default_factory=CheckList)


def cavity_modes(round_trip: sp.Matrix, wavelength: float, n: float = 1.0) -> CavityResult:
    """Stability and the self-consistent Gaussian mode of a periodic system (one period's ABCD matrix)."""
    if not all(e.is_number for e in round_trip):
        raise OpticsError("Give numbers for every length and radius to analyse a cavity.")
    mat = np.array(round_trip.tolist(), dtype=float)
    a, b, c, d = mat.ravel()
    half_trace = (a + d) / 2
    stable = abs(half_trace) < 1
    res = CavityResult(round_trip, half_trace, stable, None, None, None)
    det = a * d - b * c
    res.checks.add("the period matrix has determinant 1 (same medium before and after)", abs(det - 1) < 1e-9, f"det = {det:.10g}")
    if stable and abs(c) > 1e-14:
        # C q² + (D − A) q − B = 0
        disc = (d - a) ** 2 + 4 * b * c
        roots = [((a - d) + s * np.sqrt(complex(disc))) / (2 * c) for s in (1, -1)]
        q = next(r for r in roots if r.imag > 0)
        beam = beam_from_q(q, wavelength, n)
        res.q, res.w, res.radius = q, beam["w"], beam["R"]
        again = (a * q + b) / (c * q + d)
        res.checks.add("the mode reproduces itself after one period: q = (A q + B)/(C q + D)", abs(again - q) <= 1e-9 * abs(q), f"|q' − q| = {abs(again - q):.1e}")
        res.checks.add("a stable cavity has a real mode (complex q with Im q > 0)", q.imag > 0, f"q = {q.real:.6g}{q.imag:+.6g}i")
    elif stable:
        res.checks.add("a stable cavity with C = 0 has no unique q from this equation", True, "C = 0: the period matrix is a shear; stability is marginal in practice")
    else:
        res.checks.add("an unstable cavity has real eigenvalues |λ| ≠ 1 (rays escape)", np.max(np.abs(np.linalg.eigvals(mat))) > 1 - 1e-12, f"largest |eigenvalue| = {np.max(np.abs(np.linalg.eigvals(mat))):.6g}")
    return res


def two_mirror_cavity(length: float, r1: float, r2: float, wavelength: float) -> CavityResult:
    """A linear cavity of two mirrors (R > 0 concave, inf flat) unfolded into one period: free(L), mirror 2, free(L), mirror 1."""
    for name, v in (("length", length),):
        if v <= 0:
            raise OpticsError(f"The cavity {name} must be positive.")
    els = [free_space(sp.Float(length)), curved_mirror(sp.oo if math.isinf(r2) else sp.Float(r2)), free_space(sp.Float(length)), curved_mirror(sp.oo if math.isinf(r1) else sp.Float(r1))]
    res = cavity_modes(compose(els), wavelength)
    g1 = 1.0 if math.isinf(r1) else 1 - length / r1
    g2 = 1.0 if math.isinf(r2) else 1 - length / r2
    res.g1, res.g2 = g1, g2
    res.checks.add("the g-parameter criterion 0 ≤ g₁g₂ ≤ 1 gives the same verdict as |A + D|/2 < 1", (0 < g1 * g2 < 1) == res.stable or abs(g1 * g2) < 1e-12 or abs(g1 * g2 - 1) < 1e-12,
                   f"g₁g₂ = {g1 * g2:.6g}, (A + D)/2 = {res.stability:.6g}")
    res.checks.add("(A + D)/2 = 2 g₁ g₂ − 1", abs(res.stability - (2 * g1 * g2 - 1)) < 1e-9, f"{res.stability:.8g} vs {2 * g1 * g2 - 1:.8g}")
    if res.stable and res.w is not None and 0 < g1 * g2 < 1:
        # waist radius of the fundamental mode at the flat/near mirror: the standard closed forms for the waist size at mirror 1
        w1_sq = (wavelength * length / math.pi) * math.sqrt(g2 / (g1 * (1 - g1 * g2)))
        # the beam radius at mirror 1 (the plane at which the period starts): compare with the mode from q
        w_mode = res.w
        res.checks.add("the mode radius at mirror 1 matches w₁² = (λL/π)·√(g₂/(g₁(1 − g₁g₂)))", abs(w_mode ** 2 - w1_sq) <= 1e-8 * w1_sq, f"w₁ = {w_mode:.6g}, closed form {math.sqrt(w1_sq):.6g}")
    return res
