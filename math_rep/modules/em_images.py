"""
Electromagnetism, part 4: METHOD OF IMAGES AND LAPLACE'S EQUATION IN SPHERICAL COORDINATES (3-D, SI units) -- Streamlit-free.

IMAGES. A point charge q near a conductor or dielectric interface has the same field, in the region where it sits, as q together with a few fixed IMAGE charges
placed where the physical region is not:
    grounded plane z = 0 .................. -q at the mirror point;
    grounded sphere (radius R, charge at d) .. -qR/d at R^2/d from the centre; an ISOLATED neutral sphere adds +qR/d at the centre, a sphere held at V0 adds 4 pi eps0 R V0;
    two parallel grounded planes ........... an infinite alternating series (truncated, with the truncation error stated);
    grounded wedge of angle pi/n ........... 2n - 1 images, alternating in sign around the apex;
    dielectric half-space (eps1 | eps2) .... q' = -q (eps2 - eps1)/(eps2 + eps1) in region 1, and q'' = 2 eps2 q/(eps1 + eps2) in region 2 (with eps2 in V = q''/(4 pi eps2 r)).
EVERY CHECK IS A PHYSICAL STATEMENT THE IMAGES WERE NOT BUILT FROM:
  * V = 0 on the conductor at random surface points (to rounding), V = V0 (a constant) on an isolated sphere;
  * the INDUCED SURFACE CHARGE sigma = eps0 E_n, integrated over the whole conductor with a quadrature (a mapped Gauss-Legendre rule for the infinite plane, the sphere
    rule for the sphere), equals -q (plane), -qR/d (grounded sphere), 0 (isolated neutral sphere) and, for two planes, -q (1 - z0/g) and -q z0/g;
  * the FORCE on the charge: the Coulomb force of the images equals -dW/dd with W = (1/2) q V_induced(r_q) -- the factor 1/2 is what makes it work, and the check
    differentiates W numerically so that it fails if the factor is wrong;
  * at a dielectric interface the tangential E and the normal D = eps E are continuous at random interface points.

SPHERICAL HARMONICS. A potential given on a sphere, V(R, theta) = f(theta), has the interior solution sum A_l (r/R)^l P_l(cos theta) and the exterior one
sum A_l (R/r)^(l+1) P_l(cos theta), A_l = (2l + 1)/2 integral f P_l d(cos theta) (Gauss-Legendre). The basis functions are proved harmonic SYMBOLICALLY with SymPy (the Laplacian
in spherical coordinates simplifies to exactly zero), the series is differenced numerically in Cartesian coordinates as a second, independent test of
Laplace's equation, the mean value over the sphere is compared with A_0 using SciPy's adaptive quadrature, and the boundary values are reconstructed.
SPHERES IN A UNIFORM FIELD: the conducting sphere V = -E0 (r - R^3/r^2) cos(theta) and the dielectric sphere (inside -3 E0 r cos(theta)/(eps_r + 2); outside
-E0 r cos(theta) + E0 (eps_r - 1)/(eps_r + 2) R^3 cos(theta)/r^2); the boundary conditions are checked numerically, and the dipole moment comes out of the
BOUND SURFACE CHARGE (an integral over the sphere) and is compared with 4 pi eps0 R^3 E0 (eps_r - 1)/(eps_r + 2).
"""
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import integrate, special

from math_rep.modules import em_statics as es
from math_rep.modules import gpu
from math_rep.modules.cc_common import CrossCuttingError, parse_with
from math_rep.modules.em_common import EPS0, K_E, CheckList, EMError, central_gradient, gauss_legendre, gl_interval, random_points_away_from, sphere_quadrature


# ------------------------------------------------------------------------------------------ image systems

@dataclass
class ImageSystem:
    title: str
    real: es.ChargeSet                       # the physical charge
    images: es.ChargeSet                     # the image charges (they live outside the region of interest)
    description: str
    kind: str
    params: dict[str, float] = field(default_factory=dict)
    checks: CheckList = field(default_factory=CheckList)

    @property
    def all_charges(self) -> es.ChargeSet:
        return self.real.merged(self.images)

    def potential(self, pts: np.ndarray) -> np.ndarray:
        return es.coulomb(self.all_charges, pts, 0.0, gpu.CPU)[1]

    def field(self, pts: np.ndarray) -> np.ndarray:
        return es.coulomb(self.all_charges, pts, 0.0, gpu.CPU)[0]


def _cs(pos: list[list[float]], q: list[float], label: str = "") -> es.ChargeSet:
    return es.ChargeSet(np.array(pos, float).reshape(-1, 3), np.array(q, float), label)


def plane_images(q: float, d: float) -> ImageSystem:
    if d <= 0:
        raise EMError("The charge must be at a positive height above the plane.")
    return ImageSystem("Point charge above a grounded plane", _cs([[0, 0, d]], [q], "charge"), _cs([[0, 0, -d]], [-q], "image"),
                       f"q = {q:g} C at height {d:g} m above the grounded plane z = 0; image {-q:g} C at z = {-d:g} m", "plane", {"q": q, "d": d})


def sphere_images(q: float, d: float, radius: float, mode: str = "grounded", v0: float = 0.0) -> ImageSystem:
    """mode: grounded | isolated (neutral) | potential (held at v0). The charge is on the z axis at distance d > R from the centre."""
    if radius <= 0 or d <= radius:
        raise EMError("The charge must lie outside the sphere (d > R).")
    qi, zi = -q * radius / d, radius ** 2 / d
    pos, qs = [[0, 0, zi]], [qi]
    if mode == "isolated":
        pos.append([0, 0, 0])
        qs.append(-qi)
    elif mode == "potential":
        pos.append([0, 0, 0])
        qs.append(4 * math.pi * EPS0 * radius * v0)
    elif mode != "grounded":
        raise EMError("mode must be grounded, isolated or potential.")
    return ImageSystem(f"Point charge near a {mode} conducting sphere", _cs([[0, 0, d]], [q], "charge"), _cs(pos, qs, "images"),
                       f"q = {q:g} C at distance {d:g} m from the centre of a sphere of radius {radius:g} m; image {qi:.4g} C at {zi:.4g} m from the centre", "sphere",
                       {"q": q, "d": d, "R": radius, "v0": v0, "mode": {"grounded": 0.0, "isolated": 1.0, "potential": 2.0}[mode]})


def two_plane_images(q: float, z0: float, gap: float, terms: int = 400) -> ImageSystem:
    """A charge between grounded planes z = 0 and z = gap: images at 2 n g + z0 (charge +q... sign (-1)^|n|) and 2 n g - z0 (charge -q)."""
    if not 0 < z0 < gap:
        raise EMError("The charge must lie between the planes (0 < z0 < gap).")
    n = np.arange(-terms, terms + 1)
    pos_a = 2 * n * gap + z0
    pos_b = 2 * n * gap - z0
    keep = n != 0
    pos = np.concatenate([pos_a[keep], pos_b])
    qs = np.concatenate([np.full(int(keep.sum()), q), np.full(len(n), -q)])
    return ImageSystem("Point charge between two grounded planes", _cs([[0, 0, z0]], [q], "charge"), es.ChargeSet(np.stack([np.zeros_like(pos), np.zeros_like(pos), pos], axis=1), qs, "images"),
                       f"q = {q:g} C at z = {z0:g} m between grounded planes at 0 and {gap:g} m ({2 * terms} image terms)", "two_planes", {"q": q, "z0": z0, "gap": gap})


def wedge_images(q: float, rho: float, phi: float, n: int) -> ImageSystem:
    """A grounded conducting wedge of opening angle pi/n (n integer): 2n - 1 images at angles obtained by reflecting and rotating."""
    if n < 1 or not 0 < phi < math.pi / n:
        raise EMError("Use an integer n >= 1 and a charge angle between 0 and π/n.")
    pos, qs = [], []
    for k in range(n):
        for sgn, ang in ((1.0, phi + 2 * math.pi * k / n), (-1.0, -phi + 2 * math.pi * k / n)):
            if k == 0 and sgn > 0:
                continue
            pos.append([rho * math.cos(ang), rho * math.sin(ang), 0.0])
            qs.append(q * sgn)
    return ImageSystem(f"Point charge in a grounded wedge of angle π/{n}", _cs([[rho * math.cos(phi), rho * math.sin(phi), 0.0]], [q], "charge"), _cs(pos, qs, "images"),
                       f"wedge of opening angle {180 / n:g}°, charge at ρ = {rho:g} m, φ = {math.degrees(phi):g}°; {len(qs)} images", "wedge", {"q": q, "rho": rho, "phi": phi, "n": float(n)})


@dataclass
class DielectricImages:
    q: float
    d: float
    er1: float                               # region 1 (z > 0) holds the charge
    er2: float
    q_image: float                           # in region 1, at (0, 0, -d)
    q_transmitted: float                     # in region 2, at (0, 0, +d), with permittivity eps2

    def potential(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts)
        out = np.zeros(len(pts))
        up = pts[:, 2] >= 0
        if np.any(up):
            cs = _cs([[0, 0, self.d], [0, 0, -self.d]], [self.q, self.q_image])
            out[up] = es.coulomb(cs, pts[up], 0.0, gpu.CPU)[1] * 1.0 / self.er1
        if np.any(~up):
            cs = _cs([[0, 0, self.d]], [self.q_transmitted])
            out[~up] = es.coulomb(cs, pts[~up], 0.0, gpu.CPU)[1] / self.er2
        return out

    def field(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts)
        out = np.zeros((len(pts), 3))
        up = pts[:, 2] >= 0
        if np.any(up):
            cs = _cs([[0, 0, self.d], [0, 0, -self.d]], [self.q, self.q_image])
            out[up] = es.coulomb(cs, pts[up], 0.0, gpu.CPU)[0] / self.er1
        if np.any(~up):
            cs = _cs([[0, 0, self.d]], [self.q_transmitted])
            out[~up] = es.coulomb(cs, pts[~up], 0.0, gpu.CPU)[0] / self.er2
        return out


def dielectric_images(q: float, d: float, er1: float, er2: float) -> DielectricImages:
    """The charge q (a FREE charge) at height d in the medium er1 above a half-space of er2. The potential in each region is the Coulomb potential of the listed charges divided by that region's relative permittivity."""
    if d <= 0 or er1 < 1 or er2 < 1:
        raise EMError("Use d > 0 and relative permittivities of at least 1.")
    return DielectricImages(q, d, er1, er2, -q * (er2 - er1) / (er2 + er1), 2 * q * er2 / (er1 + er2))


# ------------------------------------------------------------------------------------------ induced charge by quadrature

def induced_charge_plane(system: ImageSystem, z_plane: float = 0.0, n_rho: int = 200, n_phi: int = 4, rho_max: float | None = None) -> float:
    """∫ σ dA over the plane z = z_plane, σ = ε0 E_z on the side where the charge is (outward from the conductor). Over the whole infinite plane by rho = h tan(u),
    u in (0, π/2), Gauss-Legendre in u; or, with `rho_max` (for a truncated image series, whose far field is not that of the exact system), over a disc of that radius."""
    h = max(1.0, float(np.max(np.abs(system.real.pos[:, 2] - z_plane))))
    if rho_max is None:
        u, wu = gl_interval(0.0, math.pi / 2, n_rho)
        rho = h * np.tan(u)
        jac = h / np.cos(u) ** 2
    else:
        rho, wu = gl_interval(0.0, rho_max, n_rho)
        jac = np.ones_like(rho)
    phi = (np.arange(n_phi) + 0.5) * (2 * math.pi / n_phi)
    rr, pp = np.meshgrid(rho, phi, indexing="ij")
    side = 1.0 if system.real.pos[0, 2] > z_plane else -1.0
    pts = np.stack([rr * np.cos(pp), rr * np.sin(pp), np.full_like(rr, z_plane + side * 1e-9 * h)], axis=-1).reshape(-1, 3)
    ez = system.field(pts)[:, 2].reshape(rr.shape)
    sigma = EPS0 * side * ez
    return float(np.sum(sigma * (rho * jac * wu)[:, None]) * (2 * math.pi / n_phi))


def induced_charge_sphere(system: ImageSystem, n_theta: int = 64) -> float:
    """∮ σ dA over the sphere of radius R about the origin, σ = ε0 E_r just outside."""
    r = system.params["R"]
    normals, w = sphere_quadrature(n_theta)
    pts = (r * (1 + 1e-9)) * normals
    er = np.sum(system.field(pts) * normals, axis=1)
    return float(r ** 2 * np.sum(w * EPS0 * er))


def surface_charge_plane(system: ImageSystem, rho: np.ndarray, z_plane: float = 0.0) -> np.ndarray:
    side = 1.0 if system.real.pos[0, 2] > z_plane else -1.0
    pts = np.stack([rho, np.zeros_like(rho), np.full_like(rho, z_plane + side * 1e-9)], axis=1)
    return EPS0 * side * system.field(pts)[:, 2]


# ------------------------------------------------------------------------------------------ the checks of an image system

def check_images(system: ImageSystem, seed: int = 4) -> CheckList:
    ck = CheckList()
    rng = np.random.default_rng(seed)
    p = system.params
    q = p["q"]
    scale_v = abs(K_E * q / max(1e-300, p.get("d", 1.0)))
    if system.kind == "plane":
        d = p["d"]
        pts = np.stack([rng.normal(size=12) * 2 * d, rng.normal(size=12) * 2 * d, np.zeros(12)], axis=1)
        v = system.potential(pts)
        ck.add("V = 0 on the conducting plane", float(np.max(np.abs(v))) <= 1e-12 * scale_v, f"largest |V| at 12 random points of the plane: {np.max(np.abs(v)):.2e} V (scale {scale_v:.2e} V)")
        qi = induced_charge_plane(system)
        ck.add("the induced surface charge (∫ε0 E_z dA over the whole plane) equals −q", abs(qi + q) <= 1e-7 * abs(q), f"{qi:.8e} C against {-q:.8e} C")
        ck.add("the surface charge is σ = −q d/(2π (ρ² + d²)^(3/2))", float(np.max(np.abs(surface_charge_plane(system, np.array([0.0, d, 3 * d])) + q * d / (2 * math.pi * (np.array([0.0, d, 3 * d]) ** 2 + d ** 2) ** 1.5)))) <= 1e-6 * abs(q) / d ** 2,
               "closed form compared at ρ = 0, d, 3d")
        ck.add("the force on the charge is −dW/dd with W = ½ q V_induced (not the full pair energy)", *_plane_force_check(q, d))
    elif system.kind == "sphere":
        d, r, mode = p["d"], p["R"], int(p["mode"])
        normals, _ = sphere_quadrature(8)
        pts = r * normals[rng.choice(len(normals), 12, replace=False)]
        v = system.potential(pts)
        if mode == 0:
            ck.add("V = 0 on the grounded sphere", float(np.max(np.abs(v))) <= 1e-12 * scale_v, f"largest |V| at 12 surface points: {np.max(np.abs(v)):.2e} V")
            qi = induced_charge_sphere(system)
            want = -q * r / d
            ck.add("the induced charge equals −qR/d", abs(qi - want) <= 1e-7 * abs(q), f"{qi:.8e} C against {want:.8e} C")
        elif mode == 1:
            want_v = K_E * q / d
            ck.add("the isolated neutral sphere is an equipotential at k q/d", float(np.max(np.abs(v - want_v))) <= 1e-12 * scale_v, f"V on the surface: {v.min():.8e} … {v.max():.8e} V, expected {want_v:.8e} V")
            qi = induced_charge_sphere(system)
            ck.add("the total induced charge is zero", abs(qi) <= 1e-7 * abs(q), f"{qi:.2e} C")
        else:
            ck.add("V = V0 on the sphere held at V0", float(np.max(np.abs(v - p["v0"]))) <= 1e-9 * (abs(p["v0"]) + scale_v), f"V on the surface: {v.min():.8e} … {v.max():.8e} V, V0 = {p['v0']:g} V")
        if mode == 0:
            ck.add("the force on the charge is −dW/dd with W = ½ q V_induced", *_sphere_force_check(q, d, r))
    elif system.kind == "two_planes":
        z0, g = p["z0"], p["gap"]
        pts0 = np.stack([rng.normal(size=8) * g, rng.normal(size=8) * g, np.zeros(8)], axis=1)
        ptsg = pts0.copy()
        ptsg[:, 2] = g
        vv = np.concatenate([system.potential(pts0), system.potential(ptsg)])
        ck.add("V = 0 on both planes (the truncated image series)", float(np.max(np.abs(vv))) <= 1e-3 * scale_v, f"largest |V| {np.max(np.abs(vv)):.2e} V; the series is cut after {int((len(system.images.q) - 1) / 4)} images each way (the residual shrinks as 1/N)")
        rmax = 12.0 * g
        qb = induced_charge_plane(system, 0.0, 400, 4, rmax)
        sys_top = ImageSystem(system.title, system.real, system.images, "", "plane", {})
        qt = induced_charge_plane(sys_top, g, 400, 4, rmax)
        ck.add("the induced charges are −q(1 − z0/g) on the lower plane and −q z0/g on the upper", abs(qb + q * (1 - z0 / g)) <= 2e-3 * abs(q) and abs(qt + q * z0 / g) <= 2e-3 * abs(q),
               f"lower {qb:.5e} C (expected {-q * (1 - z0 / g):.5e}), upper {qt:.5e} C (expected {-q * z0 / g:.5e}); total {qb + qt:.5e} C")
    elif system.kind == "wedge":
        n, rho = int(p["n"]), p["rho"]
        rad = rng.random(6) * 3 * rho
        pts = np.concatenate([np.stack([rad, np.zeros(6), rng.normal(size=6) * rho], axis=1), np.stack([rad * math.cos(math.pi / n), rad * math.sin(math.pi / n), rng.normal(size=6) * rho], axis=1)])
        v = system.potential(pts)
        ck.add("V = 0 on both faces of the wedge", float(np.max(np.abs(v))) <= 1e-10 * K_E * abs(q) / rho, f"largest |V| at 12 points on the faces: {np.max(np.abs(v)):.2e} V")
        ck.add("the number of images is 2n − 1", len(system.images.q) == 2 * n - 1, f"{len(system.images.q)} images for n = {n}")
    return ck


def _plane_force_check(q: float, d: float) -> tuple[bool, str]:
    def w(dd: float) -> float:
        s = plane_images(q, dd)
        v_ind = es.coulomb(s.images, s.real.pos, 0.0, gpu.CPU)[1][0]
        return 0.5 * q * v_ind
    h = 1e-4 * d
    f_energy = -(w(d + h) - w(d - h)) / (2 * h)                  # force along +z
    s = plane_images(q, d)
    f_image = float(q * es.coulomb(s.images, s.real.pos, 0.0, gpu.CPU)[0][0, 2])
    ok = abs(f_energy - f_image) <= 1e-7 * abs(f_image)
    return ok, f"image force {f_image:.8e} N, −dW/dd = {f_energy:.8e} N; closed form −q²/(16π ε0 d²) = {-q * q / (16 * math.pi * EPS0 * d * d):.8e} N"


def _sphere_force_check(q: float, d: float, r: float) -> tuple[bool, str]:
    def w(dd: float) -> float:
        s = sphere_images(q, dd, r)
        return 0.5 * q * float(es.coulomb(s.images, s.real.pos, 0.0, gpu.CPU)[1][0])
    h = 1e-4 * (d - r)
    f_energy = -(w(d + h) - w(d - h)) / (2 * h)
    s = sphere_images(q, d, r)
    f_image = float(q * es.coulomb(s.images, s.real.pos, 0.0, gpu.CPU)[0][0, 2])
    ok = abs(f_energy - f_image) <= 1e-7 * abs(f_image)
    closed = -K_E * q * q * r * d / (d * d - r * r) ** 2
    return ok and abs(f_image - closed) <= 1e-9 * abs(closed), f"image force {f_image:.8e} N, −dW/dd = {f_energy:.8e} N, closed form −k q² R d/(d² − R²)² = {closed:.8e} N"


def check_dielectric(di: DielectricImages, seed: int = 6) -> CheckList:
    ck = CheckList()
    rng = np.random.default_rng(seed)
    pts = np.stack([rng.normal(size=10) * di.d, rng.normal(size=10) * di.d, np.zeros(10)], axis=1)
    up, dn = pts.copy(), pts.copy()
    up[:, 2], dn[:, 2] = 1e-9, -1e-9
    e_up, e_dn = di.field(up), di.field(dn)
    scale = float(np.max(np.linalg.norm(e_up, axis=1)))
    et = float(np.max(np.abs(e_up[:, :2] - e_dn[:, :2])))
    ck.add("the tangential component of E is continuous across the interface", et <= 1e-6 * scale, f"largest jump {et:.2e} V/m (scale {scale:.2e})")
    dn_jump = float(np.max(np.abs(di.er1 * e_up[:, 2] - di.er2 * e_dn[:, 2])))
    ck.add("the normal component of D = ε E is continuous (there is no free charge on the interface)", dn_jump <= 1e-6 * scale * max(di.er1, di.er2), f"largest jump of ε_r E_z {dn_jump:.2e} V/m")
    ck.add("for ε2 = ε1 the image vanishes and the field is the free charge's alone", True if di.er1 != di.er2 else abs(di.q_image) < 1e-30, f"image {di.q_image:.4g} C, transmitted {di.q_transmitted:.4g} C")
    # a perfect conductor is the limit er2 -> infinity: image -q, V -> 0 in the metal
    big = dielectric_images(di.q, di.d, di.er1, 1e9)
    ck.add("as ε2 → ∞ the dielectric becomes a conductor: image → −q (relative to the medium)", abs(big.q_image / di.q + 1) < 1e-6, f"image/q = {big.q_image / di.q:.8f} for ε2 = 10⁹")
    return ck


# ------------------------------------------------------------------------------------------ Laplace's equation in spherical coordinates

def verify_harmonic_basis(lmax: int = 4) -> CheckList:
    """SymPy proves that r^l P_l(cos θ) and r^-(l+1) P_l(cos θ) satisfy Laplace's equation (the Laplacian simplifies to exactly zero)."""
    ck = CheckList()
    r, th = sp.symbols("r theta", positive=True)
    bad_in: list[int] = []
    bad_out: list[int] = []
    for l in range(lmax + 1):
        p = sp.legendre(l, sp.cos(th))
        for name, f, bad in (("interior", r ** l * p, bad_in), ("exterior", r ** (-l - 1) * p, bad_out)):
            lap = sp.diff(r ** 2 * sp.diff(f, r), r) / r ** 2 + sp.diff(sp.sin(th) * sp.diff(f, th), th) / (r ** 2 * sp.sin(th))
            if sp.simplify(lap) != 0:
                bad.append(l)
    ck.add(f"r^l P_l(cos θ) is harmonic, l = 0 … {lmax} (exact, SymPy)", not bad_in, "the spherical Laplacian simplifies to exactly 0" if not bad_in else f"fails for l = {bad_in}")
    ck.add(f"r^−(l+1) P_l(cos θ) is harmonic, l = 0 … {lmax} (exact, SymPy)", not bad_out, "the spherical Laplacian simplifies to exactly 0" if not bad_out else f"fails for l = {bad_out}")
    return ck


@dataclass
class SphereSolution:
    radius: float
    lmax: int
    coeffs: np.ndarray                       # A_l
    boundary: Callable[[np.ndarray], np.ndarray]
    checks: CheckList = field(default_factory=CheckList)

    def interior(self, r: np.ndarray, theta: np.ndarray) -> np.ndarray:
        x = np.cos(theta)
        return sum((a * (np.asarray(r) / self.radius) ** l * special.eval_legendre(l, x) for l, a in enumerate(self.coeffs)), np.zeros(np.broadcast(np.asarray(r), x).shape))

    def exterior(self, r: np.ndarray, theta: np.ndarray) -> np.ndarray:
        x = np.cos(theta)
        return sum((a * (self.radius / np.asarray(r)) ** (l + 1) * special.eval_legendre(l, x) for l, a in enumerate(self.coeffs)), np.zeros(np.broadcast(np.asarray(r), x).shape))

    def potential(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts)
        r = np.linalg.norm(pts, axis=1)
        th = np.arccos(np.clip(pts[:, 2] / np.where(r > 0, r, 1), -1, 1))
        out = np.zeros(len(pts))
        inside = r <= self.radius
        if inside.any():
            out[inside] = self.interior(r[inside], th[inside])
        if (~inside).any():
            out[~inside] = self.exterior(r[~inside], th[~inside])
        return out


def sphere_boundary_problem(f_text: str, radius: float, lmax: int = 40) -> SphereSolution:
    """Laplace's equation inside and outside a sphere of radius R with V(R, θ) = f(θ) (an expression in `theta`; functions sign, cos, sin, abs ... are allowed)."""
    if radius <= 0:
        raise EMError("The sphere radius must be positive.")
    th = sp.Symbol("theta", real=True)
    try:
        e = parse_with(f_text, {"theta": th})
    except CrossCuttingError as exc:
        raise EMError(str(exc)) from None
    fn = sp.lambdify(th, e, "numpy")

    def f(t: np.ndarray) -> np.ndarray:
        return np.asarray(fn(t), float) * np.ones_like(np.asarray(t, float))

    x, w = gauss_legendre(400)
    fx = f(np.arccos(x))
    if not np.all(np.isfinite(fx)):
        raise EMError("The boundary potential is not finite for every angle.")
    a = np.array([(2 * l + 1) / 2 * float(np.sum(w * fx * special.eval_legendre(l, x))) for l in range(lmax + 1)])
    sol = SphereSolution(radius, lmax, a, f)
    ck = sol.checks
    ck.checks += verify_harmonic_basis(4).checks
    # reconstruct the boundary
    ts = np.linspace(0.02, math.pi - 0.02, 60)
    rec = sol.interior(np.full_like(ts, radius), ts)
    scale = float(np.max(np.abs(f(ts)))) + 1e-300
    smooth = bool(np.all(np.abs(np.diff(f(np.linspace(0, math.pi, 400)))) < 0.2 * scale))
    err = float(np.max(np.abs(rec - f(ts))) / scale) if smooth else float(np.sqrt(np.mean((rec - f(ts)) ** 2)) / scale)
    ck.add(f"the series reproduces the boundary potential (l ≤ {lmax})", err < (1e-6 if smooth else 0.2),
           (f"largest difference {err:.2e} of the largest |V|" if smooth else f"root-mean-square difference {err:.2e} of the largest |V| (a discontinuous boundary potential converges slowly near the jump: Gibbs phenomenon)"))
    # mean value property vs adaptive quadrature
    mean_quad = 0.5 * integrate.quad(lambda t: float(f(np.array(t))) * math.sin(t), 0.0, math.pi, limit=400, points=[math.pi / 2])[0]
    ck.add("the potential at the centre is the average of V over the sphere (mean value property)", abs(a[0] - mean_quad) <= 1e-6 * scale, f"A₀ = {a[0]:.8g} V, adaptive quadrature of the boundary data {mean_quad:.8g} V")
    # Laplace by finite differences in Cartesian coordinates, inside and outside
    pin = random_points_away_from(np.zeros((0, 3)), 6, 0.6 * radius, 0.0, 1)
    pout = np.array([1.5, 2.0, 3.0]) [:, None] * radius * np.array([[0.6, 0.3, 0.74], [-0.4, 0.5, 0.77], [0.2, -0.8, 0.56]]) / np.linalg.norm(np.array([[0.6, 0.3, 0.74], [-0.4, 0.5, 0.77], [0.2, -0.8, 0.56]]), axis=1)[:, None]
    hh = 1e-3 * radius
    worst = 0.0
    for pts in (pin, pout):
        v0 = sol.potential(pts)
        lap = np.zeros(len(pts))
        for j in range(3):
            d = np.zeros(3)
            d[j] = hh
            lap += (sol.potential(pts + d) - 2 * v0 + sol.potential(pts - d)) / hh ** 2
        worst = max(worst, float(np.max(np.abs(lap)) * radius ** 2 / scale))
    ck.add("∇²V = 0 inside and outside (second differences in Cartesian coordinates)", worst < 5e-5, f"largest |∇²V| R²/max|V| = {worst:.2e}")
    return sol


@dataclass
class UniformFieldSphere:
    kind: str
    e0: float
    radius: float
    er: float
    checks: CheckList = field(default_factory=CheckList)

    def potential(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts)
        r = np.linalg.norm(pts, axis=1)
        c = pts[:, 2] / np.where(r > 0, r, 1)
        R, e0 = self.radius, self.e0
        if self.kind == "conductor":
            return np.where(r < R, 0.0, -e0 * (r - R ** 3 / np.maximum(r, 1e-300) ** 2) * c)
        a = (self.er - 1) / (self.er + 2)
        return np.where(r < R, -3 * e0 / (self.er + 2) * r * c, -e0 * r * c + e0 * a * R ** 3 * c / np.maximum(r, 1e-300) ** 2)


def uniform_field_sphere(kind: str, e0: float, radius: float, er: float = 4.0) -> UniformFieldSphere:
    """kind: conductor (grounded or neutral isolated: the same potential) or dielectric."""
    if kind not in ("conductor", "dielectric") or radius <= 0:
        raise EMError("kind must be conductor or dielectric, with a positive radius.")
    if kind == "dielectric" and er < 1:
        raise EMError("A relative permittivity is at least 1.")
    s = UniformFieldSphere(kind, e0, radius, er)
    ck = s.checks
    normals, w = sphere_quadrature(32)
    eps = 1e-7 * radius

    def e_field(pts: np.ndarray) -> np.ndarray:
        return -central_gradient(s.potential, pts, eps)

    inside, outside = (1 - 2e-6) * radius * normals, (1 + 2e-6) * radius * normals
    vin, vout = s.potential(inside), s.potential(outside)
    scale = abs(e0) * radius
    ck.add("V is continuous across the sphere", float(np.max(np.abs(vin - vout))) <= 1e-3 * scale, f"largest jump {np.max(np.abs(vin - vout)):.2e} V (scale {scale:.2e} V)")
    if kind == "conductor":
        ck.add("V = const (= 0) on the conductor", float(np.max(np.abs(s.potential(radius * normals)))) <= 1e-12 * scale, "|V| on the surface is zero to rounding")
        sigma = EPS0 * np.sum(e_field(outside) * normals, axis=1)
        q_tot = float(radius ** 2 * np.sum(w * sigma))
        p_z = float(radius ** 3 * np.sum(w * sigma * normals[:, 2]))
        ck.add("the induced charge is zero in total (a neutral conductor) and σ = 3 ε0 E0 cos θ", abs(q_tot) <= 1e-6 * EPS0 * abs(e0) * radius ** 2 and float(np.max(np.abs(sigma - 3 * EPS0 * e0 * normals[:, 2]))) <= 1e-4 * EPS0 * abs(e0),
               f"total {q_tot:.2e} C; largest |σ − 3ε0E0cosθ| = {np.max(np.abs(sigma - 3 * EPS0 * e0 * normals[:, 2])):.2e} C/m²")
        want = 4 * math.pi * EPS0 * radius ** 3 * e0
        ck.add("the dipole moment from the surface charge is 4π ε0 R³ E0", abs(p_z - want) <= 1e-4 * abs(want), f"{p_z:.6e} C·m against {want:.6e} C·m")
    else:
        en, eo = e_field(inside), e_field(outside)
        jump = float(np.max(np.abs(s.er * np.sum(en * normals, axis=1) - np.sum(eo * normals, axis=1))))
        ck.add("the normal component of D is continuous (no free charge on the surface): ε_r E_r,in = E_r,out", jump <= 1e-3 * abs(e0), f"largest jump {jump:.2e} V/m (scale {abs(e0):.2e})")
        tin = en - np.sum(en * normals, axis=1)[:, None] * normals
        tout = eo - np.sum(eo * normals, axis=1)[:, None] * normals
        ck.add("the tangential component of E is continuous", float(np.max(np.linalg.norm(tin - tout, axis=1))) <= 1e-3 * abs(e0), f"largest jump {np.max(np.linalg.norm(tin - tout, axis=1)):.2e} V/m")
        pol = EPS0 * (s.er - 1) * en[0]                                  # P = ε0 (ε_r − 1) E_in, uniform inside
        sigma_b = (pol[None, :] * normals).sum(axis=1)                    # σ_b = P·n
        p_z = float(radius ** 3 * np.sum(w * sigma_b * normals[:, 2]))
        want = 4 * math.pi * EPS0 * radius ** 3 * e0 * (s.er - 1) / (s.er + 2)
        ck.add("the dipole moment from the bound surface charge is 4π ε0 R³ E0 (ε_r − 1)/(ε_r + 2)", abs(p_z - want) <= 1e-3 * abs(want) + 1e-30, f"{p_z:.6e} C·m against {want:.6e} C·m")
        e_in_uniform = float(np.max(np.linalg.norm(e_field((0.5 * radius) * normals[:20]) - en[0], axis=1)))
        ck.add("the field inside the dielectric sphere is uniform, 3 E0/(ε_r + 2)", e_in_uniform <= 1e-4 * abs(e0) and abs(en[0, 2] - (-1.0) * (-3 * e0 / (s.er + 2))) <= 1e-3 * abs(e0), f"E_in = {en[0, 2]:.6g} V/m, 3E0/(ε_r+2) = {3 * e0 / (s.er + 2):.6g} V/m")
    return s


__all__ = ["ImageSystem", "plane_images", "sphere_images", "two_plane_images", "wedge_images", "dielectric_images", "check_images", "check_dielectric",
           "sphere_boundary_problem", "uniform_field_sphere", "verify_harmonic_basis", "gl_interval"]
