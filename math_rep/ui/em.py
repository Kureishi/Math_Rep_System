"""
⚡ Electromagnetism & fields -- the page.

Six tools, each ending with the checks that were evaluated:

  Coulomb & Biot–Savart   fields of charges and currents (rings, disks, shells, loops, solenoids, Helmholtz pairs, toroids, any path), with Gauss's law by numerical
                          flux, E = −∇V, ∇·B = 0 and Ampère's law tested at the same time;
  Multipoles              moments of a charge set, the truncated series against the exact potential with a rigorous bound, a dipole in an external field, a magnetic dipole;
  Boundary problems       Laplace and Poisson in a box with electrodes and dielectrics, the method of images, spherical harmonics, the capacitance matrix;
  Energy & forces         Poynting's theorem in a simulated pulse (FDTD), Fresnel R and T from energy fluxes, skin depth, fluxes of steady fields, the Maxwell stress tensor;
  Radiation               Larmor and Liénard power against the Poynting flux of the exact Liénard–Wiechert fields; charges in E and B fields;
  Maxwell checker         your E and B (or V and A) against all four equations, continuity and Poynting's theorem, and div / curl in curvilinear coordinates.

The mathematics lives in modules/em_*.py (Streamlit-free, tested without a browser); the tabs are ui/em_static_tabs.py, ui/em_boundary_tabs.py and ui/em_dynamic_tabs.py.
"""
from typing import Any

import streamlit as st

from math_rep.ui.common import render_template_bar
from math_rep.ui.em_boundary_tabs import boundary_tab
from math_rep.ui.em_dynamic_tabs import energy_tab, maxwell_tab, radiation_tab
from math_rep.ui.em_static_tabs import multipoles_tab, statics_tab

TEMPLATE_KEYS = ["em_el_kind", "em_el_text", "em_el_q", "em_el_size", "em_mag_kind", "em_mag_current", "em_mag_size", "em_mag_path", "em_mp_preset", "em_mp_q", "em_mp_d", "em_mp_text",
                 "em_bx_lx", "em_bx_ly", "em_bx_n", "em_bx_bottom", "em_bx_top", "em_bx_left", "em_bx_right", "em_bx_rho", "em_bx_el", "em_bx_di", "em_im_kind", "em_im_q",
                 "em_fd_len", "em_fd_cells", "em_fd_er", "em_fd_sigma", "em_fd_f0", "em_rad_kind", "em_rad_q", "em_mx_which"]


def _template_payload() -> dict[str, Any]:
    ss = st.session_state
    return {k: ss[k] for k in TEMPLATE_KEYS if k in ss and isinstance(ss[k], (str, int, float, bool))}


def _guide() -> None:
    st.markdown("""
**Coulomb & Biot–Savart.** Type point charges (`q x y z`) or choose a ring, disk, segment, shell or ball; or choose a loop, wire, Helmholtz pair, solenoid, toroidal coil, or type a path (polyline or
x(t), y(t), z(t)). The map shows |field| and the in-plane field lines. The checks that matter: the flux of E through closed surfaces equals Q/ε0 (and is zero for a surface that encloses nothing),
the summed field equals −∇ of the summed potential, ∇·B = 0, and ∮B·dl = μ0 I_enc with I_enc counted from the *geometry* of the wires. An open path has nowhere for its current to go, so Ampère's law is skipped for it.

**Multipoles.** V = k Σₗ r⁻⁽ˡ⁺¹⁾ Σᵢ qᵢ rᵢˡ Pₗ(cos γ). The series is compared with the exact sum, with the rigorous bound k Σ|q| (a/r)^(L+1)/(r − a), with the spherical-moment route, and with the
falloff predicted by the first non-vanishing omitted moment. The lowest non-vanishing multipole does not depend on the origin; a random shift tests that.

**Boundary problems.** A 2-D finite-volume solver (per unit length along z) with electrodes and dielectrics, checked against a sine-transform solver, an exact series, a contour Gauss law, energy two ways and a
refinement study; the method of images with the induced charge and the force checked independently of the images; Laplace's equation on a sphere (Legendre series, proved harmonic symbolically) and spheres in a
uniform field; the capacitance matrix (symmetric, positive definite, Maxwell sign pattern) with its energy.

**Energy & forces.** A Yee-grid simulation obeys the discrete Poynting theorem exactly between conducting walls; with absorbing ends it is used for the physics experiments: Fresnel R and T from energy fluxes,
the decay in a conductor against Im k, the field of a current sheet. Steady fields (a resistive wire, a charging capacitor, a coaxial line) are integrated over surfaces and volumes. The Maxwell stress tensor
gives the force on whatever a surface encloses and is compared with Coulomb's law and I dl × B.

**Radiation.** The exact Liénard–Wiechert fields are evaluated at the retarded time for an oscillating charge, a circular orbit or any path you type; the Poynting flux through a large sphere is compared with
Larmor's q²a²/(6π ε0 c³) and Liénard's relativistic form, at two radii. Uniform motion must reproduce Heaviside's contracted Coulomb field with no radiation. Charges in E and B are advanced by the Boris scheme.

**Maxwell checker.** Your E and B give ρ and J; continuity and Poynting's theorem are then independent tests (they are consequences, not definitions). Each residual is first simplified exactly, and if that is
not conclusive evaluated at random points with 40-digit arithmetic — the verdict says which. In curvilinear coordinates the operators are compared with the Cartesian ones and with the Christoffel-symbol divergence.

**Limits.** Charges and currents are idealised (points, thin wires, uniform shapes); a quadrature of a singular integrand is not meaningful within a few node spacings of the source. The box solver is 2-D (per unit
length) on a square grid with staircase boundaries, so curved electrodes converge only like h. The FDTD is one-dimensional (a plane wave). Liénard–Wiechert fields are for a prescribed path (no radiation reaction,
no feedback of the fields on the charge). Hand-offs: the quadrupole tensor, the stress tensor, the capacitance matrix and a small discrete Laplacian open in the Matrix workbench; an interface in Optics; a coordinate system's metric in Tensor calculus.
""")


def render_em_tab() -> None:
    st.subheader("⚡ Electromagnetism & fields")
    st.caption("Coulomb and Biot–Savart, multipoles, boundary-value problems and Green's functions, Poynting's theorem, Larmor radiation and a Maxwell checker — each result with the checks that were actually run.")
    render_template_bar("electromagnetism", _template_payload)
    tabs = st.tabs(["⚡ Coulomb & Biot–Savart", "🎯 Multipoles", "🧱 Boundary problems", "🔋 Energy & forces", "📡 Radiation", "🧮 Maxwell checker", "📖 Guide"])
    with tabs[0]:
        statics_tab()
    with tabs[1]:
        multipoles_tab()
    with tabs[2]:
        boundary_tab()
    with tabs[3]:
        energy_tab()
    with tabs[4]:
        radiation_tab()
    with tabs[5]:
        maxwell_tab()
    with tabs[6]:
        _guide()
