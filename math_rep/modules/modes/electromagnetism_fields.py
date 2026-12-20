from math_rep.modules.mode_spec import ModeSpec

MODE = ModeSpec(
    label="⚡ Electromagnetism & fields",
    keywords=("coulomb's law", "coulomb force", "electric field of", "electric potential of", "gauss's law", "gauss law", "biot-savart", "biot savart", "ampere's law", "ampère's law",
              "magnetic field of a", "multipole", "multipole expansion", "multipole moment", "dipole moment", "quadrupole", "method of images", "image charge", "laplace's equation", "poisson's equation", "green's function",
              "capacitance matrix", "poynting vector", "poynting theorem", "poynting's theorem", "maxwell stress", "maxwell stress tensor", "electromagnetic stress tensor", "larmor", "liénard", "lienard", "radiation from an accelerated",
              "maxwell's equations", "maxwell equations", "skin depth", "helmholtz coil", "solenoid", "charged ring", "charged disk", "lorentz force", "cyclotron", "gyroradius", "e cross b drift",
              "radiation pressure", "fdtd"),
    module="ui.em", function="render_em_tab",
    needs_client=False,
    order=174,
    group="Science",
)
