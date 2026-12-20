from math_rep.modules.mode_spec import ModeSpec

MODE = ModeSpec(
    label="🔭 Optics: transfer matrices",
    keywords=("abcd matrix", "ray transfer matrix", "gaussian beam", "beam waist", "rayleigh range", "resonator stability", "optical cavity", "focal length of", "thick lens", "thin lens",
              "jones vector", "jones matrix", "stokes vector", "mueller matrix", "poincare sphere", "polarizer", "wave plate", "waveplate", "quarter-wave", "quarter wave", "half-wave", "half wave", "anti reflection", "reflection coating", "malus",
              "polarization", "thin film", "anti-reflection", "antireflection", "bragg mirror", "fabry-perot", "fresnel", "brewster", "photonic crystal", "transfer matrix method"),
    module="ui.optics", function="render_optics_tab",
    needs_client=False,
    order=176,
    group="Science",
)
