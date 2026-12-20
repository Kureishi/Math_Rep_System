from math_rep.modules.mode_spec import ModeSpec

MODE = ModeSpec(
    label="🌐 Band structure & topology",
    keywords=("band structure", "tight-binding", "tight binding", "bloch hamiltonian", "brillouin zone", "density of states", "van hove", "berry phase", "berry curvature", "zak phase",
              "chern number", "chern insulator", "topological insulator", "ssh model", "su-schrieffer-heeger", "haldane model", "kronig-penney", "kronig penney", "bloch theorem",
              "band gap", "effective mass", "edge states", "bulk-boundary", "graphene bands", "dirac cone", "winding number", "nearly free electron"),
    module="ui.band", function="render_band_tab",
    needs_client=False,
    order=173,
    group="Science",
)
