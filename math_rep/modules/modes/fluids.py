from math_rep.modules.mode_spec import ModeSpec

MODE = ModeSpec(
    label="💧 Fluids",
    keywords=("fluid", "fluids", "fluid dynamics", "navier-stokes", "navier stokes", "poiseuille", "hagen-poiseuille", "couette", "taylor-couette", "stokes problem", "viscous flow", "viscosity", "reynolds number",
              "boundary layer", "blasius", "falkner-skan", "displacement thickness", "potential flow", "stream function", "streamlines", "complex potential", "flow past a cylinder", "d'alembert", "kutta-joukowski",
              "shallow water", "kdv", "korteweg", "soliton", "solitons", "hydraulic jump", "dam break", "buckingham", "dimensionless groups", "pi groups", "froude number"),
    module="ui.fluids", function="render_fluids_tab",
    needs_client=False,
    order=136,
    group="Science",
)
