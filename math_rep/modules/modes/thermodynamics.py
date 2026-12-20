from math_rep.modules.mode_spec import ModeSpec

MODE = ModeSpec(
    label="🌡️ Thermodynamics",
    keywords=("thermodynamics", "maxwell relations", "maxwell relation", "thermodynamic potentials", "helmholtz free energy", "gibbs free energy", "enthalpy", "equation of state", "van der waals", "redlich-kwong", "dieterici",
              "critical point", "coexistence", "maxwell construction", "equal area", "clausius-clapeyron", "latent heat", "law of corresponding states", "carnot", "carnot cycle", "otto cycle", "diesel cycle", "brayton cycle",
              "stirling", "heat engine", "efficiency of an engine", "entropy production", "second law", "joule expansion", "free expansion", "gibbs paradox", "mixing entropy", "curzon-ahlborn", "heat capacity", "cp - cv",
              "isothermal compressibility", "adiabatic", "isentropic", "ideal gas", "sackur-tetrode", "gibbs-duhem"),
    module="ui.thermo", function="render_thermo_tab",
    needs_client=False,
    order=135,
    group="Science",
)
