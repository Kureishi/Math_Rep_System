from math_rep.modules.mode_spec import ModeSpec

MODE = ModeSpec(
    label="🔬 Research tools",
    keywords=("sensitivity analysis", "sobol", "sobol indices", "global sensitivity", "morris", "surrogate model", "polynomial chaos", "gaussian process", "verify mcmc", "simulation-based calibration", "calibration of the sampler", "coverage of credible intervals",
              "spectral analysis", "power spectrum", "periodogram", "fft of data", "lomb-scargle", "welch", "spectrogram", "aliasing", "digitize", "digitizer", "plot digitizer", "extract data from a graph", "data from a figure", "claim checker", "check a claim",
              "import csv", "ingest data", "csv with units", "data with units", "jax", "autodiff"),
    module="ui.research", function="render_research_tab",
    needs_client=False,
    order=105,
    group="Tools",
)
