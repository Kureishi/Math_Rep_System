"""Research-tools hand-offs -- Streamlit-free: where a result in one research tool leads next."""
from math_rep.modules import next_steps as ns


def posterior_step() -> ns.NextStep | None:
    return ns._step("rs_mcmc", "🎲 Open Posterior sampling (MCMC)", "run the sampler you just verified on your own data and model", "ui.posterior")


def fitting_step() -> ns.NextStep | None:
    return ns._step("rs_fit", "📈 Open Curve fitting", "fit a model to the ingested or digitized data, with confidence intervals and residual diagnostics", "ui.curve_fitting")


def dimensional_step() -> ns.NextStep | None:
    return ns._step("rs_dim", "📐 Open Dimensional analysis", "find the formula a measured quantity must follow from the dimensions alone", "ui.dimensional")
