# Architecture

> **Where things are.** All shipped code is one package, `math_rep/`. The paths in this document (`modules/...`, `ui/...`, `app.py`, `cli.py`, `config.py`,
> `api_server.py`) are relative to it: `modules/verifier.py` is `math_rep/modules/verifier.py`, imported as `math_rep.modules.verifier`. The `app.py` at the top of the
> repository is only a two-line launcher for `math_rep/app.py`. `tests/`, `scripts/` and `plugins/` sit beside the package and are not installed.

## Design principle

The LLM is treated as a **translator and narrator**, never as the sole
authority on correctness. Every number in the final answer traces back to
SymPy, a deterministic symbolic math engine. The LLM's outputs are only
trusted after they've been checked two independent ways -- structurally
(does the math even parse and balance) and empirically (does an independent
re-derivation of the original word problem agree numerically). This is the
answer to "how does it check its own work" -- it isn't the same model
grading its own homework, it's a second, blind attempt compared numerically
against the first.

## Data flow

```
Input (text | image)
   │
   ▼
[extraction: LM Studio reasoning model, temp=0.1, JSON-schema constrained,
   response validated against llm_schema.py's pydantic model before use]
   │  -> {domain, variables[], equations[], solve_for, assumptions[]}
   ▼
[equation_engine.build_model]  -- parses each equation string into a
   │                               SymPy Eq() object; records parse errors
   ▼
[verifier.verify]
   ├─ structural checks (parsing, target-symbol presence, determinacy)
   ├─ numeric balance check (substitute all-known equations, must reduce to 0)
   └─ independent cross-check:
        - SymPy solves the derived system for `solve_for`          -> A
        - LLM re-solves the ORIGINAL word problem from scratch     -> B
        - |A - B| / |A| < 2%  required to pass
   │
   ├─ FAIL -> retry extraction with failure_reason appended to the prompt
   │           (bounded by config.max_verification_retries)
   ▼
[solver.compute_steps]  -- deterministic SymPy trace: state equation ->
   │                        substitute knowns -> isolate target -> simplify
   ▼
[solver.narrate_steps]  -- LLM explains (does not compute) each already-
   │                        verified step, one sentence per step
   ▼
[scenarios.generate_alternative_scenarios] -- separate LLM call, given only
   │                        the final verified equations, suggests other
   │                        domains with the same structure
   ▼
Streamlit UI
   ├─ LaTeX-rendered equations + derivation text
   ├─ verification report (pass/fail per check, both numeric answers shown)
   ├─ editable variable panel
   ├─ step-by-step accordion with narration
   ├─ "extract to workspace" -> stores solved value in session_state for
   │   reuse in a later, unrelated problem
   └─ live Plotly plot: pick a free symbol as x-axis, others become sliders,
       equation is solved symbolically for the target and lambdified with
       numpy for fast redraw on every slider move
```

Everything from extraction through scenario generation is one function,
`modules/pipeline.run_pipeline()` -- both the interactive app (ui/word_problem.py)
and batch mode (modules/batch_solver.py) call it, so there is exactly one
implementation of "extract, verify, retry with the failure fed back, compute
steps" rather than two copies that could drift. See that module's own
docstring for what's deliberately NOT routed through it (cli.py and the
problem-chains tab, which both want a single un-retried attempt).

## Why these specific tool choices

- **Streamlit over Flask/Django+JS, or PyQt/Tkinter**: one Python file runs
  as a full interactive app with no separate frontend build, and it's
  identical across OSes -- directly serves the "portable, Python-first"
  requirement. `modules/` has zero Streamlit imports, so if a native desktop
  shell is wanted later (PyQt, pywebview), the math/LLM logic is reused as-is.
- **LM Studio's OpenAI-compatible server**: means the official `openai`
  python SDK works unmodified by just repointing `base_url` -- no bespoke
  client, and the same code would work against any other OpenAI-compatible
  local server (Ollama's compat endpoint, vLLM, etc.) with a one-line config
  change.
- **SymPy over trusting LLM arithmetic**: LLMs are unreliable at multi-step
  algebra/arithmetic; SymPy is exact. Splitting "propose the model" (LLM)
  from "solve/verify the model" (SymPy) plays to each one's strength.
- **Plotly over Matplotlib for the interactive plot**: Streamlit's
  slider-triggered rerun + Plotly's fast redraw gives smooth "real-time"
  feeling adjustment without any custom JS callback code.

## File map

```
math-rep-system/                  # the repository. The entries below up to plugins/ (app.py, cli.py, api_server.py, config.py, and the
│                              #   modules/ and ui/ folders listed later) live INSIDE math_rep/; the app.py at the top level is a launcher
├── app.py                    # Streamlit entrypoint -- thin: page config, session
│                              #   defaults, sidebar, mode dispatch. The pipeline and
│                              #   every page's actual UI now live in ui/ (below);
│                              #   this file is deliberately small enough to read in
│                              #   one sitting. Draws the title and a first-load notice
│                              #   BEFORE importing the heavy stack (the LLM client,
│                              #   workspace, sidebar, pages), so the page shows
│                              #   something immediately instead of staying blank while
│                              #   those imports finish.
├── cli.py                     # non-interactive: `math-rep solve "..."` (or `python -m math_rep.cli solve "..."`) -- a single
│                              #   extract -> verify attempt with NO retry loop (reports
│                              #   the first attempt honestly rather than re-prompting)
├── api_server.py               # FastAPI REST surface: /solve, /fit, /equivalence,
│                              #   /dimensional-analysis -- deliberately NOT covering
│                              #   every one of the Streamlit app's modes, see its
│                              #   own module docstring for which and why
├── config.py                 # LM Studio endpoint/model settings, tunables (incl. thinking_mode / reasoning_budget_tokens: LM_THINKING_MODE, LM_REASONING_BUDGET)
├── plugins/                   # your own modes, one file each (git-ignored; see plugins/README.md)
├── scripts/                   # repository hygiene, stdlib only: check_conflict_markers.py (CI, pre-commit, tests)
│                              #   and apply_delivery.py (apply a delivered snapshot without forking history);
│                              #   package_zip.py (the delivery zip, without data/*.db); dev-only browser tools
│                              #   (Playwright): dark_mode_gallery.py, dark_mode_contrast_scan.py,
│                              #   chart_text_overlap_scan.py, _scan_common.py (the stale-server guard)
├── requirements.txt
├── requirements-dev.txt      # + pytest, pre-commit (dev/test only)
├── requirements-api.txt      # + fastapi/uvicorn, for api_server.py only
├── requirements-gpu.txt, requirements-jax.txt   # optional accelerators (CuPy; JAX for the research tools)
├── .github/workflows/tests.yml  # CI -- runs the suite on every push/PR,
│                              #   ubuntu-latest AND windows-latest x Python 3.12/3.14; one BLAS thread per process,
│                              #   a crashed xdist worker's test is rerun once (see README, Running the tests)
├── .pre-commit-config.yaml   # optional local hook: runs the suite before each commit
├── .streamlit/config.toml    # (a copy lives in math_rep/ui/streamlit_config.toml for the installed app) server.maxUploadSize=500 (MB) -- committed despite
│                              #   .streamlit/ being gitignored (a narrow exception
│                              #   carves this one file out; secrets.toml etc. stay ignored)
├── README.md                 # setup + run instructions
├── ARCHITECTURE.md           # this file
│
├── ui/                        # Streamlit front end -- pages and rendering only, no
│   │                          #   math/LLM logic of its own. See ui/__init__.py's own
│   │                          #   docstring for the full package map.
│   ├── __init__.py             # PAGES: mode label -> page function (the dispatch table
│   │                          #   app.py falls through to), built lazily -- a page's own
│   │                          #   module is only imported the first time its mode is
│   │                          #   selected, so opening the app doesn't pay for every
│   │                          #   page's imports up front. The mode list itself is declared
│   │                          #   one file per mode in modules/modes/ (see mode_registry.py);
│   │                          #   this table, the sidebar and the palette are derived from it
│   ├── matrix.py                # the Matrix workbench page: editor, Operations / Expression / 3-way arrays / Guide tabs
│   ├── matrix_inputs.py         # the matrix store, bracket-grid / spreadsheet editors, paste, upload, library, parameters
│   ├── matrix_results.py        # one renderer for every OpResult: equations, checks, pictures, working, keep-as-matrix, exports
│   ├── matrix_arrays_page.py    # the 3-way array editor (a tab per depth slice), operations and cube / slice pictures
│   ├── optics.py                # the Optics page: Rays & beams / Polarization / Thin films & crystals / Guide
│   ├── qinfo.py                 # the Quantum-information page: States & entanglement / Channels / Open dynamics / Guide
│   ├── em.py                    # the Electromagnetism page: tabs wired to em_static_tabs / em_boundary_tabs / em_dynamic_tabs, guide, templates
│   ├── em_static_tabs.py        # Coulomb & Biot-Savart, Multipoles
│   ├── em_boundary_tabs.py      # 2-D box solver, images, spheres, capacitance matrix
│   ├── em_dynamic_tabs.py       # Energy & forces (FDTD, Fresnel, fluxes, stress tensor), Radiation, Maxwell checker
│   ├── band.py                  # the Band-structure page: Bands & DOS / Topology / Kronig–Penney / Guide
│   ├── special_relativity.py    # the Special relativity & scattering page: Lorentz / Particle kinematics / Scattering / Guide (ui/relativity.py is the GENERAL relativity page)
│   ├── research.py              # the Research tools page: Data / Sensitivity & surrogates / Verify Bayesian tools / Spectral / Plot digitizer / Claim checker / Backend & guide
│   ├── fluids.py                # the Fluids page: Viscous flows / Boundary layers / Potential flow / Waves & solitons / Dimensional analysis / Guide
│   ├── thermo.py                # the Thermodynamics page: Potentials & Maxwell relations / Equations of state / Heat engines / Entropy production / Guide
│   ├── mech.py                  # the Analytical-mechanics page: Lagrangian ⇄ Hamiltonian / Poisson & canonical / Normal modes / Rigid bodies / Constraints / Guide
│   ├── em_common.py             # num(), cached() (a per-session cache for multi-second checks), persisted() (run buttons that keep their result)
│   ├── operator_input.py        # a matrix field that can type a matrix or take one from the Matrix workbench
│   ├── a11y.py                  # show_figure: every chart goes through it (Streamlit's light/dark theme,
│   │                          #   colour-blind-safe colours, wrapped subplot titles, the animation speed /
│   │                          #   reduce-motion settings, text description for screen readers)
│   ├── common.py                # helpers shared by several pages (upload-size guard,
│   │                          #   snapshot/download buttons, query-param syncing, ...)
│   ├── routing.py               # go(route): the jump shared by the sidebar's Ask box and the word-problem page's mode-suggestion banner
│   ├── safe.py                  # guarded()/run_panel(): one failing panel shows a notice (a missing package gets
│   │                          #   its pip command) and the rest of the page renders; st.stop()/st.rerun() pass through
│   ├── diagnosis.py             # render_diagnosis(): what happened, ranked causes with fixes, the facts, the raw reply
│   ├── cache.py                 # per-session cache keyed by the CONTENT of a result's inputs, so
│   │                          #   a rerun rebuilds only what its widget changed (figures, ODE solves)
│   ├── fragments.py             # @isolated: a panel that reruns on its own (st.fragment), plus a
│   │                          #   registry of which panels those are (a test pins the list)
│   ├── actions.py               # buttons that set up OTHER widgets: queue the values in a callback,
│   │                          #   apply them at the top of app.py before any widget exists
│   ├── plot_select.py           # selectable_chart(): a Plotly figure whose points can be clicked
│   ├── progress.py              # tracked_run(): a long computation as a live status block with a
│   │                          #   Stop button, and notice_interrupted() for a run that was cut short
│   ├── view_state.py            # save/restore how a problem was being explored (with its history record)
│   ├── share.py                 # the Share / export dialog: presets, section ticks, one-click formats,
│   │                          #   copy-as-LaTeX, send to a chain
│   ├── exports.py               # the session -> an ExportContext, and the cached deferred downloads
│   ├── compare.py, compare_constants.py   # the Compare solves mode (and the names panels link to it by)
│   ├── quantum.py               # the Quantum mechanics mode: five tabs, each showing its result with its checks
│   ├── lab.py                   # the Numerics & verification lab: seven tabs for the cross-cutting tools
│   ├── statmech.py              # the Statistical mechanics mode: six tabs (partition functions, lattice MC, mean field vs
│   │                          #   exact, distributions, stochastic dynamics, random matrices), each shown with its checks
│   ├── relativity.py            # the General relativity mode: six tabs (curvature, geodesics, potentials, coordinate
│   │                          #   changes, cones & Penrose, gravitational waves), each shown with its checks
│   ├── theme.py                   # visual design system: inject_base_styles() (cards,
│   │                          #   badges, button/spacing/focus polish, the results rail, narrow-window rules --
│   │                          #   called once from app.py), LIGHT_ONLY_RULES (contrast fixes scoped to the
│   │                          #   light theme), page_helper_iframe() (Ctrl/Cmd+K and theme detection),
│   │                          #   render_theme_toggle(), render_hero(), badge()/badge_row(). Light/dark
│   │                          #   themselves are Streamlit's own (.streamlit/config.toml)
│   ├── sidebar.py                # the whole left sidebar as one function
│   ├── mode_nav.py               # the grouped, collapsible mode list (Solve / Science / Simulation labs / Tools)
│   ├── history_panel.py          # the History list: day groups, filter, stars, rename, delete with Undo
│   ├── layout.py                 # results-page layout: gap(), panel() cards, anchor() + the sticky Contents rail
│   ├── build_stamp.py            # fingerprint of the look-deciding files; the browser scans refuse a stale server
│   ├── lab_common.py             # display helpers shared by the three simulation labs
│   ├── posterior.py              # the Posterior sampling (MCMC) mode (no language model)
│   ├── word_problem.py            # the default page: input, Solve button, calls
│   │                          #   modules/pipeline.py, then ui/results/
│   ├── batch.py, chains.py, curve_fitting.py, dimensional.py, equivalence.py,
│   │   extraction_diff.py, geometry.py, journal.py, pde.py, quick_start.py,
│   │   tensor.py, transforms_series.py    # one module per standalone mode
│   └── results/                  # the results view for a solved problem, one function
│       ├── __init__.py             #   per section, called in display order by render_results()
│       ├── summary.py              # confidence banner, derived equations, variables,
│       │                          #   vector summary, follow-up Q&A, scenarios, ...
│       ├── steps.py                # the step-by-step section: step list, per-target answer
│       │                          #   extras, grouped as a bordered solution card plus the "Go further" tabs
│       │                          #   (uncertainty / sensitivity / goal seek / another way)
│       ├── verify_tab.py, explore_tab.py, practice_tab.py, solutions.py
│       ├── time_views.py           # time-resolved views that need the solution as a formula: uncertainty fan,
│       │                          #   parameter morph, bifurcation
│
└── modules/                   # math/LLM logic -- zero Streamlit imports, so it's
    │                          #   reusable as-is from cli.py, api_server.py, or a future
    │                          #   non-Streamlit shell (PyQt, pywebview, ...)
    ├── pipeline.py              # THE shared extract -> verify -> retry -> steps ->
    │                          #   narrate -> scenarios sequence -- ui/word_problem.py
    │                          #   and batch_solver.py both call this; see its own
    │                          #   docstring for what's deliberately NOT routed through it
    ├── llm_thinking.py       # "thinking" models: stream with a reasoning budget, recover JSON from the reasoning text
    ├── latex_text.py         # prose-in-math (\\text{} wrapping), units for display (unit_latex / unit_plain / unit_of / with_unit)
    ├── layout_audit.py       # static pixel check of multi-panel figures; fit_subplot_titles()
    ├── motion_prefs.py       # animation speed / reduce-motion applied to Plotly frames (copies, never edits)
    ├── llm_diagnosis.py      # turns any pipeline failure into an explanation: ranked causes, each with its fix,
    │                         #   from the facts (finish reason, tokens used vs the limit, reasoning text, the reply)
    ├── optional_deps.py      # which package each feature needs, whether it is installed, the exact pip command
    ├── llm_client.py         # LM Studio (OpenAI-compatible) client wrapper (chat() runs the thinking-model ladder) -- the
    │                         #   connection check (is_available/list_models) does a
    │                         #   fast, hard-timeout TCP probe before ever making an HTTP
    │                         #   call, and uses a separate no-retry client for that call,
    │                         #   so "LM Studio isn't running" is reported in well under a
    │                         #   second instead of the several seconds the OpenAI SDK's
    │                         #   own connect-timeout/retry defaults would otherwise take
    │                         #   (those defaults are right for a real completion request,
    │                         #   wrong for a bare status ping)
    ├── llm_schema.py           # pydantic validation of the LLM's extraction JSON, at
    │                          #   the exact boundary before equation_engine.build_model
    │                          #   ever sees it
    ├── ocr.py                 # pytesseract fallback for non-vision models
    ├── equation_engine.py     # LLM extraction prompt + JSON -> SymPy parsing
    │                          #   (equations / inequalities / ODEs / recurrences,
    │                          #   plus an optional optimization objective --
    │                          #   see target_kind() for kind dispatch)
    ├── units_checker.py        # sympy.physics.units-based dimensional checks
    ├── ode_utils.py             # shared dsolve()/dsolve_system() helper (solver.py +
    │                            #   verifier.py both need it; lives here to avoid a
    │                            #   circular import)
    ├── db_util.py                 # ClosingConnection: `with _connect() as conn:` commits AND closes
    │                              #   (used by history, chains, templates, settings_profiles)
    ├── chain_flow.py              # a problem chain as a cascade: what each step received and carried on
    ├── time_uncertainty.py        # fan chart: sample uncertain parameters/initial values
    │                              #   through the symbolic solution + interval-arithmetic envelope
    ├── parameter_morph.py         # a family of solution curves as one parameter varies,
    │                              #   with visible-turning-point counting
    ├── bifurcation.py             # long-run values of a one-parameter map vs the parameter
    ├── pde_field.py               # u(x, t) on a grid (vectorised) + max|u| and integral per time
    ├── ode_trajectories.py        # the closed-form-vs-numerical ODE comparison as a curve
    │                              #   over time (shares prepare_ivp with ode_utils'
    │                              #   numerical_cross_check) + multi-start phase flow
    ├── recurrence_utils.py       # shared rsolve() helper, same circular-import reason
    ├── pde_utils.py                # partial differential equations: first-order PDEs,
    │                              #   heat/wave with Dirichlet/Neumann/Robin boundary
    │                              #   conditions, Laplace on a rectangle, and numerical
    │                              #   (finite-difference) fallbacks for both 1D and 2D
    │                              #   heat when no closed form exists
    ├── geometry_solver.py          # triangle solving (SSS/SAS/ASA/AAS/SSA -- including
    │                              #   the genuinely ambiguous SSA case, which returns
    │                              #   both valid triangles rather than picking one, plus
    │                              #   build_ssa_ambiguity_animation() morphing between them
    │                              #   via the shared "swinging compass" construction) --
    │                              #   also reachable from word-problem extraction via
    │                              #   ProblemModel.geometry, not just the standalone mode
    ├── matrix_core.py              # matrix workbench input/output, Streamlit-free: cell grids -> SymPy through the safe
    │                              #   parser (decimals become exact fractions), paste formats (Python, MATLAB, LaTeX, rows),
    │                              #   the library of named matrices, square-bracket LaTeX, the exact-vs-numeric policy
    ├── matrix_steps.py             # Gauss-Jordan / inverse / determinant elimination that RECORDS every row operation,
    │                              #   checked against SymPy's rref()/det(); wall-clock limited so symbolic entries cannot freeze it
    ├── matrix_framework.py         # OpResult (equations, steps, evaluated checks, notes, outputs), the @operation registry,
    │                              #   run_operation (whole-operation time limit, every failure a MatrixOpError), check_equal
    ├── matrix_ops.py               # arithmetic, determinant, norms, rank, inverse, subspaces, properties, linear systems, least squares
    ├── matrix_decomp.py            # eigen-decomposition (exact, with a numeric fallback), Jordan, LU, QR, Cholesky, SVD, pinv, Gram-Schmidt
    ├── matrix_apps.py              # f(tA), definiteness, change of basis, Markov chains, normal modes, PCA
    ├── matrix_calc.py              # Jacobian, Hessian, d/dt of a matrix, integrals of a matrix, eigenvalues against a parameter
    ├── matrix_ode.py               # x' = Ax (+f), companion-matrix ODEs, x' = A(t)x (closed form only when A(t) commutes), classification
    ├── matrix_arrays.py            # 3-way arrays as depth slices: unfoldings, mode products, HOSVD, CP-ALS
    ├── matrix_expr.py              # `A*B - 2*C^T` evaluated from a hand-walked syntax tree, exactly and again with NumPy
    ├── matrix_plots.py             # the workbench's Plotly figures (palette colours only)
    ├── matrix_links.py             # hand-offs to Tensor calculus, Circuits, Curve fitting, Discover (and the solver -> workbench payload)
    ├── matrix_catalog.py           # imports every operation module, so the registry is complete wherever it is used
    ├── optics_rays.py              # ABCD matrices from a small text language, composition, independent ray tracing, Gaussian beams (q), resonators
    ├── optics_polarization.py      # Jones / Stokes / Mueller (conventions stated and tested), Cloude positivity test, Poincare-sphere path
    ├── optics_films.py             # thin-film transfer matrices (complex index, s/p, any angle), Fresnel / Bragg closed forms, Bloch bands
    ├── optics_plots.py             # the optics figures (rays, beams, ellipses, Poincare sphere, spectra, bands)
    ├── em_common.py                # SI constants, Gauss-Legendre and sphere quadrature, numerical grad/div/curl, typed-input parsing, engineering format
    ├── em_statics.py               # Coulomb and Biot-Savart (polyline exact, curve by quadrature), closed forms, Gauss / E = -grad V / div B / Ampere checks
    ├── em_multipoles.py            # moments, truncated series with a rigorous bound, origin invariance, dipole in a field, magnetic dipole
    ├── em_boundary.py              # 2-D finite-volume Laplace/Poisson, DST and series cross-checks, Green's function, capacitance matrix and its algebra
    ├── em_images.py                # method of images, induced charge / force checks, Legendre solutions on a sphere, spheres in a uniform field
    ├── em_energy.py                # 1-D FDTD with the exact discrete Poynting theorem, Fresnel / skin-depth experiments, steady fluxes, Maxwell stress tensor
    ├── em_radiation.py             # Lienard-Wiechert fields (retarded time), Larmor / Lienard power vs the Poynting flux, Boris pusher
    ├── em_maxwell.py               # symbolic Maxwell / potentials checker, curvilinear operators vs Cartesian and vs tensor_calculus
    ├── em_plots.py                 # the electromagnetism figures (field maps, streamlines, boundary, FDTD, patterns, trajectories)
    ├── em_links.py                 # hand-offs: Matrix workbench, Optics, Tensor calculus
    ├── band_tb.py                  # tight-binding models, Bloch H(k) in the periodic gauge, bands, gaps, DOS, ring/torus/ribbon real-space assemblies, symmetries
    ├── band_topology.py            # Zak phase, winding, Chern number (FHS and solid-angle routes), phase-diagram scans, edge-state counts (bulk-boundary correspondence)
    ├── band_kp.py                  # Kronig-Penney: closed form, transfer matrix, plane waves, oscillation theorem, limits
    ├── band_plots.py, band_links.py  # figures; symbolic H(k) -> Matrix workbench eig_sweep
    ├── rel_lorentz.py              # boosts as matrices, composition and the Thomas-Wigner rotation, standard effects, proper time, hyperbolic motion, Rindler flatness
    ├── rel_kinematics.py           # Kallen function, thresholds, 2->2 events built by boosting, lab angles, two-body decay, Compton
    ├── rel_scatter.py              # classical deflection and cross sections, variable-phase partial waves, Born approximation, relativistic cross sections
    ├── rel_plots.py, rel_links.py  # figures; the boost matrix -> Matrix workbench
    ├── thermo_potentials.py        # free energy -> S, P, mu, U, H, G, Cv, kappa, alpha, Cp; Maxwell relations by Jacobians; identities and stability
    ├── thermo_eos.py               # van der Waals / Redlich-Kwong / Dieterici: critical point, coexistence two ways, Clausius-Clapeyron, corresponding states
    ├── thermo_cycles.py            # Carnot/Otto/Diesel/Brayton/Stirling built leg by leg; two-reservoir second law; Joule, conduction, mixing, Curzon-Ahlborn
    ├── thermo_plots.py, thermo_links.py  # figures; the partition-function bridge, the Hessian of F -> Matrix workbench, Statistical mechanics
    ├── rs_backend.py               # optional JAX: jitted model evaluation and jax.grad, with the NumPy/SymPy fallback and a cross-check
    ├── rs_units.py, rs_ingest.py   # a tested unit parser (prefixes, offsets, SI) and the table reader with a cleaning report
    ├── rs_sensitivity.py           # Sobol'/Morris/derivative measures, polynomial chaos and Gaussian-process surrogates, analytic benchmarks
    ├── rs_bayes_verify.py          # diagnostics vs closed forms, sampler vs exact posterior, simulation-based calibration, coverage
    ├── rs_spectral.py              # periodogram/Welch/Lomb-Scargle, peak fits vs the Cramer-Rao bound, alias candidates, spectrogram
    ├── rs_digitize.py, rs_claims.py  # affine plot calibration and extraction with a synthetic-chart self-test; the claim checker and its error-rate study
    ├── rs_plots.py, rs_links.py    # figures; hand-offs to Posterior sampling, Curve fitting, Dimensional analysis
    ├── fl_flows.py                 # exact viscous flows (plane, pipe, Taylor-Couette, Stokes I/II) checked against Navier-Stokes and a second numerical solve
    ├── fl_boundary.py              # Falkner-Skan by collocation: Blasius, Hiemenz, separation (beta as an unknown), momentum integral
    ├── fl_potential.py             # complex-potential flows in real form, the cylinder with circulation (d'Alembert, Kutta-Joukowski, Blasius theorem)
    ├── fl_waves.py                 # KdV pseudo-spectral solver, soliton collisions and breakup, water-wave soliton, hydraulic jump, dam break vs Stoker
    ├── fl_dimless.py               # Buckingham pi groups from the dimension-matrix null space; scaling laws tested on the exact solutions
    ├── fl_plots.py, fl_links.py    # figures; velocity gradient and dimension matrix -> Matrix workbench
    ├── mech_common.py              # trajectories (Euler-Lagrange and Hamilton), charges along a path, the principle of stationary action
    ├── mech_poisson.py             # Poisson algebra, angular-momentum algebra, canonical transformations, Routh reduction
    ├── mech_rigid.py               # inertia tensors, Euler's equations with orientation, axis stability, the heavy top
    ├── mech_modes.py               # normal modes from (M, K), from a Lagrangian, the chain; nonlinear frequency check
    ├── mech_constraints.py         # Lagrange multipliers for one holonomic constraint, with independent reductions
    ├── mech_plots.py, mech_links.py  # figures; inertia tensor and M^-1 K -> Matrix workbench
    ├── qinfo_core.py               # states, entropies, fidelity, partial trace/transpose, entanglement measures and their identities
    ├── qinfo_channels.py           # channels: Kraus, Choi, Pauli transfer, Bloch-ball image, CPTP and data-processing checks
    ├── qinfo_lindblad.py           # Lindblad master equation via the Liouvillian, steady states, spectrum, presets with closed-form benchmarks
    ├── qinfo_plots.py              # Bloch ball (trajectory, channel ellipsoid), populations, observables, Schmidt, entanglement scans
    ├── tensor_calculus.py          # classical (index-based) tensor calculus on a
    │                              #   Riemannian manifold given a metric: Christoffel
    │                              #   symbols, curvature, covariant derivatives, and
    │                              #   index raising/lowering
    ├── transforms.py               # integral transforms (Laplace and Fourier, and
    │                              #   their inverses), each independently verified
    ├── series_asymptotics.py       # Taylor/Maclaurin/Laurent series expansions and
    │                              #   asymptotic expansions
    ├── series_animation.py         # cumulative partial sums of a Taylor result, and a
    │                              #   Fourier series by harmonic, for convergence animations
    ├── statistical_inference.py    # the statistics layer on top of curve_fitting.py:
    │                              #   parameter confidence intervals, hypothesis tests,
    │                              #   and related inference on a fitted model
    ├── matrix_utils.py            # A x = b representation + rank-based classification
    │                              #   (unique/infinite/inconsistent) + eigenvalues for
    │                              #   genuine linear systems (>=2 equations, >=2 shared
    │                              #   unknowns) -- an additional structural view, not a
    │                              #   separate solve path (sp.solve() still produces the answer)
    ├── vector_utils.py             # dot/cross/magnitude/unit/angle_between/distance/Point --
    │                              #   bound into equation_engine's local_dict so vector
    │                              #   quantities (forces, displacements) parse and reduce to
    │                              #   scalars via genuine sp.Matrix objects, not LLM pre-decomposition
    ├── curve_fitting.py            # sibling pipeline: CSV/pasted (x,y) data -> fitted symbolic
    │                              #   model + R²/RMSE/residuals. numpy-only (polyfit after
    │                              #   linearizing, or lstsq for linear-in-parameters custom
    │                              #   models) -- deliberately no scipy dependency
    ├── equivalence.py               # standalone "are these two expressions the same" utility,
    │                              #   built on sp.Expr.equals() with a numeric-sampling fallback
    │                              #   that reports WHERE two expressions agree/disagree
    ├── uncertainty.py               # first-order error propagation for algebraic targets --
    │                              #   re-solves the un-substituted system symbolically to get a
    │                              #   formula to differentiate against each known's uncertainty
    ├── domain_utils.py              # domain-of-validity: walks an expression once, finds
    │                              #   division/even-root/log/inverse-trig restrictions, checks
    │                              #   them against the problem's specific known values
    ├── code_export.py               # "get this as Python" -- renders algebraic/ODE/recurrence
    │                              #   closed-form targets as standalone Python source (sp.pycode,
    │                              #   not sp.lambdify) that can be saved/read/reused elsewhere
    ├── physical_validity.py         # filters multi-root sp.solve() results against each
    │                              #   variable's declared domain (nonnegative/positive/etc.) --
    │                              #   fixes the "silently returns the negative time root" bug
    ├── unit_conversion.py           # "also equals..." -- offers a numeric answer in common
    │                              #   alternate units for the same dimension, built on
    │                              #   units_checker.py's existing parse/dimension machinery
    ├── grading.py                    # "grade my work" -- formula/arithmetic/final-answer checks
    │                              #   on a student's own attempted steps, reusing
    │                              #   equivalence.py's tested logic rather than diffing steps
    ├── tutor_mode.py                  # guided/tutor mode: turns a solved problem's step-by-step
    │                              #   derivation into a Socratic, one-question-at-a-time walkthrough
    ├── worksheet.py                  # reverse generation -- new problem TEXT (not answers)
    │                              #   sharing a solved problem's verified equation structure,
    │                              #   meant to be re-solved through the normal pipeline
    ├── batch_solver.py               # batch mode -- solves a whole pasted problem set in
    │                              #   one pass via modules/pipeline.py, one failure per
    │                              #   problem rather than all-or-nothing
    ├── similarity.py                 # structural "find similar past problems" -- canonicalizes
    │                              #   equations (symbol names anonymized, structure/coefficients
    │                              #   kept) and compares by Jaccard similarity of equation shapes
    ├── concept_index.py              # tags a solved problem by the named CONCEPTS it touches
    │                              #   (e.g. "conservation of energy"), for browsing history by
    │                              #   concept rather than only by domain/keyword
    ├── sensitivity.py                # what-if / tornado analysis -- sweeps one known input at a
    │                              #   time (others fixed) to see which one moves the answer most
    ├── algebra_rules.py              # structurally classifies WHICH technique (linear/quadratic/
    │                              #   root/inverse-function/etc.) isolates a target, since
    │                              #   sp.solve() doesn't expose its own internal step trace
    ├── dependency_graph.py           # three-column known/equation/unknown diagram of which
    │                              #   variables feed into which equations, plus solve_order():
    │                              #   the order they become determined, and replay_frames()
    ├── followup.py                   # grounded Q&A -- numeric "what if" questions get a REAL
    │                              #   SymPy recompute (LLM only classifies intent); conceptual
    │                              #   questions get an LLM answer grounded in the actual equations
    ├── paranoid.py                   # "paranoid mode" -- re-runs extraction through a SECOND,
    │                              #   independently-configured model and compares equation
    │                              #   shape + numeric answers against the primary derivation
    ├── proof.py                      # symbolic proof mode -- renders the actual sequence of
    │                              #   SymPy simplification passes that prove an equivalence,
    │                              #   not just the final True/False
    ├── timeout_utils.py              # configurable timeout wrapper (a daemon thread per call,
    │                              #   Windows-safe -- no signal.alarm) around every SymPy-heavy
    │                              #   call, so pathological input can't hang the session; at most
    │                              #   MAX_ABANDONED timed-out computations may still be running
    ├── app_logging.py                # rotating WARNING+ log file (data/app.log) -- wired in at
    │                              #   3 gateway points (chat(), extract_json(), run_with_timeout())
    │                              #   for near-complete failure coverage without touching every
    │                              #   individual try/except across the app
    ├── numerical_fallback.py         # mpmath.findroot fallback for single-equation/single-unknown
    │                              #   cases sp.solve() can't handle symbolically (e.g. x+sin(x)=5)
    │                              #   -- explicitly labeled as an approximation, never blended
    │                              #   in with exact symbolic answers
    ├── self_consistency.py           # re-runs extraction on the SAME model 2-5 times and compares
    │                              #   via similarity.py -- catches an ambiguous PROBLEM STATEMENT,
    │                              #   distinct from paranoid.py's cross-model disagreement check
    ├── notebook_export.py            # hand-built nbformat v4 JSON -- narrative as markdown cells +
    │                              #   code_export.py's runnable functions as code cells, no new
    │                              #   dependency on the nbformat package
    ├── optimization_utils.py      # calculus/Lagrange optimization solver (elimination
    │                              #   that substitutes each eliminated variable out of the
    │                              #   remaining constraints too, and that FAILS -- falling
    │                              #   back to Lagrange multipliers -- rather than ever
    │                              #   dropping a constraint it couldn't use; imports
    │                              #   verifier._known_substitutions
    │                              #   at module level -- safe because verifier only
    │                              #   imports back from here inside a function body)
    ├── verifier.py               # structural + numeric + dimensional + inequality +
    │                             #   ODE/recurrence (substitute-and-check) + optimization
    │                             #   (gradient=0 + classification) + independent
    │                             #   cross-check verification
    ├── solver.py                  # SymPy step trace per kind + LLM narration
    ├── scenarios.py                # alternative real-world context generator
    ├── plotter.py                   # 2D line / 3D surface / feasible-region Plotly figures,
    │                                 #   plus add_camera_rotation() (an auto-orbit wrapper for
    │                                 #   any 3D scene) and five animated views (frames +
    │                                 #   play/pause, the same pattern ui/pde.py's time-evolution
    │                                 #   animation established): ODE phase portraits, recurrence
    │                                 #   cobweb diagrams, Monte Carlo convergence, optimization
    │                                 #   descent paths, and kinematics motion diagrams
    ├── motion_diagram.py              # detects a SUVAT-style 1D kinematics setup among a
    │                                 #   solved problem's variables (by each variable's own
    │                                 #   `meaning` text, NOT problem_domain -- an LLM's free-text
    │                                 #   domain label isn't reliable on its own) and, when
    │                                 #   resolvable, builds the x(t)/v(t) trajectory
    │                                 #   plotter.build_motion_diagram() animates
    ├── plot_params.py                # shared "solve for the target, else plot the residual"
    │                                 #   parameter handling for plotter.py AND plot_snapshot.py
    │                                 #   (the target's own slider value must not be substituted
    │                                 #   before solving; a missing residual value is a clear
    │                                 #   ValueError, not a garbage figure)
    ├── plot_snapshot.py              # matplotlib static re-renders of the above, for
    │                                 #   the "include this plot in the report" export feature --
    │                                 #   plus animated GIF exports (matplotlib.animation +
    │                                 #   PillowWriter, no ffmpeg/kaleido/Chrome needed) for the
    │                                 #   rotating 3D surface, the motion diagram, and cobweb
    │                                 #   diagrams, so those can go in a report too, not just
    │                                 #   live in the browser
    ├── templates.py                   # named, savable/loadable presets of a mode's INPUT
    │                                 #   fields (SQLite-backed, like history.py)
    ├── command_palette.py             # fuzzy search over the app's navigable targets; its entries and
    │                                 #   MODE_LABELS are DERIVED from the mode declarations (mode_registry.py)
    ├── mode_spec.py                   # ModeSpec: the declaration of one mode (label, keywords, page, order)
    ├── mode_registry.py               # discovers modules/modes/*.py and plugins/*.py; a broken file is skipped and reported
    ├── paths.py                       # where data/ and plugins/ live: the project folder from a checkout, a per-user folder when pip-installed (MATH_REP_HOME overrides)
    ├── modes/                         # one tiny declaration file per built-in mode: add a mode by adding a file
    ├── palette.py                     # colour-blind-safe palette, contrast / colour-difference tools, chart descriptions
    ├── db_migrations.py               # lightweight, dependency-free schema-migration
    │                                 #   framework: a numbered, idempotent migration list
    │                                 #   applied to every SQLite-backed module (history,
    │                                 #   templates, settings_profiles, chains) at startup
    ├── research_journal.py            # stitches a chosen set of history entries into ONE
    │                                 #   running Markdown document
    ├── workspace.py                  # cross-problem variable memory (session_state); binds workspace / earlier-problem values
    │                                 #   into a follow-up's model (bind_workspace_values, bind_earlier_values, "N instead of M")
    ├── project_bundle.py             # export/import of history, chains and workspace as ONE portable JSON file
    ├── settings_profiles.py          # named presets for the Advanced-settings knobs
    ├── step_explainer.py             # "explain just this step" drill-down
    ├── named_formulas.py             # recognises well-known named formulas in a derived equation
    ├── dimensional_analysis.py       # dimension-only mode: candidate exponent combinations
    ├── adversarial_testing.py        # QA generator of nasty variants of a model's own inputs
    ├── history.py                     # SQLite-backed solved-problem history (names: rename()/display_title()/picker_label() with a timestamp; stars: `pinned`, migration 005, exempt from pruning; delete_with_undo()/restore(); filter, day sections, status_line()) (and, inside each
    │                                 #   record's JSON, the saved exploration view)
    ├── progress.py                    # the optional progress hook long computations call at their
    │                                 #   checkpoints (and chunk_bounds / scaled helpers)
    ├── plot_selection.py              # reads a click on a plot: which bar, grid point or graph node
    ├── view_state.py                  # WHICH widget settings form a problem's saved view, and how to
    │                                 #   capture and sanitise them (pure; takes any mapping)
    ├── solve_compare.py               # compare two solves: answers, inputs, equations (equivalence
    │                                 #   decided by SymPy), verification; what-if snapshots
    ├── compare_plots.py               # the two charts on the Compare page
    ├── share_text.py                  # copy-ready LaTeX and plain-text summaries
    ├── report_content.py              # a solved problem as ordered SECTIONS of a few kinds of BLOCK
    │                                 #   (the one model every export renders from), plus the presets
    ├── exporter.py                    # Markdown and PDF renderers over those sections (+ batch exports)
    ├── report_html.py                 # the self-contained interactive HTML report (SVG equations, live plots)
    ├── report_tex.py                  # LaTeX document (and a zip when it has figures)
    ├── report_office.py               # Word (.docx) and PowerPoint (.pptx, one slide per step)
    ├── report_export.py               # one entry point for every format; expected file name/mime
    ├── provenance.py                  # model, settings and versions a problem was solved with
    ├── session_extras.py              # follow-ups, tutor guesses and Monte Carlo runs -> report extras
    ├── answer_copy.py                 # one answer as plain text / with units / LaTeX / Python
    ├── quantum_common.py              # CheckList / QuantumCheck, and the safe expression parser
    ├── quantum_1d.py                  # 1D Schrödinger eigenstates: potential library, 3-grid convergence study
    ├── quantum_dynamics.py            # wavepackets (split-step, Crank–Nicolson), transfer-matrix scattering
    ├── quantum_operators.py           # operator algebra, evaluator, identities, uncertainty, BCH
    ├── quantum_qubits.py              # gates, Bloch sphere, Lindblad noise, purity, fidelity
    ├── quantum_perturbation.py        # exact Rayleigh–Schrödinger corrections and their comparison with exact
    ├── quantum_plots.py               # the Plotly figures for all of the above
    ├── gr_metrics.py                  # GRMetric, presets, guarded user-metric parser, GR_TIMEOUT
    ├── gr_curvature.py                # rational-trig simplifier, Riemann..Weyl, invariants, field equations, singularities
    ├── gr_potential.py                # V_eff, horizons/photon sphere/ISCO, Kerr closed forms, exact Schwarzschild precession & deflection
    ├── gr_geodesics.py                # geodesic integrator, conserved-quantity monitors (incl. Carter), orbit analysis
    ├── gr_transforms.py               # explicit/implicit coordinate changes with invariant-preservation checks
    ├── gr_cones.py                    # light cones, null curves, Penrose diagrams (Minkowski, Schwarzschild)
    ├── gr_waves.py                    # linearised gravity, TT plane waves, test masses, quadrupole formula, Peters inspiral
    ├── gr_plots.py                    # the Plotly figures for all of the above
    ├── gpu.py                         # optional CuPy backend: detection, auto/on/off, size thresholds, CPU fallback
    ├── router.py                      # "Ask anything": weighted signals -> (mode, confidence, reason, prefill); optional LLM tie-break;
    │                                  #   suggest_mode(): the same router, a lower bar (0.5), for the word-problem page's banner
    ├── proof_card.py                  # trust verdict, equation audit, step badges, bundle replay (cli.py replay), report replay manifest (hash, encode, extract, verify)
    ├── discover.py                    # equation discovery: derivatives, library, STLSQ, BIC threshold, bootstrap, simulation check
    ├── discover_plots.py              # Plotly figures for it
    ├── showcase.py                    # Schwarzschild ray tracer (GPU-capable), orbits, Flamm surface, Ising critical movie
    ├── showcase_plots.py              # Plotly figures for it
    ├── chemistry.py                   # formulas, balancing (null space + recount), stoichiometry, exact pH / titration, kinetics, Arrhenius
    ├── chemistry_plots.py             # titration / distribution / kinetics / Arrhenius / stoichiometry figures
    ├── waves.py                       # Fraunhofer diffraction by FFT (1-D, 2-D), leapfrog ripple tank, exact-retarded-time Doppler; each checked against a closed form
    ├── waves_plots.py                 # diffraction / aperture / ripple / Doppler figures
    ├── dynamics.py                    # N-body (leapfrog, Yoshida, RK4, Euler), order study, double pendulum (SymPy-derived), Lorenz, batched Lyapunov ensembles, flip map
    ├── dynamics_plots.py              # orbits, conservation, order, pendulum, Lorenz, Lyapunov, divergence, flip-map figures
    ├── circuits.py                    # RLC transients + Bode (symbolic transfer functions), plants, PID, Routh, margins, tuning rules, root locus
    ├── circuits_plots.py              # transient / Bode / step / loop-Bode / root-locus / pole-zero figures
    ├── report_theme.py                # lab report / homework / one-page themes: order, headings, compaction
    ├── answer_card.py                 # the shareable 1200 x 630 answer card (problem, answer, verdict, proof id)
    ├── practice.py                    # spaced-repetition practice on fresh verified variants; mastery per concept; data/practice.db
    ├── next_steps.py                  # "What next?": suggestions from a result's state, destinations from the mode registry
    ├── problem_sets.py                # verified problem-set generator + answer parsing + grading with mistake diagnosis
    ├── problem_library.py             # starter solved problems so the generator needs no history or model
    ├── mcmc.py                        # affine-invariant ensemble sampler, convergence + model-adequacy diagnostics
    ├── mcmc_plots.py                  # corner / trace / predictive figures
    ├── recall.py                      # 'Have I solved this?': wording + meaning (cached embeddings) + equation shape
    ├── health.py                      # first-run health check: every check isolated, each failure with a fix
    ├── sm_common.py                   # StatMechError, the seed convention, autocorrelation time, jackknife
    ├── sm_partition.py                # Z, F, U, S, C from spectra with self-checks; ideal gas and the Gibbs paradox
    ├── sm_lattice.py                  # Metropolis Ising/Potts/XY, Binder crossings, FSS, exact 4x4 and transfer-matrix references
    ├── sm_meanfield.py                # mean field, Bethe, exact 1D and Onsager 2D Ising
    ├── sm_distributions.py            # MB / FD / BE, chemical-potential solvers, BEC, classical-limit checks
    ├── sm_stochastic.py               # Langevin (EM, BAOAB), MSD, Einstein relation, Green-Kubo, Fokker-Planck (SG + CN)
    ├── sm_randommatrix.py             # GOE/GUE/Poisson/Wishart, semicircle, unfolded spacings, Wigner surmise
    ├── sm_plots.py                    # the Plotly figures for all of the above
    ├── cc_common.py                   # CrossCuttingError, DriftReport (secular vs bounded), guarded parsing
    ├── cc_conservation.py             # invariant finder, drift monitors, leapfrog/Yoshida/midpoint/RK4, adapters for IVP/wavepacket/geodesic
    ├── cc_convergence.py              # refinement studies, observed order, Richardson, GCI; ODE/Hamiltonian/Poisson/wavepacket/SDE adapters
    ├── cc_hamiltonian.py              # Euler-Lagrange, Legendre, Hamilton, Noether search, phase portraits, Poincare sections
    ├── cc_nondim.py                   # automatic non-dimensionalisation with Buckingham pi and numerical equivalence
    ├── cc_limits.py                   # limiting-case and large-N checks on top of series_asymptotics
    ├── cc_crossval.py                 # closed form vs independent numerical route (integral, derivative, roots, ODE, sum, limit, eigenvalues)
    ├── cc_notebook.py                 # reproducible .ipynb / .py exports that verify themselves on re-run
    ├── cc_plots.py                    # the Plotly figures for all of the above
    └── exporter.py                     # Markdown + PDF (matplotlib mathtext) export
```

## Coverage: equation kinds

Every relation the extraction step produces is tagged with a `kind`:
`"equation"`, `"inequality"`, or `"ode"`. This tag drives three separate
code paths, not just a display label:

- **Parsing** (`equation_engine.py`): equations parse via `sp.Eq`;
  inequalities parse as a raw SymPy `Relational` (rejecting anything that
  isn't a genuine comparison); ODEs parse with the unknown function bound
  to `sp.Function(name)` instead of `sp.Symbol(name)`, so `Derivative(y(t), t)`
  parses correctly.
- **Verification** (`verifier.py`): equations get numeric-balance +
  dimensional checks; inequalities get a "does the constraint actually
  hold" check once all symbols are known; ODEs get `sp.checkodesol` --
  an exact symbolic check that the solution satisfies the original
  differential equation, not a numeric approximation.
- **Solving** (`solver.py`): equations solve via `sp.solve` (whole system
  at once, so coupled targets resolve correctly); inequalities solve via
  `sp.reduce_inequalities` to produce a solution set; ODEs solve via
  `sp.dsolve`, first for the general solution (shown as its own step),
  then with initial conditions applied for the particular solution.

`target_kind(model, name)` (in `equation_engine.py`) determines which path
a given `solve_for` target actually takes, based on which kind of relation
defines it -- this is what lets `compute_steps()` and `verify()` dispatch
correctly even when a single problem mixes kinds (e.g. an equation and a
constraint together).

## Design notes

Decisions and operational details that don't belong in the README.

**Verification and solving**
- **Dimensional checking uses a fresh placeholder per symbol**
  (`units_checker.make_dimension_placeholder`). Substituting the same unit object
  for two different symbols that share a unit makes SymPy treat them as
  interchangeable, so `a - b` (both lengths) collapses to `0` and is reported
  dimensionless. A `Piecewise` is checked branch by branch, because SymPy's own
  dimension machinery mishandles it whole. The dimension of `d^n f / dx^n` is
  `dim(f) / dim(x)^n`.
- **Optimisation never drops an equality constraint.** Each is used to eliminate a
  variable (and is then substituted out of every other constraint), found
  redundant, or -- if SymPy can't isolate a variable, or it pins the last free one
  -- the whole problem falls back to Lagrange multipliers. An unsolvable Lagrange
  system is an error, never an answer that ignores the constraint.
- **A matrix view is shown only for a genuine system**, i.e. one that can't be
  solved one unknown at a time (`matrix_utils._is_sequentially_solvable`). The
  "show me another way" toggle bypasses that heuristic with `force=True`.
- **The numerical fallback is surfaced in the step trace only.** It isn't threaded
  into the independent cross-check or the confidence report, which stay scoped to
  exact symbolic answers.
- **Numeric answers are computed once and reused.** Monte Carlo, parameter sweeps,
  interval arithmetic and error propagation solve the system symbolically once and
  evaluate the closed form vectorised. An earlier per-sample version hit
  `sp.nsimplify`'s slow path on arbitrary floats (100 samples took 14 s).
- **`ode_utils.py` is shared by `solver.py` and `verifier.py`** to avoid a circular
  import between them. Coupled ODEs are grouped by shared function names and
  solved together with `dsolve_system`.
- **Vector variables carry no `known_value`**; only their components do.

**Plots and exports**
- **`plot_snapshot.py` (matplotlib) is deliberately separate from `plotter.py`
  (Plotly)**, so a change to the live figures can't break exported documents.
  `plot_params.py` is the one shared piece (solve for the target, else plot the
  residual), so a live plot and its snapshot always agree.
- **No `kaleido`.** Its current releases need a separately installed Chrome, which
  conflicts with a "pip install and go" app. PDF equations use matplotlib
  mathtext, so no system LaTeX either. Byte validity is not correct rendering, so
  exports are inspected by eye.
- **Animations** use Plotly frames with a Play/Pause button and slider, with a
  matplotlib `PillowWriter` GIF as the export. Axis ranges and colour scales are
  fixed up front so nothing rescales mid-animation.

**Operations**
- **Timeouts** (`timeout_utils.py`) use a daemon thread per call, not
  `signal.alarm` (absent on Windows) and not a shared pool. Python can't kill a
  thread, so a timed-out computation keeps running; that is bounded by
  `MAX_ABANDONED` (8), after which calls are refused with `ComputationBusyError`.
  A shared pool of four used to fill up after four hangs and report even `1 + 1`
  as timed out. Call sites degrade according to importance: the primary solve
  reports a visible failure, while secondary features (uncertainty, alternate
  method, constraint elimination) quietly become "unavailable".
- **SQLite** (`history.py` and three siblings): WAL journal, `synchronous=NORMAL`,
  a 5 s `busy_timeout`, and history pruned to `MAX_HISTORY_RECORDS` (100).
  `db_util.ClosingConnection` makes `with _connect() as conn:` commit *and* close
  (the plain context manager only commits, which leaks a connection and warns on
  Python 3.13+). Numbered, idempotent migrations (`db_migrations.py`) run at
  startup.
- **Uploads** are capped at 500 MB twice: `server.maxUploadSize` in
  `.streamlit/config.toml`, and `ui/common.check_upload_size()` for a clearer
  message. `.gitignore` carries a narrow exception so that one secret-free file is
  tracked.
- **Logging** (`app_logging.py`): a rotating WARNING-and-above log (5 MB x 3),
  wired into three gateways that nearly every failure passes through:
  `LMStudioClient.chat()`, `extract_json()` and `run_with_timeout()`. The handler
  is guarded so Streamlit's script reruns don't add duplicates.
- **Dependencies are pinned** to the versions the suite has run against, because
  an open-ended range can pull in a breaking release unseen. To upgrade, bump one
  line and let CI run on both platforms.
- **Reruns reuse work** (`ui/cache.py`). Streamlit re-executes the script on every
  widget change, and building one 60-frame Plotly figure takes a second or more.
  `cached(key, parts, compute)` returns the previous result unless `parts` changed.
  Inputs are fingerprinted by content (array bytes and shape, expression structure,
  dataclass fields), never identity or `repr`, and anything unhashable recomputes:
  slower, never stale. Cached figures are shared, so they are never modified.

- **Both themes are measured, not eyeballed** (`.streamlit/config.toml` `[theme.light]` / `[theme.dark]`, `ui/theme.py`, `scripts/dark_mode_gallery.py` + `scripts/dark_mode_contrast_scan.py`). The themes are
  Streamlit's own: with both sections defined Streamlit offers Light / Dark / Use system setting in its menu and paints every surface itself, in every state. The sidebar's 🌙 toggle (`ui/theme.render_theme_toggle`) writes Streamlit's `stActiveTheme-<path>-v2` localStorage key and reloads, since the frontend reads that key only at load (verified in the 1.62 bundle: no storage listener, no server-side way to force light or dark). The previous design (an in-app checkbox that
  injected a CSS override over the light theme) could only repaint what Streamlit had already drawn light, so popover triggers, inputs, open expander headers and the Share dialog stayed white, each
  needing dark text limited to the state in which it really was light; that layer (about 150 lines) is deleted, along with `dark_mode_css()` and the `dark_mode` session key (`ui.a11y.is_dark` reads
  `st.context.theme.type`, which Streamlit documents as possibly stale for one run after a theme change). What remains in `ui/theme.py` is (1) theme-neutral rules (borders in `rgba(128,128,128,x)`, the
  subtitle at 74 % opacity of the text colour) and (2) `LIGHT_ONLY_RULES`, the contrast fixes measured on the light theme (per-token `filter: brightness()` on code/JSON, green success text and deltas, red error
  text, 60 %-opacity hints, the chat avatar icon), each scoped to `:root:not([data-mrs-theme="dark"])`. Nothing in Streamlit's DOM or CSS says which theme is showing (checked: no `--st-*` variables, no
  root attribute), so `PAGE_HELPER_HTML` (the 1 px frame that also binds Ctrl/Cmd+K) reads the app's background colour once a second and sets the attribute; before it has run, or if it fails, the
  page counts as light, which is the safe side for the default. `base` is not a valid key inside `[theme.light]`/`[theme.dark]` in 1.62 (config.py rejects it); `client.toolbarMode = "viewer"` hides
  Deploy and the developer items but keeps the menu, whereas `"minimal"` removes the theme switch. The scan computes WCAG contrast for every visible text node in each state in headless Chromium
  (applying `filter: brightness()`, with Playwright's `color_scheme` choosing the theme) and fails below 4.5 : 1; it is a dev tool, so CI checks the config, the scoping and the colour arithmetic instead.

- **Thinking models** (`modules/llm_thinking.py`, `LMStudioClient.chat`). The failure was an empty answer field with 6-7k characters in `reasoning_content`; more `max_tokens` made it worse (a loop never ends). The ladder in `chat()`:
  plain call with the no-thinking hint, streamed and cut off at `reasoning_budget_tokens` of reasoning (`collect_stream` closes the stream, which stops generation); then, for `json_mode` calls only, one call with
  `response_format` json_schema (a generic object-or-array schema: call sites differ in shape); the JSON is read from the reasoning text when the answer field is empty (`recover_json`: the LAST object with at least two keys,
  because drafts precede the final one; safe because the pipeline re-verifies whatever the model wrote). Options the server rejects (400/422) are dropped for the life of the client. Per LM Studio's tracker the per-request
  switch is not honoured for some Qwen releases and a schema is applied to the reasoning stream (so the JSON may arrive in `reasoning_content`), which is why the ladder does not depend on either working.
  `.meta["attempts"]` feeds the failure explanation (`modules/llm_diagnosis.py`).

- **Results layout** (`ui/layout.py`, `ui/results/__init__.py`, `ui/results/steps.py`). `render_results` is layout only: a "Contents panel" toggle, then `st.columns([5, 1.25])` with the sections in the main column
  (`_render_sections`, unchanged order) and the rail in a keyed container (`results_rail`) created FIRST and filled LAST: each section calls `anchor(key, label)`, which records it in `session_state` and emits an
  `<div id="sec-key" class="mrs-anchor">`, so the rail lists exactly what this problem produced (a link per anchor; Streamlit renders `[x](#id)` as a plain `<a href="#id">`, which the browser scrolls to).
  CSS: anchors have zero height and a `scroll-margin-top` under the fixed header; the COLUMN holding the rail is `position: sticky; align-self: flex-start` with its own scroll (sticky on the rail itself did nothing: an element only sticks within its parent's box, and the rail's parent was exactly as tall as the rail) and is `display: none` under 1100 px (with its toggle). Per target,
  `render_step_by_step` puts the steps and the answer in a bordered container, then `gap()`, an anchor, a "Go further" header and four tabs; the five tools use `panel()` (a bordered card with a bold title) in place
  of the expanders they used to be, because inside a tab there is nothing to collapse. Confirmed in a browser: jump links land under the fixed header and the rail hides in a narrow window; stickiness needed the column fix above (to be confirmed).

- **Mode navigation and History are separate sidebar modules** (`ui/mode_nav.py`, `ui/history_panel.py`). The mode list is buttons that set `session_state["app_mode"]` from an `on_click` callback, in sections from
  `ModeSpec.group` (`REGISTRY.grouped()`); because no widget owns that key any more it can be written at any point of a run. History's delete is a callback that stores a full-row snapshot in the session
  (`history.delete_with_undo`) for the Undo bar; `history.restore` re-inserts it under the old id. Starring is a `pinned` column (migration 005); pruning keeps every starred row and counts only the others toward the cap.

- **The sidebar is drawn before the page, so anything the page saves needs one more run to show up** (`ui/word_problem.py`). A Streamlit script runs top to bottom: the History list
  was built from the database at the start of the run, then the solve saved a new row, so the list was one entry behind until the next interaction. After a *successful* save the page
  calls `st.rerun()` once; what the first run showed that the second would lose (the "Solved" status box and its stage list, the "Saved to history" toast) is parked in
  `session_state["_after_solve"]` and shown once by the next run, which keeps the page looking the same. A failed save does not rerun (nothing new to show; the warning stays). Renaming
  works the same way in reverse: the rename form is drawn under its entry from `_renaming_history` and `st.rerun()` redraws the list.

- **Failures are explained, and one never takes the others with it** (`llm_diagnosis.py`, `optional_deps.py`, `ui/safe.py`, `ui/diagnosis.py`).
  *Explained:* `LMStudioClient.chat()` returns the reply as an `LLMText` (a `str` that also carries `.meta`: model, finish reason, tokens used against the limit, whether
  the model put text in a separate reasoning field) and raises a classified `LLMOutputError` (`kind` = empty / no_json / truncated / unclosed_thinking / bad_json /
  schema, plus `diagnostics`). `diagnose_exception()` ranks the causes by rules over those facts (a reply that stopped at the token limit points at *Max response
  tokens* before anything else; zero tokens generated points at the context window; a refusal, a clarifying question and a prose answer are told apart), says when the
  facts do not settle it, and also covers a dropped connection, a timeout, a context-length error, a symbolic timeout and an unreadable equation; `diagnose_verification()`
  explains a derivation that never verified from WHICH checks failed. The pipeline tags each exception with the stage it came from. A reasoning model's `<think>` block is
  stripped before the JSON is looked for (its braces used to be mistaken for the answer). *Isolated:* the derivation is the valuable part, so stages after it (the step trace,
  scenarios) become warnings on `PipelineResult` rather than exceptions, the result is put on screen before history is saved, every results panel runs under `run_panel`,
  and each Share tab is its own failure domain. *Optional packages:* python-docx, python-pptx and fpdf2 are imported inside the functions that build their format (a
  module-level default such as `color=_INK` would capture the placeholder: resolve at call time), `report_export.format_availability()` says which formats can be built, and
  the dialog disables one format with the install command instead of failing. `tests/test_requirements_in_sync.py` fails if the code imports a package no requirements
  file declares, if `requirements.txt` holds a package nothing imports, or if the registry and the requirements disagree.

- **Isolated panels** (`ui/fragments.py`). The heavy analysis panels (the per-target
  Monte Carlo / error / bounds / goal-seek / sensitivity expanders, the N-dimensional
  sweep, the all-targets Monte Carlo, the interactive plots, and the four time views)
  are `st.fragment`s: moving a widget inside one reruns only that panel. This was
  first judged not worth it, because a fragment reruns alone and so cannot update the
  rest of the page. That is still true, and is handled rather than avoided: three
  rules, stated in the module, keep it correct. (1) A fragment may only write into a
  container it creates, so each `with tab:` lives at the call site and the decorated
  function draws into whatever container it is called in. (2) Anything that must
  change another panel goes through `ui/actions.py`: the click's callback queues the
  values, a fragment-scoped click then asks for a full rerun (`st.rerun()`), and
  `apply_pending_updates()` writes them at the top of app.py, before any widget
  exists, which is the only time Streamlit lets code set a widget. The "include in
  report" buttons already did `st.rerun()` for the same reason. (3) A fragment never
  writes to the sidebar. `isolated` also autosaves the saved view afterwards, since a
  fragment rerun never reaches the end of the results page. **What the tests can and
  cannot show:** `AppTest` never performs a fragment-scoped rerun (every interaction
  reruns the whole script), so which panels are isolated is pinned structurally
  (`ISOLATED`), and everything else about them is tested by running them for real;
  the speed-up itself needs a browser to observe.
- **Click-to-act plots** (`ui/plot_select.py`, `modules/plot_selection.py`). Selecting
  a point reruns the page with the selection in `st.session_state[key]`; the page then
  offers actions for it (a clicked tornado bar -> sweep it, add it to the N-D sweep, or
  give it a Monte Carlo uncertainty; a clicked heatmap grid point -> load its values
  into the Variables panel or open it in Compare; a clicked dependency-graph node ->
  that node's steps, shown under the graph and marked in the step list). A click is
  identified by what it IS on the figure (a bar's label, a grid point's x and y, a
  node's coordinates), not by trace or point index, which shift whenever a figure
  gains a trace. Plotly cannot select heatmap cells, so the grid points are drawn as
  small visible markers over the heatmap, and those are what is clicked. The page
  cannot scroll itself, so "jump to that step" shows the steps in place instead.
  Selectable figures are built fresh each run, never taken from `ui/cache.py`.
- **Live status and Stop** (`ui/progress.py`, `modules/progress.py`). Streamlit has no
  cancel API; clicking any widget during a run requests a rerun, and Streamlit abandons
  the running script at its next `st.*` call. So a long computation takes an optional
  `progress` hook and calls it at checkpoints *between chunks of work* (Monte Carlo
  evaluates in chunks of 2,500 after drawing all samples at once, so a seed gives the
  same numbers with or without a hook; the finite-difference PDE solver checkpoints
  before its refined solve). Each checkpoint updates the status block, and is where a
  Stop takes effect. A single numpy/SymPy call cannot be interrupted, and a timeout
  wrapper's worker thread has no Streamlit context, so the 2D heat solver (one
  indivisible stepping call) gets stages but no Stop button. An aborted run leaves
  nothing on screen, so `tracked_run` raises a flag that only a finished or failed run
  clears; a flag found at the next run is reported as "stopped before it finished". A
  finished result is stored only on completion, so Stop never discards an earlier one,
  and a stopped batch keeps the problems that finished.
- **Saved views** (`modules/view_state.py`, `ui/view_state.py`). Reopening a problem
  restores how it was explored: sample counts and seeds, sweep setup, plot axes and
  sliders, time-view settings. It is a whitelist of key patterns, never all of
  `session_state`; only scalars and short lists are kept (a `data_editor`'s value is
  edits against one particular table, so those tables are rebuilt from the remembered
  selections instead). The view is stored in the history record's existing JSON payload
  (no schema change; an older record simply has none) and travels in project bundles.
  Widget keys are built from symbol and target names, which different problems share,
  so opening or solving a problem first clears the previous problem's keys: a setting
  from one problem no longer leaks into the next. A test checks that every widget key
  in `ui/results/` is either covered or deliberately excluded.
- **Share dialog** (`ui/share.py`). The old inline Export section and the "send to
  chain" expander are one dialog. A dialog reruns only itself, so generating the PDF
  must not call `st.rerun()` (that would close it). Nothing is built until it opens,
  which also stops the full Markdown report being rebuilt on every rerun.
  `AppTest` closes a dialog on any interaction, so the dialog's tab bodies are tested
  directly and only the opening of the dialog goes through the app.
- **Themes, the appendix and the answer card** (`report_theme.py`, `answer_card.py`, `proof_card.py`). A preset says which sections go in; a *theme* says how
  the report reads (title, order, headings, captions, compaction) and only reorders, renames or trims what already exists, so it can never add a claim. The
  appendix's replay manifest is `{content, sha256(content), environment}` where the content is the problem, the model's raw JSON and what each check said; it is
  base64 between marker lines (not JSON in a code fence) because it has to survive a PDF's text layer and Word's paragraphs, and extraction ignores everything outside
  the base64 alphabet. Replay recomputes the hash first (an edit is reported as tampering, not as a failed check), then runs `replay_record`. The independent
  re-solve asks the language model, so it is recorded but not replayed, and the replay says so. The answer card's verdict comes from the same `trust_summary` the
  app shows, or from the lab's own `CheckList`, and is carried by a symbol and words as well as a colour.
- **The simulation labs share one honesty rule: a result is only shown with the checks that were run on it, and each check compares the method with something
  it did not use.** FFT diffraction against the closed form *and* against quantities measured from the FFT alone; the ripple tank against the scheme's own
  dispersion relation (so grid dispersion is not mistaken for physics); Doppler arrival times from the exact retarded-time quadratic; integrators against an
  8th-order reference and conservation laws; Lyapunov exponents against exact identities; RLC against the circuit's own energy ledger; loops against Routh,
  an explicit feedback simulation and the final value theorem. A check that cannot be evaluated is a *note*, not a failure; a chaotic problem that a fixed
  step cannot follow is allowed to fail. Ensembles are one batched RK4 over an (M, n) array so the same code runs on NumPy or CuPy (`gpu.py` thresholds).
- **One content model, many formats** (`modules/report_content.py`). Markdown and PDF
  each used to walk the model by hand, so every new section (or fix) had to be made
  twice, and a third and fourth format would have made it four times. A solved problem
  is now built ONCE into ordered `Section`s of a few `Block` kinds (paragraph, equation,
  bullets, table, status list, key-value list, image, live figure) and each format is
  only a renderer: Markdown and PDF (`exporter.py`), HTML, LaTeX, Word and PowerPoint.
  Choosing sections therefore means the same thing everywhere, and `build_markdown` /
  `build_pdf_bytes` keep their signatures. A section with nothing in it is left out
  whether or not it was asked for. The sections are: problem, results, derived
  equations, variables, matrix, vectors, other units, confidence, domain, verification,
  steps, sensitivity and uncertainty, plots, scenarios, follow-ups, tutor practice and
  reproducibility; the presets are Full audit, Student handout, Peer review and Quick
  summary.
- **The HTML report** (`modules/report_html.py`) is one file with nothing external.
  Equations are inline SVG from matplotlib's mathtext with glyphs as paths (no font,
  no JavaScript, and a root `fill="currentColor"` so they follow dark mode; they were
  invisible in dark mode before that was checked in a browser). Plots are live Plotly
  figures: marked plots (when the plot had a figure at the time), a tornado chart per
  target and a histogram per Monte Carlo run. Live plots need the Plotly library
  embedded, about 5 MB, once; a report with no live plots has no script library at all.
  All text is HTML-escaped and the figure JSON cannot close its `<script>`.
- **LaTeX** is `report_tex.py`: plain pdflatex with amsmath only, prose escaped, an
  unparsed equation set as text rather than math (raw text is not valid math and would
  stop the compile). A single .tex cannot carry pictures, so a report with marked plots
  is a zip of `report.tex` and `figures/`. **Word and PowerPoint** (`report_office.py`)
  typeset equations to images, since LaTeX-to-Office-Math is its own project. The deck
  gives each worked step its own slide (description as the title, the equation large,
  the explanation in the speaker notes) and lets tables and text flow onto "(cont.)"
  slides rather than overflow.
- **One-click, cached downloads** (`ui/exports.py`). Each format button is a deferred
  `st.download_button`: the file is built when it is clicked, so there is no
  "generate, then download" step and opening the dialog costs nothing. Streamlit runs
  that callable on its own thread with no script context, so it closes over plain
  data and the cache is the module's own (a lock-protected LRU bounded by entries and
  bytes), keyed by the content fingerprint of everything the file was built from plus
  the format, the sections and the current minute (every export is stamped with when
  it was made). Content that cannot be fingerprinted is rebuilt each time.
- **Provenance** (`modules/provenance.py`) is captured when a problem is SOLVED and stored
  with its history record, so an export next month reports what actually produced the
  result. A problem saved before this has no record, and the report says exactly that
  and labels the current settings as current. It states that the extraction is sampled
  from a language model and not guaranteed to repeat, rather than implying determinism.
  `config.APP_VERSION` did not exist before; it is bumped by hand.
- **Follow-ups, tutor guesses and Monte Carlo inputs** are now part of a problem.
  Follow-ups and the tutor transcript are saved with the history record (inside its
  JSON payload, like the saved view, under a fixed set of keys) and travel in project
  bundles; a Monte Carlo result now records its uncertain inputs. This also fixed an
  existing bug: the follow-up list was never cleared, so one problem's questions
  appeared under the next one.
- **Cross-cutting tools** (`modules/cc_*.py`, `ui/lab.py`, plus a hook in `ui/results/solutions.py`). These are the checks that every other
  field benefits from, built so each verifies itself against something it shares no code with.
  - *Secular vs bounded.* A number for "energy drift" is nearly meaningless without its behaviour: symplectic integrators wobble in a bounded
    band forever, RK methods leak steadily. `cc_common.drift_report` cuts a run into four segments and calls the drift secular only if the
    segment means move monotonically by more than three times the oscillation inside a segment; fewer than ~1.25 periods cannot be classified (tests
    use long runs, and a quantity that should be 0 passes `scale=1` because "relative to zero" is meaningless).
  - *Invariants by null space.* `find_invariants` evaluates d(basis)/dt along the vector field at random points and takes the SVD null space of the
    resulting matrix; coefficients are rationalised, gradient-independent ones kept (Q² of a conserved Q adds nothing), and each is verified exactly
    with SymPy. A numeric null space works for any basis (sin, 1/r, ln), where a symbolic coefficient match would not.
  - *The ODE page hook.* `IVPSetup` gained optional `rhs_exprs`, `state_funcs` and `t_symbol` (defaults None, so every existing construction still works);
    `monitor_ivp` uses them to run the invariant search on the system just solved and an independent DOP853 integration to measure drift.
  - *Observed order without an answer.* `convergence_study` computes p from ln(d_k/d_{k+1})/ln r with d_k the difference of successive levels, so a
    study needs no exact solution; levels at the rounding floor are excluded (an order fitted through round-off is meaningless). The tests check every
    adapter against its method's theoretical order.
  - *Noether by linear algebra.* The condition Σ(∂L/∂q ξ + ∂L/∂q̇ ξ̇) = dΛ/dt must hold identically; for ξ = Aq + b + βt and Λ = λ·q + μt it is linear in
    the unknown constants, so a null space finds rotations, translations, boosts and the uniform-gravity charge together.
  - *Non-dimensionalisation as linear algebra.* Scales are monomials in the parameters; the exponent equations (dimension constraints plus "these
    coefficients become equal") are linear, so every balance set is solved exactly and the one leaving the fewest independent groups wins. Symbols are
    declared positive for that algebra, and the numerical equivalence check solves with real counterparts, because a derivative can be negative.
  - *Notebooks that cannot lie.* `make_record` execs the SAME code cells the notebook contains to obtain the recorded numbers; the tests execute every
    exported notebook, and tamper with a recorded value to prove the check can fail.
- **Matrix workbench** (`modules/matrix_*.py`, `ui/matrix*.py`). The principle is the same as the other labs -- no result without evidence --
  but there are ~50 operations, so the evidence is built into the framework rather than repeated per operation.
  - *One result type, one renderer.* Every operation is a function `(A, B, params) -> OpResult` registered with `@operation`; `OpResult` carries the
    equations (the operation written with its matrices), the working, the checks, notes and the named outputs. The page, the tests and the hand-offs all read
    the same object, so adding an operation is one function and it shows up with its working, checks, pictures and exports. The catalogue test requires
    every registered operation to have a sample input whose checks all pass.
  - *Checks are evaluated, and independent of the code they check.* `check_equal` first tries to PROVE two matrices equal (the difference simplifies to the zero
    matrix, under a time limit) and otherwise compares numerically at a generic parameter point, reporting the largest difference. The row-reduction trace is compared
    with SymPy's `rref()`; products, inverses, eigenvectors and functions with NumPy/SciPy; a solution by substitution; a differential-equation solution by
    substitution AND by an independent DOP853 integration.
  - *Exact where it is short, numeric where it is not, and it says which.* Decimals typed into a cell are read as exact fractions (0.1 is 1/10), so a typed matrix
    is not silently a floating-point one. Eigenvalues are written out exactly unless the characteristic polynomial has an irreducible factor of degree 3 or more
    (a casus-irreducibilis cubic produced a page of complex radicals and an unbounded `simplify`): then the exact polynomial is kept and the roots are numeric.
  - *Nothing can freeze the page.* Individual exact steps have short limits and fall back to numeric ones; symbolic elimination has a wall-clock limit (a fully
    symbolic 8 × 8 reduction ran for minutes before it had one); and `run_operation` wraps the whole operation in a ceiling. A timed-out thread cannot be
    killed, so the real fix is not to start unbounded work -- hence the degree test and the elimination limit rather than the ceiling alone.
  - *3D means 3-way.* A rank-3 array has no determinant, inverse or eigenvalues, so none are offered; the page says so. The array is stored as depth slices
    (each an ordinary matrix); unfoldings use the Kolda-Bader convention (verified in the tests against hand-indexed entries), mode products use
    (T x_n U)_(n) = U T_(n), and CP-ALS is validated by recovering a known rank-one array exactly.
  - *Safe expression and cell input.* Cells go through the quantum modules' safe parser; `A*B - 2*C^T` is parsed to a syntax tree and walked by hand (names,
    numbers, `+ - * / ^ @` and a whitelist of functions). `^` is mapped to `**` BEFORE parsing: Python's `^` is XOR, which binds looser than `*` and `+` and reads
    `A^-1*b` as `A^(-1*b)` (a regression test pins this). Library text fields (an angle, a list of points) use the same parser, never `sympify`: the first version
    passed the angle to `sympify`, which evaluates code, and a test that fed it `__import__` found it.
  - *Streamlit state.* Cell widgets carry a per-matrix version in their key; anything that changes a matrix from outside the grid (library, paste, upload, "use result",
    a hand-off, a template) bumps the version so fresh widgets read the new content, because a widget's value cannot be set after it is drawn. The store keeps entries
    outside the shown size, so shrinking and regrowing a matrix restores them. The per-matrix widgets (Rows, Columns, cells, paste box) pass `persist_state="session"`: choosing another matrix stops drawing them, and without it the browser redraws them at
    their defaults (1 × 1, blank) and the next run saves those over the matrix (`tests/test_matrix_ui.py` guards it; AppTest cannot see this one). Brackets are CSS on a keyed container using `currentColor`, so they follow the theme.
  - *Hand-offs are real or absent.* A button is offered only when the destination has an input that accepts the data (`tensor_coords` / `metric_i_j`, the circuits
    `ck_p_den`, `fit_csv_paste`, the discovery paste), found through the mode registry; a missing mode drops its button. The reverse direction (solver -> workbench)
    is one JSON payload applied before the page's widgets exist.
- **Optics and Quantum information** (`modules/optics_*.py`, `modules/qinfo_*.py`, `ui/optics.py`, `ui/qinfo.py`). Same principle (no result without evidence), built on the
  matrix workbench: system matrices, Jones/Mueller matrices, stack matrices, density matrices, Choi matrices and Liouvillians are all matrices, and every one opens in the
  workbench for eigen-decomposition, SVD or powers; a Hermitian workbench matrix opens in Quantum information as a density matrix or Hamiltonian.
  - *A check must not be a restatement.* For a thin film R + T + A = 1 is how A is DEFINED, so for a lossless stack the meaningful tests are A = 0, det M = 1 and the same T through
    the reversed stack; a single interface is compared with the Fresnel formulas (textbook formulas, no matrices), the quarter-wave coating and Bragg mirror with their closed forms.
    The ABCD determinant is compared with the product of the index ratios the elements declare, and rays are traced by the refraction/lens laws, not by the matrix.
  - *Conventions are part of the specification.* Polarization signs depend on the time convention and the handedness definition; the page states them and the tests pin them (S3 > 0 is
    right-circular, a quarter-wave plate with horizontal fast axis makes 45° light left-circular). The thin-film matrix uses −i off-diagonal terms for exp[i(kz − ωt)] with n = n' + iκ: the
    first version used Macleod's +i (which belongs to n − iκ) and gave NEGATIVE absorption for lossy layers while every lossless test still passed, which is why the absorbing cases are tested.
  - *Mueller matrices are validated, not trusted.* Cloude's coherency-matrix positivity separates a physical device from any 4 × 4 real matrix. A retarder must act on the Poincare sphere as a
    rotation by its retardance about (cos 2θ, sin 2θ, 0).
  - *Dynamics have two independent solvers.* The Liouvillian (column stacking, vec(AXB) = (Bᵀ ⊗ A) vec X) is solved by a matrix exponential and compared with a direct ODE integration that never builds
    it; closed forms (T₁, T₂, thermal population, the Rabi steady state, ⟨n⟩(t), two uncoupled qubits factorising) are used only where they apply and the page says when one is skipped. A channel
    is checked through its Choi matrix, and the qubit amplitude-damping channel equals the Lindblad evolution for the matching time.
  - *Exact where short, bounded where not.* Entanglement measures are tested against closed forms (Bell, GHZ, W, the Werner family: C = (3p − 1)/2, N = (3p − 1)/4, CHSH = 2√2 p). Limits are
    stated: states up to 4 qubits, dynamics up to dimension 24 (a 576 × 576 Liouvillian), paraxial optics, coherent planar thin films.
  - *A bug this work found in the matrix workbench:* the paste parser stripped trailing parentheses with `str.strip("[]()")`, so `[[1, sqrt(2)], [3, 4]]` failed; fixed with a regression test.
- **Band structure and topology** (`modules/band_*.py`, `ui/band.py`). The tests that exist are the ones that can fail.
  - *An invariant that is an integer by construction is not evidence of anything.* The Fukui–Hatsugai–Suzuki sum of principal-branch plaquette fluxes is exactly an integer multiple of 2π whenever no flux reaches π, so "C is an
    integer" would pass for a wrong Hamiltonian; the page says so and tests what can disagree: an eigenvector-free solid-angle route, refinement of the grid, the closed-form phase boundaries (where the gap must actually close) and the
    edge-state count of a real-space ribbon.
  - *The model is tested against an independent assembly.* Bloch H(k) is built from the bond list by phases; the real-space ring or torus is built from the same list by index arithmetic. Their spectra agree to 1e-12 only if the
    phase convention is right (a k shifted by 3 % of a zone fails the same comparison, tested).
  - *Symmetry names must mean what they say.* The first version reported "chiral symmetry" when the spectrum was symmetric about zero; the Rice–Mele chain has that spectrum without a chiral symmetry. Chiral symmetry is now an operator test
    (a sublattice matrix anticommuting with H(k)); the symmetric spectrum is reported separately.
  - *Edge-state counts need the Fermi level off the exact middle.* The two edges of a Qi–Wu–Zhang ribbon cross zero energy at the same k, so a sorted-eigenvalue counter sees no change; the level is placed 12 % of the gap above the middle, the ribbon is
    widened to several decay lengths, and below 1.5 % of the bandwidth the test is skipped, visibly.
  - *Kronig–Penney has three independent routes* and an index-free comparison: plane-wave energies are matched to the nearest root of f(E) = cos ka (a band-index comparison breaks when gaps close or bands merge); an attractive delta comb has a band below
    zero, so the search starts at −½(1.3λ)².
- **Special relativity and scattering** (`modules/rel_*.py`, `ui/special_relativity.py`). Events are built (CM frame, then boosted) and then examined, so a wrong boost shows up as broken conservation; the Thomas-Wigner angle comes from a polar decomposition and is compared with its closed form; the partial-wave sum, ∫|f|² and the optical theorem are three routes to one cross section.
- **Thermodynamics** (`modules/thermo_*.py`, `ui/thermo.py`). Cycle work, heat and entropy come from quadrature along each path and are then compared with the laws (an adiabat's heat must vanish, the loop's area must equal the work, ∮dQ/T must close); the Gibbs paradox is tested through the 1/N! in the Sackur-Tetrode entropy derived from the free energy.
- **Research tools** (`modules/rs_*.py`, `ui/research.py`). Each tool is tested against something with a known answer, and so are the tests: simulation-based calibration must reject a deliberately over-confident posterior; the claim checker's error rates are measured by simulation; the unit parser is compared with the older one (sympy's internal mass base is the gram); credible-interval coverage is compared with what the app's prior implies in closed form, not with a nominal 95%.
- **Fluids** (`modules/fl_*.py`, `ui/fluids.py`). Every exact flow is tested by substitution and by an independent numerical solve; the cylinder's lift and drag come from the integrated surface pressure and are compared with Blasius's theorem; the separation value is found with β as an unknown of the boundary-value problem, because the attached branch cannot be continued through it.
- **Analytical mechanics** (`modules/mech_*.py`, `ui/mech.py`). Built on `cc_hamiltonian` rather than beside it: the new code takes a MechanicalSystem and adds checks that need the numerical path.
  - *A conserved quantity is tested on the path that was integrated,* never only symbolically (`evaluate_along`); the same initial state is integrated from Euler–Lagrange and from Hamilton's equations.
  - *The principle of stationary action is measured.* The first variation of S is a central difference with an O(ε²) error, so it is Richardson-extrapolated; the comparison path is the true path plus a finite bump, NOT the straight line between the end points
    (the first version used the straight line, and for a free particle the straight line IS the solution, so the "not a solution" check failed correctly and exposed the weak control). The second variation changes sign after a conjugate point; a test asserts that.
  - *Space-frame conservation uses the orientation.* Euler's equations alone conserve |L| and T in the body frame, which does not prove angular momentum is conserved in space; the orientation is integrated with the angular velocity and R I ω must be a constant vector.
  - *Exact degeneracies hide from sorted counters,* so the one place a sorted comparison is used (edge states) is documented, and the rigid-body stability uses a measured growth rate against the linear theory instead.
  - *A canonical transformation is judged twice* — symbolic brackets and the numeric symplectic Jacobian — and the page reports whether they agree; the dynamics check compares through the single-valued inverse map, because angles wrap.
  - *Limits are stated:* autonomous trajectories, 4 symbolic degrees of freedom, one constraint at a time.
- **Electromagnetism and fields** (`modules/em_*.py`, `ui/em*.py`). The same principle as the optics and quantum-information modes (no result without evidence), applied to a field theory,
  where the evidence is mostly an *identity the construction did not use*.
  - *Gauss, Ampère and the field equations are tested on the numbers.* The flux of E through a closed surface is integrated by quadrature and refined until it stops changing (a charge too close
    to the surface is reported as "not converged" rather than passed); ∇·B, ∇×B and ∇×E come from central differences of the summed field; Ampère's law uses a circle chosen to clear the wires and an
    enclosed current counted from the wires' geometry, never from the field. An open current path cannot satisfy ∇×B = μ0 J, so those checks are skipped for it and the skip is visible.
  - *Two representations check each other.* A polyline uses the exact straight-segment field; a curve uses Gauss–Legendre on r(t); a loop has an elliptic-integral closed form valid off the axis. The 2-D
    solver is compared with a sine transform of the same operator (rounding agreement) and with the continuous spectral solution (O(h²)), and for Laplace with an exact series.
  - *Discrete conservation laws, derived and then verified.* The leapfrog FDTD conserves U = Σ[εE_nE_(n+1)/2 + μH²/2] up to the work of the source and the heat, exactly (summation by parts, derived in the
    module docstring). The first version of the energy used E_n² + H_(n−1/2)H_(n+1/2) at integer steps with the loss term in the wrong time-level, and the identity failed at 1e-2; the derivation fixed it and the test
    now asserts 1e-10. Open boundaries do not have the identity, so for them the page says so and relies on the Fresnel / skin-depth / current-sheet experiments instead.
  - *The far field is measured, not assumed.* The radiated power is computed from the exact Liénard–Wiechert Poynting flux (retarded time by bisection; the first version of the transmittance used the wrong power of the
    impedance, n₁/n₂ instead of n₂/n₁, and was caught by R + T ≠ 1). Larmor / Liénard are the comparison, at two radii.
  - *Symbolic zero tests need a scale.* A residual that is "zero to 40 digits" must be compared with the size of the pieces it cancels, not with itself: the first version divided by the size of the result, which for a
    source-free dipole is rounding noise, and reported a failure. Each residual carries its natural scale (the individual derivatives).
  - *Limits are stated*: 2-D box solver with staircase boundaries, a 1-D FDTD, prescribed-path radiation, idealised sources.
- **Statistical mechanics** (`modules/sm_*.py`, `ui/statmech.py`). Same principle: each tool returns a `CheckList`, each check
  pairs the computation with an exact or independently computed result.
  - *Seeds.* `sm_common.resolve_seed` is the one place the project's convention lives: `seed=None` means "draw a fresh
    concrete seed", never "unseeded", and the seed used is stored in the result. A temperature scan spawns one generator per
    temperature from a `SeedSequence`, so a point does not depend on the order or number of the others.
  - *Honest errors.* A Metropolis series is correlated, so the plain standard error is too small by √(2τ). `mean_with_error`
    uses Sokal's automatic windowing for τ_int; χ', C and U₄ are jackknife estimates over blocks longer than τ. The tests include a
    coverage test (the 1σ interval should contain the truth ~68% of the time for AR(1) data, not ~30%).
  - *Exact references.* 4×4 Ising is enumerated (65 536 states, all observables at any T, h). The Potts/Ising torus uses a column
    transfer matrix, itself checked against the enumeration at q = 2 (J_Potts = 2 J_Ising), then used at q = 3, 4. Onsager's free
    energy is a 1D quadrature after doing the inner integral analytically; its derivative must equal the closed-form energy.
  - *Fast vs reference.* `sm_distributions` solves for μ with integral representations (milliseconds) and uses the polylogarithm
    only as the independent check: the earlier version used mpmath inside the root finder and made every page rerun take 25 s.
    Pages re-execute every tab on each interaction, so anything slow on landing is cached (`lru_cache`) or lives behind a button.
  - *Fokker–Planck.* Scharfetter–Gummel fluxes make the Boltzmann distribution an exact null vector of the DISCRETE generator
    (tested to 1e-9), and zero-flux ends make probability conservation exact; Rannacher starter steps remove Crank–Nicolson ringing
    from a narrow initial pulse. The Langevin-vs-PDE comparison first checks that the reflecting walls are not felt, because the
    walkers are unbounded: a too-narrow domain is reported, not silently compared.
  - *Bugs the checks caught while building it* (kept as regression tests): a Landau free-energy sign error (the minimum was at the
    wrong place), a diffusion estimator that applied the ballistic correction the wrong way round (3% low, visible only by comparing
    with the exact MSD over several seeds), a Gibbs-entropy sum that underflowed (`p/g = 0`), an overflowing Bose integrand, and a
    quenched XY lattice that froze vortices in (physical, so the test starts the cold run ordered).
- **General relativity** (`modules/gr_*.py`, `ui/relativity.py`). Same principle as the quantum tools: every
  result carries the `CheckList` that was run on it, and every check pairs the method with something it shares no
  code with.
  - *The simplifier is the engine.* `tensor_calculus.py` calls `sp.simplify` on each component, which is fine for a
    sphere and hopeless for Kerr. `gr_curvature.simplify_expr` replaces sin/cos (and sinh/cosh) of a coordinate by
    two fresh symbols, cancels to one rational function, and applies s² + c² = 1 (or c² − s² = 1) as a polynomial
    *remainder*. That is a canonical form for the rational-trigonometric expressions GR metrics are made of, so
    "is this exactly zero?" has an answer rather than "simplify() did not manage it", and a full Kerr curvature
    tensor takes ~10 s. Where the canonical form does not close, zero tests fall back to sample points and the
    result says so (`numeric_decisions`). The two curvature engines are cross-checked in the tests.
  - *Identities as built-in tests.* Every curvature computation also evaluates identities true for any metric: ∇g = 0,
    the Riemann symmetries, first Bianchi, the contracted second Bianchi ∇ₐGᵃ_b = 0 (the strongest single check
    of Γ and R), traceless Weyl, and K = C² + 4Ric²/(n−2) − 2R²/((n−1)(n−2)) between four quantities computed
    by separate contractions.
  - *Chain-rule derivatives.* The curvature engine takes a `partial(expr, i)` hook, so components expressed in
    another chart's variables (Kruskal–Szekeres, whose inverse needs Lambert W) get their curvature from
    d'_a = (J⁻¹)^m_a d_m with no inversion; the result is compared with the original invariants and with the tensor
    law R' = JᵀRJ. SymPy is first asked to invert the map, with a short time limit, and the preset list switches
    that off where it is known to fail.
  - *Geodesics* are integrated in chunks (the progress hook and Stop act between chunks) from lambdified
    Christoffel symbols, and the integrator is checked against mathematics it shares no code with: the periapsis
    advance 4K(m)/√(2M(u_c − u_a)) − 2π and the light-deflection integral (evaluated after the substitution
    u = u₀ − w², which removes the endpoint singularity). Conserved quantities are found automatically (a Killing
    vector is a coordinate the metric does not depend on) plus the two that are not visible that way: total L² in
    a spherical metric and the Carter constant in Kerr. A deliberately loose tolerance is tested to be *caught*.
  - *Singularities.* Candidate loci are zeros of denominators of g, g⁻¹, Γ and the invariants (solved in plain real
    symbols, since SymPy says r = 0 has no solution when r is declared positive, and restricted to each
    coordinate's range); each is then approached numerically in mpmath. Diverging invariant ⇒ curvature singularity;
    finite invariants with misbehaving components ⇒ coordinate artefact. Sums of squares (the Kerr Σ) are
    solved term by term, which is what finds the ring.
  - *Hash-seed hazards found here.* `sp.factor` and `Matrix.inv` can raise `TypeError` on symbolic exponents
    (`t**(2p)`), but only for some hash seeds; factoring is cosmetic and inversion has a pivot-free fallback
    (`invert_metric`).
  - *Waves.* The linearised Ricci tensor is validated against d/dε of the full nonlinear Ricci of η + εh; a TT wave
    is a solution exactly when ω = k and the check fails otherwise; free particles in TT gauge are shown not to
    move using the geodesic integrator on the exact TT metric; the quadrupole result is the symbolic derivative
    chain compared with the closed forms. Scope: lowest (quadrupole) order, no post-Newtonian corrections.
  - *Timeouts.* `GR_TIMEOUT` (default 120 s, env `GR_TIMEOUT_SECONDS`) replaces the 10 s default, which a Kerr
    tensor would exceed; each stage is bounded separately.
- **Quantum mechanics** (`modules/quantum_*.py`, `ui/quantum.py`). The principle is that a
  result is shown with the checks that were *run on it* (`CheckList`: label, verdict and the numbers
  behind it), never with an implied "verified". Each tool pairs its method with something it does not
  share code with: the eigensolver with the analytic spectrum and a measured three-grid convergence order;
  the two time-evolution methods with each other and with the exact stationary-scattering solution; the
  Bloch-vector noise equations with the density-matrix Lindblad superoperator; the perturbation
  coefficients with exact diagonalisation (by the measured error slope) and, for the oscillator, with the
  real-space solver; the BCH series with `logm(expm(X) expm(Y))`. Every such check has a test that
  deliberately breaks the thing it checks and asserts the check fails.
  - *Typed expressions* (potentials, operator expressions) are walked as a syntax tree and refused unless
    they are numbers, whitelisted names and functions, and arithmetic; only then does SymPy see them. The
    operator evaluator is its own small tree-walker over SymPy matrices and never calls `eval`.
  - *Scattering.* Across each flat piece (ψ, ψ') is multiplied by the exact propagation matrix, and matching
    to incident, reflected and transmitted plane waves gives T and R with T + R = 1 (checked against the
    textbook closed forms to 1e-12). A packet is a superposition, so what the simulation is compared with is
    the *average* of T(E(k)) over its momentum distribution, not T at the central energy. The comparison is
    to the barrier as the GRID represents it (a barrier of width 1 is a whole number of cells), since
    the nominal width is not what was simulated. It is also refused unless the run is long enough for the
    packet to have crossed: a run that stops while the packet is still approaching has no probability near
    the barrier either, and that must not read as "settled".
  - *Time steps.* Split-step Fourier is unitary, so the norm is conserved at any step, but its kinetic
    factor rotates the grid's highest-momentum component by ħk²Δt/2m per step, and a sharp-edged potential
    puts a little probability there. Energy drift is ~1e-6 when the half-step phase is at most about 3 rad and
    order 1 at ~10, so `recommended_steps` keeps it at 3 and the energy check reports the drift. The two
    methods are not expected to agree exactly: finite differences carry dispersion error ω(1 − k²Δx²/12), and
    the cross-check's allowance is 2% plus the phase error that predicts.
  - *Noise.* During a gate the Lindblad equation is linear in the Bloch vector (dr/dt = M r + b), so
    propagation is one 4×4 matrix exponential per segment: there is no time-step error at any noise rate.
    Amplitude damping is non-unital and can raise the purity of a mixed state, so the check is
    "purity never exceeds 1", not "never increases".
  - *Truncation.* The oscillator's operators are infinite matrices cut off at a dimension. The cut-off
    breaks [a, a†] = 1 in the last diagonal entry (it comes out 1 − d there); a failure confined to the last
    rows and columns is flagged as a truncation artefact and shown, not hidden and not called a failure.
  - *Perturbation.* Corrections are exact (SymPy rationals and radicals). A degenerate level gets the
    eigenvalues of V in its subspace at first order and no second order (not computed). The slope check
    is one-sided: a wrong coefficient leaves a lower-order error and a slope BELOW k + 1, whereas a slope
    above it means the next coefficient vanishes by symmetry. The anharmonic series is asymptotic and the
    page says so.
  - *Limits.* 1D only; one qubit; operators up to 8 × 8; the Schrödinger solver's Coulomb case converges
    more slowly than second order on a uniform grid, which is reported rather than extrapolated away.
- **Compare** (`modules/solve_compare.py`, `ui/compare.py`). Two solves from the
  screen, history or a what-if (known inputs changed, re-solved by SymPy). A what-if is
  verified with the deterministic checks only and says so; the independent LLM re-solve
  is not repeated. Equations are paired as identical, equivalent (SymPy decides,
  under the usual timeout), changed or one-sided.

## Working notes (tools and gotchas)

Things learned the hard way while polishing the UI; each is backed by a test or a script so it cannot quietly come back.

- **Verification tools** (dev only: `pip install playwright && playwright install chromium`, in `requirements-dev.txt`). `scripts/dark_mode_gallery.py` renders nearly every Streamlit component, a Share-style dialog and
  the multi-panel charts; `scripts/dark_mode_contrast_scan.py` measures text contrast on it (`--light`, `--dialog`, `--width 800`); `scripts/chart_text_overlap_scan.py` finds overlapping chart text (`--width 800`).
  Without a browser, `MRS_AUDIT_FIGURES=1 pytest tests/test_*plots*.py` checks the pixel arithmetic of every multi-panel figure the tests build (`modules/layout_audit.py`).
- **Restart the gallery before scanning.** A Streamlit server keeps the modules it imported, so one left running measures the OLD stylesheet without saying so. The gallery prints `build <fingerprint>`
  (`ui/build_stamp.py`, taken at import) and both scans compare it with the files on disk, exiting 2 with "restart the gallery" if they differ (`tests/test_build_stamp.py`).
- **Theme rules must be state-aware.** A popover trigger or an expander header is white at rest but dark-tinted on hover, focus and while open, so a blanket text colour fixes one state and breaks another.
  The themes are now Streamlit's own (it paints every state itself), and the few app rules left are scoped to the light theme; whenever a rule touches a component, run the contrast scan, which covers rest, each tab,
  open dropdowns and popovers, hover, and keyboard focus, in both themes.
- **Chart text colour is set in Python.** Streamlit applies its light-theme ink over a Plotly template, so `palette.plotly_theme` sets `layout.font.color` explicitly (`tests/test_chart_font_colour.py`).
- **`st.rerun()` drops toasts.** Park the message with `ui.actions.flash(text, icon)` (shown at the start of the next run) instead of calling `st.toast` before a rerun; `tests/test_toast_rerun.py` fails on a
  function that does both (two reviewed exceptions are listed there).
- **CI** runs Python 3.12 and 3.14 on Ubuntu and Windows, requires `mypy modules/ ui/ app.py cli.py config.py api_server.py` to be clean (with the pinned numpy: a newer numpy raises four unrelated typing errors) and
  requires every text `open()` / `read_text()` / `write_text()` to name its encoding (`tests/test_repo_hygiene.py`). Use `Path.as_posix()` in anything compared across Windows and Linux.
- **Packaging.** `python scripts/package_zip.py [out.zip]` builds the delivery zip and leaves out `data/` (the person's own `*.db` history, chains, templates), caches, virtual environments and logs
  (`tests/test_package_zip.py`).
