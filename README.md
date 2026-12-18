# Math Representation System

Turns a plain-language problem (typed or photographed) into verified symbolic
equations, a step-by-step solution, and suggestions for where else the same
math applies -- running entirely on your machine via LM Studio + SymPy.

## 1. Install LM Studio and a model

1. Download LM Studio: https://lmstudio.ai (Windows/Mac/Linux)
2. In LM Studio, download a reasoning-capable model (e.g. Qwen2.5-14B-Instruct,
   Llama-3.1-8B-Instruct -- anything decent at instruction following).
3. Optional but recommended: also download a **vision** model
   (e.g. Qwen2-VL-7B-Instruct) if you want to solve problems from photos
   without a separate OCR install.
4. Go to the **Developer** tab in LM Studio, load your model, and click
   **Start Server**. Note the port (default `1234`).

## 2. Install this app

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Run `pip install` in the **same activated environment you start `streamlit` from**. `requirements.txt` is everything the app uses, pinned to the versions the test
suite runs against. Three other files are optional: `requirements-api.txt` (adds FastAPI and uvicorn for the REST API: `uvicorn api_server:app`),
`requirements-dev.txt` (pytest, mypy and friends, for running the tests), `requirements-gpu.txt` (CuPy for GPU acceleration, see below), `requirements-jax.txt` (optional JAX for jitted models and autodiff in the research tools).
If a package is missing the app still starts: only the feature that needs it is switched off, with the exact `pip install` command shown (for example, Word export
without `python-docx`), and the **🩺 Health check** mode lists everything that is missing or at a different version.

If you want image-OCR as a fallback for non-vision models, also install the
Tesseract binary:
- macOS: `brew install tesseract`
- Ubuntu/Debian: `sudo apt install tesseract-ocr`
- Windows: https://github.com/UB-Mannheim/tesseract/wiki

## 3. Point the app at your LM Studio models

Edit `config.py`, or set environment variables before launching:

```bash
export LM_REASONING_MODEL="qwen2.5-14b-instruct"   # must match the model ID shown in LM Studio
export LM_VISION_MODEL="qwen2-vl-7b-instruct"
export LM_STUDIO_BASE_URL="http://localhost:1234/v1"   # change if you used a different port
export LM_MAX_TOKENS=2048                               # longest reply the model may write
export LM_THINKING_MODE=auto                            # auto | hints | leave: how to treat "thinking" models (see Troubleshooting)
export LM_REASONING_BUDGET=1500                         # tokens a thinking model may reason, with no answer started, before the reply is stopped (0 = no limit)
export COMPUTATION_TIMEOUT_SECONDS=10                   # how long one symbolic computation may run
```

## 4. Run

```bash
streamlit run app.py
```

Opens at `http://localhost:8501` in your browser. Everything (LLM inference,
math, plotting) runs locally -- nothing leaves your machine.

### When something goes wrong

A failure is explained, not just reported, and one failing part never hides the rest.

- **"The model sent back an empty reply" / "answered in words instead of the structured format" / "JSON is malformed".** The page shows what the model said, the likely
  causes ranked with the specific fix for each, and the facts they rest on (finish reason, tokens generated against the limit, prompt size, model, temperature). The
  commonest cause with a "thinking" model is a reply that spent its whole budget reasoning. Raising **Max response tokens** does not help (it only lets the model think for longer);
  the app already asks for no thinking, stops a runaway reasoning stream, retries under a JSON schema and reads the answer out of the reasoning text (Advanced settings → *Thinking models*).
  The reliable fix is to **turn thinking off when you load the model in LM Studio** ("Enable Thinking"), or to load a non-thinking (instruct) model. An empty reply after almost no tokens usually means the prompt does not fit the model's context window: reload the model in
  LM Studio with a context length of at least 4096.
- **"This derivation did not pass its checks".** The equations were extracted but a check still fails after the retries; the panel says which checks and what that usually means.
- **"`<something>` could not be shown".** One panel failed and the rest of the page is intact. The notice says why, names the package to install if one is missing, and
  keeps the traceback in an expander (and in `data/app.log`).
- **`No module named 'docx'` (or `pptx`, `fpdf`, `pypdf`, `openpyxl`).** Run `pip install -r requirements.txt` in the environment the app runs from, then restart. Until then
  the solve and every other feature work; only that export format is greyed out.
- **"Lost contact with LM Studio" / "took too long" / "model not loaded" / "context length".** Each has its own explanation and fix; the first thing to check is that the
  LM Studio server is started and the model shows as loaded.

## How it works

The LLM translates and narrates; SymPy does and checks the math. The full design
is in [ARCHITECTURE.md](ARCHITECTURE.md).

1. **Extraction.** The reasoning model turns the problem text (or a photo) into
   JSON, validated against a pydantic schema: variables, relations, and an
   optional objective. Each relation is an **equation** (`Piecewise` allowed),
   **inequality**, **ODE** or **recurrence**, and each kind is parsed, verified
   and solved differently.
2. **Verification.** SymPy checks every relation independently, and each check
   reports how close it came to its tolerance (*essentially exact* vs
   *borderline*), not just pass/fail:
   - equations balance numerically; inequalities hold for the given numbers;
   - ODE and recurrence solutions satisfy the original equation (coupled
     systems are solved together);
   - optimisation results have zero gradient and the right min/max/saddle
     classification, plus a feasibility check against inequality constraints
     (full KKT analysis is out of scope, and the app says so);
   - every relation passes a physical-unit consistency check;
   - for algebraic equations, a second, independent LLM call re-solves the
     problem from scratch. If it disagrees with SymPy by more than about 2%, the
     derivation is retried (up to `max_verification_retries`) with the
     discrepancy fed back to the model.
3. **Solution steps.** SymPy computes the steps (substitute, isolate, simplify;
   `dsolve` plus initial conditions; `rsolve`; calculus or Lagrange multipliers),
   and the LLM only narrates them. If `sp.solve` finds no closed form, a clearly
   labelled numerical fallback is used instead.
4. **Scenarios.** A separate, low-stakes LLM call suggests other real-world
   contexts with the same mathematical structure.

Solved problems are saved to a local SQLite history and can be exported as
Markdown, PDF, Python, or a Jupyter notebook.

### What else it does

**Solving and checking**
- **Matrix systems** (`matrix_utils.py`): a genuine linear system is also shown
  as `A x = b`, with its determinant, eigenvalues, and a rank-based verdict
  (unique, infinitely many, or inconsistent), and opens in the **Matrix workbench**
  (below) with one click.
- **Vectors** (`vector_utils.py`): variables can be vectors, used through `dot`,
  `cross`, `magnitude`, `unit`, `angle_between`, `distance` and `Point`.
- **Numerical fallback** (`numerical_fallback.py`): approximate roots for
  equations with no closed form, labelled as approximations. One equation, one
  unknown.
- **Physical-validity filtering** (`physical_validity.py`): a variable can declare
  a domain (`nonnegative`, `positive`, ...), and non-physical roots are discarded
  with a visible step. Opt-in.
- **Domain of validity** (`domain_utils.py`): finds where a formula is undefined
  (denominators, even roots, logs, `asin`/`acos`) and fails verification if the
  given values hit one.
- **Advisory checks**: physical plausibility (`plausibility.py`) and
  significant-figure discipline (`sig_figs.py`) flag results worth a second look.
  They never fail verification.
- **Confidence report**: all individual checks aggregated into a category-grouped
  score, capped below 0.5 as soon as any check fails outright.
- **Paranoid mode** (`paranoid.py`): re-runs extraction through a second model
  (`secondary_reasoning_model`) and compares the two derivations. Off by default.
- **Self-consistency** (`self_consistency.py`): re-extracts with the same model
  2-5 times, comparing equation shapes and the numeric answers. Disagreement
  usually means the problem statement is ambiguous.
- **Other aids**: unit-conversion sweep (`unit_conversion.py`), algebra-technique
  tagging, a "show me another way" method (back-substitution, Cramer's rule),
  named-formula recognition, and Python/Jupyter code export.

**Uncertainty and sensitivity**
- **Sensitivity / tornado** (`sensitivity.py`), first-order **error propagation**
  (`uncertainty.py`, `error_propagation.py`), **Monte Carlo** (`monte_carlo.py`,
  seeded and reproducible), **interval arithmetic** (`interval_arithmetic.py`,
  guaranteed bounds), and **goal seek** (`goal_seek.py`, the inverse solve).
- **Bulk analysis**: N-dimensional parameter sweeps (`parameter_sweep.py`) and
  Monte Carlo across every target at once. These solve symbolically once and
  evaluate vectorised.

**Modes** (chosen in the sidebar; `Ctrl/Cmd+K` is a command palette)
- **Word problem solver**, **Quick start** (example gallery), and **Batch solver**
  (pasted or PDF problem sets; results as Markdown, PDF, CSV or Excel).
- **Curve fitting** (`curve_fitting.py`, `statistical_inference.py`): linear,
  polynomial, exponential, power, logarithmic and custom linear-in-parameters
  models, with R², RMSE, residuals, confidence intervals and hypothesis tests.
- **Check equivalence** (`equivalence.py`, `proof.py`): symbolic equivalence with
  sampled evidence when inconclusive, and the actual simplification passes as a
  proof.
- **Problem chains** (`chains.py`): named, persistent sequences where one step's
  output feeds the next and everything downstream re-solves, like spreadsheet
  cells. Includes sweeps across a chain.
- **Geometry**, **PDE solver** (heat, wave, Laplace, first-order), **Tensor
  calculus**, **Transforms & series** (Laplace, Fourier, Taylor, Laurent,
  asymptotic, Fourier series), **Dimensional analysis** (Buckingham-Pi-style
  exploration from units alone), **Extraction diff**, **Compare solves**
  (`solve_compare.py`: two solves, or a what-if of one with some inputs changed, lined
  up on answers, inputs, equations and verification; no LLM call), **Quantum
  mechanics** (below), **General relativity** (below), **Statistical mechanics** (below), **Numerics & verification lab** (below), and **Research journal**.

**Plots and animations**
- Interactive 2D line, 3D surface, contour, feasible-region, ODE, recurrence and
  curve-fit plots, with log axes. Plot target selectors solve the equation for the
  chosen variable.
- Time-resolved views, each with Play/Pause and a GIF or PNG export:

  | View | Shows |
  |---|---|
  | Closed form vs numerical integration | the ODE solution and an independent integration over time, with relative error against the verifier's tolerance |
  | Phase-portrait flow, time-linked view | points flowing along the direction field with trails; one time cursor driving the series and the phase plane |
  | Uncertainty fan | median and percentile bands from sampled parameters or initial values, plus a guaranteed interval-arithmetic envelope |
  | Parameter morph | the whole solution family as one parameter varies, with visible turning points counted |
  | Bifurcation diagram, cobweb | long-run values of a one-parameter map (no closed form needed) |
  | PDE evolution | the profile u(x, t) beside a heatmap of the whole evolution |
  | Series convergence | Taylor and Fourier partial sums added term by term |
  | Solve-order replay | the dependency graph lit up in the order quantities become determined |
  | Chain value flow | each chain step and the value it passed on |
  | Motion diagram | velocity and acceleration arrows, with a strobe trail |

  The solve-order replay shows the order implied by the *dependencies*, not a
  trace of the solver's own internal steps.

**Learning and practice**
- **Grade my work** (`grading.py`): checks a student's formula, arithmetic and
  final answer separately, from typed text or a photo, and tracks recurring
  mistake patterns. **Worksheet variants** (`worksheet.py`) generate new problem
  text, which is solved through the normal pipeline rather than trusting the LLM's
  own answer.
- **Tutor mode**, per-step **"explain just this"**, grounded **follow-up Q&A**
  (numeric what-ifs are computed by SymPy, not the LLM), **similar past problems**
  (by equation shape, not wording), and a **concept index**.

**Sessions, data and access**
- **History**, **templates**, **settings profiles** and the **variable workspace**.
  **Project bundle** export/import moves everything between machines. A solved problem appears in the sidebar's **History** the moment it is solved (the page redraws once after
  the save, so the list is never a step behind), and each entry has a **✏️ rename** button: type a name (Enter or Save; up to 80 characters; an empty name goes back to the
  problem's domain). The name is what the sidebar, the Compare / Practice / Problem-set pickers and project bundles show; it is stored in a `title` column that an existing
  `data/history.db` gains automatically the first time the app starts (your saved problems are untouched).
  The History list sits right under the mode list and is grouped by day (**Today**, **Yesterday**, weekday names, then dates). A **filter box** keeps the entries whose name, domain or problem text contain every
  word typed. **★** stars an entry: it is listed first, under "⭐ Starred", is never removed when the history reaches its 100-entry cap (starred entries do not count toward it) and travels in project bundles.
  **Delete** is immediate, but an **Undo** bar appears at the top of History and puts the entry back under its old number. While a problem is on screen a line such as
  "✅ Solved · saved to history" stays visible (the "Solved" box itself disappears on the next click).
- **Mode suggestion banner is one line.** "🧭 Looks like **🧪 Chemistry**" with **Switch**, **Keep it here** and a bell-off button ("don't suggest again"); the reason, the confidence and
  whether the mode needs LM Studio are in the tooltip. The same switch is the checkbox "Suggest another mode…" in Advanced settings (this session).
- **Every icon-only button has a tooltip** (`tests/test_button_labels.py` fails if one is added without `help=`), and every button shows a keyboard focus ring (`outline: currentColor`, so it contrasts in both themes).
- **First use of the double pendulum** shows "Deriving the equations of motion with SymPy (first use only)…" while the ~3.5 s derivation runs (it is cached afterwards).
- **Animations: Reduce motion and Animation speed** (Advanced settings; `modules/motion_prefs.py`). Speed 0.25x to 4x scales every Play button's frame duration; Reduce motion removes the Play button, so the chart shows
  one frame and the slider steps through the rest. Figures are copied, never edited, so the cache stays intact. The app's own hover transitions also stop under the operating system's "reduce motion".
- **Narrow windows.** Subplot titles too long for their panel wrap onto two lines (`layout_audit.fit_subplot_titles`, applied by `show_figure`); panel gaps that the arithmetic showed too small were widened
  (diffraction figure, 3-panel quantum / mean-field / kinetics figures, the linked time view); below 900 px the main area gives back some side padding and rows of columns wrap. At 800 px **with the sidebar open** the page is only
  about 400 px wide, which no 3-panel chart fits: collapse the sidebar (the audit passes at 700 px). Check with `MRS_AUDIT_FIGURES=1 pytest tests/test_*plots*.py` (static pixel arithmetic over every `make_subplots`
  figure the tests build, written to `figure_layout_audit.txt`) and, in a browser, `python scripts/chart_text_overlap_scan.py --width 800`.
- **Thinking models (Qwen3.x, DeepSeek-R1, ...) no longer end in "The model sent back an empty reply"** (`modules/llm_thinking.py`, `LMStudioClient.chat`; Advanced settings → *Thinking models*, *Reasoning budget*;
  `LM_THINKING_MODE`, `LM_REASONING_BUDGET`). A thinking model spends its token budget reasoning, LM Studio returns that reasoning in a separate field, and the answer field comes back empty; raising
  "Max response tokens" only lets it think for longer. In **Auto** the app (1) asks for no thinking (`chat_template_kwargs.enable_thinking=false`; LM Studio ignores it for some models, which is harmless), (2) streams the
  reply and **stops it** when the reasoning alone has used the budget (default 1500 tokens) with no answer started, (3) retries once under a JSON schema (so the output starts as JSON) and (4) uses a finished JSON
  object found in the reasoning text when the answer field is empty. Any option LM Studio rejects is dropped and not sent again. If every step fails, the explanation lists what was tried and says what to do: **turn thinking off when you
  load the model in LM Studio** (its "Enable Thinking" model setting; the reliable switch) or use a non-thinking instruct variant, and *not* raise the token limit. Ordinary models cost exactly one call, as before.
- **The results page is less cluttered** (`ui/layout.py`). Each target's main solution (steps and answer) sits in its own bordered card, with space below it; the extra tools for that answer are grouped under one
  **🔬 Go further with A** header as tabs: **🎲 Uncertainty** (Monte Carlo, analytic error propagation, guaranteed bounds), **🎚️ Sensitivity**, **🎯 Goal seek** and **🔁 Another way**. A **📑 Contents panel**
  (toggle at the top right of the results, on by default) puts a rail of jump links to each section on the right of the page; it stays in view while you scroll and is hidden automatically in windows narrower than
  about 1100 px. Streamlit has no right-hand sidebar, so the rail is a column of the page, and the links are in-page anchors.
- **Follow-up problems** ("using the acceleration ('a' in workspace) from before, how far in 10 seconds instead of 6?"; `modules/workspace.py`). The model is told the workspace values and, for a follow-up (text with "from before",
  "workspace", "instead of", "the same car", ...), a labelled EARLIER PROBLEM block with the previous problem's values. Because a model may still ignore it, the app then fills in by itself: a workspace variable named in
  quotes (replaces whatever the model wrote), one the text calls by its meaning ("the acceleration from before"), inputs the model left empty from the previous problem, and "N instead of M" (the one input equal to M becomes N,
  unless two inputs share M). Each such value says where it came from in the Variables panel and in the assumptions.
- **The mode list is grouped** under **Solve**, **Science**, **Simulation labs** and **Tools**, each a collapsible section (the one holding the current mode opens by itself). A mode's section is its
  `group=` in `modules/modes/<file>.py` (default "Tools"; a plugin may name a new section).
- **`cli.py`** runs batch solves and Monte Carlo without Streamlit. A **REST API**
  (`api_server.py`) covers `/solve`, `/fit`, `/equivalence` and
  `/dimensional-analysis`. Both talk to LM Studio the same way the app does. The REST API needs
  `pip install -r requirements-api.txt`, then `uvicorn api_server:app`.
- **Export:** one **Share / export** button opens a dialog. Choose what goes in (a
  preset -- *Full audit*, *Student handout*, *Peer review*, *Quick summary* -- or tick
  sections: problem, results, equations, steps, sensitivity and Monte Carlo, plots,
  follow-up Q&A, tutor practice, reproducibility ...) and click a format; the file is
  built on that click. Formats: **PDF**, an **interactive HTML** report (one offline
  file, live zoomable plots, click an equation to copy its LaTeX), **Word**,
  **PowerPoint** (one slide per worked step, explanations in the speaker notes),
  **LaTeX** source, and **Markdown**. Every export can carry a reproducibility
  footer (model, settings, library versions, Monte Carlo seeds). The dialog also has
  copy-ready LaTeX and plain-text summaries and "send to a chain". Plots go into a
  report through an explicit "Include this plot" button. Static images deliberately
  avoid `kaleido`, whose current releases need a separate Chrome install.
- **Numerics & verification lab** (`🧰` mode; no LLM involved). The cross-cutting tools that apply to every field. As everywhere in the
  app, results come with the checks that were run on them.
  - *Conserved quantities*: type an ODE system and the app searches for conserved quantities (polynomials, optionally with ln y terms,
    or your own basis functions), verifies each by exact differentiation (dQ/dt ≡ 0), and measures the **drift along a numerical solution**,
    classified as *bounded oscillation* or *secular drift* — the distinction that matters. It finds x²+y² for an oscillator, the
    Lotka–Volterra invariant, SIR's population sum and the two invariants of Euler's rigid body, and correctly finds nothing for a damped system.
    The same monitor runs **automatically on the ODE results page** for any autonomous coupled system, and on the wavepacket (norm,
    energy, momentum) and geodesic (energy, angular momentum, norm, Carter constant) simulations. **Symplectic integrators**
    (leapfrog, Yoshida 4th order, implicit midpoint) are compared with RK4 and RK45 on the same problem: bounded energy error against steady drift.
  - *Convergence*: automatic refinement with the **observed order** (from successive differences, so no exact answer is needed),
    Richardson extrapolation and a grid-convergence index. Ready-made studies for ODE methods (Euler 1, Heun/midpoint 2, RK4 4),
    Hamiltonian integrators, the app's finite-difference Poisson solver (against a manufactured solution), the split-step wavepacket
    solver (second order in dt) and Euler–Maruyama / Milstein strong convergence (1/2 and 1) — every method's measured order matches theory.
  - *Hamiltonian / Lagrangian*: type L(q, q̇) or H(q, p) and get the Euler–Lagrange equations, the Legendre transform, Hamilton's equations,
    and **conserved quantities from Noether's theorem**: cyclic coordinates, energy, and an automatic search over translations, rotations, Galilean
    boosts and gauge terms (it finds the angular momentum of the Kepler problem and the m·ẋ + m·g·t charge of uniform gravity). Phase
    portraits for one degree of freedom and **Poincaré sections** for two (Hénon–Heiles: regular curves at E = 1/12, chaos near 1/6).
    Self-checks include Legendre consistency, H and the Noether charges conserved along a trajectory, and symplecticity of the flow (JᵀΩJ = Ω).
  - *Nondimensionalise*: the scale-free form of an ODE or PDE (`m*x_tt + c*x_t + k*x = F*sin(w*t)`), with scales built from the parameters
    (dimension-checked), the leftover dimensionless groups named and counted against Buckingham's π bound, an exact symbolic round trip,
    and, for ODEs, a **numerical equivalence check** (the original with numbers and its dimensionless form give the same solution).
    A variable no parameter can set the scale of gets an explicit reference scale, and says so.
  - *Limits & large N*: quantum → classical (ħ → 0: Planck → Rayleigh–Jeans, equipartition, WKB tunnelling), relativistic → Newtonian
    (c → ∞), and large-N rates (Stirling 1/12N, de Moivre–Laplace N^(−1/2), harmonic numbers, the exponentially fast 1D-Ising
    thermodynamic limit), using the series/asymptotics module: the leading term must BE the classical result, the first correction must match, and
    a 50-digit numerical sequence must approach it at the rate the series predicts.
  - *Cross-validation*: integral, derivative, roots, ODE, sum, limit and eigenvalue tasks, each with its SymPy closed form and an independent
    numerical route side by side (agree / DISAGREE / numeric only / symbolic only); a twelve-case demonstration set includes one with no closed form.
  - *Reproducible notebook*: export a computation (partition function, lattice scan, Einstein relation, random matrices, geodesic precession,
    integrator comparison, convergence, nondimensionalisation, cross-validation, limit check) as a `.ipynb` or `.py` that re-runs it from its
    **parameters and seed** and then **asserts it reproduces the numbers recorded at export**; it fails loudly if they differ. Library versions are recorded.
- **Statistical mechanics** (`🔥` mode; no LLM involved; k_B = 1). Six tools; every result is shown with the checks that
  were run on it, and nearly every check compares the method with an exact result it shares no code with.
  - *Partition functions*: Z, F, U, S and C against temperature for a two-level system, harmonic oscillator, rigid
    rotor, explicit levels, or any E_n and g_n you type (infinite spectra are truncated where the sum has converged,
    and a spectrum whose partition function diverges is refused). The Gibbs entropy −kΣp ln p must equal (U−F)/T,
    U and C must equal finite-difference derivatives of ln Z, S → k ln g₀ as T → 0, the numerical sum must match the
    closed form where one exists, the rotor matches its high-T series, and the Schottky peak is located two ways.
    The ideal gas shows the Gibbs paradox: entropy is extensive only with the 1/N! factor.
  - *Lattice Monte Carlo*: Metropolis for Ising, q-state Potts and XY on an L×L lattice (checkerboard updates, vectorised),
    with a live lattice animation. Error bars carry the **integrated autocorrelation time** (Sokal windowing) and
    χ', C and the Binder cumulant are jackknife estimates; the page warns when a point has fewer than 50τ of data
    or the first and second halves disagree. A scan over temperatures and sizes gives the Binder crossing (T_c) and
    finite-size-scaling exponents (γ/ν, β/ν). Verified against the **exact** 4×4 Ising lattice (all 65 536 states: e, ⟨|m|⟩,
    χ', C, U₄ within their errors) and against an exact transfer matrix for the Potts torus (q = 3, 4).
  - *Mean field vs exact*: mean field, the Bethe approximation, exact 1D (transfer matrix) and Onsager's exact 2D solution on
    one set of axes, with the failures computed rather than asserted: T_c (4J against 2.269J), β (1/2 against 1/8), a
    specific-heat *jump* against a logarithmic divergence, no short-range order above T_c. The Onsager energy is obtained
    twice (closed form with the elliptic integral, and as d(βf)/dβ of the free-energy integral) and Bethe with z = 2 must
    reproduce the exact chain. Optional Monte Carlo overlay.
  - *Distributions*: Maxwell–Boltzmann, Fermi–Dirac, Bose–Einstein; chemical-potential solvers at fixed density; Bose–Einstein
    condensation (μ sticks at 0, condensate fraction 1 − (T/T_c)^(3/2)); the classical limit checked two ways
    (occupations → MB with deviation ∓e^(−y), second virial coefficient ±2^(−5/2)); the degenerate Fermi limit against the
    Sommerfeld expansion. The solvers use fast integral forms; the polylogarithm is the independent reference.
  - *Stochastic dynamics*: overdamped (Euler–Maruyama) and underdamped (BAOAB) Langevin in a free, harmonic, double-well or
    typed potential; MSD against its exact ballistic-to-diffusive crossover; the **Einstein relation / fluctuation–
    dissipation theorem measured** (D from a force-free ensemble, μ from the drift under a force, D/μ = kT; breaking the
    noise–friction tie makes it fail); Green–Kubo; a Fokker–Planck solver (Scharfetter–Gummel fluxes, Crank–Nicolson)
    compared with the Langevin ensemble and, for the harmonic trap, with the exact Gaussian at every time.
  - *Random matrices*: GOE, GUE, Poisson and Wishart. Eigenvalue density against Wigner's semicircle (moments are the Catalan
    numbers; the second moment is checked against its exact finite-N value) and Marchenko–Pastur; unfolded nearest-neighbour
    spacings classified against the GOE/GUE surmises and Poisson; the surmise is tested as *exact* for 2×2 matrices; the
    ratio statistic ⟨r̃⟩.
  Every stochastic result stores the **seed** that produced it (a fresh one is drawn when the seed box is empty), so any run can
  be reproduced by typing it back in.
- **General relativity** (`🌌` mode; no LLM involved; G = c = 1, signature (−,+,+,+), MTW sign convention). Six
  tools around the metric tensor, each shown with the checks that were run on it:
  - *Curvature & fields*: Christoffel symbols → Riemann → Ricci → Einstein → Weyl for a preset (Minkowski,
    Schwarzschild, Reissner–Nordström, Kerr, Schwarzschild–de Sitter, flat FRW, de Sitter, Eddington–Finkelstein)
    or any metric you type. Four invariants (R, R_abR^ab, Kretschmann, Weyl²); the field equations
    G_ab + Λg_ab = 8πT_ab checked for vacuum, a custom T_ab, or an electromagnetic field F_ab (Reissner–Nordström
    solves Einstein–Maxwell, a wrong charge does not); an effective-fluid reading that returns the Friedmann
    equations for FRW; and a *singularity classifier* that finds where metric or invariants blow up and tells a
    curvature singularity (Schwarzschild r = 0, the Kerr ring, the big bang) from a coordinate artefact (r = 2M,
    the polar axis, the Kerr horizons). Every run checks identities valid for any metric (∇g = 0, Riemann
    symmetries, the contracted Bianchi identity, traceless Weyl, K = C² + 2Ric² − R²/3). A full Kerr tensor takes
    about half a minute.
  - *Geodesics*: any metric; integrate from coordinate velocities or, for (t, r, θ, φ) metrics, from E and L.
    Energy, angular momentum, the norm, total L² (spherical symmetry) and the **Carter constant** (Kerr) are
    monitored and their drift reported. Dedicated tabs compare an integrated Schwarzschild orbit with the *exact*
    elliptic-integral periapsis advance and an integrated light ray with the *exact* deflection integral (both
    agree to ~1e-10). Animated 2D path, 3D view, Stop button.
  - *Potentials*: V_eff(r) for several L with horizons, photon sphere, ISCO and marginally bound orbit marked,
    live as M, Q, Λ or the Kerr spin change; any f(r) you type; Kerr's closed-form radii cross-checked against
    numerical circular-orbit analysis.
  - *Coordinate changes*: Schwarzschild → Eddington–Finkelstein / isotropic / Kruskal–Szekeres, Minkowski →
    Rindler / spherical, de Sitter → conformal time, or your own map (either direction). The curvature
    invariants must be unchanged, and the Ricci tensor must transform as a tensor, which is checked against the
    engine's direct computation.
  - *Cones & Penrose*: light cones and null rays in any coordinate plane (Schwarzschild coordinates pinch the
    cones at r = 2M, Eddington–Finkelstein ones tilt through it); Penrose diagrams for Minkowski and the
    maximally extended Schwarzschild spacetime (there is no general algorithm for other metrics, and the app says
    so instead of guessing).
  - *Gravitational waves*: TT plane waves in any direction, verified against the linearised vacuum equations
    (an off-shell wave is correctly reported as not a solution; the linear Ricci tensor is also checked against
    the first-order part of the full nonlinear one); an animated ring of test masses; the quadrupole formula for
    a circular binary or your own point-mass trajectories (symbolic, compared with the textbook amplitudes and
    Peters' power); and an inspiral chirp integrated numerically against its closed form.
- **Matrix workbench** (`🔢` mode; no LLM involved). Enter a matrix cell by cell inside square brackets
  (choose rows × columns; the grid keeps what you typed if you shrink and regrow it), or in a spreadsheet editor for up to
  60 × 60, or paste `[[1,2],[3,4]]`, MATLAB `[1 2; 3 4]`, a LaTeX `bmatrix` body, or rows copied from Excel; upload a CSV; or
  fill from a library (identity, rotations, shears, Hilbert, Vandermonde, graph Laplacians, a Markov chain, Pauli, DFT, a
  companion matrix, seeded random). Cells are expressions (`1/3`, `sqrt(2)`, `a+1`, `I`); decimals are read as the exact fractions
  typed. Everything below is computed exactly for small matrices (fractions, radicals, symbolic parameters) and numerically for
  large ones, says which, and ends with checks that are actually evaluated (recombine the factors, substitute the solution,
  compare with NumPy, test the identity) with the numbers behind each verdict.
  - *Basics*: sum, product, powers, Hadamard and Kronecker products, transpose, trace, determinant (by elimination, with the
    steps), norms and the condition number, rank, the inverse by Gauss–Jordan on [A | I], the four fundamental subspaces, and a
    classification (symmetric, orthogonal, nilpotent, idempotent, definite, sparsity). Row reduction is listed step by step and
    animated.
  - *Linear systems*: A x = b told apart as unique, infinitely many (particular solution plus directions) or none (answered by
    least squares), with Cramer's rule where it applies; least squares with the normal equations, projection and residual.
  - *Eigen & factorisations*: characteristic polynomial, eigenvalues with algebraic and geometric multiplicity, eigenvectors,
    P D P⁻¹, the orthogonal Q Λ Qᴴ for a symmetric matrix, Jordan form for a defective one, Gershgorin discs; LU, QR, Cholesky,
    SVD (with the best rank-k approximation), pseudo-inverse, Gram–Schmidt. An irreducible cubic or higher keeps its exact
    polynomial and gets numeric roots rather than a page of nested radicals.
  - *Functions & applications*: e^{tA}, sin, cos, sinh, cosh, √ and log of a matrix; definiteness and quadratic forms (the
    second-derivative test); change of basis; Markov chains (classes, period, stationary distribution, absorption); normal modes
    of a mass–spring system; principal component analysis.
  - *Calculus*: Jacobian with linearisation and equilibrium type, gradient/Hessian/critical points, d/dt of a matrix (Jacobi's
    formula, d(A⁻¹)/dt, the product rule), ∫ A dt, and eigenvalues against a parameter with the stability changes located.
  - *Linear ODEs*: x′ = A x (+ f) in closed form with the eigenmodes, equilibrium classification and phase portrait; a
    higher-order ODE through its companion matrix; x′ = A(t) x, in closed form only after the commutator test says it is valid.
  - *3-way arrays* (the "3D matrix"): a depth dimension, edited as slices. A rank-3 array is a tensor, not a matrix, so no
    determinant or eigenvalues are offered; what exists is offered: slice-wise operations, unfoldings, mode products, batched
    products, Tucker (HOSVD) and CP decompositions, with cube and slice pictures.
  - *Expressions*: `A*B - 2*B^T`, `A^-1*b`, `A^3 + 2*Id`, `det(A*B)`, `kron(A, B)`, evaluated with every intermediate matrix shown
    and cross-checked against an independent NumPy evaluation (never `eval`).
  - *Pictures*: heat maps, what a 2 × 2 or 3 × 3 matrix does to the unit grid / cube / circle / sphere (with the eigenvector lines
    and singular axes), eigenvalues in the complex plane with Gershgorin discs, phase portraits, solution curves, eigenvalue
    sweeps, level curves, surfaces with critical points, mode shapes, scree and score plots.
  - *Links*: a solved linear system in the word-problem solver has an "Open in the Matrix workbench" button; from the
    workbench a symmetric matrix opens as a metric in Tensor calculus, a state matrix's characteristic polynomial as a plant in
    the Circuits & control lab, a two-column matrix as data in Curve fitting, and a simulated trajectory in Discover equations.
- **Optics: transfer matrices & polarization** (`🔭` mode; no LLM involved). Three tools, each computed live and each ending with evaluated checks.
  - *Rays & beams*: type a system (`free 100, lens 50, free 100`; `mirror`, `interface`, `slab`, `thicklens`; symbols allowed, so a matrix can come out as a
    formula in d and f). You get the ABCD matrix written as a product, the determinant against the index ratios of the elements, focal length and focal planes, the
    image for an object distance, traced rays, a Gaussian beam (q-parameter, new waist, Rayleigh range) and resonator stability (|A + D|/2 < 1, the self-consistent mode).
    Checks: rays traced by the refraction and lens laws agree with the matrix, the thin-lens equation, Self's waist formula, the g-parameter criterion and the closed-form
    mirror radius.
  - *Polarization*: Jones vectors, Stokes vectors and Mueller matrices through polarizers, wave plates, rotators, ND filters, partial polarizers and depolarizers; the
    state after every element, its ellipse, the Poincaré-sphere path, the total Jones and Mueller matrices and a rotating-analyzer curve. The sign conventions are stated
    on the page and pinned by tests (a quarter-wave plate with its fast axis horizontal turns 45° light into LEFT-circular light). Checks: the Stokes inequality, energy,
    unitarity of lossless elements, Jones against Mueller, Cloude's positivity test for every Mueller matrix, a retarder as a rotation of the Poincaré sphere, Malus' law.
  - *Thin films and photonic crystals*: the transfer-matrix method for a multilayer (s and p, any angle, complex indices): R, T, A against wavelength or angle, the index
    profile, Bragg mirrors, anti-reflection coatings, Fabry–Perot filters, and the Bloch band structure with its gaps. Checks: the Fresnel formulas, Brewster's angle, total
    internal reflection, R + T = 1 and det M = 1 for lossless stacks, reciprocity through the reversed stack, the quarter-wave and Bragg closed forms, the stop-band width.
  - Matrices (the system matrix, Mueller and Jones matrices, the stack matrix) open in the Matrix workbench with one click.
- **Quantum information & open systems** (`🧬` mode; no LLM involved).
  - *States & entanglement*: named, ket, typed or thermal states up to four qubits: purity, entropy, Bloch vector, the density matrix as a picture; across any cut the
    entanglement entropy, mutual information, negativity, PPT test and, for two qubits, concurrence, entanglement of formation and the Horodecki CHSH maximum; fidelity,
    trace distance and relative entropy against a second state; the Werner family scanned against its closed forms.
  - *Channels*: bit/phase flip, depolarizing, phase and amplitude damping (also generalised), Pauli, unitary and custom Kraus operators, and their composition: Choi
    matrix, Pauli transfer matrix, the image of the Bloch ball, unital?, entanglement breaking?, fidelities. Checks: completely positive and trace preserving, Kraus operators
    recovered from the Choi matrix, data processing (trace distance and relative entropy never increase), the affine Bloch map.
  - *Open dynamics*: the Lindblad equation for a driven, damped, dephased qubit in a thermal bath, a damped oscillator, two coupled qubits or any H and jump operators, solved
    through the Liouvillian: populations, purity, entropy, Bloch trajectory, steady state, relaxation spectrum and times. Checks: trace, Hermiticity and positivity at every
    time, agreement with a direct integration that does not use the Liouvillian, closed forms (T₁, T₂, thermal population, the Rabi-driven steady state, ⟨n⟩(t)).
  - A Hermitian matrix in the workbench opens here as a density matrix or a Hamiltonian; the density matrix, Choi matrix and Liouvillian open there.
- **Electromagnetism & fields** (`⚡` mode; no LLM involved; SI units). Six tools, each computed live and each ending with the checks that were actually run.
  - *Coulomb & Biot–Savart*: point charges typed as `q x y z`, or a uniformly charged ring, disk, segment, shell or ball (turned into point charges by Gauss–Legendre rules); a circular
    loop, a long wire, a Helmholtz pair, a solenoid (a stack of rings), a square loop, a toroidal coil, a polyline you type, or any path x(t), y(t), z(t) (exact derivative, composite
    Gauss–Legendre). A map of |field| with field lines, a probe point, and every closed form the distribution has (ring and disk on the axis, the finite segment, the shell and ball, the
    loop everywhere through complete elliptic integrals, the infinite wire, the finite solenoid, the Helmholtz centre). Checks that do not reuse the formula that produced the field:
    **Gauss's law by numerical flux** through spheres and boxes (refined until the flux stops changing; zero for a surface that encloses nothing), E = −∇V, ∇×E = 0, ∇·E = 0, ∇·B = 0
    by central differences, zero magnetic flux through a closed sphere, ∇×B = 0 off a closed circuit and **Ampère's law** around circles chosen to clear the wires and, where possible, to link
    them, with I_enc counted from the *geometry* (signed piercings of the circle's disk). An open path has nowhere for its current to go, so Ampère's law is skipped for it and the page says so.
  - *Multipoles*: monopole, dipole and the traceless quadrupole tensor, spherical moments q_lm; the truncated series against the exact potential with the rigorous bound k Σ|q| (a/r)^(L+1)/(r − a),
    the fall-off predicted by the first non-vanishing omitted multipole, origin independence of the lowest moment, two routes (Legendre sum and spherical harmonics) that must agree. A dipole in an
    external potential (U = −p·E, F = (p·∇)E, τ = p × E against a charge pair whose separation is halved: error ∝ d²) and a current loop against its dipole field (error ∝ (R/r)²).
  - *Boundary problems*: a 2-D finite-volume Laplace/Poisson solver (per unit length) with edge potentials, electrodes (rectangles, discs, "outside a circle") and dielectrics, checked against a
    **sine-transform solver** (identical to rounding for the same operator, O(h²) from the continuous spectral solution), an **exact separation-of-variables series**, a contour Gauss law, the energy
    two ways, charge conservation, the maximum principle and a refinement study with an observed order; the **Green's function** of the grounded rectangle (double sine series) against the grid, its
    logarithmic singularity and reciprocity; the **method of images** (grounded plane, grounded / isolated / biased sphere, two planes, a wedge π/n, a dielectric half-space), tested through the
    boundary conditions, the induced charge integrated by quadrature and the force as −dW/dd with W = ½ q V_induced; Laplace's equation on a sphere by Legendre series (the basis proved
    harmonic symbolically, a mean-value check, second differences in Cartesian coordinates) and spheres in a uniform field; the **capacitance matrix** (symmetric, positive definite, Maxwell sign
    pattern, W = ½ VᵀCV against the field energy; closed forms for the coax) with charges, energy and floating conductors by the Schur complement.
  - *Energy & forces*: a 1-D Yee-grid simulation whose energy obeys the **discrete Poynting theorem exactly** between conducting walls (residual 1e-13 per step, with a source and with loss);
    then physics that is not a property of the scheme: the reflectance and transmittance of an interface from **energy fluxes** (R = ((n₁ − n₂)/(n₁ + n₂))², R + T = 1), the decay in a conducting
    medium against Im k and the skin depth, the field η₀K/2 of a current sheet. Steady fields integrated over surfaces and volumes: the flux into a resistive wire equals I²R through any coaxial
    cylinder, a charging capacitor (B from the Ampère–Maxwell law), the power V I carried by a coax. The **Maxwell stress tensor**: the force on the charges inside a sphere equals Coulomb's law
    for the others, the force between two current loops equals I ∮ dl × B, its eigenvalues are ±ε0E²/2, and −T_zz = u = S/c for a plane wave.
  - *Radiation*: the exact Liénard–Wiechert fields of an oscillating charge, a circular orbit or a typed path (retarded time by bisection); the **Poynting flux through a large sphere**, averaged
    over a period, against Larmor's q²a²/(6π ε0 c³) and Liénard's γ⁶[a² − |v×a|²/c²] form, at two radii; the sin²θ pattern, ∮dP/dΩ dΩ, p0²ω⁴/(12π ε0 c³) for a Hertzian dipole; uniform motion must
    reproduce Heaviside's contracted Coulomb field with no radiation. Charges in E and B by the relativistic **Boris** scheme (|p| conserved exactly, gyroradius γmv/qB, the E × B drift, cyclotron power).
  - *Maxwell checker*: give E and B (or V and A). ρ and J are derived; div B = 0 and Faraday are tested; **continuity and Poynting's theorem are then independent tests** (consequences, not definitions);
    each residual is simplified exactly, else evaluated at random points with 40-digit arithmetic, and the verdict says which. Lorenz and Coulomb conditions and gauge invariance; a retarded-potential
    Hertzian dipole is verified source-free. In cylindrical and spherical coordinates grad, div, curl and the Laplacian by scale factors are compared with the Cartesian operators and with the
    Christoffel-symbol divergence of the Tensor calculus mode.
  - *Links*: the quadrupole tensor, the Maxwell stress tensor, the capacitance matrix and a small discrete Laplacian open in the Matrix workbench (the capacitance panel can also take its matrix from the
    workbench); an interface experiment opens Optics with the same two indices; a coordinate system's metric opens in Tensor calculus. Field maps use the GPU when large (`field_pairs` threshold).
  - *Limits*: idealised sources (point charges, thin wires, uniform shapes); a quadrature of a singular integrand is not meaningful within a few node spacings of the source; the box solver is 2-D on a square
    grid with staircase boundaries (curved electrodes converge like h); the FDTD is one-dimensional; the radiating charge follows a prescribed path (no radiation reaction).
- **Band structure & topology** (`🌐` mode; no LLM involved; ħ = 1, hopping amplitudes in the unit you choose). Three tools, each ending with the checks that were actually run.
  - *Bands & DOS*: a tight-binding model is a lattice, orbitals with on-site energies and a list of bonds `i j R t` (each bond once; the conjugate is added): presets for the monatomic chain, SSH, Rice–Mele, square lattice
    (nearest and next-nearest), graphene (with a staggered mass), the Haldane model and the Qi–Wu–Zhang model, or a custom model typed as text. Bands along a high-symmetry path, direct and indirect gaps and where they occur,
    effective masses (finite differences, against ħ²/(2ta²) for the chain), symmetries seen in H(k) (time reversal, **chiral symmetry as an operator test**, which is not the same as a symmetric spectrum: the Rice–Mele chain has the
    latter without the former), the density of states (Gaussian-smoothed histogram, against 1/(π√(4t²−E²)) for the chain and K(√(1−(E/4t)²))/(2π²t) for the square lattice, and the sum rule ∫g = number of bands).
    The model itself is checked against a **real-space ring or torus assembled independently from the same bonds**, whose eigenvalues must be exactly the Bloch eigenvalues at the allowed k, against a Gershgorin bound, the trace
    and Parseval identities, and gauge equivalence (periodic against position gauge). H(k) opens in the Matrix workbench's eigenvalue sweep (`eig_sweep`).
  - *Topology*: the **Zak phase** (gauge-invariant Wilson loop), the winding number of H₀₁(k) (γ = πν), the Berry curvature and the **Chern number** by the Fukui–Hatsugai–Suzuki lattice method — an integer by construction once every plaquette
    flux is below π, so the page does not offer that as a test; the tests are agreement with an eigenvector-free solid-angle formula for the two-band models, stability on a grid twice as fine, the phase diagram (C changes only where the gap
    closes, and the known critical values m = 0, ±2 for Qi–Wu–Zhang and |M| = 3√3 t₂|sin φ| for Haldane), and the **bulk–boundary correspondence**: an open SSH chain has 2|ν| localised states in the gap; a ribbon of a Chern insulator has |C|
    net edge branches crossing the gap on one edge and the opposite on the other (counted from the real-space ribbon spectrum, which uses none of the Berry machinery). Where the gap is under 1.5 % of the bandwidth the edge count is skipped and
    the page says so; a gapless model (graphene) gets "no Chern number", not a number.
  - *Kronig–Penney*: square barriers, a delta comb (attractive or repulsive) or any V(x), by the closed form cos ka = f(E), by a **transfer matrix** (vectorised piecewise-constant propagation, an ODE integration for the checks) and by **plane waves**;
    they must agree; the band edges must obey the oscillation theorem; and the limits are tested: free electrons, the 2|V_G| gap of nearly free electrons, and the lowest band of widely spaced wells sitting at the bound-state energy of ONE
    finite well (from the project's 1-D quantum module).
  - *Limits*: spinless single-particle models; the Berry quantities use the periodic gauge (the Zak phase depends on the choice of unit cell, as it must); 1-D and 2-D lattices only.
- **Analytical mechanics** (`⚙️` mode; no LLM involved). The Lagrangian → Euler–Lagrange → Hamiltonian machinery and the automatic Noether search already live in the numerics-and-verification lab (`cc_hamiltonian`); this mode builds on them
  and adds what was missing. Five tools, each ending with its checks.
  - *Lagrangian ⇄ Hamiltonian*: a preset or a typed Lagrangian; the Euler–Lagrange accelerations and H are displayed; every **Noether charge** (cyclic coordinates, energy, the linear-symmetry search) is **evaluated along the numerical trajectory**
    and plotted as a relative change on a log axis; the same path is integrated from Euler–Lagrange and from Hamilton's equations and compared; the **principle of stationary action** is tested directly (S[q + εη] on the true path and on a
    bumped path with the same end points; Richardson-extrapolated first variation, ε² scaling, and the sign of the second variation, which turns negative after a conjugate point — the harmonic oscillator at T > π shows it); **Routh reduction**
    eliminates a cyclic coordinate and the reduced (effective-potential) dynamics is compared with the full one.
  - *Poisson & canonical*: fundamental brackets, antisymmetry, Leibniz, the Jacobi identity, df/dt = {f, H}; the angular-momentum algebra {L_i, L_j} = ε_ijk L_k, Poisson's theorem and the Laplace–Runge–Lenz vector (a hidden symmetry); canonical
    transformations tested symbolically *and* by the numeric symplectic Jacobian (the two verdicts must agree), and, with the inverse and H typed, the transformed trajectory of H compared with the trajectory of K(Q, P) (action–angle variables give K = ωP);
    non-canonical examples are rejected and shown.
  - *Normal modes*: from a Lagrangian (equilibrium found by a root search, M and K from its Hessians; velocity-linear terms refused), from typed or Matrix-workbench matrices, or the chain of N masses; M-orthonormal modes, K v = ω² M v residuals,
    the analytic modal solution against an integration of the linear equations, the chain against 2√(k/m) sin(jπ/(2(N+1))), and for a Lagrangian the frequency measured in the **nonlinear** simulation at small amplitude. An unstable equilibrium is
    reported with its growth rates. M⁻¹K opens in the workbench.
  - *Rigid bodies*: inertia tensors from point masses or seven solid shapes (closed form against an independent quadrature; parallel-axis theorem; rotation invariance; principal axes; the tensor opens in the workbench, or comes from it); **Euler's equations
    integrated together with the orientation**, so that the angular momentum in the SPACE frame is checked to be a constant vector; the linear stability of rotation about each principal axis (growth about the intermediate axis measured against
    Ω√((I_b − I_a)(I_a − I_c)/(I_b I_c))); the heavy symmetric top through the Lagrangian machinery (cyclic φ and ψ found automatically; steady precession from the quadratic M g l = φ'(I₃ω₃ − I₁φ' cos θ), slow and fast roots).
  - *Constraints*: a Cartesian Lagrangian with one holonomic constraint and its multiplier; the constraint is kept, the force does no work, and independent reductions agree (pendulum tension against m(lθ̇² + g cos θ), bead on a parabola against the
    one-coordinate Lagrangian, spherical pendulum L_z). An initial state that violates the constraint is reported, not silently projected.
  - *Limits*: autonomous systems; at most 4 symbolic degrees of freedom; one constraint at a time; the Poisson tools are symbolic with a 40-digit numeric fallback that says so.
- **Special relativity & scattering kinematics** (`🚀` mode; no LLM involved; c = 1, masses and momenta in one unit such as GeV, ħ = m = 1 in the quantum parts). Three tools, each ending with the checks that were run:
  - *Lorentz transformations*: the boost as a 4 × 4 matrix (ΛᵀηΛ = η, det = 1, Λ(β)⁻¹ = Λ(−β), eigenvalues e^{±η}, 1, 1); collinear boosts add rapidities, non-collinear ones multiply to a boost **and a rotation** (the Thomas–Wigner angle,
    extracted by polar decomposition and compared with its closed form); time dilation, length contraction, simultaneity, Doppler shift and aberration read off the matrix; the twin paradox and hyperbolic motion; the Rindler metric analysed with the
    Tensor-calculus module (flat, yet with a non-zero connection). The boost opens in the Matrix workbench.
  - *Particle kinematics*: 2 → 2 events are **built** (set up in the CM frame, boosted to the lab) and then tested: four-momentum conservation, mass shells, s + t + u = Σm², p* from the Källén function, the lab angle against its closed form,
    thresholds (p p → p p p p̄ needs E = 7 m_p), two-body decays (flat lab-energy spectrum by Monte Carlo), Compton scattering.
  - *Scattering*: classical orbits integrated to Θ(b) and dσ/dΩ against Rutherford and the hard sphere; partial waves from the variable-phase equation against the hard-sphere and square-well formulas, σ three ways (sum, ∫|f|², optical theorem),
    Levinson's theorem; the Born approximation against closed forms, its Coulomb limit and the exact result at high energy; relativistic cross sections (dσ/dΩ* against dσ/dt; e⁺e⁻ → μ⁺μ⁻ = 4πα²/3s = 86.8 nb/(s/GeV²)).
- **Thermodynamics** (`🌡️` mode; no LLM involved; k_B = 1). Four tools:
  - *Potentials & Maxwell relations*: any free energy F(T, V, N) (ideal gas with Sackur–Tetrode entropy, van der Waals, photon gas, a typed expression, or −T ln Z from a partition function). S, P, μ, U, H, G, C_V, κ_T, α, C_P by differentiation; the four Maxwell
    relations as symbolic identities (Jacobians in (T, V)); C_P − C_V two ways; (∂U/∂V)_T = T(∂P/∂T)_V − P; Euler and Gibbs–Duhem; the first law around a closed loop; stability. The partition-function bridge reproduces the ideal gas; the Hessian of F opens in the Matrix workbench.
  - *Equations of state*: van der Waals, Redlich–Kwong, Dieterici: critical point, Maxwell construction **two ways** (equal area and equal chemical potential), Clausius–Clapeyron with the latent heat from a Maxwell relation, corresponding states, the exponent β = 1/2.
  - *Heat engines*: Carnot, Otto, Diesel, Brayton and Stirling built leg by leg (work, heat and entropy by quadrature along each path), checked against the laws: adiabats exchange no heat, ΣQ = ΣW, W is the enclosed P–V area, ∮δQ/T = 0, η against its closed form and Carnot's bound;
    with two reservoirs, ΔS_universe ≥ 0 and lost work = T_C ΔS.
  - *Entropy production*: free expansion, heat conduction (Fourier's law integrated; σ = K(T₁ − T₂)²/T₁T₂), mixing and the Gibbs paradox (from the Sackur–Tetrode entropy), the endoreversible engine (efficiency at maximum power = 1 − √(T_c/T_h)).
- **Fluids** (`💧` mode; no LLM involved; incompressible, constant density and viscosity). Five tools, each ending with the checks that were run:
  - *Viscous flows*: plane Poiseuille/Couette (with a pressure gradient and a moving wall), Hagen–Poiseuille pipe flow, Taylor–Couette, and Stokes' first and second problems. Each field is substituted into the Navier–Stokes equations (residual simplified to zero), checked against its boundary conditions, and solved a second way: a boundary-value solver,
    quadrature for the flux (Q = πGR⁴/8μ, the Darcy friction factor 64/Re, the torque 4πμB), a Crank–Nicolson solve of the diffusion equation. Rayleigh's criterion and the transition Reynolds number are reported when the exact solution would not be realised.
  - *Boundary layers*: the Falkner–Skan family by collocation (flat plate/Blasius, stagnation point/Hiemenz, adverse gradients, separation at β = −0.19884 found by making β an unknown). Checked against the known wall shears, the boundary-layer equations and continuity on a grid, and von Kármán's momentum integral; thickness coefficients, shape factor and growth with x.
  - *Potential flow*: sources, vortices, doublets and a uniform stream by complex potential; φ and ψ built in real form and compared with w(z) (Cauchy–Riemann, harmonicity, dw/dz = u − iv). The cylinder with circulation: the surface pressure is integrated (zero drag, lift −ρUΓ), Blasius's contour-integral theorem agrees, stagnation points move with Γ.
  - *Waves & solitons*: KdV by Fourier pseudo-spectral integration (soliton against the exact one; a two-soliton collision with the closed-form phase shifts; a hump breaking up, its soliton heights predicted from the discrete spectrum of the Schrödinger operator); the water-wave soliton; the hydraulic jump (the second law forbids the reverse jump); the dam break against Stoker's exact solution with grid convergence.
  - *Dimensional analysis*: Buckingham π groups from the null space of the dimension matrix (built on the Dimensional-analysis module's unit parsing), with the scaling consequences tested on the exact solutions (Qμ/GR⁴ = π/8 at any scale). The dimension matrix and the velocity-gradient tensor open in the Matrix workbench.
- **Research tools** (`🔬` mode, Tools group; no LLM involved). Six cross-cutting tools plus an optional backend, each ending with the checks that were run on its result and each tested against cases with known answers:
  - *Data ingestion with units*: CSV/TSV/semicolon/whitespace files with decimal commas, pasted text or Excel; headers such as `time [ms]`, `pressure (kPa)`, `T, °C`, `I / uA` give each column its unit (a small, tested parser that also knows ms, kPa, MHz, µA, eV, bar, atm, kWh, °C/°F with their offsets and cross-checked against the older unit parser); conversion to SI or any unit of the same dimension, refusing a change of dimension; a report of every missing, unreadable or ragged cell instead of a silent drop. The table is offered to the other tabs.
  - *Global sensitivity and surrogate models*: Sobol' indices (Saltelli/Jansen estimators on a scrambled Sobol' design, bootstrap intervals), Morris screening, derivative-based bounds (ST_i ≤ ν_i(b−a)²/π²Var); polynomial-chaos and Gaussian-process surrogates with leave-one-out error and held-out validation; the chaos coefficients give the Sobol' indices without further sampling. Checked against models with analytic indices (Ishigami, Sobol's g, a linear model) and for a pole hiding in the ranges.
  - *Verifying the Bayesian tools*: diagnostics against closed forms (AR(1) autocorrelation time, R̂), the sampler against the exact conjugate posterior, simulation-based calibration (including a deliberately over-confident posterior that must be rejected, so the test is shown to have power), coverage of the credible intervals, and the conjugate regression against an independent implementation and its implied coverage.
  - *Spectral analysis*: periodogram (windows, PSD scaled to the variance), Welch, Lomb–Scargle for uneven sampling with false-alarm probabilities that are calibrated by simulation, peak refinement by a sinusoid fit compared with the Cramér–Rao bound, alias candidates, a spectrogram; self-tests on signals with known spectra (Parseval, χ² law of noise, a chirp).
  - *Plot digitizer*: affine calibration from reference points (log axes, rotated scans) with its residuals and the data size of one pixel; extraction of curves and markers by colour; a self-test that draws charts from known data and recovers them to a pixel.
  - *Claim checker*: dimensions first (a length added to a time is refused by name), then the value (with the ratio diagnosed: powers of ten, 2π, g, …), or the statistics for scaling laws, means, group differences, trends and models, in wording that says "supported" and never "proved"; its own false-rejection rates and power are measured by simulation.
  - *Optional JAX backend* (`pip install -r requirements-jax.txt`; `MRS_JAX=off` disables it): jitted model evaluation and `jax.grad` for the derivative measures; without it the same numbers come from NumPy and SymPy, and the page cross-checks the two routes when both exist.
- **Quantum mechanics** (`⚛️` mode; no LLM involved; ħ = m = 1 unless you change them). Five tools, each
  of which checks its own result and shows what it checked:
  - *Eigenstates*: the 1D Schrödinger equation for a library of potentials (box, oscillator, finite well,
    Morse, Pöschl–Teller, double well, hydrogen radial) or a formula you type. The energy ladder with
    wavefunctions, a convergence study (the grid order is measured on three grids, not assumed), and
    comparison with the analytic spectrum where one exists.
  - *Wavepacket*: a Gaussian packet evolved by split-step Fourier and, independently, Crank–Nicolson, with
    an animation. Tunnelling is compared with the *exact* transfer-matrix result averaged over the packet's
    momentum distribution; norm, energy and Ehrenfest's theorem are checked.
  - *Operators*: commutators, anticommutators and identities (exact), eigen-decompositions, the
    Heisenberg–Robertson and Schrödinger–Robertson uncertainty relations on a state, and the
    Baker–Campbell–Hausdorff expansion to fifth order with its error exponent measured. Spin-j,
    Pauli and (truncated) oscillator operators are built in; so are two matrices of your own.
  - *Qubit*: gate sequences on the Bloch sphere (animated), amplitude damping, dephasing and depolarising
    noise (exact propagation, cross-checked against the Lindblad master equation), purity and fidelity,
    density matrices, and T1/Ramsey measurements.
  - *Perturbation*: Rayleigh–Schrödinger corrections through third order in exact arithmetic (E¹ = 3/4,
    E² = −21/8, E³ = 333/16 for the quartic oscillator's ground state), compared with exact diagonalisation;
    the measured error slope per order is what catches a wrong coefficient.
- **Ask anything** (the box at the top of the sidebar; `router.py`; no LLM involved). Type a question, an expression
  or paste a table of numbers and it picks the mode, **says why**, and fills it in: the problem text, both expressions
  to compare, the pasted data, the sides of a triangle. It jumps only when it is sure; otherwise it offers the likely
  modes (and, if LM Studio is up, lets the model choose, accepting only a real mode). Ctrl/Cmd+Enter to submit.
  **The word-problem box suggests too:** if what you type there clearly belongs to another mode (a reaction to balance, a double slit, an RLC circuit, an orbit, a triangle from
  three sides, an equivalence question) a banner under the box says which mode, why, and how sure (50 % or more; the automatic jump needs 60 %), with **Switch to ...** (which
  fills the mode in exactly as the Ask box would) and **Keep it here**. It is only a suggestion: Represent & Solve still works. It never shows for ordinary word problems (none of
  25 reached the threshold), for text you chose to keep here (remembered regardless of case and spacing), or while a solved problem is on screen.
- **Proof card and Replay** (`proof_card.py`). Every solved problem opens with a trust verdict (✅ verified, 🟡 passed
  with less behind it, ❌ failed) and a card listing what backs the answer **and what it does not establish**. An
  equation audit substitutes the answer back into every original equation, and the solution steps carry badges where
  something independent can be said about them. **Replay** (sidebar, Project, or `python cli.py replay bundle.json`)
  re-runs every computed check in an exported bundle and reports any problem whose checks or answers no longer come
  out the same; the independent re-solve asks the model, so it is not replayed. Exit code 1 on a mismatch, so it can
  run in CI.
- **Discover equations** (`🧭` mode; `discover.py`; no LLM involved). Give it a time series (a built-in example, a pasted
  table or a CSV) and it finds the differential equations it obeys by sparse regression (SINDy): estimate derivatives,
  build candidate terms, keep the sparsest combination that explains the motion, with the threshold chosen by BIC. The
  result is checked as a hypothesis: derivative R², the discovered system **run forward against your data**, and the
  stability of each term under resampling. Named laws are recognised (logistic growth, damped oscillator, Lotka-Volterra,
  Lorenz). Needs the true law to be expressible with polynomial (optionally sin/cos) terms; the simulation check shows
  when it is not.
- **Visual showcase** (`🎬` mode; `showcase.py`; no LLM involved). A black hole's shadow and gravitational lensing
  (every pixel's light ray traced through the Schwarzschild geometry; GPU-capable), a relativistic orbit drawn on Flamm's
  embedding surface, and the Ising model below, at and above its critical temperature, side by side. Each is shown with
  the number that says it is right: the shadow radius against the exact 3√3 M, the conserved quantity along the orbit and
  its perihelion advance against 6π/p, the exact Onsager T_c.
- **Problem sets** (`🧑‍🏫` mode; `problem_sets.py`; no LLM involved). Turns one solved problem into a set of practice problems
  with different numbers, each with an answer key that **passed the app's own verification** (a variant that fails a check,
  gives a negative time, or blows up is discarded and replaced). Values are drawn so the set really spans the range, written
  the way the original writes them (a whole number stays whole, "2.0" keeps its decimal, "5%" stays a percentage), and the
  wording is rewritten only when every changed number is unambiguous; otherwise the new values are listed under it, so a
  statement can never disagree with its key. Export a worksheet (HTML/Markdown), an answer key, a re-gradable set file, and a
  submissions template. **Grading** reads "12.5 m/s", "1.25e1", "1.25 x 10^1" or "12,5", scores by tolerance with partial credit
  for "close", names the likely slip behind a wrong answer (sign, a missing ½, a power of ten, degrees against radians, the
  answer to a different quantity, the original problem's numbers), and reports per student and per problem (share correct,
  commonest mistake). A starter library of seven problems works with no history and no model.
- **Posterior sampling (MCMC)** (`🎲` mode; `mcmc.py`; no LLM involved). The full uncertainty of a nonlinear fit, not just a
  symmetric ±: an affine-invariant ensemble sampler (the algorithm behind emcee) started from a nonlinear least-squares fit,
  with flat, bounded, normal or positive priors, the noise level sampled or given, a corner plot, walker traces, a
  posterior-predictive band and CSV/Markdown export. Verification-first: it reports the acceptance fraction, the
  autocorrelation time and effective sample size, split R-hat, and calls a run converged only when it is at least 50
  autocorrelation times long; it checks that the model describes the data (residual structure, and predictive coverage when
  the noise is known); it flags parameters whose posterior is visibly non-Gaussian; and it **detects an unbounded posterior**
  (data that fix only a combination such as V/K) and says to bound the prior rather than reporting meaningless intervals.
  Tested against an exactly known Gaussian posterior.
- **Have I solved this before?** (`🔎` mode; `recall.py`). Searches your history by **meaning** (embeddings from an embedding
  model loaded in LM Studio, cached so each problem is embedded once), by **wording** (numbers ignored, so the same problem
  with different numbers matches) and by **equation shape**; each signal is optional, the score uses the ones available, and
  each result says which matched. Without LM Studio it still works on wording and shape.
- **Health check** (`🩺` mode; `health.py`). One page that checks Python, the packages against `requirements.txt`, the
  symbolic engine, an end-to-end solve-and-verify self-test, the data folder and databases, LM Studio, the reasoning, vision
  and embedding models, and GPU and LaTeX availability (and, if you ask, times a one-word model request), and for every problem
  says what to do about it. A failure inside one check never stops the others; the sidebar offers it when LM Studio cannot be
  reached; the plain-text report can be pasted into a bug report.
- **Accessible charts** (`ui/a11y.py`, `modules/palette.py`). Every chart is drawn through one wrapper that follows the app's light/dark
  switch, uses a colour-blind-safe palette, and gives the chart a text description (title, axes, series, ranges, panels, animation) that
  screen readers read and that **Advanced settings → Show a text description under every chart** shows on screen. The palette is held
  to measured criteria, enforced by tests: at least 3:1 contrast against both a white page and the dark background, and the first four
  colours at least ΔE 15 apart under simulated protanopia, deuteranopia and tritanopia (the palette it replaced had a green and a red at
  ΔE 1.7 for deuteranopia). Beyond four series colour alone cannot do the job, so line style changes too, and status badges carry a
  ✓ / ! / ✕ as well as a colour.
- **Where it ran:** results that can use the GPU show a small chip, ⚡ GPU or 🖥️ CPU, recording what actually produced them (a GPU job that
  fell back to the CPU says CPU).
- **What next?** (`next_steps.py`). Under a solved problem (after its step-by-step solution, above the follow-up box), a curve fit, or a kinetics run, a short row of buttons proposes the sensible next moves,
  chosen from what the result actually is: make a practice set from this problem, add it to your daily practice, check whether you have solved it
  before, sample the posterior of a fit (with the data, the model and the fit's own values already filled in), or open the chemistry lab for a
  chemistry problem. A problem that failed verification is not offered as practice material, and one whose answer is not a number (a differential
  equation) is not offered a practice set it cannot have.
- **Practice & mastery** (`🧠` mode; `practice.py`; no LLM involved). A few minutes a day on problems you have solved or that ship with the app. Each
  review is a **fresh variant** of the problem (new numbers, an answer key that passed the app's own verification), so you practise the method, not an
  answer you remember; the variant is the same if you reload the page and different tomorrow. When a problem comes back is decided by **SM-2**
  spaced repetition: a success pushes it out (1 day, 6 days, then by a growing ease), a failure brings it back tomorrow. **Mastery** is shown per
  concept as a recency-weighted accuracy (half-life three weeks) with a weekly heatmap, a review forecast and a streak; a concept needs several
  attempts before it can be called mastered. Everything is local (`data/practice.db`); it is not part of project bundles. Not to be confused with the
  results page's *Practice* tab, which asks the language model to write a worksheet.
- **Chemistry** (`🧪` mode; `chemistry.py`; no LLM involved). **Balancing** (the exact null space of the element-and-charge matrix, then an independent
  recount of every atom and the charge; underdetermined and impossible reactions are reported, not forced), **stoichiometry** (limiting reagent,
  yields, ending with a mass-conservation check), **acids and titration** (pH and full titration curves from the *exact* charge balance, including
  polyprotic acids, with the equivalence points, a half-equivalence-against-pKa table that shows where the textbook shortcut fails, and a species
  distribution diagram) and **kinetics** (zero, first and second order fitted and compared by BIC, saying so when the data cannot tell two orders
  apart; Arrhenius activation energy; a handoff to the posterior sampler). Species are written `Fe^3+`, `SO4^2-`, `CuSO4.5H2O`; 25 C throughout.
- **Waves & optics lab** (`🌊` mode; `waves.py`; no LLM involved). **Slits and diffraction by FFT**: a single slit, a double slit or an N-slit grating is
  sampled with sub-sample accuracy and transformed; the result is compared with the closed form (fringe spacing λL/d from the dark fringes, which the
  envelope cannot bias; the sinc² envelope, whose slit width is *recovered* from the measured fringe heights; the first zero λL/a; Parseval), in the
  paraxial approximation, which the page states. **2-D apertures**: circular (the Airy zero 1.2197 λL/D and the 83.8 % encircled energy), rectangular and double
  slit, by a 2-D FFT (GPU-capable). **Ripple tank**: a leapfrog finite-difference wave equation with absorbing edges; one source must decay as 1/√r with the
  wavelength the *scheme* propagates (its own dispersion relation, reported), two sources must put their maxima where r₂ − r₁ is a whole number of wavelengths
  plus the phase offset, in phase or in antiphase. **Doppler**: every wavefront's arrival time is solved exactly, and the frequency heard is compared with
  f₀(c + vₒ)/(c − vₛ), with the passing-siren curve and, supersonically, the Mach-cone angle measured from where successive wavefronts intersect.
- **Dynamics & chaos lab** (`🌀` mode; `dynamics.py`; no LLM involved). **N-body** with leapfrog, Yoshida 4th order, RK4 and (as the cautionary tale) explicit Euler:
  the figure-eight orbit must return after each period, the Lagrange triangle must stay equilateral, a Kepler orbit must keep its Laplace–Runge–Lenz vector and obey
  the third law, and energy drift is classified as bounded or secular (symplectic methods promise the former); a chaotic preset (3-4-5) fails the energy check
  *visibly* rather than being dressed up. An **order study** measures each integrator's convergence slope against an 8th-order reference. The **double
  pendulum**'s equations are derived from its Lagrangian by SymPy and the fast vectorised version is verified against that derivation; the **chaos map** colours
  every starting angle by the time to the first flip. **Lyapunov exponents** are estimated over an *ensemble* of nearby trajectories by the Benettin/QR method on
  batched tangent frames, with a standard error and two exact identities as checks (Lorenz exponents sum to −(σ + 1 + β) and the largest matches the published 0.9056;
  Hamiltonian exponents sum to zero and pair as ±), plus a second route from the divergence of nearby pairs. Ensembles are one batched RK4 and use the GPU when large.
  A simulated trajectory can be sent straight to **Discover**.
- **Circuits & control lab** (`🔌` mode; `circuits.py`; no LLM involved). **RLC transients** (series, voltage step; parallel, current step) are integrated from the circuit
  equations and checked against the closed form, scipy's step response and what is *measured from the ringing*: ζ from the logarithmic decrement, the ringing frequency
  from the peak spacing, overshoot, peak time, the settling-time bound, the slow-pole decay when overdamped, and an energy balance (source work = stored + dissipated)
  integrated alongside the circuit. **Bode plots** come from the transfer function SymPy derives from the impedances, compared with scipy's, with the resonance peak,
  its gain and the −3 dB bandwidth against ω₀, ζ, Q. **Control**: a plant (first/second order, first order with dead time via Padé, integrator with lag, the RLC, or any
  transfer function) under a PID with a filtered derivative; the loop is cross-checked three ways (Routh–Hurwitz against the pole locations, an explicit feedback
  simulation against the closed-loop algebra, the final value theorem), the margins are verified at their crossovers, and tuning (Ziegler–Nichols from the ultimate gain,
  found twice, or the reaction curve; SIMC; a numerical ITAE optimiser) fills the gains in. Linear theory only: no saturation, noise or sampling.
- **Report themes, a proof appendix and the answer card.** The Share dialog's presets now include **Lab report**, **Homework solution** and **One-page summary**
  (`report_theme.py`): each reorders and renames the sections (Objective, Theory, Method and analysis, Results…; Given, Solution, Answer, Check…), and the one-page summary
  trims to the problem, the answer, three equations and the verdict (it renders on one page). Figures can be **numbered and described automatically** ("Figure 1. …
  1 series: y, x axis…") from the same chart descriptions used for screen readers. An **appendix** carries the proof card and a **replay manifest**: the problem, the
  extracted equations and what every check said, with a SHA-256 of that content, as a base64 block between marker lines that survives Markdown, HTML, LaTeX, Word and PDF.
  *Sidebar → Project → Replay → Report to re-verify* extracts it from the file, detects any edit, rebuilds the model and re-runs every computed check. The **answer card**
  (Share → 🖼️ Answer card, and a panel under every lab result) is a 1200 × 630 PNG: the problem, the answer with units and the verdict *in words and symbol, not only colour*;
  a failing result says "Not verified". It carries the short proof id and a footer that says where a language model was involved.
- **Copy buttons:** each answer, and each Monte Carlo summary, has a 📋 popover to copy
  it as plain text, with units, as LaTeX, or as Python (a value, or the function).
- **Follow-up questions and tutor-mode guesses are saved with the problem**, so they
  survive reopening it and appear in exports.

**Reliability**
- Every SymPy-heavy call has a configurable timeout (default 10 s). A thread
  cannot be killed, so a timed-out computation is abandoned rather than stopped,
  and at most 8 may be running before new calls are refused with a clear message.
- Dependencies are pinned to the versions the suite has been run against. SQLite
  runs in WAL mode, prunes history to the latest 100 records, and closes its
  connections. Uploads are capped at 500 MB. Recurring failures go to a rotating
  log (`data/app.log`). Details are in
  [ARCHITECTURE.md](ARCHITECTURE.md#design-notes).

### Interface

- A solved problem shows its secondary panels in three tabs: **Verify**,
  **Explore** and **Practice**. The core content (equations, steps, ODE and
  recurrence solutions, follow-up Q&A) stays below them.
- Mode navigation, the active chain and recent error patterns live in the
  sidebar. The LM Studio connection block is collapsed unless there is a problem.
- Phone-friendly: camera capture for both photo inputs, and compact
  `st.data_editor` tables instead of one widget per variable.
- Moving a widget only rebuilds what it feeds (`ui/cache.py`), and the heavy analysis
  panels (Monte Carlo, sweeps, sensitivity, the interactive plots, the time views) are
  isolated `st.fragment`s that rerun on their own.
- **Plots you can click:** a tornado bar can be swept in detail, added to the
  N-dimensional sweep or given a Monte Carlo uncertainty; a sweep-heatmap point can be
  loaded into the Variables panel or opened in Compare; a dependency-graph node shows
  its steps.
- **Long runs show live progress** (Monte Carlo, batch solves, PDE solves) with a
  **Stop** button that takes effect at the next checkpoint. A single SymPy or numpy call
  cannot be interrupted, so Stop acts between chunks of work, not mid-calculation.
- **Reopening a past problem restores how you were exploring it** (sample counts and
  seeds, sweep setup, plot axes and sliders). Opening or solving a problem starts from
  that problem's own settings rather than the previous one's.
- Each step's "Explain just this step" is a popover rather than an expander.

## Extending it

- **A new sidebar mode: one file, nothing else.** Create `modules/modes/<name>.py` containing a `MODE = ModeSpec(label=..., keywords=...,
  module="ui.<name>", function="render_<name>_tab", needs_client=False, order=250)` and write the page in `ui/<name>.py`. The sidebar,
  the command palette, the "Ask anything" router and the page dispatch are all derived from those files
  (`modules/mode_registry.py`), so no shared file is edited and two people adding modes cannot conflict. `order` sets the position
  (built-ins are 10, 20, 30...; pick a number in between).
- **Your own modes, outside the repository:** the same declaration in `plugins/<name>.py` (git-ignored; copy
  `plugins/_example_mode.py`). A broken plugin never stops the app: it is skipped and the reason appears on the Health check page.
- **A different front end:** `modules/` has no Streamlit dependency, so a desktop
  shell or another UI can call it as-is.
- **Tuning:** verification tolerance, retry count and temperatures are in
  `config.py`, or live in the sidebar's "⚙️ Advanced settings".
- **Known limits:** nonlinear coupled ODE systems (predator-prey, say) mostly have
  no closed form, so `dsolve_system` fails and the app says so rather than
  integrating numerically. Inequality regions are only plotted in 2D. A
  `solve_for` target can't be a vector variable; solve for a component, or for a
  scalar equation defined with `dot`/`cross`/`magnitude`.

## Advanced settings (in-app)

The sidebar's "⚙️ Advanced settings" expander changes these live, without a
restart, for the *next* problem you solve (they aren't saved to disk, but can be
saved as a named profile): extraction and narration temperature, maximum
verification retries, maximum response tokens, numeric balance tolerance, independent cross-check
tolerance, and the computation timeout. "Reset to defaults" restores
`config.py`'s values.

## GPU acceleration (optional)

With an NVIDIA GPU and [CuPy](https://cupy.dev), the data-parallel kernels run on the GPU; without them nothing
changes and everything runs on the CPU. Install the wheel matching your CUDA version (see `requirements-gpu.txt`),
then check with `python -c "from modules import gpu; print(gpu.describe())"`.

- **What uses it:** Langevin ensembles (overdamped and underdamped), Ising/Potts/XY lattice sweeps, the
  eigenvalue solves for random-matrix spectra, ensembles of chaotic trajectories (Lyapunov spectra, the double-pendulum chaos map; at least
  20,000 members), direct-summation N-body runs (at least 1,500 bodies), the 2-D diffraction FFT (at least 2048 × 2048) and the ripple-tank grid (at least 512 × 512). Not the symbolic work (SymPy), the adaptive ODE/geodesic
  integrators or the small 1-D quantum/PDE grids: those are sequential or too small for a GPU to help. LM Studio
  uses the GPU for the language model on its own (its GPU-offload setting).
- **When:** *auto* (default) uses the GPU only for jobs big enough to benefit (at least 100,000 Langevin paths, a
  lattice of at least 128 x 128, random matrices of at least 128 x 128); *on* uses it for everything supported;
  *off* never. Set it under Advanced settings -> GPU acceleration, or with `MRS_GPU=auto|on|off`. The thresholds
  are estimates (`modules/gpu.py`, `THRESHOLDS`): try *on* against *off* on your card.
- **Reproducibility:** a seed gives statistically equivalent, not bit-identical, results on the CPU and the GPU,
  because the GPU has its own random number generator. Each result records the backend that produced it. Random-
  matrix spectra are the exception: their matrices are drawn on the CPU, so they match.
- **If the GPU fails** (out of memory, a driver fault) the job is logged and repeated on the CPU.

## Working with git

Merge conflicts in this project have had one cause: the *same work committed on two lines of history* (a delivery
committed locally while the same round, or part of it, was already on origin), which turns every shared file --
this README, `ARCHITECTURE.md`, `app.py`, the mode registries -- into a conflict. To keep history on one line:

1. **Be up to date before you apply a delivery.** `scripts/apply_delivery.py` checks for you:

   ```
   python scripts/apply_delivery.py Math_Rep_System.zip            # dry run: what would change
   python scripts/apply_delivery.py Math_Rep_System.zip --apply    # make the changes (never commits)
   ```

   It stops if you have uncommitted work, or if origin has commits you do not (`git pull --rebase` first). It also
   removes files the delivery deleted, which extracting a zip over the folder silently does not, and it never
   touches `.git/` or `data/`. Then `git status`, `git add -A`, `git commit`, `git push`.
2. **One round at a time.** Two chats working from the same snapshot at once will both edit the same shared files;
   finish, apply and push one round before starting the next from the result.
3. **Never commit a half-finished merge.** `scripts/check_conflict_markers.py` runs first in CI and, if you opt in
   (`pip install pre-commit && pre-commit install`), before every commit; `pytest` checks too. To abandon a merge:
   `git merge --abort`.
4. **Line endings are pinned** by `.gitattributes` (LF), so Windows checkouts no longer show whole files as changed.

Settings that make git's conflicts easier to read and less frequent (once per machine):
`git config --global pull.rebase true` and `git config --global merge.conflictstyle zdiff3`.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite (thousands of tests; minutes on one core, far less in parallel) uses a
mocked LLM client (`tests/conftest.py`'s `FakeClient`), so no LM Studio server is needed. Use `pytest -n auto` to
spread it over every core, and `pytest -m "not slow"` to skip the four engine tests that take about 10 s or more
(Kerr curvature, the large Monte Carlo and finite-size-scaling runs).

- **CI** (`.github/workflows/tests.yml`) runs on every push and pull request:
  **ubuntu-latest and windows-latest** x Python **3.12 and 3.14** (the oldest and
  newest supported) x two hash seeds. Windows is included deliberately, since this
  app targets it and some code (the timeout wrapper) exists because the obvious
  approach, `signal.alarm`, does nothing there. CI also byte-compiles the project
  and runs `mypy modules/ ui/ app.py cli.py config.py api_server.py`. One cell (ubuntu, 3.12,
  seed 0) runs the full suite with coverage; the other seven skip the `slow` tests. All use `-n auto`.
- **Both colour themes stay readable** (`tests/test_dark_mode_css.py`, `scripts/dark_mode_contrast_scan.py`). Light and dark are **Streamlit's own themes**: `.streamlit/config.toml`
  defines `[theme.light]` and `[theme.dark]`, so Streamlit paints every surface (inputs, popovers, dialogs, open expanders) itself, in every state. Switch with the sidebar's **🌙 Dark mode** toggle (it stores the choice the way Streamlit's own Settings dialog does and reloads the page, because Streamlit
  reads the choice only when a page loads), or in the app menu (top right: Settings → Choose app theme: Light, Dark, or Use system setting, the default). The earlier checkbox's CSS override is gone: the override could only recolour
  text on surfaces Streamlit had already painted light, which is why those surfaces stayed white. `client.toolbarMode = "viewer"` hides the developer items (Deploy, Rerun, Clear cache) but keeps that menu;
  `"minimal"` would hide the theme switch too. A handful of Streamlit's light-theme colours are under WCAG AA's 4.5 : 1 (code and JSON syntax colours, green success text and metric deltas, red error text,
  60 %-opacity hint text, the chat avatar icon); their fixes apply to the light theme only (`ui/theme.py`: `LIGHT_ONLY_RULES`, scoped to `:root:not([data-mrs-theme="dark"])`, an attribute a small script in
  the sidebar's 1 px frame sets by reading the page's background colour). The unit tests check the config, the scoping and the colour arithmetic; the real measurement is a browser scan:
  `streamlit run scripts/dark_mode_gallery.py --server.port 8599`, then `python scripts/dark_mode_contrast_scan.py --port 8599` (add `--light` for light mode, `--dialog` for the Share-style modal; the scripts set
  the browser's colour scheme, which the default "Use system setting" theme follows; needs
  `pip install playwright && playwright install chromium`, in `requirements-dev.txt`). It computes the contrast of every visible text element (chart text, which is SVG, by its `fill`) in about twenty states (tabs, open
  dropdowns and popovers, hover, focus) and exits 1 if any is below 4.5 : 1 (disabled controls are exempt, as WCAG allows). Run it in both modes after touching `ui/theme.py` or the theme sections;
  add new component types to the gallery page. `python scripts/chart_text_overlap_scan.py --port 8599` does the same for chart layout: it measures the rendered tick labels, axis titles and subplot titles in both themes and fails if any overlap (unit tests can check a figure's spacing numbers but not what the browser draws). Restart the gallery before scanning: a Streamlit server left running from an earlier edit silently serves the old stylesheet.
- **Requirements stay in step with the code** (`tests/test_requirements_in_sync.py`): the suite fails if
  the code imports a package no requirements file declares, if `requirements.txt` lists one nothing imports (unless it is allow-listed with the reason), or if the
  optional-package registry (`modules/optional_deps.py`) and `requirements.txt` disagree.
- **Coverage floor:** `pytest` fails below 90% line coverage of `modules/`
  (measured: mid-90s). It exists to catch new code with no tests at all, not to
  chase 100%. Coverage uses `sys.monitoring` (`core = "sysmon"`), which reports the
  same lines as the default tracer at about a third of the overhead.
- **UI tests** (`tests/test_ui_smoke.py`) drive the real `app.py` through
  Streamlit's `AppTest`, with the SQLite databases redirected to a temp directory.
  Booting a page is slow, so read-only checks share one boot (`_shared_*_page`,
  never touched with a widget), a page's controls are tested together, and GIF
  buttons use the `gif_stub` recorder; the renderers themselves are tested for
  real elsewhere.
- **Hypothesis deadlines are disabled** (`tests/conftest.py`): SymPy's first call
  on a new expression is several times slower than later ones, so the default
  deadline failed at random without meaning anything.
- **Pre-commit hook** (optional, `.pre-commit-config.yaml`): runs the suite before
  each commit. It takes about two minutes, so you may prefer
  `pre-commit install --hook-type pre-push` with `stages: [pre-push]`. Skip it
  once with `git commit --no-verify`.
