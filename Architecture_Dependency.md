# Architecture: features and how they connect

This file is a **dependency map**. Every edge below was extracted from the actual `import` statements
(354 Python modules, excluding `tests/` and `scripts/`), not written from memory. In every diagram,
**an arrow `A --> B` means "A imports B"**, so arrows point from the dependent toward what it relies on.

The prose design rationale (why SymPy verifies the LLM, tool choices, the file-by-file map) lives in
`ARCHITECTURE.md`. This file answers a different question: *what depends on what?*

The block at the very end ("Generated snapshot") is rewritten by `python scripts/gen_import_graph.py --update-doc
Architecture_Dependency.md`. Everything above it is hand-written and describes intent; re-run the script after larger
refactors and compare.

---

## 1. The big picture: four layers

```mermaid
flowchart TD
    subgraph ENTRY["Entry points"]
        APP["app.py<br/>Streamlit"]
        CLI["cli.py<br/>solve / montecarlo / replay"]
        API["api_server.py<br/>FastAPI: /solve /curve-fit<br/>/equivalence /dimensional-analysis"]
    end

    subgraph UI["ui/ : pages and rendering only (Streamlit)"]
        SIDEBAR["sidebar + mode_nav<br/>history_panel, theme"]
        PAGES["ui/__init__.py PAGES<br/>lazy page dispatch"]
        WP["word_problem.py<br/>+ ui/results/*"]
        MODEPAGES["ui/&lt;mode&gt;.py<br/>one page per mode (38)"]
        UIHELP["shared UI helpers<br/>a11y, common, cache, safe,<br/>fragments, progress, share, exports"]
    end

    subgraph REG["Mode registry : declarative"]
        MODES["modules/modes/*.py<br/>one ModeSpec file per mode"]
        PLUG["plugins/*.py<br/>optional user modes"]
        MREG["mode_registry.py<br/>REGISTRY"]
        MSPEC["mode_spec.py<br/>ModeSpec (no imports)"]
    end

    subgraph CORE["modules/ : Streamlit-free logic"]
        SPINE["Verified-solve spine<br/>llm_client, equation_engine,<br/>verifier, solver, pipeline"]
        SCI["Science domains<br/>matrix, quantum, em, gr, ..."]
        SVC["Services<br/>history, exports, reports,<br/>router, next_steps, practice"]
        INFRA["Infrastructure<br/>timeout_utils, palette, gpu,<br/>db_util, optional_deps"]
    end

    EXT1[("LM Studio<br/>OpenAI-compatible API")]
    EXT2[("SQLite<br/>data/*.db")]

    APP --> SIDEBAR
    APP --> PAGES
    APP --> WP
    PAGES --> MODEPAGES
    PAGES --> MREG
    MODES --> MSPEC
    PLUG --> MSPEC
    MREG --> MSPEC
    MREG -. "discovers" .-> MODES
    MREG -. "discovers" .-> PLUG
    SIDEBAR --> MREG
    WP --> SPINE
    MODEPAGES --> SCI
    MODEPAGES --> SVC
    MODEPAGES --> UIHELP
    WP --> UIHELP
    CLI --> SPINE
    API --> SPINE
    SPINE --> INFRA
    SCI --> INFRA
    SVC --> SPINE
    SVC --> INFRA
    SPINE --> EXT1
    SVC --> EXT2
```

**Layer rules (verified):**

| Rule | Status |
|---|---|
| `modules/` never imports `ui/` or Streamlit | Holds: zero violations |
| `ui/` pages are imported lazily, on first use of their mode | Yes (`ui/__init__.py`) |
| `modes/*.py` import only `mode_spec` (declarations, no logic) | Yes |
| Top-level import cycles | **None** |
| Lazy (function-level) cycles | One: `verifier` ⇄ `optimization_utils` (see section 9) |

---

## 2. How a mode gets onto the screen

A mode is **one tiny file** declaring a `ModeSpec`. The sidebar, command palette, "Ask anything" router and
page dispatch table are all *derived* from the registry, so adding a mode never edits a shared file.

```mermaid
flowchart LR
    F1["modules/modes/&lt;mode&gt;.py<br/>MODE = ModeSpec(label, keywords,<br/>module, function, group, order)"]
    F2["plugins/&lt;yours&gt;.py"]
    R["mode_registry.REGISTRY<br/>(errors contained per file)"]
    SB["ui/mode_nav + sidebar<br/>grouped list"]
    CP["command_palette<br/>fuzzy search"]
    RT["router<br/>Ask anything"]
    PG["ui.PAGES<br/>label to page fn"]
    NS["next_steps<br/>What next? bar"]
    HC["health<br/>shows REGISTRY.errors"]
    PAGE["ui/&lt;mode&gt;.py<br/>page function"]

    F1 --> R
    F2 --> R
    R --> SB
    R --> CP
    R --> PG
    CP --> RT
    R --> NS
    R --> HC
    PG -- "imported on first<br/>selection" --> PAGE
    RT -- "go(route)" --> PG
    NS -- "go(route)" --> PG
```

Four sidebar groups, 39 modes in total:

| Group | Count |
|---|---|
| Solve | 14 |
| Science | 12 |
| Simulation labs | 5 |
| Tools | 8 |

A page function takes the LM Studio client only if its spec says `needs_client=True`. Five modes do:
**Batch solver, Problem chains, Extraction diff, Health check, Have I solved this?** (the Word problem
solver always does).

---

## 3. The verified-solve spine (the default mode and everything that reuses it)

This is the dependency core: the LLM translates and narrates, SymPy decides.

```mermaid
flowchart TD
    UIWP["ui/word_problem.py<br/>input, Solve button"]
    OCR["ocr.py<br/>image input"]
    PIPE["pipeline.run_pipeline()<br/>the ONE implementation of<br/>extract, verify, retry, steps"]
    LLM["llm_client.py<br/>LM Studio client"]
    SCHEMA["llm_schema.py<br/>pydantic validation of LLM JSON"]
    THINK["llm_thinking.py"]
    EQ["equation_engine.py<br/>text to SymPy Eq, ProblemModel"]
    VER["verifier.py<br/>structural + numeric + independent cross-check"]
    SOLV["solver.py<br/>compute_steps, narrate_steps"]
    SCEN["scenarios.py<br/>alternative applications (LLM)"]
    WS["workspace.py<br/>calculator memory"]
    RES["ui/results/*<br/>summary, steps, verify_tab,<br/>explore_tab, practice_tab,<br/>solutions, time_views, proof_card"]

    UIWP --> OCR
    UIWP --> PIPE
    UIWP --> RES
    PIPE --> LLM
    PIPE --> EQ
    PIPE --> VER
    PIPE --> SOLV
    PIPE --> SCEN
    PIPE --> WS
    LLM --> THINK
    EQ --> VECT["vector_utils"]
    EQ --> LLM
    EQ --> SCHEMA
    VER --> EQ
    VER --> LLM
    VER --> HELP["ode_utils, recurrence_utils,<br/>optimization_utils, units_checker,<br/>plausibility, domain_utils"]
    VER --> MATRIXV["matrix_utils<br/>(matrix problems)"]
    SOLV --> MATRIXV
    SOLV --> EQ
    SOLV --> VER
    SOLV --> ALG["algebra_rules, numerical_fallback,<br/>physical_validity, uncertainty"]
    SCEN --> LLM
```

**Who else reuses the spine instead of copying it:**

| Consumer | How it uses the spine |
|---|---|
| `batch_solver.py` | calls `pipeline.run_pipeline()` per problem |
| `cli.py`, `api_server.py` | call extract and verify directly (single un-retried attempt; the API also wraps curve-fit, equivalence, dimensional analysis) |
| `problem_sets.py`, `solve_compare.py` | use `solver` + `verifier` to produce and check answer keys (`grading.py` uses `verifier` + `equivalence`) |
| `history.py`, `project_bundle.py`, `proof_card.py` | persist and re-verify solved models |

**Optional "trust" layers on a solved problem** (all in the results view): `paranoid.py`,
`self_consistency.py`, `adversarial_testing.py` (re-verification variants), `step_explainer.py`,
`followup.py`, `tutor_mode.py`, `proof.py`, and `proof_card.py` + `provenance.py` for exportable proof-carrying
answers.

**Explore tab:** `dependency_graph`, `parameter_sweep`, `monte_carlo`, `sensitivity`, `error_propagation`,
`interval_arithmetic`, `goal_seek`, `plotter`, `plot_snapshot`, `parameter_morph`, `bifurcation`,
`time_uncertainty`, `motion_diagram`.

---

## 4. The science stack: what the domain modes build on

Each science mode is a *family* of `modules/<prefix>_*.py` files (logic, plots, links) plus a `ui/<mode>.py` page.
The shared bases below are what hold the family together.

```mermaid
flowchart TD
    subgraph BASE["Shared bases"]
        QC["quantum_common<br/>QuantumCheck, safe expression parser<br/>(imported by 55 modules)"]
        CC["cc_common / cc_hamiltonian /<br/>cc_convergence<br/>drift and conservation checks"]
        MC["matrix_core + matrix_framework<br/>Operation / OpResult"]
        EMC["em_common<br/>SI constants, quadrature"]
        GPU["gpu.py<br/>optional CuPy"]
        PAL["palette.py<br/>colour-blind-safe plots"]
    end

    MATRIX["Matrix workbench<br/>matrix_*"]
    QM["Quantum mechanics<br/>quantum_*"]
    QI["Quantum information<br/>qinfo_*"]
    OPT["Optics: transfer matrices<br/>optics_*"]
    EM["Electromagnetism<br/>em_*"]
    MECH["Analytical mechanics<br/>mech_*"]
    BAND["Band structure & topology<br/>band_*"]
    THERMO["Thermodynamics<br/>thermo_*"]
    SM["Statistical mechanics<br/>sm_*"]
    GR["General relativity<br/>gr_*"]
    REL["Special relativity & scattering<br/>rel_*"]
    FL["Fluids<br/>fl_*"]
    TENS["Tensor calculus"]
    PDE["PDE solver"]
    DYN["Dynamics & chaos lab"]
    WAVES["Waves & optics lab"]
    CIRC["Circuits & control lab"]
    SHOW["Visual showcase"]
    LAB["Numerics & verification lab"]
    RS["Research tools<br/>rs_*"]
    MCMC["Posterior sampling<br/>mcmc"]
    FIT["Curve fitting"]

    %% shared bases
    QM --> QC
    QI --> QC
    OPT --> QC
    EM --> QC
    MECH --> QC
    BAND --> QC
    THERMO --> QC
    SM --> QC
    GR --> QC
    REL --> QC
    FL --> QC
    DYN --> QC
    WAVES --> QC
    CIRC --> QC
    RS --> QC
    MATRIX --> QC

    EM --> CC
    MECH --> CC
    BAND --> CC
    THERMO --> CC
    REL --> CC
    DYN --> CC
    LAB --> CC

    %% matrix workbench is the linear-algebra service
    QI --> MATRIX
    OPT --> MATRIX
    EM --> MATRIX
    MECH --> MATRIX
    BAND --> MATRIX
    THERMO --> MATRIX
    REL --> MATRIX
    FL --> MATRIX
    MATRIX --> MC

    %% cross-domain
    MECH --> EMC
    EM --> EMC
    MECH --> EM
    EM --> TENS
    REL --> TENS
    SM --> GR
    DYN --> SM
    SHOW --> SM
    LAB --> GR
    LAB --> SM
    LAB --> PDE
    RS --> MCMC
    RS --> FIT
    MCMC --> FIT
    FL --> DA["dimensional_analysis<br/>units_checker"]
    LAB --> DA

    %% accelerators and plots
    EM --> GPU
    SM --> GPU
    DYN --> GPU
    WAVES --> GPU
    SHOW --> GPU
    QM --> PAL
    EM --> PAL
```

Reading the graph:

- **`quantum_common` is the real foundation**, not just the quantum modes' helper. 55 other modules import it for the
  `QuantumCheck` pattern ("every numerical result ships with the checks that must hold if it is right") and the safe
  parser that replaces `eval`.
- **The Matrix workbench is a service** for the physics modes (quantum information, optics, EM, mechanics, band
  structure, thermodynamics, relativity, fluids), reached through each family's `*_links.py` file so a result can be
  sent to the workbench and back.
- **`cc_*` (cross-cutting numerics)** supplies conservation/drift monitors and convergence studies. Those are the
  "built-in check" in the EM, mechanics, band, thermo, relativity and dynamics families, and the Numerics &
  verification lab is its front end.
- **`mech` reaches into `em`** through `em_common` (shared constants and quadrature). It is the one place a mode
  family depends on another family's helper.
- **`sm_partition` and `sm_stochastic` import `gr_metrics`**, so statistical mechanics depends on the GR family's
  numerical helpers, which is why `sm_*` shows an edge to GR above.

---

## 5. Cross-mode navigation: the "What next?" layer

Navigation between modes is itself a dependency chain, separate from the math:

```mermaid
flowchart LR
    RESULT["any result"] --> UINS["ui/next_steps.py<br/>What next? bar"]
    UINS --> NS["modules/next_steps.py<br/>suggests moves from what the<br/>result IS"]
    NS --> MR["mode_registry"]
    NS --> PSETS["problem_sets<br/>(make a practice set)"]
    UINS --> PRAC["practice.py"]

    ML["matrix_links.py"] --> NS
    BL["band_links"] --> ML
    EL["em_links"] --> ML
    FLL["fl_links"] --> ML
    ML2["mech_links"] --> ML
    RL["rel_links"] --> ML
    TL["thermo_links"] --> ML
    RSL["rs_links"] --> NS

    ASK["sidebar Ask anything"] --> ROUTER["router.py"]
    ROUTER --> CP["command_palette"]
    CP --> MR
    ROUTER --> CHEM["chemistry"]
    ASK --> ROUTE["ui/routing.go()"]
    BANNER["word problem: mode-suggestion banner"] --> ROUTE
    ROUTE --> ROUTER
    ROUTE --> MR
```

Every `*_links.py` ends at `next_steps`, so a new family gets "What next?" suggestions by adding one links file.

---

## 6. Persistence, history and the learning loop

```mermaid
flowchart TD
    DBU["db_util.ClosingConnection<br/>+ db_migrations<br/>(versioned schema)"]
    HIST["history.py<br/>history.db"]
    CHAINS["chains.py<br/>chains.db"]
    TPL["templates.py"]
    SETP["settings_profiles.py"]
    PRAC["practice.py<br/>spaced repetition"]
    RECALL["recall.py<br/>Have I solved this?<br/>(LM Studio embeddings)"]
    CIDX["concept_index.py<br/>concept tags"]
    SIM["similarity.py"]
    PSET["problem_sets.py"]
    PLIB["problem_library.py<br/>starter problems"]
    SCMP["solve_compare.py"]
    JRNL["research_journal.py"]
    BUNDLE["project_bundle.py<br/>export / import"]

    HIST --> DBU
    CHAINS --> DBU
    TPL --> DBU
    SETP --> DBU
    PRAC --> DBU
    RECALL --> DBU
    HIST --> CIDX
    HIST --> SIM
    RECALL --> HIST
    RECALL --> SIM
    PRAC --> PSET
    PRAC --> PLIB
    PSET --> SCMP
    SCMP --> HIST
    JRNL --> CIDX
    BUNDLE --> HIST
    BUNDLE --> CHAINS
```

The three layers stack as **history, problem sets (verified variants), practice (review schedule)**, with
`recall` searching the same history by embedding similarity.

---

## 7. Export and reporting

```mermaid
flowchart LR
    UISH["ui/share.py<br/>Share / export dialog"] --> UIEX["ui/exports.py<br/>ExportContext, cached downloads"]
    UISH --> CARD["answer_card.py<br/>one-image answer card"]
    UISH --> STXT["share_text.py<br/>copy as LaTeX/text"]
    UIEX --> REXP["report_export.py"]
    UIEX --> SEXT["session_extras.py"]
    REXP --> RCON["report_content.py"]
    REXP --> RHTML["report_html.py"]
    REXP --> RTEX["report_tex.py"]
    REXP --> ROFF["report_office.py<br/>Office formats"]
    REXP --> RTHEME["report_theme.py<br/>lab / homework / one-page"]
    REXP --> EXPR["exporter.py<br/>CSV, Excel, PDF, Markdown"]
    EXPR --> BATCH["batch_solver"]
    CARD --> PCARD["proof_card.py"]
    PCARD --> PROV["provenance.py"]
    PCARD --> BUNDLE["project_bundle<br/>(replayable bundle)"]
    SEXT --> FUP["followup.py"]
    REXP --> PLT["plotter, sensitivity,<br/>unit_conversion"]
    NBX["notebook_export.py<br/>cc_notebook.py"] --> CODEX["code_export.py"]
    CODEX --> ODEU["ode_utils, recurrence_utils,<br/>uncertainty"]
    RSTEPS["ui/results/steps.py"] --> NBX
```

Optional heavy dependencies (system LaTeX, Office libs, kaleido) are isolated behind `optional_deps.py`, so a
missing package disables one export format and not the app.

---

## 8. Feature catalogue

"Foundation" = the other modules the family depends on, from the graphs above. Every page also uses the shared UI
helpers (`a11y`, `common`, `theme`, `safe`, `cache`) and the plot palette, so those are not repeated.

### Solve

| Mode | Page | Core modules | Foundation / links |
|---|---|---|---|
| Word problem solver (default) | `ui.word_problem` + `ui/results/*` | `pipeline`, `verifier`, `solver`, `scenarios`, `step_explainer` | LM Studio; `equation_engine`; `history`; everything in section 3 |
| Curve fitting | `ui.curve_fitting` | `curve_fitting`, `statistical_inference` | feeds MCMC and research tools |
| Check equivalence | `ui.equivalence` | `equivalence`, `proof` | |
| Batch solver | `ui.batch` | `batch_solver`, `exporter` | `pipeline`; LM Studio |
| Problem chains | `ui.chains` | `chains`, `chain_flow` | `chains.db`; LM Studio |
| Compare solves | `ui.compare` | `solve_compare`, `compare_plots` | `history`, `verifier` |
| Dimensional analysis | `ui.dimensional` | `dimensional_analysis`, `units_checker` | reused by Fluids and the Numerics lab |
| Transforms & series | `ui.transforms_series` | `transforms`, `series_asymptotics`, `series_animation` | reused by Numerics lab |
| PDE solver | `ui.pde` | `pde_field`, `pde_utils` | reused by Numerics lab |
| Tensor calculus | `ui.tensor` | `tensor_calculus` | reused by EM and Special relativity |
| Matrix workbench | `ui.matrix` (+ inputs, results, arrays) | `matrix_*` (ops, decomp, ODE, calc, arrays, steps) | `quantum_common`; **service for 8 physics families** |
| Discover equations | `ui.discover` | `discover`, `discover_plots` | also used by Chemistry (kinetics) |
| Posterior sampling (MCMC) | `ui.posterior` | `mcmc`, `mcmc_plots` | `curve_fitting` |
| Geometry | `ui.geometry` | `geometry_solver` | also called from the results view |

### Science

| Mode | Page | Core modules | Foundation / links |
|---|---|---|---|
| Quantum mechanics | `ui.quantum` | `quantum_1d`, `_dynamics`, `_operators`, `_qubits`, `_perturbation` | **`quantum_common`** |
| Quantum information | `ui.qinfo` | `qinfo_core`, `_channels`, `_lindblad` | Matrix workbench, `quantum_common` |
| Statistical mechanics | `ui.statmech` | `sm_partition`, `_lattice`, `_meanfield`, `_distributions`, `_stochastic`, `_randommatrix` | `gpu`, `gr_metrics`, `sm_common` |
| Thermodynamics | `ui.thermo` | `thermo_potentials`, `_eos`, `_cycles` | `cc_*`, Matrix (`thermo_links`), `quantum_common` |
| Fluids | `ui.fluids` | `fl_flows`, `_boundary`, `_potential`, `_waves`, `_dimless` | Matrix (`fl_links`), `dimensional_analysis` |
| General relativity | `ui.relativity` | `gr_metrics`, `_curvature`, `_geodesics`, `_cones`, `_waves`, `_potential`, `_transforms` | `quantum_common`; imported by `sm_*` and the Numerics lab |
| Special relativity & scattering | `ui.special_relativity` | `rel_lorentz`, `_kinematics`, `_scatter` | Matrix (`rel_links`), `cc_*`, `tensor_calculus` |
| Analytical mechanics | `ui.mech` (+ sub-tabs) | `mech_common`, `_poisson`, `_modes`, `_rigid`, `_constraints` | `cc_hamiltonian`, `em_common`, Matrix (`mech_links`) |
| Band structure & topology | `ui.band` | `band_tb`, `_topology`, `_kp`, `_plots` | Matrix (`band_links`), `cc_*`, `quantum_common` |
| Electromagnetism & fields | `ui.em` + 3 tab files | `em_statics`, `_multipoles`, `_boundary`, `_images`, `_energy`, `_radiation`, `_maxwell` | Matrix (`em_links`), `cc_*`, `tensor_calculus`, `gpu` |
| Chemistry | `ui.chemistry` | `chemistry`, `chemistry_plots` | `discover`; `router` imports it |
| Optics: transfer matrices | `ui.optics` | `optics_rays`, `_polarization`, `_films` | Matrix workbench, `quantum_common` |

### Simulation labs

| Mode | Page | Core modules | Foundation / links |
|---|---|---|---|
| Waves & optics lab | `ui.waves` | `waves`, `waves_plots` | `gpu`, `answer_card` |
| Dynamics & chaos lab | `ui.dynamics` | `dynamics`, `dynamics_plots` | `cc_common`, `sm_common`, `gpu`, `answer_card` |
| Circuits & control lab | `ui.circuits` | `circuits`, `circuits_plots` | `answer_card` |
| Numerics & verification lab | `ui.lab` | `cc_conservation`, `_convergence`, `_hamiltonian`, `_nondim`, `_limits`, `_crossval`, `_notebook` | **front end for `cc_*`**; touches GR, stat-mech, PDE, series, dimensional analysis |
| Visual showcase | `ui.showcase` | `showcase`, `showcase_plots` | `sm_lattice`, `sm_meanfield`, `gpu` |

### Tools

| Mode | Page | Core modules | Foundation / links |
|---|---|---|---|
| Research tools | `ui.research` | `rs_ingest`, `_sensitivity`, `_bayes_verify`, `_spectral`, `_digitize`, `_claims`, `_backend`, `_units` | `mcmc`, `statistical_inference`, optional JAX |
| Extraction diff | `ui.extraction_diff` | `extraction_diff`, `similarity` | LM Studio |
| Have I solved this? | `ui.recall` | `recall`, `router` | `history`, LM Studio embeddings |
| Problem sets | `ui.problem_sets` | `problem_sets`, `problem_library` | `solve_compare`, `history` |
| Practice & mastery | `ui.practice` | `practice` | `problem_sets`, `db_util` |
| Research journal | `ui.journal` | `research_journal`, `concept_index` | `history` |
| Health check | `ui.health` | `health` | reads `REGISTRY.errors`, `gpu`, `optional_deps`, `history`, LM Studio |
| Quick start | `ui.quick_start` | none | only jumps to other modes (`routing`) |

---

## 9. Hubs, fragile spots and what the scan found

**Most depended-on modules (fan-in, incl. function-level imports):**

| Module | Imported by | Role |
|---|---|---|
| `quantum_common` | 69 | check pattern and safe parser for every science family |
| `equation_engine` | 66 | parse and represent problems; the spine's data model |
| `mode_spec` | 41 | declarations (39 modes, `mode_registry`, `plugins`) |
| `ui.a11y` | 40 | every chart goes through `show_figure` |
| `timeout_utils` | 39 | bounds on every long SymPy/numeric call |
| `verifier` | 33 | correctness gate used by solve, sets, chains, history |
| `ui.common` | 31 | upload guard, snapshot and download buttons |
| `llm_client` | 30 | the only door to LM Studio |
| `palette` | 27 | colour-blind-safe, theme-aware plots |
| `cc_common` | 24 | drift and conservation reports |
| `matrix_core` | 21 | the matrix input/output layer |

**Consequences for change:**

- Changing `equation_engine`, `verifier` or `quantum_common` touches almost everything. These need the
  hash-seed-matrix CI most.
- `llm_client` being a single door means swapping the local model or server is a one-file change.
- Only **14 modules** import `llm_client` directly (the spine, batch, recall, health and diagnosis), and only
  six modes pass the client to their page (the five listed in section 2 plus the default Word problem solver).

**Findings:**

1. **No top-level import cycles.**
2. **One lazy cycle:** `verifier` ⇄ `optimization_utils`. The import sits inside a function so it works, but if
   either side ever moves it to module level it will break at import time.
3. **`ui/*.py` pages show as "never imported"** in a static scan because they are loaded through
   `importlib` from the registry. `tests/test_app_modes.py` covers this by importing every `PAGE_TARGETS`
   entry.
4. **Cross-family edges worth knowing:** `mech → em` (via `em_common`), `sm → gr` (via `gr_metrics`),
   `dyn → sm` (via `sm_common`), `cc → gr, sm, pde, quantum, series_asymptotics, dimensional_analysis`. These are the
   places where editing one family can break another.
5. **`modes/` is the only fully declarative layer:** a failing mode file is skipped and reported on the Health
   check instead of taking the app down.

---

## 10. Adding a feature: where it plugs in

| You are adding | Create | It connects automatically to |
|---|---|---|
| A new mode | `modules/modes/<name>.py` with `MODE = ModeSpec(...)` and `ui/<name>.py` | sidebar, palette, router, dispatch, Health check |
| A user-only mode | `plugins/<name>.py` | same (git-ignored) |
| A science family | `modules/<prefix>_*.py` + `ui/<name>.py` | build on `quantum_common` (checks) and `cc_*` (drift checks) |
| "What next?" links | `<prefix>_links.py` ending at `next_steps` | the What next? bar; reach Matrix via `matrix_links` |
| A matrix operation | one `Operation` + function in the framework | the workbench list, steps, exports |
| An export format | a `report_*.py` renderer behind `report_export` | Share dialog |

## Generated snapshot

<!-- import-graph:start -->
<!-- Generated by scripts/gen_import_graph.py --update-doc. Edit the script, not this block. -->

- **Modules scanned:** 354 (top-level import edges: 1223, lazy: 100)
- **Top-level import cycles:** none
- **Lazy-only cycles:** `modules.optimization_utils` ⇄ `modules.verifier`

| Module | Imported by |
|---|---|
| `modules.quantum_common` | 69 |
| `modules.equation_engine` | 66 |
| `modules.mode_spec` | 41 |
| `ui.a11y` | 40 |
| `modules.timeout_utils` | 39 |
| `modules.verifier` | 33 |
| `ui.common` | 31 |
| `modules.llm_client` | 30 |
| `modules.palette` | 27 |
| `modules.cc_common` | 24 |
| `modules.matrix_core` | 21 |
| `ui.next_steps` | 19 |

Family-level dependency graph (infrastructure helpers omitted; `A --> B` means A imports B):

```mermaid
flowchart LR
    adversarial_testing --> plausibility
    adversarial_testing --> verifier
    answer_card --> proof_card
    answer_copy --> code_export
    answer_copy --> share_text
    answer_copy --> verifier
    band --> crosscut
    band --> matrix
    band --> quantum
    batch_solver --> pipeline
    batch_solver --> solver
    batch_solver --> verifier
    chains --> verifier
    circuits --> quantum
    code_export --> ode_utils
    code_export --> recurrence_utils
    code_export --> uncertainty
    concept_index --> named_formulas
    crosscut --> dimensional_analysis
    crosscut --> gr
    crosscut --> notebook_export
    crosscut --> pde
    crosscut --> quantum
    crosscut --> series_asymptotics
    crosscut --> statmech
    crosscut --> units_checker
    dimensional_analysis --> units_checker
    dynamics --> crosscut
    dynamics --> gpu
    dynamics --> quantum
    dynamics --> statmech
    em --> crosscut
    em --> gpu
    em --> matrix
    em --> quantum
    em --> tensor_calculus
    exporter --> batch_solver
    exporter --> report
    exporter --> solver
    exporter --> verifier
    fluids --> dimensional_analysis
    fluids --> matrix
    fluids --> quantum
    fluids --> units_checker
    followup --> uncertainty
    followup --> verifier
    goal_seek --> numerical_fallback
    gr --> quantum
    grading --> equivalence
    grading --> verifier
    health --> gpu
    health --> history
    health --> practice
    health --> solve_compare
    health --> templates
    history --> concept_index
    history --> solver
    history --> verifier
    matrix --> quantum
    mech --> crosscut
    mech --> em
    mech --> matrix
    mech --> quantum
    motion_diagram --> verifier
    notebook_export --> code_export
    notebook_export --> solver
    ode_trajectories --> ode_utils
    optics --> matrix
    optics --> quantum
    optimization_utils --> verifier
    parameter_morph --> series_animation
    paranoid --> verifier
    pipeline --> scenarios
    pipeline --> solver
    pipeline --> verifier
    practice --> problem_library
    practice --> problem_sets
    problem_sets --> solve_compare
    project_bundle --> chains
    project_bundle --> history
    project_bundle --> solver
    project_bundle --> verifier
    proof --> equivalence
    proof --> recurrence_utils
    proof_card --> project_bundle
    proof_card --> solve_compare
    proof_card --> verifier
    qinfo --> matrix
    qinfo --> quantum
    recall --> history
    rel --> crosscut
    rel --> matrix
    rel --> quantum
    rel --> tensor_calculus
    report --> exporter
    report --> matrix
    report --> proof_card
    report --> sensitivity
    report --> share_text
    report --> solver
    report --> unit_conversion
    report --> verifier
    research --> mcmc
    research --> quantum
    research --> statistical_inference
    research_journal --> concept_index
    research_journal --> solver
    research_journal --> verifier
    router --> chemistry
    router --> command_palette
    self_consistency --> verifier
    sensitivity --> uncertainty
    series_animation --> series_asymptotics
    session_extras --> followup
    session_extras --> report
    share_text --> solver
    share_text --> verifier
    showcase --> gpu
    showcase --> statmech
    solve_compare --> history
    solve_compare --> plausibility
    solve_compare --> solver
    solve_compare --> verifier
    solver --> algebra_rules
    solver --> matrix
    solver --> numerical_fallback
    solver --> ode_utils
    solver --> optimization_utils
    solver --> physical_validity
    solver --> recurrence_utils
    solver --> uncertainty
    solver --> verifier
    statistical_inference --> curve_fitting
    statmech --> gpu
    statmech --> gr
    statmech --> quantum
    step_explainer --> solver
    thermo --> crosscut
    thermo --> matrix
    thermo --> quantum
    time_uncertainty --> interval_arithmetic
    time_uncertainty --> ode_utils
    tutor_mode --> verifier
    unit_conversion --> units_checker
    verifier --> domain_utils
    verifier --> matrix
    verifier --> ode_utils
    verifier --> optimization_utils
    verifier --> plausibility
    verifier --> recurrence_utils
    verifier --> units_checker
    waves --> gpu
    waves --> quantum
```
<!-- import-graph:end -->
