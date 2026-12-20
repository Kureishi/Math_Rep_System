"""Scan the project's imports and report how its modules depend on each other.  Standard library only.

Every edge comes from a real `import` statement (found with `ast`, nothing is imported or run), so the report
cannot drift from the code the way a hand-drawn diagram does.

    python scripts/gen_import_graph.py                    print a summary: sizes, hubs, cycles, unreferenced modules
    python scripts/gen_import_graph.py --check            same, and exit 1 if a TOP-LEVEL import cycle exists (CI)
    python scripts/gen_import_graph.py --json graph.json  write the module-level graph
    python scripts/gen_import_graph.py --mermaid          print the family-level dependency graph as Mermaid
    python scripts/gen_import_graph.py --update-doc Architecture_Dependency.md
                                                          rewrite the block between the two marker comments
                                                          (<!-- import-graph:start --> ... <!-- import-graph:end -->)

An arrow A --> B always means "A imports B".

Two kinds of import edge are tracked.  A TOP-LEVEL import runs when the module loads; a LAZY one sits inside a
function and runs on first call.  A cycle made only of lazy imports works but breaks if one of them is ever moved
to module level, so `--check` fails only on top-level cycles and the report still lists the lazy ones.

Pages in ui/ and the files in modules/modes/ and plugins/ are loaded by name through the mode registry, so a
static scan sees nothing importing them.  They are matched against the `module=` strings in the mode declarations
and are not reported as unreferenced.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "math_rep"
SRC = ROOT / PACKAGE          # everything the project ships; module names below are short, relative to it ("modules.verifier", "ui.matrix", "app")
SKIP_DIRS = {".git", ".github", ".venv", "venv", "env", "__pycache__", "node_modules", "build", "dist",
             "tests", "scripts", "data", ".mypy_cache", ".pytest_cache", ".hypothesis"}
ENTRY_POINTS = {"app", "cli", "api_server", "launcher", "__main__"}   # launcher is the `math-rep` console script from pyproject.toml
# Referenced only from scripts/ (which this scan skips), so they look unused from the app's side.
KNOWN_SCRIPT_ONLY = {"ui.build_stamp"}
START_MARK = "<!-- import-graph:start -->"
END_MARK = "<!-- import-graph:end -->"

# Module-name prefix -> family, so the 300-odd modules collapse into a readable graph.  A module that matches no
# prefix is its own family.  Order matters only where one prefix starts with another (none do today).
FAMILY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("band_", "band"), ("cc_", "crosscut"), ("em_", "em"), ("fl_", "fluids"), ("gr_", "gr"),
    ("matrix_", "matrix"), ("mech_", "mech"), ("optics_", "optics"), ("qinfo_", "qinfo"),
    ("quantum_", "quantum"), ("rel_", "rel"), ("rs_", "research"), ("sm_", "statmech"),
    ("thermo_", "thermo"), ("report_", "report"), ("llm_", "llm"), ("chemistry", "chemistry"),
    ("circuits", "circuits"), ("dynamics", "dynamics"), ("waves", "waves"), ("mcmc", "mcmc"),
    ("pde_", "pde"), ("discover", "discover"), ("showcase", "showcase"), ("compare_", "solve_compare"),
)
# Helpers every family uses.  Drawing them would turn the family graph into a hairball, so they are left out of the
# Mermaid output (they still count in fan-in and in the JSON).
INFRA_FAMILIES = {
    "equation_engine", "timeout_utils", "palette", "progress", "next_steps", "app_logging", "modules", "llm",
    "optional_deps", "latex_text", "plotter", "plot_snapshot", "plot_params", "plot_selection", "mode_registry",
    "mode_spec", "chain_flow", "vector_utils", "workspace", "db_util", "db_migrations", "similarity", "provenance",
    "config",
}


@dataclass
class ImportGraph:
    """module name -> the modules it imports at top level and the ones it imports inside functions."""
    top: dict[str, set[str]] = field(default_factory=dict)
    lazy: dict[str, set[str]] = field(default_factory=dict)
    paths: dict[str, Path] = field(default_factory=dict)
    registry_pages: set[str] = field(default_factory=set)

    def modules(self) -> list[str]:
        return sorted(self.top)

    def deps(self, module: str) -> set[str]:
        """Everything `module` imports, top-level or lazy."""
        return self.top.get(module, set()) | self.lazy.get(module, set())


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _short(name: str) -> str:
    """`math_rep.modules.verifier` -> `modules.verifier`; the bare package name -> "" (it is no module of ours)."""
    if name == PACKAGE:
        return ""
    return name[len(PACKAGE) + 1:] if name.startswith(PACKAGE + ".") else name


def _source_files() -> list[Path]:
    found: list[Path] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).parts
        if any(part in SKIP_DIRS or part.startswith(".") for part in rel[:-1]) or rel == ("__init__.py",):
            continue
        found.append(path)
    return found


def _targets(node: ast.Import | ast.ImportFrom, module: str, is_package: bool) -> list[str]:
    """Every dotted name an import statement could refer to (a package, or a submodule of it)."""
    if isinstance(node, ast.Import):
        return [_short(alias.name) for alias in node.names]
    base = _short(node.module or "") if not node.level else (node.module or "")
    if node.level:
        package = module.split(".") if is_package else module.split(".")[:-1]
        package = package[: len(package) - (node.level - 1)]
        base = ".".join(package + ([base] if base else []))
    # `from math_rep import cli` names the package, so each imported name is a submodule of it
    return [base] + [f"{base}.{alias.name}" if base else alias.name for alias in node.names]


def _collect(tree: ast.AST, module: str, is_package: bool, known: set[str]) -> tuple[set[str], set[str]]:
    top: set[str] = set()
    lazy: set[str] = set()

    def walk(node: ast.AST, inside_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                for target in _targets(child, module, is_package):
                    if target in known and target != module:
                        (lazy if inside_function else top).add(target)
            walk(child, inside_function or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)))

    walk(tree, False)
    return top, lazy


def _declared_pages(path: Path) -> set[str]:
    """The `module="..."` strings a mode-declaration file passes to ModeSpec(...)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()
    pages: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "module" and isinstance(keyword.value, ast.Constant) \
                        and isinstance(keyword.value.value, str) and keyword.value.value:
                    pages.add(keyword.value.value)
    return pages


def build_graph() -> ImportGraph:
    files = _source_files()
    graph = ImportGraph()
    names = {path: _module_name(path) for path in files}
    known = set(names.values())
    for path, module in names.items():
        graph.paths[module] = path
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError) as exc:
            print(f"warning: could not parse {path.relative_to(ROOT)}: {exc}", file=sys.stderr)
            graph.top[module], graph.lazy[module] = set(), set()
            continue
        graph.top[module], graph.lazy[module] = _collect(tree, module, path.name == "__init__.py", known)
        if module.startswith(("modules.modes.", "plugins.")):
            graph.registry_pages |= _declared_pages(path)
    return graph


# ---------------------------------------------------------------- analysis

def family(module: str) -> str:
    if module.startswith(("modules.modes", "plugins")):
        return "modes"
    prefix = module.split(".")[0]
    name = module.split(".")[-1]
    if prefix not in ("modules", "ui"):
        return name
    for start, fam in FAMILY_PREFIXES:
        if name.startswith(start):
            return fam
    return name


def find_cycles(edges: dict[str, set[str]]) -> list[list[str]]:
    """Strongly connected components with more than one module (iterative Tarjan, so deep graphs cannot overflow)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0
    for root in sorted(edges):
        if root in index:
            continue
        work: list[tuple[str, list[str]]] = [(root, sorted(edges.get(root, ())))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, pending = work[-1]
            if pending:
                nxt = pending.pop()
                if nxt not in edges:
                    continue
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, sorted(edges.get(nxt, ()))))
                elif nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1:
                    components.append(sorted(component))
    return sorted(components)


def fan_in(graph: ImportGraph) -> Counter[str]:
    counts: Counter[str] = Counter()
    for module in graph.modules():
        for target in graph.deps(module):
            counts[target] += 1
    return counts


def unreferenced(graph: ImportGraph) -> list[str]:
    """Modules nothing imports and nothing loads by name (candidates for dead code)."""
    imported: set[str] = set()
    for module in graph.modules():
        imported |= graph.deps(module)
    result = []
    for module in graph.modules():
        if module in imported or module in ENTRY_POINTS or module in graph.registry_pages or module in KNOWN_SCRIPT_ONLY:
            continue
        if module.startswith(("modules.modes.", "plugins.")) or module in ("modules.modes", "plugins"):
            continue
        result.append(module)
    return result


def family_edges(graph: ImportGraph) -> dict[str, set[str]]:
    """family -> the other families it imports (infrastructure families and the package roots left out)."""
    edges: dict[str, set[str]] = defaultdict(set)
    for module in graph.modules():
        if not module.startswith("modules.") or module.startswith("modules.modes"):
            continue
        source = family(module)
        if source in INFRA_FAMILIES:
            continue
        for target in graph.deps(module):
            if not target.startswith("modules.") or target.startswith("modules.modes"):
                continue
            dest = family(target)
            if dest != source and dest not in INFRA_FAMILIES:
                edges[source].add(dest)
    return dict(edges)


def mermaid_family_graph(graph: ImportGraph) -> str:
    edges = family_edges(graph)
    lines = ["flowchart LR"]
    for source in sorted(edges):
        for dest in sorted(edges[source]):
            lines.append(f"    {source} --> {dest}")
    return "\n".join(lines)


def summary(graph: ImportGraph) -> str:
    top_cycles = find_cycles(graph.top)
    all_cycles = find_cycles({m: graph.deps(m) for m in graph.modules()})
    lazy_only = [c for c in all_cycles if c not in top_cycles]
    hubs = [(m, n) for m, n in fan_in(graph).most_common(40) if m not in ("modules", "ui", "config")][:12]
    n_top = sum(len(v) for v in graph.top.values())
    n_lazy = sum(len(v) for v in graph.lazy.values())
    out = [
        f"Modules scanned: {len(graph.modules())}  (top-level import edges: {n_top}, lazy edges: {n_lazy})",
        f"Mode pages loaded by name through the registry: {len(graph.registry_pages)}",
        "",
        "Most depended-on modules (how many modules import each):",
        *(f"  {n:>4}  {m}" for m, n in hubs),
        "",
        f"Top-level import cycles: {len(top_cycles)}",
        *(f"  {' <-> '.join(c)}" for c in top_cycles),
        f"Lazy-only import cycles: {len(lazy_only)}",
        *(f"  {' <-> '.join(c)}" for c in lazy_only),
        "",
        "Modules nothing imports and no mode declaration loads:",
        *(f"  {m}" for m in unreferenced(graph)),
    ]
    if not unreferenced(graph):
        out.append("  (none)")
    return "\n".join(out)


def markdown_block(graph: ImportGraph) -> str:
    """The generated section for the documentation file."""
    top_cycles = find_cycles(graph.top)
    all_cycles = find_cycles({m: graph.deps(m) for m in graph.modules()})
    lazy_only = [c for c in all_cycles if c not in top_cycles]
    hubs = [(m, n) for m, n in fan_in(graph).most_common(40) if m not in ("modules", "ui", "config")][:12]
    lines = [
        START_MARK,
        "<!-- Generated by scripts/gen_import_graph.py --update-doc. Edit the script, not this block. -->",
        "",
        f"- **Modules scanned:** {len(graph.modules())} "
        f"(top-level import edges: {sum(len(v) for v in graph.top.values())}, "
        f"lazy: {sum(len(v) for v in graph.lazy.values())})",
        f"- **Top-level import cycles:** {len(top_cycles) or 'none'}",
        f"- **Lazy-only cycles:** "
        + ("none" if not lazy_only else "; ".join(" ⇄ ".join(f"`{m}`" for m in c) for c in lazy_only)),
        "",
        "| Module | Imported by |", "|---|---|",
        *(f"| `{m}` | {n} |" for m, n in hubs),
        "",
        "Family-level dependency graph (infrastructure helpers omitted; `A --> B` means A imports B):",
        "",
        "```mermaid",
        mermaid_family_graph(graph),
        "```",
        END_MARK,
    ]
    return "\n".join(lines)


def update_doc(graph: ImportGraph, doc: Path) -> None:
    text = doc.read_text(encoding="utf-8")
    block = markdown_block(graph)
    if START_MARK in text and END_MARK in text:
        head, rest = text.split(START_MARK, 1)
        _, tail = rest.split(END_MARK, 1)
        new = head + block + tail
    else:
        new = text.rstrip("\n") + "\n\n## Generated snapshot\n\n" + block + "\n"
    doc.write_text(new, encoding="utf-8")


def to_json(graph: ImportGraph) -> dict[str, dict[str, list[str]]]:
    return {m: {"top": sorted(graph.top[m]), "lazy": sorted(graph.lazy[m])} for m in graph.modules()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report how the project's modules import each other.")
    parser.add_argument("--json", metavar="PATH", help="write the module-level graph as JSON")
    parser.add_argument("--mermaid", action="store_true", help="print the family-level graph as Mermaid")
    parser.add_argument("--update-doc", metavar="FILE", help="rewrite the generated block in a Markdown file")
    parser.add_argument("--check", action="store_true", help="exit 1 if a top-level import cycle exists")
    args = parser.parse_args(argv)

    graph = build_graph()
    if args.json:
        Path(args.json).write_text(json.dumps(to_json(graph), indent=1), encoding="utf-8")
    if args.update_doc:
        update_doc(graph, Path(args.update_doc))
    if args.mermaid:
        print(mermaid_family_graph(graph))
    if not (args.mermaid or args.json or args.update_doc) or args.check:
        print(summary(graph))
    if args.check and find_cycles(graph.top):
        print("\nFAIL: a top-level import cycle exists.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
