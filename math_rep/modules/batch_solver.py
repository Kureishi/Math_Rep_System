"""
Worksheet/batch mode: solve a whole problem set -- pasted as multiple
problems, or a folder of photographed problems -- in one pass, producing
one combined report instead of requiring someone to run each problem
through the app individually and reassemble the results by hand. This
is a natural fit for a local tool with file access; it's the kind of
thing that's awkward for a per-query web calculator to offer at all.

Runs each problem through modules/pipeline.py's run_pipeline() -- the
same single implementation of extract -> verify -> retry -> compute_steps
the interactive app uses (this module used to carry a hand-mirrored copy
of that loop, back when the app's version was inline Streamlit script
code that couldn't be imported). Narration and scenario generation
are skipped by default (each is its own LLM round trip per problem;
across a whole batch that adds up, and neither changes whether a
problem's math is right), but can be turned on for a smaller batch
where the extra polish is worth the wait.
"""
from dataclasses import dataclass, field
import io
import re

from math_rep.modules.equation_engine import ProblemModel
from math_rep.modules.llm_client import LMStudioClient, LLMOutputError
from math_rep.modules.pipeline import run_pipeline
from math_rep.modules.verifier import VerificationReport
from math_rep.modules.solver import SolutionStep

_NUMBERED_ITEM = re.compile(r"^\s*(?:\d+[.)]|Problem\s+\d+[:.]?)\s+", re.IGNORECASE | re.MULTILINE)


@dataclass
class BatchItemResult:
    index: int
    problem_text: str
    model: ProblemModel | None = None
    report: VerificationReport | None = None
    steps: dict[str, list[SolutionStep]] = field(default_factory=dict)
    retries: int = 0
    error: str | None = None  # set instead of the above on total failure


def split_batch_text(raw_text: str) -> list[str]:
    """Splits pasted/extracted batch text into individual problems.
    Tried in order (first match wins, since each is a stronger signal
    than the next): a numbered-list pattern ("1. ...", "2) ...",
    "Problem 3: ...") -- the most common structure for a worksheet
    (typed OR extracted from a PDF, where blank-line spacing between
    problems is often lost in text extraction); an explicit "---"
    delimiter line; falling back to splitting on blank lines."""
    raw_text = raw_text.strip()
    if not raw_text:
        return []

    numbered_matches = list(_NUMBERED_ITEM.finditer(raw_text))
    if numbered_matches:
        parts = []
        for i, m in enumerate(numbered_matches):
            start = m.end()
            end = numbered_matches[i + 1].start() if i + 1 < len(numbered_matches) else len(raw_text)
            parts.append(raw_text[start:end].strip())
        return [p for p in parts if p]

    if any(line.strip() == "---" for line in raw_text.splitlines()):
        parts = []
        current: list[str] = []
        for line in raw_text.splitlines():
            if line.strip() == "---":
                parts.append("\n".join(current).strip())
                current = []
            else:
                current.append(line)
        parts.append("\n".join(current).strip())
    else:
        parts = [p.strip() for p in raw_text.split("\n\n")]
    return [p for p in parts if p]


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Pulls all text out of an uploaded PDF worksheet, one page after
    another. Uses pypdf (already a dependency -- added earlier for
    merging batch PDF reports), so this doesn't introduce anything new.
    Returns whatever text pypdf can extract; a scanned/image-only PDF
    with no embedded text layer will come back empty rather than
    raising -- there's no OCR step here, only text extraction."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages_text).strip()


def _explained(exc: BaseException, prefix: str = "") -> str:
    """One line for a batch row: the plain error, then what the diagnosis says to try (a batch row has no room for the full explanation)."""
    try:
        from math_rep.modules.llm_diagnosis import diagnose_exception
        d = diagnose_exception(exc)
        fix = f" Try: {d.top_fix}" if d.top_fix else ""
        return f"{d.title}: {d.summary}{fix}" if d.kind != "unexpected" else f"{prefix}{exc}{fix}"
    except Exception:  # noqa: BLE001 -- explaining a failure must never be a second failure
        return f"{prefix}{exc}"


def solve_one(client: LMStudioClient, index: int, problem_text: str,
              narrate: bool = False) -> BatchItemResult:
    """Runs one problem through modules/pipeline.py's run_pipeline() (the
    same one the main app uses), catching everything so one bad problem
    in a batch of 20 doesn't take the other 19 down with it."""
    try:
        result = run_pipeline(client, problem_text, narrate=narrate, with_scenarios=False)
        return BatchItemResult(index=index, problem_text=problem_text, model=result.model,
                                 report=result.report, steps=result.steps, retries=result.retries)
    except LLMOutputError as e:
        return BatchItemResult(index=index, problem_text=problem_text, error=_explained(e))
    except Exception as e:  # noqa: BLE001
        return BatchItemResult(index=index, problem_text=problem_text, error=_explained(e, prefix="Unexpected error: "))


def solve_batch(client: LMStudioClient, problem_texts: list[str],
                 narrate: bool = False, progress_callback=None, on_result=None,
                 before_each=None) -> list[BatchItemResult]:
    """Solves every problem in problem_texts in order. progress_callback,
    if given, is called as progress_callback(done_count, total_count)
    after each problem -- e.g. to drive a Streamlit progress bar,
    without this module needing to import Streamlit itself.

    `before_each(index, total, text)` is called just BEFORE each problem starts, and `on_result(result)`
    right after each one finishes. Together they are what let a caller stop a long batch part-way and
    keep what was done: the UI's `before_each` is a checkpoint where Stop can take effect (modules/
    progress.py explains why), and its `on_result` stores each finished problem as it arrives, so an
    interrupted batch still has its first k results."""
    results = []
    total = len(problem_texts)
    for i, text in enumerate(problem_texts):
        if before_each:
            before_each(i, total, text)
        result = solve_one(client, i, text, narrate=narrate)
        results.append(result)
        if on_result:
            on_result(result)
        if progress_callback:
            progress_callback(i + 1, total)
    return results


def batch_summary(results: list[BatchItemResult]) -> dict:
    """A quick at-a-glance rollup: how many solved cleanly, how many
    needed a retry, how many failed outright -- for the top of a batch
    report, before diving into each problem's own detail. A result with
    neither `error` nor `report` set (shouldn't happen via solve_one(),
    which always sets one or the other, but is reachable if a
    BatchItemResult is ever constructed some other way) counts as
    failed rather than silently vanishing from every bucket."""
    total = len(results)
    solved = sum(1 for r in results if r.report is not None and r.report.passed)
    needed_retry = sum(1 for r in results if r.retries > 0 and r.report is not None and r.report.passed)
    failed = sum(1 for r in results if r.error is not None or r.report is None or not r.report.passed)
    return {"total": total, "solved": solved, "needed_retry": needed_retry, "failed": failed}


def batch_results_table(results: list[BatchItemResult]) -> list[dict]:
    """Flattens a batch run into one row per (problem, target) pair --
    the shape a spreadsheet or pandas DataFrame wants, rather than the
    nested per-problem Markdown/PDF report this module already builds
    for reading. A problem with multiple solve_for targets gets one row
    per target; a problem that errored out or has no algebraic target
    still gets exactly one row (target/value left blank) so every input
    problem is represented at least once in the output table, never
    silently dropped just because it didn't produce a numeric answer."""
    rows = []
    for r in results:
        base = {
            "index": r.index + 1,
            "problem_text": r.problem_text,
            "domain": r.model.problem_domain if r.model else None,
            "confidence": r.report.confidence_report().label if r.report else None,
            "passed": r.report.passed if r.report else None,
            "retries": r.retries,
            "error": r.error,
        }
        answers = r.report.sympy_numeric_answers if r.report else {}
        if answers:
            for target, value in answers.items():
                rows.append({**base, "target": target, "value": value})
        else:
            rows.append({**base, "target": None, "value": None})
    return rows
