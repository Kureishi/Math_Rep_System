"""
Persistent history of solved problems, backed by a local SQLite file.

Deliberately stores the raw extraction JSON (model.raw_json) rather than
serialized SymPy objects -- ProblemModel is rebuilt from that JSON via
build_model() on load, which is cheap, deterministic, and avoids ever
needing to pickle SymPy expressions. Verification checks, solution steps
(including LLM narration), and scenarios are stored as plain JSON-safe
dicts so reloading a past problem never needs another LLM call.
"""
import json
import sqlite3
from dataclasses import asdict
from datetime import date, datetime, timedelta

from math_rep.modules.paths import data_dir
from math_rep.modules.db_util import ClosingConnection
from math_rep.modules.equation_engine import ProblemModel, build_model
from math_rep.modules.verifier import VerificationReport, CheckResult
from math_rep.modules.solver import SolutionStep
from math_rep.modules.similarity import problem_shape, find_similar_shapes
from math_rep.modules.concept_index import concept_tags_for_model
from math_rep.modules.db_migrations import apply_migrations

DB_PATH = data_dir() / "history.db"

# Keeps history.db from growing unbounded over months of use, and caps
# how much a single query (list_recent, find_similar's full-table scan)
# has to work through -- enforced on every save() by pruning the oldest
# rows beyond this count, not by refusing new saves once full.
MAX_HISTORY_RECORDS = 100


def _migration_001_initial_schema(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS problems (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            problem_text TEXT NOT NULL,
            domain TEXT,
            passed INTEGER,
            payload TEXT NOT NULL
        )
    """)
    # personalized error-pattern tracking: persists grading.py's own
    # formula/arithmetic classification per "grade my work" submission,
    # separate from the `problems` table above (a submission may or may
    # not correspond to a problem that's itself been saved to history).
    # See classify_mistake() in grading.py and summarize_error_patterns()
    # below.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS grading_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            target TEXT NOT NULL,
            domain TEXT,
            category TEXT NOT NULL,
            subtype TEXT,
            detail TEXT,
            equation_shapes TEXT
        )
    """)


def _add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, coltype: str) -> None:
    """Used only by the two migrations below that replicate schema
    changes which, for anyone with a history.db from before this
    migration framework existed, may ALREADY have been applied via the
    old ad-hoc `ALTER TABLE ... except OperationalError: pass` pattern
    -- so schema_version starting fresh at 0 on such a database must
    not choke re-adding a column that's already there. Every migration
    added AFTER this framework's introduction can use a plain
    `conn.execute("ALTER TABLE ...")` directly instead, since
    schema_version now genuinely tracks what has and hasn't run."""
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype}")
    except sqlite3.OperationalError:
        pass


def _migration_002_add_equation_shapes(conn: sqlite3.Connection) -> None:
    _add_column_if_missing(conn, "problems", "equation_shapes", "TEXT")


def _migration_003_add_concept_tags(conn: sqlite3.Connection) -> None:
    _add_column_if_missing(conn, "problems", "concept_tags", "TEXT")


def _migration_004_add_title(conn: sqlite3.Connection) -> None:
    """A name the person gave the entry (NULL = show the problem's domain, as before)."""
    _add_column_if_missing(conn, "problems", "title", "TEXT")


def _migration_005_add_pinned(conn: sqlite3.Connection) -> None:
    """1 = the person starred the entry: it is listed first and is never pruned (0 / NULL = an ordinary entry)."""
    _add_column_if_missing(conn, "problems", "pinned", "INTEGER DEFAULT 0")


# Ordered, append-only: migrations[i] takes the schema from version i to
# i+1. To change the schema going forward, ADD a new migration function
# to the end of this list -- never edit an already-shipped one (a
# database that already applied it would silently skip the new
# behavior, since apply_migrations only runs what schema_version says
# hasn't happened yet).
_MIGRATIONS = [_migration_001_initial_schema, _migration_002_add_equation_shapes,
               _migration_003_add_concept_tags, _migration_004_add_title, _migration_005_add_pinned]

MAX_TITLE_CHARS = 80


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, factory=ClosingConnection)
    # WAL (write-ahead log) instead of the default rollback-journal mode:
    # a crash or kill mid-write is much less likely to leave the file in
    # a bad state, and it tolerates a second reader/writer (e.g. two
    # browser tabs open on the same session) without immediately hitting
    # "database is locked". synchronous=NORMAL is the safe pairing with
    # WAL (still durable against an OS crash, just not against a full
    # power loss mid-write, an acceptable tradeoff for a local personal
    # tool). busy_timeout makes SQLite retry for a few seconds instead of
    # raising "database is locked" immediately if a brief write overlaps
    # from another connection, rather than surfacing a raw error to the UI.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    apply_migrations(conn, _MIGRATIONS)
    # explicit commit here, not left to the caller: schema_version's own
    # bookkeeping (INSERT/UPDATE, both DML) opens an implicit transaction
    # under sqlite3's default isolation_level, and that transaction then
    # covers every migration's DDL statements too -- a caller that uses
    # `with _connect() as conn:` gets a commit for free on clean exit,
    # but one that calls `_connect().close()` directly does NOT, and
    # would silently roll back the schema setup on close(). Committing
    # here makes schema setup durable unconditionally, regardless of how
    # the connection is used afterward.
    conn.commit()
    return conn


def _prune_old_records(conn: sqlite3.Connection):
    """Keeps only the MAX_HISTORY_RECORDS most recent rows (by id, which
    is monotonically increasing) -- called after every save() so the
    table never grows past the cap, rather than needing a separate
    maintenance step someone has to remember to run.

    Starred (pinned) entries are exempt: they are never pruned and do not count toward the cap, so a favourite is still there
    after a hundred newer problems."""
    try:
        conn.execute(
            "DELETE FROM problems WHERE COALESCE(pinned, 0) = 0 AND id NOT IN "
            "(SELECT id FROM problems WHERE COALESCE(pinned, 0) = 0 ORDER BY id DESC LIMIT ?)",
            (MAX_HISTORY_RECORDS,),
        )
    except sqlite3.OperationalError:       # a connection that has not run the pinned-column migration (an older schema): nothing can be starred yet
        conn.execute("DELETE FROM problems WHERE id NOT IN (SELECT id FROM problems ORDER BY id DESC LIMIT ?)", (MAX_HISTORY_RECORDS,))


def save(problem_text: str, model: ProblemModel, report: VerificationReport,
         steps_by_target: dict[str, list[SolutionStep]], scenarios: list[dict]) -> int:
    payload = {
        "raw_json": model.raw_json,
        "verification": {
            "passed": report.passed,
            "checks": [asdict(c) for c in report.checks],
            "sympy_numeric_answers": report.sympy_numeric_answers,
            "llm_independent_answers": report.llm_independent_answers,
        },
        "steps_by_target": {
            target: [asdict(s) for s in steps] for target, steps in steps_by_target.items()
        },
        "scenarios": scenarios,
    }
    shapes_json = json.dumps(sorted(problem_shape(model)))
    try:
        concepts_json = json.dumps(concept_tags_for_model(model))
    except Exception:  # noqa: BLE001
        # concept tagging is a provenance nicety, not core to saving a
        # solved problem -- a failure here (e.g. an unexpected shape in
        # named_formulas' matcher) shouldn't block the save itself
        concepts_json = json.dumps([])
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO problems (timestamp, problem_text, domain, passed, payload, equation_shapes, "
            "concept_tags) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), problem_text, model.problem_domain,
             int(report.passed), json.dumps(payload), shapes_json, concepts_json),
        )
        new_id = cur.lastrowid
        assert new_id is not None, "INSERT did not produce a rowid -- should be unreachable"
        _prune_old_records(conn)
        return new_id


def list_recent(limit: int = 25) -> list[dict]:
    """The newest entries first, WITHOUT their payloads (id, timestamp, problem_text, domain, passed, title, pinned). Starred entries
    are not moved to the front here (see `sections`, which does that for display)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, problem_text, domain, passed, title, COALESCE(pinned, 0) FROM problems "
            "ORDER BY id DESC LIMIT ?", (limit,),
        ).fetchall()
    return [
        {"id": r[0], "timestamp": r[1], "problem_text": r[2], "domain": r[3], "passed": bool(r[4]), "title": r[5], "pinned": bool(r[6])}
        for r in rows
    ]


def list_with_pinned(limit: int = 25) -> list[dict]:
    """Like list_recent, but every starred entry is included however old it is (they are exempt from pruning, so there can be more
    than `limit` rows in all)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, problem_text, domain, passed, title, COALESCE(pinned, 0) FROM problems "
            "WHERE COALESCE(pinned, 0) = 1 OR id IN (SELECT id FROM problems ORDER BY id DESC LIMIT ?) "
            "ORDER BY id DESC", (limit,),
        ).fetchall()
    return [
        {"id": r[0], "timestamp": r[1], "problem_text": r[2], "domain": r[3], "passed": bool(r[4]), "title": r[5], "pinned": bool(r[6])}
        for r in rows
    ]


def clean_title(title: str | None) -> str | None:
    """A title as it is stored: whitespace collapsed, trimmed, at most MAX_TITLE_CHARS long; None (= use the default) if nothing is left."""
    collapsed = " ".join((title or "").split())[:MAX_TITLE_CHARS].rstrip()
    return collapsed or None


def rename(entry_id: int, title: str | None) -> bool:
    """Name a history entry (an empty name clears it, back to showing the domain). False if there is no such entry."""
    with _connect() as conn:
        cur = conn.execute("UPDATE problems SET title = ? WHERE id = ?", (clean_title(title), entry_id))
        return cur.rowcount > 0


def get_title(entry_id: int) -> str | None:
    with _connect() as conn:
        row = conn.execute("SELECT title FROM problems WHERE id = ?", (entry_id,)).fetchone()
    return row[0] if row else None


def display_title(entry: dict) -> str:
    """What to call an entry in a list: the person's name for it, else its domain, else a dash."""
    return entry.get("title") or entry.get("domain") or "—"


def picker_label(entry: dict, width: int = 70) -> str:
    """The label other pickers (Compare, Practice, Problem sets) show for an entry: 'date time · name' when it has been named, otherwise 'date time · the start of the problem',
    e.g. '2026-11-22 18:59:03 · Motorway car'. The timestamp (to the second) is what tells two entries with the same name or text apart in a dropdown; without one (a hand-made
    entry) the label is the name alone."""
    head = entry.get("title") or entry["problem_text"][:width]
    stamp = str(entry.get("timestamp") or "").replace("T", " ")
    return f"{stamp} · {head}" if stamp else head


def load(entry_id: int):
    """Returns (problem_text, model, report, steps_by_target, scenarios), fully
    reconstructed with no LLM calls, or None if the id doesn't exist."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT problem_text, payload FROM problems WHERE id = ?", (entry_id,)
        ).fetchone()
    if row is None:
        return None

    problem_text, payload_json = row
    payload = json.loads(payload_json)

    model = build_model(payload["raw_json"])

    v = payload["verification"]
    report = VerificationReport(
        checks=[CheckResult(**c) for c in v["checks"]],
        sympy_numeric_answers=v["sympy_numeric_answers"],
        llm_independent_answers=v["llm_independent_answers"],
        passed=v["passed"],
    )

    steps_by_target = {
        target: [SolutionStep(**s) for s in steps]
        for target, steps in payload["steps_by_target"].items()
    }
    scenarios = payload["scenarios"]

    return problem_text, model, report, steps_by_target, scenarios


# Things stored INSIDE a record's JSON payload next to the problem itself, so none needs a schema change and
# an older database simply has none of them. Anything else is refused rather than quietly stored.
EXTRA_KEYS = ("view_state", "followups", "tutor", "provenance")


def save_extra(entry_id: int, key: str, value) -> bool:
    """Stores `value` (JSON-serialisable) under `key` in the record's payload. An empty value (None, {}, [])
    removes the key. Returns False if there is no such record. Raises ValueError for a key not in EXTRA_KEYS."""
    if key not in EXTRA_KEYS:
        raise ValueError(f"Unknown record extra {key!r}; expected one of {EXTRA_KEYS}.")
    with _connect() as conn:
        row = conn.execute("SELECT payload FROM problems WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            return False
        payload = json.loads(row[0])
        if value:
            payload[key] = value
        else:
            payload.pop(key, None)
        conn.execute("UPDATE problems SET payload = ? WHERE id = ?", (json.dumps(payload), entry_id))
    return True


def load_extra(entry_id: int, key: str):
    """The value stored under `key`, or None if the record or the key is absent."""
    if key not in EXTRA_KEYS:
        raise ValueError(f"Unknown record extra {key!r}; expected one of {EXTRA_KEYS}.")
    with _connect() as conn:
        row = conn.execute("SELECT payload FROM problems WHERE id = ?", (entry_id,)).fetchone()
    if row is None:
        return None
    return json.loads(row[0]).get(key)


def save_view_state(entry_id: int, view_state: dict) -> bool:
    """Stores the exploration state (modules/view_state.py's wrap() form) with the problem's record.
    An empty state removes a previously saved one. Returns False if there is no such record."""
    return save_extra(entry_id, "view_state", view_state if view_state and view_state.get("values") else None)


def load_view_state(entry_id: int) -> dict:
    """The saved exploration state of a record (the wrap() form), or {} if it has none or doesn't exist."""
    saved = load_extra(entry_id, "view_state")
    return saved if isinstance(saved, dict) else {}


def delete(entry_id: int):
    with _connect() as conn:
        conn.execute("DELETE FROM problems WHERE id = ?", (entry_id,))


# ------------------------------------------------------------------------------------------ undoing a delete

def snapshot(entry_id: int) -> dict | None:
    """Everything stored for one entry (every column, payload included) as a plain dict, so a delete can be undone with `restore`.
    None if there is no such entry."""
    with _connect() as conn:
        cur = conn.execute("SELECT * FROM problems WHERE id = ?", (entry_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return dict(zip([c[0] for c in cur.description], row))


def delete_with_undo(entry_id: int) -> dict | None:
    """Delete an entry and hand back what `restore` needs to bring it back (None if there was nothing to delete)."""
    saved = snapshot(entry_id)
    if saved is not None:
        delete(entry_id)
    return saved


def restore(saved: dict) -> bool:
    """Put a deleted entry back exactly as it was, under its old id (so anything that refers to the id still does). False if that id
    is taken again or `saved` is not a snapshot. It is not pruned until the next save, which prunes as usual."""
    allowed = {"id", "timestamp", "problem_text", "domain", "passed", "payload", "equation_shapes", "concept_tags", "title", "pinned"}
    if not isinstance(saved, dict) or not {"id", "timestamp", "problem_text", "payload"} <= saved.keys():
        return False
    cols = [c for c in saved if c in allowed]
    with _connect() as conn:
        if conn.execute("SELECT 1 FROM problems WHERE id = ?", (saved["id"],)).fetchone():
            return False
        conn.execute(f"INSERT INTO problems ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})", [saved[c] for c in cols])
    return True


# ------------------------------------------------------------------------------------------ favourites, filtering, grouping by day

def set_pinned(entry_id: int, pinned: bool) -> bool:
    """Star or un-star an entry. False if there is no such entry."""
    with _connect() as conn:
        cur = conn.execute("UPDATE problems SET pinned = ? WHERE id = ?", (1 if pinned else 0, entry_id))
        return cur.rowcount > 0


def exists(entry_id: int) -> bool:
    with _connect() as conn:
        return conn.execute("SELECT 1 FROM problems WHERE id = ?", (entry_id,)).fetchone() is not None


def is_pinned(entry_id: int) -> bool:
    with _connect() as conn:
        row = conn.execute("SELECT COALESCE(pinned, 0) FROM problems WHERE id = ?", (entry_id,)).fetchone()
    return bool(row and row[0])


def all_ids() -> list[int]:
    """The id of every entry, newest first (a project bundle takes all of them, including starred ones older than the newest hundred)."""
    with _connect() as conn:
        return [r[0] for r in conn.execute("SELECT id FROM problems ORDER BY id DESC").fetchall()]


def matches(entry: dict, query: str) -> bool:
    """Does the entry match what was typed in the filter box? Every word must appear (in any order, ignoring case) in the entry's
    name, its domain or its problem text. An empty query matches everything."""
    words = (query or "").lower().split()
    if not words:
        return True
    haystack = " ".join(str(entry.get(k) or "") for k in ("title", "domain", "problem_text")).lower()
    return all(w in haystack for w in words)


def filter_entries(entries: list[dict], query: str) -> list[dict]:
    return [e for e in entries if matches(e, query)]


def status_line(history_id: int | None, solved_here: bool, warned: bool, still_saved: bool) -> str:
    """The small persistent line shown with a problem on screen, e.g. 'Solved · saved to history'. `solved_here`: it was solved in this session
    (else it was opened from history); `warned`: the solve finished with warnings; `still_saved`: the record is still in the database (it may have been
    deleted since, which the Undo bar can reverse)."""
    if history_id is None:
        return ("Solved with warnings" if warned else "Solved") + " · not saved to history"
    head = ("Solved with warnings" if warned else "Solved") if solved_here else "Opened from history"
    if not still_saved:
        return f"{head} · no longer in history"          # no "#N": the number means nothing once the entry is gone
    return f"{head} · saved to history" if solved_here else head


PINNED_LABEL = "⭐ Starred"


def _entry_date(entry: dict) -> date | None:
    try:
        return datetime.fromisoformat(entry["timestamp"]).date()
    except (KeyError, ValueError, TypeError):
        return None


def day_label(day: date | None, today: date | None = None) -> str:
    """'Today', 'Yesterday', the weekday for the rest of the last week ('Monday'), else the date ('12 Nov 2026'). An unreadable date is 'Earlier'."""
    if day is None:
        return "Earlier"
    today = today or date.today()
    days_ago = (today - day).days
    if days_ago == 0:
        return "Today"
    if days_ago == 1:
        return "Yesterday"
    if 1 < days_ago < 7:
        return day.strftime("%A")
    return f"{day.day} {day.strftime('%b %Y')}"


def sections(entries: list[dict], today: date | None = None) -> list[tuple[str, list[dict]]]:
    """[(heading, entries)] for the History list: starred entries first under one heading, then the rest grouped by day, newest first.
    A starred entry appears once, under the star. Empty groups are left out. `entries` is expected newest first (as list_recent gives it)."""
    out: list[tuple[str, list[dict]]] = []
    starred = [e for e in entries if e.get("pinned")]
    if starred:
        out.append((PINNED_LABEL, starred))
    for entry in entries:
        if entry.get("pinned"):
            continue
        label = day_label(_entry_date(entry), today)
        if out and out[-1][0] == label:
            out[-1][1].append(entry)
        else:
            out.append((label, [entry]))
    return out


def find_similar(model: ProblemModel, exclude_id: int | None = None,
                  limit: int = 5, min_similarity: float = 0.3) -> list[dict]:
    """Ranks every past problem with a stored equation_shapes fingerprint
    by structural similarity (see similarity.py) to `model`, returning
    the top matches above min_similarity. `exclude_id` skips the current
    problem itself if it's already been saved to history (so a
    freshly-solved problem doesn't just "match itself" perfectly).
    Rows saved before equation_shapes existed (NULL or missing) are
    silently skipped -- there's nothing to compare them against; they
    simply won't surface as a match, not an error."""
    target_shape = problem_shape(model)
    if not target_shape:
        return []

    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, problem_text, domain, equation_shapes FROM problems "
            "WHERE equation_shapes IS NOT NULL"
        ).fetchall()

    candidates = []
    row_by_id = {}
    for rid, ts, text, domain, shapes_json in rows:
        if exclude_id is not None and rid == exclude_id:
            continue
        try:
            shape = frozenset(json.loads(shapes_json))
        except (TypeError, ValueError):
            continue
        if not shape:
            continue
        candidates.append((rid, shape))
        row_by_id[rid] = {"id": rid, "timestamp": ts, "problem_text": text, "domain": domain}

    ranked = find_similar_shapes(target_shape, candidates, limit=limit, min_similarity=min_similarity)
    return [{**row_by_id[rid], "similarity": score} for rid, score in ranked]


def list_corpus(limit: int = 2000) -> list[dict]:
    """Every past problem as {id, timestamp, problem_text, domain, shape} (newest first), for searching the history. `shape` is
    the stored equation-shape fingerprint as a frozenset, or None for rows saved before it existed."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, problem_text, domain, equation_shapes FROM problems ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for rid, ts, text, domain, shapes_json in rows:
        try:
            shape = frozenset(json.loads(shapes_json)) if shapes_json else None
        except (TypeError, ValueError):
            shape = None
        out.append({"id": rid, "timestamp": ts, "problem_text": text, "domain": domain, "shape": shape or None})
    return out


def list_concepts(limit: int = 100) -> list[dict]:
    """Every distinct concept tag across all of history, with how many
    saved problems carry it, most-common first -- the browsable index
    a research-journal view starts from ("what has this session/history
    actually covered"), as opposed to find_similar's one-problem-at-a-
    time structural lookup. Rows saved before concept_tags existed (NULL
    or missing, same as equation_shapes) simply don't contribute any
    tags -- not an error, just no signal to extract."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT concept_tags FROM problems WHERE concept_tags IS NOT NULL"
        ).fetchall()
    counts: dict[str, int] = {}
    for (tags_json,) in rows:
        try:
            tags = json.loads(tags_json)
        except (TypeError, ValueError):
            continue
        for tag in tags:
            counts[tag] = counts.get(tag, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"concept": tag, "count": count} for tag, count in ranked[:limit]]


def problems_for_concept(concept: str, limit: int = 50) -> list[dict]:
    """Every saved problem tagged with `concept` (exact match against
    one of its concept_tags entries), most recent first -- the other
    half of list_concepts(): having found a concept worth pulling
    together, this is what actually retrieves its problems for a
    research journal (see research_journal.py) or just browsing."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, problem_text, domain, passed, concept_tags FROM problems "
            "WHERE concept_tags IS NOT NULL ORDER BY id DESC"
        ).fetchall()
    matches = []
    for rid, ts, text, domain, passed, tags_json in rows:
        try:
            tags = json.loads(tags_json)
        except (TypeError, ValueError):
            continue
        if concept in tags:
            matches.append({"id": rid, "timestamp": ts, "problem_text": text, "domain": domain,
                              "passed": bool(passed), "concept_tags": tags})
        if len(matches) >= limit:
            break
    return matches


# ---------------------------------------------------------------- grading / error-pattern tracking

def _prune_old_grading_records(conn: sqlite3.Connection):
    """Same cap-and-prune approach as _prune_old_records, applied to
    grading_records so it doesn't grow unbounded either."""
    conn.execute(
        "DELETE FROM grading_records WHERE id NOT IN "
        "(SELECT id FROM grading_records ORDER BY id DESC LIMIT ?)",
        (MAX_HISTORY_RECORDS,),
    )


def record_grading(target: str, domain: str | None, category: str, subtype: str | None,
                    detail: str, equation_shapes: frozenset[str] | None = None) -> int:
    """Persists one grading.classify_mistake() result. `equation_shapes`
    (see similarity.py) is stored so a future feature could match
    patterns to structurally-similar problems, not just to a domain
    label -- optional since not every caller has a built ProblemModel
    handy."""
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO grading_records (timestamp, target, domain, category, subtype, detail, "
            "equation_shapes) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), target, domain, category, subtype, detail,
             json.dumps(sorted(equation_shapes)) if equation_shapes else None),
        )
        new_id = cur.lastrowid
        assert new_id is not None, "INSERT did not produce a rowid -- should be unreachable"
        _prune_old_grading_records(conn)
        return new_id


def list_recent_grading(limit: int = 50) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, target, domain, category, subtype, detail FROM grading_records "
            "ORDER BY id DESC LIMIT ?", (limit,),
        ).fetchall()
    return [
        {"id": r[0], "timestamp": r[1], "target": r[2], "domain": r[3],
         "category": r[4], "subtype": r[5], "detail": r[6]}
        for r in rows
    ]


_PATTERN_THRESHOLD = 3  # how many times a (category, subtype) pair has to recur within the
                          # lookback window before it's called an actual "pattern" worth acting
                          # on, rather than one-off noise


def _pattern_message(category: str, subtype: str | None, count: int, days: int) -> str:
    window = "this week" if days <= 7 else f"in the last {days} days"
    if category == "formula":
        return f"You've picked the wrong starting formula {count} times {window}."
    subtype_phrase = {
        "sign_error": "a sign error",
        "subtraction": "a subtraction-step error",
        "multiplication": "a multiplication-step error",
        "division": "a division-step error",
        "addition": "an addition-step error",
    }.get(subtype or "", "an arithmetic error")
    return f"You've made {subtype_phrase} {count} times {window}."


def summarize_error_patterns(days: int = 7, min_count: int = _PATTERN_THRESHOLD) -> list[dict]:
    """Groups recent grading_records by (category, subtype) within the
    last `days` days and returns those that recurred at least
    `min_count` times, most-frequent first -- each as {"category",
    "subtype", "count", "message"}. Only "formula"/"arithmetic"
    (i.e. actual mistakes) are ever counted -- a "pattern" is about
    what keeps going wrong, so "correct"/"unverified" submissions never
    contribute to one."""
    cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    with _connect() as conn:
        rows = conn.execute(
            "SELECT category, subtype FROM grading_records "
            "WHERE timestamp >= ? AND category IN ('formula', 'arithmetic')",
            (cutoff,),
        ).fetchall()

    counts: dict[tuple[str, str | None], int] = {}
    for category, subtype in rows:
        key = (category, subtype)
        counts[key] = counts.get(key, 0) + 1

    patterns = [
        {"category": category, "subtype": subtype, "count": count,
         "message": _pattern_message(category, subtype, count, days)}
        for (category, subtype), count in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        if count >= min_count
    ]
    return patterns
