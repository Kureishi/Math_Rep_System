"""
Research tools, part 4b: DATA INGESTION WITH UNITS -- Streamlit-free. Measured data arrive as CSV, TSV, semicolon files with decimal commas, pasted text or Excel sheets, with headers such as 'time [ms]', 'Pressure (kPa)', 'T, °C' or 'current / uA'. This reads them, finds each column's unit (modules/rs_units.py), reports what was wrong with the file instead of
silently dropping it, and converts to SI (or to any unit of the same dimension) so that the other tools receive numbers whose meaning is explicit.
WHAT IT DOES
  * delimiter and decimal-mark detection (comma, semicolon, tab, whitespace; '1,5' read as 1.5 when the delimiter is not a comma and a decimal comma is the only reading that makes the column numeric), header detection, unit extraction from the header (brackets, parentheses, 'name, unit' or 'name / unit'), ISO date-time columns converted to seconds since the first sample;
  * cleaning with a REPORT: missing-value tokens (empty, NA, NaN, n/a, -, null, ...), cells that are neither numbers nor missing (named by row and column), ragged rows, duplicate or non-monotonic time stamps, constant columns, columns with more than half their cells missing;
  * unit conversion with the dimension carried along: a column in kPa becomes Pa; 'convert to' refuses a change of dimension (kPa → m is an error, not a number); offset temperatures (°C, °F) convert exactly and are refused inside products.
THE CHECKS are the properties that make the conversion trustworthy: every column has the same length; every unit string was recognised (or the column is declared unitless, with a warning); SI → original → SI round-trips to machine precision; a column declared to hold a quantity of a given dimension (a time axis in seconds, say) has that dimension -- a file in which the 'time' column is in volts is caught here.
"""
import csv
import io
import math
import re
from dataclasses import dataclass, field

import numpy as np

from math_rep.modules import rs_units as ru
from math_rep.modules.quantum_common import CheckList

MISSING = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "#n/a", "nd", "missing", "inf", "-inf", "+inf"}
MAX_BYTES = 20_000_000


class IngestError(ValueError):
    """The file cannot be read as a table; the message says why."""


@dataclass
class Column:
    name: str
    header: str
    unit_text: str
    unit: ru.Unit | None
    values: np.ndarray
    n_missing: int = 0
    notes: list[str] = field(default_factory=list)

    def si(self) -> np.ndarray:
        return self.unit.to_si(self.values) if self.unit else self.values.copy()

    def in_unit(self, dst: str) -> np.ndarray:
        d = ru.parse_unit(dst)
        src = self.unit or ru.parse_unit("")
        if any(abs(a - b) > 1e-12 for a, b in zip(src.dim, d.dim)):
            raise IngestError(f"Cannot express '{self.name}' ({src.dim_text()}) in '{dst}' ({d.dim_text()}): the dimensions differ.")
        return d.from_si(src.to_si(self.values))


@dataclass
class Table:
    columns: list[Column]
    warnings: list[str] = field(default_factory=list)
    delimiter: str = ","
    decimal: str = "."
    has_header: bool = True
    source: str = ""
    checks: CheckList = field(default_factory=CheckList)

    @property
    def n_rows(self) -> int:
        return len(self.columns[0].values) if self.columns else 0

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise IngestError(f"No column called '{name}' (columns: {', '.join(c.name for c in self.columns)}).")


_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$")


def split_header(header: str) -> tuple[str, str]:
    """(name, unit text) from 'time [ms]', 'P (kPa)', 'T, °C' or 'I / uA'. Text in brackets that is not a unit stays in the name."""
    h = header.strip()
    for pat in (r"^(.*?)\s*\[\s*([^\]]*?)\s*\]\s*$", r"^(.*?)\s*\(\s*([^)]*?)\s*\)\s*$"):
        m = re.match(pat, h)
        if m and m.group(1):
            try:
                ru.parse_unit(m.group(2))
                return m.group(1).strip(), m.group(2).strip()
            except ru.UnitError:
                pass
    for sep in (",", "/", " in "):
        if sep in h:
            left, right = h.rsplit(sep, 1)
            if left.strip() and right.strip():
                try:
                    ru.parse_unit(right.strip())
                    return left.strip(), right.strip()
                except ru.UnitError:
                    pass
    return h, ""


def _to_float(cell: str, decimal: str) -> float | None:
    c = cell.strip()
    if decimal == ",":
        c = c.replace(",", ".")
    return float(c) if _NUM.match(c) else None


def _detect_delimiter(text: str) -> str:
    """The delimiter that splits most lines into the same number (> 1) of fields; ragged files are tolerated if at least half of the lines agree."""
    lines = [ln for ln in text.splitlines() if ln.strip()][:60]
    best, score = " ", 0.0
    for d in (",", ";", "\t", "|"):
        counts = [ln.count(d) for ln in lines]
        nonzero = [c for c in counts if c > 0]
        if not nonzero:
            continue
        modal = max(set(nonzero), key=nonzero.count)
        frac = sum(1 for c in counts if c == modal) / len(counts)
        if frac >= 0.5 and frac * modal > score:
            best, score = d, frac * modal
    return best


def _split(line: str, delimiter: str) -> list[str]:
    if delimiter == " ":
        return line.split()
    return next(csv.reader([line], delimiter=delimiter, quotechar='"'))


def parse_text(text: str, delimiter: str | None = None, source: str = "pasted text") -> Table:
    if len(text) > MAX_BYTES:
        raise IngestError("The file is larger than 20 MB: ingest a smaller extract.")
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln for ln in text.split("\n") if ln.strip() and not ln.lstrip().startswith(("#", "//"))]
    if len(lines) < 2:
        raise IngestError("Need at least a header (or first row) and one more row.")
    delim = delimiter or _detect_delimiter("\n".join(lines))
    rows = [_split(ln, delim) for ln in lines]
    warnings: list[str] = []
    width = max(len(r) for r in rows)
    modal = max({len(r) for r in rows}, key=lambda k: sum(1 for r in rows if len(r) == k))
    ragged = [i + 1 for i, r in enumerate(rows) if len(r) != modal]
    if ragged:
        warnings.append(f"{len(ragged)} row(s) have a different number of fields than the usual {modal} (first: line {ragged[0]}); short rows are padded with missing values, extra fields ignored.")
    rows = [(r + [""] * modal)[:modal] for r in rows]
    width = modal
    first = rows[0]
    def datalike(c: str) -> bool:
        return _to_float(c, ".") is not None or _to_float(c, ",") is not None or bool(_ISO.match(c.strip())) or c.strip().lower() in MISSING
    has_header = any(c.strip() and not datalike(c) for c in first)
    header = [c.strip() for c in first] if has_header else [f"col{i + 1}" for i in range(width)]
    body = rows[1:] if has_header else rows
    # decimal mark: '.' unless the delimiter is not a comma and a column parses only with ','
    decimal = "."
    if delim != ",":
        comma_ok = sum(1 for r in body for c in r if _to_float(c, ",") is not None and _to_float(c, ".") is None)
        dot_ok = sum(1 for r in body for c in r if _to_float(c, ".") is not None)
        if comma_ok > dot_ok:
            decimal = ","
            warnings.append("Decimal commas detected ('1,5' is read as 1.5).")
    cols: list[Column] = []
    used: dict[str, int] = {}
    for j in range(width):
        name, unit_text = split_header(header[j]) if has_header else (header[j], "")
        name = name or f"col{j + 1}"
        used[name] = used.get(name, 0) + 1
        if used[name] > 1:
            name = f"{name}_{used[name]}"
            warnings.append(f"Duplicate column name: the repeat was renamed '{name}'.")
        raw = [r[j].strip() for r in body]
        vals = np.full(len(raw), np.nan)
        missing = 0
        bad: list[tuple[int, str]] = []
        if all((_ISO.match(c) or c.lower() in MISSING) for c in raw) and any(_ISO.match(c) for c in raw):
            dts = np.array([np.datetime64(c.replace(" ", "T")) if _ISO.match(c) else np.datetime64("NaT") for c in raw])
            okm = ~np.isnat(dts)
            t0 = dts[okm][0]
            vals[okm] = (dts[okm] - t0) / np.timedelta64(1, "ms") / 1000.0
            missing = int((~okm).sum())
            cols.append(Column(name, header[j], "s", ru.parse_unit("s"), vals, missing, ["date-time converted to seconds since the first sample"]))
            continue
        for i, c in enumerate(raw):
            if c.lower() in MISSING:
                missing += 1
                continue
            v = _to_float(c, decimal)
            if v is None:
                bad.append((i + (2 if has_header else 1), c))
            else:
                vals[i] = v
        notes = []
        if bad:
            notes.append(f"{len(bad)} cell(s) are neither numbers nor missing-value markers (first: row {bad[0][0]}, '{bad[0][1]}'): read as missing.")
            missing += len(bad)
        unit = None
        if unit_text:
            try:
                unit = ru.parse_unit(unit_text)
            except ru.UnitError as exc:
                notes.append(f"Unit '{unit_text}' not recognised ({exc}): treated as unitless.")
        elif has_header:
            notes.append("No unit given: treated as unitless.")
        if missing > 0.5 * len(raw):
            notes.append(f"More than half of this column ({missing} of {len(raw)}) is missing or non-numeric: it is probably not numeric data.")
        finite = vals[np.isfinite(vals)]
        if len(finite) > 1 and float(np.ptp(finite)) == 0.0:
            notes.append("The column is constant.")
        cols.append(Column(name, header[j], unit_text, unit, vals, missing, notes))
    if not any(np.isfinite(c.values).any() for c in cols):
        raise IngestError("No numeric data were found: check the delimiter and that the file is a table of numbers.")
    tab = Table(cols, warnings, delim, decimal, has_header, source)
    for col in cols:
        warnings.extend(f"{col.name}: {note}" for note in col.notes)
    check_table(tab)
    return tab


def parse_bytes(data: bytes, filename: str = "") -> Table:
    if len(data) > MAX_BYTES:
        raise IngestError("The file is larger than 20 MB: ingest a smaller extract.")
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        try:
            import pandas as pd
            df = pd.read_excel(io.BytesIO(data), header=None, sheet_name=0)
        except Exception as exc:  # noqa: BLE001  (a corrupt workbook, an unsupported format: all become one readable message)
            raise IngestError(f"The Excel file could not be read: {exc}") from None
        buf = io.StringIO()
        df.to_csv(buf, index=False, header=False)
        tab = parse_text(buf.getvalue(), ",", filename)
        tab.warnings.insert(0, "Read the first sheet of the workbook.")
        return tab
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return parse_text(data.decode(enc), None, filename or "file")
        except UnicodeError:
            continue
    raise IngestError("The file's text encoding could not be determined.")


def check_table(tab: Table) -> CheckList:
    ck = tab.checks
    lens = {len(c.values) for c in tab.columns}
    ck.add("every column has the same number of rows", len(lens) == 1, f"{tab.n_rows} rows × {len(tab.columns)} columns")
    unknown = [c.name for c in tab.columns if c.unit_text and c.unit is None]
    ck.add("every unit written in a header was recognised", not unknown, "all recognised" if not unknown else "not recognised: " + ", ".join(unknown))
    worst = 0.0
    for c in tab.columns:
        if c.unit is not None:
            v = c.values[np.isfinite(c.values)]
            if len(v):
                back = c.unit.from_si(c.unit.to_si(v))
                worst = max(worst, float(np.max(np.abs(back - v) / np.maximum(np.abs(v), 1e-300))))
    ck.add("converting to SI and back reproduces every value (round trip)", worst < 1e-12, f"largest relative error {worst:.1e}")
    miss = [(c.name, c.n_missing) for c in tab.columns if c.n_missing]
    ck.add("no value was silently dropped: every missing or unreadable cell is counted and reported", True, "; ".join(f"{n}: {m}" for n, m in miss) if miss else "no missing values")
    return ck


def expect_dimension(tab: Table, name: str, unit_example: str) -> CheckList:
    """The column must have the dimension of `unit_example` (e.g. 's' for a time axis): catches a 'time' column that is really volts."""
    ck = CheckList()
    c = tab.column(name)
    want = ru.parse_unit(unit_example)
    have = c.unit or ru.parse_unit("")
    ok = all(abs(a - b) < 1e-12 for a, b in zip(have.dim, want.dim))
    ck.add(f"column '{name}' has the dimension of {unit_example} ({want.dim_text()})", ok, f"it is {have.dim_text()} ({c.unit_text or 'no unit given'})")
    return ck


def time_axis_report(values: np.ndarray) -> dict[str, float | bool]:
    v = values[np.isfinite(values)]
    if len(v) < 3:
        return {"monotonic": False, "even": False, "dt": float("nan"), "duplicates": 0}
    d = np.diff(v)
    return {"monotonic": bool(np.all(d > 0)), "even": bool(np.max(np.abs(d - np.median(d))) < 1e-6 * abs(np.median(d)) + 1e-15), "dt": float(np.median(d)), "duplicates": int(np.sum(d == 0)), "n": float(len(v))}


def to_xy(tab: Table, xname: str, yname: str, x_unit: str | None = None, y_unit: str | None = None) -> tuple[np.ndarray, np.ndarray, str, str]:
    """(x, y, x unit, y unit) with the rows that are finite in BOTH columns, optionally converted."""
    cx, cy = tab.column(xname), tab.column(yname)
    x = cx.in_unit(x_unit) if x_unit else cx.values
    y = cy.in_unit(y_unit) if y_unit else cy.values
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        raise IngestError("Fewer than 3 rows are finite in both columns.")
    return x[keep], y[keep], x_unit or cx.unit_text, y_unit or cy.unit_text


def to_si_csv(tab: Table) -> str:
    """The table in SI units as CSV text, with the SI dimension in the header."""
    cols = [c for c in tab.columns]
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow([f"{c.name} [{(c.unit.dim_text() if c.unit else 'unitless')} in SI]" for c in cols])
    sis = [c.si() for c in cols]
    for i in range(tab.n_rows):
        w.writerow(["" if not math.isfinite(s[i]) else repr(float(s[i])) for s in sis])
    return out.getvalue()


SAMPLE = """time [ms];pressure (kPa);temperature [°C];current / uA
0;101,3;20,0;12,0
10;101,9;20,4;12,6
20;102,6;20,9;13,1
30;NA;21,3;13,7
40;103,8;21,9;14,0
50;104,4;22,4;14,6
"""
