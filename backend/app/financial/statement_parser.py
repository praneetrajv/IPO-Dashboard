"""Rebuild borderless financial statements from word positions.

How it works, per page:
1. Find the value columns: amounts in one column share a right edge, so cluster them on x1.
2. Read the header above the first amount to learn which reporting period each column is.
3. Group words into lines by vertical position. Words inside a column's x-range are values,
   words to the left of the first column are the row label.

No amount is guessed: a column whose period cannot be read is dropped, not assumed.
"""
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal
from statistics import median

import fitz

from app.financial.normalizer import detect_unit, parse_amount

# ---------- data structures ----------


@dataclass(frozen=True)
class Period:
    end: date
    months: int  # 12 for a full year; fewer for an interim ("stub") period

    @property
    def is_annual(self) -> bool:
        return self.months == 12

    @property
    def label(self) -> str:
        """'FY2026' for a full year, '3M FY2027' for the first quarter of the following year."""
        if self.is_annual:
            return f"FY{self.end.year}"
        fy_end_month = (self.end.month - self.months - 1) % 12 + 1
        year = self.end.year + (1 if self.end.month > fy_end_month else 0)
        return f"{self.months}M FY{year}"


@dataclass(frozen=True)
class Cell:
    raw: str
    value: Decimal


@dataclass
class Row:
    label: str  # as printed, without the note reference
    cells: dict[Period, Cell]
    page_index: int
    section: str | None = None


@dataclass
class Statement:
    statement_type: str  # balance_sheet | profit_and_loss | cash_flow
    consolidation: str  # consolidated | standalone | not_stated
    source_kind: str  # full (the annexure) | summary (the abridged copy earlier in the RHP)
    unit: str | None
    periods: list[Period]
    rows: list[Row] = field(default_factory=list)


@dataclass(frozen=True)
class _Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass(frozen=True)
class _Column:
    x0: float
    x1: float
    period: Period | None = None

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass
class _Line:
    y: float
    label: str
    cells: dict[int, str]


# ---------- finding statement pages ----------

_TITLE_RE = re.compile(
    r"(?P<summary>summary\s+of\s+)?(?:the\s+)?restated\s+(?:(?P<cons>consolidated|standalone)\s+)?(?:summary\s+)?"
    r"(?:(?:statement\s+of\s+)?(?P<kind>assets\s+and\s+liabilities|profit\s+(?:and|&)\s+loss|cash\s+flows?)"
    r"|(?P<bs>balance\s+sheet))(?:\s+statement)?\s*(?:\(cont[^)]*\))?$",
    re.IGNORECASE,
)
_TITLE_SEARCH_LINES = 10


@dataclass(frozen=True)
class Title:
    statement_type: str
    consolidation: str
    source_kind: str


def detect_title(page_text: str) -> Title | None:
    """Recognise a statement heading near the top of a page. Prose mentions do not end in the title, so they fail."""
    lines = [" ".join(line.split()) for line in page_text.splitlines() if line.strip()]
    for line in lines[:_TITLE_SEARCH_LINES]:
        match = _TITLE_RE.search(line)
        if not match:
            continue
        kind = (match.group("kind") or "").lower()
        if match.group("bs") or kind.startswith("assets"):
            statement_type = "balance_sheet"
        elif kind.startswith("profit"):
            statement_type = "profit_and_loss"
        else:
            statement_type = "cash_flow"
        return Title(
            statement_type=statement_type,
            consolidation=(match.group("cons") or "not_stated").lower(),
            source_kind="summary" if match.group("summary") else "full",
        )
    return None


# ---------- periods ----------

_MONTHS = {
    m: i
    for i, m in enumerate(
        "january february march april may june july august september october november december".split(), start=1
    )
}
_MONTH_ALT = "|".join(_MONTHS)
_DATE_RES = [
    re.compile(rf"\b(?P<m>{_MONTH_ALT})\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s+(?P<y>20\d\d)\b", re.IGNORECASE),
    re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<m>{_MONTH_ALT})\s*,?\s+(?P<y>20\d\d)\b", re.IGNORECASE),
]


def _find_date(text: str) -> date | None:
    for pattern in _DATE_RES:
        if match := pattern.search(text):
            try:
                return date(int(match["y"]), _MONTHS[match["m"].lower()], int(match["d"]))
            except ValueError:
                return None
    return None


def build_periods(ends: list[date]) -> list[Period]:
    """Tell full years from interim periods by the year-end month (March for nearly all Indian companies)."""
    months = Counter(d.month for d in ends)
    year_end = 3 if 3 in months else months.most_common(1)[0][0]
    return [Period(end=d, months=(d.month - year_end) % 12 or 12) for d in ends]


# ---------- page geometry ----------

# Amounts that can define a column: they need a decimal point or a thousands separator, which keeps
# page numbers, years and note references from creating columns of their own.
_SEED_RE = re.compile(r"^\(?-?(?:\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\.\d+)\)?$")
_COLUMN_GAP = 15.0  # points between right edges of neighbouring columns, at minimum
_LINE_TOLERANCE = 2.5  # points; words whose centres are this close are on one line
_NOTE_REF_RE = re.compile(r"\s+\d{1,2}(?:\.\d{1,2})?[a-z]?$", re.IGNORECASE)


def _words(page: fitz.Page) -> list[_Word]:
    return [_Word(*w[:4], w[4]) for w in page.get_text("words")]


def _find_columns(words: list[_Word]) -> list[_Column]:
    seeds = sorted((w for w in words if _SEED_RE.match(w.text)), key=lambda w: w.x1)
    clusters: list[list[_Word]] = []
    for word in seeds:
        if clusters and word.x1 - clusters[-1][-1].x1 <= _COLUMN_GAP:
            clusters[-1].append(word)
        else:
            clusters.append([word])
    if not clusters:
        return []
    # Note references like "3.1" also look like amounts, but there are only a few of them.
    minimum = max(3, 0.4 * max(len(c) for c in clusters))
    return [_Column(min(w.x0 for w in c), max(w.x1 for w in c)) for c in clusters if len(c) >= minimum]


def _group_lines(words: list[_Word]) -> list[list[_Word]]:
    lines: list[list[_Word]] = []
    for word in sorted(words, key=lambda w: w.yc):
        if lines and word.yc - lines[-1][0].yc <= _LINE_TOLERANCE:
            lines[-1].append(word)
        else:
            lines.append([word])
    return [sorted(line, key=lambda w: w.x0) for line in lines]


def _nearest(columns: list[_Column], x: float) -> int:
    return min(range(len(columns)), key=lambda i: abs(columns[i].xc - x))


def _assign_periods(header: list[_Word], columns: list[_Column]) -> list[_Column]:
    """Match header dates to columns. Dates may sit on one line or wrap ('As at June' / '30, 2026')."""
    ends: dict[int, date] = {}
    stacked: dict[int, list[str]] = {}
    for line in _group_lines(header):
        # Split the line into chunks at wide gaps, and wherever a new month name starts.
        chunks: list[list[_Word]] = []
        for word in line:
            new_month = word.text.lower() in _MONTHS and chunks and any(
                w.text.lower() in _MONTHS or re.search(r"\d", w.text) for w in chunks[-1]
            )
            if chunks and word.x0 - chunks[-1][-1].x1 <= 4.5 and not new_month:
                chunks[-1].append(word)
            else:
                chunks.append([word])
        for chunk in chunks:
            text = " ".join(w.text for w in chunk)
            index = _nearest(columns, (chunk[0].x0 + chunk[-1].x1) / 2)
            if found := _find_date(text):
                ends[index] = found
            else:
                stacked.setdefault(index, []).append(text)
    for index, parts in stacked.items():
        if index not in ends and (found := _find_date(" ".join(parts))):
            ends[index] = found
    if not ends or len(set(ends.values())) != len(ends):
        return []
    order = sorted(ends)
    periods = dict(zip(order, build_periods([ends[i] for i in order])))
    return [replace(columns[i], period=periods[i]) for i in order]


def _build_lines(words: list[_Word], columns: list[_Column]) -> list[_Line]:
    left_edge = columns[0].x0 - 1
    lines = []
    for group in _group_lines(words):
        cells: dict[int, str] = {}
        label_words: list[str] = []
        has_seed = False
        for word in group:
            column = next((i for i, c in enumerate(columns) if c.x0 - 3 <= word.x0 and word.x1 <= c.x1 + 3), None)
            if column is not None and parse_amount(word.text) is not None and column not in cells:
                cells[column] = word.text
                has_seed = has_seed or bool(_SEED_RE.match(word.text))
            elif word.x1 <= left_edge:
                label_words.append(word.text)
        # A lone integer (the page number) or a lone dash is not a row of amounts.
        if not has_seed and len(cells) < 2:
            cells = {}
        lines.append(_Line(y=group[0].yc, label=" ".join(label_words), cells=cells))
    return lines


def _merge_offset_lines(lines: list[_Line], n_columns: int) -> list[_Line]:
    """Join one printed row whose values sit at different heights (seen when labels wrap).

    Nil amounts are printed as "-", so a genuine row has a value in every column. Two neighbouring lines
    are joined only if their columns do not overlap and together they fill the row completely.
    """
    value_ys = [line.y for line in lines if line.cells]
    gaps = [b - a for a, b in zip(value_ys, value_ys[1:])]
    if not gaps:
        return lines
    max_gap = 1.1 * median(gaps)
    merged: list[_Line] = []
    for line in lines:
        previous = merged[-1] if merged else None
        if (
            previous and previous.cells and line.cells
            and line.y - previous.y < max_gap
            and not previous.cells.keys() & line.cells.keys()
            and len(previous.cells) + len(line.cells) == n_columns
        ):
            previous.cells.update(line.cells)
            previous.label = f"{previous.label} {line.label}".strip()
        else:
            merged.append(line)
    return merged


_END_OF_TABLE_RE = re.compile(
    r"^(the accompanying notes|the above (restated )?(statement|summary)|as per our report|for and on behalf|note:)",
    re.IGNORECASE,
)


def parse_page(
    page: fitz.Page, inherited: list[_Column] | None = None
) -> tuple[list[_Column], list[Row]] | None:
    """Parse one page. `inherited` supplies the columns for a continuation page that has no header."""
    words = _words(page)
    found = _find_columns(words)
    if len(found) < 2:
        return None

    first_value_y = min(
        w.yc for w in words if _SEED_RE.match(w.text) and any(c.x0 - 1 <= w.x0 and w.x1 <= c.x1 + 1 for c in found)
    )
    header = [w for w in words if w.yc < first_value_y - _LINE_TOLERANCE]
    if inherited is None:
        columns = _assign_periods(header, found)
    else:
        if len(found) != len(inherited) or any(abs(a.x1 - b.x1) > 8 for a, b in zip(found, inherited)):
            return None
        columns = [replace(f, period=i.period) for f, i in zip(found, inherited)]
    if not columns:
        return None

    rows: list[Row] = []
    for line in _merge_offset_lines(_build_lines(words, columns), len(columns)):
        if _END_OF_TABLE_RE.match(line.label):
            break
        cells = {columns[i].period: Cell(raw, parse_amount(raw)) for i, raw in line.cells.items()}
        label = _NOTE_REF_RE.sub("", line.label) if cells else line.label
        if re.fullmatch(r"\d{1,2}(\.\d+)?", label):  # nothing but a note reference
            label = ""
        if label or cells:
            rows.append(Row(label=label, cells=cells, page_index=page.number))
    return columns, rows


# ---------- whole document ----------


def parse_statements(pdf: fitz.Document, page_texts: dict[int, str]) -> list[Statement]:
    """Find and parse every restated statement. `page_texts` maps physical page index to its extracted text."""
    statements: list[Statement] = []
    current: tuple[Title, Statement, list[_Column], int] | None = None

    for index in sorted(page_texts):
        text = page_texts[index]
        title = detect_title(text)
        follows = current is not None and index == current[3] + 1

        if title is None:
            # An untitled next page with the same columns continues the statement.
            top = " ".join(text.split())[:300]
            if follows and not re.search(r"\b(annexure|statement of|notes? to)\b", top, re.IGNORECASE):
                if parsed := parse_page(pdf[index], inherited=current[2]):
                    current[1].rows.extend(parsed[1])
                    current = (current[0], current[1], parsed[0], index)
                    continue
            current = None
            continue

        parsed = parse_page(pdf[index])
        if parsed is None:
            current = None
            continue
        columns, rows = parsed
        periods = [c.period for c in columns]
        if follows and current[0] == title and current[1].periods == periods:
            current[1].rows.extend(rows)
            current = (title, current[1], columns, index)
            continue
        statement = Statement(
            statement_type=title.statement_type,
            consolidation=title.consolidation,
            source_kind=title.source_kind,
            unit=detect_unit(text),
            periods=periods,
            rows=rows,
        )
        statements.append(statement)
        current = (title, statement, columns, index)
    return statements
