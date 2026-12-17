"""Read who gets the IPO money from an RHP: the size of each part of the offer, and the planned uses.

Two printed sources are used:
1. The cover page table: offer type, fresh issue size, offer for sale size.
2. The table of uses in "Objects of the Offer/Issue", rebuilt from word positions because it is often not ruled.

RHPs are filed before the price is fixed, so many amounts are printed as "[●]". Those stay None and are never estimated.
"""
import re
from dataclasses import dataclass, field
from decimal import Decimal

import fitz

from app.financial.normalizer import detect_unit, parse_amount, to_crore
from app.ingestion.table_extractor import extract_tables

COVER_PAGES = 3
OBJECTS_PAGES = 4  # the table of uses is printed within this many pages of the section title

_BLANK = r"\[\s*[●•·]\s*\]"
_SHARES_RE = re.compile(r"(\d[\d,]*)\s+Equity\s+Shares", re.IGNORECASE)
_AMOUNT_RE = re.compile(r"aggregating\s+(?:to\s+)?(?:up\s*to\s+)?(?:₹|Rs\.?|INR)\s*(\d[\d,]*(?:\.\d+)?)\s*(.{0,12})", re.IGNORECASE)
_OBJECTS_TITLE_RE = re.compile(r"(?m)^[ \t]*OBJECTS OF THE (?:OFFER|ISSUE)[ \t]*$")
_VALUE_RE = re.compile(rf"^(?P<value>\d[\d,]*(?:\.\d+)?|{_BLANK})(?:\(\d+\)|[*#@^$])*$")
_END_RE = re.compile(r"^(total\b|(total )?net proceeds)", re.IGNORECASE)
_ITEM_NUMBER_RE = re.compile(r"^(\(?[ivx]+\)|\(?\d{1,2}[.)]|\(?[a-z]\))(\s+|$)", re.IGNORECASE)
_FOOTNOTE_RE = re.compile(r"(\s*(\(\d+\)|[*#@^$]))+$")
_LINE_TOLERANCE = 3
_UNIT_DISTANCE = 45  # points above the header within which "(in ₹ million)" belongs to the table


@dataclass(frozen=True)
class OfferPart:
    """The fresh issue or the offer for sale. Either number can be missing until the price is fixed."""

    shares: int | None = None
    amount: Decimal | None = None  # in the unit printed on the page
    unit: str | None = None

    @property
    def crore(self) -> Decimal | None:
        return None if self.amount is None else to_crore(self.amount, self.unit)


@dataclass(frozen=True)
class OfferObject:
    """One planned use of the money raised by the company."""

    description: str
    raw_text: str
    amount: Decimal | None
    unit: str | None
    page_index: int

    @property
    def crore(self) -> Decimal | None:
        return None if self.amount is None else to_crore(self.amount, self.unit)


@dataclass(frozen=True)
class Offer:
    fresh: OfferPart | None  # None: the company sells no new shares and receives nothing
    for_sale: OfferPart | None  # None: no existing shareholder sells
    size_page_index: int
    objects: list[OfferObject] = field(default_factory=list)


# ---------- size of the offer ----------


def _parse_part(cell: str) -> OfferPart | None:
    if re.search(r"not\s+applicable|^\s*(nil|n\.?a\.?|-)\s*$", cell, re.IGNORECASE):
        return None
    shares, amount = _SHARES_RE.search(cell), _AMOUNT_RE.search(cell)
    unit = None
    if amount:
        unit = detect_unit("₹ in " + re.sub(r"\s", "", amount[2]))  # narrow cells split words: "mill ion"
    return OfferPart(
        shares=int(shares[1].replace(",", "")) if shares else None,
        amount=parse_amount(amount[1]) if amount else None,
        unit=unit,
    )


def parse_size_row(row: list[str | None]) -> tuple[OfferPart | None, OfferPart | None] | None:
    """(fresh issue, offer for sale) from the cover table row: type | fresh issue | offer for sale | total | ..."""
    cells = [c for c in row if c]
    if not cells:
        return None
    kind = re.sub(r"\s+", " ", cells[0]).strip().lower()
    if kind not in ("fresh issue", "offer for sale", "fresh issue and offer for sale"):
        return None
    # Badly ruled covers repeat fragments of a cell in extra columns; a whole cell says "aggregating up to".
    sizes = [c for c in cells[1:] if re.search(r"not\s+applicable|aggregating", c, re.IGNORECASE)]
    if len(sizes) < 2:
        return None
    fresh, for_sale = _parse_part(sizes[0]), _parse_part(sizes[1])
    # The offer type must agree with the sizes, otherwise the columns were misread.
    if (fresh is not None) != ("fresh" in kind) or (for_sale is not None) != ("sale" in kind):
        return None
    return fresh, for_sale


# ---------- planned uses ----------


@dataclass
class _Line:
    y: float
    words: list[tuple]  # PyMuPDF words: x0, y0, x1, y1, text, ...

    @property
    def text(self) -> str:
        return " ".join(w[4] for w in self.words)


def _lines(page: fitz.Page) -> list[_Line]:
    lines: list[_Line] = []
    for word in sorted(page.get_text("words"), key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        y = (word[1] + word[3]) / 2
        if lines and abs(lines[-1].y - y) <= _LINE_TOLERANCE:
            lines[-1].words.append(word)
        else:
            lines.append(_Line(y, [word]))
    for line in lines:
        line.words.sort(key=lambda w: w[0])
    return lines


def _value_word(line: _Line, middle: float) -> tuple | None:
    """The leftmost amount or "[●]" in the right half. Later columns split the same amount by year."""
    for word in line.words:
        match = _VALUE_RE.match(word[4])
        # An amount always has a comma or decimals here, which keeps years and page numbers out.
        if word[0] > middle and match and re.search(r"[,.●•·]", match["value"]):
            return word
    return None


def _read_table(lines: list[_Line], unit: str | None, middle: float, page_index: int) -> list[OfferObject]:
    """Rows between a "Particulars" header and the "Net Proceeds" total. Empty if this is some other table."""
    rows: list[tuple[float, tuple]] = []  # y of the amount, amount word
    labels: list[tuple[float, str, float]] = []  # y, text, x0
    closed = False
    for line in lines:
        value = _value_word(line, middle)
        label_words = [w for w in line.words if value is None or w[2] < value[0]]
        label = " ".join(w[4] for w in label_words)
        if value and _END_RE.match(label):
            closed = True
            break
        if value:
            rows.append((line.y, value))
        if not rows and unit is None:
            unit = detect_unit(line.text)  # printed inside the header, below "Particulars"
        if label_words:
            labels.append((line.y, label, label_words[0][0]))
    if not closed or not rows or not labels:
        return []

    # Column headings start far to the right of the row labels.
    left = min(x for _, _, x in labels)
    labels = [item for item in labels if item[2] < left + 100]
    if not labels:
        return []
    # Amounts are printed beside the first line of a label, or centred on a label of several lines.
    centred = labels[0][0] < rows[0][0] - _LINE_TOLERANCE
    grouped: list[list[str]] = [[] for _ in rows]
    for y, text, _ in labels:
        if centred:
            index = min(range(len(rows)), key=lambda i: abs(rows[i][0] - y))
        else:
            index = max((i for i in range(len(rows)) if rows[i][0] <= y + _LINE_TOLERANCE), default=0)
        # The item number can sit on its own line, between the lines of a centred label.
        if text := _ITEM_NUMBER_RE.sub("", text):
            grouped[index].append(text)

    objects = []
    for (_, word), parts in zip(rows, grouped):
        text = _FOOTNOTE_RE.sub("", " ".join(parts))
        value = _VALUE_RE.match(word[4])["value"]
        if not text or re.match(r"(gross proceeds|\(?less)", text, re.IGNORECASE):
            return []  # the table that works out the net proceeds, not the uses
        objects.append(OfferObject(text, word[4], parse_amount(value), unit, page_index))
    return objects


def parse_objects(pdf: fitz.Document, page_texts: dict[int, str]) -> list[OfferObject]:
    """The planned uses, from the first matching table of the section. The summary copy near the front comes last."""
    for start in sorted((i for i, text in page_texts.items() if _OBJECTS_TITLE_RE.search(text)), reverse=True):
        for index in range(start, min(start + OBJECTS_PAGES, pdf.page_count)):
            page = pdf[index]
            lines = _lines(page)
            for i, line in enumerate(lines):
                if any(w[4] == "Particulars" for w in line.words):
                    near = [detect_unit(a.text) for a in lines[: i + 1] if line.y - a.y <= _UNIT_DISTANCE]
                    unit = next((u for u in reversed(near) if u), None)
                    if objects := _read_table(lines[i + 1 :], unit, page.rect.width / 2, index):
                        return objects
    return []


def parse_offer(pdf: fitz.Document, page_texts: dict[int, str]) -> Offer | None:
    """None if the cover table could not be read: without it we cannot say who receives the money."""
    for index in range(min(COVER_PAGES, pdf.page_count)):
        for table in extract_tables(pdf[index]):
            for row in table.rows:
                if parts := parse_size_row(row):
                    fresh, for_sale = parts
                    objects = parse_objects(pdf, page_texts) if fresh else []
                    return Offer(fresh, for_sale, index, objects)
    return None
