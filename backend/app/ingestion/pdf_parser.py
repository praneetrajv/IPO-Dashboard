"""Page-level PDF parsing with PyMuPDF (imported as `fitz`)."""
import re
from dataclasses import dataclass
from pathlib import Path

import fitz


class InvalidPDF(ValueError):
    """The file cannot be opened or read as a PDF."""


@dataclass(frozen=True)
class PdfInfo:
    page_count: int
    metadata: dict


def inspect_pdf(path: Path) -> PdfInfo:
    """Open the PDF and check that it is readable. Raises InvalidPDF otherwise."""
    try:
        with fitz.open(path) as doc:
            if doc.needs_pass:
                raise InvalidPDF("PDF is password-protected.")
            if doc.page_count == 0:
                raise InvalidPDF("PDF has no pages.")
            metadata = {k: v for k, v in (doc.metadata or {}).items() if v}
            return PdfInfo(page_count=doc.page_count, metadata=metadata)
    except (fitz.FileDataError, RuntimeError) as exc:
        raise InvalidPDF(f"Could not open PDF: {exc}") from exc


def extract_text(page: fitz.Page) -> str:
    """Text layer of the page in reading order (sort=True orders blocks top-to-bottom, left-to-right)."""
    return page.get_text("text", sort=True).strip()


def page_has_images(page: fitz.Page) -> bool:
    return bool(page.get_images(full=False))


# A printed page number on its own: "214", "xii", "Page 214", "214 | Page", "- 214 -"
_PAGE_NUMBER_RE = re.compile(
    r"^(?:page\s+)?[-–\s]*(\d{1,4}|[ivxlcdm]{1,8})[-–\s]*(?:\|\s*page)?$", re.IGNORECASE
)
_MARGIN_FRACTION = 0.08  # look only in the top/bottom 8% of the page


def detect_printed_page_label(page: fitz.Page) -> str | None:
    """Find the page number printed on the page, which often differs from its physical index.

    1. Use the PDF's own page labels if the producer defined them.
    2. Otherwise look for a short block in the header/footer margin that looks like a page number.
       Bottom margin is checked first because Indian offer documents usually number pages in the footer.
    """
    label = page.get_label()
    if label:
        return label

    height = page.rect.height
    top_limit, bottom_limit = height * _MARGIN_FRACTION, height * (1 - _MARGIN_FRACTION)
    footer, header = [], []
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        candidate = " ".join(text.split())
        match = _PAGE_NUMBER_RE.match(candidate)
        if not match:
            continue
        if y0 >= bottom_limit:
            footer.append(match.group(1))
        elif y1 <= top_limit:
            header.append(match.group(1))
    found = footer or header
    return found[0] if found else None
