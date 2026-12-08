"""Initial table extraction with PyMuPDF's built-in table finder.

This captures tables as raw grids of strings with their page and position. Interpreting them
(which table is the balance sheet, which column is FY2025, units) is Sprint 2's job.
"""
import logging
from dataclasses import dataclass

import fitz

logger = logging.getLogger(__name__)

EXTRACTOR_NAME = "pymupdf.find_tables"


@dataclass(frozen=True)
class ExtractedTable:
    table_index: int
    rows: list[list[str | None]]
    bbox: tuple[float, float, float, float]

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def n_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)


def _clean_cell(cell: str | None) -> str | None:
    if cell is None:
        return None
    cleaned = " ".join(cell.split())  # collapse line breaks inside cells
    return cleaned or None


def extract_tables(page: fitz.Page) -> list[ExtractedTable]:
    """Return the non-trivial tables on a page (at least 2 rows, 2 columns and some content)."""
    try:
        found = page.find_tables()
    except Exception:  # the table finder can fail on unusual page structures; never fail the document
        logger.exception("Table detection failed on page %s", page.number)
        return []

    tables: list[ExtractedTable] = []
    for table in found.tables:
        rows = [[_clean_cell(c) for c in row] for row in table.extract()]
        rows = [r for r in rows if any(r)]  # drop fully empty rows
        if len(rows) < 2 or max((len(r) for r in rows), default=0) < 2:
            continue
        tables.append(ExtractedTable(table_index=len(tables), rows=rows, bbox=tuple(round(v, 2) for v in table.bbox)))
    return tables
