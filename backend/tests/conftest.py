"""Test setup: a separate PostgreSQL database and a temp folder for uploaded files.

Environment variables are set *before* the app is imported, so the app's engine and settings
point at the test database. pydantic-settings gives real env vars priority over .env.
"""
import os
import tempfile
from pathlib import Path

from sqlalchemy.engine import make_url

from app.config import get_settings as _base_settings  # noqa: E402  (reads .env for the base URL)

_base_url = make_url(_base_settings().database_url)
TEST_DB_NAME = f"{_base_url.database}_test"
os.environ["DATABASE_URL"] = _base_url.set(database=TEST_DB_NAME).render_as_string(hide_password=False)
os.environ["DOCUMENTS_DIR"] = tempfile.mkdtemp(prefix="ipo_test_docs_")
_base_settings.cache_clear()

import fitz  # noqa: E402
import pytest  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402


def _ensure_test_database() -> None:
    admin = create_engine(_base_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        exists = conn.scalar(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": TEST_DB_NAME})
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{TEST_DB_NAME}"'))
    admin.dispose()


_ensure_test_database()

from app.database.models import Base  # noqa: E402
from app.database.session import engine  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _schema():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture(autouse=True)
def _clean_tables():
    yield
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE documents RESTART IDENTITY CASCADE"))


# ---------- sample PDFs ----------

TEXT_PAGE_BODY = (
    "RISK FACTORS\n"
    "We derive a substantial portion of our revenue from a limited number of customers. "
    "The loss of any of these customers could adversely affect our business."
)
SCANNED_TEXT = "Revenue from operations increased"
TABLE_CELLS = [
    ["Particulars", "FY2025", "FY2024"],
    ["Revenue from operations", "810.00", "702.50"],
    ["Profit after tax", "72.00", "55.10"],
]


def _draw_table(page: fitz.Page, cells: list[list[str]], x0=72, y0=150, col_w=150, row_h=24) -> None:
    n_rows, n_cols = len(cells), len(cells[0])
    for r in range(n_rows + 1):  # ruling lines are what PyMuPDF's default "lines" strategy detects
        page.draw_line((x0, y0 + r * row_h), (x0 + n_cols * col_w, y0 + r * row_h))
    for c in range(n_cols + 1):
        page.draw_line((x0 + c * col_w, y0), (x0 + c * col_w, y0 + n_rows * row_h))
    for r, row in enumerate(cells):
        for c, value in enumerate(row):
            page.insert_text((x0 + c * col_w + 4, y0 + r * row_h + 16), value, fontsize=9)


def build_sample_pdf() -> bytes:
    """4 pages: text with printed page number '214', ruled table, image-only (scanned) page, blank page."""
    doc = fitz.open()

    p1 = doc.new_page()
    p1.insert_textbox(fitz.Rect(72, 72, 520, 300), TEXT_PAGE_BODY, fontsize=11)
    p1.insert_text((290, p1.rect.height - 30), "214", fontsize=10)  # footer page number

    p2 = doc.new_page()
    p2.insert_text((72, 120), "Summary of financial information (INR crore)", fontsize=11)
    _draw_table(p2, TABLE_CELLS)

    # Scanned page: render a text page to an image, then place only the image on a new page.
    scratch = fitz.open()
    sp = scratch.new_page()
    sp.insert_text((72, 120), SCANNED_TEXT, fontsize=28)
    png = sp.get_pixmap(dpi=200).tobytes("png")
    p3 = doc.new_page()
    p3.insert_image(p3.rect, stream=png)

    doc.new_page()  # blank

    data = doc.tobytes(garbage=3, deflate=True)  # compress, or the embedded image makes this ~10 MB
    doc.close()
    scratch.close()
    return data


@pytest.fixture(scope="session")
def sample_pdf_bytes() -> bytes:
    return build_sample_pdf()


@pytest.fixture
def sample_pdf(sample_pdf_bytes) -> fitz.Document:
    doc = fitz.open(stream=sample_pdf_bytes, filetype="pdf")
    yield doc
    doc.close()


@pytest.fixture
def documents_dir() -> Path:
    return Path(os.environ["DOCUMENTS_DIR"])
