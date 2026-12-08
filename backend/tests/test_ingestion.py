"""Unit tests for the ingestion building blocks (no HTTP, no database)."""
import io

import pytest

from app.database.models import ExtractionMethod
from app.ingestion import ocr
from app.ingestion.document_processor import extract_page
from app.ingestion.pdf_parser import InvalidPDF, detect_printed_page_label, extract_text, inspect_pdf
from app.ingestion.storage import UploadRejected, save_pdf_stream
from app.ingestion.table_extractor import extract_tables
from tests.conftest import SCANNED_TEXT, TABLE_CELLS

requires_tesseract = pytest.mark.skipif(not ocr.is_tesseract_available(), reason="Tesseract not installed")


def test_extract_text_reads_text_layer(sample_pdf):
    text = extract_text(sample_pdf[0])
    assert "RISK FACTORS" in text
    assert "limited number of customers" in text


def test_printed_page_label_detected_from_footer(sample_pdf):
    assert detect_printed_page_label(sample_pdf[0]) == "214"


def test_printed_page_label_none_when_absent(sample_pdf):
    assert detect_printed_page_label(sample_pdf[3]) is None


def test_extract_tables_returns_grid(sample_pdf):
    tables = extract_tables(sample_pdf[1])
    assert len(tables) == 1
    assert tables[0].rows == TABLE_CELLS
    assert (tables[0].n_rows, tables[0].n_cols) == (3, 3)


def test_page_without_tables_returns_empty_list(sample_pdf):
    assert extract_tables(sample_pdf[0]) == []


def test_text_page_uses_text_method(sample_pdf):
    page = extract_page(sample_pdf[0])
    assert page.extraction_method == ExtractionMethod.TEXT
    assert page.ocr_confidence is None


def test_blank_page_marked_empty(sample_pdf):
    page = extract_page(sample_pdf[3])
    assert page.extraction_method == ExtractionMethod.EMPTY
    assert page.text == ""


def test_scanned_page_goes_to_ocr_path(sample_pdf):
    page = extract_page(sample_pdf[2])
    expected = ExtractionMethod.OCR if ocr.is_tesseract_available() else ExtractionMethod.OCR_UNAVAILABLE
    assert page.extraction_method == expected


@requires_tesseract
def test_ocr_reads_scanned_page(sample_pdf):
    result = ocr.ocr_page(sample_pdf[2], dpi=300, language="eng")
    assert SCANNED_TEXT.lower() in result.text.lower()
    assert result.mean_confidence is not None and result.mean_confidence > 60


def test_inspect_pdf(tmp_path, sample_pdf_bytes):
    path = tmp_path / "a.pdf"
    path.write_bytes(sample_pdf_bytes)
    info = inspect_pdf(path)
    assert info.page_count == 4


def test_inspect_pdf_rejects_corrupt_file(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not really a pdf")
    with pytest.raises(InvalidPDF):
        inspect_pdf(path)


def test_save_pdf_stream_is_content_addressed(tmp_path, sample_pdf_bytes):
    first = save_pdf_stream(io.BytesIO(sample_pdf_bytes), tmp_path, max_bytes=10_000_000)
    second = save_pdf_stream(io.BytesIO(sample_pdf_bytes), tmp_path, max_bytes=10_000_000)
    assert first.path == second.path == tmp_path / f"{first.sha256}.pdf"
    assert first.size_bytes == len(sample_pdf_bytes)
    assert [p.name for p in tmp_path.iterdir()] == [f"{first.sha256}.pdf"]  # no leftover temp files


def test_save_pdf_stream_rejects_non_pdf(tmp_path):
    with pytest.raises(UploadRejected, match="not a PDF"):
        save_pdf_stream(io.BytesIO(b"hello world"), tmp_path, max_bytes=1000)
    assert list(tmp_path.iterdir()) == []


def test_save_pdf_stream_enforces_size_limit(tmp_path, sample_pdf_bytes):
    with pytest.raises(UploadRejected, match="limit"):
        save_pdf_stream(io.BytesIO(sample_pdf_bytes), tmp_path, max_bytes=100)
    assert list(tmp_path.iterdir()) == []
