"""Orchestrates processing of one stored PDF: text, OCR fallback, tables, persisted page by page."""
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import fitz
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.models import Document, DocumentPage, DocumentTable, ExtractionMethod, ProcessingStatus
from app.database.session import SessionLocal
from app.financial.extractor import extract_financials
from app.ingestion import ocr
from app.ingestion.pdf_parser import detect_printed_page_label, extract_text, page_has_images
from app.ingestion.table_extractor import EXTRACTOR_NAME, extract_tables
from app.offer.extractor import extract_offer
from app.risks.extractor import extract_risks

logger = logging.getLogger(__name__)

COMMIT_EVERY_N_PAGES = 25  # progress becomes visible through /status at this granularity


def extract_page(page: fitz.Page) -> DocumentPage:
    """Decide how to read one page and return an (unsaved) DocumentPage."""
    settings = get_settings()
    text = extract_text(page)
    method, confidence = ExtractionMethod.TEXT, None

    if len(text) < settings.ocr_min_chars:
        if page_has_images(page):
            if ocr.is_tesseract_available():
                result = ocr.ocr_page(page, dpi=settings.ocr_dpi, language=settings.ocr_language)
                text, method, confidence = result.text, ExtractionMethod.OCR, result.mean_confidence
            else:
                method = ExtractionMethod.OCR_UNAVAILABLE
        elif not text:
            method = ExtractionMethod.EMPTY

    return DocumentPage(
        pdf_page_index=page.number,
        printed_page_label=detect_printed_page_label(page),
        text=text,
        char_count=len(text),
        extraction_method=method,
        ocr_confidence=confidence,
    )


def _extract_facts(db: Session, document: Document, pdf: fitz.Document) -> None:
    """Text and tables stay usable if one of these fails, so a failure is logged, not raised."""
    for extract in (extract_financials, extract_offer, extract_risks):
        try:
            with db.begin_nested():
                extract(db, document, pdf)
        except Exception:
            logger.exception("%s failed for document %s", extract.__name__, document.id)


def process_document(document_id: int, session_factory: Callable[[], Session] = SessionLocal) -> None:
    """Extract every page of a document. Safe to re-run: previous pages and tables are replaced."""
    with session_factory() as db:
        document = db.get(Document, document_id)
        if document is None:
            logger.error("Document %s not found", document_id)
            return

        document.processing_status = ProcessingStatus.PROCESSING
        document.processing_started_at = datetime.now(UTC)
        document.processing_finished_at = None
        document.error_message = None
        document.pages_processed = 0
        db.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))
        db.execute(delete(DocumentTable).where(DocumentTable.document_id == document_id))
        db.commit()

        try:
            with fitz.open(Path(document.storage_path)) as pdf:
                document.page_count = pdf.page_count
                for page in pdf:
                    page_row = extract_page(page)
                    page_row.document_id = document_id
                    db.add(page_row)

                    if page_row.extraction_method == ExtractionMethod.TEXT:  # no text layer, no tables to find
                        for table in extract_tables(page):
                            db.add(
                                DocumentTable(
                                    document_id=document_id,
                                    pdf_page_index=page.number,
                                    table_index=table.table_index,
                                    n_rows=table.n_rows,
                                    n_cols=table.n_cols,
                                    rows=table.rows,
                                    bbox=list(table.bbox),
                                    extractor=EXTRACTOR_NAME,
                                )
                            )

                    document.pages_processed = page.number + 1
                    if document.pages_processed % COMMIT_EVERY_N_PAGES == 0:
                        db.commit()

                db.flush()
                _extract_facts(db, document, pdf)

            document.processing_status = ProcessingStatus.COMPLETED
        except Exception as exc:
            logger.exception("Processing failed for document %s", document_id)
            db.rollback()
            document = db.get(Document, document_id)
            document.processing_status = ProcessingStatus.FAILED
            document.error_message = f"{type(exc).__name__}: {exc}"[:2000]
        finally:
            document.processing_finished_at = datetime.now(UTC)
            db.commit()
