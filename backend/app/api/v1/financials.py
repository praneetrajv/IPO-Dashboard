"""Extracted financial statements of a document, and the checks run on them."""
from dataclasses import asdict
from typing import Literal

import fitz
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database.models import Document, DocumentPage, FinancialCheck, FinancialStatement, ProcessingStatus
from app.database.schemas import CheckOut, ExtractionSummary, MetricOut, StatementOut
from app.database.session import get_db
from app.financial.extractor import extract_financials

router = APIRouter(prefix="/documents/{document_id}/financials", tags=["financials"])


def _get_document(document_id: int, db: Session = Depends(get_db)) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return document


@router.post("/extract", response_model=ExtractionSummary)
def run_extraction(document: Document = Depends(_get_document), db: Session = Depends(get_db)):
    """Re-run only the financial extraction, reusing the stored page text (takes seconds, not minutes)."""
    if document.processing_status != ProcessingStatus.COMPLETED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Document has not finished processing")
    with fitz.open(document.storage_path) as pdf:
        result = extract_financials(db, document, pdf)
    db.commit()
    return ExtractionSummary(document_id=document.id, **asdict(result))


@router.get("", response_model=list[StatementOut])
def get_financials(
    source_kind: Literal["full", "summary"] = Query("full", description="full: the annexure. summary: abridged copy."),
    document: Document = Depends(_get_document),
    db: Session = Depends(get_db),
):
    statements = db.scalars(
        select(FinancialStatement)
        .where(FinancialStatement.document_id == document.id, FinancialStatement.source_kind == source_kind)
        .options(selectinload(FinancialStatement.metrics))
        .order_by(FinancialStatement.statement_type, FinancialStatement.period_end.desc())
    ).all()
    labels = dict(
        db.execute(
            select(DocumentPage.pdf_page_index, DocumentPage.printed_page_label).where(
                DocumentPage.document_id == document.id
            )
        ).all()
    )
    return [
        StatementOut(
            statement_type=s.statement_type,
            source_kind=s.source_kind,
            consolidation_type=s.consolidation_type,
            period_label=s.period_label,
            period_end=s.period_end,
            period_months=s.period_months,
            metrics=[
                MetricOut(
                    metric=m.metric_name,
                    original_value=m.original_value,
                    original_unit=m.original_unit,
                    normalized_value=m.normalized_value,
                    normalized_unit=m.normalized_unit,
                    raw_text=m.raw_text,
                    source_label=m.source_label,
                    page_number=m.source_page_index + 1,
                    printed_page_label=labels.get(m.source_page_index),
                    verification_status=m.verification_status,
                )
                for m in s.metrics
            ],
        )
        for s in statements
    ]


@router.get("/checks", response_model=list[CheckOut])
def get_checks(
    failed_only: bool = False, document: Document = Depends(_get_document), db: Session = Depends(get_db)
):
    query = select(FinancialCheck).where(FinancialCheck.document_id == document.id).order_by(FinancialCheck.id)
    if failed_only:
        query = query.where(FinancialCheck.passed.is_(False))
    return [
        CheckOut(
            name=c.name,
            description=c.description,
            source_kind=c.source_kind,
            consolidation_type=c.consolidation_type,
            period_label=c.period_label,
            passed=c.passed,
            expected=c.expected,
            actual=c.actual,
            difference=c.actual - c.expected,
            metric_names=c.metric_names,
        )
        for c in db.scalars(query)
    ]
