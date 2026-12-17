"""Extracted financial statements of a document, the checks run on them, and the ratios and trends derived from them."""
from dataclasses import asdict
from typing import Annotated, Literal

import fitz
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database.models import (
    Document,
    DocumentPage,
    FinancialCheck,
    FinancialStatement,
    ProcessingStatus,
    VerificationStatus,
)
from app.database.schemas import (
    AnalysisOut,
    CheckOut,
    ExtractionSummary,
    MetricOut,
    ObservationOut,
    RatioInputOut,
    RatioOut,
    StatementOut,
    TrendOut,
    TrendPointOut,
)
from app.database.session import get_db
from app.financial.calculator import RATIOS, compute_ratios
from app.financial.extractor import extract_financials
from app.financial.figures import load_period_figures
from app.financial.trend_analyzer import compute_trends, find_observations

router = APIRouter(prefix="/documents/{document_id}/financials", tags=["financials"])


def _get_document(document_id: int, db: Session = Depends(get_db)) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return document


def _printed_labels(db: Session, document_id: int) -> dict[int, str | None]:
    pages = select(DocumentPage.pdf_page_index, DocumentPage.printed_page_label)
    return dict(db.execute(pages.where(DocumentPage.document_id == document_id)).all())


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
    labels = _printed_labels(db, document.id)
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


Consolidation = Annotated[
    Literal["consolidated", "standalone", "not_stated"] | None,
    Query(description="Default: consolidated if the document has it."),
]


@router.get("/ratios", response_model=list[RatioOut])
def get_ratios(
    consolidation: Consolidation = None,
    metric: str | None = Query(None, description="Return only this ratio"),
    document: Document = Depends(_get_document),
    db: Session = Depends(get_db),
):
    """Ratios and growth for every period. Computed on request, so they always match the stored metrics."""
    if metric is not None and metric not in {r.name for r in RATIOS}:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown ratio: {metric}")
    _, periods = load_period_figures(db, document.id, consolidation)
    labels = _printed_labels(db, document.id)
    return [
        RatioOut(
            metric=r.name,
            category=r.category,
            period_label=r.period_label,
            period_months=r.period_months,
            value=None if r.value is None else round(r.value, 4),
            unit=r.unit,
            reason=r.reason,
            note=r.note,
            formula=r.formula,
            has_failed_input=any(
                i.figure.verification_status == VerificationStatus.CHECK_FAILED for i in r.inputs
            ),
            inputs=[
                RatioInputOut(
                    metric=i.metric,
                    period_label=i.period_label,
                    value=i.figure.value,
                    page_number=None if i.figure.source_page_index is None else i.figure.source_page_index + 1,
                    printed_page_label=labels.get(i.figure.source_page_index),
                    verification_status=i.figure.verification_status,
                )
                for i in r.inputs
            ],
        )
        for r in compute_ratios(periods)
        if metric in (None, r.name)
    ]


@router.get("/analysis", response_model=AnalysisOut)
def get_analysis(
    consolidation: Consolidation = None,
    document: Document = Depends(_get_document),
    db: Session = Depends(get_db),
):
    """Full-year trends, and rule-based observations with the metrics that support them."""
    used, periods = load_period_figures(db, document.id, consolidation)
    ratios = compute_ratios(periods)
    trends = compute_trends(periods, ratios)
    return AnalysisOut(
        document_id=document.id,
        consolidation_type=used if periods else None,
        periods=[p.label for p in periods],
        trends=[
            TrendOut(
                metric=t.metric,
                unit=t.unit,
                direction=t.direction,
                change=round(t.change, 4),
                cagr=None if t.cagr is None else round(t.cagr, 4),
                points=[TrendPointOut(period_label=label, value=round(value, 4)) for label, value in t.points],
            )
            for t in trends
        ],
        observations=[ObservationOut(**asdict(o)) for o in find_observations(periods, ratios, trends)],
    )
