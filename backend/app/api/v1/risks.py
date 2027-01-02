"""Risk factors of a document, grouped by the category the risk classifier gave them."""
import fitz
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.v1.financials import _get_document, _printed_labels
from app.database.models import Document, ProcessingStatus, RiskFactor
from app.database.schemas import RiskCategoryOut, RiskFactorsOut, RiskOut
from app.database.session import get_db
from app.risks.classifier import ClassifierUnavailable, classifier_name
from app.risks.extractor import extract_risks

router = APIRouter(prefix="/documents/{document_id}/risks", tags=["risks"])

GENERAL = "general"


def _to_out(db: Session, document_id: int, risks: list[RiskFactor]) -> RiskFactorsOut:
    labels = _printed_labels(db, document_id)

    def out(r: RiskFactor) -> RiskOut:
        return RiskOut(
            number=r.number, heading=r.heading, text=r.text, page_number=r.source_page_index + 1,
            printed_page_label=labels.get(r.source_page_index), confidence=r.confidence,
        )

    classified = bool(risks) and all(r.category is not None for r in risks)
    reason = None
    if not risks:
        reason = "No numbered risk factors were found in this document"
    elif not classified:
        try:
            classifier_name()
            reason = "The risks were extracted before the classifier was available: run the extraction again"
        except ClassifierUnavailable as exc:
            reason = str(exc)
    groups: dict[str, list[RiskFactor]] = {}
    for r in risks if classified else []:
        groups.setdefault(r.category, []).append(r)
    order = sorted(groups, key=lambda c: (c == GENERAL, -len(groups[c]), c))
    return RiskFactorsOut(
        document_id=document_id,
        total=len(risks),
        classified=classified,
        classifier=risks[0].classifier if classified else None,
        reason=reason,
        categories=[RiskCategoryOut(category=c, count=len(groups[c]), risks=[out(r) for r in groups[c]]) for c in order],
        unclassified=[] if classified else [out(r) for r in risks],
    )


@router.get("", response_model=RiskFactorsOut)
def get_risks(document: Document = Depends(_get_document), db: Session = Depends(get_db)):
    """The numbered risk factors, grouped by category. Categories come from a model and can be wrong."""
    risks = db.scalars(
        select(RiskFactor).where(RiskFactor.document_id == document.id).order_by(RiskFactor.number)
    ).all()
    return _to_out(db, document.id, list(risks))


@router.post("/extract", response_model=RiskFactorsOut)
def run_extraction(document: Document = Depends(_get_document), db: Session = Depends(get_db)):
    """Re-run only this extraction, e.g. for a document processed before this feature or the model existed."""
    if document.processing_status != ProcessingStatus.COMPLETED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Document has not finished processing")
    with fitz.open(document.storage_path) as pdf:
        risks = extract_risks(db, document, pdf)
    db.commit()
    return _to_out(db, document.id, risks)
