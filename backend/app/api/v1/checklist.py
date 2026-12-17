"""The owner's IPO checklist for one document."""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.v1.financials import _get_document, _printed_labels
from app.api.v1.offer import IssuePrice
from app.database.models import Document
from app.database.schemas import ChecklistItemOut
from app.database.session import get_db
from app.evaluation.checklist import run_checklist
from app.evaluation.facts import collect_facts
from app.offer.proceeds import PriceTooLow

router = APIRouter(prefix="/documents/{document_id}/checklist", tags=["checklist"])


@router.get("", response_model=list[ChecklistItemOut])
def get_checklist(
    issue_price: IssuePrice = None, document: Document = Depends(_get_document), db: Session = Depends(get_db)
):
    """Rules of thumb applied to this RHP. No score and no recommendation; some checks must be made by a person."""
    try:
        checks = run_checklist(collect_facts(db, document.id, issue_price))
    except PriceTooLow as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    labels = _printed_labels(db, document.id)
    return [
        ChecklistItemOut(
            name=c.name,
            section=c.section,
            title=c.title,
            status=c.status,
            finding=c.finding,
            rule=c.rule,
            page_number=None if c.page_index is None else c.page_index + 1,
            printed_page_label=labels.get(c.page_index),
        )
        for c in checks
    ]
