"""Size of the IPO and where the money goes."""
from decimal import Decimal
from typing import Annotated

import fitz
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.v1.financials import _get_document, _printed_labels
from app.database.models import Document, OfferDetails, ProcessingStatus
from app.database.schemas import OfferOut, ProceedsSliceOut
from app.database.session import get_db
from app.offer.extractor import extract_offer, split_stored_offer
from app.offer.proceeds import PriceTooLow

router = APIRouter(prefix="/documents/{document_id}/offer", tags=["offer"])

IssuePrice = Annotated[Decimal | None, Query(gt=0, le=1_000_000, description="Rupees per share, if announced")]


def _to_out(db: Session, offer: OfferDetails, price: Decimal | None) -> OfferOut:
    try:
        split = split_stored_offer(offer, price)
    except PriceTooLow as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    labels = _printed_labels(db, offer.document_id)

    def number(value: Decimal | None, places: int = 2) -> float | None:
        return None if value is None else float(round(value, places))

    return OfferOut(
        document_id=offer.document_id,
        fresh_shares=offer.fresh_shares,
        sale_shares=offer.sale_shares,
        has_fresh_issue=offer.has_fresh_issue,
        has_offer_for_sale=offer.has_offer_for_sale,
        fresh_crore=number(split.fresh),
        sale_crore=number(split.for_sale),
        total_crore=number(split.total),
        issue_price=number(price),
        needs_price=any(
            shares is not None and crore is None
            for shares, crore in ((offer.fresh_shares, offer.fresh_crore), (offer.sale_shares, offer.sale_crore))
        ),
        reason=split.reason,
        slices=[
            ProceedsSliceOut(
                category=s.category,
                description=s.description,
                amount_crore=number(s.crore),
                percent=number(s.percent),
                source=s.source,
                page_number=s.page_index + 1,
                printed_page_label=labels.get(s.page_index),
            )
            for s in split.slices
        ],
    )


@router.get("", response_model=OfferOut)
def get_offer(
    issue_price: IssuePrice = None, document: Document = Depends(_get_document), db: Session = Depends(get_db)
):
    """Where the money goes. Pass issue_price to fill in amounts the RHP could not state."""
    offer = db.scalar(select(OfferDetails).where(OfferDetails.document_id == document.id))
    if offer is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No offer details were extracted from this document")
    return _to_out(db, offer, issue_price)


@router.post("/extract", response_model=OfferOut)
def run_extraction(document: Document = Depends(_get_document), db: Session = Depends(get_db)):
    """Re-run only this extraction, e.g. for a document processed before this feature existed."""
    if document.processing_status != ProcessingStatus.COMPLETED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Document has not finished processing")
    with fitz.open(document.storage_path) as pdf:
        offer = extract_offer(db, document, pdf)
    db.commit()
    if offer is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The offer size table was not found on the cover pages")
    return _to_out(db, offer, None)
