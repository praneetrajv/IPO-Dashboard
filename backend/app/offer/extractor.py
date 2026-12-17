"""Extract the offer size and planned uses of a document and store them as printed."""
from decimal import Decimal

import fitz
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.database.models import Document, DocumentPage, OfferDetails, OfferUse
from app.offer.parser import parse_offer
from app.offer.proceeds import Part, Split, Use, categorise, split_proceeds


def split_stored_offer(offer: OfferDetails, price: Decimal | None) -> Split:
    """The split of a stored offer. Raises PriceTooLow for a price that cannot be right."""
    fresh = Part(offer.fresh_shares, offer.fresh_crore) if offer.has_fresh_issue else None
    for_sale = Part(offer.sale_shares, offer.sale_crore) if offer.has_offer_for_sale else None
    uses = [Use(u.description, u.category, u.normalized_crore, u.source_page_index) for u in offer.uses]
    return split_proceeds(fresh, for_sale, uses, offer.source_page_index, price)


def extract_offer(db: Session, document: Document, pdf: fitz.Document) -> OfferDetails | None:
    """Replace the stored offer of a document. The caller owns the transaction. None if the RHP could not be read."""
    db.execute(delete(OfferDetails).where(OfferDetails.document_id == document.id))
    pages = select(DocumentPage.pdf_page_index, DocumentPage.text).where(DocumentPage.document_id == document.id)
    offer = parse_offer(pdf, dict(db.execute(pages).all()))
    if offer is None:
        return None

    fresh, for_sale = offer.fresh, offer.for_sale
    details = OfferDetails(
        document_id=document.id,
        has_fresh_issue=fresh is not None,
        fresh_shares=fresh and fresh.shares,
        fresh_amount=fresh and fresh.amount,
        fresh_unit=fresh and fresh.unit,
        fresh_crore=fresh and fresh.crore,
        has_offer_for_sale=for_sale is not None,
        sale_shares=for_sale and for_sale.shares,
        sale_amount=for_sale and for_sale.amount,
        sale_unit=for_sale and for_sale.unit,
        sale_crore=for_sale and for_sale.crore,
        source_page_index=offer.size_page_index,
        uses=[
            OfferUse(
                position=i,
                description=use.description,
                category=categorise(use.description),
                raw_text=use.raw_text,
                original_value=use.amount,
                original_unit=use.unit,
                normalized_crore=use.crore,
                source_page_index=use.page_index,
            )
            for i, use in enumerate(offer.objects)
        ],
    )
    db.add(details)
    db.flush()
    return details
