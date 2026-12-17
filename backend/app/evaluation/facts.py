"""Collect what the checklist needs from the stored data of one document."""
import re
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import DocumentPage, FinancialMetric, FinancialStatement, OfferDetails
from app.evaluation.checklist import Facts
from app.financial.calculator import compute_ratios
from app.financial.figures import load_period_figures
from app.financial.trend_analyzer import compute_trends
from app.offer.extractor import split_stored_offer

FRONT_MATTER = 8  # the contents list repeats every section title
_SECTION = r"(?m)^[ \t]*(?:SECTION [IVX]+\W*)?"
_PAGES = {
    "basis_for_price": re.compile(_SECTION + r"BASIS FOR (?:THE )?(?:OFFER|ISSUE) PRICE[ \t]*$"),
    "capital_structure": re.compile(_SECTION + r"CAPITAL STRUCTURE[ \t]*$"),
    "litigation": re.compile(_SECTION + r"OUTSTANDING LITIGATION"),
    "risk_factors": re.compile(_SECTION + r"RISK FACTORS[ \t]*$"),
    "related_parties": re.compile(r"(?im)^.{0,60}related party transactions?[ \t]*$"),
    "customers": re.compile(r"(?i)\btop\s+(?:10|ten|five|5|three|3)\s+customers"),
}
_SHARES_BEFORE_RE = re.compile(
    r"outstanding prior to the (?:Offer|Issue)\b.{0,80}?(\d[\d,]{6,}) Equity Shares", re.IGNORECASE
)


def find_pages(texts: dict[int, str]) -> dict[str, int]:
    found = {}
    for name, pattern in _PAGES.items():
        index = next((i for i in sorted(texts) if i >= FRONT_MATTER and pattern.search(texts[i])), None)
        if index is not None:
            found[name] = index
    return found


def find_shares_before(texts: dict[int, str]) -> int | None:
    for index in sorted(texts):
        if match := _SHARES_BEFORE_RE.search(" ".join(texts[index].split())):
            return int(match[1].replace(",", ""))
    return None


def _diluted_eps(db: Session, document_id: int, consolidation: str | None) -> tuple[str, Decimal] | None:
    row = db.execute(
        select(FinancialStatement.period_label, FinancialMetric.normalized_value)
        .join(FinancialMetric)
        .where(
            FinancialStatement.document_id == document_id,
            FinancialStatement.source_kind == "full",
            FinancialStatement.consolidation_type == consolidation,
            FinancialStatement.period_months == 12,
            FinancialMetric.metric_name == "eps_diluted",
        )
        .order_by(FinancialStatement.period_end.desc())
    ).first()
    return None if row is None else (row[0], row[1])


def collect_facts(db: Session, document_id: int, price: Decimal | None) -> Facts:
    offer = db.scalar(select(OfferDetails).where(OfferDetails.document_id == document_id))
    consolidation, periods = load_period_figures(db, document_id)
    ratios = compute_ratios(periods)
    pages = select(DocumentPage.pdf_page_index, DocumentPage.text).where(DocumentPage.document_id == document_id)
    texts = dict(db.execute(pages).all())
    found = find_pages(texts)
    if offer is not None:
        found["cover"] = offer.source_page_index
    return Facts(
        split=split_stored_offer(offer, price) if offer else None,
        has_fresh_issue=bool(offer and offer.has_fresh_issue),
        has_offer_for_sale=bool(offer and offer.has_offer_for_sale),
        shares_before=find_shares_before(texts),
        price=price,
        periods=periods,
        ratios=ratios,
        trends=compute_trends(periods, ratios),
        diluted_eps=_diluted_eps(db, document_id, consolidation),
        pages=found,
    )
