"""Extract the risk factors of a document, classify them and store them."""
import logging

import fitz
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.database.models import Document, RiskFactor
from app.risks.classifier import ClassifierUnavailable, classifier_name, classify
from app.risks.parser import parse_risks

logger = logging.getLogger(__name__)


def extract_risks(db: Session, document: Document, pdf: fitz.Document) -> list[RiskFactor]:
    """Replace the stored risks of a document. The caller owns the transaction.

    Without a classifier the risks are stored without a category, so the text is still there to read.
    """
    db.execute(delete(RiskFactor).where(RiskFactor.document_id == document.id))
    parsed = parse_risks(pdf)
    predictions, name = [None] * len(parsed), None
    if parsed:
        try:
            predictions, name = classify([r.text for r in parsed]), classifier_name()
        except ClassifierUnavailable as exc:
            logger.warning("Risks of document %s stored without categories: %s", document.id, exc)
    rows = [
        RiskFactor(
            document_id=document.id,
            number=risk.number,
            heading=risk.heading,
            text=risk.text,
            source_page_index=risk.page_index,
            category=prediction and prediction.category,
            confidence=prediction and prediction.confidence,
            classifier=name if prediction else None,
        )
        for risk, prediction in zip(parsed, predictions)
    ]
    db.add_all(rows)
    db.flush()
    return rows
