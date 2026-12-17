"""Extract a document's restated financial statements, validate them and store the result."""
import logging
from dataclasses import dataclass, field

import fitz
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.database.models import (
    Document,
    DocumentPage,
    FinancialCheck,
    FinancialMetric,
    FinancialStatement,
    VerificationStatus,
)
from app.financial.metrics import RULES, is_per_share, map_metrics
from app.financial.normalizer import NORMALIZED_UNIT, PER_SHARE_UNIT, to_crore
from app.financial.statement_parser import parse_statements
from app.financial.validator import MetricKey, metric_statuses, tax_printed_as_deduction, validate

logger = logging.getLogger(__name__)

EXTRACTION_METHOD = "word_positions"


@dataclass
class ExtractionResult:
    statements: int = 0
    metrics: int = 0
    checks_run: int = 0
    checks_failed: int = 0
    missing_metrics: dict[str, list[str]] = field(default_factory=dict)


def extract_financials(db: Session, document: Document, pdf: fitz.Document) -> ExtractionResult:
    """Replace the stored financials of a document. The caller owns the transaction."""
    db.execute(delete(FinancialStatement).where(FinancialStatement.document_id == document.id))
    db.execute(delete(FinancialCheck).where(FinancialCheck.document_id == document.id))

    page_texts = dict(
        db.execute(
            select(DocumentPage.pdf_page_index, DocumentPage.text).where(DocumentPage.document_id == document.id)
        ).all()
    )
    result = ExtractionResult()
    parsed = []
    seen = set()
    for statement in parse_statements(pdf, page_texts):
        key = (statement.statement_type, statement.source_kind, statement.consolidation)
        if key in seen:  # e.g. the same title reused on a later page; the first one is the statement itself
            logger.warning("Document %s: ignoring repeated statement %s", document.id, key)
            continue
        seen.add(key)
        parsed.append(statement)

    checks = validate(parsed)
    statuses = metric_statuses(checks)

    for statement in parsed:
        mapped = map_metrics(statement)
        tax_sign = -1 if tax_printed_as_deduction(mapped) else 1
        missing = [rule.name for rule in RULES[statement.statement_type] if rule.name not in mapped]
        if missing:
            result.missing_metrics[f"{statement.source_kind} {statement.statement_type}"] = missing
        for period in statement.periods:
            row_out = FinancialStatement(
                document_id=document.id,
                statement_type=statement.statement_type,
                source_kind=statement.source_kind,
                consolidation_type=statement.consolidation,
                period_label=period.label,
                period_end=period.end,
                period_months=period.months,
                source_page_index=statement.rows[0].page_index,
                extraction_method=EXTRACTION_METHOD,
            )
            for name, row in mapped.items():
                if period not in row.cells:
                    continue
                cell = row.cells[period]
                per_share = is_per_share(name)
                crore = None if per_share else to_crore(cell.value, statement.unit)
                if name == "tax_expense" and crore is not None:
                    crore *= tax_sign  # normalized: a cost is positive. The printed sign stays in original_value.
                key = MetricKey(
                    statement.statement_type, statement.source_kind, statement.consolidation, period, name
                )
                row_out.metrics.append(
                    FinancialMetric(
                        metric_name=name,
                        source_label=row.label,
                        raw_text=cell.raw,
                        original_value=cell.value,
                        original_unit=PER_SHARE_UNIT if per_share else statement.unit,
                        normalized_value=cell.value if per_share else crore,
                        normalized_unit=PER_SHARE_UNIT if per_share else (NORMALIZED_UNIT if crore is not None else None),
                        source_page_index=row.page_index,
                        verification_status=statuses.get(key, VerificationStatus.UNCHECKED),
                    )
                )
                result.metrics += 1
            db.add(row_out)
            result.statements += 1

    for check in checks:
        db.add(
            FinancialCheck(
                document_id=document.id,
                name=check.name,
                description=check.description,
                source_kind=check.source_kind,
                consolidation_type=check.consolidation,
                period_label=check.period.label,
                passed=check.passed,
                expected=check.expected,
                actual=check.actual,
                metric_names=sorted({k.metric for k in check.metrics}),
            )
        )
    result.checks_run = len(checks)
    result.checks_failed = sum(not c.passed for c in checks)
    db.flush()
    return result
