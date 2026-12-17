"""Load a document's stored metrics as the plain period structure the calculator works on."""
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database.models import FinancialStatement
from app.financial.calculator import Figure, PeriodFigures
from app.financial.normalizer import NORMALIZED_UNIT

# Consolidated figures describe the whole group, so they are preferred when a document has both.
_PREFERENCE = ["consolidated", "not_stated", "standalone"]
# Profit before tax is printed in two statements; the profit and loss copy wins.
_STATEMENT_ORDER = ["profit_and_loss", "balance_sheet", "cash_flow"]


def load_period_figures(
    db: Session, document_id: int, consolidation: str | None = None
) -> tuple[str | None, list[PeriodFigures]]:
    """Periods from the full statements of one consolidation type. The two types are never mixed."""
    statements = db.scalars(
        select(FinancialStatement)
        .where(FinancialStatement.document_id == document_id, FinancialStatement.source_kind == "full")
        .options(selectinload(FinancialStatement.metrics))
    ).all()
    if consolidation is None:
        available = {s.consolidation_type for s in statements}
        consolidation = next((c for c in _PREFERENCE if c in available), None)

    periods: dict[str, PeriodFigures] = {}
    chosen = [s for s in statements if s.consolidation_type == consolidation]
    for statement in sorted(chosen, key=lambda s: _STATEMENT_ORDER.index(s.statement_type)):
        period = periods.setdefault(
            statement.period_label,
            PeriodFigures(statement.period_label, statement.period_end, statement.period_months),
        )
        for metric in statement.metrics:
            # Skips per-share values, and amounts whose unit was not printed (they cannot be mixed safely).
            if metric.normalized_unit == NORMALIZED_UNIT and metric.normalized_value is not None:
                figure = Figure(metric.normalized_value, metric.verification_status, metric.source_page_index)
                period.figures.setdefault(metric.metric_name, figure)
    return consolidation, sorted(periods.values(), key=lambda p: p.end, reverse=True)
