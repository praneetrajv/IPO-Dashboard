"""Arithmetic and cross-statement checks on parsed statements.

A financial statement is full of redundancy: subtotals, assets = equity + liabilities, the same cash figure in
two statements. Checking these identities catches misread digits and shifted columns without any ground truth.
Passing them is evidence, not proof, so nothing here ever marks a value as human-verified.
"""
import re
from dataclasses import dataclass
from decimal import Decimal

from app.financial.metrics import SECTION_SUBTOTAL, map_metrics
from app.financial.statement_parser import Period, Row, Statement


@dataclass(frozen=True)
class MetricKey:
    statement_type: str
    source_kind: str
    consolidation: str
    period: Period
    metric: str


@dataclass(frozen=True)
class Check:
    name: str
    description: str
    source_kind: str
    consolidation: str
    period: Period
    passed: bool
    expected: Decimal
    actual: Decimal
    metrics: tuple[MetricKey, ...]

    @property
    def difference(self) -> Decimal:
        return self.actual - self.expected


# (name, left-hand side, right-hand side terms with sign). Each side names (statement_type, metric).
_PL, _BS, _CF = "profit_and_loss", "balance_sheet", "cash_flow"
_IDENTITIES = [
    ("total_income", (_PL, "total_income"), [(1, _PL, "revenue_from_operations"), (1, _PL, "other_income")]),
    ("profit_before_tax", (_PL, "profit_before_tax"), [(1, _PL, "total_income"), (-1, _PL, "total_expenses")]),
    ("profit_after_tax", (_PL, "profit_after_tax"), [(1, _PL, "profit_before_tax"), (-1, _PL, "tax_expense")]),
    ("total_assets", (_BS, "total_assets"), [(1, _BS, "total_non_current_assets"), (1, _BS, "total_current_assets")]),
    ("total_equity", (_BS, "total_equity"), [(1, _BS, "equity_share_capital"), (1, _BS, "other_equity")]),
    (
        "equity_plus_liabilities",
        (_BS, "total_equity_and_liabilities"),
        [(1, _BS, "total_equity"), (1, _BS, "total_non_current_liabilities"), (1, _BS, "total_current_liabilities")],
    ),
    ("balance_sheet_balances", (_BS, "total_assets"), [(1, _BS, "total_equity_and_liabilities")]),
    (
        "net_change_in_cash",
        (_CF, "net_change_in_cash"),
        [
            (1, _CF, "cash_flow_from_operations"),
            (1, _CF, "cash_flow_from_investing"),
            (1, _CF, "cash_flow_from_financing"),
        ],
    ),
    ("closing_cash", (_CF, "closing_cash"), [(1, _CF, "opening_cash"), (1, _CF, "net_change_in_cash")]),
    ("cash_matches_balance_sheet", (_CF, "closing_cash"), [(1, _BS, "cash_and_cash_equivalents")]),
    ("profit_matches_cash_flow", (_CF, "profit_before_tax"), [(1, _PL, "profit_before_tax")]),
]


def _last_digit(row: Row, period: Period) -> Decimal:
    """The size of one unit in the last printed decimal place, e.g. 0.01 for '2,427.03'."""
    return Decimal(1).scaleb(min(0, row.cells[period].value.as_tuple().exponent))


def _tolerance(rows: list[Row], period: Period) -> Decimal:
    """Each printed figure is rounded separately, so a sum of n figures may be off by about n last digits."""
    return max(_last_digit(r, period) for r in rows) * len(rows)


def _identity_checks(group: dict[str, tuple[Statement, dict[str, Row]]]) -> list[Check]:
    checks = []
    for name, (lhs_type, lhs_metric), terms in _IDENTITIES:
        involved = [(lhs_type, lhs_metric)] + [(t, m) for _, t, m in terms]
        if any(t not in group or m not in group[t][1] for t, m in involved):
            continue  # a needed figure is missing; reported as missing elsewhere, never assumed to be zero
        if len({group[t][0].unit for t, _ in involved}) != 1:
            continue
        statement = group[lhs_type][0]
        if name == "profit_before_tax" and any(
            r.cells and re.search(r"exceptional|associate|joint venture", r.label, re.IGNORECASE)
            for r in statement.rows
        ):
            continue  # other items legitimately sit between expenses and profit before tax
        for period in statement.periods:
            rows = [group[t][1][m] for t, m in involved]
            if any(period not in r.cells for r in rows):
                continue
            actual = rows[0].cells[period].value
            expected = sum((sign * r.cells[period].value for (sign, _, _), r in zip(terms, rows[1:])), Decimal(0))
            right = " ".join(f"{'+' if sign > 0 else '-'} {m}" for sign, _, m in terms).removeprefix("+ ")
            checks.append(
                Check(
                    name=name,
                    description=f"{lhs_metric} = {right}",
                    source_kind=statement.source_kind,
                    consolidation=statement.consolidation,
                    period=period,
                    passed=abs(actual - expected) <= _tolerance(rows, period),
                    expected=expected,
                    actual=actual,
                    metrics=tuple(
                        MetricKey(t, statement.source_kind, statement.consolidation, period, m) for t, m in involved
                    ),
                )
            )
    return checks


def _section_checks(statement: Statement, mapped: dict[str, Row]) -> list[Check]:
    """Every line item in a section must add up to its printed subtotal. Covers rows we do not map to a metric."""
    checks = []
    for section, subtotal_metric in SECTION_SUBTOTAL.items():
        subtotal = mapped.get(subtotal_metric)
        items = [r for r in statement.rows if r.cells and r.section == section and r is not subtotal]
        if subtotal is None or not items:
            continue
        names = [subtotal_metric] + [m for m, r in mapped.items() if any(r is i for i in items)]
        for period in statement.periods:
            if period not in subtotal.cells:
                continue
            present = [r for r in items if period in r.cells]
            expected = sum((r.cells[period].value for r in present), Decimal(0))
            actual = subtotal.cells[period].value
            checks.append(
                Check(
                    name=f"{section}_add_up",
                    description=f"{subtotal_metric} = sum of its {len(items)} line items",
                    source_kind=statement.source_kind,
                    consolidation=statement.consolidation,
                    period=period,
                    passed=len(present) == len(items)
                    and abs(actual - expected) <= _tolerance([*present, subtotal], period),
                    expected=expected,
                    actual=actual,
                    metrics=tuple(
                        MetricKey(
                            statement.statement_type, statement.source_kind, statement.consolidation, period, m
                        )
                        for m in names
                    ),
                )
            )
    return checks


def _cross_copy_checks(full: tuple[Statement, dict[str, Row]], summary: tuple[Statement, dict[str, Row]]) -> list[Check]:
    """The RHP prints each statement twice. The two copies must agree."""
    checks = []
    if full[0].unit != summary[0].unit:
        return checks
    for metric in full[1].keys() & summary[1].keys():
        a, b = full[1][metric], summary[1][metric]
        for period in full[0].periods:
            if period not in a.cells or period not in b.cells:
                continue
            checks.append(
                Check(
                    name="summary_matches_full",
                    description=f"{metric}: full statement = summary",
                    source_kind="full",
                    consolidation=full[0].consolidation,
                    period=period,
                    passed=a.cells[period].value == b.cells[period].value,
                    expected=b.cells[period].value,
                    actual=a.cells[period].value,
                    metrics=tuple(
                        MetricKey(full[0].statement_type, kind, full[0].consolidation, period, metric)
                        for kind in ("full", "summary")
                    ),
                )
            )
    return checks


def validate(statements: list[Statement]) -> list[Check]:
    """Run every check that the available figures allow. Consolidated and standalone are never mixed."""
    groups: dict[tuple[str, str], dict[str, tuple[Statement, dict[str, Row]]]] = {}
    for statement in statements:
        group = groups.setdefault((statement.consolidation, statement.source_kind), {})
        group.setdefault(statement.statement_type, (statement, map_metrics(statement)))

    checks: list[Check] = []
    for (consolidation, kind), group in groups.items():
        checks += _identity_checks(group)
        for statement, mapped in group.values():
            checks += _section_checks(statement, mapped)
        if kind == "full" and (other := groups.get((consolidation, "summary"))):
            for statement_type in group.keys() & other.keys():
                checks += _cross_copy_checks(group[statement_type], other[statement_type])
    return checks


def metric_statuses(checks: list[Check]) -> dict[MetricKey, str]:
    """check_failed beats checks_passed; a metric in no check at all is absent and stays 'unchecked'."""
    statuses: dict[MetricKey, str] = {}
    for check in checks:
        for key in check.metrics:
            if not check.passed:
                statuses[key] = "check_failed"
            else:
                statuses.setdefault(key, "checks_passed")
    return statuses
