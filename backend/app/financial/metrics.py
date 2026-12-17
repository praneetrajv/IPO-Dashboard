"""Map printed row labels to canonical metric names, using the section a row sits in where the label is ambiguous.

"Borrowings" appears twice on a balance sheet (non-current and current), so the label alone is not enough.
"""
import re
from dataclasses import dataclass

from app.financial.statement_parser import Row, Statement


@dataclass(frozen=True)
class MetricRule:
    name: str
    pattern: re.Pattern
    section: str | None = None
    per_share: bool = False


def _rule(name: str, pattern: str, section: str | None = None, per_share: bool = False) -> MetricRule:
    return MetricRule(name, re.compile(pattern), section, per_share)


RULES: dict[str, list[MetricRule]] = {
    "profit_and_loss": [
        _rule("revenue_from_operations", r"^revenue from operations"),
        _rule("other_income", r"^other income"),
        _rule("total_income", r"^total (income|revenue)"),
        _rule("cost_of_materials_consumed", r"^cost of (raw )?materials? consumed"),
        _rule("purchases_of_stock_in_trade", r"^purchases? of (stock|traded)"),
        _rule("changes_in_inventories", r"^(changes? in|\(?increase\)? ?/ ?\(?decrease\)? in) inventor"),
        _rule("employee_benefit_expense", r"^employees? benefits? expense"),
        _rule("finance_costs", r"^finance costs?"),
        _rule("depreciation_and_amortisation", r"^depreciation"),
        _rule("other_expenses", r"^other expenses"),
        _rule("total_expenses", r"^total expenses"),
        _rule("profit_before_tax", r"^(restated )?(net )?(profit|loss)[ /()a-z]*before tax"),
        _rule("tax_expense", r"^total (income )?tax expenses?"),
        _rule(
            "profit_after_tax",
            r"^(restated )?(net )?(profit|loss)(?!.*(before|comprehensive))[ /()a-z]*(for the (period|year)|after tax)",
        ),
        _rule("eps_basic", r"^basic", per_share=True),
        _rule("eps_diluted", r"^(basic (and|&) )?diluted", per_share=True),
    ],
    "balance_sheet": [
        _rule("total_non_current_assets", r"^total non-current assets"),
        _rule("total_current_assets", r"^total current assets"),
        _rule("total_assets", r"^total assets"),
        _rule("inventories", r"^inventories", "current_assets"),
        _rule("trade_receivables", r"^trade receivables", "current_assets"),
        _rule("cash_and_cash_equivalents", r"^cash and cash equivalents", "current_assets"),
        _rule("equity_share_capital", r"^(equity )?share capital", "equity"),
        _rule("other_equity", r"^(other equity|reserves (and|&) surplus)", "equity"),
        _rule("total_equity", r"^total equity$"),
        _rule("non_current_borrowings", r"^(long[- ]term )?borrowings", "non_current_liabilities"),
        _rule("total_non_current_liabilities", r"^total non-current liabilities"),
        _rule("current_borrowings", r"^(short[- ]term )?borrowings", "current_liabilities"),
        _rule("total_current_liabilities", r"^total current liabilities"),
        _rule("total_equity_and_liabilities", r"^total equity (and|&) liabilit"),
    ],
    "cash_flow": [
        _rule("profit_before_tax", r"^(restated )?(net )?(profit|loss)[ /()a-z]*before tax"),
        _rule("cash_flow_from_operations", r"^net cash .*operating activities"),
        _rule("cash_flow_from_investing", r"^net cash .*investing activities"),
        _rule("cash_flow_from_financing", r"^net cash .*financing activities"),
        _rule("net_change_in_cash", r"^net (increase|decrease|change)\b.*cash"),
        _rule("opening_cash", r"^cash .*beginning of"),
        _rule("closing_cash", r"^cash .*end of"),
    ],
}

# Subtotals are often printed with no label at all; they belong to the section they close.
SECTION_SUBTOTAL = {
    "non_current_assets": "total_non_current_assets",
    "current_assets": "total_current_assets",
    "equity": "total_equity",
    "non_current_liabilities": "total_non_current_liabilities",
    "current_liabilities": "total_current_liabilities",
    "expenses": "total_expenses",
}

_SECTION_HEADINGS = {
    "balance_sheet": [
        (re.compile(r"^non-current assets$"), "non_current_assets"),
        (re.compile(r"^current assets$"), "current_assets"),
        (re.compile(r"^(shareholders'? )?(equity|funds)$"), "equity"),
        (re.compile(r"^non-current liabilities$"), "non_current_liabilities"),
        (re.compile(r"^current liabilities$"), "current_liabilities"),
    ],
    "profit_and_loss": [(re.compile(r"^expenses$"), "expenses")],
    "cash_flow": [],
}

# Leading list markers: "(a)", "(ia)", "a)", "IV", "-"
_MARKER_RE = re.compile(r"^(?:\((?:[ivx]+[a-z]?|[a-z]|\d)\)|(?:[ivx]+|[a-z]|\d)\)|[ivx]+\.?(?=\s)|[a-z]\.?(?=\s)|[-–•])\s*")


# Not just "total ...": "Total outstanding dues of micro enterprises" is an ordinary line item.
_SUBTOTAL_RE = re.compile(r"^total (non-current|current|assets|liabilit|equity|expenses)")


def normalize_label(label: str) -> str:
    text = " ".join(label.lower().split()).rstrip(":").strip()
    text = re.sub(r"\bnon[\s–-]+current\b", "non-current", text)
    while (stripped := _MARKER_RE.sub("", text, count=1)) != text:
        text = stripped
    return text


def assign_sections(statement: Statement) -> None:
    """Walk down the statement, tagging each row with the section heading it falls under."""
    section: str | None = None
    for row in statement.rows:
        label = normalize_label(row.label)
        if not row.cells:
            for pattern, name in _SECTION_HEADINGS[statement.statement_type]:
                if pattern.match(label):
                    section = name
            continue
        row.section = section
        if section and (not label or _SUBTOTAL_RE.match(label)):
            section = None  # the subtotal closes the section


def map_metrics(statement: Statement) -> dict[str, Row]:
    """Canonical metric name -> row. The first matching row wins; later repeats are ignored."""
    assign_sections(statement)
    found: dict[str, Row] = {}
    for row in statement.rows:
        if not row.cells:
            continue
        label = normalize_label(row.label)
        if not label:
            if row.section in SECTION_SUBTOTAL:
                found.setdefault(SECTION_SUBTOTAL[row.section], row)
            continue
        for rule in RULES[statement.statement_type]:
            if rule.pattern.match(label) and rule.section in (None, row.section):
                found.setdefault(rule.name, row)
    return found


def is_per_share(metric: str) -> bool:
    return any(rule.per_share for rules in RULES.values() for rule in rules if rule.name == metric)
