"""Financial ratios and growth, computed deterministically from the extracted metrics.

Pure functions: no database and no LLM. Every result carries its formula and the exact inputs used, and a ratio
that cannot be computed honestly is returned with value None and a reason, never as 0 or a guess.

Definitions worth knowing (prospectuses differ, so compare definitions before comparing numbers):
- Profit before exceptional items = total income - total expenses. EBITDA and EBIT start from it, so one-off items
  printed below total expenses do not distort them.
- EBITDA includes other income, as companies usually print it. Operating EBITDA excludes it.
- Debt is borrowings only. Some companies also add lease liabilities.
- Some companies print no total equity line. It is then total assets minus total liabilities, both printed.
- ROE and ROCE use the average of the opening and closing balance sheet.
"""
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

PERCENT, TIMES, DAYS, CRORE = "percentage", "times", "days", "INR_CRORE"
HUNDRED = Decimal(100)

NOT_ANNUALISED = "Covers {months} months and is not annualised; do not compare with a full year."


@dataclass(frozen=True)
class Figure:
    """One extracted amount in INR crore, with what is needed to trace it back to the page."""

    value: Decimal
    verification_status: str = "unchecked"
    source_page_index: int | None = None


@dataclass
class PeriodFigures:
    """All metrics of one reporting period, merged across the three statements."""

    label: str
    end: date
    months: int
    figures: dict[str, Figure] = field(default_factory=dict)

    @property
    def is_annual(self) -> bool:
        return self.months == 12


@dataclass(frozen=True)
class RatioInput:
    metric: str
    period_label: str
    figure: Figure


@dataclass(frozen=True)
class RatioResult:
    name: str
    category: str
    unit: str
    formula: str
    period_label: str
    period_months: int
    value: Decimal | None
    reason: str | None  # why value is None
    note: str | None
    inputs: tuple[RatioInput, ...]


class NotComputable(Exception):
    """The ratio has no meaningful value for this period. The message is shown to the user."""


def _month_index(day: date) -> int:
    return day.year * 12 + day.month


class _Context:
    """Looks up inputs for one period and records each one that is used."""

    def __init__(self, period: PeriodFigures, periods: list[PeriodFigures]):
        self.period = period
        self._periods = periods
        self.inputs: dict[tuple[str, str], RatioInput] = {}

    def _get(self, period: PeriodFigures, metric: str) -> Decimal:
        figure = period.figures.get(metric)
        if figure is None:
            raise NotComputable(f"{metric} is not available for {period.label}")
        self.inputs[(metric, period.label)] = RatioInput(metric, period.label, figure)
        return figure.value

    def equity(self) -> Decimal:
        """Total equity including non-controlling interests."""
        if "total_equity" not in self.period.figures and "total_liabilities" in self.period.figures:
            return self.now("total_assets") - self.now("total_liabilities")
        return self.now("total_equity")

    def now(self, metric: str) -> Decimal:
        return self._get(self.period, metric)

    def _find(self, months_back: int, months: int | None = None) -> PeriodFigures | None:
        target = _month_index(self.period.end) - months_back
        matches = [
            p for p in self._periods if _month_index(p.end) == target and (months is None or p.months == months)
        ]
        return matches[0] if matches else None

    def year_ago(self) -> "_Context":
        """The same-length period one year earlier. A 3-month period is never compared with a full year."""
        previous = self._find(12, self.period.months)
        if previous is None:
            raise NotComputable(f"no {self.period.months}-month period one year before {self.period.label}")
        context = _Context(previous, self._periods)
        context.inputs = self.inputs  # shared, so inputs of both periods are reported
        return context

    def opening(self) -> "_Context":
        """The start of the period, i.e. the balance sheet dated when the previous period ended."""
        previous = self._find(self.period.months)
        if previous is None:
            raise NotComputable(f"no opening balance sheet for {self.period.label}")
        context = _Context(previous, self._periods)
        context.inputs = self.inputs
        return context


# ---------- building blocks ----------


def _profit_before_exceptional(c: _Context) -> Decimal:
    return c.now("total_income") - c.now("total_expenses")


def _ebit(c: _Context) -> Decimal:
    return _profit_before_exceptional(c) + c.now("finance_costs")


def _ebitda(c: _Context) -> Decimal:
    return _ebit(c) + c.now("depreciation_and_amortisation")


def _operating_ebitda(c: _Context) -> Decimal:
    return _ebitda(c) - c.now("other_income")


def _borrowings(c: _Context) -> Decimal:
    return c.now("non_current_borrowings") + c.now("current_borrowings")


def _cost_of_goods_sold(c: _Context) -> Decimal:
    # Traders print no "materials consumed" line and manufacturers may print no purchases, so either may be absent.
    present = [m for m in ("cost_of_materials_consumed", "purchases_of_stock_in_trade") if m in c.period.figures]
    if not present:
        raise NotComputable(f"no cost of goods line is available for {c.period.label}")
    return sum((c.now(m) for m in present), Decimal(0)) + c.now("changes_in_inventories")


def _divide(numerator: Decimal, denominator: Decimal, what: str) -> Decimal:
    """Division that refuses a zero or negative base, where the quotient would be undefined or misleading."""
    if denominator <= 0:
        raise NotComputable(f"{what} is {'zero' if denominator == 0 else 'negative'}, so the ratio is not meaningful")
    return numerator / denominator


def _metric(name: str) -> Callable[[_Context], Decimal]:
    return lambda c: c.now(name)


def _growth(measure: Callable[[_Context], Decimal], what: str) -> Callable[[_Context], Decimal]:
    def compute(c: _Context) -> Decimal:
        previous = measure(c.year_ago())
        return _divide(measure(c) - previous, previous, f"previous {what}") * HUNDRED

    return compute


def _share_of_revenue(measure: Callable[[_Context], Decimal]) -> Callable[[_Context], Decimal]:
    return lambda c: _divide(measure(c), c.now("revenue_from_operations"), "revenue") * HUNDRED


def _return_on_equity(c: _Context) -> Decimal:
    average = (c.opening().equity() + c.equity()) / 2
    return _divide(c.now("profit_after_tax"), average, "average equity") * HUNDRED


def _capital_employed(c: _Context) -> Decimal:
    return c.equity() + _borrowings(c)


def _return_on_capital_employed(c: _Context) -> Decimal:
    average = (_capital_employed(c.opening()) + _capital_employed(c)) / 2
    return _divide(_ebit(c), average, "average capital employed") * HUNDRED


def _days(balance: str, flow: Callable[[_Context], Decimal], what: str) -> Callable[[_Context], Decimal]:
    # Scaling by the period length makes a 3-month figure comparable with a full year, apart from seasonality.
    return lambda c: _divide(c.now(balance), flow(c), what) * 365 * c.period.months / 12


# ---------- the ratios ----------


@dataclass(frozen=True)
class RatioDefinition:
    name: str
    category: str
    unit: str
    formula: str
    compute: Callable[[_Context], Decimal]
    scales_with_length: bool = False  # a profit or cash flow set against a balance, or an amount earned over time


_EBITDA_TEXT = "(Total income - Total expenses + Finance costs + Depreciation)"

RATIOS: list[RatioDefinition] = [
    RatioDefinition("ebitda", "amount", CRORE, _EBITDA_TEXT.strip("()"), _ebitda, True),
    RatioDefinition("operating_ebitda", "amount", CRORE, "EBITDA - Other income", _operating_ebitda, True),
    RatioDefinition(
        "total_borrowings", "amount", CRORE, "Non-current borrowings + Current borrowings", _borrowings
    ),
    RatioDefinition(
        "net_working_capital", "amount", CRORE, "Current assets - Current liabilities",
        lambda c: c.now("total_current_assets") - c.now("total_current_liabilities"),
    ),
    # Growth: against the same-length period one year earlier
    *(
        RatioDefinition(
            f"{name}_growth", "growth", PERCENT, f"(Current {text} - Previous {text}) / Previous {text} * 100",
            _growth(measure, text),
        )
        for name, text, measure in [
            ("revenue", "revenue", _metric("revenue_from_operations")),
            ("ebitda", "EBITDA", _ebitda),
            ("pat", "PAT", _metric("profit_after_tax")),
            ("receivables", "trade receivables", _metric("trade_receivables")),
            ("inventory", "inventories", _metric("inventories")),
            ("borrowings", "borrowings", _borrowings),
        ]
    ),
    # Profitability
    RatioDefinition(
        "ebitda_margin", "profitability", PERCENT, "EBITDA / Revenue * 100", _share_of_revenue(_ebitda)
    ),
    RatioDefinition(
        "operating_ebitda_margin", "profitability", PERCENT, "(EBITDA - Other income) / Revenue * 100",
        _share_of_revenue(_operating_ebitda),
    ),
    RatioDefinition(
        "net_profit_margin", "profitability", PERCENT, "PAT / Revenue * 100",
        _share_of_revenue(_metric("profit_after_tax")),
    ),
    RatioDefinition(
        "return_on_equity", "profitability", PERCENT, "PAT / Average total equity * 100", _return_on_equity, True
    ),
    RatioDefinition(
        "return_on_capital_employed", "profitability", PERCENT,
        "(Profit before exceptional items and tax + Finance costs) / Average (Equity + Borrowings) * 100",
        _return_on_capital_employed, True,
    ),
    RatioDefinition(
        "other_income_share", "profitability", PERCENT,
        "Other income / Profit before exceptional items and tax * 100",
        lambda c: _divide(c.now("other_income"), _profit_before_exceptional(c), "profit before tax") * HUNDRED,
    ),
    # Leverage and liquidity
    RatioDefinition(
        "debt_to_equity", "leverage", TIMES, "(Non-current borrowings + Current borrowings) / Total equity",
        lambda c: _divide(_borrowings(c), c.equity(), "equity"),
    ),
    RatioDefinition(
        "interest_coverage", "leverage", TIMES, "EBIT / Finance costs",
        lambda c: _divide(_ebit(c), c.now("finance_costs"), "finance cost"),
    ),
    RatioDefinition(
        "current_ratio", "liquidity", TIMES, "Current assets / Current liabilities",
        lambda c: _divide(c.now("total_current_assets"), c.now("total_current_liabilities"), "current liabilities"),
    ),
    # Cash flow and working capital
    RatioDefinition(
        "cash_conversion", "cash_flow", PERCENT, "Cash flow from operations / PAT * 100",
        lambda c: _divide(c.now("cash_flow_from_operations"), c.now("profit_after_tax"), "PAT") * HUNDRED,
    ),
    RatioDefinition(
        "receivable_days", "working_capital", DAYS, "Trade receivables / Revenue * 365 * months / 12",
        _days("trade_receivables", _metric("revenue_from_operations"), "revenue"),
    ),
    RatioDefinition(
        "inventory_days", "working_capital", DAYS,
        "Inventories / (Materials consumed + Purchases + Changes in inventories) * 365 * months / 12",
        _days("inventories", _cost_of_goods_sold, "cost of goods sold"),
    ),
]


def compute_ratios(periods: list[PeriodFigures]) -> list[RatioResult]:
    """Every ratio for every period, newest period first."""
    results = []
    for period in sorted(periods, key=lambda p: p.end, reverse=True):
        for ratio in RATIOS:
            context = _Context(period, periods)
            try:
                value, reason = ratio.compute(context), None
            except NotComputable as error:
                value, reason = None, str(error)
            interim = ratio.scales_with_length and not period.is_annual and value is not None
            results.append(
                RatioResult(
                    name=ratio.name,
                    category=ratio.category,
                    unit=ratio.unit,
                    formula=ratio.formula,
                    period_label=period.label,
                    period_months=period.months,
                    value=value,
                    reason=reason,
                    note=NOT_ANNUALISED.format(months=period.months) if interim else None,
                    inputs=tuple(context.inputs.values()),
                )
            )
    return results
