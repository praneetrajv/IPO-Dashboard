"""Multi-year trends, and plain observations drawn from them by fixed rules.

Trends use full years only. Observations are factual statements with the numbers behind them: they are not
investment advice, and not anomaly scores (those come from the anomaly detector under app/ml).
"""
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

from app.financial.calculator import CRORE, PERCENT, PeriodFigures, RatioResult

# Rule thresholds. They are judgement calls, kept together here so they can be reviewed and changed in one place.
FLAT_POINTS = Decimal("0.5")  # a percentage moving less than this many points a year counts as flat
FLAT_RELATIVE = Decimal("0.02")  # any other value moving less than 2% a year counts as flat
MARGIN_SHIFT_POINTS = Decimal(1)  # margin change over the whole span worth mentioning
GROWTH_GAP_POINTS = Decimal(10)  # receivables or inventory outgrowing revenue by more than this
CASH_CONVERSION_GOOD = Decimal(80)  # cumulative operating cash flow as % of cumulative PAT
CASH_CONVERSION_WEAK = Decimal(50)
BORROWINGS_SHIFT = Decimal(10)  # % change over the whole span
COVERAGE_GOOD, COVERAGE_WEAK = Decimal(3), Decimal("1.5")
OTHER_INCOME_HIGH = Decimal(20)  # % of profit before exceptional items and tax

STRENGTH, CONCERN = "strength", "concern"

_AMOUNT_SERIES = ["revenue_from_operations", "profit_after_tax", "cash_flow_from_operations"]
_RATIO_SERIES = [
    "operating_ebitda", "total_borrowings", "net_working_capital", "ebitda_margin", "operating_ebitda_margin",
    "net_profit_margin", "return_on_equity", "return_on_capital_employed", "debt_to_equity", "interest_coverage",
    "current_ratio", "receivable_days", "inventory_days",
]
# Cash flow and balances swing too much for an average yearly rate to mean anything.
_CAGR_SERIES = {"revenue_from_operations", "profit_after_tax", "operating_ebitda"}


@dataclass(frozen=True)
class Trend:
    metric: str
    unit: str
    points: tuple[tuple[str, Decimal], ...]  # (period label, value), oldest first
    direction: str  # rising | falling | flat | mixed
    change: Decimal  # last - first, in the metric's unit
    cagr: Decimal | None  # % a year; only for revenue and profits, and only if first and last are positive


@dataclass(frozen=True)
class Observation:
    rule: str
    signal: str  # strength | concern
    text: str
    period_labels: tuple[str, ...]
    metrics: tuple[str, ...]  # names to look up in the ratios or statements for the evidence


def _direction(values: list[Decimal], unit: str) -> str:
    steps = set()
    for previous, current in zip(values, values[1:]):
        tolerance = FLAT_POINTS if unit == PERCENT else abs(previous) * FLAT_RELATIVE
        change = current - previous
        steps.add("flat" if abs(change) <= tolerance else "rising" if change > 0 else "falling")
    if len(steps) == 1:
        return steps.pop()
    moving = steps - {"flat"}
    return moving.pop() if len(moving) == 1 else "mixed"


def _cagr(first: Decimal, last: Decimal, years: int) -> Decimal | None:
    if first <= 0 or last <= 0 or years < 1:
        return None
    return ((last / first) ** (Decimal(1) / years) - 1) * 100


def compute_trends(periods: list[PeriodFigures], ratios: list[RatioResult]) -> list[Trend]:
    annual = sorted((p for p in periods if p.is_annual), key=lambda p: p.end)
    by_key = {(r.name, r.period_label): r for r in ratios}
    trends = []

    def add(metric: str, unit: str, values: list[tuple[PeriodFigures, Decimal]]) -> None:
        if len(values) < 2:
            return
        (first_period, first), (last_period, last) = values[0], values[-1]
        years = last_period.end.year - first_period.end.year
        trends.append(
            Trend(
                metric=metric,
                unit=unit,
                points=tuple((p.label, v) for p, v in values),
                direction=_direction([v for _, v in values], unit),
                change=last - first,
                cagr=_cagr(first, last, years) if metric in _CAGR_SERIES else None,
            )
        )

    for metric in _AMOUNT_SERIES:
        add(metric, CRORE, [(p, p.figures[metric].value) for p in annual if metric in p.figures])
    for name in _RATIO_SERIES:
        results = [(p, by_key.get((name, p.label))) for p in annual]
        values = [(p, r.value) for p, r in results if r is not None and r.value is not None]
        unit = next((r.unit for _, r in results if r is not None), CRORE)
        add(name, unit, values)
    return trends


# ---------- observations ----------


class _Facts:
    def __init__(self, periods: list[PeriodFigures], ratios: list[RatioResult], trends: list[Trend]):
        self.periods = sorted(periods, key=lambda p: p.end)
        self.annual = [p for p in self.periods if p.is_annual]
        self.trends = {t.metric: t for t in trends}
        self._ratios = {(r.name, r.period_label): r.value for r in ratios}

    def latest(self, name: str) -> Decimal | None:
        """The ratio for the latest full year."""
        return self._ratios.get((name, self.annual[-1].label)) if self.annual else None


def _span(trend: Trend) -> tuple[str, str]:
    return trend.points[0][0], trend.points[-1][0]


def _rupees(crore: Decimal) -> str:
    return f"{'-' if crore < 0 else ''}₹{abs(crore):.1f} crore"


def _revenue(f: _Facts) -> list[Observation]:
    trend = f.trends.get("revenue_from_operations")
    if trend is None or trend.direction in ("flat", "mixed"):
        return []
    first, last = _span(trend)
    signal = STRENGTH if trend.direction == "rising" else CONCERN
    rate = f" ({trend.cagr:.1f}% a year on average)" if trend.cagr is not None else ""
    text = f"Revenue {'rose' if signal == STRENGTH else 'fell'} from {first} to {last}{rate}."
    return [Observation("revenue_trend", signal, text, (first, last), ("revenue_from_operations",))]


def _margins(f: _Facts) -> list[Observation]:
    found = []
    for metric, name in [("operating_ebitda_margin", "Operating EBITDA margin"), ("net_profit_margin", "PAT margin")]:
        trend = f.trends.get(metric)
        if trend is None or abs(trend.change) < MARGIN_SHIFT_POINTS:
            continue
        (first, start), (last, end) = trend.points[0], trend.points[-1]
        verb, signal = ("expanded", STRENGTH) if trend.change > 0 else ("contracted", CONCERN)
        text = f"{name} {verb} from {start:.1f}% in {first} to {end:.1f}% in {last}."
        found.append(Observation(f"{metric}_shift", signal, text, (first, last), (metric,)))
    return found


def _cash_versus_profit(f: _Facts) -> list[Observation]:
    needed = ("cash_flow_from_operations", "profit_after_tax")
    years = [p for p in f.annual if all(m in p.figures for m in needed)]
    cash, profit = (sum((p.figures[m].value for p in years), Decimal(0)) for m in needed)
    found = []
    if len(years) >= 2 and profit > 0:
        conversion = cash / profit * 100
        labels = (years[0].label, years[-1].label)
        if conversion >= CASH_CONVERSION_GOOD or conversion < CASH_CONVERSION_WEAK:
            good = conversion >= CASH_CONVERSION_GOOD
            text = (
                f"Operating cash flow was {_rupees(cash)} against PAT of {_rupees(profit)} over "
                f"{labels[0]} to {labels[1]} ({conversion:.0f}%)."
            )
            found.append(
                Observation("cumulative_cash_conversion", STRENGTH if good else CONCERN, text, labels, needed)
            )
    for p in f.periods:  # interim periods too: the sign needs no comparison with another period
        if all(m in p.figures for m in needed):
            cash, profit = (p.figures[m].value for m in needed)
            if cash < 0 < profit:
                text = f"{p.label} shows a profit of {_rupees(profit)} but operating cash flow of {_rupees(cash)}."
                found.append(Observation("profit_without_cash", CONCERN, text, (p.label,), needed))
    return found


def _borrowings(f: _Facts) -> list[Observation]:
    trend = f.trends.get("total_borrowings")
    if trend is None:
        return []
    (first, start), (last, end) = trend.points[0], trend.points[-1]
    if start <= 0 or abs(trend.change) / start * 100 < BORROWINGS_SHIFT:
        return []
    verb, signal = ("rose", CONCERN) if trend.change > 0 else ("fell", STRENGTH)
    text = f"Borrowings {verb} from {_rupees(start)} in {first} to {_rupees(end)} in {last}."
    return [Observation("borrowings_shift", signal, text, (first, last), ("total_borrowings", "debt_to_equity"))]


def _outgrowing_revenue(metric: str, name: str) -> Callable[[_Facts], list[Observation]]:
    def rule(f: _Facts) -> list[Observation]:
        growth, revenue = f.latest(metric), f.latest("revenue_growth")
        if growth is None or revenue is None or growth - revenue <= GROWTH_GAP_POINTS:
            return []
        year = f.annual[-1].label
        text = f"{name} changed by {growth:+.1f}% in {year} while revenue changed by {revenue:+.1f}%."
        return [Observation(f"{metric}_above_revenue", CONCERN, text, (year,), (metric, "revenue_growth"))]

    return rule


def _interest_coverage(f: _Facts) -> list[Observation]:
    coverage = f.latest("interest_coverage")
    if coverage is None or COVERAGE_WEAK <= coverage < COVERAGE_GOOD:
        return []
    year = f.annual[-1].label
    text = f"EBIT covered finance costs {coverage:.1f} times in {year}."
    signal = STRENGTH if coverage >= COVERAGE_GOOD else CONCERN
    return [Observation("interest_coverage_level", signal, text, (year,), ("interest_coverage",))]


def _other_income(f: _Facts) -> list[Observation]:
    share = f.latest("other_income_share")
    if share is None or share <= OTHER_INCOME_HIGH:
        return []
    year = f.annual[-1].label
    text = f"Other income made up {share:.0f}% of profit before exceptional items and tax in {year}."
    return [Observation("other_income_reliance", CONCERN, text, (year,), ("other_income_share",))]


_RULES: list[Callable[[_Facts], list[Observation]]] = [
    _revenue,
    _margins,
    _cash_versus_profit,
    _borrowings,
    _outgrowing_revenue("receivables_growth", "Trade receivables"),
    _outgrowing_revenue("inventory_growth", "Inventories"),
    _interest_coverage,
    _other_income,
]


def find_observations(
    periods: list[PeriodFigures], ratios: list[RatioResult], trends: list[Trend]
) -> list[Observation]:
    facts = _Facts(periods, ratios, trends)
    return [observation for rule in _RULES for observation in rule(facts)]
