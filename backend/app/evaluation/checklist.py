"""The owner's IPO checklist (docs/EVALUATION_FRAMEWORK.md), applied to one document. Pure functions.

Each check compares a printed or calculated figure with a rule of thumb and says which side it falls on. There is no
overall score and no recommendation: the rules are general benchmarks, and several need facts an RHP does not contain.
Those are listed as "check_yourself", with the page to open, so that the list never looks more complete than it is.
"""
from dataclasses import dataclass, field
from decimal import Decimal

from app.financial.calculator import PeriodFigures, RatioResult
from app.financial.trend_analyzer import Trend
from app.offer.proceeds import EXISTING_SHAREHOLDERS, GENERAL, RUPEES_PER_CRORE, Split

# Benchmarks from the framework, unless marked otherwise.
SALE_IDEAL = Decimal(40)  # offer for sale, % of the whole offer
SALE_HIGH = Decimal(70)
GENERAL_HIGH = Decimal(25)  # general purposes, % of the fresh issue; also SEBI's legal maximum
REVENUE_SPIKE = Decimal(50)  # % growth in the last year
REVENUE_SLOW = Decimal(15)  # our reading of "flat or slow" growth before the spike
CASH_CONVERSION_LOW = Decimal(50)  # ours: operating cash flow as % of profit in the last year
PRODUCTIVE_USES = {"expansion", "debt_repayment", "technology", "acquisitions"}

MEETS, WATCH, OUTSIDE = "meets", "watch", "outside"
NEEDS_PRICE, NOT_AVAILABLE, CHECK_YOURSELF = "needs_price", "not_available", "check_yourself"


@dataclass(frozen=True)
class Facts:
    """Everything the checks may use. `pages` maps a section name to its 0-based page."""

    split: Split | None
    has_fresh_issue: bool
    has_offer_for_sale: bool
    shares_before: int | None
    price: Decimal | None
    periods: list[PeriodFigures]
    ratios: list[RatioResult]
    trends: list[Trend]
    diluted_eps: tuple[str, Decimal] | None  # (full year, rupees)
    pages: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Check:
    name: str
    section: str
    title: str
    status: str
    finding: str
    rule: str
    page_index: int | None = None


def _years(facts: Facts) -> list[PeriodFigures]:
    """Full years, oldest first."""
    return sorted((p for p in facts.periods if p.is_annual), key=lambda p: p.end)


def _value(period: PeriodFigures, metric: str) -> Decimal | None:
    figure = period.figures.get(metric)
    return None if figure is None else figure.value


def _ratio(facts: Facts, name: str, label: str) -> Decimal | None:
    return next((r.value for r in facts.ratios if r.name == name and r.period_label == label), None)


# ---------- offer ----------

OFFER = "Offer"


def _sale_share(facts: Facts) -> Check:
    page = None
    if facts.split is None:
        status, text = NOT_AVAILABLE, "The offer size could not be read from this document."
    else:
        sale = next((s for s in facts.split.slices if s.category == EXISTING_SHAREHOLDERS), None)
        page = facts.pages.get("cover")
        if not facts.has_offer_for_sale:
            status, text = MEETS, "0% offer for sale. The company receives all the money."
        elif sale is None or sale.percent is None:
            status, text = NEEDS_PRICE, "Part of the offer is a sale by existing shareholders. Its size depends on the price."
        else:
            status = MEETS if sale.percent <= SALE_IDEAL else OUTSIDE if sale.percent > SALE_HIGH else WATCH
            text = f"{sale.percent:.1f}% of the money goes to existing shareholders who are selling."
    rule = f"Offer for sale up to {SALE_IDEAL}% is the benchmark; above {SALE_HIGH}% is a red flag."
    return Check("sale_share", OFFER, "Fresh issue or offer for sale", status, text, rule, page)


def _use_quality(facts: Facts) -> Check:
    rule = (
        "Good uses: expansion, loan repayment, technology, named acquisitions. Working capital counts only beside "
        "expansion. At least half of the itemised money should go to these (the half is our cut-off)."
    )
    uses = [s for s in facts.split.slices if s.source == "printed" and s.category != EXISTING_SHAREHOLDERS] if facts.split else []
    page = uses[0].page_index if uses else None
    if facts.split and not facts.has_fresh_issue:
        status, text = NOT_AVAILABLE, "The company receives no money from this offer, so there is nothing to spend."
    elif not uses:
        status, text = NOT_AVAILABLE, "No itemised uses with amounts were found."
    else:
        total = sum((s.crore for s in uses), Decimal(0))
        good = PRODUCTIVE_USES | ({"working_capital"} if any(s.category == "expansion" for s in uses) else set())
        share = sum((s.crore for s in uses if s.category in good), Decimal(0)) / total * 100
        status = MEETS if share >= 50 else WATCH
        text = f"{share:.0f}% of the itemised ₹{total:,.2f} crore goes to the uses the framework counts as good."
        running = sum((s.crore for s in uses if s.category == "running_costs"), Decimal(0))
        if running:
            text += f" {running / total * 100:.0f}% is for running costs such as rent or marketing."
    return Check("use_quality", OFFER, "What the company will spend it on", status, text, rule, page)


def _general_purposes(facts: Facts) -> Check:
    rule = (
        f"More than {GENERAL_HIGH}% of the fresh issue is vague. SEBI caps it at 25%, or 35% together with unnamed "
        "acquisitions, so a company can only be near the limit."
    )
    general = next((s for s in facts.split.slices if s.category == GENERAL), None) if facts.split else None
    if general is None:
        status, text = NOT_AVAILABLE, "There is no fresh issue, or the offer could not be read."
    elif general.crore is None or not facts.split.fresh:
        status, text = NEEDS_PRICE, "The amount left for general purposes depends on the price."
    else:
        share = general.crore / facts.split.fresh * 100
        status = WATCH if share > GENERAL_HIGH else MEETS
        text = f"{share:.1f}% of the fresh issue has no specific use. This includes issue costs, which are not stated yet."
    return Check("general_purposes", OFFER, "Money without a specific use", status, text, rule, general and general.page_index)


# ---------- financials ----------

FINANCIALS = "Financials"


def _revenue_spike(facts: Facts) -> Check:
    rule = (
        f"Slow growth (under {REVENUE_SLOW}%) followed by a jump of {REVENUE_SPIKE}% or more just before the IPO can be "
        "window dressing."
    )
    growth = [(p.label, g) for p in _years(facts) if (g := _ratio(facts, "revenue_growth", p.label)) is not None]
    if len(growth) < 2:
        status, text = NOT_AVAILABLE, "Needs three full years of revenue."
    else:
        (before, slow), (last, jump) = growth[-2:]
        status = MEETS if jump < REVENUE_SPIKE else OUTSIDE if slow < REVENUE_SLOW else WATCH
        text = f"Revenue changed by {slow:+.1f}% in {before} and {jump:+.1f}% in {last}."
    return Check("revenue_spike", FINANCIALS, "Sudden revenue jump before the IPO", status, text, rule)


def _growth(facts: Facts) -> Check:
    names = {"revenue_from_operations": "Revenue", "operating_ebitda": "EBITDA", "profit_after_tax": "Profit"}
    found = {t.metric: t for t in facts.trends if t.metric in names}
    if len(found) < len(names):
        status, text = NOT_AVAILABLE, "Needs three full years of revenue, EBITDA and profit."
    else:
        rising = [m for m in names if found[m].direction == "rising"]
        status = MEETS if len(rising) == len(names) else WATCH if rising else OUTSIDE
        parts = []
        for metric, label in names.items():
            trend = found[metric]
            rate = f"{trend.cagr:+.1f}% a year" if trend.cagr is not None else "no yearly rate (a loss in the first or last year)"
            parts.append(f"{label}: {trend.direction}, {rate}")
        text = ". ".join(parts) + "."
    return Check(
        "growth", FINANCIALS, "Three-year growth", status, text, "Revenue, EBITDA and profit should all grow every year."
    )


def _cash_vs_profit(facts: Facts) -> Check:
    rule = "Profit should arrive as cash. Profit with negative or steadily falling operating cash flow is a warning."
    rows = [
        (p.label, profit, cash)
        for p in _years(facts)[-3:]
        if (profit := _value(p, "profit_after_tax")) is not None
        and (cash := _value(p, "cash_flow_from_operations")) is not None
    ]
    if len(rows) < 2:
        return Check("cash_vs_profit", FINANCIALS, "Cash flow against profit", NOT_AVAILABLE, "Needs full years of both.", rule)
    text = "Operating cash flow against profit, ₹ crore: " + "; ".join(
        f"{label} {cash:,.0f} against {profit:,.0f}" for label, profit, cash in rows
    ) + "."
    _, profit, cash = rows[-1]
    cash_series = [c for _, _, c in rows]
    falling = len(rows) == 3 and cash_series[0] > cash_series[1] > cash_series[2]
    status = MEETS
    if any(p > 0 > c for _, p, c in rows) or (falling and profit > 0):
        status = OUTSIDE
    elif profit > 0 and cash / profit * 100 < CASH_CONVERSION_LOW:
        status = WATCH
    newest = max(facts.periods, key=lambda p: (p.end, -p.months))
    if not newest.is_annual:
        part_profit, part_cash = _value(newest, "profit_after_tax"), _value(newest, "cash_flow_from_operations")
        if part_profit is not None and part_cash is not None and part_profit > 0 > part_cash:
            status = WATCH if status == MEETS else status
            text += f" In {newest.label} cash flow was negative ({part_cash:,.0f}) despite a profit; one part-year can swing."
    return Check("cash_vs_profit", FINANCIALS, "Cash flow against profit", status, text, rule)


# ---------- valuation ----------


def _valuation(facts: Facts) -> Check:
    rule = (
        "Compare with listed peers, never the share price itself. A P/E twice the peers' needs about twice their growth; "
        "EV/EBITDA more than 40% above peers is a red flag. P/S suits loss-making companies, P/B suits lenders."
    )
    title, page = "Valuation against listed peers", facts.pages.get("basis_for_price")
    if facts.price is None:
        text = "Enter a share price to see P/E, P/S and EV/EBITDA. Peers are listed in the RHP on this page."
        return Check("valuation", "Valuation", title, NEEDS_PRICE, text, rule, page)
    parts = []
    if facts.diluted_eps:
        label, eps = facts.diluted_eps
        parts.append(f"P/E {facts.price / eps:.1f} on {label} diluted EPS of ₹{eps:.2f}" if eps > 0 else f"No P/E: {label} was a loss")
    years = _years(facts)
    if years and facts.shares_before:
        last = years[-1]
        before = facts.shares_before * facts.price / RUPEES_PER_CRORE  # value of the company without the new money
        fresh = facts.split.fresh if facts.split else None
        if (revenue := _value(last, "revenue_from_operations")) and fresh is not None:
            parts.append(f"P/S {(before + fresh) / revenue:.1f} (market value ₹{before + fresh:,.0f} crore after the issue)")
        debt, ebitda = _ratio(facts, "total_borrowings", last.label), _ratio(facts, "operating_ebitda", last.label)
        cash = _value(last, "cash_and_cash_equivalents")
        if debt is not None and cash is not None and ebitda and ebitda > 0:
            parts.append(f"EV/EBITDA {(before + debt - cash) / ebitda:.1f} on {last.label}, before the new money")
        elif debt is None or cash is None:
            parts.append("No EV/EBITDA: the balance sheet has no separate line for all borrowings and cash")
        else:
            parts.append(f"No EV/EBITDA: EBITDA was not positive in {last.label}")
    text = ". ".join(parts) + ". Compare these with the peers listed on this page." if parts else "No figures to calculate from."
    return Check("valuation", "Valuation", title, CHECK_YOURSELF, text, rule, page)


# ---------- checks a person has to make ----------


def _manual(facts: Facts) -> list[Check]:
    def check(name: str, section: str, title: str, finding: str, rule: str, page: str | None = None) -> Check:
        return Check(name, section, title, CHECK_YOURSELF, finding, rule, facts.pages.get(page) if page else None)

    governance, market = "Governance and risk", "After the RHP"
    return [
        check(
            "customer_concentration", FINANCIALS, "Dependence on a few customers",
            "Look for the share of the top customers. RHPs usually state the top 10, not the top 3 to 5."
            if "customers" in facts.pages
            else "No figure for top customers was found. That is normal for companies that sell to the public.",
            "More than 30% of revenue from the top 3 to 5 customers is a risk.", "customers",
        ),
        check(
            "recent_share_prices", "Valuation", "Price paid by recent investors",
            "Compare the IPO price with the share issues of the last 12 to 24 months.",
            "A much higher IPO price without a change in the business gives earlier investors an inflated exit.",
            "capital_structure",
        ),
        check(
            "related_parties", governance, "Deals with promoter-owned companies",
            "Look for purchases, rent or licence fees paid to companies the promoters own.",
            "Large deals on poor terms move profit out of the company.", "related_parties",
        ),
        check(
            "litigation", governance, "Lawsuits and possible liabilities",
            "Divide contingent liabilities by net worth. Add a tax dispute only if it is not already included in them.",
            "Above 20% of net worth, a lost case could shake the business.", "litigation",
        ),
        check(
            "top_risks", governance, "Top risk factors", "Read the first ten risks: companies print the most important first.",
            "Look for dependence on customers, regulation and lawsuits.", "risk_factors",
        ),
        check(
            "lock_in", governance, "When locked shares can be sold",
            "Note the dates. Anchor investors: half after 30 days, half after 90. Other earlier shareholders: usually 6 "
            "months. The promoters' minimum 20%: 18 months or 3 years.",
            "More shares on the market after these dates can push the price down.", "capital_structure",
        ),
        check(
            "promoter_holding", governance, "Stake the promoters keep",
            "Find the promoters' holding after the issue.",
            "At least 20%. SEBI normally requires this, so meeting it says little; look for far more.", "capital_structure",
        ),
        check(
            "anchor_investors", market, "Anchor investors", "Published by the stock exchanges the evening before the IPO opens.",
            "Well-known long-term funds are a better sign than unknown names.",
        ),
        check(
            "institutional_demand", market, "Institutional (QIB) bidding",
            "Published on the stock exchange websites while the IPO is open. Most of it arrives on the last day.",
            "More than 10 times subscribed shows strong institutional interest.",
        ),
    ]


SECTIONS = [OFFER, FINANCIALS, "Valuation", "Governance and risk", "After the RHP"]


def run_checklist(facts: Facts) -> list[Check]:
    checks = [
        rule(facts)
        for rule in (_sale_share, _use_quality, _general_purposes, _revenue_spike, _growth, _cash_vs_profit, _valuation)
    ]
    return sorted([*checks, *_manual(facts)], key=lambda c: SECTIONS.index(c.section))
