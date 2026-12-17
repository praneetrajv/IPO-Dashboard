"""The IPO checklist: each rule on either side of its benchmark, and honest gaps when a fact is missing."""
from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.evaluation.checklist import CHECK_YOURSELF, MEETS, NEEDS_PRICE, NOT_AVAILABLE, OUTSIDE, WATCH, Facts, run_checklist
from app.evaluation.facts import find_pages, find_shares_before
from app.financial.calculator import Figure, PeriodFigures, compute_ratios
from app.financial.trend_analyzer import compute_trends
from app.main import app
from app.offer.proceeds import Part, Use, split_proceeds

client = TestClient(app)


def period(year: int, months: int = 12, **values) -> PeriodFigures:
    label = f"FY{year}" if months == 12 else f"{months}M FY{year + 1}"
    end = date(year, 3, 31) if months == 12 else date(year, 6, 30)
    return PeriodFigures(label, end, months, {k: Figure(Decimal(v)) for k, v in values.items()})


def checks(fresh=None, sale=None, uses=(), price=None, periods=(), **extra):
    split = None
    if fresh or sale:
        split = split_proceeds(fresh, sale, list(uses), 0, price)
    ratios = compute_ratios(list(periods))
    facts = Facts(
        split=split, has_fresh_issue=fresh is not None, has_offer_for_sale=sale is not None,
        shares_before=extra.get("shares_before"), price=price, periods=list(periods), ratios=ratios,
        trends=compute_trends(list(periods), ratios), diluted_eps=extra.get("eps"),
    )
    return {c.name: c for c in run_checklist(facts)}


@pytest.mark.parametrize(
    ("fresh", "sale", "expected"),
    [(100, None, MEETS), (60, 40, MEETS), (50, 50, WATCH), (30, 70, WATCH), (20, 80, OUTSIDE), (None, 100, OUTSIDE)],
)
def test_sale_share(fresh, sale, expected):
    part = lambda crore: None if crore is None else Part(None, Decimal(crore))  # noqa: E731
    assert checks(part(fresh), part(sale))["sale_share"].status == expected


def test_unpriced_offer_asks_for_a_price():
    found = checks(Part(10_000_000, None), Part(5_000_000, None), [Use("New plant", "expansion", Decimal(50), 3)])
    assert found["sale_share"].status == NEEDS_PRICE
    assert found["general_purposes"].status == NEEDS_PRICE
    assert found["use_quality"].status == MEETS  # the planned uses are printed, so they need no price


def test_working_capital_counts_only_beside_expansion():
    capital = Use("Working capital", "working_capital", Decimal(60), 3)
    plant = Use("New plant", "expansion", Decimal(30), 3)
    fresh = Part(None, Decimal(100))
    assert checks(fresh, None, [capital])["use_quality"].status == WATCH
    assert checks(fresh, None, [capital, plant])["use_quality"].status == MEETS


def test_revenue_spike():
    def status(*revenue):
        years = [period(2024 + i, revenue_from_operations=r) for i, r in enumerate(revenue)]
        return checks(periods=years)["revenue_spike"].status

    assert status(100, 105, 170) == OUTSIDE
    assert status(100, 140, 220) == WATCH  # already growing fast
    assert status(100, 120, 140) == MEETS
    assert status(100, 170) == NOT_AVAILABLE


def test_cash_against_profit():
    def status(*rows, extra=()):
        years = [period(2024 + i, profit_after_tax=p, cash_flow_from_operations=c) for i, (p, c) in enumerate(rows)]
        return checks(periods=[*years, *extra])["cash_vs_profit"].status

    assert status((10, 12), (12, 11), (15, 16)) == MEETS
    assert status((10, 12), (12, -3), (15, 16)) == OUTSIDE
    assert status((10, 20), (12, 15), (15, 9)) == OUTSIDE  # falls every year
    assert status((10, 8), (12, 9), (15, 5)) == WATCH
    part_year = period(2026, 3, profit_after_tax=4, cash_flow_from_operations=-2)
    assert status((10, 12), (12, 11), (15, 16), extra=[part_year]) == WATCH


def test_valuation_is_calculated_but_not_judged():
    years = [period(2026, revenue_from_operations=100)]
    found = checks(
        Part(10_000_000, None), price=Decimal(50), periods=years, shares_before=40_000_000, eps=("FY2026", Decimal(5))
    )["valuation"]
    assert found.status == CHECK_YOURSELF
    assert "P/E 10.0" in found.finding
    assert "P/S 2.5" in found.finding  # 50 million shares at 50 rupees = 250 crore


def test_loss_has_no_price_to_earnings():
    found = checks(price=Decimal(50), eps=("FY2026", Decimal(-2)))["valuation"]
    assert "No P/E" in found.finding


def test_nothing_known_is_never_a_pass():
    assert all(c.status in {NOT_AVAILABLE, NEEDS_PRICE, CHECK_YOURSELF} for c in checks().values())


def test_pages_are_found_by_title_after_the_contents_list():
    texts = {2: "CAPITAL STRUCTURE\n", 40: "see Capital Structure on page 90", 90: "  CAPITAL STRUCTURE\n details"}
    assert find_pages(texts) == {"capital_structure": 90}


def test_shares_before_the_issue():
    text = "Equity Shares outstanding prior to the Issue (as at the date of this 4,50,31,834 Equity Shares of face value"
    assert find_shares_before({5: text}) == 45_031_834


def test_endpoint(sample_pdf_bytes):
    response = client.post("/api/v1/documents/upload", files={"file": ("a.pdf", sample_pdf_bytes, "application/pdf")})
    url = f"/api/v1/documents/{response.json()['document']['id']}/checklist"
    items = client.get(url).json()
    assert {i["name"] for i in items} >= {"sale_share", "litigation", "institutional_demand"}
    assert next(i for i in items if i["name"] == "sale_share")["status"] == NOT_AVAILABLE
    assert client.get(url, params={"issue_price": -1}).status_code == 422
    assert client.get("/api/v1/documents/999999/checklist").status_code == 404
