"""Ratios, growth, trends and observations.

Expected values are worked out by hand in the comments, or copied from the auditor-certified KPI table of a real RHP.
"""
from datetime import date
from decimal import Decimal

import fitz
import pytest
from fastapi.testclient import TestClient

from app.financial.calculator import Figure, PeriodFigures, compute_ratios
from app.financial.metrics import map_metrics
from app.financial.normalizer import to_crore
from app.financial.statement_parser import parse_statements
from app.financial.trend_analyzer import compute_trends, find_observations
from app.main import app
from tests.test_financials import REAL_RHP, build_financial_pdf

client = TestClient(app)
D = Decimal

BASE = {
    "revenue_from_operations": 1000, "other_income": 20, "total_income": 1020, "total_expenses": 900,
    "finance_costs": 40, "depreciation_and_amortisation": 30, "profit_after_tax": 90,
    "cost_of_materials_consumed": 600, "purchases_of_stock_in_trade": 120, "changes_in_inventories": 10,
    "total_equity": 500, "non_current_borrowings": 100, "current_borrowings": 200,
    "total_current_assets": 600, "total_current_liabilities": 400,
    "trade_receivables": 200, "inventories": 146, "cash_flow_from_operations": 45,
}


def period(label: str, end: date, months: int = 12, drop: tuple = (), **changes) -> PeriodFigures:
    values = {k: v for k, v in {**BASE, **changes}.items() if k not in drop}
    return PeriodFigures(label, end, months, {k: Figure(D(str(v))) for k, v in values.items()})


def fy(year: int, **kwargs) -> PeriodFigures:
    return period(f"FY{year}", date(year, 3, 31), **kwargs)


def ratio(name: str, label: str, *periods: PeriodFigures):
    return next(r for r in compute_ratios(list(periods)) if (r.name, r.period_label) == (name, label))


# ---------- ratios worked out by hand ----------


@pytest.mark.parametrize(
    "name, expected",
    [
        ("ebitda", 190),  # 1020 - 900 + 40 + 30
        ("operating_ebitda", 170),  # 190 - 20
        ("total_borrowings", 300),
        ("net_working_capital", 200),
        ("ebitda_margin", 19),
        ("operating_ebitda_margin", 17),
        ("net_profit_margin", 9),
        ("return_on_equity", 20),  # 90 / ((400 + 500) / 2)
        ("return_on_capital_employed", "21.333333"),  # 160 / ((700 + 800) / 2)
        ("other_income_share", "16.666667"),  # 20 / 120
        ("debt_to_equity", "0.6"),
        ("interest_coverage", 4),  # 160 / 40
        ("current_ratio", "1.5"),
        ("cash_conversion", 50),
        ("receivable_days", 73),  # 200 / 1000 * 365
        ("inventory_days", 73),  # 146 / 730 * 365
        ("revenue_growth", 25),  # 800 -> 1000
        ("pat_growth", -10),  # 100 -> 90
    ],
)
def test_ratio_values(name, expected):
    previous = fy(2025, revenue_from_operations=800, profit_after_tax=100, total_equity=400)
    result = ratio(name, "FY2026", fy(2026), previous)
    assert result.reason is None
    assert round(result.value, 6) == D(str(expected))


def test_inputs_show_both_periods_of_a_growth_rate():
    result = ratio("revenue_growth", "FY2026", fy(2026), fy(2025, revenue_from_operations=800))
    assert {(i.metric, i.period_label, i.figure.value) for i in result.inputs} == {
        ("revenue_from_operations", "FY2026", D(1000)), ("revenue_from_operations", "FY2025", D(800)),
    }


# ---------- cases where a number would mislead ----------


@pytest.mark.parametrize(
    "name, changes, reason",
    [
        ("interest_coverage", {"finance_costs": 0}, "finance cost is zero"),
        ("debt_to_equity", {"total_equity": -50}, "equity is negative"),
        ("cash_conversion", {"profit_after_tax": -5}, "PAT is negative"),
        ("net_profit_margin", {"revenue_from_operations": 0}, "revenue is zero"),
    ],
)
def test_zero_or_negative_denominator_gives_a_reason_not_a_number(name, changes, reason):
    result = ratio(name, "FY2026", fy(2026, **changes))
    assert result.value is None
    assert reason in result.reason


def test_growth_from_a_loss_is_not_reported():
    result = ratio("pat_growth", "FY2026", fy(2026), fy(2025, profit_after_tax=-10))
    assert result.value is None and "previous PAT is negative" in result.reason


def test_a_loss_still_has_a_margin():
    assert ratio("net_profit_margin", "FY2026", fy(2026, profit_after_tax=-50)).value == -5


def test_missing_metric_is_named_and_never_treated_as_zero():
    result = ratio("debt_to_equity", "FY2026", fy(2026, drop=("non_current_borrowings",)))
    assert result.value is None
    assert result.reason == "non_current_borrowings is not available for FY2026"


def test_equity_falls_back_to_assets_minus_liabilities():
    """Some companies print no total equity line. Only printed totals are used, never an assumed zero."""
    printed = fy(2026)
    not_printed = fy(2026, drop=("total_equity",), total_assets=1300, total_liabilities=800)
    assert ratio("debt_to_equity", "FY2026", not_printed).value == ratio("debt_to_equity", "FY2026", printed).value
    assert ratio("debt_to_equity", "FY2026", fy(2026, drop=("total_equity",))).value is None


def test_first_year_has_no_growth_or_average():
    for name in ("revenue_growth", "return_on_equity"):
        assert ratio(name, "FY2026", fy(2026)).value is None


def test_gap_in_years_is_not_bridged():
    assert ratio("revenue_growth", "FY2026", fy(2026), fy(2024)).value is None


def test_exceptional_item_does_not_distort_ebitda():
    # Profit before tax would be 80 after an exceptional loss of 40; EBITDA must not see it.
    assert ratio("ebitda", "FY2026", fy(2026, profit_before_tax=80)).value == 190


# ---------- interim periods ----------


def quarter(year: int, **kwargs) -> PeriodFigures:
    return period(f"3M FY{year + 1}", date(year, 6, 30), months=3, **kwargs)


def test_interim_is_never_compared_with_a_full_year():
    result = ratio("revenue_growth", "3M FY2027", quarter(2026), fy(2026))
    assert result.value is None and "no 3-month period" in result.reason


def test_interim_growth_uses_the_same_quarter_a_year_earlier():
    periods = quarter(2026), fy(2026), quarter(2025, revenue_from_operations=500)
    assert ratio("revenue_growth", "3M FY2027", *periods).value == 100


def test_interim_return_is_flagged_and_days_are_scaled():
    periods = quarter(2026), fy(2026, total_equity=400)  # the year-end balance sheet opens the quarter
    equity = ratio("return_on_equity", "3M FY2027", *periods)
    assert equity.value == 20 and "not annualised" in equity.note
    days = ratio("receivable_days", "3M FY2027", *periods)
    assert days.value == D("18.25") and days.note is None  # 200 / 1000 * 91.25


# ---------- trends and observations ----------


def analyse(*periods: PeriodFigures):
    ratios = compute_ratios(list(periods))
    trends = compute_trends(list(periods), ratios)
    observations = {o.rule: o for o in find_observations(list(periods), ratios, trends)}
    return {t.metric: t for t in trends}, observations


def test_trend_direction_and_cagr():
    trends, _ = analyse(
        quarter(2026, revenue_from_operations=1), fy(2026, revenue_from_operations=1210),
        fy(2025, revenue_from_operations=1100), fy(2024, revenue_from_operations=1000),
    )
    revenue = trends["revenue_from_operations"]
    assert [label for label, _ in revenue.points] == ["FY2024", "FY2025", "FY2026"]  # no interim period
    assert (revenue.direction, revenue.change, round(revenue.cagr, 6)) == ("rising", 210, 10)
    assert trends["debt_to_equity"].direction == "flat"


def test_mixed_trend():
    trends, _ = analyse(fy(2026), fy(2025, revenue_from_operations=2000), fy(2024))
    assert trends["revenue_from_operations"].direction == "mixed"


def test_healthy_company_raises_no_concerns():
    _, observations = analyse(
        fy(2026, cash_flow_from_operations=90),
        fy(2025, cash_flow_from_operations=90, revenue_from_operations=900, total_income=920, total_expenses=830,
           profit_after_tax=68, trade_receivables=180, inventories=130),
    )
    assert {"revenue_trend", "cumulative_cash_conversion", "interest_coverage_level"} <= set(observations)
    assert {o.signal for o in observations.values()} == {"strength"}


def test_weak_company_raises_concerns():
    _, observations = analyse(
        fy(2026, cash_flow_from_operations=-30, trade_receivables=400, total_income=1020, total_expenses=1005,
           other_income=20, current_borrowings=600),
        fy(2025, cash_flow_from_operations=10),
    )
    concerns = {rule for rule, o in observations.items() if o.signal == "concern"}
    assert {
        "cumulative_cash_conversion", "profit_without_cash", "receivables_growth_above_revenue",
        "borrowings_shift", "other_income_reliance", "interest_coverage_level",
    } <= concerns


def test_no_full_years_gives_no_trends():
    trends, observations = analyse(quarter(2026))
    assert (trends, observations) == ({}, {})


# ---------- API ----------


@pytest.fixture
def document_id() -> int:
    files = {"file": ("rhp.pdf", build_financial_pdf(), "application/pdf")}
    return client.post("/api/v1/documents/upload", files=files).json()["document"]["id"]


def test_ratios_endpoint(document_id):
    rows = client.get(f"/api/v1/documents/{document_id}/financials/ratios?metric=net_profit_margin").json()
    assert [(r["period_label"], r["value"]) for r in rows] == [("3M FY2027", 4.8), ("FY2026", 8), ("FY2025", 8.3333)]
    revenue = next(i for i in rows[1]["inputs"] if i["metric"] == "revenue_from_operations")
    assert (revenue["value"], revenue["page_number"], revenue["verification_status"]) == (10, 2, "checks_passed")
    assert rows[1]["has_failed_input"] is False


def test_unknown_ratio_is_404(document_id):
    assert client.get(f"/api/v1/documents/{document_id}/financials/ratios?metric=nope").status_code == 404


def test_analysis_endpoint(document_id):
    body = client.get(f"/api/v1/documents/{document_id}/financials/analysis").json()
    assert body["periods"] == ["3M FY2027", "FY2026", "FY2025"]
    assert next(t for t in body["trends"] if t["metric"] == "revenue_from_operations")["direction"] == "rising"
    assert "revenue_trend" in {o["rule"] for o in body["observations"]}


def test_consolidation_types_are_not_mixed(document_id):
    url = f"/api/v1/documents/{document_id}/financials"
    assert client.get(f"{url}/analysis").json()["consolidation_type"] == "not_stated"
    assert client.get(f"{url}/ratios?consolidation=standalone").json() == []


def test_document_without_statements_has_empty_analysis(sample_pdf_bytes):
    files = {"file": ("a.pdf", sample_pdf_bytes, "application/pdf")}
    doc_id = client.post("/api/v1/documents/upload", files=files).json()["document"]["id"]
    body = client.get(f"/api/v1/documents/{doc_id}/financials/analysis").json()
    assert (body["periods"], body["trends"], body["observations"]) == ([], [], [])


# ---------- real RHP: the company's own auditor-certified KPIs ----------

LABELS = ["3M FY2027", "FY2026", "FY2025", "FY2024"]


@pytest.fixture(scope="module")
def bls() -> list[PeriodFigures]:
    if not REAL_RHP.exists():
        pytest.skip("BLS Polymers RHP not available")
    with fitz.open(REAL_RHP) as pdf:
        statements = parse_statements(pdf, {i: pdf[i].get_text("text", sort=True) for i in range(330, 337)})
        periods: dict[str, PeriodFigures] = {}
        for statement in statements:
            for name, row in map_metrics(statement).items():
                for p, cell in row.cells.items():
                    entry = periods.setdefault(p.label, PeriodFigures(p.label, p.end, p.months))
                    entry.figures.setdefault(name, Figure(to_crore(cell.value, statement.unit)))
        return list(periods.values())


@pytest.mark.parametrize(
    "name, printed",
    [  # printed page 143; FY2024 growth and ROE need FY2023, which the RHP does not print
        ("net_profit_margin", ["9.56", "7.73", "6.44", "2.54"]),
        ("pat_growth", [None, "27.79", "180.99", None]),
        ("return_on_equity", ["10.22", "33.17", "36.83", None]),
        ("current_ratio", ["1.67", "1.66", "1.44", "1.26"]),
    ],
)
def test_real_rhp_matches_certified_kpis(bls, name, printed):
    values = [ratio(name, label, *bls).value for label in LABELS]
    assert [None if v is None else round(v, 2) for v in values] == [None if p is None else D(p) for p in printed]


def test_real_rhp_differences_are_only_definitions(bls):
    """The company adds back interest only (p. 401) and counts lease liabilities as debt (p. 402). Amounts in lakh."""
    interest = ["176.45", "773.08", "831.80", "864.76"]
    leases = ["120.44", "133.20", "140.09", "204.24"]
    ebitda = ["1621.19", "4659.55", "3966.31", "2104.91"]
    debt = ["6411.84", "5305.09", "7532.32", "9580.93"]
    by_label = {p.label: p.figures for p in bls}
    for i, label in enumerate(LABELS):
        other_finance_costs = by_label[label]["finance_costs"].value * 100 - D(interest[i])
        assert abs(ratio("ebitda", label, *bls).value * 100 - other_finance_costs - D(ebitda[i])) <= D("0.02")
        assert abs(ratio("total_borrowings", label, *bls).value * 100 + D(leases[i]) - D(debt[i])) <= D("0.02")
