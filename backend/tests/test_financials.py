"""Financial statement parsing, unit conversion, validation and the API.

Most tests use a small generated PDF laid out like a real RHP: no ruled lines, right-aligned amounts, note
references, unlabelled subtotals, a 3-month first column and a page number under the first value column.
"""
from datetime import date
from decimal import Decimal

import fitz
import pytest
from fastapi.testclient import TestClient

from app.config import REPO_ROOT
from app.financial.metrics import map_metrics, normalize_label
from app.financial.normalizer import detect_unit, parse_amount, to_crore
from app.financial.statement_parser import build_periods, detect_title, parse_statements
from app.financial.validator import tax_printed_as_deduction, validate
from app.main import app

client = TestClient(app)
D = Decimal

# (label, note, values); a row with no values is a heading
BALANCE_SHEET = [
    ("ASSETS", "", None),
    ("Non-current assets", "", None),
    ("(a) Property, Plant and Equipment", "3.1", ("110.00", "100.00", "90.00")),
    ("(b) Intangible assets", "4", ("-", "-", "5.00")),
    ("", "", ("110.00", "100.00", "95.00")),
    ("Current assets", "", None),
    ("(a) Inventories", "5", ("40.00", "50.00", "30.00")),
    ("(i) Trade receivables", "6", ("1,030.00", "1,020.00", "1,010.00")),
    ("(ii) Cash and cash equivalents", "7", ("12.00", "10.00", "15.00")),
    ("", "", ("1,082.00", "1,080.00", "1,055.00")),
    ("Total Assets", "", ("1,192.00", "1,180.00", "1,150.00")),
    ("Equity", "", None),
    ("(a) Equity Share Capital", "8", ("100.00", "100.00", "100.00")),
    ("(b) Other Equity", "9", ("512.00", "500.00", "420.00")),
    ("", "", ("612.00", "600.00", "520.00")),
    ("Non-current liabilities", "", None),
    ("(i) Borrowings", "10", ("80.00", "80.00", "130.00")),
    ("", "", ("80.00", "80.00", "130.00")),
    ("Current liabilities", "", None),
    ("(i) Borrowings", "10", ("300.00", "300.00", "350.00")),
    ("a) Total outstanding dues of micro enterprises", "11", ("200.00", "200.00", "150.00")),
    ("", "", ("500.00", "500.00", "500.00")),
    ("Total Equity & Liability", "", ("1,192.00", "1,180.00", "1,150.00")),
]
PROFIT_AND_LOSS = [
    ("INCOME", "", None),
    ("I Revenue From Operations (Net)", "21", ("250.00", "1,000.00", "900.00")),
    ("II Other Income", "22", ("5.00", "20.00", "10.00")),
    ("III Total Income (I + II)", "", ("255.00", "1,020.00", "910.00")),
    ("IV EXPENSES", "", None),
    ("Cost of materials consumed", "23", ("200.00", "900.00", "780.00")),
    ("(Increase)/ decrease in inventories", "24", ("10.00", "(20.00)", "(10.00)")),
    ("Finance costs", "25", ("10.00", "40.00", "40.00")),
    ("Total Expenses (IV)", "", ("220.00", "920.00", "810.00")),
    ("V Profit before tax (III-IV)", "", ("35.00", "100.00", "100.00")),
    ("Total tax expense", "", ("23.00", "20.00", "25.00")),
    ("VII Profit for the period/year (V-VI)", "", ("12.00", "80.00", "75.00")),
    ("(1) Basic (in INR)", "", ("1.20", "8.00", "7.50")),
]
HEADER_DATES = ("June 30, 2026", "March 31, 2026", "March 31, 2025")
RIGHT_EDGES = (340, 430, 520)


def _draw_statement(
    doc: fitz.Document, title: str, rows: list, unit="(All Amounts in INR Lacs)", header=(HEADER_DATES,)
) -> None:
    page = doc.new_page()

    def right(x: float, y: float, text: str) -> None:
        page.insert_text((x - fitz.get_text_length(text, fontsize=8), y), text, fontsize=8)

    page.insert_text((60, 60), title, fontsize=9)
    page.insert_text((60, 72), unit, fontsize=8)
    for i, line in enumerate(header):
        for edge, text in zip(RIGHT_EDGES, line):
            right(edge - 8, 100 - 10 * (len(header) - 1 - i), text)
    y = 120
    for label, note, values in rows:
        page.insert_text((60, y), label, fontsize=8)
        if note:
            page.insert_text((255, y), note, fontsize=8)
        for edge, text in zip(RIGHT_EDGES, values or ()):
            right(edge, y, text)
        y += 12
    page.insert_text((60, y + 10), "The accompanying notes 1-49 form integral part of these statements.", fontsize=8)
    page.insert_text((318, page.rect.height - 30), "327", fontsize=8)  # page number inside the first value column


def build_financial_pdf(balance_sheet=BALANCE_SHEET, profit_and_loss=PROFIT_AND_LOSS) -> bytes:
    doc = fitz.open()
    _draw_statement(doc, "ANNEXURE I - RESTATED STATEMENT OF ASSETS AND LIABILITIES", balance_sheet)
    _draw_statement(doc, "ANNEXURE II - RESTATED STATEMENT OF PROFIT AND LOSS", profit_and_loss)
    data = doc.tobytes(deflate=True)
    doc.close()
    return data


def parse(data: bytes):
    pdf = fitz.open(stream=data, filetype="pdf")
    return parse_statements(pdf, {p.number: p.get_text("text", sort=True) for p in pdf})


def values(statement, metric):
    row = map_metrics(statement)[metric]
    return [row.cells[p].value for p in statement.periods]


def parse_profit_and_loss(header=(HEADER_DATES,), rows=PROFIT_AND_LOSS):
    doc = fitz.open()
    _draw_statement(doc, "ANNEXURE II - RESTATED STATEMENT OF PROFIT AND LOSS", rows, header=header)
    return parse(doc.tobytes())


# ---------- small pieces ----------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2,427.03", D("2427.03")),
        ("(616.82)", D("-616.82")),
        ("27.80)", D("-27.80")),  # "( 27.80)" split into two words
        ("1,23,45,678.90", D("12345678.90")),  # Indian digit grouping
        ("-", D(0)),
        ("8.69*", D("8.69")),  # footnote mark
        ("31,", None),
        ("FY2025", None),
    ],
)
def test_parse_amount(text, expected):
    if text == "31,":  # a date fragment; it must never define a column
        from app.financial.statement_parser import _SEED_RE

        assert not _SEED_RE.match(text)
    else:
        assert parse_amount(text) == expected


@pytest.mark.parametrize(
    "text, unit",
    [
        ("(All Amounts in INR Lacs unless otherwise stated)", "INR_LAKH"),
        ("(₹ in lakhs)", "INR_LAKH"),
        ("(Rs. in million)", "INR_MILLION"),
        ("(₹ in crores)", "INR_CRORE"),
        ("no unit here", None),
    ],
)
def test_detect_unit(text, unit):
    assert detect_unit(text) == unit


def test_to_crore():
    assert to_crore(D("34942.83"), "INR_LAKH") == D("349.4283")
    assert to_crore(D("8100"), "INR_MILLION") == D("810")
    assert to_crore(D("1"), None) is None  # unknown unit is never guessed


def test_interim_period_is_not_a_full_year():
    june, march = build_periods([date(2026, 6, 30), date(2026, 3, 31)])
    assert (june.label, june.months, june.is_annual) == ("3M FY2027", 3, False)
    assert (march.label, march.months, march.is_annual) == ("FY2026", 12, True)
    december, _ = build_periods([date(2025, 12, 31), date(2025, 3, 31)])
    assert december.label == "9M FY2026"


def test_no_march_column_means_no_periods():
    """Two June columns alone could be quarters or years, so neither is labelled."""
    assert build_periods([date(2026, 6, 30), date(2025, 6, 30)]) == []


def test_detect_title():
    full = detect_title("X LIMITED\nANNEXURE II - RESTATED STATEMENT OF PROFIT AND LOSS\nCIN")
    assert (full.statement_type, full.source_kind, full.consolidation) == ("profit_and_loss", "full", "not_stated")
    summary = detect_title("SUMMARY OF RESTATED CONSOLIDATED STATEMENT OF CASH FLOWS")
    assert (summary.statement_type, summary.source_kind, summary.consolidation) == (
        "cash_flow", "summary", "consolidated",
    )
    assert detect_title("The restated statement of profit and loss was prepared by management.") is None
    dated = "Restated Consolidated Statement of Profit and Loss for the six month periods ended September 30, 2026"
    assert detect_title(f"Annexure II - {dated}").source_kind == "full"
    assert detect_title(dated) is None  # without an annexure number this is a sentence or a note


def test_normalize_label():
    assert normalize_label("(ia) Lease Liability") == "lease liability"
    assert normalize_label("III Total Income (I + II)") == "total income (i + ii)"
    assert normalize_label("Non current assets:") == "non-current assets"
    assert normalize_label("(a) Inventories") == "inventories"


# ---------- whole statements ----------


def test_parses_borderless_statement():
    balance_sheet, pnl = parse(build_financial_pdf())
    assert [p.label for p in balance_sheet.periods] == ["3M FY2027", "FY2026", "FY2025"]
    assert balance_sheet.unit == "INR_LAKH"
    assert values(pnl, "revenue_from_operations") == [D("250"), D("1000"), D("900")]
    assert values(pnl, "changes_in_inventories") == [D("10"), D("-20"), D("-10")]
    assert values(pnl, "profit_after_tax") == [D("12"), D("80"), D("75")]


def test_same_label_in_two_sections_is_kept_apart():
    balance_sheet = parse(build_financial_pdf())[0]
    assert values(balance_sheet, "non_current_borrowings") == [D("80"), D("80"), D("130")]
    assert values(balance_sheet, "current_borrowings") == [D("300"), D("300"), D("350")]


def test_unlabelled_subtotals_are_mapped_by_section():
    balance_sheet = parse(build_financial_pdf())[0]
    assert values(balance_sheet, "total_current_assets") == [D("1082"), D("1080"), D("1055")]
    assert values(balance_sheet, "total_current_liabilities") == [D("500")] * 3


def test_page_number_is_not_read_as_an_amount():
    for statement in parse(build_financial_pdf()):
        assert all(cell.value != 327 for row in statement.rows for cell in row.cells.values())


def test_consistent_statements_pass_every_check():
    checks = validate(parse(build_financial_pdf()))
    assert {"total_income", "profit_before_tax", "balance_sheet_balances", "expenses_add_up"} <= {
        c.name for c in checks
    }
    assert all(c.passed for c in checks)


def test_misread_digit_is_caught():
    broken = [
        (label, note, ("40.00", "56.00", "30.00") if label == "(a) Inventories" else amounts)
        for label, note, amounts in BALANCE_SHEET
    ]
    failed = [c for c in validate(parse(build_financial_pdf(balance_sheet=broken))) if not c.passed]
    assert [(c.name, c.period.label, c.difference) for c in failed] == [("current_assets_add_up", "FY2026", D("-6"))]


# ---------- API ----------


def test_bare_years_are_fiscal_years_only_when_the_header_says_so():
    header = [("Three months", "Fiscal", ""), ("ended June 30,", "", ""), ("2026", "2026", "2025")]
    statement = parse_profit_and_loss(header)[0]
    assert [p.label for p in statement.periods] == ["3M FY2027", "FY2026", "FY2025"]
    assert values(statement, "revenue_from_operations") == [D("250.00"), D("1000.00"), D("900.00")]


def test_unreadable_part_year_header_is_never_called_a_full_year():
    """The first column is clearly part of a year but has no date, so no column may be guessed."""
    header = [("Three months", "Fiscal", ""), ("2026", "2026", "2025")]
    assert parse_profit_and_loss(header) == []


def _with_tax(*tax: str):
    return [(label, note, tax if label == "Total tax expense" else v) for label, note, v in PROFIT_AND_LOSS]


def test_tax_printed_as_a_deduction_is_recognised():
    assert not tax_printed_as_deduction(map_metrics(parse_profit_and_loss()[0]))
    statement = parse_profit_and_loss(rows=_with_tax("(23.00)", "(20.00)", "(25.00)"))[0]
    assert tax_printed_as_deduction(map_metrics(statement))
    assert not [c for c in validate([statement]) if not c.passed]


def test_tax_credit_is_not_mistaken_for_a_deduction():
    """Brackets alone do not decide: here profit after tax shows that the bracketed tax is a credit."""
    rows = [
        (label, note, ("58.00", "120.00", "125.00") if label.startswith("VII Profit") else v)
        for label, note, v in _with_tax("(23.00)", "(20.00)", "(25.00)")
    ]
    assert not tax_printed_as_deduction(map_metrics(parse_profit_and_loss(rows=rows)[0]))


@pytest.fixture
def document_id() -> int:
    response = client.post(
        "/api/v1/documents/upload", files={"file": ("rhp.pdf", build_financial_pdf(), "application/pdf")}
    )
    return response.json()["document"]["id"]


def test_upload_extracts_financials(document_id):
    statements = client.get(f"/api/v1/documents/{document_id}/financials").json()
    assert len(statements) == 6  # 2 statements x 3 periods
    fy26 = next(s for s in statements if s["statement_type"] == "profit_and_loss" and s["period_label"] == "FY2026")
    assert fy26["period_months"] == 12
    metrics = {m["metric"]: m for m in fy26["metrics"]}
    revenue = metrics["revenue_from_operations"]
    assert (revenue["original_value"], revenue["original_unit"], revenue["raw_text"]) == (1000, "INR_LAKH", "1,000.00")
    assert (revenue["normalized_value"], revenue["normalized_unit"]) == (10, "INR_CRORE")
    assert revenue["page_number"] == 2
    assert revenue["verification_status"] == "checks_passed"
    eps = metrics["eps_basic"]  # per-share figures are never scaled, and no check covers them
    assert (eps["normalized_value"], eps["normalized_unit"]) == (8, "INR_PER_SHARE")
    assert eps["verification_status"] == "unchecked"


def test_re_extraction_replaces_results(document_id):
    before = client.get(f"/api/v1/documents/{document_id}/financials").json()
    summary = client.post(f"/api/v1/documents/{document_id}/financials/extract").json()
    assert summary["checks_failed"] == 0
    assert client.get(f"/api/v1/documents/{document_id}/financials").json() == before


def test_document_without_statements_still_completes(sample_pdf_bytes):
    response = client.post("/api/v1/documents/upload", files={"file": ("a.pdf", sample_pdf_bytes, "application/pdf")})
    doc_id = response.json()["document"]["id"]
    assert client.get(f"/api/v1/documents/{doc_id}/status").json()["processing_status"] == "completed"
    assert client.get(f"/api/v1/documents/{doc_id}/financials").json() == []


# ---------- real RHP (git-ignored, so skipped where the file is absent) ----------

REAL_RHP = REPO_ROOT / "documents" / "raw" / "371f17070c1ee6d53e5208c5ddfbce6230e1cb895484194018b368c5771bda37.pdf"


@pytest.mark.skipif(not REAL_RHP.exists(), reason="BLS Polymers RHP not available")
def test_real_rhp_bls_polymers():
    """Expected figures were read off printed pages 84, 327, 328 and 331, in INR lakh."""
    with fitz.open(REAL_RHP) as pdf:
        pages = [*range(87, 91), *range(330, 337)]
        statements = parse_statements(pdf, {i: pdf[i].get_text("text", sort=True) for i in pages})
        full = {s.statement_type: s for s in statements if s.source_kind == "full"}

        pnl, balance_sheet, cash_flow = full["profit_and_loss"], full["balance_sheet"], full["cash_flow"]
        assert [p.label for p in pnl.periods] == ["3M FY2027", "FY2026", "FY2025", "FY2024"]
        assert values(pnl, "revenue_from_operations") == [D("10702.55"), D("34942.83"), D("32843.59"), D("29635.83")]
        assert values(pnl, "profit_after_tax") == [D("1022.98"), D("2700.94"), D("2113.60"), D("752.20")]
        assert values(balance_sheet, "current_borrowings") == [D("5759.43"), D("4887.40"), D("7325.85"), D("9076.33")]
        assert values(cash_flow, "cash_flow_from_operations") == [
            D("-664.09"), D("3806.13"), D("2513.06"), D("264.76"),
        ]

        # The RHP's own summary balance sheet counts current tax twice, so its lines do not add up.
        failed = [c for c in validate(statements) if not c.passed]
        assert {(c.name, c.source_kind) for c in failed} == {("current_liabilities_add_up", "summary")}
        assert [c.difference for c in failed] == [D("-499.29"), D("-274.00"), D("-114.37")]


RAW = REPO_ROOT / "documents" / "raw"
# Read off the PDFs for the last three full years. CFO = cash flow from operations.
OTHER_RHPS = {
    "Jio.pdf": (
        [*range(74, 79), *range(328, 336)],
        {
            "revenue_from_operations": ["1468853", "1282184", "1095581"],
            "total_assets": ["6155940", "5812338", "5395804"],
            "cash_flow_from_operations": ["775563", "681557", "576616"],
        },
        set(),
    ),
    "Carlsberg India.pdf": (
        [*range(90, 96), *range(278, 284)],
        {
            "revenue_from_operations": ["87087.90", "89064.95", "79424.91"],
            "tax_expense": ["-1829.11", "-1554.26", "-922.18"],  # printed as a deduction
            "profit_after_tax": ["5345.07", "4379.43", "3210.25"],
            "total_assets": ["33505.52", "32324.91", "26420.12"],
            "cash_flow_from_operations": ["3011.53", "4820.55", "1670.53"],
        },
        set(),
    ),
    "ORAVEL STAYS LIMITED.PDF": (
        range(649, 658),
        {
            "revenue_from_operations": ["93579.84", "62528.31", "53887.89"],
            "tax_expense": ["-5952.51", "-7341.38", "62.41"],  # genuine tax credits
            "profit_after_tax": ["9941.84", "2448.22", "2295.79"],
            "total_assets": ["200199.00", "166953.23", "64434.73"],
            "cash_flow_from_operations": ["25112.12", "3212.52", "5982.25"],
        },
        set(),
    ),
    "Lenskart.pdf": (
        [*range(121, 128), *range(410, 415)],
        {
            "revenue_from_operations": ["66525.17", "54277.03", "37880.28"],
            "profit_after_tax": ["2973.40", "-101.54", "-637.57"],
            "total_assets": ["104710.19", "95310.21", "95282.80"],
            "cash_flow_from_operations": ["12306.32", "4873.83", "947.40"],
        },
        # The summary prints total equity for June 2024 as 59,928.70; its own lines add up to 58,928.70.
        {"equity_plus_liabilities", "equity_add_up", "summary_matches_full"},
    ),
}


@pytest.mark.parametrize("name", OTHER_RHPS)
def test_other_real_rhps(name):
    if not (RAW / name).exists():
        pytest.skip(f"{name} not available")
    pages, expected, printed_mistakes = OTHER_RHPS[name]
    with fitz.open(RAW / name) as pdf:
        statements = parse_statements(pdf, {i: pdf[i].get_text("text", sort=True) for i in pages})
    found = {}
    for statement in statements:
        if statement.source_kind == "full":
            years = [p for p in statement.periods if p.is_annual]
            for metric, row in map_metrics(statement).items():
                found.setdefault(metric, [row.cells[p].value for p in years])
    assert {m: found[m] for m in expected} == {m: [D(v) for v in row] for m, row in expected.items()}
    assert {c.name for c in validate(statements) if not c.passed} == printed_mistakes
