"""Who gets the IPO money: reading the offer from an RHP, splitting it, and the API."""
from decimal import Decimal

import fitz
import pytest
from fastapi.testclient import TestClient

from app.config import REPO_ROOT
from app.main import app
from app.offer.parser import parse_offer, parse_size_row
from app.offer.proceeds import Part, PriceTooLow, Use, categorise, split_proceeds

client = TestClient(app)
D = Decimal

FRESH = "Up to [●] Equity Shares of face value of ₹2 each aggregating up to ₹1,000.00 million"
SALE = "Up to 5,000,000 Equity Shares of face value of ₹2 each aggregating up to ₹[●] million"


# ---------- cover table ----------


def test_fresh_issue_and_offer_for_sale():
    fresh, sale = parse_size_row(["Fresh Issue and Offer for Sale", FRESH, SALE, "Up to [●] ... aggregating", "Eligibility"])
    assert (fresh.shares, fresh.crore) == (None, D(100))
    assert (sale.shares, sale.amount) == (5_000_000, None)  # "[●]" is missing, not zero


def test_one_sided_offers():
    assert parse_size_row(["Fresh Issue", FRESH, "Not Applicable", FRESH])[1] is None
    assert parse_size_row(["Offer for Sale", "Not applicable", SALE, SALE])[0] is None


def test_indian_digit_grouping_and_split_words():
    fresh, _ = parse_size_row(
        ["Fresh Issue", "Up to 1,70,00,000 Equity Shares aggregating up to ₹ 33,500.00 mill ion", "Not Applicable"]
    )
    assert (fresh.shares, fresh.crore) == (17_000_000, D(3350))


def test_type_that_disagrees_with_the_sizes_is_rejected():
    """If the columns were misread, saying nothing is better than naming the wrong receiver of the money."""
    assert parse_size_row(["Fresh Issue", "Not applicable", SALE, SALE]) is None
    assert parse_size_row(["TYPE", "FRESH ISSUE SIZE", "OFFER FOR SALE SIZE", "TOTAL"]) is None


# ---------- categories ----------


@pytest.mark.parametrize(
    "text, category",
    [
        ("Investment in our Subsidiary for repayment/prepayment of certain of its borrowings", "debt_repayment"),
        ("Capital expenditure towards set-up of new CoCo stores in India", "expansion"),
        ("Expenditure for lease/rent/license agreements related payments for our CoCo stores", "running_costs"),
        ("Unidentified inorganic acquisitions and general corporate purposes", "general"),
        ("Unidentified inorganic acquisitions", "acquisitions"),
        ("Funding working capital requirements of our Company", "working_capital"),
        ("Contribution to a charitable trust", "other"),
    ],
)
def test_categories(text, category):
    assert categorise(text) == category


# ---------- the split ----------

USES = [Use("New factory", "expansion", D(60), 9), Use("General corporate purposes", "general", None, 9)]


def by_category(split):
    return {s.category: (s.crore, s.percent, s.source) for s in split.slices}


def test_price_fills_in_the_offer_for_sale():
    fresh, sale = Part(None, D(100)), Part(5_000_000, None)
    split = split_proceeds(fresh, sale, USES, 0, price=D(200))  # 50 lakh shares x Rs 200 = 100 crore
    assert split.total == 200
    assert by_category(split) == {
        "expansion": (60, 30, "printed"),
        "general": (40, 20, "calculated"),
        "existing_shareholders": (100, 50, "calculated"),
    }
    assert sum(s.percent for s in split.slices) == 100


def test_without_a_price_nothing_is_estimated():
    split = split_proceeds(Part(None, D(100)), Part(5_000_000, None), USES, 0)
    assert split.total is None and "offer for sale" in split.reason
    assert by_category(split) == {
        "expansion": (60, None, "printed"),
        "general": (40, None, "calculated"),
        "existing_shareholders": (None, None, "not_stated"),
    }


def test_pure_offer_for_sale_goes_entirely_to_shareholders():
    split = split_proceeds(None, Part(5_000_000, None), [], 0)
    assert by_category(split) == {"existing_shareholders": (None, 100, "not_stated")}


def test_printed_amount_is_not_replaced_by_the_price():
    assert split_proceeds(Part(1_000, D(100)), None, USES, 0, price=D(999)).fresh == 100


def test_impossible_price_is_refused():
    with pytest.raises(PriceTooLow):
        split_proceeds(Part(1_000_000, None), None, USES, 0, price=D(100))  # raises 10 crore, 60 are committed


# ---------- API, with a small PDF laid out like an RHP ----------


def build_offer_pdf() -> bytes:
    doc = fitz.open()
    cover = doc.new_page()
    xs, ys = [40, 130, 260, 390, 550], [100, 130, 200]
    for x in xs:
        cover.draw_line((x, ys[0]), (x, ys[-1]))
    for y in ys:
        cover.draw_line((xs[0], y), (xs[-1], y))
    cells = [["TYPE", "FRESH ISSUE SIZE", "OFFER FOR SALE SIZE", "TOTAL"]]
    cells.append(["Fresh Issue and Offer for Sale"] + [t.replace("₹", "Rs. ").replace("●", "•") for t in (FRESH, SALE, SALE)])
    for row, (top, bottom) in zip(cells, zip(ys, ys[1:])):
        for text, (left, right) in zip(row, zip(xs, xs[1:])):
            cover.insert_textbox((left + 3, top + 3, right - 3, bottom - 2), text, fontsize=7)

    page = doc.new_page()
    page.insert_text((200, 60), "OBJECTS OF THE OFFER", fontsize=10)
    page.insert_text((430, 90), "(Rs. in million)", fontsize=8)
    for y, label, value in [
        (105, "Particulars", "Amount"),
        (120, "Setting up of a new factory, including", "600.00"),
        (131, "plant and machinery", ""),
        (145, "General corporate purposes(1)", "[•]"),
        (160, "Net Proceeds", "[•]"),
    ]:
        page.insert_text((60, y), label, fontsize=8)
        page.insert_text((450, y), value, fontsize=8)
    return doc.tobytes()


@pytest.fixture
def document_id() -> int:
    files = {"file": ("offer.pdf", build_offer_pdf(), "application/pdf")}
    return client.post("/api/v1/documents/upload", files=files).json()["document"]["id"]


def test_offer_endpoint(document_id):
    body = client.get(f"/api/v1/documents/{document_id}/offer").json()
    assert (body["fresh_crore"], body["sale_crore"], body["total_crore"]) == (100, None, None)
    assert body["needs_price"] is True and body["reason"]
    factory = body["slices"][0]
    assert factory["description"] == "Setting up of a new factory, including plant and machinery"
    assert (factory["amount_crore"], factory["category"], factory["page_number"]) == (60, "expansion", 2)

    priced = client.get(f"/api/v1/documents/{document_id}/offer?issue_price=200").json()
    assert (priced["total_crore"], priced["issue_price"]) == (200, 200)
    assert sum(s["percent"] for s in priced["slices"]) == pytest.approx(100)


def test_re_extraction_replaces_the_offer(document_id):
    before = client.get(f"/api/v1/documents/{document_id}/offer").json()
    assert client.post(f"/api/v1/documents/{document_id}/offer/extract").json() == before


def test_document_without_an_offer_is_404(sample_pdf_bytes):
    files = {"file": ("a.pdf", sample_pdf_bytes, "application/pdf")}
    doc_id = client.post("/api/v1/documents/upload", files=files).json()["document"]["id"]
    assert client.get(f"/api/v1/documents/{doc_id}/offer").status_code == 404


def test_bad_price_is_rejected(document_id):
    assert client.get(f"/api/v1/documents/{document_id}/offer?issue_price=0").status_code == 422


# ---------- real RHPs (git-ignored, so skipped where absent) ----------

RAW = REPO_ROOT / "documents" / "raw"
# pages (0-based), (fresh shares, crore), (sale shares, crore), uses as (category, crore); read off the PDFs
# Only the pages that matter are read: the cover, and every page titled "Objects of the Offer/Issue".
REAL = {
    "BLS Polymers Limited_RHP.pdf": (
        [0, 124],
        (17_000_000, None), None,
        [("expansion", "77.5607"), ("working_capital", "89.5"), ("general", None)],
    ),
    "Carlsberg India.pdf": ([0, 122], None, (86_418_887, None), []),
    "Jio.pdf": ([0, 115], (270_000_000, None), None, [("debt_repayment", "27500"), ("general", None)]),
    "Lenskart.pdf": (
        [0, 32, 210],
        (None, "2150"), (127_562_573, None),
        [
            ("expansion", "272.622"), ("running_costs", "591.44"), ("technology", "213.375"),
            ("running_costs", "320.063"), ("general", None),
        ],
    ),
    "ORAVEL STAYS LIMITED.PDF": ([0, 311], (None, "3350"), None, [("debt_repayment", "2512.5"), ("general", None)]),
}


@pytest.mark.parametrize("name", REAL)
def test_real_rhps(name):
    if not (RAW / name).exists():
        pytest.skip(f"{name} not available")
    pages, fresh, sale, uses = REAL[name]
    with fitz.open(RAW / name) as pdf:
        offer = parse_offer(pdf, {i: pdf[i].get_text("text", sort=True) for i in pages})

    def part(p):
        return p and (p.shares, p.crore)

    def expected(p):
        return p and (p[0], None if p[1] is None else D(p[1]))

    assert (part(offer.fresh), part(offer.for_sale)) == (expected(fresh), expected(sale))
    found = [(categorise(u.description), u.crore) for u in offer.objects]
    assert found == [(c, None if v is None else D(v)) for c, v in uses]
