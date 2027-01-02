"""Risk factors: parsing, storing with or without a classifier, and the grouped API response."""
import fitz
import pytest
from fastapi.testclient import TestClient

from app.api.v1 import risks as risks_api
from app.config import REPO_ROOT, get_settings
from app.main import app
from app.risks import extractor
from app.risks.classifier import ClassifierUnavailable, Prediction
from app.risks.parser import parse_risks

client = TestClient(app)

RISKS = [
    ("We depend on a small number of customers.", "Our top ten customers gave 80% of our revenue."),
    ("Our promoters have pledged their shares.", "A sale of the pledged shares could change control."),
    ("The price of our shares may be volatile.", "An active market for the shares may not develop."),
]


def build_risk_pdf() -> bytes:
    doc = fitz.open()
    doc.new_page().insert_text((72, 60), "COVER PAGE", fontsize=12)  # page 1 is never searched: it is the cover
    page = doc.new_page()
    page.insert_text((72, 60), "RISK FACTORS", fontsize=12, fontname="hebo")
    y = 100
    for number, (heading, body) in enumerate(RISKS, start=1):
        page.insert_text((72, y), f"{number}. {heading}", fontsize=10, fontname="hebo")  # bold heading
        page.insert_text((72, y + 14), body, fontsize=10, fontname="helv")
        y += 44
    page.insert_text((290, page.rect.height - 30), "27", fontsize=10)  # printed page number
    doc.new_page().insert_text((72, 60), "SECTION III - INTRODUCTION", fontsize=10, fontname="hebo")
    return doc.tobytes()


def test_parse_numbered_risks():
    with fitz.open(stream=build_risk_pdf(), filetype="pdf") as pdf:
        risks = parse_risks(pdf)
    assert [r.number for r in risks] == [1, 2, 3]
    assert risks[0].page_index == 1
    assert risks[0].heading == RISKS[0][0]
    assert risks[0].text == f"{RISKS[0][0]} {RISKS[0][1]}"


def test_document_without_risk_factors(sample_pdf):
    assert parse_risks(sample_pdf) == []


FAKE = {"customers": "customer", "promoters": "promoter_related", "price": "general"}


def fake_classify(texts):
    return [Prediction(next(v for k, v in FAKE.items() if k in t), 0.9) for t in texts]


@pytest.fixture
def with_fake_classifier(monkeypatch):
    monkeypatch.setattr(extractor, "classify", fake_classify)
    monkeypatch.setattr(extractor, "classifier_name", lambda: "fake-model")


@pytest.fixture
def without_classifier(monkeypatch):
    def unavailable(*args):
        raise ClassifierUnavailable("No risk classifier in /nowhere")

    for module in (extractor, risks_api):
        monkeypatch.setattr(module, "classifier_name", unavailable)
    monkeypatch.setattr(extractor, "classify", unavailable)


def upload() -> int:
    files = {"file": ("risks.pdf", build_risk_pdf(), "application/pdf")}
    return client.post("/api/v1/documents/upload", files=files).json()["document"]["id"]


def test_risks_are_grouped_by_category(with_fake_classifier):
    body = client.get(f"/api/v1/documents/{upload()}/risks").json()
    assert body["classified"] is True and body["total"] == 3 and body["classifier"] == "fake-model"
    assert [c["category"] for c in body["categories"]] == ["customer", "promoter_related", "general"]  # general last
    first = body["categories"][0]["risks"][0]
    assert (first["number"], first["page_number"], first["printed_page_label"]) == (1, 2, "27")
    assert first["confidence"] == 0.9
    assert body["unclassified"] == []


def test_without_a_classifier_the_risks_are_still_listed(without_classifier):
    body = client.get(f"/api/v1/documents/{upload()}/risks").json()
    assert body["classified"] is False and body["categories"] == []
    assert [r["number"] for r in body["unclassified"]] == [1, 2, 3]
    assert "No risk classifier" in body["reason"]


def test_re_extraction_adds_categories_later(without_classifier, monkeypatch):
    document_id = upload()
    monkeypatch.setattr(extractor, "classify", fake_classify)
    monkeypatch.setattr(extractor, "classifier_name", lambda: "fake-model")
    body = client.post(f"/api/v1/documents/{document_id}/risks/extract").json()
    assert body["classified"] is True and len(body["categories"]) == 3


def test_document_without_risks(sample_pdf_bytes, with_fake_classifier):
    files = {"file": ("a.pdf", sample_pdf_bytes, "application/pdf")}
    document_id = client.post("/api/v1/documents/upload", files=files).json()["document"]["id"]
    body = client.get(f"/api/v1/documents/{document_id}/risks").json()
    assert body["total"] == 0 and "No numbered risk factors" in body["reason"]


# ---------- the real model and a real RHP (git-ignored, so skipped where absent) ----------


def test_real_classifier_on_clear_examples():
    if not (get_settings().risk_model_dir / "config.json").exists():
        pytest.skip("no trained risk classifier")
    from app.risks.classifier import classify

    predictions = classify([
        "We derive a significant portion of our revenue from our top ten customers, and the loss of any of them "
        "could adversely affect our business.",
        "The Equity Shares have never been publicly traded, and the price may be volatile after listing.",
    ])
    assert [p.category for p in predictions] == ["customer", "general"]
    assert all(0 < p.confidence <= 1 for p in predictions)


def test_a_bold_section_name_does_not_cut_the_paragraph():
    lenskart = REPO_ROOT / "documents" / "raw" / "Lenskart.pdf"
    if not lenskart.exists():
        pytest.skip("Lenskart.pdf not available")
    with fitz.open(lenskart) as pdf:
        risks = parse_risks(pdf)
    assert len(risks) == 88
    assert "Objects of the Offer" in risks[23].text  # risk 24 refers to it in bold, mid-paragraph
