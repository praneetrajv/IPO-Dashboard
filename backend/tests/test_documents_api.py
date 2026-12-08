"""Integration tests: upload -> background processing -> retrieval, against the test database.

Starlette's TestClient runs background tasks before returning the response, so a document is
fully processed by the time `upload()` returns.
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import TABLE_CELLS

client = TestClient(app)


def upload(data: bytes, filename="sample_rhp.pdf", **form):
    return client.post("/api/v1/documents/upload", files={"file": (filename, data, "application/pdf")}, data=form)


@pytest.fixture
def document_id(sample_pdf_bytes) -> int:
    response = upload(sample_pdf_bytes, document_type="RHP")
    assert response.status_code == 202, response.text
    return response.json()["document"]["id"]


def test_upload_processes_document(document_id):
    status = client.get(f"/api/v1/documents/{document_id}/status").json()
    assert status["processing_status"] == "completed"
    assert status["page_count"] == status["pages_processed"] == 4
    assert status["error_message"] is None

    detail = client.get(f"/api/v1/documents/{document_id}").json()
    assert detail["document_type"] == "RHP"
    assert detail["table_count"] == 1
    assert detail["pages_by_method"]["text"] == 2
    assert detail["pages_by_method"]["empty"] == 1


def test_duplicate_upload_returns_existing_document(document_id, sample_pdf_bytes):
    response = upload(sample_pdf_bytes, filename="same_file_renamed.pdf")
    assert response.status_code == 200
    body = response.json()
    assert body["duplicate"] is True
    assert body["document"]["id"] == document_id
    assert len(client.get("/api/v1/documents").json()) == 1


def test_get_page_by_physical_number(document_id):
    page = client.get(f"/api/v1/documents/{document_id}/pages/1").json()
    assert page["page_number"] == 1
    assert page["pdf_page_index"] == 0
    assert page["printed_page_label"] == "214"
    assert "RISK FACTORS" in page["text"]


def test_get_page_by_printed_number(document_id):
    page = client.get(f"/api/v1/documents/{document_id}/pages/214", params={"by": "printed"}).json()
    assert page["page_number"] == 1


def test_get_missing_page_returns_404(document_id):
    assert client.get(f"/api/v1/documents/{document_id}/pages/99").status_code == 404
    assert client.get(f"/api/v1/documents/{document_id}/pages/0").status_code == 422


def test_list_tables_for_page(document_id):
    tables = client.get(f"/api/v1/documents/{document_id}/tables", params={"page_number": 2}).json()
    assert len(tables) == 1
    assert tables[0]["rows"] == TABLE_CELLS
    assert client.get(f"/api/v1/documents/{document_id}/tables", params={"page_number": 1}).json() == []


def test_reprocess_replaces_previous_results(document_id):
    response = client.post(f"/api/v1/documents/{document_id}/reprocess")
    assert response.status_code == 202
    detail = client.get(f"/api/v1/documents/{document_id}").json()
    assert detail["processing_status"] == "completed"
    assert detail["table_count"] == 1  # not duplicated


def test_upload_rejects_non_pdf():
    response = upload(b"definitely not a pdf", filename="notes.pdf")
    assert response.status_code == 400
    assert "not a PDF" in response.json()["detail"]


def test_unknown_document_returns_404():
    assert client.get("/api/v1/documents/12345").status_code == 404
    assert client.get("/api/v1/documents/12345/status").status_code == 404
