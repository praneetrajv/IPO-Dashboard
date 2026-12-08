"""Pydantic schemas for API responses."""
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    processing_status: str
    page_count: int | None
    pages_processed: int
    error_message: str | None
    processing_started_at: datetime | None
    processing_finished_at: datetime | None


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    original_filename: str
    document_type: str | None
    checksum_sha256: str
    file_size_bytes: int
    page_count: int | None
    processing_status: str
    created_at: datetime


class DocumentDetail(DocumentSummary):
    pdf_metadata: dict | None
    pages_processed: int
    error_message: str | None
    processing_started_at: datetime | None
    processing_finished_at: datetime | None
    # Filled by the route: how many pages were read by each method, and how many tables were found.
    pages_by_method: dict[str, int] = {}
    table_count: int = 0


class UploadResponse(BaseModel):
    document: DocumentSummary
    duplicate: bool  # True when identical bytes were uploaded before; the existing document is returned


class PageContent(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: int
    page_number: int  # 1-based physical page, as shown by PDF viewers
    pdf_page_index: int  # 0-based physical index
    printed_page_label: str | None
    extraction_method: str
    ocr_confidence: float | None
    char_count: int
    text: str


class TableContent(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    pdf_page_index: int
    table_index: int
    n_rows: int
    n_cols: int
    rows: list[list[str | None]]
    bbox: list[float] | None
    extractor: str
