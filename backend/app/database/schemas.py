"""Pydantic schemas for API responses."""
from datetime import date, datetime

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


class MetricOut(BaseModel):
    metric: str
    original_value: float
    original_unit: str | None
    normalized_value: float | None
    normalized_unit: str | None
    raw_text: str
    source_label: str
    page_number: int  # 1-based physical page
    printed_page_label: str | None
    verification_status: str


class StatementOut(BaseModel):
    statement_type: str
    source_kind: str
    consolidation_type: str
    period_label: str
    period_end: date
    period_months: int
    metrics: list[MetricOut]


class CheckOut(BaseModel):
    name: str
    description: str
    source_kind: str
    consolidation_type: str
    period_label: str
    passed: bool
    expected: float
    actual: float
    difference: float
    metric_names: list[str]


class ExtractionSummary(BaseModel):
    document_id: int
    statements: int
    metrics: int
    checks_run: int
    checks_failed: int
    missing_metrics: dict[str, list[str]]  # "full balance_sheet" -> expected metrics that were not found


class RatioInputOut(BaseModel):
    metric: str
    period_label: str
    value: float  # INR crore
    page_number: int | None  # 1-based physical page
    printed_page_label: str | None
    verification_status: str


class RatioOut(BaseModel):
    metric: str
    category: str
    period_label: str
    period_months: int
    value: float | None
    unit: str
    reason: str | None  # why value is null
    note: str | None
    formula: str
    has_failed_input: bool  # an input contradicts another printed figure, so check it before relying on this ratio
    inputs: list[RatioInputOut]


class TrendPointOut(BaseModel):
    period_label: str
    value: float


class TrendOut(BaseModel):
    metric: str
    unit: str
    direction: str
    change: float
    cagr: float | None  # percent a year
    points: list[TrendPointOut]


class ObservationOut(BaseModel):
    rule: str
    signal: str
    text: str
    period_labels: list[str]
    metrics: list[str]


class AnalysisOut(BaseModel):
    document_id: int
    consolidation_type: str | None  # None when the document has no extracted statements
    periods: list[str]  # newest first
    trends: list[TrendOut]
    observations: list[ObservationOut]


class ProceedsSliceOut(BaseModel):
    category: str
    description: str
    amount_crore: float | None
    percent: float | None  # of the whole offer
    source: str  # printed | calculated | not_stated
    page_number: int  # 1-based physical page
    printed_page_label: str | None


class OfferOut(BaseModel):
    document_id: int
    fresh_shares: int | None
    sale_shares: int | None
    has_fresh_issue: bool
    has_offer_for_sale: bool
    fresh_crore: float | None
    sale_crore: float | None
    total_crore: float | None
    issue_price: float | None  # the price sent by the caller, never read from the RHP
    needs_price: bool  # an issue price would fill in the missing amounts
    reason: str | None  # why the total is null
    slices: list[ProceedsSliceOut]


class ChecklistItemOut(BaseModel):
    name: str
    section: str
    title: str
    status: str  # meets | watch | outside | needs_price | not_available | check_yourself
    finding: str
    rule: str
    page_number: int | None
    printed_page_label: str | None


class RiskOut(BaseModel):
    number: int
    heading: str
    text: str
    page_number: int  # 1-based physical page
    printed_page_label: str | None
    confidence: float | None  # the classifier's probability for the category, 0-1


class RiskCategoryOut(BaseModel):
    category: str  # a risk type, or "general" (about the shares, the offer or a general disclaimer)
    count: int
    risks: list[RiskOut]


class RiskFactorsOut(BaseModel):
    document_id: int
    total: int
    classified: bool  # False: risks are listed without categories, see reason
    classifier: str | None  # the model that gave the categories
    reason: str | None
    categories: list[RiskCategoryOut]  # business categories by count, then "general"; empty when not classified
    unclassified: list[RiskOut]
