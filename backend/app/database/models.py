"""SQLAlchemy ORM models.

Raw extracted content (pages, tables) is kept separate from anything derived from it later
(financial metrics, ratios), so extraction can be re-run without losing provenance.
"""
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class ProcessingStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ExtractionMethod(StrEnum):
    TEXT = "text"  # machine-readable text layer (PyMuPDF)
    OCR = "ocr"  # rendered and run through Tesseract
    OCR_UNAVAILABLE = "ocr_unavailable"  # page needed OCR but Tesseract is not installed
    EMPTY = "empty"  # genuinely blank page


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    original_filename: Mapped[str] = mapped_column(String(512))
    storage_path: Mapped[str] = mapped_column(String(1024))
    checksum_sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger)
    page_count: Mapped[int | None] = mapped_column(Integer)
    document_type: Mapped[str | None] = mapped_column(String(32))  # RHP / DRHP, set by user or classifier later
    pdf_metadata: Mapped[dict | None] = mapped_column(JSONB)

    processing_status: Mapped[str] = mapped_column(String(16), default=ProcessingStatus.PENDING, index=True)
    pages_processed: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    processing_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    processing_finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    pages: Mapped[list["DocumentPage"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", order_by="DocumentPage.pdf_page_index"
    )
    tables: Mapped[list["DocumentTable"]] = relationship(back_populates="document", cascade="all, delete-orphan")


class DocumentPage(Base):
    __tablename__ = "document_pages"
    __table_args__ = (UniqueConstraint("document_id", "pdf_page_index"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    # 0-based physical index in the PDF file. Always present and unambiguous.
    pdf_page_index: Mapped[int] = mapped_column(Integer)
    # The page number printed on the page (e.g. "214"), which differs from the physical index
    # because of cover pages and roman-numeral front matter. None if it could not be detected.
    printed_page_label: Mapped[str | None] = mapped_column(String(32))
    text: Mapped[str] = mapped_column(Text, default="")
    char_count: Mapped[int] = mapped_column(Integer, default=0)
    extraction_method: Mapped[str] = mapped_column(String(16))
    ocr_confidence: Mapped[float | None] = mapped_column(Float)  # mean Tesseract word confidence, 0-100

    document: Mapped[Document] = relationship(back_populates="pages")


class DocumentTable(Base):
    __tablename__ = "document_tables"
    __table_args__ = (UniqueConstraint("document_id", "pdf_page_index", "table_index"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    pdf_page_index: Mapped[int] = mapped_column(Integer)
    table_index: Mapped[int] = mapped_column(Integer)  # order of the table on its page
    n_rows: Mapped[int] = mapped_column(Integer)
    n_cols: Mapped[int] = mapped_column(Integer)
    rows: Mapped[list] = mapped_column(JSONB)  # list of rows, each a list of cell strings (None for empty)
    bbox: Mapped[list | None] = mapped_column(JSONB)  # [x0, y0, x1, y1] in PDF points
    extractor: Mapped[str] = mapped_column(String(32))  # e.g. "pymupdf.find_tables"

    document: Mapped[Document] = relationship(back_populates="tables")


class VerificationStatus(StrEnum):
    UNCHECKED = "unchecked"  # extracted, but no check covers it
    CHECKS_PASSED = "checks_passed"  # consistent with the rest of the statements; still not human-verified
    CHECK_FAILED = "check_failed"  # contradicts another printed figure; needs a person to look
    VERIFIED = "verified"  # confirmed by a person against the page. Never set automatically.


class FinancialStatement(Base):
    """One reporting period of one printed statement."""

    __tablename__ = "financial_statements"
    __table_args__ = (
        UniqueConstraint("document_id", "statement_type", "source_kind", "consolidation_type", "period_label"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    statement_type: Mapped[str] = mapped_column(String(32))  # balance_sheet | profit_and_loss | cash_flow
    source_kind: Mapped[str] = mapped_column(String(16))  # full | summary: the RHP prints each statement twice
    consolidation_type: Mapped[str] = mapped_column(String(16))  # consolidated | standalone | not_stated
    period_label: Mapped[str] = mapped_column(String(16))  # "FY2026", "3M FY2027"
    period_end: Mapped[date] = mapped_column(Date)
    period_months: Mapped[int] = mapped_column(Integer)  # 12 = full year; never compare with interim periods
    source_page_index: Mapped[int] = mapped_column(Integer)
    extraction_method: Mapped[str] = mapped_column(String(32))

    metrics: Mapped[list["FinancialMetric"]] = relationship(
        back_populates="statement", cascade="all, delete-orphan", order_by="FinancialMetric.id"
    )


class FinancialMetric(Base):
    __tablename__ = "financial_metrics"
    __table_args__ = (UniqueConstraint("statement_id", "metric_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    statement_id: Mapped[int] = mapped_column(ForeignKey("financial_statements.id", ondelete="CASCADE"), index=True)
    metric_name: Mapped[str] = mapped_column(String(64), index=True)
    source_label: Mapped[str] = mapped_column(Text)  # row label as printed; empty for unlabelled subtotals
    raw_text: Mapped[str] = mapped_column(String(64))  # the amount exactly as printed, e.g. "(616.82)"
    original_value: Mapped[Decimal] = mapped_column(Numeric(24, 6))
    original_unit: Mapped[str | None] = mapped_column(String(16))  # None if the page does not state one
    normalized_value: Mapped[Decimal | None] = mapped_column(Numeric(24, 8))
    normalized_unit: Mapped[str | None] = mapped_column(String(16))
    source_page_index: Mapped[int] = mapped_column(Integer)
    verification_status: Mapped[str] = mapped_column(String(16), default=VerificationStatus.UNCHECKED)

    statement: Mapped[FinancialStatement] = relationship(back_populates="metrics")


class FinancialCheck(Base):
    """Result of one arithmetic or cross-statement check, kept so a failure can be explained."""

    __tablename__ = "financial_checks"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text)
    source_kind: Mapped[str] = mapped_column(String(16))
    consolidation_type: Mapped[str] = mapped_column(String(16))
    period_label: Mapped[str] = mapped_column(String(16))
    passed: Mapped[bool] = mapped_column(Boolean)
    expected: Mapped[Decimal] = mapped_column(Numeric(24, 6))  # in the unit printed on the page
    actual: Mapped[Decimal] = mapped_column(Numeric(24, 6))
    metric_names: Mapped[list] = mapped_column(JSONB)


class OfferDetails(Base):
    """Size of the IPO as printed on the cover. Amounts are None where the RHP prints "[●]" (price not fixed yet)."""

    __tablename__ = "offer_details"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), unique=True, index=True)
    has_fresh_issue: Mapped[bool] = mapped_column(Boolean)  # new shares: the company receives the money
    fresh_shares: Mapped[int | None] = mapped_column(BigInteger)
    fresh_amount: Mapped[Decimal | None] = mapped_column(Numeric(24, 6))
    fresh_unit: Mapped[str | None] = mapped_column(String(16))
    fresh_crore: Mapped[Decimal | None] = mapped_column(Numeric(24, 8))
    has_offer_for_sale: Mapped[bool] = mapped_column(Boolean)  # existing shareholders sell and receive the money
    sale_shares: Mapped[int | None] = mapped_column(BigInteger)
    sale_amount: Mapped[Decimal | None] = mapped_column(Numeric(24, 6))
    sale_unit: Mapped[str | None] = mapped_column(String(16))
    sale_crore: Mapped[Decimal | None] = mapped_column(Numeric(24, 8))
    source_page_index: Mapped[int] = mapped_column(Integer)

    uses: Mapped[list["OfferUse"]] = relationship(
        back_populates="offer", cascade="all, delete-orphan", order_by="OfferUse.position"
    )


class RiskFactor(Base):
    """One numbered risk from the "Risk Factors" section, with the category the risk classifier gave it."""

    __tablename__ = "risk_factors"
    __table_args__ = (UniqueConstraint("document_id", "number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    number: Mapped[int] = mapped_column(Integer)  # as printed: "14." -> 14
    heading: Mapped[str] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)  # heading plus first paragraph: what the classifier reads
    source_page_index: Mapped[int] = mapped_column(Integer)
    # None when no classifier was available. "general" = about the shares, the offer or a general disclaimer.
    category: Mapped[str | None] = mapped_column(String(32))
    confidence: Mapped[float | None] = mapped_column(Float)  # the model's probability for that category, 0-1
    classifier: Mapped[str | None] = mapped_column(String(128))  # which model, e.g. "distilbert-base-uncased 2027-01-02"


class OfferUse(Base):
    """One planned use of the fresh issue money, from "Objects of the Offer"."""

    __tablename__ = "offer_uses"

    id: Mapped[int] = mapped_column(primary_key=True)
    offer_id: Mapped[int] = mapped_column(ForeignKey("offer_details.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    description: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(32))  # see app/offer/proceeds.py
    raw_text: Mapped[str] = mapped_column(String(64))  # as printed, e.g. "25,125.00(1)" or "[●]"
    original_value: Mapped[Decimal | None] = mapped_column(Numeric(24, 6))
    original_unit: Mapped[str | None] = mapped_column(String(16))
    normalized_crore: Mapped[Decimal | None] = mapped_column(Numeric(24, 8))
    source_page_index: Mapped[int] = mapped_column(Integer)

    offer: Mapped[OfferDetails] = relationship(back_populates="uses")
