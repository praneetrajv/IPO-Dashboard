"""SQLAlchemy ORM models.

Raw extracted content (pages, tables) is kept separate from anything derived from it later
(financial metrics, ratios), so extraction can be re-run without losing provenance.
"""
from datetime import datetime
from enum import StrEnum

from sqlalchemy import BigInteger, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, func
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
