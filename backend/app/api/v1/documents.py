"""Document upload and retrieval endpoints."""
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.models import Document, DocumentPage, DocumentTable, ProcessingStatus
from app.database.schemas import (
    DocumentDetail,
    DocumentStatus,
    DocumentSummary,
    PageContent,
    TableContent,
    UploadResponse,
)
from app.database.session import get_db
from app.ingestion.document_processor import process_document
from app.ingestion.pdf_parser import InvalidPDF, inspect_pdf
from app.ingestion.storage import UploadRejected, save_pdf_stream

router = APIRouter(prefix="/documents", tags=["documents"])

DocumentType = Literal["RHP", "DRHP", "PROSPECTUS", "OTHER"]


def _get_document_or_404(db: Session, document_id: int) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return document


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="RHP / DRHP PDF"),
    document_type: DocumentType | None = Form(None),
    db: Session = Depends(get_db),
):
    """Store a PDF and start processing it in the background. Poll /status for progress."""
    settings = get_settings()
    try:
        stored = save_pdf_stream(file.file, settings.documents_dir, settings.max_upload_mb * 1024 * 1024)
    except UploadRejected as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    existing = db.scalar(select(Document).where(Document.checksum_sha256 == stored.sha256))
    if existing is not None:
        body = UploadResponse(document=DocumentSummary.model_validate(existing), duplicate=True)
        return JSONResponse(body.model_dump(mode="json"), status_code=status.HTTP_200_OK)

    try:
        info = inspect_pdf(stored.path)
    except InvalidPDF as exc:
        stored.path.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    document = Document(
        original_filename=file.filename or "upload.pdf",
        storage_path=str(stored.path),
        checksum_sha256=stored.sha256,
        file_size_bytes=stored.size_bytes,
        page_count=info.page_count,
        pdf_metadata=info.metadata,
        document_type=document_type,
        processing_status=ProcessingStatus.PENDING,
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    background_tasks.add_task(process_document, document.id)
    return UploadResponse(document=DocumentSummary.model_validate(document), duplicate=False)


@router.get("", response_model=list[DocumentSummary])
def list_documents(db: Session = Depends(get_db)):
    return db.scalars(select(Document).order_by(Document.created_at.desc())).all()


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(document_id: int, db: Session = Depends(get_db)):
    document = _get_document_or_404(db, document_id)
    by_method = db.execute(
        select(DocumentPage.extraction_method, func.count())
        .where(DocumentPage.document_id == document_id)
        .group_by(DocumentPage.extraction_method)
    ).all()
    table_count = db.scalar(select(func.count()).where(DocumentTable.document_id == document_id))
    detail = DocumentDetail.model_validate(document)
    detail.pages_by_method = {method: count for method, count in by_method}
    detail.table_count = table_count or 0
    return detail


@router.get("/{document_id}/status", response_model=DocumentStatus)
def get_document_status(document_id: int, db: Session = Depends(get_db)):
    return _get_document_or_404(db, document_id)


@router.get("/{document_id}/pages/{page_number}", response_model=PageContent)
def get_page(
    document_id: int,
    page_number: str,
    by: Literal["physical", "printed"] = Query(
        "physical", description="physical: 1-based page in the PDF file. printed: the number printed on the page."
    ),
    db: Session = Depends(get_db),
):
    _get_document_or_404(db, document_id)
    query = select(DocumentPage).where(DocumentPage.document_id == document_id)
    if by == "physical":
        if not page_number.isdigit() or int(page_number) < 1:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Physical page number must be a positive integer")
        query = query.where(DocumentPage.pdf_page_index == int(page_number) - 1)
    else:
        # Printed labels can repeat (e.g. roman-numeral front matter vs. body); return the first match.
        query = query.where(DocumentPage.printed_page_label == page_number).order_by(DocumentPage.pdf_page_index)

    page = db.scalars(query.limit(1)).first()
    if page is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Page not found (or not processed yet)")
    return PageContent(
        document_id=document_id,
        page_number=page.pdf_page_index + 1,
        pdf_page_index=page.pdf_page_index,
        printed_page_label=page.printed_page_label,
        extraction_method=page.extraction_method,
        ocr_confidence=page.ocr_confidence,
        char_count=page.char_count,
        text=page.text,
    )


@router.get("/{document_id}/tables", response_model=list[TableContent])
def list_tables(
    document_id: int,
    page_number: int | None = Query(None, ge=1, description="Only tables on this 1-based physical page"),
    db: Session = Depends(get_db),
):
    _get_document_or_404(db, document_id)
    query = select(DocumentTable).where(DocumentTable.document_id == document_id)
    if page_number is not None:
        query = query.where(DocumentTable.pdf_page_index == page_number - 1)
    return db.scalars(query.order_by(DocumentTable.pdf_page_index, DocumentTable.table_index)).all()


@router.post("/{document_id}/reprocess", response_model=DocumentStatus, status_code=status.HTTP_202_ACCEPTED)
def reprocess_document(document_id: int, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    document = _get_document_or_404(db, document_id)
    if document.processing_status == ProcessingStatus.PROCESSING:
        raise HTTPException(status.HTTP_409_CONFLICT, "Document is already being processed")
    document.processing_status = ProcessingStatus.PENDING
    db.commit()
    background_tasks.add_task(process_document, document.id)
    return document
