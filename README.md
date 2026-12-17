# IPO Intelligence

AI-powered research platform for Indian IPOs. It processes RHP/DRHP prospectuses, extracts and validates
financial statements, computes ratios deterministically, flags risks and anomalies with custom-trained ML
models, and answers questions about the prospectus through a hybrid RAG pipeline with page-level citations.

Full specification and roadmap: [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md)

## Stack

FastAPI · SQLAlchemy · PostgreSQL 17 + pgvector · PyTorch · React + TypeScript (Vite, Tailwind, TanStack Query) · Docker

## Quick start (Windows, PowerShell)

Prerequisites: Python 3.12, Node 22, Docker Desktop.

```powershell
Copy-Item .env.example .env
docker compose up -d db

cd backend
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\alembic upgrade head
.venv\Scripts\python -m uvicorn app.main:app --reload
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The status page should show the API, PostgreSQL and pgvector as green.
API docs are at http://localhost:8000/docs.

For OCR of scanned pages, install Tesseract (`winget install UB-Mannheim.TesseractOCR`). It is detected
automatically at its default install path, or you can set `TESSERACT_CMD` in `.env`.

### Try ingestion

```powershell
curl.exe -F "file=@documents\raw\your_rhp.pdf" -F document_type=RHP http://localhost:8000/api/v1/documents/upload
curl.exe http://localhost:8000/api/v1/documents/1/status
curl.exe "http://localhost:8000/api/v1/documents/1/pages/214?by=printed"
curl.exe "http://localhost:8000/api/v1/documents/1/tables?page_number=220"
curl.exe http://localhost:8000/api/v1/documents/1/financials
curl.exe "http://localhost:8000/api/v1/documents/1/financials/checks?failed_only=true"
curl.exe "http://localhost:8000/api/v1/documents/1/financials/ratios?metric=return_on_equity"
curl.exe http://localhost:8000/api/v1/documents/1/financials/analysis
```

## Progress

| Sprint | Scope | Status |
|---|---|---|
| 0 | Environment and project setup | ✅ |
| 1 | PDF ingestion | ✅ |
| 2 | Financial extraction | ✅ |
| 3 | Financial analysis | ✅ |
| 4 | Custom ML models | ⏳ next |
| 5 | RAG system | |
| 6 | Local AI and API fallback | |
| 7 | Research generation | |
| 8 | Competitor and valuation analysis | |
| 9 | Subscription and market data | |
| 10 | Frontend dashboard | |
| 11 | Automation and deployment | |
