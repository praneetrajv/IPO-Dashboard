# IPO Intelligence: notes for AI coding assistants

The full specification is in [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md). Read the sections relevant to the current task
before changing code. Section 23 lists the development rules, and they apply to every change.

## Who builds what (learning project)

The owner is building this project to **learn the ML/AI parts** and to put it on their resume.

- **Infrastructure, backend, ingestion, financial engine, frontend**: the assistant can implement these, explaining
  key decisions as it goes.
- **Custom ML models** (risk classifier, anomaly detector, embedding fine-tuning, any training code under
  `ml_training/` or `backend/app/ml/`): **the owner writes the model code.** The assistant teaches the concepts,
  proposes the plan and the file layout, writes scaffolding with `TODO` markers, data loaders or test harnesses when
  asked, reviews the owner's code and explains bugs. It does not write the model architecture, training loop or
  evaluation logic unless the owner explicitly asks for it.
- **RAG and LLM orchestration**: built together. The owner writes the core pieces, and the assistant explains
  them and fills in the plumbing.

## Current status

- [x] Sprint 0: environment and project setup
- [x] Sprint 1: PDF ingestion. Validated on the BLS Polymers RHP (538 pages, all with a text layer). The OCR path
  is untested on real scans until Tesseract is installed.
- [ ] Sprint 2: financial extraction (next). The restated statements in that RHP are **borderless**
  (for example the P&L on printed page 328, in INR lacs), so `find_tables` misses them. Parse them from word positions
  (`page.get_text("words")`) instead.

Update this checklist when a sprint's deliverable works.

## Running locally (Windows)

- Database: `docker compose up -d db`. This runs PostgreSQL 17 + pgvector on **host port 5433**, because a local
  PostgreSQL 15 already uses 5432.
- Backend: `cd backend; .venv\Scripts\activate; uvicorn app.main:app --reload` → http://localhost:8000/docs
- Frontend: `cd frontend; npm run dev` → http://localhost:5173 (proxies `/api` to the backend)
- Tests: `cd backend; .venv\Scripts\python -m pytest`. They use a separate `ipo_intelligence_test` database
  that is created automatically.
- Migrations: change `app/database/models.py`, then
  `.venv\Scripts\alembic revision --autogenerate -m "..."`, review the file it generates, and run
  `.venv\Scripts\alembic upgrade head`.

## Ingestion pipeline (Sprint 1)

`POST /api/v1/documents/upload` streams the file to `documents/raw/<sha256>.pdf` and returns 202. A background task
then runs `ingestion/document_processor.process_document`. For each page it reads the text layer (PyMuPDF). If the
page has fewer than `OCR_MIN_CHARS` characters and contains images, it runs Tesseract OCR. It detects the printed
page label and extracts ruled tables (`page.find_tables`). Two page numbers are stored for every page:
`pdf_page_index` (physical, 0-based) and `printed_page_label` (the number printed on the page).

## Conventions

- Configuration comes from the repo-root `.env` (template: `.env.example`) through `backend/app/config.py`.
- API routes live under `/api/v1`, with one router module per area in `backend/app/api/v1/`.
- Never commit `.env`, documents in `documents/`, datasets, or model weights.
