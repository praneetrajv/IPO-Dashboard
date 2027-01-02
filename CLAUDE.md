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
- [x] Sprint 2: financial statement extraction. Tested on five RHPs (BLS Polymers, Jio, Carlsberg India, OYO/Oravel,
  Lenskart). The only failed checks are mistakes printed in the BLS and Lenskart summaries. Not built yet: human
  verification of values, and the LLM fallback for pages that cannot be parsed.
- [x] IPO money: offer size and planned uses, shown in the dashboard ("Where the IPO money goes"). Tested on the same
  five RHPs. Not built yet: price band, lot size, selling shareholders by name.
- [x] IPO checklist: the owner's evaluation framework applied to each RHP, shown in the dashboard. Tested on the same
  five RHPs. Not built yet: reading peer multiples, customer shares, contingent liabilities and past share prices.
- [x] Sprint 3: financial analysis. PAT margin, PAT growth, ROE and current ratio match the auditor-certified KPIs in
  the BLS RHP (printed p. 143). Not built, because the inputs are not extracted yet: P/E, P/B, EV/EBITDA (issue
  price), payable days (trade payables), promoter shareholding changes.
- [ ] Sprint 4: custom ML models (owner writes them). **Next.** Risk classifier: 973 labelled risks from 15 RHPs. 850
  of them are from ten RHPs added on 2026-12-31 and labelled by Claude; the owner accepted them without reviewing
  each row (counts, rules and the results table in `ml_training/datasets/README.md`). Macro F1, leaving one company
  out: the owner's TF-IDF baseline (`baseline.py`) 0.83; Claude's BiLSTM with GloVe (`neural.py`) 0.72;
  Claude's fine-tuned DistilBERT (`transformer.py`, written at the owner's request) **0.84**, FinBERT 0.84
  (much better on `customer`, worse on `supply_chain`). `transformer.py` saves each finished round in
  `ml_training/models/results/`, so a stopped run resumes. Models and word
  vectors are downloaded into the git-ignored `ml_training/models/` and `ml_training/vectors/`. FinBERT is licensed
  CC BY-NC-SA (non-commercial), so it is used for comparison only; DistilBERT (Apache 2.0) is the default.
  The risk types are shown in the dashboard ("Risk factors by type").
  `ml_training/tests` checks each part. Still needed before quoting scores: a test company whose labels a person
  has checked. Averaging the baseline's and DistilBERT's probabilities (`ensemble.py`) gives 0.844, within the noise.
  Anomaly detector (`ml_training/anomaly_detector/`, written by Claude at the owner's request): robust z-scores,
  Isolation Forest and a PyTorch autoencoder on 22 company-years from 11 RHPs. It mostly finds unusually *good*
  companies and misses planted warning signs, so it is not connected to the dashboard; its README says why and what
  to try next. Labelling tool for the owner's own test set: `ml_training/scripts/label_test_set.py`.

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
- ML packages and tests (run from the repo root): `backend\.venv\Scripts\python -m pip install -r ml_training\requirements.txt`,
  `backend\.venv\Scripts\python -m pytest ml_training -rs`. PyTorch is installed separately (see `ml_training\requirements.txt`).

## Ingestion pipeline (Sprint 1)

`POST /api/v1/documents/upload` streams the file to `documents/raw/<sha256>.pdf` and returns 202. A background task
then runs `ingestion/document_processor.process_document`. For each page it reads the text layer (PyMuPDF). If the
page has fewer than `OCR_MIN_CHARS` characters and contains images, it runs Tesseract OCR. It detects the printed
page label and extracts ruled tables (`page.find_tables`). Two page numbers are stored for every page:
`pdf_page_index` (physical, 0-based) and `printed_page_label` (the number printed on the page).

## Financial extraction (Sprint 2)

`financial/extractor.extract_financials` runs at the end of document processing, or alone through
`POST /api/v1/documents/{id}/financials/extract`.

- `statement_parser.py` rebuilds borderless tables from word positions (amounts in a column share a right edge).
- `metrics.py` maps row labels to metric names, using the section for repeated labels such as "Borrowings".
- `normalizer.py` parses amounts as `Decimal` and converts to INR crore. The printed text and unit are kept.
- `validator.py` checks subtotals and cross-statement identities. `checks_passed` is not `verified`: only a person
  may set `verified`.

Rules that later code must respect:

- Never guess a period. If the header above a column cannot be read, the column is dropped; if no column ends in March,
  the statement is dropped. A quarter labelled as a full year is the worst error this code can make.
- `tax_expense` is stored with a cost as positive. Carlsberg prints tax as a negative deduction: `original_value` keeps
  the printed sign, `normalized_value` does not. A negative normalized tax is a real credit (OYO).
- Check `period_months` before comparing periods. RHPs often include an interim period ("3M FY2027"), which must
  never be compared with a full year.
- Use `source_kind = "full"`. The `summary` copies exist for cross-checking and can contain errors: in the BLS RHP
  the summary balance sheet (p. 84) includes current tax inside provisions as well as on its own line.

## Financial analysis (Sprint 3)

`GET /documents/{id}/financials/ratios` and `/analysis`. Nothing is stored: results are computed on request from
`financial_metrics`, so they cannot go stale when a metric is re-extracted or corrected. This replaces the
`financial_ratios` table in spec section 14.1.

- `figures.py` loads the full statements of one consolidation type and merges them into one record per period.
- `calculator.py` holds the ratio definitions as pure functions. A ratio that cannot be computed has `value: null`
  and a `reason`; never replace it with 0. Read the module docstring for how EBITDA, debt, ROE and ROCE are defined.
- `trend_analyzer.py` builds full-year trends and rule-based observations. Its thresholds are judgement calls, listed
  at the top of the file. Observations are descriptive: anomaly scoring and severity belong to the owner's model.
- Company-printed KPIs often use other definitions. BLS counts lease liabilities as debt, adds back only the
  interest part of finance costs in EBITDA, and divides ROCE by closing (not average) capital.

## Where the IPO money goes

`GET /documents/{id}/offer?issue_price=` and `POST /documents/{id}/offer/extract` (for documents processed before this
existed). Code in `app/offer/`.

- `parser.py` reads the cover page table (fresh issue, offer for sale) and the table of uses in "Objects of the Offer".
- `proceeds.py` sorts uses into categories by keyword and works out the split. Pure functions, computed on request.
- RHPs are filed before the price is fixed, so many amounts are printed as "[●]". They stay null with a reason. A price
  only ever comes from the user; it is not stored, and every amount that depends on it has `source: "calculated"`.
- Fresh issue money goes to the company. Offer for sale money goes to the selling shareholders. The page states this as
  a fact and does not rate it.

## Risk factors by type

`GET /documents/{id}/risks` and `POST /documents/{id}/risks/extract`. Code in `app/risks/`.

- `parser.py` finds the numbered risks (bold "14. ..." headings) and keeps the heading plus the first paragraph. The
  dataset script `ml_training/scripts/extract_risk_factors.py` imports it, so the app reads risks exactly as the
  training data was built. Check both if you change it: all 1,276 dataset texts must still come out identical.
- `classifier.py` loads the DistilBERT saved by `transformer.py --save` (`RISK_MODEL_DIR`, git-ignored) on first use.
  Without the folder or PyTorch, risks are stored without a category and the API says why; nothing else breaks.
- The saved model has a tenth class, `general` (about the shares, the offer or a disclaimer), so it does not force
  those risks into a business category. The dashboard shows them apart.
- Categories come from a model and can be wrong: the dashboard says so and never turns counts into a score.

## IPO checklist

`GET /documents/{id}/checklist?issue_price=`. Code in `app/evaluation/`; rules and their sources in
[docs/EVALUATION_FRAMEWORK.md](docs/EVALUATION_FRAMEWORK.md).

- `checklist.py` holds the rules as pure functions, with the thresholds at the top. `facts.py` collects the inputs.
- No overall score and no advice to apply or not. A missing fact is `not_available` or `needs_price`, never a pass.
- Checks the code cannot make are `check_yourself`, with the page to open.

## Conventions

- Configuration comes from the repo-root `.env` (template: `.env.example`) through `backend/app/config.py`.
- API routes live under `/api/v1`, with one router module per area in `backend/app/api/v1/`.
- Never commit `.env`, documents in `documents/`, datasets, or model weights.
