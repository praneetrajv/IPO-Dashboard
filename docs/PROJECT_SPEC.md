# IPO Intelligence
## AI-Powered IPO Research, Financial Analysis & Document Intelligence Platform

**Project Type:** Full-stack software engineering + machine learning + AI  
**Target Market:** Indian IPOs (NSE, BSE, SEBI)  
**Primary Objective:** Build an intelligent platform that automatically processes IPO prospectuses, extracts financial information, evaluates company performance, identifies potential risks, compares valuations and provides evidence-backed research using a combination of custom-built ML models, pretrained local models and external AI APIs.

---

# 1. Project Overview

## 1.1 Problem Statement

When evaluating an Initial Public Offering (IPO), investors need to examine a large amount of information before making an investment decision.

This information is scattered across multiple sources:

- Red Herring Prospectus (RHP) and Draft Red Herring Prospectus (DRHP).
- Company financial statements.
- NSE and BSE IPO announcements.
- SEBI filings.
- Subscription statistics.
- Industry and competitor information.
- Grey Market Premium (GMP) estimates.
- Company announcements and other publicly available information.

An RHP can contain hundreds of pages of financial statements, business information, management discussion, risk factors and legal disclosures.

Manually reading and comparing all this information is time-consuming.

Existing IPO dashboards simplify the information for investors, but there is an opportunity to build a platform that goes further by independently processing documents, verifying financial information, identifying financial patterns and providing interactive AI-assisted research.

## 1.2 Proposed Solution

IPO Intelligence will be an end-to-end automated IPO research platform.

The system will:

1. Discover upcoming and recently filed Indian IPOs.
2. Retrieve relevant IPO documents from official sources.
3. Extract text, tables and financial statements from RHP PDFs.
4. Convert extracted information into structured financial data.
5. Calculate financial ratios and historical performance metrics.
6. Train custom ML models to identify financial anomalies and classify IPO risks.
7. Use RAG to make IPO documents searchable and conversational.
8. Use local LLMs for general financial explanations and research.
9. Use external LLM APIs as a fallback for tasks where local models are insufficient.
10. Compare IPO companies against listed competitors.
11. Generate evidence-backed IPO research reports.
12. Present everything through an interactive web dashboard.

The system should minimize manual intervention while maintaining data accuracy, source traceability and transparency.

## 1.3 Core Design Philosophy

The application will follow a hybrid intelligence architecture.

| Requirement | Implementation |
|---|---|
| Exact financial calculations | Custom Python logic |
| Financial data extraction | PDF parsing + table extraction + validation |
| Financial anomaly detection | Custom ML models |
| IPO risk classification | Custom-trained ML model |
| Document embeddings | Pretrained local embedding model |
| Specialized embeddings | Optional fine-tuning |
| Document retrieval | Custom hybrid RAG |
| General-purpose explanations | Local LLM |
| Complex reasoning | External LLM API fallback |
| Data storage | PostgreSQL + pgvector |
| Market data | Official sources and permitted data providers |

**Important:** The system must never depend entirely on an LLM for financial calculations or critical numerical information. All numerical values should be extracted, normalized, validated and calculated through deterministic processes wherever possible.

---

# 2. System Requirements

## 2.1 Development Environment

Target development environment:

- Operating System: Windows 11.
- RAM: 16 GB.
- GPU: NVIDIA RTX 3050, 6 GB VRAM.
- Programming Language: Python.
- Frontend: React + TypeScript.
- Backend: FastAPI.
- ML Framework: PyTorch.
- Database: PostgreSQL with pgvector.
- Containerization: Docker.

## 2.2 Hardware Constraints

The architecture must account for limited local GPU memory.

The application should not require a large language model to be loaded continuously.

Recommended strategy:

- Use smaller quantized local LLMs for inference.
- Keep custom ML models relatively small.
- Use CPU inference where GPU memory is needed elsewhere.
- Load models on demand.
- Avoid running multiple large models simultaneously.
- Use parameter-efficient fine-tuning rather than full model fine-tuning.
- Allow external API fallback for computationally expensive tasks.

Indicative model allocation:

| Component | Approach |
|---|---|
| Risk classifier | Small custom PyTorch model |
| Financial anomaly detector | Small custom PyTorch model |
| Embeddings | Small pretrained Sentence Transformer |
| Embedding fine-tuning | Optional, GPU-conscious training |
| Local LLM | Approximately 1B–3B quantized model initially |
| Larger reasoning model | External API fallback |
| OCR | CPU-based processing initially |

The actual feasible model sizes and inference speeds must be benchmarked on the target machine.

---

# 3. High-Level Architecture

The application is divided into the following major subsystems.

1. Data Acquisition Layer
2. Document Processing and Ingestion Layer
3. Financial Information Extraction Layer
4. Structured Financial Analysis Engine
5. Custom Machine Learning Layer
6. RAG and Document Intelligence Layer
7. AI Orchestration and Reasoning Layer
8. Competitor and Valuation Analysis Layer
9. Backend API Layer
10. Frontend Dashboard
11. Database and Storage Layer
12. Infrastructure, Monitoring and Automation Layer

Each subsystem should operate independently through well-defined interfaces.

---

# 4. Technology Stack

## 4.1 Backend

**Python + FastAPI**

Responsibilities:

- REST API development.
- Business logic.
- Document processing orchestration.
- Financial calculations.
- ML model integration.
- RAG orchestration.
- Authentication and authorization.
- Database interactions.
- Background task coordination.

Libraries:

- FastAPI
- Pydantic
- SQLAlchemy
- Alembic
- Uvicorn
- httpx

## 4.2 Frontend

**React + TypeScript**

Responsibilities:

- IPO listing dashboard.
- Company-specific IPO pages.
- Financial charts.
- Financial statement tables.
- Pros and cons display.
- Risk analysis visualization.
- Competitor comparison.
- AI research assistant.
- Source document navigation.

Libraries:

- React
- TypeScript
- Vite
- Tailwind CSS
- Recharts
- TanStack Query

## 4.3 Database

**PostgreSQL + pgvector**

PostgreSQL will store structured company and IPO information.

pgvector will store document embeddings.

Responsibilities:

- Company information.
- IPO issue information.
- Financial statements.
- Financial ratios.
- Risk factors.
- Competitor information.
- Subscription data.
- Document metadata.
- Document chunks.
- Embeddings.
- AI-generated research reports.
- Source and verification metadata.

## 4.4 PDF Processing

Libraries:

- PyMuPDF: PDF text extraction and page-level metadata.
- pdfplumber: Table extraction.
- Camelot or Tabula: Additional table extraction experiments.
- Tesseract OCR: Scanned document processing.
- OpenCV: Image preprocessing where necessary.

Do not assume every PDF contains machine-readable text. Implement OCR fallback.

## 4.5 Machine Learning

- PyTorch: Custom neural networks and training.
- scikit-learn: Baselines and classical ML algorithms.
- pandas: Financial data processing.
- NumPy: Numerical computation.
- Sentence Transformers: Embeddings.
- PEFT: Optional parameter-efficient LLM fine-tuning.

## 4.6 Local LLM Runtime

Preferred options:

- Ollama.
- llama.cpp.
- Hugging Face Transformers.

The application must communicate with local models through an abstraction layer so that the model provider can be changed without modifying the core application.

## 4.7 Infrastructure

- Docker.
- Docker Compose.
- Git.
- GitHub.
- Pytest.
- GitHub Actions.
- Structured application logging.

---

# 5. Detailed System Architecture

## 5.1 Data Acquisition Layer

### Objective

Automatically collect information about Indian IPOs from publicly available and permitted data sources.

### Sources

**SEBI**
- DRHP documents.
- RHP documents.
- Public issue filings.
- Company offer documents.

**NSE**
- IPO announcements.
- Issue details.
- Subscription statistics where available.
- Listing information.

**BSE**
- IPO announcements.
- Issue details.
- Subscription statistics where available.
- Listing information.

**MCA**
- Corporate information.
- Available company filings.

**Other sources**
- Official company websites.
- Exchange announcements.
- Permitted financial information providers.
- Industry and competitor information providers.

### Implementation

Create independent data collectors for each source.

Suggested structure:

```text
data_acquisition/
    sources/
        sebi.py
        nse.py
        bse.py
        mca.py
        company_website.py

    collectors/
        ipo_discovery.py
        document_discovery.py
        subscription_collector.py
        listing_collector.py

    validators/
        source_validator.py
        duplicate_detector.py

    scheduler.py
```

### IPO Discovery Workflow

1. Scheduled collector checks available public-issue sources.
2. Identify newly filed or updated IPO records.
3. Extract company name and relevant identifiers.
4. Identify associated offer documents.
5. Retrieve document URLs.
6. Download documents.
7. Calculate document checksums.
8. Check whether the document has already been processed.
9. Store metadata in the database.
10. Trigger document ingestion.

### Important Considerations

- Respect website terms of service.
- Respect rate limits.
- Do not bypass authentication or access restrictions.
- Prefer official APIs or permitted downloads.
- Maintain source URLs.
- Track publication and retrieval dates.
- Support multiple versions of the same prospectus.
- Do not assume that every IPO has an available final RHP.

### Initial Implementation

Start with manual PDF upload.

Automated discovery should be implemented only after document processing is reliable.

---

## 5.2 Document Processing and Ingestion Layer

### Objective

Convert an uploaded RHP PDF into structured, searchable information.

### Processing Pipeline

```text
PDF Upload
    |
    v
File Validation
    |
    v
PDF Metadata Extraction
    |
    v
Page-by-Page Text Extraction
    |
    v
Document Quality Assessment
    |
    +---- Text Available ----> PyMuPDF
    |
    +---- Scanned Pages -----> OCR
    |
    v
Table Extraction
    |
    v
Section Identification
    |
    v
Document Classification
    |
    v
Normalized Document Representation
    |
    +-------------------------+
    |                         |
    v                         v
Financial Extraction      RAG Ingestion
```

### Processing Steps

**Step 1: PDF validation**

- Verify file format.
- Verify file size.
- Check whether the PDF is readable.
- Calculate document checksum.
- Extract metadata.

**Step 2: Text extraction**

Extract:

- Page text.
- Page numbers.
- Text blocks.
- Headings.
- Tables where possible.

Preserve the original page numbering and also store the physical PDF page index.

These may differ because of cover pages and document numbering conventions.

**Step 3: OCR fallback**

If text extraction fails for a page:

1. Render the page as an image.
2. Apply image preprocessing if needed.
3. Run OCR.
4. Store extracted text.
5. Mark the extraction method.
6. Record OCR confidence where available.

**Step 4: Table extraction**

Identify financial tables and extract their contents.

Important information:

- Revenue from operations.
- Other income.
- Total expenses.
- Profit before tax.
- Profit after tax.
- Total assets.
- Total liabilities.
- Borrowings.
- Equity.
- Cash flows.
- Segment revenue.

Tables should retain:

- Original page number.
- Table title.
- Row labels.
- Column labels.
- Financial years.
- Units.
- Source document version.

**Step 5: Section identification**

Identify important RHP sections:

- Summary of the offer document.
- Business overview.
- Industry overview.
- Risk factors.
- Our strengths.
- Our strategies.
- Management discussion and analysis.
- Financial statements.
- Related-party transactions.
- Promoters and promoter group.
- Objects of the issue.
- Basis for issue price.
- Outstanding litigation.

Use a combination of heading detection, text rules and ML classification where needed.

**Step 6: Store normalized document**

Create a common internal representation of the document.

Example:

```json
{
  "document_id": "doc_001",
  "company": "Example Technologies",
  "document_type": "RHP",
  "version": 1,
  "pages": [
    {
      "page_number": 214,
      "pdf_page_index": 220,
      "section": "Financial Statements",
      "text": "..."
    }
  ]
}
```

The example values are illustrative.

---

# 6. Financial Information Extraction Engine

### Objective

Extract accurate financial information from the RHP and store it in a structured format.

This is a critical subsystem because every subsequent financial calculation depends on the quality of this information.

### Extraction Strategy

Use a layered approach.

**Layer 1: Deterministic extraction**

- Extract tables using PDF processing libraries.
- Identify known financial statement labels.
- Parse financial years.
- Normalize numeric values.
- Convert units.
- Identify consolidated versus standalone statements.

**Layer 2: ML-assisted identification**

Use text classification and layout information to identify financial statement tables and relevant rows.

**Layer 3: LLM-assisted fallback**

If a table cannot be reliably parsed:

1. Extract the relevant page.
2. Provide its text or table representation to a local LLM.
3. Request structured JSON output.
4. Validate the returned schema.
5. Compare values against the original page.
6. Flag uncertain results for manual verification.

An external API can be used if the local model cannot interpret a difficult table reliably.

### Financial Metrics to Extract

**Income Statement**

- Revenue from operations.
- Other income.
- Total income.
- Cost of materials consumed.
- Employee expenses.
- Finance costs.
- Depreciation.
- Total expenses.
- Profit before tax.
- Profit after tax.

**Balance Sheet**

- Total assets.
- Current assets.
- Non-current assets.
- Total liabilities.
- Borrowings.
- Equity.
- Reserves.
- Trade receivables.
- Inventories.
- Cash and cash equivalents.

**Cash Flow Statement**

- Cash flow from operating activities.
- Cash flow from investing activities.
- Cash flow from financing activities.
- Net change in cash.

**IPO Information**

- Fresh issue size.
- Offer for sale.
- Price band.
- Face value.
- Lot size.
- Shares offered.
- Promoter shareholding before and after issue.
- Objects of the issue.
- Utilization of proceeds.

### Data Normalization

All monetary values should be normalized into a common unit, preferably INR crore.

However, retain the original value and original unit.

For example:

```json
{
  "metric": "revenue_from_operations",
  "financial_year": "FY2025",
  "original_value": 8100000000,
  "original_unit": "INR",
  "normalized_value": 810,
  "normalized_unit": "INR_CRORE",
  "statement_type": "consolidated",
  "source_page": 214,
  "verified": false
}
```

Do not mix standalone and consolidated financial information.

Do not assume that the latest three financial years are always presented in identical formats.

### Validation

Implement:

- Schema validation.
- Unit validation.
- Missing-value detection.
- Duplicate-value detection.
- Arithmetic consistency checks.
- Cross-statement comparisons where appropriate.
- Consolidated versus standalone consistency checks.
- Source-page verification.

A value must not be marked verified simply because an LLM returned it.

Verification should be supported by source inspection and defined validation rules.

---

# 7. Financial Analysis Engine

### Objective

Calculate financial ratios and identify meaningful trends using deterministic Python code.

This subsystem must not depend on an LLM.

### Metrics

**Growth**

Revenue Growth:

```text
(Current Revenue - Previous Revenue)
------------------------------------- × 100
          Previous Revenue
```

Profit Growth:

```text
(Current PAT - Previous PAT)
----------------------------- × 100
          Previous PAT
```

**Profitability**

Net Profit Margin:

```text
PAT / Revenue × 100
```

EBITDA Margin:

```text
EBITDA / Revenue × 100
```

ROE:

```text
PAT / Average Shareholders' Equity × 100
```

ROCE:

```text
EBIT / Average Capital Employed × 100
```

**Leverage**

Debt-to-Equity:

```text
Total Borrowings / Shareholders' Equity
```

Interest Coverage:

```text
EBIT / Finance Costs
```

**Valuation**

EPS:

```text
PAT attributable to equity shareholders
-----------------------------------------
      Weighted Average Shares
```

P/E:

```text
IPO Price / Relevant EPS
```

P/B:

```text
Market Capitalization / Book Value of Equity
```

EV/EBITDA:

```text
Enterprise Value / EBITDA
```

Implement appropriate handling for negative values, zero denominators, missing periods and differing accounting definitions.

### Additional Analysis

- Revenue consistency.
- Profitability trends.
- Operating cash flow versus PAT.
- Borrowing trends.
- Working capital changes.
- Receivables growth.
- Inventory changes.
- Margin expansion or contraction.
- Promoter shareholding changes.

### Important

The engine should return both the result and the calculation metadata.

Example:

```json
{
  "metric": "net_profit_margin",
  "financial_year": "FY2025",
  "value": 8.89,
  "formula": "PAT / Revenue * 100",
  "inputs": {
    "pat": 72,
    "revenue": 810
  },
  "unit": "percentage"
}
```

---

# 8. Custom Machine Learning Models

This project should include actual model development and training, not just pretrained model integration.

The following models are planned.

## 8.1 IPO Risk Classification Model

**Objective:** Identify and categorize risk disclosures from RHP documents.

Example input:

"The company derives a substantial portion of its revenue from a limited number of customers."

Expected output:

```json
{
  "risk_category": "customer_concentration",
  "confidence": 0.94
}
```

The confidence value is illustrative.

### Categories

- Financial risk.
- Customer concentration risk.
- Operational risk.
- Legal and regulatory risk.
- Promoter-related risk.
- Industry risk.
- Competition risk.
- Technology risk.
- Supply chain risk.

### Model Development

**Stage 1: Dataset creation**

- Collect risk-factor paragraphs from public RHP documents.
- Divide text into individual risk statements.
- Create labeled examples.
- Maintain train, validation and test splits.
- Prevent duplicate or near-duplicate passages from leaking across splits.

**Stage 2: Baseline**

Implement:

- TF-IDF.
- Logistic Regression.
- Linear SVM.

**Stage 3: Custom neural network**

Implement a text classification neural network in PyTorch.

Possible architecture:

```text
Input Text
    |
    v
Tokenization
    |
    v
Trainable Embedding Layer
    |
    v
BiLSTM / CNN
    |
    v
Pooling
    |
    v
Fully Connected Layer
    |
    v
Softmax Classification
    |
    v
Risk Categories
```

**Stage 4: Evaluation**

Measure:

- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Per-class performance.

Pay special attention to rare risk categories and class imbalance.

Do not treat model confidence as proof that a risk exists.

## 8.2 Financial Anomaly Detection Model

**Objective:** Identify unusual financial patterns that may deserve further investigation.

Example:

- Revenue increasing significantly.
- Profit growth slowing.
- Operating cash flow becoming negative.
- Receivables growing faster than revenue.
- Borrowings increasing sharply.

### Model Development

Begin with statistical rules and Isolation Forest as baselines.

Then implement an autoencoder in PyTorch.

Architecture:

```text
Financial Feature Vector
          |
          v
       Encoder
          |
          v
   Latent Representation
          |
          v
       Decoder
          |
          v
 Reconstructed Features
          |
          v
 Reconstruction Error
          |
          v
 Anomaly Score
```

Possible features:

- Revenue growth.
- PAT growth.
- EBITDA margin.
- Net profit margin.
- Operating cash flow.
- Debt-to-equity.
- Receivables-to-revenue.
- Inventory growth.
- Interest coverage.

Train and evaluate the model carefully.

A model trained on a small collection of IPOs should not be presented as having learned reliable universal financial patterns.

Use synthetic data only for pipeline testing, not as proof of real-world predictive accuracy.

### Output

```json
{
  "company": "Example Technologies",
  "anomaly": "cash_flow_divergence",
  "severity": "high",
  "supporting_metrics": [
    "revenue_growth",
    "operating_cash_flow",
    "receivables_growth"
  ],
  "explanation_required": true
}
```

Severity must be based on documented thresholds or calibrated model outputs, not arbitrary LLM-generated labels.

## 8.3 Embedding Model

**Objective:** Improve semantic retrieval of IPO-specific financial information.

Initial implementation:

- Use a small pretrained Sentence Transformer locally.
- Generate embeddings for document chunks.
- Store vectors in pgvector.

Advanced implementation:

- Collect IPO-related query and passage pairs.
- Create positive and negative examples.
- Fine-tune the embedding model using contrastive learning.
- Evaluate retrieval using Recall@K, MRR and nDCG.
- Compare against the original pretrained model.

Fine-tuning is optional and should only be pursued if we have enough useful training data.

## 8.4 Optional Advanced Model: Financial Statement Quality Signals

After sufficient data becomes available, experiment with a model that evaluates patterns across multiple financial metrics.

This is an extension of anomaly detection, not a separate investment recommendation engine.

It could identify:

- Divergence between profit and operating cash flow.
- Unusually high receivables.
- Sudden margin changes.
- Increasing leverage.
- Inconsistent financial trends.

This model should be implemented only after the financial extraction and validation systems are reliable.

---

# 9. RAG and Document Intelligence Engine

### Objective

Allow users to ask questions about an IPO prospectus and receive answers grounded in the original document.

RAG is central to the document intelligence subsystem.

## 9.1 Ingestion Pipeline

```text
Processed RHP Document
        |
        v
Section Identification
        |
        v
Semantic Chunking
        |
        v
Metadata Attachment
        |
        v
Embedding Generation
        |
        v
Vector Storage
        |
        v
PostgreSQL + pgvector
```

### Chunking Strategy

Avoid arbitrary page-based chunking.

Prefer semantic chunks based on:

- Section headings.
- Paragraph boundaries.
- Risk factor boundaries.
- Table boundaries.
- Financial statement sections.

Each chunk should retain:

- Company ID.
- Document ID.
- Document version.
- Section name.
- PDF page number.
- Chunk index.
- Content type.
- Original text.
- Embedding model version.

Financial tables should also be indexed as structured records or table-aware textual representations.

## 9.2 Retrieval Pipeline

Use hybrid retrieval.

```text
User Question
     |
     v
Query Processing
     |
     +--------------------+
     |                    |
     v                    v
Vector Search        Keyword Search
     |                    |
     +--------------------+
              |
              v
       Result Fusion
              |
              v
         Reranking
              |
              v
       Context Selection
              |
              v
        LLM Generation
              |
              v
       Citation Validation
              |
              v
        Final Answer
```

### Retrieval Methods

**Vector search**

Use pgvector similarity search.

**Keyword search**

Use PostgreSQL full-text search initially.

**Result fusion**

Combine semantic and keyword results.

**Reranking**

Initially use simple ranking based on retrieval scores and metadata. Later experiment with a local cross-encoder reranker if hardware permits.

## 9.3 Structured Financial Retrieval

Not all questions should be sent through vector search.

Examples:

"What was the company's revenue in FY2025?"

"Calculate the company's debt-to-equity ratio."

These should query structured financial data.

The RAG assistant should be able to route questions between:

- Vector retrieval.
- Keyword retrieval.
- Financial database queries.
- Financial calculation tools.

## 9.4 Citation System

Every document-grounded answer should identify its sources.

Example:

"The company generated a significant portion of its revenue from a small number of customers, creating customer concentration risk."

Source:

```text
Document: Example Technologies RHP
Section: Risk Factors
Page: 87
```

Citations must reference the actual retrieved document chunks.

The LLM must not be allowed to invent page numbers or source references.

---

# 10. AI Model Routing and Orchestration

### Objective

Select the appropriate model for each task based on complexity, accuracy requirements and available hardware.

This is a major architectural component.

## 10.1 Model Strategy

| Task | Primary approach | Fallback |
|---|---|---|
| Financial calculations | Python | None |
| Financial table extraction | PDF parser | Local LLM / API |
| Risk classification | Custom PyTorch model | Local pretrained classifier / API |
| Financial anomaly detection | Custom ML model | Rule-based analysis |
| Text embeddings | Local pretrained model | Alternative local model |
| Document retrieval | Custom hybrid RAG | None |
| Business summarization | Local LLM | API |
| Risk explanation | Local LLM + retrieved evidence | API |
| Complex financial reasoning | Local LLM + calculation tools | API |
| Research report generation | Local LLM | API |
| Financial data validation | Deterministic rules | Human review |

## 10.2 Model Provider Abstraction

Do not hardcode a particular model provider throughout the application.

Create a common interface.

```python
class LLMProvider:

    def generate(self, prompt, context):
        raise NotImplementedError

    def health_check(self):
        raise NotImplementedError
```

Implement separate providers:

```text
ai/
    providers/
        base.py
        ollama_provider.py
        llama_cpp_provider.py
        api_provider.py

    router/
        model_router.py

    prompts/
        summarization.py
        risk_analysis.py
        financial_explanation.py

    validators/
        response_validator.py
        citation_validator.py
```

The model router should consider:

- Task type.
- Required accuracy.
- Context length.
- Local model availability.
- Hardware availability.
- Latency.
- API availability.
- Cost.

### API Fallback Policy

Use an external API only when:

1. The local model cannot handle the task.
2. The task requires stronger reasoning.
3. Local inference fails validation.
4. The document or context exceeds local model capabilities.
5. The user explicitly requests a higher-capability analysis.

For sensitive or proprietary information, external API usage must be governed by an explicit privacy policy and user consent.

### Important Financial Safety Rule

No LLM should directly produce an authoritative buy/sell recommendation.

The platform should present:

- Financial evidence.
- Valuation comparisons.
- Identified risks.
- Strengths.
- Uncertainties.
- Relevant source citations.

Any overall score should have a documented methodology and should be presented as a research indicator, not a prediction of returns or guaranteed investment outcome.

---

# 11. IPO Pros, Cons and Research Generation

### Objective

Convert financial information and document disclosures into understandable research.

Use a combination of deterministic rules, custom ML predictions and LLM explanations.

### Pros Generation

Potential inputs:

- Consistent revenue growth.
- Improving profitability.
- Strong operating cash flow.
- Low leverage.
- Strong market position.
- Diversified customer base.

### Cons Generation

Potential inputs:

- Negative operating cash flow.
- High borrowings.
- Customer concentration.
- Declining margins.
- Outstanding litigation.
- Promoter-related concerns.
- High dependence on suppliers.
- Aggressive valuation.

### Generation Pipeline

```text
Structured Financial Metrics
             |
             v
      Financial Rules
             |
             v
       ML Predictions
             |
             v
     RAG Document Evidence
             |
             v
       Evidence Aggregation
             |
             v
        Local LLM
             |
             v
       Research Summary
```

The LLM should explain findings rather than invent them.

Every generated pro or con should have:

- Category.
- Description.
- Supporting financial metric or document passage.
- Source reference.
- Confidence or verification status.
- Explanation of limitations.

---

# 12. Competitor and Valuation Analysis

### Objective

Determine how an IPO company's financial performance and valuation compare with similar publicly listed businesses.

### Data Collection

For each company, collect:

- Revenue.
- PAT.
- EBITDA.
- EPS.
- Market capitalization.
- Enterprise value.
- P/E.
- P/B.
- EV/EBITDA.
- Revenue growth.
- Profit margins.

### Competitor Identification

Initially use a curated list of comparable companies.

Later implement an automated candidate discovery system based on:

- Industry classification.
- Business descriptions.
- Revenue segments.
- Product and service similarity.

Use embeddings or text classification to identify possible competitors, but require verification before treating a company as a true comparable.

### Valuation Comparison

Calculate:

- IPO P/E versus peer P/E.
- IPO P/B versus peer P/B.
- EV/EBITDA comparisons.
- Revenue growth comparisons.
- Profit margin comparisons.

Ensure accounting periods, share counts, debt definitions and valuation dates are consistent.

A high P/E does not automatically mean an IPO is overpriced. Comparisons must consider growth, profitability, risk and industry context.

---

# 13. IPO Subscription and GMP Module

### Subscription Information

Collect permitted public subscription information from NSE and BSE.

Track:

- QIB subscription.
- NII subscription.
- Retail subscription.
- Employee subscription, where applicable.
- Share bids.
- Shares offered.
- Total subscription.

Calculate:

```text
Subscription Multiple =
Total Shares Bid / Shares Offered
```

Maintain timestamps because subscription figures change throughout the issue period.

### GMP Information

GMP is unofficial and speculative.

It should be kept separate from exchange-reported information.

If included:

- Record the source.
- Record the collection time.
- Display the information as unofficial.
- Do not treat it as an official exchange price.
- Do not treat it as a reliable listing-price forecast.

---

# 14. Database Architecture

Use PostgreSQL as the primary database and pgvector for semantic retrieval.

## 14.1 Main Tables

### companies

```text
id
name
cin
industry
sector
website
created_at
updated_at
```

### ipos

```text
id
company_id
issue_type
issue_size
fresh_issue_size
offer_for_sale_size
price_band_low
price_band_high
lot_size
open_date
close_date
listing_date
status
created_at
updated_at
```

### documents

```text
id
company_id
ipo_id
document_type
document_url
storage_path
document_version
publication_date
retrieval_date
checksum
processing_status
created_at
```

### financial_statements

```text
id
company_id
document_id
financial_year
statement_type
consolidation_type
source_page
extraction_method
verification_status
```

### financial_metrics

```text
id
statement_id
metric_name
original_value
original_unit
normalized_value
normalized_unit
source_page
confidence
verification_status
```

### financial_ratios

```text
id
company_id
financial_year
ratio_name
ratio_value
formula
input_metadata
```

### risk_factors

```text
id
company_id
document_id
category
risk_description
source_page
model_prediction
confidence
verification_status
```

### document_chunks

```text
id
document_id
company_id
section_name
page_number
chunk_index
content
content_type
embedding
embedding_model
```

### ipo_subscription

```text
id
ipo_id
investor_category
shares_offered
shares_bid
subscription_multiple
recorded_at
source
```

### competitors

```text
id
company_id
competitor_company_id
relationship_type
verification_status
```

### research_reports

```text
id
company_id
ipo_id
report_version
generated_at
model_metadata
report_content
```

### source_evidence

```text
id
company_id
document_id
source_type
source_url
page_number
content_reference
retrieved_at
```

### Important Database Design Rules

- Use foreign keys.
- Add indexes on frequently queried columns.
- Use unique constraints for company and document identifiers where appropriate.
- Maintain document version history.
- Keep raw extracted data separate from normalized data.
- Keep calculated values separate from extracted values.
- Retain source information for all important financial metrics.
- Store model versions and extraction methods.
- Store verification status explicitly.

---

# 15. Backend API Design

Use FastAPI with versioned REST endpoints.

## 15.1 IPO APIs

```text
GET    /api/v1/ipos
GET    /api/v1/ipos/{ipo_id}
GET    /api/v1/ipos/{ipo_id}/financials
GET    /api/v1/ipos/{ipo_id}/ratios
GET    /api/v1/ipos/{ipo_id}/risks
GET    /api/v1/ipos/{ipo_id}/pros-cons
GET    /api/v1/ipos/{ipo_id}/subscription
GET    /api/v1/ipos/{ipo_id}/valuation
```

## 15.2 Document APIs

```text
POST   /api/v1/documents/upload
GET    /api/v1/documents/{document_id}
GET    /api/v1/documents/{document_id}/status
GET    /api/v1/documents/{document_id}/pages/{page_number}
POST   /api/v1/documents/{document_id}/reprocess
```

## 15.3 Research APIs

```text
POST   /api/v1/research/{ipo_id}/generate
GET    /api/v1/research/{ipo_id}
POST   /api/v1/research/{ipo_id}/ask
GET    /api/v1/research/{ipo_id}/sources
```

## 15.4 Comparison APIs

```text
GET    /api/v1/ipos/{ipo_id}/competitors
POST   /api/v1/ipos/compare
GET    /api/v1/ipos/{ipo_id}/valuation-comparison
```

## 15.5 ML APIs

```text
POST   /api/v1/ml/classify-risk
POST   /api/v1/ml/analyze-financials
POST   /api/v1/ml/detect-anomalies
GET    /api/v1/ml/models/status
```

Long-running operations should use asynchronous background jobs instead of keeping HTTP requests open.

---

# 16. Frontend Architecture

Use React + TypeScript.

## 16.1 Main Pages

### Home Dashboard

Display:

- Upcoming IPOs.
- Open IPOs.
- Recently listed IPOs.
- Recently processed IPOs.
- Market information.

### IPO Details Page

Sections:

1. Company overview.
2. IPO details.
3. Financial performance.
4. Financial ratios.
5. Shareholding structure.
6. Objects of the issue.
7. Pros.
8. Cons.
9. Risk analysis.
10. Valuation.
11. Subscription.
12. AI research assistant.

### Financial Analysis Page

Display:

- Revenue charts.
- PAT charts.
- EBITDA trends.
- Profit margins.
- Debt trends.
- Cash flow.
- Financial ratio tables.

### Risk Analysis Page

Display:

- Risk categories.
- Risk descriptions.
- Supporting RHP excerpts.
- Page references.
- Financial anomaly indicators.
- Verification status.

### Competitor Comparison Page

Display:

- Peer companies.
- P/E comparison.
- P/B comparison.
- EV/EBITDA.
- Revenue growth.
- Profit margins.

### AI Research Assistant

Allow users to ask:

- What does this company actually do?
- What are its biggest risks?
- Why is operating cash flow negative?
- Is the company dependent on a few customers?
- How is its valuation compared to competitors?
- What will the IPO proceeds be used for?
- What are the concerns regarding its promoters?

Answers should include citations and distinguish document facts from analysis.

---

# 17. Complete End-to-End Architecture Diagram

The following diagram represents the intended full application, including data acquisition, document ingestion, structured financial processing, custom ML, RAG, local LLMs, API fallback, backend, database and frontend.

```mermaid
flowchart TB

    subgraph SOURCES["1. External Data Sources"]
        SEBI["SEBI Filings"]
        NSE["NSE"]
        BSE["BSE"]
        MCA["MCA"]
        COMPANY["Company Websites"]
        MARKET["Permitted Market Data Providers"]
    end

    subgraph ACQUISITION["2. Data Acquisition Layer"]
        SCHED["Scheduler"]
        DISC["IPO Discovery"]
        COLLECT["Source Collectors"]
        DOWNLOAD["Document Downloader"]
        VALIDATE["Source and File Validation"]
        HASH["Checksum and Duplicate Detection"]
        META["Metadata Extraction"]
    end

    subgraph STORAGE["3. Storage Layer"]
        RAW["Raw PDF Object Storage"]
        DOCDB["Document Metadata"]
        POSTGRES["PostgreSQL"]
    end

    subgraph PROCESSING["4. Document Processing Engine"]
        PDF["PDF Validation"]
        TEXT["PyMuPDF Text Extraction"]
        OCR["OCR Fallback"]
        TABLE["Table Extraction"]
        SECTION["Section Detection"]
        NORMAL["Normalized Document Representation"]
        QUALITY["Extraction Quality Assessment"]
    end

    subgraph FINANCIAL["5. Financial Intelligence Engine"]
        FINEX["Financial Statement Extraction"]
        NORMALIZE["Unit and Data Normalization"]
        VALIDFIN["Financial Validation"]
        METRICS["Financial Metrics Database"]
        CALC["Financial Ratio Calculator"]
        TRENDS["Financial Trend Analysis"]
    end

    subgraph ML["6. Custom Machine Learning Engine"]
        RISK["Custom Risk Classifier"]
        ANOMALY["Custom Anomaly Detector"]
        FEATURE["Feature Engineering"]
        MODELREG["Model Registry and Versioning"]
        EMBTRAIN["Optional Embedding Fine-Tuning"]
    end

    subgraph RAG["7. RAG and Document Intelligence"]
        CHUNK["Semantic Chunking"]
        EMBED["Local Embedding Model"]
        VECTOR["pgvector"]
        KEYWORD["PostgreSQL Full Text Search"]
        FUSION["Hybrid Retrieval and Fusion"]
        RERANK["Optional Reranking"]
        CONTEXT["Context Assembly"]
        FINQUERY["Structured Financial Query Tools"]
    end

    subgraph AI["8. AI Orchestration Layer"]
        ROUTER["Task and Model Router"]
        LOCAL["Local LLM"]
        API["External LLM API"]
        VALIDATEAI["Output and Citation Validation"]
        REPORT["Research Report Generator"]
    end

    subgraph VALUATION["9. Valuation and Market Analysis"]
        COMP["Competitor Identification"]
        PEER["Peer Financial Data"]
        VAL["Valuation Calculations"]
        SUB["IPO Subscription Tracking"]
        GMP["Unofficial GMP Tracking"]
    end

    subgraph BACKEND["10. Backend Application"]
        FASTAPI["FastAPI REST Services"]
        AUTH["Authentication and Authorization"]
        JOBS["Background Job Queue"]
        CACHE["Cache"]
        ORCH["Business Logic and Orchestration"]
    end

    subgraph FRONTEND["11. Frontend Application"]
        DASH["IPO Dashboard"]
        FINUI["Financial Analysis"]
        RISKUI["Risk Analysis"]
        COMPUI["Competitor Comparison"]
        CHAT["AI Research Assistant"]
        SOURCESUI["Source and Citation Viewer"]
    end

    subgraph OPS["12. Infrastructure and Monitoring"]
        DOCKER["Docker"]
        LOG["Logging and Monitoring"]
        TEST["Automated Testing"]
        CI["CI/CD"]
        SECURITY["Security and Access Controls"]
    end

    SOURCES --> SCHED
    SCHED --> DISC
    DISC --> COLLECT
    COLLECT --> DOWNLOAD
    DOWNLOAD --> VALIDATE
    VALIDATE --> HASH
    HASH --> META

    META --> RAW
    META --> DOCDB
    DOCDB --> POSTGRES

    RAW --> PDF
    PDF --> TEXT
    PDF --> OCR
    TEXT --> TABLE
    OCR --> TABLE
    TABLE --> SECTION
    SECTION --> NORMAL
    NORMAL --> QUALITY

    QUALITY --> FINEX
    FINEX --> NORMALIZE
    NORMALIZE --> VALIDFIN
    VALIDFIN --> METRICS
    METRICS --> CALC
    CALC --> TRENDS
    TRENDS --> POSTGRES

    QUALITY --> FEATURE
    METRICS --> FEATURE
    FEATURE --> RISK
    FEATURE --> ANOMALY
    RISK --> MODELREG
    ANOMALY --> MODELREG

    NORMAL --> CHUNK
    CHUNK --> EMBED
    EMBTRAIN -.-> EMBED
    EMBED --> VECTOR
    CHUNK --> KEYWORD

    VECTOR --> FUSION
    KEYWORD --> FUSION
    FUSION --> RERANK
    RERANK --> CONTEXT
    METRICS --> FINQUERY

    CONTEXT --> ROUTER
    FINQUERY --> ROUTER
    RISK --> ROUTER
    ANOMALY --> ROUTER
    CALC --> ROUTER

    ROUTER --> LOCAL
    ROUTER --> API
    LOCAL --> VALIDATEAI
    API --> VALIDATEAI
    VALIDATEAI --> REPORT

    SOURCES --> SUB
    SOURCES --> GMP
    COMPANY --> COMP
    COMP --> PEER
    PEER --> VAL
    METRICS --> VAL
    SUB --> POSTGRES
    GMP --> POSTGRES

    REPORT --> POSTGRES
    VAL --> POSTGRES
    MODELREG --> POSTGRES
    VECTOR --> POSTGRES

    POSTGRES --> ORCH
    FASTAPI --> ORCH
    AUTH --> FASTAPI
    JOBS --> ORCH
    CACHE --> ORCH

    ORCH --> DASH
    ORCH --> FINUI
    ORCH --> RISKUI
    ORCH --> COMPUI
    ORCH --> CHAT
    ORCH --> SOURCESUI

    DOCKER -.-> BACKEND
    DOCKER -.-> PROCESSING
    DOCKER -.-> RAG
    LOG -.-> BACKEND
    TEST -.-> BACKEND
    CI -.-> BACKEND
    SECURITY -.-> BACKEND
```

## 17.1 Important Architecture Explanation

The system has two primary data flows.

**Flow A: Structured financial intelligence**

```text
RHP
 |
 v
PDF and Table Extraction
 |
 v
Financial Information Extraction
 |
 v
Normalization and Validation
 |
 v
PostgreSQL
 |
 v
Financial Calculations
 |
 v
Custom ML Models
 |
 v
Financial Dashboard
```

**Flow B: Document intelligence**

```text
RHP
 |
 v
Text Extraction
 |
 v
Semantic Chunking
 |
 v
Embeddings
 |
 v
Vector Database
 |
 v
Hybrid Retrieval
 |
 v
Local LLM / API
 |
 v
Evidence-backed Answers
```

The two flows interact when a question requires both document context and structured financial information.

For example:

"Why has the company's profit increased while operating cash flow has decreased?"

The system must:

1. Retrieve PAT and operating cash flow from the structured database.
2. Calculate the relevant historical changes.
3. Retrieve the management discussion and cash flow explanations from the RHP.
4. Provide both sets of information to the LLM.
5. Generate an explanation.
6. Attach citations for the document-based claims.
7. Validate that the answer does not contradict the underlying figures.

---

# 18. Repository Structure

The repository should be modular and maintainable.

```text
ipo-intelligence/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   │
│   │   ├── api/
│   │   │   └── v1/
│   │   │       ├── ipos.py
│   │   │       ├── documents.py
│   │   │       ├── financials.py
│   │   │       ├── research.py
│   │   │       ├── comparisons.py
│   │   │       └── ml.py
│   │   │
│   │   ├── acquisition/
│   │   │   ├── sources/
│   │   │   ├── collectors/
│   │   │   ├── validators/
│   │   │   └── scheduler.py
│   │   │
│   │   ├── ingestion/
│   │   │   ├── pdf_parser.py
│   │   │   ├── ocr.py
│   │   │   ├── table_extractor.py
│   │   │   ├── section_detector.py
│   │   │   └── document_processor.py
│   │   │
│   │   ├── financial/
│   │   │   ├── extractor.py
│   │   │   ├── normalizer.py
│   │   │   ├── validator.py
│   │   │   ├── calculator.py
│   │   │   ├── trend_analyzer.py
│   │   │   └── valuation.py
│   │   │
│   │   ├── ml/
│   │   │   ├── risk_classifier/
│   │   │   ├── anomaly_detector/
│   │   │   ├── embeddings/
│   │   │   ├── features/
│   │   │   ├── evaluation/
│   │   │   └── registry/
│   │   │
│   │   ├── rag/
│   │   │   ├── chunker.py
│   │   │   ├── embedder.py
│   │   │   ├── vector_store.py
│   │   │   ├── keyword_search.py
│   │   │   ├── hybrid_search.py
│   │   │   ├── reranker.py
│   │   │   ├── retrieval.py
│   │   │   └── citations.py
│   │   │
│   │   ├── ai/
│   │   │   ├── providers/
│   │   │   │   ├── base.py
│   │   │   │   ├── ollama_provider.py
│   │   │   │   ├── api_provider.py
│   │   │   │   └── local_provider.py
│   │   │   ├── router/
│   │   │   ├── prompts/
│   │   │   └── validators/
│   │   │
│   │   ├── research/
│   │   │   ├── pros_cons.py
│   │   │   ├── risk_analysis.py
│   │   │   ├── report_generator.py
│   │   │   └── evidence.py
│   │   │
│   │   ├── competitors/
│   │   │   ├── discovery.py
│   │   │   ├── peer_data.py
│   │   │   └── comparison.py
│   │   │
│   │   ├── subscription/
│   │   │   ├── collector.py
│   │   │   └── analyzer.py
│   │   │
│   │   ├── database/
│   │   │   ├── models.py
│   │   │   ├── schemas.py
│   │   │   ├── session.py
│   │   │   └── migrations/
│   │   │
│   │   ├── workers/
│   │   │   ├── tasks.py
│   │   │   └── queue.py
│   │   │
│   │   └── utils/
│   │
│   ├── tests/
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── hooks/
│   │   ├── services/
│   │   ├── charts/
│   │   ├── types/
│   │   └── App.tsx
│   ├── package.json
│   └── Dockerfile
│
├── ml_training/
│   ├── datasets/
│   ├── notebooks/
│   ├── risk_classifier/
│   ├── anomaly_detector/
│   ├── embeddings/
│   ├── training/
│   ├── evaluation/
│   └── experiments/
│
├── documents/
│   ├── raw/
│   └── processed/
│
├── scripts/
│   ├── setup_database.py
│   ├── ingest_document.py
│   └── evaluate_models.py
│
├── infrastructure/
│   ├── docker/
│   └── monitoring/
│
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

Keep model artifacts and large datasets outside Git. Use a suitable artifact or dataset storage mechanism and version the model metadata and training configurations.

---

# 19. Development Roadmap

The project must be built incrementally.

Do not attempt to implement all modules simultaneously.

## Sprint 0: Environment and Project Setup

Tasks:

- Install Python and create virtual environment.
- Set up Git repository.
- Initialize FastAPI.
- Initialize React + TypeScript.
- Configure PostgreSQL.
- Enable pgvector.
- Set up Docker Compose.
- Establish configuration and environment variable management.
- Create basic health-check endpoints.

Deliverable:

A running backend, frontend and database.

## Sprint 1: PDF Ingestion

Tasks:

- Create document upload API.
- Implement PDF validation.
- Extract PDF text.
- Preserve page references.
- Implement OCR fallback.
- Extract initial tables.
- Store document metadata.
- Implement processing status.

Deliverable:

Upload one actual RHP and retrieve its extracted contents.

## Sprint 2: Financial Extraction

Tasks:

- Identify financial statement sections.
- Extract revenue, expenses and PAT.
- Extract balance sheet information.
- Extract cash flow information.
- Normalize units.
- Implement consolidated and standalone handling.
- Validate extracted information.
- Store financial metrics.

Deliverable:

A structured financial database for one IPO.

## Sprint 3: Financial Analysis

Tasks:

- Implement financial ratios.
- Implement revenue and profit growth calculations.
- Implement profitability analysis.
- Implement leverage analysis.
- Implement cash flow analysis.
- Add unit tests.
- Validate calculations using manually verified sample data.

Deliverable:

A complete financial analysis API.

## Sprint 4: Custom ML Models

Tasks:

- Collect and label risk-factor data.
- Implement a classical classification baseline.
- Implement a custom PyTorch classifier.
- Collect financial feature data.
- Implement anomaly detection baselines.
- Implement a PyTorch autoencoder.
- Evaluate all models.
- Version the models.

Deliverable:

Two trained and evaluated custom ML models.

## Sprint 5: RAG System

Tasks:

- Implement semantic chunking.
- Generate local embeddings.
- Set up pgvector.
- Implement vector retrieval.
- Implement keyword search.
- Combine retrieval results.
- Add document citations.
- Implement RAG question answering.
- Evaluate retrieval and answer quality.

Deliverable:

An IPO-specific document assistant.

## Sprint 6: Local AI and API Fallback

Tasks:

- Set up local LLM runtime.
- Benchmark small local models.
- Implement LLM provider abstraction.
- Create model router.
- Implement structured prompts.
- Add output validation.
- Add API fallback.
- Implement privacy and routing configuration.

Deliverable:

A working hybrid AI engine.

## Sprint 7: Research Generation

Tasks:

- Generate pros and cons.
- Integrate financial anomalies.
- Integrate risk classification.
- Generate company summaries.
- Generate risk reports.
- Link all claims to evidence.
- Add report versioning.

Deliverable:

An automatically generated IPO research report.

## Sprint 8: Competitor and Valuation Analysis

Tasks:

- Identify listed competitors.
- Collect peer financial information.
- Calculate comparable valuation metrics.
- Implement comparison logic.
- Validate financial period consistency.

Deliverable:

An IPO valuation comparison system.

## Sprint 9: Subscription and Market Data

Tasks:

- Integrate available NSE/BSE data.
- Store historical subscription snapshots.
- Implement category-wise subscription calculations.
- Add listing information.
- Add optional GMP collection from permitted sources.

Deliverable:

An IPO market information module.

## Sprint 10: Frontend Dashboard

Tasks:

- Build IPO listing page.
- Build company overview.
- Build financial charts.
- Build risk analysis.
- Build pros and cons.
- Build competitor comparison.
- Build AI research assistant.
- Build source citation navigation.

Deliverable:

A complete user-facing application.

## Sprint 11: Automation and Deployment

Tasks:

- Automate document discovery.
- Implement scheduled collectors.
- Configure background workers.
- Add retry mechanisms.
- Add monitoring and logging.
- Implement authentication.
- Add automated tests.
- Configure Docker deployment.
- Set up CI/CD.
- Deploy the application.

Deliverable:

A functioning end-to-end IPO Intelligence platform.

---

# 20. Testing and Evaluation Strategy

Testing is especially important because incorrect financial data can produce misleading research.

## 20.1 PDF Extraction Tests

Evaluate:

- Text extraction accuracy.
- Table extraction accuracy.
- Financial year identification.
- Page reference accuracy.
- OCR accuracy.

Maintain a manually verified ground-truth dataset.

## 20.2 Financial Tests

Test:

- Ratio calculations.
- Unit conversions.
- Missing values.
- Negative values.
- Zero denominators.
- Consolidated versus standalone data.
- Cross-statement consistency.

## 20.3 ML Tests

Risk classifier:

- Precision.
- Recall.
- Macro F1.
- Confusion matrix.

Anomaly detector:

- Reconstruction error.
- Detection precision on labeled cases.
- False positive rate.
- Stability across financial datasets.

Embeddings:

- Recall@K.
- Mean Reciprocal Rank.
- nDCG.

## 20.4 RAG Tests

Evaluate:

- Retrieval relevance.
- Citation correctness.
- Context coverage.
- Answer faithfulness.
- Unsupported claim rate.

Create a fixed question-answer evaluation dataset based on actual prospectuses.

## 20.5 Integration Tests

Verify the complete workflow:

```text
Upload RHP
    |
    v
Process Document
    |
    v
Extract Financial Data
    |
    v
Validate Data
    |
    v
Calculate Ratios
    |
    v
Run ML Models
    |
    v
Index RAG Chunks
    |
    v
Generate Research
    |
    v
Display Dashboard
```

---

# 21. Security, Reliability and Data Integrity

The application must account for the following:

- Validate uploaded files.
- Restrict document size.
- Prevent unsafe file handling.
- Keep API credentials in environment variables.
- Never commit API keys.
- Separate public documents from user-uploaded documents.
- Use authentication for private resources.
- Treat uploaded documents as untrusted input.
- Defend against prompt injection contained in prospectuses.
- Never execute instructions extracted from documents.
- Validate LLM outputs before database insertion.
- Maintain document and model version history.
- Log API usage and cost.
- Track data source timestamps.
- Make external API use configurable.
- Avoid exposing confidential user documents to third-party providers without permission.

For financial integrity:

- Never silently replace extracted values.
- Preserve raw and normalized values.
- Record calculation formulas.
- Track source pages.
- Mark uncertain data.
- Support human correction.
- Keep historical prospectus versions.

---

# 22. Expected Final Features

The completed platform should support the following:

### IPO Discovery
- Upcoming IPOs.
- Open IPOs.
- Recently listed IPOs.
- Search and filtering.

### Company Research
- Business model.
- Industry information.
- Management and promoter information.
- Competitive position.

### Financial Analysis
- Three-year financial history, or available periods.
- Revenue growth.
- Profit growth.
- Margins.
- Debt analysis.
- Cash flow analysis.
- Financial ratios.

### Risk Intelligence
- Risk classification.
- Financial anomaly detection.
- Customer concentration.
- Promoter-related risks.
- Legal disclosures.
- Operational risks.

### Valuation
- IPO valuation metrics.
- Competitor comparisons.
- Industry benchmarking.
- Relative valuation analysis.

### IPO Information
- Price band.
- Issue size.
- Lot size.
- Fresh issue.
- Offer for sale.
- Subscription statistics.
- Listing information.

### AI Research
- RHP question answering.
- Company summarization.
- Pros and cons.
- Risk explanation.
- Financial trend explanation.
- Research report generation.
- Page-level citations.

---

# 23. Project Development Rules for AI Coding Assistants

Any AI assistant helping develop this project must follow these rules.

1. Read this README before modifying the project.
2. Follow the existing architecture.
3. Do not create unnecessary frameworks or abstractions.
4. Implement modules incrementally.
5. Do not implement the entire application in one step.
6. Keep financial calculations deterministic.
7. Do not use LLMs for simple arithmetic.
8. Preserve source references for extracted information.
9. Never fabricate financial data.
10. Do not treat unverified extracted values as facts.
11. Keep local model inference and external API integrations separate.
12. Use the model router for AI task selection.
13. Keep model configurations externalized.
14. Write unit tests for financial calculations.
15. Write integration tests for ingestion and RAG.
16. Maintain typed schemas and validation.
17. Do not introduce a new dependency without a clear reason.
18. Document significant architectural decisions.
19. Do not commit datasets, large models or API credentials.
20. Update this README when major architectural decisions change.

### Development Workflow

For each sprint:

1. Understand the existing implementation.
2. Identify the next incomplete task.
3. Explain the implementation plan.
4. Implement a small, testable component.
5. Run relevant tests.
6. Verify the output.
7. Update documentation.
8. Commit the working implementation.

Do not move to the next sprint until the current sprint's deliverables work.

---

# 24. Initial Project Success Criteria

The project should not be considered complete merely because a dashboard displays IPO information.

The actual success criteria are:

- It can process real RHP documents.
- It can extract financial statements with measurable accuracy.
- It can preserve traceability to original PDF pages.
- It can calculate financial metrics correctly.
- It contains at least two custom-trained and evaluated ML models.
- It implements a functioning hybrid RAG pipeline.
- It can run suitable local AI models.
- It supports external API fallback.
- It can produce evidence-backed IPO research.
- It can compare companies using appropriately sourced financial information.
- It has automated tests and a reproducible deployment setup.

---

# 25. Long-Term Extensions

Once the primary platform works, potential extensions include:

1. IPO listing performance analysis.
2. Historical IPO performance database.
3. Financial statement anomaly trends across industries.
4. Automated industry classification.
5. More sophisticated competitor discovery.
6. Specialized financial embedding model.
7. Fine-tuning a small LLM for financial research tasks.
8. Multi-document research across multiple years.
9. Portfolio-level IPO comparison.
10. Historical evaluation of financial indicators against subsequent company performance.

Any predictive features must be evaluated using proper historical data and out-of-sample testing. Historical association does not establish that a metric predicts future returns.

---

# 26. Final Project Vision

IPO Intelligence is intended to be an end-to-end financial document intelligence platform rather than a conventional IPO listing dashboard or an AI-powered PDF chatbot.

Its technical depth comes from combining:

- Data engineering.
- Backend development.
- Financial data extraction.
- Database design.
- Static and statistical financial analysis.
- Custom machine learning.
- Neural network training.
- Embedding models.
- Hybrid RAG.
- Local LLM inference.
- Model routing.
- API integration.
- Evidence-based reasoning.
- Full-stack development.
- Automated testing and deployment.

The central idea is to create a system that can independently transform a raw IPO prospectus into structured, verifiable and understandable financial research.

**The system should not simply tell users whether an IPO looks good or bad. It should show them what the company disclosed, what the financial data indicates, what potential concerns exist, how the valuation compares and exactly where the supporting evidence comes from.**

That transparency and technical reliability are the defining characteristics of IPO Intelligence.
