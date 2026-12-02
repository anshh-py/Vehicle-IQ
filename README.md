# Vehicle IQ

**AI-powered used-car intelligence and buyer-assistance platform for the Indian automotive market.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-0A7B55?style=for-the-badge)](https://vehicle-iq-frontend.vercel.app/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-4169E1?style=flat&logo=postgresql&logoColor=white)](https://www.postgresql.org/)

**Live application:** https://vehicle-iq-frontend.vercel.app/  
**Source code:** https://github.com/anshh-py/Vehicle-IQ

Vehicle IQ is an evidence-first used-car assessment platform that brings together vehicle registration lookup, image uploads, OCR, optional damage inference, machine-learning price estimation, nationwide market research, and AI-generated buyer explanations. It helps prospective buyers organize available vehicle information into a structured assessment before making a purchase decision.

> **Project scope:** Vehicle IQ is a portfolio and research project. It is not a certified vehicle inspection, a guaranteed valuation service, or a substitute for an independent mechanic's inspection.

---

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Assessment workflow](#assessment-workflow)
- [Key capabilities](#key-capabilities)
- [Evaluation and benchmarks](#evaluation-and-benchmarks)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Environment configuration](#environment-configuration)
- [API overview](#api-overview)
- [Testing](#testing)
- [Limitations](#limitations)
- [Future work](#future-work)

## Overview

A user creates an assessment, enters the available vehicle and seller details, and uploads vehicle photographs. The backend runs the configured assessment stages and assembles a report from the evidence actually returned by each stage.

| Capability | Purpose |
|---|---|
| Vehicle registration lookup | Retrieves provider-reported vehicle information when the integration is enabled |
| OCR | Extracts text candidates from uploaded images; OCR output is not treated as proof of identity |
| Damage inference | Runs the configured image-inference worker when available |
| Price estimation | Generates a research estimate using the tracked XGBoost model |
| Market discovery | Finds and validates relevant nationwide advertised listings through Tavily |
| AI narrative | Optionally turns structured assessment evidence into a buyer-oriented explanation using a Groq-compatible LLM |
| Report persistence | Stores assessment and report data in PostgreSQL |

The report keeps user inputs, provider-reported data, OCR output, model estimates, market advertisements, damage-inference observations, and AI-generated interpretation distinct. Missing, disabled, or failed integrations are represented as unavailable or failed rather than being presented as successful evidence.

## Architecture

### High-level system architecture

```mermaid
flowchart TB
    USER[Buyer / User] --> UI[Web frontend]
    UI --> API[FastAPI application]

    API --> ASSESS[Assessment and workflow APIs]
    ASSESS --> ORCH[Assessment orchestration]

    ORCH <--> DB[(PostgreSQL)]
    ORCH --> STORAGE[Image bytes and metadata]

    ORCH --> LOOKUP[Vehicle registration provider]
    ORCH --> OCR[OCR provider]
    ORCH --> DAMAGE[Damage inference worker]
    ORCH --> PRICE[XGBoost price model]
    ORCH --> MARKET[Tavily market discovery]
    ORCH --> LLM[Groq-compatible LLM]

    LOOKUP --> REPORT[Structured assessment report]
    OCR --> REPORT
    DAMAGE --> REPORT
    PRICE --> REPORT
    MARKET --> REPORT
    LLM --> REPORT
    DB --> REPORT
    STORAGE --> REPORT

    REPORT --> UI
```

### Assessment and evidence flow

```mermaid
flowchart TD
    A[Assessment input] --> B[Collect vehicle details and photographs]
    B --> C[Registration lookup and OCR]
    C --> D[Assemble available vehicle attributes]

    D --> E[XGBoost research price estimate]
    D --> F[Nationwide market listing discovery]
    B --> G[Optional damage inference]

    E --> H[Evidence aggregation]
    F --> H
    G --> H
    C --> H

    H --> I{LLM enabled and provider succeeds?}
    I -- Yes --> J[Generate buyer narrative]
    I -- No --> K[Keep structured report]

    J --> L[Persist and return report]
    K --> L
```

Optional providers can be disabled, unconfigured, unavailable, or return incomplete data. The workflow is designed to preserve the structured assessment when an optional stage cannot complete.

## Assessment workflow

1. **Create an assessment** — Save the registration number, vehicle details, asking price, and other available inputs.
2. **Upload photographs** — Validate image type and size, then persist image bytes and metadata.
3. **Identify the vehicle** — Use OCR output as a registration candidate and query the configured registration provider when enabled.
4. **Run inspection stages** — Execute OCR and optional damage inference where configured and supported by the available inputs.
5. **Estimate a price** — Assemble the required features and run the XGBoost research model when all required inputs are available.
6. **Research the market** — Use Tavily to discover nationwide listings, validate relevance, remove duplicates and outliers, and calculate a range only when sufficient comparable evidence exists.
7. **Generate the buyer narrative** — Call the configured Groq-compatible LLM when enabled and available.
8. **Persist the report** — Save the structured report and return the result to the frontend.

## Key capabilities

### 1. Vehicle identification and registration lookup

- Captures a registration number through the assessment workflow.
- Supports OCR-assisted registration candidate extraction.
- Includes an optional provider-backed registration lookup adapter.
- Keeps provider-reported values separate from user-entered and OCR-derived values.
- Supports a manual registration-number path when OCR cannot confidently read a plate.

Registration-provider responses are not independently verified by Vehicle IQ. Their source and provenance should remain clear in the assessment report.

### 2. Image upload and OCR

- Supports multiple JPEG, PNG, and WebP images per assessment.
- Validates image format and upload size.
- Stores image bytes in PostgreSQL `BYTEA` columns with separate metadata.
- Uses a configurable OCR provider abstraction.
- Records OCR output and unreadable or failed states separately from registration lookup results.
- Supports provider modes including `huggingface_gradio`, `paddleocr_local`, and `hybrid`, alongside a legacy direct-service option.

OCR output is treated as a text candidate, not as independent verification of a vehicle's identity.

### 3. Optional damage inspection

- Uses an isolated, checkpoint-driven inference worker.
- Supports the configured YOLO11 damage-detection model.
- Reports outcomes such as findings, no findings, unavailable, or failed.
- Keeps model-generated observations distinct from a confirmed physical inspection.

Damage inference is optional and should not be interpreted as a comprehensive mechanical or body inspection.

### 4. XGBoost used-car price estimation

- Loads the tracked model artifact at `models/vehicle_iq_price_model.joblib`.
- Uses a dedicated pricing provider to assemble features and run inference.
- Requires the vehicle attributes expected by the model.
- Returns an unavailable result when required inputs are missing rather than inventing a price.

The model is a research candidate, not an independently production-validated valuation model.

### 5. Nationwide used-car market research

- Uses the Tavily adapter in `app/market/tavily.py`.
- Searches nationwide rather than restricting comparable discovery to the vehicle's RTO city.
- Validates listing relevance and price data, removes duplicates, and filters unsuitable results.
- Reports a market range only when there is sufficient comparable evidence.
- Treats listing prices as advertised asking prices, not completed transaction prices.

The repository includes `MARKET_DATA_COLLECTION.md`, which documents the project's market-data collection approach. The project does not claim permission to scrape marketplaces that prohibit automated collection.

### 6. Optional Groq-powered buyer narrative

- Uses an OpenAI-compatible chat-completions client configured through environment variables.
- Builds the prompt from structured assessment evidence.
- Separates provider data, user inputs, OCR output, model estimates, market evidence, damage findings, and AI interpretation.
- Preserves the structured report if the LLM is disabled or its request fails.

The AI narrative explains the available evidence; it is not an independent source of vehicle facts.

### 7. Optional vehicle-service integrations

The backend also includes optional integration points for:

- Registration lookup
- Challan lookup
- FASTag-related lookup

These services depend on their respective provider configuration, credentials, availability, and response quality. Their presence in the codebase does not imply that every integration is enabled in every deployment.

## Evaluation and benchmarks

The figures below summarize local model evaluation and engineering benchmark runs. They are not production SLAs or guarantees of performance across different hardware, datasets, vehicles, providers, or network conditions.

### Price model

| Metric | Result |
|---|---:|
| Dataset size | 15,397 used-car records |
| Model | XGBoost |
| Held-out MAPE | 13.4% |
| Held-out R² | 0.85 |
| Median absolute error | ₹69,200 |
| FastAPI inference latency | 38 ms p50 |

Model artifact: `models/vehicle_iq_price_model.joblib`

### Computer vision

| Evaluation | Result |
|---|---:|
| License-plate OCR | PaddleOCR with targeted image cropping |
| Plate exact-match rate | 80% across 120 cropped plates |
| Damage detection | YOLO11 |
| Damage-detection score | 0.67 mAP@0.5 across 150 annotated images |
| OCR latency | 19.5 s to 11.5 s p50 after targeted image cropping |

### Application and API benchmarks

| Benchmark | Result |
|---|---:|
| End-to-end assessment latency | 8.1 s p50 / 11.2 s p95 |
| Workflow execution | Parallelized external-provider calls |
| Automated test suite | 108 tests with `pytest` |
| Load benchmark | 300 requests, 99.3% success rate |

**Interpretation:** These results describe the specific local evaluation and benchmark runs performed for the project. The price-model metrics, computer-vision metrics, API latency, and load-test results come from different evaluation contexts and should not be interpreted as one combined production-grade validation.

## Technology stack

| Area | Technologies |
|---|---|
| Frontend | HTML, CSS, vanilla JavaScript |
| Backend | Python, FastAPI, Uvicorn |
| API and data validation | Pydantic, Pydantic Settings |
| Database and ORM | PostgreSQL (Supabase), SQLAlchemy, Alembic |
| Machine learning | XGBoost, scikit-learn, pandas, joblib |
| Computer vision | PaddleOCR, YOLO11 |
| Image processing | Pillow, Hugging Face Gradio integration |
| LLM integration | Groq-compatible API, HTTPX, structured JSON output |
| Market research | Tavily search adapter and listing validation |
| Testing | pytest |
| Deployment | Vercel frontend, Render backend, Supabase PostgreSQL |

**Implementation notes:**

- Redis is not currently integrated into the checked-in implementation.
- LangSmith is not currently integrated into this repository.
- LangSearch is used as an auxiliary discovery helper; Tavily is the market-discovery adapter used by the assessment report workflow.

## Repository structure

```text
vehicle-iq/
├── app/
│   ├── api/
│   │   └── v1/
│   │       ├── assessments.py
│   │       ├── damage.py
│   │       ├── images.py
│   │       ├── ocr.py
│   │       ├── pricing.py
│   │       ├── reports.py
│   │       ├── vehicle_lookup.py
│   │       └── workflow.py
│   ├── core/
│   │   ├── config.py
│   │   ├── observability.py
│   │   └── security.py
│   ├── db/
│   │   ├── models.py
│   │   └── session.py
│   ├── damage/
│   ├── llm/
│   ├── market/
│   ├── ocr/
│   ├── pricing/
│   ├── schemas/
│   ├── storage/
│   ├── vehicle_lookup/
│   └── main.py
├── frontend/
│   ├── app.js
│   ├── assets/
│   ├── index.html
│   └── styles.css
├── models/
│   └── vehicle_iq_price_model.joblib
├── scripts/
├── tests/
├── alembic/
├── .env.example
├── DEPLOYMENT.md
├── MARKET_DATA_COLLECTION.md
├── requirements.txt
└── README.md
```

### Important modules

| Module | Responsibility |
|---|---|
| `app/main.py` | FastAPI application entry point and frontend routing |
| `app/api/v1/workflow.py` | Assessment workflow orchestration |
| `app/api/v1/reports.py` | Report assembly and optional narrative generation |
| `app/db/models.py` | SQLAlchemy persistence models |
| `app/pricing/provider.py` | XGBoost model loading and inference |
| `app/market/tavily.py` | Tavily-backed market discovery |
| `app/llm/client.py` | LLM API client |
| `app/llm/report.py` | LLM report prompt and generation logic |
| `frontend/` | Static browser interface |

## Getting started

### Prerequisites

- Python version compatible with the repository's `.python-version` file.
- PostgreSQL database.
- Git.
- Optional API credentials for the external providers you want to enable.

### 1. Clone the repository

```powershell
git clone https://github.com/anshh-py/Vehicle-IQ.git
cd Vehicle-IQ
```

### 2. Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment variables

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `DATABASE_URL` to a PostgreSQL database you can access. Add provider credentials only for the integrations you intend to enable. Keep real credentials out of Git.

### 4. Run database migrations

After configuring the database connection:

```powershell
python -m alembic upgrade head
```

### 5. Start the application

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8081 --reload
```

Open the local application:

- http://127.0.0.1:8081/
- http://127.0.0.1:8081/dashboard
- http://127.0.0.1:8081/inspect

The frontend is served by FastAPI in the local setup. The checked-in frontend does not require a separate Node.js or npm build step.

### 6. Optional: provision local PaddleOCR assets

If you are using the local PaddleOCR provider:

```powershell
python scripts/provision_paddleocr_models.py
```

See `DEPLOYMENT.md` for deployment-specific instructions.

## Environment configuration

The application loads settings from the root `.env` file through `app/core/config.py`. Use `.env.example` as the starting point and keep secrets out of version control.

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL connection string |
| `APP_ENV` | Application environment and production safety behavior |
| `API_ACCESS_TOKEN` | Bearer token for protected API access; required in production according to the app configuration |
| `API_RATE_LIMIT_PER_MINUTE` | API rate limit |
| `MAX_IMAGE_UPLOAD_BYTES` | Maximum allowed image upload size |
| `MAX_EXTERNAL_RESPONSE_BYTES` | Maximum accepted external response size |
| `TAVILY_API_KEY` | Enables Tavily market discovery |
| `TAVILY_TIMEOUT_SECONDS` | Tavily request timeout |
| `TAVILY_RESULT_LIMIT` | Tavily search result limit |
| `LLM_ENABLED` | Enables or disables AI narrative generation |
| `LLM_API_KEY` | Groq-compatible API key |
| `LLM_BASE_URL` | LLM API base URL; the Groq-compatible default is configured in the application |
| `LLM_MODEL` | Model identifier sent to the configured LLM endpoint |
| `LLM_TIMEOUT_SECONDS` | LLM request timeout |
| `LANGSEARCH_API_KEY` | Optional auxiliary LangSearch discovery helper |
| `OCR_SERVICE_PROVIDER` | OCR provider selection |
| `OCR_GRADIO_SPACE_URL` | Gradio OCR endpoint |
| `OCR_GRADIO_MODE` | Gradio OCR mode |
| `OCR_TIMEOUT_SECONDS` | OCR request timeout |
| `OCR_SERVICE_URL` | Legacy direct OCR service URL |
| `OCR_PADDLE_DETECTION_MODEL_DIR` | Local PaddleOCR detection model directory |
| `OCR_PADDLE_RECOGNITION_MODEL_DIR` | Local PaddleOCR recognition model directory |
| `DAMAGE_INFERENCE_PYTHON` | Python executable for isolated damage inference |
| `DAMAGE_CHECKPOINT_PATH` | Damage model checkpoint path |
| `DAMAGE_INFERENCE_TIMEOUT_SECONDS` | Damage inference timeout |
| `PRICE_MODEL_PATH` | Optional override for the XGBoost model artifact |
| `VEHICLE_LOOKUP_ENABLED` | Enables the optional registration provider (GB Systems) |
| `VEHICLE_LOOKUP_BASE_URL` | Registration provider base URL; default points to the GB Systems vehicle endpoint |
| `VEHICLE_LOOKUP_TIMEOUT_SECONDS` | Registration provider timeout |
| `CHALLAN_LOOKUP_ENABLED` | Enables optional challan lookup |
| `CHALLAN_LOOKUP_BASE_URL` | Challan provider base URL |
| `CHALLAN_LOOKUP_TIMEOUT_SECONDS` | Challan provider timeout |
| `FASTAG_LOOKUP_ENABLED` | Enables optional FASTag lookup |
| `FASTAG_LOOKUP_BASE_URL` | FASTag provider base URL |
| `FASTAG_LOOKUP_TIMEOUT_SECONDS` | FASTag provider timeout |

Some variables apply only to optional integrations. Check `.env.example` and `app/core/config.py` for the exact defaults and current configuration behavior. A variable being present does not necessarily mean its provider is active.

## API overview

The primary API is versioned under `/api/v1`.

### Assessment lifecycle

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/assessments` | Create an assessment |
| `GET` | `/api/v1/assessments` | List assessments |
| `GET` | `/api/v1/assessments/{assessment_id}` | Retrieve an assessment |
| `PATCH` | `/api/v1/assessments/{assessment_id}` | Update assessment data |

### Images and OCR

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/assessments/{assessment_id}/images` | Upload an image |
| `GET` | `/api/v1/assessments/{assessment_id}/images` | List assessment images |
| `GET` | `/api/v1/assessments/{assessment_id}/images/{image_id}/content` | Retrieve image content |
| `POST` | `/api/v1/assessments/{assessment_id}/images/{image_id}/ocr` | Run OCR on an image |

### Vehicle lookup and services

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/assessments/{assessment_id}/registration-number` | Save a manual registration number |
| `POST` | `/api/v1/assessments/{assessment_id}/ocr-results/{ocr_result_id}/registration-lookup` | Run registration lookup from an OCR result |
| `POST` | `/api/v1/assessments/{assessment_id}/ocr-results/{ocr_result_id}/vehicle-services` | Query optional challan and FASTag providers |

### Pricing, workflow, and reports

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/assessments/{assessment_id}/price-estimates` | Generate a research price estimate |
| `POST` | `/api/v1/assessments/{assessment_id}/workflow` | Run the assessment workflow |
| `POST` | `/api/v1/assessments/{assessment_id}/report` | Generate a report snapshot |
| `GET` | `/api/v1/assessments/{assessment_id}/report` | Retrieve the stored report |

The workflow endpoint coordinates the configured stages and records their actual outcomes. Optional stages may be unavailable depending on credentials, provider health, input completeness, or model availability.

## Testing

Run the test suite from the repository root:

```powershell
pytest
```

The repository includes tests covering assessment APIs, workflow orchestration, image handling, OCR, pricing, market-listing validation, damage inference, LLM report generation, and security behavior.

Some tests require external credentials or optional local model assets. A passing mocked-provider test does not prove that a live third-party integration is currently available.

## Limitations

- The XGBoost model is a research candidate and has not been independently validated as a production valuation model.
- Market results are advertised listing prices, not confirmed sale prices.
- The number of valid comparables can be insufficient to calculate a defensible market range.
- Registration-provider data is provider-reported and is not independently verified.
- OCR may fail or return ambiguous text.
- Damage inference may be unavailable, inconclusive, or fail.
- Groq narrative generation depends on configuration and provider availability.
- Challan, FASTag, registration, OCR, market research, and LLM integrations depend on external services and credentials.
- The project does not replace a physical inspection, service-history verification, or a mechanic's assessment.

## Future work

- Improve the coverage and quality of validated nationwide market comparables.
- Expand price-model evaluation against independent datasets.
- Improve evidence-level confidence and provenance in the report UI.
- Add more integration tests against controlled provider responses.
- Improve reliability and observability for optional external services.
- Add representative application screenshots and a concise end-to-end demo.

---

## Project links

- **Live application:** https://vehicle-iq-frontend.vercel.app/
- **GitHub repository:** https://github.com/anshh-py/Vehicle-IQ

**Vehicle IQ** — an evidence-first used-car assessment workflow built with Python, FastAPI, PostgreSQL, machine learning, computer vision, and LLM integration.
