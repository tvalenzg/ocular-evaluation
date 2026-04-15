# Operations AI Copilot

An internal AI assistant for a logistics company's operations team. Classifies customer tickets, answers policy questions, and decides when to escalate to humans — with controlled autonomy and documentary evidence.

Built with **LangGraph** (DAG workflow), **FastAPI**, and **Azure OpenAI**.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Tests](#tests)
- [Solution Overview](#solution-overview)
- [Project Structure](#project-structure)
- [Documentation](#documentation)

---

## Quick Start

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager
- Azure OpenAI API access (endpoint + API key)
- Docker (optional — for containerised execution)

### 1. Install dependencies

```bash
cd backend
uv sync
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in your Azure OpenAI credentials and (optionally) Langfuse keys
```

### 3. Generate classifier artifacts (first time only)

The ML classifier requires pre-computed embeddings that are **not committed to git** (binary files). On first run, the application will auto-generate them if missing, but you can also generate them explicitly:

```bash
uv run python scripts/generate_classifier_artifacts.py
```

This reads `tickets_train.jsonl`, calls Azure OpenAI embeddings, and writes four files to `models/classifier/`. Requires valid `AZURE_OPENAI_*` credentials in `.env`.

### 4. Run the server

**Option A — uv (local development)**

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Option B — Docker Compose**

```bash
docker compose up --build
```

**Option C — Docker standalone**

```bash
docker build -t ocular-test .
docker run --rm --env-file .env -p 8000:8000 ocular-test
```

All three options expose the API on **http://localhost:8000**.

### Test a request

```bash
curl -s http://localhost:8000/v1/invoke \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "agent_01",
    "conversation_id": "conv_001",
    "source": "manual_test",
    "environment": "local",
    "input_text": "Customer reports customs retention and asks for urgent assistance."
  }' | python -m json.tool
```

### Run tests

```bash
uv run pytest tests/ -v
```

### Linting & formatting

```bash
# Check for lint errors
uv run ruff check .

# Auto-fix lint errors
uv run ruff check . --fix

# Check formatting
uv run ruff format --check .

# Auto-format
uv run ruff format .
```

---

## Tests

The project includes **55 unit tests** and **2 integration tests**. Unit tests run without external services (no LLM calls, no API keys). Integration tests require Azure OpenAI credentials in `.env`.

```bash
# Unit tests (default — no API keys needed)
uv run pytest tests/ -v

# Integration tests (requires Azure OpenAI credentials)
uv run pytest tests/ -m integration -v
```

| File | Tests | What it covers |
|------|------:|----------------|
| `test_routing.py` | 11 | Graph edge routing for all 7 intents + guardrail continuation logic (tool_calls present/absent, empty, missing) |
| `test_domain_models.py` | 13 | Pydantic models: `AgentRequest`, `RouterDecision`, `TicketProcessResult` (type, priority, escalation literals), `TicketClassification`, `PipelineResult`, `PipelineError` |
| `test_classifier.py` | 7 + 2 | KNN artefact validation + inference (mocked) + **integration**: `generate_artifacts()` script test + `TicketClassifier` auto-generation on init |
| `test_tools.py` | 7 | `calculate_overall_confidence` (mean, floor rule, boundary) + `get_confidence_threshold` (reads policy doc) |
| `test_documents.py` | 5 | Document loading: all 7 files present, status/version metadata preserved, correct formatting |
| `test_escalate_case.py` | 4 | `escalate_case` tool for valid teams (pricing_operations, operations_lead, compliance) + invalid team error |
| `test_rejection_responses.py` | 4 | Rejection response templates: existence, completeness, no internal metrics leakage |
| `test_reducers.py` | 4 | `reduce_error_message` state reducer: first-error-wins, empty handling |

All tests are **offline and deterministic** — safe to run in CI without secrets.

---

## Solution Overview

### Architecture

Hexagonal architecture (`infrastructure → application → domain`) with a **LangGraph DAG** orchestrating 7 nodes. All domain logic is pure Pydantic models with no I/O; infrastructure handles LLM clients, embeddings, and observability. Full details in [docs/code_architecture.md](docs/code_architecture.md) and [docs/agent_architecture.md](docs/agent_architecture.md).

### Agent Graph

```
START → [router] ──ticket──▶ [classify] ──▶ [ticket_process] ──┐
            │                                                    │
            ├──knowledge──▶ [knowledge_process] ────────────────▶│
            │                                                    ▼
            ├──clarification─▶ [clarification] ──▶ END    [output_guardrail] ◄──┐
            │                                          │               │
            └──out_of_scope / unsafe───▶ END           └─ tool calls?──┘
                                                       │ no
                                                      END
```

### Model selection

Each node uses the cheapest model that is sufficient for its task difficulty — stronger models are reserved for complex reasoning:

| Node | Model | Input / Output (per 1M tokens) | Rationale |
|------|-------|-------------------------------:|-----------|
| Router | GPT-4o-mini | $0.15 / $0.60 | Simple intent classification |
| Ticket process | GPT-4.1 | $2.00 / $8.00 | Nuanced reasoning over contradictory docs + structured extraction |
| Knowledge process | GPT-4.1 | $2.00 / $8.00 | Evidence-based prose with citations |
| Output guardrail | GPT-4.1-mini | $0.40 / $1.60 | Tool-calling ReAct loop, no user-facing prose |
| Clarification | GPT-4o-mini | $0.15 / $0.60 | Templated follow-up question |
| Classifier (embeddings) | text-embedding-3-large | $0.13 / — | With only 10 training samples, richer embeddings (3072 dims) provide better class separation than `text-embedding-3-small` ($0.02). Training embeddings pre-computed; one embedding call per ticket query |

**Real cost (Langfuse)**: $0.217186 across 63 requests → **$0.00345 avg/request** → ~$34.48/month at 10K requests.

Full rationale: [docs/decisions.md — #9 Separate LLM instances per node](docs/decisions.md) | [docs/ml-approach.md — Why text-embedding-3-large](docs/ml-approach.md)

### Evaluation (30 queries)

| Metric | Result |
|--------|--------|
| Total success rate | 30/30 (100%) |
| `label_type` accuracy | 10/10 |
| `label_priority` accuracy | 10/10 |
| Avg latency | ~7s |

Test script: `uv run python scripts/test_queries.py --source all` · Full analysis: [docs/evaluation.md](docs/evaluation.md)

---

## Project Structure

```
backend/
├── app/                     # Application source code
│   ├── main.py              # Uvicorn entrypoint
│   ├── config.py            # App-level constants
│   ├── logging.py           # Logger setup
│   ├── application/         # Business logic layer
│   │   ├── agent/           # LangGraph agent (builder, state, nodes, prompts, tools)
│   │   └── services/        # AgentService, TicketClassifier
│   ├── domain/              # Pure data models
│   │   ├── api/             # Request / Response
│   │   ├── entities/        # Classification, Result, StructuredOutput
│   │   └── helpers/         # Parsers, rejection responses
│   └── infrastructure/      # I/O layer
│       ├── settings.py      # pydantic-settings
│       ├── lifespan.py      # Startup / shutdown
│       ├── api/             # FastAPI routers, dependencies
│       └── external/        # LLM clients, embeddings, Langfuse
├── data/docs/               # Internal policy documents (7 files)
├── models/classifier/       # Pre-computed KNN embeddings (gitignored, auto-generated)
├── scripts/                 # Utility & test scripts
│   ├── demo.py                           # Curated demo scenarios for video recording
│   ├── generate_classifier_artifacts.py  # Regenerate ML embeddings + labels from training data
│   └── test_queries.py                   # Batch integration queries against running API
├── demo/                    # Demo output artifacts (JSONL results, gitignored)
├── tests/                   # pytest test suite (55 unit + 2 integration)
├── docs/                    # Technical documentation
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Documentation

| Document | What you'll find |
|----------|-----------------|
| [docs/code_architecture.md](docs/code_architecture.md) | Hexagonal layers, module map, startup sequence, request lifecycle |
| [docs/agent_architecture.md](docs/agent_architecture.md) | 7-node graph flow, node I/O specs, tools, confidence model, document injection, end-to-end data flows |
| [docs/decisions.md](docs/decisions.md) | 16 technical decisions with explicit rationale — model selection, embedding choice, RAG vs context injection, tool design, guardrail ReAct, ticket/knowledge split, evaluation approach, observability, conversation history |
| [docs/evaluation.md](docs/evaluation.md) | Test strategy, 30-query results breakdown, cost/latency per scenario, monthly cost projections |
| [docs/ml-approach.md](docs/ml-approach.md) | KNN design, k=1 justification, `text-embedding-3-large` vs `small`, LOO cross-validation, artefact format |
| [docs/risks-and-limitations.md](docs/risks-and-limitations.md) | Known limitations, what's not production-ready, improvement roadmap |
| [docs/reflection.md](docs/reflection.md) | Most fragile part, what wouldn't ship to production, AI usage disclosure |
| [demo/README.md](demo/README.md) | Demo script scenarios, usage, output format, and what to observe per case |
| [demo/demo_analysis.md](demo/demo_analysis.md) | Question-by-question analysis of demo results — policy citations, confidence interpretation, conflict resolution |
