# Code Architecture

## Hexagonal Architecture

The backend follows a **hexagonal architecture** (ports & adapters) with strict dependency direction:

```
Infrastructure → Application → Domain
```

Each layer depends only on the layers to its right. Domain has zero external dependencies (only Pydantic). This ensures testability, replaceability, and a clean separation between I/O and business logic.

---

## Domain Layer (`app/domain/`)

Pure data models — no I/O, no framework imports, no side effects. Only depends on Pydantic.

| Module | Contents |
|--------|----------|
| `api/request.py` | `AgentRequest` — input model with `input_text`, `user_id`, `conversation_id`, optional `conversation_history` |
| `api/response.py` | `AgentResponse` / `HealthResponse` — output models for the FastAPI API |
| `entities/classification.py` | `TicketClassification` — ML classifier output (`label_type: str`, `confidence: float`) |
| `entities/result.py` | `PipelineResult` (success) / `PipelineError` (domain exception with typed `error_type`) |
| `entities/structured_output/router_node.py` | `RouterDecision` — `intent: Literal[5 categories]` + `reasoning: str` |
| `entities/structured_output/ticket_process_node.py` | `TicketProcessResult` — `label_type: Literal[6 types]`, `label_priority`, `label_human_escalation`, `text`, `justification` |
| `helpers/rejection_responses.py` | `REJECTION_RESPONSES` — canned responses for `out_of_scope` and `unsafe_input` |
| `helpers/parsers.py` | `parse_json_string` — robust JSON parser for LLM outputs with trailing data |
| `tools/tool_response.py` | `ToolResponse[T]` — generic wrapper that serialises tool outputs with field descriptions |

---

## Application Layer (`app/application/`)

Business logic and orchestration. Contains the agent graph and services.

### Agent Graph (`app/application/agent/`)

| Module | Contents |
|--------|----------|
| `builder.py` | `build_graph()` — constructs the LangGraph `StateGraph`, registers nodes, wires edges, compiles |
| `state.py` | `AgentState` — TypedDict with all fields that flow through the graph |
| `nodes/` | One file per node (router, classify, ticket_process, knowledge_process, output_guardrail, clarification) |
| `nodes/routing.py` | `route_after_router()`, `should_guardrail_continue()` — conditional edge functions |
| `prompts/prompts.py` | `PROMPTS` dict — all prompt templates keyed by node name |
| `tools/` | `calculate_overall_confidence`, `get_confidence_threshold`, `escalate_case` |
| `helpers/node.py` | `BaseNode` — abstract base with prompt lookup and LLM/tools slots |
| `helpers/documents.py` | `load_documents()` — loads all 7 policy docs with metadata headers |
| `helpers/reducers.py` | `reduce_error_message()` — state reducer (keeps first non-empty error) |

For detailed agent graph flow, node specifications, and tool documentation, see [agent_architecture.md](agent_architecture.md).

### Services (`app/application/services/`)

| Module | Contents |
|--------|----------|
| `agent.py` | `AgentService` — receives `AgentRequest`, builds initial state, invokes graph, returns `PipelineResult` |
| `classifier.py` | `TicketClassifier` — KNN (k=1, cosine, `text-embedding-3-large`) loaded from pre-computed artefacts |

---

## Infrastructure Layer (`app/infrastructure/`)

External I/O adapters — framework, API clients, traceability. No business logic.

| Module | Contents |
|--------|----------|
| `settings.py` | `AppSettings` via pydantic-settings — loads from `.env`. 5 LLM configs + embeddings + Langfuse + app settings |
| `lifespan.py` | `lifespan()` — FastAPI lifespan context manager. Initialises LLM clients, classifier, Langfuse, compiles graph |
| `api/main.py` | `get_app()` — FastAPI factory with routers, global exception handler |
| `api/routers/agent.py` | `POST /v1/invoke` — main endpoint. Calls `AgentService.invoke()`, maps `PipelineError` to HTTP codes |
| `api/routers/health.py` | `GET /health` — health check |
| `api/dependencies/agent.py` | `get_agent_service()` — FastAPI `Depends()` that builds `AgentService` from `app.state` |
| `external/llm/client.py` | 5 factory functions: `get_router_llm()`, `get_ticket_process_llm()`, `get_process_llm()`, `get_output_guardrail_llm()`, `get_clarification_llm()` |
| `external/embeddings/client.py` | `get_embeddings_model()` — Azure OpenAI embeddings client |
| `external/traceability/langfuse.py` | `get_langfuse_handler()` — Langfuse callback handler (optional) |

---

## Startup Sequence

```
lifespan() →
  1. setup_llm()        → 5 AzureChatOpenAI instances on app.state
  2. setup_classifier()  → TicketClassifier with embeddings model
  3. setup_traceability() → Langfuse handler (non-critical)
  4. setup_graph()       → build_graph() → compiled StateGraph
```

Each LLM instance is fully independent (own endpoint, API key, deployment, api_version) allowing per-node model selection.

---

## Request Lifecycle

```
HTTP POST /v1/invoke
  → FastAPI validates AgentRequest (Pydantic)
  → get_agent_service() builds AgentService from app.state
  → AgentService.invoke():
      1. _prepare_input() → builds initial AgentState with messages + metadata
      2. graph.ainvoke()  → LangGraph executes the compiled DAG
      3. _process_result() → extracts PipelineResult or raises PipelineError
  → Router maps result to AgentResponse (200) or error (422/500)
```

---

## Key Files Map

| Purpose | Path |
|---------|------|
| Entrypoint | `app/main.py` |
| FastAPI factory | `app/infrastructure/api/main.py` |
| Settings | `app/infrastructure/settings.py` |
| Lifespan | `app/infrastructure/lifespan.py` |
| Graph builder | `app/application/agent/builder.py` |
| Agent state | `app/application/agent/state.py` |
| Nodes | `app/application/agent/nodes/` |
| Routing functions | `app/application/agent/nodes/routing.py` |
| Prompts | `app/application/agent/prompts/prompts.py` |
| Tools | `app/application/agent/tools/` |
| Document loader | `app/application/agent/helpers/documents.py` |
| ML classifier | `app/application/services/classifier.py` |
| Structured outputs | `app/domain/entities/structured_output/` |
| LLM client factories | `app/infrastructure/external/llm/client.py` |
| Internal documents | `data/docs/` |
