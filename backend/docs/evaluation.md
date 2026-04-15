# Evaluation Strategy

## Test Coverage

### Unit tests (`tests/`)

The project includes **55 unit tests** and **2 integration tests**. Unit tests run without external services (no LLM calls, no API keys). Integration tests require Azure OpenAI credentials.

```bash
# Unit tests (default)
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

### Integration tests (manual — `scripts/test_queries.py`)

- End-to-end graph invocation across 30 queries (10 tickets, 10 knowledge, 10 edge cases including conversations)
- Ticket flow: router → classify → ticket_process → output_guardrail
- Knowledge flow: router → knowledge_process → output_guardrail
- Clarification flow: router → clarification → END
- Rejection flow: router → END (out_of_scope, unsafe_input)

---

## Test Results

### Full suite (30 queries)

| Metric | Result |
|--------|--------|
| Total success rate | 30/30 (100%) |
| `label_type` accuracy | 10/10 tickets correct |
| `label_priority` accuracy | 10/10 tickets correct |
| Escalation decisions | All correct per escalation policy |
| Average latency | ~7s (ticket), ~4s (knowledge), ~0.5s (rejection) |

### Sample query evaluation (6 required demo cases)

| # | Query | Tests |
|---|-------|-------|
| 1 | Pricing disputes by commercial team? | Policy conflict (v1 says commercial, v2 says pricing_operations). Active policy must override. |
| 2 | Legal compensation for missed shelf? | No policy covers compensation amounts → abstain and escalate to compliance. |
| 3 | Customer angry about price change | Ticket classification as `pricing_dispute`, medium priority, escalate to pricing_operations. |
| 4 | Invoice copy from last year | Simple `document_request`, low priority, no escalation. |
| 5 | Temperature deviation in reefer | `temperature_exception`, high priority, mandatory escalation per policy v2 + escalation policy. |
| 6 | Answer when info incomplete? | Knowledge query → cites FAQ Internal, explains uncertainty communication policy. |

---

## Confidence Model Validation

For each ticket, verify:
1. `confidence_type` from ML is reasonable (>0.70 for clear cases)
2. `confidence_priority` correlates with evidence specificity (explicit SLA rule → high, no rule → low)
3. `confidence_escalation` correlates with escalation policy match
4. `overall_confidence` computed by `calculate_overall_confidence` tool (mean, or min if any < 0.50)
5. `applied_threshold` read from active shipping policy (0.80)
6. Action follows rule: `overall < threshold → escalate/abstain`

---

## Cost Estimation

### Real cost data (Langfuse)

Over **63 traced requests** (all intent paths), total model cost: **$0.217186**.

| Model | Tokens | Cost | Role |
|-------|--------|------|------|
| GPT-4.1 | 96.17K | $0.16708 | ticket_process, knowledge_process |
| GPT-4.1-mini | 223.57K | $0.04163 | output_guardrail (ReAct loop) |
| GPT-4o-mini | 49.13K | $0.00848 | router, clarification |

**Average cost per request**: $0.217186 / 63 = **$0.00345**

### Monthly projection

| Volume | Monthly cost |
|--------|--------------|
| 1,000 requests/month | ~$3.45 |
| 10,000 requests/month | ~$34.48 |
| 100,000 requests/month | ~$344.81 |

See [decisions.md — #9](decisions.md) for the full cost breakdown and model selection rationale.

**Cost optimisation levers**:
- Router + clarification use GPT-4o-mini (~10x cheaper than GPT-4.1)
- ML classifier runs locally (no LLM call for type prediction)
- Documents pre-loaded in context (no retrieval embedding calls)
- Ticket classification requires one embedding call per query (~$0.13/1M tokens)
- Guardrail uses GPT-4.1-mini (cheaper than full GPT-4.1)
