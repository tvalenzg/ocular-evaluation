# Risks and Limitations

## Known Limitations

### 1. ML classifier has minimal training data
- Only 10 training examples across 6 classes.
- Two classes (`temperature_exception`, `legal_sensitive`) have a single example each.
- Adversarial or ambiguous inputs may produce low confidence but still incorrect `label_type`.
- **Mitigation**: The three-axis confidence model catches this — if type confidence is low, overall confidence drops and the system escalates.

### 2. LLM confidence self-assessment is not calibrated
- `confidence_priority` and `confidence_escalation` are LLM self-reported scores, not mathematically derived.
- LLMs tend to be overconfident — they may report 0.85 when actual certainty is lower.
- **Mitigation**: The output guardrail validates `confidence_consistent` — whether the scores match the evidence cited. Additionally, applying `min()` for overall confidence partially counters overconfidence.

### 3. Small document corpus limits generalisability
- Only 7 documents covering shipping, pricing, escalation, and SLA.
- Real production systems would have hundreds of documents across many domains.
- The direct context injection approach doesn't scale beyond ~50 documents.
- **Mitigation**: Architecture is designed so the document loader can be swapped for a RAG retriever when corpus grows.

### 4. Limited conversation memory
- Multi-turn context is supported via `conversation_history` in the request — previous turns are injected as messages and available to the router and process nodes.
- However, there is no persistent memory store. Each request must include the full conversation history explicitly.
- The ML classifier (KNN) only sees the standalone `input_text`, not conversation history (by design — embeddings were trained on single messages).
- **Mitigation**: The `conversation_id` field supports future implementation of server-side memory retrieval.

### 5. Prompt injection surface
- The router node validates `unsafe_input` but uses a single-shot LLM classification.
- Sophisticated prompt injection attempts may be classified as `ticket` or `knowledge_query`.
- **Mitigation**: The output guardrail provides a second layer of validation. In production, dedicated prompt injection detection should be added.

---

## What I would NOT ship to production yet

1. **The confidence calibration**: LLM self-reported confidence needs empirical validation against ground truth before trusting it for automated decisions.

2. **The ML classifier as-is**: 10 examples is a proof of concept. Production needs continuous learning from labeled tickets.

3. **No rate limiting or auth**: The API has no authentication or rate limiting. Required before any deployment.

4. **No retry logic**: If an LLM call fails, the request fails. Production needs retry with exponential backoff.

5. **Single document snapshot**: Documents are loaded at startup. Production needs a mechanism to reload when policies change without restarting the service.

---

## Improvements with one additional week

1. **Evaluation suite**: Automated test harness running all sample queries with assertion on expected outputs (priority, escalation team, action).
2. **Confidence calibration**: Run 50+ tickets through the system, collect self-reported vs actual correctness, and add a calibration layer.
3. **Streaming responses**: Use LangGraph streaming to return partial results as the agent reasons.
4. **Document versioning service**: Hot-reload documents from a versioned store (S3, database) without restart.
5. **Expanded ML training**: Active learning pipeline — classify → human validates → retrain embeddings.
6. **Observability dashboard**: Langfuse traces visualised in a dashboard showing per-node latency, confidence distributions, and escalation rates.
