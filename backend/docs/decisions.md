# Technical Decisions — Rationale

This document explains every significant architectural and engineering decision, with explicit justification tied to the test requirements.

---

## 1. Router replaces Input Guardrail

**Decision**: Merge the input guardrail and intent router into a single `router` node.

**Why**:
- The original architecture had two sequential LLM calls: guardrail (validate input) then router (classify intent).
- Both use the same cheap model (GPT-4o-mini) and can be resolved in a single structured output call.
- The `unsafe_input` and `out_of_scope` categories absorb what the guardrail checked (safety, domain relevance).

**Impact**: Saves ~300ms latency and ~$0.001 per request.

**Test alignment**: *"La latencia importa"*, *"El presupuesto es limitado"*.

---

## 2. No RAG — Documents injected directly in context

**Decision**: All 7 internal documents (~640 tokens total) are loaded at startup and injected in the process node's system prompt.

**Why**:
- The entire corpus is 640 tokens — less than 0.5% of the context window.
- RAG would add: 1 embedding API call (~200ms), vector store query (~50ms), chunking pipeline complexity — all to retrieve a subset of 640 tokens.
- **Chunking destroys critical metadata**: splitting documents separates content from its `Version`, `Status`, and `Effective date` headers. A chunk saying *"Pricing disputes must be routed to pricing operations"* loses the context that this comes from policy v2 (Active), not v1 (Deprecated).
- **Retrieval misses are silent failures**: the query *"Can pricing disputes be handled by the commercial team?"* needs simultaneous access to v1 (yes), v2 (no), pricing_notes_current (no), and pricing_notes_old (yes). A top-k=3 retriever could miss one, producing an incorrect answer.
- **Cross-referencing requires full context**: the test was designed to evaluate handling of contradictions and document versioning. The LLM must see all conflicting documents side by side.

**When RAG would be appropriate**: If the corpus exceeded ~50 documents or ~10K tokens, or if documents updated frequently requiring an indexing pipeline.

**Test alignment**: *"manejar ambigüedad, contradicciones y documentos desactualizados"*, FAQ: *"Should the assistant always use all tools? No."*

---

## 3. Only one tool: `escalate_case`

**Decision**: The only tool in the pipeline is `escalate_case`. The tool specs mention 5 tools (`search_docs`, `get_active_policy`, `classify_ticket`, `draft_response`, `escalate_case`), but we implement only one.

**Why each was excluded**:

| Tool | Decision | Reason |
|------|----------|--------|
| `search_docs` | Not needed | Corpus is 640 tokens — fully in context. A retrieval step would add ~250ms latency and an embedding API call to return documents the LLM already sees in its system prompt. |
| `get_active_policy` | Not needed | Returns only the highest-priority active policy for a topic. But the test requires cross-referencing deprecated vs active documents to detect contradictions (e.g., v1 says commercial team, v2 says pricing operations). A tool that hides deprecated docs would prevent the LLM from explaining *why* the answer changed. Full-context injection is strictly superior here. |
| `classify_ticket` | Deterministic node | Classification always runs for every ticket — no LLM decision about *whether* to classify. Implementing it as a graph node (not a tool) eliminates ~500ms tool-call overhead and ensures classification happens before the process node, not during a ReAct loop where it could be skipped or called multiple times. |
| `draft_response` | Implicit in process node | The process node already generates the response as its primary output — it has all 7 documents, the ML classification, and the conversation history. Adding a separate drafting tool would require serialising all that context into a tool call, adding a round-trip (~500ms), with no quality gain since the LLM already has everything it needs. |
| `escalate_case` | **Kept as tool** | Has side effects (registers escalation for human team). The LLM must decide *when* and *to whom* — this decision requires documentary evidence (escalation_policy.md) and cannot be predetermined. |

**Test alignment**: *"un flujo agentic que utilice una o más tools"* (fulfilled with escalate_case), *"Should the assistant avoid unnecessary tool calls? Yes."*

---

## 4. ML classifier predicts only `label_type`

**Decision**: The training data contains three labels (`label_type`, `label_priority`, `label_human_escalation`), but the KNN classifier predicts only `label_type` and a `confidence` score. Priority and escalation are determined by the LLM using documentary evidence.

**Why — data scarcity makes multi-label classification unreliable**:
- With only **10 training examples**, the distributions are heavily collapsed:
  - `label_priority`: low (4), high (4), medium (2) — only 3 classes with at most 4 samples each.
  - `label_human_escalation`: no (4), yes (6) — a binary split with marginal imbalance.
- These counts are **too low to learn decision boundaries** for priority or escalation. A KNN with k=1 would memorise individual examples rather than generalise (e.g., the single `temperature_exception` ticket is `high` priority, but the model can't learn the rule *"temperature breaches are urgent"* — it just memorises that one example).
- **Data augmentation is not viable**: paraphrasing 10 examples with an LLM would produce synthetic points that still cluster around the same embeddings. Techniques like SMOTE require continuous feature distributions and are undefined for label combinations this sparse. Any augmentation strategy would overfit to the augmentation model's biases rather than capturing real distributional patterns.
- **Multi-label correlation is undetermined**: with 10 samples, it's impossible to estimate whether `label_type` is correlated with `label_priority` (e.g., are all `pricing_dispute` tickets `medium`?). Training a multi-label or multi-output model on this data would produce spurious correlations.

**Why — priority and escalation are document-driven, not text-driven**:
- Priority rules are **explicitly written in the policy documents**: `escalation_policy.md` maps specific conditions to priority levels (*"Customs retention → High"*, *"SLA breach within 24h → High"*). A priority label should come from evaluating the ticket against these rules, not from pattern-matching against 10 memorised examples.
- Escalation rules similarly depend on documentary evidence: threshold confidence, SLA timelines, legal sensitivity. These are **business rules, not statistical patterns**.
- If the policies change (e.g., a new SLA matrix redefines what qualifies as "High" priority), the ML model would need retraining with new labels. But since the LLM reads the current documents, it automatically adapts to policy updates — just update the document, no retraining needed.

**The hybrid design**: ML answers *"what kind of ticket is this?"* (type classification — a semantic similarity task ideal for embeddings), while the LLM answers *"what should we do about it?"* (priority, escalation — a reasoning task over structured business rules). This separation plays to the strengths of each component.

**Test alignment**: *"ML-based Decision Layer — debe demostrar pensamiento de ML"*, *"Knowledge Reasoning — responda preguntas usando los documentos"*.

---

## 5. Three-axis confidence model

**Decision**: Confidence is measured on three independent axes (type, priority, escalation), aggregated using a mean with a conservative floor rule: if any single axis falls below 0.50, `overall = min(scores)` instead of `mean(scores)`.

**Why**:
- The active shipping policy v2 says: *"confidence is above 0.80 and supporting evidence is available"*. This refers to overall system confidence, not just type classification.
- A ticket could have `type_confidence=0.95` but if there’s no clear evidence for priority assignment (`priority_confidence=0.40`), the system shouldn’t auto-respond.
- The floor rule (`min` when any score < 0.50) is a safety net against LLM overconfidence: it ensures that a single dimension of genuine uncertainty forces escalation, rather than being averaged away.
- When all scores are ≥ 0.50, `mean` gives a balanced aggregate that doesn’t over-penalise slight differences across axes.
- Each axis is independently auditable: the API response includes all individual scores so operators can see exactly which dimension caused low confidence.

**Confidence sources**:
- `confidence_type`: Mathematical (cosine similarity from KNN) — objective
- `confidence_priority`: LLM self-assessment against documentary evidence — calibrated
- `confidence_escalation`: LLM self-assessment against documentary evidence — calibrated

**Test alignment**: *"escalar cuando la confianza sea insuficiente"*, escalation_policy: *"confidence score is below threshold"*.

---

## 6. Output guardrail is the only agentic component

**Decision**: Only the `output_guardrail` node has autonomous decision-making (ReAct loop with tools). All other nodes are deterministic single-shot steps.

**Why each node is NOT agentic**:
- **Router**: Always runs, single structured classification — no autonomy needed.
- **Classify**: Pure ML inference — no decisions.
- **Ticket process**: Single-shot structured output — the LLM fills a schema with all documents in context. No tool loop needed because the LLM already has everything it needs.
- **Knowledge process**: Single-shot free text — one LLM call with all documents in context.
- **Clarification**: Single-shot personalised prompt — no tools or reasoning loop.

**Why the guardrail IS agentic**: It must autonomously decide: (1) assess confidence by scoring the response, (2) call `calculate_overall_confidence` to aggregate, (3) call `get_confidence_threshold` to read the active policy threshold, (4) compare and decide pass-through or rejection. This multi-step reasoning with tool calls requires a ReAct loop.

**Concentrated autonomy is more controllable** than distributed autonomy. There's exactly one place where the LLM has freedom, making it easier to audit, debug, and constrain.

**Test alignment**: *"no quiere agentes por moda"*, *"autonomía justificada y controlada"*, *"por qué esa parte sí debe ser agentic, qué parte no debe ser agentic"*.

---

## 7. Output guardrail as ReAct quality gate with deterministic tools

**Decision**: The output guardrail uses a ReAct loop with two deterministic tools (`calculate_overall_confidence`, `get_confidence_threshold`) and one side-effect tool (`escalate_case`).

**Why tools instead of structured output**:
- The confidence aggregation formula (mean + floor rule) must be consistent and auditable — an LLM can't reliably compute `min(0.92, 0.85, 0.40)` in its head.
- The threshold must be read from the active policy document at runtime — hardcoding it would break when policies change.
- Making these operations tools means the LLM decides WHEN to assess confidence and WHAT scores to assign, but the CALCULATION is guaranteed correct.

**What the guardrail validates**:
1. Confidence in priority assignment (evidence-based score)
2. Confidence in escalation decision (evidence-based score)
3. Overall confidence vs policy threshold (deterministic comparison)
4. If below threshold: generates a brief policy-based rejection for the operator
5. If above threshold: passes through the process node's response unmodified

**Test alignment**: *"qué guardrails implementaste"*, *"escalar cuando la confianza sea insuficiente"*, *"abstenerse cuando no exista sustento suficiente"*.

---

## 8. KNN with k=1 and cosine distance

**Decision**: Use K-Nearest Neighbors with k=1, cosine distance metric, and Azure OpenAI `text-embedding-3-large` embeddings.

**Why**:
- **10 training examples** — too few for fine-tuning, neural networks, or even most classical ML algorithms.
- KNN with k=1 is the optimal choice: each of the 6 classes has 1-2 examples. With k>1, singleton classes (`temperature_exception`, `legal_sensitive`) would always be outvoted.
- Cosine distance is natural for high-dimensional embeddings (3072 dims).
- The model leverages the quality of pre-trained embeddings without requiring training data volume.
- **Leave-One-Out cross-validation** was used (10 folds, deterministic, maximises training data per fold).

**Artifacts saved** (not the sklearn model): raw embeddings + labels as NumPy/JSON. KNN is lazy — reconstruction is trivial and version-agnostic.

**Test alignment**: *"No es obligatorio entrenar un modelo complejo, pero sí debes demostrar pensamiento de ML"*.

---

## 9. Separate LLM instances per node

**Decision**: Each LLM-using node has its own fully independent Azure OpenAI client (endpoint, API key, deployment, api_version). There are 5 LLM instances: router, ticket_process, knowledge_process, output_guardrail, clarification.

**Why**:
- The guiding principle is **match model capability to task difficulty**: complex reasoning tasks use stronger (and more expensive) models, while simpler classification or templated tasks use cheaper, lower-latency models. This minimises both cost and latency without sacrificing quality where it matters.
  - Router + clarification: cheap model (GPT-4o-mini @ $0.15/$0.60 per 1M tokens) — intent classification and follow-up generation are straightforward tasks.
  - Ticket process + knowledge process: powerful model (GPT-4.1 @ $2.00/$8.00 per 1M tokens) — require nuanced reasoning over contradictory documents, evidence citation, and structured field extraction.
  - Output guardrail: mid-tier model (GPT-4.1-mini @ $0.40/$1.60 per 1M tokens) — needs tool-calling ability and threshold reasoning, but doesn't generate user-facing prose.
- Independent configuration allows swapping models per node without affecting others.
- Enables cost optimisation: expensive models only where reasoning quality matters.

**Real cost data (tracked with Langfuse)**:

Over **63 traced requests** (covering all intent paths: ticket, knowledge, clarification, rejection, and edge cases), the total model cost was **$0.217186**.

| Model | Tokens | Cost | Role |
|-------|--------|------|------|
| GPT-4.1 | 96.17K | $0.16708 | ticket_process, knowledge_process |
| GPT-4.1-mini | 223.57K | $0.04163 | output_guardrail (ReAct loop) |
| GPT-4o-mini | 49.13K | $0.00848 | router, clarification |

**Average cost per request**: $0.217186 / 63 = **$0.00345**

The guardrail produces the most tokens (tool calls + reasoning in the ReAct loop), but uses the cheapest capable model. The process nodes consume fewer tokens at higher per-token cost because they produce structured output in a single pass.

**Monthly cost projection** (based on real Langfuse data):
| Volume | Monthly cost |
|--------|--------------|
| 1,000 requests/month | **~$3.45** |
| 5,000 requests/month | **~$17.24** |
| 10,000 requests/month | **~$34.48** |
| 50,000 requests/month | **~$172.41** |
| 100,000 requests/month | **~$344.81** |

This is well within the constraint *"el presupuesto es limitado"*. Even at 100K requests/month the cost is under $350. A single-model approach using GPT-4.1 for all nodes would increase cost by ~3× (GPT-4.1's per-token cost is 5× higher than GPT-4o-mini for router/clarification, and 5× higher than GPT-4.1-mini for the guardrail).

**Test alignment**: *"El presupuesto es limitado"*, *"La latencia importa"*.

---

## 10. Confidence threshold from evidence, not hardcoded

**Decision**: The 0.80 confidence threshold is not a constant in the code. The LLM reads it from the policy documents during processing.

**Why**:
- Policy v1 (deprecated) has threshold 0.60. Policy v2 (active) has threshold 0.80.
- If the threshold were hardcoded, changing it would require a code deployment.
- By reading it from the documents, the system adapts when policies change — just update the document.
- This also demonstrates that the system correctly prioritises active over deprecated policies.

**Test alignment**: *"manejar documentos desactualizados"*, *"hay documentos contradictorios"*.

---

## 11. Document metadata preserved for conflict resolution

**Decision**: Each document is loaded with its full header (Version, Status, Effective date) visible to the LLM.

**Why**:
- The test deliberately includes conflicting documents:
  - `policy_v1_shipping.md` (Deprecated) vs `policy_v2_shipping.md` (Active)
  - `pricing_notes_old.md` (Outdated) vs `pricing_notes_current.md` (Active)
- For the LLM to correctly resolve conflicts, it must see the metadata.
- Format: `### filename.md\n\n[full content including headers]`

**Test alignment**: *"hay documentos contradictorios"*, *"hay documentos antiguos y vigentes"*.

---

## 12. Ticket / knowledge process split

**Decision**: Instead of a single `process` node handling both ticket classification and knowledge queries, the pipeline uses two dedicated nodes: `TicketProcessNode` (structured output) and `KnowledgeProcessNode` (free text).

**Why**:
- Tickets require deterministic label extraction (`label_type`, `label_priority`, `label_human_escalation`, `text`) — these must be present in the API response as structured fields. A free-text ReAct node produced correct reasoning but did not guarantee field extraction.
- Knowledge queries need free-text prose with citations — forcing them into a rigid schema would degrade quality.
- Splitting allows each node to have a tailored prompt and output format without compromises.
- No tool loop is needed for either node: all 7 documents are in the system prompt already. The only decisions requiring tools (confidence assessment) live in the guardrail.

**Citation strategy**: Both prompts mandate document citations as a first-class requirement. The knowledge process prompt instructs the LLM to cite document names and reference specific policy versions when presenting evidence. The ticket process prompt requires a `justification` field with evidence-based reasoning. This approach embeds citations directly in the LLM's generation task rather than post-processing, since the LLM already sees all documents with their filenames as section headers.

**Action suggestion**: The system suggests actions through structured fields rather than a fixed action taxonomy. For tickets, the output guardrail produces an `action` field (`auto_respond` or `escalate`) based on the deterministic confidence comparison. For knowledge queries, the same mechanism applies. This binary, evidence-driven action design avoids an open-ended "suggest anything" pattern — every action is directly traceable to a confidence score and a policy threshold.

**Impact**: `label_priority` accuracy went from **0% to 100%** after this split, because the structured output schema forces the LLM to fill every field.

**Test alignment**: *"clasificar solicitudes entrantes"*, *"sugerir una acción"*, *"citar o mostrar fragmentos relevantes"*, *"responder preguntas con sustento en evidencia"*.

---

## 13. Clarification node for ambiguous input

**Decision**: A dedicated `clarification_needed` intent and `ClarificationNode` handles vague or incomplete user input instead of rejecting it or forcing classification.

**Why**:
- The brief explicitly states *"los usuarios preguntan mal"*. Rejecting ambiguous input is a poor user experience.
- The clarification node generates a personalised follow-up question based on the user's message and conversation history.
- It uses a cheap model (GPT-4o-mini) and exits directly to END — no guardrail needed since clarifications are low-risk.

**Test alignment**: *"Los usuarios preguntan mal"*, *"manejar ambigüedad"*.

---

## 14. Conversation history support

**Decision**: The API accepts an optional `conversation_history` field (list of `{role, content}` messages) that is prepended to the LLM context for multi-turn interactions.

**Why**:
- The brief describes an *"Operations AI Copilot"* — an interactive tool, not a batch processor. Operators may follow up on previous responses or refine ambiguous queries.
- The **router** sees the full conversation to classify intent in context (e.g., a follow-up *"and what about the priority?"* after a ticket query).
- The **process nodes** see the full conversation to generate context-aware responses that don't repeat information.
- The **ML classifier** (KNN) intentionally sees only `input_text` — embeddings were trained on standalone messages, and conversation context would introduce distributional drift.
- History is passed as-is with no truncation. With the current corpus size (~640 tokens for documents), there is ample context window budget for conversation history. If history grew beyond ~50 turns, a truncation or summarisation strategy would be needed.

**Test alignment**: *"Operations AI Copilot para uso interno"* implies interactive, multi-turn use.

---

## 15. Evaluation approach

**Decision**: Evaluation combines two complementary strategies: an offline unit test suite (55 tests, no API keys) and a manual integration test script (30 queries across all scenarios).

**Why**:
- **Unit tests** validate deterministic correctness: routing logic, domain model schemas, tool computations, document loading, state reducers, and ML artifact integrity. These run in CI with zero cost and catch regressions instantly.
- **Integration tests** validate end-to-end quality: the 30-query test script (`scripts/test_queries.py`) sends the full `tickets_train.jsonl`, `tickets_test.jsonl`, `sample_queries.md`, and custom edge cases through the live API, covering all 5 intent paths. Each response is printed with structured labels, confidence scores, and citations for manual review.
- **Why manual review for integration**: LLM outputs are non-deterministic. Asserting exact string matches would produce false failures. Instead, the structured output fields (`label_type`, `label_priority`, `action`, `overall_confidence`) provide deterministic checkpoints within the non-deterministic response.
- **Artifact auto-generation tests** (2 integration tests with real Azure calls) ensure the system can bootstrap from a clean clone — the most fragile deployment scenario.
- **Priority accuracy metric**: tracked before and after the ticket/knowledge split. The structured output schema improved `label_priority` accuracy from 0% to 100% on the training set — a concrete, measurable result that justified the architectural change.

**What is NOT evaluated** (and why):
- No automated LLM judge — adds cost, complexity, and its own error rate. With 30 queries, manual review is faster and more informative.
- No A/B testing — single-user prototype, not production traffic.
- No latency SLA tests — latency varies by Azure region and load; the per-node breakdown in Decision #9 provides sufficient estimates.

**Test alignment**: *"evaluación técnica seria"*, *"al menos 5 tests"*, *"explicación de evaluación"*.

---

## 16. Observability with structured logging and optional Langfuse

**Decision**: Two-tier observability: structured Python logging (always on) + optional Langfuse traceability (when credentials are configured).

**Why**:
- **Structured logging**: Every significant event is logged with context — classifier load (`{samples}`, `{k}`), LLM calls (node name, model), graph compilation, request lifecycle. Uses Python's `logging` module with a consistent format. Zero cost, zero external dependencies.
- **Langfuse integration**: When `LANGFUSE_*` environment variables are configured, a callback handler is attached to every LLM call. This provides token-level cost tracking, latency traces, and prompt/response inspection in the Langfuse UI — essential for debugging production issues.
- **Langfuse is optional** (non-critical): If credentials are missing or the service is unreachable, startup continues normally and logs a warning. The application never fails because of an observability dependency.
- **No custom metrics/dashboards**: For a prototype, structured logs + Langfuse traces provide sufficient observability. Production would add: response time percentiles, confidence score distributions, escalation rate trending, and error rate alerting.

**Test alignment**: *"logs básicos o trazas simples"*, *"observabilidad"*.

---

## Constraint coverage matrix

The brief defines 6 constraints: *"Debes explicar cómo tu sistema lidia con cada una."*

| # | Constraint | How addressed | Decisions |
|---|-----------|---------------|-----------|
| 1 | *El presupuesto es limitado* | Tiered model selection (cheap models for simple tasks), real cost tracked at $0.00345/req via Langfuse | #1, #3, #9 |
| 2 | *La latencia importa* | Router merges guardrail+routing into 1 call (−300ms), ML classifier runs locally (~200ms), no RAG retrieval step, no unnecessary tools | #1, #2, #3, #6 |
| 3 | *Hay documentos contradictorios* | All 7 docs injected with metadata (Version, Status, Effective date) so LLM sees both sides | #2, #10, #11 |
| 4 | *Hay documentos antiguos y vigentes* | Threshold read from active policy at runtime, not hardcoded; metadata headers preserved | #10, #11 |
| 5 | *Los usuarios preguntan mal* | Dedicated clarification intent + node; router detects ambiguity before processing | #13, #14 |
| 6 | *La autonomía tiene riesgo* | Only the output guardrail is agentic; confidence floor rule forces escalation on uncertainty; all other nodes are deterministic | #5, #6, #7 |
