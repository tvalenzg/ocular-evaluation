# Technical Reflection

## What is the most fragile part of the solution?

**The ML classifier's confidence score is not generalisable.**

The `confidence_type` score is derived from cosine distance to the nearest neighbour: `1.0 - distance`. With only 10 training examples, this confidence is meaningful *within the training distribution* — it tells us how close a new ticket is to a known example — but it says nothing about the real probability that the predicted label is correct. A ticket could land at cosine distance 0.08 from a `tracking_request` example (confidence 0.92) and still be a completely new category the system has never seen. The score reflects geometric proximity, not classification reliability.

I chose KNN specifically because of the extreme data constraint (10 samples, 6 classes, singletons). It was the right choice for this scenario: it requires no training, works with 1 example per class, and leverages pre-trained embedding quality. But in a production setting with adequate data (100+ examples per class), I would approach this differently:

- **Evaluate multiple model families**: logistic regression, SVM with RBF kernel, gradient boosted trees, and small fine-tuned transformers — each producing calibrated probability estimates rather than distance-based proxies.
- **Proper confidence calibration**: models like logistic regression or a fine-tuned classifier output softmax probabilities that, with enough data, can be calibrated (Platt scaling, isotonic regression) to answer "when the model says 0.80, it's correct 80% of the time."
- **Use an LLM for classification directly**: given the small corpus and the fact that all documents are already in context, an LLM-based classifier with structured output could predict `label_type` using the same reasoning it applies to priority and escalation. This would eliminate the need for a separate ML model entirely, at the cost of one additional LLM call (~$0.001 with GPT-4o-mini). I didn't take this path because the brief explicitly asks for an *"ML-based Decision Layer"* that demonstrates ML thinking — so the KNN serves both a functional and a pedagogical purpose.

The KNN classifier is *predictably* fragile: we know exactly when it fails (novel ticket types, ambiguous phrasing), and the cosine distance score reflects that uncertainty honestly. This predictability is an advantage over black-box models that might produce high confidence on out-of-distribution inputs.

**A secondary observation**: the LLM-generated `confidence_priority` and `confidence_escalation` scores are self-reported and not empirically calibrated. The floor rule (`min()` when any axis < 0.50) and the output guardrail (which re-reads documents to verify consistency) provide reasonable safeguards for a prototype, but production would benefit from collecting human-labelled decisions and measuring the correlation between reported and actual confidence. This is less critical than the classifier issue because the guardrail provides a second verification layer, and the system operates as a *copilot* (human-in-the-loop), not a fully autonomous agent.

---

## What I would not ship to production yet

### 1. The ML classifier with 10 training examples
It works as a proof of concept — 100% LOO accuracy and meaningful distance-based confidence — but 10 examples cannot cover the distribution of real-world ticket language. Production needs at minimum 50–100 examples per class, which would unlock proper model selection (beyond KNN), calibrated probability outputs, and reliable generalisation. The architecture already supports active learning (artifacts auto-regenerate from `tickets_train.jsonl`), so scaling up is a data collection problem, not an engineering one.

### 2. The LLM confidence scores
As noted above, `confidence_priority` and `confidence_escalation` are self-reported and not empirically calibrated. The guardrail and floor rule provide reasonable safeguards for a copilot prototype, but production would benefit from collecting human-labelled decisions to validate these scores and potentially apply post-hoc calibration.

### 3. Direct document injection (no RAG)
With 7 documents totalling ~640 tokens, injecting everything into the system prompt is strictly superior to RAG: no retrieval latency, no chunking artifacts, no risk of missing a document the LLM needs. But this breaks at ~50 documents or ~10K tokens. The transition to RAG would require: a vector store, a chunking strategy that preserves document metadata (Version, Status, Effective date), and a retrieval step that fetches *all* conflicting versions of a policy — not just the top-k most similar chunks. The current metadata-header format (`### filename.md\n\n[full content]`) was designed to make this transition straightforward.

### 4. No authentication, rate limiting, or retry logic
The API has no auth layer, no request throttling, and no retry with backoff on LLM failures. These are standard production requirements that were omitted to keep the prototype focused on the AI/ML design rather than infrastructure plumbing. A production deployment would need: JWT or API-key auth, per-user rate limits (to bound LLM cost), and exponential backoff with circuit breaker on Azure OpenAI calls.

### 5. No persistent conversation memory
Multi-turn context is supported by passing `conversation_history` in each request, but there is no server-side memory store. The client must maintain and send the full history. For a production copilot, a session store (Redis, database) with conversation retrieval by `conversation_id` would be needed — especially if conversations span multiple browser sessions or devices.

---

## What I built with AI assistance and how I validated it

I used GitHub Copilot (Claude) as a pair programmer throughout the entire development process. The workflow was iterative: I designed the architecture and made the key decisions, then used Copilot to accelerate implementation, refactoring, testing, and documentation.

### Architecture and design
The hexagonal structure, the LangGraph node graph, and the decision to split ticket/knowledge processing into separate nodes were my design choices, driven by analysing the brief's requirements and the dataset. The split specifically came from observing that a single ReAct process node produced correct reasoning but failed to extract structured labels — a problem I diagnosed by running the 10 training tickets and comparing the raw outputs field by field.

### Prompts
I wrote the prompts based on the policy documents and brief constraints, iterating with Copilot to refine specific instructions (conflict resolution ordering, escalation format, citation requirements). The final prompts were validated against all 30 test queries — each output was reviewed for correct priority, correct escalation team, correct citations, and correct handling of deprecated vs active policies.

### Refactoring and implementation
Large refactors (the ticket/knowledge split affected 15+ files; the classifier artifact reorganisation affected paths across classifier.py, the generation script, tests, Dockerfile, and .gitignore) were executed by Copilot under my direction. Each refactor was verified by running the full test suite (55 unit tests) and the 30-query integration script.

### Tests and documentation
Tests were generated with Copilot and validated by execution — the test suite covers routing logic, domain models, tool computations, document loading, state reducers, guardrail state machine, and classifier artifacts. Documentation was drafted by Copilot and reviewed/edited by me for accuracy against the actual implementation.

### Validation methodology
Every significant change followed the same validation cycle:
1. Run `uv run pytest` — 55 unit tests must pass (offline, no API keys).
2. Run `uv run pytest -m integration` — 2 integration tests with real Azure OpenAI calls.
3. Run `uv run python scripts/test_queries.py --source all` — 30 queries across all intent paths, verify structured outputs field by field.
4. Verify that `label_type`, `label_priority`, and `label_human_escalation` accuracy remains 100% on the training set.

The design decisions (why KNN over fine-tuning, why not RAG, why only one tool, why the guardrail is the sole agentic component) are mine and I can defend each one — they're documented in [decisions.md](decisions.md) with explicit justification tied to the test requirements.
