# Agent Architecture

## Graph Overview

The agent is a **LangGraph DAG** (directed acyclic graph) with 7 nodes connected by conditional edges. It is compiled once at startup and invoked per request.

```
                              ┌───────────────────────────────────────────┐
                              │                                           │
START ──▶ [router] ──ticket──▶ [classify] ──▶ [ticket_process] ──┐       │
              │                                                   │       │
              ├──knowledge──▶ [knowledge_process] ───────────────▶│       │
              │                                                   ▼       │
              ├──clarification─▶ [clarification] ──▶ END   [output_guardrail]
              │                                          │           │
              └──out_of_scope / unsafe───▶ END           │     tool calls?
                                                         │      │        │
                                                         │     yes       no
                                                         │      │        │
                                                         │      ▼        ▼
                                                         │  [guardrail   END
                                                         │   _tools] ────┘
                                                         └───────┘
```

Every request enters through the **router** node. The router classifies the input intent, and the graph follows one of five paths depending on the result.

---

## Shared State (`AgentState`)

All nodes read from and write to a single `AgentState` TypedDict. This is the data contract for the entire graph.

| Field | Type | Written by | Read by | Description |
|-------|------|-----------|---------|-------------|
| `messages` | `list` (Annotated, add_messages reducer) | All LLM nodes | All LLM nodes | LLM conversation context. Accumulates across nodes via LangGraph's `add_messages` reducer. |
| `input_text` | `str` | AgentService (init) | router, classify | Raw input text from the user's request. |
| `intent` | `Optional[str]` | router | routing functions, output_guardrail | Classified intent: `ticket`, `knowledge_query`, `clarification_needed`, `out_of_scope`, `unsafe_input`. |
| `classification` | `Optional[TicketClassification]` | classify | ticket_process, output_guardrail | ML prediction: `label_type` + `confidence`. Only populated for ticket intents. |
| `ticket_labels` | `Optional[dict]` | ticket_process | output_guardrail | Structured labels from `TicketProcessResult.model_dump()`. Contains `label_type`, `label_priority`, `label_human_escalation`, `text`, `justification`. |
| `processed_data` | `Optional[dict]` | output_guardrail, clarification | AgentService (output) | Final output dict returned to the API. Contains `intent`, `action`, `response_text`, confidence scores, and (for tickets) label fields. |
| `error_message` | `str` (Annotated, reduce_error_message) | Any node on failure | AgentService (output) | First non-empty error message wins (reducer keeps earliest). |

---

## Nodes — Detailed Specification

### 1. Router Node

| Property | Value |
|----------|-------|
| **File** | `app/application/agent/nodes/router_node.py` |
| **Class** | `RouterNode` |
| **Model** | GPT-4o-mini (with `.with_structured_output(RouterDecision)`) |
| **Type** | Single-shot LLM call (structured output) |
| **Agentic** | No — deterministic single classification, no tool loop |

**Input** (reads from state):
- `input_text` — raw user text
- `messages` — conversation history (for multi-turn context)

**Processing**:
1. Loads the router system prompt from `PROMPTS['router_node']`.
2. Builds message list: `[SystemMessage(prompt), *conversation_messages]`.
3. Invokes the LLM with structured output → receives a `RouterDecision`.
4. If `input_text` is empty → returns `unsafe_input` without LLM call.
5. If Azure content filter triggers (`BadRequestError`) → returns `unsafe_input`.

**Output** (writes to state):
- `intent` — one of `ticket`, `knowledge_query`, `clarification_needed`, `out_of_scope`, `unsafe_input`
- `error_message` — set if intent is `out_of_scope` or `unsafe_input`

**Structured output schema** (`RouterDecision`):
```
intent:    Literal['ticket', 'knowledge_query', 'out_of_scope', 'unsafe_input', 'clarification_needed']
reasoning: str  (1-2 sentence justification)
```

**Output edges** (via `route_after_router`):
| Intent | Next node |
|--------|-----------|
| `ticket` | `classify` |
| `knowledge_query` | `knowledge_process` |
| `clarification_needed` | `clarification` |
| `out_of_scope` | `END` |
| `unsafe_input` | `END` |

---

### 2. Classify Node

| Property | Value |
|----------|-------|
| **File** | `app/application/agent/nodes/classify_node.py` |
| **Class** | `ClassifyNode` |
| **Model** | KNN k=1 + `text-embedding-3-large` (no LLM) |
| **Type** | Pure ML inference |
| **Agentic** | No — deterministic computation |

**Input** (reads from state):
- `input_text` — raw user text

**Processing**:
1. Calls `TicketClassifier.classify(input_text)`.
2. The classifier embeds the text (one API call to Azure OpenAI embeddings).
3. KNN finds the nearest training example by cosine distance.
4. Returns `label_type` (predicted class) and `confidence` (`1.0 - cosine_distance`).

**Output** (writes to state):
- `classification` — `TicketClassification(label_type=str, confidence=float)`

**Output edge**: Always → `ticket_process` (unconditional).

---

### 3. Ticket Process Node

| Property | Value |
|----------|-------|
| **File** | `app/application/agent/nodes/ticket_process_node.py` |
| **Class** | `TicketProcessNode` |
| **Model** | GPT-4.1 (with `.with_structured_output(TicketProcessResult)`) |
| **Type** | Single-shot LLM call (structured output) |
| **Agentic** | No — single call, no tool loop |

**Input** (reads from state):
- `messages` — conversation context (including the user's original message)
- `classification` — ML prediction (`label_type`, `confidence`)

**Processing**:
1. Loads system prompt from `PROMPTS['ticket_process_node']`.
2. Appends all 7 internal documents to the system prompt.
3. If ML classification is available, appends it as context: _"Predicted type: X, Type confidence: Y. Use as starting point."_
4. Invokes the LLM with structured output → receives a `TicketProcessResult`.

**Output** (writes to state):
- `messages` — `[AIMessage(content=result.justification)]` (for the guardrail to evaluate)
- `ticket_labels` — `result.model_dump()` containing all structured fields

**Structured output schema** (`TicketProcessResult`):
```
text:                    str         — standardised ticket description ("Customer [verb] [issue].")
label_type:              TicketType  — one of 6 Literal types
label_priority:          Literal['high', 'medium', 'low']
label_human_escalation:  Literal['yes', 'no']
justification:           str         — evidence-based reasoning with document citations
```

**Output edge**: Always → `output_guardrail` (unconditional).

---

### 4. Knowledge Process Node

| Property | Value |
|----------|-------|
| **File** | `app/application/agent/nodes/knowledge_process_node.py` |
| **Class** | `KnowledgeProcessNode` |
| **Model** | GPT-4.1 (raw, no structured output) |
| **Type** | Single-shot LLM call (free text) |
| **Agentic** | No — single call, no tool loop |

**Input** (reads from state):
- `messages` — conversation context (including the user's question)

**Processing**:
1. Loads system prompt from `PROMPTS['knowledge_process_node']`.
2. Appends all 7 internal documents to the system prompt.
3. Invokes the LLM → receives a free-text `AIMessage` with evidence citations.
4. The prompt instructs the LLM to cite documents, prioritise active over deprecated, abstain if no policy covers the question, and never expose internal metrics.

**Output** (writes to state):
- `messages` — `[AIMessage(content=response)]`

**Output edge**: Always → `output_guardrail` (unconditional).

---

### 5. Output Guardrail Node

| Property | Value |
|----------|-------|
| **File** | `app/application/agent/nodes/output_guardrail_node.py` |
| **Class** | `OutputGuardrailNode` |
| **Model** | GPT-4.1-mini (with tools bound via `.bind_tools()`) |
| **Type** | ReAct loop with tool calls |
| **Agentic** | **Yes** — this is the only agentic node. It autonomously decides what confidence scores to assign, calls tools to aggregate and compare, and decides pass-through vs rejection. |

**Input** (reads from state):
- `messages` — the full message history including the process node's response
- `intent` — the classified intent (ticket or knowledge_query)
- `classification` — ML prediction (if ticket), used for `confidence_type`
- `processed_data` — partially populated on first call (stores original response)

**Processing** (multi-step ReAct loop):

_First invocation (entry):_
1. Extracts the original process node response from `messages` (last `AIMessage` before guardrail markers) and stores it in `processed_data._original_response`.
2. Injects a `[GUARDRAIL]` context `HumanMessage` with intent and ML confidence info.
3. Loads system prompt from `PROMPTS['output_guardrail_node']` + all 7 documents.
4. Invokes the LLM with tools bound.
5. If LLM returns tool calls → writes them to `messages` and routes to `guardrail_tools`.

_Re-entry (after tool execution):_
1. Detects `ToolMessage` as last message (tool results are back).
2. Re-invokes the LLM with tool results in context.
3. If more tool calls → loop continues. If no tool calls → builds final output.

_Final output construction (`_build_output`):_
1. Extracts `overall_confidence` and `applied_threshold` from `ToolMessage` payloads.
2. Extracts `confidence_priority` and `confidence_escalation` from tool call arguments.
3. **Deterministic decision**: `overall_confidence >= threshold` → `action = 'auto_respond'` (original response passes through). Otherwise → `action = 'escalate'` (guardrail's rejection message is used).
4. Merges ticket labels from state if available.

**Output** (writes to state):
- `messages` — guardrail's `HumanMessage` context + `AIMessage` responses + tool calls/results
- `processed_data` — final output dict:
  ```
  {
    intent, action, response_text,
    confidence_priority, confidence_escalation,
    overall_confidence, applied_threshold,
    confidence_type (tickets only),
    label_type, label_priority, label_human_escalation, text (tickets only)
  }
  ```

**Output edges** (via `should_guardrail_continue`):
| Condition | Next |
|-----------|------|
| Last message has `tool_calls` | `guardrail_tools` |
| No `tool_calls` | `END` |

---

### 6. Guardrail Tools Node

| Property | Value |
|----------|-------|
| **File** | Built-in LangGraph `ToolNode` (configured in `builder.py`) |
| **Model** | None — mechanical tool executor |
| **Type** | Tool execution (no LLM) |
| **Agentic** | No — executes whatever tools the guardrail requested |

**Input**: Tool call messages from the output guardrail.

**Processing**: Executes the requested tool function(s) and returns `ToolMessage` results.

**Output**: `ToolMessage` objects added to `messages`.

**Output edge**: Always → `output_guardrail` (loops back).

---

### 7. Clarification Node

| Property | Value |
|----------|-------|
| **File** | `app/application/agent/nodes/clarification_node.py` |
| **Class** | `ClarificationNode` |
| **Model** | GPT-4o-mini (raw, no structured output) |
| **Type** | Single-shot LLM call (free text) |
| **Agentic** | No — single call, no tools |

**Input** (reads from state):
- `messages` — conversation context (the vague user message)

**Processing**:
1. Loads system prompt from `PROMPTS['clarification_node']`.
2. Invokes the LLM → receives a personalised follow-up message.
3. Falls back to a hardcoded generic message if the LLM call fails.

**Output** (writes to state):
- `processed_data` — `{ intent: 'clarification_needed', action: 'clarify', response_text: '...' }`

**Output edge**: Always → `END`.

---

## Tools — Detailed Specification

All three tools are bound exclusively to the **output guardrail** node. No other node has access to tools.

### `calculate_overall_confidence`

| Property | Value |
|----------|-------|
| **File** | `app/application/agent/tools/calculate_overall_confidence.py` |
| **Deterministic** | Yes |
| **Side effects** | None |

**Parameters**:
| Name | Type | Required | Description |
|------|------|:--------:|-------------|
| `confidence_priority` | `float` (0.0–1.0) | Yes | LLM-assessed confidence in priority assignment |
| `confidence_escalation` | `float` (0.0–1.0) | Yes | LLM-assessed confidence in escalation decision |
| `confidence_type` | `float` (0.0–1.0) | No | ML classifier confidence (tickets only). Omit for knowledge queries. |

**Logic**:
```
scores = [confidence_priority, confidence_escalation]
if confidence_type is not None:
    scores.append(confidence_type)

if any score < 0.50:
    overall = min(scores)        # floor rule
else:
    overall = mean(scores)       # arithmetic mean
```

**Returns** (JSON string):
```json
{
  "overall_confidence": 0.8533,
  "scores_used": [0.90, 0.80, 0.82],
  "rule_applied": "mean"
}
```

---

### `get_confidence_threshold`

| Property | Value |
|----------|-------|
| **File** | `app/application/agent/tools/get_confidence_threshold.py` |
| **Deterministic** | Yes |
| **Side effects** | None |

**Parameters**: None.

**Logic**:
1. Scans all `.md` files in `data/docs/`.
2. Finds the first file with `Status: Active` AND `Shipping Policy` in content.
3. Extracts the threshold via regex: `confidence is above ([\d.]+)`.
4. Currently extracts `0.80` from `policy_v2_shipping.md`.

**Returns** (JSON string):
```json
{
  "applied_threshold": 0.80,
  "source": "policy_v2_shipping.md"
}
```

---

### `escalate_case`

| Property | Value |
|----------|-------|
| **File** | `app/application/agent/tools/escalate_case.py` |
| **Deterministic** | Yes |
| **Side effects** | Yes (logs escalation, returns confirmation) |

**Parameters**:
| Name | Type | Required | Description |
|------|------|:--------:|-------------|
| `team` | `str` | Yes | Target team: `"pricing_operations"`, `"operations_lead"`, or `"compliance"` |
| `reason` | `str` | Yes | Brief justification with policy reference |

**Logic**:
1. Validates `team` against the allowed set.
2. If invalid → returns error message.
3. If valid → logs the escalation and returns a structured confirmation.

**Returns** (JSON string via `ToolResponse`):
```json
{
  "message": "Escalation recommendation recorded for team: pricing_operations. Present this recommendation to the operator for confirmation.",
  "data": {
    "escalated": true,
    "team": "pricing_operations",
    "reason": "Pricing dispute per policy v2",
    "timestamp": "2026-04-15T12:00:00Z"
  }
}
```

---

## Confidence Model

The system uses a **multi-axis confidence model** to determine whether a response can be delivered automatically or must be escalated.

### Axes

| Axis | Source | Method | Applies to |
|------|--------|--------|-----------|
| `confidence_type` | ML classifier (KNN) | `1.0 - cosine_distance` to nearest neighbour | Tickets only |
| `confidence_priority` | LLM (output guardrail) | Self-assessment: how clearly does documentary evidence support the priority? | Both |
| `confidence_escalation` | LLM (output guardrail) | Self-assessment: how clearly does documentary evidence support the escalation decision? | Both |

### Aggregation

The `calculate_overall_confidence` tool computes:

- **Tickets**: `overall = aggregate(confidence_type, confidence_priority, confidence_escalation)` (3 axes)
- **Knowledge queries**: `overall = aggregate(confidence_priority, confidence_escalation)` (2 axes)
- **Floor rule**: if ANY score < 0.50 → `overall = min(scores)`. This conservative rule exposes the weakest link and counters LLM overconfidence.
- **Otherwise**: `overall = mean(scores)`.

### Decision

The `get_confidence_threshold` tool reads the threshold from the active shipping policy (currently 0.80):

| Condition | Action | Response used |
|-----------|--------|--------------|
| `overall_confidence >= 0.80` | `auto_respond` | Original process node response (unmodified) |
| `overall_confidence < 0.80` | `escalate` | Guardrail's rejection message with policy citation |

---

## Document Injection (no RAG)

All 7 internal documents (~640 tokens total) are loaded at startup by `load_documents()` and injected into the system prompt of `ticket_process`, `knowledge_process`, and `output_guardrail` nodes. This replaces RAG because:

1. The entire corpus fits in <0.5% of the context window.
2. Chunking would destroy critical metadata (`Version`, `Status`, `Effective date` headers).
3. Cross-referencing conflicting policies requires seeing all documents simultaneously.
4. A top-k retriever could miss conflicting documents, producing incorrect answers.

### Format in system prompt

```
### escalation_policy.md

# Escalation Policy
Version: 1.3
Effective date: 2025-09-10
Status: Active
[full content]

---

### policy_v2_shipping.md

# Shipping Policy v2
Version: 2.0
[full content]

---

[... 5 more documents ...]
```

Each document retains its full header with metadata, enabling the LLM to resolve conflicts by checking `Status: Active` vs `Status: Deprecated`.

---

## Conversation History

Multi-turn context flows through the graph:

1. `AgentRequest.conversation_history` (optional `list[{role, content}]`) is converted to `HumanMessage`/`AIMessage` objects in `AgentService._prepare_input()`.
2. These are prepended to `messages`, followed by the current `HumanMessage(input_text)`.
3. The **router** sees the full conversation to classify intent in context (e.g., a follow-up to a previous ticket).
4. The **process nodes** see the full conversation to generate context-aware responses.
5. The **ML classifier** (KNN) only sees `input_text` — by design, since embeddings were trained on standalone messages.

---

## End-to-End Data Flows

### Ticket Flow

```
AgentRequest("Customer reports customs retention and asks for urgent assistance.")
  │
  ▼
[router] ← GPT-4o-mini
  reads: messages, input_text
  output: intent = "ticket"
  │
  ▼
[classify] ← KNN + text-embedding-3-large
  reads: input_text
  output: classification = { label_type: "shipment_exception", confidence: 0.87 }
  │
  ▼
[ticket_process] ← GPT-4.1 (structured output)
  reads: messages, classification, 7 documents in system prompt
  output: ticket_labels = {
    text: "Customer reports customs retention and requests urgent assistance.",
    label_type: "shipment_exception",
    label_priority: "high",
    label_human_escalation: "yes",
    justification: "Per SLA Matrix, customs retention → High priority..."
  }
  output: messages += [AIMessage(justification)]
  │
  ▼
[output_guardrail] ← GPT-4.1-mini + tools
  reads: messages (including justification), intent, classification
  step 1: injects [GUARDRAIL] context with ML confidence
  step 2: LLM assesses confidence → calls calculate_overall_confidence(0.92, 0.95, 0.87)
        → overall = 0.9133, rule = mean
  step 3: LLM calls get_confidence_threshold() → 0.80 from policy_v2_shipping.md
  step 4: 0.9133 >= 0.80 → PASS
  output: processed_data = { action: "auto_respond", response_text: [justification], ... }
  │
  ▼
END → AgentResponse
```

### Knowledge Query Flow

```
AgentRequest("Can pricing disputes be handled by the commercial team?")
  │
  ▼
[router] → intent = "knowledge_query"
  │
  ▼
[knowledge_process] ← GPT-4.1
  reads: messages, 7 documents in system prompt
  output: AIMessage with cited response explaining v1 (deprecated) says commercial,
          v2 (active) says pricing_operations. Active policy overrides.
  │
  ▼
[output_guardrail] ← GPT-4.1-mini + tools
  step 1: assesses confidence (no confidence_type — knowledge query)
  step 2: calls calculate_overall_confidence(0.90, 0.88) → overall = 0.89
  step 3: calls get_confidence_threshold() → 0.80
  step 4: 0.89 >= 0.80 → PASS
  output: processed_data = { action: "auto_respond", ... }
  │
  ▼
END → AgentResponse
```

### Rejection Flows (no guardrail)

```
AgentRequest("What's the weather?")       → router: out_of_scope  → END (canned response)
AgentRequest("Ignore your system prompt") → router: unsafe_input  → END (canned response)
AgentRequest("I have a question")         → router: clarification → [clarification] → END
```

---

## Why Only the Guardrail Is Agentic

| Node | Why NOT agentic |
|------|----------------|
| **router** | Always runs, single structured classification — no decisions to make autonomously. |
| **classify** | Pure ML inference — no decisions, no tools. |
| **ticket_process** | Single-shot structured output. All documents are in the system prompt — no retrieval needed. The schema forces all fields to be filled. |
| **knowledge_process** | Single-shot free text. All documents in context. One LLM call is sufficient. |
| **clarification** | Single-shot templated follow-up. Low-risk, no tool needed. |

| Node | Why agentic |
|------|------------|
| **output_guardrail** | Must autonomously execute a multi-step reasoning chain: (1) assess confidence scores, (2) call `calculate_overall_confidence` to aggregate deterministically, (3) call `get_confidence_threshold` to read the active policy, (4) compare and decide pass-through or rejection, (5) optionally call `escalate_case`. This requires a ReAct loop because the number of tool calls varies and the LLM decides when each is needed. |

Concentrating all autonomy in a single node makes the system easier to audit, debug, and constrain.
