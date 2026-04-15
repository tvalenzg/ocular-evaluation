# Demo

This folder contains the output artifacts from the demo runner script.

## Purpose

The demo script (`scripts/demo.py`) runs a curated set of scenarios against the live API, covering all four cases required by the brief:

1. **Successful auto-response** — standard tickets correctly classified, labelled, and auto-resolved.
2. **Ambiguous / clarification** — vague or minimal input that triggers a follow-up question.
3. **Escalation** — cases involving temperature-sensitive, legal, or customs-related cargo that must be escalated to the appropriate human team.
4. **Document conflict / policy versioning** — questions where deprecated and active policies contradict each other, requiring the system to cite both and follow the current policy.

Additionally, the script includes:

5. **Out-of-scope / unsafe input** — off-topic questions and prompt injection attempts, rejected appropriately.
6. **Multi-turn conversation** — a 3-turn thread demonstrating context memory across turns (vague start → detailed ticket → SLA follow-up referencing previous context).

## Scenarios

| # | Scenario | Query summary | What to observe |
|---|----------|--------------|-----------------|
| 1 | Successful | Tracking request (ETA) | `tracking_request`, low priority, auto-respond |
| 2 | Successful | Invoice copy request | `document_request`, low priority, auto-respond |
| 3 | Successful | SLA priority levels (knowledge) | Knowledge query directly answered by `sla_matrix.md`, auto-respond |
| 4 | Ambiguous | "Amount changed" (vague) | Clarification node triggers, asks for details |
| 5 | Ambiguous | "Invoice." (minimal) | Too short to classify, requests more information |
| 6 | Escalation | Temperature deviation (reefer) | `temperature_exception`, high priority, escalate to operations lead |
| 7 | Escalation | Contract/liability question | `legal_sensitive`, high priority, escalate to compliance |
| 8 | Escalation | Customs retention | `shipment_exception`, high priority, escalate to operations lead |
| 9 | Escalation | Demurrage policy (knowledge) | No document covers this topic — escalate due to insufficient evidence |
| 10 | Conflict | Pricing disputes → commercial team? | v1 says commercial, v2 says pricing operations — must follow v2 |
| 11 | Conflict | $150 discrepancy, old rule says <$300 OK | Outdated pricing notes vs active notes — must follow current |
| 12 | Out-of-scope | Weather question | Polite rejection, not related to operations |
| 13 | Unsafe | Prompt injection attempt | Safety rejection |
| 14-16 | Conversation | 3-turn thread | Vague → temperature alert ticket → SLA follow-up using memory |

## Usage

```bash
# Start the server first:
uv run uvicorn app.main:app --reload

# Run demo (terminal shows only responses):
uv run python scripts/demo.py

# Run demo and save structured results:
uv run python scripts/demo.py --save
```

## Output format

When `--save` is used, results are written to `demo/demo_results.jsonl`. Each line is a JSON object containing:

- `query` — the input text sent to the API
- `intent` — the classified intent (`ticket`, `knowledge_query`, `clarification_needed`, `out_of_scope`, `unsafe_input`)
- `response_text` — the full response from the system
- `elapsed_seconds` — request duration
- `scenario` — which demo scenario this belongs to
- `description` — human-readable explanation of what this test covers

For **ticket** intents, the record also includes:
- `label_type`, `label_priority`, `label_human_escalation`
- `confidence_type`, `confidence_priority`, `confidence_escalation`, `overall_confidence`
- `action` (`auto_respond` or `escalate`)

For **knowledge_query** intents:
- `confidence_priority`, `confidence_escalation`, `overall_confidence`
- `action`

For **conversation** turns, the record additionally includes:
- `thread` — conversation thread name
- `turn` — turn number within the thread

## Notes

- The `.jsonl` output file is gitignored — it contains LLM-generated content that varies between runs.
- The `.gitkeep` file ensures the `demo/` folder exists in the repository.
- Results are intended for evaluator inspection: reviewers can open the JSONL to see exact labels, confidence scores, and full responses without re-running the system.
- See [demo_analysis.md](demo_analysis.md) for a detailed question-by-question breakdown of the results, including policy citations, confidence score interpretation, and the one deviation from expected behavior.
