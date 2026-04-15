"""Ticket classification result model.

Pure domain model — no external dependencies beyond pydantic.
Used by the classifier service and downstream agent nodes.

Only ``label_type`` and ``confidence`` are predicted by the ML classifier.
Priority, escalation, and target team are determined downstream by the
agentic workflow using RAG over the policy documents.
"""

from pydantic import BaseModel, Field


class TicketClassification(BaseModel):
    """ML classification result for a support ticket.

    Contains only the ML-predicted outputs: ticket type and confidence score.
    Priority, escalation decision, and target team are NOT included here —
    they are derived by the agentic workflow via RAG on policy documents
    (sla_matrix, escalation_policy, policy_v2_shipping, etc.).
    """

    label_type: str = Field(
        description='Predicted ticket type (e.g. tracking_request, pricing_dispute).',
    )
    confidence: float = Field(
        description='Cosine similarity to nearest training example (0.0–1.0).',
        ge=0.0,
        le=1.0,
    )
