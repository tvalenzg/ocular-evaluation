"""Structured output for the ticket process node.

Defines the schema that the ticket process LLM must return,
ensuring deterministic extraction of classification labels
alongside an evidence-based justification.
"""

from typing import Literal

from pydantic import BaseModel, Field

# Valid ticket type categories — must match the ML classifier's training labels
TicketType = Literal[
    'tracking_request',
    'shipment_exception',
    'pricing_dispute',
    'document_request',
    'temperature_exception',
    'legal_sensitive',
]


class TicketProcessResult(BaseModel):
    """Structured ticket classification with evidence justification.

    The LLM uses the ML prediction as a starting point, validates it
    against internal documents, and returns the final labels with a
    justification grounded in policy evidence.
    """

    text: str = Field(
        description=(
            'Rewrite the customer query in the standard format used by '
            'the operations team. Start with "Customer" followed by a '
            'verb (asks, says, reports, requests, wants). Keep it to '
            'one concise sentence that captures the core issue.'
        ),
    )

    label_type: TicketType = Field(
        description=(
            'Ticket type classification. Must be one of: '
            'tracking_request, shipment_exception, pricing_dispute, '
            'document_request, temperature_exception, legal_sensitive. '
            'Use the ML prediction as a starting point but override it '
            'if the documentary evidence clearly supports a different type.'
        ),
    )

    label_priority: Literal['high', 'medium', 'low'] = Field(
        description=(
            'Priority level based on documentary evidence from the SLA '
            'matrix and active shipping policy. '
            '"high" = response within 30 minutes (customs retention, '
            'temperature-sensitive, regulated cargo). '
            '"medium" = response within 4 hours (pricing discrepancy '
            'with active shipment). '
            '"low" = response within 1 business day (basic tracking, '
            'document requests).'
        ),
    )

    label_human_escalation: Literal['yes', 'no'] = Field(
        description=(
            'Whether this case requires human escalation. Must be "yes" '
            'when the escalation policy or active shipping policy mandates '
            'it: temperature-sensitive cargo, regulated cargo, legal '
            'interpretation, customs retention, pricing disputes, '
            'confidence below threshold, or document conflicts without '
            'clear override.'
        ),
    )

    justification: str = Field(
        description=(
            'Evidence-based justification for the classification, '
            'priority, and escalation decisions. Must cite specific '
            'document names, quote relevant passages, and explain the '
            'reasoning. Address the operator directly (e.g. "You should '
            'escalate this to…"). Include the recommended action and '
            'target team if escalation is needed.'
        ),
    )
