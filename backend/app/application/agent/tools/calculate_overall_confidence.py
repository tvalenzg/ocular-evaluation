"""Calculate overall confidence — deterministic aggregation tool.

Computes a single overall_confidence score from individual confidence
dimensions.  The calculation is fully deterministic:

- Arithmetic mean of all provided scores.
- Floor rule: if ANY score is below 0.50, overall = min(scores).
"""

import json
from typing import Annotated, Optional

from langchain_core.tools import tool
from pydantic import Field


@tool(
    description=(
        'Calculate overall_confidence deterministically from individual '
        'confidence scores. Provide confidence_priority and '
        'confidence_escalation (always required). Provide confidence_type '
        'only for ticket intents (from ML classifier). For knowledge '
        'queries omit confidence_type.'
    ),
)
def calculate_overall_confidence(
    confidence_priority: Annotated[
        float,
        Field(
            description='Confidence in priority assignment (0.0-1.0).',
            ge=0.0,
            le=1.0,
        ),
    ],
    confidence_escalation: Annotated[
        float,
        Field(
            description='Confidence in escalation decision (0.0-1.0).',
            ge=0.0,
            le=1.0,
        ),
    ],
    confidence_type: Annotated[
        Optional[float],
        Field(
            default=None,
            description=(
                'ML classifier confidence for ticket type (0.0-1.0). '
                'Provide only for ticket intents. Omit for knowledge queries.'
            ),
        ),
    ] = None,
) -> str:
    """Compute overall_confidence from individual scores."""
    scores = [confidence_priority, confidence_escalation]
    if confidence_type is not None:
        scores.append(confidence_type)

    if any(s < 0.5 for s in scores):
        overall = min(scores)
    else:
        overall = sum(scores) / len(scores)

    return json.dumps(
        {
            'overall_confidence': round(overall, 4),
            'scores_used': scores,
            'rule_applied': 'floor_min' if any(s < 0.5 for s in scores) else 'mean',
        }
    )
