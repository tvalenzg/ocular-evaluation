"""Escalate case tool — registers escalation to a human team.

This is the only tool in the pipeline. It has side effects (registers
the escalation), which is why it remains a tool rather than being
absorbed into a node.
"""

from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field

from app.application.agent.helpers.utils import get_current_timestamp
from app.domain.tools.tool_response import ToolResponse
from app.logging import logger


class EscalationData:
    """Data container for escalation result (not a Pydantic model — kept simple)."""


@tool(
    description="""\
Register an escalation to a human team for cases that require human review.

Use this tool when:
- The overall confidence is below the policy threshold
- The case involves regulated or temperature-sensitive cargo
- The customer requests legal or contractual interpretation
- Documents conflict and no active policy clearly overrides
- The escalation policy explicitly requires human review for this case type

Valid teams:
- "pricing_operations": for pricing disputes
- "operations_lead": for shipment exceptions
- "compliance": for regulated or legal-sensitive requests

Examples:
- escalate_case(team="pricing_operations", reason="Pricing dispute per policy v2")
- escalate_case(team="compliance", reason="Legal interpretation requested, no supporting policy")
""",
)
def escalate_case(
    team: Annotated[
        str,
        Field(
            description=('Target team: "pricing_operations", "operations_lead", or "compliance".'),
        ),
    ],
    reason: Annotated[
        str,
        Field(description='Brief justification for escalation with policy reference.'),
    ],
) -> str:
    """Register escalation to a human team."""
    valid_teams = {'pricing_operations', 'operations_lead', 'compliance'}

    if team not in valid_teams:
        logger.warning(f'Invalid escalation team: {team}')
        response = ToolResponse(
            message=f'Invalid team. Must be one of: {", ".join(sorted(valid_teams))}',
        )
        return response.model_dump_json()

    timestamp = get_current_timestamp()

    logger.info(f'Escalation registered — team: {team}, reason: {reason}')

    response = ToolResponse(
        message=(
            f'Escalation recommendation recorded for team: {team}. '
            'Present this recommendation to the operator for confirmation.'
        ),
        data={
            'escalated': True,
            'team': team,
            'reason': reason,
            'timestamp': timestamp,
        },
    )
    return response.model_dump_json()
