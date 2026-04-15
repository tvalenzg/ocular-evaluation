"""Implemented tools for the agent.

Import and register all tools here so the builder can collect them.
Tools are grouped by the node that uses them.
"""

from app.application.agent.tools.calculate_overall_confidence import calculate_overall_confidence
from app.application.agent.tools.escalate_case import escalate_case
from app.application.agent.tools.get_confidence_threshold import get_confidence_threshold

# Tools bound to the output guardrail node (confidence assessment loop)
GUARDRAIL_TOOLS = [calculate_overall_confidence, get_confidence_threshold, escalate_case]

__all__ = [
    'GUARDRAIL_TOOLS',
    'calculate_overall_confidence',
    'escalate_case',
    'get_confidence_threshold',
]
