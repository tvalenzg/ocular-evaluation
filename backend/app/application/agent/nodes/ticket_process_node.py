"""Ticket process node — structured classification for customer tickets.

Produces a ``TicketProcessResult`` with deterministic labels
(type, priority, escalation) plus an evidence-based justification.
Uses ``.with_structured_output()`` so the LLM is forced to fill
every field — no tool calling is needed because the structured
schema already captures the escalation decision.
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage

from app.application.agent.helpers.documents import load_documents
from app.application.agent.helpers.node import BaseNode
from app.application.agent.state import AgentState
from app.domain.entities.structured_output import TicketProcessResult
from app.logging import logger


class TicketProcessNode(BaseNode):
    """Single-shot structured output node for ticket classification."""

    name = 'ticket_process_node'

    def __init__(self, llm: BaseChatModel):
        """Initialize with a structured-output LLM.

        Parameters
        ----------
        llm : BaseChatModel
            LLM instance already wrapped with
            ``.with_structured_output(TicketProcessResult)``.

        """
        super().__init__(llm=llm)
        self._documents = load_documents()

    async def __call__(self, state: AgentState, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
        """Classify the ticket and produce structured labels.

        Returns
        -------
        dict
            State update with ``messages`` (AIMessage with justification)
            and ``ticket_labels`` (dict of structured labels).

        """
        classification = state.get('classification')
        messages = state.get('messages', [])

        logger.info('Ticket process node — generating structured classification')

        # Build system prompt with documents + ML context
        base_prompt = self._get_prompt(self.name)
        system_content = f'{base_prompt}\n\n## Internal Documentation\n\n{self._documents}'

        if classification:
            system_content += (
                f'\n\n## ML Classification Result\n'
                f'- Predicted type: {classification.label_type}\n'
                f'- Type confidence: {classification.confidence}\n'
                f'\nUse these ML predictions as a starting point. '
                f'Validate and enrich them with documentary evidence.'
            )

        invocation_messages = [SystemMessage(content=system_content), *messages]

        try:
            result: TicketProcessResult = await self.llm.ainvoke(invocation_messages)

            ticket_labels = result.model_dump()

            logger.info(
                f'Ticket classification — type: {result.label_type}'
                f', priority: {result.label_priority}'
                f', escalation: {result.label_human_escalation}'
            )

            # Add justification as an AIMessage for the guardrail to evaluate
            return {
                'messages': [AIMessage(content=result.justification)],
                'ticket_labels': ticket_labels,
            }

        except Exception as e:
            logger.error(f'Ticket process node error: {e}', exc_info=True)
            return {'error_message': f'Ticket process error: {e}'}
