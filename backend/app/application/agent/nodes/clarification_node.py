"""Clarification node — asks the user to refine a vague question.

When the router classifies input as ``clarification_needed``, this node
generates a personalised follow-up using a small LLM. The response
acknowledges what the user said and guides them to rephrase with more
detail — much better UX than a generic "please clarify" message.
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from app.application.agent.helpers.node import BaseNode
from app.application.agent.state import AgentState
from app.logging import logger


class ClarificationNode(BaseNode):
    """Node that generates a personalised clarification request."""

    name = 'clarification_node'

    def __init__(self, llm: BaseChatModel):
        """Initialize the ClarificationNode.

        Parameters
        ----------
        llm : BaseChatModel
            LLM instance for generating the clarification response.

        """
        super().__init__(llm=llm)

    async def __call__(self, state: AgentState, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
        """Generate a personalised clarification message.

        Returns
        -------
        dict
            State update with ``processed_data`` containing the
            clarification response.

        """
        logger.info('Generating personalised clarification...')

        messages = state.get('messages', [])

        try:
            response = await self.llm.ainvoke(
                [
                    SystemMessage(content=self._get_prompt(self.name)),
                    *messages,
                ]
            )

            response_text = (
                response.content if isinstance(response.content, str) else str(response.content)
            )

            return {
                'processed_data': {
                    'intent': 'clarification_needed',
                    'action': 'clarify',
                    'response_text': response_text,
                },
            }

        except Exception as e:
            logger.error(f'Clarification node error: {e}', exc_info=True)
            return {
                'processed_data': {
                    'intent': 'clarification_needed',
                    'action': 'clarify',
                    'response_text': (
                        'I want to help, but I need more detail. Could you describe '
                        'the situation more specifically — for example, is this about '
                        'a customer case or a policy question?'
                    ),
                },
            }
