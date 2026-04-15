"""Router node — classifies input intent and acts as input guardrail.

This node replaces a separate input guardrail by combining safety
validation with intent classification in a single LLM call. This saves
one LLM round-trip (~300ms, ~$0.001) per request.

Intent categories:
- ``ticket``: customer case requiring classification, prioritisation, action
- ``knowledge_query``: question about policies, procedures, documentation
- ``out_of_scope``: unrelated to logistics operations
- ``unsafe_input``: harmful content, prompt injection, empty/malformed
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from openai import BadRequestError

from app.application.agent.helpers.node import BaseNode
from app.application.agent.state import AgentState
from app.logging import logger


class RouterNode(BaseNode):
    """Node that classifies input intent and validates safety."""

    name = 'router_node'

    def __init__(self, llm: BaseChatModel):
        """Initialize the RouterNode.

        Parameters
        ----------
        llm : BaseChatModel
            LLM with structured output for ``RouterDecision``.

        """
        super().__init__(llm=llm)

    async def __call__(self, state: AgentState, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
        """Classify input intent and validate safety.

        Returns
        -------
        dict
            State update with ``intent`` and optionally ``error_message``.

        """
        input_text = state.get('input_text', '')
        if not input_text:
            return {
                'intent': 'unsafe_input',
                'error_message': 'No input provided',
            }

        logger.info('Running router classification...')

        try:
            # Include conversation history for context-aware classification
            conversation_messages = state.get('messages', [])
            messages = [
                SystemMessage(content=self._get_prompt(self.name)),
                *conversation_messages,
            ]

            decision = await self.llm.ainvoke(messages)
            intent = decision.intent

            logger.info(f'Router decision: intent={intent}, reasoning={decision.reasoning}')

            result: dict[str, Any] = {'intent': intent}

            if intent in ('out_of_scope', 'unsafe_input'):
                result['error_message'] = f'Input rejected by router: {intent}'

            return result

        except BadRequestError as e:
            # Azure content filter (jailbreak, hate, etc.) — expected path
            logger.warning(f'Azure content filter triggered: {e.code}')
            return {
                'intent': 'unsafe_input',
                'error_message': 'Input blocked by content safety filter',
            }

        except Exception as e:
            logger.error(f'Router error: {e}', exc_info=True)
            return {
                'intent': 'unsafe_input',
                'error_message': f'Router error: {e}',
            }
