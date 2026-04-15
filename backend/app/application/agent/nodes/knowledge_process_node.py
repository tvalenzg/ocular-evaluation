"""Knowledge process node — answers policy and documentation questions.

Single-shot LLM call (no tools) that answers the operator's question
using the internal documentation corpus injected in the system prompt.
Produces a free-text response with evidence citations.
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from app.application.agent.helpers.documents import load_documents
from app.application.agent.helpers.node import BaseNode
from app.application.agent.state import AgentState
from app.logging import logger


class KnowledgeProcessNode(BaseNode):
    """Single-shot node that answers knowledge queries from docs."""

    name = 'knowledge_process_node'

    def __init__(self, llm: BaseChatModel):
        """Initialize with a raw LLM.

        Parameters
        ----------
        llm : BaseChatModel
            LLM instance (no structured output, no tools).

        """
        super().__init__(llm=llm)
        self._documents = load_documents()

    async def __call__(self, state: AgentState, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
        """Answer the knowledge query using internal documents.

        Returns
        -------
        dict
            State update with ``messages`` containing the LLM response.

        """
        logger.info('Knowledge process node — answering from documents')

        base_prompt = self._get_prompt(self.name)
        system_content = f'{base_prompt}\n\n## Internal Documentation\n\n{self._documents}'

        messages = state.get('messages', [])
        invocation_messages = [SystemMessage(content=system_content), *messages]

        try:
            response = await self.llm.ainvoke(invocation_messages)

            logger.info('Knowledge process node — response generated')
            return {'messages': [response]}

        except Exception as e:
            logger.error(f'Knowledge process node error: {e}', exc_info=True)
            return {'error_message': f'Knowledge process error: {e}'}
