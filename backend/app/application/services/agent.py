"""Agent service — orchestrates graph invocation.

This service sits between the API layer (routers) and the agent graph.
It receives a request model, prepares the initial state, invokes the
compiled graph, and returns a domain result.
"""

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from app.domain.api.request import AgentRequest
from app.domain.entities.result import PipelineError, PipelineResult
from app.domain.helpers.rejection_responses import REJECTION_RESPONSES
from app.logging import logger


class AgentService:
    """Service for invoking the pipeline agent graph.

    Parameters
    ----------
    graph : CompiledStateGraph
        The compiled LangGraph workflow.
    callbacks : list[BaseCallbackHandler]
        Optional callback handlers (e.g. Langfuse traceability).

    """

    def __init__(
        self,
        graph: CompiledStateGraph,
        callbacks: list[BaseCallbackHandler] | None = None,
    ):
        """Initialize the agent service."""
        self.graph = graph
        self.callbacks = callbacks or []

    async def invoke(self, request: AgentRequest) -> PipelineResult:
        """Invoke the agent graph and return the pipeline result.

        Parameters
        ----------
        request : AgentRequest
            The incoming request with input data and metadata.

        Returns
        -------
        PipelineResult
            The processed output data.

        Raises
        ------
        PipelineError
            If router rejection, processing, or graph execution fails.

        """
        logger.info(
            f'Processing request — user_id: {request.user_id}, '
            f'input_length: {len(request.input_text)} chars'
        )

        input_state = self._prepare_input(request)

        try:
            result = await self.graph.ainvoke(
                input=input_state,
                config={
                    'callbacks': self.callbacks,
                    'metadata': {
                        'user_id': request.user_id,
                        'conversation_id': request.conversation_id,
                        'environment': request.environment,
                        'source': request.source,
                    },
                },
            )
        except Exception as e:
            logger.error(f'Error invoking agent graph: {e}', exc_info=True)
            raise PipelineError('Internal processing error', error_type='graph_error') from e

        return self._process_result(result, request)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _prepare_input(self, request: AgentRequest) -> dict:
        """Build the initial graph state from the request."""
        # Build message history from previous turns
        history_messages = []
        if request.conversation_history:
            for turn in request.conversation_history:
                role = turn.get('role', '')
                content = turn.get('content', '')
                if role == 'user':
                    history_messages.append(HumanMessage(content=content))
                elif role == 'assistant':
                    history_messages.append(AIMessage(content=content))

        return {
            'messages': [*history_messages, HumanMessage(content=request.input_text)],
            'input_text': request.input_text,
            'intent': None,
            'classification': None,
            'processed_data': None,
            'error_message': '',
        }

    def _process_result(self, result: dict, request: AgentRequest) -> PipelineResult:
        """Extract the domain result from the graph output state.

        Raises
        ------
        PipelineError
            If the graph produced an error or no output data.

        """
        error_message = result.get('error_message', '')
        intent = result.get('intent', '')
        processed_data = result.get('processed_data')

        # Router rejections → return a helpful response instead of an error
        if intent in ('out_of_scope', 'unsafe_input'):
            logger.info(f'Request rejected — user_id: {request.user_id}, intent: {intent}')
            return PipelineResult(
                output_data={
                    'intent': intent,
                    'action': 'reject',
                    'response_text': REJECTION_RESPONSES[intent],
                },
            )

        if error_message or not processed_data:
            logger.warning(f'Request failed — user_id: {request.user_id}, error: {error_message}')
            raise PipelineError(
                error_message or 'Pipeline produced no output data',
                error_type='processing_error',
            )

        logger.info(f'Successfully processed request — user_id: {request.user_id}')
        return PipelineResult(output_data=processed_data)
