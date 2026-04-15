"""Classify node — runs the ML ticket classifier.

This is a pure ML node: no LLM call. It executes the KNN classifier
on the input text to predict ``label_type`` and ``confidence``.

Only runs for ``intent == 'ticket'``. The result is injected into the
state so the process node can use it for downstream reasoning.
"""

from typing import Any

from app.application.agent.helpers.node import BaseNode
from app.application.agent.state import AgentState
from app.application.services.classifier import TicketClassifier
from app.logging import logger


class ClassifyNode(BaseNode):
    """Node that classifies tickets using the ML KNN classifier."""

    name = 'classify_node'

    def __init__(self, classifier: TicketClassifier):
        """Initialize the ClassifyNode.

        Parameters
        ----------
        classifier : TicketClassifier
            Pre-loaded KNN classifier instance.

        """
        super().__init__(llm=None)
        self._classifier = classifier

    async def __call__(self, state: AgentState, **kwargs: Any) -> dict[str, Any]:  # noqa: ARG002
        """Classify the ticket and return ML prediction.

        Returns
        -------
        dict
            State update with ``classification``.

        """
        input_text = state.get('input_text', '')

        logger.info('Running ML ticket classification...')

        try:
            classification = self._classifier.classify(input_text)

            logger.info(
                f'ML classification: type={classification.label_type}, '
                f'confidence={classification.confidence}'
            )

            return {'classification': classification}

        except Exception as e:
            logger.error(f'Classification error: {e}', exc_info=True)
            return {'error_message': f'Classification error: {e}'}
