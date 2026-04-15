"""Agent state definition.

Defines the shared state that flows through the LangGraph workflow.
Each field is a typed slot that nodes read from and write to.

Design rules for pipeline state:
- Use rich domain fields (not just ``messages``). Each node should
  read/write specific typed fields.
- Use ``Annotated`` with a reducer when multiple nodes may write to
  the same field concurrently (e.g. parallel branches writing errors).
- Keep ``messages`` only if you need LLM conversation history for
  multi-turn prompting within a node.
"""

from typing import Annotated, Optional, TypedDict

from langgraph.graph import add_messages

from app.application.agent.helpers.reducers import reduce_error_message
from app.domain.entities.classification import TicketClassification


class AgentState(TypedDict):
    """Pipeline processing state.

    Fields flow through the graph and are read/written by individual nodes.
    The ``messages`` list is used by the process node for the ReAct tool loop.
    """

    # LLM conversation context (used by process node ReAct loop)
    messages: Annotated[list, add_messages]

    # Raw input text from request
    input_text: str

    # Router decision (replaces input guardrail)
    intent: Optional[str]

    # ML classification result (only populated for ticket intents)
    classification: Optional[TicketClassification]

    # Structured ticket labels from ticket process node (ticket intents only)
    ticket_labels: Optional[dict]

    # Final output from output guardrail node
    processed_data: Optional[dict]

    # Error tracking with reducer
    error_message: Annotated[str, reduce_error_message]
