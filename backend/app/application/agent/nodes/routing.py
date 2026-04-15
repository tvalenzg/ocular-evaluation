"""Routing functions for conditional edges in the agent graph.

Each routing function inspects the current ``AgentState`` and returns a
string key that the ``StateGraph`` uses to determine the next node.
"""

from langgraph.graph import END

from app.application.agent.state import AgentState


def route_after_router(state: AgentState) -> str:
    """Route based on the router's intent classification.

    Returns
    -------
    str
        ``'classify'`` for tickets, ``'knowledge_process'`` for knowledge
        queries, ``'clarification'`` for vague input, ``END`` for
        out-of-scope or unsafe input.

    """
    intent = state.get('intent', '')

    if intent == 'ticket':
        return 'classify'
    if intent == 'knowledge_query':
        return 'knowledge_process'
    if intent == 'clarification_needed':
        return 'clarification'
    # out_of_scope, unsafe_input → short-circuit
    return END


def should_guardrail_continue(state: AgentState) -> str:
    """Route based on whether the guardrail LLM requested a tool call.

    Returns
    -------
    str
        ``'guardrail_tools'`` if tools are requested, ``END`` otherwise.

    """
    messages = state.get('messages', [])
    if not messages:
        return END

    last_message = messages[-1]
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return 'guardrail_tools'
    return END
