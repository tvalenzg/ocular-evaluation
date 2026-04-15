"""Tests for routing functions — conditional graph edges."""

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage
from langgraph.graph import END

from app.application.agent.nodes.routing import route_after_router, should_guardrail_continue


class TestRouteAfterRouter:
    """route_after_router returns the correct next node for each intent."""

    def test_ticket_routes_to_classify(self):
        state = {'intent': 'ticket'}
        assert route_after_router(state) == 'classify'

    def test_knowledge_routes_to_knowledge_process(self):
        state = {'intent': 'knowledge_query'}
        assert route_after_router(state) == 'knowledge_process'

    def test_clarification_routes_to_clarification(self):
        state = {'intent': 'clarification_needed'}
        assert route_after_router(state) == 'clarification'

    def test_out_of_scope_routes_to_end(self):
        state = {'intent': 'out_of_scope'}
        assert route_after_router(state) == END

    def test_unsafe_routes_to_end(self):
        state = {'intent': 'unsafe_input'}
        assert route_after_router(state) == END

    def test_empty_intent_routes_to_end(self):
        state = {'intent': ''}
        assert route_after_router(state) == END

    def test_missing_intent_routes_to_end(self):
        state = {}
        assert route_after_router(state) == END


class TestShouldGuardrailContinue:
    """should_guardrail_continue routes based on tool_calls presence."""

    def test_no_messages_returns_end(self):
        state = {'messages': []}
        assert should_guardrail_continue(state) == END

    def test_missing_messages_returns_end(self):
        state = {}
        assert should_guardrail_continue(state) == END

    def test_message_with_tool_calls_routes_to_tools(self):
        msg = MagicMock(spec=AIMessage)
        msg.tool_calls = [{'name': 'calculate_overall_confidence', 'args': {}}]
        state = {'messages': [msg]}
        assert should_guardrail_continue(state) == 'guardrail_tools'

    def test_message_without_tool_calls_returns_end(self):
        msg = AIMessage(content='PASS')
        state = {'messages': [msg]}
        assert should_guardrail_continue(state) == END
