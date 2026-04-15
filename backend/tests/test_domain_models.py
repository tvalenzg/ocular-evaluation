"""Tests for domain Pydantic models."""

import pytest
from pydantic import ValidationError

from app.domain.api.request import AgentRequest
from app.domain.entities.classification import TicketClassification
from app.domain.entities.result import PipelineError, PipelineResult
from app.domain.entities.structured_output import RouterDecision, TicketProcessResult


class TestAgentRequest:
    """AgentRequest accepts valid input and rejects missing fields."""

    def test_valid_request(self):
        req = AgentRequest(
            user_id='u1',
            conversation_id='c1',
            source='test',
            environment='local',
            input_text='Hello',
        )
        assert req.input_text == 'Hello'
        assert req.conversation_history is None

    def test_request_with_history(self):
        req = AgentRequest(
            user_id='u1',
            conversation_id='c1',
            source='test',
            environment='local',
            input_text='Follow-up',
            conversation_history=[
                {'role': 'user', 'content': 'Hello'},
                {'role': 'assistant', 'content': 'Hi!'},
            ],
        )
        assert len(req.conversation_history) == 2

    def test_missing_required_field(self):
        with pytest.raises(ValidationError):
            AgentRequest(user_id='u1')  # missing many fields


class TestRouterDecision:
    """RouterDecision enforces valid intent literals."""

    def test_valid_intents(self):
        valid = (
            'ticket',
            'knowledge_query',
            'out_of_scope',
            'unsafe_input',
            'clarification_needed',
        )
        for intent in valid:
            d = RouterDecision(intent=intent, reasoning='test reasoning')
            assert d.intent == intent

    def test_invalid_intent_rejected(self):
        with pytest.raises(ValidationError):
            RouterDecision(intent='invalid_category')


class TestTicketProcessResult:
    """TicketProcessResult enforces priority and escalation literals."""

    def test_valid_ticket_result(self):
        r = TicketProcessResult(
            text='Customer asks for ETA update.',
            label_type='tracking_request',
            label_priority='low',
            label_human_escalation='no',
            justification='Based on SLA matrix, basic tracking is low priority.',
        )
        assert r.label_priority == 'low'
        assert r.label_human_escalation == 'no'

    def test_invalid_priority_rejected(self):
        with pytest.raises(ValidationError):
            TicketProcessResult(
                text='test',
                label_type='tracking_request',
                label_priority='critical',  # not in Literal
                label_human_escalation='no',
                justification='test',
            )

    def test_invalid_escalation_rejected(self):
        with pytest.raises(ValidationError):
            TicketProcessResult(
                text='test',
                label_type='tracking_request',
                label_priority='high',
                label_human_escalation='maybe',  # not in Literal
                justification='test',
            )

    def test_invalid_label_type_rejected(self):
        with pytest.raises(ValidationError):
            TicketProcessResult(
                text='test',
                label_type='unknown_type',  # not in Literal
                label_priority='low',
                label_human_escalation='no',
                justification='test',
            )


class TestTicketClassification:
    """TicketClassification enforces confidence bounds."""

    def test_valid_classification(self):
        c = TicketClassification(label_type='pricing_dispute', confidence=0.92)
        assert c.label_type == 'pricing_dispute'

    def test_confidence_out_of_range(self):
        with pytest.raises(ValidationError):
            TicketClassification(label_type='test', confidence=1.5)


class TestPipelineResult:
    """PipelineResult and PipelineError behave correctly."""

    def test_pipeline_result(self):
        r = PipelineResult(output_data={'key': 'value'})
        assert r.output_data['key'] == 'value'

    def test_pipeline_error(self):
        err = PipelineError('Something failed', error_type='graph_error')
        assert str(err) == 'Something failed'
        assert err.error_type == 'graph_error'
