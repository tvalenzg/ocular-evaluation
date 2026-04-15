"""Tests for the escalate_case tool."""

import json

from app.application.agent.tools.escalate_case import escalate_case


class TestEscalateCase:
    """escalate_case validates teams and produces structured responses."""

    def test_valid_team_pricing_operations(self):
        result = json.loads(
            escalate_case.invoke(
                {'team': 'pricing_operations', 'reason': 'Pricing dispute per policy v2'}
            )
        )
        assert result['data']['escalated'] is True
        assert result['data']['team'] == 'pricing_operations'
        assert result['data']['reason'] == 'Pricing dispute per policy v2'
        assert 'timestamp' in result['data']

    def test_valid_team_operations_lead(self):
        result = json.loads(
            escalate_case.invoke({'team': 'operations_lead', 'reason': 'Shipment exception'})
        )
        assert result['data']['escalated'] is True
        assert result['data']['team'] == 'operations_lead'

    def test_valid_team_compliance(self):
        result = json.loads(
            escalate_case.invoke({'team': 'compliance', 'reason': 'Legal interpretation requested'})
        )
        assert result['data']['escalated'] is True
        assert result['data']['team'] == 'compliance'

    def test_invalid_team_returns_error(self):
        result = json.loads(escalate_case.invoke({'team': 'sales', 'reason': 'test'}))
        assert 'Invalid team' in result['message']
        assert 'data' not in result or result.get('data') is None
