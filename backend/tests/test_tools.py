"""Tests for deterministic guardrail tools."""

import json

from app.application.agent.tools.calculate_overall_confidence import calculate_overall_confidence
from app.application.agent.tools.get_confidence_threshold import get_confidence_threshold


class TestCalculateOverallConfidence:
    """calculate_overall_confidence produces correct aggregations."""

    def test_mean_of_two_scores(self):
        result = json.loads(
            calculate_overall_confidence.invoke(
                {'confidence_priority': 0.90, 'confidence_escalation': 0.80}
            )
        )
        assert result['overall_confidence'] == 0.85
        assert result['rule_applied'] == 'mean'
        assert len(result['scores_used']) == 2

    def test_mean_of_three_scores_with_type(self):
        result = json.loads(
            calculate_overall_confidence.invoke(
                {
                    'confidence_priority': 0.90,
                    'confidence_escalation': 0.80,
                    'confidence_type': 0.95,
                }
            )
        )
        expected = round((0.90 + 0.80 + 0.95) / 3, 4)
        assert result['overall_confidence'] == expected
        assert result['rule_applied'] == 'mean'
        assert len(result['scores_used']) == 3

    def test_floor_rule_when_score_below_050(self):
        result = json.loads(
            calculate_overall_confidence.invoke(
                {'confidence_priority': 0.90, 'confidence_escalation': 0.40}
            )
        )
        assert result['overall_confidence'] == 0.40
        assert result['rule_applied'] == 'floor_min'

    def test_floor_rule_with_type_below_050(self):
        result = json.loads(
            calculate_overall_confidence.invoke(
                {
                    'confidence_priority': 0.90,
                    'confidence_escalation': 0.80,
                    'confidence_type': 0.30,
                }
            )
        )
        assert result['overall_confidence'] == 0.30
        assert result['rule_applied'] == 'floor_min'

    def test_perfect_scores(self):
        result = json.loads(
            calculate_overall_confidence.invoke(
                {'confidence_priority': 1.0, 'confidence_escalation': 1.0, 'confidence_type': 1.0}
            )
        )
        assert result['overall_confidence'] == 1.0

    def test_boundary_050_uses_mean(self):
        result = json.loads(
            calculate_overall_confidence.invoke(
                {'confidence_priority': 0.50, 'confidence_escalation': 0.50}
            )
        )
        assert result['overall_confidence'] == 0.50
        assert result['rule_applied'] == 'mean'


class TestGetConfidenceThreshold:
    """get_confidence_threshold reads from policy documents on disk."""

    def test_returns_threshold_and_source(self):
        result = json.loads(get_confidence_threshold.invoke({}))
        assert result['applied_threshold'] == 0.80
        assert result['source'] == 'policy_v2_shipping.md'
