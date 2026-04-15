"""Tests for rejection responses and document loading."""

from app.domain.helpers.rejection_responses import REJECTION_RESPONSES


class TestRejectionResponses:
    """Rejection responses cover required intents and have content."""

    def test_out_of_scope_exists(self):
        assert 'out_of_scope' in REJECTION_RESPONSES
        assert len(REJECTION_RESPONSES['out_of_scope']) > 0

    def test_unsafe_input_exists(self):
        assert 'unsafe_input' in REJECTION_RESPONSES
        assert len(REJECTION_RESPONSES['unsafe_input']) > 0

    def test_only_two_rejection_types(self):
        assert set(REJECTION_RESPONSES.keys()) == {'out_of_scope', 'unsafe_input'}

    def test_no_internal_metrics_leaked(self):
        for text in REJECTION_RESPONSES.values():
            assert 'confidence' not in text.lower()
            assert 'threshold' not in text.lower()
            assert 'score' not in text.lower()
