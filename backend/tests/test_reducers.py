"""Tests for state reducer functions."""

from app.application.agent.helpers.reducers import reduce_error_message


class TestReduceErrorMessage:
    """reduce_error_message keeps the first non-empty error."""

    def test_first_error_preserved_over_second(self):
        assert reduce_error_message('first error', 'second error') == 'first error'

    def test_empty_current_takes_update(self):
        assert reduce_error_message('', 'new error') == 'new error'

    def test_non_empty_current_ignores_empty_update(self):
        assert reduce_error_message('existing', '') == 'existing'

    def test_both_empty_returns_empty(self):
        assert reduce_error_message('', '') == ''
