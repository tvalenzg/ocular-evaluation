"""Tests for document loading and formatting."""

from app.application.agent.helpers.documents import DOCS_DIR, load_documents


class TestLoadDocuments:
    """load_documents loads all policy files with metadata preserved."""

    def test_loads_all_seven_documents(self):
        result = load_documents()
        expected_files = [
            'escalation_policy.md',
            'faq_internal.md',
            'policy_v1_shipping.md',
            'policy_v2_shipping.md',
            'pricing_notes_current.md',
            'pricing_notes_old.md',
            'sla_matrix.md',
        ]
        for filename in expected_files:
            assert f'### {filename}' in result

    def test_preserves_status_metadata(self):
        result = load_documents()
        assert 'Status: Active' in result
        assert 'Status: Deprecated' in result
        assert 'Status: Outdated' in result

    def test_preserves_version_metadata(self):
        result = load_documents()
        assert 'Version: 1.0' in result
        assert 'Version: 2.0' in result

    def test_documents_separated_by_dividers(self):
        result = load_documents()
        # 7 documents → 6 dividers
        assert result.count('\n\n---\n\n') == 6

    def test_docs_directory_exists(self):
        assert DOCS_DIR.exists()
        assert DOCS_DIR.is_dir()
