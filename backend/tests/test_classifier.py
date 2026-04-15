"""Tests for the ML ticket classifier service."""

import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.application.services.classifier import TicketClassifier

MODELS_DIR = Path(__file__).resolve().parent.parent / 'models' / 'classifier'
TRAINING_DIR = Path(__file__).resolve().parent.parent / 'data' / 'training'


class TestTicketClassifierArtifacts:
    """Verify classifier training artifacts are present and valid."""

    def test_embeddings_file_exists(self):
        assert (MODELS_DIR / 'train_embeddings.npy').exists()

    def test_labels_file_exists(self):
        assert (TRAINING_DIR / 'train_labels.json').exists()

    def test_embeddings_shape(self):
        embeddings = np.load(MODELS_DIR / 'train_embeddings.npy')
        assert embeddings.shape == (10, 3072)

    def test_labels_count(self):
        with (TRAINING_DIR / 'train_labels.json').open() as f:
            labels = json.load(f)
        assert len(labels) == 10

    def test_six_unique_classes(self):
        with (TRAINING_DIR / 'train_labels.json').open() as f:
            labels = json.load(f)
        expected = {
            'tracking_request',
            'shipment_exception',
            'pricing_dispute',
            'document_request',
            'temperature_exception',
            'legal_sensitive',
        }
        assert set(labels) == expected


class TestTicketClassifierInference:
    """Verify classifier predict returns valid TicketClassification."""

    def test_classify_returns_valid_result(self):
        # Mock the embeddings model to avoid real API calls
        mock_embeddings = MagicMock()
        # Return a vector that's close to the first training example
        train_embeddings = np.load(MODELS_DIR / 'train_embeddings.npy')
        mock_embeddings.embed_query.return_value = train_embeddings[0].tolist()

        classifier = TicketClassifier(embeddings_model=mock_embeddings, k=1)
        result = classifier.classify('Customer asks where the shipment is')

        assert result.label_type in {
            'tracking_request',
            'shipment_exception',
            'pricing_dispute',
            'document_request',
            'temperature_exception',
            'legal_sensitive',
        }
        assert 0.0 <= result.confidence <= 1.0

    def test_identical_embedding_gives_confidence_one(self):
        mock_embeddings = MagicMock()
        train_embeddings = np.load(MODELS_DIR / 'train_embeddings.npy')
        # Return exact copy of first training example → distance = 0 → confidence = 1.0
        mock_embeddings.embed_query.return_value = train_embeddings[0].tolist()

        classifier = TicketClassifier(embeddings_model=mock_embeddings, k=1)
        result = classifier.classify('test')

        assert result.confidence == 1.0


EXPECTED_CLASSES = {
    'tracking_request',
    'shipment_exception',
    'pricing_dispute',
    'document_request',
    'temperature_exception',
    'legal_sensitive',
}


class TestArtifactAutoGeneration:
    """Integration tests: verify artifact generation with real Azure OpenAI calls.

    Run with: ``uv run pytest tests/test_classifier.py -m integration -v``
    """

    @pytest.mark.integration
    def test_generate_script_creates_artifacts(self):
        """Test 1: generate_artifacts() recreates both files from scratch."""
        from app.infrastructure.external.embeddings.client import get_embeddings_model
        from scripts.generate_classifier_artifacts import generate_artifacts

        embeddings_path = MODELS_DIR / 'train_embeddings.npy'
        labels_path = TRAINING_DIR / 'train_labels.json'
        backup_embeddings = embeddings_path.with_suffix('.npy.bak')
        backup_labels = labels_path.with_suffix('.json.bak')

        # Back up and delete both files
        shutil.copy2(embeddings_path, backup_embeddings)
        shutil.copy2(labels_path, backup_labels)
        embeddings_path.unlink()
        labels_path.unlink()

        try:
            assert not embeddings_path.exists(), 'embeddings should be deleted before test'
            assert not labels_path.exists(), 'labels should be deleted before test'

            # Run the generation script directly
            model = get_embeddings_model()
            generate_artifacts(model)

            # Verify embeddings
            assert embeddings_path.exists(), 'train_embeddings.npy was not created'
            embeddings = np.load(embeddings_path)
            assert embeddings.shape == (10, 3072), f'Expected (10, 3072), got {embeddings.shape}'

            # Verify labels
            assert labels_path.exists(), 'train_labels.json was not created'
            with labels_path.open() as f:
                labels = json.load(f)
            assert len(labels) == 10
            assert set(labels) == EXPECTED_CLASSES
        finally:
            shutil.copy2(backup_embeddings, embeddings_path)
            shutil.copy2(backup_labels, labels_path)
            backup_embeddings.unlink()
            backup_labels.unlink()

    @pytest.mark.integration
    def test_classifier_auto_generates_on_init(self):
        """Test 2: TicketClassifier detects missing artifacts, regenerates, and classifies."""
        from app.infrastructure.external.embeddings.client import get_embeddings_model

        embeddings_path = MODELS_DIR / 'train_embeddings.npy'
        labels_path = TRAINING_DIR / 'train_labels.json'
        backup_embeddings = embeddings_path.with_suffix('.npy.bak')
        backup_labels = labels_path.with_suffix('.json.bak')

        # Back up and delete both files
        shutil.copy2(embeddings_path, backup_embeddings)
        shutil.copy2(labels_path, backup_labels)
        embeddings_path.unlink()
        labels_path.unlink()

        try:
            assert not embeddings_path.exists(), 'embeddings should be deleted before test'
            assert not labels_path.exists(), 'labels should be deleted before test'

            # Classifier should auto-generate artifacts during __init__
            real_embeddings = get_embeddings_model()
            classifier = TicketClassifier(embeddings_model=real_embeddings, k=1)

            # Verify artifacts were recreated
            assert embeddings_path.exists(), 'train_embeddings.npy was not auto-generated'
            assert labels_path.exists(), 'train_labels.json was not auto-generated'
            assert np.load(embeddings_path).shape == (10, 3072)

            # Verify classifier is functional — classify a known query
            result = classifier.classify(
                'Customer asks where the shipment is and requests ETA update.'
            )
            assert result.label_type in EXPECTED_CLASSES
            assert 0.0 <= result.confidence <= 1.0
        finally:
            shutil.copy2(backup_embeddings, embeddings_path)
            shutil.copy2(backup_labels, labels_path)
            backup_embeddings.unlink()
            backup_labels.unlink()
