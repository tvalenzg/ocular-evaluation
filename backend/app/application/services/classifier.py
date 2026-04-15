"""Ticket classifier service — KNN on pre-computed embeddings.

This service loads pre-computed training embeddings from disk, fits a
K-Nearest Neighbors classifier, and classifies new tickets by embedding
the input text and finding the closest training examples.

Architecture
------------
- ML predicts ``label_type`` and ``confidence`` only.
- Priority, escalation, and target team are NOT derived here — those
  decisions belong to the agentic workflow, which uses RAG to consult
  the actual policy documents (sla_matrix, escalation_policy, etc.).
- This separation ensures the system demonstrates evidence-based
  reasoning and handles document conflicts properly.
"""

import json
from pathlib import Path

import numpy as np
from langchain_openai import AzureOpenAIEmbeddings
from sklearn.neighbors import KNeighborsClassifier

from app.domain.entities.classification import TicketClassification
from app.logging import logger

BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent.parent
MODELS_DIR = BACKEND_ROOT / 'models' / 'classifier'
TRAINING_DIR = BACKEND_ROOT / 'data' / 'training'


class TicketClassifier:
    """KNN-based ticket type classifier using pre-computed embeddings.

    Parameters
    ----------
    embeddings_model : AzureOpenAIEmbeddings
        Embeddings model for encoding new ticket texts.
    k : int
        Number of neighbours for KNN (default: 1).

    """

    def __init__(self, embeddings_model: AzureOpenAIEmbeddings, k: int = 1) -> None:
        """Initialise the classifier with an embeddings model and neighbour count."""
        self._embeddings = embeddings_model
        self._k = k
        self._knn: KNeighborsClassifier | None = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load pre-computed training embeddings and labels from disk.

        If the artifact files are missing, they are generated automatically
        from the training data using the current embeddings model.
        """
        embeddings_path = MODELS_DIR / 'train_embeddings.npy'
        labels_path = TRAINING_DIR / 'train_labels.json'

        if not embeddings_path.exists() or not labels_path.exists():
            logger.warning('Classifier artifacts not found — generating from training data...')
            from scripts.generate_classifier_artifacts import generate_artifacts

            generate_artifacts(self._embeddings)

        train_embeddings = np.load(embeddings_path)
        with labels_path.open() as f:
            train_labels: list[str] = json.load(f)

        self._knn = KNeighborsClassifier(
            n_neighbors=self._k,
            metric='cosine',
            weights='distance',
        )
        self._knn.fit(train_embeddings, train_labels)
        logger.info(f'Ticket classifier loaded: {len(train_labels)} training samples, k={self._k}')

    def classify(self, text: str) -> TicketClassification:
        """Classify a ticket text and return predicted type with confidence.

        Parameters
        ----------
        text : str
            Raw ticket text from the customer.

        Returns
        -------
        TicketClassification
            Predicted ``label_type`` and ``confidence`` score.
            Priority and escalation are NOT included — those are
            determined downstream by the agent via RAG.

        """
        embedding = self._embeddings.embed_query(text)
        embedding_array = np.array([embedding])

        label_type: str = self._knn.predict(embedding_array)[0]

        distances, _ = self._knn.kneighbors(embedding_array)
        confidence = round(float(1.0 - distances[0][0]), 4)

        return TicketClassification(
            label_type=label_type,
            confidence=confidence,
        )
