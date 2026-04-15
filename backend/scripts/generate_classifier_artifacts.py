"""Generate classifier artifacts from training data.

Reads ``tickets_train.jsonl``, computes embeddings via Azure OpenAI, and
writes the artifact files consumed by ``TicketClassifier``:

- ``models/classifier/train_embeddings.npy`` – NumPy array shape ``(N, 3072)``
- ``data/training/train_labels.json``        – JSON list of label strings

Usage
-----
Standalone::

    cd backend
    uv run python scripts/generate_classifier_artifacts.py

Programmatic (called automatically on startup when artifacts are missing)::

    from scripts.generate_classifier_artifacts import generate_artifacts
    generate_artifacts(embeddings_model)

Requires the following environment variables (or ``.env`` file)::

    AZURE_OPENAI_ENDPOINT
    AZURE_OPENAI_API_KEY
    AZURE_OPENAI_EMBEDDINGS_MODEL_NAME
    AZURE_OPENAI_EMBEDDINGS_VERSION
"""

import json
from pathlib import Path

import numpy as np
from langchain_openai import AzureOpenAIEmbeddings

BACKEND_ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_DIR = BACKEND_ROOT / 'models' / 'classifier'
TRAINING_DIR = BACKEND_ROOT / 'data' / 'training'

# Training data locations (checked in order)
_TRAIN_DATA_CANDIDATES = [
    # inside backend (Docker)
    BACKEND_ROOT / 'data' / 'training' / 'tickets_train.jsonl',
    # repo root (local dev)
    BACKEND_ROOT.parent / 'test-instructions' / '02_dataset' / 'tickets' / 'tickets_train.jsonl',
]


def _find_train_data() -> Path:
    """Locate the training JSONL file, checking multiple paths."""
    for path in _TRAIN_DATA_CANDIDATES:
        if path.exists():
            return path
    searched = '\n  '.join(str(p) for p in _TRAIN_DATA_CANDIDATES)
    msg = f'Training data not found. Searched:\n  {searched}'
    raise FileNotFoundError(msg)


def generate_artifacts(embeddings_model: AzureOpenAIEmbeddings) -> Path:
    """Generate classifier artifacts and write them to disk.

    Parameters
    ----------
    embeddings_model : AzureOpenAIEmbeddings
        Configured embeddings model to encode training texts.

    Returns
    -------
    Path
        The embeddings directory containing the generated .npy file.

    Raises
    ------
    FileNotFoundError
        If ``tickets_train.jsonl`` is not found in any expected location.

    """
    train_path = _find_train_data()

    with train_path.open() as f:
        records = [json.loads(line) for line in f if line.strip()]

    texts = [r['text'] for r in records]
    labels = [r['label_type'] for r in records]

    print(f'Generating embeddings for {len(texts)} training samples...')
    embeddings = np.array(embeddings_model.embed_documents(texts))

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)

    np.save(EMBEDDINGS_DIR / 'train_embeddings.npy', embeddings)
    with (TRAINING_DIR / 'train_labels.json').open('w') as f:
        json.dump(labels, f, indent=2)

    print('Artifacts written:')
    print(f'  {EMBEDDINGS_DIR / "train_embeddings.npy"}  — shape {embeddings.shape}')
    print(f'  {TRAINING_DIR / "train_labels.json"}       — {len(labels)} labels')

    return EMBEDDINGS_DIR


if __name__ == '__main__':
    from app.infrastructure.external.embeddings.client import get_embeddings_model

    model = get_embeddings_model()
    generate_artifacts(model)
