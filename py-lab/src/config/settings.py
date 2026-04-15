from pathlib import Path

from decouple import config

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = BASE_DIR.parent

# Dataset paths
TRAIN_PATH = PROJECT_ROOT / "test-instructions" / "02_dataset" / "tickets" / "tickets_train.jsonl"
TEST_PATH = PROJECT_ROOT / "test-instructions" / "02_dataset" / "tickets" / "tickets_test.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "backend" / "models" / "classifier"

# Azure OpenAI
AZURE_OPENAI_EMBEDDINGS_MODEL_NAME = config("AZURE_OPENAI_EMBEDDINGS_MODEL_NAME")
AZURE_OPENAI_EMBEDDINGS_VERSION = config("AZURE_OPENAI_EMBEDDINGS_VERSION")
AZURE_OPENAI_ENDPOINT = config("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = config("AZURE_OPENAI_API_KEY")