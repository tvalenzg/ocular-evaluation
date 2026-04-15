"""Azure OpenAI embeddings client factory.

Provides a factory function for creating the embeddings model instance.
Initialised once during application lifespan startup and reused across
all requests.
"""

from langchain_openai import AzureOpenAIEmbeddings

from app.infrastructure.settings import settings
from app.logging import logger


def get_embeddings_model() -> AzureOpenAIEmbeddings:
    """Create the Azure OpenAI embeddings model.

    Returns
    -------
    AzureOpenAIEmbeddings
        Configured embeddings model instance.

    """
    logger.info(f'Creating embeddings model: {settings.AZURE_OPENAI_EMBEDDINGS_MODEL_NAME}')
    return AzureOpenAIEmbeddings(
        model=settings.AZURE_OPENAI_EMBEDDINGS_MODEL_NAME,
        openai_api_version=settings.AZURE_OPENAI_EMBEDDINGS_VERSION,
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        api_key=settings.AZURE_OPENAI_API_KEY,
    )
