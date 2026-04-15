"""Langfuse traceability integration.

Provides a callback handler that automatically traces all LangChain
and LangGraph operations (LLM calls, node executions, chains) to
Langfuse for observability and debugging.

Langfuse v4 reads credentials from environment variables:
- LANGFUSE_SECRET_KEY
- LANGFUSE_PUBLIC_KEY
- LANGFUSE_HOST

Since pydantic-settings loads .env into the settings object but NOT
into ``os.environ``, we explicitly set the env vars before creating
the handler so Langfuse can discover them.

Langfuse docs: https://langfuse.com/docs/integrations/langchain
"""

import os

from langfuse.langchain import CallbackHandler

from app.infrastructure.settings import settings
from app.logging import logger


def get_langfuse_handler() -> CallbackHandler | None:
    """Create a Langfuse callback handler for LangChain traceability.

    Returns ``None`` if Langfuse credentials are not configured,
    allowing the application to run without traceability in local dev.
    """
    if not settings.LANGFUSE_SECRET_KEY or not settings.LANGFUSE_PUBLIC_KEY:
        logger.warning('Langfuse credentials not configured — traceability disabled')
        return None

    os.environ['LANGFUSE_SECRET_KEY'] = settings.LANGFUSE_SECRET_KEY
    os.environ['LANGFUSE_PUBLIC_KEY'] = settings.LANGFUSE_PUBLIC_KEY
    if settings.LANGFUSE_HOST:
        os.environ['LANGFUSE_HOST'] = settings.LANGFUSE_HOST

    handler = CallbackHandler()

    logger.info(f'Langfuse handler created — host: {settings.LANGFUSE_HOST}')
    return handler
