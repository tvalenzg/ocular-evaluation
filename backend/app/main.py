"""Main entry point for the application."""

import warnings

import uvicorn

from app.infrastructure.api.main import get_app
from app.infrastructure.settings import settings

# Suppress known langchain-openai structured output serialisation noise
warnings.filterwarnings(
    'ignore',
    message='Pydantic serializer warnings',
    category=UserWarning,
)

app = get_app()

if __name__ == '__main__':
    uvicorn.run(
        'app.infrastructure.api.main:get_app',
        workers=settings.APP_WORKERS,
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.APP_RELOAD,
        factory=True,
        log_config=None,
    )
