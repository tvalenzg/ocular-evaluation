"""FastAPI application factory.

Creates and configures the FastAPI instance and registers routers.
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.domain.api.response import AgentResponse
from app.infrastructure.api.routers import agent, health
from app.infrastructure.lifespan import lifespan
from app.logging import logger


def get_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns
    -------
    FastAPI
        Configured FastAPI application instance.

    """
    app = FastAPI(
        title='Pipeline Agent API',
        description='Hexagonal LangGraph DAG pipeline microservice',
        version='1.0.0',
        docs_url='/docs',
        redoc_url='/redoc',
        lifespan=lifespan,
    )

    app.include_router(health.router, tags=['Health'])
    app.include_router(agent.router, prefix='/v1', tags=['Agent'])

    @app.get('/')
    async def root():
        """Root endpoint — redirects to docs."""
        return {'message': 'Pipeline Agent API', 'docs': '/docs'}

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):  # noqa: ARG001
        """Catch-all handler for unhandled exceptions."""
        logger.error(f'Unhandled exception: {exc}', exc_info=True)
        body = AgentResponse(
            data=None,
            message='Internal server error',
            status='error',
            error_type='internal_error',
        )
        return JSONResponse(
            status_code=500,
            content=body.model_dump(exclude_none=True),
        )

    return app
