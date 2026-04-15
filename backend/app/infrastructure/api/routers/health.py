"""Health check router.

Provides a working ``/health`` endpoint out of the box.
"""

from fastapi import APIRouter

from app.config import APP_NAME
from app.domain.api.response import HealthResponse

router = APIRouter()


@router.get(
    '/health',
    response_model=HealthResponse,
    summary='Check service health',
    description='Returns the current health status of the service.',
)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status='healthy',
        service=APP_NAME,
        message='Service is running',
    )
