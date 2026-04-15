"""Response models for the agent API."""

from typing import Literal

from pydantic import BaseModel, Field

from app.domain.entities.result import ErrorType


class AgentResponse(BaseModel):
    """Response model for agent interaction."""

    data: dict | None = Field(default=None, description='Processed output data')
    message: str = Field(description='Human-readable result or error description')
    status: Literal['success', 'error'] = Field(default='success', description='Response status')
    error_type: ErrorType | None = Field(
        default=None, description='Error category when status is error'
    )


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str = Field(description='Health status')
    service: str = Field(description='Service name')
    message: str = Field(description='Status message')
