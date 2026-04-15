"""Request models for the agent API.

Define your request model here. Add or remove fields as needed
for your specific use case.
"""

from pydantic import BaseModel, Field


class AgentRequest(BaseModel):
    """Request model for agent invocation."""

    user_id: str = Field(
        description='ID of the user making the request',
        examples=['user_123'],
    )

    conversation_id: str = Field(
        description='ID of the current conversation',
        examples=['conv_456'],
    )

    source: str = Field(
        description='Source of the request',
        examples=['portalia', 'google_chat', 'slack'],
    )

    environment: str = Field(
        description='Environment from which the request is made',
        examples=['local', 'crt', 'dev', 'prd'],
    )

    input_text: str = Field(
        description='The text input to process',
        examples=['Analyze this document...'],
    )

    conversation_history: list[dict] | None = Field(
        default=None,
        description=(
            'Previous conversation turns for multi-turn context. '
            'Each dict has "role" ("user" or "assistant") and "content" (str).'
        ),
        examples=[[{'role': 'user', 'content': 'Hello'}, {'role': 'assistant', 'content': 'Hi!'}]],
    )
