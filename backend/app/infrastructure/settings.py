"""Application settings.

Uses pydantic-settings to load configuration from environment variables
and an optional ``.env`` file.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore',
    )

    # ── Router Node LLM ──
    ROUTER_LLM_ENDPOINT: str
    ROUTER_LLM_API_KEY: str
    ROUTER_LLM_API_VERSION: str
    ROUTER_LLM_DEPLOYMENT: str

    # ── Process Node LLM ──
    PROCESS_LLM_ENDPOINT: str
    PROCESS_LLM_API_KEY: str
    PROCESS_LLM_API_VERSION: str
    PROCESS_LLM_DEPLOYMENT: str

    # ── Ticket Process Node LLM ──
    TICKET_PROCESS_LLM_ENDPOINT: str
    TICKET_PROCESS_LLM_API_KEY: str
    TICKET_PROCESS_LLM_API_VERSION: str
    TICKET_PROCESS_LLM_DEPLOYMENT: str

    # ── Output Guardrail Node LLM ──
    OUTPUT_GUARDRAIL_LLM_ENDPOINT: str
    OUTPUT_GUARDRAIL_LLM_API_KEY: str
    OUTPUT_GUARDRAIL_LLM_API_VERSION: str
    OUTPUT_GUARDRAIL_LLM_DEPLOYMENT: str

    # ── Clarification Node LLM ──
    CLARIFICATION_LLM_ENDPOINT: str
    CLARIFICATION_LLM_API_KEY: str
    CLARIFICATION_LLM_API_VERSION: str
    CLARIFICATION_LLM_DEPLOYMENT: str

    # ── Azure OpenAI Embeddings ──
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_API_KEY: str
    AZURE_OPENAI_EMBEDDINGS_MODEL_NAME: str
    AZURE_OPENAI_EMBEDDINGS_VERSION: str

    # ── Langfuse Traceability (optional) ──
    LANGFUSE_SECRET_KEY: str = ''
    LANGFUSE_PUBLIC_KEY: str = ''
    LANGFUSE_HOST: str = ''

    # ── Application ──
    APP_ENV: str
    APP_HOST: str
    APP_PORT: int
    APP_RELOAD: bool
    APP_WORKERS: int


settings = AppSettings()
