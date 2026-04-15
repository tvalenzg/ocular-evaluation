"""LLM client factory.

Provides factory functions for creating Azure OpenAI LLM client instances.
These are initialised once during application lifespan startup and
reused across all requests.

Each node has its own fully independent Azure OpenAI client
(endpoint, API key, deployment, api_version) so they can point to
different resources, models, or API versions.

- Router: cheap model (e.g. gpt-4o-mini) with RouterDecision structured output
- Ticket process: powerful model with TicketProcessResult structured output
- Knowledge process: powerful model without structured output (free-text answers)
- Output Guardrail: cheap model without structured output (uses tool binding)
- Clarification: cheap model for personalized clarification prompts
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import AzureChatOpenAI

from app.domain.entities.structured_output import RouterDecision, TicketProcessResult
from app.infrastructure.settings import settings
from app.logging import logger


def get_router_llm() -> BaseChatModel:
    """Create the router node LLM with structured output.

    Returns
    -------
    BaseChatModel
        LLM instance with ``RouterDecision`` structured output bound.

    """
    logger.info(f'Creating router LLM: {settings.ROUTER_LLM_DEPLOYMENT}')
    return AzureChatOpenAI(
        azure_endpoint=settings.ROUTER_LLM_ENDPOINT,
        api_key=settings.ROUTER_LLM_API_KEY,
        api_version=settings.ROUTER_LLM_API_VERSION,
        azure_deployment=settings.ROUTER_LLM_DEPLOYMENT,
    ).with_structured_output(RouterDecision)


def get_process_llm() -> BaseChatModel:
    """Create the knowledge process node LLM (no structured output).

    Returns
    -------
    BaseChatModel
        Raw LLM instance for free-text knowledge query answers.

    """
    logger.info(f'Creating knowledge process LLM: {settings.PROCESS_LLM_DEPLOYMENT}')
    return AzureChatOpenAI(
        azure_endpoint=settings.PROCESS_LLM_ENDPOINT,
        api_key=settings.PROCESS_LLM_API_KEY,
        api_version=settings.PROCESS_LLM_API_VERSION,
        azure_deployment=settings.PROCESS_LLM_DEPLOYMENT,
    )


def get_ticket_process_llm() -> BaseChatModel:
    """Create the ticket process node LLM with structured output.

    Returns
    -------
    BaseChatModel
        LLM instance with ``TicketProcessResult`` structured output bound.

    """
    logger.info(f'Creating ticket process LLM: {settings.TICKET_PROCESS_LLM_DEPLOYMENT}')
    return AzureChatOpenAI(
        azure_endpoint=settings.TICKET_PROCESS_LLM_ENDPOINT,
        api_key=settings.TICKET_PROCESS_LLM_API_KEY,
        api_version=settings.TICKET_PROCESS_LLM_API_VERSION,
        azure_deployment=settings.TICKET_PROCESS_LLM_DEPLOYMENT,
    ).with_structured_output(TicketProcessResult)


def get_output_guardrail_llm() -> BaseChatModel:
    """Create the output guardrail node LLM (no structured output — tools bound at node).

    Returns
    -------
    BaseChatModel
        Raw LLM instance. Tools are bound in the OutputGuardrailNode
        via ``bind_tools()``.

    """
    logger.info(f'Creating output guardrail LLM: {settings.OUTPUT_GUARDRAIL_LLM_DEPLOYMENT}')
    return AzureChatOpenAI(
        azure_endpoint=settings.OUTPUT_GUARDRAIL_LLM_ENDPOINT,
        api_key=settings.OUTPUT_GUARDRAIL_LLM_API_KEY,
        api_version=settings.OUTPUT_GUARDRAIL_LLM_API_VERSION,
        azure_deployment=settings.OUTPUT_GUARDRAIL_LLM_DEPLOYMENT,
    )


def get_clarification_llm() -> BaseChatModel:
    """Create the clarification node LLM (no structured output).

    Returns
    -------
    BaseChatModel
        Raw LLM instance for generating personalised clarification prompts.

    """
    logger.info(f'Creating clarification LLM: {settings.CLARIFICATION_LLM_DEPLOYMENT}')
    return AzureChatOpenAI(
        azure_endpoint=settings.CLARIFICATION_LLM_ENDPOINT,
        api_key=settings.CLARIFICATION_LLM_API_KEY,
        api_version=settings.CLARIFICATION_LLM_API_VERSION,
        azure_deployment=settings.CLARIFICATION_LLM_DEPLOYMENT,
    )
