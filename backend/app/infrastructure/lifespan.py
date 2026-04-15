"""Lifespan context manager for the FastAPI application.

Handles startup and shutdown events: initialise LLM clients, ML classifier,
compile the agent graph, set up Langfuse traceability, and store shared
resources on ``app.state``.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.application.agent.builder import build_graph
from app.application.agent.tools import GUARDRAIL_TOOLS
from app.application.services.classifier import TicketClassifier
from app.infrastructure.external.embeddings.client import get_embeddings_model
from app.infrastructure.external.llm.client import (
    get_clarification_llm,
    get_output_guardrail_llm,
    get_process_llm,
    get_router_llm,
    get_ticket_process_llm,
)
from app.infrastructure.external.traceability.langfuse import get_langfuse_handler
from app.infrastructure.settings import settings
from app.logging import logger


async def setup_llm(app: FastAPI) -> None:
    """Initialise LLM client instances."""
    try:
        app.state.llm_router = get_router_llm()
        app.state.llm_ticket_process = get_ticket_process_llm()
        app.state.llm_knowledge_process = get_process_llm()
        app.state.llm_output_guardrail = get_output_guardrail_llm()
        app.state.llm_clarification = get_clarification_llm()
        logger.info(
            f'LLM clients initialised — router: {settings.ROUTER_LLM_DEPLOYMENT}, '
            f'ticket_process: {settings.TICKET_PROCESS_LLM_DEPLOYMENT}, '
            f'knowledge_process: {settings.PROCESS_LLM_DEPLOYMENT}, '
            f'output_guardrail: {settings.OUTPUT_GUARDRAIL_LLM_DEPLOYMENT}, '
            f'clarification: {settings.CLARIFICATION_LLM_DEPLOYMENT}'
        )
    except Exception as e:
        logger.critical(f'Error initialising LLM: {e}')
        raise


async def setup_classifier(app: FastAPI) -> None:
    """Initialise the ML ticket classifier."""
    try:
        embeddings = get_embeddings_model()
        app.state.classifier = TicketClassifier(embeddings_model=embeddings)
        logger.info('ML ticket classifier initialised')
    except Exception as e:
        logger.critical(f'Error initialising classifier: {e}')
        raise


async def setup_traceability(app: FastAPI) -> None:
    """Initialise the Langfuse callback handler for traceability."""
    try:
        handler = get_langfuse_handler()
        app.state.langfuse_handler = handler
        logger.info('Langfuse traceability handler initialised')
    except Exception as e:
        logger.warning(f'Langfuse initialisation failed (non-critical): {e}')
        app.state.langfuse_handler = None


async def setup_graph(app: FastAPI) -> None:
    """Build and compile the agent graph."""
    compiled_graph = build_graph(
        llm_router=app.state.llm_router,
        llm_ticket_process=app.state.llm_ticket_process,
        llm_knowledge_process=app.state.llm_knowledge_process,
        llm_output_guardrail=app.state.llm_output_guardrail,
        llm_clarification=app.state.llm_clarification,
        classifier=app.state.classifier,
        guardrail_tools=GUARDRAIL_TOOLS,
    )
    app.state.graph = compiled_graph
    logger.info('Agent graph compiled successfully')


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan — startup and shutdown."""
    logger.info('Initialising application resources...')

    await setup_llm(app)
    await setup_classifier(app)
    await setup_traceability(app)
    await setup_graph(app)

    logger.info('Application startup complete')

    yield

    # === SHUTDOWN ===
    logger.info('Shutting down application...')
    logger.info('Application shutdown complete')
