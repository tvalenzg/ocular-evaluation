"""Dependency injection providers for the agent service.

FastAPI ``Depends()`` callables that build service instances from
resources stored on ``app.state`` during lifespan startup.
"""

from fastapi import Request

from app.application.services.agent import AgentService


def get_agent_service(request: Request) -> AgentService:
    """Build an AgentService with dependencies from app.state.

    Parameters
    ----------
    request : Request
        The incoming FastAPI request (used to access ``app.state``).

    Returns
    -------
    AgentService
        Service instance configured with the compiled graph and callbacks.

    """
    graph = request.app.state.graph

    callbacks = []

    langfuse_handler = getattr(request.app.state, 'langfuse_handler', None)
    if langfuse_handler:
        callbacks.append(langfuse_handler)

    return AgentService(graph=graph, callbacks=callbacks)
