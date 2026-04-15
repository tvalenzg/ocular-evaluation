"""Immutable request context for the agent graph.

Defines a ``TypedDict`` with per-request dependencies that are set once
at invocation time and never modified during the request lifecycle.

Use this to pass metadata that nodes need but that should not be part
of the mutable processing state (e.g. user identity, environment).
"""

from typing import TypedDict


class ContextSchema(TypedDict, total=False):
    """Immutable per-request context injected into the graph."""

    user_id: str
    conversation_id: str
    environment: str
    source: str
