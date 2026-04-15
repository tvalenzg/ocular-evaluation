"""Structured output models for LLM extraction.

Re-exports all models so imports stay clean:
    from app.domain.entities.structured_output import RouterDecision, TicketProcessResult
"""

from app.domain.entities.structured_output.router_node import RouterDecision
from app.domain.entities.structured_output.ticket_process_node import TicketProcessResult

__all__ = [
    'RouterDecision',
    'TicketProcessResult',
]
