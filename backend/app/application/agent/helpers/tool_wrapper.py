"""Wrappers for LangGraph ``ToolNode`` tool calls.

These wrappers add logging and error handling around every tool
invocation. Pass them to ``ToolNode(wrap_tool_call=..., awrap_tool_call=...)``
when constructing the tool node in the graph builder.
"""

from collections.abc import Awaitable, Callable

from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from app.application.agent.helpers.utils import get_current_timestamp
from app.logging import logger


def tool_response_wrapper(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """Log invocation and catch errors for synchronous tool calls."""
    tool_call = request.tool_call
    tool_name = tool_call['name']
    tool_args = tool_call['args']

    logger.info(f"Invoking tool '{tool_name}' with args={tool_args}")

    if request.tool is None:
        logger.warning(f"Tool '{tool_name}' not found.")
        return ToolMessage(
            content=f"Error: Tool '{tool_name}' is not available.",
            tool_call_id=tool_call['id'],
            name=tool_name,
            status='error',
            additional_kwargs={'timestamp': get_current_timestamp()},
        )

    try:
        result: ToolMessage | Command = handler(request)
        if isinstance(result, ToolMessage):
            logger.info(f"Tool '{tool_name}' completed successfully.")
        elif isinstance(result, Command):
            logger.info(f"Tool '{tool_name}' returned Command.")
        return result
    except Exception as e:
        logger.error(f"Error executing tool '{tool_name}': {e}")
        return ToolMessage(
            content='An error occurred while executing the tool.',
            tool_call_id=tool_call['id'],
            name=tool_name,
            status='error',
            additional_kwargs={'timestamp': get_current_timestamp()},
        )


async def atool_response_wrapper(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
) -> ToolMessage | Command:
    """Asynchronous wrapper — logs invocation and catches errors."""
    tool_call = request.tool_call
    tool_name = tool_call['name']
    tool_args = tool_call['args']

    logger.info(f"Invoking tool '{tool_name}' with args={tool_args}")

    try:
        result: ToolMessage | Command = await handler(request)
        if isinstance(result, ToolMessage):
            logger.info(f"Tool '{tool_name}' completed successfully.")
        elif isinstance(result, Command):
            logger.info(f"Tool '{tool_name}' returned Command.")
        return result
    except Exception as e:
        logger.error(f"Error executing tool '{tool_name}': {e}")
        return ToolMessage(
            content='An error occurred while executing the tool.',
            tool_call_id=tool_call['id'],
            name=tool_name,
            status='error',
            additional_kwargs={'timestamp': get_current_timestamp()},
        )
