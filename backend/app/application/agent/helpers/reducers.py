"""Reducer functions for LangGraph state fields.

Reducers define how concurrent writes to the same state field are merged.
Used with ``Annotated[type, reducer]`` in the state definition.
"""


def reduce_error_message(current: str, update: str) -> str:
    """Keep the first non-empty error message.

    When multiple nodes (e.g. parallel branches) write to ``error_message``,
    this reducer preserves the earliest error and discards later ones.
    """
    if current and update:
        return current
    return current or update
