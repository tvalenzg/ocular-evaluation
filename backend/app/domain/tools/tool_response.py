"""Standardised response model for tools.

All tools should return a ``ToolResponse`` serialised to JSON so the LLM
receives a consistent format regardless of the tool implementation.
"""

from typing import Generic, Optional, TypeVar

from pydantic import BaseModel, Field, field_serializer

T = TypeVar('T')


class ToolResponse(BaseModel, Generic[T]):
    """Generic response wrapper for tool outputs.

    Serialises ``data`` so that each Pydantic field includes both its
    ``value`` and ``description``, giving the LLM richer context about
    the returned information.

    Example:
    -------
    >>> class UserInfo(BaseModel):
    ...     name: str = Field(description='Full name of the user')
    >>> ToolResponse(message='ok', data=UserInfo(name='Alice')).model_dump()
    {'message': 'ok', 'data': {'name': {'value': 'Alice', 'description': 'Full name of the user'}}}

    """

    message: str = Field(default='Ok', description='Result message')
    data: Optional[T] = Field(default=None, description='Returned data')

    @field_serializer('data', when_used='always')
    def serialize_data(self, data: Optional[T], _info: object) -> object:
        """Enrich each field with its description for LLM readability."""

        def _recursive_serialize(item: object) -> object:
            if item is None:
                return None

            if isinstance(item, BaseModel):
                serialized: dict[str, object] = {}
                for key, field_info in item.__pydantic_fields__.items():
                    attribute_value = getattr(item, key)
                    serialized_value = _recursive_serialize(attribute_value)
                    description = field_info.description or ''

                    if (
                        isinstance(serialized_value, dict)
                        and 'value' in serialized_value
                        and 'description' in serialized_value
                    ):
                        serialized[key] = serialized_value
                    else:
                        serialized[key] = {
                            'value': serialized_value,
                            'description': description,
                        }
                return serialized

            if isinstance(item, list):
                return [_recursive_serialize(i) for i in item]

            return item

        return _recursive_serialize(data)
