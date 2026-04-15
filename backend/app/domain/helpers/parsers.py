"""Parsing utilities for structured output models.

Provides robust JSON parsing for LLM responses that may contain
malformed or trailing data.
"""

import json


def parse_json_string(value: str) -> list:
    """Robustly parse a JSON string that may have trailing garbage data.

    Some LLM providers return JSON arrays as strings with extra
    trailing content. This function handles that gracefully.

    Parameters
    ----------
    value : str
        A string containing a JSON array, possibly with trailing data.

    Returns
    -------
    list
        The parsed JSON array.

    Raises
    ------
    ValueError
        If the string cannot be parsed as a valid JSON array.

    """
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        pass

    try:
        decoder = json.JSONDecoder()
        result, _ = decoder.raw_decode(value)
        return result
    except (json.JSONDecodeError, ValueError):
        pass

    start = value.find('[')
    end = value.rfind(']')
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(value[start : end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f'Cannot parse JSON array from: {value[:100]}...')
