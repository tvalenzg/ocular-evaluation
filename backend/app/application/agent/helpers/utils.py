"""Domain-specific helper utilities for the agent.

Place reusable helper functions, mappings, loaders, parsers, and other
utilities that support the agent's nodes.
"""

from datetime import datetime
from zoneinfo import ZoneInfo


def get_current_timestamp(tz: str = 'UTC') -> str:
    """Get the current timestamp in ISO 8601 format.

    Parameters
    ----------
    tz : str
        Timezone name (e.g. ``'UTC'``, ``'America/Santiago'``).

    Returns
    -------
    str
        ISO 8601 formatted timestamp.

    """
    return datetime.now(ZoneInfo(tz)).isoformat()
