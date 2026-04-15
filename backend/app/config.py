"""Application-level constants.

Defines the application name used by the logger. Environment-dependent
settings (API keys, ports, etc.) belong in ``infrastructure/settings.py``.
"""

# Change this value once when creating a new agent from the template.
APP_NAME: str = 'my-pipeline-agent'
LOG_LEVEL: str = 'INFO'
