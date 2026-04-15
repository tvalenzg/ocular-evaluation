"""Logging configuration."""

import logging
import sys

from app.config import APP_NAME, LOG_LEVEL


def get_logger(name: str | None = None) -> logging.Logger:
    """Get a configured logger instance.

    Parameters
    ----------
    name : str | None
        Logger name. Defaults to ``APP_NAME`` from ``config.py``.

    Returns
    -------
    logging.Logger
        Configured logger instance.

    """
    logger = logging.getLogger(name or APP_NAME)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

    return logger


logger = get_logger()
