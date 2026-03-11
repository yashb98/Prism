"""Langfuse client initialisation and singleton management.

Provides a singleton Langfuse client configured from PRISM settings.
Call init_langfuse() once at startup; use get_langfuse() elsewhere.
"""

from __future__ import annotations

import os

from langfuse import Langfuse
from loguru import logger

from src.config import settings

_langfuse_client: Langfuse | None = None


def init_langfuse() -> Langfuse:
    """Initialise the global Langfuse client from PRISM settings.

    Sets the required environment variables for the langfuse decorator-based
    API (which reads from env) and returns a client instance for direct use.

    Returns:
        Configured Langfuse client.
    """
    global _langfuse_client
    if _langfuse_client is not None:
        return _langfuse_client

    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)

    _langfuse_client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )
    logger.info("Langfuse client initialised (host={})", settings.langfuse_host)
    return _langfuse_client


def get_langfuse() -> Langfuse:
    """Return the singleton Langfuse client, initialising if needed.

    Returns:
        The global Langfuse client.
    """
    if _langfuse_client is None:
        return init_langfuse()
    return _langfuse_client


def flush_langfuse() -> None:
    """Flush pending Langfuse events.

    Important for short-lived scripts to ensure all traces are sent.
    """
    if _langfuse_client is not None:
        _langfuse_client.flush()
        logger.debug("Langfuse client flushed")
