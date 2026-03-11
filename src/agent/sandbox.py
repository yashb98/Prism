"""Docker REPL sandbox configuration and management.

The RLM library provides built-in Docker sandbox support via
``environment="docker"``. This module provides configuration helpers
and Docker availability checks.
"""

from __future__ import annotations

import subprocess

from loguru import logger

SANDBOX_IMAGE = "python:3.11-slim"


def get_environment_kwargs(image: str | None = None) -> dict:
    """Build the environment_kwargs dict for the RLM constructor.

    Args:
        image: Docker image to use for the sandbox. Defaults to
               python:3.11-slim.

    Returns:
        Dict suitable for ``RLM(environment_kwargs=...)``.
    """
    return {
        "image": image or SANDBOX_IMAGE,
    }


def verify_docker_available() -> bool:
    """Check that the Docker daemon is running.

    Returns:
        True if Docker is available and responsive.
    """
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=10,
        )
        if result.returncode == 0:
            logger.debug("Docker daemon is available")
            return True
        logger.warning("Docker daemon not responding (exit code {})", result.returncode)
        return False
    except FileNotFoundError:
        logger.warning("Docker CLI not found on PATH")
        return False
    except subprocess.TimeoutExpired:
        logger.warning("Docker info timed out")
        return False
