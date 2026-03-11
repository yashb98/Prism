"""vLLM serving utilities and health check for Qwen3-8B sub-LM.

This module does NOT start vLLM programmatically — vLLM is a separate
process requiring GPU access. It provides constants, health checks, and
the documented serve command.
"""

from __future__ import annotations

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings

DEFAULT_MODEL = "mit-oasys/rlm-qwen3-8b-v0.1"
FALLBACK_MODEL = "Qwen/Qwen3-8B-AWQ"

SERVE_COMMANDS: dict[str, str] = {
    "default": f"vllm serve {DEFAULT_MODEL} --port 8000 --dtype auto --max-model-len 32768",
    "awq": f"vllm serve {FALLBACK_MODEL} --quantization awq --port 8000 --max-model-len 32768",
    "a100": f"vllm serve {DEFAULT_MODEL} --port 8000 --dtype auto --max-model-len 65536",
}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def check_vllm_health(base_url: str | None = None) -> bool:
    """Check if the vLLM server is responsive.

    Args:
        base_url: The vLLM server base URL. Defaults to settings.

    Returns:
        True if the server responds to /v1/models.
    """
    url = base_url or settings.vllm_base_url
    try:
        resp = httpx.get(f"{url}/models", timeout=5.0)
        return resp.status_code == 200
    except httpx.ConnectError:
        return False


@retry(
    stop=stop_after_attempt(60),
    wait=wait_exponential(min=2, max=10),
)
def wait_for_vllm(base_url: str | None = None) -> None:
    """Block until the vLLM server is healthy.

    Args:
        base_url: The vLLM server base URL.

    Raises:
        RuntimeError: If the server does not become healthy within retries.
    """
    url = base_url or settings.vllm_base_url
    resp = httpx.get(f"{url}/models", timeout=5.0)
    if resp.status_code != 200:
        raise RuntimeError(f"vLLM not ready: status {resp.status_code}")
    logger.info("vLLM server is healthy at {}", url)
