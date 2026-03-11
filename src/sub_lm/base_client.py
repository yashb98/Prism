"""HTTP client for sub-LM calls via vLLM's OpenAI-compatible API.

Provides an async client for calling Qwen3-8B (or the RL post-trained
variant) served by vLLM. Disables Qwen3's thinking mode by default
to save tokens in the sub-LM role.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings


@dataclass
class SubLMResponse:
    """Response from a sub-LM completion call."""

    text: str
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""
    latency_ms: float = 0.0


class SubLMClient:
    """Async HTTP client for vLLM's OpenAI-compatible chat completions API.

    Args:
        base_url: vLLM server base URL (e.g. ``http://localhost:8000/v1``).
        model: Model name as registered in vLLM.
        timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (base_url or settings.vllm_base_url).rstrip("/")
        self.model = model or settings.vllm_model
        self.timeout = timeout
        self._client = httpx.AsyncClient(timeout=timeout)

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=5))
    async def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_tokens: int = 4096,
    ) -> SubLMResponse:
        """Send a chat completion request to the sub-LM.

        Args:
            prompt: The user message content.
            system: Optional system message.
            temperature: Sampling temperature. Qwen3 recommends 0.7.
            top_p: Nucleus sampling threshold.
            max_tokens: Maximum tokens to generate.

        Returns:
            SubLMResponse with generated text and usage stats.
        """
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": False},
            },
        }

        start = time.perf_counter()
        resp = await self._client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        resp.raise_for_status()

        data = resp.json()
        choice = data["choices"][0]
        usage = data.get("usage", {})

        return SubLMResponse(
            text=choice["message"]["content"],
            usage={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
            model=data.get("model", self.model),
            latency_ms=round(elapsed_ms, 1),
        )

    async def complete_batch(
        self,
        prompts: list[str],
        system: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_tokens: int = 4096,
    ) -> list[SubLMResponse]:
        """Send concurrent chat completion requests.

        Args:
            prompts: List of user messages to complete.
            system: Optional shared system message.
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            max_tokens: Max tokens per response.

        Returns:
            List of SubLMResponse in the same order as prompts.
        """
        tasks = [
            self.complete(
                prompt=p,
                system=system,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            for p in prompts
        ]
        return await asyncio.gather(*tasks)

    async def health(self) -> bool:
        """Check if the vLLM server is responsive.

        Returns:
            True if the server responds to /v1/models.
        """
        try:
            resp = await self._client.get(f"{self.base_url}/models")
            return resp.status_code == 200
        except httpx.ConnectError:
            logger.warning("vLLM server not reachable at {}", self.base_url)
            return False
