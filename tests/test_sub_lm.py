"""Tests for the sub-LM HTTP client."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from src.sub_lm.base_client import SubLMClient, SubLMResponse

MOCK_CHAT_RESPONSE = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "model": "test-model",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "The methodology uses transformers.",
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
    },
}

MOCK_MODELS_RESPONSE = {
    "object": "list",
    "data": [{"id": "test-model", "object": "model"}],
}


@pytest.mark.asyncio
async def test_complete_success():
    """SubLMClient.complete returns correct SubLMResponse on success."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = MOCK_CHAT_RESPONSE
    mock_response.raise_for_status = MagicMock()

    client = SubLMClient(base_url="http://localhost:8000/v1", model="test-model")
    client._client = AsyncMock(spec=httpx.AsyncClient)
    client._client.post = AsyncMock(return_value=mock_response)

    result = await client.complete("What is the methodology?")

    assert isinstance(result, SubLMResponse)
    assert result.text == "The methodology uses transformers."
    assert result.usage["input_tokens"] == 100
    assert result.usage["output_tokens"] == 20
    assert result.model == "test-model"
    assert result.latency_ms > 0


@pytest.mark.asyncio
async def test_complete_with_system_prompt():
    """SubLMClient.complete includes system message when provided."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = MOCK_CHAT_RESPONSE
    mock_response.raise_for_status = MagicMock()

    client = SubLMClient(base_url="http://localhost:8000/v1", model="test-model")
    client._client = AsyncMock(spec=httpx.AsyncClient)
    client._client.post = AsyncMock(return_value=mock_response)

    await client.complete("test", system="You are a research assistant.")

    call_args = client._client.post.call_args
    payload = call_args.kwargs.get("json") or call_args[1].get("json")
    messages = payload["messages"]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "You are a research assistant."


@pytest.mark.asyncio
async def test_complete_disables_thinking():
    """SubLMClient.complete disables Qwen3 thinking mode."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = MOCK_CHAT_RESPONSE
    mock_response.raise_for_status = MagicMock()

    client = SubLMClient(base_url="http://localhost:8000/v1", model="test-model")
    client._client = AsyncMock(spec=httpx.AsyncClient)
    client._client.post = AsyncMock(return_value=mock_response)

    await client.complete("test")

    call_args = client._client.post.call_args
    payload = call_args.kwargs.get("json") or call_args[1].get("json")
    assert payload["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.asyncio
async def test_health_check_success():
    """SubLMClient.health returns True when server is responsive."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200

    client = SubLMClient(base_url="http://localhost:8000/v1")
    client._client = AsyncMock(spec=httpx.AsyncClient)
    client._client.get = AsyncMock(return_value=mock_response)

    assert await client.health() is True


@pytest.mark.asyncio
async def test_health_check_failure():
    """SubLMClient.health returns False when server is unreachable."""
    client = SubLMClient(base_url="http://localhost:8000/v1")
    client._client = AsyncMock(spec=httpx.AsyncClient)
    client._client.get = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))

    assert await client.health() is False


@pytest.mark.asyncio
async def test_batch_complete():
    """SubLMClient.complete_batch runs concurrent requests."""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = MOCK_CHAT_RESPONSE
    mock_response.raise_for_status = MagicMock()

    client = SubLMClient(base_url="http://localhost:8000/v1", model="test-model")
    client._client = AsyncMock(spec=httpx.AsyncClient)
    client._client.post = AsyncMock(return_value=mock_response)

    results = await client.complete_batch(["prompt1", "prompt2", "prompt3"])

    assert len(results) == 3
    assert all(isinstance(r, SubLMResponse) for r in results)
    assert client._client.post.call_count == 3
