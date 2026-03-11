"""Shared pytest fixtures for PRISM tests."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.config import Settings
from src.ingestion.chunker import SearchResult
from src.ingestion.parser import DocumentElement
from src.sub_lm.base_client import SubLMResponse


@pytest.fixture
def mock_settings() -> Settings:
    """Settings with test values — no real API keys."""
    return Settings(
        anthropic_api_key="test-key",
        openai_api_key="test-key",
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
        langfuse_host="http://localhost:3000",
        qdrant_host="localhost",
        qdrant_port=6333,
        qdrant_collection="test_collection",
        vllm_base_url="http://localhost:8000/v1",
        vllm_model="test-model",
        rlm_environment="local",
        rlm_max_iterations=5,
    )


@pytest.fixture
def sample_search_results() -> list[SearchResult]:
    """Sample search results for testing."""
    return [
        SearchResult(
            text="The RLM paradigm treats an LM + REPL as a recursive function.",
            score=0.95,
            source_id="2512.24601",
            metadata={"chunk_index": 0, "total_chunks": 10},
        ),
        SearchResult(
            text="Sub-LM calls are made via llm_query() inside the REPL sandbox.",
            score=0.88,
            source_id="2512.24601",
            metadata={"chunk_index": 1, "total_chunks": 10},
        ),
        SearchResult(
            text="Docker containers provide isolated code execution environments.",
            score=0.72,
            source_id="2512.24601",
            metadata={"chunk_index": 5, "total_chunks": 10},
        ),
    ]


@pytest.fixture
def sample_document_elements() -> list[DocumentElement]:
    """Sample parsed document elements."""
    return [
        DocumentElement(
            text="Recursive Language Models: A New Paradigm",
            element_type="Title",
            metadata={"source_file": "test.pdf", "page_number": 1},
        ),
        DocumentElement(
            text=(
                "We introduce RLM, a framework that treats language models paired "
                "with a REPL as recursive functions. The root model generates Python "
                "code that executes in a sandbox, calling sub-LMs as needed."
            ),
            element_type="NarrativeText",
            metadata={"source_file": "test.pdf", "page_number": 1},
        ),
        DocumentElement(
            text=(
                "Our experiments show that RLM outperforms direct inference on "
                "multi-hop reasoning tasks over large document corpora."
            ),
            element_type="NarrativeText",
            metadata={"source_file": "test.pdf", "page_number": 5},
        ),
    ]


@pytest.fixture
def sample_sub_lm_response() -> SubLMResponse:
    """Sample sub-LM response."""
    return SubLMResponse(
        text="The methodology uses transformer-based architecture with attention.",
        usage={"input_tokens": 150, "output_tokens": 50, "total_tokens": 200},
        model="test-model",
        latency_ms=120.5,
    )


@pytest.fixture
def mock_langfuse():
    """Mock Langfuse client for testing."""
    with patch("src.tracing.langfuse_setup._langfuse_client") as mock_client:
        mock_client.trace = MagicMock()
        mock_client.span = MagicMock()
        mock_client.flush = MagicMock()
        yield mock_client
