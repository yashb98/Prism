"""Tests for the core RLM pipeline and root model prompt construction."""

from __future__ import annotations

from src.agent.root_model import build_context_payload, build_root_prompt


class TestBuildRootPrompt:
    """Tests for root prompt construction."""

    def test_includes_query(self, sample_search_results):
        query = "What is the RLM paradigm?"
        prompt = build_root_prompt(query, sample_search_results)
        assert "What is the RLM paradigm?" in prompt

    def test_includes_repl_instructions(self, sample_search_results):
        prompt = build_root_prompt("test query", sample_search_results)
        assert "llm_query" in prompt
        assert "FINAL" in prompt
        assert "context" in prompt

    def test_includes_sources_summary(self, sample_search_results):
        prompt = build_root_prompt("test query", sample_search_results)
        assert "2512.24601" in prompt
        assert "Score" in prompt or "score" in prompt

    def test_empty_chunks(self):
        prompt = build_root_prompt("test query", [])
        assert "test query" in prompt


class TestBuildContextPayload:
    """Tests for context payload construction."""

    def test_concatenates_chunks(self, sample_search_results):
        payload = build_context_payload(sample_search_results)
        assert "RLM paradigm" in payload
        assert "llm_query()" in payload
        assert "Docker containers" in payload

    def test_includes_source_headers(self, sample_search_results):
        payload = build_context_payload(sample_search_results)
        assert "Source: 2512.24601" in payload

    def test_truncation(self, sample_search_results):
        payload = build_context_payload(sample_search_results, max_chars=100)
        assert len(payload) <= 200  # Allow for header overhead

    def test_empty_chunks(self):
        payload = build_context_payload([])
        assert payload == ""

    def test_preserves_order(self, sample_search_results):
        payload = build_context_payload(sample_search_results)
        rlm_pos = payload.find("RLM paradigm")
        docker_pos = payload.find("Docker containers")
        assert rlm_pos < docker_pos
