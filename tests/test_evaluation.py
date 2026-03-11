"""Tests for the evaluation metrics module."""

from __future__ import annotations

from src.evaluation.metrics import cost_per_query, source_citation_score


class TestSourceCitationScore:
    """Tests for source_citation_score."""

    def test_all_sources_cited(self):
        answer = "According to 2512.24601 and 2401.12345, the method works."
        sources = ["2512.24601", "2401.12345"]
        assert source_citation_score(answer, sources) == 1.0

    def test_no_sources_cited(self):
        answer = "The method works well."
        sources = ["2512.24601", "2401.12345"]
        assert source_citation_score(answer, sources) == 0.0

    def test_partial_citation(self):
        answer = "As described in 2512.24601, the paradigm is novel."
        sources = ["2512.24601", "2401.12345"]
        assert source_citation_score(answer, sources) == 0.5

    def test_empty_sources(self):
        answer = "Some answer."
        assert source_citation_score(answer, []) == 1.0

    def test_single_source(self):
        answer = "Paper 2512.24601 shows..."
        assert source_citation_score(answer, ["2512.24601"]) == 1.0


class TestCostPerQuery:
    """Tests for cost_per_query calculation."""

    def test_zero_usage(self):
        assert cost_per_query({}) == 0.0

    def test_basic_cost(self):
        usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
        cost = cost_per_query(usage)
        # 1M input * 3.0/1M + 100K output * 15.0/1M = 3.0 + 1.5 = 4.5
        assert cost == 4.5

    def test_sub_lm_free(self):
        usage = {
            "root_input_tokens": 500_000,
            "root_output_tokens": 50_000,
            "sub_input_tokens": 10_000_000,
            "sub_output_tokens": 5_000_000,
        }
        # Local sub-LM is free (rate=0.0)
        cost = cost_per_query(usage)
        expected = 500_000 / 1_000_000 * 3.0 + 50_000 / 1_000_000 * 15.0
        assert abs(cost - expected) < 0.001

    def test_custom_rates(self):
        usage = {"input_tokens": 1_000_000}
        cost = cost_per_query(usage, root_input_rate=5.0)
        assert cost == 5.0
