"""Tests for the tracing layer."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.tracing.decorators import push_rlm_trajectory_to_langfuse, trace_rlm_call


class TestTraceRlmCall:
    """Tests for the trace_rlm_call decorator."""

    @patch("src.tracing.decorators.get_langfuse")
    def test_creates_trace_on_success(self, mock_get_langfuse):
        mock_langfuse = MagicMock()
        mock_trace = MagicMock()
        mock_langfuse.trace.return_value = mock_trace
        mock_get_langfuse.return_value = mock_langfuse

        @trace_rlm_call
        def dummy_func(query):
            return MagicMock(answer="test answer", token_usage={})

        result = dummy_func("test query")

        mock_langfuse.trace.assert_called_once()
        mock_trace.update.assert_called_once()
        assert result.answer == "test answer"

    @patch("src.tracing.decorators.get_langfuse")
    def test_logs_error_on_failure(self, mock_get_langfuse):
        mock_langfuse = MagicMock()
        mock_trace = MagicMock()
        mock_langfuse.trace.return_value = mock_trace
        mock_get_langfuse.return_value = mock_langfuse

        @trace_rlm_call
        def failing_func(query):
            raise ValueError("Test error")

        import contextlib

        with contextlib.suppress(ValueError):
            failing_func("test query")

        update_call = mock_trace.update.call_args
        assert "ERROR" in str(update_call)


class TestPushRlmTrajectory:
    """Tests for pushing RLM trajectories to Langfuse."""

    @patch("src.tracing.decorators.get_langfuse")
    def test_creates_spans_for_iterations(self, mock_get_langfuse):
        mock_langfuse = MagicMock()
        mock_trace = MagicMock()
        mock_span = MagicMock()
        mock_generation = MagicMock()

        mock_langfuse.trace.return_value = mock_trace
        mock_trace.span.return_value = mock_span
        mock_span.generation.return_value = mock_generation

        mock_get_langfuse.return_value = mock_langfuse

        trajectory = {
            "iterations": [
                {
                    "code": "x = llm_query('test')",
                    "stdout": "result",
                    "stderr": "",
                    "llm_queries": [
                        {
                            "prompt": "test prompt",
                            "response": "test response",
                            "model": "test-model",
                            "input_tokens": 100,
                            "output_tokens": 50,
                        }
                    ],
                },
                {
                    "code": "FINAL(x)",
                    "stdout": "done",
                    "stderr": "",
                    "llm_queries": [],
                },
            ]
        }

        push_rlm_trajectory_to_langfuse(trajectory, trace_id="test-trace-id")

        # Should create spans for each iteration
        assert mock_trace.span.call_count == 2
        # Should create a generation for the sub-LM call in iteration 0
        assert mock_span.generation.call_count == 1

    @patch("src.tracing.decorators.get_langfuse")
    def test_empty_trajectory(self, mock_get_langfuse):
        mock_langfuse = MagicMock()
        mock_trace = MagicMock()
        mock_langfuse.trace.return_value = mock_trace
        mock_get_langfuse.return_value = mock_langfuse

        push_rlm_trajectory_to_langfuse({}, trace_id="test-trace-id")

        # No iterations = no spans
        mock_trace.span.assert_not_called()
