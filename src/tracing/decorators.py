"""Custom decorators for Langfuse tracing with PRISM-specific metadata.

Re-exports langfuse's @observe for convenience and adds PRISM-specific
wrappers for RLM pipeline calls, retrieval, and trajectory bridging.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from typing import Any

from langfuse.decorators import langfuse_context, observe  # noqa: F401 — re-export
from loguru import logger

from src.tracing.langfuse_setup import get_langfuse


def trace_rlm_call(func: Callable) -> Callable:
    """Decorator that wraps an RLM pipeline call with Langfuse tracing.

    Captures execution time, token usage, and error state. Creates a
    top-level trace with PRISM-specific tags.

    Args:
        func: The pipeline function to wrap. Should accept a ``query`` kwarg
              or positional arg and return a result with ``token_usage`` and
              ``execution_time`` attributes.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        langfuse = get_langfuse()
        trace = langfuse.trace(
            name=f"prism.{func.__name__}",
            tags=["rlm", "phase1"],
            metadata={"function": func.__qualname__},
        )
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            trace.update(
                output={"answer": getattr(result, "answer", str(result))},
                metadata={
                    "execution_time_s": round(elapsed, 3),
                    "token_usage": getattr(result, "token_usage", {}),
                    "function": func.__qualname__,
                },
            )
            return result
        except Exception as exc:
            elapsed = time.perf_counter() - start
            trace.update(
                level="ERROR",
                status_message=str(exc),
                metadata={
                    "execution_time_s": round(elapsed, 3),
                    "error": str(exc),
                    "function": func.__qualname__,
                },
            )
            logger.exception("RLM call failed in {}", func.__qualname__)
            raise

    return wrapper


def trace_retrieval(func: Callable) -> Callable:
    """Decorator that traces a Qdrant retrieval call.

    Logs query text, result count, and top scores.

    Args:
        func: A retrieval function that accepts ``query`` and returns a list
              of results.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        langfuse = get_langfuse()
        query = kwargs.get("query") or (args[1] if len(args) > 1 else "unknown")
        span = langfuse.span(
            name=f"retrieval.{func.__name__}",
            input={"query": str(query)},
        )
        start = time.perf_counter()
        try:
            results = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            span.update(
                output={
                    "num_results": len(results) if results else 0,
                    "top_scores": [getattr(r, "score", None) for r in (results or [])[:5]],
                },
                metadata={"latency_ms": round(elapsed * 1000, 1)},
            )
            span.end()
            return results
        except Exception as exc:
            span.update(level="ERROR", status_message=str(exc))
            span.end()
            raise

    return wrapper


def push_rlm_trajectory_to_langfuse(
    trajectory: dict[str, Any],
    trace_id: str,
) -> None:
    """Bridge an RLMLogger trajectory into Langfuse as nested spans.

    Parses the JSON trajectory from the RLM library's logger and creates
    Langfuse spans for each REPL iteration and sub-LM call.

    Args:
        trajectory: The trajectory dict from RLMLogger (contains iterations,
                    code blocks, llm_query calls, stdout/stderr).
        trace_id: The Langfuse trace ID to attach spans to.
    """
    langfuse = get_langfuse()
    trace = langfuse.trace(id=trace_id)

    iterations = trajectory.get("iterations", [])
    for i, iteration in enumerate(iterations):
        span = trace.span(
            name=f"repl_iteration_{i}",
            input={
                "code": iteration.get("code", ""),
                "iteration": i,
            },
            metadata={"iteration_index": i},
        )

        # Log sub-LM calls within this iteration
        sub_calls = iteration.get("llm_queries", [])
        for j, sub_call in enumerate(sub_calls):
            generation = span.generation(
                name=f"sub_lm_call_{j}",
                model=sub_call.get("model", "unknown"),
                input=sub_call.get("prompt", ""),
                output=sub_call.get("response", ""),
                usage={
                    "input": sub_call.get("input_tokens", 0),
                    "output": sub_call.get("output_tokens", 0),
                },
            )
            generation.end()

        span.update(
            output={
                "stdout": iteration.get("stdout", ""),
                "stderr": iteration.get("stderr", ""),
                "num_sub_calls": len(sub_calls),
            },
        )
        span.end()

    logger.debug(
        "Pushed RLM trajectory to Langfuse: {} iterations, trace={}",
        len(iterations),
        trace_id,
    )
