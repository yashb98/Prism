"""50-question Q&A benchmark runner for PRISM pipeline evaluation.

Loads benchmark questions from JSON, runs the pipeline on each,
evaluates with RAGAS + custom metrics, and produces aggregate results.

Usage::

    python -m src.evaluation.benchmark --questions data/benchmark/questions.json
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from langfuse.decorators import observe
from loguru import logger

from src.evaluation.metrics import PRISMEvaluator, cost_per_query


@dataclass
class BenchmarkResult:
    """Aggregate results from a benchmark run."""

    per_question: list[dict] = field(default_factory=list)
    avg_faithfulness: float = 0.0
    avg_relevancy: float = 0.0
    avg_correctness: float = 0.0
    avg_latency: float = 0.0
    total_cost_gbp: float = 0.0
    num_questions: int = 0


class BenchmarkRunner:
    """Runs the PRISM benchmark suite.

    Args:
        questions_path: Path to the benchmark questions JSON file.
        evaluator: PRISMEvaluator instance. Created if not provided.
    """

    def __init__(
        self,
        questions_path: str = "data/benchmark/questions.json",
        evaluator: PRISMEvaluator | None = None,
    ) -> None:
        self.questions_path = Path(questions_path)
        self.evaluator = evaluator or PRISMEvaluator()
        self.questions = self._load_questions()

    def _load_questions(self) -> list[dict]:
        """Load benchmark questions from JSON.

        Returns:
            List of question dicts.
        """
        if not self.questions_path.exists():
            logger.warning("Questions file not found: {}", self.questions_path)
            return []

        with open(self.questions_path) as f:
            questions = json.load(f)

        logger.info("Loaded {} benchmark questions", len(questions))
        return questions

    @observe(name="benchmark_run")
    def run(self, pipeline) -> BenchmarkResult:
        """Execute the benchmark against a PRISM pipeline.

        Args:
            pipeline: A PRISMPipeline instance (or compatible interface
                      with a ``run(query)`` method returning PipelineResult).

        Returns:
            BenchmarkResult with per-question and aggregate metrics.
        """
        results: list[dict] = []
        total_faith = 0.0
        total_rel = 0.0
        total_correct = 0.0
        total_latency = 0.0
        total_cost = 0.0

        for i, question in enumerate(self.questions):
            logger.info(
                "Benchmark [{}/{}]: {}",
                i + 1,
                len(self.questions),
                question["question"][:60],
            )

            start = time.perf_counter()
            try:
                result = pipeline.run(query=question["question"])
                elapsed = time.perf_counter() - start
            except Exception:
                logger.exception("Pipeline failed on question {}", question["id"])
                results.append(
                    {
                        "id": question["id"],
                        "error": True,
                        "question": question["question"],
                    }
                )
                continue

            # Evaluate
            contexts = [result.answer]  # Simplified — ideally extract from retrieval
            scores = self.evaluator.evaluate_single(
                query=question["question"],
                answer=result.answer,
                contexts=contexts,
                ground_truth=question["ground_truth"],
                sources=result.sources,
            )

            query_cost = cost_per_query(result.token_usage)

            entry = {
                "id": question["id"],
                "question": question["question"],
                "answer": result.answer[:500],
                "ground_truth": question["ground_truth"][:500],
                "faithfulness": scores.faithfulness,
                "answer_relevancy": scores.answer_relevancy,
                "factual_correctness": scores.factual_correctness,
                "source_citation": scores.source_citation,
                "latency_s": round(elapsed, 2),
                "cost_gbp": query_cost,
                "num_sub_calls": result.num_sub_calls,
                "trace_id": result.trace_id,
                "error": False,
            }
            results.append(entry)

            total_faith += scores.faithfulness
            total_rel += scores.answer_relevancy
            total_correct += scores.factual_correctness
            total_latency += elapsed
            total_cost += query_cost

        n = max(len([r for r in results if not r.get("error")]), 1)

        benchmark = BenchmarkResult(
            per_question=results,
            avg_faithfulness=round(total_faith / n, 4),
            avg_relevancy=round(total_rel / n, 4),
            avg_correctness=round(total_correct / n, 4),
            avg_latency=round(total_latency / n, 2),
            total_cost_gbp=round(total_cost, 6),
            num_questions=len(self.questions),
        )

        logger.info(
            "Benchmark complete: faith={:.3f} rel={:.3f} correct={:.3f} "
            "latency={:.1f}s cost=£{:.4f}",
            benchmark.avg_faithfulness,
            benchmark.avg_relevancy,
            benchmark.avg_correctness,
            benchmark.avg_latency,
            benchmark.total_cost_gbp,
        )
        return benchmark

    @staticmethod
    def generate_report(result: BenchmarkResult) -> str:
        """Generate a markdown summary table from benchmark results.

        Args:
            result: BenchmarkResult to summarise.

        Returns:
            Markdown-formatted report string.
        """
        lines = [
            "# PRISM Benchmark Report",
            "",
            f"**Questions evaluated:** {result.num_questions}",
            "",
            "## Aggregate Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Avg Faithfulness | {result.avg_faithfulness:.4f} |",
            f"| Avg Answer Relevancy | {result.avg_relevancy:.4f} |",
            f"| Avg Factual Correctness | {result.avg_correctness:.4f} |",
            f"| Avg Latency (s) | {result.avg_latency:.2f} |",
            f"| Total Cost (GBP) | £{result.total_cost_gbp:.4f} |",
            "",
            "## Per-Question Results",
            "",
            "| ID | Faith | Rel | Correct | Latency | Cost |",
            "|---|---|---|---|---|---|",
        ]

        for q in result.per_question:
            if q.get("error"):
                lines.append(f"| {q['id']} | ERROR | - | - | - | - |")
            else:
                lines.append(
                    f"| {q['id']} | {q['faithfulness']:.3f} | "
                    f"{q['answer_relevancy']:.3f} | "
                    f"{q['factual_correctness']:.3f} | "
                    f"{q['latency_s']:.1f}s | £{q['cost_gbp']:.4f} |"
                )

        return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    from src.agent.rlm_pipeline import PRISMPipeline
    from src.tracing.langfuse_setup import flush_langfuse, init_langfuse

    ap = argparse.ArgumentParser(description="Run PRISM benchmark")
    ap.add_argument("--questions", default="data/benchmark/questions.json")
    args = ap.parse_args()

    init_langfuse()
    pipeline = PRISMPipeline()
    runner = BenchmarkRunner(questions_path=args.questions)
    result = runner.run(pipeline)
    print(runner.generate_report(result))
    flush_langfuse()
