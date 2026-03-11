"""Direct GPT-4o baseline runner for comparison against PRISM.

Sends the full context + question directly to GPT-4o (no RLM recursion,
no decomposition) to establish the baseline PRISM should beat by 2x.

Usage::

    python -m src.evaluation.baseline --questions data/benchmark/questions.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from langfuse.decorators import observe
from loguru import logger
from openai import OpenAI

from src.config import settings
from src.evaluation.benchmark import BenchmarkResult
from src.evaluation.metrics import PRISMEvaluator, cost_per_query
from src.ingestion.chunker import QdrantIndexer


class BaselineRunner:
    """Run direct GPT-4o inference as a baseline comparison.

    Sends the full retrieved context + question to GPT-4o without
    any RLM decomposition. Truncates context to fit the model's
    context window.

    Args:
        model: OpenAI model to use for baseline.
        max_context_chars: Maximum context characters to send.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        max_context_chars: int = 100_000,
    ) -> None:
        self.model = model
        self.max_context_chars = max_context_chars
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.indexer = QdrantIndexer()
        self.evaluator = PRISMEvaluator()

    @observe(name="baseline_run")
    def run(self, questions_path: str = "data/benchmark/questions.json") -> BenchmarkResult:
        """Run the baseline evaluation on all benchmark questions.

        Args:
            questions_path: Path to the questions JSON file.

        Returns:
            BenchmarkResult for comparison against PRISM.
        """
        path = Path(questions_path)
        if not path.exists():
            logger.error("Questions file not found: {}", path)
            return BenchmarkResult()

        with open(path) as f:
            questions = json.load(f)

        results: list[dict] = []
        total_faith = 0.0
        total_rel = 0.0
        total_correct = 0.0
        total_latency = 0.0
        total_cost = 0.0

        for i, question in enumerate(questions):
            logger.info(
                "Baseline [{}/{}]: {}",
                i + 1,
                len(questions),
                question["question"][:60],
            )

            # Retrieve context
            chunks = self.indexer.search(query=question["question"], top_k=15)
            context = "\n\n".join(c.text for c in chunks)[: self.max_context_chars]

            # Direct GPT-4o call
            start = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a research assistant. Answer the question "
                                "based on the provided context. Cite your sources."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Context:\n{context}\n\n"
                                f"Question: {question['question']}\n\n"
                                "Provide a thorough, evidence-based answer."
                            ),
                        },
                    ],
                    temperature=0.3,
                    max_tokens=4096,
                )
                elapsed = time.perf_counter() - start
                answer = response.choices[0].message.content or ""
                usage = {
                    "input_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "output_tokens": response.usage.completion_tokens if response.usage else 0,
                }
            except Exception:
                logger.exception("Baseline failed on question {}", question["id"])
                results.append({"id": question["id"], "error": True})
                continue

            # Evaluate
            scores = self.evaluator.evaluate_single(
                query=question["question"],
                answer=answer,
                contexts=[c.text for c in chunks],
                ground_truth=question["ground_truth"],
            )

            query_cost = cost_per_query(
                usage,
                root_input_rate=2.5,  # GPT-4o rates (approximate GBP)
                root_output_rate=10.0,
            )

            entry = {
                "id": question["id"],
                "question": question["question"],
                "answer": answer[:500],
                "faithfulness": scores.faithfulness,
                "answer_relevancy": scores.answer_relevancy,
                "factual_correctness": scores.factual_correctness,
                "latency_s": round(elapsed, 2),
                "cost_gbp": query_cost,
                "error": False,
            }
            results.append(entry)

            total_faith += scores.faithfulness
            total_rel += scores.answer_relevancy
            total_correct += scores.factual_correctness
            total_latency += elapsed
            total_cost += query_cost

        n = max(len([r for r in results if not r.get("error")]), 1)

        return BenchmarkResult(
            per_question=results,
            avg_faithfulness=round(total_faith / n, 4),
            avg_relevancy=round(total_rel / n, 4),
            avg_correctness=round(total_correct / n, 4),
            avg_latency=round(total_latency / n, 2),
            total_cost_gbp=round(total_cost, 6),
            num_questions=len(questions),
        )


if __name__ == "__main__":
    import argparse

    from src.tracing.langfuse_setup import flush_langfuse, init_langfuse

    ap = argparse.ArgumentParser(description="Run GPT-4o baseline")
    ap.add_argument("--questions", default="data/benchmark/questions.json")
    args = ap.parse_args()

    init_langfuse()
    runner = BaselineRunner()
    result = runner.run(questions_path=args.questions)

    from src.evaluation.benchmark import BenchmarkRunner

    print(BenchmarkRunner.generate_report(result))
    flush_langfuse()
