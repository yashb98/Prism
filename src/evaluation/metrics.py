"""RAGAS metric wrappers and custom PRISM evaluation metrics.

Provides a unified evaluator that combines RAGAS metrics (faithfulness,
answer relevancy, factual correctness) with PRISM-specific metrics
(source citation, step coverage, cost per query).
"""

from __future__ import annotations

from dataclasses import dataclass

from langfuse.decorators import observe
from loguru import logger


@dataclass
class EvalScores:
    """Scores from evaluating a single query-answer pair."""

    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    factual_correctness: float = 0.0
    source_citation: float = 0.0
    cost_gbp: float = 0.0


class PRISMEvaluator:
    """Evaluates PRISM pipeline outputs using RAGAS and custom metrics.

    Args:
        evaluator_model: Model name for RAGAS evaluator LLM.
                         Defaults to gpt-4o-mini for cost efficiency.
    """

    def __init__(self, evaluator_model: str = "gpt-4o-mini") -> None:
        self.evaluator_model = evaluator_model
        self._ragas_llm = None
        self._ragas_embeddings = None

    def _init_ragas(self) -> None:
        """Lazy-initialise RAGAS evaluator components."""
        if self._ragas_llm is not None:
            return

        try:
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings
            from ragas.llms import LangchainLLMWrapper

            llm = ChatOpenAI(model=self.evaluator_model, temperature=0)
            self._ragas_llm = LangchainLLMWrapper(llm)
            self._ragas_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        except ImportError:
            logger.warning(
                "RAGAS/LangChain not fully installed — "
                "install langchain-openai for RAGAS evaluation"
            )

    @observe(name="evaluate_single")
    def evaluate_single(
        self,
        query: str,
        answer: str,
        contexts: list[str],
        ground_truth: str,
        sources: list[str] | None = None,
    ) -> EvalScores:
        """Evaluate a single query-answer pair with RAGAS + custom metrics.

        Args:
            query: The original research question.
            answer: The pipeline's generated answer.
            contexts: Retrieved context chunks used for the answer.
            ground_truth: The expected correct answer.
            sources: Source IDs cited in the answer (for citation scoring).

        Returns:
            EvalScores with all metric values.
        """
        scores = EvalScores()

        # RAGAS metrics
        self._init_ragas()
        if self._ragas_llm is not None:
            try:
                scores = self._run_ragas(query, answer, contexts, ground_truth)
            except Exception:
                logger.exception("RAGAS evaluation failed — using zero scores")

        # Custom metrics
        scores.source_citation = source_citation_score(answer, sources or [])

        return scores

    def _run_ragas(
        self,
        query: str,
        answer: str,
        contexts: list[str],
        ground_truth: str,
    ) -> EvalScores:
        """Run RAGAS evaluation metrics.

        Args:
            query: The research question.
            answer: The generated answer.
            contexts: Retrieved context chunks.
            ground_truth: Expected answer.

        Returns:
            EvalScores populated with RAGAS metric values.
        """
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.metrics import (
            FactualCorrectness,
            Faithfulness,
            ResponseRelevancy,
        )

        sample = SingleTurnSample(
            user_input=query,
            response=answer,
            retrieved_contexts=contexts,
            reference=ground_truth,
        )
        dataset = EvaluationDataset(samples=[sample])

        result = evaluate(
            dataset=dataset,
            metrics=[
                Faithfulness(),
                ResponseRelevancy(),
                FactualCorrectness(),
            ],
            llm=self._ragas_llm,
            embeddings=self._ragas_embeddings,
        )

        scores_df = result.to_pandas()
        return EvalScores(
            faithfulness=float(scores_df.get("faithfulness", [0])[0]),
            answer_relevancy=float(scores_df.get("answer_relevancy", [0])[0]),
            factual_correctness=float(scores_df.get("factual_correctness", [0])[0]),
        )

    @observe(name="evaluate_batch")
    def evaluate_batch(
        self,
        samples: list[dict],
    ) -> list[EvalScores]:
        """Evaluate multiple query-answer pairs.

        Args:
            samples: List of dicts with keys: query, answer, contexts,
                     ground_truth, sources (optional).

        Returns:
            List of EvalScores, one per sample.
        """
        results: list[EvalScores] = []
        for i, sample in enumerate(samples):
            logger.info("Evaluating sample {}/{}", i + 1, len(samples))
            scores = self.evaluate_single(
                query=sample["query"],
                answer=sample["answer"],
                contexts=sample["contexts"],
                ground_truth=sample["ground_truth"],
                sources=sample.get("sources"),
            )
            results.append(scores)
        return results


def source_citation_score(answer: str, sources: list[str]) -> float:
    """Score how many known sources are cited in the answer.

    Args:
        answer: The generated answer text.
        sources: List of source identifiers (e.g. arXiv IDs).

    Returns:
        Float between 0.0 and 1.0 — fraction of sources mentioned.
    """
    if not sources:
        return 1.0  # No sources to cite — trivially satisfied

    cited = sum(1 for s in sources if s in answer)
    return cited / len(sources)


def cost_per_query(
    usage: dict,
    root_input_rate: float = 3.0,
    root_output_rate: float = 15.0,
    sub_input_rate: float = 0.0,
    sub_output_rate: float = 0.0,
) -> float:
    """Estimate GBP cost from token usage.

    Default rates are for Claude Sonnet 4 (USD per 1M tokens converted
    to approximate GBP). Local sub-LM calls are free.

    Args:
        usage: Dict with keys like input_tokens, output_tokens.
        root_input_rate: Cost per 1M input tokens (GBP).
        root_output_rate: Cost per 1M output tokens (GBP).
        sub_input_rate: Cost per 1M sub-LM input tokens (GBP).
        sub_output_rate: Cost per 1M sub-LM output tokens (GBP).

    Returns:
        Estimated cost in GBP.
    """
    root_in = usage.get("root_input_tokens", usage.get("input_tokens", 0))
    root_out = usage.get("root_output_tokens", usage.get("output_tokens", 0))
    sub_in = usage.get("sub_input_tokens", 0)
    sub_out = usage.get("sub_output_tokens", 0)

    cost = (
        root_in / 1_000_000 * root_input_rate
        + root_out / 1_000_000 * root_output_rate
        + sub_in / 1_000_000 * sub_input_rate
        + sub_out / 1_000_000 * sub_output_rate
    )
    return round(cost, 6)
