"""Phase 1 vs baseline (and Phase 1 vs Phase 2) comparison utilities.

Computes improvement ratios and generates side-by-side comparison tables.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.evaluation.benchmark import BenchmarkResult


@dataclass
class ComparisonReport:
    """Side-by-side comparison of two benchmark runs."""

    prism_result: BenchmarkResult
    baseline_result: BenchmarkResult
    faithfulness_ratio: float = 0.0
    relevancy_ratio: float = 0.0
    correctness_ratio: float = 0.0
    latency_ratio: float = 0.0
    cost_ratio: float = 0.0


def compare_results(
    prism_result: BenchmarkResult,
    baseline_result: BenchmarkResult,
) -> ComparisonReport:
    """Compare PRISM results against a baseline.

    Args:
        prism_result: PRISM pipeline benchmark results.
        baseline_result: Baseline (e.g. direct GPT-4o) results.

    Returns:
        ComparisonReport with improvement ratios.
    """

    def safe_ratio(a: float, b: float) -> float:
        return round(a / b, 4) if b > 0 else 0.0

    return ComparisonReport(
        prism_result=prism_result,
        baseline_result=baseline_result,
        faithfulness_ratio=safe_ratio(
            prism_result.avg_faithfulness,
            baseline_result.avg_faithfulness,
        ),
        relevancy_ratio=safe_ratio(
            prism_result.avg_relevancy,
            baseline_result.avg_relevancy,
        ),
        correctness_ratio=safe_ratio(
            prism_result.avg_correctness,
            baseline_result.avg_correctness,
        ),
        latency_ratio=safe_ratio(
            baseline_result.avg_latency,
            prism_result.avg_latency,
        ),
        cost_ratio=safe_ratio(
            baseline_result.total_cost_gbp,
            prism_result.total_cost_gbp,
        ),
    )


def generate_comparison_table(report: ComparisonReport) -> str:
    """Generate a markdown comparison table.

    Args:
        report: ComparisonReport to render.

    Returns:
        Markdown string with side-by-side metrics.
    """
    p = report.prism_result
    b = report.baseline_result

    lines = [
        "# PRISM vs Baseline Comparison",
        "",
        "| Metric | PRISM | Baseline | Ratio |",
        "|---|---|---|---|",
        f"| Faithfulness | {p.avg_faithfulness:.4f} | "
        f"{b.avg_faithfulness:.4f} | {report.faithfulness_ratio:.2f}x |",
        f"| Answer Relevancy | {p.avg_relevancy:.4f} | "
        f"{b.avg_relevancy:.4f} | {report.relevancy_ratio:.2f}x |",
        f"| Factual Correctness | {p.avg_correctness:.4f} | "
        f"{b.avg_correctness:.4f} | {report.correctness_ratio:.2f}x |",
        f"| Avg Latency (s) | {p.avg_latency:.1f} | "
        f"{b.avg_latency:.1f} | {report.latency_ratio:.2f}x faster |",
        f"| Total Cost (GBP) | £{p.total_cost_gbp:.4f} | "
        f"£{b.total_cost_gbp:.4f} | {report.cost_ratio:.2f}x cheaper |",
        "",
        "**Target:** 2x accuracy improvement over baseline.",
    ]
    return "\n".join(lines)
