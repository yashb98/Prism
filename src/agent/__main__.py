"""CLI entry point for the PRISM RLM pipeline.

Usage::

    python -m src.agent --query "Compare transformer architectures across these papers"
    python -m src.agent --query "Summarise the RLM methodology" --corpus-ids 2512.24601
"""

from __future__ import annotations

import argparse
import json

from loguru import logger

from src.tracing.langfuse_setup import flush_langfuse, init_langfuse


def main() -> None:
    """Parse CLI args and run the PRISM pipeline."""
    parser = argparse.ArgumentParser(
        description="PRISM — Recursive Language Model Research Agent",
    )
    parser.add_argument(
        "--query",
        required=True,
        help="The research question to answer.",
    )
    parser.add_argument(
        "--corpus-ids",
        nargs="*",
        default=None,
        help="arXiv IDs to ingest before querying (e.g. 2512.24601).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=15,
        help="Number of context chunks to retrieve (default: 15).",
    )

    args = parser.parse_args()

    # Initialise tracing
    init_langfuse()

    from src.agent.rlm_pipeline import PRISMPipeline

    pipeline = PRISMPipeline()

    # Ingest if corpus IDs provided
    if args.corpus_ids:
        logger.info("Ingesting {} papers...", len(args.corpus_ids))
        num_chunks = pipeline.ingest_corpus(args.corpus_ids)
        logger.info("Ingested {} chunks", num_chunks)

    # Run the pipeline
    logger.info("Running query: {}", args.query[:80])
    result = pipeline.run(query=args.query, top_k=args.top_k)

    # Output
    output = {
        "answer": result.answer,
        "execution_time_s": round(result.execution_time, 2),
        "token_usage": result.token_usage,
        "sources": result.sources,
        "trace_id": result.trace_id,
        "num_sub_calls": result.num_sub_calls,
    }
    print("\n" + "=" * 60)
    print("PRISM RESULT")
    print("=" * 60)
    print(json.dumps(output, indent=2))

    flush_langfuse()


if __name__ == "__main__":
    main()
