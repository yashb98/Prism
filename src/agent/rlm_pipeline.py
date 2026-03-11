"""Core RLM completion wrapper with Langfuse tracing and Qdrant retrieval.

This is the main orchestrator for PRISM. It ties together:
- Qdrant hybrid retrieval for context
- Root model prompt construction
- RLM library's recursive completion loop
- Langfuse tracing for 100% step coverage
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from langfuse.decorators import langfuse_context, observe
from loguru import logger

from src.agent.root_model import (
    RESEARCH_SYSTEM_PROMPT,
    build_context_payload,
    build_root_prompt,
)
from src.agent.sandbox import get_environment_kwargs, verify_docker_available
from src.config import Settings, settings
from src.ingestion.arxiv_loader import ArxivLoader
from src.ingestion.chunker import QdrantIndexer
from src.ingestion.parser import DocumentParser
from src.tracing.decorators import push_rlm_trajectory_to_langfuse


@dataclass
class PipelineResult:
    """Result from a PRISM pipeline run."""

    answer: str
    execution_time: float = 0.0
    token_usage: dict = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    trace_id: str = ""
    num_sub_calls: int = 0


class PRISMPipeline:
    """Main PRISM research agent pipeline.

    Orchestrates retrieval, prompt construction, RLM recursive completion,
    and tracing. Uses Claude Sonnet as root model and Qwen3-8B (via vLLM)
    as sub-LM.

    Args:
        cfg: Settings override. Defaults to global settings.
    """

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or settings
        self.indexer = QdrantIndexer(
            host=self.cfg.qdrant_host,
            port=self.cfg.qdrant_port,
            collection_name=self.cfg.qdrant_collection,
        )
        self.arxiv_loader = ArxivLoader()
        self.parser = DocumentParser()
        self._rlm = None
        self._rlm_logger = None

    def _init_rlm(self):
        """Lazy-initialise the RLM instance.

        Deferred because importing rlm may fail if not installed, and
        Docker must be available for the sandbox environment.
        """
        if self._rlm is not None:
            return

        from rlm import RLM
        from rlm.logger import RLMLogger

        log_dir = Path("logs/rlm_trajectories")
        log_dir.mkdir(parents=True, exist_ok=True)
        self._rlm_logger = RLMLogger(log_dir=str(log_dir))

        env = self.cfg.rlm_environment
        env_kwargs = get_environment_kwargs() if env == "docker" else {}

        if env == "docker" and not verify_docker_available():
            logger.warning("Docker not available, falling back to local environment")
            env = "local"
            env_kwargs = {}

        self._rlm = RLM(
            backend="anthropic",
            backend_kwargs={"model_name": self.cfg.rlm_root_model},
            environment=env,
            environment_kwargs=env_kwargs,
            other_backends=["vllm"],
            other_backend_kwargs=[
                {
                    "base_url": self.cfg.vllm_base_url,
                    "model_name": self.cfg.vllm_model,
                }
            ],
            max_depth=1,
            max_iterations=self.cfg.rlm_max_iterations,
            custom_system_prompt=RESEARCH_SYSTEM_PROMPT,
            logger=self._rlm_logger,
            verbose=True,
        )
        logger.info(
            "RLM initialised: root={}, sub_lm={}, env={}",
            self.cfg.rlm_root_model,
            self.cfg.vllm_model,
            env,
        )

    @observe(name="prism_pipeline_run")
    def run(self, query: str, top_k: int = 15) -> PipelineResult:
        """Execute the full PRISM pipeline on a research query.

        Steps:
            1. Retrieve relevant chunks from Qdrant
            2. Build context payload and root prompt
            3. Run RLM recursive completion
            4. Push trajectory to Langfuse
            5. Return structured result

        Args:
            query: The research question.
            top_k: Number of context chunks to retrieve.

        Returns:
            PipelineResult with answer, metrics, and trace info.
        """
        self._init_rlm()

        # Step 1: Retrieve context
        logger.info("Retrieving context for query: {}", query[:80])
        chunks = self.indexer.search(query=query, top_k=top_k)

        if not chunks:
            logger.warning("No context retrieved — answering without retrieval")

        # Step 2: Build prompts
        context_payload = build_context_payload(chunks)
        root_prompt = build_root_prompt(query, chunks)

        # Step 3: Run RLM completion
        logger.info("Running RLM completion ({} context chunks)", len(chunks))
        completion = self._rlm.completion(
            prompt=context_payload,
            root_prompt=root_prompt,
        )

        # Step 4: Push trajectory to Langfuse
        trace_id = langfuse_context.get_current_trace_id() or ""
        if self._rlm_logger and trace_id:
            try:
                trajectory = self._read_latest_trajectory()
                if trajectory:
                    push_rlm_trajectory_to_langfuse(trajectory, trace_id)
            except Exception:
                logger.exception("Failed to push RLM trajectory to Langfuse")

        # Step 5: Build result
        usage = {}
        if hasattr(completion, "usage_summary") and completion.usage_summary:
            usage = completion.usage_summary if isinstance(completion.usage_summary, dict) else {}

        sources = list({c.source_id for c in chunks if c.source_id})

        result = PipelineResult(
            answer=completion.response,
            execution_time=getattr(completion, "execution_time", 0.0),
            token_usage=usage,
            sources=sources,
            trace_id=trace_id,
            num_sub_calls=self._count_sub_calls(completion),
        )

        logger.info(
            "Pipeline complete: {} chars answer, {:.1f}s, {} sources",
            len(result.answer),
            result.execution_time,
            len(result.sources),
        )
        return result

    @observe(name="prism_ingest_corpus")
    def ingest_corpus(self, arxiv_ids: list[str]) -> int:
        """Fetch, parse, chunk, and index papers from arXiv.

        Args:
            arxiv_ids: List of arXiv paper identifiers.

        Returns:
            Total number of chunks indexed.
        """
        papers = self.arxiv_loader.fetch_papers(arxiv_ids)
        total_chunks = 0

        for paper in papers:
            elements = self.parser.parse_pdf(paper.pdf_path)
            count = self.indexer.index_documents(elements, source_id=paper.arxiv_id)
            total_chunks += count
            logger.info("Indexed {} chunks from {}", count, paper.arxiv_id)

        logger.info("Ingestion complete: {} papers, {} total chunks", len(papers), total_chunks)
        return total_chunks

    def _read_latest_trajectory(self) -> dict | None:
        """Read the most recent RLM trajectory from the log directory.

        Returns:
            Parsed trajectory dict, or None if no logs found.
        """
        log_dir = Path("logs/rlm_trajectories")
        if not log_dir.exists():
            return None

        log_files = sorted(log_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not log_files:
            return None

        try:
            return json.loads(log_files[0].read_text())
        except (json.JSONDecodeError, OSError):
            logger.warning("Failed to read trajectory file: {}", log_files[0])
            return None

    @staticmethod
    def _count_sub_calls(completion) -> int:
        """Extract the number of sub-LM calls from an RLM completion.

        Args:
            completion: RLMChatCompletion object.

        Returns:
            Estimated number of sub-LM calls.
        """
        usage = getattr(completion, "usage_summary", None)
        if isinstance(usage, dict):
            return usage.get("num_sub_calls", 0)
        return 0
