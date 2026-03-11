"""Gradio demo interface for PRISM research agent.

Provides a 3-tab interface:
    - Query: Ask research questions and get traced answers
    - Ingest: Index arXiv papers into the vector store
    - Dashboard: Links to Langfuse traces and latest metrics

Usage::

    python -m frontend.app
"""

from __future__ import annotations

import json

import gradio as gr
from loguru import logger

from src.agent.rlm_pipeline import PRISMPipeline
from src.config import settings
from src.tracing.langfuse_setup import flush_langfuse, init_langfuse


class PRISMDemo:
    """Wrapper around PRISMPipeline for Gradio integration."""

    def __init__(self) -> None:
        init_langfuse()
        self.pipeline = PRISMPipeline()

    def query(self, question: str, top_k: int = 15) -> tuple[str, str, str]:
        """Run a research query through the PRISM pipeline.

        Args:
            question: The research question.
            top_k: Number of context chunks to retrieve.

        Returns:
            Tuple of (answer, metadata_json, trace_link).
        """
        if not question.strip():
            return "Please enter a question.", "{}", ""

        try:
            result = self.pipeline.run(query=question, top_k=top_k)
            flush_langfuse()

            metadata = {
                "execution_time_s": round(result.execution_time, 2),
                "token_usage": result.token_usage,
                "sources": result.sources,
                "num_sub_calls": result.num_sub_calls,
            }

            trace_link = ""
            if result.trace_id:
                trace_link = f"{settings.langfuse_host}/trace/{result.trace_id}"

            return result.answer, json.dumps(metadata, indent=2), trace_link
        except Exception as e:
            logger.exception("Pipeline error")
            return f"Error: {e}", "{}", ""

    def ingest(self, arxiv_ids_text: str) -> str:
        """Ingest papers from arXiv.

        Args:
            arxiv_ids_text: Comma-separated arXiv IDs.

        Returns:
            Status message.
        """
        if not arxiv_ids_text.strip():
            return "Please enter arXiv IDs (comma-separated)."

        arxiv_ids = [aid.strip() for aid in arxiv_ids_text.split(",") if aid.strip()]
        if not arxiv_ids:
            return "No valid arXiv IDs found."

        try:
            num_chunks = self.pipeline.ingest_corpus(arxiv_ids)
            flush_langfuse()
            return f"Successfully ingested {len(arxiv_ids)} paper(s), {num_chunks} chunks indexed."
        except Exception as e:
            logger.exception("Ingestion error")
            return f"Error: {e}"


def build_interface() -> gr.Blocks:
    """Create the Gradio interface.

    Returns:
        Configured gr.Blocks instance.
    """
    demo_instance = PRISMDemo()

    with gr.Blocks(
        title="PRISM Research Agent",
        theme=gr.themes.Soft(),
    ) as app:
        gr.Markdown(
            "# PRISM — Process-Recursive Inference with Step-level Monitoring\n"
            "*Breaking complex research into verifiable reasoning — like light through a prism.*"
        )

        with gr.Tab("Query"):
            gr.Markdown("### Ask a research question")
            with gr.Row():
                with gr.Column(scale=3):
                    query_input = gr.Textbox(
                        label="Research Question",
                        placeholder="e.g., Compare transformer architectures across these papers",
                        lines=3,
                    )
                with gr.Column(scale=1):
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=30,
                        value=15,
                        step=1,
                        label="Context Chunks (top-k)",
                    )
            query_btn = gr.Button("Ask PRISM", variant="primary")

            answer_output = gr.Textbox(label="Answer", lines=10)
            with gr.Row():
                metadata_output = gr.Code(
                    label="Metadata",
                    language="json",
                )
                trace_link_output = gr.Textbox(
                    label="Langfuse Trace Link",
                    interactive=False,
                )

            query_btn.click(
                fn=demo_instance.query,
                inputs=[query_input, top_k_slider],
                outputs=[answer_output, metadata_output, trace_link_output],
            )

        with gr.Tab("Ingest"):
            gr.Markdown("### Index arXiv papers into the vector store")
            arxiv_input = gr.Textbox(
                label="arXiv IDs (comma-separated)",
                placeholder="e.g., 2512.24601, 2401.12345",
                lines=2,
            )
            ingest_btn = gr.Button("Ingest Papers", variant="primary")
            ingest_status = gr.Textbox(label="Status", interactive=False)

            ingest_btn.click(
                fn=demo_instance.ingest,
                inputs=[arxiv_input],
                outputs=[ingest_status],
            )

        with gr.Tab("Dashboard"):
            gr.Markdown("### Observability & Metrics")
            gr.Markdown(
                f"**Langfuse Dashboard:** [{settings.langfuse_host}]"
                f"({settings.langfuse_host})\n\n"
                "All pipeline runs are traced with 100% step coverage. "
                "View reasoning chains, sub-LM calls, and token usage "
                "in the Langfuse dashboard.\n\n"
                "---\n\n"
                "**Architecture:** Claude Sonnet (root) + Qwen3-8B (sub-LM) "
                "via RLM paradigm\n\n"
                f"**Sub-LM Model:** `{settings.vllm_model}`\n\n"
                f"**Vector Store:** Qdrant at `{settings.qdrant_host}:{settings.qdrant_port}`"
            )

    return app


if __name__ == "__main__":
    app = build_interface()
    app.launch(server_name="0.0.0.0", server_port=7860)
