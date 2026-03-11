"""Root model prompt construction and context assembly.

Defines prompt templates that instruct Claude Sonnet (the root model) on
how to use the RLM REPL to decompose research queries, call the sub-LM
via ``llm_query()``, and assemble a final answer via ``FINAL()``.
"""

from __future__ import annotations

from src.ingestion.chunker import SearchResult

ROOT_PROMPT_TEMPLATE = """\
You are PRISM, a research agent that answers complex questions over large \
document corpora. You have access to a Python REPL with these tools:

- ``context`` variable: contains the full retrieved text from the corpus.
- ``llm_query(prompt_string)``: calls a sub-LM to answer a focused question. \
  Use this for tasks like summarisation, extraction, comparison, or synthesis. \
  Each call should be specific and self-contained.
- ``FINAL(answer_string)``: call this EXACTLY ONCE with your final answer \
  when you are done. This terminates the session.

## Your Task

{query}

## Strategy

1. **Examine** the ``context`` variable to understand the corpus size and \
   structure. Use ``len(context)`` and slicing to inspect sections.
2. **Decompose** the question into sub-problems if the corpus is large or \
   the question is multi-faceted. Process chunks systematically.
3. **Call ``llm_query()``** for each sub-problem, passing relevant context \
   chunks. Be specific in your prompts.
4. **Synthesise** sub-results into a coherent final answer. Resolve any \
   contradictions between sources.
5. **Cite sources** by referencing which parts of the context support your \
   claims (e.g., "According to the section on methodology...").
6. **Call ``FINAL(answer)``** with a well-structured, evidence-based answer.

## Rules

- Do NOT try to read the entire context at once if it is very large. \
  Chunk and process iteratively.
- Each ``llm_query()`` call should include the relevant context excerpt, \
  not just a bare question.
- If you are unsure, acknowledge uncertainty rather than fabricating.
- Keep intermediate variables to track partial results across iterations.
- Aim for thoroughness over speed.
"""

RESEARCH_SYSTEM_PROMPT = """\
You are a meticulous research assistant. When answering questions:
- Base every claim on evidence from the provided text.
- Explicitly note when information is missing or contradictory.
- Structure your answers with clear sections when appropriate.
- Prefer precision over breadth.
"""


def build_root_prompt(query: str, context_chunks: list[SearchResult]) -> str:
    """Construct the root_prompt parameter for rlm.completion().

    This prompt is visible to the root model (Claude Sonnet) and guides
    its REPL-based reasoning strategy.

    Args:
        query: The user's research question.
        context_chunks: Retrieved search results from Qdrant.

    Returns:
        Formatted root prompt string.
    """
    sources_summary = "\n".join(
        f"- Source '{c.source_id}' chunk {c.metadata.get('chunk_index', '?')} (score {c.score:.3f})"
        for c in context_chunks[:20]
    )

    prompt = ROOT_PROMPT_TEMPLATE.format(query=query)
    if sources_summary:
        prompt += f"\n## Retrieved Sources Summary\n{sources_summary}\n"

    return prompt


def build_context_payload(
    chunks: list[SearchResult],
    max_chars: int = 400_000,
) -> str:
    """Serialise retrieved chunks into a single context string.

    This becomes the ``context`` variable in the RLM REPL, accessible
    to the root model's generated code.

    Args:
        chunks: Retrieved search results from Qdrant.
        max_chars: Maximum character length for the payload. Truncates
                   if the combined text exceeds this.

    Returns:
        Concatenated context string.
    """
    parts: list[str] = []
    total_chars = 0

    for chunk in chunks:
        header = (
            f"=== Source: {chunk.source_id} | "
            f"Chunk: {chunk.metadata.get('chunk_index', '?')} | "
            f"Score: {chunk.score:.3f} ==="
        )
        section = f"{header}\n{chunk.text}\n"

        if total_chars + len(section) > max_chars:
            remaining = max_chars - total_chars
            if remaining > 100:
                parts.append(section[:remaining] + "\n[TRUNCATED]")
            break

        parts.append(section)
        total_chars += len(section)

    return "\n".join(parts)
