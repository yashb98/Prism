"""Phase 2: Client for RL post-trained Qwen3-8B with structured recursive output.

This module will parse the structured output format emitted by the
Phase 2 post-trained model::

    [THINK] Internal reasoning about decomposition.
    [DECOMPOSE]
    [SUB_QUERY: "<sub-question 1>"]
    [SUB_QUERY: "<sub-question 2>"]
    [ANSWER] <direct answer>
    [SYNTHESISE] <merged answer>
    [CONFIDENCE: 0.0-1.0]

Not implemented in Phase 1. See src/sub_lm/base_client.py for the
current sub-LM client.
"""
