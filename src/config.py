"""Centralised configuration for PRISM.

Loads all settings from PRISM_-prefixed environment variables.
Uses pydantic-settings for validation and type coercion.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Anthropic (root model)
    anthropic_api_key: str = ""

    # OpenAI (baseline evaluation)
    openai_api_key: str = ""

    # Langfuse (tracing)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # Qdrant (vector search)
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "prism_documents"

    # vLLM / Sub-LM
    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_model: str = "mit-oasys/rlm-qwen3-8b-v0.1"

    # RLM
    rlm_max_iterations: int = 30
    rlm_environment: str = "docker"
    rlm_root_model: str = "claude-sonnet-4-20250514"

    # Weights & Biases
    wandb_api_key: str = ""
    wandb_project: str = "prism"

    model_config = {"env_prefix": "PRISM_"}


settings = Settings()
