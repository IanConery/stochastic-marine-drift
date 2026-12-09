"""Global configuration management for Stochastic Marine Drift using pydantic-settings."""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from .env or environment variables."""

    # OpenAI-compatible LLM host configuration (e.g., local llama-server / vLLM / Ollama)
    llm_host_url: str = "http://localhost:8080/v1"
    llm_api_key: Optional[str] = None
    parser_model_name: str = "qwen3.6"
    llm_timeout_seconds: float = 30.0

    # Grounding & credibility judge configuration (heuristic fallback when no judge host is set)
    judge_enabled: bool = True
    judge_provider: str = "heuristic"  # 'heuristic', 'kev', or 'jev'
    judge_model_name: str = "jaredpalmer/kev-0.8b"
    judge_host_url: str = "http://localhost:8080/v1"
    judge_confidence_threshold: float = 0.85
    typesafe_api_key: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=str(_REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Global singleton instance
settings = Settings()
