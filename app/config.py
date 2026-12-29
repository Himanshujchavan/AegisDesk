"""Centralized Pydantic Settings for AegisDesk."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PII_ALLOWLIST_EMAILS = (
    "hr@company.example",
    "it-helpdesk@company.example",
    "security@company.example",
)
PII_ALLOWLIST_PATTERNS = (
    r"\bE\d{3,}\b",
    r"\b(?:IT|HR|FIN|SEC)-[A-Z]+-\d{2}\b",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),  # later file wins
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # === REQUIRED INFRA & RAG (must be provided via env / .env) ===
    qdrant_url: str = Field(..., min_length=1)
    qdrant_collection: str = Field(..., min_length=1)
    embedding_model: str = Field(..., min_length=1)
    rag_score_threshold: float = Field(..., ge=0.0, le=1.0)
    rag_top_k: int = Field(..., ge=1, le=20)

    # === REQUIRED AT AGENT / MCP RUNTIME (validated by respective entry points) ===
    google_api_key: str = ""
    agent_model: str = ""
    guard_model: str = ""

    database_url: str = ""
    checkpoint_database_url: str = ""
    mcp_server_url: str = ""

    # === OPTIONAL_FALLBACK ===
    groq_api_key: str = ""
    groq_model: str = ""
    ollama_base_url: str = ""
    ollama_model: str = ""

    # === EVAL & VOICE ===
    eval_delay_sec: float = 4.0
    whisper_model: str = "tiny"
    tts_voice: str = "en-IN-NeerjaNeural"

    # === PATHS & GUARDRAILS ===
    policies_dir: Path = Path(__file__).resolve().parent.parent / "data" / "policies"
    pii_allowlist_emails: tuple[str, ...] = PII_ALLOWLIST_EMAILS
    pii_allowlist_patterns: tuple[str, ...] = PII_ALLOWLIST_PATTERNS

    def require_llm_config(self) -> None:
        """Fail clearly if required LLM credentials are missing."""
        if not self.google_api_key.strip() and not self.groq_api_key.strip() and not self.ollama_base_url.strip():
            raise ValueError(
                "Missing LLM configuration: set GOOGLE_API_KEY (or fallback GROQ_API_KEY / OLLAMA_BASE_URL) in .env."
            )

    def require_db_config(self) -> None:
        """Fail clearly if required PostgreSQL URLs are missing."""
        if not self.database_url.strip():
            raise ValueError("Missing required env var: DATABASE_URL")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
