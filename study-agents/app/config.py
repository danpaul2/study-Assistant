"""Central configuration. All secrets come from the environment / .env (never hard-coded)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
# Export .env into os.environ so litellm / crewai see provider keys (OPENAI_API_KEY, ...)
load_dotenv(ROOT / ".env", override=False)
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore")

    # LLM
    llm_model: str = "ollama/llama3.1:8b"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = ""
    llm_temperature: float = 0.1

    # RAG
    embedding_provider: str = "huggingface"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ollama_embedding_model: str = "nomic-embed-text"
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_k: int = 4
    min_relevance: float = 0.25
    topic_min_relevance: float = 0.30   # syllabus topic counts as 'covered' only above this similarity

    # backend
    backend_url: str = "http://localhost:8000"
    api_key: str = "change-me-please"
    data_dir: str = "./data"

    # workflow limits
    max_revisions: int = 2
    max_teacher_revisions: int = 3
    max_resolution_attempts: int = 1
    default_num_mcq: int = 4
    default_num_tf: int = 3
    default_num_short: int = 3

    # A2A
    a2a_specialist_url: str = "http://localhost:9100"
    a2a_token: str = ""
    specialist_max_items: int = 6
    specialist_required: bool = True

    # n8n / delivery
    n8n_webhook_base: str = "http://localhost:5678/webhook"
    n8n_generate_path: str = "study-generate"
    n8n_deliver_path: str = "study-deliver"
    use_n8n_trigger: bool = True
    test_inbox: str = "student.inbox@example.test"
    mailbox_provider: str = "mailpit"
    mailpit_url: str = "http://localhost:8025"
    verify_timeout_seconds: int = 90
    imap_host: str = "imap.gmail.com"
    imap_user: str = ""
    imap_password: str = ""
    imap_folder: str = "INBOX"

    # ---- derived paths ----
    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        if not p.is_absolute():
            p = ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def db_path(self) -> Path:
        return self.data_path / "studygen.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_path / "checkpoints.db"

    @property
    def uploads_path(self) -> Path:
        p = self.data_path / "uploads"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def index_path(self) -> Path:
        p = self.data_path / "indexes"
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:  # used by tests
    get_settings.cache_clear()
