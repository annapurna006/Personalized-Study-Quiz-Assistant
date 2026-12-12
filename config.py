"""Central configuration. Values are read from environment variables (or a .env file)
every time they are accessed, so they can be changed without code edits."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


class Settings:
    # ---- models / backends ----
    @property
    def llm_backend(self) -> str:
        return _env("LLM_BACKEND", "auto").lower()

    @property
    def embed_backend(self) -> str:
        return _env("EMBED_BACKEND", "auto").lower()

    @property
    def ollama_host(self) -> str:
        return _env("OLLAMA_HOST", "http://localhost:11434").rstrip("/")

    @property
    def llm_model(self) -> str:
        return _env("OLLAMA_LLM_MODEL", "llama3.2")

    @property
    def embed_model(self) -> str:
        return _env("OLLAMA_EMBED_MODEL", "nomic-embed-text")

    @property
    def llm_timeout(self) -> int:
        return int(_env("LLM_TIMEOUT", "300"))

    # ---- RAG tuning ----
    @property
    def chunk_size(self) -> int:
        return int(_env("CHUNK_SIZE", "700"))

    @property
    def chunk_overlap(self) -> int:
        return int(_env("CHUNK_OVERLAP", "120"))

    @property
    def top_k(self) -> int:
        return int(_env("TOP_K", "6"))

    @property
    def min_coverage(self) -> float:
        """Minimum share of a query's key terms that must appear in the best passage."""
        return float(_env("MIN_COVERAGE", "0.65"))

    @property
    def support_threshold(self) -> float:
        """Minimum share of a statement's key terms that must appear in its cited evidence."""
        return float(_env("SUPPORT_THRESHOLD", "0.6"))

    # ---- storage ----
    @property
    def data_dir(self) -> Path:
        return Path(_env("STUDY_DATA_DIR", str(BASE_DIR / "data")))

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "study_assistant.db"

    @property
    def sample_dir(self) -> Path:
        return BASE_DIR / "documents"


settings = Settings()


def ensure_dirs() -> None:
    for p in (settings.data_dir, settings.upload_dir, settings.chroma_dir):
        p.mkdir(parents=True, exist_ok=True)
