"""Pytest setup: isolated temp data folder, offline backends (no Ollama needed), sample PDFs indexed once."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["STUDY_DATA_DIR"] = tempfile.mkdtemp(prefix="study_tests_")
os.environ["LLM_BACKEND"] = "none"
os.environ["EMBED_BACKEND"] = "hash"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from config import settings  # noqa: E402


@pytest.fixture(scope="session")
def sample_dir():
    return settings.sample_dir


@pytest.fixture(scope="session")
def indexed(sample_dir):
    from rag import ingest
    results = ingest.ingest_samples(include_conflict=False)
    assert all(r["status"] == "Indexed" for r in results), results
    return results


@pytest.fixture()
def with_conflict(indexed):
    """Temporarily index the contradictory document, remove it afterwards."""
    from rag import ingest
    r = ingest.ingest_path(settings.sample_dir / ingest.CONFLICT_FILE, "material")
    assert r["status"] == "Indexed"
    yield
    ingest.remove_document(ingest.CONFLICT_FILE)
