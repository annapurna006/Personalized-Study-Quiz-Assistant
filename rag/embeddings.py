"""Step 5: embeddings. Uses an Ollama embedding model; falls back to a built-in
hashing embedding if Ollama is not running (so the demo never breaks)."""
import hashlib
import math
import re

import requests

from config import settings
from rag.text_utils import content_stems, tokenize

HASH_DIM = 384
_resolved: dict = {}


def _ollama_models() -> list[str]:
    r = requests.get(f"{settings.ollama_host}/api/tags", timeout=2)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


def model_installed(model: str, names: list[str]) -> bool:
    if ":" in model:
        return model in names
    return any(n.split(":")[0] == model for n in names)


def reset_backend_cache() -> None:
    _resolved.clear()


def backend() -> str:
    """'ollama' or 'hash'. Resolved once per process so the vector collection stays consistent."""
    key = (settings.embed_backend, settings.ollama_host, settings.embed_model)
    if key not in _resolved:
        choice = settings.embed_backend
        if choice == "auto":
            try:
                choice = "ollama" if model_installed(settings.embed_model, _ollama_models()) else "hash"
            except Exception:
                choice = "hash"
        _resolved[key] = choice
    return _resolved[key]


def backend_tag() -> str:
    if backend() == "hash":
        return "hash384"
    return "ollama_" + re.sub(r"[^A-Za-z0-9]+", "_", settings.embed_model).strip("_")


def _hash_embed(text: str) -> list[float]:
    vec = [0.0] * HASH_DIM
    toks = [t for t in tokenize(text)]
    stems = sorted(content_stems(text))
    for feat in toks + stems + [a + "_" + b for a, b in zip(toks, toks[1:])]:
        h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
        vec[h % HASH_DIM] += 1.0 if (h >> 20) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _ollama_embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), 16):
        r = requests.post(f"{settings.ollama_host}/api/embed",
                          json={"model": settings.embed_model, "input": texts[i:i + 16]},
                          timeout=settings.llm_timeout)
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
    return out


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if backend() == "ollama":
        return _ollama_embed(texts)
    return [_hash_embed(t) for t in texts]
