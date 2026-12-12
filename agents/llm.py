"""Thin wrapper around the Ollama chat API. If Ollama is unavailable every call returns None
and the agents switch to their deterministic, evidence-extractive fallback."""
import json
import re
import time

import requests

from config import settings
from rag.embeddings import model_installed

_cache = {"t": 0.0, "v": None}
last_error = ""


def ollama_status(force: bool = False) -> dict:
    now = time.time()
    if not force and _cache["v"] is not None and now - _cache["t"] < 20:
        return _cache["v"]
    try:
        r = requests.get(f"{settings.ollama_host}/api/tags", timeout=2)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])]
        v = {"reachable": True, "models": names,
             "llm_ready": model_installed(settings.llm_model, names),
             "embed_ready": model_installed(settings.embed_model, names)}
    except Exception as exc:
        v = {"reachable": False, "models": [], "llm_ready": False, "embed_ready": False, "error": str(exc)}
    _cache.update(t=now, v=v)
    return v


def llm_available() -> bool:
    if settings.llm_backend == "none":
        return False
    return ollama_status()["llm_ready"]


def _parse_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a != -1 and b > a:
            return json.loads(text[a:b + 1])
        raise


def complete_json(system: str, prompt: str, temperature: float = 0.2):
    """Returns parsed JSON (dict) or None when the LLM is unavailable / answered badly."""
    global last_error
    if not llm_available():
        return None
    try:
        r = requests.post(
            f"{settings.ollama_host}/api/chat",
            json={"model": settings.llm_model, "stream": False, "format": "json",
                  "options": {"temperature": temperature},
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": prompt}]},
            timeout=settings.llm_timeout)
        r.raise_for_status()
        return _parse_json(r.json()["message"]["content"])
    except Exception as exc:
        last_error = str(exc)
        return None
