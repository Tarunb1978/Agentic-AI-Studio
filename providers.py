"""OpenAI, Ollama, and local embedding factories. LangChain client imports stay here, not in app.py."""

from __future__ import annotations

import os
import urllib.request
from typing import Any

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from config import RuntimeConfig

load_dotenv()


def ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


def openai_api_key() -> str | None:
    key = os.getenv("OPENAI_API_KEY")
    if key is None:
        return None
    stripped = key.strip()
    return stripped or None


def _openai_ready(key: str | None, purpose: str) -> tuple[bool, str]:
    if not key:
        return False, f"Set OPENAI_API_KEY in .env for {purpose}."
    return True, "OpenAI API key is set."


def _ollama_reachable(base: str) -> tuple[bool, str]:
    base = base.rstrip("/")
    url = f"{base}/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                return True, f"Ollama responded at {base}"
            return False, f"Unexpected HTTP {resp.status} from {base}"
    except Exception as exc:
        return False, f"Cannot reach Ollama at {base}: {exc}"


def build_embeddings(config: RuntimeConfig) -> Embeddings:
    if config.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=config.embedding_model)
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=config.embedding_model)


def build_chat_model(config: RuntimeConfig) -> BaseChatModel:
    if config.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=config.llm_model, temperature=0)
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=config.llm_model,
        base_url=ollama_base_url(),
        temperature=0,
    )


def provider_health(config: RuntimeConfig) -> dict[str, Any]:
    """JSON-friendly readiness for the sidebar. Does not download local embedding weights."""
    key = openai_api_key()

    embedding: dict[str, Any] = {
        "provider": config.embedding_provider,
        "model": config.embedding_model,
        "ready": True,
        "detail": "",
    }
    if config.embedding_provider == "openai":
        embedding["ready"], embedding["detail"] = _openai_ready(key, "OpenAI embeddings")
    else:
        embedding["detail"] = (
            "Local HuggingFace embeddings load on first use (may download the model)."
        )

    llm: dict[str, Any] = {
        "provider": config.llm_provider,
        "model": config.llm_model,
        "ready": True,
        "detail": "",
    }
    if config.llm_provider == "openai":
        llm["ready"], llm["detail"] = _openai_ready(key, "OpenAI chat")
    else:
        llm["ready"], llm["detail"] = _ollama_reachable(ollama_base_url())

    return {
        "embedding": embedding,
        "llm": llm,
        "ollama_base_url": ollama_base_url(),
        "openai_configured": bool(key),
    }
