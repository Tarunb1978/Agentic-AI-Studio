from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


EmbeddingProvider = Literal["local", "openai"]
LlmProvider = Literal["ollama", "openai"]
ChunkStrategy = Literal["recursive", "paragraph", "fixed"]


EMBEDDING_PROVIDER_OPTIONS: tuple[EmbeddingProvider, ...] = ("local", "openai")
LLM_PROVIDER_OPTIONS: tuple[LlmProvider, ...] = ("ollama", "openai")
CHUNK_STRATEGY_OPTIONS: tuple[ChunkStrategy, ...] = (
    "recursive",
    "paragraph",
    "fixed",
)

EMBEDDING_MODEL_DEFAULTS: dict[EmbeddingProvider, str] = {
    "local": "BAAI/bge-small-en-v1.5",
    "openai": "text-embedding-3-small",
}

LLM_MODEL_DEFAULTS: dict[LlmProvider, str] = {
    "ollama": "llama3.1:8b",
    "openai": "gpt-4o-mini",
}

DEFAULT_BANNED_KEYWORDS: tuple[str, ...] = ("confidential", "secret", "classified")


@dataclass(frozen=True)
class RuntimeConfig:
    """Serializable runtime settings collected from the Streamlit UI."""

    embedding_provider: EmbeddingProvider = "local"
    embedding_model: str = EMBEDDING_MODEL_DEFAULTS["local"]
    llm_provider: LlmProvider = "ollama"
    llm_model: str = LLM_MODEL_DEFAULTS["ollama"]
    chunk_strategy: ChunkStrategy = "recursive"
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_k: int = 4
    faiss_index_path: Path = Path("data/faiss_index")
    log_path: Path = Path("data/logs/rag_logs.jsonl")
    banned_keywords: tuple[str, ...] = DEFAULT_BANNED_KEYWORDS

    def to_log_dict(self) -> dict[str, object]:
        """Return a JSON-friendly config snapshot for later logs and metadata."""
        config = asdict(self)
        config["faiss_index_path"] = str(self.faiss_index_path)
        config["log_path"] = str(self.log_path)
        config["banned_keywords"] = list(self.banned_keywords)
        return config


def default_embedding_model(provider: EmbeddingProvider) -> str:
    return EMBEDDING_MODEL_DEFAULTS[provider]


def default_llm_model(provider: LlmProvider) -> str:
    return LLM_MODEL_DEFAULTS[provider]
