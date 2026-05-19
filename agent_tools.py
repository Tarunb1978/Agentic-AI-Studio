"""RAG building blocks: loading, chunking, FAISS indexing, agent tools, and guarded routing."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter, TextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import RuntimeConfig
from guardrails import (
    append_rag_log,
    check_input_guardrail,
    check_output_guardrail,
)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".pdf"})
FINGERPRINT_FILE = "index_fingerprint.json"
FAISS_STORE_DIR = "faiss_store"


@dataclass(frozen=True)
class VectorStoreResult:
    """Container returned after attempting to build or load a FAISS vector store.

    Populated by ``build_or_load_vectorstore`` and consumed by ``app.py`` on the
    Data Setup tab to show success, reload vs rebuild, chunk counts, and errors.
    Called once per index build/load action in the Streamlit UI.
    """

    vectorstore: FAISS | None
    fingerprint: str
    loaded_from_disk: bool
    rebuilt: bool
    chunk_count: int
    message: str
    error: str | None = None


def _pdf_author(reader: PdfReader) -> str | None:
    """Read author or creator metadata from an opened PDF.

    Called by ``load_pdf_path`` and ``load_pdf_bytes`` while building base
    metadata for each page. Used during document ingestion, not at query time.
    """
    raw = reader.metadata
    if raw is None:
        return None
    try:
        for key in ("/Author", "/Creator"):
            val = raw.get(key)
            if val and str(val).strip():
                return str(val).strip()
    except (AttributeError, TypeError):
        return None
    return None


def _metadata_from_bytes(filename: str, data: bytes, *, origin: str) -> dict[str, object]:
    """Build a metadata dict for a file received as in-memory bytes.

    Called by ``load_text_bytes`` and ``load_pdf_bytes`` before creating
    LangChain ``Document`` objects. Used when the user uploads files in the
    Streamlit Data Setup tab (``origin`` is typically ``"upload"``).
    """
    suffix = Path(filename).suffix.lower()
    return {
        "source": f"upload:{filename}",
        "filename": filename,
        "extension": suffix,
        "size_bytes": len(data),
        "origin": origin,
    }


def _metadata_from_path(path: Path, *, origin: str) -> dict[str, object]:
    """Build a metadata dict for a file read from the local filesystem.

    Called by ``load_text_path`` and ``load_pdf_path`` before attaching metadata
    to documents. Used when loading sample docs from ``data/sample_docs/`` or
    other on-disk paths (``origin`` is typically ``"sample"``).
    """
    stat = path.stat()
    return {
        "source": str(path.resolve()),
        "filename": path.name,
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "origin": origin,
    }


def load_text_bytes(filename: str, data: bytes, *, origin: str) -> list[Document]:
    """Decode UTF-8 text from uploaded bytes into a single LangChain document.

    Called by ``load_documents_from_upload`` for ``.txt`` and ``.md`` uploads.
    Runs during Data Setup when the user selects files in the file uploader.
    """
    text = data.decode("utf-8")
    meta = _metadata_from_bytes(filename, data, origin=origin)
    return [Document(page_content=text, metadata=meta)]


def load_pdf_bytes(filename: str, data: bytes, *, origin: str) -> list[Document]:
    """Parse an uploaded PDF from bytes into one document per page.

    Called by ``load_documents_from_upload`` for ``.pdf`` uploads. Runs during
    Data Setup ingestion; raises ``ValueError`` if the PDF cannot be read.
    """
    try:
        reader = PdfReader(BytesIO(data))
    except PdfReadError as exc:
        raise ValueError(f"Could not read PDF bytes: {exc}") from exc
    author = _pdf_author(reader) or ""
    base = _metadata_from_bytes(filename, data, origin=origin)
    base["author"] = author
    docs: list[Document] = []
    for i, page in enumerate(reader.pages):
        content = page.extract_text() or ""
        meta = {**base, "page": i + 1}
        docs.append(Document(page_content=content, metadata=meta))
    return docs


def load_documents_path(path: Path, *, origin: str = "sample") -> list[Document]:
    """Load one on-disk file by extension into LangChain documents.

    Dispatches to ``load_text_path`` or ``load_pdf_path``. Called by
    ``load_documents_from_directory`` for each supported file. Used when
    sample documents are enabled on the Data Setup tab.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension {suffix!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}")
    if suffix in {".txt", ".md"}:
        return load_text_path(path, origin=origin)
    return load_pdf_path(path, origin=origin)


def load_text_path(path: Path, *, origin: str) -> list[Document]:
    """Read a ``.txt`` or ``.md`` file from disk into one LangChain document.

    Called by ``load_documents_path`` for text extensions. Runs during sample
    folder scanning or any disk-based ingestion with a resolved path.
    """
    data = path.read_bytes()
    meta = _metadata_from_path(path, origin=origin)
    text = data.decode("utf-8")
    return [Document(page_content=text, metadata=meta)]


def load_pdf_path(path: Path, *, origin: str) -> list[Document]:
    """Read a PDF from disk into one LangChain document per page.

    Called by ``load_documents_path`` for ``.pdf`` files. Runs during sample
    folder loading; attaches page numbers and author metadata when available.
    """
    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise ValueError(f"Could not read PDF {path.name}: {exc}") from exc
    author = _pdf_author(reader) or ""
    base = _metadata_from_path(path, origin=origin)
    base["author"] = author
    docs: list[Document] = []
    for i, page in enumerate(reader.pages):
        content = page.extract_text() or ""
        meta = {**base, "page": i + 1}
        docs.append(Document(page_content=content, metadata=meta))
    return docs


def load_documents_from_directory(directory: Path, *, origin: str = "sample") -> list[Document]:
    """Load every supported file in a directory into a flat document list.

    Called from ``app.py`` when sample docs are enabled (e.g. ``data/sample_docs/``).
    Runs on each Streamlit rerun that loads the Data Setup tab with samples turned on.
    """
    if not directory.is_dir():
        return []
    docs: list[Document] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        docs.extend(load_documents_path(path, origin=origin))
    return docs


def load_documents_from_upload(filename: str, data: bytes, *, origin: str = "upload") -> list[Document]:
    """Load one user-uploaded file from its name and raw bytes.

    Dispatches to ``load_text_bytes`` or ``load_pdf_bytes``. Called from ``app.py``
    for each file in the uploader widget during Data Setup on every rerun.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension {suffix!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}")
    if suffix in {".txt", ".md"}:
        return load_text_bytes(filename, data, origin=origin)
    return load_pdf_bytes(filename, data, origin=origin)


def _build_text_splitter(config: RuntimeConfig) -> TextSplitter:
    """Instantiate the LangChain splitter matching ``RuntimeConfig`` chunk settings.

    Called by ``chunk_documents`` before splitting. Runs whenever chunk previews
    are built or before indexing, using the sidebar's strategy, size, and overlap.
    """
    if config.chunk_strategy == "fixed":
        return CharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separator="",
        )
    if config.chunk_strategy == "paragraph":
        return RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )


def chunk_documents(documents: list[Document], config: RuntimeConfig) -> list[Document]:
    """Split loaded documents into retrieval-sized chunks with enriched metadata.

    Called from ``app.py`` after documents are loaded, using the current
    ``RuntimeConfig``. Runs on each rerun when documents exist, before FAISS
    indexing and chunk preview tables are shown.
    """
    if not documents:
        return []
    splitter = _build_text_splitter(config)
    chunks: list[Document] = []
    for doc in documents:
        for chunk in splitter.split_documents([doc]):
            chunk.metadata = {
                **doc.metadata,
                **chunk.metadata,
                "chunk_strategy": config.chunk_strategy,
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
                "chunk_index": len(chunks),
            }
            chunks.append(chunk)
    return chunks


def summarize_chunks(chunks: list[Document]) -> list[dict[str, object]]:
    """Turn chunked documents into table rows for the Streamlit chunk preview.

    Called from ``app.py`` after ``chunk_documents`` when chunks are available.
    Runs on each rerun that displays the Data Setup "Chunk preview" section.
    """
    rows: list[dict[str, object]] = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        preview = chunk.page_content[:120]
        if len(chunk.page_content) > 120:
            preview += "…"
        rows.append(
            {
                "chunk_index": i,
                "filename": meta.get("filename", ""),
                "page": meta.get("page", ""),
                "origin": meta.get("origin", ""),
                "chunk_strategy": meta.get("chunk_strategy", ""),
                "chars": len(chunk.page_content),
                "preview": preview,
            }
        )
    return rows


def _faiss_store_dir(index_dir: Path) -> Path:
    """Return the subdirectory where FAISS ``index.faiss`` and ``index.pkl`` live.

    Called by save, load, and existence checks under ``data/faiss_index/``.
    Used whenever the pipeline reads or writes the vector store on disk.
    """
    return index_dir / FAISS_STORE_DIR


def _fingerprint_path(index_dir: Path) -> Path:
    """Return the path to ``index_fingerprint.json`` for a given index directory.

    Called by ``read_saved_fingerprint`` and ``write_saved_fingerprint`` when
    comparing or persisting index metadata beside the FAISS store.
    """
    return index_dir / FINGERPRINT_FILE


def _document_set_signature(chunks: list[Document]) -> str:
    """Compute a short hash identifying the current chunk set (filenames, pages, sizes).

    Called by ``compute_index_fingerprint`` so index invalidation reflects
    document changes. Runs whenever a fingerprint is computed before build or load.
    """
    entries: list[dict[str, object]] = []
    for chunk in chunks:
        meta = chunk.metadata
        entries.append(
            {
                "filename": meta.get("filename", ""),
                "origin": meta.get("origin", ""),
                "page": meta.get("page", ""),
                "chars": len(chunk.page_content),
            }
        )
    payload = json.dumps(entries, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_index_fingerprint(config: RuntimeConfig, chunks: list[Document]) -> str:
    """Hash embedding model, chunk settings, and document-set signature into one ID.

    Called by ``build_or_load_vectorstore``, ``is_index_compatible``, and
    ``index_status``. Runs before every index build, load decision, or status check.
    """
    payload = {
        "embedding_provider": config.embedding_provider,
        "embedding_model": config.embedding_model,
        "chunk_strategy": config.chunk_strategy,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "document_set": _document_set_signature(chunks),
        "chunk_count": len(chunks),
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_saved_fingerprint(index_dir: Path) -> dict[str, Any] | None:
    """Load the last saved fingerprint JSON from disk, or None if missing or invalid.

    Called by compatibility checks and the Data Setup index status panel.
    Runs when the UI needs to compare current settings against a persisted index.
    """
    path = _fingerprint_path(index_dir)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_saved_fingerprint(
    index_dir: Path,
    fingerprint: str,
    config: RuntimeConfig,
    chunks: list[Document],
) -> None:
    """Write ``index_fingerprint.json`` after a successful FAISS build.

    Called by ``build_or_load_vectorstore`` immediately after ``save_local``.
    Runs only when a new index is built or rebuilt, not when loading from disk.
    """
    index_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "fingerprint": fingerprint,
        "chunk_count": len(chunks),
        "embedding_provider": config.embedding_provider,
        "embedding_model": config.embedding_model,
        "chunk_strategy": config.chunk_strategy,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
    }
    _fingerprint_path(index_dir).write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )


def _faiss_index_exists(index_dir: Path) -> bool:
    """Return True if both ``index.faiss`` and ``index.pkl`` exist under the store dir.

    Called by ``is_index_compatible``, ``index_status``, and ``build_or_load_vectorstore``.
    Used on each index status check before attempting a load or reporting a missing index.
    """
    store = _faiss_store_dir(index_dir)
    return (store / "index.faiss").is_file() and (store / "index.pkl").is_file()


def is_index_compatible(
    config: RuntimeConfig,
    chunks: list[Document],
    index_dir: Path,
) -> bool:
    """Return True if saved FAISS files match the current config and chunk fingerprint.

    Called by ``build_or_load_vectorstore`` to decide load vs rebuild, and by
    ``index_status`` for the Data Setup compatibility banner. Runs when chunks
    exist and index files are present on disk.
    """
    if not chunks or not _faiss_index_exists(index_dir):
        return False
    saved = read_saved_fingerprint(index_dir)
    if not saved:
        return False
    return saved.get("fingerprint") == compute_index_fingerprint(config, chunks)


def index_status(
    config: RuntimeConfig,
    chunks: list[Document],
    index_dir: Path,
) -> dict[str, Any]:
    """Build a status dict for the UI: on-disk index, compatibility, fingerprints, flags.

    Called from ``app.py`` on the Data Setup tab each rerun after chunks exist.
    Drives warnings such as "needs rebuild" or "missing index" before the user
    clicks Build or load FAISS index.
    """
    saved = read_saved_fingerprint(index_dir)
    on_disk = _faiss_index_exists(index_dir)
    compatible = is_index_compatible(config, chunks, index_dir) if chunks else False
    current_fp = compute_index_fingerprint(config, chunks) if chunks else ""
    return {
        "index_dir": str(index_dir),
        "on_disk": on_disk,
        "compatible": compatible,
        "current_fingerprint": current_fp,
        "saved_fingerprint": saved.get("fingerprint") if saved else None,
        "saved_record": saved,
        "chunk_count": len(chunks),
        "needs_rebuild": bool(chunks) and on_disk and not compatible,
        "missing_index": not on_disk,
    }


def build_or_load_vectorstore(
    config: RuntimeConfig,
    chunks: list[Document],
    embeddings: Embeddings,
    index_dir: Path,
    *,
    force_rebuild: bool = False,
) -> VectorStoreResult:
    """Embed chunks into FAISS, loading from disk when compatible or rebuilding otherwise.

    Called from ``app.py`` when the user clicks "Build or load FAISS index" (or
    forces rebuild). Uses ``embeddings`` from ``providers.build_embeddings``.
    Returns a ``VectorStoreResult`` for display and optional similarity probe.
    """
    if not chunks:
        return VectorStoreResult(
            vectorstore=None,
            fingerprint="",
            loaded_from_disk=False,
            rebuilt=False,
            chunk_count=0,
            message="No chunks to index.",
            error="empty_chunks",
        )

    fingerprint = compute_index_fingerprint(config, chunks)
    store_dir = _faiss_store_dir(index_dir)

    # Fast path: reuse the saved FAISS index instead of re-embedding every chunk.
    #
    # Both parts of the condition must be true to enter this block:
    #
    #   not force_rebuild
    #       The user clicked "Build or load" (default), not "Force rebuild index".
    #       When force_rebuild is True, we skip loading entirely and fall through to
    #       FAISS.from_documents below, even if an on-disk index would otherwise match.
    #
    #   is_index_compatible(config, chunks, index_dir)
    #       index.faiss + index.pkl exist under data/faiss_index/faiss_store/, and
    #       index_fingerprint.json matches the current embedding model, chunk settings,
    #       and document set. If settings or documents changed, this is False and we
    #       rebuild so the index stays in sync with the sidebar and loaded files.
    #
    # If load_local fails (corrupt files, embedding mismatch, etc.), the except block
    # falls through to the rebuild path below rather than returning an error early.
    if not force_rebuild and is_index_compatible(config, chunks, index_dir):
        try:
            vectorstore = FAISS.load_local(
                str(store_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            return VectorStoreResult(
                vectorstore=vectorstore,
                fingerprint=fingerprint,
                loaded_from_disk=True,
                rebuilt=False,
                chunk_count=len(chunks),
                message=f"Loaded existing FAISS index ({len(chunks)} chunks).",
            )
        except Exception as exc:
            pass

    # Slow path: embed all chunks, overwrite the saved index, and write a new fingerprint.
    # Reached when force_rebuild is True, the index is missing/incompatible, or load failed.
    try:
        ##actual line where the chunks are embedded into the FAISS index.
        vectorstore = FAISS.from_documents(chunks, embeddings) 
        index_dir.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(store_dir))
        write_saved_fingerprint(index_dir, fingerprint, config, chunks)
        action = "Rebuilt" if force_rebuild or _faiss_index_exists(index_dir) else "Built"
        return VectorStoreResult(
            vectorstore=vectorstore,
            fingerprint=fingerprint,
            loaded_from_disk=False,
            rebuilt=True,
            chunk_count=len(chunks),
            message=f"{action} and saved FAISS index ({len(chunks)} chunks).",
        )
    except Exception as exc:
        return VectorStoreResult(
            vectorstore=None,
            fingerprint=fingerprint,
            loaded_from_disk=False,
            rebuilt=False,
            chunk_count=len(chunks),
            message=f"Index build failed: {exc}",
            error=str(exc),
        )


ToolName = Literal["rag_retriever", "filter", "elaborator"]

# Routing triggers (case-insensitive substring match on the user query).
# Priority: elaborator keywords win over file filters; file filters win over the default retriever.
ELABORATION_KEYWORDS: tuple[str, ...] = ("carefully", "detailed", "thoroughly")
# Match "file: name.ext" — \b avoids matching inside other words; (\S+) captures the filename.
FILE_FILTER_FILE_COLON = re.compile(r"\bfile:\s*(\S+)", re.IGNORECASE)
# Match "from name.ext" — \b ensures whole word "from"; (\S+) captures the filename after spaces.
FILE_FILTER_FROM = re.compile(r"\bfrom\s+(\S+)", re.IGNORECASE)


@dataclass(frozen=True)
class AgentResponse:
    """Structured outcome of ``route_query`` or any single agent tool.

    Consumed by the Workflow Preview tab in ``app.py`` to show the selected tool,
    routing reason, retrieved chunks, timing, and the grounded LLM answer.
    """

    tool_name: ToolName
    routing_reason: str
    query: str
    answer: str
    retrieved_chunks: tuple[Document, ...]
    latency_ms: float
    expanded_query: str | None = None
    filter_filename: str | None = None
    guardrail_blocked: bool = False
    guardrail_stage: str | None = None
    matched_keyword: str | None = None
    error: str | None = None


def select_tool(query: str) -> tuple[ToolName, str]:
    """Choose which agent tool should handle a user query (deterministic router).

    This is the assignment's transparent "agentic" layer: routing is rule-based,
    not hidden inside an autonomous LLM planner. Callers use the returned tool name
    to invoke exactly one of ``rag_retriever_tool``, ``filter_tool``, or
    ``elaborator_tool``.

    **Elaborator** — use when the user asks for depth or careful explanation.
    Triggered if the query contains any of ``ELABORATION_KEYWORDS`` (e.g.
    "Explain **carefully** how fairness is handled"). Example:
    ``Explain carefully how fairness is handled in these documents.``

    **Filter** — use when the user scopes the question to one source file.
    Triggered by ``file: <filename>`` or ``from <filename>`` (e.g.
    ``file: ai_ethics_policy.txt What does it say about transparency?``).
    Metadata on indexed chunks (``filename``) is used to restrict retrieval.

    **RAG Retriever** — default for general questions with no file scope and no
    elaboration cues. Example: ``What are the main principles of AI ethics?``

    Priority when multiple cues appear: elaborator first, then filter, else retriever.
    """
    lowered = query.lower()

    for keyword in ELABORATION_KEYWORDS:
        if keyword in lowered:
            return (
                "elaborator",
                f"Elaborator: query contains '{keyword}' (asks for careful/detailed/thorough coverage).",
            )

    filename = extract_file_filter(query)
    if filename is not None:
        return (
            "filter",
            f"Filter: query targets a single document ('{filename}').",
        )
    if "file:" in lowered or FILE_FILTER_FROM.search(query):
        return (
            "filter",
            f"Filter: query uses file: or from <filename> scoping.",
        )

    return (
        "rag_retriever",
        "RAG Retriever: general question with no file scope or elaboration keywords.",
    )


def extract_file_filter(query: str) -> str | None:
    """Parse ``file: name.ext`` or ``from name.ext`` from a user query.

    Called by ``select_tool`` and ``filter_tool``. Returns the bare filename
  (no path) when a pattern matches, else ``None``. Used before similarity search
    so retrieval can be limited to chunks whose metadata ``filename`` matches.
    """
    match = FILE_FILTER_FILE_COLON.search(query)
    if match:
        return match.group(1).strip()
    match = FILE_FILTER_FROM.search(query)
    if match:
        return match.group(1).strip()
    return None


def normalize_query_after_file_filter(query: str) -> str:
    """Remove ``file:`` / ``from`` filename tokens so the retriever focuses on the question.

    Called by ``filter_tool`` after ``extract_file_filter`` identifies the target file.
    """
    cleaned = FILE_FILTER_FILE_COLON.sub("", query)
    cleaned = FILE_FILTER_FROM.sub("", cleaned)
    return " ".join(cleaned.split()).strip()


def summarize_retrieved_chunks(chunks: list[Document]) -> list[dict[str, object]]:
    """Turn retrieved chunks into table rows for the Workflow Preview tab."""
    rows: list[dict[str, object]] = []
    for rank, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        preview = chunk.page_content[:200]
        if len(chunk.page_content) > 200:
            preview += "…"
        rows.append(
            {
                "rank": rank,
                "filename": meta.get("filename", ""),
                "page": meta.get("page", ""),
                "origin": meta.get("origin", ""),
                "chars": len(chunk.page_content),
                "preview": preview,
            }
        )
    return rows


def _filename_matches(metadata_filename: object, target: str) -> bool:
    """Return True if chunk metadata filename matches the filter target (case-insensitive)."""
    if not metadata_filename or not target:
        return False
    meta_name = Path(str(metadata_filename)).name.lower()
    target_name = Path(target).name.lower()
    return meta_name == target_name or target_name in meta_name


def _retrieve_similar(
    vectorstore: FAISS,
    query: str,
    config: RuntimeConfig,
    *,
    filter_filename: str | None = None,
) -> list[Document]:
    """Run FAISS similarity search, optionally restricting results by source filename."""
    k = config.retrieval_k
    search_query = query.strip() or query
    if not filter_filename:
        return vectorstore.similarity_search(search_query, k=k)

    pool_k = min(max(k * 4, k), 40)
    candidates = vectorstore.similarity_search(search_query, k=pool_k)
    filtered = [doc for doc in candidates if _filename_matches(doc.metadata.get("filename"), filter_filename)]
    if filtered:
        return filtered[:k]
    return candidates[:k]


def _format_context(chunks: list[Document]) -> str:
    """Join retrieved chunks into one context block for the LLM prompt."""
    if not chunks:
        return "(No matching passages were retrieved from the index.)"
    parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        label = meta.get("filename", "unknown")
        page = meta.get("page")
        if page:
            label = f"{label} (page {page})"
        parts.append(f"[Passage {i} — {label}]\n{chunk.page_content}")
    return "\n\n---\n\n".join(parts)


def _invoke_llm_answer(
    llm: BaseChatModel,
    *,
    query: str,
    context: str,
    mode: ToolName,
    filter_filename: str | None = None,
) -> str:
    """Generate a grounded answer from retrieved context using the active tool's style."""
    if mode == "elaborator":
        system = (
            "You are a careful document analyst. Using only the provided passages, "
            "write a thorough, well-structured answer. Cover key points, nuance, and "
            "implications. If the context is thin, say what is missing instead of inventing facts."
        )
    elif mode == "filter":
        scope = filter_filename or "the requested file"
        system = (
            f"You answer questions using only passages from **{scope}**. "
            "Stay within that file's content. Mention when the passages do not contain the answer."
        )
    else:
        system = (
            "You answer questions using only the provided passages. Be clear and concise. "
            "If the passages do not support an answer, say so."
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            (
                "human",
                "Context passages:\n{context}\n\nUser question:\n{query}\n\nGrounded answer:",
            ),
        ]
    )
    chain = prompt | llm
    result = chain.invoke({"context": context, "query": query})
    content = getattr(result, "content", result)
    return str(content).strip()


def rag_retriever_tool(
    query: str,
    vectorstore: FAISS,
    llm: BaseChatModel,
    config: RuntimeConfig,
) -> AgentResponse:
    """Default tool: semantic retrieval over the full FAISS index, then a concise grounded answer.

    **When this tool is used:** ``route_query`` selects it for general questions that do
    not name a specific file and do not ask for careful/detailed/thorough treatment.
    Typical queries: "What are the main principles of AI ethics?",
    "Summarize privacy themes across the corpus."

    **How it works:** similarity search with ``config.retrieval_k``, then one LLM call
    constrained to retrieved passages. Called directly by ``route_query`` or when
    ``select_tool`` returns ``rag_retriever``.
    """
    started = time.perf_counter()
    chunks = _retrieve_similar(vectorstore, query, config)
    context = _format_context(chunks)
    try:
        answer = _invoke_llm_answer(llm, query=query, context=context, mode="rag_retriever")
        error = None
    except Exception as exc:
        answer = f"Could not generate an answer: {exc}"
        error = str(exc)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return AgentResponse(
        tool_name="rag_retriever",
        routing_reason="RAG Retriever: general question with no file scope or elaboration keywords.",
        query=query,
        answer=answer,
        retrieved_chunks=tuple(chunks),
        latency_ms=elapsed_ms,
        error=error,
    )


def filter_tool(
    query: str,
    vectorstore: FAISS,
    llm: BaseChatModel,
    config: RuntimeConfig,
) -> AgentResponse:
    """Scoped tool: retrieve only from chunks whose metadata matches a named file.

    **When this tool is used:** ``route_query`` selects it when the user scopes the
    question with ``file: <filename>`` or ``from <filename>``. Examples:
    ``file: ai_ethics_policy.txt What does it say about transparency?``
    ``from ai_ethics_fairness.md summarize bias mitigation``.

    **How it works:** ``extract_file_filter`` parses the filename; the question text
    is cleaned with ``normalize_query_after_file_filter``; similarity search runs on the
    wider index but results are filtered to matching ``filename`` metadata before the
    LLM answers with a file-scoped system prompt.
    """
    started = time.perf_counter()
    filename = extract_file_filter(query)
    search_query = normalize_query_after_file_filter(query) or query
    chunks = _retrieve_similar(
        vectorstore,
        search_query,
        config,
        filter_filename=filename,
    )
    context = _format_context(chunks)
    reason = (
        f"Filter: retrieval limited to '{filename}'."
        if filename
        else "Filter: file scoping requested but no filename could be parsed."
    )
    try:
        answer = _invoke_llm_answer(
            llm,
            query=search_query,
            context=context,
            mode="filter",
            filter_filename=filename,
        )
        error = None
    except Exception as exc:
        answer = f"Could not generate an answer: {exc}"
        error = str(exc)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return AgentResponse(
        tool_name="filter",
        routing_reason=reason,
        query=query,
        answer=answer,
        retrieved_chunks=tuple(chunks),
        latency_ms=elapsed_ms,
        filter_filename=filename,
        error=error,
    )


def elaborator_tool(
    query: str,
    vectorstore: FAISS,
    llm: BaseChatModel,
    config: RuntimeConfig,
) -> AgentResponse:
    """Depth tool: longer, structured answers when the user signals they want detail.

    **When this tool is used:** ``route_query`` selects it when the query contains
    ``carefully``, ``detailed``, or ``thoroughly`` (see ``ELABORATION_KEYWORDS``).
    Examples: ``Explain carefully how fairness is handled in these documents.``
    ``Give a detailed overview of transparency requirements.``

    **How it works:** the search query is lightly expanded to bias retrieval toward
    explanatory passages; ``retrieval_k`` is increased by one (capped) for extra
    context; the LLM uses an elaboration system prompt for a thorough answer.
    Elaboration routing takes priority over file filters when both cues appear.
    """
    started = time.perf_counter()
    expanded_query = (
        f"{query.strip()}\n\n"
        "Provide a comprehensive explanation with definitions, examples, and implications "
        "supported only by the indexed documents."
    )
    extra_k = min(config.retrieval_k + 2, 10)
    temp_config = RuntimeConfig(
        embedding_provider=config.embedding_provider,
        embedding_model=config.embedding_model,
        llm_provider=config.llm_provider,
        llm_model=config.llm_model,
        chunk_strategy=config.chunk_strategy,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        retrieval_k=extra_k,
        faiss_index_path=config.faiss_index_path,
        log_path=config.log_path,
        banned_keywords=config.banned_keywords,
    )
    chunks = _retrieve_similar(vectorstore, expanded_query, temp_config)
    context = _format_context(chunks)
    try:
        answer = _invoke_llm_answer(llm, query=query, context=context, mode="elaborator")
        error = None
    except Exception as exc:
        answer = f"Could not generate an answer: {exc}"
        error = str(exc)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return AgentResponse(
        tool_name="elaborator",
        routing_reason="Elaborator: user asked for careful, detailed, or thorough coverage.",
        query=query,
        answer=answer,
        retrieved_chunks=tuple(chunks),
        latency_ms=elapsed_ms,
        expanded_query=expanded_query,
        error=error,
    )


def _chunk_source_ids(chunks: tuple[Document, ...]) -> list[str]:
    """Build compact source identifiers for guardrail and query logs."""
    ids: list[str] = []
    for chunk in chunks:
        meta = chunk.metadata
        name = meta.get("filename", "unknown")
        page = meta.get("page")
        ids.append(f"{name}#p{page}" if page else str(name))
    return ids


def _config_log_context(config: RuntimeConfig) -> dict[str, Any]:
    """Compact config snapshot attached to JSONL events (Step 10)."""
    return {
        "embedding_provider": config.embedding_provider,
        "embedding_model": config.embedding_model,
        "llm_provider": config.llm_provider,
        "llm_model": config.llm_model,
        "chunk_strategy": config.chunk_strategy,
        "retrieval_k": config.retrieval_k,
    }


def _log_guardrail_event(
    config: RuntimeConfig,
    *,
    stage: str,
    query: str,
    matched_keyword: str,
    tool_name: str | None = None,
    routing_reason: str | None = None,
    source_ids: list[str] | None = None,
) -> None:
    """Append a guardrail block event to ``config.log_path`` (JSONL)."""
    append_rag_log(
        Path(config.log_path),
        {
            "event": "guardrail_blocked",
            "guardrail_stage": stage,
            "guardrail_triggered": True,
            "guardrail_keyword": matched_keyword,
            "matched_keyword": matched_keyword,
            "query": query,
            "tool_name": tool_name,
            "routing_reason": routing_reason,
            "source_ids": source_ids or [],
            "retrieved_sources": source_ids or [],
            "answer_status": "blocked",
            "time_taken_ms": 0,
            **_config_log_context(config),
        },
    )


def route_query(
    query: str,
    config: RuntimeConfig,
    vectorstore: FAISS,
    llm: BaseChatModel,
) -> AgentResponse:
    """Route a user query to exactly one agent tool and return a transparent trace.

    Entry point for the Workflow Preview tab. Flow:

    1. **Input guardrail** — ``check_input_guardrail``; if blocked, no tool or LLM runs.
    2. ``select_tool`` picks ``rag_retriever``, ``filter``, or ``elaborator``.
    3. The selected tool retrieves chunks and generates an answer.
    4. **Output guardrail** — ``check_output_guardrail``; if blocked, answer is replaced.

    Blocked runs log to ``data/logs/rag_logs.jsonl`` with stage and matched keyword.
    """
    stripped = query.strip()
    if not stripped:
        return AgentResponse(
            tool_name="rag_retriever",
            routing_reason="Empty query; no tool execution.",
            query=query,
            answer="Enter a question to run the agent router.",
            retrieved_chunks=(),
            latency_ms=0.0,
            error="empty_query",
        )

    input_guard = check_input_guardrail(stripped, config.banned_keywords)
    tool_name, routing_reason = select_tool(stripped)
    if input_guard.blocked:
        _log_guardrail_event(
            config,
            stage="input",
            query=stripped,
            matched_keyword=input_guard.matched_keyword or "",
            tool_name=tool_name,
            routing_reason=routing_reason,
        )
        return AgentResponse(
            tool_name=tool_name,
            routing_reason=(
                f"Input guardrail blocked before retrieval (matched '{input_guard.matched_keyword}'). "
                f"Would have routed to {tool_name.replace('_', ' ')}."
            ),
            query=stripped,
            answer=input_guard.message,
            retrieved_chunks=(),
            latency_ms=0.0,
            guardrail_blocked=True,
            guardrail_stage="input",
            matched_keyword=input_guard.matched_keyword,
            error="guardrail_input",
        )

    if tool_name == "elaborator":
        response = elaborator_tool(stripped, vectorstore, llm, config)
    elif tool_name == "filter":
        response = filter_tool(stripped, vectorstore, llm, config)
    else:
        response = rag_retriever_tool(stripped, vectorstore, llm, config)

    output_guard = check_output_guardrail(response.answer, config.banned_keywords)
    if output_guard.blocked:
        _log_guardrail_event(
            config,
            stage="output",
            query=stripped,
            matched_keyword=output_guard.matched_keyword or "",
            tool_name=response.tool_name,
            routing_reason=routing_reason,
            source_ids=_chunk_source_ids(response.retrieved_chunks),
        )
        return AgentResponse(
            tool_name=response.tool_name,
            routing_reason=(
                f"{routing_reason} Output guardrail blocked (matched '{output_guard.matched_keyword}')."
            ),
            query=response.query,
            answer=output_guard.message,
            retrieved_chunks=response.retrieved_chunks,
            latency_ms=response.latency_ms,
            expanded_query=response.expanded_query,
            filter_filename=response.filter_filename,
            guardrail_blocked=True,
            guardrail_stage="output",
            matched_keyword=output_guard.matched_keyword,
            error="guardrail_output",
        )

    source_ids = _chunk_source_ids(response.retrieved_chunks)
    append_rag_log(
        Path(config.log_path),
        {
            "event": "query_completed",
            "query": stripped,
            "selected_tool": response.tool_name,
            "tool_name": response.tool_name,
            "routing_reason": routing_reason,
            "query_rewrite": response.expanded_query,
            "filtered_source": response.filter_filename,
            "source_ids": source_ids,
            "retrieved_sources": source_ids,
            "retrieved_chunk_ids": list(range(1, len(response.retrieved_chunks) + 1)),
            "time_taken_ms": response.latency_ms,
            "latency_ms": response.latency_ms,
            "guardrail_triggered": False,
            "guardrail_stage": "passed",
            "guardrail_keyword": None,
            "answer_status": "displayed",
            "error": response.error,
            **_config_log_context(config),
        },
    )

    return AgentResponse(
        tool_name=response.tool_name,
        routing_reason=routing_reason,
        query=response.query,
        answer=response.answer,
        retrieved_chunks=response.retrieved_chunks,
        latency_ms=response.latency_ms,
        expanded_query=response.expanded_query,
        filter_filename=response.filter_filename,
        error=response.error,
    )


def summarize_loaded_documents(documents: list[Document]) -> list[dict[str, object]]:
    """Turn raw loaded documents into table rows for the Data Setup document preview.

    Called from ``app.py`` after sample and upload loaders merge documents.
    Runs on each rerun when at least one document was loaded, before chunking.
    """
    rows: list[dict[str, object]] = []
    for i, doc in enumerate(documents, start=1):
        meta = doc.metadata
        rows.append(
            {
                "doc_index": i,
                "filename": meta.get("filename", ""),
                "extension": meta.get("extension", ""),
                "page": meta.get("page", ""),
                "origin": meta.get("origin", ""),
                "size_bytes": meta.get("size_bytes", ""),
                "author": meta.get("author", ""),
                "chars": len(doc.page_content),
                "source": meta.get("source", ""),
            }
        )
    return rows
