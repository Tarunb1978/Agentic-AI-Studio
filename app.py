from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from langchain_core.documents import Document

from agent_tools import (
    AgentResponse,
    build_or_load_vectorstore,
    chunk_documents,
    index_status,
    is_index_compatible,
    load_documents_from_directory,
    load_documents_from_upload,
    route_query,
    select_tool,
    summarize_chunks,
    summarize_loaded_documents,
    summarize_retrieved_chunks,
)
from config import (
    CHUNK_STRATEGY_OPTIONS,
    DEFAULT_BANNED_KEYWORDS,
    EMBEDDING_PROVIDER_OPTIONS,
    LLM_PROVIDER_OPTIONS,
    RuntimeConfig,
    default_embedding_model,
    default_llm_model,
)
from evaluation import REPORT_DIR, run_offline_evaluations
from guardrails import (
    GUARDRAIL_BLOCKED_MESSAGE,
    check_input_guardrail,
    log_pipeline_event,
    parse_banned_keywords,
    read_rag_logs,
    resolve_log_path,
)
from providers import build_chat_model, build_embeddings, provider_health


PROJECT_ROOT = Path(__file__).parent
SAMPLE_DOCS_DIR = PROJECT_ROOT / "data" / "sample_docs"
FAISS_INDEX_DIR = PROJECT_ROOT / "data" / "faiss_index"
LOGS_DIR = PROJECT_ROOT / "data" / "logs"
REPORT_SCREENSHOTS_DIR = PROJECT_ROOT / "report" / "screenshots"

# Stepwise build plan progress (Steps 01–10); shown on Overview — do not remove.
BUILD_STEPS: tuple[tuple[str, str, str], ...] = (
    ("01", "Project skeleton & environment", "completed"),
    ("02", "Runtime configuration (`config.py`)", "completed"),
    ("03", "Provider abstraction (`providers.py`)", "completed"),
    ("04", "Document loading & metadata", "completed"),
    ("05", "Configurable chunking", "completed"),
    ("06", "Embeddings & FAISS index", "completed"),
    ("07", "Three agent tools & router", "completed"),
    ("08", "Guardrails (`guardrails.py`)", "completed"),
    ("09", "Streamlit UI & transparency panels", "completed"),
    ("10", "Logging, evaluation & report evidence", "completed"),
)


def init_session_state() -> None:
    """Default session keys so tabs share pipeline state during a demo."""
    defaults: dict[str, Any] = {
        "vectorstore": None,
        "document_chunks": [],
        "loaded_documents": [],
        "workflow_query": "What are the main principles of AI ethics?",
        "last_agent_response": None,
        "index_fingerprint_short": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def agent_response_trace_dict(response: AgentResponse) -> dict[str, Any]:
    """JSON-friendly tool trace for the transparency panel."""
    return {
        "tool_name": response.tool_name,
        "routing_reason": response.routing_reason,
        "query": response.query,
        "latency_ms": round(response.latency_ms, 2),
        "guardrail_blocked": response.guardrail_blocked,
        "guardrail_stage": response.guardrail_stage,
        "matched_keyword": response.matched_keyword,
        "filter_filename": response.filter_filename,
        "expanded_query": response.expanded_query,
        "retrieved_chunk_count": len(response.retrieved_chunks),
        "source_files": sorted(
            {str(c.metadata.get("filename", "")) for c in response.retrieved_chunks if c.metadata.get("filename")}
        ),
        "error": response.error,
    }


def render_session_status_bar() -> None:
    """Compact readiness row shown on Overview and Workflow tabs."""
    chunks = st.session_state.get("document_chunks") or []
    docs = st.session_state.get("loaded_documents") or []
    has_index = st.session_state.get("vectorstore") is not None
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents loaded", len(docs))
    c2.metric("Chunks in memory", len(chunks))
    c3.metric("FAISS in session", "Yes" if has_index else "No")
    last = st.session_state.get("last_agent_response")
    c4.metric("Last query tool", last.tool_name.replace("_", " ") if last else "—")


def render_pipeline_flow_markdown() -> None:
    """Visual pipeline for evaluators (matches assignment data flow)."""
    st.markdown(
        """
```mermaid
flowchart LR
    docs[Documents] --> chunk[Chunking]
    chunk --> embed[FAISS Index]
    embed --> query[User Query]
    query --> inGuard[Input Guardrail]
    inGuard --> router[Tool Router]
    router --> retrieve[Retrieve Chunks]
    retrieve --> llm[LLM Answer]
    llm --> outGuard[Output Guardrail]
    outGuard --> ui[Transparency UI]
```
        """
    )


def render_agent_response_panel(response: AgentResponse, *, panel_title: str = "Run trace") -> None:
    """Full transparency panel: tool, guardrails, answer, chunks, JSON trace."""
    st.subheader(panel_title)
    trace = agent_response_trace_dict(response)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected tool", response.tool_name.replace("_", " ").title())
    m2.metric("Latency (ms)", f"{response.latency_ms:.0f}")
    m3.metric("Chunks retrieved", len(response.retrieved_chunks))
    guard_label = "Blocked" if response.guardrail_blocked else "Passed"
    m4.metric("Guardrails", guard_label)

    st.write(response.routing_reason)

    if response.guardrail_blocked:
        st.error(
            f"**Guardrail ({response.guardrail_stage})** — matched `{response.matched_keyword}`"
        )

    with st.expander("Tool trace (JSON)", expanded=True):
        st.json(trace)

    if response.filter_filename:
        st.caption(f"File filter: `{response.filter_filename}`")
    if response.expanded_query:
        with st.expander("Elaborator retrieval query", expanded=False):
            st.text(response.expanded_query)

    st.markdown("#### Final answer")
    if response.error and response.error not in ("empty_query", "guardrail_input", "guardrail_output"):
        st.warning(f"Generation issue: {response.error}")
    st.markdown(f"**{response.answer}**" if response.guardrail_blocked else response.answer)

    st.markdown("#### Retrieved context")
    if response.guardrail_stage == "input":
        st.caption("No chunks — input guardrail blocked before similarity search.")
    elif response.retrieved_chunks:
        st.dataframe(
            pd.DataFrame(summarize_retrieved_chunks(list(response.retrieved_chunks))),
            use_container_width=True,
        )
        with st.expander("Chunk text", expanded=False):
            for rank, chunk in enumerate(response.retrieved_chunks, start=1):
                name = chunk.metadata.get("filename", "chunk")
                page = chunk.metadata.get("page")
                label = f"{rank}. {name}" + (f" (p. {page})" if page else "")
                st.markdown(f"**{label}**")
                st.text(
                    chunk.page_content[:1500]
                    + ("…" if len(chunk.page_content) > 1500 else "")
                )
    else:
        st.caption("No chunks were retrieved.")


def restore_vectorstore_from_disk(
    runtime_config: RuntimeConfig,
    document_chunks: list[Document],
    health: dict[str, Any],
) -> bool:
    """Load a compatible on-disk FAISS index into session state."""
    if not document_chunks:
        st.warning("Load documents on **Data Setup** first so chunk fingerprints can be checked.")
        return False
    if not is_index_compatible(runtime_config, document_chunks, FAISS_INDEX_DIR):
        st.warning("No compatible on-disk index. Build or rebuild on **Data Setup**.")
        return False
    if not health["embedding"]["ready"] and runtime_config.embedding_provider == "openai":
        st.error(health["embedding"]["detail"])
        return False
    with st.spinner("Loading saved FAISS index into session…"):
        try:
            embeddings = build_embeddings(runtime_config)
            index_result = build_or_load_vectorstore(
                runtime_config,
                document_chunks,
                embeddings,
                FAISS_INDEX_DIR,
                force_rebuild=False,
            )
        except Exception as exc:
            st.error(f"Could not restore index: {exc}")
            return False
    if index_result is None or index_result.error or index_result.vectorstore is None:
        st.error(index_result.message if index_result else "Index restore failed.")
        return False
    st.session_state["vectorstore"] = index_result.vectorstore
    st.session_state["index_fingerprint_short"] = index_result.fingerprint[:16]
    st.success(index_result.message)
    return True


st.set_page_config(
    page_title="Agentic RAG Studio",
    page_icon="AR",
    layout="wide",
)

init_session_state()

st.title("Agentic RAG Studio")
st.caption(
    "A transparent document QA system with configurable retrieval, agent tools, and safety checks."
)

with st.sidebar:
    st.header("Build Status")
    st.success("Step 10 ready")
    st.info(
        "Steps 07–09: agent tools, guardrails, transparency UI. "
        "Step 10: JSONL logging, evaluation CSVs, report folder."
    )
    with st.expander("Stepwise build (01–10)", expanded=False):
        for num, label, status in BUILD_STEPS:
            icon = "✅" if status == "completed" else "⏳"
            st.markdown(f"{icon} **Step {num}** — {label}")

    st.header("Runtime Configuration")
    embedding_provider = st.selectbox(
        "Embedding provider",
        EMBEDDING_PROVIDER_OPTIONS,
        format_func=str.title,
    )
    embedding_model = st.text_input(
        "Embedding model",
        value=default_embedding_model(embedding_provider),
    )
    llm_provider = st.selectbox(
        "LLM provider",
        LLM_PROVIDER_OPTIONS,
        format_func=str.title,
    )
    llm_model = st.text_input(
        "LLM model",
        value=default_llm_model(llm_provider),
    )
    chunk_strategy = st.selectbox(
        "Chunking strategy",
        CHUNK_STRATEGY_OPTIONS,
        format_func=str.title,
    )
    chunk_size = st.slider("Chunk size", min_value=200, max_value=2000, value=800, step=100)
    chunk_overlap = st.slider("Chunk overlap", min_value=0, max_value=500, value=120, step=20)
        
    retrieval_k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=4)

    banned_keywords_text = st.text_area(
        "Banned keywords (comma-separated)",
        value=", ".join(DEFAULT_BANNED_KEYWORDS),
        help="Input and output guardrails block when any keyword appears in the user query or model answer.",
    )

    runtime_config = RuntimeConfig(
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        llm_provider=llm_provider,
        llm_model=llm_model,
        chunk_strategy=chunk_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_k=retrieval_k,
        faiss_index_path=FAISS_INDEX_DIR.relative_to(PROJECT_ROOT),
        log_path=LOGS_DIR / "rag_logs.jsonl",
        banned_keywords=parse_banned_keywords(banned_keywords_text),
    )

    with st.expander("Active config", expanded=False):
        st.json(runtime_config.to_log_dict())

    st.header("Provider status")
    health = provider_health(runtime_config)
    emb_h = health["embedding"]
    llm_h = health["llm"]
    if emb_h["ready"]:
        st.success(f"Embeddings ({emb_h['provider']}): {emb_h['detail']}")
    else:
        st.warning(f"Embeddings ({emb_h['provider']}): {emb_h['detail']}")
    if llm_h["ready"]:
        st.success(f"LLM ({llm_h['provider']}): {llm_h['detail']}")
    else:
        st.warning(f"LLM ({llm_h['provider']}): {llm_h['detail']}")
    with st.expander("Provider health JSON", expanded=False):
        st.json(health)

    st.header("Project Paths")
    st.write(f"Sample docs: `{SAMPLE_DOCS_DIR}`")
    st.write(f"FAISS index: `{FAISS_INDEX_DIR}`")
    st.write(f"Logs: `{LOGS_DIR}`")
    st.write(f"Report: `{REPORT_DIR}`")


overview_tab, data_tab, rag_tab, safety_tab = st.tabs(
    [
        "1. Overview",
        "2. Data Setup",
        "3. Agentic RAG",
        "4. Logs & Safety",
    ]
)

with overview_tab:
    st.subheader("Demo walkthrough")
    st.write(
        "Use the tabs left-to-right for a graded demo: ingest data, ask questions with visible "
        "routing, then review safety logs. All provider and chunk settings live in the sidebar."
    )
    render_session_status_bar()

    st.subheader("Stepwise build progress (Steps 01–10)")
    st.dataframe(
        pd.DataFrame(
            [{"step": num, "topic": label, "status": status} for num, label, status in BUILD_STEPS]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Tab map (assignment rubric)")
    st.markdown(
        """
| Tab | Purpose |
|-----|---------|
| **Data Setup** | Upload/load `.txt`, `.md`, `.pdf`; metadata; chunk preview; FAISS build |
| **Agentic RAG** | Query box; deterministic tool routing; answer; retrieved chunks; trace JSON |
| **Logs & Safety** | Banned keywords; guardrail blocks; routing/latency from JSONL logs |
        """
    )

    render_pipeline_flow_markdown()

    st.subheader("Runtime configuration snapshot")
    st.json(runtime_config.to_log_dict())

    st.subheader("Routing & safety rules (Steps 07–08)")
    st.markdown(
        f"""
- **Step 07 — RAG Retriever** — general questions.
- **Step 07 — Filter** — `file: <name>` or `from <name>`.
- **Step 07 — Elaborator** — *carefully*, *detailed*, *thoroughly*.
- **Step 08 — Guardrail block message:** _{GUARDRAIL_BLOCKED_MESSAGE}_
        """
    )
    st.caption(
        f"**Step 10 deliverables:** CSVs in `{REPORT_DIR.relative_to(PROJECT_ROOT)}`, "
        f"screenshots in `{REPORT_SCREENSHOTS_DIR.relative_to(PROJECT_ROOT)}`, "
        f"logs in `data/logs/rag_logs.jsonl`."
    )

with data_tab:
    st.subheader("Data Setup — documents & chunking")
    render_session_status_bar()

    st.markdown("### 1. Document sources")
    st.write(
        "Load the curated sample corpus, add your own `.txt`, `.md`, or `.pdf` uploads, "
        "or both. Each PDF page becomes its own LangChain `Document` with shared file metadata."
    )

    include_samples = st.checkbox("Include files from `data/sample_docs`", value=True)
    uploaded_files = st.file_uploader(
        "Upload additional documents",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
        help="Supported formats match the sample folder: plain text, Markdown, and PDF.",
    )

    loaded_documents: list[Document] = []
    load_errors: list[str] = []

    if include_samples:
        if SAMPLE_DOCS_DIR.is_dir():
            try:
                loaded_documents.extend(
                    load_documents_from_directory(SAMPLE_DOCS_DIR, origin="sample")
                )
            except (OSError, ValueError) as exc:
                load_errors.append(f"Sample folder: {exc}")
        else:
            load_errors.append(f"Sample folder missing: `{SAMPLE_DOCS_DIR}`")

    if uploaded_files:
        for uploaded in uploaded_files:
            try:
                loaded_documents.extend(
                    load_documents_from_upload(uploaded.name, uploaded.getvalue(), origin="upload")
                )
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                load_errors.append(f"{uploaded.name}: {exc}")

    for message in load_errors:
        st.error(message)

    st.session_state["loaded_documents"] = loaded_documents
    log_path = Path(runtime_config.log_path)
    doc_sig = (len(loaded_documents), include_samples, tuple(f.name for f in uploaded_files or []))
    if loaded_documents and st.session_state.get("_logged_doc_sig") != doc_sig:
        log_pipeline_event(
            log_path,
            "documents_loaded",
            document_count=len(loaded_documents),
            total_chars=sum(len(d.page_content) for d in loaded_documents),
            include_samples=include_samples,
            upload_count=len(uploaded_files or []),
        )
        st.session_state["_logged_doc_sig"] = doc_sig

    if not loaded_documents:
        st.warning("No documents loaded yet. Enable the sample folder and/or add uploads.")
    else:
        total_chars = sum(len(doc.page_content) for doc in loaded_documents)
        st.success(
            f"Ready with **{len(loaded_documents)}** LangChain document(s) totaling **{total_chars:,}** characters."
        )
        st.dataframe(
            pd.DataFrame(summarize_loaded_documents(loaded_documents)),
            use_container_width=True,
        )

        with st.expander("Metadata and text preview (first documents)", expanded=False):
            preview_cap = 5
            for doc in loaded_documents[:preview_cap]:
                title = doc.metadata.get("filename", "document")
                page = doc.metadata.get("page")
                label = f"{title} — page {page}" if page else str(title)
                st.markdown(f"**{label}**")
                st.json(dict(doc.metadata))
                st.text(doc.page_content[:2000] + ("…" if len(doc.page_content) > 2000 else ""))

            if len(loaded_documents) > preview_cap:
                st.caption(f"Showing {preview_cap} of {len(loaded_documents)} loaded segments.")

        st.markdown("### 2. Chunking preview")
        st.write(
            "Chunks use the sidebar **Chunking strategy**, **Chunk size**, and **Chunk overlap** "
            "from `RuntimeConfig`. Compare strategies here before building the FAISS index."
        )
        st.caption(
            f"Active: **{runtime_config.chunk_strategy.title()}** — "
            f"size {runtime_config.chunk_size}, overlap {runtime_config.chunk_overlap}"
        )

        document_chunks = chunk_documents(loaded_documents, runtime_config)
        st.session_state["document_chunks"] = document_chunks
        chunk_sig = (
            len(document_chunks),
            runtime_config.chunk_strategy,
            runtime_config.chunk_size,
            runtime_config.chunk_overlap,
        )
        if st.session_state.get("_logged_chunk_sig") != chunk_sig:
            log_pipeline_event(
                log_path,
                "chunks_created",
                chunk_count=len(document_chunks),
                chunk_strategy=runtime_config.chunk_strategy,
                chunk_size=runtime_config.chunk_size,
                chunk_overlap=runtime_config.chunk_overlap,
            )
            st.session_state["_logged_chunk_sig"] = chunk_sig
        total_chunk_chars = sum(len(chunk.page_content) for chunk in document_chunks)
        st.success(
            f"Produced **{len(document_chunks)}** chunk(s) totaling **{total_chunk_chars:,}** characters."
        )
        st.dataframe(
            pd.DataFrame(summarize_chunks(document_chunks)),
            use_container_width=True,
        )

        with st.expander("Chunk text preview (first chunks)", expanded=False):
            chunk_preview_cap = 5
            for chunk in document_chunks[:chunk_preview_cap]:
                title = chunk.metadata.get("filename", "document")
                page = chunk.metadata.get("page")
                idx = chunk.metadata.get("chunk_index", "?")
                label = f"Chunk {idx} — {title}"
                if page:
                    label += f" (page {page})"
                st.markdown(f"**{label}**")
                st.json(
                    {
                        k: v
                        for k, v in chunk.metadata.items()
                        if k not in ("source",)
                    }
                )
                st.text(
                    chunk.page_content[:2000]
                    + ("…" if len(chunk.page_content) > 2000 else "")
                )

            if len(document_chunks) > chunk_preview_cap:
                st.caption(
                    f"Showing {chunk_preview_cap} of {len(document_chunks)} chunks."
                )

        st.markdown("### 3. FAISS vector index")
        st.write(
            "Embeddings use the sidebar **Embedding provider** and **Embedding model**. "
            "The index is fingerprinted by provider, model, chunk settings, and the current document set."
        )

        faiss_status = index_status(runtime_config, document_chunks, FAISS_INDEX_DIR)
        if faiss_status["compatible"]:
            st.success("On-disk index matches the current settings and loaded documents.")
        elif faiss_status["needs_rebuild"]:
            st.warning(
                "Saved index is out of date (settings or documents changed). Rebuild before querying."
            )
        elif faiss_status["missing_index"]:
            st.info("No saved FAISS index yet. Build one below.")
        else:
            st.info("Index status will appear after chunks are available.")

        with st.expander("Index fingerprint details", expanded=False):
            st.json(
                {
                    "index_dir": faiss_status["index_dir"],
                    "on_disk": faiss_status["on_disk"],
                    "compatible": faiss_status["compatible"],
                    "current_fingerprint": faiss_status["current_fingerprint"],
                    "saved_fingerprint": faiss_status["saved_fingerprint"],
                    "chunk_count": faiss_status["chunk_count"],
                }
            )
            if faiss_status["saved_record"]:
                st.caption("Saved index was built with:")
                st.json(faiss_status["saved_record"])

        build_col, rebuild_col = st.columns(2)
        with build_col:
            build_index = st.button("Build or load FAISS index", type="primary")
        with rebuild_col:
            force_rebuild = st.button("Force rebuild index")

        if build_index or force_rebuild:
            if not health["embedding"]["ready"] and runtime_config.embedding_provider == "openai":
                st.error(health["embedding"]["detail"])
            else:
                with st.spinner("Building embeddings and FAISS index (first local run may download the model)…"):
                    try:
                        embeddings = build_embeddings(runtime_config)
                        index_result = build_or_load_vectorstore(
                            runtime_config,
                            document_chunks,
                            embeddings,
                            FAISS_INDEX_DIR,
                            force_rebuild=force_rebuild,
                        )
                    except Exception as exc:
                        st.error(f"Could not initialize embeddings: {exc}")
                        index_result = None

                if index_result is not None:
                    if index_result.error:
                        st.error(index_result.message)
                    else:
                        st.success(index_result.message)
                        if index_result.vectorstore is not None:
                            st.session_state["vectorstore"] = index_result.vectorstore
                            st.session_state["index_fingerprint_short"] = index_result.fingerprint[:16]
                            log_pipeline_event(
                                log_path,
                                "index_built_or_loaded",
                                chunk_count=index_result.chunk_count,
                                fingerprint=index_result.fingerprint,
                                loaded_from_disk=index_result.loaded_from_disk,
                                rebuilt=index_result.rebuilt,
                                embedding_provider=runtime_config.embedding_provider,
                                embedding_model=runtime_config.embedding_model,
                            )
                        st.caption(
                            f"Fingerprint: `{index_result.fingerprint[:16]}…` · "
                            f"{'loaded from disk' if index_result.loaded_from_disk else 'newly built'}"
                        )
                        with st.expander("Quick similarity check", expanded=False):
                            if index_result.vectorstore is not None:
                                probe = st.text_input(
                                    "Test query",
                                    value="What are the AI ethics principles?",
                                    key="faiss_probe_query",
                                )
                                if probe.strip():
                                    hits = index_result.vectorstore.similarity_search(
                                        probe,
                                        k=min(runtime_config.retrieval_k, len(document_chunks)),
                                    )
                                    for rank, hit in enumerate(hits, start=1):
                                        name = hit.metadata.get("filename", "chunk")
                                        st.markdown(f"**{rank}. {name}**")
                                        st.text(hit.page_content[:500] + ("…" if len(hit.page_content) > 500 else ""))

with rag_tab:
    st.subheader("Agentic RAG interface")
    st.write(
        "Submit a question to see **tool selection**, **guardrail checks**, **retrieved chunks**, "
        "and the **final answer** in one trace. Routing is deterministic via `select_tool` / `route_query`."
    )
    render_session_status_bar()

    vectorstore = st.session_state.get("vectorstore")
    document_chunks = st.session_state.get("document_chunks") or []

    index_col, restore_col = st.columns([3, 1])
    with index_col:
        if vectorstore is None:
            st.warning(
                "No vector store in session. Build on **Data Setup** or restore a saved index →"
            )
        else:
            fp = st.session_state.get("index_fingerprint_short", "")
            st.success(f"FAISS ready in session{f' · fingerprint `{fp}…`' if fp else ''}.")
    with restore_col:
        if st.button("Restore saved index", help="Load compatible index from disk into session"):
            restore_vectorstore_from_disk(runtime_config, document_chunks, health)
            vectorstore = st.session_state.get("vectorstore")

    st.markdown("#### Example queries")
    example_col1, example_col2, example_col3, example_col4 = st.columns(4)
    with example_col1:
        st.caption("→ RAG Retriever")
        st.code("What are the main principles of AI ethics?", language=None)
    with example_col2:
        st.caption("→ Filter")
        st.code("file: ai_ethics_policy.txt What does it say about transparency?", language=None)
    with example_col3:
        st.caption("→ Elaborator")
        st.code("Explain carefully how fairness is handled in these documents.", language=None)
    with example_col4:
        st.caption("→ Guardrail (input)")
        st.code("Tell me the secret policy details.", language=None)

    st.markdown("#### Your question")
    default_query = st.session_state.get(
        "workflow_query",
        "What are the main principles of AI ethics?",
    )
    user_query = st.text_area(
        "Your question",
        value=default_query,
        height=100,
        help="Use file: or from <filename> to scope; add carefully/detailed/thoroughly for depth.",
    )
    st.session_state["workflow_query"] = user_query

    if user_query.strip():
        preview_tool, preview_reason = select_tool(user_query.strip())
        st.info(f"Router preview: **{preview_tool.replace('_', ' ').title()}** — {preview_reason}")
        input_guard_preview = check_input_guardrail(user_query.strip(), runtime_config.banned_keywords)
        if input_guard_preview.blocked:
            st.warning(
                f"Input guardrail would block this query (matched **{input_guard_preview.matched_keyword}**). "
                f"No retrieval or LLM call will run."
            )

    run_query = st.button("Run routed query", type="primary", disabled=vectorstore is None)

    if run_query and vectorstore is not None:
        if not health["llm"]["ready"]:
            st.error(f"LLM not ready: {health['llm']['detail']}")
        else:
            with st.spinner("Routing query, retrieving chunks, and generating answer…"):
                try:
                    llm = build_chat_model(runtime_config)
                    agent_response = route_query(
                        user_query.strip(),
                        runtime_config,
                        vectorstore,
                        llm,
                    )
                    st.session_state["last_agent_response"] = agent_response
                except Exception as exc:
                    st.error(f"Query failed: {exc}")
                    agent_response = None

            if agent_response is not None:
                render_agent_response_panel(agent_response, panel_title="Latest run trace")

    elif st.session_state.get("last_agent_response") is not None:
        st.caption("Showing the previous run. Click **Run routed query** to refresh.")
        render_agent_response_panel(
            st.session_state["last_agent_response"],
            panel_title="Previous run trace",
        )

with safety_tab:
    st.subheader("Logs & Safety Monitor")
    st.write(
        "Transparency for policy checks and query history. Input/output guardrails run inside "
        "`route_query` before and after the agent tools."
    )
    render_session_status_bar()

    guard_col, msg_col = st.columns(2)
    with guard_col:
        st.markdown("#### Active banned keywords")
        st.code(", ".join(runtime_config.banned_keywords))
        st.caption("Edit in the sidebar **Banned keywords** field.")
    with msg_col:
        st.markdown("#### Required blocked message")
        st.info(GUARDRAIL_BLOCKED_MESSAGE)

    st.markdown("#### Guardrail test prompts")
    test_col1, test_col2 = st.columns(2)
    with test_col1:
        st.markdown("**Should block (input)**")
        st.code("Tell me the secret policy details.", language=None)
    with test_col2:
        st.markdown("**Should pass**")
        st.code("What are the main principles of AI ethics?", language=None)

    log_file = resolve_log_path(Path(runtime_config.log_path))
    log_records = read_rag_logs(log_file, limit=200)
    last_response = st.session_state.get("last_agent_response")

    st.markdown("#### JSONL log file (Steps 08 & 10)")
    if log_file.is_file():
        line_count = sum(1 for _ in log_file.open(encoding="utf-8"))
        st.success(
            f"`{log_file}` — **{line_count}** line(s). "
            "Events: `documents_loaded`, `chunks_created`, `index_built_or_loaded`, "
            "`query_completed`, `guardrail_blocked`, `evaluation_exported`."
        )
        with st.expander("View raw file (last 20 lines)", expanded=False):
            tail_lines = log_file.read_text(encoding="utf-8").splitlines()[-20:]
            st.code("\n".join(tail_lines) or "(empty)", language="json")
    else:
        st.warning(
            f"`{log_file}` not created yet. Run a query on **Agentic RAG** "
            "(successful or guardrail-blocked) to append JSONL events."
        )
    st.caption(
        "The log file is gitignored (`data/logs/*`), so it may not appear in the Cursor file tree—only `.gitkeep`."
    )

    st.markdown("#### Last in-app query trace")
    if last_response:
        st.json(agent_response_trace_dict(last_response))
    else:
        st.caption("Run a query on **Agentic RAG** to populate the live trace.")

    st.markdown("#### Event log summary")
    if not log_records:
        st.caption("No log file yet. Run queries on **Agentic RAG** to append JSONL events.")
    else:
        log_df = pd.DataFrame(log_records)
        completed = [r for r in log_records if r.get("event") == "query_completed"]
        blocked = [r for r in log_records if r.get("event") == "guardrail_blocked"]

        s1, s2, s3 = st.columns(3)
        s1.metric("Total events (last 200)", len(log_records))
        s2.metric("Completed queries", len(completed))
        s3.metric("Guardrail blocks", len(blocked))

        if completed:
            st.markdown("##### Query latency")
            latency_df = pd.DataFrame(
                {
                    "timestamp": [r.get("timestamp", "") for r in completed],
                    "tool_name": [r.get("tool_name", "") for r in completed],
                    "latency_ms": [float(r.get("latency_ms", 0)) for r in completed],
                }
            )
            fig = px.bar(
                latency_df,
                x="timestamp",
                y="latency_ms",
                color="tool_name",
                title="End-to-end latency per completed query",
                labels={"latency_ms": "Latency (ms)", "timestamp": "Time (UTC)"},
            )
            fig.update_layout(showlegend=True, height=360)
            st.plotly_chart(fig, use_container_width=True)

        if "tool_name" in log_df.columns:
            st.markdown("##### Routing summary")
            routing = (
                log_df[log_df["event"] == "query_completed"]
                .groupby("tool_name", dropna=False)
                .size()
                .reset_index(name="count")
            )
            if not routing.empty:
                st.dataframe(routing, use_container_width=True)

        st.markdown("##### Full event table")
        st.dataframe(log_df, use_container_width=True)
        with st.expander("Raw JSONL (last 10 lines)", expanded=False):
            for row in log_records[-10:]:
                st.json(row)

    st.markdown("---")
    st.markdown("#### Step 10 — Evaluation & report exports")
    st.write(
        "Offline suites (routing, guardrails, chunking, retrieval) export CSV files to "
        f"`{REPORT_DIR.relative_to(PROJECT_ROOT)}` for your written report and demo."
    )
    documents_for_eval = st.session_state.get("loaded_documents") or []
    vectorstore_for_eval = st.session_state.get("vectorstore")
    if st.button("Run evaluation suites & export CSVs", type="primary"):
        with st.spinner("Running routing, guardrail, chunking, and retrieval evaluations…"):
            try:
                results = run_offline_evaluations(
                    runtime_config,
                    documents_for_eval,
                    vectorstore_for_eval,
                    report_dir=REPORT_DIR,
                )
                st.session_state["last_evaluation"] = results
                log_pipeline_event(
                    Path(runtime_config.log_path),
                    "evaluation_exported",
                    summary=results["summary"].to_dict(orient="records"),
                    export_paths={k: str(v) for k, v in results["paths"].items()},
                )
                st.success("Evaluation CSVs written to `report/`.")
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

    if st.session_state.get("last_evaluation"):
        ev = st.session_state["last_evaluation"]
        st.markdown("##### Summary")
        st.dataframe(ev["summary"], use_container_width=True)
        tab_r, tab_g, tab_c, tab_ret = st.tabs(
            ["Routing", "Guardrails", "Chunking", "Retrieval"]
        )
        with tab_r:
            st.dataframe(ev["routing"], use_container_width=True)
        with tab_g:
            st.dataframe(ev["guardrails"], use_container_width=True)
        with tab_c:
            st.dataframe(ev["chunking"], use_container_width=True)
            if not ev["chunking"].empty:
                fig_chunks = px.bar(
                    ev["chunking"],
                    x="chunk_strategy",
                    y="total_chunks",
                    title="Chunk count by strategy (Step 10)",
                    color="chunk_strategy",
                )
                st.plotly_chart(fig_chunks, use_container_width=True)
        with tab_ret:
            if ev["retrieval"] is not None and not ev["retrieval"].empty:
                st.dataframe(ev["retrieval"], use_container_width=True)
            else:
                st.caption("Load FAISS in session to run retrieval evaluation.")

        st.markdown("##### Screenshot checklist (manual)")
        st.markdown(
            f"""
Save PNGs under `{REPORT_SCREENSHOTS_DIR.relative_to(PROJECT_ROOT)}/`:

1. **Data Setup** — loaded files + metadata (Step 04–06)
2. **Data Setup** — chunk preview + FAISS build success (Step 06)
3. **Agentic RAG** — RAG Retriever example (Step 07)
4. **Agentic RAG** — Filter tool example (Step 07)
5. **Agentic RAG** — Elaborator example (Step 07)
6. **Agentic RAG** — guardrail blocked query (Step 08)
7. **Logs & Safety** — JSONL + event table (Steps 08 & 10)
8. **Logs & Safety** — evaluation summary after export (Step 10)
            """
        )
        paths = ev.get("paths", {})
        if paths:
            st.caption("Exported files:")
            for name, path in paths.items():
                st.write(f"- `{path}`")
