# Agentic RAG Studio

Agentic RAG Studio is a transparent document QA application. The final app will load documents, chunk them, embed and index them in FAISS, route questions through three tools, apply keyword guardrails, and show the full workflow in Streamlit.

## Current Build Status

Current scope:

1. Project folders are created.
2. Dependencies are listed in `requirements.txt`.
3. Environment variables are documented in `.env.example`.
4. A minimal Streamlit app shell is available in `app.py`.
5. Sample text, markdown, and PDF documents are available under `data/sample_docs/`.
6. Runtime settings are centralized in `config.py` and shown in the Streamlit sidebar.
7. Model backends are created in `providers.py` (`build_embeddings`, `build_chat_model`) with sidebar **Provider status** checks.
8. Document ingestion lives in `agent_tools.py` (`load_documents_from_directory`, `load_documents_from_upload`) and is wired on the **Data Setup** tab with metadata previews.
9. Configurable chunking (`chunk_documents`, `summarize_chunks`) uses recursive, paragraph, or fixed strategies from the sidebar and previews chunks on **Data Setup**.
10. FAISS indexing (`build_or_load_vectorstore`, `index_status`, fingerprint checks) embeds chunks with the selected provider and persists under `data/faiss_index/`.
11. Agent tools and routing (Step 07) — see [app.py wiring](#apppy-wiring) and [agent_tools.py reference](#agent_toolspy-reference).
12. Keyword guardrails (`guardrails.py`) — input/output checks in `route_query`; **Logs & Safety** tab and `data/logs/rag_logs.jsonl`.
13. Streamlit UI & transparency panels (Step 09) — four demo tabs, session status bar, tool-trace JSON, Plotly latency chart, **Restore saved index**.
14. Logging, evaluation & report evidence (Step 10) — pipeline JSONL events, `evaluation.py`, CSV exports under `report/`, screenshot checklist in app.

**All 10 stepwise build steps are implemented.** Remaining manual work: capture screenshots, 3–4 page PDF report, 5–7 min demo video.

## app.py wiring

`app.py` is the Streamlit front end. It does **not** implement RAG logic directly; it collects UI input, builds `RuntimeConfig`, calls `agent_tools` / `providers`, and renders results. Every widget interaction reruns the script top to bottom.

### Imports and paths

| Source | Symbols used in `app.py` |
|--------|---------------------------|
| `agent_tools` | loading, chunking, FAISS, routing, summary helpers (see [reference](#agent_toolspy-reference)) |
| `config` | `RuntimeConfig`, provider/chunk option tuples, default model names |
| `providers` | `build_embeddings`, `build_chat_model`, `provider_health` |

Fixed paths (relative to project root):

| Constant | Path | Purpose |
|----------|------|---------|
| `SAMPLE_DOCS_DIR` | `data/sample_docs/` | Default corpus for Data Setup checkbox |
| `FAISS_INDEX_DIR` | `data/faiss_index/` | Persisted vector index + fingerprint JSON |
| `LOGS_DIR` | `data/logs/` | Reserved for Step 10 JSONL logs |

### Sidebar (runs on every rerun)

1. **Build status** — step label and pointer to `agent_tools.py` / upcoming guardrails.
2. **Runtime configuration** — selectboxes and sliders write a single frozen `RuntimeConfig` instance used by all tabs in that rerun.
3. **Active config** expander — `runtime_config.to_log_dict()` for debugging.
4. **Provider status** — `provider_health(runtime_config)` checks OpenAI key or Ollama reachability; gates embedding build (OpenAI) and routed queries (LLM).
5. **Project paths** — displays the three directory constants above.

Changing any sidebar control recreates `runtime_config`; chunk previews and fingerprint checks on Data Setup reflect the new values on the next rerun.

### Session state keys

| Key | Written where | Read where | Purpose |
|-----|---------------|------------|---------|
| `document_chunks` | Data Setup, after `chunk_documents` | (reserved; not read elsewhere yet) | Keeps latest chunk list for future reload/logging |
| `vectorstore` | Data Setup, after successful `build_or_load_vectorstore` | Workflow Preview | In-memory FAISS handle for query routing |
| `workflow_query` | Workflow Preview text area | Workflow Preview default value | Persists the user's question across reruns |
| `last_agent_response` | Workflow Preview, after `route_query` | Workflow Preview fallback display | Shows previous answer when the run button was not clicked |

**Important:** `vectorstore` is only set when you click **Build or load FAISS index** (or **Force rebuild**) in the current browser session. Reloading the browser or opening a new session requires rebuilding or loading the index again on Data Setup.

### Tab 1 — Overview

- Describes the finished POC goals.
- Renders `runtime_config.to_log_dict()` and a short summary of the three agent tools.
- **No** calls to `agent_tools` beyond what the sidebar already built; read-only context for evaluators.

### Tab 2 — Data Setup (ingestion → index)

Execution order when documents are present:

```text
include_samples checkbox / file_uploader
  → load_documents_from_directory(SAMPLE_DOCS_DIR)   [if samples enabled]
  → load_documents_from_upload(each upload)
  → merge into loaded_documents
  → summarize_loaded_documents → st.dataframe
  → chunk_documents(loaded_documents, runtime_config)
  → st.session_state["document_chunks"] = document_chunks
  → summarize_chunks → st.dataframe
  → index_status(runtime_config, document_chunks, FAISS_INDEX_DIR) → banners + JSON expander
  → [user clicks Build or Force rebuild]
       → build_embeddings(runtime_config)          # providers.py
       → build_or_load_vectorstore(...)            # agent_tools.py
       → st.session_state["vectorstore"] on success
       → optional: vectorstore.similarity_search in "Quick similarity check" expander
```

| UI control | Wired function / behavior |
|------------|---------------------------|
| Include sample docs | `load_documents_from_directory` |
| Upload files | `load_documents_from_upload` per file |
| Document table | `summarize_loaded_documents` |
| Chunk table / previews | `chunk_documents`, `summarize_chunks` |
| Index compatibility banner | `index_status` |
| **Build or load FAISS index** | `build_embeddings` + `build_or_load_vectorstore(force_rebuild=False)` |
| **Force rebuild index** | same with `force_rebuild=True` |
| Test query (expander) | direct `vectorstore.similarity_search` (bypasses agent tools) |

Errors from loading are collected in `load_errors` and shown with `st.error`. OpenAI embedding build is blocked when `provider_health` reports embeddings not ready.

### Tab 3 — Agentic RAG (query + transparency trace)

```text
st.session_state["vectorstore"]  (required)
  → user text_area → st.session_state["workflow_query"]
  → select_tool(query) on each rerun with non-empty text → router preview (st.info)
  → [Run routed query]
       → build_chat_model(runtime_config)
       → route_query(query, runtime_config, vectorstore, llm)
       → st.session_state["last_agent_response"]
       → display AgentResponse + summarize_retrieved_chunks dataframe
```

| UI element | Wired function / behavior |
|------------|---------------------------|
| Missing index warning | checks `vectorstore is None` |
| Example query columns | static help text only |
| Your question | persisted in `workflow_query` |
| Router preview | `select_tool` (does not call the LLM) |
| **Run routed query** | disabled if no `vectorstore`; requires `health["llm"]["ready"]` |
| Tool / reason / latency | fields on `AgentResponse` |
| Answer | `agent_response.answer` |
| Retrieved chunks table | `summarize_retrieved_chunks` |
| Chunk text expander | iterates `agent_response.retrieved_chunks` |
| Previous run caption | reads `last_agent_response` when button not pressed |

### Tab 4 — Logs & Safety

Placeholder for Step 08+ (guardrails, JSONL logs, routing history). No `agent_tools` calls yet.

### Query routing rules (demo / grading)

Used inside `agent_tools.select_tool` (previewed in Workflow Preview):

1. **Elaborator** — `carefully`, `detailed`, or `thoroughly` in the query.
2. **Filter** — `file: <filename>` or `from <filename>`.
3. **RAG Retriever** — default.

| Tool | Example query |
|------|----------------|
| RAG Retriever | `What are the main principles of AI ethics?` |
| Filter | `file: ai_ethics_policy.txt What does it say about transparency?` |
| Elaborator | `Explain carefully how fairness is handled in these documents.` |

### Prerequisites

- **Data Setup:** documents loaded; **Build or load FAISS index** succeeded; embedding provider ready.
- **Workflow Preview:** `vectorstore` in session; LLM ready in **Provider status**.

---

## agent_tools.py reference

One-line purpose for each public symbol and internal helper. Underscore names are module-private but listed for navigation.

### Types and constants

| Symbol | One-liner |
|--------|-----------|
| `VectorStoreResult` | Result object from FAISS build/load (store handle, fingerprint, messages). |
| `AgentResponse` | Result object from routing/tools (tool, answer, chunks, latency). |
| `ToolName` | Literal union: `rag_retriever` \| `filter` \| `elaborator`. |
| `SUPPORTED_EXTENSIONS` | Allowed file types: `.txt`, `.md`, `.pdf`. |
| `ELABORATION_KEYWORDS` | Router triggers: carefully, detailed, thoroughly. |

### Document loading

| Function | One-liner |
|----------|-----------|
| `load_documents_from_directory` | Load all supported files from a folder. |
| `load_documents_from_upload` | Load one uploaded file from bytes. |
| `load_documents_path` | Load one on-disk file by extension. |
| `load_text_path` / `load_text_bytes` | Read `.txt` / `.md` into a single `Document`. |
| `load_pdf_path` / `load_pdf_bytes` | Read PDF into one `Document` per page. |
| `summarize_loaded_documents` | Build Data Setup table rows from raw documents. |

### Chunking

| Function | One-liner |
|----------|-----------|
| `chunk_documents` | Split documents using sidebar chunk settings. |
| `summarize_chunks` | Build Data Setup chunk preview table rows. |

### FAISS index

| Function | One-liner |
|----------|-----------|
| `compute_index_fingerprint` | Hash settings + document set for invalidation. |
| `read_saved_fingerprint` / `write_saved_fingerprint` | Read/write `index_fingerprint.json`. |
| `is_index_compatible` | True if on-disk index matches current config and chunks. |
| `index_status` | Dict for UI banners (compatible, needs rebuild, missing). |
| `build_or_load_vectorstore` | Embed chunks, save or load FAISS under `data/faiss_index/`. |

### Agent tools and routing (Step 07)

| Function | One-liner |
|----------|-----------|
| `select_tool` | Deterministic router: returns tool name + human-readable reason. |
| `route_query` | Entry point: run one tool and return `AgentResponse`. |
| `rag_retriever_tool` | Full-index retrieval + concise grounded answer. |
| `filter_tool` | File-scoped retrieval via `file:` / `from` + scoped answer. |
| `elaborator_tool` | Depth-oriented retrieval + thorough answer. |
| `extract_file_filter` | Parse target filename from query string. |
| `normalize_query_after_file_filter` | Remove file-scope tokens before search. |
| `summarize_retrieved_chunks` | Build Workflow Preview table rows from hits. |

### Guardrails (Step 08) — `guardrails.py`

| Function | One-liner |
|----------|-----------|
| `parse_banned_keywords` | Parse sidebar comma-separated keyword text. |
| `normalize_text_for_guardrail` | Lowercase and strip punctuation for matching. |
| `find_banned_keyword` | Return first matching banned token or `None`. |
| `check_input_guardrail` | Block user query before routing/retrieval. |
| `check_output_guardrail` | Block model answer before display. |
| `append_rag_log` / `read_rag_logs` | Append/read JSONL safety and query events. |
| `route_query` (in `agent_tools.py`) | Runs input guard → tool → output guard → logging. |

### Internal helpers (not imported by `app.py`)

| Function | One-liner |
|----------|-----------|
| `_pdf_author` | Extract PDF author/creator metadata. |
| `_metadata_from_bytes` / `_metadata_from_path` | Base metadata dict for uploads vs disk. |
| `_build_text_splitter` | Pick LangChain splitter from `RuntimeConfig`. |
| `_faiss_store_dir` / `_fingerprint_path` | Paths under index directory. |
| `_document_set_signature` | Short hash of chunk filenames/pages/sizes. |
| `_faiss_index_exists` | Check for `index.faiss` and `index.pkl`. |
| `_filename_matches` | Case-insensitive filename filter for Filter tool. |
| `_retrieve_similar` | FAISS search with optional metadata filter. |
| `_format_context` | Join chunks into LLM context block. |
| `_invoke_llm_answer` | Tool-specific system prompt + LLM invoke. |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

## Planned Structure

```text
.
├── app.py
├── agent_tools.py  # loading, chunking, FAISS, agent tools, routing
├── config.py
├── providers.py
├── guardrails.py
├── requirements.txt
├── data/
│   ├── sample_docs/
│   ├── faiss_index/
│   └── logs/
├── report/
│   └── screenshots/
└── artifacts/
```

## Stepwise Build

The detailed gated build plan is saved at:

`c:\Users\tarun\.cursor\plans\stepwise_rag_build_fda6d10e.plan.md`
