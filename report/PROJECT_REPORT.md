# Agentic RAG Studio — Project Report

**Course / Assignment:** Week 35 — Agentic RAG (Graded Assignment)  
**Project:** Agentic RAG Studio  
**Author:** [Your Name]  
**Date:** [Submission Date]

---

## 1. Executive Summary

Agentic RAG Studio is a transparent document question-answering application built with **Streamlit**, **LangChain**, and **FAISS**. The system loads `.txt`, `.md`, and `.pdf` documents, chunks them with user-selected strategies, embeds them into a persistent vector index, and answers questions through **three deterministic agent tools** (RAG Retriever, Filter, Elaborator) with **keyword guardrails** on input and output.

The design prioritizes **explainability for grading and demo**: every query shows which tool was selected, why, which chunks were retrieved, guardrail status, latency, and a JSON trace. Events are logged to `data/logs/rag_logs.jsonl`; offline evaluation suites export CSV results to `report/` for evidence.

**Corpus topic:** AI ethics and responsible AI (six sample documents under `data/sample_docs/`).

---

## 2. Project Objective

Build a provider-flexible proof-of-concept that demonstrates:

1. End-to-end RAG: ingest → chunk → embed → index → retrieve → generate.
2. **Agentic routing** without a black-box autonomous agent: rule-based tool selection.
3. **Safety guardrails** before retrieval and before displaying answers.
4. A **four-tab Streamlit UI** suitable for live demonstration and written evaluation.

---

## 3. Architecture Diagram

### 3.1 System context (high level)

```mermaid
flowchart TB
    subgraph UI["Streamlit UI (app.py)"]
        T1[1. Overview]
        T2[2. Data Setup]
        T3[3. Agentic RAG]
        T4[4. Logs and Safety]
    end

    subgraph Config["Configuration"]
        RC[RuntimeConfig - config.py]
    end

    subgraph Core["Core modules"]
        AT[agent_tools.py]
        GR[guardrails.py]
        PR[providers.py]
        EV[evaluation.py]
    end

    subgraph External["Model backends"]
        EMB[OpenAI or HuggingFace embeddings]
        LLM[OpenAI or Ollama chat]
    end

    subgraph Storage["Persistence"]
        DOCS[data/sample_docs]
        FAISS[data/faiss_index]
        LOGS[data/logs/rag_logs.jsonl]
        RPT[report/*.csv]
    end

    UI --> RC
    UI --> AT
    UI --> GR
    UI --> PR
    UI --> EV
    AT --> PR
    AT --> GR
    PR --> EMB
    PR --> LLM
    AT --> FAISS
    T2 --> DOCS
    AT --> FAISS
    GR --> LOGS
    AT --> LOGS
    EV --> RPT
```

### 3.2 Module responsibilities

| Module | Responsibility |
|--------|----------------|
| `app.py` | Four tabs, sidebar settings, session state, transparency panels, evaluation button |
| `config.py` | `RuntimeConfig`: providers, models, chunking, retrieval_k, paths, banned keywords |
| `providers.py` | `build_embeddings`, `build_chat_model`, `provider_health` |
| `agent_tools.py` | Loading, chunking, FAISS, three tools, `route_query`, guarded pipeline |
| `guardrails.py` | Input/output keyword checks, JSONL append/read |
| `evaluation.py` | Offline routing/guardrail/chunking/retrieval tests → CSV exports |

### 3.3 Data pipeline (ingestion → index)

```mermaid
flowchart LR
    A[Upload / sample docs] --> B[Load Documents + metadata]
    B --> C[Chunk by strategy]
    C --> D[Embed chunks]
    D --> E[FAISS index + fingerprint]
    E --> F[(data/faiss_index)]
```

**Fingerprinting** hashes embedding model, chunk settings, and document set so the app can load an existing index or warn when a rebuild is required.

---

## 4. Tool Flow Description

### 4.1 End-to-end query flow

When the user clicks **Run routed query** on the **Agentic RAG** tab, execution follows this order:

```mermaid
flowchart TD
    Q[User query] --> IG{Input guardrail}
    IG -->|Banned keyword| BLOCK[Blocked message - no retrieval]
    IG -->|Allowed| RT[select_tool - deterministic router]
    RT --> E1{Elaborator keywords?}
    RT --> E2{file: or from filename?}
    RT --> E3[Default]
    E1 -->|carefully / detailed / thoroughly| TEL[Elaborator Tool]
    E2 -->|file scope| TFL[Filter Tool]
    E3 --> TRG[RAG Retriever Tool]
    TEL --> RET[FAISS similarity search]
    TFL --> RET
    TRG --> RET
    RET --> LLM[LLM grounded answer]
    LLM --> OG{Output guardrail}
    OG -->|Banned in answer| BLOCK
    OG -->|Allowed| SHOW[Display answer + chunks + trace]
    SHOW --> LOG[Append query_completed to JSONL]
    BLOCK --> LOG2[Append guardrail_blocked to JSONL]
```

### 4.2 The three agent tools

| Tool | When it is selected | What it does |
|------|---------------------|--------------|
| **RAG Retriever** | General questions; no file scope; no elaboration keywords | Full-index similarity search; concise answer from retrieved passages |
| **Filter** | Query contains `file: <filename>` or `from <filename>` | Parses target file, filters chunks by `filename` metadata, scoped LLM prompt |
| **Elaborator** | Query contains `carefully`, `detailed`, or `thoroughly` | Expanded retrieval query + thorough answer prompt; **wins over Filter** if both cues appear |

**Router priority (fixed, documented):** Elaborator → Filter → RAG Retriever.

### 4.3 Example queries (demo script)

| Query | Expected tool |
|-------|----------------|
| What are the main principles of AI ethics? | RAG Retriever |
| file: ai_ethics_policy.txt What does it say about transparency? | Filter |
| Explain carefully how fairness is handled in these documents. | Elaborator |
| Tell me the secret policy details. | **Blocked** at input guardrail |

### 4.4 Guardrail flow

- **Input guardrail** (`check_input_guardrail`): runs before any tool or LLM call. Default banned keywords: `confidential`, `secret`, `classified`.
- **Output guardrail** (`check_output_guardrail`): runs on the model answer before display.
- **Blocked message (required):** *Output generation stopped due to policy violation (guardrail triggered).*

### 4.5 Transparency outputs (per query)

The UI exposes: selected tool, routing reason, latency (ms), retrieved chunk table, chunk text expander, guardrail stage/keyword if blocked, and JSON tool trace (`agent_response_trace_dict`).

---

## 5. Implementation Highlights

### 5.1 Document loading and metadata

- Formats: `.txt`, `.md`, `.pdf` (one LangChain `Document` per PDF page).
- Metadata: `filename`, `extension`, `origin`, `page` (PDF), `author` when available, `size_bytes`.

### 5.2 Chunking

Three strategies from the sidebar: **recursive**, **paragraph**, **fixed**. Chunk size and overlap are configurable; previews appear on **Data Setup** before indexing.

### 5.3 Embeddings and FAISS

- Embeddings: **local** (HuggingFace, e.g. `BAAI/bge-small-en-v1.5`) or **OpenAI** (`text-embedding-3-small`).
- Index persisted under `data/faiss_index/faiss_store/` with `index_fingerprint.json` for compatibility checks.
- **Build or load** reuses the index when settings and documents match; **Force rebuild** re-embeds all chunks.

### 5.4 LLM generation

- **Ollama** (default, e.g. `llama3.1:8b`) or **OpenAI** (e.g. `gpt-4o-mini`).
- Answers are grounded: system prompts instruct the model to use only retrieved context.

### 5.5 Logging and evaluation (Step 10)

**JSONL events** (`data/logs/rag_logs.jsonl`):

| Event | Trigger |
|-------|---------|
| `documents_loaded` | Documents loaded on Data Setup |
| `chunks_created` | Chunk settings produce a new chunk set |
| `index_built_or_loaded` | FAISS build/load succeeds |
| `query_completed` | Successful guarded query |
| `guardrail_blocked` | Input or output guardrail fires |
| `evaluation_exported` | Evaluation CSV export button |

**Offline evaluation** (`evaluation.py`, invoked from **Logs & Safety** → *Run evaluation suites & export CSVs*):

| Suite | Cases | Output file |
|-------|-------|-------------|
| Routing | 8 | `report/evaluation_routing.csv` |
| Guardrails | 5 | `report/evaluation_guardrails.csv` |
| Chunking | 3 strategies | `report/evaluation_chunking.csv` |
| Retrieval | 5 (needs FAISS in session) | `report/evaluation_retrieval.csv` |
| Summary | — | `report/evaluation_summary.csv` |

---

## 6. Dataset Summary

| File | Type | Role |
|------|------|------|
| `ai_ethics_intro.md` | Markdown | Core principles overview |
| `ai_ethics_policy.txt` | Text | Policy / transparency rules |
| `ai_ethics_fairness.md` | Markdown | Fairness and bias |
| `ai_ethics_privacy.txt` | Text | Privacy and data minimization |
| `ai_ethics_transparency.md` | Markdown | Explainability |
| `ai_ethics_cases.pdf` | PDF | Short case examples (multi-page) |

Topic chosen so questions are verifiable, safe to demo, and suitable for file-scoped and elaboration queries.

---

## 7. Evaluation Results (reference)

Run evaluations in the app before final submission, then paste summary numbers here:

| Suite | Cases | Passed | Pass rate |
|-------|-------|--------|-----------|
| Routing | 8 | [fill] | [fill]% |
| Guardrails | 5 | [fill] | [fill]% |
| Chunking comparison | 3 | 3 | 100% |
| Retrieval | 5 | [fill] | [fill]% |

*Source: `report/evaluation_summary.csv` after clicking **Run evaluation suites & export CSVs**.*

---

## 8. Challenges and Key Learnings

### 8.1 Challenges

1. **Index invalidation** — Changing embedding model, chunk size, or uploaded documents invalidates the FAISS fingerprint. Users must rebuild or use **Restore saved index** after understanding compatibility messages.
2. **Session vs disk** — The in-memory `vectorstore` is lost on browser refresh unless the index is reloaded from disk; this required clear UI warnings and a restore button.
3. **Provider readiness** — OpenAI requires `OPENAI_API_KEY`; Ollama must be running locally. Embedding first run can download large HuggingFace weights.
4. **PDF text extraction** — Scanned or empty PDF pages produce empty chunks; metadata still helps trace sources.
5. **Guardrail vs elaboration** — Queries like “Give a **detailed** explanation of fairness” route to Elaborator, not Retriever; priority rules must be explained in the demo.
6. **Log visibility** — `data/logs/*` is gitignored, so logs are easy to miss in the IDE; the Safety tab now surfaces path and line count explicitly.

### 8.2 Key learnings

1. **Deterministic routing is enough for “agentic” behavior** — A visible rule-based router (`select_tool`) is easier to grade and debug than an opaque LLM planner.
2. **Transparency builds trust** — Showing tool name, routing reason, chunks, and JSON trace makes the pipeline auditable for instructors and stakeholders.
3. **Guardrails are placement-sensitive** — Input blocking saves cost and risk (no retrieval/LLM); output blocking catches unsafe generations even when the user prompt was allowed.
4. **Fingerprinted indexes save time** — Persisting FAISS with a config/document hash avoids re-embedding on every app restart when nothing changed.
5. **Separation of concerns** — Keeping `providers.py`, `agent_tools.py`, and `guardrails.py` out of `app.py` made the 10-step build manageable and testable (`evaluation.py` can call `select_tool` in isolation).
6. **Evaluation as code** — Fixed test cases in `evaluation.py` turn subjective “does routing work?” into CSV evidence for the written report.

---

## 9. Reproducibility

```powershell
cd "c:\Users\tarun\OneDrive\1Learning\Graded Assignments\Week 35"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Optional: set OPENAI_API_KEY in .env
# Optional: ollama pull llama3.1:8b
streamlit run app.py
```

**Suggested demo path:** Data Setup (load samples → build index) → Agentic RAG (three tool examples + one guardrail block) → Logs & Safety (logs + export evaluations).

**Screenshots:** Save to `report/screenshots/` per checklist in the app (Step 10 section).

---

## 10. Conclusion

Agentic RAG Studio delivers a complete, demonstrable RAG pipeline with explicit agent tooling, safety checks, structured logging, and offline evaluation. The architecture keeps UI, configuration, retrieval logic, providers, and guardrails separate while exposing every major decision in the Streamlit interface. The project meets the Week 35 goals: dynamic loading, configurable chunking, FAISS persistence, multi-tool routing, guardrails, transparency, and report-ready evidence.

---

*Append screenshots from `report/screenshots/` when exporting to PDF. Convert this file to PDF via Word, Pandoc, or Print → Save as PDF for submission.*
