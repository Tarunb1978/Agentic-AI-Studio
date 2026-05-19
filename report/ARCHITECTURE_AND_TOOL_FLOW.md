# Architecture Diagram & Tool Flow (Submission Appendix)

Standalone reference for diagrams and tool flow. Main narrative is in `PROJECT_REPORT.md`.

---

## Architecture Diagram

### Layered view

```
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT UI (app.py)                        │
│  Overview │ Data Setup │ Agentic RAG │ Logs & Safety            │
└────────────────────────────┬────────────────────────────────────┘
                             │ RuntimeConfig
┌────────────────────────────▼────────────────────────────────────┐
│  agent_tools.py          │  guardrails.py    │  evaluation.py   │
│  load, chunk, FAISS      │  input/output   │  offline tests   │
│  3 tools, route_query    │  JSONL logs     │  CSV → report/   │
└────────────┬─────────────┴────────┬────────┴──────────────────┘
             │                      │
┌────────────▼────────────┐         │
│  providers.py           │         │
│  embeddings + LLM       │         │
└────────────┬────────────┘         │
             │                      │
┌────────────▼────────────┐  ┌──────▼──────┐
│ OpenAI / HuggingFace    │  │ Ollama /    │
│ Embeddings              │  │ OpenAI LLM  │
└─────────────────────────┘  └─────────────┘
             │
┌────────────▼────────────────────────────┐
│  data/sample_docs  →  data/faiss_index    │
│  data/logs/rag_logs.jsonl                 │
└───────────────────────────────────────────┘
```

### Mermaid — full query architecture

```mermaid
flowchart TB
    subgraph Client
        U[User]
    end

    subgraph Streamlit["app.py"]
        SB[Sidebar RuntimeConfig]
        DS[Data Setup Tab]
        RAG[Agentic RAG Tab]
        SAFE[Logs and Safety Tab]
    end

    subgraph Logic
        RQ[route_query]
        ST[select_tool]
        IG[check_input_guardrail]
        OG[check_output_guardrail]
    end

    subgraph Tools
        TR[rag_retriever_tool]
        TF[filter_tool]
        TE[elaborator_tool]
    end

    subgraph Store
        VS[(FAISS vectorstore)]
        JL[(rag_logs.jsonl)]
    end

    U --> RAG
    RAG --> RQ
    SB --> RQ
    RQ --> IG
    IG --> ST
    ST --> TR
    ST --> TF
    ST --> TE
    TR --> VS
    TF --> VS
    TE --> VS
    TR --> OG
    TF --> OG
    TE --> OG
    RQ --> JL
    DS --> VS
```

---

## Tool Flow Description

### Step-by-step (numbered)

1. **Configure** — User sets embedding/LLM provider, chunking, retrieval_k, banned keywords in sidebar → `RuntimeConfig`.
2. **Ingest** — Sample folder and/or uploads → `load_documents_*` → metadata table on Data Setup.
3. **Chunk** — `chunk_documents` with selected strategy → preview table.
4. **Index** — `build_or_load_vectorstore` → embeddings + FAISS save/load → `st.session_state["vectorstore"]`.
5. **Ask** — User enters query on Agentic RAG tab; UI shows router preview via `select_tool` (no LLM yet).
6. **Guard input** — `check_input_guardrail`; if blocked → standard message, log `guardrail_blocked`, stop.
7. **Route** — `select_tool` chooses one of three tools (priority: Elaborator > Filter > Retriever).
8. **Retrieve** — `_retrieve_similar` on FAISS (optional filename filter for Filter tool).
9. **Generate** — `_invoke_llm_answer` with tool-specific system prompt.
10. **Guard output** — `check_output_guardrail`; if blocked → replace answer, log, stop.
11. **Display** — Tool trace, chunks, answer; log `query_completed` with latency and source IDs.

### Decision table (router)

| Condition in query | Selected tool |
|--------------------|---------------|
| Contains `carefully`, `detailed`, or `thoroughly` | **Elaborator** |
| Else contains `file:` or `from <filename>` | **Filter** |
| Else | **RAG Retriever** |

### Per-tool behavior

**RAG Retriever**

- Input: plain question.
- Retrieval: top-k over full index.
- Answer style: concise, grounded.

**Filter**

- Input: `file: ai_ethics_policy.txt ...` or `from ai_ethics_fairness.md ...`
- Retrieval: similarity search, keep chunks whose metadata `filename` matches.
- Answer style: scoped to that file only.

**Elaborator**

- Input: depth cues (`carefully` / `detailed` / `thoroughly`).
- Retrieval: expanded query string, slightly higher k.
- Answer style: thorough, structured, still grounded.

---

## File map (code reference)

| File | Lines of responsibility |
|------|-------------------------|
| `app.py` | UI only; calls `route_query`, `run_offline_evaluations` |
| `agent_tools.py` | `route_query`, tools, FAISS, loading |
| `guardrails.py` | `check_input_guardrail`, `append_rag_log` |
| `evaluation.py` | `ROUTING_CASES`, `run_offline_evaluations` |
| `config.py` | `RuntimeConfig`, defaults |
| `providers.py` | Model factories |
