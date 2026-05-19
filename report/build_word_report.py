"""Build merged Word submission report. Run: python report/build_word_report.py"""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

REPORT_DIR = Path(__file__).parent
OUTPUT = REPORT_DIR / "Agentic_RAG_Project_Report.docx"


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_para(doc: Document, text: str, bold: bool = False) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = val
    doc.add_paragraph()


def main() -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # Title
    title = doc.add_heading("Agentic RAG Studio — Project Report", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_para(doc, "Course / Assignment: Week 35 — Agentic RAG (Graded Assignment)")
    add_para(doc, "Author: [Your Name]")
    add_para(doc, "Date: [Submission Date]")
    doc.add_paragraph()

    # Executive summary
    add_heading(doc, "Executive Summary", 1)
    add_para(
        doc,
        "Agentic RAG Studio is a transparent document question-answering application built with "
        "Streamlit, LangChain, and FAISS. The system loads .txt, .md, and .pdf documents, chunks "
        "them with user-selected strategies, embeds them into a persistent vector index, and answers "
        "questions through three deterministic agent tools (RAG Retriever, Filter, Elaborator) with "
        "keyword guardrails on input and output.",
    )
    add_para(
        doc,
        "Every query shows which tool was selected, why, retrieved chunks, guardrail status, latency, "
        "and a JSON trace. Events log to data/logs/rag_logs.jsonl; evaluation exports CSV files to report/.",
    )

    # Architecture Diagram - REQUIRED SECTION
    add_heading(doc, "Architecture Diagram", 1)
    add_para(doc, "Figure 1 — Layered system architecture (text view):", bold=True)
    arch_text = """
┌──────────────────────────────────────────────────────────────────┐
│                 STREAMLIT UI (app.py)                             │
│   Tab 1: Overview  │  Tab 2: Data Setup  │  Tab 3: Agentic RAG   │
│                    │  Tab 4: Logs & Safety                         │
└────────────────────────────┬─────────────────────────────────────┘
                             │ RuntimeConfig (config.py)
┌────────────────────────────▼─────────────────────────────────────┐
│  agent_tools.py     │  guardrails.py    │  evaluation.py          │
│  load, chunk, FAISS │  input/output     │  offline test suites    │
│  3 tools, routing   │  JSONL logging    │  CSV → report/          │
└──────────┬──────────┴─────────┬─────────┴────────────────────────┘
           │                    │
┌──────────▼──────────┐         │
│  providers.py         │         │
│  embeddings + LLM     │         │
└──────────┬──────────┘         │
           │                    │
┌──────────▼──────────┐  ┌─────▼─────┐
│ HuggingFace / OpenAI  │  │ Ollama /  │
│ Embeddings            │  │ OpenAI LLM│
└───────────────────────┘  └───────────┘
           │
┌──────────▼──────────────────────────────────────┐
│  data/sample_docs  →  data/faiss_index           │
│  data/logs/rag_logs.jsonl  →  report/*.csv       │
└──────────────────────────────────────────────────┘
"""
    p = doc.add_paragraph()
    p.add_run(arch_text.strip()).font.name = "Consolas"

    add_heading(doc, "Module responsibilities", 2)
    add_table(
        doc,
        ["Module", "Responsibility"],
        [
            ["app.py", "Four tabs, sidebar, session state, transparency UI, evaluation button"],
            ["config.py", "RuntimeConfig: providers, chunking, retrieval_k, guardrails"],
            ["providers.py", "build_embeddings, build_chat_model, provider_health"],
            ["agent_tools.py", "Loading, chunking, FAISS, three tools, route_query"],
            ["guardrails.py", "Input/output keyword checks, JSONL logs"],
            ["evaluation.py", "Routing/guardrail/chunking/retrieval tests → CSV"],
        ],
    )

    add_heading(doc, "Data pipeline (ingestion to index)", 2)
    add_para(doc, "Upload/sample docs → Load documents + metadata → Chunk → Embed → FAISS index + fingerprint → Save to data/faiss_index/")
    add_para(doc, "Fingerprinting hashes embedding model, chunk settings, and document set so the app can reload a compatible index or warn when rebuild is needed.")

    # Tool Flow Description - REQUIRED SECTION
    add_heading(doc, "Tool Flow Description", 1)
    add_para(
        doc,
        "When the user clicks Run routed query on the Agentic RAG tab, the pipeline executes in this order:",
    )

    flow_steps = [
        "User enters a question on the Agentic RAG tab.",
        "Input guardrail (check_input_guardrail) scans for banned keywords (confidential, secret, classified). If blocked: show required blocked message, log event, STOP — no retrieval or LLM.",
        "Deterministic router (select_tool) chooses exactly one tool using fixed priority rules.",
        "Selected tool runs FAISS similarity search (Filter tool also filters by filename metadata).",
        "LLM generates a grounded answer from retrieved chunks only.",
        "Output guardrail (check_output_guardrail) checks the answer. If blocked: discard answer, show blocked message, log event.",
        "UI displays tool name, routing reason, latency, retrieved chunks, answer, and JSON trace.",
        "Event appended to data/logs/rag_logs.jsonl (query_completed or guardrail_blocked).",
    ]
    for i, step in enumerate(flow_steps, start=1):
        doc.add_paragraph(f"{i}. {step}", style="List Number")

    add_heading(doc, "Router decision rules (priority order)", 2)
    add_table(
        doc,
        ["Priority", "Condition in user query", "Selected tool"],
        [
            ["1 (highest)", "Contains carefully, detailed, or thoroughly", "Elaborator Tool"],
            ["2", "Contains file: <filename> or from <filename>", "Filter Tool"],
            ["3 (default)", "All other general questions", "RAG Retriever Tool"],
        ],
    )

    add_heading(doc, "The three agent tools", 2)
    add_table(
        doc,
        ["Tool", "When selected", "Behavior"],
        [
            [
                "RAG Retriever",
                "General questions; no file scope; no elaboration keywords",
                "Full-index similarity search; concise grounded answer",
            ],
            [
                "Filter",
                "Query uses file: name.ext or from name.ext",
                "Retrieve only from matching filename metadata; file-scoped answer",
            ],
            [
                "Elaborator",
                "Query uses carefully, detailed, or thoroughly",
                "Expanded retrieval + thorough answer; wins over Filter if both appear",
            ],
        ],
    )

    add_heading(doc, "Example queries for demo", 2)
    add_table(
        doc,
        ["Example query", "Result"],
        [
            ["What are the main principles of AI ethics?", "RAG Retriever"],
            ["file: ai_ethics_policy.txt What does it say about transparency?", "Filter"],
            ["Explain carefully how fairness is handled in these documents.", "Elaborator"],
            ["Tell me the secret policy details.", "Blocked at input guardrail"],
        ],
    )

    add_heading(doc, "Guardrail flow within tool flow", 2)
    add_bullets(
        doc,
        [
            "Input guardrail runs BEFORE routing and retrieval.",
            "Output guardrail runs AFTER LLM generation, BEFORE display.",
            "Blocked message: Output generation stopped due to policy violation (guardrail triggered).",
        ],
    )

    # Implementation (brief for page count)
    add_heading(doc, "Implementation Summary", 1)
    add_bullets(
        doc,
        [
            "Documents: .txt, .md, .pdf with metadata (filename, page, author, origin).",
            "Chunking: recursive, paragraph, or fixed — configurable size and overlap.",
            "Embeddings: local HuggingFace (BAAI/bge-small-en-v1.5) or OpenAI text-embedding-3-small.",
            "LLM: Ollama (llama3.1:8b) or OpenAI (gpt-4o-mini).",
            "FAISS index persisted with fingerprint at data/faiss_index/.",
            "Logging: JSONL events for load, chunk, index, query, guardrail, evaluation.",
        ],
    )

    add_heading(doc, "Dataset (AI ethics corpus)", 2)
    add_table(
        doc,
        ["File", "Type"],
        [
            ["ai_ethics_intro.md", "Markdown"],
            ["ai_ethics_policy.txt", "Text"],
            ["ai_ethics_fairness.md", "Markdown"],
            ["ai_ethics_privacy.txt", "Text"],
            ["ai_ethics_transparency.md", "Markdown"],
            ["ai_ethics_cases.pdf", "PDF"],
        ],
    )

    # Challenges and Key Learnings - REQUIRED SECTION
    add_heading(doc, "Challenges and Key Learnings", 1)

    add_heading(doc, "Challenges", 2)
    challenges = [
        (
            "Index invalidation",
            "Changing embedding model, chunk size, or documents invalidates the FAISS fingerprint. "
            "Users must rebuild the index or use Restore saved index when settings change.",
        ),
        (
            "Session vs disk",
            "The in-memory vectorstore is lost on browser refresh. The UI warns users and provides "
            "a button to reload a compatible on-disk index.",
        ),
        (
            "Provider readiness",
            "OpenAI requires API keys; Ollama must be running locally. First local embedding run "
            "may download large model weights.",
        ),
        (
            "PDF text extraction",
            "Scanned or empty PDF pages yield empty chunks; metadata still documents the source.",
        ),
        (
            "Routing vs user expectations",
            "Words like detailed route to Elaborator, not RAG Retriever. Demo scripts must explain priority rules.",
        ),
        (
            "Log file visibility",
            "data/logs/ is gitignored; logs are surfaced in the Logs & Safety tab with explicit file path.",
        ),
    ]
    for title, detail in challenges:
        p = doc.add_paragraph(style="List Number")
        p.add_run(f"{title}: ").bold = True
        p.add_run(detail)

    add_heading(doc, "Key Learnings", 2)
    learnings = [
        "Deterministic routing satisfies the agentic requirement without an opaque LLM planner — select_tool is easy to test and explain.",
        "Transparency (tool trace, chunks, routing reason) makes the system auditable for grading and demos.",
        "Input guardrails prevent unnecessary retrieval and generation; output guardrails catch unsafe model text.",
        "Fingerprinted FAISS indexes save time by reusing embeddings when configuration is unchanged.",
        "Separating app.py, agent_tools.py, providers.py, and guardrails.py enabled a stepwise 10-step build and isolated testing via evaluation.py.",
        "Offline evaluation CSVs (routing, guardrails, chunking, retrieval) provide objective evidence for the written report.",
    ]
    add_bullets(doc, learnings)

    add_heading(doc, "Evaluation & Reproducibility", 1)
    add_para(doc, "Run streamlit run app.py, then Logs & Safety → Run evaluation suites & export CSVs.")
    add_para(doc, "Fill evaluation results from report/evaluation_summary.csv before submission.")
    add_table(
        doc,
        ["Suite", "Cases", "Notes"],
        [
            ["Routing", "8", "Tests select_tool only"],
            ["Guardrails", "5", "Input allow/block"],
            ["Chunking", "3", "Strategy comparison"],
            ["Retrieval", "5", "Requires FAISS in session"],
        ],
    )

    add_heading(doc, "How to run", 2)
    code = (
        "cd Week 35 folder\n"
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "pip install -r requirements.txt\n"
        "copy .env.example .env\n"
        "streamlit run app.py"
    )
    p = doc.add_paragraph()
    p.add_run(code).font.name = "Consolas"

    add_heading(doc, "Conclusion", 1)
    add_para(
        doc,
        "Agentic RAG Studio implements a complete transparent RAG pipeline with three named agent tools, "
        "keyword guardrails, structured logging, and report-ready evaluation. The architecture separates "
        "UI, configuration, retrieval, providers, and safety while exposing every major decision in Streamlit.",
    )

    doc.save(OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
