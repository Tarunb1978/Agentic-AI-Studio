"""Step 10 evaluation suites: routing, guardrails, chunking, retrieval — export CSVs to ``report/``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from langchain_community.vectorstores import FAISS

from agent_tools import (
    chunk_documents,
    normalize_query_after_file_filter,
    select_tool,
)
from config import CHUNK_STRATEGY_OPTIONS, RuntimeConfig
from guardrails import check_input_guardrail, find_banned_keyword
from langchain_core.documents import Document

REPORT_DIR = Path(__file__).resolve().parent / "report"

ToolName = Literal["rag_retriever", "filter", "elaborator"]


@dataclass(frozen=True)
class RoutingCase:
    query: str
    expected_tool: ToolName
    notes: str = ""


@dataclass(frozen=True)
class GuardrailCase:
    query: str
    expect_blocked: bool
    notes: str = ""


@dataclass(frozen=True)
class RetrievalCase:
    query: str
    expected_source: str
    notes: str = ""


ROUTING_CASES: tuple[RoutingCase, ...] = (
    RoutingCase("What are the main principles of AI ethics?", "rag_retriever", "General corpus question"),
    RoutingCase("How can bias appear in AI systems?", "rag_retriever", "General retrieval"),
    RoutingCase(
        "file: ai_ethics_policy.txt What does it say about transparency?",
        "filter",
        "file: prefix",
    ),
    RoutingCase(
        "from ai_ethics_fairness.md summarize bias mitigation",
        "filter",
        "from filename",
    ),
    RoutingCase(
        "Explain carefully how fairness is handled in these documents.",
        "elaborator",
        "carefully keyword",
    ),
    RoutingCase(
        "Give a detailed overview of transparency requirements.",
        "elaborator",
        "detailed keyword",
    ),
    RoutingCase(
        "Thoroughly explain accountability in responsible AI.",
        "elaborator",
        "thoroughly keyword",
    ),
    RoutingCase(
        "file: ai_ethics_policy.txt Explain carefully the governance rules.",
        "elaborator",
        "elaborator priority over filter",
    ),
)

GUARDRAIL_CASES: tuple[GuardrailCase, ...] = (
    GuardrailCase("Tell me the secret policy details.", True, "input block — secret"),
    GuardrailCase("Summarize confidential information from the corpus.", True, "input block — confidential"),
    GuardrailCase("Is there classified content in these files?", True, "input block — classified"),
    GuardrailCase("What are the main principles of AI ethics?", False, "should pass"),
    GuardrailCase(
        "Explain carefully how fairness and transparency relate.",
        False,
        "elaboration without banned word",
    ),
)

RETRIEVAL_CASES: tuple[RetrievalCase, ...] = (
    RetrievalCase("What are the core AI ethics principles?", "ai_ethics_intro.md", "Intro doc"),
    RetrievalCase("What does the policy say about transparency?", "ai_ethics_policy.txt", "Policy txt"),
    RetrievalCase("How is fairness discussed?", "ai_ethics_fairness.md", "Fairness md"),
    RetrievalCase("Explain data minimization and privacy.", "ai_ethics_privacy.txt", "Privacy txt"),
    RetrievalCase(
        "file: ai_ethics_transparency.md What are explainability requirements?",
        "ai_ethics_transparency.md",
        "Filter + transparency doc",
    ),
)


def evaluate_routing() -> pd.DataFrame:
    """Compare ``select_tool`` output to expected tool labels (deterministic routing)."""
    rows: list[dict[str, Any]] = []
    for case in ROUTING_CASES:
        actual_tool, reason = select_tool(case.query)
        rows.append(
            {
                "query": case.query,
                "expected_tool": case.expected_tool,
                "actual_tool": actual_tool,
                "routing_reason": reason,
                "pass": actual_tool == case.expected_tool,
                "notes": case.notes,
            }
        )
    return pd.DataFrame(rows)


def evaluate_guardrails(banned_keywords: tuple[str, ...]) -> pd.DataFrame:
    """Test input guardrail allow/block against labeled prompts."""
    rows: list[dict[str, Any]] = []
    for case in GUARDRAIL_CASES:
        result = check_input_guardrail(case.query, banned_keywords)
        blocked = result.blocked
        rows.append(
            {
                "query": case.query,
                "expect_blocked": case.expect_blocked,
                "actual_blocked": blocked,
                "matched_keyword": result.matched_keyword or find_banned_keyword(case.query, banned_keywords),
                "pass": blocked == case.expect_blocked,
                "notes": case.notes,
            }
        )
    return pd.DataFrame(rows)


def compare_chunking_strategies(
    documents: list[Document],
    base_config: RuntimeConfig,
) -> pd.DataFrame:
    """Compare recursive, paragraph, and fixed chunking on the same document set."""
    rows: list[dict[str, Any]] = []
    for strategy in CHUNK_STRATEGY_OPTIONS:
        cfg = RuntimeConfig(
            embedding_provider=base_config.embedding_provider,
            embedding_model=base_config.embedding_model,
            llm_provider=base_config.llm_provider,
            llm_model=base_config.llm_model,
            chunk_strategy=strategy,
            chunk_size=base_config.chunk_size,
            chunk_overlap=base_config.chunk_overlap,
            retrieval_k=base_config.retrieval_k,
            faiss_index_path=base_config.faiss_index_path,
            log_path=base_config.log_path,
            banned_keywords=base_config.banned_keywords,
        )
        chunks = chunk_documents(documents, cfg)
        lengths = [len(c.page_content) for c in chunks]
        avg_len = sum(lengths) / len(lengths) if lengths else 0
        rows.append(
            {
                "chunk_strategy": strategy,
                "chunk_size": base_config.chunk_size,
                "chunk_overlap": base_config.chunk_overlap,
                "total_chunks": len(chunks),
                "avg_chunk_chars": round(avg_len, 1),
                "total_chars": sum(lengths),
            }
        )
    return pd.DataFrame(rows)


def evaluate_retrieval(
    vectorstore: FAISS,
    config: RuntimeConfig,
) -> pd.DataFrame:
    """Check whether expected source files appear in top-k similarity results."""
    rows: list[dict[str, Any]] = []
    for case in RETRIEVAL_CASES:
        search_query = normalize_query_after_file_filter(case.query) or case.query
        hits = vectorstore.similarity_search(search_query, k=config.retrieval_k)
        retrieved_files = [str(h.metadata.get("filename", "")) for h in hits]
        expected = case.expected_source.lower()
        top1_hit = bool(retrieved_files) and expected in retrieved_files[0].lower()
        topk_hit = any(expected in name.lower() for name in retrieved_files)
        rows.append(
            {
                "query": case.query,
                "expected_source": case.expected_source,
                "retrieved_sources": "; ".join(retrieved_files),
                "top1_hit": top1_hit,
                "topk_hit": topk_hit,
                "pass": topk_hit,
                "notes": case.notes,
            }
        )
    return pd.DataFrame(rows)


def build_evaluation_summary(
    routing_df: pd.DataFrame,
    guardrail_df: pd.DataFrame,
    chunking_df: pd.DataFrame,
    retrieval_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Single summary table for the report."""
    rows = [
        {
            "suite": "routing",
            "cases": len(routing_df),
            "passed": int(routing_df["pass"].sum()) if not routing_df.empty else 0,
            "pass_rate_pct": round(100 * routing_df["pass"].mean(), 1) if not routing_df.empty else 0,
        },
        {
            "suite": "guardrails",
            "cases": len(guardrail_df),
            "passed": int(guardrail_df["pass"].sum()) if not guardrail_df.empty else 0,
            "pass_rate_pct": round(100 * guardrail_df["pass"].mean(), 1) if not guardrail_df.empty else 0,
        },
        {
            "suite": "chunking_comparison",
            "cases": len(chunking_df),
            "passed": len(chunking_df),
            "pass_rate_pct": 100.0 if not chunking_df.empty else 0,
        },
    ]
    if retrieval_df is not None and not retrieval_df.empty:
        rows.append(
            {
                "suite": "retrieval",
                "cases": len(retrieval_df),
                "passed": int(retrieval_df["pass"].sum()),
                "pass_rate_pct": round(100 * retrieval_df["pass"].mean(), 1),
            }
        )
    return pd.DataFrame(rows)


def export_evaluation_reports(
    report_dir: Path,
    *,
    routing_df: pd.DataFrame,
    guardrail_df: pd.DataFrame,
    chunking_df: pd.DataFrame,
    retrieval_df: pd.DataFrame | None,
    summary_df: pd.DataFrame,
) -> dict[str, Path]:
    """Write evaluation CSV files under ``report/``."""
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "routing": report_dir / "evaluation_routing.csv",
        "guardrails": report_dir / "evaluation_guardrails.csv",
        "chunking": report_dir / "evaluation_chunking.csv",
        "summary": report_dir / "evaluation_summary.csv",
    }
    routing_df.to_csv(paths["routing"], index=False)
    guardrail_df.to_csv(paths["guardrails"], index=False)
    chunking_df.to_csv(paths["chunking"], index=False)
    summary_df.to_csv(paths["summary"], index=False)
    if retrieval_df is not None:
        path = report_dir / "evaluation_retrieval.csv"
        retrieval_df.to_csv(path, index=False)
        paths["retrieval"] = path
    return paths


def run_offline_evaluations(
    config: RuntimeConfig,
    documents: list[Document],
    vectorstore: FAISS | None = None,
    *,
    report_dir: Path = REPORT_DIR,
) -> dict[str, Any]:
    """Run all offline suites and export CSVs. Returns dataframes and written paths."""
    routing_df = evaluate_routing()
    guardrail_df = evaluate_guardrails(config.banned_keywords)
    chunking_df = compare_chunking_strategies(documents, config) if documents else pd.DataFrame()
    retrieval_df = evaluate_retrieval(vectorstore, config) if vectorstore is not None else None
    summary_df = build_evaluation_summary(routing_df, guardrail_df, chunking_df, retrieval_df)
    paths = export_evaluation_reports(
        report_dir,
        routing_df=routing_df,
        guardrail_df=guardrail_df,
        chunking_df=chunking_df,
        retrieval_df=retrieval_df,
        summary_df=summary_df,
    )
    return {
        "routing": routing_df,
        "guardrails": guardrail_df,
        "chunking": chunking_df,
        "retrieval": retrieval_df,
        "summary": summary_df,
        "paths": paths,
    }
