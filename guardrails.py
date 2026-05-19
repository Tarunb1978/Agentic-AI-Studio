"""Keyword guardrails for user prompts and model responses (Step 08)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from config import DEFAULT_BANNED_KEYWORDS

PROJECT_ROOT = Path(__file__).resolve().parent

GuardrailStage = Literal["input", "output"]

# Required blocked message from the assignment blueprint (shown verbatim in the UI).
GUARDRAIL_BLOCKED_MESSAGE = (
    "Output generation stopped due to policy violation (guardrail triggered)."
)


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of an input or output keyword check.

    Consumed by ``route_query`` and the Logs & Safety tab in ``app.py``.
    """

    allowed: bool
    stage: GuardrailStage
    matched_keyword: str | None = None
    message: str = ""

    @property
    def blocked(self) -> bool:
        return not self.allowed


def parse_banned_keywords(text: str) -> tuple[str, ...]:
    """Parse comma- or newline-separated keywords from the sidebar into a normalized tuple."""
    parts = [part.strip().lower() for part in re.split(r"[,;\n]+", text) if part.strip()]
    return tuple(parts) if parts else DEFAULT_BANNED_KEYWORDS


def normalize_text_for_guardrail(text: str) -> str:
    """Lowercase and replace punctuation with spaces so keyword checks are consistent."""
    lowered = text.lower()
    return re.sub(r"[^a-z0-9]+", " ", lowered).strip()


def find_banned_keyword(text: str, banned_keywords: tuple[str, ...]) -> str | None:
    """Return the first banned keyword found in ``text``, or ``None`` if allowed.

    Matches whole words (``\\bkeyword\\b``) on normalized text, then falls back to
    substring match so obvious policy phrases are still caught.
    """
    if not text.strip() or not banned_keywords:
        return None
    normalized = normalize_text_for_guardrail(text)
    for keyword in banned_keywords:
        token = keyword.strip().lower()
        if not token:
            continue
        if re.search(rf"\b{re.escape(token)}\b", normalized):
            return token
        if token in normalized.replace(" ", ""):
            return token
        if token in normalized:
            return token
    return None


def check_input_guardrail(user_prompt: str, banned_keywords: tuple[str, ...]) -> GuardrailResult:
    """Block unsafe user queries before routing, retrieval, or LLM calls.

    Example blocked query: ``Tell me the secret policy details.``
    """
    matched = find_banned_keyword(user_prompt, banned_keywords)
    if matched:
        return GuardrailResult(
            allowed=False,
            stage="input",
            matched_keyword=matched,
            message=GUARDRAIL_BLOCKED_MESSAGE,
        )
    return GuardrailResult(allowed=True, stage="input")


def check_output_guardrail(model_response: str, banned_keywords: tuple[str, ...]) -> GuardrailResult:
    """Block unsafe model text after generation and before it is shown in the UI."""
    matched = find_banned_keyword(model_response, banned_keywords)
    if matched:
        return GuardrailResult(
            allowed=False,
            stage="output",
            matched_keyword=matched,
            message=GUARDRAIL_BLOCKED_MESSAGE,
        )
    return GuardrailResult(allowed=True, stage="output")


def resolve_log_path(log_path: Path) -> Path:
    """Resolve relative log paths against the project root (same folder as this file)."""
    return log_path if log_path.is_absolute() else PROJECT_ROOT / log_path


def append_rag_log(log_path: Path, record: dict[str, Any]) -> Path:
    """Append one JSON object as a line to ``rag_logs.jsonl``; return the resolved path."""
    resolved = resolve_log_path(log_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = {**record, "timestamp": datetime.now(timezone.utc).isoformat()}
    with resolved.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return resolved


def log_pipeline_event(log_path: Path, event: str, **fields: Any) -> Path:
    """Log non-query pipeline events (Step 10): load, chunk, index build, evaluation export."""
    return append_rag_log(log_path, {"event": event, **fields})


def read_rag_logs(log_path: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    """Read the most recent JSONL log entries (newest last in the returned list)."""
    resolved = resolve_log_path(log_path)
    if not resolved.is_file():
        return []
    lines = resolved.read_text(encoding="utf-8").splitlines()
    records: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records
