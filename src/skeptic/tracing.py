"""SQLite log of every model call and every finished run.

A trace is what makes a bad answer debuggable in an interview: you can show
the prompt, the code, and the critic check that fired, instead of a screenshot.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

from skeptic.config import get_settings

_run_id: ContextVar[str | None] = ContextVar("skeptic_run_id", default=None)
_trace_buffer: ContextVar[list[dict] | None] = ContextVar("skeptic_trace_buffer", default=None)

_CALLS_SQL = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    created_at TEXT NOT NULL,
    model TEXT,
    prompt TEXT,
    response TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    latency_ms REAL,
    cost REAL
)
"""

_RUNS_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    question TEXT,
    created_at TEXT,
    mode TEXT,
    revision_round INTEGER,
    confidence TEXT,
    final_report TEXT,
    tokens INTEGER,
    latency_ms REAL
)
"""


def current_run_id() -> str | None:
    return _run_id.get()


@contextmanager
def bind_run(run_id: str) -> Iterator[None]:
    token = _run_id.set(run_id)
    try:
        yield
    finally:
        _run_id.reset(token)


@contextmanager
def collect_traces() -> Iterator[list[dict]]:
    """Collect call records for the graph state, in addition to SQLite."""
    buffer: list[dict] = []
    token = _trace_buffer.set(buffer)
    try:
        yield buffer
    finally:
        _trace_buffer.reset(token)


def _connect(db_path: str | None = None) -> sqlite3.Connection:
    path = Path(db_path or get_settings().trace_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(_CALLS_SQL)
    conn.execute(_RUNS_SQL)
    return conn


def log_call(record: dict, db_path: str | None = None) -> None:
    stored = {
        "run_id": record.get("run_id") or current_run_id(),
        "created_at": datetime.now(UTC).isoformat(),
        "model": record.get("model", ""),
        "prompt": record.get("prompt", ""),
        "response": record.get("response", ""),
        "input_tokens": int(record.get("input_tokens") or 0),
        "output_tokens": int(record.get("output_tokens") or 0),
        "latency_ms": float(record.get("latency_ms") or 0),
        "cost": float(record.get("cost") or 0),
    }
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO llm_calls (
                run_id, created_at, model, prompt, response,
                input_tokens, output_tokens, latency_ms, cost
            ) VALUES (
                :run_id, :created_at, :model, :prompt, :response,
                :input_tokens, :output_tokens, :latency_ms, :cost
            )
            """,
            stored,
        )
    buffer = _trace_buffer.get()
    if buffer is not None:
        buffer.append(stored)


def log_run(record: dict, db_path: str | None = None) -> None:
    stored = {
        "run_id": record["run_id"],
        "question": record.get("question", ""),
        "created_at": datetime.now(UTC).isoformat(),
        "mode": record.get("mode", ""),
        "revision_round": int(record.get("revision_round") or 0),
        "confidence": record.get("confidence", ""),
        "final_report": record.get("final_report") or "",
        "tokens": int(record.get("tokens") or 0),
        "latency_ms": float(record.get("latency_ms") or 0),
    }
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                run_id, question, created_at, mode, revision_round,
                confidence, final_report, tokens, latency_ms
            ) VALUES (
                :run_id, :question, :created_at, :mode, :revision_round,
                :confidence, :final_report, :tokens, :latency_ms
            )
            """,
            stored,
        )


def current_trace() -> list[dict]:
    return list(_trace_buffer.get() or [])


def list_calls(db_path: str | None = None) -> list[dict]:
    with _connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM llm_calls ORDER BY id").fetchall()
    return [dict(row) for row in rows]
