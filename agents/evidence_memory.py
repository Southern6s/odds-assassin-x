"""Append-only, source-verifiable memory for the local research agent.

Evidence records are stored in a local SQLite database under artifacts/. Each
record is tied to an exact source path, line range, excerpt, and SHA-256 of the
whole source file. Retrieval rechecks the current file hash and labels changed
or missing sources as stale rather than presenting old evidence as current.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import sqlite3
from pathlib import Path
from typing import Any

from agents.reasoning_runtime import _safe_project_path

MAX_CLAIM = 1_000
MAX_EXCERPT = 2_000
MAX_RESULTS = 20


def _database_path(root: Path) -> Path:
    base = root.resolve()
    artifacts = base / "artifacts"
    memory = artifacts / "agent-memory"
    for component in (artifacts, memory):
        if component.is_symlink():
            raise ValueError("memory directory must not contain symlinks")
    memory.mkdir(parents=True, exist_ok=True)
    resolved = memory.resolve()
    if base not in resolved.parents:
        raise ValueError("memory directory resolves outside the project")
    db = resolved / "evidence.sqlite3"
    if db.is_symlink():
        raise ValueError("memory database must not be a symlink")
    return db


def _connect(root: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(_database_path(root), timeout=10)
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS evidence (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                claim TEXT NOT NULL,
                source_path TEXT NOT NULL,
                line_start INTEGER NOT NULL,
                line_end INTEGER NOT NULL,
                excerpt TEXT NOT NULL,
                source_sha256 TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS evidence_source_idx
            ON evidence(source_path, id)
        """)
    except Exception:
        connection.close()
        raise
    return connection


def record_evidence(root: Path, claim: str, source_path: str,
                    line_start: int, line_end: int, excerpt: str) -> str:
    """Persist a claim only when its quoted excerpt matches the cited source."""
    if not isinstance(claim, str) or not claim.strip() or len(claim) > MAX_CLAIM:
        raise ValueError("claim must contain 1–1000 characters")
    if not isinstance(excerpt, str) or not excerpt.strip() or len(excerpt) > MAX_EXCERPT:
        raise ValueError("excerpt must contain 1–2000 characters")
    if (isinstance(line_start, bool) or isinstance(line_end, bool)
            or not isinstance(line_start, int) or not isinstance(line_end, int)
            or line_start < 1 or line_end < line_start):
        raise ValueError("line range must be valid positive 1-based integers")
    path = _safe_project_path(root, source_path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if line_end > len(lines):
        raise ValueError("line range extends beyond the source file")
    selected = "\n".join(lines[line_start - 1:line_end])
    if excerpt.strip() not in selected:
        raise ValueError("excerpt does not exactly occur within the cited line range")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with closing(_connect(root)) as connection:
        with connection:
            cursor = connection.execute(
                """INSERT INTO evidence
                   (claim, source_path, line_start, line_end, excerpt, source_sha256)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (claim.strip(), source_path, line_start, line_end, excerpt.strip(), digest),
            )
            record_id = cursor.lastrowid
    return f"Recorded evidence #{record_id}: {source_path}:{line_start}-{line_end} (SHA-256 {digest})"


def search_evidence(root: Path, query: str) -> str:
    """Retrieve matching evidence and revalidate source hashes before returning it."""
    if not isinstance(query, str) or not query.strip() or len(query) > 300:
        raise ValueError("query must contain 1–300 characters")
    needle = query.strip().lower()
    with closing(_connect(root)) as connection:
        rows = connection.execute(
            """SELECT id, created_at, claim, source_path, line_start, line_end,
                      excerpt, source_sha256
               FROM evidence ORDER BY id DESC LIMIT 500"""
        ).fetchall()
    matches = [
        row for row in rows
        if needle in row[2].lower() or needle in row[6].lower()
        or needle in row[3].lower()
    ][:MAX_RESULTS]
    if not matches:
        return "No matching evidence records."
    output: list[str] = []
    for record_id, created_at, claim, source_path, start, end, excerpt, digest in matches:
        status = "CURRENT"
        try:
            path = _safe_project_path(root, source_path)
            current_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if current_digest != digest:
                status = "STALE_SOURCE_CHANGED"
        except (OSError, ValueError):
            status = "STALE_SOURCE_UNAVAILABLE"
        output.append(
            f"#{record_id} [{status}] recorded={created_at} "
            f"source={source_path}:{start}-{end}\n"
            f"Claim: {claim}\nExcerpt: {excerpt}"
        )
    return "\n\n".join(output)
