"""Independent, deterministic audit of claims against cited source evidence.

This verifier checks provenance and freshness, not semantic entailment. A
CURRENT_SOURCE_MATCH verdict means the cited excerpt still exists in the exact
source lines and the source hash is unchanged; it does not prove the claim's
interpretation is correct.
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

from agents.reasoning_runtime import _safe_project_path

MAX_CLAIMS = 20
MAX_EVIDENCE_IDS = 20
MAX_CLAIM_TEXT = 1_000


def audit_claims(root: Path, claims: list[dict[str, Any]]) -> str:
    """Audit up to 20 claims; every claim must provide explicit evidence IDs."""
    if not isinstance(claims, list) or not 1 <= len(claims) <= MAX_CLAIMS:
        raise ValueError(f"claims must contain 1–{MAX_CLAIMS} items")

    normalized: list[tuple[str, list[int]]] = []
    for item in claims:
        if not isinstance(item, dict) or set(item) != {"claim", "evidence_ids"}:
            raise ValueError("each claim needs exactly claim and evidence_ids")
        claim, ids = item["claim"], item["evidence_ids"]
        if not isinstance(claim, str) or not claim.strip() or len(claim) > MAX_CLAIM_TEXT:
            raise ValueError("claim must contain 1–1000 characters")
        if (not isinstance(ids, list) or not 1 <= len(ids) <= MAX_EVIDENCE_IDS
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 1
                       for value in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("evidence_ids must contain 1–20 unique positive integers")
        normalized.append((claim.strip(), ids))

    base = root.resolve()
    artifacts_dir = base / "artifacts"
    memory_dir = artifacts_dir / "agent-memory"
    if artifacts_dir.is_symlink() or memory_dir.is_symlink():
        raise ValueError("evidence storage directories must not be symlinks")
    resolved_memory = memory_dir.resolve()
    if base not in resolved_memory.parents:
        raise ValueError("evidence storage resolves outside the project")
    db_path = resolved_memory / "evidence.sqlite3"
    if db_path.is_symlink():
        raise ValueError("evidence database must not be a symlink")
    if not db_path.is_file():
        return "\n".join(f"[UNVERIFIED] {claim}: evidence database unavailable"
                           for claim, _ in normalized)

    requested = sorted({evidence_id for _, ids in normalized for evidence_id in ids})
    placeholders = ",".join("?" for _ in requested)
    with sqlite3.connect(db_path, timeout=10) as db:
        rows = db.execute(
            f"""SELECT id, source_path, line_start, line_end, excerpt, source_sha256
                FROM evidence WHERE id IN ({placeholders})""",
            requested,
        ).fetchall()
    records = {row[0]: row[1:] for row in rows}

    report: list[str] = []
    for claim, ids in normalized:
        statuses: list[str] = []
        details: list[str] = []
        for evidence_id in ids:
            record = records.get(evidence_id)
            if record is None:
                statuses.append("MISSING")
                details.append(f"#{evidence_id}=missing")
                continue
            source_path, start, end, excerpt, recorded_hash = record
            try:
                path = _safe_project_path(root, source_path)
                raw = path.read_bytes()
                current_hash = hashlib.sha256(raw).hexdigest()
                lines = raw.decode("utf-8", errors="replace").splitlines()
                selected = "\n".join(lines[start - 1:end]) if start >= 1 and end >= start else ""
                if current_hash != recorded_hash:
                    status = "STALE_SOURCE_CHANGED"
                elif excerpt not in selected:
                    status = "SOURCE_EXCERPT_MISMATCH"
                else:
                    status = "CURRENT_SOURCE_MATCH"
            except (OSError, ValueError):
                status = "STALE_SOURCE_UNAVAILABLE"
            statuses.append(status)
            details.append(f"#{evidence_id}={status} ({source_path}:{start}-{end})")

        if all(status == "CURRENT_SOURCE_MATCH" for status in statuses):
            verdict = "EVIDENCE_CURRENT"
        elif any(status.startswith("STALE_") or status == "SOURCE_EXCERPT_MISMATCH"
                 for status in statuses):
            verdict = "EVIDENCE_STALE_OR_INVALID"
        else:
            verdict = "UNVERIFIED"
        report.append(f"[{verdict}] {claim}\n" + "; ".join(details))
    return "\n\n".join(report)
