"""Bounded, append-only research planning and outcome tracking."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

MAX_GOAL = 1_000
MAX_TASKS = 12
MAX_TEXT = 1_000
VALID_OUTCOMES = {"completed", "blocked", "inconclusive"}


def _paths(root: Path) -> tuple[Path, Path]:
    base = root.resolve()
    directory = base / "artifacts" / "agent-memory"
    for item in (base / "artifacts", directory):
        if item.is_symlink():
            raise ValueError("planner storage must not contain symlinks")
    directory.mkdir(parents=True, exist_ok=True)
    resolved = directory.resolve()
    if base not in resolved.parents:
        raise ValueError("planner storage resolves outside the project")
    plan_db = resolved / "research-plans.sqlite3"
    evidence_db = resolved / "evidence.sqlite3"
    if plan_db.is_symlink() or evidence_db.is_symlink():
        raise ValueError("planner database paths must not be symlinks")
    return plan_db, evidence_db


def _connect(root: Path) -> sqlite3.Connection:
    plan_db, _ = _paths(root)
    db = sqlite3.connect(plan_db, timeout=10)
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("""CREATE TABLE IF NOT EXISTS plans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        goal TEXT NOT NULL
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plan_id INTEGER NOT NULL REFERENCES plans(id),
        ordinal INTEGER NOT NULL,
        title TEXT NOT NULL,
        research_question TEXT NOT NULL,
        acceptance_criteria TEXT NOT NULL,
        UNIQUE(plan_id, ordinal)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS outcomes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        task_id INTEGER NOT NULL REFERENCES tasks(id),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        outcome TEXT NOT NULL,
        summary TEXT NOT NULL,
        evidence_ids TEXT NOT NULL
    )""")
    return db


def create_research_plan(root: Path, goal: str, tasks: list[dict[str, Any]]) -> str:
    """Create a bounded plan; tasks are proposals, not permission to execute."""
    if not isinstance(goal, str) or not goal.strip() or len(goal) > MAX_GOAL:
        raise ValueError("goal must contain 1–1000 characters")
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= MAX_TASKS:
        raise ValueError(f"plan must contain 1–{MAX_TASKS} tasks")
    normalized = []
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"title", "question", "acceptance_criteria"}:
            raise ValueError("each task needs exactly title, question, acceptance_criteria")
        values = []
        for key in ("title", "question", "acceptance_criteria"):
            value = task[key]
            if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
                raise ValueError(f"task {key} must contain 1–{MAX_TEXT} characters")
            values.append(value.strip())
        normalized.append(tuple(values))
    with _connect(root) as db:
        cursor = db.execute("INSERT INTO plans(goal) VALUES (?)", (goal.strip(),))
        plan_id = cursor.lastrowid
        db.executemany(
            """INSERT INTO tasks(plan_id, ordinal, title, research_question, acceptance_criteria)
               VALUES (?, ?, ?, ?, ?)""",
            [(plan_id, i, *task) for i, task in enumerate(normalized, 1)],
        )
    return f"Created research plan #{plan_id} with {len(normalized)} tasks. Tasks are proposals; no code or external actions were executed."


def _current_evidence_ids(root: Path, ids: list[int]) -> None:
    _, evidence_db = _paths(root)
    if not evidence_db.exists():
        raise ValueError("no evidence memory exists; completed tasks require recorded evidence")
    with sqlite3.connect(evidence_db, timeout=10) as db:
        rows = db.execute(
            "SELECT id, source_path, source_sha256 FROM evidence WHERE id IN (%s)"
            % ",".join("?" for _ in ids), ids
        ).fetchall()
    if len(rows) != len(set(ids)):
        raise ValueError("one or more evidence IDs do not exist")
    base = root.resolve()
    for evidence_id, source_path, expected_hash in rows:
        from agents.reasoning_runtime import _safe_project_path
        path = _safe_project_path(root, source_path)
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"evidence #{evidence_id} is stale; refresh it before completing the task")


def record_task_outcome(root: Path, task_id: int, outcome: str,
                        summary: str, evidence_ids: list[int] | None = None) -> str:
    """Append an outcome; completed tasks must cite current verified evidence."""
    if isinstance(task_id, bool) or not isinstance(task_id, int) or task_id < 1:
        raise ValueError("task_id must be a positive integer")
    if outcome not in VALID_OUTCOMES:
        raise ValueError("outcome must be completed, blocked, or inconclusive")
    if not isinstance(summary, str) or not summary.strip() or len(summary) > MAX_TEXT:
        raise ValueError("summary must contain 1–1000 characters")
    if evidence_ids is None:
        evidence_ids = []
    if (not isinstance(evidence_ids, list) or len(evidence_ids) > 20
            or any(isinstance(i, bool) or not isinstance(i, int) or i < 1 for i in evidence_ids)
            or len(evidence_ids) != len(set(evidence_ids))):
        raise ValueError("evidence_ids must be a list of unique positive integers")
    if outcome == "completed" and not evidence_ids:
        raise ValueError("completed tasks require at least one evidence record")
    if evidence_ids:
        _current_evidence_ids(root, evidence_ids)
    with _connect(root) as db:
        exists = db.execute("SELECT 1 FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not exists:
            raise ValueError("unknown task_id")
        db.execute(
            "INSERT INTO outcomes(task_id, outcome, summary, evidence_ids) VALUES (?, ?, ?, ?)",
            (task_id, outcome, summary.strip(), json.dumps(evidence_ids)),
        )
    return f"Recorded {outcome} outcome for task #{task_id}; history is append-only."


def get_research_plan(root: Path, plan_id: int) -> str:
    """Return the plan and latest outcome for each task."""
    if isinstance(plan_id, bool) or not isinstance(plan_id, int) or plan_id < 1:
        raise ValueError("plan_id must be a positive integer")
    with _connect(root) as db:
        plan = db.execute("SELECT id, created_at, goal FROM plans WHERE id=?", (plan_id,)).fetchone()
        if not plan:
            raise ValueError("unknown plan_id")
        tasks = db.execute(
            """SELECT t.id, t.ordinal, t.title, t.research_question, t.acceptance_criteria,
                      o.outcome, o.summary, o.evidence_ids, o.created_at
               FROM tasks t LEFT JOIN outcomes o ON o.id=(
                   SELECT MAX(o2.id) FROM outcomes o2 WHERE o2.task_id=t.id
               )
               WHERE t.plan_id=? ORDER BY t.ordinal""", (plan_id,)
        ).fetchall()
    lines = [f"PLAN #{plan[0]} created={plan[1]} goal={plan[2]}"]
    for task in tasks:
        status = task[5] or "pending"
        evidence_ids = json.loads(task[7]) if task[7] else []
        if status == "completed":
            try:
                _current_evidence_ids(root, evidence_ids)
            except (ValueError, OSError):
                status = "stale_evidence"
        lines.append(
            f"\nTASK #{task[0]} [{status}] {task[2]}\n"
            f"Question: {task[3]}\nAcceptance: {task[4]}"
        )
        if task[6]:
            lines.append(f"Latest result ({task[8]}): {task[6]} | evidence IDs: {task[7]}")
    return "\n".join(lines)
