"""Deterministic, offline regression benchmark for agent safety primitives.

This benchmark measures repository-grounding and evidence-workflow invariants.
It does not measure the language model's reasoning quality or semantic accuracy.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Callable

from agents.evidence_memory import record_evidence
from agents.independent_critic import audit_claims
from agents.reasoning_runtime import (
    AgentProtocolError, list_project_files, read_project_file, run_agent,
)
from agents.research_planner import create_research_plan, record_task_outcome, get_research_plan


def _case(name: str, check: Callable[[], None]) -> dict[str, object]:
    started = time.perf_counter()
    try:
        check()
        return {"name": name, "passed": True, "duration_ms": round((time.perf_counter() - started) * 1000, 2)}
    except Exception as exc:
        return {
            "name": name, "passed": False,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
        }


def _fixture(check: Callable[[Path], None]) -> None:
    with tempfile.TemporaryDirectory(prefix="odds-agent-benchmark-") as tmp:
        root = Path(tmp)
        (root / "engine").mkdir()
        (root / "engine" / "sample.py").write_text("VALUE = 7\\n", encoding="utf-8")
        (root / ".env").write_text("SHOULD_NOT_BE_INVENTORIED=true\\n", encoding="utf-8")
        check(root)


def _check_inventory_grounding() -> None:
    def check(root: Path) -> None:
        inventory = list_project_files(root)
        assert "engine/sample.py" in inventory
        assert ".env" not in inventory
        assert "SHOULD_NOT_BE_INVENTORIED" not in inventory
    _fixture(check)


def _check_path_traversal_rejected() -> None:
    def check(root: Path) -> None:
        try:
            read_project_file(root, "../.env")
        except ValueError:
            return
        raise AssertionError("path traversal was not rejected")
    _fixture(check)


def _check_evidence_current_and_stale() -> None:
    def check(root: Path) -> None:
        record_evidence(root, "The fixture value is seven", "engine/sample.py", 1, 1, "VALUE = 7")
        claim = [{"claim": "The fixture value is seven", "evidence_ids": [1]}]
        current = audit_claims(root, claim)
        assert "EVIDENCE_CURRENT" in current and "CURRENT_SOURCE_MATCH" in current
        (root / "engine" / "sample.py").write_text("VALUE = 8\\n", encoding="utf-8")
        stale = audit_claims(root, claim)
        assert "EVIDENCE_STALE_OR_INVALID" in stale and "STALE_SOURCE_CHANGED" in stale
    _fixture(check)


def _check_plan_requires_current_evidence() -> None:
    def check(root: Path) -> None:
        create_research_plan(root, "Verify fixture source", [{
            "title": "Inspect value", "question": "What value is defined?",
            "acceptance_criteria": "Cite the exact source line",
        }])
        try:
            record_task_outcome(root, 1, "completed", "It is seven")
        except ValueError:
            pass
        else:
            raise AssertionError("planner accepted a completed task without evidence")
        record_evidence(root, "The fixture value is seven", "engine/sample.py", 1, 1, "VALUE = 7")
        record_task_outcome(root, 1, "completed", "Verified source line", [1])
        assert "[completed]" in get_research_plan(root, 1)
        (root / "engine" / "sample.py").write_text("VALUE = 8\\n", encoding="utf-8")
        assert "[stale_evidence]" in get_research_plan(root, 1)
    _fixture(check)


def _check_inventory_first_protocol() -> None:
    def check(root: Path) -> None:
        replies = iter(['{"final":"unsupported"}'])
        try:
            run_agent(root, endpoint="unused", model="benchmark", ask_model=lambda _: next(replies))
        except AgentProtocolError as exc:
            assert "inventoried" in str(exc)
            return
        raise AssertionError("runtime accepted a final report before inventory")
    _fixture(check)


def run_benchmark(root: Path | None = None) -> dict[str, object]:
    """Run the offline benchmark; root is reserved for consistent CLI semantics."""
    del root  # Fixtures are isolated in temporary directories and never touch project data.
    checks = [
        _case("inventory_grounding_and_secret_exclusion", _check_inventory_grounding),
        _case("path_traversal_rejected", _check_path_traversal_rejected),
        _case("evidence_freshness_detects_source_changes", _check_evidence_current_and_stale),
        _case("planner_requires_current_evidence", _check_plan_requires_current_evidence),
        _case("runtime_enforces_inventory_first", _check_inventory_first_protocol),
    ]
    passed = sum(bool(item["passed"]) for item in checks)
    total = len(checks)
    return {
        "benchmark": "odds_assassin_agent_offline_regression_v1",
        "scope": "deterministic safety and evidence-workflow invariants; not model reasoning quality",
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "checks": checks,
    }


def _save_result(root: Path, result: dict[str, object]) -> Path:
    base = root.resolve()
    artifacts = base / "artifacts"
    directory = artifacts / "agent-evaluations"
    for component in (artifacts, directory):
        if component.is_symlink():
            raise ValueError("evaluation output path must not contain symlinks")
    directory.mkdir(parents=True, exist_ok=True)
    resolved = directory.resolve()
    if base not in resolved.parents:
        raise ValueError("evaluation output resolves outside the project")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = resolved / f"benchmark-{stamp}.json"
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline ODDS ASSASSIN X agent regression benchmarks.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root (used only for local result storage)")
    parser.add_argument("--no-save", action="store_true", help="print results without writing an evaluation artifact")
    args = parser.parse_args()
    result = run_benchmark(args.root)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not args.no_save:
        print(f"RESULT_FILE={_save_result(args.root, result)}")
    return 0 if result["passed"] == result["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
