"""Shared, domain-agnostic learning primitives for the Odds Assassin team.

This is a learning/memory layer, not an autonomous trader. It stores reusable
methods and evidence, tracks model skill, detects error drift, and maintains a
bounded replay memory. Only independently validated lessons are shareable.
All scoring is based on matured, chronological out-of-sample observations.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
import random
from typing import Any, Mapping


def _finite(value: float, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


@dataclass(frozen=True)
class SkillSnapshot:
    model: str
    observations: int
    mean_brier: float | None
    mean_logloss: float | None
    brier_skill_vs_baseline: float | None
    posterior_success_probability: float
    status: str


class SkillLedger:
    """Track model skill without granting small samples an unfair advantage."""
    def __init__(self, *, prior_alpha: float = 1.0, prior_beta: float = 1.0,
                 minimum_observations: int = 50) -> None:
        self.alpha = _finite(prior_alpha, "prior_alpha")
        self.beta = _finite(prior_beta, "prior_beta")
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("Beta prior parameters must be positive")
        if not isinstance(minimum_observations, int) or minimum_observations < 1:
            raise ValueError("minimum_observations must be positive")
        self.minimum_observations = minimum_observations
        self._rows: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

    def record(self, model: str, probability: float, outcome: int,
               baseline_probability: float, *, matured: bool,
               out_of_sample: bool) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not matured or not out_of_sample:
            raise ValueError("only matured out-of-sample observations may be recorded")
        p, b = _finite(probability, "probability"), _finite(baseline_probability, "baseline_probability")
        if not 0 <= p <= 1 or not 0 <= b <= 1:
            raise ValueError("probabilities must be between 0 and 1")
        if isinstance(outcome, bool) or outcome not in (0, 1):
            raise ValueError("outcome must be binary 0 or 1")
        self._rows[model.strip()].append(((p-outcome)**2, (b-outcome)**2, _logloss(p, outcome)))

    def snapshot(self, model: str) -> SkillSnapshot:
        rows = self._rows.get(model, [])
        n = len(rows)
        if not n:
            return SkillSnapshot(model, 0, None, None, None,
                                 self.alpha/(self.alpha+self.beta), "SHADOW")
        wins = sum(score < baseline for score, baseline, _ in rows)
        posterior = (self.alpha+wins)/(self.alpha+self.beta+n)
        brier = sum(row[0] for row in rows)/n
        baseline = sum(row[1] for row in rows)/n
        logloss = sum(row[2] for row in rows)/n
        skill = 1-brier/baseline if baseline > 0 else None
        status = "EVALUATING"
        if n >= self.minimum_observations:
            status = "RESEARCH_STRONG" if skill is not None and skill > 0 else "RESTRICTED"
        return SkillSnapshot(model, n, brier, logloss, skill, posterior, status)

    def export(self) -> dict[str, Any]:
        return {name: asdict(self.snapshot(name)) for name in sorted(self._rows)}


def _logloss(probability: float, outcome: int) -> float:
    p = min(1-1e-15, max(1e-15, probability))
    return -(outcome*math.log(p)+(1-outcome)*math.log(1-p))


@dataclass(frozen=True)
class SharedLesson:
    lesson_id: str
    capability: str
    description: str
    source_domains: tuple[str, ...]
    validation_observations: int
    improvement: float
    evidence_ref: str
    validated: bool
    target_scope: str = "general_method"
    paper_only: bool = True


class KnowledgeLibrary:
    """Registry of transferable methods; never copies model weights blindly."""
    def __init__(self, *, minimum_observations: int = 100,
                 minimum_improvement: float = 0.0) -> None:
        if minimum_observations < 1:
            raise ValueError("minimum_observations must be positive")
        self.minimum_observations = minimum_observations
        self.minimum_improvement = _finite(minimum_improvement, "minimum_improvement")
        self._lessons: dict[str, SharedLesson] = {}

    def publish(self, lesson: SharedLesson) -> None:
        if not lesson.lesson_id.strip() or not lesson.capability.strip():
            raise ValueError("lesson_id and capability are required")
        if not lesson.description.strip() or not lesson.evidence_ref.strip():
            raise ValueError("description and evidence_ref are required")
        if lesson.target_scope != "general_method":
            raise ValueError("only general methods may enter the shared library")
        if lesson.validation_observations < self.minimum_observations:
            raise ValueError("insufficient independent validation observations")
        if _finite(lesson.improvement, "improvement") <= self.minimum_improvement:
            raise ValueError("lesson did not demonstrate positive improvement")
        if not lesson.validated:
            raise ValueError("lesson must be independently validated")
        if not lesson.paper_only:
            raise ValueError("shared research lessons must remain paper-only")
        self._lessons[lesson.lesson_id] = lesson

    def for_team(self, *, consumer_domain: str | None = None) -> list[SharedLesson]:
        # Domain metadata is descriptive; target-specific labels/weights never transfer.
        return [self._lessons[key] for key in sorted(self._lessons)]

    def export(self) -> list[dict[str, Any]]:
        return [asdict(item) for item in self.for_team()]


class ReplayMemory:
    """Bounded deterministic reservoir of representative past experiences."""
    def __init__(self, capacity: int, *, seed: int = 0) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity, self._rng, self._seen = capacity, random.Random(seed), 0
        self._items: list[dict[str, Any]] = []

    def add(self, experience: Mapping[str, Any]) -> None:
        if not isinstance(experience, Mapping) or not experience:
            raise ValueError("experience must be a non-empty mapping")
        item = dict(experience)
        if "timestamp" not in item or "regime" not in item:
            raise ValueError("experience requires timestamp and regime")
        self._seen += 1
        if len(self._items) < self.capacity:
            self._items.append(item)
            return
        index = self._rng.randrange(self._seen)
        if index < self.capacity:
            self._items[index] = item

    def sample(self, count: int, *, regime: str | None = None) -> list[dict[str, Any]]:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a nonnegative integer")
        pool = [item for item in self._items if regime is None or item["regime"] == regime]
        return [dict(item) for item in pool[:count]]

    def __len__(self) -> int:
        return len(self._items)


class PageHinkley:
    """Lightweight streaming detector for sustained changes in forecast error."""
    def __init__(self, *, delta: float = 0.005, threshold: float = 0.5) -> None:
        self.delta, self.threshold = _finite(delta, "delta"), _finite(threshold, "threshold")
        if self.delta < 0 or self.threshold <= 0:
            raise ValueError("delta must be nonnegative and threshold positive")
        self.reset()

    def reset(self) -> None:
        self.count, self.mean, self.cumulative, self.minimum = 0, 0.0, 0.0, 0.0

    def update(self, value: float) -> bool:
        x = _finite(value, "value")
        self.count += 1
        self.mean += (x-self.mean)/self.count
        self.cumulative += x-self.mean-self.delta
        self.minimum = min(self.minimum, self.cumulative)
        return self.cumulative-self.minimum > self.threshold
