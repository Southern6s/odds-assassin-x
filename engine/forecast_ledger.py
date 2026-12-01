"""Immutable, point-in-time forecast ledger and audit metrics for BTC research.

This module records forecasts before outcomes are known, attaches authoritative
settlements later, and produces proper-score/calibration diagnostics. It never
places orders and has no live-trading path.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Mapping


def _utc(value: str | datetime, field: str) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone") from None
    return parsed.astimezone(timezone.utc)


def _probability(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite probability")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite probability") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{field} must be between 0 and 1")
    return result


def _json(value: Mapping[str, Any]) -> str:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _scores(probabilities: list[float], labels: list[int]) -> dict[str, Any]:
    n = len(labels)
    if not n:
        return {"observations": 0, "brier": None, "logloss": None, "accuracy": None}
    eps = 1e-15
    brier = sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / n
    logloss = -sum(
        y * math.log(min(1 - eps, max(eps, p)))
        + (1 - y) * math.log(min(1 - eps, max(eps, 1 - p)))
        for p, y in zip(probabilities, labels)
    ) / n
    return {
        "observations": n,
        "brier": brier,
        "logloss": logloss,
        "accuracy": sum((p >= 0.5) == bool(y) for p, y in zip(probabilities, labels)) / n,
        "mean_probability": sum(probabilities) / n,
        "observed_yes_frequency": sum(labels) / n,
    }


def _calibration(probabilities: list[float], labels: list[int], bins: int = 10) -> list[dict[str, Any]]:
    groups: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for p, y in zip(probabilities, labels):
        index = min(bins - 1, int(p * bins))
        groups[index].append((p, y))
    result = []
    for index, group in enumerate(groups):
        if not group:
            continue
        result.append({
            "bin_lower": index / bins,
            "bin_upper": (index + 1) / bins,
            "observations": len(group),
            "mean_probability": sum(p for p, _ in group) / len(group),
            "observed_yes_frequency": sum(y for _, y in group) / len(group),
        })
    return result


class ForecastLedger:
    """SQLite ledger: forecasts are immutable; each market settles once."""

    def __init__(self, database_path: str | Path):
        self.database_path = str(database_path)
        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY,
                    market_ticker TEXT NOT NULL,
                    forecast_at TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    probability_yes REAL NOT NULL CHECK(probability_yes >= 0 AND probability_yes <= 1),
                    market_yes_mid REAL CHECK(market_yes_mid IS NULL OR (market_yes_mid >= 0 AND market_yes_mid <= 1)),
                    regime TEXT,
                    status TEXT NOT NULL,
                    data_snapshot_id TEXT NOT NULL,
                    feature_schema_version TEXT NOT NULL,
                    source_timestamps_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    UNIQUE(market_ticker, forecast_at, model_id, model_version)
                );
                CREATE INDEX IF NOT EXISTS idx_forecasts_model_time
                    ON forecasts(model_id, model_version, forecast_at);
                CREATE INDEX IF NOT EXISTS idx_forecasts_market_time
                    ON forecasts(market_ticker, forecast_at);
                CREATE TABLE IF NOT EXISTS settlements (
                    market_ticker TEXT PRIMARY KEY,
                    resolved_at TEXT NOT NULL,
                    outcome_yes INTEGER NOT NULL CHECK(outcome_yes IN (0, 1)),
                    settlement_source TEXT NOT NULL
                );
            """)

    def record_forecast(
        self, *, market_ticker: str, forecast_at: str | datetime,
        model_id: str, model_version: str, probability_yes: float,
        data_snapshot_id: str, feature_schema_version: str,
        source_timestamps: Mapping[str, str | datetime],
        market_yes_mid: float | None = None, regime: str | None = None,
        status: str = "shadow", metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """Append one forecast. Returns False for an identical duplicate.

        Any supplied input timestamp later than forecast_at is rejected.
        Conflicting rewrites are rejected by the uniqueness constraint.
        """
        for name, value in (
            ("market_ticker", market_ticker), ("model_id", model_id),
            ("model_version", model_version), ("data_snapshot_id", data_snapshot_id),
            ("feature_schema_version", feature_schema_version), ("status", status),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        cutoff = _utc(forecast_at, "forecast_at")
        p = _probability(probability_yes, "probability_yes")
        midpoint = None if market_yes_mid is None else _probability(market_yes_mid, "market_yes_mid")
        if not source_timestamps:
            raise ValueError("source_timestamps must identify the inputs used")
        normalized_sources = {}
        for source, stamp in source_timestamps.items():
            if not isinstance(source, str) or not source.strip():
                raise ValueError("source timestamp names must be non-empty")
            parsed = _utc(stamp, f"source_timestamps[{source}]")
            if parsed > cutoff:
                raise ValueError(f"future input timestamp for {source}")
            normalized_sources[source] = parsed.isoformat()
        record = (
            market_ticker.strip(), cutoff.isoformat(), model_id.strip(),
            model_version.strip(), p, midpoint, regime, status,
            data_snapshot_id.strip(), feature_schema_version.strip(),
            _json(normalized_sources), _json(metadata or {}),
        )
        with self._connect() as db:
            cursor = db.execute("""
                INSERT OR IGNORE INTO forecasts (
                    market_ticker, forecast_at, model_id, model_version,
                    probability_yes, market_yes_mid, regime, status,
                    data_snapshot_id, feature_schema_version,
                    source_timestamps_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, record)
            if cursor.rowcount == 1:
                return True
            existing = db.execute("""
                SELECT probability_yes, market_yes_mid, regime, status,
                       data_snapshot_id, feature_schema_version,
                       source_timestamps_json, metadata_json
                FROM forecasts
                WHERE market_ticker=? AND forecast_at=? AND model_id=? AND model_version=?
            """, record[:4]).fetchone()
            expected = record[4:]
            actual = tuple(existing)
            if actual != expected:
                raise ValueError("forecast identity already exists with conflicting content")
            return False

    def record_settlement(
        self, *, market_ticker: str, resolved_at: str | datetime,
        outcome_yes: int, settlement_source: str,
    ) -> bool:
        """Attach an authoritative outcome once, strictly after all forecasts."""
        if not isinstance(market_ticker, str) or not market_ticker.strip():
            raise ValueError("market_ticker must be non-empty")
        if isinstance(outcome_yes, bool):
            outcome = int(outcome_yes)
        elif outcome_yes in (0, 1):
            outcome = int(outcome_yes)
        else:
            raise ValueError("outcome_yes must be 0 or 1")
        if not isinstance(settlement_source, str) or not settlement_source.strip():
            raise ValueError("settlement_source must be non-empty")
        resolved = _utc(resolved_at, "resolved_at")
        with self._connect() as db:
            latest = db.execute(
                "SELECT MAX(forecast_at) AS latest FROM forecasts WHERE market_ticker=?",
                (market_ticker.strip(),),
            ).fetchone()["latest"]
            if latest is None:
                raise ValueError("cannot settle a market with no recorded forecasts")
            if resolved <= _utc(latest, "latest forecast_at"):
                raise ValueError("settlement must occur after every recorded forecast")
            cursor = db.execute("""
                INSERT OR IGNORE INTO settlements
                (market_ticker, resolved_at, outcome_yes, settlement_source)
                VALUES (?, ?, ?, ?)
            """, (market_ticker.strip(), resolved.isoformat(), outcome, settlement_source.strip()))
            if cursor.rowcount:
                return True
            existing = db.execute(
                "SELECT resolved_at, outcome_yes, settlement_source FROM settlements WHERE market_ticker=?",
                (market_ticker.strip(),),
            ).fetchone()
            if tuple(existing) != (resolved.isoformat(), outcome, settlement_source.strip()):
                raise ValueError("market already has a conflicting settlement")
            return False

    def evaluate(self, *, min_regime_observations: int = 20) -> dict[str, Any]:
        """Score settled forecasts, market-midpoint matched rows, and regimes."""
        if isinstance(min_regime_observations, bool) or min_regime_observations < 1:
            raise ValueError("min_regime_observations must be positive")
        with self._connect() as db:
            rows = db.execute("""
                SELECT f.*, s.outcome_yes, s.resolved_at
                FROM forecasts f JOIN settlements s USING(market_ticker)
                WHERE s.resolved_at > f.forecast_at
                ORDER BY f.forecast_at, f.market_ticker, f.model_id, f.model_version
            """).fetchall()
        groups: dict[tuple[str, str], list[sqlite3.Row]] = defaultdict(list)
        for row in rows:
            groups[(row["model_id"], row["model_version"])].append(row)
        leaderboard = []
        for (model_id, version), items in sorted(groups.items()):
            labels = [int(row["outcome_yes"]) for row in items]
            probabilities = [float(row["probability_yes"]) for row in items]
            matched = [row for row in items if row["market_yes_mid"] is not None]
            matched_labels = [int(row["outcome_yes"]) for row in matched]
            matched_probs = [float(row["probability_yes"]) for row in matched]
            market_probs = [float(row["market_yes_mid"]) for row in matched]
            model_scores = _scores(probabilities, labels)
            market_scores = _scores(market_probs, matched_labels)
            matched_scores = _scores(matched_probs, matched_labels)
            regimes: dict[str, list[sqlite3.Row]] = defaultdict(list)
            for row in items:
                if row["regime"]:
                    regimes[str(row["regime"])].append(row)
            regime_report = {}
            for name, subset in sorted(regimes.items()):
                if len(subset) < min_regime_observations:
                    continue
                regime_report[name] = _scores(
                    [float(row["probability_yes"]) for row in subset],
                    [int(row["outcome_yes"]) for row in subset],
                )
            leaderboard.append({
                "model_id": model_id,
                "model_version": version,
                "status": "shadow_scored_not_promoted",
                "all_forecasts": model_scores,
                "calibration_bins": _calibration(probabilities, labels),
                "market_quote_matched": {
                    "model": matched_scores,
                    "market_midpoint": market_scores,
                    "brier_skill_vs_market": (
                        1 - matched_scores["brier"] / market_scores["brier"]
                        if matched_scores["brier"] is not None and market_scores["brier"] not in (None, 0.0)
                        else None
                    ),
                },
                "regime_scores": regime_report,
            })
        return {
            "leaderboard": leaderboard,
            "settled_forecast_rows": len(rows),
            "unsettled_forecast_rows": self.count_forecasts() - len(rows),
            "paper_only": True,
            "live_trading": False,
            "promotion_status": "not_implemented_requires_independent_gates",
        }

    def count_forecasts(self) -> int:
        with self._connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0])
