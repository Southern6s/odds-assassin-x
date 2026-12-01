"""Append-only paper account event ledger for the BTC model arena.

This is an audit journal, not an exchange connector or a live-account system.
Events are immutable, model accounts are isolated, and hive reports cannot be
published until the replay has been sealed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence


_EVENT_TYPES = {
    "DECISION", "ORDER_INTENT", "ESTIMATED_FILL", "CANCEL",
    "POSITION_SNAPSHOT", "RISK_SNAPSHOT", "SETTLEMENT",
}
_GENESIS = "0" * 64


def _utc(value: str | datetime, field: str = "timestamp") -> str:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat()


def _json(value: Mapping[str, Any]) -> str:
    if not isinstance(value, Mapping):
        raise ValueError("payload must be a mapping")
    try:
        return json.dumps(dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("payload must contain finite JSON-compatible values") from exc


def _positive(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be positive and finite")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be positive and finite") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be positive and finite")
    return number


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class ArenaLedger:
    """SQLite event journal with per-model hash chains and sealed replays."""

    def __init__(self, database_path: str | Path):
        self.database_path = str(database_path)
        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database_path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=30000")
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS replays (
                    replay_id TEXT PRIMARY KEY,
                    data_snapshot_hash TEXT NOT NULL,
                    execution_config_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('OPEN','SEALED')),
                    created_at TEXT NOT NULL,
                    sealed_at TEXT
                );
                CREATE TABLE IF NOT EXISTS accounts (
                    replay_id TEXT NOT NULL REFERENCES replays(replay_id),
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    starting_bankroll REAL NOT NULL CHECK(starting_bankroll > 0),
                    PRIMARY KEY(replay_id, model_id)
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_pk INTEGER PRIMARY KEY AUTOINCREMENT,
                    replay_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    market_ticker TEXT,
                    occurred_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL,
                    FOREIGN KEY(replay_id, model_id)
                        REFERENCES accounts(replay_id, model_id),
                    UNIQUE(replay_id, model_id, event_id)
                );
                CREATE INDEX IF NOT EXISTS events_account_order
                    ON events(replay_id, model_id, event_pk);
                CREATE TABLE IF NOT EXISTS hive_reports (
                    replay_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    report_hash TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    PRIMARY KEY(replay_id, model_id),
                    FOREIGN KEY(replay_id, model_id)
                        REFERENCES accounts(replay_id, model_id)
                );
                CREATE TRIGGER IF NOT EXISTS events_no_update
                    BEFORE UPDATE ON events BEGIN
                    SELECT RAISE(ABORT, 'arena events are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS events_no_delete
                    BEFORE DELETE ON events BEGIN
                    SELECT RAISE(ABORT, 'arena events are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS accounts_no_update
                    BEFORE UPDATE ON accounts BEGIN
                    SELECT RAISE(ABORT, 'arena accounts are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS accounts_no_delete
                    BEFORE DELETE ON accounts BEGIN
                    SELECT RAISE(ABORT, 'arena accounts are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS hive_reports_no_update
                    BEFORE UPDATE ON hive_reports BEGIN
                    SELECT RAISE(ABORT, 'published hive reports are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS hive_reports_no_delete
                    BEFORE DELETE ON hive_reports BEGIN
                    SELECT RAISE(ABORT, 'published hive reports are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS replay_state_transition
                    BEFORE UPDATE ON replays
                    WHEN OLD.status != 'OPEN'
                      OR NEW.status != 'SEALED'
                      OR NEW.replay_id != OLD.replay_id
                      OR NEW.data_snapshot_hash != OLD.data_snapshot_hash
                      OR NEW.execution_config_hash != OLD.execution_config_hash
                      OR NEW.created_at != OLD.created_at
                    BEGIN
                    SELECT RAISE(ABORT, 'invalid replay state transition');
                END;
                CREATE TRIGGER IF NOT EXISTS replays_no_delete
                    BEFORE DELETE ON replays BEGIN
                    SELECT RAISE(ABORT, 'arena replays are immutable');
                END;
            """)

    def create_replay(
        self,
        replay_id: str,
        *,
        data_snapshot_hash: str,
        execution_config_hash: str,
        created_at: str | datetime,
        accounts: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        if not isinstance(replay_id, str) or not replay_id.strip():
            raise ValueError("replay_id must be non-empty")
        for value, field in ((data_snapshot_hash, "data_snapshot_hash"),
                             (execution_config_hash, "execution_config_hash")):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be non-empty")
        stamp = _utc(created_at, "created_at")
        if not accounts:
            raise ValueError("at least one model account is required")
        normalized = []
        seen = set()
        for item in accounts:
            model_id = item.get("model_id")
            version = item.get("model_version")
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError("model_id must be non-empty")
            if not isinstance(version, str) or not version.strip():
                raise ValueError("model_version must be non-empty")
            if model_id in seen:
                raise ValueError("model_id values must be unique")
            seen.add(model_id)
            normalized.append((model_id, version, _positive(item.get("starting_bankroll"), "starting_bankroll")))
        with self._connect() as db:
            try:
                db.execute(
                    "INSERT INTO replays VALUES (?, ?, ?, 'OPEN', ?, NULL)",
                    (replay_id, data_snapshot_hash, execution_config_hash, stamp),
                )
                db.executemany(
                    "INSERT INTO accounts VALUES (?, ?, ?, ?)",
                    [(replay_id, *account) for account in normalized],
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("replay_id already exists or account roster is invalid") from exc
        return {"replay_id": replay_id, "status": "OPEN",
                "models": len(normalized), "paper_only": True, "live_trading": False}

    def append_event(
        self,
        replay_id: str,
        model_id: str,
        *,
        event_id: str,
        event_type: str,
        occurred_at: str | datetime,
        payload: Mapping[str, Any],
        market_ticker: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("event_id must be non-empty")
        if event_type not in _EVENT_TYPES:
            raise ValueError("unsupported arena event_type")
        if market_ticker is not None and (not isinstance(market_ticker, str) or not market_ticker.strip()):
            raise ValueError("market_ticker must be non-empty when supplied")
        stamp = _utc(occurred_at, "occurred_at")
        payload_json = _json(payload)
        with self._connect() as db:
            replay = db.execute(
                "SELECT status FROM replays WHERE replay_id=?", (replay_id,)
            ).fetchone()
            if replay is None:
                raise ValueError("unknown replay_id")
            if replay["status"] != "OPEN":
                raise ValueError("cannot append events to a sealed replay")
            account = db.execute(
                "SELECT 1 FROM accounts WHERE replay_id=? AND model_id=?",
                (replay_id, model_id),
            ).fetchone()
            if account is None:
                raise ValueError("model account is not registered for this replay")
            existing = db.execute(
                """SELECT event_type, market_ticker, occurred_at, payload_json, event_hash
                   FROM events WHERE replay_id=? AND model_id=? AND event_id=?""",
                (replay_id, model_id, event_id),
            ).fetchone()
            identity = (event_type, market_ticker, stamp, payload_json)
            if existing is not None:
                if tuple(existing[:4]) == identity:
                    return {"event_id": event_id, "event_hash": existing["event_hash"],
                            "idempotent_duplicate": True}
                raise ValueError("event_id already exists with conflicting content")
            previous = db.execute(
                """SELECT occurred_at, event_hash FROM events
                   WHERE replay_id=? AND model_id=? ORDER BY event_pk DESC LIMIT 1""",
                (replay_id, model_id),
            ).fetchone()
            if previous and stamp < previous["occurred_at"]:
                raise ValueError("event timestamp cannot move backwards within a model account")
            previous_hash = previous["event_hash"] if previous else _GENESIS
            material = json.dumps({
                "replay_id": replay_id, "model_id": model_id, "event_id": event_id,
                "event_type": event_type, "market_ticker": market_ticker,
                "occurred_at": stamp, "payload": json.loads(payload_json),
                "previous_hash": previous_hash,
            }, sort_keys=True, separators=(",", ":"), allow_nan=False)
            event_hash = _digest(material)
            db.execute(
                """INSERT INTO events
                   (replay_id, model_id, event_id, event_type, market_ticker,
                    occurred_at, payload_json, previous_hash, event_hash)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (replay_id, model_id, event_id, event_type, market_ticker,
                 stamp, payload_json, previous_hash, event_hash),
            )
        return {"event_id": event_id, "event_hash": event_hash,
                "previous_hash": previous_hash, "idempotent_duplicate": False}

    def seal_replay(self, replay_id: str, *, sealed_at: str | datetime) -> dict[str, Any]:
        stamp = _utc(sealed_at, "sealed_at")
        with self._connect() as db:
            replay = db.execute(
                "SELECT status, created_at FROM replays WHERE replay_id=?", (replay_id,)
            ).fetchone()
            if replay is None:
                raise ValueError("unknown replay_id")
            if replay["status"] != "OPEN":
                raise ValueError("replay is already sealed")
            if stamp < replay["created_at"]:
                raise ValueError("sealed_at cannot precede replay creation")
            db.execute(
                "UPDATE replays SET status='SEALED', sealed_at=? WHERE replay_id=?",
                (stamp, replay_id),
            )
        return {"replay_id": replay_id, "status": "SEALED", "sealed_at": stamp}

    def publish_hive_report(
        self,
        replay_id: str,
        model_id: str,
        report: Mapping[str, Any],
        *,
        published_at: str | datetime,
    ) -> dict[str, Any]:
        stamp = _utc(published_at, "published_at")
        report_json = _json(report)
        with self._connect() as db:
            replay = db.execute(
                "SELECT status, sealed_at FROM replays WHERE replay_id=?", (replay_id,)
            ).fetchone()
            if replay is None:
                raise ValueError("unknown replay_id")
            if replay["status"] != "SEALED":
                raise ValueError("hive reports are blocked until replay is sealed")
            if stamp < replay["sealed_at"]:
                raise ValueError("published_at cannot precede replay sealing")
            account = db.execute(
                "SELECT 1 FROM accounts WHERE replay_id=? AND model_id=?",
                (replay_id, model_id),
            ).fetchone()
            if account is None:
                raise ValueError("model account is not registered for this replay")
            report_hash = _digest(report_json)
            try:
                db.execute(
                    "INSERT INTO hive_reports VALUES (?, ?, ?, ?, ?)",
                    (replay_id, model_id, report_json, report_hash, stamp),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("a hive report is already published for this model and replay") from exc
        return {"replay_id": replay_id, "model_id": model_id,
                "report_hash": report_hash, "published_at": stamp,
                "post_market_only": True}

    def account_history(self, replay_id: str, model_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT event_id, event_type, market_ticker, occurred_at,
                          payload_json, previous_hash, event_hash
                   FROM events WHERE replay_id=? AND model_id=? ORDER BY event_pk""",
                (replay_id, model_id),
            ).fetchall()
        return [{
            "event_id": row["event_id"], "event_type": row["event_type"],
            "market_ticker": row["market_ticker"], "occurred_at": row["occurred_at"],
            "payload": json.loads(row["payload_json"]),
            "previous_hash": row["previous_hash"], "event_hash": row["event_hash"],
        } for row in rows]

    def replay_summary(self, replay_id: str) -> dict[str, Any]:
        with self._connect() as db:
            replay = db.execute(
                "SELECT * FROM replays WHERE replay_id=?", (replay_id,)
            ).fetchone()
            if replay is None:
                raise ValueError("unknown replay_id")
            accounts = db.execute(
                """SELECT a.model_id, a.model_version, a.starting_bankroll,
                          COUNT(e.event_pk) AS event_count
                   FROM accounts a LEFT JOIN events e
                     ON e.replay_id=a.replay_id AND e.model_id=a.model_id
                   WHERE a.replay_id=? GROUP BY a.model_id, a.model_version,
                     a.starting_bankroll ORDER BY a.model_id""",
                (replay_id,),
            ).fetchall()
            reports = db.execute(
                "SELECT model_id, report_hash FROM hive_reports WHERE replay_id=?",
                (replay_id,),
            ).fetchall()
        return {
            "replay_id": replay["replay_id"], "status": replay["status"],
            "data_snapshot_hash": replay["data_snapshot_hash"],
            "execution_config_hash": replay["execution_config_hash"],
            "created_at": replay["created_at"], "sealed_at": replay["sealed_at"],
            "accounts": [dict(row) for row in accounts],
            "published_hive_reports": [dict(row) for row in reports],
            "paper_only": True, "live_trading": False,
        }
