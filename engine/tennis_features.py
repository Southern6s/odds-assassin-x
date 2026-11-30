"""Chronological tennis Elo features for offline pre-match research.

Ratings are reconstructed only from matches completed by the target match start.
The input is historical match results, not a live score feed. No odds are used.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Iterable, Mapping


def _utc(value: Any, field: str) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone") from None
    return parsed.astimezone(timezone.utc)


def _expected(rating_a: float, rating_b: float) -> float:
    exponent = max(-20.0, min(20.0, (rating_b - rating_a) / 400.0))
    return 1.0 / (1.0 + 10.0 ** exponent)


def build_tennis_pre_match_features(
    matches: Iterable[Mapping[str, Any]],
    *,
    player_a_id: str,
    player_b_id: str,
    surface: str,
    match_start: datetime,
    k_factor: float = 32.0,
    base_rating: float = 1500.0,
    min_surface_matches: int = 5,
    recent_window: int = 10,
) -> dict[str, Any]:
    """Return pre-match overall/surface Elo, rest and recent form features.

    Each historical row requires completed_at, player1_id, player2_id,
    winner_id, and surface. Matches completed at the exact target start are
    excluded. Ties, retirements without a clear winner, and unknown surfaces
    must be filtered upstream rather than guessed.
    """
    cutoff = _utc(match_start, "match_start")
    if not player_a_id or not player_b_id or player_a_id == player_b_id:
        raise ValueError("two distinct player IDs are required")
    if not isinstance(surface, str) or not surface.strip():
        raise ValueError("surface must be a non-empty string")
    if not math.isfinite(k_factor) or k_factor <= 0:
        raise ValueError("k_factor must be positive and finite")
    if not math.isfinite(base_rating):
        raise ValueError("base_rating must be finite")
    if (isinstance(min_surface_matches, bool) or not isinstance(min_surface_matches, int)
            or min_surface_matches < 1):
        raise ValueError("min_surface_matches must be a positive integer")
    if isinstance(recent_window, bool) or not isinstance(recent_window, int) or recent_window < 1:
        raise ValueError("recent_window must be a positive integer")

    history = []
    for source in matches:
        completed = _utc(source.get("completed_at"), "completed_at")
        if completed >= cutoff:
            continue
        p1, p2, winner = source.get("player1_id"), source.get("player2_id"), source.get("winner_id")
        court = source.get("surface")
        if not all(isinstance(x, str) and x for x in (p1, p2, winner, court)):
            raise ValueError("historical matches require player IDs, winner_id and surface")
        if p1 == p2 or winner not in (p1, p2):
            raise ValueError("historical match winner must be one of two distinct players")
        history.append((completed, p1, p2, winner, court.strip().lower()))
    history.sort(key=lambda row: row[0])

    overall: dict[str, float] = {}
    by_surface: dict[tuple[str, str], float] = {}
    counts: dict[tuple[str, str], int] = {}
    played: dict[str, list[tuple[datetime, int]]] = {}
    for completed, p1, p2, winner, court in history:
        r1 = overall.get(p1, base_rating)
        r2 = overall.get(p2, base_rating)
        score1 = 1.0 if winner == p1 else 0.0
        expected1 = _expected(r1, r2)
        overall[p1] = r1 + k_factor * (score1 - expected1)
        overall[p2] = r2 + k_factor * ((1.0 - score1) - (1.0 - expected1))

        s1 = by_surface.get((p1, court), base_rating)
        s2 = by_surface.get((p2, court), base_rating)
        expected_surface1 = _expected(s1, s2)
        by_surface[(p1, court)] = s1 + k_factor * (score1 - expected_surface1)
        by_surface[(p2, court)] = s2 + k_factor * ((1.0 - score1) - (1.0 - expected_surface1))
        counts[(p1, court)] = counts.get((p1, court), 0) + 1
        counts[(p2, court)] = counts.get((p2, court), 0) + 1
        played.setdefault(p1, []).append((completed, int(winner == p1)))
        played.setdefault(p2, []).append((completed, int(winner == p2)))

    def player_features(player: str, opponent: str, prefix: str) -> dict[str, Any]:
        overall_rating = overall.get(player, base_rating)
        surface_rating = by_surface.get((player, surface.strip().lower()), base_rating)
        records = played.get(player, [])
        recent = records[-recent_window:]
        last_played = records[-1][0] if records else None
        return {
            f"feature_tennis_{prefix}_overall_elo": overall_rating,
            f"feature_tennis_{prefix}_surface_elo": surface_rating,
            f"feature_tennis_{prefix}_surface_matches": counts.get((player, surface.strip().lower()), 0),
            f"feature_tennis_{prefix}_recent_win_rate": (
                sum(won for _, won in recent) / len(recent) if recent else None
            ),
            f"feature_tennis_{prefix}_days_rest": (
                (cutoff - last_played).total_seconds() / 86400 if last_played else None
            ),
        }

    a = player_features(player_a_id, player_b_id, "a")
    b = player_features(player_b_id, player_a_id, "b")
    rating_a = by_surface.get((player_a_id, surface.strip().lower()), base_rating)
    rating_b = by_surface.get((player_b_id, surface.strip().lower()), base_rating)
    count_a = counts.get((player_a_id, surface.strip().lower()), 0)
    count_b = counts.get((player_b_id, surface.strip().lower()), 0)
    ready = count_a >= min_surface_matches and count_b >= min_surface_matches
    return {
        **a,
        **b,
        "feature_tennis_surface_elo_expected_a": _expected(rating_a, rating_b),
        "feature_tennis_surface": surface.strip().lower(),
        "feature_tennis_status": "ready_for_research" if ready else "opt_out_insufficient_surface_history",
        "feature_tennis_history_matches": len(history),
        "feature_tennis_as_of": cutoff.isoformat(),
    }
