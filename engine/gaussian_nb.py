"""Dependency-free Gaussian Naive Bayes candidate for chronological research."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Iterable, Mapping


def _time(value: Any) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("timestamps must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def _vector(row: Mapping[str, Any], names: tuple[str, ...]) -> list[float]:
    values = []
    for name in names:
        key = name if name.startswith("feature_") else f"feature_{name}"
        raw = row.get(key)
        if raw is None or isinstance(raw, bool):
            raise ValueError(f"missing or invalid feature: {key}")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"feature must be numeric: {key}") from exc
        if not math.isfinite(value):
            raise ValueError(f"feature must be finite: {key}")
        values.append(value)
    return values


def _fit(training: list[Mapping[str, Any]], names: tuple[str, ...], smoothing: float):
    labels = [row.get("probability_label_yes") for row in training]
    if any(isinstance(y, bool) or y not in (0, 1) for y in labels):
        raise ValueError("probability_label_yes must be 0 or 1")
    if len(set(labels)) != 2:
        raise ValueError("training data must contain both YES and NO outcomes")
    matrix = [_vector(row, names) for row in training]
    classes = {}
    global_variances = []
    for j in range(len(names)):
        column = [x[j] for x in matrix]
        mean = sum(column) / len(column)
        global_variances.append(sum((v - mean) ** 2 for v in column) / len(column))
    for label in (0, 1):
        rows = [x for x, y in zip(matrix, labels) if y == label]
        means, variances = [], []
        for j in range(len(names)):
            column = [x[j] for x in rows]
            mean = sum(column) / len(column)
            variance = sum((v - mean) ** 2 for v in column) / len(column) if len(column) > 1 else 0.0
            means.append(mean)
            variances.append(max(variance, max(global_variances[j] * smoothing, 1e-9)))
        classes[label] = (len(rows) / len(labels), means, variances)
    return classes


def _predict(row: Mapping[str, Any], names: tuple[str, ...], classes) -> float:
    values = _vector(row, names)
    log_scores = {}
    for label, (prior, means, variances) in classes.items():
        score = math.log(prior)
        for value, mean, variance in zip(values, means, variances):
            score -= 0.5 * (math.log(2.0 * math.pi * variance) +
                            ((value - mean) ** 2) / variance)
        log_scores[label] = score
    offset = max(log_scores.values())
    no_score = math.exp(log_scores[0] - offset)
    yes_score = math.exp(log_scores[1] - offset)
    return min(0.999999, max(0.000001, yes_score / (yes_score + no_score)))


def evaluate_gaussian_nb_walk_forward(
    rows: Iterable[Mapping[str, Any]],
    feature_names: Iterable[str],
    *,
    min_train_size: int = 100,
    test_cutoffs: int = 1,
    step_cutoffs: int | None = None,
    variance_smoothing: float = 1e-6,
) -> dict[str, Any]:
    """Evaluate Gaussian NB using only labels settled by each fold cutoff."""
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("feature_names must be non-empty and unique")
    if isinstance(min_train_size, bool) or min_train_size < 2:
        raise ValueError("min_train_size must be at least 2")
    if isinstance(test_cutoffs, bool) or test_cutoffs < 1:
        raise ValueError("test_cutoffs must be positive")
    step = test_cutoffs if step_cutoffs is None else step_cutoffs
    if isinstance(step, bool) or step < 1:
        raise ValueError("step_cutoffs must be positive")
    if not math.isfinite(variance_smoothing) or variance_smoothing <= 0:
        raise ValueError("variance_smoothing must be positive and finite")

    items = [dict(row) for row in rows]
    if not items:
        raise ValueError("at least one research row is required")
    cutoffs = sorted({_time(row.get("forecast_at")) for row in items})
    for row in items:
        forecast, resolved = _time(row.get("forecast_at")), _time(row.get("resolved_at"))
        if forecast >= resolved:
            raise ValueError("forecast_at must precede resolved_at")
        label = row.get("probability_label_yes")
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError("probability_label_yes must be 0 or 1")
        _vector(row, names)

    predictions, folds = [], []
    skipped_single_class_folds = 0
    for start in range(0, len(cutoffs), step):
        window = cutoffs[start:start + test_cutoffs]
        if len(window) < test_cutoffs:
            break
        cutoff = window[0]
        training = [row for row in items if _time(row["resolved_at"]) <= cutoff]
        if len(training) < min_train_size:
            continue
        if len({row["probability_label_yes"] for row in training}) < 2:
            skipped_single_class_folds += 1
            continue
        model = _fit(training, names, variance_smoothing)
        testing = [row for row in items if _time(row["forecast_at"]) in window]
        for row in testing:
            raw = row.get("market_yes_mid")
            predictions.append({
                "market_ticker": row.get("market_ticker"),
                "event_ticker": row.get("event_ticker"),
                "category": row.get("category"),
                "series_ticker": row.get("series_ticker"),
                "forecast_at": row["forecast_at"],
                "resolved_at": row["resolved_at"],
                "outcome_yes": int(row["probability_label_yes"]),
                "model_probability": _predict(row, names, model),
                "market_yes_mid": float(raw) if raw is not None else None,
                "market_yes_bid": row.get("market_yes_bid"),
                "market_yes_ask": row.get("market_yes_ask"),
                "market_no_bid": row.get("market_no_bid"),
                "market_no_ask": row.get("market_no_ask"),
                "market_yes_bid_size": row.get("market_yes_bid_size"),
                "market_yes_ask_size": row.get("market_yes_ask_size"),
                "market_no_bid_size": row.get("market_no_bid_size"),
                "market_no_ask_size": row.get("market_no_ask_size"),
            })
        folds.append({
            "test_start": window[0].isoformat(),
            "test_end": window[-1].isoformat(),
            "training_rows": len(training),
            "prediction_rows": len(testing),
        })
    if not folds:
        raise ValueError("no valid folds: add more forecast cutoffs and matured training outcomes")
    return {
        "folds": folds,
        "prediction_rows": predictions,
        "model_features": list(names),
        "model_family": "gaussian_naive_bayes",
        "paper_only": True,
        "live_trading": False,
        "execution_simulated": False,
        "skipped_single_class_folds": skipped_single_class_folds,
    }
