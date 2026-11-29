"""Point-in-time, paper-only inference for synchronized Kalshi shadow records.

This module deliberately emits forecasts only when a category has passed the
out-of-sample category gate and enough matured, two-class training data exists.
It never submits orders or infers an edge from the probability alone.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Iterable, Mapping

from .logistic_model import fit_logistic_model


def _utc(value: Any, field: str) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _category_status(report: Mapping[str, Any], category: Any) -> str:
    if not isinstance(category, str) or not category.strip():
        return "OPT_OUT"
    for item in report.get("category_leaderboard", []):
        if item.get("category") == category.strip():
            return str(item.get("status", "OPT_OUT"))
    return "OPT_OUT"


def forecast_shadow_records(
    training_rows: Iterable[Mapping[str, Any]],
    shadow_records: Iterable[Mapping[str, Any]],
    feature_names: Iterable[str],
    category_report: Mapping[str, Any],
    *,
    min_training_rows: int = 100,
) -> list[dict[str, Any]]:
    """Attach a point-in-time logistic forecast to each eligible shadow record.

    The logistic fitter independently filters labels to resolved_at <= the
    record's captured_at cutoff. Missing features, unknown categories, stale
    or malformed timestamps, and insufficient/two-class failures fail closed.
    """
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("feature_names must be non-empty and unique")
    if min_training_rows < 2:
        raise ValueError("min_training_rows must be at least 2")
    history = list(training_rows)
    results: list[dict[str, Any]] = []

    for source in shadow_records:
        record = dict(source)
        captured = _utc(record.get("captured_at"), "captured_at")
        category = (record.get("market") or {}).get("category")
        status = _category_status(category_report, category)
        record.update({
            "paper_only": True,
            "live_trading": False,
            "model_probability_yes": None,
            "forecast_status": "opt_out_category",
            "category_status": status,
            "model_version": "regularized_logistic_v1",
            "training_cutoff": captured.isoformat(),
            "training_rows": 0,
            "feature_names": list(names),
        })
        if status != "PAPER_RESEARCH_ELIGIBLE":
            results.append(record)
            continue
        try:
            model = fit_logistic_model(
                history, names, as_of=captured,
                min_training_rows=min_training_rows,
            )
            probability = model.predict_probability(record)
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("model returned invalid probability")
        except (ValueError, TypeError, OverflowError) as exc:
            record["forecast_status"] = "opt_out_training_or_feature_failure"
            record["forecast_reason"] = str(exc)
            results.append(record)
            continue

        record.update({
            "model_probability_yes": probability,
            "forecast_status": "forecast_generated_paper_only",
            "training_rows": model.training_rows,
            "training_yes_rate": model.training_yes_rate,
            "model_fitted_at": model.fitted_at,
            "model_coefficients": list(model.coefficients),
            "model_intercept": model.intercept,
        })
        quote = record.get("quote") or {}
        bid, ask = quote.get("yes_bid"), quote.get("yes_ask")
        try:
            bid_value, ask_value = float(bid), float(ask)
            if (not math.isfinite(bid_value) or not math.isfinite(ask_value)
                    or not 0 <= bid_value <= ask_value <= 1):
                raise ValueError
            record["market_yes_mid"] = (bid_value + ask_value) / 2
            record["model_minus_market_mid"] = probability - record["market_yes_mid"]
        except (TypeError, ValueError):
            record["market_yes_mid"] = None
            record["model_minus_market_mid"] = None
            record["quote_comparison_status"] = "missing_or_invalid_two_sided_yes_quote"
        results.append(record)
    return results
