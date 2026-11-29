"""Run leakage-safe, paper-only forecasts for synchronized shadow records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .shadow_features import attach_point_in_time_trade_features
from .shadow_inference import forecast_shadow_records


DEFAULT_FEATURES = (
    "trade_count", "contract_volume", "block_contract_volume", "yes_vwap",
    "no_vwap", "market_count", "yes_bid_contracts", "yes_ask_contracts",
    "no_bid_contracts", "no_ask_contracts",
)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: each row must be an object")
            rows.append(item)
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), sort_keys=True,
                                    allow_nan=False) + "\n")


def run_shadow_inference(
    training_rows: list[dict[str, Any]],
    shadow_records: list[dict[str, Any]],
    trade_snapshots: list[dict[str, Any]],
    category_report: dict[str, Any],
    *,
    market_catalog: list[dict[str, Any]] | None = None,
    feature_names: tuple[str, ...] = DEFAULT_FEATURES,
    min_training_rows: int = 100,
    max_feature_age_seconds: int = 86400,
) -> list[dict[str, Any]]:
    """Generate forecasts only from completed event buckets and matured labels."""
    market_to_event = {}
    for market in market_catalog or []:
        ticker, event = market.get("ticker"), market.get("event_ticker")
        if isinstance(ticker, str) and ticker and isinstance(event, str) and event:
            market_to_event[ticker] = event
    featured = attach_point_in_time_trade_features(
        shadow_records, trade_snapshots,
        max_feature_age_seconds=max_feature_age_seconds,
        market_to_event=market_to_event,
    )
    forecasts = forecast_shadow_records(
        training_rows, featured, feature_names, category_report,
        min_training_rows=min_training_rows,
    )
    for record in forecasts:
        if record.get("feature_status") != "completed_event_bucket_attached":
            record["model_probability_yes"] = None
            record["forecast_status"] = "opt_out_missing_point_in_time_features"
        record["paper_only"] = True
        record["live_trading"] = False
    return forecasts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-panel", required=True)
    parser.add_argument("--shadow-records", required=True)
    parser.add_argument("--trade-snapshots", required=True)
    parser.add_argument("--market-catalog", required=True,
                        help="Exchange market metadata covering all markets in each event")
    parser.add_argument("--category-report", required=True)
    parser.add_argument("--output", default="data/shadow_forecasts.jsonl")
    parser.add_argument("--min-training-rows", type=int, default=100)
    parser.add_argument("--max-feature-age-seconds", type=int, default=86400)
    args = parser.parse_args(argv)
    try:
        report = json.loads(Path(args.category_report).read_text(encoding="utf-8"))
        rows = run_shadow_inference(
            read_jsonl(args.training_panel), read_jsonl(args.shadow_records),
            read_jsonl(args.trade_snapshots), report,
            market_catalog=read_jsonl(args.market_catalog),
            min_training_rows=args.min_training_rows,
            max_feature_age_seconds=args.max_feature_age_seconds,
        )
        write_jsonl(args.output, rows)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"Shadow inference failed closed: {exc}\n")
    generated = sum(row.get("model_probability_yes") is not None for row in rows)
    summary = {
        "records": len(rows), "forecasts_generated": generated,
        "records_opted_out": len(rows) - generated,
        "paper_only": True, "live_trading": False, "output": args.output,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
