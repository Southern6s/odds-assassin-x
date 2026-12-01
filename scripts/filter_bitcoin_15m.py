"""Filter a Kalshi snapshot JSONL file into an auditable BTC 15m cohort report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from engine.bitcoin_contracts import assess_bitcoin_15m_market


def build_cohort_report(input_path: str | Path) -> dict[str, Any]:
    decisions = []
    with Path(input_path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"line {line_number} must be a JSON object")
            market = record.get("raw")
            if not isinstance(market, dict):
                market = record.get("market")
            if not isinstance(market, dict):
                raise ValueError(f"line {line_number} has no raw/market object")
            decision = assess_bitcoin_15m_market(market)
            decision["source_line"] = line_number
            decision["captured_at"] = record.get("captured_at")
            decisions.append(decision)

    eligible = [item for item in decisions if item["eligible"]]
    return {
        "scope": "bitcoin_only_kalshi_15m",
        "input": str(input_path),
        "scanned": len(decisions),
        "eligible_count": len(eligible),
        "opt_out_count": len(decisions) - len(eligible),
        "eligible_tickers": [item["ticker"] for item in eligible],
        "decisions": decisions,
        "paper_only": True,
        "live_trading": False,
        "note": "Eligibility only; this report is not a forecast or profitability claim.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a fail-closed Kalshi BTC 15m cohort report")
    parser.add_argument("--input", required=True, help="Kalshi snapshot JSONL")
    parser.add_argument("--output", default="bitcoin_15m_cohort.json")
    args = parser.parse_args(argv)
    try:
        report = build_cohort_report(args.input)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"BTC cohort filtering failed: {exc}\n")
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "decisions"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
