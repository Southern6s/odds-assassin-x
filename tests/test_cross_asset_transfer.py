from datetime import datetime, timedelta, timezone
import unittest

from engine.cross_asset_transfer import build_cross_asset_context


UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def bars(values, *, start=BASE, seconds=60):
    return [
        {
            "timestamp": (start + timedelta(seconds=seconds * index)).isoformat(),
            "close": value,
        }
        for index, value in enumerate(values)
    ]


class CrossAssetTransferTests(unittest.TestCase):
    def test_builds_btc_and_peer_context(self):
        data = {
            "BTC-USD": bars([100, 101, 102, 103, 104, 105]),
            "NQ=F": bars([200, 202, 204, 206, 208, 210]),
            "ETH-USD": bars([50, 51, 52, 53, 54, 55]),
        }
        result = build_cross_asset_context(
            data,
            as_of=BASE + timedelta(minutes=5),
            context_symbols=("NQ=F", "ETH-USD"),
            return_windows=(1, 3),
            correlation_window=5,
            max_staleness_seconds=60,
        )
        self.assertEqual(result["feature_cross_asset_status"], "ready_for_research")
        self.assertAlmostEqual(result["feature_btc_return_1"], 105 / 104 - 1)
        self.assertAlmostEqual(result["feature_peer_nq_f_return_1"], 210 / 208 - 1)
        self.assertEqual(result["feature_peer_nq_f_status"], "fresh")
        self.assertIsNotNone(result["feature_peer_nq_f_corr_btc"])

    def test_future_bars_are_excluded(self):
        data = {
            "BTC-USD": bars([100, 101, 102, 103]),
            "ETH-USD": bars([50, 51, 52, 1000]),
        }
        result = build_cross_asset_context(
            data,
            as_of=BASE + timedelta(minutes=2),
            context_symbols=("ETH-USD",),
            return_windows=(1,),
            max_staleness_seconds=60,
        )
        self.assertAlmostEqual(result["feature_peer_eth_usd_return_1"], 52 / 51 - 1)
        self.assertEqual(
            result["feature_peer_eth_usd_latest_at"],
            (BASE + timedelta(minutes=2)).isoformat(),
        )

    def test_stale_peer_is_not_used(self):
        data = {
            "BTC-USD": bars([100, 101, 102]),
            "NQ=F": bars([200, 201], seconds=60),
        }
        result = build_cross_asset_context(
            data,
            as_of=BASE + timedelta(minutes=2),
            context_symbols=("NQ=F",),
            return_windows=(1,),
            max_staleness_seconds=30,
        )
        self.assertEqual(result["feature_peer_nq_f_status"], "stale")
        self.assertIsNone(result["feature_peer_nq_f_return_1"])
        self.assertIsNone(result["feature_peer_nq_f_corr_btc"])

    def test_missing_peer_is_explicit(self):
        data = {"BTC-USD": bars([100, 101, 102])}
        result = build_cross_asset_context(
            data,
            as_of=BASE + timedelta(minutes=2),
            context_symbols=("SOL-USD",),
            return_windows=(1,),
        )
        self.assertEqual(result["feature_peer_sol_usd_status"], "missing")
        self.assertIsNone(result["feature_peer_sol_usd_return_1"])

    def test_measures_peer_lead_lag_without_future_bars(self):
        import math

        peer_returns = [0.01, -0.02, 0.03, -0.01, 0.02, -0.03]
        btc_returns = [0.0] + peer_returns[:-1]

        def prices(returns):
            values = [100.0]
            for value in returns:
                values.append(values[-1] * math.exp(value))
            return values

        data = {
            "BTC-USD": bars(prices(btc_returns)),
            "NQ=F": bars(prices(peer_returns)),
        }
        result = build_cross_asset_context(
            data,
            as_of=BASE + timedelta(minutes=6),
            context_symbols=("NQ=F",),
            return_windows=(1,),
            correlation_window=6,
            max_staleness_seconds=60,
        )
        self.assertAlmostEqual(
            result["feature_peer_nq_f_lead_corr_btc_next_aligned"], 1.0
        )
        self.assertAlmostEqual(
            result["feature_peer_nq_f_lead_corr_btc_lag_1_aligned"], 1.0
        )
        self.assertEqual(result["feature_peer_nq_f_lead_lag_observations"], 5)
        self.assertEqual(result["feature_peer_nq_f_lead_lag_observations_2"], 4)
        self.assertIsNotNone(
            result["feature_peer_nq_f_relative_realized_volatility"]
        )

    def test_multi_horizon_lag_two_detects_peer_lead(self):
        import math

        peer_returns = [0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.04]
        btc_returns = [0.0, 0.0] + peer_returns[:-2]

        def prices(returns):
            values = [100.0]
            for value in returns:
                values.append(values[-1] * math.exp(value))
            return values

        result = build_cross_asset_context(
            {
                "BTC-USD": bars(prices(btc_returns)),
                "NQ=F": bars(prices(peer_returns)),
            },
            as_of=BASE + timedelta(minutes=7),
            context_symbols=("NQ=F",),
            return_windows=(1,),
            correlation_window=7,
            lead_lags=(1, 2, 3),
            max_staleness_seconds=60,
        )
        self.assertAlmostEqual(
            result["feature_peer_nq_f_lead_corr_btc_lag_2_aligned"], 1.0
        )
        self.assertEqual(
            result["feature_peer_nq_f_lead_lag_observations_2"], 5
        )

    def test_rejects_invalid_lead_lags(self):
        with self.assertRaisesRegex(ValueError, "lead_lags"):
            build_cross_asset_context(
                {
                    "BTC-USD": bars([100, 101, 102, 103]),
                    "ETH-USD": bars([50, 51, 52, 53]),
                },
                as_of=BASE + timedelta(minutes=3),
                context_symbols=("ETH-USD",),
                return_windows=(1,),
                lead_lags=(1, 0),
            )

    def test_rejects_duplicate_timestamps(self):
        duplicate = bars([100, 101])
        duplicate.append(dict(duplicate[-1]))
        with self.assertRaisesRegex(ValueError, "duplicate timestamps"):
            build_cross_asset_context(
                {"BTC-USD": duplicate, "ETH-USD": bars([50, 51])},
                as_of=BASE + timedelta(minutes=1),
                context_symbols=("ETH-USD",),
                return_windows=(1,),
            )

    def test_rejects_naive_as_of(self):
        with self.assertRaisesRegex(ValueError, "timezone"):
            build_cross_asset_context(
                {"BTC-USD": bars([100, 101]), "ETH-USD": bars([50, 51])},
                as_of=datetime(2026, 1, 1, 0, 1),
                context_symbols=("ETH-USD",),
                return_windows=(1,),
            )


if __name__ == "__main__":
    unittest.main()
