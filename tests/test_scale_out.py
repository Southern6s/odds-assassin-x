import unittest

from engine.scale_out import ScaleOutLevel, simulate_scale_out, validate_scale_out_plan


def quote(minute, bid, size):
    return {"timestamp": f"2026-01-01T00:{minute:02d}:00+00:00",
            "bid": bid, "bid_size": size}


class ScaleOutTests(unittest.TestCase):
    def setUp(self):
        self.plan = (
            ScaleOutLevel(0.05, 0.50, "secure_half"),
            ScaleOutLevel(0.15, 0.25, "secure_quarter"),
        )

    def test_staged_exits_secure_profit_and_leave_runner(self):
        result = simulate_scale_out(
            initial_contracts=100, entry_price=0.10,
            quotes=[quote(1, 0.25, 100), quote(2, 0.30, 100)],
            levels=self.plan, entry_fee_per_contract=0.01,
            exit_fee_per_contract=0.01, slippage_per_contract=0.01,
        )
        self.assertEqual(result["contracts_closed"], 75)
        self.assertEqual(result["contracts_remaining"], 25)
        self.assertEqual(result["completed_levels"], ["secure_half", "secure_quarter"])
        self.assertAlmostEqual(result["realized_net_pnl"], 10.25)
        self.assertTrue(result["paper_only"])
        self.assertFalse(result["live_trading"])

    def test_displayed_bid_depth_limits_each_fill_and_pending_tier_retries(self):
        result = simulate_scale_out(
            initial_contracts=10, entry_price=0.10,
            quotes=[quote(1, 0.30, 2), quote(2, 0.30, 3)],
            levels=(ScaleOutLevel(0.05, 0.50, "half"),),
        )
        self.assertEqual(result["contracts_closed"], 5)
        self.assertEqual(result["contracts_remaining"], 5)
        self.assertEqual([fill["contracts"] for fill in result["fills"]], [2, 3])
        self.assertEqual(result["completed_levels"], ["half"])

    def test_does_not_trigger_on_gross_profit_that_disappears_after_costs(self):
        result = simulate_scale_out(
            initial_contracts=10, entry_price=0.10,
            quotes=[quote(1, 0.20, 10)],
            levels=(ScaleOutLevel(0.05, 0.50, "half"),),
            entry_fee_per_contract=0.02, exit_fee_per_contract=0.02,
            slippage_per_contract=0.02,
        )
        self.assertEqual(result["contracts_closed"], 0)
        self.assertEqual(result["pending_levels"], ["half"])

    def test_later_tier_can_fill_after_first_tier_and_preserve_runner(self):
        result = simulate_scale_out(
            initial_contracts=8, entry_price=0.10,
            quotes=[quote(1, 0.20, 8), quote(2, 0.30, 8)],
            levels=(ScaleOutLevel(0.05, 0.50, "half"),
                    ScaleOutLevel(0.15, 0.25, "quarter")),
        )
        self.assertEqual(result["contracts_closed"], 6)
        self.assertEqual(result["contracts_remaining"], 2)

    def test_rejects_overlapping_or_unsorted_plans(self):
        with self.assertRaises(ValueError):
            validate_scale_out_plan((ScaleOutLevel(0.1, 0.7), ScaleOutLevel(0.2, 0.4)))
        with self.assertRaises(ValueError):
            validate_scale_out_plan((ScaleOutLevel(0.2, 0.2), ScaleOutLevel(0.1, 0.2)))

    def test_rejects_out_of_order_quotes(self):
        with self.assertRaises(ValueError):
            simulate_scale_out(
                initial_contracts=2, entry_price=0.1,
                quotes=[quote(2, 0.3, 2), quote(1, 0.4, 2)],
                levels=self.plan,
            )


if __name__ == "__main__":
    unittest.main()
