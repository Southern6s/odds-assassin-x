import unittest

from agents.evaluate_agent import run_benchmark


class AgentBenchmarkTests(unittest.TestCase):
    def test_offline_regression_benchmark_passes_all_invariants(self):
        result = run_benchmark()
        self.assertEqual(result["benchmark"], "odds_assassin_agent_offline_regression_v1")
        self.assertEqual(result["passed"], result["total"])
        self.assertEqual(result["pass_rate"], 1.0)
        self.assertGreaterEqual(result["total"], 5)
        self.assertTrue(all(item["passed"] for item in result["checks"]))

    def test_benchmark_discloses_its_scope(self):
        result = run_benchmark()
        self.assertIn("not model reasoning quality", result["scope"])


if __name__ == "__main__":
    unittest.main()
