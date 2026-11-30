import unittest
from datetime import datetime, timezone

from engine.tennis_features import build_tennis_pre_match_features


class TennisFeatureTests(unittest.TestCase):
    def setUp(self):
        self.matches = []
        for day in range(12):
            winner = "A" if day % 2 == 0 else "B"
            self.matches.append({
                "completed_at": f"2026-01-{day + 1:02d}T12:00:00Z",
                "player1_id": "A", "player2_id": "B",
                "winner_id": winner, "surface": "Hard",
            })

    def test_surface_elo_and_form_use_only_completed_prior_matches(self):
        future = {
            "completed_at": "2026-02-01T12:00:00Z",
            "player1_id": "A", "player2_id": "B",
            "winner_id": "A", "surface": "Hard",
        }
        result = build_tennis_pre_match_features(
            self.matches + [future], player_a_id="A", player_b_id="B",
            surface="hard",
            match_start=datetime(2026, 1, 13, tzinfo=timezone.utc),
            min_surface_matches=5,
        )
        self.assertEqual(result["feature_tennis_history_matches"], 12)
        self.assertEqual(result["feature_tennis_status"], "ready_for_research")
        self.assertAlmostEqual(result["feature_tennis_a_recent_win_rate"], 0.5)
        self.assertLess(result["feature_tennis_surface_elo_expected_a"], 0.5)
        self.assertGreater(result["feature_tennis_surface_elo_expected_a"], 0.45)

    def test_match_at_target_start_is_excluded_and_surface_gate_fails_closed(self):
        result = build_tennis_pre_match_features(
            self.matches[:2], player_a_id="A", player_b_id="B",
            surface="clay",
            match_start=datetime(2026, 1, 3, 12, tzinfo=timezone.utc),
            min_surface_matches=2,
        )
        self.assertEqual(result["feature_tennis_history_matches"], 2)
        self.assertEqual(
            result["feature_tennis_status"], "opt_out_insufficient_surface_history"
        )

    def test_rejects_invalid_match_winner(self):
        bad = dict(self.matches[0], winner_id="C")
        with self.assertRaisesRegex(ValueError, "winner"):
            build_tennis_pre_match_features(
                [bad], player_a_id="A", player_b_id="B", surface="hard",
                match_start=datetime(2026, 2, 1, tzinfo=timezone.utc),
            )


if __name__ == "__main__":
    unittest.main()
