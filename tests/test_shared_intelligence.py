import unittest
from engine.shared_intelligence import KnowledgeLibrary, PageHinkley, ReplayMemory, SharedLesson, SkillLedger


class SharedIntelligenceTests(unittest.TestCase):
    def test_skill_ledger_requires_matured_oos_and_scores_vs_baseline(self):
        ledger = SkillLedger(minimum_observations=3)
        with self.assertRaises(ValueError):
            ledger.record("a", .7, 1, .5, matured=False, out_of_sample=True)
        for _ in range(3):
            ledger.record("a", .8, 1, .5, matured=True, out_of_sample=True)
        result = ledger.snapshot("a")
        self.assertEqual(result.observations, 3)
        self.assertGreater(result.brier_skill_vs_baseline, 0)
        self.assertEqual(result.status, "RESEARCH_STRONG")

    def test_weak_model_is_restricted(self):
        ledger = SkillLedger(minimum_observations=2)
        for _ in range(2):
            ledger.record("weak", .1, 1, .5, matured=True, out_of_sample=True)
        self.assertEqual(ledger.snapshot("weak").status, "RESTRICTED")

    def test_library_shares_only_validated_general_methods(self):
        library = KnowledgeLibrary(minimum_observations=10)
        lesson = SharedLesson("ewc-v1", "continual_learning", "Preserve important weights",
                              ("equities", "crypto"), 20, .02, "walk-forward-report-1", True)
        library.publish(lesson)
        self.assertEqual(library.for_team(consumer_domain="btc"), [lesson])
        with self.assertRaises(ValueError):
            library.publish(SharedLesson("btc-weights", "weights", "Copy BTC weights",
                ("btc",), 20, .02, "report-2", True, target_scope="btc_specific"))

    def test_library_rejects_unproven_lesson(self):
        library = KnowledgeLibrary(minimum_observations=10)
        with self.assertRaises(ValueError):
            library.publish(SharedLesson("guess", "feature", "Untested", ("nasdaq",),
                                         5, .5, "none", False))

    def test_replay_memory_is_bounded_and_filterable(self):
        memory = ReplayMemory(3, seed=7)
        for i in range(20):
            memory.add({"timestamp": i, "regime": "volatile" if i % 2 else "calm"})
        self.assertEqual(len(memory), 3)
        self.assertTrue(all(x["regime"] == "volatile" for x in memory.sample(10, regime="volatile")))

    def test_page_hinkley_detects_persistent_error_shift(self):
        detector = PageHinkley(delta=0.0, threshold=.2)
        self.assertFalse(any(detector.update(.01) for _ in range(10)))
        self.assertTrue(any(detector.update(.5) for _ in range(10)))

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            ReplayMemory(0)
        with self.assertRaises(ValueError):
            PageHinkley(threshold=0)


if __name__ == "__main__":
    unittest.main()
