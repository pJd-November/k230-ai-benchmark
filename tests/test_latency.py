import unittest

from kbench.metrics.latency import summarize_latency


class LatencyTests(unittest.TestCase):
    def test_summary(self):
        summary = summarize_latency([1, 2, 3, 4, 5])
        self.assertEqual(summary["count"], 5)
        self.assertEqual(summary["mean_ms"], 3)
        self.assertEqual(summary["p50_ms"], 3)
        self.assertAlmostEqual(summary["p95_ms"], 4.8)

    def test_empty_samples_fail(self):
        with self.assertRaises(ValueError):
            summarize_latency([])

    def test_custom_percentiles_include_p90(self):
        summary = summarize_latency([1, 2, 3, 4, 5], (50, 90, 95, 99))
        self.assertAlmostEqual(summary["p90_ms"], 4.6)


if __name__ == "__main__":
    unittest.main()
