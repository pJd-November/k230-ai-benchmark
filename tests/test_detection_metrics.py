import tempfile
import unittest
from pathlib import Path

from kbench.metrics.detection import evaluate_detection, load_yolo_labels


class DetectionMetricsTests(unittest.TestCase):
    def test_perfect_predictions_score_one(self):
        target = {"class_id": 0, "x": 10.0, "y": 20.0, "w": 30.0, "h": 40.0}
        prediction = {**target, "score": 0.9}
        metrics = evaluate_detection(
            {"one.png": [prediction]},
            {"one.png": [target]},
            class_count=1,
        )
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["map50"], 1.0)
        self.assertAlmostEqual(metrics["map50_95"], 1.0)

    def test_duplicate_prediction_is_false_positive(self):
        target = {"class_id": 0, "x": 0.0, "y": 0.0, "w": 10.0, "h": 10.0}
        predictions = [
            {**target, "score": 0.9},
            {**target, "score": 0.8},
        ]
        metrics = evaluate_detection(
            {"one.png": predictions},
            {"one.png": [target]},
            class_count=1,
        )
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 1.0)

    def test_loads_normalized_yolo_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one.txt"
            path.write_text("0 0.5 0.5 0.25 0.5\n", encoding="utf-8")
            labels = load_yolo_labels(path, 800, 480)
        self.assertEqual(len(labels), 1)
        self.assertAlmostEqual(labels[0]["x"], 300.0)
        self.assertAlmostEqual(labels[0]["y"], 120.0)
        self.assertAlmostEqual(labels[0]["w"], 200.0)
        self.assertAlmostEqual(labels[0]["h"], 240.0)


if __name__ == "__main__":
    unittest.main()
