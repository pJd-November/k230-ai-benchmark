import copy
import runpy
from pathlib import Path


def test_rounding_ablation_preserves_selection_and_original():
    namespace = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/diagnose_accuracy.py"))
    predictions = {"one.png": [{"x": 1.2, "y": 2.8, "w": 3.1, "h": 4.9,
                                "score": 0.123456789, "class_id": 0}]}
    original = copy.deepcopy(predictions)
    rounded = namespace["round_boxes"](predictions)
    assert predictions == original
    assert rounded["one.png"][0] == {"x": 1, "y": 3, "w": 3, "h": 5,
                                      "score": 0.123456789, "class_id": 0}
    serialized = namespace["round_boxes"](predictions, scores=True)
    assert serialized["one.png"][0]["score"] == 0.123457
