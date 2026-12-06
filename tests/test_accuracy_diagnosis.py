import copy
import runpy
from pathlib import Path
import numpy as np
import pytest
from kbench.vision.preprocess import truncate_rgb565


def test_resume_rejects_changed_hashes_and_duplicate_rows():
    namespace = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/diagnose_accuracy.py"))
    validate = namespace["validate_resume_inputs"]
    current = dict(samples=1, inputs={"one.png": {"image_sha256": "A", "label_sha256": "B"}},
                   config_sha256="C", onnx_sha256="D", kmodel_sha256="E",
                   board_jsonl_sha256="F", reference_jsonl_sha256="G", simulation_input="rgb565_truncated")
    validate(copy.deepcopy(current), current, [{"id": "one.png"}])
    changed = copy.deepcopy(current)
    changed["inputs"]["one.png"]["label_sha256"] = "CHANGED"
    with pytest.raises(ValueError, match="changed inputs"):
        validate(changed, current, [{"id": "one.png"}])
    with pytest.raises(ValueError, match="invalid captured sample IDs"):
        validate(current, current, [{"id": "one.png"}, {"id": "one.png"}])


def test_rgb565_zero_fills_bits_without_mutating_source():
    image = np.array([[[255, 255, 255], [7, 3, 7], [8, 4, 8]]], dtype=np.uint8)
    original = image.copy()
    actual = truncate_rgb565(image)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(actual, [[[248, 252, 248], [0, 0, 0], [8, 4, 8]]])
    with pytest.raises(ValueError):
        truncate_rgb565(image.astype(np.float32))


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
