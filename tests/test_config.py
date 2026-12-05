import json
import tempfile
import unittest
from pathlib import Path

from kbench.config import ConfigError, load_config


class ConfigTests(unittest.TestCase):
    def test_example_config_loads(self):
        config = load_config(Path("experiments/mobilenetv2_int8.json"))
        self.assertEqual(config.model.task, "classification")
        self.assertEqual(config.model.input_shape, (1, 3, 224, 224))
        self.assertEqual(config.runtime.repeat, 500)

    def test_steel_ball_config_loads(self):
        config = load_config(Path("experiments/steel_ball_yolov8_int8.json"))
        self.assertEqual(config.model.task, "detection")
        self.assertEqual(config.model.adapter, "ultralytics_yolov8_detect")
        self.assertEqual(config.model.class_names, ("steel_ball",))
        self.assertEqual(config.model.input_shape, (1, 3, 320, 320))
        self.assertEqual(config.compile.compiler_version, "2.9.0")
        self.assertEqual(config.compile.runtime_version, "2.9.0")
        self.assertEqual(config.compile.board_profile, "boards/dongshanpi_k230.json")
        self.assertEqual(config.preprocess["letterbox_alignment"], "top_left")

    def test_repeat_must_be_positive(self):
        data = {
            "schema_version": 1,
            "experiment": {"name": "invalid"},
            "model": {
                "source": "model.onnx",
                "task": "classification",
                "input_shape": [1, 3, 224, 224],
            },
            "preprocess": {},
            "compile": {},
            "runtime": {"repeat": 0},
            "metrics": {},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
