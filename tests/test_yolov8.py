import unittest

import numpy as np

from kbench.vision.preprocess import LetterboxTransform
from kbench.vision.yolov8 import decode_yolov8_detection


class YoloV8DecoderTests(unittest.TestCase):
    def test_decodes_rescales_and_suppresses_overlaps(self):
        # [batch, 4 + one class, anchors]
        output = np.array(
            [
                [
                    [50.0, 51.0, 150.0],
                    [40.0, 41.0, 80.0],
                    [20.0, 20.0, 10.0],
                    [10.0, 10.0, 20.0],
                    [0.9, 0.8, 0.7],
                ]
            ],
            dtype=np.float32,
        )
        transform = LetterboxTransform(
            original_width=400,
            original_height=200,
            target_width=200,
            target_height=200,
            resized_width=200,
            resized_height=100,
            scale=0.5,
            pad_left=0,
            pad_top=0,
            pad_right=0,
            pad_bottom=100,
            alignment="top_left",
        )

        result = decode_yolov8_detection(output, transform, 0.25, 0.5)

        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0]["x"], 80.0)
        self.assertAlmostEqual(result[0]["y"], 70.0)
        self.assertAlmostEqual(result[0]["w"], 40.0)
        self.assertAlmostEqual(result[0]["h"], 20.0)
        self.assertEqual(result[0]["class_id"], 0)
        self.assertAlmostEqual(result[1]["x"], 290.0)
        self.assertAlmostEqual(result[1]["y"], 140.0)

    def test_rejects_invalid_output_shape(self):
        transform = LetterboxTransform(1, 1, 1, 1, 1, 1, 1.0, 0, 0, 0, 0, "center")
        with self.assertRaises(ValueError):
            decode_yolov8_detection(np.zeros((1, 4, 4)), transform, 0.25, 0.5)


if __name__ == "__main__":
    unittest.main()
