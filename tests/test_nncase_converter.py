import tempfile
import unittest
from pathlib import Path

import numpy as np

from kbench.converter.nncase import (
    letterbox_rgb,
    select_calibration_images,
)


class NncaseConverterTests(unittest.TestCase):
    def test_letterbox_preserves_rgb_and_centers_padding(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[:, :, 0] = 255
        result = letterbox_rgb(image, (320, 320), 114)

        self.assertEqual(result.shape, (320, 320, 3))
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result[:80] == 114))
        self.assertTrue(np.all(result[80:240, :, 0] == 255))
        self.assertTrue(np.all(result[80:240, :, 1:] == 0))
        self.assertTrue(np.all(result[240:] == 114))

    def test_top_left_letterbox_matches_canmv_geometry(self):
        image = np.zeros((480, 800, 3), dtype=np.uint8)
        image[:, :, 1] = 255
        result = letterbox_rgb(image, (320, 320), 114, "top_left")

        self.assertEqual(result.shape, (320, 320, 3))
        self.assertTrue(np.all(result[:192, :, 1] == 255))
        self.assertTrue(np.all(result[:192, :, (0, 2)] == 0))
        self.assertTrue(np.all(result[192:] == 114))

    def test_calibration_selection_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(10):
                (root / f"{index:02d}.png").touch()
            first = select_calibration_images(root, 4, 42)
            second = select_calibration_images(root, 4, 42)
            different = select_calibration_images(root, 4, 43)

            self.assertEqual(first, second)
            self.assertNotEqual(first, different)
            self.assertEqual(first, sorted(first))

    def test_calibration_count_cannot_exceed_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.png").touch()
            with self.assertRaises(ValueError):
                select_calibration_images(root, 2, 42)


if __name__ == "__main__":
    unittest.main()
