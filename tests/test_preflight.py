import unittest
from pathlib import Path
from kbench.config import ConfigError
from kbench.export import export_onnx
from kbench.preflight import validate_board_info
from kbench.transport.serial_canmv import SerialCanMVError


class PreflightTests(unittest.TestCase):
    def test_low_space_rejected(self):
        with self.assertRaises(SerialCanMVError) as error:
            validate_board_info({"free_bytes": 100, "python": "CanMV v1.3"}, 1000, "v1.3")
        self.assertEqual(error.exception.code, "BOARD_SPACE_LOW")

    def test_wrong_firmware_rejected(self):
        with self.assertRaises(SerialCanMVError) as error:
            validate_board_info({"free_bytes": 100_000_000, "python": "CanMV v2"}, 1000, "v1.3")
        self.assertEqual(error.exception.code, "BOARD_FIRMWARE_MISMATCH")

    def test_version_not_falsely_claimed(self):
        info = validate_board_info({"free_bytes": 100_000_000, "python": "CanMV v1.3"}, 1000, "v1.3")
        self.assertEqual(info["nncase_version"], "not independently detected")

    def test_missing_pt_rejected_before_importing_torch(self):
        with self.assertRaises(ConfigError):
            export_onnx(Path("missing.pt"), Path("unused.onnx"), Path("missing.jpg"))
