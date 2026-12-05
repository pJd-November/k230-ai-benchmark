import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import serial
from kbench.config import ConfigError
from kbench.export import export_onnx
from kbench.preflight import validate_board_info, check_board
from kbench.transport.serial_canmv import SerialCanMVError


class PreflightTests(unittest.TestCase):
    def test_canmv_statvfs_zero_placeholder_fields(self):
        info = validate_board_info({"statvfs": [512, 0, 1023440, 63952, 0], "python": "v1.3"}, 1000, "v1.3")
        self.assertEqual(info["free_bytes"], 32743424)

    def test_standard_statvfs_zero_available_is_not_free(self):
        with self.assertRaises(SerialCanMVError):
            validate_board_info({"statvfs": [4096, 4096, 10000, 9000, 0], "python": "v1.3"}, 1000, "v1.3")

    def test_write_timeout_closes_port_and_reports_code(self):
        connection = Mock()
        connection.write.side_effect = serial.SerialTimeoutException("Write timeout")
        with patch("serial.Serial", return_value=connection):
            with self.assertRaises(SerialCanMVError) as error:
                check_board("COM3", 1000, "v1.3")
        self.assertEqual(error.exception.code, "SERIAL_WRITE_TIMEOUT")
        connection.close.assert_called_once()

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
