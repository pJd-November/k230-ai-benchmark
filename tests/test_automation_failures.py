import json
import tempfile
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kbench.automation import AutomationError, verify_board_results
from kbench.transport.mtp_windows import (
    MTPError, WindowsCanMVMTP, parse_helper_result, select_single_device,
)
from kbench.transport.serial_canmv import CanMVSerialRunner, SerialCanMVError


class _FakeSerial:
    def __init__(self, lines):
        self.lines = list(lines)
        self.closed = False

    def write(self, _data):
        return None

    def flush(self):
        return None

    def reset_input_buffer(self):
        return None

    def readline(self):
        return self.lines.pop(0) if self.lines else b""

    def close(self):
        self.closed = True


class AutomationFailureTests(unittest.TestCase):
    def test_silent_mtp_helper_is_killed_on_deadline(self):
        process = Mock()
        process.communicate.side_effect = [
            subprocess.TimeoutExpired("powershell", 31), ("", None)
        ]
        with patch("kbench.transport.mtp_windows.shutil.which", return_value="powershell"), \
             patch("kbench.transport.mtp_windows.subprocess.Popen", return_value=process):
            with self.assertRaises(MTPError) as caught:
                WindowsCanMVMTP(Path("helper.ps1"), timeout_seconds=1).probe()
        self.assertEqual(caught.exception.code, "MTP_HELPER_TIMEOUT")
        process.communicate.assert_any_call(timeout=31)
        process.kill.assert_called_once()
        self.assertEqual(process.communicate.call_count, 2)

    def test_mtp_zero_devices_has_stable_code(self):
        with self.assertRaises(MTPError) as caught:
            select_single_device([])
        self.assertEqual(caught.exception.code, "MTP_DEVICE_NOT_FOUND")

    def test_mtp_multiple_devices_has_stable_code(self):
        with self.assertRaises(MTPError) as caught:
            select_single_device([{"name": "CanMV"}, {"name": "CanMV"}])
        self.assertEqual(caught.exception.code, "MTP_MULTIPLE_DEVICES")

    def test_deployment_timeout_is_propagated(self):
        line = (
            'KBENCH_MTP_RESULT {"status":"error","code":"MTP_DEPLOY_TIMEOUT",'
            '"message":"copy timed out"}'
        )
        with self.assertRaises(MTPError) as caught:
            parse_helper_result([line], 1)
        self.assertEqual(caught.exception.code, "MTP_DEPLOY_TIMEOUT")

    def test_serial_occupied_has_stable_code(self):
        def occupied(**_kwargs):
            raise OSError("access denied")

        runner = CanMVSerialRunner("COM3", serial_factory=occupied, sleep=lambda _: None)
        with self.assertRaises(SerialCanMVError) as caught:
            runner.run("/sdcard/kbench_test")
        self.assertEqual(caught.exception.code, "SERIAL_PORT_BUSY")

    def test_board_explicit_failure_is_detected(self):
        connection = _FakeSerial([b"KBENCH_BATCH_FAILED ValueError bad manifest\r\n"])
        runner = CanMVSerialRunner(
            "COM3",
            serial_factory=lambda **_kwargs: connection,
            sleep=lambda _: None,
        )
        with self.assertRaises(SerialCanMVError) as caught:
            runner.run("/sdcard/kbench_test")
        self.assertEqual(caught.exception.code, "BOARD_REPORTED_FAILURE")
        self.assertTrue(connection.closed)

    def test_board_result_hash_mismatch_is_rejected(self):
        manifest = {
            "model": {"sha256": "MODEL"},
            "images": [{"id": "one.jpg", "sha256": "EXPECTED"}],
        }
        events = [
            {"type": "system", "model_sha256": "MODEL"},
            {"type": "sample", "status": "ok", "id": "one.jpg", "sha256": "WRONG"},
            {"type": "summary", "status": "ok", "completed": 1, "failed": 0},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            results_path = root / "results.jsonl"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            results_path.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
            )
            with self.assertRaises(AutomationError) as caught:
                verify_board_results(results_path, manifest_path)
        self.assertEqual(caught.exception.code, "RESULT_HASH_MISMATCH")


if __name__ == "__main__":
    unittest.main()
