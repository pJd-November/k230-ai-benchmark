"""Capture three real-board samples to a unique local run directory."""
import json
import shutil
import uuid
from pathlib import Path
from kbench.config import load_config
from kbench.deploy.canmv import prepare_canmv_batch
from kbench.preflight import check_local, check_board
from kbench.transport.mtp_windows import WindowsCanMVMTP
from kbench.transport.serial_canmv import discover_canmv_port, CanMVSerialRunner

root = Path(__file__).resolve().parents[1]
config = load_config(root / "experiments/steel_ball_mini.json")
name = "kbench_capture_" + uuid.uuid4().hex[:10]
output = root / "runs" / name
output.mkdir()
model = root / "examples/steel_ball/mini/models/steel_ball.kmodel"
check_local(config, model)
mtp = WindowsCanMVMTP(root / "scripts/canmv_mtp.ps1")
mtp.probe()
port = discover_canmv_port()
check_board(port, 12 * 1024 * 1024, "v1.3-32-g5c8a7fa")
bundle = prepare_canmv_batch(config, model, root / "work" / name, "/sdcard/" + name)
(bundle.root / "batch_runner.py").rename(bundle.root / "benchmark_core.py")
shutil.copy2(root / "device/canmv/capture_runner.py", bundle.root / "batch_runner.py")
shutil.copy2(bundle.manifest_path, output / "manifest.json")
mtp.deploy(bundle.root)
CanMVSerialRunner(port, timeout_seconds=120).run("/sdcard/" + name)
mtp.pull(name, output)
mtp.pull(name, output, "capture.bin")
print("CAPTURE_OUTPUT", output, flush=True)
