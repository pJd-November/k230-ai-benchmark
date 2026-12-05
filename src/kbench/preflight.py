"""Deployment checks that fail before copying files to the board."""

import json
import time
from pathlib import Path

from kbench.config import ConfigError
from kbench.reference.onnx_runtime import OnnxRuntimeRunner


def check_local(config, model):
    from kbench.converter.nncase import IMAGE_SUFFIXES
    from kbench.metrics.detection import load_yolo_labels
    import cv2
    import numpy as np

    root = config.source_path.parent.parent
    if config.model.task != "detection" or config.model.adapter != "ultralytics_yolov8_detect":
        raise ConfigError("Only YOLOv8 detection is supported")
    shape = config.model.input_shape
    if len(shape) != 4 or shape[:2] != (1, 3) or any(x % 32 for x in shape[2:]):
        raise ConfigError("Expected fixed [1,3,H,W], H/W divisible by 32")
    if not config.model.class_names:
        raise ConfigError("class_names must not be empty")
    if config.preprocess.get("letterbox_alignment") != "top_left":
        raise ConfigError("Board runner requires top_left letterbox")
    for key, expected in {"color": "RGB", "layout": "NCHW", "normalization": "0_1"}.items():
        if config.preprocess.get(key) != expected:
            raise ConfigError(f"preprocess.{key} must be {expected}")
    if config.compile.compiler_version != config.compile.runtime_version:
        raise ConfigError("nncase compiler/runtime versions differ")
    if not model.is_file() or model.read_bytes()[:4] != b"LDMK":
        raise ConfigError("Missing or invalid kmodel")
    profile = root / (config.compile.board_profile or "")
    if not profile.is_file():
        raise ConfigError("Missing board profile")
    if json.loads(profile.read_text(encoding="utf-8"))["firmware"]["nncase_runtime_version"] != config.compile.runtime_version:
        raise ConfigError("Board profile/runtime version mismatch")
    inputs = root / config.runtime.input
    images = sorted(p for p in inputs.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)[:config.runtime.repeat]
    if len(images) != config.runtime.repeat:
        raise ConfigError("Not enough validation images")
    sizes = set()
    for path in images:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ConfigError(f"Cannot decode {path.name}")
        height, width = img.shape[:2]
        sizes.add((width, height))
        labels = load_yolo_labels(root / config.metrics["labels_dir"] / (path.stem + ".txt"), width, height)
        if any(not 0 <= item["class_id"] < len(config.model.class_names) for item in labels):
            raise ConfigError(f"Label class out of range: {path.name}")
    if len(sizes) != 1:
        raise ConfigError("Board runner requires equal image sizes")
    import onnxruntime as ort
    session = ort.InferenceSession(str(root / config.model.source), providers=["CPUExecutionProvider"])
    ins, outs = session.get_inputs(), session.get_outputs()
    if len(ins) != 1 or ins[0].name != config.model.input_name or ins[0].shape != list(shape) or ins[0].type != "tensor(float)":
        raise ConfigError("ONNX input does not match configured float32 shape/name")
    if len(outs) != 1 or len(outs[0].shape) != 3 or outs[0].shape[1] != 4 + len(config.model.class_names):
        raise ConfigError("Expected YOLOv8 output [1,4+classes,N] without graph NMS")
    if config.model.output_names and list(config.model.output_names) != [outs[0].name]:
        raise ConfigError("ONNX output name mismatch")
    next(iter(OnnxRuntimeRunner().run(config, images[:1])))
    return {"status": "ok", "images": len(images), "onnx_input": ins[0].shape,
            "onnx_output": outs[0].shape, "kmodel_compatibility": "header only; real load still required"}


def validate_board_info(info, required_bytes, expected_version):
    from kbench.transport.serial_canmv import SerialCanMVError
    if "statvfs" in info:
        stats = info["statvfs"]
        if len(stats) < 5:
            raise SerialCanMVError("BOARD_STORAGE_INVALID", "Incomplete statvfs result")
        # DongshanPI CanMV RT-Smart returns frsize=bavail=0 but populates
        # bsize and bfree. Preserve normal bavail semantics on other systems.
        fallback = stats[1] == 0 and stats[4] == 0
        block_size = stats[1] or stats[0]
        blocks = stats[3] if fallback else stats[4]
        info = {**info, "free_bytes": block_size * blocks,
                "space_source": "bsize*bfree (CanMV fallback)" if fallback else "frsize*bavail"}
    required = required_bytes + max(8 * 1024 * 1024, required_bytes // 10)
    if info.get("free_bytes", -1) < required:
        raise SerialCanMVError("BOARD_SPACE_LOW", f"Need {required} bytes including safety margin")
    if expected_version and expected_version not in info.get("python", ""):
        raise SerialCanMVError("BOARD_FIRMWARE_MISMATCH", "CanMV version differs from board profile")
    return {**info, "required_bytes_with_margin": required,
            "nncase_version": "not independently detected"}


def check_board(port, required_bytes, expected_version, timeout=20):
    """Interrupt REPL and import required board libraries without deploying files."""
    import serial
    from kbench.transport.serial_canmv import SerialCanMVError
    try:
        connection = serial.Serial(port, 2_000_000, timeout=0.25, write_timeout=3)
    except (OSError, serial.SerialException) as exc:
        raise SerialCanMVError("SERIAL_PORT_BUSY", str(exc)) from exc
    try:
        connection.write(b"\x03\x03")
        connection.flush()
        time.sleep(1)
        connection.reset_input_buffer()
        command = (
            "import os,sys,json;import nncase_runtime;"
            "from libs.Utils import letterbox_pad_param,read_image;"
            "from libs.YOLO import YOLOv8;"
            "s=os.statvfs('/sdcard');"
            "print('KBENCH_PREFLIGHT '+json.dumps({'statvfs':s,'python':sys.version}))"
        )
        connection.write(command.encode() + b"\r\n")
        deadline = time.monotonic() + timeout
        tail = []
        while time.monotonic() < deadline:
            line = connection.readline().decode("utf-8", errors="replace").strip()
            tail.append(line)
            if line.startswith("KBENCH_PREFLIGHT "):
                return validate_board_info(json.loads(line.split(" ", 1)[1]), required_bytes, expected_version)
            if "ImportError:" in line:
                raise SerialCanMVError("BOARD_LIBRARY_MISSING", line)
        raise SerialCanMVError("BOARD_PREFLIGHT_TIMEOUT", "No valid reply: " + " ".join(tail[-10:]))
    except serial.SerialTimeoutException as exc:
        raise SerialCanMVError(
            "SERIAL_WRITE_TIMEOUT",
            "USB CDC write timed out; reset/reconnect the board and close other serial applications",
        ) from exc
    except serial.SerialException as exc:
        raise SerialCanMVError("SERIAL_IO_ERROR", str(exc)) from exc
    finally:
        connection.close()
