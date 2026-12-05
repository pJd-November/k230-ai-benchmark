"""Export trusted standard Ultralytics detection checkpoints to checked ONNX."""

import importlib.metadata
import json
import shutil
import tempfile
from pathlib import Path

from kbench.config import ConfigError


def export_onnx(source: Path, output: Path, sample: Path, size=320, opset=17):
    if not source.is_file() or source.suffix.lower() != ".pt":
        raise ConfigError("Expected an existing trusted .pt checkpoint")
    if not sample.is_file():
        raise ConfigError("A real sample image is required")
    if size <= 0 or size % 32 or opset != 17:
        raise ConfigError("Current export contract requires size divisible by 32 and opset 17")
    output = output.resolve()
    manifest_path = output.with_suffix(".export.json")
    if output.suffix != ".onnx" or output.exists() or manifest_path.exists():
        raise ConfigError("Use a new .onnx output path; existing artifacts are never overwritten")
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO
    from kbench.converter.nncase import sha256_file
    from kbench.vision.preprocess import letterbox_rgb

    image = cv2.imdecode(np.fromfile(sample, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ConfigError("Cannot decode sample image")
    rgb, _ = letterbox_rgb(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (size, size), 114, "top_left")
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="kbench_export_", dir=output.parent) as tmp:
        checkpoint = Path(tmp) / "model.pt"
        shutil.copy2(source, checkpoint)
        model = YOLO(str(checkpoint))
        if model.task != "detect" or getattr(model.model, "end2end", False):
            raise ConfigError("Only standard non-end-to-end detection checkpoints are supported")
        names = model.names
        with torch.no_grad():
            raw = model.model.cpu().float().eval()(torch.from_numpy(tensor))
            expected = (raw[0] if isinstance(raw, (tuple, list)) else raw).detach().numpy()
        exported = Path(model.export(format="onnx", imgsz=size, opset=opset, dynamic=False,
                                     simplify=False, nms=False, batch=1, half=False, device="cpu"))
        onnx.checker.check_model(onnx.load(str(exported)))
        session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
        actual = session.run(None, {session.get_inputs()[0].name: tensor})[0]
        if actual.ndim != 3 or actual.shape[1] != 4 + len(names) or actual.shape != expected.shape:
            raise ConfigError("Output is not the supported YOLOv8 [1,4+classes,N] layout")
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ConfigError("Non-finite inference outputs")
        if not np.allclose(expected, actual, rtol=1e-3, atol=1e-3):
            raise ConfigError("PT/ONNX raw output comparison failed (rtol=atol=1e-3)")
        metadata = {
            "status": "ok", "source_sha256": sha256_file(source),
            "onnx_sha256": sha256_file(exported), "sample_sha256": sha256_file(sample),
            "input_shape": list(tensor.shape), "output_shape": list(actual.shape),
            "class_names": names, "opset": opset, "dynamic": False, "nms": False,
            "sample_max_abs_error": float(np.max(np.abs(expected - actual))),
            "validation": "one real image raw output comparison; not full accuracy validation",
            "versions": {p: importlib.metadata.version(p) for p in ("torch", "ultralytics", "onnx", "onnxruntime")},
        }
        shutil.copy2(exported, output)
        manifest_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata
