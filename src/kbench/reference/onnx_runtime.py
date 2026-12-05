"""ONNX Runtime reference inference for deterministic image datasets."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Iterable, Mapping

import numpy as np

from kbench.config import ExperimentConfig
from kbench.vision.preprocess import letterbox_rgb
from kbench.vision.yolov8 import decode_yolov8_detection


class OnnxRuntimeRunner:
    def __init__(self, providers: list[str] | None = None) -> None:
        self.providers = providers or ["CPUExecutionProvider"]

    def run(
        self,
        config: ExperimentConfig,
        samples: Iterable[Path],
    ) -> Iterable[Mapping[str, object]]:
        if config.model.adapter != "ultralytics_yolov8_detect":
            raise ValueError(
                "OnnxRuntimeRunner currently supports ultralytics_yolov8_detect only"
            )

        import cv2
        import onnxruntime as ort

        root = config.source_path.parent.parent
        source = Path(config.model.source)
        model_path = (source if source.is_absolute() else root / source).resolve()
        session = ort.InferenceSession(
            str(model_path),
            providers=self.providers,
        )
        target_height = config.model.input_shape[2]
        target_width = config.model.input_shape[3]
        padding_value = int(config.preprocess.get("padding_value", 114))
        alignment = str(config.preprocess.get("letterbox_alignment", "center"))
        confidence = float(config.metrics.get("confidence_threshold", 0.001))
        nms_iou = float(config.metrics.get("nms_iou_threshold", 0.7))
        max_detections = int(config.metrics.get("max_detections", 300))

        for sample in samples:
            started = time.perf_counter()
            encoded = np.fromfile(sample, dtype=np.uint8)
            bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"failed to decode reference image: {sample}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            padded, transform = letterbox_rgb(
                rgb,
                (target_height, target_width),
                padding_value,
                alignment,
            )
            tensor = np.ascontiguousarray(
                padded.transpose(2, 0, 1)[None, ...], dtype=np.float32
            )
            if config.preprocess.get("normalization") == "0_1":
                tensor /= 255.0
            preprocess_done = time.perf_counter()

            outputs = session.run(
                list(config.model.output_names) or None,
                {config.model.input_name: tensor},
            )
            inference_done = time.perf_counter()
            boxes = decode_yolov8_detection(
                outputs[0],
                transform,
                confidence,
                nms_iou,
                max_detections,
            )
            postprocess_done = time.perf_counter()
            yield {
                "id": sample.name,
                "path": sample.as_posix(),
                "image_width": transform.original_width,
                "image_height": transform.original_height,
                "pre_ms": (preprocess_done - started) * 1000,
                "infer_ms": (inference_done - preprocess_done) * 1000,
                "post_ms": (postprocess_done - inference_done) * 1000,
                "boxes": boxes,
            }
