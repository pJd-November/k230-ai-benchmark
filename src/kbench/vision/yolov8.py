"""Dependency-light YOLOv8 detection decoding for exported ONNX outputs."""

from __future__ import annotations

from typing import Any

import numpy as np

from kbench.vision.preprocess import LetterboxTransform


def _as_candidates(output: np.ndarray) -> np.ndarray:
    array = np.asarray(output)
    if array.ndim == 3:
        if array.shape[0] != 1:
            raise ValueError("YOLOv8 decoder currently requires batch size 1")
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"expected a 2D/3D YOLO output, got shape {array.shape}")

    # Ultralytics exports [B, 4 + classes, anchors]. Accept the transposed
    # representation too, which is common after runtime-specific adapters.
    if array.shape[1] < 5 or (
        array.shape[0] >= 5 and array.shape[0] < array.shape[1]
    ):
        array = array.T
    if array.shape[1] < 5:
        raise ValueError(f"YOLOv8 detection output has too few channels: {array.shape}")
    return np.asarray(array, dtype=np.float32)


def box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    box_area = max(0.0, float(box[2] - box[0])) * max(
        0.0, float(box[3] - box[1])
    )
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = box_area + areas - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=np.float32),
        where=union > 0,
    )


def nms_indices(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> list[int]:
    if not 0 <= iou_threshold <= 1:
        raise ValueError("NMS IoU threshold must be between 0 and 1")
    if len(boxes_xyxy) != len(scores):
        raise ValueError("boxes and scores must have equal length")

    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        ious = box_iou_one_to_many(boxes_xyxy[current], boxes_xyxy[remaining])
        order = remaining[ious <= iou_threshold]
    return keep


def decode_yolov8_detection(
    output: np.ndarray,
    transform: LetterboxTransform,
    confidence_threshold: float,
    nms_iou_threshold: float,
    max_detections: int = 300,
) -> list[dict[str, Any]]:
    """Decode one exported YOLOv8 output into original-image xywh boxes."""

    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence threshold must be between 0 and 1")
    if max_detections <= 0:
        raise ValueError("max_detections must be positive")

    candidates = _as_candidates(output)
    class_scores = candidates[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(candidates)), class_ids]
    mask = scores >= confidence_threshold
    if not np.any(mask):
        return []

    xywh = candidates[mask, :4]
    scores = scores[mask]
    class_ids = class_ids[mask]
    boxes = np.empty_like(xywh, dtype=np.float32)
    boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2

    selected: list[int] = []
    for class_id in np.unique(class_ids):
        indices = np.flatnonzero(class_ids == class_id)
        for local_index in nms_indices(
            boxes[indices], scores[indices], nms_iou_threshold
        ):
            selected.append(int(indices[local_index]))
    selected.sort(key=lambda index: float(scores[index]), reverse=True)
    selected = selected[:max_detections]

    scale = transform.scale
    result: list[dict[str, Any]] = []
    for index in selected:
        x1 = (float(boxes[index, 0]) - transform.pad_left) / scale
        y1 = (float(boxes[index, 1]) - transform.pad_top) / scale
        x2 = (float(boxes[index, 2]) - transform.pad_left) / scale
        y2 = (float(boxes[index, 3]) - transform.pad_top) / scale
        x1 = min(max(x1, 0.0), float(transform.original_width))
        y1 = min(max(y1, 0.0), float(transform.original_height))
        x2 = min(max(x2, 0.0), float(transform.original_width))
        y2 = min(max(y2, 0.0), float(transform.original_height))
        if x2 <= x1 or y2 <= y1:
            continue
        result.append(
            {
                "x": x1,
                "y": y1,
                "w": x2 - x1,
                "h": y2 - y1,
                "class_id": int(class_ids[index]),
                "score": float(scores[index]),
            }
        )
    return result
