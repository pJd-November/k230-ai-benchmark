"""Single- and multi-class object-detection accuracy metrics."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


def load_yolo_labels(
    path: Path,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            raise ValueError(f"invalid YOLO label at {path}:{line_number}")
        class_id = int(parts[0])
        center_x, center_y, width, height = (float(value) for value in parts[1:])
        targets.append(
            {
                "class_id": class_id,
                "x": (center_x - width / 2) * image_width,
                "y": (center_y - height / 2) * image_height,
                "w": width * image_width,
                "h": height * image_height,
            }
        )
    return targets


def _xywh_to_xyxy(box: Mapping[str, Any]) -> np.ndarray:
    x = float(box["x"])
    y = float(box["y"])
    width = float(box["w"])
    height = float(box["h"])
    return np.array([x, y, x + width, y + height], dtype=np.float64)


def box_iou(box_a: Mapping[str, Any], box_b: Mapping[str, Any]) -> float:
    a = _xywh_to_xyxy(box_a)
    b = _xywh_to_xyxy(box_b)
    intersection_width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    intersection_height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = intersection_width * intersection_height
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _match_predictions(
    predictions: list[tuple[str, Mapping[str, Any]]],
    targets: Mapping[str, list[Mapping[str, Any]]],
    class_id: int,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    matched: dict[str, set[int]] = defaultdict(set)
    true_positive = np.zeros(len(predictions), dtype=np.float64)
    false_positive = np.zeros(len(predictions), dtype=np.float64)
    for index, (image_id, prediction) in enumerate(predictions):
        candidates = targets.get(image_id, [])
        best_index = -1
        best_iou = iou_threshold
        for target_index, target in enumerate(candidates):
            if int(target["class_id"]) != class_id:
                continue
            if target_index in matched[image_id]:
                continue
            iou = box_iou(prediction, target)
            if iou >= best_iou:
                best_iou = iou
                best_index = target_index
        if best_index >= 0:
            matched[image_id].add(best_index)
            true_positive[index] = 1.0
        else:
            false_positive[index] = 1.0
    return true_positive, false_positive


def _average_precision(
    true_positive: np.ndarray,
    false_positive: np.ndarray,
    target_count: int,
) -> float:
    if target_count == 0:
        return float("nan")
    cumulative_tp = np.cumsum(true_positive)
    cumulative_fp = np.cumsum(false_positive)
    recall = cumulative_tp / target_count
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    recall_points = np.linspace(0.0, 1.0, 101)
    interpolated = []
    for recall_point in recall_points:
        valid = precision[recall >= recall_point]
        interpolated.append(float(np.max(valid)) if valid.size else 0.0)
    return float(np.mean(interpolated))


def evaluate_detection(
    predictions: Mapping[str, Iterable[Mapping[str, Any]]],
    targets: Mapping[str, list[Mapping[str, Any]]],
    class_count: int,
    report_confidence_threshold: float = 0.25,
    iou_thresholds: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Compute COCO-style 101-point AP and fixed-threshold precision/recall."""

    thresholds = list(iou_thresholds or np.arange(0.5, 0.96, 0.05))
    per_class: list[dict[str, Any]] = []
    all_ap: list[list[float]] = []
    total_tp = total_fp = total_targets = 0

    for class_id in range(class_count):
        class_predictions = [
            (image_id, prediction)
            for image_id, image_predictions in predictions.items()
            for prediction in image_predictions
            if int(prediction["class_id"]) == class_id
        ]
        class_predictions.sort(key=lambda item: float(item[1]["score"]), reverse=True)
        target_count = sum(
            1
            for image_targets in targets.values()
            for target in image_targets
            if int(target["class_id"]) == class_id
        )

        ap_values: list[float] = []
        for threshold in thresholds:
            tp, fp = _match_predictions(
                class_predictions, targets, class_id, float(threshold)
            )
            ap_values.append(_average_precision(tp, fp, target_count))

        reported = [
            item
            for item in class_predictions
            if float(item[1]["score"]) >= report_confidence_threshold
        ]
        report_tp, report_fp = _match_predictions(reported, targets, class_id, 0.5)
        tp_count = int(report_tp.sum())
        fp_count = int(report_fp.sum())
        precision = tp_count / (tp_count + fp_count) if tp_count + fp_count else 0.0
        recall = tp_count / target_count if target_count else 0.0
        total_tp += tp_count
        total_fp += fp_count
        total_targets += target_count
        all_ap.append(ap_values)
        per_class.append(
            {
                "class_id": class_id,
                "targets": target_count,
                "predictions_at_report_threshold": len(reported),
                "precision": precision,
                "recall": recall,
                "ap50": ap_values[0],
                "map50_95": float(np.nanmean(ap_values)),
            }
        )

    ap_array = np.asarray(all_ap, dtype=np.float64)
    valid_classes = np.array(
        [entry["targets"] > 0 for entry in per_class], dtype=bool
    )
    valid_ap = ap_array[valid_classes]
    overall_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    overall_recall = total_tp / total_targets if total_targets else 0.0
    return {
        "images": len(targets),
        "classes": class_count,
        "report_confidence_threshold": report_confidence_threshold,
        "precision": overall_precision,
        "recall": overall_recall,
        "map50": float(np.nanmean(valid_ap[:, 0])) if valid_ap.size else 0.0,
        "map50_95": float(np.nanmean(valid_ap)) if valid_ap.size else 0.0,
        "iou_thresholds": thresholds,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "targets": total_targets,
        "per_class": per_class,
    }
