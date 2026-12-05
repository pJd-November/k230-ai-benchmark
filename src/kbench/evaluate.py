"""Validate board/reference result sets and produce benchmark metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from kbench.config import ExperimentConfig
from kbench.converter.nncase import IMAGE_SUFFIXES, sha256_file
from kbench.metrics.detection import evaluate_detection, load_yolo_labels
from kbench.metrics.latency import summarize_latency
from kbench.report.html import write_benchmark_report


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise ValueError(f"invalid event at {path}:{line_number}")
        events.append(event)
    return events


def _sample_map(
    events: list[dict[str, Any]], source: str
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    samples: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    for event in events:
        if event.get("type") != "sample":
            continue
        sample_id = str(event.get("id", ""))
        if not sample_id:
            failures.append({"source": source, "id": "", "reason": "missing id"})
            continue
        if sample_id in samples:
            failures.append(
                {"source": source, "id": sample_id, "reason": "duplicate sample"}
            )
            continue
        samples[sample_id] = event
        if event.get("status") != "ok":
            failures.append(
                {
                    "source": source,
                    "id": sample_id,
                    "reason": event.get("error", "sample status is not ok"),
                }
            )
    return samples, failures


def _image_dimensions(path: Path) -> tuple[int, int]:
    import cv2

    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to decode evaluation image: {path}")
    return int(image.shape[1]), int(image.shape[0])


def _accuracy_delta(board: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
    keys = ("precision", "recall", "map50", "map50_95")
    return {key: float(board[key]) - float(reference[key]) for key in keys}


def evaluate_run(
    config: ExperimentConfig,
    board_jsonl: Path,
    reference_jsonl: Path,
    output_dir: Path,
) -> dict[str, Any]:
    root = config.source_path.parent.parent
    input_dir = Path(config.runtime.input)
    input_dir = (input_dir if input_dir.is_absolute() else root / input_dir).resolve()
    expected_images = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )[: config.runtime.repeat]
    expected = {path.name: path for path in expected_images}

    board_events = read_jsonl(board_jsonl)
    reference_events = read_jsonl(reference_jsonl)
    board_samples, failures = _sample_map(board_events, "board")
    reference_samples, reference_failures = _sample_map(reference_events, "reference")
    failures.extend(reference_failures)

    for source, samples in (("board", board_samples), ("reference", reference_samples)):
        for missing in sorted(set(expected) - set(samples)):
            failures.append({"source": source, "id": missing, "reason": "missing sample"})
        for unexpected in sorted(set(samples) - set(expected)):
            failures.append(
                {"source": source, "id": unexpected, "reason": "unexpected sample"}
            )

    for sample_id, event in board_samples.items():
        if sample_id in expected and event.get("sha256") != sha256_file(expected[sample_id]):
            failures.append(
                {"source": "board", "id": sample_id, "reason": "image SHA256 mismatch"}
            )

    labels_dir = Path(str(config.metrics.get("labels_dir", "")))
    labels_dir = (labels_dir if labels_dir.is_absolute() else root / labels_dir).resolve()
    targets: dict[str, list[dict[str, Any]]] = {}
    for sample_id, image_path in expected.items():
        width, height = _image_dimensions(image_path)
        label_path = labels_dir / (image_path.stem + ".txt")
        targets[sample_id] = load_yolo_labels(label_path, width, height)

    board_predictions = {
        sample_id: event.get("boxes", [])
        for sample_id, event in board_samples.items()
        if event.get("status") == "ok" and sample_id in expected
    }
    reference_predictions = {
        sample_id: event.get("boxes", [])
        for sample_id, event in reference_samples.items()
        if event.get("status") == "ok" and sample_id in expected
    }
    report_confidence = float(
        config.metrics.get("report_confidence_threshold", 0.25)
    )
    board_accuracy = evaluate_detection(
        board_predictions,
        targets,
        len(config.model.class_names),
        report_confidence,
    )
    reference_accuracy = evaluate_detection(
        reference_predictions,
        targets,
        len(config.model.class_names),
        report_confidence,
    )

    successful_board = [
        event
        for event in board_samples.values()
        if event.get("status") == "ok" and event.get("id") in expected
    ]
    requested_percentiles = tuple(
        float(value) for value in config.metrics.get("latency_percentiles", [50, 95, 99])
    )
    latency_inputs = {
        "image_load_ms": [float(event["image_load_ms"]) for event in successful_board],
        "preprocess_ms": [float(event["pre_ms"]) for event in successful_board],
        "kpu_inference_ms": [float(event["infer_ms"]) for event in successful_board],
        "postprocess_ms": [float(event["post_ms"]) for event in successful_board],
        "pipeline_ms": [
            float(event["pre_ms"]) + float(event["infer_ms"]) + float(event["post_ms"])
            for event in successful_board
        ],
        "image_to_result_ms": [
            float(event["image_load_ms"])
            + float(event["pre_ms"])
            + float(event["infer_ms"])
            + float(event["post_ms"])
            for event in successful_board
        ],
    }
    latency = {
        name: summarize_latency(values, requested_percentiles)
        for name, values in latency_inputs.items()
    }
    latency["pipeline_fps_from_mean"] = (
        1000.0 / float(latency["pipeline_ms"]["mean_ms"])
    )

    board_system = next(
        (event for event in board_events if event.get("type") == "system"), {}
    )
    result = {
        "schema_version": 1,
        "experiment": config.name,
        "status": "ok" if not failures else "completed_with_errors",
        "integrity": {
            "expected_samples": len(expected),
            "board_samples": len(board_samples),
            "reference_samples": len(reference_samples),
            "unreported_failures": sum(
                1 for failure in failures if failure["reason"] == "missing sample"
            ),
            "failure_count": len(failures),
        },
        "system": board_system,
        "preprocess": dict(config.preprocess),
        "accuracy": {
            "board_int8": board_accuracy,
            "reference_fp32": reference_accuracy,
            "delta_board_minus_reference": _accuracy_delta(
                board_accuracy, reference_accuracy
            ),
        },
        "latency": latency,
        "failures": failures,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(result["accuracy"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "latency.json").write_text(
        json.dumps(latency, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "failures.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_benchmark_report(output_dir / "report.html", result)
    return result
