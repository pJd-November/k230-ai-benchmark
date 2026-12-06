"""Controlled rounding and same-input ONNX/kmodel diagnosis, no model changes."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np

from kbench.config import load_config
from kbench.converter.nncase import IMAGE_SUFFIXES, read_image_rgb, sha256_file
from kbench.evaluate import read_jsonl
from kbench.metrics.detection import evaluate_detection, load_yolo_labels
from kbench.vision.preprocess import letterbox_rgb, truncate_rgb565
from kbench.vision.yolov8 import decode_yolov8_detection


def round_boxes(predictions, scores=False):
    return {key: [{**box, **{field: int(round(float(box[field]))) for field in ("x", "y", "w", "h")},
                   "score": round(float(box["score"]), 6) if scores else box["score"]}
                  for box in boxes] for key, boxes in predictions.items()}


def load_predictions(path, expected):
    events = read_jsonl(path)
    samples = [e for e in events if e["type"] == "sample"]
    if len(samples) != len(expected) or {e["id"] for e in samples} != set(expected):
        raise ValueError(f"Sample coverage mismatch: {path}")
    if any(e.get("status") != "ok" for e in samples):
        raise ValueError(f"Failed samples: {path}")
    return {e["id"]: e["boxes"] for e in samples}, events


def validate_resume_inputs(previous, current, rows):
    for key in ("samples", "inputs", "config_sha256", "onnx_sha256", "kmodel_sha256", "board_jsonl_sha256", "reference_jsonl_sha256", "simulation_input"):
        if previous.get(key) != current[key]:
            raise ValueError(f"Cannot resume: changed {key}")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or not set(ids).issubset(current["inputs"]):
        raise ValueError("Cannot resume: invalid captured sample IDs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--board", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--rgb565", action="store_true", help="truncate source RGB channels to 5/6/5 bits before resize")
    parser.add_argument("--resume", action="store_true", help="continue a stopped simulation after validating all input hashes")
    parser.add_argument("--allow-unversioned-resume", action="store_true", help="explicitly accept legacy partial rows without recorded environment versions")
    args = parser.parse_args()
    config = load_config(args.config)
    root = config.source_path.parent.parent
    output = Path(args.output)
    if args.resume and not args.simulate:
        parser.error("--resume requires --simulate")
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
    images = sorted(p for p in (root / config.runtime.input).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)[:config.runtime.repeat]
    targets, inputs = {}, {}
    for path in images:
        rgb = read_image_rgb(path)
        h, w = rgb.shape[:2]
        targets[path.name] = load_yolo_labels(root / config.metrics["labels_dir"] / (path.stem + ".txt"), w, h)
        inputs[path.name] = {"image_sha256": sha256_file(path), "label_sha256": sha256_file(root / config.metrics["labels_dir"] / (path.stem + ".txt"))}
    if len(images) != config.runtime.repeat:
        raise ValueError("Incomplete input dataset")
    board, events = load_predictions(Path(args.board), targets)
    reference, _ = load_predictions(Path(args.reference), targets)
    for event in events:
        if event["type"] == "sample" and event.get("sha256") != inputs[event["id"]]["image_sha256"]:
            raise ValueError("Historical board image hash mismatch")
    system = next(e for e in events if e["type"] == "system")
    if system["model_sha256"] != sha256_file(Path(args.model)):
        raise ValueError("Historical board/model mismatch")

    def metrics(predictions):
        return evaluate_detection(predictions, targets, len(config.model.class_names), config.metrics.get("report_confidence_threshold", 0.25))

    result = {"status": "rounding_complete", "samples": len(images), "inputs": inputs,
              "simulation_input": "rgb565_truncated" if args.rgb565 else "rgb888",
              "config_sha256": sha256_file(config.source_path),
              "onnx_sha256": sha256_file(root / config.model.source),
              "kmodel_sha256": sha256_file(Path(args.model)),
              "board_jsonl_sha256": sha256_file(Path(args.board)),
              "reference_jsonl_sha256": sha256_file(Path(args.reference)),
              "metrics": {"historical_board": metrics(board), "historical_reference": metrics(reference),
                          "reference_round_xywh": metrics(round_boxes(reference)),
                          "reference_round_xywh_score6": metrics(round_boxes(reference, True))}}

    def save():
        (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name, item in result["metrics"].items():
            print(f"{name}: mAP50={item['map50']:.6f}, mAP50-95={item['map50_95']:.6f}", flush=True)

    resumed = []
    if args.resume:
        previous = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        resumed = [json.loads(line) for line in (output / "paired_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        validate_resume_inputs(previous, result, resumed)
        expected_versions = {p: importlib.metadata.version(p) for p in ("nncase", "onnxruntime", "numpy")}
        if previous.get("simulation_versions") != expected_versions:
            if previous.get("simulation_versions") is None and args.allow_unversioned_resume:
                result["resume_warning"] = "Legacy partial rows have no recorded environment versions; current versions describe resumed rows only."
            else:
                raise ValueError("Cannot resume: environment versions missing or changed")
        elif previous.get("resume_warning"):
            result["resume_warning"] = previous["resume_warning"]
    if args.simulate:
        result["status"] = "simulation_running"
        result["simulation_versions"] = {p: importlib.metadata.version(p) for p in ("nncase", "onnxruntime", "numpy")}
    save()
    if not args.simulate:
        return
    try:
        import nncase
        import onnxruntime as ort
        os.environ["PATH"] = str(Path(nncase.__file__).resolve().parent.parent) + os.pathsep + os.environ.get("PATH", "")
        simulator = nncase.Simulator()
        simulator.load_model(Path(args.model).read_bytes())
        if list(simulator.get_input_shape(0)) != list(config.model.input_shape):
            raise ValueError("Simulator input shape mismatch")
        session = ort.InferenceSession(str(root / config.model.source), providers=["CPUExecutionProvider"])
        fp32 = {row["id"]: row["fp32"] for row in resumed}
        quantized = {row["id"]: row["kmodel"] for row in resumed}
        raw_errors = [row["errors"] for row in resumed]
        with (output / "paired_predictions.jsonl").open("a" if args.resume else "w", encoding="utf-8") as stream:
            for index, path in enumerate(images, 1):
                if path.name in fp32:
                    continue
                rgb = read_image_rgb(path)
                if args.rgb565:
                    rgb = truncate_rgb565(rgb)
                padded, transform = letterbox_rgb(rgb, tuple(config.model.input_shape[2:]), config.preprocess["padding_value"], config.preprocess["letterbox_alignment"])
                uint8 = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.uint8)
                float32 = uint8.astype(np.float32) / 255.0
                actual_fp = session.run(None, {config.model.input_name: float32})[0]
                simulator.set_input_tensor(0, nncase.RuntimeTensor.from_numpy(uint8))
                simulator.run()
                actual_q = simulator.get_output_tensor(0).to_numpy().copy()
                if actual_fp.shape != actual_q.shape or not np.isfinite(actual_q).all() or not np.isfinite(actual_fp).all():
                    raise ValueError(f"Invalid outputs: {path.name}")
                decode_args = (transform, config.metrics["confidence_threshold"], config.metrics["nms_iou_threshold"], config.metrics["max_detections"])
                fp32[path.name] = decode_yolov8_detection(actual_fp, *decode_args)
                quantized[path.name] = decode_yolov8_detection(actual_q, *decode_args)
                error = {"id": path.name, "coordinate_mae": float(np.abs(actual_fp[:, :4] - actual_q[:, :4]).mean()),
                         "score_mae": float(np.abs(actual_fp[:, 4:] - actual_q[:, 4:]).mean())}
                raw_errors.append(error)
                stream.write(json.dumps({"id": path.name, "fp32": fp32[path.name], "kmodel": quantized[path.name], "errors": error}) + "\n")
                stream.flush()
                if index % 10 == 0:
                    print(f"simulator {index}/{len(images)}", flush=True)
        result["metrics"].update(onnx_same_input=metrics(fp32), kmodel_same_input=metrics(quantized),
                                 kmodel_same_input_round=metrics(round_boxes(quantized, True)))
        result["raw_errors"] = raw_errors
        result["versions"] = {p: importlib.metadata.version(p) for p in ("nncase", "onnxruntime", "numpy")}
        result["limitations"] = "Simulator and board differ in preprocessing/backend/postprocessing; residual is not a causal attribution. No device speed measured."
        result["status"] = "ok"
        save()
    except Exception as exc:
        result.update(status="simulation_failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise


if __name__ == "__main__":
    main()
