"""Compare captured board stages with PC preprocessing/decoding and simulator."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from kbench.config import load_config
from kbench.converter.nncase import read_image_rgb, sha256_file
from kbench.evaluate import read_jsonl
from kbench.metrics.detection import evaluate_detection, load_yolo_labels
from kbench.vision.preprocess import letterbox_rgb
from kbench.vision.yolov8 import decode_yolov8_detection


def difference(a, b):
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch {a.shape} != {b.shape}")
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"mae": float(delta.mean()), "max_abs": float(delta.max()),
            "equal_fraction": float(np.mean(a == b))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    capture = Path(args.capture)
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "experiments/steel_ball_mini.json")
    manifest = json.loads((capture / "manifest.json").read_text(encoding="utf-8"))
    events = read_jsonl(capture / "results.jsonl")
    samples = [e for e in events if e["type"] == "sample"]
    binary = (capture / "capture.bin").read_bytes()
    if len(samples) != config.runtime.repeat or events[-1].get("bytes") != len(binary):
        raise ValueError("Incomplete capture")
    targets, rows = {}, []
    predictions = {k: {} for k in ("board_native_post", "board_raw_pc_post", "board_raw_pc_post_round")}
    simulator = None
    if args.simulate:
        import nncase
        os.environ["PATH"] = str(Path(nncase.__file__).resolve().parent.parent) + os.pathsep + os.environ.get("PATH", "")
        simulator = nncase.Simulator()
        model = root / "examples/steel_ball/mini/models/steel_ball.kmodel"
        if sha256_file(model) != manifest["model"]["sha256"]:
            raise ValueError("Capture model mismatch")
        simulator.load_model(model.read_bytes())
        predictions.update(simulator_board_input={}, simulator_pc_input={})
    for event in samples:
        name = event["id"]
        path = root / config.runtime.input / name
        entry = next(e for e in manifest["images"] if e["id"] == name)
        if sha256_file(path) != entry["sha256"]:
            raise ValueError("Capture source image mismatch")
        tensors = {}
        for field in event["fields"]:
            start = field["offset"]
            payload = binary[start:start + field["bytes"]]
            tensors[field["name"]] = np.frombuffer(payload, dtype=field["dtype"]).reshape(field["shape"])
        rgb = read_image_rgb(path)
        decoded = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        padded, transform = letterbox_rgb(rgb, (320, 320), 114, "top_left")
        pc_input = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.uint8)
        targets[name] = load_yolo_labels(root / config.metrics["labels_dir"] / (path.stem + ".txt"), rgb.shape[1], rgb.shape[0])
        row = {"id": name, "decoded_pixels": difference(tensors["decoded_rgb"].reshape(decoded.shape), decoded),
               "preprocess": difference(tensors["ai2d"], pc_input)}
        truncated = decoded & np.array([248, 252, 248], dtype=np.uint8)[:, None, None]
        row["decoded_vs_rgb565_truncation"] = difference(tensors["decoded_rgb"].reshape(decoded.shape), truncated)
        board_rgb = tensors["decoded_rgb"].reshape(decoded.shape).transpose(1, 2, 0)
        board_padded, _ = letterbox_rgb(board_rgb, (320, 320), 114, "top_left")
        board_pc_resize = np.ascontiguousarray(board_padded.transpose(2, 0, 1)[None])
        row["ai2d_vs_pc_resize_same_decoded_pixels"] = difference(tensors["ai2d"], board_pc_resize)
        def decode(raw):
            return decode_yolov8_detection(raw, transform, .001, .7, 300)
        predictions["board_native_post"][name] = event["boxes"]
        predictions["board_raw_pc_post"][name] = decode(tensors["kpu"])
        predictions["board_raw_pc_post_round"][name] = [
            {**b, **{key: int(round(b[key])) for key in ("x", "y", "w", "h")}, "score": round(b["score"], 6)}
            for b in predictions["board_raw_pc_post"][name]]
        if simulator is not None:
            for key, tensor in (("simulator_board_input", tensors["ai2d"]), ("simulator_pc_input", pc_input)):
                simulator.set_input_tensor(0, nncase.RuntimeTensor.from_numpy(np.array(tensor, copy=True)))
                simulator.run()
                raw = simulator.get_output_tensor(0).to_numpy().copy()
                row[key + "_vs_kpu"] = difference(raw, tensors["kpu"])
                predictions[key][name] = decode(raw)
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = {"status": "ok", "samples": len(samples), "capture_sha256": sha256_file(capture / "capture.bin"),
              "rows": rows, "metrics": {key: evaluate_detection(value, targets, 1, .25) for key, value in predictions.items()},
              "limitations": "Three diagnostic images, not a 100-image accuracy result; model hash is manifest-reported."}
    destination = capture / ("stage_comparison_simulator.json" if args.simulate else "stage_comparison.json")
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for key, value in result["metrics"].items():
        print(key, value["map50"], value["map50_95"], flush=True)


if __name__ == "__main__":
    main()
