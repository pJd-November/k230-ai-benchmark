"""Rebuild the small, user-authorized steel-ball example from local assets."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    dest = ROOT / "examples/steel_ball/mini"
    dest.mkdir(parents=True, exist_ok=True)
    images = sorted((ROOT / "图片及标签/images/val").glob("*.png"))[:3]
    for sub in ("images", "labels", "models"):
        (dest / sub).mkdir(exist_ok=True)
    for image in images:
        shutil.copy2(image, dest / "images" / image.name)
        shutil.copy2(ROOT / "图片及标签/labels/val" / (image.stem + ".txt"), dest / "labels" / (image.stem + ".txt"))
    for source, name in [
        ("models/steel_ball_yolov8_best.pt", "steel_ball.pt"),
        ("models/steel_ball_yolov8_deploy_opset17.onnx", "steel_ball.onnx"),
        ("artifacts/steel-ball-yolov8-320-int8-top-left/steel-ball-yolov8-320-int8.kmodel", "steel_ball.kmodel"),
    ]:
        shutil.copy2(ROOT / source, dest / "models" / name)
    config = json.loads((ROOT / "experiments/steel_ball_yolov8_int8.json").read_text(encoding="utf-8"))
    config["experiment"]["name"] = "steel-ball-mini"
    config["model"]["source"] = "examples/steel_ball/mini/models/steel_ball.onnx"
    config["runtime"].update(input="examples/steel_ball/mini/images", repeat=3, warmup=3)
    config["metrics"]["labels_dir"] = "examples/steel_ball/mini/labels"
    config["compile"].update(calibration_dir=None, calibration_count=0)
    (ROOT / "experiments/steel_ball_mini.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    source_run = ROOT / "runs/steel-ball-yolov8-320-int8_20260915_191305_239665/board/results.jsonl"
    names = {p.name for p in images}
    events = [json.loads(line) for line in source_run.read_text(encoding="utf-8").splitlines()]
    selected = [e for e in events if e["type"] == "sample" and e["id"] in names]
    system = next(e for e in events if e["type"] == "system")
    system = {**system, "provenance": "Subset of 2026-09-15 100-image board run; not a new run"}
    records = [system, *selected, {"type": "summary", "status": "ok", "expected": 3, "completed": len(selected), "failed": 0}]
    (dest / "historical_board.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in records), encoding="utf-8")
    files = {p.relative_to(dest).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.rglob("*") if p.is_file() and p.name != "assets.json"}
    (dest / "assets.json").write_text(json.dumps({"source": "User-provided steel-ball model and three validation images", "historical_board_date": "2026-09-15", "sha256": files}, indent=2) + "\n", encoding="utf-8")
    print(f"Built {len(images)} images and {len(files)} files in {dest}")


if __name__ == "__main__":
    main()
