"""Import a user project with checked data and an automatically generated config."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import shutil
import uuid
from pathlib import Path

SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def check_labels(path, classes):
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"标注格式错误：{path.name}:{number}")
        class_id = int(parts[0])
        values = [float(x) for x in parts[1:]]
        if not 0 <= class_id < len(classes) or not all(math.isfinite(x) and 0 <= x <= 1 for x in values) or min(values[2:]) <= 0:
            raise ValueError(f"标注类别或归一化坐标越界：{path.name}:{number}")


def import_project(root, request):
    import cv2
    import numpy as np
    root = Path(root).resolve()
    name = str(request.get("name", "")).strip()
    if not isinstance(request.get("classes"), list):
        raise ValueError("类别名称须为列表")
    classes = [str(c).strip() for c in request.get("classes", [])]
    size = request.get("size", 320)
    if not name or len(name) > 80 or not classes or any(not c for c in classes) or len(set(classes)) != len(classes):
        raise ValueError("请填写项目名称与不重复的类别名称")
    reserved = {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)], *[f"LPT{i}" for i in range(1, 10)]}
    if any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name) or name.endswith('.') or name.upper().split('.')[0] in reserved:
        raise ValueError("项目名称不能包含路径字符或Windows保留文件名")
    if isinstance(size, bool) or not isinstance(size, int) or size < 32 or size % 32:
        raise ValueError("输入尺寸须为32的正整数倍")
    source = Path(request.get("model", ""))
    if not source.is_file() or source.suffix.lower() not in {".pt", ".onnx"}:
        raise ValueError("请选择PT或ONNX模型")
    folder = Path(request.get("images", ""))
    labels = Path(request.get("labels", ""))
    if not folder.is_dir() or not labels.is_dir():
        raise ValueError("请选择验证图片目录和YOLO标签目录")
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not images or len({p.stem.casefold() for p in images}) != len(images):
        raise ValueError("验证图片为空，或存在同名不同扩展名图片，无法唯一匹配标签")
    image_hashes, geometry = {}, set()
    for image in images:
        img = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法解码图片：{image.name}")
        geometry.add(tuple(img.shape[:2]))
        label = labels / (image.stem + ".txt")
        if not label.is_file():
            raise ValueError(f"缺少标注：{label.name}；无目标图也应提供空txt")
        check_labels(label, classes)
        image_hashes[image.name] = digest(image)
    if len(geometry) != 1:
        raise ValueError("当前板端流程要求验证图片尺寸一致")
    calibration = []
    if request.get("calibration"):
        train = Path(request["calibration"])
        if not train.is_dir():
            raise ValueError("校准图片目录不存在")
        calibration = sorted(p for p in train.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
        if not calibration:
            raise ValueError("校准目录没有支持的图片")
        validation_hashes = set(image_hashes.values())
        for image in calibration:
            if digest(image) in validation_hashes:
                raise ValueError(f"校准集与验证集存在相同图片：{image.name}")
            if cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR) is None:
                raise ValueError(f"无法解码校准图片：{image.name}")
    kmodel = Path(request["kmodel"]) if request.get("kmodel") else None
    if kmodel and source.suffix.lower() == ".pt":
        raise ValueError("现有kmodel评测还需要ONNX参考模型；请先导出ONNX，再以ONNX创建项目")
    if kmodel:
        if not kmodel.is_file() or kmodel.suffix.lower() != ".kmodel" or kmodel.read_bytes()[:4] != b"LDMK":
            raise ValueError("现有kmodel文件头无效")
    if source.suffix.lower() == ".onnx":
        import onnx
        model = onnx.load(str(source))
        onnx.checker.check_model(model)
        if len(model.graph.input) != 1 or len(model.graph.output) != 1:
            raise ValueError("当前向导仅支持单输入、单输出的YOLO检测模型")
        inp, out = model.graph.input[0], model.graph.output[0]
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        output = [d.dim_value for d in out.type.tensor_type.shape.dim]
        if shape != [1, 3, size, size] or inp.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError("ONNX输入必须是所选固定尺寸的float32 [1,3,H,W]")
        if len(output) != 3 or output[:2] != [1, 4 + len(classes)]:
            raise ValueError("ONNX输出类别数或结构不匹配，要求[1,4+类别数,N]且无图内NMS")
        input_name, output_name = inp.name, out.name
    else:
        input_name, output_name = "images", "output0"
    profile = root / "boards/dongshanpi_k230.json"
    if not profile.is_file():
        raise ValueError("项目缺少已支持的韦东山板卡配置")
    uid = "user_" + uuid.uuid4().hex[:12]
    destination = root / "datasets/workspaces" / uid
    destination.mkdir(parents=True, exist_ok=False)
    models = root / "models/workspaces" / uid
    models.mkdir(parents=True, exist_ok=False)
    files = []

    def copy(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        files.append({"file": dst.relative_to(root).as_posix(), "sha256": digest(dst)})

    for image in images:
        copy(image, destination / "images/val" / image.name)
        copy(labels / (image.stem + ".txt"), destination / "labels/val" / (image.stem + ".txt"))
    for image in calibration:
        copy(image, destination / "images/calibration" / image.name)
    copy(source, models / ("model" + source.suffix.lower()))
    if kmodel:
        copy(kmodel, models / "model.kmodel")
    rel = lambda p: p.relative_to(root).as_posix()
    config = {
        "schema_version": 1, "experiment": {"name": name, "seed": 42},
        "model": {"source": rel(models / "model.onnx"), "task": "detection", "adapter": "ultralytics_yolov8_detect",
                  "input_shape": [1, 3, size, size], "input_name": input_name, "output_names": [output_name], "class_names": classes},
        "preprocess": {"color": "RGB", "resize": "letterbox", "letterbox_alignment": "top_left", "padding_value": 114,
                       "normalization": "0_1", "layout": "NCHW"},
        "compile": {"target": "k230", "compiler": "nncase", "compiler_version": "2.9.0", "runtime_version": "2.9.0",
                    "board_profile": rel(profile), "input_type": "uint8", "weight_type": "int8",
                    "calibration_dir": rel(destination / "images/calibration") if calibration else None,
                    "calibration_count": min(100, len(calibration))},
        "runtime": {"warmup": 20, "repeat": len(images), "input": rel(destination / "images/val"), "timeout_seconds": 600},
        "metrics": {"accuracy": "yolo_detection", "labels_dir": rel(destination / "labels/val"), "labels_format": "yolo",
                    "confidence_threshold": .001, "report_confidence_threshold": .25, "nms_iou_threshold": .7,
                    "max_detections": 300, "latency_percentiles": [50, 90, 95, 99]}}
    config_path = root / "experiments" / (uid + ".json")
    config_path.parent.mkdir(exist_ok=True)
    manifest = {"schema_version": 1, "name": name, "files": files, "images": len(images), "calibration_images": len(calibration),
                "checkpoint_not_loaded": source.suffix.lower() == ".pt"}
    (destination / "import_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with config_path.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
    return {"config": rel(config_path), "model": rel(models / "model.kmodel") if kmodel else "",
            "checkpoint": rel(models / "model.pt") if source.suffix.lower() == ".pt" else "",
            "sample": rel(destination / "images/val" / images[0].name), "size": size, "images": len(images),
            "next_step": "先导出ONNX，再编译或选用已有kmodel" if source.suffix.lower() == ".pt" else "已有kmodel可先预检，否则准备训练校准集再编译"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    print("[向导] 校验模型、图片、标注和数据集隔离", flush=True)
    result = import_project(Path(args.project), request)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
