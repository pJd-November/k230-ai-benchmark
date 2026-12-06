"""Compile a validated config copy so GUI model selection cannot rewrite source configs."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from kbench.config import load_config


def validate_inputs(root, config_path, override=None):
    from kbench.gui import project_file
    config = load_config(config_path)
    source = project_file(root, override or config.model.source, ".onnx")
    if not config.compile.calibration_dir or config.compile.calibration_count <= 0:
        raise ValueError("需要训练集校准目录及数量")
    calibration = (root / config.compile.calibration_dir).resolve()
    if not calibration.is_relative_to(root) or not calibration.is_dir():
        raise ValueError("校准目录必须位于项目内且存在")
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    if sum(p.is_file() and p.suffix.lower() in suffixes for p in calibration.iterdir()) < config.compile.calibration_count:
        raise ValueError("校准图片数量少于配置要求")
    if calibration == (root / config.runtime.input).resolve():
        raise ValueError("校准集与验证集目录不能相同")
    import onnx
    try:
        model = onnx.load(str(source), load_external_data=False)
        onnx.checker.check_model(model)
    except Exception as exc:
        raise ValueError(f"ONNX检查失败：{exc}") from exc
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise ValueError("当前GUI编译仅支持单输入、单输出YOLO检测模型")
    inp, out = model.graph.input[0], model.graph.output[0]
    input_shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    output_shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
    if input_shape != list(config.model.input_shape) or inp.name != config.model.input_name:
        raise ValueError("所选ONNX的输入形状/名称与配置不一致")
    if inp.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError("当前编译入口要求float32 ONNX输入")
    if (len(output_shape) != 3 or output_shape[0] != 1 or output_shape[1] != 4 + len(config.model.class_names)
            or (config.model.output_names and [out.name] != list(config.model.output_names))):
        raise ValueError("所选ONNX的输出/类别数与配置不一致")
    if config.model.task != "detection" or config.model.adapter != "ultralytics_yolov8_detect":
        raise ValueError("当前GUI编译仅支持标准YOLO检测模型")
    # Reject semantically mismatched exported labels when export metadata exists.
    manifest = source.with_suffix(".export.json")
    if manifest.is_file():
        from kbench.converter.nncase import sha256_file
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("onnx_sha256") != sha256_file(source):
            raise ValueError("导出清单与ONNX哈希不匹配")
        labels = data.get("class_names", {})
        if isinstance(labels, dict):
            labels = [labels[str(i)] for i in range(len(labels))]
        if list(config.model.class_names) != labels:
            raise ValueError("导出类别名称与配置不一致")
    return config, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--onnx")
    args = parser.parse_args()
    root = Path(args.project).resolve()
    path = Path(args.config).resolve()
    print("[编译] 校验模型、类别与校准集", flush=True)
    config, source = validate_inputs(root, path, args.onnx)
    if importlib.metadata.version("nncase") != config.compile.compiler_version:
        raise ValueError("当前nncase安装版本与配置不一致")
    from kbench.converter.nncase import NncaseConverter
    data = json.loads(path.read_text(encoding="utf-8"))
    data["model"]["source"] = source.relative_to(root).as_posix()
    destination = Path(args.output).resolve()
    if not destination.is_relative_to(root / "artifacts" / "gui"):
        raise ValueError("GUI输出目录必须位于artifacts/gui")
    # Keep config in experiments so the existing root convention remains valid.
    copy_path = root / "experiments" / ("gui_" + destination.name + ".json")
    with copy_path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    generated = load_config(copy_path)
    print(f"[编译] ONNX: {source}", flush=True)
    print(f"[编译] nncase {config.compile.compiler_version}，校准{config.compile.calibration_count}张；日志写入 {destination / 'nncase.log'}", flush=True)
    artifact = NncaseConverter().convert(generated, destination)
    print(f"GUI compile complete: {artifact.model_path}", flush=True)
    print(f"配置副本: {copy_path}", flush=True)


if __name__ == "__main__":
    main()
