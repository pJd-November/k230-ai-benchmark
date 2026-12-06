import json
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from kbench.gui import Dashboard
from kbench.gui_compile import validate_inputs


def test_export_requires_trust_and_valid_size(tmp_path):
    app = Dashboard(tmp_path)
    with pytest.raises(ValueError, match="来源可信"):
        app.start({"action": "export"})
    (tmp_path / "weight.pt").touch()
    (tmp_path / "sample.png").touch()
    with pytest.raises(ValueError, match="32"):
        app.plan("export", None, None, None, tmp_path / "job", {
            "checkpoint": "weight.pt", "sample": "sample.png", "size": 321})
    commands = app.plan("export", None, None, None, tmp_path / "job", {
        "checkpoint": "weight.pt", "sample": "sample.png", "size": 320})
    assert commands[0][5] == "export-onnx"
    assert str(tmp_path / "artifacts/gui/job/model.onnx") in commands[0]


@pytest.fixture
def compile_project(tmp_path):
    original = Path(__file__).resolve().parents[1] / "experiments/steel_ball_yolov8_int8.json"
    data = json.loads(original.read_text(encoding="utf-8"))
    data["model"]["source"] = "model.onnx"
    data["compile"].update(calibration_dir="train", calibration_count=1)
    data["runtime"]["input"] = "val"
    for name in ("experiments", "train", "val"):
        (tmp_path / name).mkdir()
    (tmp_path / "train/a.png").touch()
    config = tmp_path / "experiments/test.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 320, 320])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 2100])
    constant = helper.make_tensor("value", TensorProto.FLOAT, [1, 5, 2100], [0.] * 10500)
    node = helper.make_node("Constant", [], ["output0"], value=constant)
    model = helper.make_model(helper.make_graph([node], "test", [inp], [out]), opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, tmp_path / "model.onnx")
    return tmp_path, config, data


def test_compile_contract_checks_and_preserves_config(compile_project):
    root, config, data = compile_project
    before = config.read_bytes()
    parsed, model = validate_inputs(root, config)
    assert model == root / "model.onnx"
    assert config.read_bytes() == before
    data["model"]["class_names"] = ["a", "b"]
    config.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="类别数"):
        validate_inputs(root, config)


def test_compile_rejects_validation_data_as_calibration(compile_project):
    root, config, data = compile_project
    data["runtime"]["input"] = "train"
    config.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="目录不能相同"):
        validate_inputs(root, config)


def test_compile_rejects_missing_calibration_count(compile_project):
    root, config, data = compile_project
    data["compile"]["calibration_count"] = 2
    config.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="图片数量"):
        validate_inputs(root, config)


def test_catalog_discovers_generated_models(tmp_path):
    generated = tmp_path / "artifacts/gui/job"
    generated.mkdir(parents=True)
    for name in ("model.onnx", "test.kmodel"):
        (generated / name).touch()
    catalog = Dashboard(tmp_path).catalog()
    assert "artifacts/gui/job/model.onnx" in catalog["onnx_models"]
    assert "artifacts/gui/job/test.kmodel" in catalog["models"]
