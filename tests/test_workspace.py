import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from kbench.config import load_config
from kbench.workspace import check_labels, import_project


@pytest.fixture
def project_inputs(tmp_path):
    root = tmp_path / "station"
    (root / "boards").mkdir(parents=True)
    (root / "boards/dongshanpi_k230.json").write_text('{}', encoding="utf-8")
    source = tmp_path / "input"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    cv2.imencode('.png', np.zeros((48, 80, 3), dtype=np.uint8))[1].tofile(source / "images/a.png")
    (source / "labels/a.txt").write_text('0 .5 .5 .1 .1\n', encoding="utf-8")
    (source / "test.pt").write_bytes(b"copied but never loaded")
    data = {"name": "测试钢球项目", "model": str(source / "test.pt"),
            "images": str(source / "images"), "labels": str(source / "labels"),
            "classes": ["ball"], "size": 320}
    return root, source, data


def test_import_preserves_original_and_generates_valid_config(project_inputs):
    root, source, data = project_inputs
    result = import_project(root, data)
    config = load_config(root / result["config"])
    assert config.name == "测试钢球项目"
    assert config.runtime.repeat == 1
    assert config.compile.calibration_count == 0
    assert (source / "test.pt").read_bytes() == b"copied but never loaded"
    assert (root / result["checkpoint"]).read_bytes() == (source / "test.pt").read_bytes()
    assert result["model"] == ""
    # A second import has a unique destination; no user asset/config overwrite.
    again = import_project(root, data)
    assert again["config"] != result["config"]


def test_import_rejects_train_validation_leakage(project_inputs):
    root, source, data = project_inputs
    data["calibration"] = str(source / "images")
    with pytest.raises(ValueError, match="相同图片"):
        import_project(root, data)
    assert not (root / "experiments").exists()


def test_import_rejects_missing_label_before_copy(project_inputs):
    root, source, data = project_inputs
    data["labels"] = str(source)
    with pytest.raises(ValueError, match="缺少标注"):
        import_project(root, data)
    assert not (root / "datasets").exists()


def test_labels_reject_nan_and_wrong_class(tmp_path):
    label = tmp_path / "bad.txt"
    for text in ('0 nan .5 .1 .1', '2 .5 .5 .1 .1', '0 .5 .5 0 .1'):
        label.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            check_labels(label, ["ball"])


def test_project_name_cannot_escape_compiler_output(project_inputs):
    root, source, data = project_inputs
    for name in ('../outside', 'CON', 'nested\\name'):
        data['name'] = name
        with pytest.raises(ValueError, match='项目名称不能'):
            import_project(root, data)
