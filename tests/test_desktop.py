import json
from pathlib import Path

import pytest
from kbench.gui import Dashboard


def test_external_engine_is_used_for_task_commands(tmp_path):
    app = Dashboard(tmp_path, "E:/test-env/python.exe")
    command = app.plan("doctor", None, None, None, tmp_path / "job")[0]
    assert command[0] == "E:/test-env/python.exe"
    assert command[1:] == ["-u", "-B", "-m", "kbench", "doctor"]


def test_native_client_exposes_only_core_workflow_tabs():
    pytest.importorskip("tkinter")
    from kbench.desktop import WORKFLOW_TABS, Desktop
    assert WORKFLOW_TABS == ("数据集", "训练", "模型准备", "评测", "结果报告")
    assert not hasattr(Desktop, "open_preview_window")


def test_native_report_rejects_directory_escape(tmp_path):
    # Import only on hosts that provide Tk; Linux CI may not ship its bindings.
    pytest.importorskip("tkinter")
    from kbench.desktop import read_report
    (tmp_path / "runs").mkdir()
    with pytest.raises(ValueError):
        read_report(tmp_path, "../outside")
    report = tmp_path / "runs/example"
    report.mkdir()
    (report / "run_manifest.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    assert read_report(tmp_path, "runs/example")["status"] == "ok"


def test_frozen_private_environment_not_passed_to_engine(monkeypatch):
    monkeypatch.setenv("_PYI_APPLICATION_HOME_DIR", "internal")
    monkeypatch.setenv("_MEIPASS2", "internal")
    env = Dashboard._environment()
    assert "_PYI_APPLICATION_HOME_DIR" not in env
    assert "_MEIPASS2" not in env
    assert env["PYTHONIOENCODING"] == "utf-8"


def test_engine_paths_do_not_require_conda_activation(tmp_path, monkeypatch):
    monkeypatch.delenv('YOLO_CONFIG_DIR', raising=False)
    monkeypatch.delenv('NNCASE_PLUGIN_PATH', raising=False)
    prefix = tmp_path / 'engine'
    (prefix / 'Lib/site-packages/nncase/modules').mkdir(parents=True)
    root = tmp_path / 'station'
    env = Dashboard._environment(root, prefix / 'python.exe')
    assert env['YOLO_CONFIG_DIR'].startswith(str(root))
    assert env['NNCASE_PLUGIN_PATH'] == str(prefix / 'Lib/site-packages/nncase/modules')
