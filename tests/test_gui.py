import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from kbench.gui import Dashboard, make_server, project_file


@pytest.fixture
def dashboard_server(tmp_path):
    (tmp_path / "experiments").mkdir()
    server = make_server(tmp_path, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def test_cross_site_task_and_file_escape_rejected(dashboard_server, tmp_path):
    server, base = dashboard_server
    request = Request(base + "/api/jobs", data=b'{"action":"doctor"}',
                      headers={"Content-Type": "application/json", "Origin": "https://example.com",
                               "X-Kbench-Token": server.dashboard.token})
    with pytest.raises(HTTPError) as caught:
        urlopen(request, timeout=5)
    assert caught.value.code == 403
    with pytest.raises(HTTPError) as caught:
        urlopen(base + "/report?path=../secret.html", timeout=5)
    assert caught.value.code == 400


def test_doctor_task_runs_and_persists(dashboard_server):
    server, base = dashboard_server
    request = Request(base + "/api/jobs", data=b'{"action":"doctor"}',
                      headers={"Content-Type": "application/json", "Origin": base,
                               "X-Kbench-Token": server.dashboard.token})
    with urlopen(request, timeout=5) as response:
        assert response.status == 202
        job = json.load(response)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        with urlopen(base + "/api/state", timeout=5) as response:
            state = json.load(response)["job"]
        if state["status"] != "running":
            break
        time.sleep(.05)
    assert state["status"] == "ok", state
    assert "kbench" in state["log"]
    record = server.dashboard.root / job["directory"] / "gui_job.json"
    assert json.loads(record.read_text(encoding="utf-8"))["returncode"] == 0


def test_parallel_tasks_and_unacknowledged_board_control_rejected(tmp_path):
    app = Dashboard(tmp_path)
    with pytest.raises(ValueError, match="中断"):
        app.start({"action": "benchmark"})
    app.job = {"status": "running"}
    with pytest.raises(ValueError, match="已有任务"):
        app.start({"action": "doctor"})


def test_selected_model_must_be_inside_project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside.kmodel"
    outside.write_bytes(b"LDMK")
    with pytest.raises(ValueError):
        project_file(root, "../outside.kmodel", ".kmodel")
