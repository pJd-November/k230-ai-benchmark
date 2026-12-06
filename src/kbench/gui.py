"""Loopback-only graphical front end for the existing kbench commands."""
from __future__ import annotations

import json
import secrets
import subprocess
import sys
import threading
import uuid
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from kbench.config import load_config


def project_file(root: Path, value: str, suffix: str) -> Path:
    if not isinstance(value, str):
        raise ValueError("Expected a project-relative filename")
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix != suffix:
        raise ValueError(f"请选择项目内的 {suffix} 文件")
    return path


class Dashboard:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.job: dict | None = None

    def catalog(self):
        configs = []
        for path in sorted((self.root / "experiments").glob("*.json")):
            try:
                config = load_config(path)
                configs.append({"path": path.relative_to(self.root).as_posix(),
                                "name": config.name, "samples": config.runtime.repeat,
                                "input": config.runtime.input, "onnx": config.model.source,
                                "classes": list(config.model.class_names),
                                "preprocess": dict(config.preprocess),
                                "runtime_version": config.compile.runtime_version})
            except (ValueError, OSError):
                continue
        models = []
        for folder in ("models", "artifacts", "examples"):
            for path in sorted((self.root / folder).rglob("*.kmodel")):
                if path.resolve().is_relative_to(self.root):
                    models.append(path.relative_to(self.root).as_posix())
        try:
            from serial.tools import list_ports
            ports = [{"port": p.device, "description": p.description} for p in list_ports.comports()]
        except ImportError:
            ports = []
        return {"configs": configs, "models": models, "ports": ports,
                "root": str(self.root), "token": self.token}

    def plan(self, action, config_value, model_value, port, job_dir):
        prefix = [sys.executable, "-u", "-B", "-m", "kbench"]
        if action == "doctor":
            return [prefix + ["doctor"]]
        if action == "example":
            config = "experiments/steel_ball_mini.json"
            project_file(self.root, config, ".json")
            board = project_file(self.root, "examples/steel_ball/mini/historical_board.jsonl", ".jsonl")
            reference = str(job_dir / "reference.jsonl")
            return [prefix + ["reference", config, "--output", reference],
                    prefix + ["evaluate", config, "--board-jsonl", str(board),
                              "--reference-jsonl", reference, "--output-dir", str(job_dir / "evaluation")]]
        if action not in {"local_check", "board_check", "benchmark"}:
            raise ValueError("Unknown action")
        config = project_file(self.root, config_value, ".json")
        if config.parent != self.root / "experiments":
            raise ValueError("配置必须位于 experiments 目录")
        load_config(config)
        model = project_file(self.root, model_value, ".kmodel")
        if port and (not isinstance(port, str) or len(port) > 100 or port.startswith("-")):
            raise ValueError("Invalid serial port")
        args = ["run" if action == "benchmark" else "preflight", str(config), "--model", str(model)]
        if action == "board_check":
            args += ["--board"]
        if action == "benchmark":
            args += ["--output", str(job_dir / "evaluation")]
        if port and action != "local_check":
            args += ["--port", port]
        return [prefix + args]

    def start(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected JSON object")
        action = payload.get("action")
        if action in {"board_check", "benchmark"} and payload.get("ack_interrupt") is not True:
            raise ValueError("请先确认允许中断板端当前程序")
        with self.lock:
            if self.job and self.job["status"] == "running":
                raise ValueError("已有任务正在运行，请等待完成")
            job_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
            job_dir = self.root / "runs" / "gui_jobs" / job_id
            commands = self.plan(action, payload.get("config"), payload.get("model"), payload.get("port"), job_dir)
            job_dir.mkdir(parents=True)
            self.job = {"id": job_id, "action": action, "status": "running", "step": 0,
                        "steps": len(commands), "started_utc": datetime.now(timezone.utc).isoformat(),
                        "directory": job_dir.relative_to(self.root).as_posix(),
                        "commands": commands, "returncode": None}
            self._save()
            thread = threading.Thread(target=self._execute, args=(commands, job_dir), daemon=False)
            thread.start()
            return dict(self.job)

    def _save(self):
        directory = self.root / self.job["directory"]
        (directory / "gui_job.json").write_text(json.dumps(self.job, ensure_ascii=False, indent=2), encoding="utf-8")

    def _execute(self, commands, job_dir):
        try:
            with (job_dir / "console.log").open("w", encoding="utf-8", buffering=1) as log:
                for step, command in enumerate(commands, 1):
                    with self.lock:
                        self.job["step"] = step
                        self._save()
                    log.write(f"[界面] 步骤 {step}/{len(commands)}: {command[5]}\n")
                    process = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, text=True,
                                               encoding="utf-8", errors="replace",
                                               env=self._environment())
                    with process.stdout:
                        for line in process.stdout:
                            log.write(line)
                    code = process.wait()
                    if code:
                        break
            with self.lock:
                self.job.update(status="ok" if code == 0 else "failed", returncode=code,
                                completed_utc=datetime.now(timezone.utc).isoformat())
                self._save()
        except Exception as exc:
            with self.lock:
                self.job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                self._save()

    @staticmethod
    def _environment():
        import os
        return {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}

    def snapshot(self):
        with self.lock:
            job = dict(self.job) if self.job else None
        if job:
            folder = self.root / job["directory"]
            log = folder / "console.log"
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 48_000))
                    job["log"] = stream.read().decode("utf-8", errors="replace")
            stage = folder / "evaluation/run_status.json"
            try:
                job["pipeline"] = json.loads(stage.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {"job": job}

    def history(self):
        history = []
        for path in (self.root / "runs").rglob("run_manifest.json"):
            try:
                if not path.resolve().is_relative_to(self.root / "runs"):
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                report = path.parent / "report.html"
                if not report.is_file():
                    continue
                history.append({"name": data.get("experiment", path.parent.name),
                                "directory": path.parent.relative_to(self.root).as_posix(),
                                "status": data.get("status", "unknown"),
                                "integrity": data.get("integrity", {}),
                                "accuracy": data.get("accuracy", {}),
                                "report": report.relative_to(self.root).as_posix(),
                                "modified": path.stat().st_mtime})
            except (OSError, ValueError, KeyError):
                continue
        return sorted(history, key=lambda item: item["modified"], reverse=True)[:100]


def make_server(root: Path, port=8765):
    app = Dashboard(root)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, content, content_type="application/json; charset=utf-8"):
            body = content if isinstance(content, bytes) else json.dumps(content, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

        def do_GET(self):
            if not self.valid_host():
                return self.send(403, {"error": "Local host required"})
            route = urlsplit(self.path)
            try:
                if route.path == "/":
                    return self.send(200, Path(__file__).with_name("gui.html").read_bytes(), "text/html; charset=utf-8")
                if route.path == "/api/catalog":
                    return self.send(200, app.catalog())
                if route.path == "/api/state":
                    return self.send(200, app.snapshot())
                if route.path == "/api/history":
                    return self.send(200, app.history())
                if route.path == "/report":
                    value = parse_qs(route.query).get("path", [""])[0]
                    path = project_file(app.root, value, ".html")
                    if not path.is_relative_to(app.root / "runs") or path.name != "report.html":
                        raise ValueError("Only generated run reports are accessible")
                    return self.send(200, path.read_bytes(), "text/html; charset=utf-8")
                return self.send(404, {"error": "Not found"})
            except (ValueError, OSError) as exc:
                return self.send(400, {"error": str(exc)})

        def do_POST(self):
            allowed_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            if (not self.valid_host() or self.headers.get("Origin") not in allowed_origins
                    or self.headers.get("X-Kbench-Token") != app.token):
                return self.send(403, {"error": "Local page authorization required"})
            if self.path != "/api/jobs":
                return self.send(404, {"error": "Not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                return self.send(202, app.start(payload))
            except (ValueError, OSError) as exc:
                return self.send(400, {"error": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.dashboard = app
    return server


def serve(root: Path, port=8765, open_browser=True):
    root = root.resolve()
    if not (root / "experiments").is_dir() or not (root / "device/canmv").is_dir():
        raise ValueError("请通过 --project 指定完整的 kbench 项目目录")
    server = make_server(root, port)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"K230 Bench 图形界面: {url}", flush=True)
    print("评测期间请保持此窗口开启；Ctrl+C停止界面服务。", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
