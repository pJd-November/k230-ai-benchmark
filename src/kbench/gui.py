"""Loopback-only graphical front end for the existing kbench commands."""
from __future__ import annotations

import json
import importlib.util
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
    def __init__(self, root: Path, python_executable: str | None = None):
        self.root = root.resolve()
        self.python_executable = python_executable or sys.executable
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
                                "calibration_dir": config.compile.calibration_dir,
                                "calibration_count": config.compile.calibration_count,
                                "runtime_version": config.compile.runtime_version})
            except (ValueError, OSError):
                continue
        files = {".kmodel": [], ".pt": [], ".onnx": []}
        for folder in ("models", "artifacts", "examples"):
            for path in sorted((self.root / folder).rglob("*")):
                if path.is_file() and path.suffix in files and path.resolve().is_relative_to(self.root):
                    if folder == 'artifacts' and path.suffix == '.pt' and path.is_relative_to(self.root / 'artifacts/training') and path.name not in {'best.pt', 'last.pt'}:
                        continue
                    files[path.suffix].append(path.relative_to(self.root).as_posix())
        images = []
        for folder in ("examples", "datasets", "图片及标签"):
            for path in sorted((self.root / folder).rglob("*")):
                if len(images) >= 500:
                    break
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"} and path.resolve().is_relative_to(self.root):
                    images.append(path.relative_to(self.root).as_posix())
        try:
            from serial.tools import list_ports
            ports = [{"port": p.device, "description": p.description} for p in list_ports.comports()]
        except ImportError:
            ports = []
        return {"configs": configs, "models": files[".kmodel"], "checkpoints": files[".pt"],
                "onnx_models": files[".onnx"], "images": images, "ports": ports,
                "dataset_reports": [p.relative_to(self.root).as_posix() for p in sorted(
                    (self.root / 'runs/gui_jobs').glob('*/dataset_report.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:100]],
                "training_manifests": [p.relative_to(self.root).as_posix() for p in sorted(
                    (self.root / 'artifacts/training').glob('*/training_manifest.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:100]],
                "capabilities": {name: importlib.util.find_spec(name) is not None
                                 for name in ("torch", "ultralytics", "onnx", "onnxruntime", "nncase")},
                "root": str(self.root), "token": self.token}

    def plan(self, action, config_value, model_value, port, job_dir, payload=None):
        payload = payload or {}
        prefix = [self.python_executable, "-u", "-B", "-m", "kbench"]
        if action == 'train':
            from kbench.training import validate_parameters
            request = payload.get('training')
            validate_parameters(request)
            if request.get('resume_manifest'):
                manifest = project_file(self.root, request['resume_manifest'], '.json')
                if not manifest.is_relative_to(self.root / 'artifacts/training') or manifest.name != 'training_manifest.json':
                    raise ValueError('续训须选择本项目生成的training_manifest.json')
            else:
                report = project_file(self.root, request.get('dataset_report'), '.json')
                if not report.is_relative_to(self.root / 'runs') or report.name != 'dataset_report.json':
                    raise ValueError('请选择数据集检查报告')
                checkpoint = Path(request.get('checkpoint', ''))
                checkpoint = checkpoint if checkpoint.is_absolute() else self.root / checkpoint
                if not checkpoint.is_file() or checkpoint.suffix.lower() != '.pt':
                    raise ValueError('请选择已有本地PT，不会自动下载')
            return [prefix[:4] + ['kbench.training', '--request', str(job_dir / 'training_request.json'),
                                 '--output', str(self.root / 'artifacts/training' / job_dir.name),
                                 '--stop', str(job_dir / 'stop.request')]]
        if action == 'dataset_scan':
            if not isinstance(payload.get('dataset'), dict):
                raise ValueError('缺少数据集检查参数')
            return [prefix[:4] + ['kbench.dataset', 'scan', '--request', str(job_dir / 'dataset_request.json'),
                                 '--output', str(job_dir / 'dataset_report.json')]]
        if action in {'dataset_preview', 'dataset_export'}:
            report = project_file(self.root, payload.get('dataset_report'), '.json')
            if not report.is_relative_to(self.root / 'runs') or report.name != 'dataset_report.json':
                raise ValueError('请选择项目runs中的数据集检查报告')
            command = prefix[:4] + ['kbench.dataset', 'render' if action == 'dataset_preview' else 'export', '--report', str(report)]
            if action == 'dataset_preview':
                index = payload.get('image_index')
                if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                    raise ValueError('图片索引无效')
                command += ['--index', str(index), '--output', str(job_dir / 'dataset_frame_result.json')]
            else:
                command += ['--project', str(self.root), '--output', str(job_dir / 'dataset_export_result.json')]
            return [command]
        if action == "preview":
            from kbench.preview import validate_source
            source = validate_source(payload.get("source"))
            mode = payload.get("mode", "stream")
            confidence = float(payload.get("confidence", .25))
            if mode not in {"stream", "pc"} or not 0 <= confidence <= 1:
                raise ValueError("预览模式或阈值无效")
            command = prefix + ["preview", "--source", source, "--output", str(job_dir), "--mode", mode,
                                "--confidence", str(confidence)]
            if mode == "pc":
                config = project_file(self.root, config_value, ".json")
                command += ["--config", str(config)]
            return [command]
        if action == "engine_check":
            return [prefix[:4] + ["kbench.engine_probe", "--output", str(job_dir / "engine_report.json")]]
        if action == "new_project":
            if not isinstance(payload.get("workspace"), dict):
                raise ValueError("缺少项目向导参数")
            return [prefix[:4] + ["kbench.workspace", "--project", str(self.root),
                                 "--request", str(job_dir / "workspace_request.json"),
                                 "--output", str(job_dir / "workspace_result.json")]]
        if action == "export":
            source = project_file(self.root, payload.get("checkpoint"), ".pt")
            sample_value = payload.get("sample")
            if not isinstance(sample_value, str) or Path(sample_value).suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                raise ValueError("请选择样例图片")
            sample = project_file(self.root, sample_value, Path(sample_value).suffix)
            size = payload.get("size", 320)
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 32:
                raise ValueError("输入尺寸必须是32的正整数倍")
            destination = self.root / "artifacts" / "gui" / job_dir.name / "model.onnx"
            return [prefix + ["export-onnx", str(source), "--sample", str(sample),
                              "--size", str(size), "--output", str(destination)]]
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
        if action not in {"local_check", "board_check", "benchmark", "compile"}:
            raise ValueError("Unknown action")
        config = project_file(self.root, config_value, ".json")
        if config.parent != self.root / "experiments":
            raise ValueError("配置必须位于 experiments 目录")
        parsed_config = load_config(config)
        if action == "compile":
            if not parsed_config.compile.calibration_dir or parsed_config.compile.calibration_count <= 0:
                raise ValueError("该配置没有训练集校准数据，不能编译。请选择含校准集的实验配置")
            if parsed_config.compile.compiler_version != parsed_config.compile.runtime_version:
                raise ValueError("编译器与runtime配置版本不一致")
            if payload.get("onnx"):
                project_file(self.root, payload["onnx"], ".onnx")
            # Worker creates a validated configuration copy for an optional ONNX
            # replacement. User configurations are never rewritten.
            # Scientific dependencies are checked in the engine process. The
            # native desktop launcher can therefore be packaged independently.
            destination = self.root / "artifacts" / "gui" / job_dir.name
            return [prefix[:4] + ["kbench.gui_compile", "--project", str(self.root),
                                 "--config", str(config), "--output", str(destination),
                                 *(["--onnx", payload["onnx"]] if payload.get("onnx") else [])]]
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
        if action == "export" and payload.get("ack_trusted_pt") is not True:
            raise ValueError("请先确认PT权重来源可信；加载权重可能执行其中的代码")
        if action in {"board_check", "benchmark"} and payload.get("ack_interrupt") is not True:
            raise ValueError("请先确认允许中断板端当前程序")
        with self.lock:
            if self.job and self.job["status"] == "running":
                raise ValueError("已有任务正在运行，请等待完成")
            job_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
            job_dir = self.root / "runs" / "gui_jobs" / job_id
            commands = self.plan(action, payload.get("config"), payload.get("model"), payload.get("port"), job_dir, payload)
            job_dir.mkdir(parents=True)
            if action == "new_project":
                (job_dir / "workspace_request.json").write_text(json.dumps(payload["workspace"], ensure_ascii=False), encoding="utf-8")
            if action == 'dataset_scan':
                (job_dir / 'dataset_request.json').write_text(json.dumps(payload['dataset'], ensure_ascii=False), encoding='utf-8')
            if action == 'train':
                (job_dir / 'training_request.json').write_text(json.dumps(payload['training'], ensure_ascii=False), encoding='utf-8')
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

    def stop_preview(self):
        with self.lock:
            if self.job and self.job["status"] == "running" and self.job["action"] == "preview":
                (self.root / self.job["directory"] / "stop.request").touch()

    def stop_training(self):
        with self.lock:
            if self.job and self.job['status'] == 'running' and self.job['action'] == 'train':
                (self.root / self.job['directory'] / 'stop.request').touch()
                return True
        return False

    def _execute(self, commands, job_dir):
        try:
            with (job_dir / "console.log").open("w", encoding="utf-8", buffering=1) as log:
                for step, command in enumerate(commands, 1):
                    with self.lock:
                        self.job["step"] = step
                        self._save()
                    log.write(f"[界面] 步骤 {step}/{len(commands)}: {command[4]} {command[5]}\n")
                    # A frozen desktop app must not inject its bundled DLLs
                    # into a separately configured Python engine on Windows.
                    frozen_windows = sys.platform == "win32" and getattr(sys, "frozen", False)
                    if frozen_windows:
                        import ctypes
                        ctypes.windll.kernel32.SetDllDirectoryW(None)
                    try:
                        process = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, text=True,
                                               encoding="utf-8", errors="replace",
                                               env=self._environment(self.root, self.python_executable),
                                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    finally:
                        if frozen_windows:
                            ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS)
                    with process.stdout:
                        for line in process.stdout:
                            log.write(line)
                    code = process.wait()
                    if code:
                        break
            with self.lock:
                self.job.update(status="ok" if code == 0 else "failed", returncode=code,
                                completed_utc=datetime.now(timezone.utc).isoformat())
                artifact_dir = self.root / "artifacts" / "gui" / job_dir.name
                self.job["artifacts"] = [p.relative_to(self.root).as_posix() for p in sorted(artifact_dir.glob("*")) if p.is_file()]
                config_copy = self.root / "experiments" / ("gui_" + job_dir.name + ".json")
                if config_copy.is_file():
                    self.job["generated_config"] = config_copy.relative_to(self.root).as_posix()
                for name in ("workspace_result", "engine_report", "dataset_frame_result", "dataset_export_result"):
                    result_path = job_dir / (name + ".json")
                    if result_path.is_file():
                        self.job[name] = json.loads(result_path.read_text(encoding="utf-8"))
                training_result = self.root / 'artifacts/training' / job_dir.name / 'training_result.json'
                if self.job['action'] == 'train' and training_result.is_file():
                    self.job['training_result'] = json.loads(training_result.read_text(encoding='utf-8'))
                self._save()
        except Exception as exc:
            with self.lock:
                self.job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                self._save()

    @staticmethod
    def _environment(root=None, engine=None):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("_PYI_") and k != "_MEIPASS2"}
        env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        env.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
        if root is not None:
            cache = Path(root) / "work/runtime/ultralytics"
            cache.mkdir(parents=True, exist_ok=True)
            env.setdefault("YOLO_CONFIG_DIR", str(cache))
        if engine is not None:
            for prefix in (Path(engine).parent, Path(engine).parent.parent):
                plugins = prefix / "Lib/site-packages/nncase/modules"
                if plugins.is_dir():
                    env.setdefault("NNCASE_PLUGIN_PATH", str(plugins))
                    env["PATH"] = str(prefix / "Library/bin") + os.pathsep + str(plugins.parent.parent) + os.pathsep + env.get("PATH", "")
                    break
        return env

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
            if job['action'] == 'train':
                try:
                    job['training'] = json.loads((self.root / 'artifacts/training' / folder.name / 'training_status.json').read_text(encoding='utf-8'))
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
            except (ValueError, OSError, ImportError) as exc:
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
            except (ValueError, OSError, ImportError) as exc:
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
