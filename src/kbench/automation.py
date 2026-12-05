"""End-to-end Windows automation for one isolated K230 benchmark run."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from kbench.config import ExperimentConfig
from kbench.deploy.canmv import prepare_canmv_batch
from kbench.evaluate import evaluate_run, read_jsonl
from kbench.reference.run import run_reference
from kbench.transport.mtp_windows import MTPError, WindowsCanMVMTP
from kbench.transport.serial_canmv import (
    CanMVSerialRunner,
    SerialCanMVError,
    discover_canmv_port,
)


class AutomationError(RuntimeError):
    """End-to-end run failure with a stable code and stage."""

    def __init__(self, code: str, message: str, stage: str = "unknown") -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_board_results(results_path: Path, manifest_path: Path) -> dict[str, Any]:
    """Fail early when board output is incomplete or does not match deployed inputs."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    events = read_jsonl(results_path)
    samples = [event for event in events if event.get("type") == "sample"]
    summaries = [event for event in events if event.get("type") == "summary"]
    if len(summaries) != 1:
        raise AutomationError(
            "RESULT_SUMMARY_INVALID", "板端结果必须包含且仅包含一个 summary", "verify_results"
        )
    summary = summaries[0]
    expected_count = len(manifest["images"])
    if (
        summary.get("status") != "ok"
        or int(summary.get("completed", -1)) != expected_count
        or int(summary.get("failed", -1)) != 0
        or len(samples) != expected_count
    ):
        raise AutomationError(
            "RESULT_COUNT_MISMATCH",
            f"板端结果不完整：samples={len(samples)}/{expected_count}, "
            f"completed={summary.get('completed')}, failed={summary.get('failed')}",
            "verify_results",
        )
    expected_hashes = {item["id"]: item["sha256"] for item in manifest["images"]}
    actual_ids: set[str] = set()
    for event in samples:
        sample_id = str(event.get("id", ""))
        if sample_id in actual_ids or sample_id not in expected_hashes:
            raise AutomationError(
                "RESULT_SAMPLE_SET_MISMATCH",
                f"板端结果包含重复或未知样本: {sample_id}",
                "verify_results",
            )
        actual_ids.add(sample_id)
        if event.get("sha256") != expected_hashes[sample_id]:
            raise AutomationError(
                "RESULT_HASH_MISMATCH",
                f"板端结果中的图像哈希与部署清单不一致: {sample_id}",
                "verify_results",
            )
        if event.get("status") != "ok":
            raise AutomationError(
                "RESULT_SAMPLE_FAILURE", f"板端样本失败: {sample_id}", "verify_results"
            )
    if actual_ids != set(expected_hashes):
        raise AutomationError(
            "RESULT_SAMPLE_SET_MISMATCH", "板端结果样本集合与部署清单不一致", "verify_results"
        )
    system = next((event for event in events if event.get("type") == "system"), None)
    if not system or system.get("model_sha256") != manifest["model"]["sha256"]:
        raise AutomationError(
            "RESULT_MODEL_HASH_MISMATCH",
            "板端报告的模型哈希与部署清单不一致",
            "verify_results",
        )
    return summary


@dataclass(frozen=True)
class AutomatedRunResult:
    run_id: str
    output_dir: Path
    report_path: Path
    remote_root: str
    port: str
    evaluation: dict[str, Any]


class _RunJournal:
    def __init__(self, path: Path, initial: dict[str, Any]) -> None:
        self.path = path
        self.data = initial
        self.write()

    def write(self) -> None:
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def stage(self, name: str, **details: Any) -> None:
        self.data["stage"] = name
        self.data["updated_utc"] = _utc_now()
        self.data["stages"].append({"name": name, "utc": self.data["updated_utc"], **details})
        self.write()


def run_automated_benchmark(
    config: ExperimentConfig,
    model_path: Path,
    *,
    port: str | None = None,
    output_dir: Path | None = None,
    emit: Callable[[str], None] = print,
) -> AutomatedRunResult:
    """Deploy, execute, retrieve, validate, evaluate, and report one K230 run."""

    project_root = config.source_path.parent.parent.resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    run_id = f"{config.name}_{timestamp}_{suffix}"
    remote_name = f"kbench_{timestamp}_{suffix}"
    remote_root = f"/sdcard/{remote_name}"
    run_dir = (output_dir or project_root / "runs" / run_id).resolve()
    try:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise AutomationError(
                "OUTPUT_NOT_EMPTY", f"输出目录不是空目录: {run_dir}", "preflight"
            )
        run_dir.mkdir(parents=True, exist_ok=True)
    except AutomationError:
        raise
    except OSError as exc:
        raise AutomationError(
            "OUTPUT_CREATE_FAILED", f"无法创建输出目录 {run_dir}: {exc}", "preflight"
        ) from exc
    journal = _RunJournal(
        run_dir / "run_status.json",
        {
            "schema_version": 1,
            "run_id": run_id,
            "status": "running",
            "stage": "created",
            "started_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "config": str(config.source_path),
            "model": str(model_path.resolve()),
            "remote_root": remote_root,
            "stages": [],
        },
    )
    current_stage = "preflight"
    try:
        journal.stage(current_stage)
        from kbench.preflight import check_local, check_board
        journal.data["local_checks"] = check_local(config, model_path.resolve())
        if platform.system() != "Windows":
            raise AutomationError("WINDOWS_REQUIRED", "MTP 自动部署目前仅支持 Windows", current_stage)
        model_path = model_path.resolve()
        if not model_path.is_file():
            raise AutomationError("KMODEL_NOT_FOUND", f"kmodel 不存在: {model_path}", current_stage)
        if model_path.read_bytes()[:4] != b"LDMK":
            raise AutomationError("KMODEL_HEADER_INVALID", "模型不是有效的 LDMK kmodel", current_stage)
        source_model = Path(config.model.source)
        source_model = (
            source_model if source_model.is_absolute() else project_root / source_model
        ).resolve()
        if not source_model.is_file():
            raise AutomationError(
                "REFERENCE_MODEL_NOT_FOUND", f"ONNX 参考模型不存在: {source_model}", current_stage
            )
        if (
            config.compile.compiler_version
            and config.compile.runtime_version
            and config.compile.compiler_version != config.compile.runtime_version
        ):
            raise AutomationError(
                "NNCASE_VERSION_MISMATCH",
                "配置中的 nncase compiler/runtime 版本不一致",
                current_stage,
            )
        journal.data["model_sha256"] = _sha256(model_path)
        journal.data["python"] = sys.executable
        journal.write()

        current_stage = "prepare_bundle"
        journal.stage(current_stage)
        bundle_root = project_root / "work" / "automation" / run_id / remote_name
        bundle = prepare_canmv_batch(config, model_path, bundle_root, remote_root)
        evidence_dir = run_dir / "evidence"
        evidence_dir.mkdir()
        shutil.copy2(config.source_path, evidence_dir / "experiment.json")
        shutil.copy2(bundle.manifest_path, evidence_dir / "board_manifest.json")
        shutil.copy2(bundle.deployment_manifest_path, evidence_dir / "deploy_manifest.json")
        for source in sorted(model_path.parent.iterdir()):
            if source.is_file() and source.suffix.lower() in {".json", ".log"}:
                shutil.copy2(source, evidence_dir / source.name)

        helper = project_root / "scripts" / "canmv_mtp.ps1"
        mtp = WindowsCanMVMTP(helper, timeout_seconds=min(config.runtime.timeout_seconds, 300), emit=emit)
        current_stage = "probe_mtp"
        journal.stage(current_stage)
        device = mtp.probe()
        if not device.get("sdcard"):
            raise AutomationError("MTP_SDCARD_NOT_FOUND", "CanMV 未暴露 sdcard 存储", current_stage)
        journal.data["mtp_device"] = device
        journal.write()

        current_stage = "probe_serial"
        journal.stage(current_stage)
        selected_port = discover_canmv_port(port)
        journal.data["port"] = selected_port
        journal.write()

        current_stage = "board_preflight"
        journal.stage(current_stage)
        profile = json.loads((project_root / config.compile.board_profile).read_text(encoding="utf-8"))
        journal.data["board_checks"] = check_board(
            selected_port, sum(p.stat().st_size for p in bundle.root.rglob("*") if p.is_file()),
            profile["firmware"].get("canmv_version"),
        )
        journal.write()

        current_stage = "deploy"
        journal.stage(current_stage, bundle=str(bundle.root), images=bundle.image_count)
        deployment = mtp.deploy(bundle.root)
        journal.data["deployment"] = deployment
        journal.write()

        current_stage = "board_run"
        journal.stage(current_stage, port=selected_port)
        board_result = CanMVSerialRunner(
            selected_port,
            timeout_seconds=config.runtime.timeout_seconds,
            emit=emit,
        ).run(remote_root)
        journal.data["board_result"] = board_result
        journal.write()

        current_stage = "pull_results"
        journal.stage(current_stage)
        board_jsonl = mtp.pull(remote_name, run_dir / "board")

        current_stage = "verify_results"
        journal.stage(current_stage)
        board_summary = verify_board_results(board_jsonl, bundle.manifest_path)
        journal.data["board_summary"] = board_summary
        journal.write()

        current_stage = "reference"
        journal.stage(current_stage)
        last_reference_progress = 0

        def reference_progress(completed: int, total: int) -> None:
            nonlocal last_reference_progress
            if completed == total or completed - last_reference_progress >= 10:
                emit(f"[reference] {completed}/{total}")
                last_reference_progress = completed

        reference_jsonl = run_dir / "reference" / "results.jsonl"
        reference_summary = run_reference(
            config, reference_jsonl, progress=reference_progress
        )
        if reference_summary["status"] != "ok":
            raise AutomationError(
                "REFERENCE_RUN_FAILED",
                f"ONNX 参考推理失败 {reference_summary['failed']} 个样本",
                current_stage,
            )
        journal.data["reference_summary"] = reference_summary
        journal.write()

        current_stage = "evaluate"
        journal.stage(current_stage)
        evaluation = evaluate_run(config, board_jsonl, reference_jsonl, run_dir)
        if evaluation["status"] != "ok":
            raise AutomationError(
                "EVALUATION_INTEGRITY_FAILED", "报告完整性检查未通过", current_stage
            )

        journal.data["status"] = "ok"
        journal.data["completed_utc"] = _utc_now()
        journal.stage("complete", report=str(run_dir / "report.html"))
        return AutomatedRunResult(
            run_id=run_id,
            output_dir=run_dir,
            report_path=run_dir / "report.html",
            remote_root=remote_root,
            port=selected_port,
            evaluation=evaluation,
        )
    except (MTPError, SerialCanMVError, AutomationError) as exc:
        code = exc.code
        stage = exc.stage if isinstance(exc, AutomationError) else current_stage
        wrapped = exc if isinstance(exc, AutomationError) else AutomationError(code, str(exc), stage)
        journal.data.update(
            {
                "status": "failed",
                "stage": stage,
                "error": {"code": code, "message": str(exc)},
                "completed_utc": _utc_now(),
            }
        )
        journal.write()
        raise wrapped
    except Exception as exc:
        journal.data.update(
            {
                "status": "failed",
                "stage": current_stage,
                "error": {"code": "UNEXPECTED_ERROR", "message": f"{type(exc).__name__}: {exc}"},
                "completed_utc": _utc_now(),
            }
        )
        journal.write()
        raise AutomationError("UNEXPECTED_ERROR", f"{type(exc).__name__}: {exc}", current_stage) from exc
