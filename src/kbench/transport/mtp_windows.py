"""Windows Portable Devices transport for the CanMV MTP storage."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


class MTPError(RuntimeError):
    """MTP operation failed with a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def select_single_device(devices: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not devices:
        raise MTPError("MTP_DEVICE_NOT_FOUND", "未发现名为 CanMV 的 MTP 设备")
    if len(devices) > 1:
        raise MTPError(
            "MTP_MULTIPLE_DEVICES",
            f"发现 {len(devices)} 个 CanMV MTP 设备，无法安全确定目标",
        )
    return dict(devices[0])


def parse_helper_result(lines: Sequence[str], returncode: int) -> dict[str, Any]:
    prefix = "KBENCH_MTP_RESULT "
    records = [line[len(prefix) :] for line in lines if line.startswith(prefix)]
    if not records:
        raise MTPError(
            "MTP_HELPER_PROTOCOL_ERROR",
            f"MTP helper 未返回结构化结果（exit={returncode}）",
        )
    try:
        result = json.loads(records[-1])
    except json.JSONDecodeError as exc:
        raise MTPError("MTP_HELPER_PROTOCOL_ERROR", f"MTP helper JSON 无效: {exc}") from exc
    if returncode != 0 or result.get("status") != "ok":
        raise MTPError(
            str(result.get("code", "MTP_OPERATION_FAILED")),
            str(result.get("message", f"MTP helper 退出码 {returncode}")),
        )
    return result


@dataclass
class WindowsCanMVMTP:
    helper_path: Path
    timeout_seconds: int = 180
    emit: Callable[[str], None] = print

    def _invoke(self, action: str, **parameters: object) -> dict[str, Any]:
        executable = shutil.which("pwsh") or shutil.which("powershell")
        if executable is None:
            raise MTPError("POWERSHELL_NOT_FOUND", "Windows PowerShell/pwsh 不可用")
        command = [
            executable,
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(self.helper_path.resolve()),
            "-Action",
            action,
            "-TimeoutSeconds",
            str(self.timeout_seconds),
        ]
        for key, value in parameters.items():
            command.extend([f"-{key}", str(value)])
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as exc:
            raise MTPError("MTP_HELPER_START_FAILED", str(exc)) from exc
        assert process.stdout is not None
        lines: list[str] = []
        try:
            for raw_line in process.stdout:
                line = raw_line.rstrip("\r\n")
                lines.append(line)
                if line and not line.startswith("KBENCH_MTP_RESULT "):
                    self.emit(line)
            returncode = process.wait(timeout=self.timeout_seconds + 30)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.wait()
            raise MTPError("MTP_HELPER_TIMEOUT", f"MTP {action} helper 超时") from exc
        return parse_helper_result(lines, returncode)

    def probe(self) -> dict[str, Any]:
        result = self._invoke("Probe")
        return select_single_device(result.get("devices", []))

    def deploy(self, source: Path) -> dict[str, Any]:
        return self._invoke("Deploy", Source=str(source.resolve()))

    def pull(self, remote_name: str, destination: Path) -> Path:
        result = self._invoke(
            "Pull", RemoteName=remote_name, Destination=str(destination.resolve())
        )
        return Path(str(result["path"])).resolve()
