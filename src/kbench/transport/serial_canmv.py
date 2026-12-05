"""USB CDC discovery and CanMV REPL batch-run control."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable


CANMV_VID = 0x1209
CANMV_PID = 0xABD1


class SerialCanMVError(RuntimeError):
    """Serial operation failed with a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _value(item: object, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def select_serial_port(candidates: Iterable[object], requested: str | None = None) -> str:
    ports = list(candidates)
    if requested:
        matches = [p for p in ports if str(_value(p, "device")).casefold() == requested.casefold()]
        if not matches:
            raise SerialCanMVError(
                "SERIAL_PORT_NOT_FOUND", f"指定串口 {requested} 当前不存在"
            )
        return str(_value(matches[0], "device"))
    matches = [
        p
        for p in ports
        if _value(p, "vid") == CANMV_VID and _value(p, "pid") == CANMV_PID
    ]
    if not matches:
        raise SerialCanMVError(
            "SERIAL_DEVICE_NOT_FOUND",
            "未发现 VID=1209 PID=ABD1 的 CanMV USB CDC 串口",
        )
    if len(matches) > 1:
        names = ", ".join(str(_value(p, "device")) for p in matches)
        raise SerialCanMVError(
            "SERIAL_MULTIPLE_DEVICES", f"发现多个 CanMV 串口（{names}），请用 --port 指定"
        )
    return str(_value(matches[0], "device"))


def parse_batch_event(line: str) -> tuple[str, dict[str, Any]] | None:
    parts = line.strip().split()
    if not parts:
        return None
    if parts[0] == "KBENCH_BATCH_READY" and len(parts) >= 2:
        return "ready", {"total": int(parts[1])}
    if parts[0] == "KBENCH_BATCH_PROGRESS" and len(parts) >= 4:
        return "progress", {
            "completed": int(parts[1]),
            "total": int(parts[2]),
            "failed": int(parts[3]),
        }
    if parts[0] == "KBENCH_BATCH_DONE" and len(parts) >= 4:
        return "done", {
            "completed": int(parts[1]),
            "failed": int(parts[2]),
            "path": " ".join(parts[3:]),
        }
    if parts[0] == "KBENCH_BATCH_FAILED":
        return "failed", {"message": " ".join(parts[1:]) or "unknown board error"}
    return None


@dataclass
class CanMVSerialRunner:
    port: str
    baudrate: int = 2_000_000
    timeout_seconds: int = 300
    emit: Callable[[str], None] = print
    serial_factory: Callable[..., object] | None = None
    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep

    def run(self, remote_root: str) -> dict[str, Any]:
        if self.serial_factory is None:
            try:
                import serial
            except ImportError as exc:
                raise SerialCanMVError(
                    "PYSERIAL_NOT_INSTALLED", "缺少 pyserial，请在 k230bench 环境安装依赖"
                ) from exc
            factory = serial.Serial
            serial_errors = (serial.SerialException, OSError)
        else:
            factory = self.serial_factory
            serial_errors = (Exception,)
        try:
            connection = factory(
                port=self.port,
                baudrate=self.baudrate,
                timeout=0.25,
                write_timeout=3,
            )
        except serial_errors as exc:
            raise SerialCanMVError(
                "SERIAL_PORT_BUSY",
                f"无法打开 {self.port}；请关闭 MobaXterm 等占用串口的软件: {exc}",
            ) from exc

        command = (
            "import sys;"
            f"p={remote_root!r};"
            "sys.path.insert(0,p) if p not in sys.path else None;"
            "sys.modules.pop('runner_config',None);"
            "sys.modules.pop('batch_runner',None);"
            "import batch_runner;batch_runner.main()"
        )
        deadline = self.monotonic() + self.timeout_seconds
        try:
            connection.write(b"\x03\x03")
            connection.flush()
            self.sleep(1.0)
            if hasattr(connection, "reset_input_buffer"):
                connection.reset_input_buffer()
            connection.write(command.encode("utf-8") + b"\r\n")
            connection.flush()
            while self.monotonic() < deadline:
                raw = connection.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self.emit(f"[board] {line}")
                event = parse_batch_event(line)
                if event is None:
                    continue
                kind, payload = event
                if kind == "failed":
                    raise SerialCanMVError("BOARD_REPORTED_FAILURE", payload["message"])
                if kind == "done":
                    if payload["failed"]:
                        raise SerialCanMVError(
                            "BOARD_SAMPLE_FAILURES",
                            f"板端完成但有 {payload['failed']} 个样本失败",
                        )
                    return payload
            raise SerialCanMVError(
                "BOARD_RUN_TIMEOUT", f"板端运行超过 {self.timeout_seconds} 秒"
            )
        finally:
            connection.close()


def discover_canmv_port(requested: str | None = None) -> str:
    try:
        from serial.tools import list_ports
    except ImportError as exc:
        raise SerialCanMVError(
            "PYSERIAL_NOT_INSTALLED", "缺少 pyserial，请在 k230bench 环境安装依赖"
        ) from exc
    return select_serial_port(list_ports.comports(), requested)
