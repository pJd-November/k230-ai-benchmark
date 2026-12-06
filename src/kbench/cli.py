"""Command-line interface for kbench."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import platform
import shutil
import struct
import sys
from pathlib import Path

from kbench import __version__
from kbench.config import ConfigError, build_execution_plan, load_config
from kbench.report.html import write_demo_report


def _available(module: str) -> str:
    return "available" if importlib.util.find_spec(module) else "not installed"


def command_doctor(_: argparse.Namespace) -> int:
    print(f"kbench {__version__}")
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"Platform: {platform.platform()}")
    print(f"PyYAML: {_available('yaml')}")
    print(f"ONNX: {_available('onnx')}")
    print(f"ONNX Runtime: {_available('onnxruntime')}")
    print(f"nncase Python package: {_available('nncase')}")
    print(f"PySerial: {_available('serial')}")
    print(f"dotnet: {shutil.which('dotnet') or 'not found'}")
    print(f"PowerShell: {shutil.which('pwsh') or shutil.which('powershell') or 'not found'}")
    print("K230 transport: Windows MTP + CanMV USB CDC automation")
    return 0


def command_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(f"OK: {config.name}")
    print(f"  task: {config.model.task}")
    print(f"  input shape: {list(config.model.input_shape)}")
    print(
        "  toolchain: "
        f"{config.compile.compiler} {config.compile.compiler_version or '(unpinned)'} "
        f"-> runtime {config.compile.runtime_version or '(unknown)'}"
    )
    print(f"  warmup/repeat: {config.runtime.warmup}/{config.runtime.repeat}")
    return 0


def command_plan(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    steps, warnings = build_execution_plan(config)
    print(f"Execution plan: {config.name}")
    for index, step in enumerate(steps, start=1):
        print(f"  {index}. {step}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


def command_report_demo(args: argparse.Namespace) -> int:
    output = Path(args.output)
    write_demo_report(output)
    print(f"Demo report written to: {output.resolve()}")
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def command_compile(args: argparse.Namespace) -> int:
    from kbench.converter.nncase import NncaseConverter

    config = load_config(args.config)
    if config.compile.compiler != "nncase":
        raise ConfigError(
            f"unsupported compiler backend: {config.compile.compiler}"
        )
    output = Path(args.output or f"artifacts/{config.name}")
    artifact = NncaseConverter().convert(config, output)
    print("Compilation complete")
    print(f"  kmodel: {artifact.model_path}")
    print(f"  SHA256: {_sha256(artifact.model_path)}")
    print(f"  nncase: {artifact.compiler_version}")
    print(f"  log: {artifact.log_path}")
    if artifact.manifest_path:
        print(f"  manifest: {artifact.manifest_path}")
    if artifact.calibration_manifest_path:
        print(f"  calibration: {artifact.calibration_manifest_path}")
    return 0


def command_prepare_board(args: argparse.Namespace) -> int:
    from kbench.deploy.canmv import prepare_canmv_batch

    config = load_config(args.config)
    bundle = prepare_canmv_batch(
        config,
        Path(args.model),
        Path(args.output),
        args.board_root,
    )
    print("CanMV batch bundle complete")
    print(f"  directory: {bundle.root}")
    print(f"  images: {bundle.image_count}")
    print(f"  total bytes: {bundle.total_bytes}")
    print(f"  manifest: {bundle.manifest_path}")
    print(f"  board destination: {args.board_root}")
    return 0


def command_reference(args: argparse.Namespace) -> int:
    from kbench.reference.run import run_reference

    config = load_config(args.config)
    output = Path(args.output).resolve()
    summary = run_reference(config, output)
    print(
        f"Reference inference complete: {summary['completed']}/{summary['expected']}, "
        f"failed={summary['failed']}"
    )
    print(f"  output: {output}")
    return 0 if summary["status"] == "ok" else 1


def command_run(args: argparse.Namespace) -> int:
    from kbench.automation import AutomationError, run_automated_benchmark

    config = load_config(args.config)
    try:
        result = run_automated_benchmark(
            config,
            Path(args.model),
            port=args.port,
            output_dir=Path(args.output).resolve() if args.output else None,
        )
    except AutomationError as exc:
        print(f"AUTOMATION FAILED [{exc.code}] stage={exc.stage}: {exc}", file=sys.stderr)
        return 1
    board = result.evaluation["accuracy"]["board_int8"]
    latency = result.evaluation["latency"]["pipeline_ms"]
    print("Automation complete")
    print(f"  run: {result.run_id}")
    print(f"  board: {result.port} -> {result.remote_root}")
    print(f"  mAP50/mAP50-95: {board['map50']:.4f}/{board['map50_95']:.4f}")
    print(
        f"  pipeline P50/P90/P95/P99 ms: "
        f"{latency['p50_ms']:.3f}/{latency['p90_ms']:.3f}/"
        f"{latency['p95_ms']:.3f}/{latency['p99_ms']:.3f}"
    )
    print(f"  report: {result.report_path}")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    from kbench.evaluate import evaluate_run

    config = load_config(args.config)
    result = evaluate_run(
        config,
        Path(args.board_jsonl).resolve(),
        Path(args.reference_jsonl).resolve(),
        Path(args.output_dir).resolve(),
    )
    board = result["accuracy"]["board_int8"]
    reference = result["accuracy"]["reference_fp32"]
    print(f"Evaluation status: {result['status']}")
    print(
        f"  board: mAP50={board['map50']:.4f}, "
        f"mAP50-95={board['map50_95']:.4f}"
    )
    print(
        f"  reference: mAP50={reference['map50']:.4f}, "
        f"mAP50-95={reference['map50_95']:.4f}"
    )
    print(f"  output: {Path(args.output_dir).resolve()}")
    return 0 if result["status"] == "ok" else 1


def command_inspect_kmodel(args: argparse.Namespace) -> int:
    path = Path(args.model).resolve()
    if not path.is_file():
        raise ConfigError(f"kmodel does not exist: {path}")
    header = path.read_bytes()[:8]
    if len(header) < 8:
        raise ConfigError("kmodel is shorter than its required header")
    magic = header[:4].decode("ascii", errors="replace")
    version = struct.unpack_from("<I", header, 4)[0]
    print(f"kmodel: {path}")
    print(f"  size: {path.stat().st_size} bytes")
    print(f"  SHA256: {_sha256(path)}")
    print(f"  magic: {magic}")
    print(f"  format version field: {version}")
    if magic != "LDMK":
        print("  simulator: skipped (invalid LDMK magic)")
        return 1

    try:
        import nncase
    except ImportError:
        print("  simulator: nncase not installed")
        return 1
    # K230 simulation launches nncase.simulator.k230.sc.exe from site-packages.
    # nncase 2.9.0 does not add that directory to PATH on Windows by itself.
    site_packages = str(Path(nncase.__file__).resolve().parent.parent)
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if site_packages.casefold() not in {entry.casefold() for entry in path_entries}:
        os.environ["PATH"] = site_packages + os.pathsep + os.environ.get("PATH", "")
    try:
        simulator = nncase.Simulator()
        simulator.load_model(path.read_bytes())
    except Exception as exc:
        print(f"  simulator: LOAD_FAILED ({type(exc).__name__}: {exc})")
        print(
            "  hint: check the nncase compiler/runtime version and required runtime modules"
        )
        return 1
    print("  simulator: LOAD_OK")
    print(f"  inputs: {simulator.inputs_size}")
    print(f"  outputs: {simulator.outputs_size}")
    for index in range(simulator.inputs_size):
        print(
            f"    input[{index}]: shape={simulator.get_input_shape(index)}, "
            f"desc={simulator.get_input_desc(index)!r}"
        )
    for index in range(simulator.outputs_size):
        print(
            f"    output[{index}]: shape={simulator.get_output_shape(index)}, "
            f"desc={simulator.get_output_desc(index)!r}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kbench",
        description="K230 edge-AI benchmark orchestration toolkit",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preview = subparsers.add_parser("preview", help="receive RTSP or test video; optional PC ONNX detection, not KPU")
    preview.add_argument("--source", required=True)
    preview.add_argument("--output", required=True)
    preview.add_argument("--mode", choices=["stream", "pc"], default="stream")
    preview.add_argument("--config")
    preview.add_argument("--confidence", type=float, default=.25)
    preview.set_defaults(handler=command_preview)

    desktop = subparsers.add_parser("desktop", help="open the native desktop client (no browser)")
    desktop.add_argument("--project", default=".")
    desktop.add_argument("--python", help="external Python task engine")
    desktop.set_defaults(handler=command_desktop)

    gui = subparsers.add_parser("gui", help="open the local graphical benchmark dashboard")
    gui.add_argument("--project", default=".")
    gui.add_argument("--port", type=int, default=8765)
    gui.add_argument("--no-browser", action="store_true")
    gui.set_defaults(handler=command_gui)

    export = subparsers.add_parser("export-onnx", help="export a trusted standard YOLO detection PT with real-image validation")
    export.add_argument("model")
    export.add_argument("--output", required=True)
    export.add_argument("--sample", required=True)
    export.add_argument("--size", type=int, default=320)
    export.set_defaults(handler=command_export)

    preflight = subparsers.add_parser("preflight", help="check inputs; --board interrupts REPL and checks libraries/storage")
    preflight.add_argument("config")
    preflight.add_argument("--model", required=True)
    preflight.add_argument("--board", action="store_true")
    preflight.add_argument("--port")
    preflight.set_defaults(handler=command_preflight)

    doctor = subparsers.add_parser("doctor", help="inspect the local toolchain")
    doctor.set_defaults(handler=command_doctor)

    validate = subparsers.add_parser("validate", help="validate an experiment config")
    validate.add_argument("config")
    validate.set_defaults(handler=command_validate)

    plan = subparsers.add_parser("plan", help="preview an experiment execution plan")
    plan.add_argument("config")
    plan.set_defaults(handler=command_plan)

    report_demo = subparsers.add_parser(
        "report-demo", help="generate a static report using illustrative data"
    )
    report_demo.add_argument("--output", default="runs/demo/report.html")
    report_demo.set_defaults(handler=command_report_demo)

    compile_model = subparsers.add_parser(
        "compile", help="compile an experiment model into a K230 kmodel"
    )
    compile_model.add_argument("config")
    compile_model.add_argument("--output")
    compile_model.set_defaults(handler=command_compile)

    inspect_kmodel = subparsers.add_parser(
        "inspect-kmodel", help="inspect and simulator-load an existing kmodel"
    )
    inspect_kmodel.add_argument("model")
    inspect_kmodel.set_defaults(handler=command_inspect_kmodel)

    prepare_board = subparsers.add_parser(
        "prepare-board", help="build an SD-card batch bundle for CanMV K230"
    )
    prepare_board.add_argument("config")
    prepare_board.add_argument("--model", required=True)
    prepare_board.add_argument("--output", default="work/kbench_batch")
    prepare_board.add_argument("--board-root", default="/sdcard/kbench_batch")
    prepare_board.set_defaults(handler=command_prepare_board)

    reference = subparsers.add_parser(
        "reference", help="run ONNX Runtime reference inference on the configured dataset"
    )
    reference.add_argument("config")
    reference.add_argument("--output", default="runs/reference.jsonl")
    reference.set_defaults(handler=command_reference)

    evaluate = subparsers.add_parser(
        "evaluate", help="compare K230 and ONNX JSONL results and write a report"
    )
    evaluate.add_argument("config")
    evaluate.add_argument("--board-jsonl", required=True)
    evaluate.add_argument("--reference-jsonl", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.set_defaults(handler=command_evaluate)

    run = subparsers.add_parser(
        "run", help="automatically deploy and run a complete benchmark on a USB-connected K230"
    )
    run.add_argument("config")
    run.add_argument("--model", required=True, help="compiled K230 .kmodel")
    run.add_argument("--port", help="CanMV USB CDC port, e.g. COM3; auto-detected by default")
    run.add_argument("--output", help="empty local output directory; defaults to runs/<run-id>")
    run.set_defaults(handler=command_run)
    return parser


def command_preview(args):
    from kbench.preview import run_preview
    run_preview(args.source, Path(args.output), args.mode,
                load_config(args.config) if args.config else None, args.confidence)
    return 0


def command_desktop(args):
    from kbench.desktop import launch
    launch(args.project, args.python)
    return 0


def command_gui(args):
    from kbench.gui import serve
    try:
        serve(Path(args.project), args.port, not args.no_browser)
    except OSError as exc:
        print(f"GUI 启动失败：{exc}", file=sys.stderr)
        return 1
    return 0


def command_export(args):
    import json
    from kbench.export import export_onnx
    result = export_onnx(Path(args.model), Path(args.output), Path(args.sample), args.size)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def command_preflight(args):
    import json
    from kbench.preflight import check_local, check_board
    from kbench.transport.serial_canmv import discover_canmv_port, SerialCanMVError
    from kbench.transport.mtp_windows import WindowsCanMVMTP, MTPError
    config = load_config(args.config)
    result = {"local": check_local(config, Path(args.model).resolve())}
    if args.board:
        root = config.source_path.parent.parent
        try:
            result["mtp"] = WindowsCanMVMTP(root / "scripts/canmv_mtp.ps1", timeout_seconds=20).probe()
            if not result["mtp"].get("sdcard"):
                raise ConfigError("CanMV sdcard is not accessible")
            port = discover_canmv_port(args.port)
            from kbench.converter.nncase import IMAGE_SUFFIXES
            images = sorted(p for p in (root / config.runtime.input).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)[:config.runtime.repeat]
            needed = Path(args.model).stat().st_size + sum(p.stat().st_size for p in images) + 1024 * 1024
            profile = json.loads((root / config.compile.board_profile).read_text(encoding="utf-8"))
            result["board"] = check_board(port, needed, profile["firmware"].get("canmv_version"))
        except (SerialCanMVError, MTPError) as exc:
            print(f"PREFLIGHT FAILED [{exc.code}]: {exc}", file=sys.stderr)
            return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    except ImportError as exc:
        parser.error(f"Missing dependency: {exc}. Install the command's extras: .[onnx] or .[export].")
    return 2
