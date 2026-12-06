"""Check actual imports and readiness in the selected external engine."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

CHECKS = {
    "numpy": ("numpy", "1.26.4", "import numpy; assert numpy.zeros(1).shape==(1,)"),
    "onnx": ("onnx", "1.16.2", "import onnx"),
    "onnxruntime": ("onnxruntime", "1.18.1", "import onnxruntime; assert 'CPUExecutionProvider' in onnxruntime.get_available_providers()"),
    "opencv": ("opencv-python", "4.10.0.84", "import cv2"),
    "pyserial": ("pyserial", "3.5", "import serial;from serial.tools import list_ports;list_ports.comports()"),
    "torch": ("torch", "2.5.1+cpu", "import torch;assert torch.zeros(1).numel()==1"),
    "ultralytics": ("ultralytics", "8.4.104", "import ultralytics"),
    "nncase": ("nncase", "2.9.0", "import os,pathlib,nncase;os.environ.setdefault('NNCASE_PLUGIN_PATH',str(pathlib.Path(nncase.__file__).parent/'modules'));o=nncase.CompileOptions();o.target='k230';nncase.Compiler(o)"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    results = []
    for name, (distribution, expected, code) in CHECKS.items():
        try:
            installed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            if name == "opencv":
                try:
                    installed = importlib.metadata.version("opencv-python-headless")
                except importlib.metadata.PackageNotFoundError:
                    installed = None
            else:
                installed = None
        row = {"name": name, "installed": installed, "validated_version": expected}
        try:
            proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=30,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            row["status"] = "ready" if proc.returncode == 0 else "broken" if installed else "missing"
            row["detail"] = (proc.stderr + proc.stdout)[-2000:] if proc.returncode else "实际导入/最小运行检查通过"
        except subprocess.TimeoutExpired:
            row.update(status="timeout", detail="导入或初始化超过30秒")
        row["version_match"] = installed == expected
        results.append(row)
        print(f"[引擎] {name}: {row['status']} · {installed or '未安装'}", flush=True)
    by_name = {row["name"]: row["status"] == "ready" for row in results}
    by_name["nncase"] = by_name["nncase"] and next(row for row in results if row["name"] == "nncase")["version_match"]
    report = {"python": sys.executable, "python_version": sys.version.split()[0], "checks": results,
              "capabilities": {"reference": all(by_name[x] for x in ("numpy", "onnxruntime", "opencv")),
                               "export": all(by_name[x] for x in ("torch", "ultralytics", "onnx", "onnxruntime", "opencv")),
                               "compile": all(by_name[x] for x in ("nncase", "numpy", "onnx", "opencv"))},
              "limitations": "import检查不替代真实模型编译、USB/MTP权限、板端固件和干净电脑验收"}
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["capabilities"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
