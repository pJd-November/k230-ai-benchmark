K230 Bench Workstation - native Windows desktop client

Double-click K230BenchDesktop.exe. Keep the _internal folder beside it.
No browser or HTTP service is required.

Select a complete k230-ai-benchmark project and an external Python engine in
Settings. The AI toolchain is NOT bundled. Use Engine Check to test actual
imports, versions and compiler initialization.

New Project Wizard imports PT/ONNX, validation images, YOLO labels and optional
calibration images/kmodel. It copies assets and creates configuration files.
The three-image example runs with Ctrl+R without a connected board.

Guides in the source project: docs/desktop.md and docs/workstation.md
Project: https://github.com/pJd-November/k230-ai-benchmark
