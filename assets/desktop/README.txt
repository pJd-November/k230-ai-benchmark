K230 Bench Workstation - native Windows desktop client

Double-click K230BenchDesktop.exe. Keep the _internal folder beside it.
No browser or HTTP service is required.

Select a complete k230-ai-benchmark project and an external Python engine in
Settings. The AI toolchain is NOT bundled. Use Engine Check to test actual
imports, versions and compiler initialization.

New Project Wizard imports PT/ONNX, validation images, YOLO labels and optional
calibration images/kmodel. It copies assets and creates configuration files.
The three-image example runs with Ctrl+R without a connected board.

The Dataset page works without a model: inspect YOLO train/val images and labels,
browse boxes, locate errors, launch an existing LabelImg, and export training YAML.
It does not train models or automatically edit source labels. Double-click the
image for a larger view; task logs are expandable and open automatically on failure.

Guides in the source project: docs/desktop.md and docs/workstation.md
Project: https://github.com/pJd-November/k230-ai-benchmark
