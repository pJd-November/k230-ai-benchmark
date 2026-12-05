"""Reusable ONNX Runtime reference-run orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from kbench.config import ConfigError, ExperimentConfig
from kbench.converter.nncase import IMAGE_SUFFIXES
from kbench.reference.onnx_runtime import OnnxRuntimeRunner


def run_reference(
    config: ExperimentConfig,
    output: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run the configured validation set and write the reference JSONL."""

    root = config.source_path.parent.parent
    input_path = Path(config.runtime.input)
    input_path = (input_path if input_path.is_absolute() else root / input_path).resolve()
    samples = sorted(
        path
        for path in input_path.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )[: config.runtime.repeat]
    if not samples:
        raise ConfigError(f"no reference images found in: {input_path}")

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    failed = 0
    with output.open("w", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "type": "system",
                    "source": "onnxruntime",
                    "experiment": config.name,
                    "model": config.model.source,
                    "samples": len(samples),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        runner = OnnxRuntimeRunner()
        try:
            for event_data in runner.run(config, samples):
                event = dict(event_data)
                event.update({"type": "sample", "status": "ok"})
                completed += 1
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                if progress is not None:
                    progress(completed, len(samples))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            for sample in samples[completed:]:
                stream.write(
                    json.dumps(
                        {
                            "type": "sample",
                            "status": "error",
                            "id": sample.name,
                            "error": error if failed == 0 else "reference run aborted",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                failed += 1
        summary = {
            "type": "summary",
            "status": "ok" if failed == 0 else "completed_with_errors",
            "expected": len(samples),
            "completed": completed,
            "failed": failed,
        }
        stream.write(json.dumps(summary) + "\n")
    return summary
