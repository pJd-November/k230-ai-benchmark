"""Experiment configuration loading and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


SUPPORTED_TASKS = {"classification", "detection", "segmentation", "pose"}


@dataclass(frozen=True)
class ModelConfig:
    source: str
    task: str
    input_shape: tuple[int, ...]
    adapter: str = "generic"
    input_name: str = "images"
    output_names: tuple[str, ...] = ()
    class_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompileConfig:
    target: str = "k230"
    compiler: str = "nncase"
    compiler_version: str | None = None
    runtime_version: str | None = None
    board_profile: str | None = None
    input_type: str = "uint8"
    weight_type: str = "int8"
    calibration_dir: str | None = None
    calibration_count: int = 0


@dataclass(frozen=True)
class RuntimeConfig:
    warmup: int = 20
    repeat: int = 100
    input: str = "dataset"
    timeout_seconds: int = 300


@dataclass(frozen=True)
class ExperimentConfig:
    schema_version: int
    name: str
    seed: int
    model: ModelConfig
    preprocess: Mapping[str, Any]
    compile: CompileConfig
    runtime: RuntimeConfig
    metrics: Mapping[str, Any]
    source_path: Path


def _require_mapping(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key)
    if not isinstance(value, Mapping):
        raise ConfigError(f"'{key}' must be an object")
    return value


def _positive_int(value: Any, field: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"'{field}' must be an integer")
    lower_bound = 0 if allow_zero else 1
    if value < lower_bound:
        comparator = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"'{field}' must be {comparator}")
    return value


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ConfigError(f"'{field}' must be an array of non-empty strings")
    return tuple(item.strip() for item in value)


def _optional_string(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{field}' must be a non-empty string when provided")
    return value.strip()


def _load_raw(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        raise ConfigError(f"configuration file does not exist: {path}")

    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ConfigError("YAML support requires: pip install -e '.[yaml]'") from exc
        data = yaml.safe_load(text)
    else:
        raise ConfigError("configuration must use .json, .yaml, or .yml")

    if not isinstance(data, Mapping):
        raise ConfigError("configuration root must be an object")
    return data


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate one experiment configuration."""

    source_path = Path(path).resolve()
    data = _load_raw(source_path)

    schema_version = _positive_int(data.get("schema_version", 1), "schema_version")
    experiment = _require_mapping(data, "experiment")
    model = _require_mapping(data, "model")
    preprocess = _require_mapping(data, "preprocess")
    compile_data = _require_mapping(data, "compile")
    runtime_data = _require_mapping(data, "runtime")
    metrics = _require_mapping(data, "metrics")

    name = experiment.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("'experiment.name' must be a non-empty string")
    seed = experiment.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError("'experiment.seed' must be an integer")

    model_source = model.get("source")
    if not isinstance(model_source, str) or not model_source.strip():
        raise ConfigError("'model.source' must be a non-empty string")
    task = model.get("task")
    if task not in SUPPORTED_TASKS:
        choices = ", ".join(sorted(SUPPORTED_TASKS))
        raise ConfigError(f"'model.task' must be one of: {choices}")
    input_shape_raw = model.get("input_shape")
    if not isinstance(input_shape_raw, list) or not input_shape_raw:
        raise ConfigError("'model.input_shape' must be a non-empty integer array")
    input_shape = tuple(
        _positive_int(value, f"model.input_shape[{index}]")
        for index, value in enumerate(input_shape_raw)
    )
    adapter = model.get("adapter", "generic")
    if not isinstance(adapter, str) or not adapter.strip():
        raise ConfigError("'model.adapter' must be a non-empty string")
    input_name = model.get("input_name", "images")
    if not isinstance(input_name, str) or not input_name.strip():
        raise ConfigError("'model.input_name' must be a non-empty string")
    output_names = _string_tuple(model.get("output_names"), "model.output_names")
    class_names = _string_tuple(model.get("class_names"), "model.class_names")

    letterbox_alignment = preprocess.get("letterbox_alignment", "center")
    if letterbox_alignment not in {"center", "top_left"}:
        raise ConfigError(
            "'preprocess.letterbox_alignment' must be one of: center, top_left"
        )
    padding_value = preprocess.get("padding_value", 114)
    if (
        isinstance(padding_value, bool)
        or not isinstance(padding_value, int)
        or not 0 <= padding_value <= 255
    ):
        raise ConfigError("'preprocess.padding_value' must be an integer from 0 to 255")

    compile_config = CompileConfig(
        target=str(compile_data.get("target", "k230")),
        compiler=str(compile_data.get("compiler", "nncase")),
        compiler_version=_optional_string(
            compile_data.get("compiler_version"), "compile.compiler_version"
        ),
        runtime_version=_optional_string(
            compile_data.get("runtime_version"), "compile.runtime_version"
        ),
        board_profile=_optional_string(
            compile_data.get("board_profile"), "compile.board_profile"
        ),
        input_type=str(compile_data.get("input_type", "uint8")),
        weight_type=str(compile_data.get("weight_type", "int8")),
        calibration_dir=compile_data.get("calibration_dir"),
        calibration_count=_positive_int(
            compile_data.get("calibration_count", 0),
            "compile.calibration_count",
            allow_zero=True,
        ),
    )
    runtime_config = RuntimeConfig(
        warmup=_positive_int(
            runtime_data.get("warmup", 20), "runtime.warmup", allow_zero=True
        ),
        repeat=_positive_int(runtime_data.get("repeat", 100), "runtime.repeat"),
        input=str(runtime_data.get("input", "dataset")),
        timeout_seconds=_positive_int(
            runtime_data.get("timeout_seconds", 300), "runtime.timeout_seconds"
        ),
    )

    return ExperimentConfig(
        schema_version=schema_version,
        name=name.strip(),
        seed=seed,
        model=ModelConfig(
            source=model_source,
            task=str(task),
            input_shape=input_shape,
            adapter=adapter.strip(),
            input_name=input_name.strip(),
            output_names=output_names,
            class_names=class_names,
        ),
        preprocess=dict(preprocess),
        compile=compile_config,
        runtime=runtime_config,
        metrics=dict(metrics),
        source_path=source_path,
    )


def build_execution_plan(config: ExperimentConfig) -> tuple[list[str], list[str]]:
    """Build a human-readable plan and non-fatal preflight warnings."""

    root = config.source_path.parent.parent
    model_source = Path(config.model.source)
    model_path = (model_source if model_source.is_absolute() else root / model_source).resolve()
    toolchain = config.compile.compiler
    if config.compile.compiler_version:
        toolchain += f" {config.compile.compiler_version}"
    steps = [
        f"Validate source model ({config.model.task}, adapter={config.model.adapter}): {model_path}",
        f"Compile model for {config.compile.target} with {toolchain}: ONNX/TFLite -> kmodel",
        "Run reference inference on the PC",
        f"Deploy artifacts and run {config.runtime.warmup} warmups",
        f"Collect {config.runtime.repeat} measured iterations from the K230",
        "Compare accuracy, summarize latency, and generate an HTML report",
    ]
    warnings: list[str] = []
    if not model_path.exists():
        warnings.append(f"source model is not present yet: {model_path}")
    if (
        config.compile.compiler_version
        and config.compile.runtime_version
        and config.compile.compiler_version != config.compile.runtime_version
    ):
        warnings.append(
            "compiler/runtime version mismatch: "
            f"{config.compile.compiler_version} != {config.compile.runtime_version}"
        )
    if config.compile.board_profile:
        board_source = Path(config.compile.board_profile)
        board_path = (board_source if board_source.is_absolute() else root / board_source).resolve()
        if not board_path.exists():
            warnings.append(f"board profile is not present yet: {board_path}")
    if config.compile.calibration_dir:
        calibration_source = Path(config.compile.calibration_dir)
        calibration_path = (
            calibration_source if calibration_source.is_absolute() else root / calibration_source
        ).resolve()
        if not calibration_path.exists():
            warnings.append(f"calibration directory is not present yet: {calibration_path}")
    if config.runtime.input not in {"dataset", "camera"}:
        runtime_source = Path(config.runtime.input)
        runtime_path = (
            runtime_source if runtime_source.is_absolute() else root / runtime_source
        ).resolve()
        if not runtime_path.exists():
            warnings.append(f"runtime input is not present yet: {runtime_path}")
    return steps, warnings
