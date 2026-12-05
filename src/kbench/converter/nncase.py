"""nncase 2.x converter for reproducible K230 PTQ builds."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from kbench.config import ExperimentConfig
from kbench.converter.base import ConversionArtifact
from kbench.vision.preprocess import letterbox_rgb as _shared_letterbox_rgb


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def _project_root(config: ExperimentConfig) -> Path:
    return config.source_path.parent.parent


def _resolve(root: Path, value: str | None, field: str) -> Path:
    if not value:
        raise ValueError(f"'{field}' is required for nncase PTQ conversion")
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def list_calibration_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"calibration directory does not exist: {directory}")
    files = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise ValueError(f"no calibration images found in: {directory}")
    return files


def select_calibration_images(
    directory: Path, count: int, seed: int
) -> list[Path]:
    files = list_calibration_images(directory)
    if count <= 0:
        raise ValueError("calibration_count must be positive for INT8 conversion")
    if count > len(files):
        raise ValueError(
            f"calibration_count={count} exceeds available images={len(files)}"
        )
    if count == len(files):
        return files
    selected = random.Random(seed).sample(files, count)
    return sorted(selected)


def read_image_rgb(path: Path) -> np.ndarray:
    """Read an image without relying on OpenCV's non-ASCII Windows paths."""

    import cv2

    encoded = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"failed to decode calibration image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def letterbox_rgb(
    image: np.ndarray,
    size: tuple[int, int],
    padding_value: int = 114,
    alignment: str = "center",
) -> np.ndarray:
    """Compatibility wrapper returning only the padded RGB image."""

    output, _ = _shared_letterbox_rgb(image, size, padding_value, alignment)
    return output


def prepare_calibration_tensor(
    path: Path,
    input_shape: tuple[int, ...],
    padding_value: int,
    alignment: str = "center",
) -> np.ndarray:
    if len(input_shape) != 4 or input_shape[0] != 1 or input_shape[1] != 3:
        raise ValueError(
            "nncase image calibration currently requires NCHW shape [1,3,H,W]"
        )
    image = read_image_rgb(path)
    image = letterbox_rgb(
        image,
        (input_shape[2], input_shape[3]),
        padding_value,
        alignment,
    )
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None, ...], dtype=np.uint8)


def _json_dump(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


class NncaseConverter:
    def convert(self, config: ExperimentConfig, output_dir: Path) -> ConversionArtifact:
        try:
            import nncase
        except ImportError as exc:
            raise RuntimeError("nncase is not installed in the active Python environment") from exc

        root = _project_root(config)
        source = _resolve(root, config.model.source, "model.source")
        calibration_dir = _resolve(
            root, config.compile.calibration_dir, "compile.calibration_dir"
        )
        if not source.is_file():
            raise FileNotFoundError(f"source model does not exist: {source}")
        if source.suffix.lower() != ".onnx":
            raise ValueError("the first nncase backend implementation supports ONNX only")

        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / "nncase.log"
        kmodel_path = output_dir / f"{config.name}.kmodel"
        build_manifest_path = output_dir / "compile.json"
        calibration_manifest_path = output_dir / "calibration_manifest.json"

        selected = select_calibration_images(
            calibration_dir,
            config.compile.calibration_count,
            config.seed,
        )
        padding_value = int(config.preprocess.get("padding_value", 114))
        letterbox_alignment = str(
            config.preprocess.get("letterbox_alignment", "center")
        )
        tensors: list[list[np.ndarray]] = []
        calibration_entries: list[dict[str, Any]] = []
        for path in selected:
            tensor = prepare_calibration_tensor(
                path,
                config.model.input_shape,
                padding_value,
                letterbox_alignment,
            )
            tensors.append([tensor])
            calibration_entries.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "sha256": sha256_file(path),
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }
            )

        calibration_manifest = {
            "seed": config.seed,
            "requested_count": config.compile.calibration_count,
            "actual_count": len(calibration_entries),
            "preprocess": {
                "color": "RGB",
                "resize": "letterbox",
                "padding_value": padding_value,
                "letterbox_alignment": letterbox_alignment,
                "layout": "NCHW",
                "dtype": "uint8",
                "normalization": "compiled_into_kmodel_0_1",
            },
            "samples": calibration_entries,
        }
        _json_dump(calibration_manifest_path, calibration_manifest)

        compile_options = nncase.CompileOptions()
        compile_options.target = config.compile.target
        compile_options.preprocess = True
        compile_options.input_shape = list(config.model.input_shape)
        compile_options.input_type = "uint8"
        compile_options.input_range = [0, 255]
        compile_options.mean = [0, 0, 0]
        compile_options.std = [255, 255, 255]
        compile_options.input_layout = "NCHW"
        compile_options.output_layout = "NCHW"
        compile_options.swapRB = False
        compile_options.letterbox_value = padding_value
        compile_options.dump_ir = False
        compile_options.dump_asm = False
        compile_options.dump_dir = str(output_dir / "nncase_dump")

        compiler = nncase.Compiler(compile_options)
        compiler.import_onnx(source.read_bytes(), nncase.ImportOptions())

        ptq_options = nncase.PTQTensorOptions()
        ptq_options.samples_count = len(tensors)
        ptq_options.calibrate_method = "Kld"
        ptq_options.quant_type = config.compile.input_type
        ptq_options.w_quant_type = config.compile.weight_type
        ptq_options.set_tensor_data(tensors)
        compiler.use_ptq(ptq_options)

        started = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"source={source}\n")
            log.write(f"source_sha256={sha256_file(source)}\n")
            log.write(f"target={config.compile.target}\n")
            log.write(f"calibration_count={len(tensors)}\n")
            log.write("compile_started=true\n")
            try:
                compiler.compile()
                kmodel_path.write_bytes(compiler.gencode_tobytes())
            except Exception as exc:
                log.write(f"compile_error={type(exc).__name__}: {exc}\n")
                raise
            duration = time.perf_counter() - started
            log.write(f"compile_seconds={duration:.6f}\n")
            log.write(f"kmodel_sha256={sha256_file(kmodel_path)}\n")

        compiler_version = importlib.metadata.version("nncase")
        build_manifest = {
            "schema_version": 1,
            "experiment": config.name,
            "source": str(source),
            "source_sha256": sha256_file(source),
            "kmodel": str(kmodel_path),
            "kmodel_sha256": sha256_file(kmodel_path),
            "kmodel_size_bytes": kmodel_path.stat().st_size,
            "compiler": "nncase",
            "compiler_version": compiler_version,
            "runtime_version": config.compile.runtime_version,
            "target": config.compile.target,
            "input_shape": list(config.model.input_shape),
            "input_type": "uint8",
            "weight_type": config.compile.weight_type,
            "calibration_count": len(tensors),
            "calibrate_method": "Kld",
            "compile_seconds": round(duration, 6),
        }
        _json_dump(build_manifest_path, build_manifest)

        return ConversionArtifact(
            model_path=kmodel_path,
            log_path=log_path,
            compiler_version=compiler_version,
            manifest_path=build_manifest_path,
            calibration_manifest_path=calibration_manifest_path,
        )
